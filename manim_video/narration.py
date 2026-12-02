#!/usr/bin/env python3
"""Generate coherent continuous-arc neural narration (Edge TTS BrianMultilingualNeural or local Kokoro-82M)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"
MODEL_DIR = ROOT / "kokoro_models"
ASSETS_DIR = ROOT.parent / "assets"

# Default: free continuous-arc Edge TTS (en-US-AndrewMultilingualNeural, +13%, exact WordBoundary sync, ~60s)
# Switch engine anytime via env var: TTS_ENGINE=edge (default) or TTS_ENGINE=kokoro
TTS_ENGINE = os.environ.get("TTS_ENGINE", "edge").strip().lower()
EDGE_VOICE = os.environ.get("EDGE_VOICE", "en-US-AndrewMultilingualNeural")
EDGE_RATE = os.environ.get("EDGE_RATE", "+13%")

KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "am_puck")
KOKORO_SPEED = float(os.environ.get("KOKORO_SPEED", "0.90"))
KOKORO_LANG = "en-us"
SAMPLE_RATE = 48000

MODEL_URLS = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

# 7 segments grouped into 3 continuous narrative arcs so pitch & melody flow coherently without sentence resets:
#   arc_1_method:  Acts 1 + 2 + 3 (everyday perception -> static bottleneck -> MM-BEAR attention routing)
#   arc_2_results: Acts 4 + 5 + 6 (cortical maps -> spatial consistency -> dynamic movie attention)
#   arc_3_outro:   Act 7          (warm resolved closing card)
ARCS = [
    {
        "arc_id": "arc_1_method",
        "pad_after": 0.45,
        "segments": [
            {
                "id": "01_hook",
                "title": "Act 1: How the Cortex Parses a Multimodal World",
                "text": (
                    "In everyday life, vision, sound, and language unfold together, "
                    "while cortical regions specialize in distinct streams."
                ),
            },
            {
                "id": "02_bottleneck",
                "title": "Act 2: Why Static Multimodal Fusion Falls Short",
                "text": (
                    "Standard encoders fuse them into one static representation, "
                    "obscuring how each region selects inputs."
                ),
            },
            {
                "id": "03_routing_math",
                "title": "Act 3: Attention Routing from First Principles",
                "text": (
                    "MM-BEAR reframes encoding as attention routing. "
                    "Each parcel learns a query over tokens, "
                    "so visual parcels route video, auditory parcels route sound, "
                    "and language parcels route words to a linear readout."
                ),
                "spoken_kokoro": (
                    "M M Bear reframes encoding as attention routing. "
                    "Each parcel learns a query over tokens, "
                    "so visual parcels route video, auditory parcels route sound, "
                    "and language parcels route words to a linear readout."
                ),
            },
        ],
    },
    {
        "arc_id": "arc_2_results",
        "pad_after": 0.50,
        "segments": [
            {
                "id": "04_cortical_maps",
                "title": "Act 4: Emergent Cortical Organization",
                "text": (
                    "Trained purely on movie fMRI, routing maps video to occipital cortex, "
                    "audio to superior temporal cortex, and text to language networks."
                ),
                "spoken_kokoro": (
                    "Trained purely on movie F M R I, routing maps video to occipital cortex, "
                    "audio to superior temporal cortex, and text to language networks."
                ),
            },
            {
                "id": "05_consistency",
                "title": "Act 5: Consistent Routing Across Conditions",
                "text": (
                    "Parcel-wise routing maps are reproducible across readout resolutions and subjects, "
                    "and positively correlated across pretrained backbones."
                ),
            },
            {
                "id": "06_stimulus",
                "title": "Act 6: Dynamic Movie Attention Projection",
                "text": (
                    "Projecting attention onto movies tracks focus frame by frame "
                    "across faces, speakers, and motion."
                ),
            },
        ],
    },
    {
        "arc_id": "arc_3_outro",
        "pad_after": 1.05,
        "segments": [
            {
                "id": "07_outro",
                "title": "Act 7: Closing Card",
                "text": (
                    "MM-BEAR: attention-based routing for interpretable multimodal brain encoding."
                ),
                "spoken_kokoro": (
                    "M M Bear: attention-based routing for interpretable multimodal brain encoding."
                ),
            },
        ],
    },
]


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def fmt_srt(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt(sec: float) -> str:
    return fmt_srt(sec).replace(",", ".")


def fmt_clock(sec: float) -> str:
    m, s = divmod(sec, 60)
    return f"{int(m):02d}:{s:05.2f}"


def norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def chunk_sentences(text: str, start: float, end: float) -> list[tuple[float, float, str]]:
    """Split segment into short, comfortable subtitle captions proportional to word count."""
    words = text.split()
    chunks: list[str] = []
    buf: list[str] = []
    for w in words:
        buf.append(w)
        if len(buf) >= 11 or (len(buf) >= 6 and w.endswith((".", ",", ":"))):
            chunks.append(" ".join(buf))
            buf = []
    if buf:
        if chunks and len(buf) <= 4:
            chunks[-1] = chunks[-1] + " " + " ".join(buf)
        else:
            chunks.append(" ".join(buf))

    total_chars = sum(len(c) for c in chunks)
    span = max(0.5, end - start)
    cursor = start
    result = []
    for c in chunks:
        dur = span * (len(c) / total_chars)
        result.append((cursor, cursor + dur, c))
        cursor += dur
    return result


async def synthesize_edge_arc(arc: dict, wav_path: Path) -> tuple[float, list[dict]]:
    """Synthesize a continuous multi-sentence arc via Edge TTS with exact WordBoundary timestamps."""
    import edge_tts

    full_text = " ".join(s["text"] for s in arc["segments"])
    mp3_path = wav_path.with_suffix(".mp3")
    words: list[dict] = []

    print(
        f"Synthesizing {arc['arc_id']} ({len(full_text.split())} words) "
        f"via {EDGE_VOICE} ({EDGE_RATE})...",
        flush=True,
    )
    for attempt in range(3):
        try:
            words = []
            comm = edge_tts.Communicate(
                full_text, EDGE_VOICE, rate=EDGE_RATE, boundary="WordBoundary"
            )
            with mp3_path.open("wb") as f_mp3:
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        f_mp3.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        words.append(
                            {
                                "word": chunk["text"],
                                "offset": round(chunk["offset"] / 1e7, 3),
                                "duration": round(chunk["duration"] / 1e7, 3),
                            }
                        )
            break
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(1.5)

    # Trim excess trailing silence beyond last word + 0.12s while keeping unbroken internal cadence
    speech_end = (words[-1]["offset"] + words[-1]["duration"]) if words else probe_duration(mp3_path)
    trim_dur = round(speech_end + 0.12, 3)

    af = "highpass=f=75,equalizer=f=3000:t=q:w=1.2:g=1.0"
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mp3_path),
            "-t",
            str(trim_dur),
            "-af",
            af,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            str(wav_path),
        ]
    )
    return probe_duration(wav_path), words


def split_arc_words_by_segments(
    arc_words: list[dict], segments: list[dict]
) -> list[tuple[float, float, list[dict]]]:
    """Partition an arc's exact WordBoundary list across its constituent segments."""
    out: list[tuple[float, float, list[dict]]] = []
    idx = 0
    n_total = len(arc_words)

    for seg_i, seg in enumerate(segments):
        expected_tokens = [norm_tok(t) for t in seg["text"].split() if norm_tok(t)]
        if seg_i == len(segments) - 1:
            seg_words = arc_words[idx:]
        else:
            # Advance across expected word count, verifying match on the next segment's opening word
            next_first = norm_tok(segments[seg_i + 1]["text"].split()[0])
            target_end = min(n_total, idx + len(expected_tokens))
            # Search small window around target_end for exact match with next segment's first word
            chosen_end = target_end
            for cand in range(max(idx + 1, target_end - 3), min(n_total, target_end + 4)):
                if norm_tok(arc_words[cand]["word"]) == next_first:
                    chosen_end = cand
                    break
            seg_words = arc_words[idx:chosen_end]
            idx = chosen_end

        if seg_words:
            s0 = seg_words[0]["offset"]
            s1 = seg_words[-1]["offset"] + seg_words[-1]["duration"]
            rel_words = [
                {
                    "word": w["word"],
                    "offset": round(w["offset"] - s0, 3),
                    "duration": w["duration"],
                }
                for w in seg_words
            ]
        else:
            s0 = out[-1][1] if out else 0.0
            s1 = s0 + 0.5
            rel_words = []
        out.append((s0, s1, rel_words))
    return out


def ensure_kokoro_models() -> tuple[Path, Path]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in MODEL_URLS.items():
        dest = MODEL_DIR / fname
        if not dest.exists() or dest.stat().st_size < 1_000_000:
            print(f"Downloading {fname}...", flush=True)
            urllib.request.urlretrieve(url, dest)
    return MODEL_DIR / "kokoro-v1.0.onnx", MODEL_DIR / "voices-v1.0.bin"


def detect_pauses(samples: np.ndarray, sr: int, min_pause: float = 0.16) -> list[tuple[float, float, float]]:
    hop = max(1, sr // 100)
    n_frames = len(samples) // hop
    if n_frames < 10:
        return []
    rms = np.sqrt(np.mean(samples[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    quiet = rms < 0.015
    pauses: list[tuple[float, float, float]] = []
    in_q = False
    start = 0
    for i, q in enumerate(quiet):
        if q and not in_q:
            in_q = True
            start = i
        elif not q and in_q:
            in_q = False
            dur = (i - start) * 0.01
            if dur >= min_pause and start > 5 and i < n_frames - 5:
                pauses.append((start * 0.01, i * 0.01, dur))
    return pauses


def estimate_word_boundaries(text: str, dur: float) -> list[dict]:
    tokens = text.split()
    if not tokens:
        return []
    lead = min(0.03, dur * 0.02)
    trail = min(0.05, dur * 0.03)
    active_span = max(0.4, dur - lead - trail)
    weights = []
    for tok in tokens:
        base = max(2.2, float(len(tok)))
        pause = 3.2 if tok.endswith((",", ";")) else (6.5 if tok.endswith((".", ":", "!", "?")) else 0.0)
        weights.append((base, pause))
    total_w = sum(b + p for b, p in weights)
    cursor = lead
    out = []
    for tok, (b, p) in zip(tokens, weights):
        w_dur = active_span * (b / total_w)
        p_dur = active_span * (p / total_w)
        out.append({"word": tok.strip(",.:;!?"), "offset": round(cursor, 3), "duration": round(w_dur, 3), "estimated": True})
        cursor += w_dur + p_dur
    return out


def synthesize_kokoro_arc(kokoro, arc: dict, wav_path: Path) -> tuple[float, list[tuple[float, float, list[dict]]]]:
    import soundfile as sf

    spoken_list = [s.get("spoken_kokoro", s["text"]) for s in arc["segments"]]
    spoken_joined = " ".join(spoken_list)
    samples, sr = kokoro.create(spoken_joined, voice=KOKORO_VOICE, speed=KOKORO_SPEED, lang=KOKORO_LANG)
    arr = np.asarray(samples, dtype=np.float32)

    hop = sr // 100
    n_frames = len(arr) // hop
    rms = np.sqrt(np.mean(arr[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    active = np.where(rms > 0.012)[0]
    if len(active) > 0:
        arr = arr[max(0, int(active[0]) - 2) * hop : min(len(arr), (int(active[-1]) + 4) * hop)]

    raw_wav = wav_path.with_suffix(".raw.wav")
    sf.write(str(raw_wav), arr, sr)
    subprocess.check_call(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(raw_wav),
            "-af", "highpass=f=75,equalizer=f=3000:t=q:w=1.2:g=1.2",
            "-ar", str(SAMPLE_RATE), "-ac", "2", str(wav_path),
        ]
    )
    raw_wav.unlink(missing_ok=True)
    total_dur = len(arr) / sr

    if len(arc["segments"]) == 1:
        seg = arc["segments"][0]
        return probe_duration(wav_path), [(0.0, total_dur, estimate_word_boundaries(seg["text"], total_dur))]

    weights = [float(len(t)) + 8.0 * t.count(",") + 14.0 * t.count(".") for t in spoken_list]
    total_w = sum(weights)
    pauses = detect_pauses(arr, sr, min_pause=0.16)
    cum = 0.0
    chosen: list[tuple[float, float]] = []
    used: set[int] = set()
    for w in weights[:-1]:
        cum += w
        exp = total_dur * (cum / total_w)
        best_i, best_sc = -1, float("inf")
        for idx, (ps, pe, pd) in enumerate(pauses):
            if idx in used:
                continue
            dist = abs(0.5 * (ps + pe) - exp)
            if dist <= max(2.2, total_dur * 0.14):
                sc = dist - 2.5 * pd
                if sc < best_sc:
                    best_sc, best_i = sc, idx
        if best_i >= 0:
            used.add(best_i)
            chosen.append((pauses[best_i][0], pauses[best_i][1]))
        else:
            chosen.append((exp, exp))

    parts = []
    cur = 0.0
    for seg, (ps, pe) in zip(arc["segments"][:-1], chosen):
        parts.append((cur, ps, estimate_word_boundaries(seg["text"], max(0.3, ps - cur))))
        cur = pe
    last_seg = arc["segments"][-1]
    parts.append((cur, total_dur, estimate_word_boundaries(last_seg["text"], max(0.3, total_dur - cur))))
    return probe_duration(wav_path), parts


async def synthesize_all() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    kokoro = None
    if TTS_ENGINE == "kokoro":
        from kokoro_onnx import Kokoro
        model_path, voices_path = ensure_kokoro_models()
        kokoro = Kokoro(str(model_path), str(voices_path))
        voice_label = f"kokoro-82m:{KOKORO_VOICE} (continuous-arcs, speed={KOKORO_SPEED})"
    else:
        voice_label = f"{EDGE_VOICE} (continuous-arcs, rate={EDGE_RATE})"

    metadata = []
    arc_tracks: list[tuple[Path, float]] = []
    cursor = 1.25  # 1.0s frozen title preview + 0.25s gentle lead-in silence
    srt_entries: list[tuple[float, float, str]] = []

    for arc in ARCS:
        arc_wav = AUDIO_DIR / f"{arc['arc_id']}.wav"
        arc_start = cursor
        if TTS_ENGINE == "kokoro":
            arc_dur, seg_parts = synthesize_kokoro_arc(kokoro, arc, arc_wav)
        else:
            arc_dur, arc_words = await synthesize_edge_arc(arc, arc_wav)
            seg_parts = split_arc_words_by_segments(arc_words, arc["segments"])

        arc_tracks.append((arc_wav, arc_start))
        n_segs = len(arc["segments"])
        for i, (seg, (s0, s1, rel_words)) in enumerate(zip(arc["segments"], seg_parts)):
            seg_start = arc_start + s0
            seg_speech_end = arc_start + s1
            if i < n_segs - 1:
                next_start = arc_start + seg_parts[i + 1][0]
                seg_slot_end = 0.5 * (seg_speech_end + next_start)
            else:
                seg_slot_end = arc_start + arc_dur + arc["pad_after"]

            dur = max(0.3, seg_speech_end - seg_start)
            metadata.append(
                {
                    "id": seg["id"],
                    "title": seg["title"],
                    "text": seg["text"],
                    "arc": arc["arc_id"],
                    "wav": str(arc_wav),
                    "start": round(seg_start, 3),
                    "speech_end": round(seg_speech_end, 3),
                    "end": round(seg_slot_end, 3),
                    "duration": round(dur, 3),
                    "slot_duration": round(seg_slot_end - seg_start, 3),
                    "words": rel_words,
                }
            )
            srt_entries.extend(chunk_sentences(seg["text"], seg_start, seg_speech_end))

        cursor = arc_start + arc_dur + arc["pad_after"]

    total_duration = round(cursor, 3)

    # Assemble the 3 unbroken continuous arcs normalized to -14 LUFS
    inputs = []
    filter_parts = []
    mix_labels = []
    for idx, (wav_path, start_s) in enumerate(arc_tracks):
        inputs.extend(["-i", str(wav_path)])
        delay_ms = int(round(start_s * 1000))
        label = f"a{idx}"
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[{label}]")
        mix_labels.append(f"[{label}]")

    master_wav = AUDIO_DIR / "mm-bear-narration.wav"
    master_mp3 = ASSETS_DIR / "mm-bear-narration.mp3"
    filter_graph = (
        ";".join(filter_parts)
        + f";{''.join(mix_labels)}amix=inputs={len(arc_tracks)}:duration=longest:normalize=0,"
        + f"apad=whole_dur={total_duration},loudnorm=I=-14:TP=-1.5:LRA=9[out]"
    )

    subprocess.check_call(
        [
            "ffmpeg", "-y", "-v", "error", *inputs,
            "-filter_complex", filter_graph,
            "-map", "[out]", "-t", str(total_duration),
            "-ar", str(SAMPLE_RATE), "-ac", "2", str(master_wav),
        ]
    )

    subprocess.check_call(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(master_wav),
            "-c:a", "libmp3lame", "-b:a", "192k", str(master_mp3),
        ]
    )

    srt_path = ASSETS_DIR / "mm-bear-subtitles.srt"
    vtt_path = ASSETS_DIR / "mm-bear-subtitles.vtt"
    txt_path = ASSETS_DIR / "mm-bear-transcript.txt"

    srt_lines = []
    vtt_lines = ["WEBVTT", ""]
    for i, (s, e, line) in enumerate(srt_entries, 1):
        srt_lines.append(f"{i}\n{fmt_srt(s)} --> {fmt_srt(e)}\n{line}\n")
        vtt_lines.append(f"{fmt_vtt(s)} --> {fmt_vtt(e)}\n{line}\n")

    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")

    txt_lines = [
        "MM-BEAR: Attention-Based Routing for Interpretable Multimodal Brain Encoding",
        f"Narration Transcript ({total_duration:.1f}s, voice: {voice_label})",
        "",
    ]
    for item in metadata:
        txt_lines.append(
            f"[{fmt_clock(item['start'])} - {fmt_clock(item['speech_end'])}] {item['title']}"
        )
        txt_lines.append(item["text"])
        txt_lines.append("")
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

    manifest = {
        "voice": voice_label,
        "total_duration": total_duration,
        "master_wav": str(master_wav),
        "master_mp3": str(master_mp3),
        "segments": metadata,
    }
    (AUDIO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Synthesized {len(arc_tracks)} continuous arcs / {len(metadata)} acts ({voice_label}), total {total_duration:.2f}s")
    for item in metadata:
        src = "est" if (item["words"] and item["words"][0].get("estimated")) else "tts"
        print(
            f"  {item['id']:17s} [{item['arc']:13s}]: {item['start']:5.2f}s -> {item['speech_end']:5.2f}s "
            f"(slot end {item['end']:5.2f}s, {len(item['words'])}w [{src}])"
        )


if __name__ == "__main__":
    asyncio.run(synthesize_all())
