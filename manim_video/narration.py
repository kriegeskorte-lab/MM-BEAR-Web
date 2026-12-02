#!/usr/bin/env python3
"""Generate studio neural voiceover tracks, exact timings, and SRT/VTT/TXT transcripts."""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"
ASSETS_DIR = ROOT.parent / "assets"

# Warm, natural, human documentary neural narrator voice
VOICE = "en-US-AndrewMultilingualNeural"
RATE = "+15%"
SAMPLE_RATE = 48000

# 7 locked documentary segments (120 words, zero em-dashes, ~59.5-60.2s target)
SEGMENTS = [
    {
        "id": "01_hook",
        "title": "Act 1: How the Cortex Parses a Multimodal World",
        "text": (
            "In everyday life, vision, sound, and language unfold together, "
            "while cortical regions specialize in distinct streams."
        ),
        "pad_after": 0.10,
    },
    {
        "id": "02_bottleneck",
        "title": "Act 2: Why Static Multimodal Fusion Falls Short",
        "text": (
            "Standard encoders fuse them into one static representation, "
            "obscuring how each region selects inputs."
        ),
        "pad_after": 0.10,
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
        "pad_after": 0.12,
    },
    {
        "id": "04_cortical_maps",
        "title": "Act 4: Emergent Cortical Organization",
        "text": (
            "Trained purely on movie fMRI, routing maps video to occipital cortex, "
            "audio to superior temporal cortex, and text to language networks."
        ),
        "pad_after": 0.10,
    },
    {
        "id": "05_consistency",
        "title": "Act 5: Consistent Routing Across Conditions",
        "text": (
            "Parcel-wise routing maps are reproducible across readout resolutions and subjects, "
            "and positively correlated across pretrained backbones."
        ),
        "pad_after": 0.10,
    },
    {
        "id": "06_stimulus",
        "title": "Act 6: Dynamic Movie Attention Projection",
        "text": (
            "Projecting attention onto movies tracks focus frame by frame "
            "across faces, speakers, and motion."
        ),
        "pad_after": 0.15,
    },
    {
        "id": "07_outro",
        "title": "Act 7: Closing Card",
        "text": (
            "MM-BEAR: attention-based routing for interpretable multimodal brain encoding."
        ),
        "pad_after": 0.80,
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


def estimate_word_boundaries(text: str, dur: float) -> list[dict]:
    """Punctuation-aware proportional word timing fallback when TTS omits WordBoundary events."""
    tokens = text.split()
    if not tokens:
        return []
    # Account for typical edge-tts lead-in (~0.08s) and trailing silence (~0.62s)
    lead = min(0.08, dur * 0.05)
    trail = min(0.62, dur * 0.14)
    active_span = max(0.4, dur - lead - trail)

    weights = []
    for tok in tokens:
        base = max(2.0, float(len(tok)))
        if tok.endswith((",", ";")):
            pause = 3.5
        elif tok.endswith((".", ":", "!", "?")):
            pause = 7.0
        else:
            pause = 0.0
        weights.append((base, pause))

    total_w = sum(b + p for b, p in weights)
    cursor = lead
    out = []
    for tok, (b, p) in zip(tokens, weights):
        w_dur = active_span * (b / total_w)
        p_dur = active_span * (p / total_w)
        out.append(
            {
                "word": tok.strip(",.:;!?"),
                "offset": round(cursor, 3),
                "duration": round(w_dur, 3),
                "estimated": True,
            }
        )
        cursor += w_dur + p_dur
    return out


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


async def synthesize_all() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    metadata = []
    cursor = 1.25  # 1.0s frozen title preview + 0.25s gentle lead-in silence
    srt_entries: list[tuple[float, float, str]] = []

    for seg in SEGMENTS:
        mp3_path = AUDIO_DIR / f"{seg['id']}.mp3"
        wav_path = AUDIO_DIR / f"{seg['id']}.wav"

        word_boundaries: list[dict] = []
        for attempt in range(3):
            try:
                word_boundaries = []
                communicate = edge_tts.Communicate(
                    seg["text"], VOICE, rate=RATE, boundary="WordBoundary"
                )
                with mp3_path.open("wb") as f_mp3:
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            f_mp3.write(chunk["data"])
                        elif chunk["type"] == "WordBoundary":
                            word_boundaries.append(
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

        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(mp3_path),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                str(wav_path),
            ]
        )

        dur = probe_duration(wav_path)
        if not word_boundaries:
            word_boundaries = estimate_word_boundaries(seg["text"], dur)

        start_t = cursor
        end_t = start_t + dur
        slot_end = end_t + seg["pad_after"]

        metadata.append(
            {
                "id": seg["id"],
                "title": seg["title"],
                "text": seg["text"],
                "wav": str(wav_path),
                "mp3": str(mp3_path),
                "start": round(start_t, 3),
                "speech_end": round(end_t, 3),
                "end": round(slot_end, 3),
                "duration": round(dur, 3),
                "slot_duration": round(slot_end - start_t, 3),
                "words": word_boundaries,
            }
        )
        srt_entries.extend(chunk_sentences(seg["text"], start_t, end_t))
        cursor = slot_end

    total_duration = round(cursor, 3)

    # Assemble pure studio-clean narration track normalized to -14 LUFS
    inputs = []
    filter_parts = []
    mix_labels = []
    for idx, item in enumerate(metadata):
        inputs.extend(["-i", item["wav"]])
        delay_ms = int(round(item["start"] * 1000))
        label = f"a{idx}"
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[{label}]")
        mix_labels.append(f"[{label}]")

    master_wav = AUDIO_DIR / "mm-bear-narration.wav"
    master_mp3 = ASSETS_DIR / "mm-bear-narration.mp3"
    filter_graph = (
        ";".join(filter_parts)
        + f";{''.join(mix_labels)}amix=inputs={len(metadata)}:duration=longest:normalize=0,"
        + f"apad=whole_dur={total_duration},loudnorm=I=-14:TP=-1.5:LRA=9[out]"
    )

    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *inputs,
            "-filter_complex",
            filter_graph,
            "-map",
            "[out]",
            "-t",
            str(total_duration),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            str(master_wav),
        ]
    )

    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(master_wav),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(master_mp3),
        ]
    )

    # Write SRT, VTT, and readable TXT transcripts into assets/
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
        f"Narration Transcript (Total duration: {total_duration:.1f}s)",
        "",
    ]
    for item in metadata:
        txt_lines.append(
            f"[{item['start']:05.2f}s - {item['speech_end']:05.2f}s] {item['title']}"
        )
        txt_lines.append(item["text"])
        txt_lines.append("")
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

    manifest = {
        "voice": VOICE,
        "total_duration": total_duration,
        "master_wav": str(master_wav),
        "master_mp3": str(master_mp3),
        "segments": metadata,
    }
    (AUDIO_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Synthesized {len(metadata)} segments ({VOICE}), total {total_duration:.2f}s")
    for item in metadata:
        src = "est" if (item["words"] and item["words"][0].get("estimated")) else "tts"
        print(
            f"  {item['id']}: {item['start']:5.2f}s -> {item['end']:5.2f}s "
            f"(speech {item['duration']:.2f}s, {len(item['words'])} words [{src}])"
        )


if __name__ == "__main__":
    asyncio.run(synthesize_all())
