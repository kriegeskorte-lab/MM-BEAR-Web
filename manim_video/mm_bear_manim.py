"""3Blue1Brown-inspired, Apple HIG-styled 60s Manim explainer for MM-BEAR."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    RESAMPLING_ALGORITHMS,
    AnimationGroup,
    Arrow,
    Circle,
    Create,
    CubicBezier,
    Dot,
    FadeIn,
    FadeOut,
    Group,
    ImageMobject,
    LaggedStart,
    Line,
    MoveAlongPath,
    RoundedRectangle,
    Scene,
    Succession,
    Text,
    VGroup,
    VMobject,
    ValueTracker,
    always_redraw,
    linear,
    smooth,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
ASSETS = REPO / "assets"
MEDIA_PANELS = ROOT / "panels"
CLIP01_DIR = ROOT / "clip01_frames"
MATH_DIR = ROOT / "math_png"
MANIFEST_PATH = ROOT / "audio" / "manifest.json"

# Apple Dark Mode HIG palette (strict 1 color = 1 semantic meaning)
BG_HEX = "#0D1017"
SURFACE_HEX = "#161B24"
SURFACE_SOFT = "#1F2633"
BORDER_HEX = "#2E3748"
DIVIDER_HEX = "#262F3F"
PAPER_SOFT = "#ECEEF2"  # Softened white for dark-mode paper figures

INK_PRIMARY = "#F5F5F7"
INK_SECONDARY = "#B4BCC9"
INK_TERTIARY = "#8C95A6"

C_VIDEO = "#52A8FF"   # Video / Visual cortex ONLY
C_AUDIO = "#F46B5E"   # Audio / Auditory cortex ONLY
C_TEXT = "#F5BE41"    # Language / Text cortex ONLY
C_QUERY = "#45D9C8"   # MM-BEAR Query / Structural System Accent
C_SLATE = "#6E788C"   # Neutral structural slate (bottleneck, inactive)
C_SLATE_FILL = "#2A3242"

FONT = "Helvetica Neue"
LANCZOS = RESAMPLING_ALGORITHMS["lanczos"]


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def word_time(seg: dict, keyword: str, fallback_frac: float) -> float:
    """Return absolute timestamp of first matching spoken word (TTS boundary or text-estimated)."""
    target = keyword.lower()
    for w in seg.get("words", []):
        cleaned = re.sub(r"[^a-z0-9-]+", "", w.get("word", "").lower())
        if cleaned == target or cleaned.startswith(target):
            return float(seg["start"]) + float(w["offset"])

    # Character-proportional fallback across active speech span if words list is absent
    text = seg.get("text", "")
    dur = float(seg["duration"])
    m = re.search(rf"\b{re.escape(target)}", text.lower())
    if m and text:
        lead = min(0.08, dur * 0.05)
        trail = min(0.62, dur * 0.14)
        active = max(0.4, dur - lead - trail)
        frac = m.start() / max(1, len(text))
        return float(seg["start"]) + lead + active * frac

    return float(seg["start"]) + dur * fallback_frac


def crisp_img(path: Path, width: float | None = None, height: float | None = None) -> ImageMobject:
    im = ImageMobject(str(path))
    im.set_resampling_algorithm(LANCZOS)
    if width is not None:
        im.width = width
    if height is not None:
        im.height = height
    return im


def math_img(name: str, height: float = 0.45) -> ImageMobject:
    return crisp_img(MATH_DIR / f"{name}.png", height=height)


def make_label(
    text: str,
    size: float = 20,
    color: str = INK_PRIMARY,
    weight: str = "MEDIUM",
) -> Text:
    # Enforce Apple HIG mobile 720p legibility floor (min 16)
    safe_size = max(16.0, float(size))
    return Text(text, font=FONT, font_size=safe_size, color=color, weight=weight)


def make_pill(
    label: str,
    color: str,
    fill_color: str | None = None,
    fill_opacity: float = 0.16,
    stroke_color: str | None = None,
    stroke_opacity: float = 0.65,
    font_size: float = 16,
    pad_x: float = 0.28,
    pad_y: float = 0.13,
) -> VGroup:
    t = make_label(label, size=font_size, color=color, weight="SEMIBOLD")
    rect = RoundedRectangle(
        width=t.width + pad_x * 2,
        height=t.height + pad_y * 2,
        corner_radius=(t.height + pad_y * 2) / 2,
        fill_color=fill_color or color,
        fill_opacity=fill_opacity,
        stroke_color=stroke_color or color,
        stroke_width=1.5,
        stroke_opacity=stroke_opacity,
    )
    t.move_to(rect.get_center())
    return VGroup(rect, t)


def make_card(
    width: float,
    height: float,
    fill: str = SURFACE_HEX,
    stroke: str = BORDER_HEX,
    radius: float = 0.22,
    stroke_width: float = 1.5,
) -> RoundedRectangle:
    return RoundedRectangle(
        width=width,
        height=height,
        corner_radius=radius,
        fill_color=fill,
        fill_opacity=1.0,
        stroke_color=stroke,
        stroke_width=stroke_width,
    )


def brain_region_points(brain: ImageMobject) -> list:
    """Verified left-lateral cortex coordinates on brain-poster.png (Visual, Auditory, Language)."""
    w = brain.width
    c = brain.get_center()
    return [
        c + RIGHT * (0.317 * w) + DOWN * (0.047 * w),   # Occipital / Visual (right-posterior)
        c + RIGHT * (0.031 * w) + DOWN * (0.047 * w),   # Superior Temporal / Auditory (mid-lower)
        c + LEFT * (0.187 * w) + UP * (0.068 * w),      # Perisylvian / Language (anterior-mid)
    ]


def make_cortical_beacon(center, color: str, active: bool = True) -> VGroup:
    """3-layer high-contrast cortical beacon with dark-outlined core for warm brain mesh."""
    outer = Circle(
        radius=0.54,
        fill_color=color,
        fill_opacity=0.20 if active else 0.0,
        stroke_width=0,
    ).move_to(center)
    mid = Circle(
        radius=0.29,
        fill_color=color,
        fill_opacity=0.38 if active else 0.06,
        stroke_color=color,
        stroke_width=2.0,
        stroke_opacity=0.85 if active else 0.22,
    ).move_to(center)
    core = Circle(
        radius=0.125,
        fill_color=color,
        fill_opacity=1.0 if active else 0.35,
        stroke_color=BG_HEX,
        stroke_width=2.5,
        stroke_opacity=1.0,
    ).move_to(center)
    return VGroup(outer, mid, core)


def cubic_wire(
    p0,
    p3,
    color: str,
    stroke_width: float = 2.0,
    stroke_opacity: float = 0.85,
    bend: float = 0.48,
    bend2: float | None = None,
    y_bow: float = 0.0,
    y_bow2: float | None = None,
) -> CubicBezier:
    dx = p3[0] - p0[0]
    b2 = bend if bend2 is None else bend2
    yb2 = y_bow if y_bow2 is None else y_bow2
    c1 = p0 + RIGHT * (dx * bend) + UP * y_bow
    c2 = p3 - RIGHT * (dx * b2) + UP * yb2
    curve = CubicBezier(p0, c1, c2, p3)
    curve.set_stroke(color=color, width=stroke_width, opacity=stroke_opacity)
    return curve


def make_pulse_dot(color: str) -> VGroup:
    halo = Dot(radius=0.13, color=color, fill_opacity=0.34, stroke_width=0)
    core = Dot(radius=0.06, color="#FFFFFF", fill_opacity=1.0, stroke_width=0)
    return VGroup(halo, core)


class MMBearExplainer(Scene):
    def wait_until(self, target_t: float) -> None:
        dt = target_t - self.renderer.time
        if dt > 0.02:
            self.wait(dt)

    def construct(self) -> None:
        self.camera.background_color = BG_HEX
        manifest = load_manifest()
        segs = {s["id"]: s for s in manifest["segments"]}

        # 1.0s frozen opening preview card (ensures X/Twitter & LinkedIn grab title thumbnail)
        preview_card = Group(*self.build_title_card(show_acronym=False))
        self.add(preview_card)
        self.wait(1.0)
        self.remove(preview_card)

        self.act1_hook(segs["01_hook"])
        self.act2_bottleneck(segs["02_bottleneck"])
        self.act3_routing_math(segs["03_routing_math"])
        self.act4_cortical_maps(segs["04_cortical_maps"])
        self.act5_consistency(segs["05_consistency"])
        self.act6_stimulus(segs["06_stimulus"])
        self.act7_outro(segs["07_outro"], float(manifest["total_duration"]))

    # ------------------------------------------------------------------
    # ACT 1: One movie splits into 3 streams -> 3 selective cortical beacons
    # ------------------------------------------------------------------
    def act1_hook(self, seg: dict) -> None:
        title = make_label("How the cortex parses a multimodal world", size=35, weight="BOLD")
        title.to_edge(UP, buff=0.52)

        clip_paths = sorted(CLIP01_DIR.glob("frame_*.png"))
        clip_frames = [
            np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            for p in clip_paths
        ]
        first_clip_path = clip_paths[0] if clip_paths else (ASSETS / "stimuli" / "clip_01.jpg")
        frame_img = crisp_img(first_clip_path, width=2.55)
        frame_border = RoundedRectangle(
            width=frame_img.width + 0.12,
            height=frame_img.height + 0.12,
            corner_radius=0.18,
            fill_color=SURFACE_HEX,
            fill_opacity=1.0,
            stroke_color=BORDER_HEX,
            stroke_width=1.5,
        )
        frame_group = Group(frame_border, frame_img).move_to(LEFT * 4.9 + DOWN * 0.20)
        stim_cap = make_label("Naturalistic film", size=18, color=INK_SECONDARY)
        stim_cap.next_to(frame_group, DOWN, buff=0.22)

        clip_state = {"t": 0.0, "last_idx": 0}

        def _update_clip(mob: ImageMobject, dt: float) -> None:
            if not clip_frames:
                return
            clip_state["t"] += dt
            idx = int(clip_state["t"] * 15.0) % len(clip_frames)
            if idx != clip_state["last_idx"]:
                mob.pixel_array[:, :, :3] = clip_frames[idx]
                clip_state["last_idx"] = idx

        def stream_row(label: str, sub: str, color: str, icon_mob: VMobject) -> VGroup:
            box = make_card(3.45, 1.16, fill=SURFACE_HEX, stroke=color, radius=0.18, stroke_width=1.6)
            box.set_stroke(color, width=1.6, opacity=0.78)
            icon_mob.move_to(box.get_left() + RIGHT * 0.56)
            t1 = make_label(label, size=22, color=INK_PRIMARY, weight="SEMIBOLD")
            t2 = make_label(sub, size=16, color=INK_SECONDARY)
            txt = VGroup(t1, t2).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            txt.next_to(icon_mob, RIGHT, buff=0.26)
            return VGroup(box, icon_mob, txt)

        vid_grid = VGroup(
            *[
                RoundedRectangle(
                    width=0.17,
                    height=0.17,
                    corner_radius=0.03,
                    fill_color=C_VIDEO,
                    fill_opacity=0.35 + 0.6 * ((i * 37 % 10) / 10),
                    stroke_width=0,
                )
                for i in range(9)
            ]
        ).arrange_in_grid(3, 3, buff=0.04)

        aud_bars = VGroup(
            *[
                RoundedRectangle(
                    width=0.075,
                    height=h,
                    corner_radius=0.035,
                    fill_color=C_AUDIO,
                    fill_opacity=0.92,
                    stroke_width=0,
                )
                for h in [0.22, 0.48, 0.66, 0.34, 0.56, 0.26]
            ]
        ).arrange(RIGHT, buff=0.05)

        txt_lines = VGroup(
            *[
                RoundedRectangle(
                    width=w,
                    height=0.08,
                    corner_radius=0.04,
                    fill_color=C_TEXT,
                    fill_opacity=0.90,
                    stroke_width=0,
                )
                for w in [0.62, 0.44, 0.56]
            ]
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)

        row_v = stream_row("Video", "Pixels & motion", C_VIDEO, vid_grid)
        row_a = stream_row("Audio", "Speech & sound", C_AUDIO, aud_bars)
        row_t = stream_row("Language", "Spoken words", C_TEXT, txt_lines)
        streams = VGroup(row_v, row_a, row_t).arrange(DOWN, buff=0.30).move_to(LEFT * 0.40 + DOWN * 0.20)

        left_wires = VGroup(
            cubic_wire(frame_group.get_right() + RIGHT * 0.06, row_v.get_left() + LEFT * 0.06, C_VIDEO, 2.4, 0.85),
            cubic_wire(frame_group.get_right() + RIGHT * 0.06, row_a.get_left() + LEFT * 0.06, C_AUDIO, 2.4, 0.85),
            cubic_wire(frame_group.get_right() + RIGHT * 0.06, row_t.get_left() + LEFT * 0.06, C_TEXT, 2.4, 0.85),
        )

        brain = crisp_img(ASSETS / "brain-poster.png", width=3.65)
        brain.move_to(RIGHT * 4.45 + DOWN * 0.16)
        brain_cap = make_label("Cortical parcels", size=18, color=INK_SECONDARY)
        brain_cap.next_to(brain, DOWN, buff=0.14)

        pts = brain_region_points(brain)
        beacons = VGroup(
            make_cortical_beacon(pts[0], C_VIDEO, active=True),
            make_cortical_beacon(pts[1], C_AUDIO, active=True),
            make_cortical_beacon(pts[2], C_TEXT, active=True),
        )
        beacons.set_z_index(10)

        right_wires = VGroup(
            cubic_wire(
                row_v.get_right() + RIGHT * 0.06,
                pts[0],
                C_VIDEO,
                2.4,
                0.82,
                bend=0.44,
                bend2=0.28,
                y_bow=0.30,
                y_bow2=1.55,
            ),
            cubic_wire(row_a.get_right() + RIGHT * 0.06, pts[1], C_AUDIO, 2.4, 0.82, bend=0.48, y_bow=0.0),
            cubic_wire(row_t.get_right() + RIGHT * 0.06, pts[2], C_TEXT, 2.4, 0.82, bend=0.45, y_bow=-0.35),
        )
        right_wires.set_z_index(5)

        pulses = VGroup(
            make_pulse_dot(C_VIDEO),
            make_pulse_dot(C_AUDIO),
            make_pulse_dot(C_TEXT),
        )
        for p, w in zip(pulses, right_wires):
            p.move_to(w.get_start())
            p.set_z_index(12)

        self.play(
            FadeIn(title, shift=DOWN * 0.12),
            FadeIn(frame_group, shift=RIGHT * 0.18),
            FadeIn(stim_cap),
            run_time=0.80,
        )
        # Start smooth 15fps naturalistic movie playback inside the calm bezel
        frame_img.add_updater(_update_clip)
        self.play(
            LaggedStart(*[Create(w) for w in left_wires], lag_ratio=0.16),
            LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in streams], lag_ratio=0.16),
            run_time=1.35,
        )
        self.play(FadeIn(brain, scale=0.96), FadeIn(brain_cap), run_time=0.70)
        self.play(
            LaggedStart(*[Create(w) for w in right_wires], lag_ratio=0.16),
            LaggedStart(*[FadeIn(b, scale=0.8) for b in beacons], lag_ratio=0.16),
            run_time=1.15,
        )
        self.play(
            LaggedStart(
                *[
                    Succession(
                        FadeIn(p, run_time=0.10),
                        MoveAlongPath(p, w, rate_func=smooth, run_time=0.85),
                        FadeOut(p, run_time=0.12),
                    )
                    for p, w in zip(pulses, right_wires)
                ],
                lag_ratio=0.15,
            )
        )

        self.wait_until(seg["end"] - 0.42)
        frame_img.clear_updaters()
        self.play(
            FadeOut(title),
            FadeOut(frame_group),
            FadeOut(stim_cap),
            FadeOut(left_wires),
            FadeOut(streams),
            FadeOut(right_wires),
            FadeOut(brain),
            FadeOut(brain_cap),
            FadeOut(beacons),
            run_time=0.42,
        )

    # ------------------------------------------------------------------
    # ACT 2: Static Fusion Bottleneck (Strict semantic color: neutral slate)
    # ------------------------------------------------------------------
    def act2_bottleneck(self, seg: dict) -> None:
        title = make_label("Why static multimodal fusion falls short", size=35, weight="BOLD")
        title.to_edge(UP, buff=0.45)

        def token_row(color: str, label: str, n: int = 4) -> VGroup:
            sq = VGroup(
                *[
                    RoundedRectangle(
                        width=0.44,
                        height=0.44,
                        corner_radius=0.08,
                        fill_color=color,
                        fill_opacity=0.88 - i * 0.12,
                        stroke_color=color,
                        stroke_width=1.2,
                    )
                    for i in range(n)
                ]
            ).arrange(RIGHT, buff=0.10)
            lbl = make_label(label, size=18, color=color, weight="SEMIBOLD")
            lbl.next_to(sq, LEFT, buff=0.25)
            return VGroup(lbl, sq)

        t_vid = token_row(C_VIDEO, "Video")
        t_aud = token_row(C_AUDIO, "Audio")
        t_txt = token_row(C_TEXT, "Text")
        left_tokens = VGroup(t_vid, t_aud, t_txt).arrange(DOWN, aligned_edge=RIGHT, buff=0.45)
        left_tokens.move_to(LEFT * 4.2 + DOWN * 0.16)

        gray_box = make_card(1.62, 2.85, fill="#222834", stroke=C_SLATE, radius=0.20, stroke_width=1.8)
        gray_bars = VGroup(
            *[
                RoundedRectangle(
                    width=0.98,
                    height=0.22,
                    corner_radius=0.06,
                    fill_color=C_SLATE,
                    fill_opacity=0.72,
                    stroke_width=0,
                )
                for _ in range(6)
            ]
        ).arrange(DOWN, buff=0.14).move_to(gray_box.get_center())
        gray_lbl = make_label("Single shared\nrepresentation", size=17, color=INK_SECONDARY)
        gray_lbl.next_to(gray_box, DOWN, buff=0.22)
        bottleneck = VGroup(gray_box, gray_bars, gray_lbl).move_to(ORIGIN + DOWN * 0.25)

        in_arrows = VGroup(
            Arrow(t_vid.get_right() + RIGHT * 0.10, gray_box.get_left() + UP * 0.72, color=C_VIDEO, stroke_width=2.5, tip_length=0.16),
            Arrow(t_aud.get_right() + RIGHT * 0.10, gray_box.get_left(), color=C_AUDIO, stroke_width=2.5, tip_length=0.16),
            Arrow(t_txt.get_right() + RIGHT * 0.10, gray_box.get_left() + DOWN * 0.72, color=C_TEXT, stroke_width=2.5, tip_length=0.16),
        )

        def target_card(name: str, color: str) -> VGroup:
            card = make_card(3.15, 0.92, fill=SURFACE_HEX, stroke=BORDER_HEX, radius=0.16)
            dot = Dot(card.get_left() + RIGHT * 0.36, radius=0.10, color=color)
            txt = make_label(name, size=20, color=INK_PRIMARY, weight="SEMIBOLD")
            txt.next_to(dot, RIGHT, buff=0.22)
            return VGroup(card, dot, txt)

        targets = VGroup(
            target_card("Visual cortex", C_VIDEO),
            target_card("Auditory cortex", C_AUDIO),
            target_card("Language cortex", C_TEXT),
        ).arrange(DOWN, buff=0.38).move_to(RIGHT * 4.35 + DOWN * 0.16)

        out_arrows = VGroup(
            Arrow(gray_box.get_right() + UP * 0.72, targets[0].get_left() + LEFT * 0.10, color=C_SLATE, stroke_width=2.4, tip_length=0.16),
            Arrow(gray_box.get_right(), targets[1].get_left() + LEFT * 0.10, color=C_SLATE, stroke_width=2.4, tip_length=0.16),
            Arrow(gray_box.get_right() + DOWN * 0.72, targets[2].get_left() + LEFT * 0.10, color=C_SLATE, stroke_width=2.4, tip_length=0.16),
        )

        # Strictly neutral slate pill (red is exclusively Audio)
        callout = make_pill(
            "One fixed blend for every region",
            color=INK_SECONDARY,
            fill_color=C_SLATE_FILL,
            fill_opacity=1.0,
            stroke_color=C_SLATE,
            stroke_opacity=0.95,
            font_size=18,
            pad_x=0.34,
            pad_y=0.15,
        )
        callout.to_edge(DOWN, buff=0.45)

        self.play(FadeIn(title, shift=DOWN * 0.12), FadeIn(left_tokens, shift=RIGHT * 0.14), run_time=0.75)
        self.play(
            LaggedStart(*[Create(a) for a in in_arrows], lag_ratio=0.14),
            FadeIn(bottleneck, scale=0.94),
            run_time=1.10,
        )
        self.play(
            LaggedStart(*[Create(a) for a in out_arrows], lag_ratio=0.14),
            FadeIn(targets, shift=LEFT * 0.14),
            run_time=1.10,
        )
        self.play(
            gray_box.animate.set_stroke(INK_TERTIARY, width=2.4),
            FadeIn(callout, shift=UP * 0.14),
            run_time=0.75,
        )

        self.wait_until(seg["end"] - 0.42)
        self.play(
            FadeOut(title),
            FadeOut(left_tokens),
            FadeOut(in_arrows),
            FadeOut(bottleneck),
            FadeOut(out_arrows),
            FadeOut(targets),
            FadeOut(callout),
            run_time=0.42,
        )

    # ------------------------------------------------------------------
    # ACT 3: Live Cortical Routing Circuit (Tokens -> q_p -> Brain + Pulses)
    # ------------------------------------------------------------------
    def act3_routing_math(self, seg: dict) -> None:
        title = make_label(
            "MM-BEAR: Multimodal Brain Encoding with Attention Routing",
            size=30,
            weight="BOLD",
        )
        if title.width > 12.6:
            title.scale_to_fit_width(12.6)
        title.to_edge(UP, buff=0.36)

        # Compact single-line math strip at top
        eq1 = math_img("attn_eq", height=0.58)
        eq2 = math_img("route_eq", height=0.29)
        eq3 = math_img("readout_eq", height=0.35)
        sep1 = make_label("→", size=22, color=INK_TERTIARY)
        sep2 = make_label("→", size=22, color=INK_TERTIARY)
        eq_bar = Group(eq1, sep1, eq2, sep2, eq3).arrange(RIGHT, buff=0.44)
        eq_bg = make_card(eq_bar.width + 0.90, 0.78, fill=SURFACE_HEX, stroke=BORDER_HEX, radius=0.18)
        eq_bar.move_to(eq_bg.get_center())
        eq_group = Group(eq_bg, eq_bar).next_to(title, DOWN, buff=0.18)

        # 1) LEFT COLUMN: 3 Stacked Modality Token Banks + proportional alpha bars
        modalities = [
            ("Video", C_VIDEO),
            ("Audio", C_AUDIO),
            ("Text", C_TEXT),
        ]
        bank_groups = VGroup()
        token_squares_list = []
        weight_tracks = []
        weight_fills = []
        bank_labels = []

        bar_full_w = 1.48
        for name, col in modalities:
            lbl = make_label(name, size=18, color=col, weight="SEMIBOLD")
            sq_group = VGroup(
                *[
                    RoundedRectangle(
                        width=0.42,
                        height=0.42,
                        corner_radius=0.08,
                        fill_color=col,
                        fill_opacity=0.72,
                        stroke_color=col,
                        stroke_width=1.4,
                    )
                    for _ in range(3)
                ]
            ).arrange(RIGHT, buff=0.10)

            track = RoundedRectangle(
                width=bar_full_w,
                height=0.09,
                corner_radius=0.045,
                fill_color=SURFACE_SOFT,
                fill_opacity=1.0,
                stroke_width=0,
            )
            fill = RoundedRectangle(
                width=bar_full_w * 0.34,
                height=0.09,
                corner_radius=0.045,
                fill_color=col,
                fill_opacity=0.80,
                stroke_width=0,
            )
            track.next_to(sq_group, DOWN, buff=0.11).align_to(sq_group, LEFT)
            fill.move_to(track.get_left() + RIGHT * (fill.width / 2))

            right_part = VGroup(sq_group, track, fill)
            lbl.next_to(sq_group, LEFT, buff=0.22)
            row = VGroup(lbl, right_part)

            bank_groups.add(row)
            token_squares_list.append(sq_group)
            weight_tracks.append(track)
            weight_fills.append(fill)
            bank_labels.append(lbl)

        bank_groups.arrange(DOWN, aligned_edge=RIGHT, buff=0.48)
        bank_groups.move_to(LEFT * 4.88 + DOWN * 0.62)
        bank_groups.set_z_index(8)

        # Ensure fill bars start aligned cleanly after arrange/move
        for tr, fl in zip(weight_tracks, weight_fills):
            fl.move_to(tr.get_left() + RIGHT * (fl.width / 2))

        kv_lbl = math_img("kv_label", height=0.26)
        kv_lbl.next_to(bank_groups, DOWN, buff=0.24).align_to(token_squares_list[2], ORIGIN)
        alpha_sub = make_label("Token keys & values", size=16, color=INK_TERTIARY)
        alpha_sub.next_to(kv_lbl, DOWN, buff=0.06)

        # 2) CENTER COLUMN: Parcel Query Cross-Attention Hub + Linear Readout
        q_card = make_card(3.32, 1.32, fill=SURFACE_HEX, stroke=C_QUERY, radius=0.20, stroke_width=1.8)
        q_card.move_to(LEFT * 0.45 + UP * 0.02)
        q_card.set_z_index(8)

        q_caption = make_label("Parcel query", size=16, color=INK_SECONDARY)
        q_caption.move_to(q_card.get_top() + DOWN * 0.28)
        q_caption.set_z_index(9)

        q_sym = math_img("q_p", height=0.34)
        q_badge = make_label("Parcel p", size=17.5, color=C_QUERY, weight="SEMIBOLD")
        q_inner = Group(q_sym, q_badge).arrange(RIGHT, buff=0.18).move_to(q_card.get_center() + DOWN * 0.18)
        q_inner.set_z_index(9)

        readout_card = make_card(3.32, 0.98, fill=SURFACE_HEX, stroke=BORDER_HEX, radius=0.18, stroke_width=1.6)
        readout_card.move_to(LEFT * 0.45 + DOWN * 1.74)
        readout_card.set_z_index(8)

        z_pill = RoundedRectangle(
            width=0.68, height=0.52, corner_radius=0.11,
            fill_color=C_QUERY, fill_opacity=0.20, stroke_color=C_QUERY, stroke_width=1.5,
        )
        z_txt = math_img("z_p", height=0.28).move_to(z_pill.get_center())
        z_grp = Group(z_pill, z_txt)

        lin_arrow = Arrow(
            LEFT * 0.36,
            RIGHT * 0.36,
            buff=0,
            color=INK_TERTIARY,
            stroke_width=2.2,
            tip_length=0.14,
        )
        lin_lbl = make_label("Linear", size=16, color=INK_SECONDARY).next_to(lin_arrow, UP, buff=0.08)
        lin_grp = VGroup(lin_arrow, lin_lbl)

        y_pill = RoundedRectangle(
            width=0.70, height=0.52, corner_radius=0.11,
            fill_color=SURFACE_SOFT, fill_opacity=1.0, stroke_color=BORDER_HEX, stroke_width=1.5,
        )
        y_txt = math_img("y_hat", height=0.32).move_to(y_pill.get_center())
        y_grp = Group(y_pill, y_txt)

        readout_inner = Group(z_grp, lin_grp, y_grp).arrange(RIGHT, buff=0.22).move_to(readout_card.get_center())
        readout_inner.set_z_index(9)
        readout_cap = make_label("fMRI readout", size=16, color=INK_TERTIARY).next_to(readout_card, DOWN, buff=0.16)

        down_arrow = Arrow(
            q_card.get_bottom() + DOWN * 0.05,
            readout_card.get_top() + UP * 0.05,
            buff=0,
            color=C_QUERY,
            stroke_width=2.4,
            tip_length=0.15,
        )
        down_arrow.set_z_index(8)

        # 3) RIGHT COLUMN: Live Cortex + 3-layer Beacons + Active Region Pill
        brain = crisp_img(ASSETS / "brain-poster.png", width=3.85)
        brain.move_to(RIGHT * 4.30 + DOWN * 0.44)
        brain.set_z_index(4)

        b_pts = brain_region_points(brain)
        beacons = VGroup(
            make_cortical_beacon(b_pts[0], C_VIDEO, active=False),
            make_cortical_beacon(b_pts[1], C_AUDIO, active=False),
            make_cortical_beacon(b_pts[2], C_TEXT, active=False),
        )
        beacons.set_z_index(10)

        region_pill = make_pill(
            "Cortical parcel targets",
            color=INK_SECONDARY,
            fill_color=SURFACE_HEX,
            fill_opacity=1.0,
            stroke_color=BORDER_HEX,
            stroke_opacity=1.0,
            font_size=16,
            pad_x=0.28,
            pad_y=0.12,
        )
        region_pill.move_to(RIGHT * 4.30 + DOWN * 2.55)
        region_pill.set_z_index(9)

        # 4) CURVED BEZIER ROUTING WIRES (Tokens -> q_p hub -> Cortical Beacons)
        colors = [C_VIDEO, C_AUDIO, C_TEXT]
        in_y_offsets = [UP * 0.30, ORIGIN, DOWN * 0.30]
        out_y_offsets = [UP * 0.30, ORIGIN, DOWN * 0.30]
        # Arch blue Visual path cleanly along dorsal cortical rim above yellow Language beacon
        out_bends = [(0.42, 0.26), (0.46, 0.46), (0.44, 0.44)]
        out_y_bows = [(0.95, 1.85), (-0.04, -0.04), (0.24, 0.24)]

        in_glows, in_wires = VGroup(), VGroup()
        out_glows, out_wires = VGroup(), VGroup()

        for i, col in enumerate(colors):
            p_tok = token_squares_list[i].get_right() + RIGHT * 0.08
            p_hub_l = q_card.get_left() + in_y_offsets[i]
            p_hub_r = q_card.get_right() + out_y_offsets[i]
            p_br = b_pts[i]
            b1, b2 = out_bends[i]
            yb1, yb2 = out_y_bows[i]

            ig = cubic_wire(p_tok, p_hub_l, col, stroke_width=12.0, stroke_opacity=0.0, bend=0.50)
            iw = cubic_wire(p_tok, p_hub_l, col, stroke_width=1.6, stroke_opacity=0.24, bend=0.50)
            og = cubic_wire(
                p_hub_r, p_br, col, stroke_width=12.0, stroke_opacity=0.0, bend=b1, bend2=b2, y_bow=yb1, y_bow2=yb2
            )
            ow = cubic_wire(
                p_hub_r, p_br, col, stroke_width=1.6, stroke_opacity=0.24, bend=b1, bend2=b2, y_bow=yb1, y_bow2=yb2
            )

            ig.set_z_index(5)
            iw.set_z_index(6)
            og.set_z_index(5)
            ow.set_z_index(6)

            in_glows.add(ig)
            in_wires.add(iw)
            out_glows.add(og)
            out_wires.add(ow)

        # Entrance animation (neutral circuit ready before "visual")
        self.play(
            FadeIn(title, shift=DOWN * 0.10),
            FadeIn(eq_group, shift=DOWN * 0.10),
            run_time=0.75,
        )
        self.play(
            LaggedStart(*[FadeIn(b, shift=RIGHT * 0.12) for b in bank_groups], lag_ratio=0.12),
            FadeIn(kv_lbl),
            FadeIn(alpha_sub),
            FadeIn(q_card),
            FadeIn(q_caption),
            FadeIn(q_inner),
            FadeIn(brain, scale=0.96),
            FadeIn(beacons),
            FadeIn(region_pill),
            run_time=1.25,
        )
        self.play(
            Create(in_wires),
            Create(out_wires),
            FadeIn(in_glows),
            FadeIn(out_glows),
            Create(down_arrow),
            FadeIn(readout_card),
            FadeIn(readout_inner),
            FadeIn(readout_cap),
            run_time=0.95,
        )

        # Helper: illuminate one modality route + stream glowing pulses along Bezier wires
        def activate_route(idx: int, sym_name: str, parcel_str: str, region_str: str, active_col: str) -> None:
            nonlocal q_inner, region_pill

            new_sym = math_img(sym_name, height=0.34)
            new_badge = make_label(parcel_str, size=17.5, color=active_col, weight="SEMIBOLD")
            new_inner = Group(new_sym, new_badge).arrange(RIGHT, buff=0.18).move_to(q_card.get_center() + DOWN * 0.18)
            new_inner.set_z_index(9)

            new_rpill = make_pill(
                region_str,
                color=active_col,
                fill_color=SURFACE_HEX,
                fill_opacity=1.0,
                stroke_color=active_col,
                stroke_opacity=0.90,
                font_size=16,
                pad_x=0.28,
                pad_y=0.12,
            )
            new_rpill.move_to(RIGHT * 4.30 + DOWN * 2.55)
            new_rpill.set_z_index(9)

            anims = [
                FadeOut(q_inner, shift=UP * 0.10),
                FadeIn(new_inner, shift=UP * 0.10),
                FadeOut(region_pill),
                FadeIn(new_rpill),
                q_card.animate.set_stroke(active_col, width=2.4),
                z_pill.animate.set_fill(active_col, opacity=0.32).set_stroke(active_col, width=2.0),
                down_arrow.animate.set_color(active_col),
            ]

            for j in range(3):
                is_act = j == idx
                col = colors[j]
                # Token squares + label dimming/lighting
                anims.append(
                    token_squares_list[j].animate.set_fill(col, opacity=0.96 if is_act else 0.22).set_stroke(
                        col, opacity=1.0 if is_act else 0.28
                    )
                )
                anims.append(bank_labels[j].animate.set_opacity(1.0 if is_act else 0.35))

                # Proportional alpha bar morph (anchored to left edge of track)
                target_w = bar_full_w * (0.90 if is_act else 0.13)
                target_fill = RoundedRectangle(
                    width=target_w,
                    height=0.09,
                    corner_radius=0.045,
                    fill_color=col,
                    fill_opacity=0.96 if is_act else 0.30,
                    stroke_width=0,
                )
                target_fill.move_to(weight_tracks[j].get_left() + RIGHT * (target_w / 2))
                anims.append(weight_fills[j].animate.become(target_fill))

                # Wires + glow underlays
                anims.append(
                    in_wires[j].animate.set_stroke(
                        col, width=4.6 if is_act else 1.4, opacity=0.96 if is_act else 0.16
                    )
                )
                anims.append(
                    out_wires[j].animate.set_stroke(
                        col, width=4.6 if is_act else 1.4, opacity=0.96 if is_act else 0.16
                    )
                )
                anims.append(in_glows[j].animate.set_stroke(col, width=12.0, opacity=0.18 if is_act else 0.0))
                anims.append(out_glows[j].animate.set_stroke(col, width=12.0, opacity=0.18 if is_act else 0.0))

                # 3-layer cortical beacons
                outer, mid, core = beacons[j]
                anims.append(outer.animate.set_fill(col, opacity=0.22 if is_act else 0.0))
                anims.append(
                    mid.animate.set_fill(col, opacity=0.40 if is_act else 0.05).set_stroke(
                        col, opacity=0.90 if is_act else 0.18
                    )
                )
                anims.append(core.animate.set_fill(col, opacity=1.0 if is_act else 0.30))

            self.play(*anims, run_time=0.62, rate_func=smooth)
            q_inner = new_inner
            region_pill = new_rpill

            # Stream 2 luminous signal pulses along Token -> q_p -> Cortical Beacon
            pulse_anims = []
            for _ in range(2):
                p_in = make_pulse_dot(active_col).move_to(in_wires[idx].get_start()).set_z_index(14)
                p_out = make_pulse_dot(active_col).move_to(out_wires[idx].get_start()).set_z_index(14)
                seq = Succession(
                    FadeIn(p_in, run_time=0.06),
                    MoveAlongPath(p_in, in_wires[idx], rate_func=smooth, run_time=0.42),
                    FadeOut(p_in, run_time=0.05),
                    FadeIn(p_out, run_time=0.05),
                    MoveAlongPath(p_out, out_wires[idx], rate_func=smooth, run_time=0.46),
                    FadeOut(p_out, run_time=0.08),
                )
                pulse_anims.append(seq)
            self.play(LaggedStart(*pulse_anims, lag_ratio=0.35))

        # Exact syllable-locked cues from narration manifest
        t_vis = word_time(seg, "visual", 0.48)
        t_aud = word_time(seg, "auditory", 0.63)
        t_lang = word_time(seg, "language", 0.77)
        t_lin = word_time(seg, "linear", 0.91)

        self.wait_until(t_vis - 0.18)
        activate_route(0, "q_vis", "Visual parcel", "Occipital · Visual", C_VIDEO)

        self.wait_until(t_aud - 0.18)
        activate_route(1, "q_aud", "Auditory parcel", "Superior temporal · Audio", C_AUDIO)

        self.wait_until(t_lang - 0.18)
        activate_route(2, "q_lang", "Language parcel", "Perisylvian · Language", C_TEXT)

        self.wait_until(t_lin - 0.15)
        self.play(
            readout_card.animate.set_stroke(C_QUERY, width=2.6),
            y_pill.animate.set_stroke(C_QUERY, width=2.2),
            run_time=0.55,
        )

        self.wait_until(seg["end"] - 0.42)
        self.play(
            FadeOut(title),
            FadeOut(eq_group),
            FadeOut(bank_groups),
            FadeOut(kv_lbl),
            FadeOut(alpha_sub),
            FadeOut(in_glows),
            FadeOut(in_wires),
            FadeOut(out_glows),
            FadeOut(out_wires),
            FadeOut(q_card),
            FadeOut(q_caption),
            FadeOut(q_inner),
            FadeOut(down_arrow),
            FadeOut(readout_card),
            FadeOut(readout_inner),
            FadeOut(readout_cap),
            FadeOut(brain),
            FadeOut(beacons),
            FadeOut(region_pill),
            run_time=0.42,
        )

    # ------------------------------------------------------------------
    # ACT 4: Emergent Cortical Organization (Real Panel a + Synced Row Sweep)
    # ------------------------------------------------------------------
    def act4_cortical_maps(self, seg: dict) -> None:
        title = make_label("Emergent spatial routing across the cortex", size=34, weight="BOLD")
        title.to_edge(UP, buff=0.42)

        panel_a = crisp_img(MEDIA_PANELS / "routing-panel-a.png", height=5.38)
        paper_bg = RoundedRectangle(
            width=panel_a.width + 0.40,
            height=panel_a.height + 0.34,
            corner_radius=0.22,
            fill_color=PAPER_SOFT,
            fill_opacity=1.0,
            stroke_color=BORDER_HEX,
            stroke_width=1.5,
        )
        paper_group = Group(paper_bg, panel_a).move_to(LEFT * 2.20 + DOWN * 0.30)

        def info_card(name: str, rng: str, desc: str, color: str) -> VGroup:
            card = make_card(4.68, 1.60, fill=SURFACE_HEX, stroke=BORDER_HEX, radius=0.20)
            dot = Dot(card.get_left() + RIGHT * 0.34 + UP * 0.38, radius=0.095, color=color)
            t_name = make_label(name, size=22, color=INK_PRIMARY, weight="BOLD").next_to(dot, RIGHT, buff=0.16)
            t_rng = make_label(rng, size=16, color=color, weight="SEMIBOLD").move_to(
                card.get_right() + LEFT * 0.62 + UP * 0.38
            )
            t_desc = make_label(desc, size=17, color=INK_SECONDARY)
            t_desc.align_to(dot, LEFT).shift(DOWN * 0.22)
            return VGroup(card, dot, t_name, t_rng, t_desc)

        c_vid = info_card("Video", "±41%", "Occipital and ventral/dorsal\nvisual cortex", C_VIDEO)
        c_aud = info_card("Audio", "±21%", "Bilateral superior temporal\nand auditory cortex", C_AUDIO)
        c_txt = info_card("Text", "±34%", "Fronto-temporo-parietal\nlanguage & association areas", C_TEXT)
        cards = VGroup(c_vid, c_aud, c_txt).arrange(DOWN, buff=0.26).move_to(RIGHT * 4.18 + DOWN * 0.30)

        row_h = panel_a.height / 3.02
        row_w = panel_a.width + 0.14
        row_ys = [
            panel_a.get_top()[1] - row_h * 0.5,
            panel_a.get_center()[1],
            panel_a.get_bottom()[1] + row_h * 0.5,
        ]
        row_box = RoundedRectangle(
            width=row_w,
            height=row_h,
            corner_radius=0.14,
            fill_color=C_VIDEO,
            fill_opacity=0.08,
            stroke_color=C_VIDEO,
            stroke_width=3.2,
        ).move_to([panel_a.get_center()[0], row_ys[0], 0])

        self.play(
            FadeIn(title, shift=DOWN * 0.10),
            FadeIn(paper_group, scale=0.97),
            FadeIn(cards, shift=LEFT * 0.14),
            run_time=0.85,
        )

        t_vid = word_time(seg, "video", 0.38)
        t_aud = word_time(seg, "audio", 0.60)
        t_txt = word_time(seg, "text", 0.78)

        self.wait_until(t_vid - 0.15)
        self.play(FadeIn(row_box), c_vid[0].animate.set_stroke(C_VIDEO, width=2.4), run_time=0.65)

        self.wait_until(t_aud - 0.15)
        self.play(
            row_box.animate.move_to([panel_a.get_center()[0], row_ys[1], 0])
            .set_stroke(C_AUDIO, width=3.2)
            .set_fill(C_AUDIO, opacity=0.08),
            c_vid[0].animate.set_stroke(BORDER_HEX, width=1.5),
            c_aud[0].animate.set_stroke(C_AUDIO, width=2.4),
            run_time=0.70,
        )

        self.wait_until(t_txt - 0.15)
        self.play(
            row_box.animate.move_to([panel_a.get_center()[0], row_ys[2], 0])
            .set_stroke(C_TEXT, width=3.2)
            .set_fill(C_TEXT, opacity=0.08),
            c_aud[0].animate.set_stroke(BORDER_HEX, width=1.5),
            c_txt[0].animate.set_stroke(C_TEXT, width=2.4),
            run_time=0.70,
        )

        self.wait_until(seg["end"] - 0.42)
        self.play(FadeOut(title), FadeOut(paper_group), FadeOut(row_box), FadeOut(cards), run_time=0.42)

    # ------------------------------------------------------------------
    # ACT 5: Consistent Routing Across All Conditions (Real Panel b)
    # ------------------------------------------------------------------
    def act5_consistency(self, seg: dict) -> None:
        title = make_label("Consistent routing across conditions", size=34, weight="BOLD")
        title.to_edge(UP, buff=0.42)

        panel_b = crisp_img(MEDIA_PANELS / "routing-panel-b.png", height=5.35)
        paper_bg = RoundedRectangle(
            width=panel_b.width + 0.42,
            height=panel_b.height + 0.34,
            corner_radius=0.22,
            fill_color=PAPER_SOFT,
            fill_opacity=1.0,
            stroke_color=BORDER_HEX,
            stroke_width=1.5,
        )
        paper_group = Group(paper_bg, panel_b).move_to(LEFT * 3.05 + DOWN * 0.30)

        # Panel b column highlight box (Readout -> Subject -> Backbone)
        col_w = panel_b.width * 0.255
        col_h = panel_b.height * 0.84
        col_y = panel_b.get_top()[1] - panel_b.height * 0.455
        col_xs = [
            panel_b.get_left()[0] + panel_b.width * 0.305,
            panel_b.get_left()[0] + panel_b.width * 0.575,
            panel_b.get_left()[0] + panel_b.width * 0.855,
        ]
        col_box = RoundedRectangle(
            width=col_w,
            height=col_h,
            corner_radius=0.12,
            fill_color=C_QUERY,
            fill_opacity=0.09,
            stroke_color=C_QUERY,
            stroke_width=2.8,
        ).move_to([col_xs[0], col_y, 0])

        # Single unified Apple summary card on right (generous internal margins)
        card_w, card_h = 5.88, 5.35
        summary_card = make_card(card_w, card_h, fill=SURFACE_HEX, stroke=BORDER_HEX, radius=0.22)
        summary_card.move_to(RIGHT * 3.45 + DOWN * 0.30)

        pill = make_pill("SPATIAL CONSISTENCY", C_QUERY, fill_opacity=0.16, font_size=16, pad_x=0.24, pad_y=0.10)
        pill.move_to(summary_card.get_top() + DOWN * 0.50).align_to(summary_card.get_left() + RIGHT * 0.34, LEFT)

        heading = make_label("Consistent across all conditions", size=20, color=INK_PRIMARY, weight="BOLD")
        heading.next_to(pill, DOWN, buff=0.22).align_to(pill, LEFT)

        row_specs = [
            ("Readout resolutions", "Consistent across readout scales"),
            ("Individual subjects", "Preserved across brains"),
            ("Pretrained backbones", "Positively correlated across models"),
        ]
        rows = VGroup()
        row_bgs = []
        dividers = VGroup()
        row_y_top = heading.get_bottom()[1] - 0.34
        row_step = 1.18

        for i, (r_head, r_body) in enumerate(row_specs):
            cy = row_y_top - i * row_step - 0.42
            r_bg = RoundedRectangle(
                width=card_w - 0.38,
                height=0.98,
                corner_radius=0.14,
                fill_color=SURFACE_SOFT,
                fill_opacity=0.0,
                stroke_color=C_QUERY,
                stroke_width=1.6,
                stroke_opacity=0.0,
            ).move_to([summary_card.get_center()[0], cy, 0])
            accent = RoundedRectangle(
                width=0.07,
                height=0.56,
                corner_radius=0.035,
                fill_color=C_QUERY,
                fill_opacity=0.35,
                stroke_width=0,
            ).move_to([r_bg.get_left()[0] + 0.18, cy, 0])
            rh = make_label(r_head, size=18.5, color=INK_PRIMARY, weight="BOLD")
            rb = make_label(r_body, size=16, color=INK_SECONDARY)
            txt_grp = VGroup(rh, rb).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            txt_grp.next_to(accent, RIGHT, buff=0.20)
            rows.add(VGroup(r_bg, accent, txt_grp))
            row_bgs.append((r_bg, accent))

            if i < 2:
                div = Line(
                    [summary_card.get_left()[0] + 0.34, cy - row_step / 2, 0],
                    [summary_card.get_right()[0] - 0.34, cy - row_step / 2, 0],
                    color=DIVIDER_HEX,
                    stroke_width=1.2,
                )
                dividers.add(div)

        right_card = VGroup(summary_card, pill, heading, dividers, rows)

        self.play(
            FadeIn(title, shift=DOWN * 0.10),
            FadeIn(paper_group, scale=0.97),
            FadeIn(right_card, shift=LEFT * 0.14),
            run_time=0.80,
        )

        def highlight_row(idx: int) -> list:
            anims = []
            for j, (r_bg, accent) in enumerate(row_bgs):
                act = j == idx
                anims.append(
                    r_bg.animate.set_fill(SURFACE_SOFT, opacity=0.85 if act else 0.0).set_stroke(
                        C_QUERY, opacity=0.85 if act else 0.0
                    )
                )
                anims.append(accent.animate.set_fill(C_QUERY, opacity=1.0 if act else 0.30))
            return anims

        t_read = word_time(seg, "readout", 0.42)
        t_subj = word_time(seg, "subjects", 0.58)
        t_back = word_time(seg, "pretrained", 0.82)

        self.wait_until(t_read - 0.15)
        self.play(FadeIn(col_box), *highlight_row(0), run_time=0.55)

        self.wait_until(t_subj - 0.15)
        self.play(col_box.animate.move_to([col_xs[1], col_y, 0]), *highlight_row(1), run_time=0.55)

        self.wait_until(t_back - 0.15)
        self.play(col_box.animate.move_to([col_xs[2], col_y, 0]), *highlight_row(2), run_time=0.55)

        self.wait_until(seg["end"] - 0.42)
        self.play(FadeOut(title), FadeOut(paper_group), FadeOut(col_box), FadeOut(right_card), run_time=0.42)

    # ------------------------------------------------------------------
    # ACT 6: Dynamic 16-Frame Cinema Attention Player (video_347_0..15)
    # ------------------------------------------------------------------
    def act6_stimulus(self, seg: dict) -> None:
        title = make_label("Projecting attention back into the movie", size=34, weight="BOLD")
        title.to_edge(UP, buff=0.36)

        hero_w = 10.6
        hero_center = UP * 0.22

        frames = [
            crisp_img(ASSETS / "attn_map" / f"video_347_{i}.png", width=hero_w).move_to(hero_center)
            for i in range(16)
        ]
        for f in frames:
            f.set_z_index(2)

        hero_h = frames[0].height
        bezel = RoundedRectangle(
            width=hero_w + 0.18,
            height=hero_h + 0.18,
            corner_radius=0.18,
            fill_color="#141821",
            fill_opacity=1.0,
            stroke_color=BORDER_HEX,
            stroke_width=1.6,
        ).move_to(hero_center)
        bezel.set_z_index(1)

        # Clean top-left and top-right cinema overlay badges
        left_tag = make_pill(
            "Held-out movie · Attention overlay",
            color=INK_PRIMARY,
            fill_color="#0A0C10",
            fill_opacity=0.80,
            stroke_color=BORDER_HEX,
            stroke_opacity=0.90,
            font_size=16,
            pad_x=0.22,
            pad_y=0.10,
        )
        left_tag.move_to(frames[0].get_corner(UP + LEFT) + RIGHT * (left_tag.width / 2 + 0.22) + DOWN * 0.34)
        left_tag.set_z_index(10)

        def make_frame_badge(idx: int) -> VGroup:
            b = make_pill(
                f"Frame {idx + 1:02d} / 16",
                color=INK_PRIMARY,
                fill_color="#0A0C10",
                fill_opacity=0.80,
                stroke_color=BORDER_HEX,
                stroke_opacity=0.90,
                font_size=16,
                pad_x=0.22,
                pad_y=0.10,
            )
            b.move_to(frames[0].get_corner(UP + RIGHT) + LEFT * (b.width / 2 + 0.22) + DOWN * 0.34)
            b.set_z_index(10)
            return b

        frame_badge = make_frame_badge(0)

        # Determinate Apple timeline scrubber directly below cinema viewport
        scrubber_y = bezel.get_bottom()[1] - 0.36
        track = RoundedRectangle(
            width=hero_w,
            height=0.08,
            corner_radius=0.04,
            fill_color=BORDER_HEX,
            fill_opacity=1.0,
            stroke_width=0,
        ).move_to([0, scrubber_y, 0])
        track.set_z_index(4)

        ticks = VGroup(
            *[
                Line(
                    [track.get_left()[0] + (i / 15.0) * hero_w, scrubber_y - 0.08, 0],
                    [track.get_left()[0] + (i / 15.0) * hero_w, scrubber_y + 0.08, 0],
                    color="#455066",
                    stroke_width=1.4,
                )
                for i in range(16)
            ]
        )
        ticks.set_z_index(3)

        progress = ValueTracker(0.0)

        def _make_prog_fill():
            val = max(0.008, progress.get_value())
            w = hero_w * val
            r = RoundedRectangle(
                width=w,
                height=0.08,
                corner_radius=0.04,
                fill_color=C_QUERY,
                fill_opacity=1.0,
                stroke_width=0,
            )
            r.move_to([track.get_left()[0] + w / 2, scrubber_y, 0])
            r.set_z_index(5)
            return r

        def _make_playhead():
            x = track.get_left()[0] + hero_w * progress.get_value()
            c = Circle(
                radius=0.115,
                fill_color=INK_PRIMARY,
                fill_opacity=1.0,
                stroke_color=BG_HEX,
                stroke_width=2.4,
            ).move_to([x, scrubber_y, 0])
            c.set_z_index(8)
            return c

        prog_fill = always_redraw(_make_prog_fill)
        playhead = always_redraw(_make_playhead)

        t_left = make_label("Frame 01", size=16, color=INK_SECONDARY).next_to(track, DOWN, buff=0.16).align_to(track, LEFT)
        t_right = make_label("Frame 16", size=16, color=INK_SECONDARY).next_to(track, DOWN, buff=0.16).align_to(track, RIGHT)

        # Smooth continuous Viridis colorbar legend
        vbar = crisp_img(MATH_DIR / "viridis_bar.png", width=2.8, height=0.16)
        v_lo = make_label("Low attention", size=16, color=INK_SECONDARY).next_to(vbar, LEFT, buff=0.22)
        v_hi = make_label("High attention", size=16, color=INK_SECONDARY).next_to(vbar, RIGHT, buff=0.22)
        legend = Group(v_lo, vbar, v_hi).to_edge(DOWN, buff=0.34)

        self.play(
            FadeIn(title, shift=DOWN * 0.10),
            FadeIn(bezel),
            FadeIn(frames[0]),
            FadeIn(left_tag),
            FadeIn(frame_badge),
            FadeIn(ticks),
            FadeIn(track),
            FadeIn(prog_fill),
            FadeIn(playhead),
            FadeIn(t_left),
            FadeIn(t_right),
            FadeIn(legend),
            run_time=0.65,
        )

        # Step crisply through all 16 consecutive frames while playhead glides smoothly
        available = max(3.0, (seg["end"] - 0.55) - self.renderer.time)
        step_dt = available / 15.0

        current_frame = frames[0]
        for i in range(1, 16):
            new_frame = frames[i]
            new_badge = make_frame_badge(i)
            self.add(new_frame, new_badge)
            self.remove(current_frame, frame_badge)
            current_frame = new_frame
            frame_badge = new_badge
            self.play(
                progress.animate.set_value(i / 15.0),
                run_time=step_dt,
                rate_func=linear,
            )

        self.wait_until(seg["end"] - 0.42)
        self.play(
            FadeOut(title),
            FadeOut(bezel),
            FadeOut(current_frame),
            FadeOut(left_tag),
            FadeOut(frame_badge),
            FadeOut(ticks),
            FadeOut(track),
            FadeOut(prog_fill),
            FadeOut(playhead),
            FadeOut(t_left),
            FadeOut(t_right),
            FadeOut(legend),
            run_time=0.42,
        )

    # ------------------------------------------------------------------
    # Shared Title / Closing Card (also used as Frame 0 video preview)
    # ------------------------------------------------------------------
    def build_title_card(self, show_acronym: bool = True):
        logo = crisp_img(ASSETS / "logo" / "BEAR_logo.png", width=1.45)

        if show_acronym:
            logo.move_to(UP * 1.92)
            name = make_label("MM-BEAR", size=52, color=INK_PRIMARY, weight="BOLD").next_to(logo, DOWN, buff=0.26)
            subtitle = make_label(
                "Attention-Based Routing for Interpretable Multimodal Brain Encoding",
                size=22,
                color=INK_SECONDARY,
            ).next_to(name, DOWN, buff=0.20)
            heading_anchor = subtitle
            top_items = (logo, name, subtitle)
        else:
            logo.move_to(UP * 2.02)
            line1 = make_label("Attention-Based Routing for", size=36, color=INK_PRIMARY, weight="BOLD")
            line2 = make_label("Interpretable Multimodal Brain Encoding", size=36, color=INK_PRIMARY, weight="BOLD")
            paper_title = VGroup(line1, line2).arrange(DOWN, buff=0.14).next_to(logo, DOWN, buff=0.34)
            heading_anchor = paper_title
            top_items = (logo, paper_title)

        authors1 = make_label("Pinyuan Feng · Ethan Hwang · Richard Antonello", size=18, color=INK_PRIMARY)
        authors2 = make_label("Nikolaus Kriegeskorte · Hossein Adeli", size=18, color=INK_PRIMARY)
        affil = make_label("Zuckerman Mind Brain Behavior Institute, Columbia University", size=16, color=INK_TERTIARY)
        credits = VGroup(authors1, authors2, affil).arrange(DOWN, buff=0.10).next_to(heading_anchor, DOWN, buff=0.44)

        venue_pill = make_pill(
            "NeurIPS 2026",
            color=INK_PRIMARY,
            fill_color=SURFACE_HEX,
            fill_opacity=1.0,
            stroke_color=BORDER_HEX,
            stroke_opacity=1.0,
            font_size=16,
        ).next_to(credits, DOWN, buff=0.42)
        venue_pill.set_x(0.0)

        return (*top_items, credits, venue_pill)

    # ------------------------------------------------------------------
    # ACT 7: Quiet Apple Closing Card (Centered NeurIPS 2026 pill)
    # ------------------------------------------------------------------
    def act7_outro(self, seg: dict, total_duration: float) -> None:
        logo, name, subtitle, credits, venue_pill = self.build_title_card(show_acronym=True)

        self.play(FadeIn(logo, scale=0.92), FadeIn(name, shift=UP * 0.10), run_time=0.75)
        self.play(FadeIn(subtitle, shift=UP * 0.08), FadeIn(credits), FadeIn(venue_pill, shift=UP * 0.08), run_time=0.80)
        self.wait_until(total_duration)
