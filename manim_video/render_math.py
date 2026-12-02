#!/usr/bin/env python3
"""Render crisp LaTeX-style mathematical equations to tightly-cropped transparent PNGs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent / "math_png"

FORMULAS = {
    "attn_eq": (r"$\alpha_p = \mathrm{softmax}\!\left(\frac{q_p K^\top}{\sqrt{d}}\right)$", "#F5F5F7", 44),
    "route_eq": (r"$z_p = \alpha_p V$", "#F5F5F7", 44),
    "readout_eq": (r"$\hat{y}_p = w_p^\top z_p + b_p$", "#F5F5F7", 44),
    "q_p": (r"$q_p$", "#45D9C8", 48),
    "q_vis": (r"$q_{\mathrm{vis}}$", "#52A8FF", 48),
    "q_aud": (r"$q_{\mathrm{aud}}$", "#F46B5E", 48),
    "q_lang": (r"$q_{\mathrm{lang}}$", "#F5BE41", 48),
    "kv_label": (r"$K,\,V$", "#B4BCC9", 40),
    "z_p": (r"$z_p$", "#F5F5F7", 44),
    "y_hat": (r"$\hat{y}_p$", "#F5F5F7", 44),
    "alpha_p": (r"$\alpha_p$", "#F5F5F7", 42),
}


def render_viridis_bar() -> None:
    """Render a smooth high-DPI rounded Viridis colorbar PNG for Act 6."""
    from PIL import ImageDraw

    w, h = 640, 40
    cmap = plt.get_cmap("viridis")
    grad = np.linspace(0.0, 1.0, w)
    rgba = (cmap(grad) * 255).astype(np.uint8)
    arr = np.tile(rgba[None, :, :], (h, 1, 1))
    im = Image.fromarray(arr, mode="RGBA")

    # Apply smooth pill rounded-corner alpha mask
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), (w - 1, h - 1)], radius=h // 2, fill=255)
    im.putalpha(mask)
    im.save(OUT_DIR / "viridis_bar.png")


def render_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["font.family"] = "STIXGeneral"

    for name, (tex, color, fontsize) in FORMULAS.items():
        fig = plt.figure(figsize=(8, 2), dpi=300)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.text(0.5, 0.5, tex, fontsize=fontsize, color=color, ha="center", va="center")
        out = OUT_DIR / f"{name}.png"
        fig.savefig(out, dpi=300, transparent=True)
        plt.close(fig)

        # Tightly trim transparent border to exact glyph ink + 8px padding
        im = Image.open(out).convert("RGBA")
        arr = np.array(im)
        ys, xs = np.where(arr[:, :, 3] > 8)
        pad = 8
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
        y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
        im.crop((x0, y0, x1, y1)).save(out)
    render_viridis_bar()
    print(f"Rendered & tightly cropped {len(FORMULAS)} math PNGs + viridis_bar.png into {OUT_DIR}")


if __name__ == "__main__":
    render_all()
