# AGENT.md

Guide for AI coding agents and contributors working on the **MM-BEAR** project website.

## Project Overview

- **Paper:** *Attention-Based Routing for Interpretable Multimodal Brain Encoding* (**MM-BEAR**)
- **Authors (keep exact order):**
  - Row 1: Pinyuan Feng · Ethan Hwang · Richard Antonello
  - Row 2: Nikolaus Kriegeskorte · Hossein Adeli
- **Affiliation:** Zuckerman Mind Brain Behavior Institute, Columbia University (Visual Inference Lab)
- **Links:**
  - Preprint (alphaXiv): `https://www.alphaxiv.org/abs/2611.attention-routing-multimodal-brain-encoding`
  - GitHub: `https://github.com/kriegeskorte-lab/multimodal_brain_encoder`
  - Related work: `https://kriegeskorte-lab.github.io/NeuroAdapter-Web/`
- **Stack:** Zero-build static site (`index.html`, `style.css`, `script.js`). No bundler, no frameworks, no external font CDNs required.

## Repository Structure

```text
MM-BEAR-Web/
├── index.html          # Semantic HTML for all sections, architecture figure, and placeholders
├── style.css           # Apple HIG token system, light/dark modes, responsive layout, a11y overrides
├── script.js           # Reduced-motion brain swap, BibTeX copy, and active nav tracking
├── assets/
│   ├── logo/
│   │   ├── BEAR_logo.png         # Tightly cropped 512x512 RGBA circular paw-brain emblem (navbar + high-res icon)
│   │   ├── favicon.png           # 64x64 browser favicon
│   │   └── apple-touch-icon.png  # 180x180 opaque-white iOS Home Screen icon
│   ├── brain-poster.png          # Static fallback for prefers-reduced-motion
│   ├── brain-rotation.webp     # Hero 3D rotating Schaefer-1000 inferno cortex
│   ├── brain-rotation.gif      # GIF fallback/export
│   ├── model_architecture.pdf    # Source vector architecture figure
│   ├── model_architecture.png    # High-res (150 DPI) PNG rendered from model_architecture.pdf
│   ├── routing_preferences.pdf   # Source vector routing preferences figure (Panels a & b)
│   ├── routing_preferences.png   # High-res (110 DPI) PNG rendered from routing_preferences.pdf
│   ├── attn_map/                 # Stimulus-space attention overlay frames (video_{id}_{frame_id}.png)
│   └── stimuli/
│       └── clip_01.mp4..08.mp4 # 8 individual 300x300 clips split from the 2x4 friends_mashup.mp4 grid
└── mybrain/            # Python scripts (nilearn/matplotlib/nibabel) to render 3D brain visuals
    ├── render_schaefer_inferno.py   # Generates hero Schaefer-1000 inferno rotation assets
    ├── plot_brain_3d.py             # Multi-view glass cortex ROI PNG renderer
    └── README.md                    # Usage instructions (conda env: tribev2)
```

## Design Principles & Author Preferences

This site follows **Apple Human Interface Guidelines (HIG)** adapted for an academic research page. Follow these rules on every edit:

### Visual & Layout Rules
- **Neutral canvas, warm cortical focus:** Keep primary backgrounds neutral (`#fbfbfd` / `#f5f5f7` light; `#0b0c0f` / `#12141a` dark) so the warm inferno cortical mesh and scientific figures stand out without clashing.
- **Automatic dark mode only:** Driven via `@media (prefers-color-scheme: dark)`. Do not add a manual theme toggle button.
- **Liquid Glass discipline:** Apply `backdrop-filter` translucency **only** on the floating navigation bar (`.nav-shell`). Never put glass/blur on content cards or containers. Keep opaque fallbacks for `prefers-reduced-transparency: reduce` and `prefers-contrast: more`.
- **Contrast floor:** Maintain **WCAG AA (`>= 4.5:1`)** across all light, dark, hover, and tinted-badge combinations.
- **Typography:** System Apple sans stack (`-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", ...`), `17px` body, `SF Mono` for BibTeX and specs. Keep `.hero h1` compact (`clamp(28px, 3.1vw, 40px)`).

### Explicit Hero & Navigation Decisions (Do Not Undo Unless Asked)
1. **Navigation bar:** Brand (`MM-BEAR`) on the left + section links (`Overview`, `Architecture`, `Results`, `Visualization`, `Cite us`) on the right. Do **not** add a trailing `Paper` CTA button in the navbar.
2. **Hero header:** No top affiliation/venue pill above the `<h1>`.
3. **Hero authors:** Always 2 rows — 3 authors on row 1, 2 authors on row 2 (`.authors-row`).
4. **Hero buttons:** 6 equal-width capsule buttons in a **2 × 3 grid** (`.button-group`, reflows to 3 × 2 below `520px`), all styled uniformly as `.btn-secondary` (no highlighted primary button), in this exact order with official platform logos where available:
   1. `Preprint` (alphaXiv)
   2. `OpenReview` (OpenReview crimson `OR` mark)
   3. `Poster`
   4. `GitHub` (official Octocat SVG)
   5. `HuggingFace` (Hugging Face logo SVG)
   6. `Cite us` (jumps to `#citation`)
5. **Hero brain visual:** Floats directly on the page canvas with **no background box/gradient**, **no border**, **no caption text**, and **no pause/play overlay button**. Still keep `prefers-reduced-motion` fallback to `assets/brain-poster.png` in `script.js`.

### Writing & Anti-AI-Slop Rules
- **No em-dashes (`—`)** anywhere in prose, metadata, or JS copy. Use periods, commas, or colons.
- **No AI landing-page clichés:** Avoid italic-ending poetic `<h2>` formulas (`One experience, <em>many routes.</em>`), uppercase tracked eyebrows over every heading, slogan ribbons, or raw Unicode dingbats (`✳`, `◫`, `◉`, `▧`). Use clean inline SVGs.
- **Scientific accuracy:** Never invent benchmark numbers, correlation scores, or unsupported claims. Always preserve the interpretation note stating that attention weights describe internal routing and do not by themselves establish predictive importance or biological mechanisms.

## Pending Placeholders to Replace

### Links in `index.html`
- `#openreview` → OpenReview forum URL
- `#poster` → `assets/poster.pdf` or hosted poster URL
- `#huggingface` → Hugging Face model/dataset/space URL

### Media Slots in `index.html`
Each slot has an HTML comment showing the exact replacement tag:
- `16:10` → `assets/fig-prediction.png` (In-Distribution & OOD Encoding Scores)
- `16:10` → `assets/fig-routing-maps.png` (Cortical Routing & Functional Networks)
- `21:9` → `assets/fig-ablations.png` (Optional: Parameter Efficiency, Spatial Resolution & Ablations)
- `16:9` → `assets/stimulus-attention.mp4` (+ optional `assets/stimulus-poster.png`) inside `.video-stage`

## Local Preview & Verification

Run a local static server from the repo root:
```bash
python3 -m http.server 8000
```

Before committing changes, verify:
```bash
# 1. JavaScript syntax
node --check script.js

# 2. Ensure no em-dashes crept into copy
grep -rn "—" index.html script.js || echo "Clean"
```
Also verify light mode, dark mode (`prefers-color-scheme: dark`), `prefers-reduced-motion: reduce`, and narrow mobile (`<= 520px`) widths whenever layout or color tokens change.
