# AGENTS.md

Guide for AI coding agents and contributors working on the **MM-BEAR** project website and 60-second Manim explainer video.

## Project Overview

- **Paper:** *Attention-Based Routing for Interpretable Multimodal Brain Encoding* (**MM-BEAR**)
- **Venue:** NeurIPS 2026
- **Authors (keep exact order):**
  - Row 1: Pinyuan Feng · Ethan Hwang · Richard Antonello
  - Row 2: Nikolaus Kriegeskorte · Hossein Adeli
- **Affiliation:** Zuckerman Mind Brain Behavior Institute, Columbia University (Visual Inference Lab)
- **Links:**
  - Preprint (alphaXiv): `https://www.alphaxiv.org/abs/2611.attention-routing-multimodal-brain-encoding`
  - OpenReview: `https://openreview.net/forum?id=SWM0cCjlXg`
  - GitHub: `https://github.com/kriegeskorte-lab/multimodal_brain_encoder`
  - Related work: `https://kriegeskorte-lab.github.io/NeuroAdapter-Web/`
- **Website Stack:** Zero-build static site (`index.html`, `style.css`, `script.js`). No bundler, no frameworks, no external font CDNs required.

## Repository Structure

```text
MM-BEAR-Web/
├── AGENTS.md           # Contributor and AI-agent guidelines
├── index.html          # Semantic HTML for all sections, architecture/results figures, and stimulus gallery
├── style.css           # Apple HIG token system, light/dark modes, responsive iPhone/iPad layout, a11y overrides
├── script.js           # Reduced-motion brain swap, mobile video playback helpers, attention gallery, BibTeX copy, nav tracking
├── assets/
│   ├── logo/
│   │   ├── BEAR_logo.png         # Tightly cropped 512x512 RGBA circular paw-brain emblem (navbar + video card)
│   │   ├── favicon.png           # 64x64 browser favicon
│   │   └── apple-touch-icon.png  # 180x180 opaque-white iOS Home Screen icon
│   ├── brain-poster.png          # Static fallback for prefers-reduced-motion (and Manim cortical routing target)
│   ├── brain-rotation.webp       # Hero 3D rotating Schaefer-1000 inferno cortex
│   ├── brain-rotation.gif        # GIF fallback/export
│   ├── model_architecture.pdf    # Source vector architecture figure
│   ├── model_architecture.png    # High-res (150 DPI) PNG rendered from model_architecture.pdf
│   ├── routing_preferences.pdf   # Source vector routing preferences figure (Panels a & b)
│   ├── routing_preferences.png   # High-res (110 DPI) PNG rendered from routing_preferences.pdf
│   ├── attn_map/                 # 10-clip stimulus-space attention overlay frames (video_{id}_{frame_id}.png; video_347 has 16 frames 0..15)
│   ├── stimuli/
│   │   └── clip_01.mp4..08.mp4   # 8 individual 300x300 stimulus clips + clip_01..08.jpg posters (mobile Safari safe)
│   ├── mm-bear-3b1b-web.mp4      # 60s narrated Full HD (1920x1080, 30 fps, Apple AAC 192 kbps) Manim explainer
│   ├── mm-bear-3b1b-linkedin.mp4 # 60s narrated compact (1280x720, 30 fps, Apple AAC 128 kbps + mov_text captions) for LinkedIn & X
│   ├── mm-bear-narration.mp3     # Master neural narration audio track (local Kokoro-82M am_puck, -14 LUFS)
│   ├── mm-bear-transcript.txt    # Timestamped readable transcript
│   ├── mm-bear-subtitles.srt     # SubRip subtitles (for LinkedIn / X / YouTube upload)
│   └── mm-bear-subtitles.vtt     # WebVTT subtitles (for HTML5 <track>)
├── manim_video/                  # Self-contained 3Blue1Brown-style Manim + local Kokoro-82M TTS pipeline (conda env: tony)
│   ├── narration.py              # 7-segment local Kokoro-82M synthesis (am_puck), -14 LUFS loudness norm, SRT/VTT/transcript export
│   ├── render_math.py            # Tightly alpha-cropped STIX mathtext PNGs (no system LaTeX needed) + Viridis colorbar
│   ├── mm_bear_manim.py          # 60s 7-act Manim scene (MMBearExplainer)
│   ├── panels/                   # Cropped Panel (a) and Panel (b) PNGs from routing_preferences.png
│   ├── math_png/                 # Generated equation & symbol PNGs + viridis_bar.png
│   ├── clip01_frames/            # Extracted 15 fps frames from assets/stimuli/clip_01.mp4 for dynamic Act 1
│   ├── audio/                    # manifest.json (tracked); per-segment WAV/MP3 caches (gitignored)
│   └── media/                    # Manim render cache (gitignored)
└── mybrain/                      # Python scripts (nilearn/matplotlib/nibabel) to render 3D brain visuals
    ├── render_schaefer_inferno.py # Generates hero Schaefer-1000 inferno rotation assets
    ├── plot_brain_3d.py          # Multi-view glass cortex ROI PNG renderer
    └── README.md                 # Usage instructions (conda env: tribev2)
```

## Design Principles & Author Preferences

Both the website and the explainer video follow **Apple Human Interface Guidelines (HIG)** adapted for an academic research presentation. Follow these rules on every edit:

### Visual & Layout Rules (Website)
- **Neutral canvas, warm cortical focus:** Keep primary backgrounds neutral (`#fbfbfd` / `#f5f5f7` light; `#0b0c0f` / `#12141a` dark) so the warm inferno cortical mesh and scientific figures stand out without clashing.
- **Automatic dark mode only:** Driven via `@media (prefers-color-scheme: dark)`. Do not add a manual theme toggle button.
- **Liquid Glass discipline:** Apply `backdrop-filter` translucency **only** on the floating navigation bar (`.nav-shell`). Never put glass/blur on content cards or containers. Keep opaque fallbacks for `prefers-reduced-transparency: reduce` and `prefers-contrast: more`.
- **Contrast floor:** Maintain **WCAG AA (`>= 4.5:1`)** across all light, dark, hover, and tinted-badge combinations.
- **Typography:** System Apple sans stack (`-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", ...`), `17px` body, `SF Mono` for BibTeX and specs. Keep `.hero h1` compact (`clamp(28px, 3.1vw, 40px)`).
- **Mobile Safari video playback:** Stimulus `<video>` elements must include `autoplay muted loop playsinline`, explicit `poster="assets/stimuli/clip_XX.jpg"`, and `script.js` IntersectionObserver playback triggers so clips load reliably on iPhone/iPad.

### Explicit Hero & Navigation Decisions (Do Not Undo Unless Asked)
1. **Navigation bar:** Brand (`MM-BEAR`) on the left + section links (`Overview`, `Architecture`, `Results`, `Visualization`, `Cite us`) on the right. Do **not** add a trailing `Paper` CTA button in the navbar.
2. **Hero header:** No top affiliation/venue pill above the `<h1>`.
3. **Hero authors:** Always 2 rows: 3 authors on row 1, 2 authors on row 2 (`.authors-row`).
4. **Hero buttons:** 6 equal-width capsule buttons in a **2 x 3 grid** (`.button-group`, reflows to 3 x 2 below `520px`), all styled uniformly as `.btn-secondary` (no highlighted primary button), in this exact order with official platform logos where available:
   1. `Preprint` (alphaXiv)
   2. `OpenReview` (OpenReview crimson `OR` mark)
   3. `Poster`
   4. `GitHub` (official Octocat SVG)
   5. `HuggingFace` (Hugging Face logo SVG)
   6. `Cite us` (jumps to `#citation`)
5. **Hero brain visual:** Floats directly on the page canvas with **no background box/gradient**, **no border**, **no caption text**, and **no pause/play overlay button**. Keep `prefers-reduced-motion` fallback to `assets/brain-poster.png` in `script.js`.

### Writing & Scientific Accuracy Rules
- **No em-dashes (`—`)** anywhere in prose, metadata, narration, transcripts, subtitles, or JS copy. Use periods, commas, or colons.
- **No AI landing-page clichés:** Avoid italic-ending poetic `<h2>` formulas (`One experience, <em>many routes.</em>`), uppercase tracked eyebrows over every heading, slogan ribbons, or raw Unicode dingbats (`✳`, `◫`, `◉`, `▧`). Use clean inline SVGs.
- **Scientific precision:** Never invent benchmark numbers, correlation scores, or unsupported claims.
  - Always preserve the website interpretation note stating that attention weights describe internal routing and do not by themselves establish predictive importance or biological mechanisms.
  - For Panel (b) spatial consistency, state that parcel-wise routing maps are **reproducible across readout resolutions and subjects, and positively correlated across pretrained backbones** (never describe them as "encoder-dependent").
  - Include the bias term in the linear readout equation: $\hat{y}_p = w_p^\top z_p + b_p$.
  - For stimulus-space attention (`assets/attn_map/`), label the temporal axis by **frame index** (`Frame 01` to `Frame 16`), not seconds.

## 60-Second Manim Explainer Pipeline (`manim_video/`)

The video summarizes the paper from first principles in a calm 3Blue1Brown + Apple HIG dark slate style (`#0D1017`), intentionally distinct from the website layout.

### Key Editorial & Visual Conventions
- **Opening preview freeze (0.0s to 1.0s):** Frozen 1.0s opening title card (BEAR emblem, two-line paper title without the `MM-BEAR` acronym before introduction, 2-row authors, Columbia Zuckerman affiliation, and single centered `NeurIPS 2026` pill) with `-g 30` keyframes so X (Twitter), LinkedIn, and browsers reliably extract the title thumbnail instead of a black frame.
- **Act 1 (Dynamic opening):** Live 15 fps playback of `manim_video/clip01_frames/` extracted from `assets/stimuli/clip_01.mp4` under *"How the cortex parses a multimodal world"*.
- **Act 3 (Live cortical routing):** Title *"MM-BEAR: Multimodal Brain Encoding with Attention Routing"*, equation strip with bias ($\hat{y}_p = w_p^\top z_p + b_p$), curved glowing Bezier routing paths + luminous pulses connecting Video/Audio/Text tokens through parcel queries into occipital, superior temporal, and perisylvian cortical beacons, feeding into linear `fMRI readout`.
- **Act 5 (Spatial consistency):** Panel (b) with synced 3-column highlight sweep (`Readout`, `Subject`, `Backbone`) and *"Positively correlated across models"* under **Pretrained backbones**.
- **Act 6 (Dynamic attention projection):** Continuous 16-frame cinema player stepping through `assets/attn_map/video_347_0..15.png` with a `Frame 01` to `Frame 16` scrubber and smooth Viridis colorbar.
- **Act 7 (Closing card):** Quiet monochrome card introducing `MM-BEAR` with the full paper title, authors, affiliation, and single centered `NeurIPS 2026` badge (no preprint or code pills).

### Rebuild Commands (`conda activate tony`)
System LaTeX is not required (`render_math.py` uses Matplotlib STIX mathtext). Homebrew FFmpeg lacks `libass`, so LinkedIn/X captions use native MP4 `mov_text`.

```bash
conda activate tony

# 1. Regenerate math PNGs and Viridis colorbar
python manim_video/render_math.py

# 2. Synthesize local Kokoro-82M (am_puck, -14 LUFS) narration + SRT/VTT/transcript (override voice via KOKORO_VOICE=am_michael|af_heart|af_bella)
python manim_video/narration.py

# 3. Render 1080p30 Manim video (use -ql --fps 15 for fast previews)
python -m manim -qh --fps 30 --media_dir manim_video/media manim_video/mm_bear_manim.py MMBearExplainer

# 4. Mux Website (1080p) and LinkedIn/X (720p + embedded mov_text captions) with Apple AudioToolbox AAC
ffmpeg -y -i manim_video/media/videos/mm_bear_manim/1080p30/MMBearExplainer.mp4 \
  -i manim_video/audio/mm-bear-narration.wav \
  -map 0:v:0 -map 1:a:0 -c:v libx264 -crf 18 -preset medium -g 30 -pix_fmt yuv420p -tag:v avc1 \
  -c:a aac_at -b:a 192k -ar 44100 -ac 2 -metadata:s:a:0 language=eng -disposition:a:0 default \
  -brand mp42 -movflags +faststart assets/mm-bear-3b1b-web.mp4

ffmpeg -y -i manim_video/media/videos/mm_bear_manim/1080p30/MMBearExplainer.mp4 \
  -i manim_video/audio/mm-bear-narration.wav -i assets/mm-bear-subtitles.srt \
  -map 0:v:0 -map 1:a:0 -map 2:s:0 -vf scale=1280:720:flags=lanczos \
  -c:v libx264 -crf 23 -preset slow -g 30 -pix_fmt yuv420p -tag:v avc1 \
  -c:a aac_at -b:a 128k -ar 44100 -ac 2 -metadata:s:a:0 language=eng -disposition:a:0 default \
  -c:s mov_text -metadata:s:s:0 language=eng \
  -brand mp42 -movflags +faststart assets/mm-bear-3b1b-linkedin.mp4
```

*Note:* Avoid combining `-af apad -shortest` with a subtitle stream in FFmpeg 8.1, as it can stall the muxer.

## Pending Placeholders in `index.html`

- `#poster`: Replace with `assets/poster.pdf` or hosted poster URL
- `#huggingface`: Replace with Hugging Face model/dataset/space URL

## Local Preview & Verification

Run a local static server from the repo root:
```bash
python3 -m http.server 8000
```

Before committing changes, verify:
```bash
# 1. JavaScript syntax
node --check script.js

# 2. Ensure no em-dashes crept into copy, transcripts, subtitles, or docs
grep -rn "—" index.html script.js AGENTS.md assets/mm-bear-transcript.txt assets/mm-bear-subtitles.srt assets/mm-bear-subtitles.vtt || echo "Clean"

# 3. Verify video streams and audio loudness when updating MP4 deliverables
ffprobe -v error -show_entries format=duration -show_entries stream=codec_type,codec_name,width,height,pix_fmt -of default=nw=1 assets/mm-bear-3b1b-web.mp4
ffprobe -v error -show_entries format=duration -show_entries stream=codec_type,codec_name,width,height,pix_fmt -of default=nw=1 assets/mm-bear-3b1b-linkedin.mp4
```
Also verify light mode, dark mode (`prefers-color-scheme: dark`), `prefers-reduced-motion: reduce`, and narrow mobile (`<= 520px`) widths whenever layout or color tokens change.
