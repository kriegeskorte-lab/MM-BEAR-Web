# 3D Smooth "Glass Cortex" Brain ROI Visualization (`mybrain`)

Renders a smooth, semi-transparent **Glass Cortex** with **feathered, smooth-contoured 3D functional ROIs** so **all 6 areas** (both lateral and ventral-medial) are simultaneously visible, saving **each view as a separate transparent-background PNG**.

| ROI | Region Name | Hex Color | HCP-MMP1 Parcels (Glasser et al., 2016) |
| :--- | :--- | :--- | :--- |
| **pSTS** | Posterior Superior Temporal Sulcus | `#fbcc12` | `STSdp`, `STSvp`, `TPOJ1` |
| **FFA** | Fusiform Face Area | `#ec1243` | `FFC` |
| **PPA** | Parahippocampal Place Area | `#ff7011` | `PHA1`, `PHA2`, `PHA3` |
| **V1** | Primary Visual Cortex | `#11ac3d` | `V1` |
| **MT** | Middle Temporal Area (V5 / hMT+) | `#059de0` | `MT`, `MST`, `FST`, `V4t` |
| **EBA** | Extrastriate Body Area | `#6e54dc` | `LO1`, `LO2`, `PH` |

## Quick Usage

Activate your Conda environment (`conda activate tribev2`), then run:

### 1. Save Each Smooth "Glass Cortex" View Separately (Transparent PNGs)

```bash
# Default: fsaverage6 + Laplacian ROI border smoothing + Taubin 3D surface smoothing + smooth Phong shading
python mybrain/plot_brain_3d.py

# Even rounder/softer ROI areas on ultra-fine fsaverage7 mesh
python mybrain/plot_brain_3d.py --mesh fsaverage7 --roi-smooth 45 --surface-smooth 25

# Render only specific views or tweak glass translucency (default 0.26)
python mybrain/plot_brain_3d.py --views lateral_left lateral_right oblique_posterior_left ventral --cortex-opacity 0.22
```

Each view is saved separately with a transparent RGBA background in `mybrain/outputs/glass_views/`:
- `lateral_left.png` / `lateral_right.png` *(single-hemisphere glass — cleanest view of all 6 ROIs at once)*
- `oblique_posterior_left.png` / `oblique_posterior_right.png` / `oblique_anterior_left.png` *(whole-brain 3D oblique)*
- `medial_left.png` / `medial_right.png`
- `ventral.png`, `dorsal.png`, `posterior.png`
- `roi_legend.png` & `roi_legend_paper.png` *(standalone transparent legends)*

### 2. Interactive Rotatable Smooth 3D Glass Brain (Press `p` for Custom Transparent PNG)

```bash
python mybrain/interactive_brain_3d.py --hemi left --labels
```

### 3. Horizontally Rotating Grey Glass Brain GIF with All Visual Areas in `viridis`

```bash
# Default: grey Glass Cortex slowly rotating 360° (10s), all visual areas varying smoothly in viridis
python mybrain/animate_glass_viridis_gif.py --transparent

# Customize loop speed (e.g. 12s) or restrict strictly to the 6 target ROIs
python mybrain/animate_glass_viridis_gif.py --transparent --seconds 12 --cycles 2
python mybrain/animate_glass_viridis_gif.py --transparent --areas rois
```
