#!/usr/bin/env python3
"""Launch an interactive smooth "Glass Cortex" 3D brain window with transparent PNG snapshot export."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_brain_3d import HemisphereRenderBundle, add_bundle_to_plotter, tight_crop_rgba
from roi_config import (
    DEFAULT_ROI_SMOOTH_STEPS,
    FSAVERAGE_SIZES,
    ROI_COLORS,
    ROI_DESCRIPTIONS,
    get_roi_vertex_indices,
    load_brain_mesh,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Open an interactive rotatable smooth "Glass Cortex" 3D cortical brain viewer.'
    )
    parser.add_argument(
        "--mesh",
        default="fsaverage6",
        choices=list(FSAVERAGE_SIZES.keys()),
        help="Cortical mesh resolution (default: fsaverage6 for smooth ROI borders).",
    )
    parser.add_argument(
        "--roi-smooth",
        type=int,
        default=None,
        help="Cortical-graph diffusion steps to smooth & feather ROI borders (default: auto, 14 for fsaverage6).",
    )
    parser.add_argument(
        "--surface-smooth",
        type=int,
        default=15,
        help="Non-shrinking Taubin 3D mesh smoothing iterations (default: 15).",
    )
    parser.add_argument(
        "--cortex-opacity",
        type=float,
        default=0.26,
        help="Opacity of the non-ROI Glass Cortex in [0.05, 1.0] (default: 0.26).",
    )
    parser.add_argument(
        "--solid",
        action="store_true",
        help="Use 100%% opaque cortex instead of Glass Cortex.",
    )
    parser.add_argument(
        "--inflate",
        default="slight",
        choices=["none", "slight", "half", "full"],
        help="Inflation level: 'slight' (default, 25%% unfolded sulci), 'none' (raw pial), 'half', or 'full'.",
    )
    parser.add_argument(
        "--hemi",
        default="both",
        choices=["both", "left", "right"],
        help="Hemisphere(s) to display ('left' or 'right' gives an uncluttered single-hemisphere glass view).",
    )
    parser.add_argument(
        "--parcellation",
        default="hcp",
        choices=["hcp", "mni"],
        help="ROI mapping mode ('hcp' = Glasser HCP-MMP1; 'mni' = spherical MNI).",
    )
    parser.add_argument(
        "--flat-shading",
        action="store_true",
        help="Use faceted polygon shading instead of smooth Gouraud/Phong shading.",
    )
    parser.add_argument(
        "--bg-color",
        default="#262626",
        help="Interactive viewport background color (saved 'p' PNG snapshots are always transparent).",
    )
    parser.add_argument(
        "--labels",
        action="store_true",
        help="Display 3D text labels anchored to each ROI.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    glass_mode = not args.solid
    smooth_shading = not args.flat_shading
    roi_smooth = (
        args.roi_smooth
        if args.roi_smooth is not None
        else DEFAULT_ROI_SMOOTH_STEPS[args.mesh]
    )

    mesh_data = load_brain_mesh(mesh=args.mesh, inflate=args.inflate)
    roi_verts = get_roi_vertex_indices(
        mesh_data,
        mesh_name=args.mesh,
        hemi=args.hemi,
        parcellation=args.parcellation,
    )
    bundle = HemisphereRenderBundle(
        hemi=args.hemi,
        coords=mesh_data[args.hemi]["coords"],
        faces=mesh_data[args.hemi]["faces"],
        sulc=mesh_data[args.hemi]["sulc"],
        roi_verts=roi_verts,
        glass=glass_mode,
        cortex_opacity=args.cortex_opacity,
        roi_smooth_steps=roi_smooth,
        surface_smooth_iter=args.surface_smooth,
    )

    pl = pv.Plotter(window_size=[1280, 900], title="3D Smooth Glass Brain ROIs — TRIBE v2")
    pl.set_background(args.bg_color)
    add_bundle_to_plotter(pl, bundle, smooth_shading=smooth_shading)

    legend_entries = [
        [f" {roi}: {ROI_DESCRIPTIONS[roi]} ({hex_c})", hex_c]
        for roi, hex_c in ROI_COLORS.items()
    ]
    pl.add_legend(
        legend_entries,
        bcolor=(0.12, 0.12, 0.12),
        border=False,
        size=(0.34, 0.24),
        loc="lower right",
    )

    if args.labels:
        coords = bundle.coords
        n_hemi = FSAVERAGE_SIZES[args.mesh]
        for roi, verts in roi_verts.items():
            if len(verts) == 0:
                continue
            sub_groups = (
                [verts[verts < n_hemi], verts[verts >= n_hemi]]
                if args.hemi == "both"
                else [verts]
            )
            for grp in sub_groups:
                if len(grp) == 0:
                    continue
                center = coords[grp].mean(axis=0)
                anchor = coords[grp[np.argmin(np.linalg.norm(coords[grp] - center, axis=1))]]
                pl.add_point_labels(
                    anchor.reshape(1, 3),
                    [roi],
                    font_size=16,
                    text_color="white",
                    shape_color=ROI_COLORS[roi],
                    shape_opacity=0.88,
                    bold=True,
                    show_points=False,
                    always_visible=True,
                )

    out_dir = Path(__file__).resolve().parent / "outputs" / "glass_views"

    def _set_cam(vec: list[float], up: list[float]) -> None:
        pl.view_vector(vec, viewup=up)
        pl.reset_camera()
        pl.camera.zoom(1.22)
        pl.render()

    help_actor = pl.add_text(
        "Drag: Rotate | Scroll: Zoom | [1] Oblique  [2] Ventral  [3] Left  [4] Right  [5] Posterior  [p] Save Transparent PNG",
        position="upper_left",
        font_size=9,
        color="lightgray",
    )

    def _save_transparent_snap() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%H%M%S")
        snap_path = out_dir / f"custom_view_{stamp}.png"
        help_actor.SetVisibility(False)
        rgba = pl.screenshot(transparent_background=True, return_img=True)
        help_actor.SetVisibility(True)
        pl.render()
        rgba = tight_crop_rgba(rgba)
        Image.fromarray(rgba, mode="RGBA").save(snap_path)
        print(f"Saved transparent PNG -> {snap_path}")

    pl.add_key_event("1", lambda: _set_cam([-0.85, -0.72, 0.28], [0.0, 0.0, 1.0]))
    pl.add_key_event("2", lambda: _set_cam([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]))
    pl.add_key_event("3", lambda: _set_cam([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
    pl.add_key_event("4", lambda: _set_cam([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
    pl.add_key_event("5", lambda: _set_cam([0.0, -1.0, 0.05], [0.0, 0.0, 1.0]))
    pl.add_key_event("p", _save_transparent_snap)

    pl.view_vector([-0.85, -0.72, 0.28], viewup=[0.0, 0.0, 1.0])
    pl.reset_camera()
    pl.camera.zoom(1.22)
    pl.show()


if __name__ == "__main__":
    main()
