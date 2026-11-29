#!/usr/bin/env python3
"""Render smooth "Glass Cortex" 3D brain views saved separately with transparent backgrounds.

Smoothness pipeline:
  1. High-density fsaverage6 cortical mesh by default (81,920 triangles/hemisphere).
  2. Non-shrinking Taubin 3D surface geometry smoothing (`--surface-smooth`).
  3. Cortical-graph Laplacian diffusion + cubic smoothstep feathering (`--roi-smooth`) so ROI
     areas have smooth, rounded organic contours with zero jagged triangle staircase edges.
  4. Unified uncut per-vertex RGBA mesh + Phong/Gouraud smooth shading + 12-layer depth peeling.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roi_config import (
    DEFAULT_ROI_SMOOTH_STEPS,
    FSAVERAGE_SIZES,
    ROI_COLORS,
    ROI_DESCRIPTIONS,
    compute_smooth_rgba_colors,
    get_roi_vertex_indices,
    load_brain_mesh,
)

# Camera presets: view_key -> (hemi_to_render, camera_direction_vector, view_up_vector)
VIEW_PRESETS: dict[str, tuple[Literal["left", "right", "both"], list[float], list[float]]] = {
    "oblique_posterior_left": ("both", [-0.85, -0.72, 0.28], [0.0, 0.0, 1.0]),
    "oblique_posterior_right": ("both", [0.85, -0.72, 0.28], [0.0, 0.0, 1.0]),
    "oblique_anterior_left": ("both", [-0.88, 0.55, 0.36], [0.0, 0.0, 1.0]),
    "lateral_left": ("left", [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    "lateral_right": ("right", [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    "medial_left": ("left", [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    "medial_right": ("right", [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    "ventral": ("both", [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    "dorsal": ("both", [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    "posterior": ("both", [0.0, -1.0, 0.05], [0.0, 0.0, 1.0]),
}


class HemisphereRenderBundle:
    """Holds a smoothed unified RGBA cortical PolyData mesh for Glass or Solid rendering."""

    def __init__(
        self,
        hemi: Literal["left", "right", "both"],
        coords: np.ndarray,
        faces: np.ndarray,
        sulc: np.ndarray,
        roi_verts: dict[str, np.ndarray],
        *,
        glass: bool = True,
        cortex_opacity: float = 0.26,
        roi_smooth_steps: int = 14,
        surface_smooth_iter: int = 15,
    ) -> None:
        self.hemi = hemi
        self.roi_verts = roi_verts
        self.glass = glass

        pv_faces = np.column_stack([np.full(len(faces), 3, dtype=np.int32), faces])
        surf = pv.PolyData(coords, pv_faces)
        if surface_smooth_iter > 0:
            surf = surf.smooth_taubin(
                n_iter=surface_smooth_iter,
                pass_band=0.1,
                normalize_coordinates=True,
            )

        rgba = compute_smooth_rgba_colors(
            faces=faces,
            sulc=sulc,
            roi_vertices=roi_verts,
            roi_colors=ROI_COLORS,
            glass=glass,
            cortex_opacity=cortex_opacity,
            smooth_steps=roi_smooth_steps,
        )
        surf.point_data["rgba"] = rgba
        self.mesh = surf
        self.coords = np.asarray(surf.points)


def add_bundle_to_plotter(
    pl: pv.Plotter,
    bundle: HemisphereRenderBundle,
    *,
    smooth_shading: bool = True,
) -> None:
    """Add the unified smooth RGBA cortical mesh to a PyVista Plotter with depth peeling."""
    if bundle.glass:
        if hasattr(pl, "ren_win") and pl.ren_win is not None:
            pl.ren_win.SetAlphaBitPlanes(1)
            pl.ren_win.SetMultiSamples(0)
        pl.enable_depth_peeling(number_of_peels=12, occlusion_ratio=0.0)

    pl.add_mesh(
        bundle.mesh,
        scalars="rgba",
        rgba=True,
        smooth_shading=smooth_shading,
        ambient=0.36,
        diffuse=0.70,
        specular=0.16,
        specular_power=20.0,
    )


def add_roi_labels(
    pl: pv.Plotter,
    bundle: HemisphereRenderBundle,
    cam_vec: np.ndarray,
    n_hemi_verts: int,
) -> None:
    """Add 3D ROI callout labels (all 6 ROIs in Glass mode; front-facing only in Solid mode)."""
    cam_unit = cam_vec / (np.linalg.norm(cam_vec) + 1e-8)
    coords = bundle.coords

    surf_normals = None
    if not bundle.glass:
        surf_normals = bundle.mesh.compute_normals(
            cell_normals=False, point_normals=True, inplace=False
        ).point_data["Normals"]

    for roi, verts in bundle.roi_verts.items():
        if len(verts) == 0:
            continue

        candidate_groups = [verts]
        if bundle.hemi == "both":
            left_v = verts[verts < n_hemi_verts]
            right_v = verts[verts >= n_hemi_verts]
            candidate_groups = [g for g in (left_v, right_v) if len(g) > 0]

        best_grp = max(
            candidate_groups,
            key=lambda g: float(np.dot(coords[g].mean(axis=0), cam_unit)),
        )

        if not bundle.glass and surf_normals is not None:
            mean_n = surf_normals[best_grp].mean(axis=0)
            mean_n /= np.linalg.norm(mean_n) + 1e-8
            if float(np.dot(mean_n, cam_unit)) <= 0.22:
                continue

        center = coords[best_grp].mean(axis=0)
        nearest_idx = best_grp[np.argmin(np.linalg.norm(coords[best_grp] - center, axis=1))]
        anchor = coords[nearest_idx] + cam_unit * 2.5

        pl.add_point_labels(
            anchor.reshape(1, 3),
            [roi],
            font_size=24,
            text_color="white",
            shape_color=ROI_COLORS[roi],
            shape_opacity=0.90,
            bold=True,
            show_points=False,
            always_visible=True,
        )


def tight_crop_rgba(img: np.ndarray, pad_px: int = 24) -> np.ndarray:
    """Tightly crop transparent empty space around a rendered RGBA image."""
    if img.ndim != 3 or img.shape[2] != 4:
        return img
    ys, xs = np.where(img[..., 3] > 0)
    if len(xs) == 0:
        return img
    x0 = max(0, int(xs.min()) - pad_px)
    y0 = max(0, int(ys.min()) - pad_px)
    x1 = min(img.shape[1] - 1, int(xs.max()) + pad_px)
    y1 = min(img.shape[0] - 1, int(ys.max()) + pad_px)
    return img[y0 : y1 + 1, x0 : x1 + 1]


def render_single_view_rgba(
    bundle: HemisphereRenderBundle,
    cam_vec: list[float],
    view_up: list[float],
    *,
    smooth_shading: bool = True,
    window_size: tuple[int, int] = (1800, 1400),
    zoom: float = 1.24,
    show_labels: bool = False,
    n_hemi_verts: int = 40962,
) -> np.ndarray:
    """Render one 3D brain view off-screen with a true transparent RGBA background."""
    pl = pv.Plotter(window_size=list(window_size), off_screen=True)
    pl.set_background("#7a7a7a")

    add_bundle_to_plotter(pl, bundle, smooth_shading=smooth_shading)

    pl.view_vector(cam_vec, viewup=view_up)
    pl.reset_camera()
    pl.camera.zoom(zoom)

    if show_labels:
        add_roi_labels(
            pl,
            bundle,
            cam_vec=np.asarray(cam_vec, dtype=float),
            n_hemi_verts=n_hemi_verts,
        )

    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    return tight_crop_rgba(img)


def save_transparent_legend(out_dir: Path) -> None:
    """Save standalone transparent-background color legends (for both dark and light slides/papers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = [
        mpatches.Patch(
            facecolor=hex_c,
            edgecolor="#333333",
            linewidth=0.8,
            label=f"{roi} ({ROI_DESCRIPTIONS[roi]})",
        )
        for roi, hex_c in ROI_COLORS.items()
    ]

    fig, ax = plt.subplots(figsize=(10, 1.2))
    fig.patch.set_alpha(0.0)
    ax.axis("off")
    leg = ax.legend(
        handles=handles,
        loc="center",
        ncol=3,
        frameon=True,
        facecolor=(0.14, 0.14, 0.14, 0.86),
        edgecolor="none",
        fontsize=11,
        labelcolor="white",
    )
    for txt in leg.get_texts():
        txt.set_fontweight("bold")
    badge_path = out_dir / "roi_legend.png"
    fig.savefig(badge_path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(10, 1.0))
    fig2.patch.set_alpha(0.0)
    ax2.axis("off")
    leg2 = ax2.legend(
        handles=handles,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor="#1a1a1a",
    )
    for txt in leg2.get_texts():
        txt.set_fontweight("bold")
    paper_path = out_dir / "roi_legend_paper.png"
    fig2.savefig(paper_path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig2)
    print(f"Saved transparent legends -> {badge_path}, {paper_path}")


def save_turntable_gif(
    bundle_both: HemisphereRenderBundle,
    output_path: Path,
    *,
    smooth_shading: bool = True,
    n_frames: int = 72,
    fps: int = 24,
    bg_color: str = "#262626",
) -> None:
    """Export a smooth 360-degree rotating Glass Cortex 3D brain GIF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pl = pv.Plotter(window_size=[960, 800], off_screen=True)
    pl.set_background(bg_color)
    add_bundle_to_plotter(pl, bundle_both, smooth_shading=smooth_shading)

    legend_entries = [[f" {roi} ({hex_c})", hex_c] for roi, hex_c in ROI_COLORS.items()]
    pl.add_legend(
        legend_entries,
        bcolor=(0.12, 0.12, 0.12),
        border=False,
        size=(0.24, 0.24),
        loc="lower right",
    )

    pl.view_vector([-0.85, -0.72, 0.22], viewup=[0.0, 0.0, 1.0])
    pl.reset_camera()
    pl.camera.zoom(1.22)
    pl.camera_set = True
    pl.render()

    focal = np.asarray(pl.camera.focal_point, dtype=np.float64)
    focal_tuple = (float(focal[0]), float(focal[1]), float(focal[2]))
    orbit_radius = float(np.linalg.norm(np.asarray(pl.camera.position) - focal))
    locked_view_angle = float(pl.camera.view_angle)
    elev_rad = np.deg2rad(12.0)
    theta_0 = np.deg2rad(-140.0)

    frames: list[Image.Image] = []
    for frame_idx in range(n_frames):
        theta = theta_0 + (2.0 * np.pi * frame_idx) / n_frames
        eye = (
            float(focal[0] + orbit_radius * np.cos(elev_rad) * np.cos(theta)),
            float(focal[1] + orbit_radius * np.cos(elev_rad) * np.sin(theta)),
            float(focal[2] + orbit_radius * np.sin(elev_rad)),
        )
        pl.camera_position = [eye, focal_tuple, (0.0, 0.0, 1.0)]
        pl.camera.view_angle = locked_view_angle
        pl.renderer.ResetCameraClippingRange()
        pl.render()
        frame_arr = pl.screenshot(return_img=True)
        frames.append(Image.fromarray(frame_arr).convert("P", palette=Image.ADAPTIVE))
    pl.close()

    duration_ms = max(20, int(round(1000.0 / fps)))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"Saved 360-degree rotating 3D brain GIF -> {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render smooth "Glass Cortex" 3D brain views saved separately with transparent backgrounds.'
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=list(VIEW_PRESETS.keys()),
        choices=list(VIEW_PRESETS.keys()),
        help="Which views to save separately as transparent PNGs (default: all 10 views).",
    )
    parser.add_argument(
        "--mesh",
        default="fsaverage6",
        choices=list(FSAVERAGE_SIZES.keys()),
        help="FreeSurfer mesh density (default: 'fsaverage6' = 41k verts/hemi for smooth contours; use 'fsaverage7' for ultra-high density).",
    )
    parser.add_argument(
        "--roi-smooth",
        type=int,
        default=None,
        help="Cortical-graph diffusion steps to round & feather ROI borders (default: auto by mesh, 14 for fsaverage6; increase to 25+ for even rounder areas).",
    )
    parser.add_argument(
        "--surface-smooth",
        type=int,
        default=15,
        help="Non-shrinking Taubin 3D mesh smoothing iterations (default: 15; set 0 for raw mesh).",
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
        help="Render a 100%% opaque cortex instead of the semi-transparent Glass Cortex.",
    )
    parser.add_argument(
        "--inflate",
        default="slight",
        choices=["none", "slight", "half", "full"],
        help="Surface inflation level ('slight' [default] opens tight sulci by 25%% so MT/pSTS stay visible while keeping 3D brain folds; 'none' = raw pial; 'half'/'full' = inflated).",
    )
    parser.add_argument(
        "--parcellation",
        default="hcp",
        choices=["hcp", "mni"],
        help="ROI definition mode ('hcp' = Glasser HCP-MMP1 atlas; 'mni' = spherical MNI localizers).",
    )
    parser.add_argument(
        "--flat-shading",
        action="store_true",
        help="Use faceted polygon shading instead of smooth Gouraud/Phong shading (smooth is default).",
    )
    parser.add_argument(
        "--labels",
        action="store_true",
        help="Overlay 3D text callout labels for all 6 ROIs.",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Also export a 360-degree rotating GIF animation.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "glass_views",
        help="Directory where each transparent PNG view is saved.",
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
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading {args.mesh} cortical surface (inflate={args.inflate}, "
        f"roi_smooth={roi_smooth}, surface_smooth={args.surface_smooth}, "
        f"mode={'Glass Cortex' if glass_mode else 'Solid'}, opacity={args.cortex_opacity:.2f})..."
    )
    mesh_data = load_brain_mesh(mesh=args.mesh, inflate=args.inflate)
    n_hemi_verts = FSAVERAGE_SIZES[args.mesh]

    needed_hemis = {VIEW_PRESETS[v][0] for v in args.views}
    if args.gif:
        needed_hemis.add("both")

    bundles: dict[str, HemisphereRenderBundle] = {}
    for hemi in needed_hemis:
        roi_verts = get_roi_vertex_indices(
            mesh_data,
            mesh_name=args.mesh,
            hemi=hemi,
            parcellation=args.parcellation,
        )
        bundles[hemi] = HemisphereRenderBundle(
            hemi=hemi,
            coords=mesh_data[hemi]["coords"],
            faces=mesh_data[hemi]["faces"],
            sulc=mesh_data[hemi]["sulc"],
            roi_verts=roi_verts,
            glass=glass_mode,
            cortex_opacity=args.cortex_opacity,
            roi_smooth_steps=roi_smooth,
            surface_smooth_iter=args.surface_smooth,
        )

    sample_hemi = "both" if "both" in bundles else next(iter(bundles))
    print(f"ROI vertex counts ({sample_hemi}):")
    for roi, hex_c in ROI_COLORS.items():
        print(f"  {roi:<5s} ({hex_c}): {len(bundles[sample_hemi].roi_verts[roi]):5d} vertices")

    for view_name in args.views:
        hemi, cam_vec, view_up = VIEW_PRESETS[view_name]
        rgba = render_single_view_rgba(
            bundles[hemi],
            cam_vec,
            view_up,
            smooth_shading=smooth_shading,
            show_labels=args.labels,
            n_hemi_verts=n_hemi_verts,
        )
        out_path = args.out_dir / f"{view_name}.png"
        Image.fromarray(rgba, mode="RGBA").save(out_path)
        print(f"Saved transparent PNG [{rgba.shape[1]}x{rgba.shape[0]}] -> {out_path}")

    save_transparent_legend(args.out_dir)

    if args.gif:
        save_turntable_gif(
            bundles["both"],
            args.out_dir / "brain_glass_360.gif",
            smooth_shading=smooth_shading,
        )


if __name__ == "__main__":
    main()
