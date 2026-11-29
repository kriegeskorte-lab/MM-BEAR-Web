#!/usr/bin/env python3
"""Generate a seamless 360-degree horizontally rotating "Glass Cortex" GIF
with smooth random cortical activations colored using the `viridis` colormap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
import pyvista as pv
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roi_config import (
    DEFAULT_ROI_SMOOTH_STEPS,
    FSAVERAGE_SIZES,
    ROI_COLORS,
    ROI_HCP_PARCELS,
    build_mesh_smoothing_operator,
    compute_sulcal_gray_colors,
    get_hcp_parcel_vertices,
    get_roi_vertex_indices,
    load_brain_mesh,
)

# Complete Glasser et al. (2016) HCP-MMP1 visual cortex parcels (Sections 1–5 + occipitotemporal visual):
# 39 parcels/hemisphere covering early visual, dorsal stream, medial/ventral stream (FFA/PPA), MT+/EBA/pSTS.
VISUAL_PARCEL_GROUPS: dict[str, list[str]] = {
    "V1": ["V1"],
    "V2": ["V2"],
    "V3": ["V3"],
    "V4": ["V4"],
    "V3A_V3B": ["V3A", "V3B"],
    "V6_V6A": ["V6", "V6A"],
    "V7_IPS1": ["V7", "IPS1"],
    "ProS_DVT": ["ProS", "DVT"],
    "POS": ["POS1", "POS2"],
    "V8_VVC": ["V8", "VVC"],
    "PIT": ["PIT"],
    "VMV": ["VMV1", "VMV2", "VMV3"],
    "FFA": ["FFC"],
    "PPA": ["PHA1", "PHA2", "PHA3"],
    "MT": ["MT", "MST", "FST", "V4t"],
    "EBA": ["LO1", "LO2", "LO3", "PH", "V3CD"],
    "TE2p_PHT": ["TE2p", "PHT"],
    "pSTS": ["STSdp", "STSvp", "TPOJ1", "TPOJ2", "TPOJ3"],
}

# Destrieux (nilearn built-in) visual cortex keywords used if HCP-MMP1 .annot download is unavailable
DESTRIEUX_VISUAL_KEYWORDS = (
    "occip",
    "calcarine",
    "cuneus",
    "ling",
    "fusiform",
    "parahip",
    "collat_transv",
    "pole_occipital",
    "parieto_occipital",
    "temporal_sup_lateral",
    "temp_sup-lateral",
    "oc-temp",
)

# Extra non-visual cortical parcel groups used when --areas cortex is explicitly requested
EXTRA_CORTICAL_PARCEL_GROUPS: dict[str, list[str]] = {
    "DLPFC": ["46", "9-46d", "p9-46v"],
    "IFG_Broca": ["44", "45", "IFJa"],
    "OFC": ["10r", "11l", "47m"],
    "mPFC": ["9m", "10d", "d32"],
    "Premotor": ["6d", "6v", "FEF"],
    "M1_S1": ["4", "3b", "1"],
    "SPL": ["7Am", "7Pm", "VIP"],
    "IPL_Angular": ["PGi", "PGs", "PFm"],
    "Auditory_A1": ["A1", "LBelt", "PBelt"],
    "Anterior_Temporal": ["TE1a", "STSda", "TGd"],
    "Precuneus_PCC": ["POS2", "7m", "v23ab"],
}


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _collect_destrieux_visual_fallback(
    mesh_name: str,
) -> dict[str, np.ndarray]:
    """Use nilearn's built-in Destrieux cortical atlas to cover the entire visual cortex if HCP is offline."""
    from nilearn import datasets, surface
    from scipy.spatial import cKDTree

    dest = datasets.fetch_atlas_surf_destrieux()
    labels_raw = [
        lbl.decode("utf-8") if isinstance(lbl, bytes) else str(lbl)
        for lbl in dest["labels"]
    ]
    n_hemi = FSAVERAGE_SIZES[mesh_name]

    fs5 = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
    fs_target = datasets.fetch_surf_fsaverage(mesh=mesh_name)

    area_dict: dict[str, np.ndarray] = {}
    for hemi_idx, hemi in enumerate(("left", "right")):
        map_fs5 = np.asarray(dest[f"map_{hemi}"])
        if mesh_name == "fsaverage5":
            map_target = map_fs5
        else:
            sph5, _ = surface.load_surf_mesh(fs5[f"sphere_{hemi}"])
            sph_t, _ = surface.load_surf_mesh(fs_target[f"sphere_{hemi}"])
            _, nn_idx = cKDTree(sph5).query(sph_t, k=1)
            map_target = map_fs5[nn_idx]

        offset = n_hemi if hemi == "right" else 0
        for lbl_id, lbl_name in enumerate(labels_raw):
            low = lbl_name.lower()
            if any(kw in low for kw in DESTRIEUX_VISUAL_KEYWORDS):
                verts = np.where(map_target == lbl_id)[0] + offset
                if len(verts) > 0:
                    prev = area_dict.get(lbl_name)
                    area_dict[lbl_name] = verts if prev is None else np.concatenate([prev, verts])
    return area_dict


def collect_area_vertex_groups(
    mesh_data: dict[str, dict[str, np.ndarray]],
    mesh_name: str,
    mode: Literal["visual", "rois", "cortex"],
    symmetric_hemis: bool = False,
    seed: int = 42,
) -> list[np.ndarray]:
    """Return a list of vertex-index arrays on `both` hemispheres to animate independently."""
    n_hemi = FSAVERAGE_SIZES[mesh_name]
    area_dict: dict[str, np.ndarray] = {}

    if mode == "rois":
        area_dict = get_roi_vertex_indices(
            mesh_data, mesh_name=mesh_name, hemi="both", parcellation="hcp"
        )
    else:
        target_groups = dict(VISUAL_PARCEL_GROUPS)
        if mode == "cortex":
            target_groups.update(EXTRA_CORTICAL_PARCEL_GROUPS)
        try:
            parcel_map = get_hcp_parcel_vertices(mesh=mesh_name, hemi="both")
            for group_name, parcels in target_groups.items():
                matched = [parcel_map[p] for p in parcels if p in parcel_map]
                if matched:
                    area_dict[group_name] = np.unique(np.concatenate(matched))
            total_v = len(np.unique(np.concatenate(list(area_dict.values()))))
            print(
                f"Loaded HCP-MMP1 ({mode}): {len(area_dict)} groups covering "
                f"{total_v} / {2 * n_hemi} vertices ({100.0 * total_v / (2 * n_hemi):.1f}% of cortex)."
            )
        except Exception as exc:
            print(f"[Warning] HCP-MMP1 unavailable ({exc}). Using nilearn Destrieux full visual cortex atlas.")
            try:
                area_dict = _collect_destrieux_visual_fallback(mesh_name)
                total_v = len(np.unique(np.concatenate(list(area_dict.values()))))
                print(
                    f"Loaded Destrieux visual cortex: {len(area_dict)} areas covering "
                    f"{total_v} / {2 * n_hemi} vertices ({100.0 * total_v / (2 * n_hemi):.1f}% of cortex)."
                )
            except Exception as exc2:
                print(f"[Warning] Destrieux fallback failed ({exc2}). Falling back to MNI ROIs.")
                area_dict = get_roi_vertex_indices(
                    mesh_data, mesh_name=mesh_name, hemi="both", parcellation="mni"
                )

    groups: list[np.ndarray] = []
    for verts in area_dict.values():
        if len(verts) == 0:
            continue
        if symmetric_hemis:
            groups.append(verts)
        else:
            left_v = verts[verts < n_hemi]
            right_v = verts[verts >= n_hemi]
            if len(left_v) > 0:
                groups.append(left_v)
            if len(right_v) > 0:
                groups.append(right_v)
    return groups


def build_smoothed_spatial_basis(
    n_verts: int,
    faces: np.ndarray,
    area_groups: list[np.ndarray],
    smooth_steps: int,
) -> np.ndarray:
    """Precompute an (N_verts, N_areas) float32 spatial weight matrix with smooth tapered rims."""
    n_areas = len(area_groups)
    weights = np.zeros((n_verts, n_areas), dtype=np.float32)
    for j, verts in enumerate(area_groups):
        weights[verts, j] = 1.0

    if smooth_steps > 0:
        smooth_op = build_mesh_smoothing_operator(n_verts, faces)
        for _ in range(smooth_steps):
            weights = (smooth_op @ weights).astype(np.float32)

        for j, verts in enumerate(area_groups):
            peak = float(np.percentile(weights[verts, j], 92)) if len(verts) > 0 else 1.0
            if peak > 1e-6:
                weights[:, j] = np.clip(weights[:, j] / peak, 0.0, 1.0)

        # Smooth outer skirt so each area has a soft concentric gradient (purple -> teal -> yellow)
        weights = _smoothstep(0.06, 0.88, weights).astype(np.float32)

    return weights


def generate_seamless_random_activations(
    n_areas: int,
    n_frames: int,
    *,
    max_cycles: int = 3,
    sparsity: float = 0.42,
    seed: int = 42,
) -> np.ndarray:
    """Generate smooth random time-courses (n_frames, n_areas) in [0, 1] that loop seamlessly."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames, dtype=np.float64)[:, None]  # (T, 1)
    signal = np.zeros((n_frames, n_areas), dtype=np.float64)

    # Superpose integer-harmonic sinusoids over [0, 2*pi) so frame T == frame 0 with C-infinity continuity
    for harmonic in range(1, max_cycles + 1):
        amp = rng.normal(loc=0.0, scale=1.0 / (harmonic ** 0.8), size=(1, n_areas))
        phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_areas))
        signal += amp * np.cos(2.0 * np.pi * harmonic * t / n_frames + phase)

    # Normalize each area's wave to [0, 1]
    s_min = signal.min(axis=0, keepdims=True)
    s_max = signal.max(axis=0, keepdims=True)
    norm = (signal - s_min) / (s_max - s_min + 1e-8)

    if sparsity > 0.0:
        gated = np.clip((norm - sparsity) / max(1.0 - sparsity, 1e-6), 0.0, 1.0)
        smoothed = _smoothstep(0.0, 1.0, gated)
    else:
        # Keep every area continuously present across [0.05, 1.0] viridis extent (purple/blue -> teal -> yellow)
        smoothed = 0.05 + 0.95 * _smoothstep(0.0, 1.0, norm)

    peak_scales = rng.uniform(0.82, 1.0, size=(1, n_areas))
    return (smoothed * peak_scales).astype(np.float32)


def frame_rgba_from_field(
    act_extent: np.ndarray,
    area_coverage: np.ndarray,
    gray_rgb_01: np.ndarray,
    sulc_relief: np.ndarray,
    viridis_lut: np.ndarray,
    cortex_opacity: float,
    fade_inactive: bool = False,
) -> np.ndarray:
    """Keep non-visual cortex translucent grey; color active visual areas smoothly by extent in `viridis`."""
    u = np.clip(act_extent, 0.0, 1.0)
    lut_idx = (u * 255.0).round().astype(np.int32)
    vir_rgb = np.clip(viridis_lut[lut_idx] * sulc_relief[:, None], 0.0, 1.0)

    # Outer edge of the visual cortex feathers smoothly into the translucent grey Glass Cortex
    blend = _smoothstep(0.06, 0.45, area_coverage)
    if fade_inactive:
        blend = blend * _smoothstep(0.02, 0.25, u)

    rgb = (1.0 - blend[:, None]) * gray_rgb_01 + blend[:, None] * vir_rgb
    alpha = cortex_opacity + blend * (1.0 - cortex_opacity)

    rgba = np.column_stack([np.clip(rgb, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)])
    return (rgba * 255.0).round().astype(np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate a slowly rotating grey "Glass Cortex" GIF with all visual areas smoothly varying in `viridis`.'
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "brain_glass_viridis_360.gif",
        help="Output GIF path (default: mybrain/outputs/brain_glass_viridis_360.gif).",
    )
    parser.add_argument(
        "--areas",
        default="visual",
        choices=["visual", "rois", "cortex"],
        help="Which areas to animate in viridis: 'visual' (all Glasser visual cortex areas, default), 'rois' (6 target ROIs), or 'cortex' (whole brain).",
    )
    parser.add_argument(
        "--symmetric",
        action="store_true",
        help="Activate left and right homologous areas synchronously (default: independent left/right random timing).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=200,
        help="Number of frames for one full 360-degree horizontal rotation (default: 200).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Frames per second (default: 20 -> 10.0s calm seamless 360-degree loop for 200 frames).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Optional loop duration in seconds (overrides --frames as round(seconds * fps), e.g. --seconds 12).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=2,
        help="Max activation pulses per area during one 360-degree rotation (default: 2 for smooth slow waves).",
    )
    parser.add_argument(
        "--sparsity",
        type=float,
        default=0.0,
        help="0.0 (default) keeps all visual areas colored at different viridis extents (purple/blue -> yellow); >0 fades low areas back to grey.",
    )
    parser.add_argument(
        "--cortex-opacity",
        type=float,
        default=0.26,
        help="Opacity of the grey Glass Cortex in [0.05, 1.0] (default: 0.26).",
    )
    parser.add_argument(
        "--mesh",
        default="fsaverage6",
        choices=list(FSAVERAGE_SIZES.keys()),
        help="FreeSurfer mesh resolution (default: fsaverage6).",
    )
    parser.add_argument(
        "--inflate",
        default="slight",
        choices=["none", "slight", "half", "full"],
        help="Surface inflation level (default: 'slight').",
    )
    parser.add_argument(
        "--roi-smooth",
        type=int,
        default=None,
        help="Spatial diffusion steps for smooth organic activation blobs (default: auto, 18 on fsaverage6).",
    )
    parser.add_argument(
        "--surface-smooth",
        type=int,
        default=15,
        help="Taubin 3D surface geometry smoothing iterations (default: 15).",
    )
    parser.add_argument(
        "--elevation",
        type=float,
        default=12.0,
        help="Camera vertical elevation angle in degrees while rotating horizontally (default: 12.0).",
    )
    parser.add_argument(
        "--bg-color",
        default="#1e1e24",
        help="Background color (default: '#1e1e24' dark studio charcoal; ignored if --transparent).",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Export with a transparent background (also saves an 8-bit alpha animated .webp alongside .gif).",
    )
    parser.add_argument(
        "--size",
        nargs="+",
        type=int,
        default=[800, 800],
        metavar="PX",
        help="Output frame dimensions in pixels (default: 800 800 square; pass 1 number like '--size 1000' for 1000x1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible activation waves (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.size) == 1:
        args.size = [args.size[0], args.size[0]]
    elif len(args.size) != 2:
        raise ValueError(f"--size expects 1 or 2 integers, got {args.size}")
    if args.seconds is not None:
        args.frames = max(12, int(round(args.seconds * args.fps)))
    roi_smooth = (
        args.roi_smooth
        if args.roi_smooth is not None
        else int(DEFAULT_ROI_SMOOTH_STEPS[args.mesh] * 1.3)
    )

    loop_sec = args.frames / max(args.fps, 1)
    print(
        f"Loading {args.mesh} whole-brain mesh (inflate={args.inflate}, "
        f"areas={args.areas}, frames={args.frames}, fps={args.fps} [{loop_sec:.1f}s/turn])..."
    )
    mesh_data = load_brain_mesh(mesh=args.mesh, inflate=args.inflate)
    coords = mesh_data["both"]["coords"]
    faces = mesh_data["both"]["faces"]
    sulc = mesh_data["both"]["sulc"]
    n_verts = len(coords)

    area_groups = collect_area_vertex_groups(
        mesh_data,
        mesh_name=args.mesh,
        mode=args.areas,
        symmetric_hemis=args.symmetric,
        seed=args.seed,
    )
    print(f"Prepared {len(area_groups)} cortical regions for smooth random `viridis` activation.")

    # Precompute smooth spatial basis (N_verts, N_areas) and seamless periodic time-courses (T, N_areas)
    spatial_basis = build_smoothed_spatial_basis(
        n_verts=n_verts,
        faces=faces,
        area_groups=area_groups,
        smooth_steps=roi_smooth,
    )
    time_courses = generate_seamless_random_activations(
        n_areas=len(area_groups),
        n_frames=args.frames,
        max_cycles=args.cycles,
        sparsity=args.sparsity,
        seed=args.seed,
    )

    # Precompute base grey Glass Cortex RGB, sulcal 3D relief, coverage mask, and 256-step Viridis LUT
    gray_rgb_01 = compute_sulcal_gray_colors(sulc, cortex_light=0.72, cortex_dark=0.35).astype(np.float32) / 255.0
    lo, hi = np.percentile(sulc, [2, 98])
    sulc_norm = np.clip((sulc - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)
    sulc_relief = (0.88 + 0.12 * (1.12 - 0.38 * sulc_norm)).astype(np.float32)

    w_sum = spatial_basis.sum(axis=1)
    area_coverage = np.clip(w_sum, 0.0, 1.0).astype(np.float32)
    fade_inactive = args.sparsity > 0.0

    cmap = matplotlib.colormaps["viridis"]
    viridis_lut = cmap(np.linspace(0.0, 1.0, 256))[:, :3].astype(np.float32)

    # Build smoothed 3D PolyData once
    pv_faces = np.column_stack([np.full(len(faces), 3, dtype=np.int32), faces])
    surf = pv.PolyData(coords, pv_faces)
    if args.surface_smooth > 0:
        surf = surf.smooth_taubin(
            n_iter=args.surface_smooth,
            pass_band=0.1,
            normalize_coordinates=True,
        )

    def _compute_frame_extent(frame_i: int) -> np.ndarray:
        weighted = spatial_basis @ time_courses[frame_i]
        return np.divide(
            weighted,
            w_sum,
            out=np.zeros(n_verts, dtype=np.float32),
            where=w_sum > 1e-6,
        )

    init_extent = _compute_frame_extent(0)
    surf.point_data["rgba"] = frame_rgba_from_field(
        init_extent,
        area_coverage,
        gray_rgb_01,
        sulc_relief,
        viridis_lut,
        args.cortex_opacity,
        fade_inactive=fade_inactive,
    )

    # Set up single off-screen Plotter with hardware depth peeling
    bg_clear = "#7a7a7a" if args.transparent else args.bg_color
    pl = pv.Plotter(window_size=list(args.size), off_screen=True)
    pl.set_background(bg_clear)
    if hasattr(pl, "ren_win") and pl.ren_win is not None:
        pl.ren_win.SetAlphaBitPlanes(1)
        pl.ren_win.SetMultiSamples(0)
    pl.enable_depth_peeling(number_of_peels=12, occlusion_ratio=0.0)

    actor = pl.add_mesh(
        surf,
        scalars="rgba",
        rgba=True,
        smooth_shading=True,
        ambient=0.36,
        diffuse=0.70,
        specular=0.18,
        specular_power=22.0,
    )

    # Position camera on a locked horizontal circular orbit around the brain center
    elev_rad = np.deg2rad(args.elevation)
    theta_0 = np.deg2rad(-145.0)
    init_vec = [
        float(np.cos(elev_rad) * np.cos(theta_0)),
        float(np.cos(elev_rad) * np.sin(theta_0)),
        float(np.sin(elev_rad)),
    ]
    pl.view_vector(init_vec, viewup=[0.0, 0.0, 1.0])
    pl.reset_camera()
    pl.camera.zoom(1.18)
    pl.camera_set = True
    pl.render()

    focal = np.asarray(pl.camera.focal_point, dtype=np.float64)
    focal_tuple = (float(focal[0]), float(focal[1]), float(focal[2]))
    orbit_radius = float(np.linalg.norm(np.asarray(pl.camera.position) - focal))
    locked_view_angle = float(pl.camera.view_angle)

    def _render_fresh_frame(eye_pos: tuple[float, float, float], rgba_frame: np.ndarray) -> np.ndarray:
        """Fallback per-frame off-screen render if macOS VTK caches reused off-screen buffers."""
        sub_pl = pv.Plotter(window_size=list(args.size), off_screen=True)
        sub_pl.set_background(bg_clear)
        if hasattr(sub_pl, "ren_win") and sub_pl.ren_win is not None:
            sub_pl.ren_win.SetAlphaBitPlanes(1)
            sub_pl.ren_win.SetMultiSamples(0)
        sub_pl.enable_depth_peeling(number_of_peels=12, occlusion_ratio=0.0)
        surf.point_data["rgba"] = rgba_frame
        sub_pl.add_mesh(
            surf,
            scalars="rgba",
            rgba=True,
            smooth_shading=True,
            ambient=0.36,
            diffuse=0.70,
            specular=0.18,
            specular_power=22.0,
        )
        sub_pl.camera_position = [eye_pos, focal_tuple, (0.0, 0.0, 1.0)]
        sub_pl.camera.view_angle = locked_view_angle
        sub_pl.camera_set = True
        sub_pl.renderer.ResetCameraClippingRange()
        out_img = sub_pl.screenshot(transparent_background=args.transparent, return_img=True)
        sub_pl.close()
        return out_img

    gif_frames: list[Image.Image] = []
    webp_frames: list[Image.Image] = []
    prev_raw_img: np.ndarray | None = None
    use_fresh_plotter = False

    print(f"Rendering {args.frames} frames...")
    for frame_idx in range(args.frames):
        theta = theta_0 + (2.0 * np.pi * frame_idx) / args.frames
        eye = (
            float(focal[0] + orbit_radius * np.cos(elev_rad) * np.cos(theta)),
            float(focal[1] + orbit_radius * np.cos(elev_rad) * np.sin(theta)),
            float(focal[2] + orbit_radius * np.sin(elev_rad)),
        )

        act_extent = _compute_frame_extent(frame_idx)
        rgba_arr = frame_rgba_from_field(
            act_extent,
            area_coverage,
            gray_rgb_01,
            sulc_relief,
            viridis_lut,
            args.cortex_opacity,
            fade_inactive=fade_inactive,
        )

        if not use_fresh_plotter:
            pl.camera_position = [eye, focal_tuple, (0.0, 0.0, 1.0)]
            pl.camera.view_angle = locked_view_angle
            pl.renderer.ResetCameraClippingRange()
            surf.point_data["rgba"][:] = rgba_arr
            vtk_arr = surf.GetPointData().GetArray("rgba")
            if vtk_arr is not None:
                vtk_arr.Modified()
            actor.mapper.Modified()
            pl.render()
            img_arr = pl.screenshot(transparent_background=args.transparent, return_img=True)
            if frame_idx == 1 and prev_raw_img is not None and np.array_equal(img_arr, prev_raw_img):
                use_fresh_plotter = True
                pl.close()
                img_arr = _render_fresh_frame(eye, rgba_arr)
            prev_raw_img = img_arr.copy()
        else:
            img_arr = _render_fresh_frame(eye, rgba_arr)
        if args.transparent:
            pil_rgba = Image.fromarray(img_arr, mode="RGBA")
            webp_frames.append(pil_rgba)
            # Convert RGBA to transparent paletted GIF frame (alpha < 24 becomes transparent index 255)
            alpha_ch = img_arr[..., 3]
            rgb_pil = Image.fromarray(img_arr[..., :3], mode="RGB").quantize(
                colors=255, method=Image.Quantize.FASTOCTREE
            )
            pal_arr = np.array(rgb_pil, dtype=np.uint8)
            pal_arr[alpha_ch < 24] = 255
            gif_frame = Image.fromarray(pal_arr, mode="P")
            gif_frame.putpalette(rgb_pil.getpalette() + [0, 0, 0])
            gif_frame.info["transparency"] = 255
            gif_frames.append(gif_frame)
        else:
            gif_frames.append(
                Image.fromarray(img_arr[..., :3], mode="RGB").quantize(
                    colors=256, method=Image.Quantize.MEDIANCUT
                )
            )

    if not use_fresh_plotter:
        pl.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # GIF89a stores frame delays in 10ms centiseconds; align cleanly to avoid player speed-ups
    duration_ms = max(20, int(round(1000.0 / max(args.fps, 1) / 10.0)) * 10)

    save_kwargs: dict = {
        "save_all": True,
        "append_images": gif_frames[1:],
        "duration": duration_ms,
        "loop": 0,
    }
    if args.transparent:
        save_kwargs["disposal"] = 2
        save_kwargs["transparency"] = 255

    gif_frames[0].save(args.output, **save_kwargs)
    print(f"Saved rotating Viridis Glass Brain GIF -> {args.output}")

    if args.transparent and webp_frames:
        webp_path = args.output.with_suffix(".webp")
        webp_frames[0].save(
            webp_path,
            save_all=True,
            append_images=webp_frames[1:],
            duration=duration_ms,
            loop=0,
            lossless=False,
            quality=90,
        )
        print(f"Saved full 8-bit alpha animated WebP -> {webp_path}")


if __name__ == "__main__":
    main()
