"""ROI definitions, color palette, and 3D cortical mesh builders for brain visualization."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Literal

import matplotlib.colors as mcolors
import nibabel as nib
import numpy as np
from nilearn import datasets, surface
from scipy import sparse
from scipy.spatial import cKDTree

# Exact vertex counts per hemisphere for FreeSurfer fsaverage meshes
FSAVERAGE_SIZES: dict[str, int] = {
    "fsaverage3": 642,
    "fsaverage4": 2562,
    "fsaverage5": 10242,
    "fsaverage6": 40962,
    "fsaverage7": 163842,
}

# Default cortical-graph diffusion iterations per mesh resolution (~3.5 mm smoothing kernel)
DEFAULT_ROI_SMOOTH_STEPS: dict[str, int] = {
    "fsaverage3": 1,
    "fsaverage4": 2,
    "fsaverage5": 5,
    "fsaverage6": 14,
    "fsaverage7": 35,
}

# User-specified hex color palette for functional visual/temporal ROIs
ROI_COLORS: dict[str, str] = {
    "pSTS": "#fbcc12",  # Posterior Superior Temporal Sulcus
    "FFA": "#ec1243",   # Fusiform Face Area
    "PPA": "#ff7011",   # Parahippocampal Place Area
    "V1": "#11ac3d",    # Primary Visual Cortex
    "MT": "#059de0",    # Middle Temporal Visual Area (hMT+ / V5)
    "EBA": "#6e54dc",   # Extrastriate Body Area
}

ROI_DESCRIPTIONS: dict[str, str] = {
    "FFA": "Fusiform Face Area",
    "EBA": "Extrastriate Body Area",
    "pSTS": "Posterior Superior Temporal Sulcus",
    "V1": "Primary Visual Cortex",
    "MT": "Middle Temporal Area (V5/hMT+)",
    "PPA": "Parahippocampal Place Area",
}

# Mapping from functional ROIs to Glasser et al. (2016) HCP-MMP1.0 cortical parcels
# Note: Full hMT+ complex (MT, MST, FST, V4t) extends from the sulcal fundus onto the lateral bank
# so MT is clearly visible alongside EBA (LO1, LO2, PH) and pSTS (STSdp, STSvp, TPOJ1).
ROI_HCP_PARCELS: dict[str, list[str]] = {
    "FFA": ["FFC"],
    "EBA": ["LO1", "LO2", "PH"],
    "pSTS": ["STSdp", "STSvp", "TPOJ1"],
    "V1": ["V1"],
    "MT": ["MT", "MST", "FST", "V4t"],
    "PPA": ["PHA1", "PHA2", "PHA3"],
}

# Canonical MNI stereotaxic centers (right-hemisphere x > 0; mirrored for left hemisphere)
# and approximate radius (mm), used when --parcellation mni is selected or if offline.
ROI_MNI_SPECS: dict[str, tuple[tuple[float, float, float], float]] = {
    "FFA": ((40.0, -52.0, -18.0), 11.5),
    "EBA": ((49.0, -74.0, -4.0), 11.5),
    "pSTS": ((52.0, -46.0, 11.0), 12.0),
    "V1": ((10.0, -90.0, 0.0), 16.0),
    "MT": ((46.0, -63.0, 5.0), 11.5),
    "PPA": ((28.0, -44.0, -12.0), 11.5),
}

# Figshare article 3498446 hosts HCP-MMP1.0 projected onto fsaverage (.annot files, ~4 MB)
FIGSHARE_ARTICLE_API = "https://api.figshare.com/v2/articles/3498446"
FIGSHARE_FALLBACK_FILES = [
    "https://ndownloader.figshare.com/files/5528816",
    "https://ndownloader.figshare.com/files/5528819",
]

CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "hcp_mmp1"


def hex_to_rgb01(hex_color: str) -> np.ndarray:
    """Convert a '#rrggbb' hex string to a float RGB array in [0, 1]."""
    return np.array(mcolors.to_rgb(hex_color), dtype=np.float64)


def _find_existing_annot_pair() -> tuple[Path, Path] | None:
    """Search local cache and common FreeSurfer/MNE directories for HCPMMP1 .annot files."""
    candidates = [CACHE_DIR]
    for env_var in ("SUBJECTS_DIR", "FREESURFER_SUBJECTS_DIR"):
        env_val = os.getenv(env_var)
        if env_val:
            candidates.append(Path(env_val) / "fsaverage" / "label")
    mne_root = Path.home() / "mne_data"
    if mne_root.exists():
        candidates.extend(
            [
                mne_root / "MNE-fsaverage-data" / "fsaverage" / "label",
                mne_root / "MNE-sample-data" / "subjects" / "fsaverage" / "label",
            ]
        )

    for folder in candidates:
        lh = folder / "lh.HCPMMP1.annot"
        rh = folder / "rh.HCPMMP1.annot"
        if lh.is_file() and rh.is_file():
            return lh, rh
    return None


def _detect_annot_hemi(annot_path: Path) -> Literal["lh", "rh"]:
    """Inspect label prefixes inside an HCPMMP1 .annot file to confirm hemisphere."""
    _, _, names = nib.freesurfer.io.read_annot(str(annot_path))
    for raw in names:
        label = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        if label.startswith("L_"):
            return "lh"
        if label.startswith("R_"):
            return "rh"
    raise ValueError(f"Could not determine hemisphere for {annot_path}")


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    try:
        import requests

        with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as out:
                for chunk in resp.iter_content(chunk_size=128 * 1024):
                    if chunk:
                        out.write(chunk)
        return
    except ImportError:
        pass
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        out.write(resp.read())


def ensure_hcp_annot_files() -> tuple[Path, Path]:
    """Return paths to (lh.HCPMMP1.annot, rh.HCPMMP1.annot), downloading (~4 MB) if needed."""
    existing = _find_existing_annot_pair()
    if existing is not None:
        return existing

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lh_dest = CACHE_DIR / "lh.HCPMMP1.annot"
    rh_dest = CACHE_DIR / "rh.HCPMMP1.annot"

    print("Downloading Glasser HCP-MMP1.0 fsaverage parcellation (~4 MB)...")
    # 1. Try MNE's official fetcher into local cache (avoids 1.65 GB sample dataset)
    try:
        import mne

        mne_subjects = CACHE_DIR.parent / "subjects"
        (mne_subjects / "fsaverage" / "label").mkdir(parents=True, exist_ok=True)
        mne.datasets.fetch_hcp_mmp_parcellation(
            subjects_dir=mne_subjects, accept=True, verbose=False, combine=False
        )
        mne_lh = mne_subjects / "fsaverage" / "label" / "lh.HCPMMP1.annot"
        mne_rh = mne_subjects / "fsaverage" / "label" / "rh.HCPMMP1.annot"
        if mne_lh.is_file() and mne_rh.is_file():
            mne_lh.replace(lh_dest)
            mne_rh.replace(rh_dest)
            return lh_dest, rh_dest
    except Exception:
        pass

    # 2. Try Figshare API / direct file downloads
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
        try:
            import requests

            article = requests.get(FIGSHARE_ARTICLE_API, headers=headers, timeout=30).json()
        except ImportError:
            req = urllib.request.Request(FIGSHARE_ARTICLE_API, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                article = json.loads(resp.read().decode("utf-8"))
        for file_info in article.get("files", []):
            name = file_info.get("name", "")
            if name in ("lh.HCPMMP1.annot", "rh.HCPMMP1.annot"):
                _download_file(file_info["download_url"], CACHE_DIR / name)
    except Exception:
        tmp_files = []
        for idx, url in enumerate(FIGSHARE_FALLBACK_FILES):
            tmp_path = CACHE_DIR / f"_tmp_{idx}.annot"
            _download_file(url, tmp_path)
            tmp_files.append(tmp_path)
        for tmp_path in tmp_files:
            hemi = _detect_annot_hemi(tmp_path)
            tmp_path.replace(lh_dest if hemi == "lh" else rh_dest)

    if not (lh_dest.is_file() and rh_dest.is_file()):
        raise FileNotFoundError("Failed to download HCPMMP1 .annot files.")
    return lh_dest, rh_dest


def get_hcp_parcel_vertices(
    mesh: str = "fsaverage6",
    hemi: Literal["left", "right", "both"] = "both",
) -> dict[str, np.ndarray]:
    """Map HCP-MMP1 parcel names (e.g. 'V1', 'FFC', 'MT') to vertex indices on fsaverage."""
    if mesh not in FSAVERAGE_SIZES:
        raise ValueError(f"Unsupported mesh '{mesh}'. Choose from {list(FSAVERAGE_SIZES)}")

    if hemi == "both":
        left_map = get_hcp_parcel_vertices(mesh=mesh, hemi="left")
        right_map = get_hcp_parcel_vertices(mesh=mesh, hemi="right")
        return {k: np.concatenate([left_map[k], right_map[k]]) for k in left_map}

    lh_path, rh_path = ensure_hcp_annot_files()
    annot_path = lh_path if hemi == "left" else rh_path
    labels, _, names = nib.freesurfer.io.read_annot(str(annot_path))

    n_verts = FSAVERAGE_SIZES[mesh]
    offset = n_verts if hemi == "right" else 0
    hemi_labels = labels[:n_verts]

    parcel_to_verts: dict[str, np.ndarray] = {}
    for idx, raw_name in enumerate(names):
        name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        if name in ("???", "unknown", "Medial_Wall"):
            continue
        clean = re.sub(r"^[LR]_", "", name).replace("_ROI", "")
        verts = np.where(hemi_labels == idx)[0] + offset
        parcel_to_verts[clean] = verts

    return parcel_to_verts


def load_brain_mesh(
    mesh: str = "fsaverage6",
    inflate: Literal["none", "slight", "half", "full"] = "slight",
    hemisphere_gap: float = 1.5,
) -> dict[str, dict[str, np.ndarray]]:
    """Load left, right, and combined cortical surface geometry + sulcal depth maps."""
    if mesh not in FSAVERAGE_SIZES:
        raise ValueError(f"Unsupported mesh '{mesh}'. Choose from {list(FSAVERAGE_SIZES)}")

    inflate_alpha_map = {
        "none": 0.0,
        "slight": 0.25,
        "half": 0.50,
        "full": 1.0,
    }
    if inflate not in inflate_alpha_map:
        raise ValueError(
            f"inflate must be 'none', 'slight', 'half', or 'full' (got {inflate!r})"
        )
    alpha = inflate_alpha_map[inflate]

    fs_surf = datasets.fetch_surf_fsaverage(mesh=mesh)
    out: dict[str, dict[str, np.ndarray]] = {}

    for hemi in ("left", "right"):
        pial_coords, faces = surface.load_surf_mesh(fs_surf[f"pial_{hemi}"])
        infl_coords, _ = surface.load_surf_mesh(fs_surf[f"infl_{hemi}"])
        sulc = surface.load_surf_data(fs_surf[f"sulc_{hemi}"])

        pial_coords = np.array(pial_coords, dtype=np.float64, copy=True)
        infl_coords = np.array(infl_coords, dtype=np.float64, copy=True)
        faces = np.array(faces, dtype=np.int32, copy=True)
        sulc = np.array(sulc, dtype=np.float64, copy=True)

        coords = alpha * infl_coords + (1.0 - alpha) * pial_coords

        # Separate hemispheres cleanly along X so surfaces do not intersect
        if alpha > 0.0 or hemisphere_gap != 0.0:
            if hemi == "left":
                coords[:, 0] = coords[:, 0] - coords[:, 0].max() - hemisphere_gap
            else:
                coords[:, 0] = coords[:, 0] - coords[:, 0].min() + hemisphere_gap

        out[hemi] = {
            "coords": coords,
            "pial_coords": pial_coords,
            "faces": faces,
            "sulc": sulc,
        }

    n_left = len(out["left"]["coords"])
    out["both"] = {
        "coords": np.vstack([out["left"]["coords"], out["right"]["coords"]]),
        "pial_coords": np.vstack([out["left"]["pial_coords"], out["right"]["pial_coords"]]),
        "faces": np.vstack([out["left"]["faces"], out["right"]["faces"] + n_left]),
        "sulc": np.concatenate([out["left"]["sulc"], out["right"]["sulc"]]),
    }
    return out


def get_roi_vertex_indices(
    mesh_data: dict[str, dict[str, np.ndarray]],
    mesh_name: str = "fsaverage6",
    hemi: Literal["left", "right", "both"] = "both",
    parcellation: Literal["hcp", "mni"] = "hcp",
    roi_Colors: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Return vertex indices (indexed into `mesh_data[hemi]['coords']`) for each ROI."""
    rois = list((roi_Colors or ROI_COLORS).keys())
    n_hemi = FSAVERAGE_SIZES[mesh_name]

    if parcellation == "hcp":
        try:
            parcel_map = get_hcp_parcel_vertices(mesh=mesh_name, hemi=hemi)
            roi_verts: dict[str, np.ndarray] = {}
            for roi in rois:
                parcels = ROI_HCP_PARCELS[roi]
                idx_list = [parcel_map[p] for p in parcels if p in parcel_map]
                if not idx_list:
                    raise KeyError(f"Parcels {parcels} for ROI '{roi}' not found.")
                verts = np.concatenate(idx_list)
                # When plotting right hemisphere alone, shift global [n_hemi..2*n_hemi) to [0..n_hemi)
                if hemi == "right":
                    verts = verts - n_hemi
                roi_verts[roi] = np.unique(verts)
            return roi_verts
        except Exception as exc:
            print(
                f"[Warning] HCP-MMP1 parcellation unavailable ({exc}). "
                "Falling back to canonical MNI coordinate spheres."
            )

    # Spherical MNI coordinate fallback on unshifted pial surface coordinates
    pial = mesh_data[hemi]["pial_coords"]
    tree = cKDTree(pial)
    roi_verts = {}
    for roi in rois:
        (rx, ry, rz), radius = ROI_MNI_SPECS[roi]
        centers = []
        if hemi in ("left", "both"):
            centers.append([- abs(rx), ry, rz])
        if hemi in ("right", "both"):
            centers.append([abs(rx), ry, rz])
        matched: list[int] = []
        for c in centers:
            matched.extend(tree.query_ball_point(c, r=radius))
        roi_verts[roi] = np.array(sorted(set(matched)), dtype=np.int64)
    return roi_verts


def compute_sulcal_gray_colors(
    sulc: np.ndarray,
    cortex_light: float = 0.72,
    cortex_dark: float = 0.34,
) -> np.ndarray:
    """Build an (N_vertices, 3) uint8 neutral gray RGB array shaded by sulcal depth."""
    lo, hi = np.percentile(sulc, [2, 98])
    sulc_norm = np.clip((sulc - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    gray_level = cortex_light - sulc_norm * (cortex_light - cortex_dark)
    rgb = np.column_stack([gray_level, gray_level, gray_level])
    return (rgb * 255.0).round().astype(np.uint8)


def compute_vertex_colors(
    sulc: np.ndarray,
    roi_vertices: dict[str, np.ndarray],
    roi_colors: dict[str, str] = ROI_COLORS,
    sulc_blend: float = 0.18,
    cortex_light: float = 0.68,
    cortex_dark: float = 0.34,
) -> np.ndarray:
    """Build an (N_vertices, 3) uint8 RGB array combining sulcal cortex shading and ROI colors."""
    lo, hi = np.percentile(sulc, [2, 98])
    sulc_norm = np.clip((sulc - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    gray_level = cortex_light - sulc_norm * (cortex_light - cortex_dark)
    rgb = np.column_stack([gray_level, gray_level, gray_level])

    # Paint each ROI with its target hex color, preserving subtle 3D sulcal relief
    for roi, verts in roi_vertices.items():
        if len(verts) == 0 or roi not in roi_colors:
            continue
        target_rgb = hex_to_rgb01(roi_colors[roi])
        relief = (1.0 - sulc_blend) + sulc_blend * (1.15 - 0.45 * sulc_norm[verts])
        rgb[verts] = np.clip(target_rgb[None, :] * relief[:, None], 0.0, 1.0)

    return (rgb * 255.0).round().astype(np.uint8)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Cubic Hermite C1 smooth interpolation on [edge0, edge1]."""
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_mesh_smoothing_operator(n_verts: int, faces: np.ndarray) -> sparse.csr_matrix:
    """Build a row-normalized 1-ring neighborhood averaging matrix D^-1 (A + I) on the cortical surface."""
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    self_idx = np.arange(n_verts, dtype=np.int32)
    rows = np.concatenate([f0, f1, f1, f2, f2, f0, self_idx])
    cols = np.concatenate([f1, f0, f2, f1, f0, f2, self_idx])
    vals = np.ones(len(rows), dtype=np.float64)

    adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0  # Deduplicate shared triangle edges
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = sparse.diags(1.0 / np.maximum(deg, 1.0))
    return (inv_deg @ adj).tocsr()


def compute_smooth_rgba_colors(
    faces: np.ndarray,
    sulc: np.ndarray,
    roi_vertices: dict[str, np.ndarray],
    roi_colors: dict[str, str] = ROI_COLORS,
    *,
    glass: bool = True,
    cortex_opacity: float = 0.26,
    smooth_steps: int = 14,
    edge_lo: float = 0.16,
    edge_hi: float = 0.62,
    sulc_blend: float = 0.14,
    cortex_light: float = 0.72,
    cortex_dark: float = 0.36,
) -> np.ndarray:
    """Compute smooth, feathered per-vertex uint8 RGBA colors (N_verts, 4) on a unified cortical mesh.

    Diffuses binary ROI masks along the cortical surface graph so jagged parcel staircases become
    smooth, rounded organic contours with anti-aliased color and alpha transitions.
    """
    n_verts = len(sulc)
    lo, hi = np.percentile(sulc, [2, 98])
    sulc_norm = np.clip((sulc - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    gray_level = cortex_light - sulc_norm * (cortex_light - cortex_dark)
    gray_rgb = np.column_stack([gray_level, gray_level, gray_level])

    roi_names = [r for r in roi_colors if r in roi_vertices and len(roi_vertices[r]) > 0]
    base_alpha = float(np.clip(cortex_opacity, 0.0, 1.0)) if glass else 1.0

    if not roi_names:
        rgba = np.column_stack([gray_rgb, np.full(n_verts, base_alpha)])
        return (rgba * 255.0).round().astype(np.uint8)

    # Stack binary ROI masks into (N_verts, N_rois) and diffuse along cortical surface graph
    weights = np.zeros((n_verts, len(roi_names)), dtype=np.float64)
    for j, roi in enumerate(roi_names):
        weights[roi_vertices[roi], j] = 1.0

    if smooth_steps > 0:
        smooth_op = build_mesh_smoothing_operator(n_verts, faces)
        for _ in range(smooth_steps):
            weights = smooth_op @ weights
        # Normalize each ROI by its own interior peak so compact ROIs (e.g. MT, FFA) stay
        # 100% opaque and never get dimmed or overpowered by larger neighbors (e.g. V1, EBA).
        for j, roi in enumerate(roi_names):
            orig_verts = roi_vertices[roi]
            peak = float(np.percentile(weights[orig_verts, j], 90)) if len(orig_verts) > 0 else 1.0
            if peak > 1e-6:
                weights[:, j] = np.clip(weights[:, j] / peak, 0.0, 1.0)

    # Total ROI coverage (summing before smoothstep prevents opacity dips between adjacent ROIs)
    total_w = np.clip(weights.sum(axis=1), 0.0, 1.0)
    if smooth_steps > 0:
        roi_mask_smooth = _smoothstep(edge_lo, edge_hi, total_w)
    else:
        roi_mask_smooth = (total_w > 0.5).astype(np.float64)

    # Compute smooth color blend across ROIs (sharpened so adjacent ROIs keep crisp distinct hues)
    palette = np.vstack([hex_to_rgb01(roi_colors[r]) for r in roi_names])  # (K, 3)
    w_sharp = weights ** 3.5
    w_sum = w_sharp.sum(axis=1, keepdims=True)
    w_norm = np.divide(w_sharp, w_sum, out=np.zeros_like(w_sharp), where=w_sum > 1e-12)
    mixed_roi_rgb = w_norm @ palette  # (N_verts, 3)

    # Add gentle sulcal relief inside ROIs so 3D folds remain subtly visible
    relief = (1.0 - sulc_blend) + sulc_blend * (1.12 - 0.38 * sulc_norm)
    shaded_roi_rgb = np.clip(mixed_roi_rgb * relief[:, None], 0.0, 1.0)

    # Blend smoothly between Glass Cortex gray and ROI color, and ramp alpha from cortex_opacity -> 1.0
    m = roi_mask_smooth[:, None]
    final_rgb = (1.0 - m) * gray_rgb + m * shaded_roi_rgb
    final_alpha = base_alpha + roi_mask_smooth * (1.0 - base_alpha)

    rgba = np.column_stack([np.clip(final_rgb, 0.0, 1.0), np.clip(final_alpha, 0.0, 1.0)])
    return (rgba * 255.0).round().astype(np.uint8)
