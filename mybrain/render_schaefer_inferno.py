#!/usr/bin/env python3
"""Render a rotating glass cortex with synthetic Schaefer-1000 inferno activation."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib import colormaps
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
from nilearn import datasets, surface
from PIL import Image
from scipy.spatial import cKDTree

from roi_config import (
    build_mesh_smoothing_operator,
    compute_sulcal_gray_colors,
    load_brain_mesh,
)

ROOT = Path(__file__).resolve().parent.parent
ATLAS_DIR = ROOT / "mybrain" / "atlas"
OUT_DIR = ROOT / "assets"
N_FRAMES = 200
FPS = 20


def load_schaefer1000(mesh_name: str):
    labels = []
    names = []
    fs6 = datasets.fetch_surf_fsaverage(mesh="fsaverage6")
    target = datasets.fetch_surf_fsaverage(mesh=mesh_name)
    for hemi, prefix in (("left", "lh"), ("right", "rh")):
        p = ATLAS_DIR / f"{prefix}.Schaefer2018_1000Parcels_7Networks_order.annot"
        annotation, _, raw_names = nib.freesurfer.io.read_annot(str(p))
        if len(annotation) != 40962 or len(raw_names) != 501:
            raise ValueError(f"Unexpected atlas dimensions in {p}")
        if mesh_name != "fsaverage6":
            source_sphere, _ = surface.load_surf_mesh(fs6[f"sphere_{hemi}"])
            target_sphere, _ = surface.load_surf_mesh(target[f"sphere_{hemi}"])
            nearest = cKDTree(source_sphere).query(target_sphere, k=1)[1]
            annotation = annotation[nearest]
        # Atlas index zero is the medial wall; each hemisphere has 500 parcels.
        ids = annotation.astype(np.int16) - 1
        ids[annotation == 0] = -1
        if len(np.unique(ids[ids >= 0])) != 500:
            raise ValueError(f"Projection to {mesh_name} lost a Schaefer parcel in {hemi}")
        if hemi == "right":
            ids[ids >= 0] += 500
        labels.append(ids)
        names.extend(
            (name.decode("utf-8") if isinstance(name, bytes) else str(name))
            for name in raw_names[1:]
        )
    return np.concatenate(labels), names


def make_activation_sequence(n_parcels: int = 1000) -> np.ndarray:
    """Smooth random, periodic parcel activity in [0, 1]; deterministic and seamless."""
    rng = np.random.default_rng(8741)
    t = np.arange(N_FRAMES, dtype=np.float32)[:, None]
    wave = np.zeros((N_FRAMES, n_parcels), dtype=np.float32)
    for harmonic in range(1, 4):
        amp = rng.normal(0, 1 / harmonic**0.8, n_parcels)
        phase = rng.uniform(0, 2 * np.pi, n_parcels)
        wave += amp[None, :] * np.cos(2 * np.pi * harmonic * t / N_FRAMES + phase[None, :])
    lo, hi = wave.min(axis=0, keepdims=True), wave.max(axis=0, keepdims=True)
    wave = (wave - lo) / (hi - lo + 1e-8)
    # Smooth sparse recruitment gives regions visible on/off-like cycles.
    gate = np.clip((wave - 0.43) / 0.57, 0, 1)
    return (gate * gate * (3 - 2 * gate)).astype(np.float32)


def build_renderer(size: int = 600, colormap: str = "inferno"):
    mesh_name = "fsaverage5"
    mesh = load_brain_mesh(mesh=mesh_name, inflate="slight")
    coords = mesh["both"]["coords"]
    faces = mesh["both"]["faces"]
    sulc = mesh["both"]["sulc"]
    parcel_ids, names = load_schaefer1000(mesh_name)
    if len(parcel_ids) != len(coords) or len(names) != 1000:
        raise ValueError("Schaefer labels do not match the fsaverage6 mesh")

    face_ids = parcel_ids[faces]
    face_valid = face_ids >= 0
    face_coverage = face_valid.sum(axis=1) / 3.0
    smooth_operator = build_mesh_smoothing_operator(len(coords), faces)

    tri = coords[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    split = len(mesh["left"]["coords"])
    face_centers = tri.mean(axis=1)
    face_hemi = (faces[:, 0] >= split).astype(np.int8)
    centers = np.vstack((mesh["left"]["coords"].mean(axis=0), mesh["right"]["coords"].mean(axis=0)))
    radial = face_centers - centers[face_hemi]
    normals[(normals * radial).sum(axis=1) < 0] *= -1
    vertex_normals = np.zeros_like(coords)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], normals)
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-8)
    light = np.asarray([-0.38, -0.52, 0.76], dtype=np.float64)
    light /= np.linalg.norm(light)
    relief = 0.7 + 0.3 * np.abs(vertex_normals @ light)

    base = compute_sulcal_gray_colors(sulc).astype(np.float32) / 255
    base_vertex = np.clip(base * relief[:, None], 0, 1)
    base_face = base_vertex[faces].mean(axis=1)
    inferno = colormaps[colormap](np.linspace(0, 1, 256))[:, :3]

    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100, facecolor=(1, 1, 1, 0))
    ax = fig.add_axes((0, 0, 1, 1), projection="3d", facecolor=(1, 1, 1, 0))
    ax.set_axis_off()
    ax.set_xlim(coords[:, 0].min(), coords[:, 0].max())
    ax.set_ylim(coords[:, 1].min(), coords[:, 1].max())
    ax.set_zlim(coords[:, 2].min(), coords[:, 2].max())
    ax.set_box_aspect(np.ptp(coords, axis=0), zoom=1.26)
    ax.view_init(elev=11, azim=-145)
    poly = Poly3DCollection(
        tri,
        linewidths=0,
        antialiased=False,
        zsort="average",
        edgecolors="none",
    )
    ax.add_collection3d(poly)
    return (
        fig,
        ax,
        poly,
        base_face,
        face_coverage,
        parcel_ids,
        faces,
        inferno,
        names,
        make_activation_sequence(),
        smooth_operator,
        normals,
    )


def update_frame(renderer, frame_index: int, azimuth: float):
    (fig, ax, poly, base, face_coverage, parcel_ids, faces, inferno, _,
     activation_sequence, smooth_operator, _) = renderer
    vertex_values = np.zeros(len(parcel_ids), dtype=np.float32)
    valid = parcel_ids >= 0
    vertex_values[valid] = activation_sequence[frame_index, parcel_ids[valid]]
    for _ in range(2):
        vertex_values = smooth_operator @ vertex_values
    values = vertex_values[faces].mean(axis=1)
    activated = np.clip((values - 0.04) / 0.76, 0, 1) * face_coverage
    hot = inferno[np.clip((values * 255).astype(np.int16), 0, 255)]
    blend = activated[:, None] * 0.92
    rgb = base * (1 - blend) + hot * blend
    # Keep every cortical triangle visible: zero alpha on medial-wall faces created
    # transparent pinholes. A stable glass opacity also avoids camera-angle fades.
    alpha = 0.62 + 0.28 * activated
    shaded = np.column_stack((np.clip(rgb, 0, 1), alpha))
    poly.set_facecolors(shaded)
    ax.view_init(elev=11, azim=azimuth)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render a single preview still only.")
    parser.add_argument("--size", type=int, default=600, help="Final output size in pixels.")
    parser.add_argument("--supersample", type=float, default=1.5, help="Render above output resolution, then downsample for smoother edges.")
    parser.add_argument("--colormap", choices=["inferno", "magma"], default="inferno")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_size = int(round(args.size * args.supersample))
    renderer = build_renderer(render_size, args.colormap)
    fig = renderer[0]
    if args.preview:
        img = Image.fromarray(update_frame(renderer, 37, -145), "RGBA")
        img = img.resize((args.size, args.size), Image.Resampling.LANCZOS)
        img.save(OUT_DIR / f"schaefer-{args.colormap}-preview.png", optimize=True)
        print(f"Wrote assets/schaefer-{args.colormap}-preview.png")
        plt.close(fig)
        return

    frames = []
    for i in range(N_FRAMES):
        arr = update_frame(renderer, i, -145 + 360 * i / N_FRAMES)
        frame = Image.fromarray(arr, "RGBA").resize((args.size, args.size), Image.Resampling.LANCZOS)
        frames.append(frame)
        if i % 20 == 0:
            print(f"Rendered {i + 1}/{N_FRAMES}", flush=True)
    poster_path = OUT_DIR / f"tmp-brain-poster-schaefer-{args.colormap}.png"
    webp_path = OUT_DIR / f"tmp-brain-rotation-schaefer-{args.colormap}.webp"
    gif_path = OUT_DIR / f"tmp-brain-rotation-schaefer-{args.colormap}.gif"
    frames[0].save(poster_path, optimize=True)
    frames[0].save(
        webp_path,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        quality=84,
        method=4,
    )
    # A GIF is kept as a local fallback; the page uses WebP for smooth alpha.
    gif_frames = []
    for frame in frames:
        rgb = Image.new("RGB", frame.size, (248, 251, 253))
        rgb.paste(frame, mask=frame.getchannel("A"))
        gif_frames.append(rgb.quantize(colors=256, method=Image.Quantize.FASTOCTREE))
    gif_frames[0].save(
        gif_path, save_all=True, append_images=gif_frames[1:],
        duration=1000 // FPS, loop=0, optimize=True,
    )
    plt.close(fig)
    print(f"Wrote Schaefer-1000 {args.colormap} GIF/WebP and poster.")


if __name__ == "__main__":
    main()
