"""Synthetic R1/R2 hand-off folders for testing R3 before real data exists.

Each object is written in the exact input contract (``point_cloud.ply``,
``cameras.json``, ``images/``, ``masks/``) so the same command runs on the
real objects later. The set deliberately includes difficult and failing cases:

``blob``           textured closed shape, cameras all around (easy)
``ring``           torus: genus-1 topology, thin parts
``one_sided``      cameras only cover ~150 deg, so the back is never seen (R1 issue)
``noisy``          heavy triangulation noise + outliers (R2 issue)
``too_sparse``     registration mostly failed, only a few hundred points (fails)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh

from .io import save_cameras, save_point_cloud
from .render import orbit_cameras, render_mesh

BACKGROUND = (232, 228, 222)


def _colorize(mesh: trimesh.Trimesh, stripes: float = 6.0) -> None:
    v = mesh.vertices - mesh.vertices.mean(axis=0)
    angle = np.arctan2(v[:, 1], v[:, 0])
    height = v[:, 2] / max(np.ptp(v[:, 2]), 1e-9)
    a = 0.5 + 0.5 * np.sin(stripes * angle)
    b = 0.5 + 0.5 * np.cos(9.0 * height)
    rgb = np.stack([0.85 * a + 0.1, 0.35 + 0.4 * b, 0.9 - 0.6 * a], axis=1)
    rgba = np.concatenate([np.clip(rgb, 0, 1) * 255, np.full((len(v), 1), 255)], axis=1)
    mesh.visual.vertex_colors = rgba.astype(np.uint8)


def blob_mesh() -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    v = mesh.vertices
    theta = np.arctan2(v[:, 1], v[:, 0])
    phi = np.arccos(np.clip(v[:, 2], -1, 1))
    r = 1.0 + 0.18 * np.sin(3 * theta) * np.sin(phi) ** 2 + 0.12 * np.cos(2 * phi)
    mesh.vertices = v * r[:, None] * np.array([1.0, 0.8, 1.2])
    _colorize(mesh)
    return mesh


def ring_mesh() -> trimesh.Trimesh:
    mesh = trimesh.creation.torus(major_radius=1.0, minor_radius=0.3, major_sections=96, minor_sections=48)
    rot = trimesh.transformations.rotation_matrix(np.radians(60), [1, 0, 0])
    mesh.apply_transform(rot)
    _colorize(mesh, stripes=10.0)
    return mesh


def visible_samples(
    mesh: trimesh.Trimesh, cameras, count: int, min_views: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Surface samples seen (front-facing, in frame) by at least ``min_views`` cameras."""
    points, face_idx = trimesh.sample.sample_surface(mesh, count * 3, seed=int(rng.integers(1 << 31)))
    normals = mesh.face_normals[face_idx]
    seen = np.zeros(len(points), dtype=int)
    for cam in cameras:
        uv, z = cam.project(points)
        in_frame = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        facing = np.einsum("ij,ij->i", normals, cam.center - points) > 0
        seen += in_frame & facing
    keep = np.flatnonzero(seen >= min_views)
    keep = keep[rng.permutation(len(keep))[:count]]
    colors = mesh.visual.vertex_colors[mesh.faces[face_idx[keep]], :3].mean(axis=1) / 255.0
    return points[keep], colors


def write_object(
    root: Path,
    name: str,
    mesh: trimesh.Trimesh,
    cameras,
    *,
    points: int = 25_000,
    noise: float = 0.004,
    outlier_fraction: float = 0.02,
    keep_points: int | None = None,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(root) / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    pts, colors = visible_samples(mesh, cameras, points, 2, rng)
    pts = pts + rng.normal(scale=noise * float(np.max(mesh.extents)), size=pts.shape)
    n_out = int(outlier_fraction * len(pts))
    lo, hi = mesh.bounds
    pad = 0.5 * (hi - lo)
    outliers = rng.uniform(lo - pad, hi + pad, size=(n_out, 3))
    pts = np.vstack([pts, outliers])
    colors = np.vstack([colors, rng.uniform(0, 1, size=(n_out, 3))])
    if keep_points is not None:
        sel = rng.permutation(len(pts))[:keep_points]
        pts, colors = pts[sel], colors[sel]
    save_point_cloud(out / "point_cloud.ply", pts, colors)

    names = []
    for cam in cameras:
        img, mask = render_mesh(mesh, cam, background=BACKGROUND)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        file = f"{name}_{cam.name}.png"
        cv2.imwrite(str(out / "images" / file), img)
        cv2.imwrite(str(out / "masks" / file), mask.astype(np.uint8) * 255)
        names.append(file)
    save_cameras(
        out / "cameras.json",
        cameras,
        {
            "convention": "opencv (x right, y down, z forward); x_cam = R @ X_world + t",
            "units": "synthetic units (object about 2 units wide)",
            "up_axis": "+z",
            "source": "reconstruction.surface.synthetic (stand-in for R2 output)",
        },
        image_names=names,
    )
    return out


def _ring_of_views(count: int) -> list:
    low = orbit_cameras((0, 0, 0), 4.5, count // 2, elevation_deg=15)
    high = orbit_cameras((0, 0, 0), 4.5, count - count // 2, elevation_deg=45, start_deg=360 / count)
    cams = low + high
    for i, cam in enumerate(cams):
        cam.name = f"view_{i:03d}"
    return cams


def make_demo_dataset(root: Path, views: int = 24, seed: int = 0) -> list[Path]:
    root = Path(root)
    blob, ring = blob_mesh(), ring_mesh()
    cams = _ring_of_views(views)
    one_sided = [c for c in cams if np.degrees(np.arctan2(c.center[1], c.center[0])) % 360 <= 150]
    return [
        write_object(root, "blob", blob, cams, seed=seed),
        write_object(root, "ring", ring, cams, seed=seed + 1),
        write_object(root, "one_sided", blob, one_sided, seed=seed + 2),
        write_object(root, "noisy", blob, cams, noise=0.03, outlier_fraction=0.2, seed=seed + 3),
        write_object(root, "too_sparse", blob, cams[:3], keep_points=300, seed=seed + 4),
    ]
