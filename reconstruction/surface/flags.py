"""Locate missing / distorted areas and route them to R1 or R2.

Region types
------------
``missing``      mesh area with no input points nearby (Poisson filled it in)
``hole``         boundary loop of an open mesh (SDF method or trimmed mesh)
``distorted``    input points the mesh does not follow (thin parts, bad depth)
``noisy``        points whose neighbourhood is far from planar (triangulation noise)

Routing rule: a region seen by fewer than ``min_views`` registered cameras is
a *coverage* problem, so it goes to R1 (take more photos of that side). A
region that enough cameras saw but that still has no or bad points is a
*matching / triangulation* problem, so it goes to R2. Visibility is a
frustum + facing test without occlusion, so it is an upper bound.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .cleaning import cluster_labels
from .io import Camera
from .quality import boundary_loops, edge_topology


def views_seeing(
    points: np.ndarray,
    normals: np.ndarray | None,
    cameras: list[Camera],
    min_fraction: float = 0.2,
) -> list[str]:
    """Registered cameras that see at least ``min_fraction`` of a region.

    A sample counts as seen when it projects inside the image, lies in front
    of the camera and (if a normal is given) faces it. Testing every sample
    with its own normal keeps large or curved regions meaningful, where a
    single centroid + mean normal would not be.
    """
    points = np.atleast_2d(points)
    names = []
    for cam in cameras:
        if not cam.registered:
            continue
        uv, z = cam.project(points)
        seen = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        if normals is not None:
            seen &= np.einsum("ij,ij->i", np.atleast_2d(normals), cam.center - points) > 0
        if seen.mean() >= min_fraction:
            names.append(cam.name)
    return names


def _route(kind: str, views: list[str], cameras: list[Camera], min_views: int) -> tuple[str, str]:
    if not cameras:
        return "R2", "no camera poses supplied, so coverage cannot be checked"
    if len(views) < min_views:
        return "R1", f"seen by only {len(views)} view(s); photograph this side of the object"
    reasons = {
        "missing": "no points despite coverage; check matches (texture-less or reflective surface?)",
        "hole": "no points despite coverage; check matches (texture-less or reflective surface?)",
        "distorted": "points disagree with the surface; check poses / triangulation for these views",
        "noisy": "noisy triangulation; check reprojection error / RANSAC threshold for these views",
    }
    return "R2", f"seen by {len(views)} views but {reasons[kind]}"


def _region(kind, samples, normals, size, unit, cameras, min_views) -> dict:
    views = views_seeing(samples, normals, cameras)
    target, message = _route(kind, views, cameras, min_views)
    return {
        "type": kind,
        "target": target,
        "centroid": [float(x) for x in samples.mean(axis=0)],
        "size": float(size),
        "size_unit": unit,
        "views_seeing": views,
        "message": message,
    }


def _face_regions(mesh, mask, radius, min_area, kind, cameras, min_views) -> list[dict]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    centers = mesh.triangles_center[idx]
    labels = cluster_labels(centers, radius)
    areas = mesh.area_faces[idx]
    normals = mesh.face_normals[idx]
    out = []
    for label in np.unique(labels):
        sel = labels == label
        area = areas[sel].sum()
        if area < min_area:
            continue
        out.append(_region(kind, centers[sel], normals[sel], area, "area", cameras, min_views))
    return out


def _point_regions(points, normals, mask, radius, min_points, kind, cameras, min_views) -> list[dict]:
    idx = np.flatnonzero(mask)
    if len(idx) < min_points:
        return []
    labels = cluster_labels(points[idx], radius)
    out = []
    for label in np.unique(labels):
        sel = idx[labels == label]
        if len(sel) < min_points:
            continue
        region_normals = normals[sel] if normals is not None else None
        out.append(_region(kind, points[sel], region_normals, len(sel), "points", cameras, min_views))
    return out


def find_flags(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray | None,
    roughness: np.ndarray | None,
    cameras: list[Camera],
    spacing: float,
    *,
    tau_factor: float = 2.0,
    far_factor: float = 5.0,
    min_views: int = 3,
    min_area_fraction: float = 0.01,
    min_points_fraction: float = 0.005,
    noise_factor: float = 1.0,
) -> list[dict]:
    flags: list[dict] = []
    total_area = float(mesh.area)
    min_area = min_area_fraction * total_area
    min_points = max(20, int(min_points_fraction * len(points)))
    radius = 4.0 * spacing
    median_edge = float(np.median(mesh.edges_unique_length))

    face_dist, _ = cKDTree(points).query(mesh.triangles_center)
    flags += _face_regions(
        mesh,
        face_dist > far_factor * spacing,
        max(radius, 2 * median_edge),
        min_area,
        "missing",
        cameras,
        min_views,
    )

    for loop in boundary_loops(edge_topology(mesh)["boundary_edges"]):
        perimeter = len(loop) * median_edge
        if perimeter < 10 * spacing:
            continue
        flags.append(
            _region("hole", mesh.vertices[loop], mesh.vertex_normals[loop], perimeter, "perimeter", cameras, min_views)
        )

    surf, _ = trimesh.sample.sample_surface(mesh, 100_000, seed=0)
    comp, _ = cKDTree(np.asarray(surf)).query(points)
    flags += _point_regions(
        points, normals, comp > tau_factor * spacing, radius, min_points, "distorted", cameras, min_views
    )

    if roughness is not None:
        flags += _point_regions(
            points, normals, roughness > noise_factor * spacing, radius, min_points, "noisy", cameras, min_views
        )
    flags.sort(key=lambda f: (f["target"], f["type"], -f["size"]))
    return flags
