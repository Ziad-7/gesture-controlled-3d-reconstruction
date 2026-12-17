"""Mesh-quality metrics and automatic artifact detection.

Topology: triangle/vertex counts, watertightness, holes (boundary loops),
non-manifold edges, connected components, degenerate triangles.

Geometry (vs. the cleaned point cloud, in units of the median point spacing):

* accuracy      - distance from the mesh surface to the nearest input point
* completeness  - distance from each input point to the mesh surface
* precision / recall / F-score at tolerance ``tau`` (Knapitsch et al., 2017)
* unsupported area - mesh area farther than ``far`` from every input point,
  i.e. surface the reconstruction *estimated* where no data existed.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# More boundary loops than this means the surface is shredded by noise.
SHREDDED_HOLES = 50
# Median plane-fit residual / spacing; a clean cloud sits around 0.6 (see normals.py).
NOISY_RATIO = 0.7


def edge_topology(mesh: trimesh.Trimesh) -> dict:
    edges = mesh.edges_sorted
    if len(edges) == 0:
        return {"edges": 0, "boundary_edges": np.zeros((0, 2), int), "non_manifold_edges": 0}
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "edges": len(unique),
        "boundary_edges": unique[counts == 1],
        "non_manifold_edges": int((counts > 2).sum()),
    }


def boundary_loops(boundary_edges: np.ndarray) -> list[np.ndarray]:
    """Vertex indices of each hole (connected set of boundary edges)."""
    if len(boundary_edges) == 0:
        return []
    verts, inverse = np.unique(boundary_edges, return_inverse=True)
    inverse = inverse.reshape(-1, 2)
    n = len(verts)
    graph = coo_matrix((np.ones(len(inverse)), (inverse[:, 0], inverse[:, 1])), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    return [verts[labels == i] for i in range(count)]


def surface_samples(mesh: trimesh.Trimesh, count: int, seed: int = 0) -> np.ndarray:
    samples, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return np.asarray(samples)


def _stats(values: np.ndarray, scale: float) -> dict:
    if len(values) == 0:
        return {"mean": None, "median": None, "p95": None}
    scaled = values / scale
    return {
        "mean": float(np.mean(scaled)),
        "median": float(np.median(scaled)),
        "p95": float(np.percentile(scaled, 95)),
    }


def mesh_quality(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    spacing: float,
    *,
    tau_factor: float = 2.0,
    far_factor: float = 5.0,
    samples: int = 100_000,
    seed: int = 0,
) -> dict:
    """All metrics for one mesh. Distances are reported in multiples of ``spacing``."""
    topo = edge_topology(mesh)
    loops = boundary_loops(topo["boundary_edges"])
    areas = mesh.area_faces
    total_area = float(areas.sum())
    degenerate = int((areas <= 1e-12 * max(total_area, 1e-12)).sum())
    components = len(mesh.split(only_watertight=False)) if len(mesh.faces) else 0

    edge_lengths = mesh.edges_unique_length
    median_edge = float(np.median(edge_lengths)) if len(edge_lengths) else 0.0
    spikes = int((edge_lengths > 10 * median_edge).sum()) if median_edge > 0 else 0

    tau = tau_factor * spacing
    far = far_factor * spacing
    surf = surface_samples(mesh, samples, seed)
    acc, _ = cKDTree(points).query(surf)
    comp, _ = cKDTree(surf).query(points)
    precision = float(np.mean(acc < tau))
    recall = float(np.mean(comp < tau))
    fscore = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    face_dist, _ = cKDTree(points).query(mesh.triangles_center)
    unsupported_area = float(areas[face_dist > far].sum())

    watertight = bool(mesh.is_watertight)
    return {
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.faces),
        "watertight": watertight,
        "winding_consistent": bool(mesh.is_winding_consistent),
        "euler_number": int(mesh.euler_number),
        "components": int(components),
        "holes": len(loops),
        "boundary_edges": len(topo["boundary_edges"]),
        "non_manifold_edges": topo["non_manifold_edges"],
        "degenerate_triangles": degenerate,
        "spike_edges": spikes,
        "surface_area": total_area,
        "volume": float(mesh.volume) if watertight else None,
        "bbox_extent": [float(x) for x in mesh.extents],
        "spacing": float(spacing),
        "tau": float(tau),
        "accuracy": _stats(acc, spacing),
        "completeness": _stats(comp, spacing),
        "precision": precision,
        "recall": recall,
        "fscore": float(fscore),
        "unsupported_area_fraction": unsupported_area / total_area if total_area > 0 else 0.0,
    }


def detect_artifacts(quality: dict, *, roughness_ratio: float | None = None) -> list[str]:
    """Human-readable list of visible artifacts / quality problems."""
    out: list[str] = []
    if quality["holes"] > SHREDDED_HOLES:
        out.append(
            f"shredded surface: {quality['holes']} small holes, the mesh traces point noise "
            "(use --method poisson or more smoothing)"
        )
    iou = quality.get("silhouette_iou")
    if iou is not None and iou < 0.9:
        out.append(f"silhouette differs from the photos (IoU {iou:.2f})")
    if not quality["watertight"]:
        out.append(f"not watertight: {quality['holes']} hole(s), {quality['boundary_edges']} boundary edges")
    if quality["components"] > 1:
        out.append(f"{quality['components']} disconnected pieces (floating fragments)")
    if quality["non_manifold_edges"]:
        out.append(f"{quality['non_manifold_edges']} non-manifold edges")
    if quality["degenerate_triangles"]:
        out.append(f"{quality['degenerate_triangles']} degenerate (zero-area) triangles")
    if quality["spike_edges"]:
        out.append(f"{quality['spike_edges']} spike edges (>10x median edge length)")
    if quality["unsupported_area_fraction"] > 0.05:
        out.append(
            f"{100 * quality['unsupported_area_fraction']:.0f}% of the surface is estimated "
            "without nearby points (bulges / filled-in regions)"
        )
    if quality["recall"] < 0.9:
        out.append(
            f"{100 * (1 - quality['recall']):.0f}% of points are farther than tau from the mesh "
            "(thin parts smoothed away or shape distorted)"
        )
    if roughness_ratio is not None and roughness_ratio > NOISY_RATIO:
        out.append(f"noisy point cloud: median plane-fit residual is {roughness_ratio:.2f}x the point spacing")
    return out


def grade(quality: dict) -> str:
    """Coarse label used in the summary table.

    F-score alone only compares the mesh with the (possibly noisy) input
    points, so a surface that traces every noisy point scores well. Topology
    and, when object masks exist, silhouette IoU against the photos cap it.
    """
    f = quality["fscore"]
    level = 2 if f >= 0.85 and quality["unsupported_area_fraction"] < 0.15 else (1 if f >= 0.6 else 0)
    if quality["holes"] > SHREDDED_HOLES or quality["components"] > 5:
        level = 0
    elif quality["holes"] > 10 or quality["components"] > 1 or quality["non_manifold_edges"]:
        level = min(level, 1)
    iou = quality.get("silhouette_iou")
    if iou is not None:
        if iou < 0.7:
            level = 0
        elif iou < 0.9:
            level = min(level, 1)
    return ("poor", "fair", "good")[level]
