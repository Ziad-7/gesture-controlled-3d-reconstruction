"""Point-cloud cleaning: outlier removal, clustering and down-sampling.

R2's point cloud is in an arbitrary (SfM) scale, so every distance threshold
here is expressed as a multiple of the cloud's own median point spacing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def median_spacing(points: np.ndarray, sample: int = 20000, seed: int = 0) -> float:
    """Median distance from a point to its nearest neighbour."""
    if len(points) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=min(sample, len(points)), replace=False)
    dist, _ = cKDTree(points).query(points[idx], k=2)
    spacing = float(np.median(dist[:, 1]))
    if spacing <= 0:
        positive = dist[:, 1][dist[:, 1] > 0]
        spacing = float(np.median(positive)) if len(positive) else 0.0
    return spacing


def clumping_ratio(points: np.ndarray) -> float:
    """90th over 10th percentile of nearest-neighbour distance.

    About 3 for evenly sampled surfaces (6 with heavy noise and outliers), and
    above 35 for triangulated features, which bunch up on textured spots.
    """
    if len(points) < 3:
        return 1.0
    dist, _ = cKDTree(points).query(points, k=2)
    low, high = np.percentile(dist[:, 1], [10, 90])
    if high <= 0:
        return 1.0
    return float(high / low) if low > 0 else float("inf")


def robust_extent(points: np.ndarray) -> float:
    """Bounding-box diagonal of the central 96% on each axis (ignores far outliers)."""
    low, high = np.percentile(points, [2, 98], axis=0)
    return float(np.linalg.norm(high - low))


def remove_duplicates(points: np.ndarray, eps: float) -> np.ndarray:
    """Mask keeping one point per ``eps``-cell (duplicates from multi-view tracks)."""
    if eps <= 0 or len(points) == 0:
        return np.ones(len(points), dtype=bool)
    keys = np.floor(points / eps).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    mask = np.zeros(len(points), dtype=bool)
    mask[first] = True
    return mask


def statistical_outlier_mask(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """Keep points whose mean k-NN distance is within ``std_ratio`` std of the global mean."""
    if len(points) <= k:
        return np.ones(len(points), dtype=bool)
    dist, _ = cKDTree(points).query(points, k=k + 1)
    mean_dist = dist[:, 1:].mean(axis=1)
    threshold = mean_dist.mean() + std_ratio * mean_dist.std()
    return mean_dist <= threshold


def cluster_labels(points: np.ndarray, radius: float) -> np.ndarray:
    """Connected components of the ``radius``-neighbourhood graph."""
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    else:
        graph = coo_matrix((n, n), dtype=np.int8)
    _, labels = connected_components(graph, directed=False)
    return labels


def main_cluster_mask(points: np.ndarray, radius: float, min_fraction: float = 0.1) -> np.ndarray:
    """Keep clusters with at least ``min_fraction`` of the largest cluster's size.

    This drops background fragments and floating blobs that survive the
    statistical filter (e.g. points triangulated on the table or the wall).
    """
    labels = cluster_labels(points, radius)
    if len(labels) == 0:
        return np.zeros(0, dtype=bool)
    counts = np.bincount(labels)
    keep = counts >= max(1, min_fraction * counts.max())
    return keep[labels]


def voxel_downsample(
    points: np.ndarray, colors: np.ndarray | None, voxel: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """Average points (and colours) that fall into the same voxel."""
    if voxel <= 0 or len(points) == 0:
        return points, colors
    keys = np.floor((points - points.min(axis=0)) / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    out = np.zeros((len(counts), 3))
    np.add.at(out, inverse, points)
    out /= counts[:, None]
    out_colors = None
    if colors is not None:
        out_colors = np.zeros((len(counts), 3))
        np.add.at(out_colors, inverse, colors)
        out_colors /= counts[:, None]
    return out, out_colors


@dataclass
class CleaningResult:
    points: np.ndarray
    colors: np.ndarray | None
    spacing: float
    steps: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"spacing": self.spacing, "points_out": len(self.points), "steps": self.steps}


def clean_point_cloud(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    sor_k: int = 20,
    sor_std_ratio: float = 2.0,
    cluster_radius_factor: float = 4.0,
    min_cluster_fraction: float = 0.1,
    voxel_factor: float = 0.0,
    clump_ratio: float = 10.0,
    clump_merge_fraction: float = 0.01,
) -> CleaningResult:
    """Run the cleaning chain and record how many points each step removed.

    Clouds with ``clumping_ratio`` above ``clump_ratio`` are first merged into
    cells of ``clump_merge_fraction`` of the object size. Otherwise the clumps
    set the median spacing, and every threshold built on it is far too small
    for the rest of the object. Evenly sampled clouds skip this step.
    """
    steps: list[dict] = []

    def apply(name: str, mask: np.ndarray) -> None:
        nonlocal points, colors
        steps.append({"step": name, "before": len(points), "removed": int((~mask).sum())})
        points = points[mask]
        if colors is not None:
            colors = colors[mask]

    spacing = median_spacing(points)
    apply("duplicates", remove_duplicates(points, spacing * 1e-3))
    if clump_merge_fraction > 0 and clumping_ratio(points) > clump_ratio:
        before = len(points)
        points, colors = voxel_downsample(points, colors, clump_merge_fraction * robust_extent(points))
        steps.append({"step": "merge_clumps", "before": before, "removed": before - len(points)})
    if sor_k > 0:
        apply("statistical_outliers", statistical_outlier_mask(points, sor_k, sor_std_ratio))
    spacing = median_spacing(points)
    if cluster_radius_factor > 0 and spacing > 0:
        apply(
            "small_clusters",
            main_cluster_mask(points, cluster_radius_factor * spacing, min_cluster_fraction),
        )
    if voxel_factor > 0 and spacing > 0:
        before = len(points)
        points, colors = voxel_downsample(points, colors, voxel_factor * spacing)
        steps.append({"step": "voxel_downsample", "before": int(before), "removed": int(before - len(points))})
    spacing = median_spacing(points)
    return CleaningResult(points=points, colors=colors, spacing=spacing, steps=steps)
