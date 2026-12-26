"""Normal estimation (local PCA) and orientation using R2's cameras."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .io import Camera


def estimate_normals(points: np.ndarray, k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Unoriented normals and a per-point roughness score.

    Returns ``(normals (N,3), roughness (N,))`` where roughness is the RMS
    distance of the neighbours to their best-fit plane. High roughness means
    noisy triangulation (useful feedback for R2).
    """
    k = int(min(k, len(points)))
    if k < 3:
        raise ValueError("Need at least 3 points to estimate normals")
    _, idx = cKDTree(points).query(points, k=k)
    neighbours = points[idx]
    centered = neighbours - neighbours.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / k
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]
    roughness = np.sqrt(np.clip(eigvals[:, 0], 0, None))
    return normals, roughness


def estimate_normals_adaptive(
    points: np.ndarray,
    spacing: float,
    k: int = 16,
    noisy_k: int = 96,
    noisy_ratio: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """PCA normals with a larger neighbourhood when the cloud is noisy.

    A clean cloud has a median plane-fit residual of about 0.6 point
    spacings at k=16. Above ``noisy_ratio`` the small neighbourhood is
    dominated by noise (normals ~50 deg off on the synthetic ``noisy``
    object), so normals are re-estimated with ``noisy_k`` neighbours. The
    returned roughness always comes from ``k`` so noise reports stay comparable.
    """
    normals, roughness = estimate_normals(points, k)
    ratio = float(np.median(roughness) / spacing) if spacing > 0 else 0.0
    used_k = k
    if ratio > noisy_ratio and noisy_k > k:
        used_k = int(min(noisy_k, len(points)))
        normals, _ = estimate_normals(points, used_k)
    return normals, roughness, {"normal_k": used_k, "roughness_ratio": ratio}


def visible_from(points: np.ndarray, cam: Camera, spacing: float, noise: float = 0.0, splat: float = 2.5) -> np.ndarray:
    """Points not hidden behind other points in ``cam`` (coarse point z-buffer).

    The buffer's pixel size is chosen so one pixel covers about ``splat``
    point spacings at the object's depth, which closes the gaps between
    points that would otherwise let hidden points "leak" through. Points
    within ``3 * (spacing + noise)`` of the nearest depth count as visible.
    """
    uv, z = cam.project(points)
    front = z > 0
    visible = np.zeros(len(points), dtype=bool)
    if not front.any():
        return visible
    depth = float(np.median(z[front]))
    focal = float(cam.K[0, 0])
    scale = depth / (splat * spacing * focal)
    width = max(1, int(np.ceil(cam.width * scale)))
    height = max(1, int(np.ceil(cam.height * scale)))
    px = np.floor(uv * scale).astype(np.int64)
    inside = front & (px[:, 0] >= 0) & (px[:, 0] < width) & (px[:, 1] >= 0) & (px[:, 1] < height)
    flat = px[inside, 1] * width + px[inside, 0]
    buffer = np.full(width * height, np.inf)
    np.minimum.at(buffer, flat, z[inside])
    tolerance = 3.0 * (spacing + noise)
    visible[np.flatnonzero(inside)] = z[inside] <= buffer[flat] + tolerance
    return visible


def visibility_votes(
    points: np.ndarray, normals: np.ndarray, cameras: list[Camera], spacing: float, noise: float = 0.0
) -> np.ndarray:
    """Signed vote per point: > 0 if the normal faces the cameras that see the point."""
    votes = np.zeros(len(points))
    for cam in cameras:
        if not cam.registered:
            continue
        seen = visible_from(points, cam, spacing, noise)
        if not seen.any():
            continue
        direction = cam.center - points[seen]
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
        votes[seen] += np.einsum("ij,ij->i", normals[seen], direction)
    return votes


def _orientation_tree(points: np.ndarray, normals: np.ndarray, k: int):
    """Symmetric MST of the k-NN graph weighted by ``1 - |n_i . n_j|``."""
    n = len(points)
    _, idx = cKDTree(points).query(points, k=k)
    rows = np.repeat(np.arange(n), k - 1)
    cols = idx[:, 1:].ravel()
    weights = 1.0 - np.abs(np.einsum("ij,ij->i", normals[rows], normals[cols])) + 1e-6
    graph = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    graph = graph.maximum(graph.T)
    tree = minimum_spanning_tree(graph)
    return (tree + tree.T).tocsr()


def _propagate(tree, normals: np.ndarray, seed: int) -> None:
    order, parents = breadth_first_order(tree, seed, directed=False, return_predecessors=True)
    for node in order[1:]:
        if np.dot(normals[node], normals[parents[node]]) < 0:
            normals[node] *= -1


def propagate_orientation(points: np.ndarray, normals: np.ndarray, k: int = 12) -> np.ndarray:
    """Hoppe et al. (1992): propagate signs along an MST of the k-NN graph.

    Edge weight ``1 - |n_i . n_j|`` makes the sign travel across smooth
    regions first. Each connected piece is seeded at its extreme point along
    +x, whose normal must point away from the piece's centroid.
    """
    normals = normals.copy()
    k = int(min(k + 1, len(points)))
    if k < 2:
        return normals
    tree = _orientation_tree(points, normals, k)
    count, labels = connected_components(tree, directed=False)
    for label in range(count):
        members = np.flatnonzero(labels == label)
        seed = members[np.argmax(points[members, 0])]
        if np.dot(normals[seed], points[seed] - points[members].mean(axis=0)) < 0:
            normals[seed] *= -1
        _propagate(tree, normals, seed)
    return normals


def patch_orientation(
    points: np.ndarray,
    normals: np.ndarray,
    cameras: list[Camera],
    spacing: float,
    noise: float = 0.0,
    k: int = 12,
    max_angle_deg: float = 45.0,
) -> tuple[np.ndarray, dict]:
    """MST propagation inside smooth patches, camera visibility votes between them.

    MST edges joining normals more than ``max_angle_deg`` apart are cut, which
    splits the cloud into smooth patches where propagation is reliable. Each
    patch is then flipped as a whole by the sum of its points' visibility
    votes, so individual vote errors (z-buffer leaks, noise) average out.
    """
    normals = normals.copy()
    k = int(min(k + 1, len(points)))
    tree = _orientation_tree(points, normals, k)
    cut = 1.0 - np.cos(np.radians(max_angle_deg))
    tree.data[tree.data > cut] = 0
    tree.eliminate_zeros()
    count, labels = connected_components(tree, directed=False)
    order = np.argsort(labels, kind="stable")
    starts = np.searchsorted(labels[order], np.arange(count))
    for label in range(count):
        _propagate(tree, normals, order[starts[label]])

    votes = visibility_votes(points, normals, cameras, spacing, noise)
    patch_votes = np.bincount(labels, weights=votes, minlength=count)
    unseen = patch_votes == 0
    if unseen.any():
        # Patches no camera sees: fall back to the nearest camera centre.
        centers = np.array([c.center for c in cameras])
        members = unseen[labels]
        _, nearest = cKDTree(centers).query(points[members])
        towards = np.einsum("ij,ij->i", normals[members], centers[nearest] - points[members])
        patch_votes += np.bincount(labels[members], weights=towards, minlength=count)
    flip = patch_votes[labels] < 0
    normals[flip] *= -1
    return normals, {"patches": int(count), "unseen_patches": int(unseen.sum())}


def visibility_orientation(
    points: np.ndarray, normals: np.ndarray, votes: np.ndarray, k: int = 12, smoothness: float = 10.0
) -> np.ndarray:
    """Let each point's camera votes decide its side, smoothed over the surface.

    A sharp ridge can turn the MST's sign over, and one such edge reverses
    everything behind it. Here every point has its own evidence instead. The
    side ``x`` (+1 keeps the normal, -1 flips it) minimises::

        sum_i c_i (x_i - sign(votes_i))^2 + smoothness * sum_ij w_ij (x_i - s_ij x_j)^2

    where ``c`` grows with the net vote, ``s_ij`` is the sign of
    ``n_i . n_j`` and ``w_ij`` its size (0 beyond 45 degrees, where the sign
    is not reliable). This is a sparse linear system with one solution, so no
    start point or order matters. Isolated vote errors (z-buffer leaks, noise)
    lose to their neighbours, and points without votes follow the nearest
    points that have them. The input side is a tiny prior for pieces no
    camera sees. ``smoothness`` has to outvote the strip just behind an
    object's rim, which the z-buffer tolerance wrongly lets cameras see: 1 is
    too low for that on the synthetic objects, 10 and 30 both work.
    """
    n = len(points)
    k = int(min(k + 1, n))
    if k < 2:
        return normals.copy()
    _, idx = cKDTree(points).query(points, k=k)
    rows, cols = np.repeat(np.arange(n), k - 1), idx[:, 1:].ravel()
    dots = np.einsum("ij,ij->i", normals[rows], normals[cols])
    limit = np.cos(np.radians(45.0))
    weights = np.sign(dots) * np.clip((np.abs(dots) - limit) / (1.0 - limit), 0.0, None) * smoothness
    signed = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
    signed = signed + signed.T
    confidence = np.abs(votes) / (np.abs(votes) + 1.0)
    prior = 1e-4
    system = diags(np.asarray(abs(signed).sum(axis=1)).ravel() + confidence + prior) - signed
    start = np.where(votes < 0, -1.0, 1.0)
    target = confidence * np.sign(votes) + prior
    side, _ = cg(system, target, x0=start, rtol=1e-5, maxiter=1000, M=diags(1.0 / system.diagonal()))
    return np.where(side[:, None] < 0, -normals, normals)


def smooth_orientation(points: np.ndarray, normals: np.ndarray, k: int = 12, iterations: int = 10) -> np.ndarray:
    """Flip points whose orientation disagrees with most of their neighbours."""
    normals = normals.copy()
    k = int(min(k, len(points)))
    if k < 2:
        return normals
    _, idx = cKDTree(points).query(points, k=k)
    for _ in range(iterations):
        agreement = np.einsum("ij,ikj->ik", normals, normals[idx[:, 1:]])
        flip = (agreement < 0).sum(axis=1) > (k - 1) / 2
        if not flip.any():
            break
        normals[flip] *= -1
    return normals


def orient_normals(
    points: np.ndarray,
    normals: np.ndarray,
    cameras: list[Camera] | None = None,
    spacing: float | None = None,
    noise: float = 0.0,
    k: int = 12,
) -> tuple[np.ndarray, dict]:
    """Make normals point out of the object.

    With R2's cameras: ``patch_orientation`` gives a first guess for whole
    smooth patches, then ``visibility_orientation`` lets the occlusion-aware
    camera votes of each point and its surroundings overrule it, because a
    point seen by cameras must face them. Without cameras: MST propagation
    (Hoppe et al., 1992). Neighbour voting then removes isolated flips in both
    cases. ``reoriented`` reports how much of the first guess was overruled.
    """
    usable = [c for c in (cameras or []) if c.registered]
    if not usable or not spacing:
        oriented = propagate_orientation(points, normals, k)
        return smooth_orientation(points, oriented, k), {"orientation": "mst"}
    guess, info = patch_orientation(points, normals, usable, spacing, noise, k)
    votes = visibility_votes(points, guess, usable, spacing, noise)
    oriented = smooth_orientation(points, visibility_orientation(points, guess, votes, k), k)
    info["reoriented"] = float(np.mean(np.einsum("ij,ij->i", oriented, guess) < 0))
    return oriented, {"orientation": "camera_visibility_patches", **info}
