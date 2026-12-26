"""Surface reconstruction straight from depth maps (TSDF fusion).

Volumetric fusion after Curless & Levoy (1996). Every voxel is projected into
every depth map. The difference between the measured depth and the voxel's own
depth is a signed distance to the surface seen by that photo: positive in
front, negative behind. Distances are truncated to a narrow band and averaged
with weights, so the noise of single photos cancels while their detail stays.

* A photo that looks *through* a voxel votes for empty space there.
* Voxels outside the object mask of too many photos are removed.
* A cell only produces triangles when all eight corners were measured close to
  a surface. Space nobody measured stays empty instead of being estimated;
  only gaps a few voxels wide between measured areas can be bridged (``gap``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from .io import DepthMap

MIN_COSINE = 0.2  # grazing measurements are weak, but not worthless


def depth_coverage(maps: list[DepthMap]) -> float | None:
    """Share of the object's pixels with a known depth, ``None`` without object masks."""
    masked = [m for m in maps if m.mask is not None and m.mask.any()]
    if not masked:
        return None
    return float(sum(((m.depth > 0) & m.mask).sum() for m in masked) / sum(m.mask.sum() for m in masked))


def _view_cosine(depth: np.ndarray, K: np.ndarray, step: int = 2) -> np.ndarray:
    """Cosine between viewing ray and surface normal per pixel, stored as 0..255 to save memory."""
    h, w = depth.shape
    v, u = np.mgrid[:h, :w].astype(np.float32)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1).astype(np.float32)
    edge = (step, step, step, step, cv2.BORDER_CONSTANT)
    padded = cv2.copyMakeBorder(depth, *edge, value=0)
    points = cv2.copyMakeBorder(rays * depth[..., None], *edge, value=0)
    same, ahead, behind = slice(step, -step), slice(2 * step, None), slice(None, -2 * step)
    right, left, down, up = (same, ahead), (same, behind), (ahead, same), (behind, same)
    normal = np.cross(points[right] - points[left], points[down] - points[up])
    length = np.linalg.norm(normal, axis=-1)
    known = (padded[right] > 0) & (padded[left] > 0) & (padded[down] > 0) & (padded[up] > 0) & (length > 0)
    cosine = np.abs((normal * rays).sum(axis=-1)) / np.maximum(length * np.linalg.norm(rays, axis=-1), 1e-20)
    typical = float(np.median(cosine[known])) if known.any() else 1.0
    return np.rint(np.where(known, cosine, typical).clip(MIN_COSINE, 1) * 255).astype(np.uint8)


def _widened(mask: np.ndarray, pixels: float) -> np.ndarray:
    size = 2 * int(np.ceil(min(pixels, max(mask.shape)))) + 1
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def _remap(image: np.ndarray, u: np.ndarray, v: np.ndarray, mode: int) -> np.ndarray:
    return cv2.remap(image, u, v, mode, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _enclosed(near: np.ndarray, reach: int) -> np.ndarray:
    """Voxels with measured voxels within ``reach`` steps on both sides, along two or more lines.

    Unlike a morphological closing this also spans holes in thin layers, and
    it never grows the layer past an open border.
    """
    hits = np.zeros(near.shape, np.uint8)
    for line in product((-1, 0, 1), repeat=3):
        if line <= (0, 0, 0):  # the opposite direction covers it
            continue
        both = np.ones(near.shape, bool)
        for sign in (1, -1):
            side = np.zeros(near.shape, bool)
            for k in range(1, reach + 1):
                here, there = [], []
                for step in line:
                    s = sign * step * k
                    here.append(slice(None, -s) if s > 0 else slice(-s, None))
                    there.append(slice(s, None) if s > 0 else slice(None, s or None))
                side[tuple(here)] |= near[tuple(there)]
            both &= side
        hits += both
    return hits >= 2


def fuse_depth_maps(
    maps: list[DepthMap],
    bounds: tuple[np.ndarray, np.ndarray],
    resolution: int = 256,
    *,
    padding: float = 0.03,
    truncation: float = 3.0,
    smoothing: float = 0.7,
    gap: int = 0,
    free_weight: float = 0.5,
    max_outside: float = 0.25,
    workers: int = 4,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fuse depth maps inside ``bounds``. Returns ``(vertices, faces, info)``.

    ``resolution`` counts voxels along the longest side. ``truncation`` and
    ``smoothing`` are in voxels. Unmeasured gaps up to about twice ``gap``
    voxels wide are bridged. ``free_weight`` scales the votes for empty space,
    ``max_outside`` is the share of photos whose mask may miss a voxel.
    """
    maps = [m for m in maps if (m.depth > 0).any()]
    if not maps:
        raise ValueError("TSDF fusion needs depth maps, but none has a known depth")
    low, high = (np.asarray(b, dtype=np.float64) for b in bounds)
    extent = float((high - low).max())
    if extent <= 0:
        raise ValueError("Point cloud has zero extent")
    h = extent * (1 + 2 * padding) / (resolution - 1)
    margin = max(extent * padding, 2 * h)
    origin = low - margin
    shape = tuple(int(n) for n in np.ceil((high - low + 2 * margin) / h).astype(int) + 1)
    band = truncation * h
    middle = (low + high) / 2

    views = []
    for m in maps:
        cosine = _view_cosine(m.depth, m.camera.K)
        wide = None
        if m.mask is not None:
            distance = max(float((m.camera.R @ middle + m.camera.t)[2]), 1e-9)
            wide = _widened(m.mask, 2 * h * m.camera.K[0, 0] / distance)
        views.append((m, (m.depth > 0).astype(np.float32), cosine, wide))

    value = np.ones(shape, np.float32)
    weight = np.zeros(shape, np.float32)
    near = np.zeros(shape, bool)
    outer = np.zeros(shape, bool)  # outside the object masks
    carved = np.zeros(shape[0], np.int64)
    ys, zs = (origin[a] + h * np.arange(shape[a], dtype=np.float64) for a in (1, 2))

    def layer(i: int) -> None:  # one x-slice at a time keeps the working memory small
        total, summed, inside, outside = np.zeros((4,) + shape[1:], np.float32)
        x = origin[0] + h * i
        for m, known, cosine, wide in views:
            R, t, K = m.camera.R, m.camera.t, m.camera.K
            xc, yc, z = (
                (R[r, 0] * x + t[r] + R[r, 1] * ys[:, None] + R[r, 2] * zs[None, :]).astype(np.float32)
                for r in range(3)
            )
            front = z > 1e-6
            safe = np.where(front, z, 1)
            u = np.where(front, (K[0, 0] * xc + K[0, 1] * yc) / safe + K[0, 2], -9).astype(np.float32)
            v = np.where(front, K[1, 1] * yc / safe + K[1, 2], -9).astype(np.float32)
            if wide is not None:
                seen = (u >= 0) & (v >= 0) & (u <= m.depth.shape[1] - 1) & (v <= m.depth.shape[0] - 1)
                inside += seen
                outside += seen & (_remap(wide, u, v, cv2.INTER_NEAREST) == 0)
            measured = _remap(m.depth, u, v, cv2.INTER_NEAREST)
            valid = measured > 0
            if not valid.any():
                continue
            # Interpolate inside a surface, but never across a depth step or an unknown pixel.
            share = _remap(known, u, v, cv2.INTER_LINEAR)
            blended = _remap(m.depth, u, v, cv2.INTER_LINEAR) / np.maximum(share, 1e-6)
            measured = np.where(np.abs(blended - measured) < band, blended, measured)
            facing = _remap(cosine, u, v, cv2.INTER_NEAREST) / np.float32(255)
            # Depth difference -> length along the ray -> distance to the surface plane.
            distance = (measured - z) * np.sqrt(xc**2 + yc**2 + z**2) / safe * facing / band
            valid &= distance > -1
            close = valid & (distance < 1)
            w = facing * np.where(close, 1, free_weight) * valid
            total += w * np.minimum(distance, 1)
            summed += w
            near[i] |= close
        keep = summed > 0
        value[i][keep] = total[keep] / summed[keep]
        weight[i] = summed
        lost = outside > max_outside * np.maximum(inside, 1)
        carved[i] = int((lost & near[i]).sum())
        near[i] &= ~lost
        outer[i] = lost

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(layer, range(shape[0])))
    if not near.any():
        raise ValueError("No depth map measures a surface inside the point cloud bounds")

    bridge = None
    if gap > 0:  # estimate gap voxels from the measured ones around them
        bridge = _enclosed(near, gap) & ~near & ~outer
        unknown = bridge & (weight == 0)  # voxels that photos saw through stay empty
        known = weight * near
        estimate = gaussian_filter(value * known, gap / 2, truncate=3)
        known = gaussian_filter(known, gap / 2, truncate=3)
        value[unknown] = estimate[unknown] / np.maximum(known[unknown], 1e-12)
        weight[unknown] = known[unknown]
        near |= bridge
        del estimate, known, unknown
    if smoothing > 0:  # weighted, so unmeasured voxels do not leak in
        value *= weight
        value = gaussian_filter(value, smoothing, truncate=3)
        value /= np.maximum(gaussian_filter(weight, smoothing, truncate=3), 1e-12)

    # marching_cubes tests the far corner of a cell, so store "all eight corners measured" there.
    cells = np.zeros_like(near)
    cells[1:, 1:, 1:] = near[1:, 1:, 1:] & near[:-1, 1:, 1:] & near[1:, :-1, 1:] & near[1:, 1:, :-1]
    cells[1:, 1:, 1:] &= near[:-1, :-1, :-1] & near[1:, :-1, :-1] & near[:-1, 1:, :-1] & near[:-1, :-1, 1:]
    info = {
        "voxel_size": h,
        "iso_value": 0.0,
        "resolution": resolution,
        "depth_maps": len(maps),
        "measured_voxels": int(near.sum()),
        "carved_voxels": int(carved.sum()),
        "bridged_voxels": 0 if bridge is None else int(bridge.sum()),
    }
    inner = value[cells]
    if not len(inner) or inner.min() >= 0 or inner.max() <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int), info
    verts, faces, _, _ = marching_cubes(
        value, level=0.0, spacing=(h, h, h), mask=cells, allow_degenerate=False, gradient_direction="descent"
    )
    return verts + origin, faces, info
