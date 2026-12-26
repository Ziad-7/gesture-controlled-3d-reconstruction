"""Photo texture: map the original photographs onto the reconstructed mesh.

Vertex colours are limited by the size of the triangles. Here every face takes
its pixels from one photograph instead:

1. Find the photos that see each face (rendered face-ID buffer, facing, mask).
2. Prefer the photo with the most pixels on the face, and reject photos whose
   colour disagrees with the others (highlights, things in front of the object).
3. Smooth the choice over neighbouring faces, so seams are few and short.
4. Copy each connected patch into one atlas and level the colours across seams.

Faces no photo sees keep their interpolated point colour.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .io import Camera

UNSEEN = -1
CELL = 4  # atlas pixels per palette entry
LEVELS = 16  # palette steps per channel
PALETTE = CELL * 64  # 64 x 64 entries hold LEVELS ** 3 colours


@dataclass
class _View:
    camera: Camera  # full photo resolution
    photo: np.ndarray  # BGR uint8


def _load_view(cam: Camera) -> _View | None:
    photo = cv2.imread(str(cam.image_path)) if cam.image_path is not None else None
    if photo is None:
        return None
    if cam.dist is not None and np.any(cam.dist):
        photo = cv2.undistort(photo, cam.K, cam.dist)
    if photo.shape[:2] != (cam.height, cam.width):
        photo = cv2.resize(photo, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
    return _View(cam, photo)


def _face_ids(uv: np.ndarray, depth: np.ndarray, usable: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Image holding the index of the nearest face, or -1 (painter's algorithm)."""
    ids = np.full(shape, -1, dtype=np.int32)
    order = np.flatnonzero(usable)
    order = order[np.argsort(-depth[order])]
    corners = np.round(uv * 16).astype(np.int32)
    for i in order.tolist():
        cv2.fillConvexPoly(ids, corners[i], i, shift=4)
    return ids


def _sample(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(xy[:, 0]).astype(int), 0, image.shape[1] - 1)
    y = np.clip(np.rint(xy[:, 1]).astype(int), 0, image.shape[0] - 1)
    return image[y, x]


def _observe(mesh: trimesh.Trimesh, view: _View, long_edge: int) -> tuple[np.ndarray, np.ndarray]:
    """``(pixels per face, 0 when not visible; blurred BGR colour per face)``."""
    cam = view.camera
    scale = min(1.0, long_edge / max(cam.width, cam.height))
    small = cam.scaled(scale)
    uv, z = small.project(np.asarray(mesh.vertices))
    tri, tri_z = uv[mesh.faces], z[mesh.faces]
    middle, depth = tri.mean(axis=1), tri_z.mean(axis=1)
    to_cam = cam.center - mesh.triangles_center
    to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-12)
    facing = np.einsum("ij,ij->i", mesh.face_normals, to_cam)
    front = (tri_z > 1e-6).all(axis=1)
    size = np.array([small.width, small.height])
    inside = front & (tri >= 1).all(axis=(1, 2)) & (tri < size - 2).all(axis=(1, 2))
    touching = front & (tri.max(axis=1) >= 0).all(axis=1) & (tri.min(axis=1) < size).all(axis=1)

    ids = _face_ids(tri, depth, touching, (small.height, small.width))
    nearest = _sample(ids, middle)
    # A neighbour may own the centre pixel of a small face, so compare depths.
    tolerance = 0.005 * depth
    seen = inside & (facing > 0.15) & (nearest >= 0)
    seen[seen] = depth[seen] <= depth[nearest[seen]] + tolerance[seen]
    if cam.mask_path is not None:
        mask = cv2.imread(str(cam.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            mask = cv2.resize(mask, (small.width, small.height), interpolation=cv2.INTER_NEAREST)
            seen &= _sample(cv2.erode(mask, np.ones((3, 3), np.uint8)), middle) > 127

    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    pixels = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / scale**2
    photo = cv2.resize(view.photo, (small.width, small.height), interpolation=cv2.INTER_AREA)
    color = _sample(cv2.GaussianBlur(photo, (0, 0), 2.0), middle).astype(np.float32)
    return np.where(seen, pixels, 0).astype(np.float32), color


def _photo_gains(colors: np.ndarray, seen: np.ndarray, rounds: int = 10) -> np.ndarray:
    """Per-photo, per-channel factors that make overlapping photos agree in brightness."""
    logs = np.where(seen[..., None], np.log(colors + 4.0), np.nan)
    gains = np.zeros((colors.shape[1], 3), np.float32)
    shared = seen.sum(axis=1) >= 2
    if not shared.any():
        return np.ones_like(gains)
    logs = logs[shared][:: max(1, int(shared.sum()) // 20000)]
    used = np.isfinite(logs[..., 0]).any(axis=0)
    for _ in range(rounds):
        common = np.nanmedian(logs + gains, axis=1, keepdims=True)
        gains[used] = np.nanmedian(common - logs[:, used], axis=0)
        gains[used] -= gains[used].mean(axis=0)
    return np.exp(np.clip(gains, -0.5, 0.5))


def _choose(quality: np.ndarray, pairs: np.ndarray, smoothness: float, rounds: int = 30) -> np.ndarray:
    """One photo per face: high quality, but preferably the same as the neighbours."""
    n, count = quality.shape
    seen = quality > 0
    best = quality.max(axis=1, keepdims=True)
    data = np.where(seen, quality / np.maximum(best, 1e-12), -np.inf)
    labels = np.where(seen.any(axis=1), data.argmax(axis=1), UNSEEN)
    both = np.vstack([pairs, pairs[:, ::-1]])
    rng = np.random.default_rng(0)
    for _ in range(rounds):
        known = labels[both[:, 1]] >= 0
        votes = coo_matrix(
            (np.ones(known.sum(), np.float32), (both[known, 0], labels[both[known, 1]])), shape=(n, count)
        ).toarray()
        wanted = np.where(seen.any(axis=1), (data + smoothness * votes).argmax(axis=1), UNSEEN)
        # Update a random half at a time; updating every face at once oscillates.
        change = (wanted != labels) & (rng.random(n) < 0.5)
        if not (wanted != labels).any():
            break
        labels[change] = wanted[change]
    return labels


def _pack(sizes: np.ndarray, width: int, start: int) -> tuple[np.ndarray, int]:
    """Shelf packing, tallest first. ``start`` reserves a square in the top-left corner."""
    places = np.zeros_like(sizes)
    x, y, shelf = start, 0, start
    for i in np.argsort(-sizes[:, 1], kind="stable"):
        w, h = sizes[i]
        if x + w > width:
            x, y, shelf = 0, y + shelf, 0
        places[i] = x, y
        x += w
        shelf = max(shelf, h)
    return places, int(y + shelf)


def _palette() -> np.ndarray:
    index = np.arange(LEVELS**3)
    bgr = np.stack([index // LEVELS**2, index // LEVELS % LEVELS, index % LEVELS], axis=1) * 255 // (LEVELS - 1)
    return np.kron(bgr.reshape(64, 64, 3), np.ones((CELL, CELL, 1), int)).astype(np.uint8)


def texture_mesh(
    mesh: trimesh.Trimesh,
    cameras: list[Camera],
    *,
    atlas_size: int = 4096,
    long_edge: int = 1000,
    smoothness: float = 0.35,
    padding: int = 3,
) -> tuple[trimesh.Trimesh, dict]:
    """Return a copy of ``mesh`` with a photo atlas, and a short report."""
    views = [v for v in (_load_view(c) for c in cameras if c.registered) if v is not None]
    if not views:
        raise ValueError("No registered photo to take the texture from")
    faces, vertices = np.asarray(mesh.faces), np.asarray(mesh.vertices)
    observed = [_observe(mesh, v, long_edge) for v in views]
    pixels = np.stack([p for p, _ in observed], axis=1)
    colors = np.stack([c for _, c in observed], axis=1)
    seen = pixels > 0
    gains = _photo_gains(colors, seen)
    level = colors * gains
    typical = np.zeros((len(faces), 3), np.float32)
    visible = seen.any(axis=1)
    if visible.any():
        typical[visible] = np.nanmedian(np.where(seen[visible, :, None], level[visible], np.nan), axis=1)
    # Highlights and occluders differ from what most photos show at the same spot.
    distance = np.linalg.norm(level - typical[:, None], axis=2)
    trust = np.exp(-((distance / 40.0) ** 2))
    pairs = np.asarray(mesh.face_adjacency)
    labels = _choose(np.sqrt(pixels) * np.maximum(trust, 1e-3) * seen, pairs, smoothness)

    same = pairs[labels[pairs[:, 0]] == labels[pairs[:, 1]]]
    n = len(faces)
    _, charts = connected_components(
        coo_matrix((np.ones(len(same), np.int8), (same[:, 0], same[:, 1])), shape=(n, n)), directed=False
    )
    corners = np.zeros((n, 3, 2))
    for k, view in enumerate(views):
        mine = labels == k
        corners[mine] = view.camera.project(vertices)[0][faces[mine]]

    used = np.unique(charts[labels >= 0])
    row = np.full(charts.max() + 1, -1)
    row[used] = np.arange(len(used))
    chart = np.where(labels >= 0, row[charts], -1)
    low, high = np.full((len(used), 2), np.inf), np.full((len(used), 2), -np.inf)
    owner = np.zeros(len(used), int)
    textured = labels >= 0
    np.minimum.at(low, chart[textured], corners[textured].min(axis=1))
    np.maximum.at(high, chart[textured], corners[textured].max(axis=1))
    owner[chart[textured]] = labels[textured]

    # Shrink all patches together until they fit.
    scale = 1.0
    while True:
        sizes = np.ceil((high - low) * scale).astype(int) + 2 * padding + 1
        places, height = _pack(sizes, atlas_size, PALETTE)
        if height <= atlas_size and (len(sizes) == 0 or sizes[:, 0].max() <= atlas_size):
            break
        scale *= 0.95
    height = max(height, PALETTE)

    atlas = np.zeros((height, atlas_size, 3), np.float32)
    # Smooth colour offset that moves each patch to the colour most photos agree on.
    own = np.take_along_axis(level, np.maximum(labels, 0)[:, None, None], axis=1)[:, 0]
    offset = np.where(textured[:, None], typical - own, 0).clip(-60, 60).astype(np.float32)
    uv = np.zeros((n, 3, 2))
    members = np.argsort(chart, kind="stable")
    bounds = np.searchsorted(chart[members], np.arange(len(used) + 1))
    for c in range(len(used)):
        ids = members[bounds[c] : bounds[c + 1]]
        w, h = sizes[c]
        x, y = places[c]
        origin = low[c] - padding / scale
        M = np.array([[1 / scale, 0, origin[0]], [0, 1 / scale, origin[1]]])
        flags = (cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        patch = cv2.warpAffine(
            views[owner[c]].photo, M, (int(w), int(h)), flags=flags, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float32)
        local = (corners[ids] - origin) * scale
        shift = np.zeros((h, w, 3), np.float32)
        weight = np.zeros((h, w), np.float32)
        points = np.round(local * 16).astype(np.int32)
        for p, d in zip(points, offset[ids].tolist(), strict=True):
            cv2.fillConvexPoly(shift, p, d, shift=4)
            cv2.fillConvexPoly(weight, p, 1.0, shift=4)
        sigma = max(2.0, 8.0 * scale * max(views[owner[c]].photo.shape[:2]) / 1600)
        total = cv2.GaussianBlur(weight, (0, 0), sigma)
        shift = cv2.GaussianBlur(shift, (0, 0), sigma) / np.maximum(total, 1e-3)[..., None]
        atlas[y : y + h, x : x + w] = patch * gains[owner[c]] + shift
        uv[ids] = local + (x, y)

    atlas = np.clip(atlas, 0, 255).astype(np.uint8)
    atlas[:PALETTE, :PALETTE] = _palette()
    missing = np.flatnonzero(~textured)
    if len(missing):
        rgb = np.full((len(missing), 3), 185.0)
        if getattr(mesh.visual, "kind", None) == "vertex":
            rgb = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(float)[faces[missing]].mean(axis=1)
        b, g, r = np.rint(rgb[:, ::-1] / 255 * (LEVELS - 1)).astype(int).T
        index = b * LEVELS**2 + g * LEVELS + r
        cell = np.stack([index % 64, index // 64], axis=1) * CELL + (CELL - 1) / 2
        uv[missing] = cell[:, None]

    # Split vertices only where the atlas position differs between faces.
    key = np.column_stack([faces.ravel(), np.rint(uv.reshape(-1, 2) * 64).astype(np.int64)])
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    flat = (uv.reshape(-1, 2) + 0.5) / (atlas_size, height)
    flat[:, 1] = 1 - flat[:, 1]
    from PIL import Image

    jpeg = io.BytesIO()
    Image.fromarray(atlas[..., ::-1]).save(jpeg, "JPEG", quality=93, subsampling=0)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(jpeg), metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True
    )
    result = trimesh.Trimesh(
        vertices[faces.ravel()[first]],
        inverse.reshape(-1, 3),
        vertex_normals=np.asarray(mesh.vertex_normals)[faces.ravel()[first]],
        visual=trimesh.visual.TextureVisuals(uv=flat[first], material=material),
        process=False,
    )
    area = np.asarray(mesh.area_faces)
    report = {
        "photos_used": int(len(np.unique(owner))),
        "patches": int(len(used)),
        "textured_area_fraction": float(area[textured].sum() / max(area.sum(), 1e-12)),
        "atlas": [atlas_size, height],
        "photo_scale": round(scale, 3),
    }
    return result, report


def save_textured(mesh: trimesh.Trimesh, path: Path) -> None:
    Path(path).write_bytes(trimesh.exchange.gltf.export_glb(mesh, include_normals=True))
