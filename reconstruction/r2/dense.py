"""Dense multi-view stereo on an exported R3 object folder.

Matched features only cover textured spots. With the cameras already known,
every object pixel can be matched instead:

1. For each photo, sweep a stack of planes through the depth range of the
   sparse cloud and score each with windowed normalized cross-correlation (NCC).
   This runs at low resolution, and semi-global matching picks the depths.
2. Refine each depth at full resolution inside a narrow band. The matching
   window follows the surface found so far, so tilted surfaces are not biased.
3. Keep a depth only when the depth maps of other photos agree with it.
4. Merge the surviving points of all photos on a regular grid.

The input poses, frame and scale do not change.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np


@dataclass
class DenseSettings:
    long_edge: int = 533  # resolution of the plane sweep
    fine_edge: int = 1600  # resolution of the refined depth
    planes: int = 96
    sources: int = 4  # neighbouring photos matched against each photo in the sweep
    fine_sources: int = 6  # and in the refinement
    window: int = 7  # NCC window of the sweep, pixels
    fine_window: int = 9  # NCC window of the refinement, pixels
    smoothness: int = 4  # cost of a one-plane depth step; NCC costs run from 0 to 60
    # refinement passes: (step in pixels, steps each way)
    refine: tuple = ((1.0, 4), (0.5, 3))
    min_ncc: float = 0.6
    min_texture: float = 1.5  # gray-level standard deviation inside the window
    min_angle: float = 3.0  # degrees between viewing directions
    max_angle: float = 45.0
    depth_tolerance: float = 0.01  # relative depth difference accepted as agreement
    pixel_tolerance: float = 1.0  # forward-backward reprojection error, fine pixels
    min_agreeing: int = 2  # other photos that must confirm a depth
    min_silhouette: float = 0.75  # share of photos whose mask must contain the point
    grid: int = 220  # merged cells along the object diagonal
    strip: int = 96  # image rows processed together; small strips stay in the cache
    # photos processed at once
    workers: int = field(default_factory=lambda: min(8, os.cpu_count() or 1))


@dataclass
class Photo:
    name: str
    gray: np.ndarray
    color: np.ndarray  # RGB, 0-255
    mask: np.ndarray
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, xyz):
        camera = xyz @ self.R.T + self.t
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (camera @ self.K.T)[:, :2] / camera[:, 2:]
        return uv, camera[:, 2]

    def lift(self, uv, depth):
        rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(self.K).T
        return (rays * depth[:, None] - self.t) @ self.R


def shrink(photo, long_edge):
    """The same photo at a lower resolution, without its colours."""
    h, w = photo.gray.shape
    scale = min(1.0, long_edge / max(h, w))
    if scale == 1:
        return photo
    size = (round(w * scale), round(h * scale))
    sx, sy = size[0] / w, size[1] / h
    S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    mask = photo.mask.astype(np.uint8)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    gray = cv2.resize(photo.gray, size, interpolation=cv2.INTER_AREA)
    return replace(photo, gray=gray, color=None, mask=mask, K=S @ photo.K)


def load_photos(folder, long_edge):
    photos = []
    for row in json.loads((folder / "cameras.json").read_text())["cameras"]:
        if not row["registered"]:
            continue
        image = cv2.imread(str(folder / "images" / row["image"]))
        if image is None:
            raise FileNotFoundError(folder / "images" / row["image"])
        h, w = image.shape[:2]
        scale = min(1.0, long_edge / max(h, w))
        size = (round(w * scale), round(h * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        path = folder / "masks" / (Path(row["image"]).stem + ".png")
        mask = np.ones((size[1], size[0]), bool)
        if path.exists():
            region = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(region, size, interpolation=cv2.INTER_NEAREST) > 127
        # Pixel centres are integers, so the half-pixel offset scales too.
        sx, sy = size[0] / w, size[1] / h
        S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        photos.append(
            Photo(
                row["image"],
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32),
                image[..., ::-1].copy(),
                mask,
                S @ np.array(row["K"], float),
                np.array(row["R"], float),
                np.array(row["t"], float),
            )
        )
    return photos


def neighbours(photos, target, settings):
    """Closest photos by viewing angle, inside the useful stereo range."""
    rays = np.array([target - p.center for p in photos])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1)))
    chosen = []
    for i, row in enumerate(angles):
        order = [j for j in np.argsort(row) if j != i]
        useful = [
            int(j) for j in order if settings.min_angle <= row[j] <= settings.max_angle
        ]
        chosen.append(useful[: max(settings.sources, settings.fine_sources)])
    return chosen


def depth_range(photo, points):
    """Depths of the sparse cloud with a margin for unmatched parts of the object."""
    _, z = photo.project(points)
    z = z[z > 0]
    if not len(z):
        return None
    low, high = np.percentile(z, [1, 99])
    size = np.linalg.norm(np.subtract(*np.percentile(points, [98, 2], axis=0)))
    margin = 0.15 * size
    return max(low - margin, 0.2 * low), high + margin


def sweep(photo, others, near, far, settings):
    """Coarse depth map; 0 outside the mask and where the best plane is an extreme one.

    Depths are guesses in plain areas. ``refine`` rejects those that do not match.
    """
    depth = np.zeros(photo.gray.shape, np.float32)
    shape = depth.shape
    rows, cols = np.nonzero(photo.mask)
    if not others or not len(rows):
        return depth
    # Work on the bounding box of the mask only.
    pad = settings.window
    y0, x0 = max(rows.min() - pad, 0), max(cols.min() - pad, 0)
    y1, x1 = min(rows.max() + pad + 1, shape[0]), min(cols.max() + pad + 1, shape[1])
    size = (int(x1 - x0), int(y1 - y0))
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])

    def box(image):
        return cv2.blur(
            image, (settings.window,) * 2, borderType=cv2.BORDER_REFLECT_101
        )

    ref = photo.gray[y0:y1, x0:x1]
    ref_mean = box(ref)
    ref_std = np.sqrt(np.maximum(box(ref * ref) - ref_mean**2, 0))
    inverse = np.linspace(1 / far, 1 / near, settings.planes)
    back = np.linalg.inv(photo.K) @ shift
    relative = []
    for other in others:
        R = other.R @ photo.R.T
        relative.append((other, R, other.t - R @ photo.t))
    cost = np.empty((*ref.shape, settings.planes), np.uint8)
    for k, w in enumerate(inverse):
        first = second = None
        for other, R, t in relative:
            H = other.K @ (R + np.outer(t, [0, 0, w])) @ back
            warped = cv2.warpPerspective(
                other.gray,
                H,
                size,
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            mean = box(warped)
            std = np.sqrt(np.maximum(box(warped * warped) - mean * mean, 0))
            ncc = (box(ref * warped) - ref_mean * mean) / (ref_std * std + 1e-3)
            ncc[std < settings.min_texture] = -1
            if first is None:
                first, second = ncc, np.full_like(ncc, -np.inf)
            else:
                second = cv2.max(second, cv2.min(first, ncc))
                first = cv2.max(first, ncc)
        # Average the best two photos, so one occluded view cannot veto a match.
        current = (first + second) / 2 if len(others) > 1 else first
        cost[..., k] = 60 * (1 - np.clip(current, 0, 1))
    cost[ref_std < settings.min_texture] = 60  # plain areas follow their surroundings
    total = semiglobal(cost, settings.smoothness)
    best = total.argmin(axis=2)
    inner = best.clip(1, settings.planes - 2)
    left, top, right = (
        np.take_along_axis(total, (inner + d)[..., None], 2)[..., 0].astype(np.float32)
        for d in (-1, 0, 1)
    )
    offset = (0.5 * (left - right) / np.maximum(left - 2 * top + right, 1)).clip(-0.5, 0.5)
    found = 1 / (inverse[0] + (best + offset) * (inverse[1] - inverse[0]))
    good = (best == inner) & photo.mask[y0:y1, x0:x1]
    depth[y0:y1, x0:x1] = np.where(good, found, 0)
    return depth


def semiglobal(cost, smoothness):
    """Sum of path costs along eight directions (semi-global matching).

    A one-plane step costs ``smoothness`` and any larger jump eight times that.
    """
    small, large = np.int16(smoothness), np.int16(8 * smoothness)
    total = np.zeros(cost.shape, np.int16)

    def scan(costs, sums, shift):
        last = costs[0].astype(np.int16)
        sums[0] += last
        n, d = last.shape
        for r in range(1, len(costs)):
            if shift > 0:
                last = np.vstack([np.zeros((1, d), np.int16), last[:-1]])
            elif shift < 0:
                last = np.vstack([last[1:], np.zeros((1, d), np.int16)])
            floor = last.min(axis=1, keepdims=True)
            step = np.minimum(last, floor + large)
            np.minimum(step[:, 1:], last[:, :-1] + small, out=step[:, 1:])
            np.minimum(step[:, :-1], last[:, 1:] + small, out=step[:, :-1])
            step -= floor
            step += costs[r]
            last = step
            sums[r] += last

    for shift in (-1, 0, 1):
        scan(cost, total, shift)
        scan(cost[::-1], total[::-1], shift)
    turned, out = cost.transpose(1, 0, 2), total.transpose(1, 0, 2)
    scan(turned, out, 0)
    scan(turned[::-1], out[::-1], 0)
    return total


def spread(inverse):
    """Fill unknown inverse depths from their surroundings, nearest scale first."""
    value, weight = inverse.copy(), (inverse > 0).astype(np.float32)
    filled = value.copy()
    size = 5
    while size < 4 * max(inverse.shape) and (filled == 0).any():
        w = cv2.blur(weight, (size, size))
        v = cv2.blur(value, (size, size))
        gap = (filled == 0) & (w > 1e-4)
        filled[gap] = v[gap] / w[gap]
        size = size * 2 + 1
    return filled


def refine(photo, others, coarse, settings):
    """Refine a low resolution depth map at full resolution.

    The matching window follows the current surface instead of a fronto-parallel
    plane: every pixel of it is warped with its own depth, and all of them move by
    the same inverse-depth offset. Inverse depth is linear on a plane, so a tilted
    plane keeps its tilt inside the window.
    """
    shape = photo.gray.shape
    depth = np.zeros(shape, np.float32)
    if not others or not coarse.any():
        return depth
    known = coarse > 0
    start = np.where(known, 1 / np.maximum(coarse, 1e-9), 0).astype(np.float32)
    typical = np.median(start[known])
    start = cv2.medianBlur(spread(start), 5)
    near = cv2.dilate(known.astype(np.uint8), np.ones((5, 5), np.uint8))
    rays = np.linalg.inv(photo.K)
    centre = np.array([*np.argwhere(known).mean(axis=0)[::-1] * shape[1] / coarse.shape[1], 1])
    views, rate = [], 0
    for other in others:
        R = other.R @ photo.R.T
        A, b = other.K @ R @ rays, other.K @ (other.t - R @ photo.t)
        views.append((A.astype(np.float32), b.astype(np.float32), other.gray))
        p, q = A @ centre + b * typical, A @ centre + b * typical * 1.001
        rate = max(rate, np.linalg.norm(p[:2] / p[2] - q[:2] / q[2]) / (typical * 0.001))
    # Strips stay in the processor cache, which is several times faster.
    margin = len(settings.refine) * (settings.fine_window // 2 + 4) + 1
    for a in range(0, shape[0], settings.strip):
        b = min(a + settings.strip, shape[0])
        cols = np.flatnonzero(photo.mask[a:b].any(axis=0))
        if not len(cols):
            continue
        y0, y1 = max(a - margin, 0), min(b + margin, shape[0])
        x0, x1 = max(cols[0] - margin, 0), min(cols[-1] + margin + 1, shape[1])
        u = np.arange(x0, x1, dtype=np.float32)[None]
        v = np.arange(y0, y1, dtype=np.float32)[:, None]
        spot = [
            np.broadcast_to(g, (y1 - y0, x1 - x0)).astype(np.float32)
            for g in (
                (u + 0.5) * (coarse.shape[1] / shape[1]) - 0.5,
                (v + 0.5) * (coarse.shape[0] / shape[0]) - 0.5,
            )
        ]
        valid = photo.mask[y0:y1, x0:x1] & (cv2.remap(near, *spot, cv2.INTER_NEAREST) > 0)
        if not valid.any():
            continue
        now = cv2.remap(start, *spot, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        now, top = refine_strip(photo.gray[y0:y1, x0:x1], views, u, v, now, rate, settings)
        good = valid & (now > 0) & (top >= settings.min_ncc)
        inner = slice(a - y0, b - y0)
        depth[a:b, x0:x1] = np.where(good, 1 / np.maximum(now, 1e-9), 0)[inner]
    return depth


def refine_strip(ref, views, u, v, now, rate, settings):
    """Refined inverse depth (0 = no peak) and its NCC for one strip of a photo.

    ``now`` is the current inverse depth, ``views`` holds ``(A, b, gray)`` with
    pixel ``A @ (u, v, 1) + b * inverse_depth`` in each other photo, and ``rate`` is
    the pixel shift per unit of inverse depth.
    """
    def box(image):
        return cv2.blur(image, (settings.fine_window,) * 2, borderType=cv2.BORDER_REFLECT_101)

    ref_mean = box(ref)
    ref_std = np.sqrt(np.maximum(box(ref * ref) - ref_mean**2, 0))
    rows = [
        ([A[i, 0] * u + (A[i, 1] * v + A[i, 2]) for i in range(3)], b, gray)
        for A, b, gray in views
    ]

    def match(w, row):
        (X, Y, Z), b, gray = row
        z = 1 / (Z + b[2] * w)
        x, y = (X + b[0] * w) * z, (Y + b[1] * w) * z
        warped = cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mean = box(warped)
        std = np.sqrt(np.maximum(box(warped * warped) - mean * mean, 0))
        ncc = (box(ref * warped) - ref_mean * mean) / (ref_std * std + 1e-3)
        ncc[std < settings.min_texture] = -1
        return ncc

    for number, (pixels, reach) in enumerate(settings.refine):
        step = np.float32(pixels / rate)
        # Smooths noise but keeps slopes and depth edges.
        base = cv2.bilateralFilter(now, 9, float(6 * step), 4)
        weights = None
        if number:  # close enough to choose the photos per pixel once
            weights = [np.maximum(match(base, row), 0.05) ** 4 for row in rows]
            norm = 1 / sum(weights)
            weights = [f * norm for f in weights]
        scores = []
        for k in range(-reach, reach + 1):
            w = base + k * step
            if weights is None:
                one = two = np.full_like(ref, -1)
                for row in rows:
                    ncc = match(w, row)
                    two = cv2.max(two, cv2.min(one, ncc))
                    one = cv2.max(one, ncc)
                scores.append((one + two) / 2 if len(rows) > 1 else one)
            else:
                scores.append(sum(f * match(w, row) for f, row in zip(weights, rows)))
        scores = np.stack(scores)
        best = scores.argmax(axis=0)
        inner = (best > 0) & (best < 2 * reach)
        left, top, right = (
            np.take_along_axis(scores, (best + d).clip(0, 2 * reach)[None], 0)[0]
            for d in (-1, 0, 1)
        )
        curve = np.minimum(left - 2 * top + right, -1e-6)
        offset = (0.5 * (left - right) / curve).clip(-0.5, 0.5) * inner
        found = inner & (top > 0.3)
        moved = base + (best - reach + offset).astype(np.float32) * step
        now = np.where(found, moved, 0 if number else base).astype(np.float32)
    now[ref_std < settings.min_texture] = 0
    return now, top


def sample(image, uv):
    """Nearest pixel values, zero outside the image."""
    h, w = image.shape[:2]
    finite = np.isfinite(uv).all(axis=1)
    xy = np.rint(np.where(finite[:, None], uv, -1).clip(-1, 1e6)).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    values = np.zeros(len(uv), image.dtype)
    values[inside] = image[xy[inside, 1], xy[inside, 0]]
    return values, inside


def confirmed_points(i, photos, depths, checks, settings):
    """Points of photo ``i`` whose depth other photos reproduce, averaged with them.

    Returns ``(points, colors, depth)``; depth keeps the confirmed pixels only.
    """
    photo, depth = photos[i], depths[i]
    h, w = depth.shape
    confirmed = np.zeros_like(depth)
    rays = np.linalg.inv(photo.K)
    links = []
    for j in checks:
        other = photos[j]
        R = other.R @ photo.R.T
        t = other.t - R @ photo.t
        there = other.K @ R @ rays, other.K @ t
        home = photo.K @ R.T @ np.linalg.inv(other.K), -photo.K @ R.T @ t
        links.append((j, *(m.astype(np.float32) for m in (*there, *home))))

    def move(A, b, u, v, d):
        return [(A[r, 0] * u + A[r, 1] * v + A[r, 2]) * d + b[r] for r in range(3)]

    points, colors = [np.zeros((0, 3), np.float32)], [np.zeros((0, 3), np.uint8)]
    for a in range(0, h, settings.strip):
        d = depth[a : a + settings.strip]
        known = np.flatnonzero(d.any(axis=0))
        if not len(known):
            continue
        x0, x1 = known[0], known[-1] + 1
        d = d[:, x0:x1]
        u = np.arange(x0, x1, dtype=np.float32)[None]
        v = np.arange(a, a + len(d), dtype=np.float32)[:, None]
        total = [u * d, v * d, d.copy()]
        votes = np.zeros(d.shape, np.uint8)
        for j, A, b, B, c in links:
            x, y, z = move(A, b, u, v, d)
            z = np.where(z > 0, z, np.float32(-1))
            x, y = np.rint(x / z), np.rint(y / z)
            seen = cv2.remap(depths[j], x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            ok = (d > 0) & (z > 0) & (seen > 0)
            ok &= np.abs(seen - z) < settings.depth_tolerance * z
            # Lift the other photo's own pixel and check that it returns to this one.
            back = move(B, c, x, y, seen)
            gap = np.hypot(back[0] - u * back[2], back[1] - v * back[2])
            ok &= gap < settings.pixel_tolerance * back[2]
            for part, value in zip(total, back):
                part += ok * value
            votes += ok
        keep = (d > 0) & (votes >= settings.min_agreeing)
        confirmed[a : a + len(d), x0:x1] = np.where(keep, d, 0)
        mean = np.column_stack([part[keep] for part in total]) / (votes[keep, None] + np.float32(1))
        points.append(((mean @ rays.T - photo.t) @ photo.R).astype(np.float32))
        colors.append(photo.color[a : a + len(d), x0:x1][keep])
    return np.concatenate(points), np.concatenate(colors), confirmed


def inside_silhouettes(points, photos, fraction):
    hits, seen = np.zeros(len(points)), np.zeros(len(points))
    for photo in photos:
        uv, z = photo.project(points)
        value, inside = sample(photo.mask, uv)
        inside &= z > 0
        seen += inside
        hits += value & inside
    return hits >= fraction * np.maximum(seen, 1)


def merge(parts, cells):
    """Average points and colours on a grid with ``cells`` cells along the diagonal."""
    parts = [part for part in parts if len(part[0])]
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    some = np.concatenate([points[::7] for points, _ in parts])
    size = np.linalg.norm(np.subtract(*np.percentile(some, [98, 2], axis=0)))
    cell = max(size / cells, 1e-12)
    origin = np.min([points.min(axis=0) for points, _ in parts], axis=0)

    def reduce(keys, values):
        keys, index = np.unique(keys, return_inverse=True)
        return keys, np.column_stack([np.bincount(index, column) for column in values])

    # One photo at a time first, so the full set of points is never sorted at once.
    keys, sums = [], []
    for points, colors in parts:
        x, y, z = np.floor((points - origin) / cell).astype(np.int64).clip(0, 2**21 - 1).T
        k, total = reduce((x << 42) | (y << 21) | z, [*points.T, *colors.T, np.ones(len(points))])
        keys.append(k)
        sums.append(total)
    _, total = reduce(np.concatenate(keys), np.concatenate(sums).T)
    return total[:, :3] / total[:, 6:], total[:, 3:6] / total[:, 6:]


def sparse_check(photos, depths, sparse):
    """Relative depth error against the triangulated features seen in each photo."""
    errors = []
    for photo, depth in zip(photos, depths):
        uv, z = photo.project(sparse)
        d, _ = sample(depth, uv)
        ok = (d > 0) & (z > 0)
        errors.append(np.abs(d[ok] - z[ok]) / z[ok])
    errors = np.concatenate(errors) if errors else np.zeros(0)
    if not len(errors):
        return None
    # Hidden features project onto nearer surfaces, so the median is the useful number.
    return dict(
        count=len(errors),
        median=float(np.median(errors)),
        within_1_percent=float(np.mean(errors < 0.01)),
    )


def save_depths(folder, photos, depths):
    """One ``<photo stem>.npz`` per photo: confirmed depth (0 = unknown) and its K."""
    folder.mkdir(exist_ok=True)
    for photo, depth in zip(photos, depths):
        path = folder / (Path(photo.name).stem + ".npz")
        np.savez_compressed(path, depth=depth.astype(np.float32), K=photo.K)


def densify(folder, settings=None, *, progress=None):
    """Replace ``point_cloud.npz`` with a dense cloud and keep the sparse one beside it.

    The folder is left as it was when stereo finds fewer points than the features did.
    """
    settings = settings or DenseSettings()
    folder = Path(folder)
    target = folder / "point_cloud.npz"
    with np.load(target) as data:
        sparse = {k: data[k] for k in data.files}
    photos = load_photos(folder, max(settings.long_edge, settings.fine_edge))
    small = [shrink(p, settings.long_edge) for p in photos]
    report = dict(sparse_points=len(sparse["points"]), points=0, used=False)
    middle = np.median(sparse["points"], axis=0)
    links = neighbours(photos, middle, settings)

    def depth_map(i):
        limits = depth_range(photos[i], sparse["points"])
        if limits is None:
            return np.zeros(photos[i].gray.shape, np.float32)
        others = [small[j] for j in links[i][: settings.sources]]
        coarse = sweep(small[i], others, *limits, settings)
        others = [photos[j] for j in links[i][: settings.fine_sources]]
        return refine(photos[i], others, coarse, settings)

    # NumPy and OpenCV release the interpreter lock, so threads are enough here.
    def collect(fn, label):
        results = []
        with ThreadPoolExecutor(settings.workers) as pool:
            for value in pool.map(fn, range(len(photos))):
                results.append(value)
                if progress:
                    progress(f"3/4  {label}  {len(results)}/{len(photos)}")
        return results

    depths = collect(depth_map, "Depth maps")
    report["photos_with_depth"] = sum(bool(d.any()) for d in depths)
    report["depth_vs_features"] = sparse_check(photos, depths, sparse["points"])
    # A depth may be confirmed by any photo that used this one, or was used by it.
    checks = [
        set(near) | {j for j, other in enumerate(links) if i in other}
        for i, near in enumerate(links)
    ]
    def confirm(i):
        return confirmed_points(i, photos, depths, checks[i], settings)

    parts = collect(confirm, "Checking depth")
    report["confirmed_pixels"] = sum(len(p) for p, _, _ in parts)
    points, colors = merge([part[:2] for part in parts], settings.grid)
    keep = inside_silhouettes(points, photos, settings.min_silhouette)
    points, colors = points[keep], colors[keep] / 255.0
    report["points"] = len(points)
    if len(points) <= len(sparse["points"]):
        return report
    np.savez_compressed(folder / "sparse_point_cloud.npz", **sparse)
    np.savez_compressed(target, points=points, colors=colors.clip(0, 1))
    save_depths(folder / "depth", photos, [d for _, _, d in parts])
    report["used"] = True
    return report
