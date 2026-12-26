"""Surface reconstruction from an oriented point cloud.

Three methods, all implicit-surface + marching cubes:

``poisson`` (default)
    Poisson surface reconstruction (Kazhdan, Bolitho & Hoppe, 2006) solved
    on a regular grid with the FFT, as in Kazhdan's 2005 FFT formulation.
    The oriented normals are splatted into a vector field ``V`` and the
    indicator function ``chi`` solves ``laplacian(chi) = div(V)``. The
    result is always closed (watertight), so regions without data are
    *filled in* with a smooth estimate. Those regions are measured and
    flagged by ``quality.py`` / ``flags.py``.

``sdf``
    Signed distance to local tangent planes (Hoppe et al., 1992). Voxels
    far from any input point are masked out, so missing data stays as holes
    instead of being estimated. The mesh is open whenever the capture was
    incomplete.

``tsdf``
    Fusion of the stereo depth maps themselves, see ``fusion.py``. Needs
    ``depth_maps``; the point cloud only sets the bounds.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import trimesh
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .fusion import fuse_depth_maps
from .io import DepthMap


def _grid(points: np.ndarray, resolution: int, padding: float) -> tuple[np.ndarray, float]:
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = float(np.max(hi - lo))
    if extent <= 0:
        raise ValueError("Point cloud has zero extent")
    size = extent * (1.0 + 2.0 * padding)
    h = size / (resolution - 1)
    origin = (lo + hi) / 2.0 - size / 2.0
    return origin, h


def _area_weights(points: np.ndarray, k: int = 8) -> np.ndarray:
    """Approximate surface area represented by each point (density compensation)."""
    k = int(min(k + 1, len(points)))
    dist, _ = cKDTree(points).query(points, k=k)
    r = dist[:, -1]
    weights = r**2
    return weights / max(weights.mean(), 1e-12)


def poisson_fft(
    points: np.ndarray,
    normals: np.ndarray,
    resolution: int = 128,
    padding: float = 0.25,
    smoothing: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """FFT Poisson reconstruction. Returns ``(vertices, faces, info)``."""
    origin, h = _grid(points, resolution, padding)
    shape = (resolution,) * 3
    g = (points - origin) / h
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    weights = _area_weights(points)

    field = np.zeros((3, resolution**3))
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1.0 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1.0 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1.0 - f[:, 2]
                idx = np.clip(i0 + (dx, dy, dz), 0, resolution - 1)
                flat = np.ravel_multi_index(idx.T, shape)
                w = wx * wy * wz * weights
                for c in range(3):
                    field[c] += np.bincount(flat, weights=w * normals[:, c], minlength=resolution**3)
    field = field.reshape((3,) + shape) / h**3

    kx = 2.0 * np.pi * np.fft.fftfreq(resolution, d=h)
    kz = 2.0 * np.pi * np.fft.rfftfreq(resolution, d=h)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2
    gauss = np.exp(-0.5 * (smoothing * h) ** 2 * k2)
    div_hat = 1j * (KX * np.fft.rfftn(field[0]) + KY * np.fft.rfftn(field[1]) + KZ * np.fft.rfftn(field[2]))
    k2[0, 0, 0] = 1.0
    chi_hat = -div_hat * gauss / k2
    chi_hat[0, 0, 0] = 0.0
    chi = np.fft.irfftn(chi_hat, s=shape, axes=(0, 1, 2)).astype(np.float32)

    iso = float(np.mean(map_coordinates(chi, g.T, order=1, mode="nearest")))
    verts, faces, _, _ = marching_cubes(chi, level=iso, spacing=(h, h, h), allow_degenerate=False)
    return verts + origin, faces, {"voxel_size": h, "iso_value": iso, "resolution": resolution}


def tangent_plane_sdf(
    points: np.ndarray,
    normals: np.ndarray,
    spacing: float,
    resolution: int = 128,
    padding: float = 0.05,
    k: int = 8,
    max_distance_factor: float = 3.0,
    noise: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Hoppe-style signed distance to the k nearest tangent planes + marching cubes.

    When the cloud is noisy (plane-fit residual ``noise`` above 0.7 point
    spacings) the distance is averaged over 4x more planes with a wider
    Gaussian, otherwise the zero level set traces individual noisy points.
    """
    origin, h = _grid(points, resolution, padding)
    axis = origin[None, :] + h * np.arange(resolution)[:, None]
    gx, gy, gz = np.meshgrid(axis[:, 0], axis[:, 1], axis[:, 2], indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    tree = cKDTree(points)
    max_dist = max(max_distance_factor * spacing, 3.0 * h)
    nearest, _ = tree.query(grid, k=1, distance_upper_bound=max_dist)
    band = np.isfinite(nearest)
    if band.sum() == 0:
        raise ValueError("No grid voxel lies near the point cloud; increase resolution")

    noisy = noise > 0.7 * spacing
    if noisy:
        k *= 4
    k = int(min(k, len(points)))
    dist, idx = tree.query(grid[band], k=k)
    dist = dist.reshape(len(dist), -1)
    idx = idx.reshape(len(idx), -1)
    offsets = grid[band][:, None, :] - points[idx]
    plane = np.einsum("nkj,nkj->nk", offsets, normals[idx])
    sigma = max(spacing, h, 3.0 * noise if noisy else 0.0)
    w = np.exp(-((dist / sigma) ** 2))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    sdf = np.full(len(grid), np.nan, dtype=np.float32)
    sdf[band] = (w * plane).sum(axis=1)
    # Outside the band the distance is unknown; filling it with +max_dist
    # creates a fake zero-crossing at the band's edge (about max_dist away
    # from the data). Those faces are removed below, the real surface
    # (distance ~0 from the data) is kept. Holes stay holes.
    filled = np.where(band, sdf, max_dist).reshape((resolution,) * 3).astype(np.float32)
    verts, faces, _, _ = marching_cubes(filled, level=0.0, spacing=(h, h, h), allow_degenerate=False)
    verts = verts + origin
    if len(faces):
        centers = verts[faces].mean(axis=1)
        near, _ = tree.query(centers)
        faces = faces[near < 0.5 * max_dist]
    return verts, faces, {"voxel_size": h, "iso_value": 0.0, "resolution": resolution}


def reconstruct_surface(
    points: np.ndarray,
    normals: np.ndarray,
    spacing: float,
    method: str = "poisson",
    resolution: int = 128,
    smoothing: float = 1.5,
    sdf_k: int = 8,
    sdf_max_distance_factor: float = 3.0,
    noise: float = 0.0,
    depth_maps: list[DepthMap] | None = None,
    tsdf_truncation: float = 3.0,
    tsdf_smoothing: float = 0.7,
    tsdf_gap: int = 0,
) -> tuple[trimesh.Trimesh, dict]:
    if method == "poisson":
        verts, faces, info = poisson_fft(points, normals, resolution=resolution, smoothing=smoothing)
    elif method == "sdf":
        verts, faces, info = tangent_plane_sdf(
            points,
            normals,
            spacing,
            resolution=resolution,
            k=sdf_k,
            max_distance_factor=sdf_max_distance_factor,
            noise=noise,
        )
    elif method == "tsdf":
        verts, faces, info = fuse_depth_maps(
            depth_maps or [],
            (points.min(axis=0), points.max(axis=0)),
            resolution=resolution,
            truncation=tsdf_truncation,
            smoothing=tsdf_smoothing,
            gap=tsdf_gap,
        )
    else:
        raise ValueError(f"Unknown method {method!r} (use 'poisson', 'sdf' or 'tsdf')")
    if len(faces) == 0:
        raise ValueError("Marching cubes produced an empty surface")
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    info["method"] = method
    return mesh, info


def remove_small_components(mesh: trimesh.Trimesh, min_fraction: float = 0.05) -> tuple[trimesh.Trimesh, int]:
    """Drop connected pieces with fewer than ``min_fraction`` of the largest piece's faces."""
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh, 0
    sizes = np.array([len(p.faces) for p in parts])
    keep = sizes >= min_fraction * sizes.max()
    kept = [p for p, k in zip(parts, keep, strict=True) if k]
    return trimesh.util.concatenate(kept), int((~keep).sum())


def trim_unsupported(mesh: trimesh.Trimesh, points: np.ndarray, max_distance: float) -> tuple[trimesh.Trimesh, int]:
    """Delete faces whose centroid is farther than ``max_distance`` from every input point."""
    dist, _ = cKDTree(points).query(mesh.triangles_center)
    keep = dist <= max_distance
    removed = int((~keep).sum())
    if removed == 0:
        return mesh, 0
    trimmed = mesh.copy()
    trimmed.update_faces(keep)
    trimmed.remove_unreferenced_vertices()
    return trimmed, removed


def _borders(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """Vertex loops around every opening, in face winding order.

    Openings that touch at a vertex come out as separate loops, so no loop
    visits a vertex twice.
    """
    single = trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)
    follow: dict[int, list[int]] = {}
    for start, end in mesh.edges[single].tolist():
        follow.setdefault(start, []).append(end)
    loops = []
    while follow:
        path = [next(iter(follow))]
        position = {path[0]: 0}
        while path[-1] in follow:
            ends = follow[path[-1]]
            vertex = ends.pop()
            if not ends:
                del follow[path[-1]]
            if vertex in position:  # came back: cut the closed part off the path
                loop = path[position[vertex] :]
                loops.append(np.array(loop))
                for v in loop[1:]:
                    del position[v]
                path = path[: position[vertex] + 1]
            else:
                position[vertex] = len(path)
                path.append(vertex)
    return [loop for loop in loops if len(loop) > 2]


def fill_small_holes(
    mesh: trimesh.Trimesh,
    max_perimeter: float,
    keep_open: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[trimesh.Trimesh, int]:
    """Close openings with a border shorter than ``max_perimeter``. Returns ``(mesh, filled)``.

    ``keep_open`` receives the hole centres and marks real openings.
    """
    vertices = np.asarray(mesh.vertices)
    loops = [
        loop
        for loop in _borders(mesh)
        if np.linalg.norm(vertices[loop] - vertices[np.roll(loop, -1)], axis=1).sum() <= max_perimeter
    ]
    if loops and keep_open is not None:
        real = keep_open(np.array([vertices[loop].mean(axis=0) for loop in loops]))
        loops = [loop for loop, skip in zip(loops, real, strict=True) if not skip]
    if not loops:
        return mesh, 0
    centers, faces = [], [np.asarray(mesh.faces)]
    for loop in loops:
        if len(loop) == 3:
            faces.append(loop[None, ::-1])
            continue
        middle = np.full(len(loop), len(vertices) + len(centers))
        centers.append(vertices[loop].mean(axis=0))
        faces.append(np.column_stack([np.roll(loop, -1), loop, middle]))
    if centers:
        vertices = np.vstack([vertices, centers])
    return trimesh.Trimesh(vertices, np.vstack(faces), process=False), len(loops)


def smooth_borders(mesh: trimesh.Trimesh, iterations: int) -> trimesh.Trimesh:
    """Straighten ragged borders by Taubin smoothing along the border only."""
    loops = _borders(mesh)
    if not loops:
        return mesh
    vertex = np.concatenate(loops)
    before = np.concatenate([np.roll(loop, 1) for loop in loops])
    after = np.concatenate([np.roll(loop, -1) for loop in loops])
    single = np.bincount(vertex, minlength=len(mesh.vertices))[vertex] == 1
    vertex, before, after = vertex[single], before[single], after[single]  # touching borders stay put
    vertices = np.array(mesh.vertices)
    for _ in range(iterations):
        for step in (0.5, -0.53):  # shrink, then grow back
            vertices[vertex] += step * ((vertices[before] + vertices[after]) / 2 - vertices[vertex])
    smooth = mesh.copy()
    smooth.vertices = vertices
    return smooth


def orient_outward(mesh: trimesh.Trimesh, points: np.ndarray, normals: np.ndarray) -> bool:
    """Flip all faces if they disagree with the oriented point normals. Returns True if flipped."""
    _, idx = cKDTree(points).query(mesh.triangles_center)
    agreement = np.einsum("ij,ij->i", mesh.face_normals, normals[idx])
    if np.mean(agreement) < 0:
        mesh.invert()
        return True
    return False


def transfer_colors(mesh: trimesh.Trimesh, points: np.ndarray, colors: np.ndarray | None, k: int = 4) -> None:
    """Colour each vertex with the inverse-distance mean of the nearest point colours."""
    if colors is None:
        return
    k = int(min(k, len(points)))
    dist, idx = cKDTree(points).query(mesh.vertices, k=k)
    dist = dist.reshape(len(dist), -1)
    idx = idx.reshape(len(idx), -1)
    w = 1.0 / np.maximum(dist, 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    rgb = (w[:, :, None] * colors[idx]).sum(axis=1)
    rgba = np.concatenate([np.clip(rgb * 255, 0, 255), np.full((len(rgb), 1), 255)], axis=1)
    mesh.visual.vertex_colors = rgba.astype(np.uint8)


def postprocess_mesh(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray | None,
    spacing: float,
    *,
    min_component_fraction: float = 0.05,
    smoothing_iterations: int = 5,
    trim_factor: float | None = None,
    fragment_fraction: float = 0.0,
    fill_holes: float = 0.0,
    border_iterations: int = 0,
    keep_open: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[trimesh.Trimesh, dict]:
    """Clean, orient and colour a raw mesh.

    The last four options work on the trimmed mesh and are off by default:
    drop pieces below ``fragment_fraction`` of the largest one, fill holes with
    a border shorter than ``fill_holes`` times the object diagonal (unless
    ``keep_open`` says they are real) and smooth the remaining borders.
    """
    info: dict = {}
    mesh, info["removed_components"] = remove_small_components(mesh, min_component_fraction)
    if smoothing_iterations > 0:
        trimesh.smoothing.filter_taubin(mesh, iterations=smoothing_iterations)
    info["trimmed_faces"] = 0
    if trim_factor:
        mesh, info["trimmed_faces"] = trim_unsupported(mesh, points, trim_factor * spacing)
    if fragment_fraction > 0:
        mesh, info["removed_fragments"] = remove_small_components(mesh, fragment_fraction)
    if fill_holes > 0 and len(mesh.faces):
        mesh, info["filled_holes"] = fill_small_holes(mesh, fill_holes * mesh.scale, keep_open)
    if border_iterations > 0 and len(mesh.faces):
        mesh = smooth_borders(mesh, border_iterations)
    mesh.remove_unreferenced_vertices()
    info["flipped_orientation"] = orient_outward(mesh, points, normals)
    transfer_colors(mesh, points, colors)
    return mesh, info
