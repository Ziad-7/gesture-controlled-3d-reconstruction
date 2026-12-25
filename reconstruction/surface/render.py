"""Dependency-light mesh rendering for side-by-side comparisons.

A painter's-algorithm rasteriser on top of OpenCV: triangles are projected
with R2's camera (K, R, t), sorted back-to-front and filled. This keeps the
pipeline headless (no OpenGL) so it runs on any laptop or CI machine.
"""

from __future__ import annotations

import cv2
import numpy as np
import trimesh

from .io import Camera

BASE_COLOR = np.array([0.72, 0.74, 0.78])


def look_at(center, target, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` for an OpenCV camera at ``center`` looking at ``target``."""
    center = np.asarray(center, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - center
    forward /= np.linalg.norm(forward)
    up = np.asarray(up, dtype=np.float64)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    return R, -R @ center


def intrinsics(width: int, height: int, fov_deg: float = 50.0) -> np.ndarray:
    f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def orbit_cameras(
    target,
    radius: float,
    count: int,
    *,
    elevation_deg: float = 20.0,
    width: int = 640,
    height: int = 480,
    fov_deg: float = 50.0,
    start_deg: float = 0.0,
) -> list[Camera]:
    target = np.asarray(target, dtype=np.float64)
    K = intrinsics(width, height, fov_deg)
    cams = []
    elev = np.radians(elevation_deg)
    for i in range(count):
        az = np.radians(start_deg) + 2 * np.pi * i / count
        center = target + radius * np.array([np.cos(az) * np.cos(elev), np.sin(az) * np.cos(elev), np.sin(elev)])
        R, t = look_at(center, target)
        cams.append(Camera(name=f"view_{i:03d}", K=K.copy(), R=R, t=t, width=width, height=height))
    return cams


def render_mesh(
    mesh: trimesh.Trimesh,
    cam: Camera,
    background=(255, 255, 255),
    near: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(BGR uint8 image, boolean silhouette mask)``."""
    img = np.empty((cam.height, cam.width, 3), dtype=np.uint8)
    img[:] = np.asarray(background, dtype=np.uint8)
    mask = np.zeros((cam.height, cam.width), dtype=np.uint8)
    if len(mesh.faces) == 0:
        return img, mask.astype(bool)

    uv, z = cam.project(np.asarray(mesh.vertices))
    tri_z = z[mesh.faces]
    visible = (tri_z > near).all(axis=1)
    tri_uv = uv[mesh.faces]
    inside = (
        (tri_uv[:, :, 0].max(axis=1) >= 0)
        & (tri_uv[:, :, 0].min(axis=1) < cam.width)
        & (tri_uv[:, :, 1].max(axis=1) >= 0)
        & (tri_uv[:, :, 1].min(axis=1) < cam.height)
    )
    centers = mesh.triangles_center
    to_cam = cam.center - centers
    to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-12)
    facing = np.einsum("ij,ij->i", mesh.face_normals, to_cam)
    if mesh.is_watertight and mesh.is_winding_consistent:
        visible &= facing > 0
    keep = np.flatnonzero(visible & inside)
    if len(keep) == 0:
        return img, mask.astype(bool)

    shade = 0.35 + 0.65 * np.abs(facing[keep])
    colors = None
    vc = getattr(mesh.visual, "vertex_colors", None)
    if getattr(mesh.visual, "kind", None) == "vertex" and vc is not None and len(vc) == len(mesh.vertices):
        colors = vc[:, :3].astype(np.float64)[mesh.faces[keep]].mean(axis=1) / 255.0
    if colors is None:
        colors = np.broadcast_to(BASE_COLOR, (len(keep), 3))
    bgr = np.clip(colors[:, ::-1] * shade[:, None] * 255.0, 0, 255).astype(np.int32)

    order = np.argsort(-tri_z[keep].mean(axis=1))
    pts = np.round(tri_uv[keep] * 16).astype(np.int32)
    for i in order:
        cv2.fillConvexPoly(img, pts[i], bgr[i].tolist(), lineType=cv2.LINE_AA, shift=4)
        cv2.fillConvexPoly(mask, pts[i], 255, shift=4)
    return img, mask > 0


def silhouette_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (32, 32, 32), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def side_by_side(photo: np.ndarray, render: np.ndarray, mask: np.ndarray, title: str = "") -> np.ndarray:
    """Original photo | mesh rendered from the same pose | overlay with mesh outline."""
    overlay = photo.copy()
    overlay[mask] = (0.45 * photo[mask] + 0.55 * render[mask]).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (0, 200, 255), 2, cv2.LINE_AA)
    panels = [
        _label(photo, f"photo {title}".strip()),
        _label(render, "mesh (same camera)"),
        _label(overlay, "overlay"),
    ]
    gap = np.full((photo.shape[0], 6, 3), 255, dtype=np.uint8)
    return np.hstack([panels[0], gap, panels[1], gap, panels[2]])


def turntable(mesh: trimesh.Trimesh, count: int = 4, size: int = 360, elevation_deg: float = 25.0) -> np.ndarray:
    """Grid of views around the mesh (useful when no photos are available)."""
    center = mesh.bounding_box.centroid
    radius = 1.9 * float(np.linalg.norm(mesh.extents)) / 2 / np.tan(np.radians(25))
    cams = orbit_cameras(center, radius, count, elevation_deg=elevation_deg, width=size, height=size)
    tiles = [_label(render_mesh(mesh, c)[0], f"azimuth {int(360 * i / count)} deg") for i, c in enumerate(cams)]
    gap = np.full((size, 6, 3), 255, dtype=np.uint8)
    row = [tiles[0]]
    for tile in tiles[1:]:
        row += [gap, tile]
    return np.hstack(row)
