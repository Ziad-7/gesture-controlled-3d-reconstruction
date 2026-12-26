"""Input/output for the R3 surface-reconstruction stage.

Input contract (one folder per object, produced by R1 + R2)::

    <object>/
        point_cloud.ply     # R2: combined point cloud (x, y, z [, red, green, blue])
        cameras.json        # R2: camera poses + intrinsics (see ``load_cameras``)
        images/             # R1: original photographs referenced by cameras.json
        masks/              # optional: object masks (same file names, .png)
        depth/              # optional: dense stereo depth, one <photo stem>.npz per view

``point_cloud`` may also be ``.npy`` / ``.npz`` (``points`` [, ``colors``]) or
an ASCII ``.xyz`` / ``.txt`` file with ``x y z [r g b]`` per line.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

POINT_CLOUD_NAMES = (
    "point_cloud.ply",
    "point_cloud.npz",
    "point_cloud.npy",
    "point_cloud.xyz",
    "point_cloud.txt",
)


@dataclass
class Camera:
    """Pinhole camera in the OpenCV convention.

    A world point ``X`` maps to camera coordinates ``x_cam = R @ X + t``
    (``+z`` looks forward, ``+y`` points down in the image) and to pixels
    ``u ~ K @ x_cam``.
    """

    name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    image_path: Path | None = None
    mask_path: Path | None = None
    dist: np.ndarray | None = None
    registered: bool = True

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return pixel coordinates (N, 2) and depths (N,) of world points."""
        cam = points @ self.R.T + self.t
        z = cam[:, 2]
        safe_z = np.where(np.abs(z) < 1e-12, 1e-12, z)
        uv = (cam @ self.K.T)[:, :2] / safe_z[:, None]
        return uv, z

    def scaled(self, scale: float) -> Camera:
        """Same camera for an image resized by ``scale``."""
        K = self.K.copy()
        K[:2] *= scale
        return Camera(
            name=self.name,
            K=K,
            R=self.R,
            t=self.t,
            width=max(1, int(round(self.width * scale))),
            height=max(1, int(round(self.height * scale))),
            image_path=self.image_path,
            mask_path=self.mask_path,
            dist=self.dist,
            registered=self.registered,
        )


@dataclass
class DepthMap:
    """Depth along the camera's z axis per pixel, 0 where unknown.

    ``camera`` holds the intrinsics and size of the depth map, not of the photo.
    """

    camera: Camera
    depth: np.ndarray
    mask: np.ndarray | None = None


@dataclass
class ObjectInput:
    name: str
    root: Path
    points: np.ndarray
    colors: np.ndarray | None
    cameras: list[Camera] = field(default_factory=list)
    coordinate_system: dict = field(default_factory=dict)
    views_total: int = 0


def find_point_cloud(object_dir: Path) -> Path:
    for name in POINT_CLOUD_NAMES:
        candidate = object_dir / name
        if candidate.exists():
            return candidate
    plys = sorted(object_dir.glob("*.ply"))
    if plys:
        return plys[0]
    raise FileNotFoundError(f"No point cloud in {object_dir} (expected one of {', '.join(POINT_CLOUD_NAMES)})")


def _normalize_colors(colors: np.ndarray | None, n: int) -> np.ndarray | None:
    if colors is None:
        return None
    colors = np.asarray(colors)
    if colors.ndim != 2 or colors.shape[0] != n or colors.shape[1] < 3:
        return None
    colors = colors[:, :3].astype(np.float64)
    if colors.max(initial=0.0) > 1.0:
        colors = colors / 255.0
    return np.clip(colors, 0.0, 1.0)


def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load ``(points (N,3) float64, colors (N,3) in [0,1] or None)``."""
    path = Path(path)
    suffix = path.suffix.lower()
    colors = None
    if suffix == ".ply":
        import trimesh

        geom = trimesh.load(path, process=False)
        points = np.asarray(geom.vertices, dtype=np.float64)
        visual_colors = getattr(geom, "colors", None)
        if (visual_colors is None or len(visual_colors) == 0) and hasattr(geom, "visual"):
            visual_colors = getattr(geom.visual, "vertex_colors", None)
        if visual_colors is not None and len(visual_colors) == len(points):
            colors = np.asarray(visual_colors)
    elif suffix == ".npz":
        data = np.load(path)
        points = np.asarray(data["points"], dtype=np.float64)
        colors = data["colors"] if "colors" in data else None
    elif suffix == ".npy":
        arr = np.load(path)
        points = np.asarray(arr[:, :3], dtype=np.float64)
        colors = arr[:, 3:6] if arr.shape[1] >= 6 else None
    elif suffix in (".xyz", ".txt"):
        arr = np.loadtxt(path, ndmin=2)
        points = arr[:, :3].astype(np.float64)
        colors = arr[:, 3:6] if arr.shape[1] >= 6 else None
    else:
        raise ValueError(f"Unsupported point cloud format: {path}")

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Point cloud {path} must have shape (N, 3), got {points.shape}")
    finite = np.isfinite(points).all(axis=1)
    colors = _normalize_colors(colors, len(points))
    points = points[finite]
    if colors is not None:
        colors = colors[finite]
    return points, colors


def save_point_cloud(
    path: Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> None:
    """Write a binary little-endian PLY (opens in MeshLab, CloudCompare, Blender)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    data = np.empty(n, dtype=fields)
    data["x"], data["y"], data["z"] = np.asarray(points).T
    if normals is not None:
        data["nx"], data["ny"], data["nz"] = np.asarray(normals).T
    if colors is not None:
        rgb = np.clip(np.round(np.asarray(colors) * 255.0), 0, 255).astype(np.uint8)
        data["red"], data["green"], data["blue"] = rgb.T
    ply_types = {"<f4": "float", "u1": "uchar"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property {ply_types[t]} {name}" for name, t in fields]
    header.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(data.tobytes())


def _resolve_image(object_dir: Path, name: str | None) -> Path | None:
    if not name:
        return None
    name_path = Path(name)
    candidates = [name_path] if name_path.is_absolute() else []
    candidates += [object_dir / "images" / name_path, object_dir / "images" / name_path.name, object_dir / name_path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _resolve_mask(object_dir: Path, name: str | None) -> Path | None:
    if not name:
        return None
    stem = Path(name).stem
    for ext in (".png", ".jpg", ".bmp"):
        candidate = object_dir / "masks" / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def load_cameras(path: Path, object_dir: Path | None = None) -> tuple[list[Camera], dict]:
    """Load ``cameras.json``.

    Expected schema::

        {
          "coordinate_system": {"convention": "opencv", "units": "arbitrary", ...},
          "cameras": [
            {"image": "IMG_0001.jpg", "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],
             "R": [[...],[...],[...]], "t": [tx,ty,tz],
             "width": 4032, "height": 3024,
             "dist": [k1,k2,p1,p2,k3],      # optional
             "registered": true}            # optional, false = view failed to register
          ]
        }

    ``views`` is accepted as an alias of ``cameras``. ``R``/``t`` map world to
    camera coordinates. A camera ``center`` may be given instead of ``t``.
    """
    cameras, frame, _ = _read_views(path, object_dir)
    return cameras, frame


def _read_views(path: Path, object_dir: Path | None = None) -> tuple[list[Camera], dict, int]:
    """Include failed registrations in the attempted view count without fabricating poses."""
    path = Path(path)
    object_dir = Path(object_dir) if object_dir else path.parent
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    entries = payload.get("cameras", payload.get("views", []))
    cameras: list[Camera] = []
    for i, entry in enumerate(entries):
        registered = bool(entry.get("registered", True))
        image_name = entry.get("image")
        if not registered and ("R" not in entry or "K" not in entry):
            continue
        R = np.asarray(entry["R"], dtype=np.float64).reshape(3, 3)
        if "t" in entry:
            t = np.asarray(entry["t"], dtype=np.float64).reshape(3)
        else:
            t = -R @ np.asarray(entry["center"], dtype=np.float64).reshape(3)
        image_path = _resolve_image(object_dir, image_name)
        width, height = entry.get("width"), entry.get("height")
        if (width is None or height is None) and image_path is not None:
            import cv2

            img = cv2.imread(str(image_path))
            if img is not None:
                height, width = img.shape[:2]
        if width is None or height is None:
            raise ValueError(f"Camera {i} in {path} needs width/height or a readable image")
        dist = entry.get("dist")
        cameras.append(
            Camera(
                name=Path(image_name).stem if image_name else f"view_{i:03d}",
                K=np.asarray(entry["K"], dtype=np.float64).reshape(3, 3),
                R=R,
                t=t,
                width=int(width),
                height=int(height),
                image_path=image_path,
                mask_path=_resolve_mask(object_dir, image_name),
                dist=np.asarray(dist, dtype=np.float64) if dist is not None else None,
                registered=registered,
            )
        )
    return cameras, payload.get("coordinate_system", {}), len(entries)


def save_cameras(
    path: Path,
    cameras: list[Camera],
    coordinate_system: dict | None = None,
    image_names: list[str] | None = None,
) -> None:
    payload = {
        "coordinate_system": coordinate_system or {},
        "cameras": [],
    }
    for i, cam in enumerate(cameras):
        image = image_names[i] if image_names else (cam.image_path.name if cam.image_path else None)
        entry = {
            "image": image,
            "K": cam.K.tolist(),
            "R": cam.R.tolist(),
            "t": cam.t.tolist(),
            "width": cam.width,
            "height": cam.height,
            "registered": cam.registered,
        }
        if cam.dist is not None:
            entry["dist"] = cam.dist.tolist()
        payload["cameras"].append(entry)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_object(object_dir: Path) -> ObjectInput:
    object_dir = Path(object_dir)
    points, colors = load_point_cloud(find_point_cloud(object_dir))
    cameras: list[Camera] = []
    coordinate_system: dict = {}
    cameras_path = object_dir / "cameras.json"
    views_total = 0
    if cameras_path.exists():
        cameras, coordinate_system, views_total = _read_views(cameras_path, object_dir)
    return ObjectInput(
        name=object_dir.name,
        root=object_dir,
        points=points,
        colors=colors,
        cameras=cameras,
        coordinate_system=coordinate_system,
        views_total=views_total,
    )


def load_depth_maps(object_dir: Path, cameras: list[Camera]) -> list[DepthMap]:
    """Depth maps of the registered cameras (``depth/<photo stem>.npz`` with ``depth`` and ``K``)."""
    import cv2

    maps = []
    for cam in cameras:
        path = Path(object_dir) / "depth" / f"{cam.name}.npz"
        if not cam.registered or not path.exists():
            continue
        with np.load(path) as data:
            depth = np.nan_to_num(data["depth"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3)
        height, width = depth.shape
        mask = cv2.imread(str(cam.mask_path), cv2.IMREAD_GRAYSCALE) if cam.mask_path is not None else None
        if mask is not None:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 127
        maps.append(DepthMap(replace(cam, K=K, width=width, height=height), depth, mask))
    return maps


def discover_objects(data_root: Path) -> list[Path]:
    """Every sub-folder of ``data_root`` that contains a point cloud."""
    data_root = Path(data_root)
    found = []
    for child in sorted(p for p in data_root.iterdir() if p.is_dir()):
        try:
            find_point_cloud(child)
        except FileNotFoundError:
            continue
        found.append(child)
    return found
