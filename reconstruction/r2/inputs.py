"""Keep R1's image, feature and match IDs intact across coordinate changes."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class View:
    id: int
    image: Path
    mask: Path | None
    K: np.ndarray  # Original resolution
    scale: np.ndarray
    distortion: np.ndarray | None
    source: str
    pixels: np.ndarray  # Processed, undistorted
    rays: np.ndarray  # Normalized xy

    foreground: np.ndarray | None = None

    @property
    def intrinsics(self):
        return np.diag([*self.scale, 1]) @ self.K

    def normalize(self, original_pixels):
        return cv2.undistortPoints(
            np.asarray(original_pixels, dtype=float).reshape(-1, 1, 2),
            self.K,
            self.distortion,
        ).reshape(-1, 2)


@dataclass
class Pair:
    ids: tuple[int, int]
    indices: np.ndarray
    distances: np.ndarray


def calibration(photo, info):
    if info.get("camera_matrix") is not None:
        return np.asarray(info["camera_matrix"], float), "calibration"
    with Image.open(photo) as image:
        focal = info.get("focal_35mm") or image.getexif().get_ifd(34665).get(41989)
        if not focal:
            raise ValueError(
                f"{photo}: supply camera_matrix or focal_35mm in camera_info.json"
            )
        w, h = image.size
        if image.getexif().get(274, 1) in (5, 6, 7, 8):
            h, w = w, h
    f = float(focal) * np.hypot(w, h) / np.hypot(36, 24)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), "35mm approximation"


def load_views(root, method, data=Path("data")):
    views = {}
    folder = data / "objects" / root.name
    config = data / "objects/camera_info.json"
    info = json.loads(config.read_text()).get(root.name, {}) if config.exists() else {}
    dtu = data / "dtu" / root.name
    for row in json.loads((root / "images.json").read_text()):
        i = row["image_id"]
        camera = row.get("camera_id")
        scale = np.array([row["scale_x"], row["scale_y"]])
        mask = dist = None
        if camera is not None:
            photo = dtu / "image" / row["filename"]
            mask = dtu / "mask" / f"{camera:03}.png"
            with np.load(dtu / "cameras.npz") as archive:
                projection = archive[f"world_mat_{camera}"][:3].astype(float)
                K = cv2.decomposeProjectionMatrix(projection)[0]
                K /= K[2, 2]
            source = "DTU intrinsics"
        else:
            photo = folder / row["filename"]
            K, source = calibration(photo, info)
            if info.get("distortion_coefficients") is not None:
                dist = np.array(info["distortion_coefficients"], float)
            mask = folder / "masks" / (photo.stem + ".png")
        with np.load(root / method / "features" / f"{i}.npz") as features:
            raw = features["points"].astype(float)
        view = View(
            i,
            photo,
            mask if mask.exists() else None,
            K,
            scale,
            dist,
            source,
            raw,
            np.empty((0, 2)),
        )
        if len(raw):
            view.rays = view.normalize(raw / scale)
            view.pixels = (
                view.rays * view.intrinsics.diagonal()[:2] + view.intrinsics[:2, 2]
            )
        if view.mask:
            region = cv2.imread(str(view.mask), cv2.IMREAD_GRAYSCALE)
            if region is None:
                raise FileNotFoundError(view.mask)
            h, w = region.shape
            xy = np.rint(raw / scale).astype(int)
            view.foreground = (
                region[xy[:, 1].clip(0, h - 1), xy[:, 0].clip(0, w - 1)] > 127
            )
        views[i] = view
    return views


def load_pairs(root, method, views):
    from itertools import combinations

    for i, j in combinations(sorted(views), 2):
        path = root / method / "matches" / f"{i}_{j}.npz"
        with np.load(path) as m:
            if (int(m["image1"]), int(m["image2"])) != (i, j):
                raise ValueError(f"R1 ID mismatch in {path}")
            indices = np.column_stack([m["query_indices"], m["train_indices"]])
            for k, view in enumerate((views[i], views[j])):
                ids = indices[:, k]
                if np.any(ids < 0) or np.any(ids >= len(view.pixels)):
                    raise ValueError(f"Invalid feature IDs in {path}")
                if view.distortion is None and not np.allclose(
                    view.pixels[ids], m[f"points{k+1}"], atol=1e-4
                ):
                    raise ValueError(f"Stale R1 feature coordinates in {path}")
            yield Pair((i, j), indices, m["distances"])
