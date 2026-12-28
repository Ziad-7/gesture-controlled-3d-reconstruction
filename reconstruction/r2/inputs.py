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
    raw: np.ndarray | None = None  # Processed, still distorted
    lens: str | None = None  # Set only when the focal length came from EXIF
    nominal: float | None = None  # EXIF focal length in original pixels

    @property
    def intrinsics(self):
        return np.diag([*self.scale, 1]) @ self.K

    def normalize(self, original_pixels):
        return cv2.undistortPoints(
            np.asarray(original_pixels, dtype=float).reshape(-1, 1, 2),
            self.K,
            self.distortion,
        ).reshape(-1, 2)

    def place(self):
        """Undistort the raw keypoints with the current K and distortion."""
        if len(self.raw):
            self.rays = self.normalize(self.raw / self.scale)
            self.pixels = (
                self.rays * self.intrinsics.diagonal()[:2] + self.intrinsics[:2, 2]
            )


@dataclass
class Pair:
    ids: tuple[int, int]
    indices: np.ndarray
    distances: np.ndarray


def capture_settings(photo):
    """Upright size, lens, digital zoom and 35 mm focal length of one photo."""
    with Image.open(photo) as image:
        exif = image.getexif()
        details = exif.get_ifd(34665)
        size = image.size[::-1] if exif.get(274, 1) in (5, 6, 7, 8) else image.size
    lens = " ".join(str(v) for v in (exif.get(271), exif.get(272), details.get(37386)))
    return size, lens, float(details.get(41988) or 1), details.get(41989)


def calibration(photo, info):
    (w, h), lens, zoom, equivalent = capture_settings(photo)
    if info.get("camera_matrix") is not None:
        measured = info.get("calibration")  # Written by calibrate_camera.py
        if measured and (
            [w, h] != [info["original_width"], info["original_height"]]
            or (equivalent and [lens, zoom, equivalent] != measured["capture"])
        ):
            raise ValueError(f"{photo}: size, lens or zoom differs from the calibration")
        return np.asarray(info["camera_matrix"], float), "calibration"
    focal = info.get("focal_35mm")
    if not focal and equivalent:
        # Samsung leaves digital zoom out of the 35 mm value. iPhones include it.
        crop = max(1, zoom) if lens.lower().startswith("samsung") else 1
        focal = equivalent * crop
    if not focal:
        focal = info.get("fallback_focal_35mm")
    if not focal:
        raise ValueError(
            f"{photo}: supply camera_matrix or focal_35mm in camera_info.json"
        )
    f = float(focal) * np.hypot(w, h) / np.hypot(36, 24)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), "35mm approximation"


def load_views(root, method, data=Path("data")):
    views = {}
    folder = data / "objects" / root.name
    config = data / "objects/camera_info.json"
    info = json.loads(config.read_text()).get(root.name, {}) if config.exists() else {}
    if (folder / "import.json").is_file():
        info = json.loads((folder / "import.json").read_text(encoding="utf-8"))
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
            raw=raw,
        )
        view.place()
        if source == "35mm approximation" and dist is None:
            view.lens, view.nominal = capture_settings(photo)[1], K[0, 0]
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
