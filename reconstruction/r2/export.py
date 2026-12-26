"""Write the object folder consumed by reconstruction.surface.io.load_object."""

import json
import shutil
from .geometry import project
import cv2
import numpy as np


def export(folder, views, poses, points, tracks, visible):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    keys = list(visible)
    rows = {k: i for i, k in enumerate(keys)}
    rgb = np.zeros((len(keys), 3))
    counts = np.zeros(len(keys), int)
    xyz = np.stack([points[k] for k in keys])
    votes = np.zeros(len(keys), int)
    masked_views = 0
    cameras = []
    for i, view in views.items():
        image = cv2.imread(str(view.image))
        if image is None:
            raise FileNotFoundError(view.image)
        h, w = image.shape[:2]
        mask = None
        if view.mask:
            mask = cv2.imread(str(view.mask), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (h, w):
                raise ValueError(f"Bad mask {view.mask}")
        name = view.image.name
        if view.distortion is not None:
            maps = cv2.initUndistortRectifyMap(
                view.K, view.distortion, None, view.K, (w, h), cv2.CV_32FC1
            )
            image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
            if mask is not None:
                mask = cv2.remap(mask, *maps, cv2.INTER_NEAREST)
            # A fitted lens rewrites every photo. JPEG keeps large phone sets small.
            name = view.image.stem + (".jpg" if view.lens else ".png")
            quality = [cv2.IMWRITE_JPEG_QUALITY, 97] if view.lens else []
            if not cv2.imwrite(str(folder / "images" / name), image, quality):
                raise OSError(name)
        else:
            shutil.copyfile(view.image, folder / "images" / name)
        if mask is not None:
            (folder / "masks").mkdir(exist_ok=True)
            if not cv2.imwrite(
                str(folder / "masks" / (view.image.stem + ".png")), mask
            ):
                raise OSError(name)
        entry = dict(
            image=name,
            image_id=i,
            width=w,
            height=h,
            K=view.K.tolist(),
            registered=i in poses,
        )
        cameras.append(entry)
        if i not in poses:
            continue
        entry.update(R=poses[i][:, :3].tolist(), t=poses[i][:, 3].tolist())
        if mask is not None:
            # A static object must also project inside its silhouettes in other views.
            uv, depth = project(poses[i], xyz, view.K)
            valid = (
                (depth > 0)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < h)
            )
            x, y = uv[valid].astype(int).T
            votes[valid] += mask[y, x] > 127
            masked_views += 1
        seen = [k for k in keys if i in visible[k]]
        if not seen:
            continue
        xy = np.rint(view.pixels[[tracks[k][i] for k in seen]] / view.scale).astype(int)
        x, y = xy.T
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if mask is not None:
            ok[ok] &= mask[y[ok], x[ok]] > 127
        ix = np.array([rows[k] for k in seen])[ok]
        rgb[ix] += image[y[ok], x[ok], ::-1]
        counts[ix] += 1
    keep = (counts >= 2) & (votes >= 0.55 * masked_views)
    if not keep.any():
        return 0
    np.savez_compressed(
        folder / "point_cloud.npz",
        points=xyz[keep],
        colors=rgb[keep] / counts[keep, None] / 255,
        track_ids=np.array(keys)[keep],
    )
    frame = dict(
        convention="opencv",
        units="initial baseline = 1",
        origin_image_id=next(iter(poses)),
        axes="x right, y down, z forward in first seed camera",
        transform="X_camera = R @ X_world + t",
    )
    (folder / "cameras.json").write_text(
        json.dumps(dict(coordinate_system=frame, cameras=cameras), indent=2)
    )
    return int(keep.sum())
