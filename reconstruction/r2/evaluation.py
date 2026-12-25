"""Independent checks. Reference poses and annotations never enter fitting."""

import json
import numpy as np
import cv2
from .geometry import center, project


def stats(values):
    values = np.asarray(list(values), float)
    if not len(values):
        return None
    return dict(
        count=len(values),
        median=float(np.median(values)),
        mean=float(values.mean()),
        p90=float(np.percentile(values, 90)),
        rmse=float(np.sqrt(np.mean(values**2))),
    )


def reference_errors(root, views, poses):
    if len(poses) < 3 or next(iter(views.values())).source != "DTU intrinsics":
        return None
    ids = {
        r["image_id"]: r["camera_id"]
        for r in json.loads((root / "images.json").read_text())
    }
    truth = []
    with np.load(
        next(iter(views.values())).image.parent.parent / "cameras.npz"
    ) as archive:
        for i in poses:
            _, R, C, *_ = cv2.decomposeProjectionMatrix(
                archive[f"world_mat_{ids[i]}"][:3].astype(float)
            )
            truth.append((R, (C[:3] / C[3]).ravel()))
    x = np.stack([center(p) for p in poses.values()])
    y = np.stack([c for _, c in truth])
    x -= x.mean(0)
    y -= y.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1, 1, np.linalg.det(u @ vt)])
    rot = (u * sign) @ vt
    scale = (s @ sign) / (x * x).sum()
    errors = np.linalg.norm(scale * x @ rot - y, axis=1)
    angles = [
        np.degrees(np.linalg.norm(cv2.Rodrigues(p[:, :3] @ rot @ R.T)[0]))
        for p, (R, _) in zip(poses.values(), truth)
    ]
    return dict(center_error_reference_units=stats(errors), rotation_deg=stats(angles))


def landmark_checks(path, views, poses):
    if not path or not path.exists():
        return None
    by_name = {v.image.name: i for i, v in views.items()}
    checks = {}
    for name, marks in json.loads(path.read_text()).items():
        available = [
            (by_name[f], pixel) for f, pixel in marks.items() if by_name[f] in poses
        ]
        errors = []
        if len(available) >= 3:
            for held, pixel in available:
                rows = []
                for i, uv in available:
                    if i == held:
                        continue
                    x, y = views[i].normalize([uv])[0]
                    a, b, c = poses[i]
                    rows.extend([x * c - a, y * c - b])
                point = np.linalg.svd(rows)[2][-1]
                if abs(point[-1]) < 1e-10:
                    continue
                pred, depth = project(
                    poses[held], (point[:3] / point[3])[None], views[held].K
                )
                measured = views[held].normalize([pixel])[0]
                expected = (views[held].K @ np.r_[measured, 1])[:2]
                if depth[0] > 0:
                    errors.append(np.linalg.norm(pred[0] - expected))
        checks[name] = dict(registered_marks=len(available), held_out_px=stats(errors))
    return checks
