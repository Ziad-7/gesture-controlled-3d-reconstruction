"""Sparse bundle adjustment with the first camera and scale fixed."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits


def refine(poses, points, tracks, views, visible):
    cameras = list(poses)
    keys = list(visible)
    if not keys:
        return poses, points
    camera_rows = {i: n for n, i in enumerate(cameras)}
    obs = [
        (n, camera_rows[i], views[i].pixels[tracks[k][i]])
        for n, k in enumerate(keys)
        for i in visible[k]
    ]
    pi, ci, uv = map(np.asarray, zip(*obs))
    intrinsics = np.stack([views[i].intrinsics for i in cameras])[ci]
    params = np.array(
        [
            np.r_[cv2.Rodrigues(poses[i][:, :3])[0].ravel(), poses[i][:, 3]]
            for i in cameras[1:]
        ]
    )
    # Fix the largest translation component of camera two to remove scale ambiguity.
    fixed = 3 + np.argmax(abs(params[0, 3:]))
    start = params.size - 1
    initial = np.r_[
        np.delete(params.ravel(), fixed), np.stack([points[k] for k in keys]).ravel()
    ]

    def unpack(x):
        motion = np.insert(x[:start], fixed, params.flat[fixed]).reshape(-1, 6)
        R = Rotation.from_rotvec(motion[:, :3]).as_matrix()
        extrinsics = np.concatenate([R, motion[:, 3:, None]], axis=2)
        return np.concatenate([poses[cameras[0]][None], extrinsics]), x[start:].reshape(
            -1, 3
        )

    def residual(x):
        matrices, xyz = unpack(x)
        transform = matrices[ci]
        camera = (
            np.einsum("nij,nj->ni", transform[:, :, :3], xyz[pi]) + transform[:, :, 3]
        )
        pixel = np.einsum("nij,nj->ni", intrinsics, camera)
        return (pixel[:, :2] / np.maximum(pixel[:, 2:], 1e-8) - uv).ravel()

    # Each pixel depends only on one camera and one landmark.
    cam_cols = (ci[:, None] - 1) * 6 + np.arange(6)
    cam_cols = np.where(cam_cols == fixed, -1, cam_cols - (cam_cols > fixed))
    cols = np.c_[cam_cols, start + pi[:, None] * 3 + np.arange(3)].repeat(2, axis=0)
    rows, local = np.nonzero(cols >= 0)
    pattern = coo_matrix(
        (np.ones(len(rows)), (rows, cols[rows, local])), shape=(uv.size, len(initial))
    )
    with threadpool_limits(limits=1):
        fit = least_squares(
            residual,
            initial,
            jac_sparsity=pattern,
            x_scale="jac",
            loss="soft_l1",
            max_nfev=18,
            tr_options={"maxiter": 80},
        )
    matrices, xyz = unpack(fit.x)
    baseline = np.linalg.norm(matrices[1, :, 3])
    matrices[:, :, 3] /= baseline
    return dict(zip(cameras, matrices)), dict(zip(keys, xyz / baseline))
