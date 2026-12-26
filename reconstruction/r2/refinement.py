"""Sparse bundle adjustment with the first camera and scale fixed."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import bsr_matrix, coo_matrix, diags
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

MAX_FOCAL_SIGMA = 1.0  # percent, keep the EXIF value when the photos leave more doubt
# Mild priors for an EXIF lens: focal length within 5%, distortion near zero. A second
# radial term did not help the marked points and bends the empty photo corners.
LENS_SIGMA = np.array([0.05, 0.1])


def lens_state(view):
    """Log focal correction from the EXIF value and one radial term."""
    radial = 0.0 if view.distortion is None else view.distortion[0]
    return np.array([np.log(view.K[0, 0] / view.nominal), radial])


def set_lens(view, state):
    focal = view.nominal * np.exp(state[0])
    view.K = view.K.copy()
    view.K[0, 0] = view.K[1, 1] = focal
    view.distortion = np.array([state[1], 0.0, 0.0, 0.0])
    view.place()


def solve(normal, damping, start, target):
    """Solve damped normal equations. Points are eliminated first, 3 x 3 each."""
    normal = normal + diags(damping * normal.diagonal() + 1e-12)
    normal = normal.tocsr()
    A, B, C = normal[:start, :start], normal[:start, start:], normal[start:, start:]
    blocks = C.tobsr((3, 3))
    inverse = bsr_matrix(
        (np.linalg.inv(blocks.data), blocks.indices, blocks.indptr), shape=C.shape
    )
    reduced = B @ inverse
    head = np.linalg.solve(
        (A - reduced @ B.T).toarray(), target[:start] - reduced @ target[start:]
    )
    return np.concatenate([head, inverse @ (target[start:] - B.T @ head)])


def minimize(residual, x, rows, cols, kinds, start, steps=40):
    """Levenberg-Marquardt with a direct solve and a soft L1 loss.

    Bundle adjustment has long shallow valleys, such as focal length against depth.
    The iterative solver in ``least_squares`` stops there early, a direct solve does
    not. No row uses two unknowns of the same kind, so one difference per kind gives
    the whole Jacobian.
    Returns the solution, its normal matrix, the cost and whether it converged.
    """

    def loss(r):
        return 2 * np.sum(np.sqrt(1 + r * r) - 1)

    r = residual(x)
    cost, damping, converged = loss(r), 1e-4, False
    normal = None
    for _ in range(steps):
        slopes = []
        for kind in range(kinds.max() + 1):
            h = 1e-6 * (kinds == kind)
            slopes.append((residual(x + h) - residual(x - h)) / 2e-6)
        values = np.array(slopes)[kinds[cols], rows]
        J = coo_matrix((values, (rows, cols)), shape=(len(r), len(x))).tocsr()
        weighted = J.T @ diags(1 / np.sqrt(1 + r * r))
        normal, gradient = (weighted @ J).tocsc(), weighted @ r
        while damping < 1e8:
            step = solve(normal, damping, start, -gradient)
            trial = residual(x + step)
            if loss(trial) < cost:
                break
            damping *= 10
        else:
            return x, normal, cost, True
        gain = cost - loss(trial)
        x, r, cost, damping = x + step, trial, loss(trial), max(damping / 10, 1e-9)
        if gain < 1e-6 * cost:
            converged = True
            break
    return x, normal, cost, converged


def refine(poses, points, tracks, views, visible, lenses=(), direct=True):
    """Fit poses and points. Also fit the shared terms of every lens in ``lenses``.

    Fitted lenses are written into their views. The third result holds, per lens, the
    focal correction, distortion and the formal uncertainty of the focal length. That
    uncertainty covers pixel noise only. Lenses the photos cannot determine stay as
    they are. ``direct=False`` is the earlier iterative solver, for fixed lenses only.
    """
    cameras = list(poses)
    keys = list(visible)
    if not keys:
        return poses, points, []
    camera_rows = {i: n for n, i in enumerate(cameras)}
    obs = [
        (
            n,
            camera_rows[i],
            (views[i].raw if views[i].lens in lenses else views[i].pixels)[tracks[k][i]],
        )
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
    # Order the unknowns as camera motion, lens terms, points.
    lenses = [g for g in lenses if any(views[i].lens == g for i in cameras)]
    first = [next(views[i] for i in cameras if views[i].lens == g) for g in lenses]
    lens_start = params.size - 1
    start = lens_start + 2 * len(lenses)
    initial = np.r_[
        np.delete(params.ravel(), fixed),
        np.ravel([lens_state(v) for v in first]),
        np.stack([points[k] for k in keys]).ravel(),
    ]
    # The last row stays zero and serves the cameras whose lens is fixed.
    li = np.array(
        [lenses.index(views[i].lens) if views[i].lens in lenses else -1 for i in cameras]
    )[ci]
    if lenses:
        nominal = np.array([views[i].nominal or 1.0 for i in cameras])[ci]
        fitted = li >= 0
        scales = np.stack([views[i].scale for i in cameras])[ci]
        intrinsics[fitted, 0, 0] = (nominal * scales[:, 0])[fitted]
        intrinsics[fitted, 1, 1] = (nominal * scales[:, 1])[fitted]

    def unpack(x):
        motion = np.insert(x[:lens_start], fixed, params.flat[fixed]).reshape(-1, 6)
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
        if lenses:
            state = x[lens_start:start].reshape(-1, 2)
            log_focal, k1 = np.vstack([state, np.zeros(2)])[li].T
            r2 = (camera[:, :2] ** 2).sum(1) / np.maximum(camera[:, 2], 1e-8) ** 2
            bend = np.exp(log_focal) * (1 + r2 * k1)
            camera[:, :2] *= bend[:, None]
        pixel = np.einsum("nij,nj->ni", intrinsics, camera)
        error = (pixel[:, :2] / np.maximum(pixel[:, 2:], 1e-8) - uv).ravel()
        return np.r_[error, (state / LENS_SIGMA).ravel()] if lenses else error

    # Each pixel depends only on one camera and one landmark.
    cam_cols = (ci[:, None] - 1) * 6 + np.arange(6)
    cam_cols = np.where(cam_cols == fixed, -1, cam_cols - (cam_cols > fixed))
    lens_cols = np.where(li[:, None] < 0, -1, lens_start + li[:, None] * 2 + np.arange(2))
    cols = np.c_[
        cam_cols, lens_cols, start + pi[:, None] * 3 + np.arange(3)
    ].repeat(2, axis=0)
    rows, local = np.nonzero(cols >= 0)
    cols = cols[rows, local]
    prior = np.arange(2 * len(lenses))
    rows, cols = np.r_[rows, uv.size + prior], np.r_[cols, lens_start + prior]
    pattern = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(uv.size + len(prior), len(initial))
    )
    if direct:
        motion = np.delete(np.arange(params.size) % 6, fixed)
        lens = 6 + np.arange(2 * len(lenses)) % 2
        kinds = np.r_[motion, lens, 8 + np.arange(3 * len(keys)) % 3]
        solution, normal, cost, converged = minimize(
            residual, initial, rows, cols, kinds, start
        )
    else:
        with threadpool_limits(limits=1):
            solution = least_squares(
                residual,
                initial,
                jac_sparsity=pattern,
                x_scale="jac",
                loss="soft_l1",
                max_nfev=18,
                tr_options={"maxiter": 80},
            ).x
    matrices, xyz = unpack(solution)
    baseline = np.linalg.norm(matrices[1, :, 3])
    matrices[:, :, 3] /= baseline
    report = []
    if lenses:
        # Invert the normal equations, so poses and depths may compensate for focal.
        unit = np.zeros((len(initial), len(lenses)))
        unit[lens_start + 2 * np.arange(len(lenses)), np.arange(len(lenses))] = 1
        variance = (solve(normal, 0, start, unit) * unit).sum(0)
        sigma = 100 * np.sqrt(variance * cost / max(1, uv.size - len(initial)))
        states = solution[lens_start:start].reshape(-1, 2)
        clear = [g for g, value in zip(lenses, sigma) if value < MAX_FOCAL_SIGMA]
        if len(clear) < len(lenses):
            return refine(poses, points, tracks, views, visible, clear)
        for g, state, value in zip(lenses, states, sigma):
            for view in views.values():
                if view.lens == g:
                    set_lens(view, state)
            report.append(
                dict(
                    lens=g,
                    views=sum(views[i].lens == g for i in cameras),
                    focal_change_percent=100 * float(np.expm1(state[0])),
                    focal_sigma_percent=float(value),
                    radial=float(state[1]),
                    converged=converged,
                )
            )
    return dict(zip(cameras, matrices)), dict(zip(keys, xyz / baseline)), report
