"""Two-view geometry. All poses map world coordinates into a camera."""

from dataclasses import dataclass
import cv2
import numpy as np

MAX_ERROR = 2.5  # processed pixels
MIN_ANGLE = 1.0  # degrees
IDENTITY = np.eye(3, 4)


@dataclass
class Verified:
    mask: np.ndarray
    pose: np.ndarray | None = None
    score: float = 0.0


def project(pose, xyz, K):
    camera = xyz @ pose[:, :3].T + pose[:, 3]
    pixels = camera @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return pixels[:, :2] / pixels[:, 2:], camera[:, 2]


def center(pose):
    return -pose[:, :3].T @ pose[:, 3]


def triangulate(a, b, x, y):
    homogeneous = cv2.triangulatePoints(a, b, x.T.copy(), y.T.copy()).T
    valid = np.abs(homogeneous[:, 3]) > 1e-10
    points = np.zeros_like(homogeneous[:, :3])
    points[valid] = homogeneous[valid, :3] / homogeneous[valid, 3:]
    rays1 = points - center(a)
    rays2 = points - center(b)
    angles = np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(rays1, rays2), axis=1), (rays1 * rays2).sum(axis=1)
        )
    )
    return points, valid & (angles > MIN_ANGLE) & (angles < 180 - MIN_ANGLE), angles


def all_match_model(x, y):
    # Non-robust baseline. Project the linear fit onto the essential manifold.
    F, _ = cv2.findFundamentalMat(x, y, cv2.FM_8POINT)
    if F is None:
        return None
    u, _, vt = np.linalg.svd(F)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def verify(pair, views, robust=True):
    n = len(pair.indices)
    empty = Verified(np.zeros(n, bool))
    if n < 8:
        return empty
    a, b = (views[i] for i in pair.ids)
    q, t = pair.indices.T
    x, y = a.rays[q], b.rays[t]
    focal = np.mean([v.intrinsics[0, 0] for v in (a, b)])
    threshold = 1.5 / focal
    if robust:
        E, mask = cv2.findEssentialMat(
            x,
            y,
            np.eye(3),
            method=cv2.USAC_DEFAULT,
            prob=0.999,
            threshold=threshold,
            maxIters=750,
        )
    else:
        E = all_match_model(x, y)
        mask = np.ones((n, 1), np.uint8)
    if E is None or E.shape != (3, 3) or mask is None:
        return empty
    # Identical residual test for both fitted models.
    u, v = (np.column_stack([xy, np.ones(n)]) for xy in (x, y))
    l2, l1 = u @ E.T, v @ E
    denom = np.minimum(
        np.linalg.norm(l1[:, :2], axis=1), np.linalg.norm(l2[:, :2], axis=1)
    )
    good = (mask.ravel() > 0) & (np.abs((v * l2).sum(axis=1)) < threshold * denom)
    result = Verified(good)
    if good.sum() < 12 or good.mean() < 0.15:
        return result
    _, R, T, front = cv2.recoverPose(E, x, y, np.eye(3), mask=good.astype("uint8"))
    pose = np.column_stack([R, T])
    ok = front.ravel() > 0
    if ok.sum() < max(12, 0.55 * good.sum()):
        return result
    _, use, angles = triangulate(IDENTITY, pose, x[ok], y[ok])
    if use.sum() < 12:
        return result
    spread = min(
        np.linalg.svd(z[ok] - z[ok].mean(0), compute_uv=False)[-1] / np.sqrt(ok.sum())
        for z in (x, y)
    )
    if spread < 0.012:
        return result
    result.pose = pose
    result.score = float(
        use.sum() * min(np.median(angles[use]), 12) * min(spread, 0.12) * good.mean()
    )
    return result


def register(view, xyz, ids, robust):
    if len(ids) < 8:
        return None
    uv = view.pixels[ids]
    K = view.intrinsics
    try:
        if robust:
            ok, r, t, inliers = cv2.solvePnPRansac(
                xyz,
                uv,
                K,
                None,
                iterationsCount=500,
                reprojectionError=MAX_ERROR,
                confidence=0.999,
            )
            if not ok or len(inliers) < 8:
                return None
            ix = inliers.ravel()
            r, t = cv2.solvePnPRefineLM(xyz[ix], uv[ix], K, None, r, t)
        else:
            ok, r, t = cv2.solvePnP(xyz, uv, K, None, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                return None
    except cv2.error:
        return None
    pose = np.column_stack([cv2.Rodrigues(r)[0], t])
    pred, depth = project(pose, xyz, K)
    ok = (depth > 0) & (np.linalg.norm(pred - uv, axis=1) < MAX_ERROR)
    if ok.sum() >= max(8, 0.35 * len(ids)):
        return pose
