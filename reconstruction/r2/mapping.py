"""Link pairwise feature IDs, then grow a single reconstruction."""

from collections import defaultdict
import numpy as np
from .geometry import IDENTITY, MAX_ERROR, project, register, triangulate


def link_tracks(edges):
    """Merge strongest links first. Never put two features from one view in a track."""
    groups = {}
    for _, a, b in sorted(edges):
        left = groups.get(a, {a[0]: a[1]})
        right = groups.get(b, {b[0]: b[1]})
        if left.keys() & right.keys():
            continue
        if len(left) < len(right):
            left, right = right, left
        left.update(right)
        for observation in right.items():
            groups[observation] = left
        groups[a] = groups[b] = left
    return list({id(track): track for track in groups.values()}.values())


def extend_points(tracks, views, poses, newest, best):
    """Group by image pair to triangulate in batches. Favor well separated rays."""
    candidates = defaultdict(list)
    for track_id, track in enumerate(tracks):
        if newest not in track:
            continue
        for other in sorted((track.keys() & poses.keys()) - {newest}):
            a, b = sorted((other, newest))
            candidates[a, b].append(track_id)
    for (a, b), ids in candidates.items():
        x, y = (views[i].rays[[tracks[k][i] for k in ids]] for i in (a, b))
        xyz, ok, angles = triangulate(poses[a], poses[b], x, y)
        for i in (a, b):
            pred, z = project(poses[i], xyz, views[i].intrinsics)
            measured = views[i].pixels[[tracks[k][i] for k in ids]]
            ok &= (z > 0) & (np.linalg.norm(pred - measured, axis=1) < MAX_ERROR)
        for row in np.flatnonzero(ok):
            k = ids[row]
            if k not in best or best[k][0] < angles[row]:
                best[k] = (angles[row], xyz[row])
    return {k: x for k, (_, x) in best.items()}


def observations(points, tracks, views, poses):
    """Keep positive-depth observations within the pixel tolerance."""
    kept = defaultdict(dict)
    for i, pose in poses.items():
        ids = [k for k in points if i in tracks[k]]
        if not ids:
            continue
        xyz = np.stack([points[k] for k in ids])
        uv = views[i].pixels[[tracks[k][i] for k in ids]]
        pred, z = project(pose, xyz, views[i].intrinsics)
        for k, err, depth in zip(ids, np.linalg.norm(uv - pred, axis=1), z):
            if depth > 0 and err < MAX_ERROR:
                kept[k][i] = float(err)
    return {k: obs for k, obs in kept.items() if len(obs) >= 2}


def grow(seed, tracks, views, robust):
    poses = dict(seed)
    best = {}
    for i in list(poses)[:-1]:
        extend_points(tracks, views, poses, i, best)
    while True:
        points = extend_points(tracks, views, poses, next(reversed(poses)), best)
        support = {
            i: [k for k in points if i in tracks[k]] for i in views if i not in poses
        }
        added = False
        for i, ids in sorted(support.items(), key=lambda item: -len(item[1])):
            if len(ids) < 8:
                break
            xyz = np.stack([points[k] for k in ids])
            pose = register(views[i], xyz, [tracks[k][i] for k in ids], robust)
            if pose is not None:
                added = True
                poses[i] = pose
                break
        if not added:
            break
    return poses, points


def reconstruct(views, edges, seeds, robust):
    tracks = link_tracks(edges)
    best = ({}, {})
    best_score = 0
    for _, (a, b), pose in sorted(seeds, key=lambda s: -s[0])[:4]:
        poses, points = grow({a: IDENTITY, b: pose}, tracks, views, robust)
        if len(points) < 8:
            continue
        score = sum(
            sum(
                views[i].foreground is None or views[i].foreground[tracks[k][i]]
                for i in obs
            )
            >= 2
            for k, obs in observations(points, tracks, views, poses).items()
        )
        if score > best_score:
            best_score = score
            best = poses, points
        if len(poses) == len(views) and score >= 0.75 * len(points):
            break
    return best[0], best[1], tracks
