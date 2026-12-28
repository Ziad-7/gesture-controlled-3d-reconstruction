"""Run geometric verification and build the view graph."""

import numpy as np
from .inputs import load_pairs
from .geometry import verify


def build_graph(root, method, views, output, robust, progress=None):
    edges, seeds, summary = [], [], []
    folder = output / "matches"
    folder.mkdir(exist_ok=True, parents=True)
    total = len(views) * (len(views) - 1) // 2
    for count, pair in enumerate(load_pairs(root, method, views), 1):
        if progress and (count == total or count % max(1, total // 100) == 0):
            progress(f"2/4  Checking pairs  {count}/{total}")
        i, j = pair.ids
        result = verify(pair, views, robust)
        mask = result.mask
        accepted = pair.indices[mask]
        q, t = accepted.T
        np.savez_compressed(
            folder / f"{i}_{j}.npz",
            mask=mask.astype("uint8"),
            image1=i,
            image2=j,
            query_indices=q,
            train_indices=t,
            points1=views[i].pixels[q],
            points2=views[j].pixels[t],
        )
        # Keep background for pose estimation, but prefer seeds on the object.
        foreground = np.ones(len(q), bool)
        for view, ids in [(views[i], q), (views[j], t)]:
            if view.foreground is not None:
                foreground &= view.foreground[ids]
        result.score *= foreground.sum() / max(1, len(q))
        summary.append(
            dict(
                image1=i,
                image2=j,
                matches=len(mask),
                inliers=len(q),
                ratio=float(mask.mean()) if len(mask) else None,
                object_support=int(foreground.sum()),
                seed_score=result.score,
            )
        )
        if result.pose is None:
            continue
        seeds.append((result.score, pair.ids, result.pose))
        edges.extend(
            (float(d), (i, int(x)), (j, int(y)))
            for d, (x, y) in zip(pair.distances[mask], accepted)
        )
    return edges, seeds, summary
