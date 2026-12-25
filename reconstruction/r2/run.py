import json
from tempfile import TemporaryDirectory
from uuid import uuid4
from pathlib import Path
import cv2
import numpy as np
from .evaluation import landmark_checks, reference_errors, stats
from .export import export
from .inputs import load_views
from .mapping import observations, reconstruct
from .pipeline import build_graph
from .refinement import refine


def run(
    name,
    method="SIFT",
    robust=True,
    handoff=None,
    landmarks=None,
    results=Path("results"),
):
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("Expected one object name")
    cv2.setRNGSeed(353)
    root = results / "r1" / name
    output = results / "r2" / name / method / ("ransac" if robust else "all_matches")
    views = load_views(root, method)
    edges, seeds, pairs = build_graph(root, method, views, output, robust)
    (output / "pairs.json").write_text(json.dumps(pairs, indent=2))
    poses, points, tracks = reconstruct(views, edges, seeds, robust)
    visible = observations(points, tracks, views, poses)
    if visible:
        poses, points = refine(poses, points, tracks, views, visible)
        visible = observations(points, tracks, views, poses)
    report = dict(
        object=name,
        method=method,
        ransac=robust,
        seed=list(poses)[:2],
        registered=list(poses),
        failed_views=[v.image.name for i, v in views.items() if i not in poses],
        calibration={i: v.source for i, v in views.items()},
        points=len(visible),
        pairs=len(pairs),
        inliers=sum(p["inliers"] for p in pairs),
        matches=sum(p["matches"] for p in pairs),
        reprojection_processed_px=stats(
            e for obs in visible.values() for e in obs.values()
        ),
        landmarks=landmark_checks(landmarks, views, poses),
        reference=reference_errors(root, views, poses),
    )
    if visible:
        rows = [
            (k, i, tracks[k][i], error)
            for k, obs in visible.items()
            for i, error in obs.items()
        ]
        track_ids, image_ids, feature_ids, errors = map(np.array, zip(*rows))
        np.savez_compressed(
            output / "tracks.npz",
            track_ids=track_ids,
            image_ids=image_ids,
            feature_ids=feature_ids,
            errors=errors,
        )
    else:
        (output / "tracks.npz").unlink(missing_ok=True)
    if handoff:
        handoff.mkdir(exist_ok=True, parents=True)
        destination = handoff / name
        # Build in isolation. Never mix masks or a point cloud from a previous run.
        with TemporaryDirectory(dir=handoff.parent) as temp:
            staged = Path(temp) / name
            report["exported"] = (
                export(staged, views, poses, points, tracks, visible) if visible else 0
            )
            if destination.exists():
                metadata = destination / "cameras.json"
                if not metadata.is_file() or "origin_image_id" not in json.loads(
                    metadata.read_text()
                ).get("coordinate_system", {}):
                    raise FileExistsError(f"Unrecognized output folder: {destination}")
                previous = handoff.parent / "previous" / (name + "-" + uuid4().hex[:8])
                previous.parent.mkdir(exist_ok=True)
                destination.rename(previous)
                report["previous_handoff"] = str(previous)
            if report["exported"]:
                staged.rename(destination)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
