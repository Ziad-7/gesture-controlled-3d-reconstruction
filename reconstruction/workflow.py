"""One local reconstruction job, suitable for calling from a UI worker."""

import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import yaml

from .r1.pipeline import run_pipeline
from .r2.run import run as reconstruct_points
from .surface import run_object


def reconstruct(name: str, *, output=Path("results/jobs"), on_stage=None, config=None):
    """Reconstruct a named dataset from the repository root. Return a JSON-ready summary."""
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("Expected one object name")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    job = Path(mkdtemp(prefix="job-", dir=output))
    result = dict(
        object=name, directory=str(job), status="failed", cloud=None, mesh=None
    )

    def stage(label):
        result["stage"] = label
        if on_stage is not None:
            on_stage(label)

    try:
        stage("matching")
        settings = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
        settings.update(config or {})
        dtu = Path("data/dtu") / name
        source = dtu if dtu.is_dir() else Path("data/objects") / name
        if not source.is_dir():
            raise FileNotFoundError(f"Missing photo folder: {source}")
        run_pipeline(
            str(source), str(job / "r1" / name), settings, is_dtu=source == dtu
        )

        stage("geometry")
        handoff = job / "objects"
        report = reconstruct_points(name, handoff=handoff, results=job)
        result["geometry"] = report
        if not report["exported"]:
            raise ValueError(
                "No usable object points. Check overlap, calibration and masks."
            )
        result["cloud"] = str(handoff / name / "point_cloud.npz")
        result["cameras"] = str(handoff / name / "cameras.json")

        stage("surface")
        folder = job / "surface"
        surface = run_object(handoff / name, folder)
        result["surface_report"] = str(folder / "result.json")
        if surface["status"] == "success":
            result.update(
                status="success",
                stage="done",
                mesh=str(folder / "mesh.glb"),
                grade=surface["grade"],
                warnings=surface["artifacts"],
            )
        else:
            result.update(
                stage=surface["stage"],
                error=surface["error"],
                explanation=surface["explanation"],
            )
    except (OSError, ValueError, KeyError, cv2.error, yaml.YAMLError) as exc:
        result["error"] = str(exc)
    (job / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result
