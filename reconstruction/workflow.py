"""One local reconstruction job, suitable for calling from a UI worker."""

import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import yaml

from .r1.pipeline import match_upload, run_pipeline
from .r2.dense import densify
from .r2.run import run as reconstruct_points
from .surface import Settings, run_object

# Fuse the stereo depth maps directly: sharper and closer to the DTU scans than
# Poisson on the merged cloud. When less than half of the object has a depth, Poisson
# is used instead because it spans the gaps (measurements in docs/r3-surface-reconstruction.md);
# the trim then removes the surface it invents on sides that no photo covers.
DENSE_SURFACE = dict(
    method="tsdf",
    min_depth_coverage=0.5,
    resolution=256,
    tsdf_gap=5,
    trim_factor=6.0,
    fragment_fraction=0.02,
    fill_holes=0.08,
    border_iterations=3,
    texture=True,
)


def reconstruct(name: str, *, output=Path("results/jobs"), on_stage=None, config=None, dense=True,
                on_progress=None, data_root=Path("data")):
    """Reconstruct a named dataset from the repository root. Return a JSON-ready summary.

    ``dense=False`` skips multi-view stereo and meshes the matched features only.
    """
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
        dtu = data_root / "dtu" / name
        source = dtu if dtu.is_dir() else data_root / "objects" / name
        if not source.is_dir():
            raise FileNotFoundError(f"Missing photo folder: {source}")
        upload = (source / "import.json").is_file()
        if upload:
            match_upload(source, job / "r1" / name, settings, on_progress)
        else:
            run_pipeline(
                str(source), str(job / "r1" / name), settings, is_dtu=source == dtu
            )

        stage("geometry")
        handoff = job / "objects"
        report = reconstruct_points(name, handoff=handoff, results=job, progress=on_progress, data_root=data_root)
        result["geometry"] = report
        if not report["exported"]:
            raise ValueError(
                "No usable object points. Check overlap, calibration and masks."
            )
        result["cloud"] = str(handoff / name / "point_cloud.npz")
        result["cameras"] = str(handoff / name / "cameras.json")

        surface_settings = Settings()
        if dense:
            stage("dense")
            result["dense"] = densify(handoff / name, progress=on_progress)
            if result["dense"]["used"]:
                surface_settings = Settings(**DENSE_SURFACE)

        stage("surface")
        folder = job / "surface"
        surface = run_object(handoff / name, folder, surface_settings)
        result["surface_report"] = str(folder / "result.json")
        if surface["status"] == "success":
            textured = folder / "mesh_textured.glb"
            result["textured_mesh"] = str(textured) if textured.exists() else None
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
