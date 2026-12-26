"""R3 pipeline: point cloud -> cleaned cloud -> mesh -> quality report.

Per object it writes::

    <out>/<object>/
        cleaned_point_cloud.ply   # with normals (+ colours if R2 gave them)
        mesh.ply / mesh.obj / mesh.glb
        side_by_side_<view>.png   # photo | mesh from same camera | overlay
        turntable.png
        quality.json  flags.json  result.json

and for the whole run ``summary.csv``, ``report.json``, ``report.md`` and
``settings.json`` in ``<out>``. Failures are recorded, never skipped.
"""

from __future__ import annotations

import csv
import json
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .cleaning import clean_point_cloud
from .flags import find_flags
from .fusion import depth_coverage
from .io import Camera, discover_objects, load_depth_maps, load_object, save_point_cloud
from .meshing import postprocess_mesh, reconstruct_surface
from .normals import estimate_normals_adaptive, orient_normals
from .quality import detect_artifacts, grade, mesh_quality
from .render import render_mesh, side_by_side, silhouette_iou, turntable
from .texture import save_textured, texture_mesh


class ReconstructionError(RuntimeError):
    """Expected failure with an explanation (too few points, empty surface...)."""


@dataclass
class Settings:
    # cleaning (distances are multiples of the median point spacing)
    sor_k: int = 20
    sor_std_ratio: float = 2.0
    cluster_radius_factor: float = 4.0
    min_cluster_fraction: float = 0.1
    voxel_factor: float = 0.0
    clump_ratio: float = 10.0  # merge clumps when p90/p10 of the point gaps exceeds this
    clump_merge_fraction: float = 0.01  # cell size as a fraction of the object size; 0 disables
    min_points: int = 500
    # normals
    normal_k: int = 16
    noisy_normal_k: int = 96
    noisy_ratio: float = 0.7
    orientation_k: int = 12
    # surface
    method: str = "poisson"
    resolution: int = 128
    poisson_smoothing: float = 1.5
    sdf_k: int = 8
    sdf_max_distance_factor: float = 3.0
    tsdf_truncation: float = 3.0  # voxels
    tsdf_smoothing: float = 0.7  # voxels
    min_depth_coverage: float = 0.0  # tsdf below this share of object pixels with depth becomes poisson
    tsdf_gap: int = 0  # bridge unmeasured gaps up to about twice this many voxels
    min_component_fraction: float = 0.05
    smoothing_iterations: int = 5
    trim_factor: float | None = None
    # cleanup after trimming, 0 = off
    fragment_fraction: float = 0.0  # drop pieces below this share of the largest one
    fill_holes: float = 0.0  # longest border to close, as a fraction of the object diagonal
    border_iterations: int = 0  # smoothing passes along open borders
    # photo texture (written as mesh_textured.glb next to the other meshes)
    texture: bool = False
    texture_size: int = 4096
    # quality / flags
    tau_factor: float = 2.0
    far_factor: float = 5.0
    min_views: int = 3
    # figures
    side_by_side_views: int = 4
    render_max_width: int = 800

    def to_dict(self) -> dict:
        return asdict(self)


def _json(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _pick_views(cameras: list[Camera], count: int) -> list[Camera]:
    usable = [c for c in cameras if c.registered and c.image_path is not None]
    if len(usable) <= count:
        return usable
    idx = np.linspace(0, len(usable) - 1, count).round().astype(int)
    return [usable[i] for i in idx]


def _render_comparisons(mesh, cameras, out_dir: Path, settings: Settings) -> tuple[list[str], float | None]:
    figures, ious = [], []
    for cam in _pick_views(cameras, settings.side_by_side_views):
        photo = cv2.imread(str(cam.image_path))
        if photo is None:
            continue
        if cam.dist is not None and np.any(cam.dist):
            photo = cv2.undistort(photo, cam.K, cam.dist)
        if photo.shape[1] != cam.width or photo.shape[0] != cam.height:
            photo = cv2.resize(photo, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        scale = min(1.0, settings.render_max_width / cam.width)
        small = cam.scaled(scale)
        photo = cv2.resize(photo, (small.width, small.height), interpolation=cv2.INTER_AREA)
        render, mask = render_mesh(mesh, small)
        if cam.mask_path is not None:
            obj_mask = cv2.imread(str(cam.mask_path), cv2.IMREAD_GRAYSCALE)
            if obj_mask is not None:
                obj_mask = cv2.resize(obj_mask, (small.width, small.height), interpolation=cv2.INTER_NEAREST) > 127
                ious.append(silhouette_iou(mask, obj_mask))
        name = f"side_by_side_{cam.name}.png"
        cv2.imwrite(str(out_dir / name), side_by_side(photo, render, mask, cam.name))
        figures.append(name)
    return figures, (float(np.mean(ious)) if ious else None)


def _outside_silhouettes(cameras: list[Camera], share: float = 0.25):
    """Test for points that lie outside the object mask of more than ``share`` of the photos."""
    masks = []
    for cam in cameras:
        mask = cv2.imread(str(cam.mask_path), cv2.IMREAD_GRAYSCALE) if cam.registered and cam.mask_path else None
        if mask is not None:
            masks.append((cam, cv2.resize(mask, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST) > 127))

    def outside(points: np.ndarray) -> np.ndarray:
        seen, missed = np.zeros(len(points)), np.zeros(len(points))
        for cam, mask in masks:
            uv, z = cam.project(points)
            x, y = np.rint(uv.clip(-1, 1e6)).astype(int).T
            visible = (z > 0) & (x >= 0) & (y >= 0) & (x < cam.width) & (y < cam.height)
            seen += visible
            missed[visible] += ~mask[y[visible], x[visible]]
        return missed > share * np.maximum(seen, 1)

    return outside


def explain_failure(stage: str, error: str) -> str:
    """One-line hint about why a reconstruction broke down."""
    lowered = error.lower()
    if "too few points" in lowered:
        return (
            "R2 delivered too few 3D points: usually too few matches (texture-less, "
            "reflective or blurred photos) or most views failed to register."
        )
    if "zero extent" in lowered or "empty surface" in lowered:
        return "Points are degenerate (all on a line/plane or a single spot); camera poses are likely wrong."
    if stage == "load":
        return "Input files missing or malformed; check the R1/R2 hand-off folder against the input contract."
    if stage == "normals":
        return "Normals could not be estimated; the cloud is too sparse after cleaning."
    return "Unexpected error; see the traceback in result.json."


def run_object(object_dir: Path, out_dir: Path, settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    object_dir, out_dir = Path(object_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result: dict = {"object": object_dir.name, "status": "failed", "stage": "load", "error": None}
    try:
        obj = load_object(object_dir)
        result["raw_points"] = len(obj.points)
        result["views_total"] = obj.views_total
        result["views_registered"] = sum(c.registered for c in obj.cameras)
        result["coordinate_system"] = obj.coordinate_system

        result["stage"] = "clean"
        if len(obj.points) < settings.min_points:
            raise ReconstructionError(f"too few points from R2: {len(obj.points)} < {settings.min_points}")
        cleaned = clean_point_cloud(
            obj.points,
            obj.colors,
            sor_k=settings.sor_k,
            sor_std_ratio=settings.sor_std_ratio,
            cluster_radius_factor=settings.cluster_radius_factor,
            min_cluster_fraction=settings.min_cluster_fraction,
            voxel_factor=settings.voxel_factor,
            clump_ratio=settings.clump_ratio,
            clump_merge_fraction=settings.clump_merge_fraction,
        )
        result["cleaning"] = cleaned.as_dict()
        result["clean_points"] = len(cleaned.points)
        if len(cleaned.points) < settings.min_points:
            raise ReconstructionError(f"too few points after cleaning: {len(cleaned.points)} < {settings.min_points}")

        result["stage"] = "normals"
        normals, roughness, normal_info = estimate_normals_adaptive(
            cleaned.points,
            cleaned.spacing,
            settings.normal_k,
            settings.noisy_normal_k,
            settings.noisy_ratio,
        )
        normals, orient_info = orient_normals(
            cleaned.points,
            normals,
            obj.cameras,
            cleaned.spacing,
            noise=float(np.median(roughness)),
            k=settings.orientation_k,
        )
        result["normals"] = {**normal_info, **orient_info}
        save_point_cloud(out_dir / "cleaned_point_cloud.ply", cleaned.points, cleaned.colors, normals)

        result["stage"] = "mesh"
        method, depth_maps = settings.method, None
        if method == "tsdf":
            depth_maps = load_depth_maps(object_dir, obj.cameras)
            coverage = depth_coverage(depth_maps)
            choice = {"requested": "tsdf", "depth_coverage": coverage}
            if not any(m.depth.any() for m in depth_maps):
                method, choice["reason"] = "poisson", f"no depth maps in {object_dir / 'depth'}"
            elif coverage is not None and coverage < settings.min_depth_coverage:
                method = "poisson"
                choice["reason"] = f"depth covers {coverage:.0%} of the object (< {settings.min_depth_coverage:.0%})"
            if method != "tsdf":
                depth_maps = None
            result["surface_choice"] = {**choice, "method": method}
        mesh, mesh_info = reconstruct_surface(
            cleaned.points,
            normals,
            cleaned.spacing,
            method=method,
            resolution=settings.resolution,
            smoothing=settings.poisson_smoothing,
            sdf_k=settings.sdf_k,
            sdf_max_distance_factor=settings.sdf_max_distance_factor,
            noise=float(np.median(roughness)),
            depth_maps=depth_maps,
            tsdf_truncation=settings.tsdf_truncation,
            tsdf_smoothing=settings.tsdf_smoothing,
            tsdf_gap=settings.tsdf_gap,
        )
        mesh, post_info = postprocess_mesh(
            mesh,
            cleaned.points,
            normals,
            cleaned.colors,
            cleaned.spacing,
            min_component_fraction=settings.min_component_fraction,
            smoothing_iterations=settings.smoothing_iterations,
            trim_factor=settings.trim_factor,
            fragment_fraction=settings.fragment_fraction,
            fill_holes=settings.fill_holes,
            border_iterations=settings.border_iterations,
            keep_open=_outside_silhouettes(obj.cameras) if settings.fill_holes > 0 else None,
        )
        if len(mesh.faces) == 0:
            raise ReconstructionError("empty surface after post-processing")
        result["meshing"] = {**mesh_info, **post_info}
        for ext in ("ply", "obj", "glb"):
            mesh.export(out_dir / f"mesh.{ext}")
        result["outputs"] = ["cleaned_point_cloud.ply", "mesh.ply", "mesh.obj", "mesh.glb"]

        if settings.texture:
            result["stage"] = "texture"
            try:
                textured, result["texture"] = texture_mesh(mesh, obj.cameras, atlas_size=settings.texture_size)
                save_textured(textured, out_dir / "mesh_textured.glb")
                result["outputs"].append("mesh_textured.glb")
            except (ValueError, OSError, cv2.error) as exc:  # the untextured mesh is still a valid result
                result["texture"] = {"error": f"{type(exc).__name__}: {exc}"}

        result["stage"] = "quality"
        quality = mesh_quality(
            mesh,
            cleaned.points,
            cleaned.spacing,
            tau_factor=settings.tau_factor,
            far_factor=settings.far_factor,
        )
        roughness_ratio = float(np.median(roughness) / cleaned.spacing) if cleaned.spacing > 0 else None
        quality["roughness_ratio"] = roughness_ratio

        result["stage"] = "flags"
        flags = find_flags(
            mesh,
            cleaned.points,
            normals,
            roughness,
            obj.cameras,
            cleaned.spacing,
            tau_factor=settings.tau_factor,
            far_factor=settings.far_factor,
            min_views=settings.min_views,
        )
        _json(out_dir / "flags.json", flags)

        result["stage"] = "render"
        figures, iou = _render_comparisons(mesh, obj.cameras, out_dir, settings)
        quality["silhouette_iou"] = iou
        cv2.imwrite(str(out_dir / "turntable.png"), turntable(mesh))
        figures.append("turntable.png")
        _json(out_dir / "quality.json", quality)

        result.update(
            status="success",
            stage="done",
            grade=grade(quality),
            quality=quality,
            artifacts=detect_artifacts(quality, roughness_ratio=roughness_ratio),
            flags=flags,
            figures=figures,
        )
    except Exception as exc:  # recorded in the report; a failed object must not stop the batch
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["explanation"] = explain_failure(result["stage"], str(exc))
        if not isinstance(exc, ReconstructionError):
            result["traceback"] = traceback.format_exc()
    result["seconds"] = round(time.perf_counter() - started, 2)
    _json(out_dir / "result.json", result)
    return result


SUMMARY_COLUMNS = [
    "object",
    "status",
    "grade",
    "failed_stage",
    "raw_points",
    "clean_points",
    "triangles",
    "vertices",
    "watertight",
    "holes",
    "components",
    "non_manifold_edges",
    "fscore",
    "precision",
    "recall",
    "unsupported_area_pct",
    "silhouette_iou",
    "artifacts",
    "flags_R1",
    "flags_R2",
    "views_registered",
    "views_total",
    "seconds",
    "error",
]


def _round(value, digits: int = 3):
    return None if value is None else round(value, digits)


def summary_row(r: dict) -> dict:
    q = r.get("quality") or {}
    flags = r.get("flags") or []
    return {
        "object": r["object"],
        "status": r["status"],
        "grade": r.get("grade"),
        "failed_stage": r["stage"] if r["status"] == "failed" else None,
        "raw_points": r.get("raw_points"),
        "clean_points": r.get("clean_points"),
        "triangles": q.get("triangles"),
        "vertices": q.get("vertices"),
        "watertight": q.get("watertight"),
        "holes": q.get("holes"),
        "components": q.get("components"),
        "non_manifold_edges": q.get("non_manifold_edges"),
        "fscore": _round(q.get("fscore")),
        "precision": _round(q.get("precision")),
        "recall": _round(q.get("recall")),
        "unsupported_area_pct": _round(100 * q["unsupported_area_fraction"], 1) if q else None,
        "silhouette_iou": _round(q.get("silhouette_iou")),
        "artifacts": len(r.get("artifacts") or []),
        "flags_R1": sum(f["target"] == "R1" for f in flags),
        "flags_R2": sum(f["target"] == "R2" for f in flags),
        "views_registered": r.get("views_registered"),
        "views_total": r.get("views_total"),
        "seconds": r.get("seconds"),
        "error": r.get("error"),
    }


def _md_cell(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value).replace("|", "\\|")


def write_report(results: list[dict], out_root: Path, settings: Settings) -> None:
    out_root = Path(out_root)
    rows = [summary_row(r) for r in results]
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    _json(out_root / "report.json", {"settings": settings.to_dict(), "results": results})

    ok = [r for r in results if r["status"] == "success"]
    lines = [
        "# R3 surface reconstruction report",
        "",
        (
            f"Objects attempted: **{len(results)}**, meshed: **{len(ok)}**, "
            f"failed: **{len(results) - len(ok)}**. "
            f"Method: `{settings.method}`, grid resolution {settings.resolution}. "
            "Distances are in multiples of the median point spacing; "
            f"tau = {settings.tau_factor} x spacing."
        ),
        "",
        (
            "| Object | Status | Grade | Points (raw → clean) | Triangles | Watertight | Holes | Pieces "
            "| F-score | Unsupported area | Silhouette IoU | Flags R1 / R2 |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        unsupported = f"{row['unsupported_area_pct']}%" if row["unsupported_area_pct"] is not None else None
        cells = [
            row["object"],
            row["status"],
            row["grade"],
            f"{row['raw_points'] or 0} → {row['clean_points'] or 0}",
            row["triangles"],
            row["watertight"],
            row["holes"],
            row["components"],
            row["fscore"],
            unsupported,
            row["silhouette_iou"],
            f"{row['flags_R1']} / {row['flags_R2']}",
        ]
        lines.append("| " + " | ".join(_md_cell(v) for v in cells) + " |")
    for r in results:
        lines += ["", f"## {r['object']}", ""]
        if r["status"] != "success":
            lines += [
                f"**Failed** at stage `{r['stage']}`: `{r.get('error')}`",
                "",
                f"Why: {r.get('explanation')}",
            ]
            continue
        q = r["quality"]
        lines += [
            (
                f"Grade **{r['grade']}**: {q['triangles']} triangles, {q['vertices']} vertices, "
                f"watertight: {'yes' if q['watertight'] else 'no'}, F-score {q['fscore']:.3f} "
                f"(precision {q['precision']:.3f}, recall {q['recall']:.3f}), "
                f"accuracy median {q['accuracy']['median']:.2f} / completeness median "
                f"{q['completeness']['median']:.2f} spacings. Took {r['seconds']} s."
            ),
            "",
            "Visible artifacts:" if r["artifacts"] else "Visible artifacts: none detected.",
        ]
        lines += [f"- {a}" for a in r["artifacts"]]
        if r["flags"]:
            lines += ["", "| For | Type | Size | Views seeing it | Action |", "| --- | --- | --- | --- | --- |"]
            for f in r["flags"]:
                views = ", ".join(f["views_seeing"][:6]) + (" …" if len(f["views_seeing"]) > 6 else "")
                lines.append(
                    f"| {f['target']} | {f['type']} | {f['size']:.3g} {f['size_unit']} | "
                    f"{_md_cell(views or None)} | {_md_cell(f['message'])} |"
                )
        lines.append("")
        lines += [f"![{fig}]({r['object']}/{fig})" for fig in r["figures"]]
    (out_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dataset(
    data_root: Path,
    out_root: Path,
    settings: Settings | None = None,
    objects: list[str] | None = None,
    log=print,
) -> list[dict]:
    settings = settings or Settings()
    data_root, out_root = Path(data_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    _json(out_root / "settings.json", settings.to_dict())
    dirs = [data_root / name for name in objects] if objects else discover_objects(data_root)
    if not dirs:
        raise FileNotFoundError(f"No object folders with a point cloud under {data_root}")
    results = []
    for object_dir in dirs:
        log(f"[R3] {object_dir.name} ...")
        result = run_object(object_dir, out_root / object_dir.name, settings)
        if result["status"] == "success":
            q = result["quality"]
            log(
                f"      ok   grade={result['grade']} triangles={q['triangles']} "
                f"watertight={q['watertight']} F={q['fscore']:.3f} ({result['seconds']} s)"
            )
        else:
            log(f"      FAIL at {result['stage']}: {result['error']}")
        results.append(result)
    write_report(results, out_root, settings)
    log(f"[R3] report: {out_root / 'report.md'}")
    return results
