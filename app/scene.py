"""Load R3 result folders into GUI-independent data.

Nothing here imports a GUI toolkit, so another front end (web, Qt, ...) can
reuse it unchanged. One object folder is what ``python -m reconstruction.surface
run`` writes: ``result.json``, ``quality.json``, ``flags.json``,
``cleaned_point_cloud.ply`` and ``mesh.{ply,glb,obj}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "<i2", "ushort": "<u2", "int16": "<i2", "uint16": "<u2",
    "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}  # fmt: skip


@dataclass
class Cloud:
    points: np.ndarray
    colors: np.ndarray | None = None  # (N, 3) in [0, 1]
    normals: np.ndarray | None = None


@dataclass
class MeshData:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray | None = None  # per-vertex (V, 3) in [0, 1]
    corner_uv: np.ndarray | None = None  # (F, 3, 2) texture coordinates, origin at the lower left
    texture: np.ndarray | None = None  # (H, W, 3) uint8 photo atlas
    support: np.ndarray | None = None  # per-vertex distance to nearest cleaned point, in point spacings


@dataclass
class ObjectView:
    name: str
    folder: Path
    status: str = "unknown"
    grade: str | None = None
    stage: str | None = None
    error: str | None = None
    explanation: str | None = None
    result: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    flags: list[dict] = field(default_factory=list)
    raw: Cloud | None = None
    cleaned: Cloud | None = None
    mesh: MeshData | None = None

    @property
    def ok(self) -> bool:
        return self.status == "success"

    @property
    def spacing(self) -> float | None:
        s = self.quality.get("spacing") or self.result.get("cleaning", {}).get("spacing")
        return float(s) if s else None

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        for geom in (
            self.mesh.vertices if self.mesh else None,
            self.cleaned.points if self.cleaned else None,
            self.raw.points if self.raw else None,
        ):
            if geom is not None and len(geom):
                return geom.min(axis=0), geom.max(axis=0)
        return None


def group_flags(flags: list[dict]) -> list[list[int]]:
    """Indices of the flags with the same type and target, in the order they first appear."""
    groups: dict[tuple, list[int]] = {}
    for i, flag in enumerate(flags):
        groups.setdefault((flag.get("type"), flag.get("target")), []).append(i)
    return list(groups.values())


def read_studio_mesh(path: Path) -> MeshData:
    """Fast path for the bundled XYZ + RGBA triangle meshes, independent of trimesh startup."""
    with path.open("rb") as stream:
        header = []
        for line in stream:
            if line.strip() == b"end_header":
                break
            header.append(line.decode("ascii").strip())
        counts = {s.split()[1]: int(s.split()[2]) for s in header if s.startswith("element ")}
        if header[1] != "format binary_little_endian 1.0" or not header[-1].endswith("int vertex_indices"):
            raise ValueError("Unexpected sample mesh")
        vertices = np.fromfile(stream, dtype=[("xyz", "<3f4"), ("rgba", "4u1")], count=counts["vertex"])
        raw = np.fromfile(stream, dtype=[("size", "u1"), ("idx", "<3i4")], count=counts["face"])
    if len(vertices) != counts["vertex"] or len(raw) != counts["face"] or np.any(raw["size"] != 3):
        raise ValueError(f"Invalid triangle mesh in {path}")
    return MeshData(vertices["xyz"].astype(float), raw["idx"].copy(), vertices["rgba"][:, :3] / 255.0)


def read_ply_vertices(path: Path) -> Cloud:
    """Read a vertex-only PLY with optional normals and colours.

    Handles the binary files R3 writes (which carry ``nx ny nz``); anything
    else falls back to trimesh without normals.
    """
    path = Path(path)
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: truncated PLY header")
            text = line.decode("ascii", "replace").strip()
            header.append(text)
            if text == "end_header":
                break
        fmt = next((h.split()[1] for h in header if h.startswith("format")), "")
        n, props, in_vertex, simple = 0, [], False, True
        for h in header:
            parts = h.split()
            if parts[:1] == ["element"]:
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n = int(parts[2])
                else:
                    simple = False
            elif parts[:1] == ["property"] and in_vertex:
                if parts[1] == "list" or parts[1] not in _PLY_TYPES:
                    simple = False
                else:
                    props.append((parts[2], _PLY_TYPES[parts[1]]))
        if fmt == "binary_little_endian" and props and simple:
            data = np.frombuffer(fh.read(), dtype=props, count=n)
            names = set(data.dtype.names)
            pts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
            normals = colors = None
            if {"nx", "ny", "nz"} <= names:
                normals = np.stack([data["nx"], data["ny"], data["nz"]], axis=1).astype(np.float64)
            if {"red", "green", "blue"} <= names:
                colors = np.stack([data["red"], data["green"], data["blue"]], axis=1) / 255.0
            return Cloud(pts, colors, normals)

    import trimesh

    geom = trimesh.load(path, process=False)
    pts = np.asarray(geom.vertices, dtype=np.float64)
    vc = getattr(geom, "colors", None)
    colors = np.asarray(vc)[:, :3] / 255.0 if vc is not None and len(vc) == len(pts) else None
    return Cloud(pts, colors)


def load_mesh(folder: Path) -> MeshData | None:
    for name in ("mesh.ply", "mesh.glb", "mesh.obj"):
        path = folder / name
        if path.exists():
            import trimesh

            mesh = trimesh.load(path, force="mesh", process=False)
            if len(mesh.faces) == 0:
                return None
            colors = None
            vc = getattr(mesh.visual, "vertex_colors", None)
            if getattr(mesh.visual, "kind", None) == "vertex" and vc is not None and len(vc) == len(mesh.vertices):
                colors = np.asarray(vc)[:, :3] / 255.0
            return MeshData(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64), colors)
    return None


def load_texture(folder: Path, mesh: MeshData) -> None:
    """Attach ``mesh_textured.glb`` to the plain mesh it was made from.

    The textured file repeats vertices along seams. Keeping the original
    vertices with per-corner coordinates avoids shading breaks there.
    """
    path = folder / "mesh_textured.glb"
    if not path.exists():
        return
    import trimesh

    textured = trimesh.load(path, force="mesh", process=False)
    uv = getattr(textured.visual, "uv", None)
    image = getattr(getattr(textured.visual, "material", None), "baseColorTexture", None)
    if uv is None or image is None or len(textured.faces) != len(mesh.faces):
        return
    size = np.ptp(mesh.vertices, axis=0).max()
    if not np.allclose(textured.vertices[textured.faces], mesh.vertices[mesh.faces], atol=1e-4 * size):
        return  # left over from an earlier mesh
    mesh.corner_uv = np.asarray(uv, np.float32)[textured.faces]
    mesh.texture = np.asarray(image.convert("RGB"))


def _json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_raw(object_dir: Path) -> Cloud | None:
    """R2's cloud in any format R3 accepts (R2 itself exports ``point_cloud.npz``)."""
    from reconstruction.surface.io import find_point_cloud, load_point_cloud

    try:
        path = find_point_cloud(object_dir)
    except FileNotFoundError:
        return None
    return read_ply_vertices(path) if path.suffix.lower() == ".ply" else Cloud(*load_point_cloud(path))


def load_info(folder: Path) -> ObjectView:
    """Name, grade, metrics and flags only. Cheap enough for a list of every object."""
    folder = Path(folder)
    result = _json(folder / "result.json", {})
    label = folder.parent / "label.txt"
    return ObjectView(
        name=label.read_text(encoding="utf-8") if folder.name == "surface" and label.is_file()
        else result.get("object", folder.name),
        folder=folder,
        status=result.get("status", "unknown"),
        grade=result.get("grade"),
        stage=result.get("stage"),
        error=result.get("error"),
        explanation=result.get("explanation"),
        result=result,
        quality=result.get("quality") or _json(folder / "quality.json", {}),
        flags=result.get("flags") or _json(folder / "flags.json", []),
    )


def find_object(infos: list[ObjectView], name: str) -> int:
    """Index of the object called ``name``, ignoring case; the first match wins.

    Display names come first, then folder names, then workflow job folders
    (``job-xxxx/surface``). An unknown name raises ``ValueError`` listing the choices.
    """
    wanted = name.strip().casefold()
    for names in (
        [o.name for o in infos],
        [o.folder.name for o in infos],
        [o.folder.parent.name if o.folder.name == "surface" else "" for o in infos],
    ):
        for i, candidate in enumerate(names):
            if candidate and candidate.casefold() == wanted:
                return i
    raise ValueError(f"unknown object '{name}'. Available: {', '.join(dict.fromkeys(o.name for o in infos))}")


def load_object(folder: Path, data_root: Path | None = None) -> ObjectView:
    """Load one result folder. Missing files are tolerated (failed objects have few)."""
    folder = Path(folder)
    obj = load_info(folder)
    cleaned = folder / "cleaned_point_cloud.ply"
    if cleaned.exists():
        obj.cleaned = read_ply_vertices(cleaned)
    obj.mesh = load_mesh(folder)
    if obj.mesh is not None:
        load_texture(folder, obj.mesh)
    # A workflow job keeps its own R2 hand-off beside ``surface/``; prefer it over data_root.
    if folder.name == "surface":
        obj.raw = load_raw(folder.parent / "objects" / obj.result.get("object", obj.name))
    if obj.raw is None and data_root is not None:
        obj.raw = load_raw(Path(data_root) / obj.name)
    if obj.mesh is not None and obj.cleaned is not None and obj.spacing:
        from scipy.spatial import cKDTree

        dist, _ = cKDTree(obj.cleaned.points).query(obj.mesh.vertices)
        obj.mesh.support = dist / obj.spacing
    return obj


def heat_colors(values: np.ndarray, limit: float, stops) -> np.ndarray:
    """Colour each value in 0..limit along evenly spaced RGB stops, the way the legend blends them."""
    stops = np.asarray(stops, dtype=float)
    t = np.clip(np.asarray(values, dtype=float) / limit, 0.0, 1.0)
    at = np.linspace(0.0, 1.0, len(stops))
    return np.stack([np.interp(t, at, stops[:, c]) for c in range(3)], axis=1)


def relief(mesh: MeshData, depth: float = 0.2) -> np.ndarray:
    """Per-vertex brightness in 1-depth..1 from a soft light above, so an unlit mesh still shows its shape."""
    import trimesh

    normals = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).vertex_normals
    light = np.array([0.35, -0.6, 0.72])
    return 1.0 - depth * (0.5 - 0.5 * normals @ (light / np.linalg.norm(light)))


def no_model_message(obj: ObjectView) -> tuple[str, str, str]:
    """Title, plain reason and next step for an object without a mesh."""
    photos = "Take more overlapping photos, then rebuild."
    error = (obj.error or "").lower()
    if obj.ok:
        reason, step = "The model file is missing from the results.", "Rebuild this object."
    elif "too few points" in error or obj.stage == "normals":
        reason, step = "Too few 3D points were found in the photos.", photos
    elif "zero extent" in error or "empty surface" in error:
        reason, step = "The points found do not form a solid shape.", photos
    elif obj.stage == "load":
        reason, step = "Some input files are missing or damaged.", "Check the photos, then rebuild."
    else:
        reason = f"The build stopped at the {obj.stage} stage." if obj.stage else "The build did not finish."
        step = "Try to rebuild this object."
    return "No 3D model", reason, step


def discover(results_root: Path) -> list[Path]:
    """Object folders under ``results_root`` (anything holding a result.json).

    Also accepts one ``reconstruction.workflow`` job folder, or the ``results/jobs``
    folder holding many of them (newest first).
    """
    root = Path(results_root)
    if (root / "result.json").exists():
        return [root]
    found = sorted(p.parent for p in root.glob("*/result.json"))
    jobs = sorted(root.glob("*/surface/result.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return found + [p.parent for p in jobs]
