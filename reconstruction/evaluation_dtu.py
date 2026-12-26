"""True accuracy in millimetres against the DTU structured-light reference scans.

    python -m reconstruction.evaluation_dtu --download 24 37 40 55
    python -m reconstruction.evaluation_dtu results/jobs/dense/job-* --save

Our frame is arbitrary, so one similarity (scale, rotation, shift) is fitted from
our camera centres to the DTU camera centres. The reference surface never takes
part in that fit: pose error therefore stays in the reported numbers. See
docs/accuracy.md for the protocol and its limits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from .r2.evaluation import stats
from .surface.io import load_cameras, load_point_cloud

DATA = Path("data/dtu")
SPACING = 0.2  # mm between evaluated points, as in the DTU protocol
OUTLIER = 20.0  # mm; larger distances leave the means but still fail precision and recall
FAR = 60.0  # mm; the DTU code does not search further than this
THRESHOLDS = (1, 2)
MAX_SAMPLES = 4_000_000
SERVER = "https://roboimagedata2.compute.dtu.dk/data/MVS/"


@dataclass
class Region:
    """Space the scanner observed (ObsMask) and the plane that separates the table."""

    mask: np.ndarray
    box: np.ndarray
    resolution: float
    plane: np.ndarray

    def observed(self, points: np.ndarray) -> np.ndarray:
        index = np.rint((points - self.box[0]) / self.resolution)
        inside = ((index >= 0) & (index < self.mask.shape)).all(axis=1)
        inside[inside] = self.mask[tuple(index[inside].astype(np.int32).T)]
        return inside

    def required(self, points: np.ndarray) -> np.ndarray:
        """Reference points a complete result must cover: above the table, in the box."""
        high = self.box[0] + (np.floor((self.box[1] - self.box[0]) / FAR) + 1) * FAR
        above = points @ self.plane[:3] + self.plane[3] > 0
        return above & (points >= self.box[0]).all(axis=1) & (points < high).all(axis=1)


@dataclass
class Reference:
    points: np.ndarray
    normals: np.ndarray | None
    region: Region

    @cached_property
    def tree(self) -> cKDTree:
        return cKDTree(self.points, balanced_tree=False, compact_nodes=False)

    @cached_property
    def required(self) -> np.ndarray:
        return self.points[self.region.required(self.points)]


def reference_files(data: Path, scan: int) -> tuple[Path, Path, Path]:
    folder = Path(data) / "reference"
    return (
        folder / f"stl{scan:03d}_total.ply",
        folder / f"ObsMask{scan}_10.mat",
        folder / f"Plane{scan}.mat",
    )


def load_reference(data: Path, scan: int) -> Reference:
    files = reference_files(data, scan)
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {files[0].parent}. "
            f"Run: python -m reconstruction.evaluation_dtu --download {scan}"
        )
    points, normals = _read_scan(files[0])
    grid = loadmat(files[1])
    region = Region(
        grid["ObsMask"].astype(bool),
        grid["BB"].astype(float),
        float(grid["Res"].squeeze()),
        loadmat(files[2])["P"].astype(float).ravel(),
    )
    return Reference(points, normals, region)


def _read_scan(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read positions and normals of a binary PLY without the cost of a general loader."""
    kinds = dict(float="<f4", float32="<f4", double="<f8", uchar="u1", uint8="u1", int="<i4")
    count, fields = 0, []
    with path.open("rb") as file:
        if file.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        while (line := file.readline().decode("ascii").split()) != ["end_header"]:
            if not line:
                raise ValueError(f"{path} has a damaged header")
            if line[0] == "format" and line[1] != "binary_little_endian":
                raise ValueError(f"{path}: expected binary little-endian PLY, got {line[1]}")
            if line[0] == "element":
                if line[1] != "vertex":
                    break
                count = int(line[2])
            elif line[0] == "property":
                fields.append((line[2], kinds[line[1]]))
        else:
            data = np.fromfile(file, np.dtype(fields), count)
            if len(data) != count:
                raise ValueError(f"{path} is truncated: {len(data)} of {count} points")
            points = np.stack([data[k] for k in ("x", "y", "z")], axis=1)
            has_normals = {"nx", "ny", "nz"} <= set(data.dtype.names)
            return points, np.stack([data[k] for k in ("nx", "ny", "nz")], axis=1) if has_normals else None
    raise ValueError(f"{path}: expected a point cloud with vertices only")


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares ``target = scale * R @ source + shift`` (Umeyama)."""
    if len(source) < 3:
        raise ValueError("Alignment needs at least three registered cameras")
    a, b = source - source.mean(0), target - target.mean(0)
    spread = np.linalg.svd(a, compute_uv=False)
    if spread[1] < 1e-6 * max(spread[0], 1e-12):
        raise ValueError("Alignment is undefined: the cameras lie on one line")
    u, s, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = (u * sign) @ vt
    scale = float((s @ sign) / (a * a).sum())
    return scale, turn, target.mean(0) - scale * turn @ source.mean(0)


def apply_similarity(transform: tuple[float, np.ndarray, np.ndarray], points: np.ndarray) -> np.ndarray:
    scale, turn, shift = transform
    return scale * points @ turn.T + shift


def align_cameras(cameras_json: Path, reference_npz: Path) -> tuple[tuple, dict]:
    """Similarity from our frame to DTU millimetres, using cameras only."""
    cameras = [c for c in load_cameras(cameras_json)[0] if c.registered]
    turns, centers = [], []
    with np.load(reference_npz) as archive:
        for camera in cameras:
            key = f"world_mat_{int(camera.name)}"  # photo names are DTU camera numbers
            _, R, C, *_ = cv2.decomposeProjectionMatrix(archive[key][:3].astype(float))
            turns.append(R)
            centers.append((C[:3] / C[3]).ravel())
    centers = np.array(centers).reshape(-1, 3)
    ours = np.array([c.center for c in cameras]).reshape(-1, 3)
    transform = fit_similarity(ours, centers)
    errors = np.linalg.norm(apply_similarity(transform, ours) - centers, axis=1)
    angles = [np.degrees(np.linalg.norm(cv2.Rodrigues(c.R @ transform[1].T @ R.T)[0])) for c, R in zip(cameras, turns)]
    report = dict(
        cameras=len(cameras), mm_per_unit=transform[0], center_error_mm=stats(errors), rotation_error_deg=stats(angles)
    )
    return transform, report


def refine_with_scan(points: np.ndarray, reference: Reference, rounds: int = 60, count: int = 40_000) -> tuple:
    """Rigid move that best fits the scan itself. This hides pose error; diagnosis only.

    Matches run both ways: matching only ours to the scan lets the shape slide toward
    wherever its nearest points are. Scale stays fixed because partial shapes shrink.
    """
    if reference.normals is None:
        raise ValueError("ICP needs reference normals")
    rng = np.random.default_rng(0)
    ours = points[reference.region.observed(points)]
    required = np.flatnonzero(reference.region.required(reference.points))
    if len(ours) < 100 or len(required) < 100:
        raise ValueError("ICP needs at least 100 observed points")
    ours = ours[rng.permutation(len(ours))[:count]]
    required = required[rng.permutation(len(required))[:count]]
    goal, tree = reference.points[required], cKDTree(points)
    middle, size = ours.mean(0), ours.std()
    turn, shift = np.eye(3), np.zeros(3)

    def near(distance):
        return distance <= max(2 * np.median(distance), 0.5)

    for _ in range(rounds):
        moved = ours @ turn.T + shift
        distance, index = reference.tree.query(moved, workers=-1)
        forward = near(distance)
        back_distance, back = tree.query((goal - shift) @ turn, workers=-1)
        backward = near(back_distance)
        p = np.r_[moved[forward], points[back[backward]] @ turn.T + shift]
        q = np.r_[reference.points[index[forward]], goal[backward]]
        n = np.r_[reference.normals[index[forward]], reference.normals[required[backward]]]
        rows = np.c_[np.cross((p - middle) / size, n), n]
        step = np.linalg.lstsq(rows, ((q - p) * n).sum(1), rcond=None)[0]
        delta = cv2.Rodrigues(step[:3] / size)[0]
        turn, shift = delta @ turn, delta @ (shift - middle) + middle + step[3:]
        if np.abs(step).max() < 1e-3:
            break
    return 1.0, turn, shift


def sample_surface(vertices: np.ndarray, faces: np.ndarray, spacing: float = SPACING, seed: int = 0) -> np.ndarray:
    """Uniform random points, one per ``spacing``² of area, whatever the triangle sizes."""
    corners = vertices[faces]
    a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    total = np.cumsum(np.linalg.norm(np.cross(ab, ac), axis=1) / 2)
    if not len(total) or total[-1] <= 0:
        return np.empty((0, 3))
    count = min(int(np.ceil(total[-1] / spacing**2)), MAX_SAMPLES)
    rng = np.random.default_rng(seed)
    # One draw inside each equal slice of area: more even than independent draws.
    pick = np.searchsorted(total, (np.arange(count) + rng.random(count)) / count * total[-1])
    pick = np.minimum(pick, len(total) - 1)
    u, v = rng.random((2, count, 1))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    return a[pick] + u * ab[pick] + v * ac[pick]


def thin(points: np.ndarray, spacing: float = SPACING) -> np.ndarray:
    """Keep one point per ``spacing`` voxel, so dense patches do not dominate the mean."""
    _, keep = np.unique(np.floor(points / spacing).astype(np.int32), axis=0, return_index=True)
    return points[np.sort(keep)]


def _distances(tree: cKDTree | None, points: np.ndarray) -> np.ndarray:
    if tree is None or not len(points):
        return np.full(len(points), FAR)
    return np.minimum(tree.query(points, distance_upper_bound=FAR, workers=-1)[0], FAR)


def score(points: np.ndarray, reference: Reference) -> dict:
    """Accuracy, completeness and F for points already in DTU millimetres."""
    judged = points[reference.region.observed(points)]
    ours = _distances(reference.tree, judged)
    tree = cKDTree(points, balanced_tree=False, compact_nodes=False) if len(points) else None
    theirs = _distances(tree, reference.required)

    def mean(distance):
        kept = distance[distance < OUTLIER]
        return float(kept.mean()) if len(kept) else None

    def share(condition):
        return float(condition.mean()) if len(condition) else 0.0

    accuracy, completeness = mean(ours), mean(theirs)
    row = dict(
        accuracy_mm=accuracy,
        completeness_mm=completeness,
        chamfer_mm=None if None in (accuracy, completeness) else (accuracy + completeness) / 2,
        accuracy_outliers=share(ours >= OUTLIER),
        completeness_outliers=share(theirs >= OUTLIER),
        judged_fraction=len(judged) / max(len(points), 1),
        points=len(points),
    )
    for limit in THRESHOLDS:
        p, r = share(ours < limit), share(theirs < limit)
        row[f"at_{limit}mm"] = dict(precision=p, recall=r, f=2 * p * r / (p + r) if p + r else 0.0)
    return row


def find_scan(name: str) -> int | None:
    found = re.fullmatch(r"scan(\d+)", name)
    return int(found[1]) if found else None


def locate(job: Path, cloud: Path | None = None, mesh: Path | None = None) -> tuple[Path, Path, Path | None]:
    """Object folder, cloud and mesh of a job folder or of one bare object folder."""
    folders = [job] if (job / "cameras.json").exists() else sorted(p.parent for p in job.glob("objects/*/cameras.json"))
    if len(folders) != 1:
        raise FileNotFoundError(f"Expected one object with cameras.json in {job}, found {len(folders)}")
    mesh = mesh or next((p for p in (job / "surface" / "mesh.ply", job / "mesh.ply") if p.exists()), None)
    return folders[0], cloud or folders[0] / "point_cloud.npz", mesh


def evaluate(
    job: Path,
    *,
    scan: int | None = None,
    data: Path = DATA,
    cloud: Path | None = None,
    mesh: Path | None = None,
    icp: bool = False,
) -> dict:
    """Measure the cloud and the mesh of one finished job. Return a JSON-ready report."""
    folder, cloud, mesh = locate(Path(job), cloud, mesh)
    scan = scan or find_scan(folder.name)
    if scan is None:
        raise ValueError(f"{folder.name} is not a DTU scan name; pass --scan")
    transform, alignment = align_cameras(folder / "cameras.json", Path(data) / f"scan{scan}" / "cameras.npz")
    reference = load_reference(data, scan)
    report = dict(job=str(job), scan=scan, alignment=alignment)
    shapes = {}
    if cloud.exists():
        shapes["cloud"] = thin(apply_similarity(transform, load_point_cloud(cloud)[0]))
    if mesh:
        import trimesh

        surface = trimesh.load(mesh, process=False, force="mesh")
        shapes["mesh"] = sample_surface(apply_similarity(transform, np.asarray(surface.vertices)), surface.faces)
    if not shapes:
        raise FileNotFoundError(f"No point cloud or mesh in {job}")
    for kind, points in shapes.items():
        report[kind] = score(points, reference)
    if icp:
        # One move for both shapes, from the cloud when there is one: it has no invented surface.
        source = next(iter(shapes.values()))
        refined = refine_with_scan(source, reference)
        middle = source.mean(0)
        report["icp_moved_object_mm"] = float(np.linalg.norm(apply_similarity(refined, middle[None])[0] - middle))
        for kind, points in shapes.items():
            report[kind + "_icp"] = score(apply_similarity(refined, points), reference)
    return report


HEADER = (
    f"{'scan':<8}{'shape':<10}{'acc':>7}{'comp':>7}{'chamfer':>9}"
    f"{'P@1':>7}{'R@1':>6}{'F@1':>6}{'P@2':>7}{'R@2':>6}{'F@2':>6}{'>20 acc':>9}{'>20 comp':>10}{'judged':>8}{'cam mm':>8}"
)


def table_rows(report: dict) -> list[str]:
    def number(value):
        return "-" if value is None else f"{value:.3f}"

    lines = []
    for kind in ("cloud", "mesh", "cloud_icp", "mesh_icp"):
        if row := report.get(kind):
            at = "".join(
                f"{row[f'at_{t}mm'][k]:>{w}.3f}"
                for t in THRESHOLDS
                for k, w in (("precision", 7), ("recall", 6), ("f", 6))
            )
            lines.append(
                f"{'scan' + str(report['scan']):<8}{kind:<10}{number(row['accuracy_mm']):>7}"
                f"{number(row['completeness_mm']):>7}{number(row['chamfer_mm']):>9}{at}"
                f"{row['accuracy_outliers']:>9.1%}{row['completeness_outliers']:>10.1%}{row['judged_fraction']:>8.0%}"
                f"{report['alignment']['center_error_mm']['mean']:>8.2f}"
            )
    return lines


class _RemoteFile:
    """Seekable view of a file on a web server, so zipfile can read single members."""

    def __init__(self, url: str, block: int = 4 << 20):
        from urllib.request import Request, urlopen

        with urlopen(Request(url, method="HEAD"), timeout=60) as reply:
            self.size, self.url = int(reply.headers["Content-Length"]), reply.geturl()
        self.block, self.position, self.start, self.buffer = block, 0, 0, b""

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, count: int = -1) -> bytes:
        from urllib.request import Request, urlopen

        left = self.size - self.position if count < 0 else min(count, self.size - self.position)
        parts = []
        while left > 0:
            offset = self.position - self.start
            if not 0 <= offset < len(self.buffer):
                last = min(self.size, self.position + max(left, self.block)) - 1
                request = Request(self.url, headers={"Range": f"bytes={self.position}-{last}"})
                with urlopen(request, timeout=60) as reply:
                    if reply.status != 206:
                        raise OSError("The server ignored the range request; refusing the full 7 GB download")
                    self.buffer, self.start, offset = reply.read(), self.position, 0
                if not self.buffer:
                    raise OSError("The server closed the connection")
            part = self.buffer[offset : offset + left]
            parts.append(part)
            self.position += len(part)
            left -= len(part)
        return b"".join(parts)


def download(scans: list[int], data: Path = DATA) -> None:
    """Fetch only the needed members (about 70 MB per scan) of the official DTU archives."""
    import shutil
    from zipfile import ZipFile

    for archive, chosen in (("Points.zip", slice(0, 1)), ("SampleSet.zip", slice(1, 3))):
        wanted = [f for scan in scans for f in reference_files(data, scan)[chosen] if not f.exists()]
        if not wanted:
            continue
        with ZipFile(_RemoteFile(SERVER + archive)) as source:
            members = {Path(name).name: name for name in source.namelist()}
            for target in wanted:
                if target.name not in members:
                    raise ValueError(f"DTU has no {target.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(".part")
                with source.open(members[target.name]) as reader, partial.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, 4 << 20)
                partial.replace(target)
                print("saved", target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m reconstruction.evaluation_dtu", description="Accuracy in mm against the DTU reference scans."
    )
    parser.add_argument("jobs", nargs="*", type=Path, help="job folders, or object folders holding cameras.json")
    parser.add_argument("--scan", type=int, help="DTU scan number when the object folder is not named scanN")
    parser.add_argument("--cloud", type=Path, help="measure this cloud instead (one job only)")
    parser.add_argument("--mesh", type=Path, help="measure this mesh instead (one job only)")
    parser.add_argument("--icp", action="store_true", help="also report numbers after fitting the scan (diagnosis)")
    parser.add_argument("--save", action="store_true", help="write <job>_dtu_accuracy.json beside each job folder")
    parser.add_argument("--data", type=Path, default=DATA, help="DTU folder (default: data/dtu)")
    parser.add_argument("--download", type=int, nargs="+", metavar="SCAN", help="fetch reference scans first")
    args = parser.parse_args(argv)
    if not args.jobs and not args.download:
        parser.error("give a job folder or --download")
    if len(args.jobs) > 1 and (args.cloud or args.mesh or args.scan):
        parser.error("--cloud, --mesh and --scan need exactly one job")
    failed = False
    try:
        if args.download:
            download(args.download, args.data)
    except (OSError, ValueError) as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    if args.jobs:
        print(HEADER)
    for job in args.jobs:
        try:
            report = evaluate(job, scan=args.scan, data=args.data, cloud=args.cloud, mesh=args.mesh, icp=args.icp)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{job}: {exc}", file=sys.stderr)
            failed = True
            continue
        print("\n".join(table_rows(report)), flush=True)
        if args.save:
            target = job.resolve().with_name(job.resolve().name + "_dtu_accuracy.json")
            target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
