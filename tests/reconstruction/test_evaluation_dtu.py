"""The DTU measurement must recover known errors and never hide bad alignment."""

import json

import numpy as np
import pytest
from scipy.io import savemat
from scipy.spatial.transform import Rotation

from reconstruction import evaluation_dtu as dtu

SIZE = 40.0
TURN = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix()
SCALE, SHIFT = 25.0, np.array([12.0, -7.0, 600.0])


def plate(z=0.0, step=0.4, size=SIZE):
    """A flat square in the reference frame, with normals along z."""
    axis = np.arange(0, size + 1e-9, step)
    x, y = np.meshgrid(axis, axis)
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], axis=1)


def to_ours(points):
    """Reference millimetres to the arbitrary frame our cameras live in."""
    return (points - SHIFT) @ TURN / SCALE


def write_reference(folder, scan, points, plane=(0, 0, 1, 30), box=((-20, -20, -40), (80, 80, 40)), res=1.0):
    folder.mkdir(parents=True, exist_ok=True)
    normal = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    record = np.zeros(len(points), [(k, "<f4") for k in ("x", "y", "z", "nx", "ny", "nz")] + [("red", "u1")])
    for i, key in enumerate(("x", "y", "z")):
        record[key], record["n" + key] = points[:, i], normal[:, i]
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    lines += [f"property float {k}" for k in ("x", "y", "z", "nx", "ny", "nz")] + [
        "property uchar red",
        "end_header",
        "",
    ]
    (folder / f"stl{scan:03d}_total.ply").write_bytes("\n".join(lines).encode() + record.tobytes())
    box = np.asarray(box, float)
    grid = np.ones(np.ceil((box[1] - box[0]) / res).astype(int) + 1, np.uint8)
    savemat(folder / f"ObsMask{scan}_10.mat", dict(ObsMask=grid, BB=box, Res=res, Margin=10))
    savemat(folder / f"Plane{scan}.mat", dict(P=np.asarray(plane, float).reshape(4, 1)))


def write_job(tmp_path, offset=0.0, shift_cameras=0.0):
    """A finished job folder whose surface sits ``offset`` mm above the reference."""
    scan = 7
    write_reference(tmp_path / "dtu" / "reference", scan, plate())
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(8, 3)) * [200, 200, 60] + [0, 0, 500]
    K = np.array([[1000.0, 0, 400], [0, 1000, 300], [0, 0, 1]])
    archive, views = {}, []
    for i, c in enumerate(centers):
        R = Rotation.from_rotvec(rng.normal(size=3) * 0.2).as_matrix()
        archive[f"world_mat_{i}"] = np.vstack([K @ np.c_[R, -R @ c], [0, 0, 0, 1]])
        ours = R @ TURN
        views.append(
            dict(
                image=f"{i:06d}.png",
                width=800,
                height=600,
                K=K.tolist(),
                registered=True,
                R=ours.tolist(),
                t=(-ours @ to_ours(c + [0, 0, shift_cameras])).tolist(),
            )
        )
    (tmp_path / "dtu" / "scan7").mkdir()
    np.savez(tmp_path / "dtu" / "scan7" / "cameras.npz", **archive)
    job = tmp_path / "job-x"
    (job / "objects" / "scan7").mkdir(parents=True)
    (job / "surface").mkdir()
    (job / "objects" / "scan7" / "cameras.json").write_text(json.dumps(dict(cameras=views)))
    np.savez(job / "objects" / "scan7" / "point_cloud.npz", points=to_ours(plate(offset)))
    import trimesh

    corners = np.array([[0, 0, offset], [SIZE, 0, offset], [SIZE, SIZE, offset], [0, SIZE, offset]])
    trimesh.Trimesh(to_ours(corners), [[0, 1, 2], [0, 2, 3]], process=False).export(job / "surface" / "mesh.ply")
    return job, tmp_path / "dtu"


def test_similarity_recovers_a_known_transform():
    target = np.random.default_rng(1).normal(size=(9, 3)) * 100
    scale, turn, shift = dtu.fit_similarity(to_ours(target), target)
    assert scale == pytest.approx(SCALE)
    np.testing.assert_allclose(turn, TURN, atol=1e-9)
    np.testing.assert_allclose(shift, SHIFT, atol=1e-7)


def test_similarity_rejects_too_few_or_collinear_cameras():
    line = np.arange(5.0)[:, None] * [1, 2, 3]
    with pytest.raises(ValueError, match="line"):
        dtu.fit_similarity(line, line)
    with pytest.raises(ValueError, match="three"):
        dtu.fit_similarity(line[:2], line[:2])


def test_known_offset_is_measured_in_millimetres(tmp_path):
    job, data = write_job(tmp_path, offset=1.5)
    report = dtu.evaluate(job, data=data)
    assert report["scan"] == 7
    assert report["alignment"]["center_error_mm"]["mean"] < 1e-6
    for kind in ("cloud", "mesh"):
        row = report[kind]
        assert row["accuracy_mm"] == pytest.approx(1.5, abs=0.05)
        assert row["completeness_mm"] == pytest.approx(1.5, abs=0.05)
        assert row["chamfer_mm"] == pytest.approx((row["accuracy_mm"] + row["completeness_mm"]) / 2)
        assert row["at_1mm"]["f"] == 0
        assert row["at_2mm"]["f"] == pytest.approx(1)


def test_pose_error_stays_in_the_main_number_and_icp_is_separate(tmp_path):
    job, data = write_job(tmp_path, shift_cameras=1.5)
    report = dtu.evaluate(job, data=data, icp=True)
    assert report["mesh"]["accuracy_mm"] == pytest.approx(1.5, abs=0.05)
    assert report["mesh_icp"]["accuracy_mm"] < 0.2


def test_icp_recovers_a_rigid_move_of_a_partial_shape_without_changing_scale():
    from scipy.spatial import cKDTree

    axis = np.arange(0, 40, 0.5)
    x, y = (g.ravel() for g in np.meshgrid(axis, axis))
    z = 6 * np.sin(x / 6) * np.cos(y / 7)
    normal = np.c_[-np.cos(x / 6) * np.cos(y / 7), 6 / 7 * np.sin(x / 6) * np.sin(y / 7), np.ones(len(x))]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    scan = np.c_[x, y, z]
    region = dtu.Region(
        np.ones((101, 101, 101), bool), np.array([[-20.0] * 3, [80.0] * 3]), 1.0, np.array([0, 0, 1, 30.0])
    )
    turn = Rotation.from_euler("xyz", [2, -1, 3], degrees=True).as_matrix()
    ours = scan[x < 30] @ turn.T + [0.8, -0.6, 1.0]
    scale, found, shift = dtu.refine_with_scan(ours, dtu.Reference(scan, normal, region))
    assert scale == 1
    np.testing.assert_allclose(found @ turn, np.eye(3), atol=2e-3)
    assert cKDTree(scan).query(ours @ found.T + shift)[0].max() < 0.1


def test_outliers_leave_the_means_but_count_against_precision_and_recall():
    reference = np.r_[plate(), plate() + [500, 0, 0]]
    ours = np.r_[plate(), plate(z=30)]
    box = np.array([[-60, -60, -60], [600, 100, 100]], float)
    area = dtu.Region(np.ones((661, 161, 161), bool), box, 1.0, np.array([0, 0, 1, 30.0]))
    row = dtu.score(ours, dtu.Reference(reference, None, area))
    assert row["accuracy_mm"] == pytest.approx(0, abs=1e-5)
    assert row["completeness_mm"] == pytest.approx(0, abs=1e-5)
    assert row["at_1mm"]["precision"] == pytest.approx(0.5)
    assert row["at_1mm"]["recall"] == pytest.approx(0.5)
    assert row["accuracy_outliers"] == pytest.approx(0.5)
    assert row["completeness_outliers"] == pytest.approx(0.5)


def test_only_observed_space_and_points_above_the_table_are_judged():
    mask = np.ones((101, 101, 101), bool)
    mask[60:] = False  # x beyond 40 mm was never observed
    box = np.array([[-20, -20, -20], [80, 80, 80]], float)
    area = dtu.Region(mask, box, 1.0, np.array([0, 0, 1, 1.0]))
    reference = dtu.Reference(np.r_[plate(), plate(z=-5)], None, area)
    row = dtu.score(np.r_[plate(), plate() + [45, 0, 3], plate() + [1000, 0, 0]], reference)
    assert row["accuracy_mm"] == pytest.approx(0, abs=1e-5)
    assert row["completeness_mm"] == pytest.approx(0, abs=1e-5)  # the table at z=-5 is not required
    assert row["judged_fraction"] == pytest.approx(1 / 3, abs=0.01)


def test_surface_samples_are_uniform_whatever_the_triangle_sizes():
    vertices = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [5, 0, 0], [5, 10, 0]], float)
    faces = [[0, 4, 5], [0, 5, 3], [4, 1, 2]] + [[4, 2, 5]]
    points = dtu.sample_surface(vertices, np.array(faces), spacing=0.1)
    assert len(points) == pytest.approx(10_000, rel=0.01)
    assert (points[:, 0] < 5).mean() == pytest.approx(0.5, abs=0.03)
    assert np.ptp(points[:, 2]) == 0


def test_empty_result_is_reported_not_crashed():
    box = np.array([[-20, -20, -20], [80, 80, 80]], float)
    area = dtu.Region(np.ones((101, 101, 101), bool), box, 1.0, np.array([0, 0, 1, 1.0]))
    row = dtu.score(plate() + [1000, 0, 0], dtu.Reference(plate(), None, area))
    assert row["accuracy_mm"] is None and row["chamfer_mm"] is None
    assert row["at_2mm"] == dict(precision=0.0, recall=0.0, f=0.0)


def test_command_prints_a_table_and_saves_beside_the_job(tmp_path, capsys):
    job, data = write_job(tmp_path, offset=1.5)
    assert dtu.main([str(job), "--data", str(data), "--save"]) == 0
    text = capsys.readouterr().out
    assert "scan7" in text and "mesh" in text and "1.5" in text
    saved = json.loads((tmp_path / "job-x_dtu_accuracy.json").read_text())
    assert saved["mesh"]["accuracy_mm"] == pytest.approx(1.5, abs=0.05)


def test_missing_reference_is_explained(tmp_path, capsys):
    job, data = write_job(tmp_path)
    (data / "reference" / "stl007_total.ply").unlink()
    assert dtu.main([str(job), "--data", str(data)]) == 1
    assert "--download 7" in capsys.readouterr().err
