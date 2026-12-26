"""Layer switches, mesh looks and the no-model message (no window is opened)."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("polyscope")

from app.polyscope_viewer import LAYERS, LOOKS, Viewer
from app.scene import MeshData, ObjectView, heat_colors, no_model_message, relief


@pytest.fixture
def viewer(tmp_path):
    folder = tmp_path / "ball"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"object": "ball", "status": "success"}))
    v = Viewer([folder])
    v._apply_layers = lambda: None  # needs a window
    v.available = {key: True for key, _ in LAYERS + LOOKS}
    v.show_layers({"mesh", "texture"})
    return v


def toggle(v, key):  # what a number key does
    v.set_layer(key, not v.is_shown(key))


def test_mesh_has_one_look_at_a_time(viewer):
    assert viewer.is_shown("texture") and viewer.is_shown("mesh")
    toggle(viewer, "support")
    assert viewer.is_shown("support") and not viewer.is_shown("texture")
    toggle(viewer, "support")  # again: back to the photo
    assert viewer.is_shown("texture")
    toggle(viewer, "texture")
    assert viewer.look == "plain" and viewer.layers["mesh"]


def test_choosing_a_look_turns_the_mesh_on(viewer):
    toggle(viewer, "mesh")
    assert not any(viewer.is_shown(key) for key, _ in LOOKS)
    toggle(viewer, "support")
    assert viewer.layers["mesh"] and viewer.look == "support"


def test_unavailable_layers_stay_off(viewer):
    viewer.available.update(texture=False, raw=False)
    viewer.show_layers({"raw", "texture"})
    assert not viewer.layers["raw"]
    assert viewer.layers["mesh"] and viewer.look == "plain"
    toggle(viewer, "texture")
    toggle(viewer, "raw")
    assert viewer.look == "plain" and not viewer.layers["raw"]


@pytest.mark.parametrize(
    ("names", "look"),
    [
        ({"mesh"}, "plain"),
        ({"support"}, "support"),
        ({"mesh", "texture"}, "texture"),
        ({"texture", "support"}, "support"),
    ],
)
def test_layer_names_from_the_command_line(viewer, names, look):
    viewer.show_layers(names)
    assert viewer.layers["mesh"] and viewer.look == look


def test_points_can_be_shown_without_the_mesh(viewer):
    viewer.show_layers({"cleaned", "flags"})
    assert [key for key, on in viewer.layers.items() if on] == ["cleaned", "flags"]


def test_heat_colors_follow_the_legend():
    stops = [(0, 0, 0), (1, 0, 0), (1, 1, 0)]
    assert np.allclose(
        heat_colors([0, 1.25, 2.5, 5, 9], 5, stops), [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 0)]
    )


def test_relief_only_darkens_a_little():
    import trimesh

    ball = trimesh.creation.icosphere(subdivisions=2)
    shade = relief(MeshData(ball.vertices, ball.faces), depth=0.2)
    assert shade.min() >= 0.8 and shade.max() <= 1.0
    assert shade[ball.vertices[:, 2].argmax()] > shade[ball.vertices[:, 2].argmin()]


@pytest.mark.parametrize(
    ("status", "stage", "error", "reason"),
    [
        ("failed", "clean", "ReconstructionError: too few points from R2: 300 < 500", "Too few 3D points"),
        ("failed", "mesh", "ReconstructionError: empty surface", "solid shape"),
        ("failed", "load", "FileNotFoundError: cameras.json", "input files"),
        ("failed", "mesh", "ValueError: x", "mesh stage"),
        ("failed", None, None, "did not finish"),
        ("success", "done", None, "model file is missing"),
    ],
)
def test_no_model_message_is_plain(status, stage, error, reason):
    title, why, step = no_model_message(ObjectView("x", Path("."), status=status, stage=stage, error=error))
    assert title == "No 3D model" and reason in why and "ebuild" in step
    assert "R2" not in why
