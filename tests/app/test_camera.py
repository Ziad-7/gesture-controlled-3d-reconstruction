"""Camera moves around the viewed point, checked without a window."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.camera import MAX_DISTANCE, MIN_DISTANCE, dolly, orbit
from app.commands import Command
from app.gesture_control import velocity
from app.polyscope_viewer import Viewer

PIVOT = np.array([0.4, -0.2, 0.3])  # a panned view: not the object centre
EYES = {  # the four view buttons, and one from below
    "front": (0.0, -5.0, 0.7),
    "side": (5.0, 0.0, 0.7),
    "top": (0.0, -0.09, 5.0),
    "iso": (2.5, -3.6, 2.3),
    "below": (1.0, -3.0, -3.0),
}


def screen_x(eye, target, point):
    """Horizontal position on screen for a camera at ``eye`` looking at ``target`` with z up."""
    look = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(look, (0.0, 0.0, 1.0))
    ray = point - eye
    return ray @ right / np.linalg.norm(right) / (ray @ look)


@pytest.mark.parametrize("name", EYES)
@pytest.mark.parametrize(("command", "side"), [(Command.ROTATE_LEFT, -1), (Command.ROTATE_RIGHT, 1)])
def test_near_side_moves_the_way_the_command_says(name, command, side):
    eye = PIVOT + EYES[name]
    toward_viewer = np.array([*EYES[name][:2], 0.0])
    near = PIVOT + toward_viewer / np.linalg.norm(toward_viewer)
    viewer = SimpleNamespace(pending_yaw=0.0)
    Viewer.apply(viewer, command)  # keys and UDP
    for degrees in (viewer.pending_yaw, velocity(command)[0] * 0.1):  # and a gesture held for 0.1 s
        assert side * screen_x(orbit(eye, PIVOT, degrees), PIVOT, near) > 0.01


def test_orbit_keeps_height_and_distance_and_closes_the_circle():
    start = eye = PIVOT + EYES["iso"]
    for _ in range(2000):
        eye = orbit(eye, PIVOT, 0.18)
        assert eye[2] == pytest.approx(start[2])
        assert np.linalg.norm(eye - PIVOT) == pytest.approx(np.linalg.norm(start - PIVOT))
    assert eye == pytest.approx(start, abs=1e-9)


def test_dolly_moves_along_the_line_of_sight_within_limits():
    eye = PIVOT + np.array([0.0, -4.0, 0.0])
    assert dolly(eye, PIVOT, np.log(0.5), 1.0) == pytest.approx(PIVOT + [0.0, -2.0, 0.0])
    assert dolly(eye, PIVOT, -9.0, 1.0) == pytest.approx(PIVOT + [0.0, -MIN_DISTANCE, 0.0])
    assert dolly(eye, PIVOT, 9.0, 1.0) == pytest.approx(PIVOT + [0.0, -MAX_DISTANCE, 0.0])


def test_dolly_never_jumps_the_wrong_way_after_the_wheel_passed_a_limit():
    close, far = PIVOT + [0.0, -0.1, 0.0], PIVOT + [0.0, -20.0, 0.0]
    assert dolly(close, PIVOT, -0.1, 1.0) == pytest.approx(close)
    assert dolly(close, PIVOT, 0.1, 1.0) == pytest.approx(PIVOT + [0.0, -0.1 * np.exp(0.1), 0.0])
    assert dolly(far, PIVOT, 0.1, 1.0) == pytest.approx(far)
    assert dolly(far, PIVOT, -0.1, 1.0) == pytest.approx(PIVOT + [0.0, -20.0 * np.exp(-0.1), 0.0])
