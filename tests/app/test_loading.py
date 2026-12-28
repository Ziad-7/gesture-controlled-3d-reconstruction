"""Check both loading surfaces without a window or a live reconstruction."""

from unittest.mock import Mock

import numpy as np
import pytest

from app.build_demo import geometry, phase
from app.opening import Opening
from app.orbit_demo import project
from app.studio import stage_progress


def test_opening_uses_source_clock_and_releases_decoder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    intro = Opening()
    intro.texture = Mock()
    intro.begin()
    assert intro.advance(10)
    assert intro.frame == 0
    assert intro.advance(10.001)
    assert intro.texture.update.call_count == 1
    assert intro.advance(11.5)
    assert intro.frame == int(1.5 * intro.fps)
    assert intro.texture.update.call_args.args[0].shape == (720, 1280, 3)
    assert not intro.advance(11 + intro.count / intro.fps)
    assert intro.capture is None
    intro.begin()
    assert intro.advance(20) and intro.frame == 0
    intro.close()
    assert intro.capture is None


@pytest.mark.parametrize("status,label", [
    ("Finding object  3/8", "Image preparation"),
    ("1/4  Features  2/8", "Keypoints"),
    ("1/4  Matching pairs  1/28", "Feature matching"),
    ("2/4  Registering photos", "Triangulation"),
    ("3/4  Checking depth  1/8", "Depth map"),
    ("4/4  Building the mesh", "Surface mesh"),
    ("4/4  Removing temporary files", "Surface"),
])
def test_worker_phase(status, label):
    assert phase(stage_progress(status)[0], status) == label


def test_landmarks_project_into_both_frames():
    points, faces, indices = geometry()
    assert len(indices) >= 6 and faces.max() < len(points)
    for yaw in (-0.34, 0.34):
        xy = project(points[indices], yaw, 0.1)[:, :2]
        assert np.all(np.abs(xy) < [0.47, 0.61])


def test_opening_controls_are_absent_and_ordinary_navigation_never_fades(monkeypatch):
    from app import opening
    from app.studio import Studio

    studio = Studio()
    intro = studio.opening
    studio.dl, studio.effects, studio.ink = Mock(), Mock(), Mock()
    monkeypatch.setattr(opening.ui, "IsKeyPressed", lambda *args: False)
    monkeypatch.setattr(intro, "advance", lambda now: False)
    assert intro.draw(studio, 1280, 720) is False
    studio.fade_started = 1
    studio.show("library")
    studio.show("create")
    assert studio.fade_started is None and intro.capture is None


def test_sound_assets_match_intro_and_are_short_ui_effects():
    import wave
    from app.sounds import SOUNDS

    from app.team import INTRO_END

    for name in ("dust", "navigate", "turn", "inspect", "back", "select", "on", "off", "finish", "team", "shutter"):
        with wave.open(str(SOUNDS / (name + ".wav")), "rb") as f:
            assert f.getsampwidth() == 2 and f.getnchannels() == 2
            duration = f.getnframes() / f.getframerate()
            if name == "dust":
                assert duration == pytest.approx(5.8)
            elif name == "team":
                assert duration == pytest.approx(INTRO_END)
            else:
                assert 0 < duration < 1
