"""Tests for the timing of the large hand-control banner (no window is opened)."""

import numpy as np
import pytest

from app.banner import BannerTimer
from app.commands import Command
from app.gesture_control import Snapshot, hand_message


def _message(pose="no_command", command=Command.NONE, progress=0.0, stale=False, landmarks=0.5, turn_hand=False):
    xy = np.full((21, 2), landmarks)
    snap = Snapshot(1, 0.0, np.zeros((1, 1, 3), np.uint8), xy, pose, 0.9, command, progress, turn_hand, 5, 30, None, 90)
    return hand_message(snap, command, stale)


def _active(command=Command.ROTATE_LEFT):
    return _message("three2", command, 1.0)


def test_command_shows_at_once_and_is_gone_one_second_after_release():
    timer = BannerTimer()
    shown = timer.update(_active(), True, 10.0)
    assert (shown.title, shown.tone, shown.progress, shown.alpha) == ("Rotate left", "good", 1.0, 1.0)
    after = timer.update(None, False, 10.5)
    assert (after.title, after.tone, after.progress, after.alpha) == ("Rotate left", "idle", 0.0, 1.0)
    assert timer.update(None, False, 10.85).alpha == pytest.approx(0.5)
    assert timer.update(None, False, 11.01) is None
    assert timer.update(None, False, 10.5) is None  # does not come back


def test_nothing_without_a_hand_or_a_known_pose():
    timer = BannerTimer()
    assert timer.update(None, False, 1.0) is None
    assert timer.update(_message(), False, 1.1) is None


@pytest.mark.parametrize("progress", [0.0, 0.4])
def test_confirming_never_names_the_command(progress):
    shown = BannerTimer().update(_message("ok", progress=progress), False, 1.0)
    assert (shown.title, shown.tone, shown.progress) == ("Hold still…", "warn", progress)


def test_stalled_camera_replaces_the_command():
    timer = BannerTimer()
    timer.update(_active(), True, 1.0)
    shown = timer.update(_message("three2", stale=True), False, 1.5)
    assert (shown.title, shown.tone) == ("Camera paused", "warn")


def test_long_warning_is_shortened():
    assert BannerTimer().update(_message(landmarks=1.2), False, 1.0).title == "Show your whole hand"
    assert BannerTimer().update(_message(turn_hand=True), False, 1.0).title == "Turn palm forward"


def test_reset_stays_two_seconds_even_if_the_hand_drops_or_holds():
    held = _message("three", progress=1.0)
    for message in (None, held, _message("fist", progress=0.5)):
        timer = BannerTimer()
        timer.view_reset(5.0)
        shown = timer.update(message, False, 6.6)
        assert (shown.title, shown.tone, shown.alpha) == ("View reset", "good", 1.0)
    timer = BannerTimer()
    timer.view_reset(5.0)
    assert timer.update(held, False, 7.01) is None
    timer.view_reset(8.0)
    assert timer.update(_active(Command.ZOOM_IN), True, 8.1).title == "Zoom in"  # a new command comes first
