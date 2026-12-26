"""Tests for the camera worker behind hand control (no camera or window is opened)."""

import multiprocessing
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from app.commands import Command
from app.gesture_control import (
    POSES,
    STALE_S,
    GestureCamera,
    HandCounter,
    Snapshot,
    frame_gap,
    hand_message,
    is_stale,
    parse_source,
    run_camera,
    velocity,
)
from app.hand_icons import FINGER, ICONS


class FakeCapture:
    def __init__(self, opened=True, frames=10**9):
        self.opened, self.frames, self.released = opened, frames, False

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(0.002)
        self.frames -= 1
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, :320] = (255, 0, 0)  # left half blue, in BGR
        return self.frames >= 0, frame

    def get(self, _):
        return 0

    def release(self):
        self.released = True


class FakeRecognizer:
    """Plays a list of commands, then repeats the last one."""

    def __init__(self, commands):
        self.commands = list(commands)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def process(self, frame, *, time_s):
        command = self.commands.pop(0) if len(self.commands) > 1 else self.commands[0]
        return SimpleNamespace(
            pose="ok",
            score=0.9,
            command=command,
            progress=1.0,
            response_ms=170.0 if command != "no_command" else None,
            inference_ms=5.0,
            landmarks=np.full((21, 2), (160.0, 120.0)),
            turn_hand=False,
        )


def _run(commands, capture=None, frames=5):
    """Run the camera loop in this process and collect what it would send to the viewer."""
    capture = capture or FakeCapture()
    sent = []
    run_camera(0, sent.append, lambda: len(sent) >= frames, lambda: FakeRecognizer(commands), lambda _: capture)
    assert capture.released
    return sent


def _viewer_side(messages):
    """A GestureCamera that receives ``messages`` through a real pipe, without a process."""
    cam = GestureCamera(0)
    cam._conn, theirs = multiprocessing.Pipe(duplex=False)
    sender = threading.Thread(target=lambda: ([theirs.send(m) for m in messages], theirs.close()))
    sender.start()  # previews can exceed the pipe buffer, so send and receive at the same time
    while sender.is_alive():
        cam.poll()
    cam.poll()  # what arrived last, and the end of the pipe
    return cam


def test_held_pose_is_reported_until_the_camera_goes_quiet():
    cam = GestureCamera(0)
    cam.snapshot = _run(["rotate_right"])[-1]
    then = cam.snapshot.time
    assert cam.command(then + STALE_S / 2) is Command.ROTATE_RIGHT
    assert cam.command(then + STALE_S * 1.1) is Command.NONE


def test_preview_is_mirrored_rgb_and_landmarks_are_fractions():
    snap = _run(["no_command"])[-1]
    assert snap.preview.shape == (240, 320, 3)
    assert tuple(snap.preview[0, -1]) == (0, 0, 255) and tuple(snap.preview[0, 0]) == (0, 0, 0)
    assert np.allclose(snap.landmarks, 0.25)
    assert snap.response_ms is None


def test_reset_is_delivered_once_even_if_its_frame_was_never_drawn():
    cam = _viewer_side(_run(["no_command", "reset", "no_command"]))
    assert cam.snapshot.number == 5 and cam.snapshot.command is Command.NONE
    assert cam.snapshot.response_ms == 170.0  # the last response stays readable
    assert cam.take_reset() is True
    assert cam.take_reset() is False


@pytest.mark.parametrize(
    "capture, message",
    [(FakeCapture(opened=False), "Cannot open camera 0"), (FakeCapture(frames=3), "stopped sending frames")],
)
def test_camera_problems_become_a_message_and_stop_motion(capture, message):
    cam = _viewer_side(_run(["zoom_in"], capture, frames=99))
    assert message in cam.error
    assert cam.command() is Command.NONE


def test_a_worker_that_dies_is_reported():
    assert _viewer_side([]).error == "Hand control stopped unexpectedly."


def test_worker_process_reports_back_and_stops():
    """Real process, real recognizer, no camera: a missing recording must come back as a message."""
    cam = GestureCamera("does-not-exist.mp4")
    cam.start()
    deadline = time.time() + 40
    while cam.error is None and time.time() < deadline:
        cam.poll()
        time.sleep(0.02)
    cam.stop()
    assert "Cannot open does-not-exist.mp4" in (cam.error or "")
    assert cam._process is None


def test_frame_gap_trusts_camera_timestamps_only_when_they_advance():
    assert frame_gap(1033.0, 1000.0, wall_s=0.35) == pytest.approx(0.033)  # burst after a pause
    assert frame_gap(0.0, 0.0, wall_s=0.05) == 0.05  # camera without timestamps
    assert frame_gap(9e9, 0.0, wall_s=0.05) == 0.05  # first timestamp is an arbitrary clock
    assert frame_gap(0.0, 0.0, wall_s=0.0) > 0  # the recognizer needs time to move forward


def test_velocity_matches_the_arrow_keys():
    assert velocity(Command.ROTATE_RIGHT)[0] < 0 < velocity(Command.ROTATE_LEFT)[0]
    assert velocity(Command.ZOOM_IN)[1] < 0 < velocity(Command.ZOOM_OUT)[1]
    assert velocity(Command.RESET) == velocity(Command.NONE) == (0.0, 0.0)


def test_parse_source(tmp_path):
    assert parse_source("1") == 1
    video = tmp_path / "hand.mp4"
    video.touch()
    assert parse_source(str(video)) == str(video)
    with pytest.raises(ValueError):
        parse_source(str(tmp_path / "missing.mp4"))


SNAP = Snapshot(  # one whole hand in view that shows no known pose
    number=1,
    time=100.0,
    preview=np.zeros((180, 240, 3), np.uint8),
    landmarks=np.full((21, 2), 0.5),
    pose="no_command",
    score=0.6,
    command=Command.NONE,
    progress=0.0,
    turn_hand=False,
    inference_ms=9.0,
    fps=30.0,
    response_ms=None,
    palm_px=80.0,
)


def _snap(**changes):
    return replace(SNAP, **changes)


LEFT = {"pose": "three2", "command": Command.ROTATE_LEFT, "progress": 1.0}
CUT_OFF = np.vstack([np.full((20, 2), 0.5), [[0.5, 1.02]]])


@pytest.mark.parametrize(
    "snapshot, command, stale, title, tone, progress",
    [
        (None, Command.NONE, False, "Starting camera…", "idle", 0.0),
        (_snap(landmarks=None), Command.NONE, False, "Raise one hand", "idle", 0.0),
        (_snap(landmarks=None, hands=1), Command.NONE, False, "Raise one hand", "idle", 0.0),
        (_snap(landmarks=None, hands=2), Command.NONE, False, "Use one hand only", "warn", 0.0),
        (_snap(landmarks=CUT_OFF), Command.NONE, False, "Move your whole hand into view", "warn", 0.0),
        (_snap(landmarks=-CUT_OFF), Command.NONE, False, "Move your whole hand into view", "warn", 0.0),
        (_snap(turn_hand=True), Command.NONE, False, "Turn palm forward", "warn", 0.0),
        (_snap(), Command.NONE, False, "Pose not recognized", "idle", 0.0),
        (_snap(pose="three2", progress=0.4), Command.NONE, False, "Rotate left", "warn", 0.4),
        (_snap(pose="three", progress=0.4), Command.NONE, False, "Reset", "warn", 0.4),
        (_snap(**LEFT), Command.ROTATE_LEFT, False, "Rotate left", "good", 1.0),
        (_snap(pose="three", progress=1.0, command=Command.RESET), Command.NONE, False, "Reset done", "good", 1.0),
        (_snap(pose="three", progress=1.0), Command.NONE, False, "Reset done", "good", 1.0),
        (_snap(**LEFT), Command.NONE, True, "Camera paused", "warn", 0.0),
        (_snap(landmarks=None), Command.NONE, True, "Camera paused", "warn", 0.0),
    ],
)
def test_hand_message(snapshot, command, stale, title, tone, progress):
    message = hand_message(snapshot, command, stale)
    assert (message.title, message.tone, message.progress) == (title, tone, progress)
    assert message.note


def test_hand_message_is_green_only_for_what_the_viewer_does():
    """The frame asks for a rotation but the viewer is not turning."""
    message = hand_message(_snap(**LEFT), Command.NONE, False)
    assert message.tone == "warn" and message.note != "Active"


@pytest.mark.parametrize("pose", POSES)
def test_a_pose_is_amber_until_confirmed(pose):
    assert hand_message(_snap(pose=pose, progress=0.99), Command.NONE, False).tone == "warn"


def test_a_frame_goes_stale():
    assert not is_stale(_snap(), 100.0 + STALE_S * 0.9)
    assert is_stale(_snap(), 100.0 + STALE_S * 1.1)


def test_the_worker_reports_how_many_hands_it_saw():
    detector = SimpleNamespace(detect_for_video=lambda image, ms: SimpleNamespace(hand_landmarks=[image, ms]))
    recognizer = FakeRecognizer(["no_command"])
    assert _run(["no_command"])[-1].hands == 0  # a recognizer without a counter
    recognizer.detector = HandCounter(detector)
    recognizer.detector.detect_for_video("image", 5)
    sent = []
    run_camera(0, sent.append, lambda: bool(sent), lambda: recognizer, lambda _: FakeCapture())
    assert sent[0].hands == 2


def test_every_pose_has_its_own_drawing_inside_its_box():
    assert ICONS.keys() == POSES.keys()
    assert len({str(layers) for layers in ICONS.values()}) == len(POSES)
    points = np.array([p for layers in ICONS.values() for layer in layers for path in layer for p in path])
    assert points.min() >= FINGER / 2 and points.max() <= 1 - FINGER / 2
