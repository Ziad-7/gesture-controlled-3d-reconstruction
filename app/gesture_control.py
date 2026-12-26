"""Live hand control: webcam and pose recognition in a background process.

``gestures.static.Recognizer`` (MediaPipe landmarks and pose rules) turns camera
frames into commands. The worker process owns the camera and sends one
``Snapshot`` per frame. The viewer polls once per drawn frame and moves at a
constant speed while a pose is held, so motion does not depend on the camera's
frame rate. Nothing is recorded. No GUI code lives here.

It has to be a process: Polyscope's ``show()`` loop holds Python's global lock
while it draws, which leaves a camera thread with no time to run.
"""

from __future__ import annotations

import multiprocessing
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .commands import Command

STALE_S = 0.45  # stop when the last frame is older than this; some webcams pause 0.2-0.35 s between bursts
PREVIEW_WIDTH = 320
ROTATE_SPEED = 55.0  # degrees per second
ZOOM_SPEED = 0.55  # log-scale per second
SKELETON = (  # MediaPipe landmark chains: thumb, palm, then the four fingers
    (0, 1, 2, 3, 4),
    (0, 5, 9, 13, 17, 0),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
POSES = {  # recognizer pose -> (name shown to the user, what it does)
    "three2": ("Thumb, index, middle", "Rotate left"),
    "ok": ("OK sign", "Rotate right"),
    "open_palm": ("Open palm", "Zoom in"),
    "fist": ("Fist", "Zoom out"),
    "three": ("Three fingers, thumb tucked", "Reset"),
}


@dataclass(frozen=True)
class Snapshot:
    """Everything the viewer shows or uses for one processed camera frame."""

    number: int
    time: float  # time.perf_counter() at capture; this clock is shared between processes
    preview: np.ndarray  # small RGB image
    landmarks: np.ndarray | None  # 21 x 2, as fractions of the frame
    pose: str
    score: float
    command: Command
    progress: float
    turn_hand: bool
    inference_ms: float
    fps: float
    response_ms: float | None  # last confirmed command
    palm_px: float | None
    hands: int = 0  # hands the detector saw, raised or not


@dataclass(frozen=True)
class HandMessage:
    """What to tell the user about hand control right now."""

    title: str
    note: str
    tone: str  # "idle", "warn" (needs the user, or not confirmed yet) or "good" (it worked)
    progress: float = 0.0  # 0 to 1


def is_stale(snapshot: Snapshot, now: float | None = None) -> bool:
    """True when the camera has gone quiet, so this frame no longer steers anything."""
    return (time.perf_counter() if now is None else now) - snapshot.time > STALE_S


def hand_message(snapshot: Snapshot | None, command: Command, stale: bool) -> HandMessage:
    """Status text for the camera card and the command banner.

    ``command`` is what the viewer is doing (``Viewer.hand_command``), not what the last
    frame asked for. Camera errors are shown separately.
    """
    if snapshot is None:
        return HandMessage("Starting camera…", "This can take a few seconds", "idle")
    if stale:
        return HandMessage("Camera paused", "Waiting for the next picture", "warn")
    if command not in (Command.NONE, Command.RESET):
        return HandMessage(command.label.capitalize(), "Active", "good", 1.0)
    if snapshot.turn_hand:
        return HandMessage("Turn palm forward", "Zoom needs your palm facing the camera", "warn")
    xy = snapshot.landmarks
    if xy is None:
        if snapshot.hands > 1:  # both raised, or neither
            return HandMessage("Use one hand only", "Raise one and keep the other down", "warn")
        return HandMessage("Raise one hand", "Palm to the camera, whole hand in view", "idle")
    if not ((xy >= 0) & (xy < 1)).all():  # the recognizer ignores such a hand
        return HandMessage("Move your whole hand into view", "Part of it is outside the picture", "warn")
    if snapshot.pose not in POSES:
        return HandMessage("Pose not recognized", "Try one of the five poses", "idle")
    if snapshot.pose == "three" and snapshot.progress >= 1:  # fired once; waiting for the hand to let go
        return HandMessage("Reset done", "Lower your hand to use it again", "good", 1.0)
    return HandMessage(POSES[snapshot.pose][1], "Hold still…", "warn", min(1.0, snapshot.progress))


def velocity(command: Command) -> tuple[float, float]:
    """(yaw degrees per second, log zoom per second), same directions as the arrow keys."""
    return {
        Command.ROTATE_LEFT: (-ROTATE_SPEED, 0.0),
        Command.ROTATE_RIGHT: (ROTATE_SPEED, 0.0),
        Command.ZOOM_IN: (0.0, -ZOOM_SPEED),
        Command.ZOOM_OUT: (0.0, ZOOM_SPEED),
    }.get(command, (0.0, 0.0))


def open_source(source: int | str):
    """OpenCV capture for a camera index or a video file."""
    # Media Foundation's hardware transforms add seconds to camera start-up on Windows.
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    import cv2

    cap = cv2.VideoCapture(source)
    if isinstance(source, int) and cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


class HandCounter:
    """Stands in for the recognizer's MediaPipe detector and remembers how many hands it saw.

    The recognizer returns the same result for no hand and for two raised hands.
    """

    def __init__(self, detector):
        self.detector = detector
        self.hands = 0

    def detect_for_video(self, image, timestamp_ms):
        found = self.detector.detect_for_video(image, timestamp_ms)
        self.hands = len(found.hand_landmarks)
        return found

    def close(self) -> None:
        self.detector.close()


def _recognizer():
    from gestures.static import Recognizer

    recognizer = Recognizer()
    recognizer.detector = HandCounter(recognizer.detector)
    return recognizer


# --------------------------------------------------------------------- worker process
def run_camera(
    source: int | str,
    send: Callable[[Snapshot | str], None],
    stopped: Callable[[], bool],
    make_recognizer: Callable = _recognizer,
    make_capture: Callable = open_source,
) -> None:
    """Send a Snapshot per frame until stopped. A problem is sent as a message (str) and ends the run."""
    cap = None
    try:
        with make_recognizer() as recognizer:
            cap = make_capture(source)
            if not cap.isOpened():
                what = f"camera {source}" if isinstance(source, int) else source
                raise RuntimeError(f"Cannot open {what}. Close other camera apps or check camera permission.")
            _loop(cap, recognizer, source, send, stopped)
    except (BrokenPipeError, ConnectionError, EOFError):
        pass  # the viewer closed
    except ImportError as exc:
        send(f"Hand control needs the packages in requirements.txt ({exc.name} is missing).")
    except Exception as exc:  # noqa: BLE001 - shown in the panel; the viewer itself keeps running
        send(str(exc) or type(exc).__name__)
    finally:
        if cap is not None:
            cap.release()


def frame_gap(stamp_ms: float, last_stamp_ms: float, wall_s: float) -> float:
    """Seconds between two captures, from the camera's own timestamps when they make sense.

    Webcams may hand over several frames at once after a pause. Arrival times would then
    look like a lost hand and restart the recognizer's hold timer.
    """
    gap = (stamp_ms - last_stamp_ms) / 1000.0
    return gap if 0.0 < gap < 2.0 else max(1e-3, wall_s)


def _loop(cap, recognizer, source: int | str, send: Callable, stopped: Callable[[], bool]) -> None:
    """Webcam frames are mirrored. Recordings keep their orientation and repeat."""
    import cv2

    live = isinstance(source, int)
    interval = 0.0 if live else 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30)
    number, misses, fps, response, previous = 0, 0, 0.0, None, None
    clock = stamp = 0.0  # capture time in seconds, and the camera's last timestamp in ms
    while not stopped():
        ok, frame = cap.read()
        now = time.perf_counter()
        if not ok:
            misses += 1
            if misses > 30:
                raise RuntimeError("The camera stopped sending frames.")
            if not live:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            time.sleep(0.03)
            continue
        misses = 0
        if live:
            frame = cv2.flip(frame, 1)
        if previous is not None:
            rate = 1.0 / max(1e-3, now - previous)
            fps = 0.95 * fps + 0.05 * rate if fps else rate
            last, stamp = stamp, cap.get(cv2.CAP_PROP_POS_MSEC)
            clock += interval or frame_gap(stamp, last, now - previous)
        previous = now
        result = recognizer.process(frame, time_s=clock)
        number += 1
        response = result.response_ms if result.response_ms is not None else response
        hands = getattr(getattr(recognizer, "detector", None), "hands", 0)
        send(_snapshot(frame, result, number, now, fps, response, hands))
        if interval:
            time.sleep(max(0.0, interval - (time.perf_counter() - now)))


def _snapshot(frame, result, number: int, now: float, fps: float, response: float | None, hands: int) -> Snapshot:
    import cv2

    h, w = frame.shape[:2]
    small = cv2.resize(frame, (PREVIEW_WIDTH, round(h * PREVIEW_WIDTH / w)), interpolation=cv2.INTER_AREA)
    xy = result.landmarks
    return Snapshot(
        number=number,
        time=now,
        preview=cv2.cvtColor(small, cv2.COLOR_BGR2RGB),
        landmarks=None if xy is None else xy / (w, h),
        pose=result.pose,
        score=result.score,
        command=Command.parse(result.command),
        progress=result.progress,
        turn_hand=result.turn_hand,
        inference_ms=result.inference_ms,
        fps=fps,
        response_ms=response,
        palm_px=None if xy is None else float(np.linalg.norm(xy[5] - xy[17])),
        hands=hands,
    )


def _worker(source: int | str, conn, stop) -> None:
    run_camera(source, conn.send, stop.is_set)


# --------------------------------------------------------------------- viewer side
class GestureCamera:
    """Handle on the worker process. Call ``poll`` once per drawn frame."""

    def __init__(self, source: int | str = 0):
        self.source = source
        self.error: str | None = None
        self.snapshot: Snapshot | None = None
        self._resets = 0
        self._conn = None
        self._stop = None
        self._process = None

    def start(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        self._conn, theirs = ctx.Pipe(duplex=False)
        self._stop = ctx.Event()
        args = (self.source, theirs, self._stop)
        self._process = ctx.Process(target=_worker, args=args, name="gesture-camera", daemon=True)
        self._process.start()
        theirs.close()  # so that a dead worker shows up as end-of-file here

    def stop(self) -> None:
        """Release the camera and end the worker."""
        if self._process is None:
            return
        self._stop.set()
        self._conn.close()
        self._process.join(2.0 if self.snapshot is not None else 0.2)  # still starting: nothing to wait for
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(1.0)
        self._process = None

    def poll(self) -> None:
        """Take everything the worker sent. Only the newest frame counts, but no reset is lost."""
        if self._conn is None or self._conn.closed or self.error:
            return
        try:
            while self._conn.poll():
                message = self._conn.recv()
                if isinstance(message, str):
                    self.error = message
                    return
                self.snapshot = message
                self._resets += message.command is Command.RESET
        except (EOFError, OSError):
            self.error = "Hand control stopped unexpectedly."

    def command(self, now: float | None = None) -> Command:
        """Continuous command to apply right now; NONE if the camera has gone quiet."""
        snap = self.snapshot
        now = time.perf_counter() if now is None else now
        if snap is None or self.error or is_stale(snap, now) or snap.command is Command.RESET:
            return Command.NONE
        return snap.command

    def take_reset(self) -> bool:
        """True once per confirmed reset, even if its camera frame was never drawn."""
        pending, self._resets = self._resets > 0, 0
        return pending


def parse_source(text: str) -> int | str:
    """``--camera`` value: an index such as 0, or a path to a recording."""
    if text.isdigit():
        return int(text)
    if not Path(text).is_file():
        raise ValueError(f"no such video file: {text}")
    return text
