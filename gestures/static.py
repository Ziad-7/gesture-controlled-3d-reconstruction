"""One hand, five static poses. No camera, drawing or viewer dependencies."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import validate_frame

MODEL = Path(__file__).resolve().parent / "gesture_v4_bundle/hand_landmarker.task"
COMMANDS = {"three2": "rotate_left", "ok": "rotate_right", "open_palm": "zoom_in",
            "fist": "zoom_out", "three": "reset"}
IDLE = "no_command"
MIN_PALM_FACING = .70  # cosine of approximately 45 degrees from the camera


def faces_camera(points, side, confidence):
    """Check palm orientation using MediaPipe's handedness for this same frame."""
    if side not in ("Left", "Right") or confidence is None or not (0.75 <= confidence <= 1):
        return False
    p = np.asarray(points, dtype=float)
    # Wrist, index base and pinky base form a plane even with curled fingers.
    normal = np.cross(p[5] - p[0], p[17] - p[0])
    length = np.linalg.norm(normal)
    # Mirroring the input reverses both the winding and the predicted side.
    toward = normal[2] if side == "Left" else -normal[2]
    return bool(length > 1e-8 and toward >= MIN_PALM_FACING * length)


def classify(points, xy=None):
    """Return pose and geometric match (0..1) from 21 3D hand points."""
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        return IDLE, 0.
    norm = np.linalg.norm
    size = (norm(p[9] - p[0]) + norm(p[5] - p[17])) / 2
    if size < 1e-8:
        return IDLE, 0.
    p = (p - p[0]) / size

    # Relative reach beyond each middle joint. Independent of camera axes.
    reach = norm(p[8::4], axis=1) - norm(p[6::4], axis=1)
    index, middle, ring, pinky = np.clip((reach - .035) / .345, 0, 1)
    # A tucked thumb can be far from the index but stays near the pinky base.
    thumb = np.clip((norm(p[4] - p[17]) - .80) / .45, 0, 1)
    tucked = np.clip((.87 - norm(p[4] - p[5])) / .37, 0, 1)
    pinch = np.clip((.91 - norm(p[4] - p[8])) / .34, 0, 1)
    straight_index = np.clip((reach[0] - .245) / .145, 0, 1)
    # Projected contact helps when the estimated depth separates touching tips.
    # Require some index bend so an edge-on open palm cannot count as OK.
    contact = 0.
    if xy is not None:
        palm = max(norm(xy[0] - xy[9]), norm(xy[5] - xy[17]), 1e-8)
        gap = norm(xy[4] - xy[8]) / palm
        contact = np.clip(min((.35 - gap) / .20, (.52 - reach[0]) / .14), 0, 1)
    # Use the weakest condition, so one wrong finger can veto a pose.
    scores = {
        "fist": min(tucked, 1 - max(index, middle, ring, pinky)),
        "open_palm": min(straight_index, middle, ring, pinky, thumb, 1 - contact),
        "three": min(index, middle, ring, 1 - pinky, 1 - thumb),
        "three2": min(thumb, index, middle, 1 - ring, 1 - pinky),
        "ok": min(max(contact, min(pinch, 1 - straight_index)), middle, ring, pinky),
    }
    pose = max(scores, key=scores.get)
    score = float(scores[pose])
    return (pose if score >= .65 else IDLE), score


@dataclass(frozen=True)
class Result:
    pose: str
    score: float
    command: str
    progress: float
    response_ms: float | None
    inference_ms: float
    landmarks: np.ndarray | None  # pixel xy, in input orientation
    turn_hand: bool = False


class Gate:
    """Hold to move, pulse reset once, stop immediately on lost evidence."""
    def __init__(self):
        self.candidate = IDLE
        self.previous = None
        self.start = 0.
        self.last_reset_pose = None
        self.last_rotation = float("-inf")
        self.reset_locked = False
        self.response = None

    def update(self, pose, now, inference_ms=0.):
        command = COMMANDS.get(pose, IDLE)
        if self.previous is not None and now < self.previous:
            raise ValueError("Frame times must increase")
        if pose != self.candidate or self.previous is None or now - self.previous > .30:
            self.candidate, self.start, self.response = pose, now, None
        self.previous = now
        if command != "reset" and self.last_reset_pose is not None and now - self.last_reset_pose >= .4:
            self.reset_locked = False
        if command == IDLE:
            return IDLE, 0., None
        if command == "reset":
            self.last_reset_pose = now
            if self.reset_locked:
                return IDLE, 1., None
        if command.startswith("zoom_"):
            # Curling the hand to release a rotation can briefly resemble a fist.
            delay = .75 if self.start - self.last_rotation <= .25 else .28
        else:
            delay = .75 if command == "reset" else .16
        progress = min(1., (now - self.start) / delay)
        if progress < 1:
            return IDLE, progress, None
        if self.response is None:
            self.response = (now - self.start) * 1000 + inference_ms
        if command == "reset":
            self.reset_locked = True
        if command.startswith("rotate_"):
            self.last_rotation = now
        return command, progress, self.response


class Recognizer:
    """One instance per camera stream. Pass BGR uint8 frames in time order."""
    def __init__(self, model=MODEL):
        import mediapipe as mp
        vision = mp.tasks.vision
        self.mp = mp
        self.gate = Gate()
        self.timestamp = -1
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(model).read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_hands=2)
        self.detector = vision.HandLandmarker.create_from_options(options)

    def process(self, frame, *, time_s=None):
        import cv2
        start = perf_counter()
        now = start if time_s is None else time_s
        validate_frame(frame)
        height, width = frame.shape[:2]
        if max(width, height) > 960:
            scale = 960 / max(width, height)
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.timestamp = max(self.timestamp + 1, int(now * 1000))
        out = self.detector.detect_for_video(image, self.timestamp)
        pose, score, xy = IDLE, 0., None
        turn_hand = False
        # Prefer the raised hand over a second hand resting on the desk.
        hands = []
        for h, hand in enumerate(out.hand_landmarks):
            rise = (hand[0].y - hand[9].y) * height
            sideways = abs(hand[0].x - hand[9].x) * width
            if rise > .75 * sideways:
                hands.append(h)
        if len(hands) == 1:
            h = hands[0]
            xy = np.array([(pt.x * width, pt.y * height) for pt in out.hand_landmarks[h]])
            if ((xy >= 0) & (xy < (width, height))).all():
                points = np.array([(pt.x, pt.y, pt.z) for pt in out.hand_world_landmarks[h]])
                pose, score = classify(points, xy)
                if pose in ("open_palm", "fist"):
                    sides = out.handedness[h] if h < len(out.handedness) else []
                    if not sides or not faces_camera(points, sides[0].category_name, sides[0].score):
                        pose, score, turn_hand = IDLE, 0., True
        ms = (perf_counter() - start) * 1000
        command, progress, response = self.gate.update(pose, now, ms)
        return Result(pose, score, command, progress, response, ms, xy, turn_hand)

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
