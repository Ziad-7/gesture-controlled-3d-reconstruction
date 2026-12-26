"""Standalone OpenCV preview. Run from the project root with python -m gestures.demo."""
import argparse
from time import perf_counter

import cv2
import numpy as np

from .static import COMMANDS, IDLE, Recognizer

TITLE = "Hand controls"
INK, PANEL, TEXT, MUTED = (27, 20, 15), (42, 32, 24), (250, 247, 242), (186, 168, 145)
MINT, GOLD = (178, 227, 84), (93, 198, 255)
CHAINS = [(0, 1, 2, 3, 4), (0, 5, 9, 13, 17, 0),
          (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


def label(name):
    return "OK" if name == "ok" else name.replace("_", " ").capitalize()


def dashboard(frame, result, fps, response, replay=False):
    canvas = np.full((688, 1200, 3), INK, np.uint8)

    def write(x, y, value, scale=.55, color=TEXT, weight=1):
        cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, weight, cv2.LINE_AA)

    def bar(y, fraction, color):
        canvas[y:y+6, 888:1152] = (66, 55, 43)
        canvas[y:y+6, 888:888+round(264*fraction)] = color

    write(26, 42, "Hand controls", .87, TEXT, 2)
    write(255, 40, "VIDEO REPLAY" if replay else "LIVE CAMERA", .49, MINT)
    write(1045, 40, "Q / Esc   Quit", .52, MUTED)
    h, w = frame.shape[:2]
    scale = min(816/w, 508/h)
    fw, fh = round(w*scale), round(h*scale)
    x, y = 24 + (816-fw)//2, 68 + (508-fh)//2
    canvas[68:576, 24:840] = (17, 13, 10)
    canvas[y:y+fh, x:x+fw] = cv2.resize(frame, (fw, fh))
    if result.landmarks is not None:
        points = np.rint(result.landmarks * scale + (x, y)).astype(np.int32)
        view = canvas[y:y+fh, x:x+fw]
        points -= (x, y)
        for chain in CHAINS:
            line = points[list(chain)]
            cv2.polylines(view, [line], False, INK, 5, cv2.LINE_AA)
            cv2.polylines(view, [line], False, MINT, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(view, point, 5, INK, -1, cv2.LINE_AA)
            cv2.circle(view, point, 3, TEXT, -1, cv2.LINE_AA)

    canvas[68:664, 864:1176] = PANEL
    pose = label(result.pose) if result.pose != IDLE else (
        "Raise one hand" if result.landmarks is None else "Unrecognized")
    active = result.command != IDLE
    state = "ACTIVE" if active else ("RELEASE TO REARM" if result.progress == 1
                                    else "CONFIRMING" if result.progress else "IDLE")
    accent = MINT if active else GOLD if result.progress else MUTED
    write(888, 104, "GESTURE", .48, MUTED)
    if result.turn_hand:
        write(888, 144, "Turn palm forward", .78, GOLD, 2)
    else:
        write(888, 144, pose, .82, TEXT, 2)
    write(888, 182, f"Shape match             {result.score:4.0%}", .48, MUTED)
    bar(196, result.score, MINT)
    write(888, 249, "COMMAND", .48, MUTED)
    action = "Reset sent" if not active and result.progress == 1 else label(result.command)
    write(888, 290, action, .86, accent, 2)
    write(888, 330, state, .48, accent)
    bar(345, result.progress, accent)
    write(888, 408, "POSE GUIDE", .48, MUTED)
    for i, (name, action) in enumerate(COMMANDS.items()):
        color = MINT if result.pose == name else TEXT
        write(888, 450 + 42*i, label(name), .52, color)
        write(1026, 450 + 42*i, label(action), .52, color)

    canvas[592:664, 24:840] = PANEL
    metrics = [("PREVIEW FPS", f"{fps:.1f}"), ("INFERENCE", f"{result.inference_ms:.0f} ms"),
               ("LAST RESPONSE", "--" if response is None else f"{response:.0f} ms"),
               ("PALM WIDTH", "--" if result.landmarks is None else
                f"{np.linalg.norm(result.landmarks[5]-result.landmarks[17]):.0f} px")]
    for i, (title, value) in enumerate(metrics):
        write(46 + 201*i, 617, title, .43, MUTED)
        write(46 + 201*i, 650, value, .67, TEXT, 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", help="Replay a recording instead of opening the camera")
    args = parser.parse_args()
    with Recognizer() as recognizer:
        cap = cv2.VideoCapture(args.video or args.camera)
        try:
            if not cap.isOpened():
                raise SystemExit("Cannot open input. Check camera permission, camera index or video path.")
            if not args.video:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            interval = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30) if args.video else 0.
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TITLE, 1080, 619)
            previous, response, fps, count = None, None, 0., 0
            while True:
                start = perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if not args.video or not count:
                        raise SystemExit("No frames received. Check input or close other camera apps.")
                    break
                now = perf_counter()
                if previous is not None:
                    rate = 1 / max(.001, now - previous)
                    fps = rate if not fps else .9 * fps + .1 * rate
                previous = now
                if not args.video:
                    frame = cv2.flip(frame, 1)
                result = recognizer.process(frame, time_s=count * interval if args.video else now)
                count += 1
                if result.response_ms is not None:
                    response = result.response_ms
                cv2.imshow(TITLE, dashboard(frame, result, fps, response, bool(args.video)))
                wait = max(1, round(1000 * (interval - (perf_counter() - start))))
                if cv2.waitKey(wait) & 255 in (27, ord("q"), ord("Q")):
                    break
                if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
