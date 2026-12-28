"""``python -m app`` — open the reconstruction viewer.

Examples::

    python -m app                                        # upload studio and local library
    python -m app --results results/reconstruction/real --data data/reconstruction/real
    python -m app --gestures                             # control the view with your hand (webcam)
    python -m app --listen 5005                          # accept gesture commands over UDP
    python -m app --object figurine --layers mesh,flags --render docs/figures/viewer.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .commands import CommandBus, listen_udp
from .gesture_control import parse_source
from .photo_import import recover_imports, saved_models
from .scene import discover
from .theme import SCALE_RANGE

DEFAULT_RESULTS = Path("results/models")
DEFAULT_DATA = Path("data/reconstruction/synthetic")


def parse_scale(text: str) -> float:
    low, high = SCALE_RANGE
    try:
        scale = float(text)
    except ValueError:
        scale = 0.0
    if not low <= scale <= high:
        raise argparse.ArgumentTypeError(f"must be a number from {low:g} to {high:g}")
    return scale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app", description="Interactive viewer for R3 reconstruction results.")
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="results root or one object folder")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="R2 input root (for the raw cloud layer)")
    ap.add_argument("--object", help="name of the object to open first")
    ap.add_argument("--gestures", action="store_true", help="start with hand control on (toggle in the app with G)")
    ap.add_argument("--camera", default="0", help="webcam index, or a video file to replay instead (default 0)")
    ap.add_argument("--listen", type=int, metavar="PORT", help="accept gesture commands as JSON over UDP on 127.0.0.1")
    ap.add_argument("--min-score", type=float, default=0.0, help="ignore gesture predictions below this score")
    ap.add_argument("--size", default="1600x900", help="window size WxH")
    ap.add_argument(
        "--scale", type=parse_scale, default=1.0, help="text and panel size, 0.8 to 2 (1.5 for a projector)"
    )
    ap.add_argument(
        "--layers", help="comma-separated layers to show first (raw,cleaned,normals,mesh,support,flags,texture)"
    )
    ap.add_argument("--view", choices=["Front", "Side", "Top", "Iso"], help="starting view")
    ap.add_argument("--render", type=Path, help="save a screenshot (with UI) and exit instead of opening the window")
    args = ap.parse_args(argv)
    try:
        camera = parse_source(args.camera)
    except ValueError as exc:
        ap.error(str(exc))

    from .polyscope_viewer import LAYERS, Viewer, set_scale  # imported late so --help works without a GPU

    recover_imports()
    folders = list(dict.fromkeys([*saved_models(), *discover(args.results)]))
    bus = CommandBus(min_score=args.min_score)
    data = args.data if args.data and args.data.exists() else None
    set_scale(args.scale)
    try:
        viewer = Viewer(folders, data_root=data, bus=bus, start=args.object, camera=camera)
    except ValueError as exc:  # unknown --object
        ap.error(str(exc))
    if args.listen:
        listen_udp(bus, args.listen)
        print(f"Listening for gesture commands on udp://127.0.0.1:{args.listen}")
    width, height = (int(v) for v in args.size.lower().split("x"))
    viewer.init(width, height, home=not any((args.object, args.view, args.layers, args.gestures, args.listen)))
    if args.layers:
        wanted = {s.strip() for s in args.layers.split(",")}
        unknown = wanted - {key for key, _ in LAYERS}
        if unknown:
            ap.error(f"unknown layers: {', '.join(sorted(unknown))}")
        viewer.show_layers(wanted)
    if args.view:
        viewer.set_view(args.view, fly=False)
    if args.gestures:
        viewer.set_hand_control(True)
    if args.render:
        viewer.render_to(args.render)
        print(f"Saved {args.render}")
    else:
        if viewer.home:
            viewer.studio.opening.begin()
        viewer.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
