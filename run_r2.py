"""Run from the repository root after run_r1.py."""

import argparse
from pathlib import Path
from reconstruction.r2.dense import densify
from reconstruction.r2.run import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="+")
    parser.add_argument("--method", choices=["SIFT", "ORB", "both"], default="SIFT")
    parser.add_argument(
        "--compare", action="store_true", help="Also fit without RANSAC"
    )
    parser.add_argument(
        "--dense", action="store_true", help="Densify the R3 export with stereo"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/reconstruction/objects")
    )
    parser.add_argument(
        "--landmarks", type=Path, help="Folder containing <object>.json"
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Parent of r1 and r2 result folders",
    )
    parser.add_argument(
        "--basic-fit",
        action="store_true",
        help="Earlier fit: one iterative adjustment, EXIF focal length unchanged",
    )
    args = parser.parse_args()
    methods = ["SIFT", "ORB"] if args.method == "both" else [args.method]
    failed = False
    for name in args.objects:
        for method in methods:
            for robust in ([True, False] if args.compare else [True]):
                handoff = args.output if robust and method == methods[0] else None
                marks = args.landmarks / f"{name}.json" if args.landmarks else None
                if marks and not marks.is_file():
                    raise FileNotFoundError(marks)
                report = run(
                    name,
                    method,
                    robust,
                    handoff,
                    marks,
                    args.results,
                    accurate=not args.basic_fit,
                )
                print(
                    name,
                    method,
                    "RANSAC" if robust else "all matches",
                    len(report["registered"]),
                    "views",
                    report["points"],
                    "points",
                    report.get("exported", "-"),
                    "exported",
                    report["reprojection_processed_px"],
                    flush=True,
                )
                if handoff and not report["exported"]:
                    failed = True
                elif handoff and args.dense:
                    print(name, "dense", densify(handoff / name), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
