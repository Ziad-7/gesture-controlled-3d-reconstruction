"""Command line entry point.

Examples::

    # build the synthetic stand-in data set (until R1/R2 deliver real objects)
    python -m reconstruction.surface synthetic --out data/reconstruction/synthetic

    # reconstruct every object folder and write the report
    python -m reconstruction.surface run --data data/reconstruction/synthetic \
        --out results/reconstruction/synthetic
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

from .pipeline import Settings, run_dataset
from .synthetic import make_demo_dataset


def _add_settings(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("settings (see docs/r3-surface-reconstruction.md)")
    for f in fields(Settings):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "method":
            group.add_argument(flag, choices=["poisson", "sdf", "tsdf"], default=f.default)
        elif f.name == "trim_factor":
            group.add_argument(flag, type=float, default=None)
        elif isinstance(f.default, bool):
            group.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            group.add_argument(flag, type=type(f.default), default=f.default)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m reconstruction.surface",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="reconstruct meshes and write the quality report")
    run.add_argument("--data", required=True, help="folder containing one sub-folder per object")
    run.add_argument("--out", required=True, help="output folder for meshes, figures and report")
    run.add_argument("--objects", nargs="*", help="only these object folder names")
    _add_settings(run)

    syn = sub.add_parser("synthetic", help="write synthetic objects in the R1/R2 input format")
    syn.add_argument("--out", required=True)
    syn.add_argument("--views", type=int, default=24)
    syn.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "synthetic":
        for path in make_demo_dataset(args.out, views=args.views, seed=args.seed):
            print(f"wrote {path}")
        return 0

    settings = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)})
    results = run_dataset(args.data, args.out, settings, objects=args.objects)
    return 0 if any(r["status"] == "success" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
