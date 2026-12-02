"""``midas-dt-pdf``: PDF computed tomography from a configuration file."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .. import __version__

STEPS = ("check", "reduce", "recon", "segment", "pdf", "run")


def _parser() -> argparse.ArgumentParser:
    try:
        from midas_params.preflight import MidasArgumentParser

        p = MidasArgumentParser(prog="midas-dt-pdf", package="midas-dt",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    except Exception:                                # pragma: no cover
        p = argparse.ArgumentParser(prog="midas-dt-pdf",
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    p.description = (
        "PDF computed tomography: a G(r) for every voxel.\n\n"
        "  midas-dt-pdf template config.json   write a configuration to fill in\n"
        "  midas-dt-pdf demo DIR               synthetic scan + configuration to try\n"
        "  midas-dt-pdf check config.json      open everything and report\n"
        "  midas-dt-pdf reduce config.json     frames -> sinograms in Q\n"
        "  midas-dt-pdf recon config.json      sinograms -> pattern per voxel\n"
        "  midas-dt-pdf segment config.json    group voxels (look at labels.png)\n"
        "  midas-dt-pdf pdf config.json        G(r) per voxel\n"
        "  midas-dt-pdf run config.json        reduce, recon, segment, pdf\n")
    p.add_argument("command", choices=("template", "demo", *STEPS))
    p.add_argument("path", type=Path, help="configuration file (demo: a new folder)")
    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("--version", action="version", version=f"midas-dt {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING - 10 * min(args.verbose, 2),
                        format="%(levelname)s %(name)s: %(message)s")
    from .config import TEMPLATE, load_config

    if args.command == "template":
        if args.path.exists():
            print(f"{args.path} exists; not overwriting", file=sys.stderr)
            return 2
        args.path.write_text(json.dumps(TEMPLATE, indent=2) + "\n")
        print(f"wrote {args.path}; every null under geometry and scan that applies "
              "to you must be filled in")
        return 0
    if args.command == "demo":
        if args.path.exists() and any(args.path.iterdir()):
            print(f"{args.path} is not empty; not writing into it", file=sys.stderr)
            return 2
        from .synthetic import make_demo

        demo = make_demo(args.path)
        print(f"wrote a synthetic scan and {demo.config_path}\n"
              f"now: midas-dt-pdf run {demo.config_path}")
        return 0
    try:
        cfg = load_config(args.path)
        from . import pipeline

        def progress(done, total):
            print(f"\r  translation {done}/{total}", end="" if done < total else "\n",
                  flush=True)

        if args.command == "check":
            print(json.dumps(pipeline.check(cfg), indent=2))
            return 0
        if args.command in ("reduce", "run"):
            fn = pipeline.step_reduce if args.command == "reduce" else pipeline.run
            out = fn(cfg, progress=progress)
        else:
            out = getattr(pipeline, f"step_{args.command}")(cfg)
    except (ValueError, KeyError, FileNotFoundError, NotImplementedError) as exc:
        print(f"midas-dt-pdf: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
