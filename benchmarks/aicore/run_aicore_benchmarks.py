# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Command adapter for the single numerical/matrix/A-B gate owner."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def gate_command(args, passthrough, output):
    if not args.build:
        raise ValueError("AICore gate requires --build")
    command = [
        sys.executable,
        str(ROOT / "benchmarks/aicore/gates/validate_all.py"), "--build",
        str(args.build), "--backend", args.backend, "--profile", args.profile,
        "--threshold",
        str(args.threshold), "--noise-floor",
        str(args.noise_floor), "--output",
        str(output)
    ]
    if args.baseline:
        command += ["--baseline", str(args.baseline)]
    if args.baseline_build:
        command += ["--baseline-build", str(args.baseline_build)]
    if args.allow_incomplete:
        command += ["--allow-incomplete"]
    if args.mode in ("matrix", "upgrade") and "--full" not in passthrough:
        command += ["--full"]
    return command + passthrough


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "benchmarks/core"))
    from runner import main
    sys.exit(main())
