# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Run YOLO task heads and source-export models on local inputs or batches.

Source-export recipes use their full square canvas, matching the upstream
adapter. Source segmentation also selects bilinear probability masks. Both
choices use public YoloSession options and can be set with --session-options.
"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from task import task_main
else:
    from .task import task_main


def main(argv=None):
    return task_main("yolo", argv)


if __name__ == "__main__":
    raise SystemExit(main())
