# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Run DFINE boxes/masks and RiO rotated boxes on local images or model batches.

Use --list for native recipe IDs. RiO recipes select detect_oriented and export
cx/cy/w/h in original-image pixels, angle in radians, score and class_id.
An exact recipe accepts --call-options for threshold, top_k, class_ids and
iou_threshold; an empty class_ids list restores all model classes.
"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from task import task_main
else:
    from .task import task_main


def main(argv=None):
    return task_main("dfine", argv)


if __name__ == "__main__":
    raise SystemExit(main())
