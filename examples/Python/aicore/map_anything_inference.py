# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Run map_anything recipes, local inputs or batches through the public API."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from task import task_main
else:
    from .task import task_main


def main(argv=None):
    return task_main("map_anything", argv)


if __name__ == "__main__":
    raise SystemExit(main())
