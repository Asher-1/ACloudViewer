# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Run an exact native task recipe with local inputs and explicit public options.

Works for image, image-group, point/scene, text/vision and composed tasks.
Input order and formats follow the selected recipe and its public method.
"""

import argparse
import json

import cloudViewer as cv

if __package__ in (None, ""):
    from visualize_results import show_recipe, show_results
else:
    from .visualize_results import show_recipe, show_results


def visualize(rows):
    show_results(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recipe",
        nargs="?",
        help="Exact ID from batch_task.py list; default: small ALIKED example")
    parser.add_argument(
        "--input",
        action="append",
        dest="inputs",
        help="Replace the ordered input group; repeat for multiview")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--session-options", type=json.loads, default={})
    parser.add_argument("--call-options", type=json.loads, default={})
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--visualize", action="store_true", default=None)
    display.add_argument("--no-visualize",
                         dest="visualize",
                         action="store_false")
    args = parser.parse_args(argv)
    recipe = args.recipe or next(r["id"]
                                 for r in cv.aicore.example_catalog()
                                 if r["task"] == "aliked" and r["default"])
    options = {}
    if args.visualize if args.visualize is not None else not args.output_dir:
        options["on_result"] = show_recipe
    row = cv.aicore.run_recipe(recipe,
                               input_paths=args.inputs,
                               device=args.device,
                               data_root=args.data_root,
                               output_dir=args.output_dir,
                               session_options=args.session_options,
                               call_options=args.call_options,
                               **options)
    print(json.dumps(row, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
