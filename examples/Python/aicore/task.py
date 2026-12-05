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


def visualize(rows):
    if __package__ in (None, ""):
        from visualize_results import show_results
    else:
        from .visualize_results import show_results
    show_results(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", help="Exact ID from model_zoo.py list")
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
    parser.add_argument("--visualize",
                        action="store_true",
                        help="Show saved results with the wheel's viewers")
    args = parser.parse_args(argv)
    import cloudViewer as cv
    row = cv.aicore.run_recipe(args.recipe,
                               input_paths=args.inputs,
                               device=args.device,
                               data_root=args.data_root,
                               output_dir=args.output_dir,
                               session_options=args.session_options,
                               call_options=args.call_options)
    print(json.dumps(row, indent=2))
    if args.visualize:
        visualize([row])
    return 0


def task_main(task, argv=None):
    """Run one task without copying model IDs, defaults or dependency recipes."""
    parser = argparse.ArgumentParser(
        description=f"Run {task} recipes with verified models and owned outputs."
    )
    parser.add_argument("recipe", nargs="?", help="Exact native recipe ID")
    parser.add_argument("--list", action="store_true", help="List task recipes")
    parser.add_argument("--prepare",
                        action="store_true",
                        help="Prepare a batch without inference")
    parser.add_argument(
        "--models",
        default="default",
        help="default, all or comma-separated recipe/model selectors")
    parser.add_argument("--input",
                        action="append",
                        dest="inputs",
                        help="Ordered local inputs for an exact recipe")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--session-options", type=json.loads, default={})
    parser.add_argument("--call-options", type=json.loads, default={})
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show successful results; close each window to continue")
    args = parser.parse_args(argv)
    if args.visualize and (args.prepare or args.list):
        parser.error("--visualize requires inference results")
    import cloudViewer as cv
    recipes = [
        row for row in cv.aicore.example_catalog() if row["task"] == task
    ]
    if args.list:
        print(json.dumps(recipes, indent=2))
        return 0
    if args.recipe:
        if args.recipe not in {row["id"] for row in recipes}:
            parser.error(f"recipe does not belong to {task}; inspect --list")
        if args.prepare or args.models != "default" or args.keep_going:
            parser.error("an exact recipe cannot combine with batch options")
        row = cv.aicore.run_recipe(args.recipe,
                                   input_paths=args.inputs,
                                   device=args.device,
                                   data_root=args.data_root,
                                   output_dir=args.output_dir,
                                   session_options=args.session_options,
                                   call_options=args.call_options)
        print(json.dumps(row, indent=2))
        if args.visualize:
            visualize([row])
        return int(row["status"] != "ok")
    if args.inputs:
        parser.error("local inputs require an exact recipe")
    if args.prepare and (args.session_options or args.call_options):
        parser.error("option overrides require inference")
    models = args.models if args.models in (
        "all", "default") else args.models.split(",")
    selection = dict(tasks=task,
                     models=models,
                     data_root=args.data_root,
                     output_dir=args.output_dir,
                     on_error="continue" if args.keep_going else "raise")
    if args.prepare:
        rows = cv.aicore.prepare_examples(**selection)
    else:
        options = {}
        if args.session_options:
            options["session_options"] = args.session_options
        if args.call_options:
            options["call_options"] = args.call_options
        rows = cv.aicore.run_examples(**selection,
                                      device=args.device,
                                      **options)
    print(json.dumps(rows, indent=2))
    if args.visualize:
        visualize(rows)
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
