# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Inspect, cache or execute any task/model registered by the installed runtime."""

import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "prepare", "run"))
    parser.add_argument("--tasks",
                        default="all",
                        help="Comma-separated native tasks")
    parser.add_argument(
        "--models",
        default="default",
        help="default, all, or comma-separated model/recipe patterns")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--session-options", type=json.loads)
    parser.add_argument("--call-options", type=json.loads)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--visualize",
                        action="store_true",
                        help="Show successful results with the wheel's viewers")
    args = parser.parse_args(argv)
    if args.visualize and args.action != "run":
        parser.error("--visualize requires the run action")
    if args.action != "run" and (args.session_options or args.call_options):
        parser.error("option overrides require the run action")
    import cloudViewer as cv
    ai = cv.aicore
    if args.action == "list":
        tasks = ai.tasks() if args.tasks == "all" else args.tasks.split(",")
        if set(tasks) - set(ai.tasks()):
            parser.error("Unknown native task")
        payload = dict(
            tasks=tasks,
            recipes=[r for r in ai.example_catalog() if r["task"] in tasks],
            models=[r for r in ai.model_catalog() if r["task"] in tasks])
        print(json.dumps(payload, indent=2))
        return 0
    selection = dict(
        tasks=args.tasks if args.tasks == "all" else args.tasks.split(","),
        models=args.models
        if args.models in ("all", "default") else args.models.split(","),
        data_root=args.data_root,
        output_dir=args.output_dir,
        on_error="continue" if args.keep_going else "raise")
    try:
        if args.action == "prepare":
            rows = ai.prepare_examples(**selection)
        else:
            options = {}
            if args.session_options:
                options["session_options"] = args.session_options
            if args.call_options:
                options["call_options"] = args.call_options
            rows = ai.run_examples(**selection, device=args.device, **options)
    except ai.ExampleRunError as error:
        print(json.dumps(error.results, indent=2))
        return 1
    print(json.dumps(rows, indent=2))
    if args.visualize:
        if __package__ in (None, ""):
            from task import visualize
        else:
            from .task import visualize
        visualize(rows)
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
