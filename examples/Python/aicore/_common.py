# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""CLI, verified sample I/O and optional export for the direct examples.

Model preparation, session construction and inference stay in each task file.
No model inventory, inference dispatch or download policy lives here.
"""

import argparse
import json
from pathlib import Path
import tempfile
import time

import cloudViewer as cv
import numpy as np
from cloudViewer._aicore_examples import _save_result

if __package__ in (None, ""):
    from image_visualization import result_summary
    from visualize_results import show_result as visualize_result
else:
    from .image_visualization import result_summary
    from .visualize_results import show_result as visualize_result


def parser_for(task, description):
    parser = argparse.ArgumentParser(description=f"{task}: {description}")
    parser.add_argument("--recipe", help="Exact native recipe ID; see --list")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--input",
                        dest="inputs",
                        action="append",
                        help="Local input; repeat for images or ordered views")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--data-root", default="")
    parser.add_argument("--output-dir", help="Export results to this directory")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--visualize", action="store_true", default=None)
    display.add_argument("--no-visualize",
                         dest="visualize",
                         action="store_false",
                         help="Run without opening viewer windows")
    parser.add_argument("--save-preview",
                        action="store_true",
                        help="Save PNG/PLY previews without opening windows")
    return parser


def select_recipe(parser, args, task):
    recipes = [r for r in cv.aicore.example_catalog() if r["task"] == task]
    if args.list:
        print(json.dumps(recipes, indent=2))
        return None
    if args.recipe:
        matches = [r for r in recipes if r["id"] == args.recipe]
        if not matches:
            parser.error("Recipe does not belong to " + task +
                         "; inspect --list")
    else:
        matches = [r for r in recipes if r["default"]]
        if not matches:
            parser.error("No small default; select an explicit --recipe")
    if not cv.aicore.is_device_available(args.device):
        parser.error("AICore device is unavailable: " + args.device)
    if args.visualize is None:
        args.visualize = not (args.output_dir or args.save_preview)
    args.started = time.perf_counter()
    return matches[0]


def input_paths(args, recipe):
    """Resolve only sample assets; callers visibly prepare each model role."""
    if args.inputs is not None:
        paths = [str(Path(p).resolve()) for p in args.inputs]
        if not paths or any(not Path(p).is_file() for p in paths):
            raise ValueError("Every --input must be an existing file")
        return paths
    cache, paths = {}, []
    for item in recipe["inputs"]:
        if item["asset"] not in cache:
            cache[item["asset"]] = cv.aicore.prepare_sample(
                item["asset"], args.data_root)
        relative = Path(item["path"])
        matches = [
            p for p in cache[item["asset"]]
            if Path(p).parts[-len(relative.parts):] == relative.parts
        ]
        if len(matches) != 1:
            raise ValueError("Sample member is not unique: " + item["path"])
        paths.append(matches[0])
    return paths


def read_image(path, *, background=None):
    """Decode through the public I/O API, including older installed wheels."""
    image = np.asarray(cv.io.read_image(str(path)))
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Example image must decode as nonempty uint8: " +
                         str(path))
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Example image must decode as RGB or RGBA")
    if background is not None and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        image = np.rint(image[:, :, :3] * alpha + background * (1 - alpha))
    return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)


def show_result(args, recipe, result, paths, images=(),
                **visualization_options):
    """Display by default; write predictions only after an export request."""
    if isinstance(result, dict) and "class_names" in recipe:
        result = dict(result, class_names=recipe["class_names"])
    directory = None
    outputs = []
    if args.output_dir or args.save_preview:
        if not hasattr(args, "run_root"):
            root = Path(args.output_dir or "aicore-results")
            root.mkdir(parents=True, exist_ok=True)
            args.run_root = Path(tempfile.mkdtemp(prefix="run-", dir=root))
            args.receipts = []
        directory = args.run_root / str(len(args.receipts))
        outputs = _save_result(result, directory)
    row = dict(
        task=recipe["task"],
        recipe=recipe["id"],
        status="ok",
        input_paths=list(paths),
        outputs=outputs,
        timings={"elapsed_ms": (time.perf_counter() - args.started) * 1000})
    if args.save_preview:
        visualize_result(result,
                         images,
                         recipe["id"],
                         output_dir=directory / "preview",
                         **visualization_options)
    if args.visualize:
        visualize_result(result, images, recipe["id"], **visualization_options)
    elif not args.save_preview:
        print(result_summary(result), flush=True)
    if directory is not None:
        args.receipts.append(row)
        report = args.run_root / "report.json"
        report.write_text(json.dumps(args.receipts, indent=2) + "\n",
                          encoding="utf-8")
    print(json.dumps(row, indent=2))
    return directory
