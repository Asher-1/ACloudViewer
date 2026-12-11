# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Display foregrounds with one persistent RMBG session; optionally export PNGs."""

import argparse
from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import (add_rmbg_options, input_paths, rmbg_options_from_args)
    from visualize_results import show_result
else:
    from ._common import (add_rmbg_options, input_paths, rmbg_options_from_args)
    from .visualize_results import show_result


def remove_background(model,
                      images,
                      output_dir=None,
                      device="auto",
                      data_root=None,
                      threads=0,
                      visualize=None,
                      session_options=None):
    if not cv.aicore.is_device_available(device):
        raise ValueError("Unavailable AICore device: " + device)
    paths = [Path(p) for p in images]
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("Select existing input images")
    weights = cv.aicore.prepare_model(
        model, "" if data_root is None else str(data_root))
    root = Path(output_dir) if output_dir is not None else None
    if root is not None:
        root.mkdir(parents=True, exist_ok=False)
    if visualize is None:
        visualize = root is None
    outputs = []
    with cv.aicore.RmbgSession(weights,
                               device=device,
                               threads=threads,
                               **(session_options or {})) as session:
        for index, path in enumerate(paths):
            rgb = np.asarray(cv.io.read_image(str(path)))
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (
                    3, 4):
                raise ValueError("Expected an RGB/RGBA uint8 image: " +
                                 str(path))
            rgb = np.ascontiguousarray(rgb[:, :, :3])
            result = session.infer(rgb)
            rgba = np.dstack((rgb, result.alpha))
            if root is not None:
                target = root / (f"{index:06d}-" + path.stem + ".png")
                if not cv.io.write_image(str(target), cv.geometry.Image(rgba)):
                    raise RuntimeError("Cannot write " + str(target))
                outputs.append(str(target))
            if visualize:
                show_result(result, [rgb], title=path.name)
    return outputs


def main(argv=None):
    parser = add_rmbg_options(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("images", nargs="*")
    parser.add_argument("--model", help="Native RMBG asset ID")
    parser.add_argument("--output-dir", help="New output directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--threads", type=int, default=0)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--visualize", action="store_true", default=None)
    display.add_argument("--no-visualize",
                         dest="visualize",
                         action="store_false")
    args = parser.parse_args(argv)
    recipe = next(r for r in cv.aicore.example_catalog()
                  if r["task"] == "rmbg" and r["default"])
    args.inputs = args.images or None
    paths = input_paths(args, recipe)
    print("\n".join(
        remove_background(args.model or recipe["models"]["model_path"], paths,
                          args.output_dir, args.device, args.data_root,
                          args.threads, args.visualize,
                          rmbg_options_from_args(args))))


if __name__ == "__main__":
    main()
