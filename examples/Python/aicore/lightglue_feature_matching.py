# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose ALIKED and LightGlue; reuse both sessions for an ordered image sequence."""

import argparse
from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import input_paths
    from visualize_results import show_result
else:
    from ._common import input_paths
    from .visualize_results import show_result


def match_sequence(images,
                   detector_model,
                   matcher_model,
                   output_dir=None,
                   device="auto",
                   data_root="",
                   threads=0,
                   visualize=None):
    if not cv.aicore.is_device_available(device):
        raise ValueError("Unavailable AICore device: " + device)
    if len(images) < 2 or any(not Path(p).is_file() for p in images):
        raise ValueError("Select at least two existing images")
    detector_path = cv.aicore.prepare_model(detector_model, data_root)
    matcher_path = cv.aicore.prepare_model(matcher_model, data_root)
    root = Path(output_dir) if output_dir is not None else None
    if root is not None:
        root.mkdir(parents=True, exist_ok=False)
    if visualize is None:
        visualize = root is None
    outputs = []
    with cv.aicore.AlikedSession(detector_path, device=device, threads=threads) as detector, \
            cv.aicore.LightGlueSession(matcher_path, device=device, threads=threads) as matcher:
        previous = None
        previous_image = None
        for index, path in enumerate(images):
            image = np.asarray(cv.io.read_image(str(path)))
            # Normalize decoded grayscale/RGBA to ALIKED's required RGB format.
            if image.ndim == 2:
                image = image[:, :, None]
            if image.shape[-1] == 1:
                image = np.repeat(image, 3, axis=-1)
            image = np.ascontiguousarray(image[:, :, :3])
            features = detector.extract(image)
            if previous is not None:
                result = matcher.match(previous, features)
                if root is not None:
                    target = root / f"{index - 1:06d}-{index:06d}.npz"
                    np.savez_compressed(target,
                                        keypoints0=previous.keypoints,
                                        keypoints1=features.keypoints,
                                        matches=result.indices,
                                        scores=result.scores)
                    outputs.append(str(target))
                if visualize:
                    show_result(dict(keypoints0=previous.keypoints,
                                     keypoints1=features.keypoints,
                                     indices=result.indices),
                                [previous_image, image],
                                title=f"Matching views {index} and {index + 1}")
            previous = features
            previous_image = image
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*")
    parser.add_argument("--detector-model", help="Native ALIKED asset ID")
    parser.add_argument("--matcher-model",
                        help="Compatible native LightGlue asset ID")
    parser.add_argument("--output-dir")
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
                  if r["task"] == "lightglue" and r["default"] and
                  "detector" in r["models"])
    args.inputs = args.images or None
    paths = input_paths(args, recipe)
    print("\n".join(
        match_sequence(paths, args.detector_model or
                       recipe["models"]["detector"], args.matcher_model or
                       recipe["models"]["model_path"], args.output_dir,
                       args.device, args.data_root, args.threads,
                       args.visualize)))


if __name__ == "__main__":
    main()
