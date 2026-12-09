# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Calibrate a camera from float32 CHW RGB in [0,1]; save rays and tangent predictions."""

from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("anycalib", __doc__)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "anycalib")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    with cv.aicore.AnyCalibSession(model_path,
                                   device=args.device,
                                   threads=args.threads) as session:
        for path in paths:
            if Path(path).suffix == ".npz":
                with np.load(path, allow_pickle=False) as reference:
                    chw = np.ascontiguousarray(reference["image"][0],
                                               dtype=np.float32)
            else:
                image = read_image(path)
                if image.shape[:2] != (322, 322):
                    raise ValueError(
                        "AnyCalib example requires a 322x322 RGB image")
                chw = np.ascontiguousarray(image.transpose(2, 0, 1),
                                           dtype=np.float32) / 255
            result = session.run(chw)
            image = np.ascontiguousarray(np.clip(
                chw.transpose(1, 2, 0) * 255, 0, 255),
                                         dtype=np.uint8)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
