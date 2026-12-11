# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Remove image backgrounds; export alpha and RGBA using the wheel image type."""

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import (add_rmbg_options, parser_for, rmbg_options_from_args,
                         select_recipe, input_paths, read_image, show_result)
else:
    from ._common import (add_rmbg_options, parser_for, rmbg_options_from_args,
                          select_recipe, input_paths, read_image, show_result)


def main(argv=None):
    parser = add_rmbg_options(parser_for("rmbg", __doc__))
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "rmbg")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    with cv.aicore.RmbgSession(model_path,
                               device=args.device,
                               threads=args.threads,
                               **rmbg_options_from_args(args)) as session:
        for path in paths:
            image = read_image(path)
            result = session.infer(image)
            directory = show_result(args, recipe, result, [path], [image])
            if directory is not None:
                alpha = result.alpha  # Owned uint8 (H,W), already in [0,255].
                rgba = np.dstack((image, alpha))
                if not cv.io.write_image(str(directory / "foreground.png"),
                                         cv.geometry.Image(rgba)):
                    raise RuntimeError("Cannot write RGBA foreground")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
