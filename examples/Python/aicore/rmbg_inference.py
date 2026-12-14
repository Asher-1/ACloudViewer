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
                         select_recipe, input_paths, read_inputs, show_sequence)
else:
    from ._common import (add_rmbg_options, parser_for, rmbg_options_from_args,
                          select_recipe, input_paths, read_inputs,
                          show_sequence)


def main(argv=None):
    parser = add_rmbg_options(parser_for("rmbg", __doc__))
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "rmbg")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    images, metadata = read_inputs(args, paths)
    results = []
    with cv.aicore.RmbgSession(model_path,
                               device=args.device,
                               threads=args.threads,
                               **rmbg_options_from_args(args)) as session:
        for image in images:
            results.append(session.infer(image))
    directory = show_sequence(args, recipe, results, paths, images, metadata)
    if directory is not None:
        for i, (image, result) in enumerate(zip(images, results)):
            name = 'foreground.png' if len(
                results) == 1 else f'foreground-{i:06}.png'
            rgba = np.dstack((image, result.alpha))
            if not cv.io.write_image(str(directory / name),
                                     cv.geometry.Image(rgba)):
                raise RuntimeError("Cannot write RGBA foreground")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
