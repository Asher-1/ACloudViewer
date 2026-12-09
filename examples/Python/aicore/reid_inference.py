# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Embed original-image xyxy crops for re-identification; output rows correspond to boxes."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("reid", __doc__)
    parser.add_argument("--boxes",
                        type=json.loads,
                        help="Pixel xyxy boxes; default whole image")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "reid")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    with cv.aicore.ReidSession(model_path,
                               device=args.device,
                               threads=args.threads) as session:
        for path in paths:
            image = read_image(path)
            result = session.embed(
                image,
                boxes=args.boxes if args.boxes is not None else
                [[0, 0, image.shape[1], image.shape[0]]])
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
