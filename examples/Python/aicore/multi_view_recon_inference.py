# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Reconstruct an ordered set of views with the native multi-view model."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("multi_view_recon", __doc__)
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--resize-mode",
                        choices=("balanced", "max_size", "square"),
                        default="balanced")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "multi_view_recon")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    images = [read_image(path) for path in paths]
    with cv.aicore.MultiViewReconSession(
            model_path,
            device=args.device,
            threads=args.threads,
            image_size=args.image_size,
            resize_mode=args.resize_mode) as session:
        result = session.infer(images)
    show_result(args, recipe, result, paths, images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
