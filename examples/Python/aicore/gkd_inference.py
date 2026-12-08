# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Prompted keypoint detection with optional support-image points and visibility."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("gkd", __doc__)
    parser.add_argument("--prompts", type=json.loads)
    parser.add_argument("--boxes", type=json.loads, default=[])
    parser.add_argument("--support-image")
    parser.add_argument("--support-points", type=json.loads, default=[])
    parser.add_argument("--support-visibility", type=json.loads, default=[])
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "gkd")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    support = read_image(args.support_image) if args.support_image else None
    with cv.aicore.GkdSession(model_path,
                              device=args.device,
                              threads=args.threads) as session:
        for path in paths:
            image = read_image(path)
            result = session.detect(
                image,
                prompts=args.prompts if args.prompts is not None else
                recipe["call"].get("prompts", []),
                boxes=args.boxes,
                support_image=support,
                support_points=args.support_points,
                support_visibility=args.support_visibility)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
