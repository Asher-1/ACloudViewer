# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Extract keypoints and descriptors; reuse one ALIKED session for many images."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("aliked", __doc__)
    parser.add_argument("--maximum-keypoints", type=int, default=1024)
    parser.add_argument("--resize-long-edge", type=int, default=1024)
    parser.add_argument("--detection-threshold", type=float, default=0.2)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "aliked")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    with cv.aicore.AlikedSession(
            model_path,
            device=args.device,
            threads=args.threads,
            maximum_keypoints=args.maximum_keypoints,
            resize_long_edge=args.resize_long_edge,
            detection_threshold=args.detection_threshold) as session:
        for path in paths:
            image = read_image(path)
            result = session.extract(image)
            show_result(args, recipe, result, [path], [image])
            print("keypoints:", result.keypoints.shape, "descriptors:",
                  result.descriptors.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
