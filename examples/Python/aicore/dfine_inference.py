# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""D-FINE detection/segmentation and RiO oriented boxes. Select a matching native recipe."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("dfine", __doc__)
    parser.add_argument("--threshold", type=float, default=0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--class-ids", type=json.loads, default=[])
    parser.add_argument("--iou-threshold", type=float, default=0)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "dfine")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    with cv.aicore.DfineSession(model_path,
                                device=args.device,
                                threads=args.threads) as session:
        session.set_class_filter(args.class_ids)
        session.set_iou_threshold(args.iou_threshold)
        for path in paths:
            image = read_image(path)
            if recipe["method"] == "detect_oriented":
                result = session.detect_oriented(
                    image,
                    threshold=args.threshold,
                    top_k=args.top_k,
                    class_ids=args.class_ids,
                    iou_threshold=args.iou_threshold)
            else:
                result = session.detect(image,
                                        threshold=args.threshold,
                                        top_k=args.top_k)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
