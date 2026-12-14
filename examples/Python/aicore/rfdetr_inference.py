# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""RF-DETR object detection with explicit score and maximum-detection controls."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_inputs, show_sequence
else:
    from ._common import parser_for, select_recipe, input_paths, read_inputs, show_sequence


def main(argv=None):
    parser = parser_for("rfdetr", __doc__)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=300)
    parser.add_argument("--class-id",
                        type=int,
                        action="append",
                        default=[],
                        help="Keep only this class ID; repeatable")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "rfdetr")
    if recipe is None:
        return 0
    if any(class_id < 0 or class_id > 0xFFFFFFFF for class_id in args.class_id):
        parser.error("--class-id must be in the uint32 range")
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    images, metadata = read_inputs(args, paths)
    results = []
    with cv.aicore.RfdetrSession(model_path,
                                 device=args.device,
                                 threads=args.threads,
                                 class_ids=args.class_id) as session:
        for image in images:
            result = session.detect(image,
                                    threshold=args.threshold,
                                    top_k=args.top_k)
            results.append(result)
    show_sequence(args, recipe, results, paths, images, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
