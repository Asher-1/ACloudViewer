# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose text detector, recognizer, optional orientation classifier and layout models."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("ocr", __doc__)
    parser.add_argument("--layout-model")
    parser.add_argument("--classifier-model")
    parser.add_argument("--maximum-side", type=int)
    parser.add_argument("--limit-type", type=int)
    parser.add_argument("--recognition-batch", type=int, default=0)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "ocr")
    if recipe is None:
        return 0
    models = recipe["models"]
    detector = cv.aicore.prepare_model(models["detector_path"], args.data_root)
    recognizer = cv.aicore.prepare_model(models["recognizer_path"],
                                         args.data_root)
    layout_id = args.layout_model or models.get("layout_path")
    classifier_id = args.classifier_model or models.get("classifier_path")
    layout = cv.aicore.prepare_model(layout_id,
                                     args.data_root) if layout_id else ""
    classifier = cv.aicore.prepare_model(
        classifier_id, args.data_root) if classifier_id else ""
    options = recipe.get("options", {})
    maximum_side = args.maximum_side if args.maximum_side is not None else options.get(
        "maximum_side", 0)
    limit_type = args.limit_type if args.limit_type is not None else options.get(
        "limit_type", 0)
    paths = input_paths(args, recipe)
    with cv.aicore.OcrSession(
            detector,
            recognizer,
            device=args.device,
            threads=args.threads,
            layout_path=layout,
            classifier_path=classifier,
            maximum_side=maximum_side,
            limit_type=limit_type,
            recognition_batch=args.recognition_batch) as session:
        for path in paths:
            image = read_image(path)
            result = session.infer(image)
            for box in result.boxes:
                print(box.text, box.score, box.quad)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
