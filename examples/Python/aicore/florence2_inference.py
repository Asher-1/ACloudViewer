# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Florence captioning, grounding, OCR and region tasks. Task tokens depend on the model."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("florence2", __doc__)
    parser.add_argument("--task", help="For example <CAPTION>, <OD>, <OCR>")
    parser.add_argument("--text", default="")
    parser.add_argument("--maximum-tokens", type=int, default=1024)
    parser.add_argument("--beams", type=int, default=3)
    parser.add_argument("--region", type=json.loads, default=[])
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "florence2")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    with cv.aicore.VisionLanguageSession(model_path,
                                         device=args.device,
                                         threads=args.threads) as session:
        for path in paths:
            image = read_image(path)
            result = session.infer(image,
                                   task=args.task or
                                   recipe["call"].get("task", "<CAPTION>"),
                                   text=args.text,
                                   maximum_tokens=args.maximum_tokens,
                                   beams=args.beams,
                                   region=args.region)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
