# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose detection, vision and language weights for region retrieval and grounding."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("vlx_seek", __doc__)
    parser.add_argument("--task")
    parser.add_argument("--text")
    parser.add_argument("--language", default="en")
    parser.add_argument("--boxes", type=json.loads, default=[])
    parser.add_argument("--targets", type=json.loads, default=[])
    parser.add_argument("--maximum-tokens", type=int, default=2048)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "vlx_seek")
    if recipe is None:
        return 0
    models = recipe["models"]
    detector = cv.aicore.prepare_model(models["detector_path"], args.data_root)
    vision = cv.aicore.prepare_model(models["vision_path"], args.data_root)
    llm = cv.aicore.prepare_model(models["llm_path"], args.data_root)
    paths = input_paths(args, recipe)
    with cv.aicore.VlxSeekSession(
            detector,
            vision,
            llm,
            device=args.device,
            threads=args.threads,
            maximum_tokens=args.maximum_tokens) as session:
        for path in paths:
            image = read_image(path)
            result = session.infer(image,
                                   task=args.task or recipe["call"]["task"],
                                   text=args.text if args.text is not None else
                                   recipe["call"].get("text", ""),
                                   language=args.language,
                                   boxes=args.boxes,
                                   targets=args.targets)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
