# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose VLM, projector and optional pixel decoder for multimodal perception."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("wevisone", __doc__)
    parser.add_argument("--task")
    parser.add_argument("--query")
    parser.add_argument("--boxes", type=json.loads, default=[])
    parser.add_argument("--maximum-tokens", type=int, default=4096)
    parser.add_argument("--no-decode-masks", action="store_true")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "wevisone")
    if recipe is None:
        return 0
    models = recipe["models"]
    vlm = cv.aicore.prepare_model(models["vlm_path"], args.data_root)
    projector = cv.aicore.prepare_model(models["projector_path"],
                                        args.data_root)
    decoder = (cv.aicore.prepare_model(models["decoder_path"], args.data_root)
               if not args.no_decode_masks and "decoder_path" in models else "")
    paths = input_paths(args, recipe)
    images = [read_image(path) for path in paths]
    with cv.aicore.WeVisOneSession(
            vlm,
            projector,
            decoder_path=decoder,
            device=args.device,
            threads=args.threads,
            maximum_tokens=args.maximum_tokens,
            decode_masks=not args.no_decode_masks) as session:
        results = session.infer(images,
                                task=args.task or recipe["call"]["task"],
                                query=args.query if args.query is not None else
                                recipe["call"].get("query", ""),
                                boxes=args.boxes)
    for index, result in enumerate(results):
        show_result(args, recipe, result, paths[index:index + 1],
                    images[index:index + 1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
