# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose VLM, projector and optional pixel decoder for multimodal perception."""

import argparse
import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("wevisone", __doc__)
    parser.add_argument("--task",
                        dest="mode",
                        help="Native perception task; see --list-modes")
    parser.add_argument("--query")
    parser.add_argument("--boxes", type=json.loads)
    parser.add_argument("--maximum-tokens", type=int, default=4096)
    parser.add_argument(
        "--mkl-log-lib",
        default="",
        help="Optional libtorch_cpu.so for exact float-log parity")
    parser.add_argument("--decode-masks",
                        action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Default: decode for segmentation/matting")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "wevisone")
    if recipe is None:
        return 0
    models = recipe["models"]
    decode_masks = args.decode_masks if args.decode_masks is not None else (
        recipe["call"]["task"] in ("segmentation", "matting"))
    vlm = cv.aicore.prepare_model(models["vlm_path"], args.data_root)
    projector = cv.aicore.prepare_model(models["projector_path"],
                                        args.data_root)
    decoder = (cv.aicore.prepare_model(models["decoder_path"], args.data_root)
               if decode_masks and "decoder_path" in models else "")
    paths = input_paths(args, recipe)
    images = [read_image(path) for path in paths]
    with cv.aicore.WeVisOneSession(vlm,
                                   projector,
                                   decoder_path=decoder,
                                   device=args.device,
                                   threads=args.threads,
                                   maximum_tokens=args.maximum_tokens,
                                   decode_masks=decode_masks,
                                   mkl_log_lib=args.mkl_log_lib) as session:
        results = session.infer(images,
                                task=recipe["call"]["task"],
                                query=args.query if args.query is not None else
                                recipe["call"].get("query", ""),
                                boxes=args.boxes if args.boxes is not None else
                                recipe["call"].get("boxes", []))
    for index, result in enumerate(results):
        show_result(args, recipe, result, paths[index:index + 1],
                    images[index:index + 1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
