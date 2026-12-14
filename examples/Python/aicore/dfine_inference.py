# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""D-FINE detection, RiO boxes, pose, lanes, classification and Chinese-CLIP."""

import argparse
import json
from pathlib import Path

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
    parser.add_argument(
        "--person-box",
        type=json.loads,
        help="Standalone pose box [x1,y1,x2,y2] in source pixels")
    parser.add_argument("--labels",
                        type=json.loads,
                        help="Ordered Chinese-CLIP class labels as a JSON list")
    parser.add_argument("--text", help="UTF-8 text for the CLIP text encoder")
    parser.add_argument("--normalized",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Normalize a CLIP embedding")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "dfine")
    if recipe is None:
        return 0
    models = recipe["models"]
    method = recipe["method"]
    if args.labels is not None and (method != "classify" or
                                    "text_model_path" not in models):
        parser.error("--labels requires a Chinese-CLIP classifier recipe")
    if "bundle" in models:
        bundle = {
            role: cv.aicore.prepare_model(model, args.data_root)
            for role, model in models["bundle"].items()
        }
        if len({str(Path(path).parent) for path in bundle.values()}) != 1:
            raise ValueError("Pose models must share their native directory")
        models = {"model_path": bundle["detector"]}
    else:
        models = {
            role: cv.aicore.prepare_model(model, args.data_root)
            for role, model in models.items()
        }
    paths = input_paths(args, recipe)
    call = dict(recipe.get("call", {}))
    if method in ("detect", "detect_oriented", "detect_pose"):
        call.update(threshold=args.threshold, top_k=args.top_k)
    elif method == "pose" and args.person_box is not None:
        call["person_box"] = args.person_box
    elif method in ("encode_image", "encode_text"):
        call["normalized"] = args.normalized
        if method == "encode_text" and args.text is not None:
            call["text"] = args.text
    options = dict(recipe.get("options", {}), threads=args.threads)
    with cv.aicore.DfineSession(**models, device=args.device,
                                **options) as session:
        if method in ("detect", "detect_oriented", "detect_pose"):
            session.set_class_filter(args.class_ids)
            session.set_iou_threshold(args.iou_threshold)
        if method == "detect_oriented":
            call.update(class_ids=args.class_ids,
                        iou_threshold=args.iou_threshold)
        labels = call.pop("labels", None)
        if args.labels is not None:
            labels = args.labels
        if labels is not None:
            session.set_classes(labels)
        if method == "encode_text":
            result = session.encode_text(**call)
            show_result(args, recipe, result, [], [])
            return 0
        for path in paths:
            image = read_image(path)
            result = getattr(session, method)(image, **call)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
