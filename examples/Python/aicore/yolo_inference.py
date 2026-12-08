# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""YOLO task heads, text/visual prompts and re-identification. The recipe selects the model head."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("yolo", __doc__)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float)
    parser.add_argument("--classes", type=json.loads)
    parser.add_argument("--visual-prompts", type=json.loads)
    parser.add_argument("--fixed-canvas", action="store_true")
    parser.add_argument("--mask-policy", type=int, choices=(0, 1, 2))
    parser.add_argument("--attention-accumulation",
                        choices=("upstream", "f32"),
                        default="upstream")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "yolo")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    if recipe["session"] == "ReidSession":
        with cv.aicore.ReidSession(model_path,
                                   device=args.device,
                                   threads=args.threads) as session:
            for path in paths:
                image = read_image(path)
                result = session.embed(
                    image, boxes=[[0, 0, image.shape[1], image.shape[0]]])
                show_result(args, recipe, result, [path], [image])
        return 0
    text_id = recipe["models"].get("text_model_path")
    text_model = cv.aicore.prepare_model(text_id,
                                         args.data_root) if text_id else ""
    options = recipe.get("options", {})
    with cv.aicore.YoloSession(
            model_path,
            device=args.device,
            threads=args.threads,
            confidence=args.confidence,
            iou=args.iou if args.iou is not None else options.get("iou", 0.7),
            text_model_path=text_model,
            classes=args.classes if args.classes is not None else options.get(
                "classes", []),
            visual_prompts=args.visual_prompts if args.visual_prompts
            is not None else options.get("visual_prompts", []),
            letterbox_auto=False if args.fixed_canvas else options.get(
                "letterbox_auto", True),
            mask_policy=args.mask_policy
            if args.mask_policy is not None else options.get("mask_policy", 0),
            attention_accumulation=args.attention_accumulation) as session:
        for path in paths:
            image = read_image(path)
            if recipe["method"] == "detect":
                result = session.detect(image)
            elif recipe["method"] == "segment":
                result = session.segment(image)
            elif recipe["method"] == "pose":
                result = session.pose(image)
            elif recipe["method"] == "classify":
                result = session.classify(image)
            elif recipe["method"] == "detect_oriented":
                result = session.detect_oriented(image)
            elif recipe["method"] == "depth":
                result = session.depth(image)
            elif recipe["method"] == "semantic":
                result = session.semantic(image)
            else:
                raise ValueError("Unsupported YOLO head: " + recipe["method"])
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
