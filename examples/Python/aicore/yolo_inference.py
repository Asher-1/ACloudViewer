# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""YOLO task heads, text/visual prompts and re-identification. The recipe selects the model head."""

import json
from contextlib import ExitStack

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_inputs, show_sequence
else:
    from ._common import parser_for, select_recipe, input_paths, read_inputs, show_sequence


def main(argv=None):
    parser = parser_for("yolo", __doc__)
    parser.add_argument("--task",
                        dest="mode",
                        help="Alias for --mode: detect, seg, pose, cls, obb, "
                        "depth, semantic, reid, world, yoloe-text, ...")
    parser.add_argument("--confidence", type=float)
    parser.add_argument(
        '--track',
        action='store_true',
        help='Associate video detections with the shared native tracker')
    parser.add_argument('--tracker', default='tracktrack')
    parser.add_argument('--tracker-config',
                        help='Native tracker YAML configuration')
    parser.add_argument("--iou", type=float)
    parser.add_argument("--classes", type=json.loads)
    parser.add_argument("--visual-prompts", type=json.loads)
    parser.add_argument(
        "--visual-prompt-classes",
        type=json.loads,
        help="JSON class IDs for visual boxes; equal IDs share a union mask")
    parser.add_argument("--fixed-canvas", action="store_true")
    parser.add_argument("--mask-policy", type=int, choices=(0, 1, 2))
    parser.add_argument("--attention-accumulation",
                        choices=("upstream", "f32"),
                        default="upstream")
    parser.add_argument("--top-k",
                        type=int,
                        default=0,
                        help="Maximum detections; 0 uses the native default")
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        default=(0, 0),
        metavar=("WIDTH", "HEIGHT"),
        help="Model-supported inference canvas; 0 0 preserves model metadata")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "yolo")
    if recipe is None:
        return 0
    if args.track and recipe['method'] not in ('detect', 'segment', 'pose',
                                               'detect_oriented'):
        parser.error(
            '--track requires a detection, segmentation, pose or OBB head')
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    images, metadata = read_inputs(args, paths)
    results = []
    if recipe["session"] == "ReidSession":
        with cv.aicore.ReidSession(model_path,
                                   device=args.device,
                                   threads=args.threads) as session:
            for image in images:
                result = session.embed(
                    image, boxes=[[0, 0, image.shape[1], image.shape[0]]])
                results.append(result)
        show_sequence(args, recipe, results, paths, images, metadata)
        return 0
    text_id = recipe["models"].get("text_model_path")
    text_model = cv.aicore.prepare_model(text_id,
                                         args.data_root) if text_id else ""
    options = recipe.get("options", {})
    with ExitStack() as stack:
        tracker = None
        if args.track:
            config = (cv.aicore.TrackingConfig.from_yaml(args.tracker_config)
                      if args.tracker_config else cv.aicore.TrackingConfig(
                          args.tracker))
            tracker = stack.enter_context(cv.aicore.TrackingSession(config))
        session = stack.enter_context(
            cv.aicore.YoloSession(
                model_path,
                device=args.device,
                threads=args.threads,
                confidence=args.confidence if args.confidence is not None else
                options.get("confidence", 0.25),
                iou=args.iou if args.iou is not None else options.get(
                    "iou", 0.7),
                text_model_path=text_model,
                classes=args.classes
                if args.classes is not None else options.get("classes", []),
                visual_prompts=args.visual_prompts if args.visual_prompts
                is not None else options.get("visual_prompts", []),
                visual_prompt_classes=args.visual_prompt_classes
                if args.visual_prompt_classes is not None else options.get(
                    "visual_prompt_classes", []),
                letterbox_auto=False if args.fixed_canvas else options.get(
                    "letterbox_auto", True),
                mask_policy=args.mask_policy if args.mask_policy is not None
                else options.get("mask_policy", 0),
                attention_accumulation=args.attention_accumulation,
                top_k=args.top_k,
                input_size=args.input_size))
        for frame, image in enumerate(images):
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
            if tracker is not None:
                detections = []
                if recipe['method'] == 'detect_oriented':
                    for index, box in enumerate(result.boxes):
                        detections.append([
                            box.cx, box.cy, box.w, box.h, box.angle, box.score,
                            box.class_id, index
                        ])
                else:
                    for index, box in enumerate(result.detections):
                        detections.append([(box.x1 + box.x2) / 2,
                                           (box.y1 + box.y2) / 2,
                                           box.x2 - box.x1, box.y2 - box.y1,
                                           -10, box.score, box.class_id, index])
                tracks = tracker.update(
                    np.asarray(detections, dtype=float).reshape(-1, 8),
                    image=image,
                    source_id=int(metadata['source_frame_indices'][frame]))
                result = dict(prediction=result, tracks=tracks.boxes)
            results.append(result)
    if results:
        show_sequence(args, recipe, results, paths, images, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
