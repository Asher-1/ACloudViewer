# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""SAM segmentation and tracking: text, points, boxes, masks, instance refinement and propagation."""

import json

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result


def main(argv=None):
    parser = parser_for("sam3", __doc__)
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument(
        "--original-sam-input-height",
        type=int,
        default=684,
        help="Original SAM affine canvas height (1..1024); 682 matches "
        "YOLOv5-MobileSAM. Nondefault values require an original SAM model.")
    parser.add_argument("--sam2-profile",
                        type=int,
                        choices=(0, 1, 2),
                        default=0)
    parser.add_argument("--text", default="")
    parser.add_argument("--points", type=json.loads, default=[])
    parser.add_argument("--negative-points", type=json.loads, default=[])
    parser.add_argument("--boxes", type=json.loads)
    parser.add_argument("--negative-boxes", type=json.loads, default=[])
    parser.add_argument("--multimask", action="store_true")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.1)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--assoc-iou-threshold", type=float, default=0.1)
    parser.add_argument("--hotstart-delay", type=int, default=15)
    parser.add_argument("--max-keep-alive", type=int, default=30)
    parser.add_argument("--recondition-every", type=int, default=16)
    parser.add_argument("--fill-hole-area", type=int, default=16)
    parser.add_argument("--initial-mask",
                        help="uint8 0/255 mask for first tracked frame")
    parser.add_argument("--refine-points",
                        type=json.loads,
                        help="Refine the first prompted instance")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "sam3")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    images, metadata = read_inputs(args, paths)
    results = []
    with cv.aicore.SamSession(
            model_path,
            device=args.device,
            threads=args.threads,
            image_size=args.image_size,
            original_sam_input_height=args.original_sam_input_height,
            sam2_profile=args.sam2_profile,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
            assoc_iou_threshold=args.assoc_iou_threshold,
            hotstart_delay=args.hotstart_delay,
            max_keep_alive=args.max_keep_alive,
            recondition_every=args.recondition_every,
            fill_hole_area=args.fill_hole_area) as session:
        for index, image in enumerate(images):
            boxes = args.boxes
            if boxes is None:
                relative = recipe["call"].get("relative_box")
                h, w = image.shape[:2]
                boxes = [[
                    relative[0] * w, relative[1] * h, relative[2] *
                    w, relative[3] * h
                ]] if relative else []
                if args.text or args.points:
                    boxes = []
            if args.track:
                result = session.track(image,
                                       text=args.text,
                                       propagate=index > 0)
                if index == 0:
                    instance = None
                    if args.initial_mask:
                        mask = np.ascontiguousarray(
                            np.asarray(cv.io.read_image(
                                args.initial_mask)).squeeze())
                        instance = session.add_instance_from_mask(mask)
                        # The mask seeds tracking; this API returns an ID,
                        # not a new prediction. Propagate on the next frame.
                        result = dict(
                            alpha=mask,
                            instance_id=instance,
                            tracker_frame_index=session.tracker_frame_index)
                    elif args.points or boxes:
                        instance = session.add_instance(
                            args.points,
                            negative_points=args.negative_points,
                            box=boxes[0] if boxes else [])
                        result = session.segment_tracked_frame(
                            positive_points=args.points,
                            negative_points=args.negative_points,
                            box=boxes[0] if boxes else [],
                            multimask=args.multimask)
                    if args.refine_points is not None:
                        if instance is None:
                            raise ValueError(
                                "Refinement requires an initial prompted instance"
                            )
                        session.refine_instance(
                            instance,
                            args.refine_points,
                            negative_points=args.negative_points)
                        result = session.segment_tracked_frame(
                            positive_points=args.refine_points,
                            negative_points=args.negative_points,
                            multimask=args.multimask)
            else:
                if args.initial_mask or args.refine_points is not None:
                    parser.error(
                        "Mask initialization and instance refinement require --track"
                    )
                result = session.segment(image,
                                         text=args.text,
                                         positive_points=args.points,
                                         negative_points=args.negative_points,
                                         boxes=boxes,
                                         negative_boxes=args.negative_boxes,
                                         multimask=args.multimask,
                                         score_threshold=args.score_threshold,
                                         nms_threshold=args.nms_threshold)
            results.append(result)
        if args.track:
            session.reset_tracker()
    if results:
        show_sequence(args, recipe, results, paths, images, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
