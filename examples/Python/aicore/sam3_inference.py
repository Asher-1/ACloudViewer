# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""SAM segmentation, exemplar counting and tracking: text, points, boxes, masks, instance refinement and propagation."""

import json
from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from image_visualization import export_sam3_archive, video_sha256
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from .image_visualization import export_sam3_archive, video_sha256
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
    parser.add_argument("--text", default=None)
    parser.add_argument("--points", type=json.loads, default=[])
    parser.add_argument("--negative-points", type=json.loads, default=[])
    parser.add_argument("--boxes", type=json.loads)
    parser.add_argument("--negative-boxes", type=json.loads, default=[])
    parser.add_argument("--multimask", action="store_true")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.1)
    parser.add_argument("--count",
                        action="store_true",
                        help="Count objects using GeCo rectangle exemplars")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--interactive", action="store_true")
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
    parser.add_argument('--amg', action='store_true')
    parser.add_argument('--points-per-side', type=int, default=0)
    parser.add_argument('--pred-iou-threshold', type=float, default=-1.)
    parser.add_argument('--stability-threshold', type=float, default=-1.)
    parser.add_argument('--min-region-area', type=int, default=-1)
    parser.add_argument(
        '--crop-padding',
        type=float,
        help='Use the first box as a crop, with this padding ratio')
    args = parser.parse_args(argv)
    if args.interactive and (args.visualize is False or args.track or
                             args.save_preview):
        parser.error(
            '--interactive requires visualization and no tracking or preview export'
        )
    if args.interactive and args.crop_padding is not None:
        parser.error(
            '--interactive uses full-image canvas prompts, not --crop-padding')
    recipe = select_recipe(parser, args, "sam3")
    if recipe is None:
        return 0
    counting = args.count or recipe["method"] == "count"
    if counting and (args.track or args.amg or args.interactive or
                     args.crop_padding is not None or args.points or
                     args.negative_points or args.negative_boxes or args.text or
                     args.multimask or args.initial_mask or
                     args.refine_points is not None):
        parser.error("GeCo counting accepts only rectangle exemplars")
    if args.text is None:
        overridden = (args.points or args.negative_points or
                      args.boxes is not None or args.negative_boxes or
                      args.amg or args.initial_mask)
        args.text = '' if overridden else recipe['call'].get('text', '')
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    archive_hash = None
    if args.track and (args.output_dir or args.save_preview):
        if len(paths) != 1 or Path(
                paths[0]).suffix.lower() not in ('.mp4', '.avi', '.mov', '.mkv',
                                                 '.webm') or (args.stride or
                                                              1) != 1:
            parser.error(
                'Tracking archive export requires one video and stride 1')
        archive_hash = video_sha256(paths[0])
    images, metadata = read_inputs(args, paths)
    if args.interactive and len(images) != 1:
        parser.error('--interactive requires a single image')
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
        device = session.device
        if args.interactive:
            if __package__ in (None, ''):
                from visualize_results import ResultWindow
                from image_visualization import overlay_image, image_panels
            else:
                from .visualize_results import ResultWindow
                from .image_visualization import overlay_image, image_panels
            image = images[0]
            # Segment reuses the native image/neck cache for this same image.
            session.encode(image, pvs_only=not bool(args.text))

            prompt = dict(text=args.text,
                          negative_boxes=args.negative_boxes,
                          nms=args.nms_threshold)

            def configure(mode, text, nms, negative_boxes):
                prompt.update(
                    text=text if mode in ('Text', 'Exemplar') else '',
                    negative_boxes=negative_boxes if mode == 'Exemplar' else [],
                    nms=nms)

            def segment(positive, negative, boxes, multimask, threshold):
                session.set_score_threshold(threshold)
                if not (positive or negative or boxes or prompt['text']):
                    return {}
                return session.segment(image,
                                       text=prompt['text'],
                                       positive_points=positive,
                                       negative_points=negative,
                                       boxes=boxes,
                                       negative_boxes=prompt['negative_boxes'],
                                       multimask=multimask,
                                       score_threshold=threshold,
                                       nms_threshold=prompt['nms'])

            def amg():
                return session.generate_masks(
                    image,
                    points_per_side=args.points_per_side,
                    pred_iou_threshold=args.pred_iou_threshold,
                    stability_threshold=args.stability_threshold,
                    min_region_area=args.min_region_area)

            boxes = args.boxes or []
            result = (amg() if args.amg else
                      segment(args.points, args.negative_points, boxes,
                              args.multimask, args.score_threshold))
            panels = [('Input 1', image),
                      *((name, panel)
                        for name, panel in image_panels(result, [image])
                        if name != 'overlay'),
                      ('overlay', overlay_image(result, image))]
            window = ResultWindow('Interactive SAM', [],
                                  panels, [], [], {},
                                  image_result=(result, image),
                                  source_result=result,
                                  interactive_prompt=dict(
                                      image=image,
                                      configure=configure,
                                      text=args.text,
                                      nms_threshold=args.nms_threshold,
                                      negative_boxes=args.negative_boxes,
                                      segment=segment,
                                      amg=amg,
                                      positive_points=args.points,
                                      negative_points=args.negative_points,
                                      boxes=boxes,
                                      multimask=args.multimask,
                                      score_threshold=args.score_threshold))
            window.select_view('overlay', len(panels) - 1)
            window.run()
            return 0
        for index, image in enumerate(images):
            boxes = args.boxes
            if boxes is None and counting:
                boxes = recipe["call"].get("boxes", [])
            if boxes is None:
                relative = recipe["call"].get("relative_box")
                h, w = image.shape[:2]
                boxes = [[
                    relative[0] * w, relative[1] * h, relative[2] *
                    w, relative[3] * h
                ]] if relative else []
                if args.text or args.points:
                    boxes = []
            if counting:
                if not boxes:
                    parser.error("GeCo counting requires --boxes exemplars")
                result = session.count(image, boxes=boxes)
            elif args.amg:
                if args.track or args.crop_padding is not None:
                    parser.error(
                        '--amg cannot be combined with tracking or crop')
                result = session.generate_masks(
                    image,
                    points_per_side=args.points_per_side,
                    pred_iou_threshold=args.pred_iou_threshold,
                    stability_threshold=args.stability_threshold,
                    min_region_area=args.min_region_area)
            elif args.crop_padding is not None:
                if not boxes or args.track:
                    parser.error(
                        '--crop-padding requires a box and no tracking')
                result = session.segment_crop(
                    image,
                    boxes[0],
                    positive_points=args.points,
                    negative_points=args.negative_points,
                    multimask=args.multimask,
                    padding_ratio=args.crop_padding)
            elif args.track:
                result = session.track(image,
                                       text=args.text,
                                       propagate=session.visual_only or
                                       not bool(args.text))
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
        export = (lambda directory: export_sam3_archive(
            directory / 'tracking', results, paths[0], metadata, model_path,
            device, archive_hash)) if archive_hash else None
        show_sequence(args,
                      recipe,
                      results,
                      paths,
                      images,
                      metadata,
                      export=export)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
