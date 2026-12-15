# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Ground text or propose UPN boxes with coarse/fine learned prompts."""

import json

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("grounding", __doc__)
    parser.add_argument("--text")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--box-threshold",
                        type=float,
                        help="Text grounding box threshold (default: 0.3)")
    parser.add_argument("--text-threshold",
                        type=float,
                        help="Text grounding token threshold (default: 0.25)")
    parser.add_argument("--exemplars", type=json.loads, default=[])
    parser.add_argument('--score-threshold',
                        type=float,
                        help='UPN score threshold (native default: 0.45)')
    parser.add_argument(
        '--iou-threshold',
        type=float,
        help='UPN NMS threshold; zero disables NMS (default: 0.25)')
    parser.add_argument('--sam-model',
                        help='SAM model asset ID for grounded segmentation')
    parser.add_argument('--crop-to-box', action='store_true')
    parser.add_argument('--crop-padding', type=float, default=.2)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "grounding")
    if recipe is None:
        return 0
    proposals = recipe['method'] == 'propose'
    if proposals and (args.sam_model or args.crop_to_box or
                      args.text is not None or args.keywords or
                      args.exemplars or args.box_threshold is not None or
                      args.text_threshold is not None):
        parser.error(
            'UPN proposals use learned prompts, without text, exemplars or SAM')
    if not proposals and (args.score_threshold is not None or
                          args.iou_threshold is not None):
        parser.error(
            '--score-threshold and --iou-threshold require a UPN recipe')
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)

    from contextlib import ExitStack
    with ExitStack() as stack:
        sam = None
        if args.sam_model:
            sam = stack.enter_context(
                cv.aicore.SamSession(cv.aicore.prepare_model(
                    args.sam_model, args.data_root),
                                     device=args.device,
                                     threads=args.threads))
        elif args.crop_to_box:
            parser.error('--crop-to-box requires --sam-model')
        session = stack.enter_context(
            cv.aicore.GroundingSession(model_path,
                                       device=args.device,
                                       threads=args.threads))
        for path in paths:
            image = read_image(path)
            if proposals:
                call = dict(recipe['call'])
                if args.score_threshold is not None:
                    call['score_threshold'] = args.score_threshold
                if args.iou_threshold is not None:
                    call['iou_threshold'] = args.iou_threshold
                result = session.propose(image, **call)
                show_result(args, recipe, result, [path], [image])
                continue
            infer = (lambda image, **kw: session.segment(
                sam,
                image,
                crop_to_box=args.crop_to_box,
                crop_padding_ratio=args.crop_padding,
                **kw)) if sam else session.infer
            result = infer(image,
                           text=args.text or
                           recipe["call"].get("text", "person ."),
                           keywords=args.keywords,
                           box_threshold=(0.3 if args.box_threshold is None else
                                          args.box_threshold),
                           text_threshold=(0.25 if args.text_threshold is None
                                           else args.text_threshold),
                           exemplars=args.exemplars)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
