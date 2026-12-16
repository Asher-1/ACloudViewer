# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Face detection, analysis or detector plus landmark model; select a matching recipe."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result


def main(argv=None):
    parser = parser_for("facedetect", __doc__)
    parser.add_argument("--minimum-score", type=float, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify',
                       action='store_true',
                       help='Compare two input images')
    modes.add_argument('--embed', action='store_true')
    parser.add_argument('--threshold', type=float, default=0.)
    parser.add_argument('--anti-spoof', action='store_true')
    parser.add_argument('--det-confidence', type=float)
    parser.add_argument('--det-iou', type=float)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "facedetect")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    from contextlib import ExitStack
    with ExitStack() as stack:
        detector = stack.enter_context(
            cv.aicore.FaceSession(model_path,
                                  device=args.device,
                                  threads=args.threads))
        if (args.det_confidence is None) != (args.det_iou is None):
            parser.error(
                '--det-confidence and --det-iou must be provided together')
        if args.det_confidence is not None:
            detector.set_detection_thresholds(args.det_confidence, args.det_iou)
        if args.verify:
            if len(paths) != 2:
                parser.error('--verify requires exactly two input images')
            images = [read_image(path) for path in paths]
            result = detector.verify(*images,
                                     threshold=args.threshold,
                                     anti_spoof=args.anti_spoof,
                                     min_detection_score=args.minimum_score)
            show_result(args, recipe, result, paths, images)
            return 0
        landmark_model = None
        if "landmark_model" in recipe["models"]:
            landmark_path = cv.aicore.prepare_model(
                recipe["models"]["landmark_model"], args.data_root)
            landmark_model = stack.enter_context(
                cv.aicore.FaceSession(landmark_path,
                                      device=args.device,
                                      threads=args.threads))
        images, metadata = read_inputs(args, paths)
        results = []
        for image in images:
            if args.embed:
                result = dict(embedding=detector.embed(
                    image, min_detection_score=args.minimum_score))
            elif recipe["method"] == "landmarks":
                result = detector.landmarks(image,
                                            landmark_model=landmark_model,
                                            minimum_score=args.minimum_score)
            elif recipe["method"] == "analyze":
                result = detector.analyze(image,
                                          minimum_score=args.minimum_score)
            else:
                result = detector.detect(image)
            results.append(result)
        show_sequence(args, recipe, results, paths, images, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
