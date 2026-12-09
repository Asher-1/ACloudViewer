# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Face detection, analysis or detector plus landmark model; select a matching recipe."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("facedetect", __doc__)
    parser.add_argument("--minimum-score", type=float, default=0)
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
        landmark_model = None
        if "landmark_model" in recipe["models"]:
            landmark_path = cv.aicore.prepare_model(
                recipe["models"]["landmark_model"], args.data_root)
            landmark_model = stack.enter_context(
                cv.aicore.FaceSession(landmark_path,
                                      device=args.device,
                                      threads=args.threads))
        for path in paths:
            image = read_image(path)
            if recipe["method"] == "landmarks":
                result = detector.landmarks(image,
                                            landmark_model=landmark_model,
                                            minimum_score=args.minimum_score)
            elif recipe["method"] == "analyze":
                result = detector.analyze(image,
                                          minimum_score=args.minimum_score)
            else:
                result = detector.detect(image)
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
