# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose separate LOMA detector, descriptor and matcher sessions on an ordered image pair."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("loma", __doc__)
    parser.add_argument("--maximum-keypoints", type=int, default=2048)
    parser.add_argument("--minimum-score", type=float, default=0.1)
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "loma")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    if len(paths) != 2:
        parser.error("LOMA requires exactly two ordered inputs")
    images = [read_image(path) for path in paths]
    detector_path = cv.aicore.prepare_model(recipe["models"]["detector"],
                                            args.data_root)
    descriptor_path = cv.aicore.prepare_model(recipe["models"]["descriptor"],
                                              args.data_root)
    with cv.aicore.LomaDetectorSession(detector_path, device=args.device, threads=args.threads,
                                        maximum_keypoints=args.maximum_keypoints) as detector, \
         cv.aicore.LomaDescriptorSession(descriptor_path, device=args.device, threads=args.threads) as descriptor, \
         cv.aicore.LomaMatcherSession(model_path, device=args.device, threads=args.threads,
                                       minimum_score=args.minimum_score) as matcher:
        features = [
            descriptor.describe(image, detector.detect(image))
            for image in images
        ]
        matched = matcher.match(features[0], features[1])
    result = dict(indices=matched.indices,
                  scores=matched.scores,
                  timings=matched.timings,
                  keypoints0=features[0].keypoints,
                  keypoints1=features[1].keypoints,
                  image_sizes=[[f.width, f.height] for f in features])
    show_result(args, recipe, result, paths, images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
