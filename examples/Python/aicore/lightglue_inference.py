# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose ALIKED (or SIFT) features with LightGlue; keypoints and matches remain explicit."""

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("lightglue", __doc__)
    parser.add_argument("--maximum-keypoints", type=int, default=1024)
    parser.add_argument("--resize-long-edge", type=int, default=1024)
    parser.add_argument("--detection-threshold", type=float, default=0.2)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument(
        "--matcher-type",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="0 auto, 1 SIFT, 2 ALIKED; must match the supplied model/features")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "lightglue")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    if len(paths) != 2:
        parser.error("LightGlue requires exactly two ordered inputs")
    images = [read_image(path) for path in paths]
    if recipe.get("feature_extractor") == "sift":
        feature = cv.reconstruction.feature
        options = cv.reconstruction.FeatureExtractionOptions(
            cv.reconstruction.FeatureExtractorType.SIFT)
        options.use_gpu = False
        options.max_image_size = args.resize_long_edge
        options.sift.max_num_features = args.maximum_keypoints
        extractor = cv.reconstruction.FeatureExtractor.create(options)
        features = []
        for path in paths:
            bitmap = cv.reconstruction.sensor.Bitmap()
            if not bitmap.read(path, as_rgb=False):
                raise ValueError("Cannot read SIFT image: " + path)
            bitmap.thumbnail(args.resize_long_edge, args.resize_long_edge)
            keypoints, descriptors = extractor.extract(bitmap)
            xy = np.asarray(feature.keypoints_to_matrix(keypoints),
                            dtype=np.float32)
            xy[:, :2] -= 0.5  # COLMAP pixel centers to LightGlue coordinates.
            descriptors = np.asarray(descriptors.to_float().data,
                                     dtype=np.float32)
            norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
            descriptors = np.divide(descriptors,
                                    norms,
                                    out=np.zeros_like(descriptors),
                                    where=norms > 0)
            features.append(
                cv.aicore.FeatureResult(xy, descriptors, bitmap.width,
                                        bitmap.height))
    else:
        detector_path = cv.aicore.prepare_model(recipe["models"]["detector"],
                                                args.data_root)
        with cv.aicore.AlikedSession(
                detector_path,
                device=args.device,
                threads=args.threads,
                maximum_keypoints=args.maximum_keypoints,
                resize_long_edge=args.resize_long_edge,
                detection_threshold=args.detection_threshold) as detector:
            features = [detector.extract(image) for image in images]
    with cv.aicore.LightGlueSession(model_path,
                                    device=args.device,
                                    threads=args.threads,
                                    min_score=args.min_score,
                                    matcher_type=args.matcher_type) as matcher:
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
