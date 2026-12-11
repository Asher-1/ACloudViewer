# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""RAM/RAM++ tags or Tag2Text captioning; caption generation requires a Tag2Text model."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result


def main(argv=None):
    parser = parser_for("tagging", __doc__)
    parser.add_argument("--generate-caption", action="store_true")
    parser.add_argument("--threshold", type=float, default=-1)
    parser.add_argument("--specified-tags", default="")
    parser.add_argument("--threshold-epsilon", type=float, default=0)
    parser.add_argument("--opencv-resize", action="store_true")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "tagging")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    images, metadata = read_inputs(args, paths)
    results = []

    with cv.aicore.TaggingSession(
            model_path,
            device=args.device,
            threads=args.threads,
            generate_caption=args.generate_caption) as session:
        for image in images:
            result = session.infer(image,
                                   threshold=args.threshold,
                                   specified_tags=args.specified_tags,
                                   threshold_epsilon=args.threshold_epsilon,
                                   opencv_resize=args.opencv_resize)
            results.append(result)
    if results:
        show_sequence(args, recipe, results, paths, images, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
