# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Streaming multi-view mapping: a persistent windowed session and explicit reset between sequences."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("lingbot", __doc__)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--scale-frames", type=int, default=8)
    parser.add_argument("--window-frames", type=int, default=64)
    parser.add_argument("--keyframe-interval", type=int, default=1)
    parser.add_argument("--skyseg-model")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "lingbot")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    skyseg_id = args.skyseg_model or recipe["models"].get("skyseg_path")
    skyseg_path = cv.aicore.prepare_model(skyseg_id,
                                          args.data_root) if skyseg_id else ""
    images = [read_image(path) for path in paths]
    with cv.aicore.LingbotSession(model_path,
                                  device=args.device,
                                  threads=args.threads,
                                  image_size=args.image_size,
                                  scale_frames=args.scale_frames,
                                  window_frames=args.window_frames,
                                  keyframe_interval=args.keyframe_interval,
                                  skyseg_path=skyseg_path) as session:
        results = session.infer(images)
        for index, result in enumerate(results):
            show_result(args, recipe, result, paths[index:index + 1],
                        images[index:index + 1])
        session.reset()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
