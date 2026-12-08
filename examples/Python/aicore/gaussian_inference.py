# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""FreeSplatter: display input views, reconstructed points and camera depth."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("gaussian", __doc__)
    parser.add_argument("--opacity-threshold",
                        type=float,
                        default=0.05,
                        help="Minimum opacity for points, depth and export")
    args = parser.parse_args(argv)
    if not 0 <= args.opacity_threshold <= 1:
        parser.error("--opacity-threshold must be between 0 and 1")
    recipe = select_recipe(parser, args, "gaussian")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    # The object model expects transparent source backgrounds composited white.
    images = [read_image(path, background=255) for path in paths]
    with cv.aicore.GaussianSession(model_path,
                                   device=args.device,
                                   threads=args.threads) as session:
        result = session.infer(images)
    # float32 (views, height, width, channels); results outlive the session.
    print("Gaussian field:", result.values.shape, result.values.dtype)
    directory = show_result(args,
                            recipe,
                            result,
                            paths,
                            images,
                            opacity_threshold=args.opacity_threshold,
                            max_points=500000)
    if directory is not None:
        result.export_ply(str(directory / "gaussians.ply"),
                          opacity_threshold=args.opacity_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
