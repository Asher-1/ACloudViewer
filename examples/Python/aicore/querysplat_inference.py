# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""QuerySplat encoder/decoder composition, Gaussian export, rendered views and optional TTO."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("querysplat", __doc__)
    parser.add_argument("--steps",
                        type=int,
                        default=0,
                        help="TTO steps; 0 disables memory-heavy refinement")
    parser.add_argument("--lpips-model",
                        help="Required for TTO with positive LPIPS weight")
    parser.add_argument("--tto-lr", type=float, default=0.005)
    parser.add_argument("--tto-lpips-weight", type=float, default=0.05)
    parser.add_argument("--no-f32-accuracy", action="store_true")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "querysplat")
    if recipe is None:
        return 0
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    models = recipe["models"]
    encoder = cv.aicore.prepare_model(models["encoder_path"], args.data_root)
    decoder = cv.aicore.prepare_model(models["decoder_path"], args.data_root)
    lpips_id = args.lpips_model or models.get("lpips_path")
    if args.steps and args.tto_lpips_weight > 0 and not lpips_id:
        parser.error("TTO with LPIPS requires --lpips-model or a TTO recipe")
    lpips = cv.aicore.prepare_model(lpips_id,
                                    args.data_root) if lpips_id else ""
    paths = input_paths(args, recipe)
    images = [read_image(path) for path in paths]
    with cv.aicore.QuerySplatSession(
            encoder,
            decoder,
            device=args.device,
            threads=args.threads,
            f32_accuracy=not args.no_f32_accuracy,
            lpips_path=lpips,
            tto_lr=args.tto_lr,
            tto_lpips_weight=args.tto_lpips_weight) as session:
        prediction = session.infer(images)
        refinement = session.run_tto(args.steps) if args.steps else None
        renders = [session.render(i) for i in range(prediction.views)]
        result = dict(prediction=prediction,
                      tto=refinement,
                      renders=renders,
                      height=prediction.height,
                      width=prediction.width)
        directory = show_result(args, recipe, result, paths, images)
        if directory is not None:
            session.export_ply(str(directory / "gaussians.ply"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
