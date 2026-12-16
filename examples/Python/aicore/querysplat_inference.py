# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""QuerySplat encoder/decoder composition, Gaussian export, rendered views and optional TTO."""

from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from geometry_visualization import export_sibr_cameras
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from .geometry_visualization import export_sibr_cameras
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
    parser.add_argument("--image-size",
                        type=int,
                        nargs=2,
                        default=(0, 0),
                        metavar=("HEIGHT", "WIDTH"),
                        help="Inference canvas; 0 0 preserves model metadata")
    parser.add_argument("--background",
                        type=float,
                        nargs=3,
                        default=(0.5, 0.5, 0.5),
                        metavar=("R", "G", "B"),
                        help="Render background in [0, 1]")
    parser.add_argument("--opacity-threshold",
                        type=float,
                        default=0.05,
                        help="Gaussian PLY export opacity cutoff")
    parser.add_argument(
        "--tto-snapshot-dir",
        help="Explicit directory for requested TTO Gaussian PLY checkpoints")
    parser.add_argument(
        "--tto-snapshot-steps",
        type=int,
        nargs="+",
        default=(),
        metavar="STEP",
        help="TTO checkpoint steps to save (0 is the feed-forward seed)")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "querysplat")
    if recipe is None:
        return 0
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.tto_snapshot_steps and not args.tto_snapshot_dir:
        parser.error("--tto-snapshot-steps requires --tto-snapshot-dir")
    if args.tto_snapshot_dir and not args.tto_snapshot_steps:
        parser.error("--tto-snapshot-dir requires --tto-snapshot-steps")
    if args.tto_snapshot_steps and args.steps < 1:
        parser.error("TTO snapshots require --steps greater than zero")
    if any(step < 0 or step > args.steps for step in args.tto_snapshot_steps):
        parser.error("TTO snapshot steps must be between 0 and --steps")
    snapshot_dir = ""
    if args.tto_snapshot_steps:
        snapshot_path = Path(args.tto_snapshot_dir).expanduser()
        snapshot_path.mkdir(parents=True, exist_ok=True)
        snapshot_dir = str(snapshot_path)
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
    with cv.aicore.QuerySplatSession(encoder,
                                     decoder,
                                     device=args.device,
                                     threads=args.threads,
                                     f32_accuracy=not args.no_f32_accuracy,
                                     lpips_path=lpips,
                                     tto_lr=args.tto_lr,
                                     tto_lpips_weight=args.tto_lpips_weight,
                                     image_size=args.image_size,
                                     background=args.background,
                                     opacity_threshold=args.opacity_threshold,
                                     tto_steps=args.steps,
                                     tto_snapshot_steps=args.tto_snapshot_steps,
                                     tto_snapshot_dir=snapshot_dir) as session:
        prediction = session.infer(images)
        refinement = session.run_tto() if args.steps else None
        renders = [session.render(i) for i in range(prediction.views)]
        result = dict(prediction=prediction,
                      tto=refinement,
                      renders=renders,
                      height=prediction.height,
                      width=prediction.width)

        def export(directory):
            stem = Path(paths[0]).stem
            session.export_ply(str(directory / f'{stem}_3dgs.ply'))
            cameras = np.asarray(prediction.cam2world)
            if not cameras.size:
                cameras = np.linalg.inv(np.asarray(prediction.w2c))
            (directory / f'{stem}_cameras.json').write_text(
                session.export_cameras_json(), encoding='utf-8')
            session.export_cameras_npz(str(directory / f'{stem}_cameras.npz'))
            export_sibr_cameras(directory / f'{stem}_sibr_cameras.json',
                                cameras, prediction.intrinsics,
                                prediction.width, prediction.height, paths)

        show_result(args, recipe, result, paths, images, export=export)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
