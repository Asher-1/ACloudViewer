# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""FreeSplatter: display input views, reconstructed points and camera depth."""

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
    parser = parser_for("gaussian", __doc__)
    parser.add_argument("--opacity-threshold",
                        type=float,
                        default=0.05,
                        help="Minimum opacity for points, depth and export")
    parser.add_argument('--export-splat', help='Explicit SPLAT output path')
    parser.add_argument('--max-splats', type=int, default=0)
    parser.add_argument('--parallax', action='store_true')
    parser.add_argument(
        '--video',
        nargs='?',
        const=True,
        help='Accumulate a video path or the selected video sample')
    parser.add_argument('--min-parallax',
                        type=float,
                        default=0.0,
                        help='Minimum keyframe triangulation angle in degrees')
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--refine-voxel-frac', type=float, default=0.01)
    parser.add_argument('--refine-iters', type=int, default=3)
    parser.add_argument('--refine-alpha', type=float, default=0.5)
    parser.add_argument('--fuse', action='store_true')
    parser.add_argument('--fuse-voxel-frac', type=float, default=0.01)
    parser.add_argument('--fuse-k', type=int, default=2)
    parser.add_argument('--fuse-mode', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args(argv)
    if args.min_parallax < 0:
        parser.error('--min-parallax must be nonnegative')
    if not 0 <= args.opacity_threshold <= 1:
        parser.error("--opacity-threshold must be between 0 and 1")
    recipe = select_recipe(parser, args, "gaussian")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = ([args.video] if isinstance(args.video, str) else input_paths(
        args, recipe, prefer_video=bool(args.video)))
    if args.video is True:
        if len(paths) != 1 or not str(paths[0]).lower().endswith(
            ('.mp4', '.avi', '.mov', '.mkv', '.webm')):
            parser.error('--video requires one video sample or path')
        args.video = paths[0]
    if not args.video and len(paths) == 1 and str(paths[0]).lower().endswith(
        ('.mp4', '.avi', '.mov', '.mkv', '.webm')):
        args.video = paths[0]
    # The object model expects transparent source backgrounds composited white.
    if args.video:
        if __package__ in (None, ''):
            from _common import _read_video
        else:
            from ._common import _read_video
        images, metadata = _read_video(
            args.video,
            stride=args.stride if args.stride is not None else 1,
            max_frames=args.max_frames if args.max_frames is not None else 150)
        if len(images) < 2:
            parser.error('--video requires at least two sampled frames')
    else:
        images = [read_image(path, background=255) for path in paths]
    with cv.aicore.GaussianSession(model_path,
                                   device=args.device,
                                   threads=args.threads) as session:
        if args.video:
            from contextlib import ExitStack
            with ExitStack() as stack:
                accumulator = None
                keyframe = images[0]
                for candidate in images[1:]:
                    pair = session.infer([keyframe, candidate])
                    parallax = pair.pair_parallax(args.opacity_threshold)
                    if parallax.tri_angle_deg < args.min_parallax:
                        continue
                    if accumulator is None:
                        _, h, w, channels = pair.values.shape
                        # v1 FreeSplatter output uses degree-2 SH: 3 RGB + 24 SH
                        # coefficients plus opacity, scale and rotation channels.
                        sh_degree = (1 if channels in (22, 23) else int(
                            round(((channels - 11) / 3)**0.5 - 1)))
                        if channels not in (
                                22,
                                23) and 3 * (sh_degree + 1)**2 + 11 != channels:
                            parser.error('Unexpected Gaussian channel layout')
                        accumulator = stack.enter_context(
                            cv.aicore.GaussianAccumulator(
                                h, w, channels, sh_degree,
                                args.opacity_threshold))
                    accumulator.add_pair(pair)
                    keyframe = candidate
                if accumulator is None:
                    parser.error('No candidate pair passed --min-parallax')
                if args.refine:
                    accumulator.refine(args.refine_voxel_frac,
                                       args.refine_iters, args.refine_alpha)
                result = (accumulator.fuse(args.fuse_voxel_frac, args.fuse_k,
                                           args.fuse_mode)
                          if args.fuse else accumulator.cloud())
        else:
            result = session.infer(images)
            if args.parallax:
                print(result.pair_parallax(args.opacity_threshold))
        if args.export_splat:
            if args.video:
                result.export_splat(args.export_splat,
                                    max_splats=args.max_splats)
            else:
                result.export_splat(args.export_splat,
                                    opacity_threshold=args.opacity_threshold,
                                    max_splats=args.max_splats)
    # float32 (views, height, width, channels); results outlive the session.
    if not args.video:
        print("Gaussian field:", result.values.shape, result.values.dtype)

    def export(directory):
        if args.video:
            result.export_splat(str(directory / f'{Path(paths[0]).stem}.splat'),
                                max_splats=args.max_splats)
        else:
            stem = Path(paths[0]).stem
            result.export_ply(str(directory / f'{stem}_3dgs.ply'),
                              opacity_threshold=args.opacity_threshold)
            cameras, focal = result.estimate_poses(args.opacity_threshold)
            intrinsics = np.tile(
                [focal, focal, result.width / 2, result.height / 2],
                (result.views, 1))
            export_sibr_cameras(directory / f'{stem}_cameras.json', cameras,
                                intrinsics, result.width, result.height, paths)

    show_result(args,
                recipe,
                result,
                paths,
                images,
                opacity_threshold=args.opacity_threshold,
                max_points=500000,
                export=export)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
