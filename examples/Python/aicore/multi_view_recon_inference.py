# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Reconstruct an ordered set of views with the native multi-view model."""

import argparse
import json
from pathlib import Path

import cloudViewer as cv
import numpy as np
from cloudViewer._aicore_examples import _read_video, _resize_pi4_frame, _video_preset

if __package__ in (None, ""):
    from geometry_visualization import multi_view_data
    from _common import parser_for, select_recipe, input_paths, read_image, show_result, VIDEO_SUFFIXES
else:
    from .geometry_visualization import multi_view_data
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result, VIDEO_SUFFIXES


def main(argv=None):
    parser = parser_for("multi_view_recon", __doc__)
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--resize-mode",
                        choices=("balanced", "max_size", "max_size_nocrop",
                                 "square"),
                        default=None)
    parser.add_argument(
        "--tracking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Pi4 motion trajectories (ignored by other models)")
    parser.add_argument("--query-frame", type=int, default=0)
    parser.add_argument(
        "--out-size",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
        help="MoGe-2/MoGe-3 only: resample the raw heads to H W "
        "(upstream vggt-cli --out-size H W; 0 0 keeps the patch-aligned "
        "input grid)")
    parser.add_argument(
        "--out-height",
        type=int,
        default=0,
        help="MoGe-2/MoGe-3 only: head-output height (0 = input grid)")
    parser.add_argument(
        "--out-width",
        type=int,
        default=0,
        help="MoGe-2/MoGe-3 only: head-output width (0 = input grid)")
    parser.add_argument('--video',
                        nargs='?',
                        const=True,
                        help='Video path, or the recipe default video')
    parser.add_argument('--example',
                        help='Official Pi4 clip key; see --list-examples')
    parser.add_argument('--list-examples', action='store_true')
    parser.add_argument('--scene',
                        choices=('courtyard', 'delivery_area', 'electro',
                                 'facade', 'kicker', 'meadow', 'office',
                                 'pipes', 'playground', 'relief', 'relief_2',
                                 'terrace', 'terrains'))
    parser.add_argument('--list-scenes', action='store_true')
    parser.add_argument('--export-pi4-zip', type=Path)
    args = parser.parse_args(argv)
    out_height, out_width = args.out_height, args.out_width
    if args.out_size is not None:
        if out_height or out_width:
            parser.error('--out-size cannot be combined with '
                         '--out-height/--out-width')
        out_height, out_width = args.out_size
    if out_height < 0 or out_width < 0:
        parser.error('output size must be nonnegative')
    if (out_height > 0) != (out_width > 0):
        parser.error('--out-size needs both HEIGHT and WIDTH positive '
                     '(or 0 0); --out-height and --out-width must be '
                     'given together')
    scenes = {'courtyard': 'querysplat-fixture-courtyard'}
    scenes.update({
        name: f'multi-view-recon-eth3d-{name}'
        for name in ('delivery_area', 'electro', 'facade', 'kicker', 'meadow',
                     'office', 'pipes', 'playground', 'relief', 'relief_2',
                     'terrace', 'terrains')
    })
    if args.list_scenes:
        print('\n'.join(f'{name}: {asset}' for name, asset in scenes.items()))
        return 0
    if args.list_examples:
        paths = cv.aicore.prepare_sample('pi4-examples-test-data',
                                         args.data_root)
        catalog = next(Path(p) for p in paths if Path(p).name == 'catalog.json')
        print(catalog.read_text())
        return 0
    recipe = select_recipe(parser, args, "multi_view_recon")
    if recipe is None:
        return 0
    resize_mode = args.resize_mode or ("max_size_nocrop" if "pi4-"
                                       in recipe["id"] else "balanced")
    if args.scene and (args.video or args.inputs or args.sample or
                       args.example):
        parser.error('--scene cannot be combined with other input selectors')
    if args.export_pi4_zip and recipe.get('mode') != 'pi4':
        parser.error('--export-pi4-zip requires --mode pi4')
    if args.scene:
        args.sample = [scenes[args.scene]]
    if isinstance(args.video, str) and (args.inputs or args.sample or
                                        args.example):
        parser.error('--video cannot be combined with other input selectors')
    if args.example and (args.inputs or args.sample):
        parser.error('--example cannot be combined with other input selectors')
    if args.example:
        if recipe.get('mode') != 'pi4':
            parser.error(
                '--example selects official Pi4 videos; use --mode pi4')
        members = cv.aicore.prepare_sample('pi4-examples-test-data',
                                           args.data_root)
        catalog = next(
            Path(p) for p in members if Path(p).name == 'catalog.json')
        clips = json.loads(catalog.read_text())
        clip = next((r for r in clips if args.example in (r['key'], r['file'])),
                    None)
        if clip is None:
            parser.error('Unknown official video; inspect --list-examples')
        paths = [next(p for p in members if Path(p).name == clip['file'])]
    else:
        paths = input_paths(args, recipe)
    metadata = {}
    if len(paths) == 1 and Path(paths[0]).suffix.lower() in VIDEO_SUFFIXES:
        preset = {} if isinstance(args.video, str) else _video_preset(
            cv.aicore, recipe, paths[0], args.data_root)
        options = recipe.get('input_options', {})
        images, metadata = _read_video(
            paths[0],
            stride=args.stride if args.stride is not None else preset.get(
                'stride', 1),
            max_frames=args.max_frames
            if args.max_frames is not None else options.get('max_frames', 150),
            max_size=(args.image_size or options.get('max_size', 512))
            if recipe.get('mode') == 'pi4' else None)
    else:
        if args.stride is not None and args.stride < 1:
            parser.error('--stride must be positive')
        if args.max_frames is not None and args.max_frames < 0:
            parser.error('--max-frames must be nonnegative')
        indices = np.arange(
            len(paths))[::args.stride or 1][:args.max_frames or None]
        paths = [paths[i] for i in indices]
        images = [read_image(path) for path in paths]
        if recipe.get('mode') == 'pi4' and images:
            images[0] = _resize_pi4_frame(images[0], args.image_size or 512)
            images[1:] = [
                _resize_pi4_frame(image, args.image_size or 512,
                                  images[0].shape[1::-1])
                for image in images[1:]
            ]
        metadata = dict(source_frame_indices=indices,
                        timestamps=np.arange(len(paths)) / 10)
    if not 0 <= args.query_frame < len(images):
        parser.error('--query-frame must index the sampled frames')
    print(f'Input: {len(images)} sampled frames; source indices '
          f'{metadata["source_frame_indices"].tolist()}')
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    with cv.aicore.MultiViewReconSession(model_path,
                                         device=args.device,
                                         threads=args.threads,
                                         image_size=args.image_size,
                                         resize_mode=resize_mode,
                                         tracking=args.tracking,
                                         query_frame=args.query_frame,
                                         out_height=out_height,
                                         out_width=out_width) as session:
        result = session.infer(images)
    data = multi_view_data(result, images, resize_mode)
    data.update(metadata)
    if args.export_pi4_zip:
        if __package__ in (None, ""):
            from geometry_visualization import export_pi4_scene_zip
        else:
            from .geometry_visualization import export_pi4_scene_zip
        export_pi4_scene_zip(data, args.export_pi4_zip)
    show_result(args, recipe, data, paths, images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
