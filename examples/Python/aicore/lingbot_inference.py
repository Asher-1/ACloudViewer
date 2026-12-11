# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Streaming multi-view mapping: a persistent windowed session and explicit reset between sequences."""

import cloudViewer as cv
import numpy as np
from pathlib import Path

if __package__ in (None, ""):
    from geometry_visualization import multi_view_data
    from _common import parser_for, select_recipe, input_paths, read_inputs, show_result, VIDEO_SUFFIXES, _read_video
else:
    from .geometry_visualization import multi_view_data
    from ._common import parser_for, select_recipe, input_paths, read_inputs, show_result, VIDEO_SUFFIXES, _read_video


def main(argv=None):
    parser = parser_for("lingbot", __doc__)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--scale-frames", type=int, default=8)
    parser.add_argument("--window-frames", type=int, default=64)
    parser.add_argument("--keyframe-interval", type=int, default=1)
    parser.add_argument('--video-fps',
                        type=int,
                        default=10,
                        help='Video sampling rate, as in the LingBot plugin')
    parser.add_argument(
        "--stream-capacity",
        type=int,
        default=0,
        help="Total frame cache hint; 0 infers it on first call")
    parser.add_argument("--skyseg-model")
    parser.add_argument(
        '--sky-sample',
        help='Registered processed LingBot sky masks; image stems must match')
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
    if len(paths) == 1 and Path(paths[0]).suffix.lower() in VIDEO_SUFFIXES:
        images, metadata = _read_video(
            paths[0],
            stride=args.stride if args.stride is not None else 1,
            max_frames=args.max_frames if args.max_frames is not None else 150,
            max_size=None,
            sample_fps=args.video_fps,
            limit_before_stride=True)
    else:
        images, metadata = read_inputs(args, paths, limit_before_stride=True)
    selected = None
    if args.sky_sample:
        known = {row['id'] for row in cv.aicore.sample_catalog('lingbot')}
        if args.sky_sample not in known:
            parser.error(
                '--sky-sample must belong to the LingBot sample catalog')
        masks = sorted(
            p for p in cv.aicore.prepare_sample(args.sky_sample, args.data_root)
            if Path(p).suffix.lower() == '.png')
        indices = metadata['source_frame_indices']
        by_stem = {Path(p).stem: p for p in masks}
        if Path(paths[0]).suffix.lower() in VIDEO_SUFFIXES:
            selected = [
                by_stem.get(f'{i:06d}')
                for i in metadata['sampled_frame_indices']
            ]
        else:
            selected = [by_stem.get(Path(paths[i]).stem) for i in indices]
    with cv.aicore.LingbotSession(
            model_path,
            device=args.device,
            threads=args.threads,
            image_size=args.image_size,
            scale_frames=args.scale_frames,
            window_frames=args.window_frames,
            keyframe_interval=args.keyframe_interval,
            skyseg_path=skyseg_path,
            stream_capacity=args.stream_capacity) as session:
        sky_masks = None
        if selected is not None:
            import cv2
            width, height = session.processed_size(images[0])
            masks = []
            for path in selected:
                if path is None:
                    masks.append(np.full((height, width), 255, np.uint8))
                    continue
                mask = np.asarray(cv.io.read_image(path)).squeeze()
                if mask.ndim == 3:
                    mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
                mask = cv2.resize(mask, (width, height),
                                  interpolation=cv2.INTER_LINEAR)
                masks.append((mask != 0).astype(np.uint8) * 255)
            sky_masks = np.stack(masks)
        results = session.infer(images, sky_masks=sky_masks)
        session.reset()
    reconstruction = multi_view_data(results, images)
    reconstruction.update(metadata)
    show_result(args, recipe, reconstruction, paths, images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
