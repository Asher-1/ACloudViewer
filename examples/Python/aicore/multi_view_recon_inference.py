# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Reconstruct an ordered set of views with the native multi-view model."""

import argparse
import json
import math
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
                                 "square", "strict", "stretch", "crop_resize"),
                        default=None)
    parser.add_argument(
        "--gt-scene-dir",
        default="",
        help="Evaluate the result against a WAI GT scene (scene_meta.json + "
        "depth/*.exr); if omitted, a ../scene_meta.json beside <scene>/images "
        "is discovered automatically")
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
    parser.add_argument(
        "--loop-max-steps",
        type=int,
        default=32,
        help="LoopMap only: maximum refinement passes (upstream "
        "loopmap-cli --max-steps; default 32)")
    parser.add_argument(
        "--loop-cutoff",
        type=float,
        default=0.2,
        help="LoopMap only: latent-token RMSE stopping cutoff (upstream "
        "loopmap-cli --cutoff; 0 disables adaptive stopping)")
    parser.add_argument(
        "--loop-patience",
        type=int,
        default=1,
        help="LoopMap only: consecutive transitions below the cutoff "
        "required to stop (upstream loopmap-cli --patience; default 1)")
    parser.add_argument(
        "--loop-f32-accuracy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="LoopMap only: exact F32 accuracy profile (upstream default; "
        "--no-loop-f32-accuracy selects the fast kernels)")
    parser.add_argument(
        "--loop-decode-steps",
        default="",
        help="LoopMap only: extra decoded passes besides K_stop, "
        "comma-separated within [1, --loop-max-steps] (upstream "
        "loopmap-cli --decode-steps; e.g. 4,8)")
    parser.add_argument(
        "--loop-accelerate",
        choices=("auto", "balanced", "sparse", "low_vram", "off"),
        default="auto",
        help="LoopMap only: unified accelerate preset (upstream auto = "
        "balanced on GPU, off on CPU; explicit presets also run natively on "
        "CPU; sparse uses sampled global attention)")
    parser.add_argument(
        "--loop-accelerate-backend",
        choices=("auto", "triton", "pytorch"),
        default="auto",
        help="LoopMap only: upstream AcceleratedInference.backend selector "
        "(auto/pytorch resolve to the native ggml path; triton is accepted "
        "only on CUDA/Vulkan and rejected on CPU/Metal)")
    parser.add_argument(
        "--loop-memory-mode",
        choices=("auto", "off", "on", "offload", "low_vram"),
        default="auto",
        help="LoopMap only: unified memory_efficient preset (upstream auto: "
        "GPU 65536-token chunks, offload above 1,000,000 patches, W8A16; "
        "CPU resolves to off)")
    parser.add_argument(
        "--loop-memory-efficient",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="LoopMap only: legacy override for --loop-memory-mode "
        "(equivalent to preset on/off)")
    parser.add_argument(
        "--loop-quantize-weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="LoopMap only: W8A16 INT8 trunk weight quantization (unset "
        "follows the memory preset)")
    parser.add_argument(
        "--loop-accelerate-budget",
        type=float,
        default=None,
        help="LoopMap accelerate: sampled global-attention budget in (0, 1]")
    parser.add_argument(
        "--loop-accelerate-dense-token-threshold",
        type=int,
        default=None,
        help="LoopMap accelerate: dense global-attention token threshold "
        "(>= 0; 0 = always sparse)")
    parser.add_argument("--loop-accelerate-min-sampled-keys",
                        type=int,
                        default=None,
                        help="LoopMap accelerate: minimum sampled keys (>= 2)")
    parser.add_argument("--loop-accelerate-warm-start-kmeans",
                        action=argparse.BooleanOptionalAction,
                        default=None,
                        help="LoopMap accelerate: warm-start k-means centroids")
    parser.add_argument("--loop-accelerate-seed",
                        type=int,
                        default=None,
                        help="LoopMap accelerate: deterministic sampling seed")
    parser.add_argument(
        "--loop-chunk-tokens",
        type=int,
        default=None,
        help="LoopMap memory-efficient schedule: query rows per chunk "
        "override (unset follows the resolved preset)")
    parser.add_argument(
        "--loop-host-offload-above-patches",
        type=int,
        default=None,
        help="LoopMap memory-efficient schedule: custom offload threshold "
        "override in patches (-1 = off; unset follows the memory preset)")
    parser.add_argument("--loop-retained-outputs",
                        choices=("auto", "dense", "camera", "none"),
                        default="auto",
                        help="LoopMap memory-efficient schedule: retained taps "
                        "(auto = dense only on endpoint/decode passes; "
                        "none disables dense decode)")
    parser.add_argument(
        "--loop-num-gpus",
        type=int,
        default=1,
        help="LoopMap only: sequence-parallel rank/device count (upstream "
        "--num-gpus; > 1 splits views across that many visible GPUs of the "
        "selected family, or reuses an explicit indexed device/CPU for "
        "protocol validation; requires a memory-efficient schedule)")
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
    if args.loop_max_steps < 1:
        parser.error('--loop-max-steps must be >= 1')
    if args.loop_num_gpus < 1:
        parser.error('--loop-num-gpus must be >= 1')
    if args.loop_patience < 1:
        parser.error('--loop-patience must be >= 1')
    if not math.isfinite(args.loop_cutoff) or args.loop_cutoff < 0:
        parser.error('--loop-cutoff must be a finite value >= 0')
    if args.loop_chunk_tokens is not None and args.loop_chunk_tokens < 1:
        parser.error('--loop-chunk-tokens must be >= 1')
    if (args.loop_host_offload_above_patches is not None and
            args.loop_host_offload_above_patches < -1):
        parser.error('--loop-host-offload-above-patches must be >= -1')
    if (args.loop_accelerate_budget is not None and
            not 0.0 < args.loop_accelerate_budget <= 1.0):
        parser.error('--loop-accelerate-budget must be in (0, 1]')
    if (args.loop_accelerate_dense_token_threshold is not None and
            args.loop_accelerate_dense_token_threshold < 0):
        parser.error('--loop-accelerate-dense-token-threshold must be >= 0')
    if (args.loop_accelerate_min_sampled_keys is not None and
            args.loop_accelerate_min_sampled_keys < 2):
        parser.error('--loop-accelerate-min-sampled-keys must be >= 2')
    memory_preset = args.loop_memory_mode
    if args.loop_memory_efficient is not None:
        memory_preset = 'on' if args.loop_memory_efficient else 'off'
    chunk_tokens = (args.loop_chunk_tokens
                    if args.loop_chunk_tokens is not None else 0)
    host_offload = (args.loop_host_offload_above_patches
                    if args.loop_host_offload_above_patches is not None else -2)
    quantize_weights = -1
    if args.loop_quantize_weights is not None:
        quantize_weights = 1 if args.loop_quantize_weights else 0
    accelerate_budget = (args.loop_accelerate_budget
                         if args.loop_accelerate_budget is not None else -1.0)
    decode_steps = []
    for token in args.loop_decode_steps.split(','):
        token = token.strip()
        if not token:
            continue
        try:
            step = int(token)
        except ValueError:
            parser.error('--loop-decode-steps must be comma-separated '
                         'positive integers')
        if step < 1 or step > args.loop_max_steps:
            parser.error('--loop-decode-steps entries must be in '
                         f'[1, {args.loop_max_steps}]')
        decode_steps.append(step)
    retained_outputs = {
        'auto': -1,
        'dense': 0,
        'camera': 1,
        'none': 2
    }[args.loop_retained_outputs]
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
    resize_mode = (
        args.resize_mode or recipe.get("options", {}).get("resize_mode") or
        ("max_size_nocrop" if "pi4-" in recipe["id"] else "balanced"))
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
    with cv.aicore.MultiViewReconSession(
            model_path,
            device=args.device,
            threads=args.threads,
            image_size=args.image_size,
            resize_mode=resize_mode,
            tracking=args.tracking,
            query_frame=args.query_frame,
            out_height=out_height,
            out_width=out_width,
            loop_max_steps=args.loop_max_steps,
            loop_cutoff=args.loop_cutoff,
            loop_patience=args.loop_patience,
            loop_f32_accuracy=args.loop_f32_accuracy,
            loop_decode_steps=decode_steps,
            loop_memory_preset=memory_preset,
            loop_chunk_tokens=chunk_tokens,
            loop_host_offload_above_patches=host_offload,
            loop_retained_outputs=retained_outputs,
            loop_num_gpus=args.loop_num_gpus,
            loop_accelerate=args.loop_accelerate,
            loop_accelerate_backend=args.loop_accelerate_backend,
            loop_quantize_weights=quantize_weights,
            loop_accelerate_budget=accelerate_budget,
            loop_accelerate_dense_token_threshold=(
                args.loop_accelerate_dense_token_threshold),
            loop_accelerate_min_sampled_keys=(
                args.loop_accelerate_min_sampled_keys),
            loop_accelerate_warm_start_kmeans=(
                args.loop_accelerate_warm_start_kmeans),
            loop_accelerate_seed=args.loop_accelerate_seed) as session:
        result = session.infer(images)
    if getattr(result, 'architecture', '') == 'loopmap':
        print(f'LoopMap: K_stop\u2193={result.loop_stop_step} '
              f'stopped={bool(result.loop_stopped)} '
              f'executed={result.loop_executed_steps} '
              f'signals={len(result.loop_signals)} '
              f'passes={list(result.loop_pass_steps)}')
    gt_dir = args.gt_scene_dir
    if not gt_dir and paths:
        image_dir = Path(paths[0]).resolve().parent
        if image_dir.name == 'images':
            candidate = image_dir.parent / 'scene_meta.json'
            if candidate.is_file():
                gt_dir = str(candidate.parent)
    if gt_dir:
        metrics = result.evaluate(gt_dir, [str(path) for path in paths])
        print(json.dumps({'accuracy_metrics': metrics}, indent=2))
    elif args.gt_scene_dir:
        print('No benchmark GT detected for current scene; accuracy '
              'evaluation skipped.')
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
