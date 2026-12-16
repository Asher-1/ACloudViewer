# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""CLI, verified sample I/O and optional export for the direct examples.

Model preparation, session construction and inference stay in each task file.
No model inventory, inference dispatch or download policy lives here.
"""

import argparse
import fnmatch
import json
from pathlib import Path
import re
import tempfile
import time

import cloudViewer as cv
import numpy as np
from cloudViewer._aicore_examples import _read_video, _save_result

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VIDEO_SUFFIXES = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
VIDEO_TASKS = {
    'sam3', 'yolo', 'tagging', 'relation', 'lingbot', 'multi_view_recon',
    'gaussian', 'rfdetr', 'rmbg', 'facedetect'
}

if __package__ in (None, ""):
    from geometry_visualization import export_multi_view
    from image_visualization import result_summary
    from visualize_results import show_result as visualize_result
else:
    from .geometry_visualization import export_multi_view
    from .image_visualization import result_summary
    from .visualize_results import show_result as visualize_result


def parser_for(task, description):
    parser = argparse.ArgumentParser(description=f"{task}: {description}")
    parser.add_argument("--recipe", help="Exact native recipe ID; see --list")
    parser.add_argument("--model",
                        help="Native asset ID, filename, family prefix or glob")
    parser.add_argument(
        "--mode", help="Task head, pipeline or architecture; see --list-modes")
    parser.add_argument("--list-modes",
                        action="store_true",
                        help="List supported modes without preparing models")
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--list-samples",
        action="store_true",
        help="List registered input members without downloading")
    parser.add_argument(
        "--sample",
        action="append",
        help="Verified ASSET_ID[:MEMBER_OR_GLOB]; bare ID uses recipe defaults")
    parser.add_argument("--input",
                        dest="inputs",
                        action="append",
                        help="Local input; repeat for images or ordered views")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--data-root", default="")
    if task in VIDEO_TASKS - {'gaussian', 'multi_view_recon'}:
        parser.add_argument('--video',
                            nargs='?',
                            const=True,
                            help='Local video, or the recipe default video')
    parser.add_argument('--stride',
                        type=int,
                        default=None,
                        help='Keep every Nth source frame (default: 1)')
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='Bound decoded frames (video default: 150; 0: all)')
    parser.add_argument("--output-dir", help="Export results to this directory")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--visualize", action="store_true", default=None)
    display.add_argument("--no-visualize",
                         dest="visualize",
                         action="store_false",
                         help="Run without opening viewer windows")
    parser.add_argument("--save-preview",
                        action="store_true",
                        help="Save PNG/PLY previews without opening windows")
    return parser


def add_rmbg_options(parser):
    parser.add_argument("--math-profile",
                        choices=("default", "optimized", "strict", "fast",
                                 "unsafe-fast"),
                        default="optimized")
    parser.add_argument("--normalized-linear-matting", action="store_true")
    parser.add_argument("--cuda-f16-gemm", action="store_true")
    parser.add_argument("--cuda-f16-min-stage", type=int, default=2)
    parser.add_argument("--cuda-nn-gemm", action="store_true")
    parser.add_argument("--vulkan-qkv-layout",
                        action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--vulkan-deform-project",
                        choices=("off", "on", "coop"),
                        default="off")
    parser.add_argument("--vulkan-flash-attn",
                        choices=("off", "scalar", "coop", "coop0", "coop1",
                                 "coop2", "coop3"),
                        default="scalar")
    return parser


def rmbg_options_from_args(args):
    return {
        "math_profile": args.math_profile,
        "normalized_linear_matting": args.normalized_linear_matting,
        "cuda_f16_gemm": args.cuda_f16_gemm,
        "cuda_f16_min_stage": args.cuda_f16_min_stage,
        "cuda_nn_gemm": args.cuda_nn_gemm,
        "vulkan_qkv_layout": args.vulkan_qkv_layout,
        "vulkan_deform_project": args.vulkan_deform_project,
        "vulkan_flash_attn": args.vulkan_flash_attn,
    }


def select_recipe(parser, args, task):
    if args.list_samples:
        extensions = set(IMAGE_SUFFIXES)
        if task in VIDEO_TASKS:
            extensions.update(VIDEO_SUFFIXES)
        if task == 'openpcdet':
            extensions.update(('.bin', '.npz'))
        print(
            json.dumps([
                dict(id=row['id'],
                     members=[
                         path
                         for path in row['relative_paths']
                         if Path(path).suffix.lower() in extensions
                     ])
                for row in cv.aicore.sample_catalog(task)
                if any(
                    Path(path).suffix.lower() in extensions
                    for path in row['relative_paths'])
            ],
                       indent=2))
        return None
    recipes = [r for r in cv.aicore.example_catalog() if r["task"] == task]
    mode = getattr(args, "mode", None)
    model = getattr(args, "model", None)
    if mode:
        alias = {
            "detection": "detect",
            "segmentation": "segment",
            "classification": "classify",
            "seg": "segment",
            "cls": "classify",
            "obb": "detect_oriented",
            "reid": "embed"
        }.get(mode, mode)
        recipes = [
            r for r in recipes
            if mode in (r["id"].split('/')[0],
                        r["id"].split('/')[0].removeprefix(task + '-'),
                        r.get("mode"), r.get("call", {}).get("task"),
                        r.get("method")) or r.get("method") == alias or
            Path(r.get("primary_model", "")).name.startswith(mode + '-')
        ]
    if model:
        exact = [
            r for r in recipes if model == r.get("primary_model") or
            model == Path(r.get("primary_model", "")).name
        ]
        recipes = exact or [
            r for r in recipes if any(
                fnmatch.fnmatchcase(value, model) or value.startswith(model +
                                                                      '-')
                for value in (r.get("primary_model", ""),
                              Path(r.get("primary_model", "")).name))
        ]
    if args.list_modes:
        modes = {}
        for row in recipes:
            name = row.get("mode") or row.get(
                "call", {}).get("task") or row["id"].split('/')[0]
            modes.setdefault(name, {
                "method": row.get("method"),
                "recipes": []
            })["recipes"].append(row["id"])
        print(json.dumps(modes, indent=2))
        return None
    if args.list:
        print(json.dumps(recipes, indent=2))
        return None
    if args.recipe:
        matches = [r for r in recipes if r["id"] == args.recipe]
        if not matches:
            parser.error("Recipe does not belong to " + task +
                         "; inspect --list")
    else:
        matches = [r for r in recipes if r["default"]]
        if not matches and (mode or model):
            matches = [
                r for r in recipes
                if r.get("primary_model") == r.get("default_model")
            ]
        if not matches and (mode or model):
            # Catalog defaults remain authoritative. For an explicitly narrowed
            # family without a default, prefer its smallest published precision.
            def precision(row):
                name = Path(row.get("primary_model", "")).name
                quant = re.search(r"(?:[-_])(?:q(\d+)|f(\d+))", name)
                return int(next(
                    g for g in quant.groups() if g)) if quant else 64

            matches = sorted(recipes, key=precision)
        if not matches:
            parser.error("No matching recipe; inspect --list / --list-modes")
    if not cv.aicore.is_device_available(args.device):
        parser.error("AICore device is unavailable: " + args.device)
    if args.visualize is None:
        args.visualize = not (args.output_dir or args.save_preview)
    args.started = time.perf_counter()
    return matches[0]


def input_paths(args, recipe, *, prefer_video=False):
    """Resolve only sample assets; callers visibly prepare each model role."""
    video = getattr(args, 'video', None)
    prefer_video = prefer_video or bool(video) or getattr(args, 'track', False)
    if isinstance(video, str):
        if args.inputs or getattr(args, 'sample', None):
            raise ValueError('Select a video path or other input selectors')
        path = Path(video).resolve()
        if not path.is_file():
            raise ValueError('Video must be an existing file')
        return [str(path)]
    defaults = recipe.get('video_inputs',
                          ()) if prefer_video else recipe.get('inputs', ())
    if getattr(args, 'sample', None):
        if args.inputs is not None:
            raise ValueError('Select --sample or --input, not both')
        samples = {
            row['id']: row for row in cv.aicore.sample_catalog(recipe['task'])
        }
        inputs = []
        for value in args.sample:
            identity, separator, member = value.partition(':')
            if identity not in samples:
                raise ValueError('Unknown task sample; inspect --list-samples')
            members = samples[identity]['relative_paths']
            selected = ([
                p for p in members if fnmatch.fnmatchcase(p, member)
            ] if separator else [
                p for p in members if Path(p).suffix.lower() in IMAGE_SUFFIXES
            ])
            if not separator:
                preferred = [
                    i['path'] for i in defaults if i['asset'] == identity
                ]
                if preferred:
                    selected = preferred
                elif prefer_video:
                    selected = sorted(
                        p for p in members
                        if Path(p).suffix.lower() in VIDEO_SUFFIXES)[:1]
            if not separator and not selected and len(members) == 1:
                selected = members
            if not selected:
                raise ValueError('Member is not in the verified sample catalog')
            inputs.extend(
                dict(asset=identity, path=p) for p in sorted(selected))
        recipe = dict(recipe, inputs=inputs)
    elif prefer_video and defaults and args.inputs is None:
        recipe = dict(recipe, inputs=defaults)
    if args.inputs is not None:
        paths = [str(Path(p).resolve()) for p in args.inputs]
        if not paths or any(not Path(p).is_file() for p in paths):
            raise ValueError("Every --input must be an existing file")
        return paths
    cache, paths = {}, []
    for item in recipe["inputs"]:
        if item["asset"] not in cache:
            cache[item["asset"]] = cv.aicore.prepare_sample(
                item["asset"], args.data_root)
        relative = Path(item["path"])
        matches = [
            p for p in cache[item["asset"]]
            if Path(p).parts[-len(relative.parts):] == relative.parts
        ]
        if len(matches) != 1:
            raise ValueError("Sample member is not unique: " + item["path"])
        paths.append(matches[0])
    return paths


def read_image(path, *, background=None):
    """Decode native PNG/JPEG and Pillow WebP/BMP with older wheels too."""
    if Path(path).suffix.lower() in (".webp", ".bmp"):
        from PIL import Image

        try:
            with Image.open(path) as source:
                image = np.asarray(source.convert("RGBA"))
        except OSError as error:
            raise ValueError("Example image could not be decoded: " +
                             str(path)) from error
    else:
        image = np.asarray(cv.io.read_image(str(path)))
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Example image must decode as nonempty uint8: " +
                         str(path))
    if image.ndim == 2:
        image = image[:, :, None]
    if image.ndim == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Example image must decode as RGB or RGBA")
    if background is not None and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        image = np.rint(image[:, :, :3] * alpha + background * (1 - alpha))
    return np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)


def read_inputs(args, paths, *, limit_before_stride=False):
    """Decode one bounded video or ordered images without task preprocessing."""
    stride = args.stride if args.stride is not None else 1
    limit = args.max_frames
    if stride < 1 or (limit is not None and limit < 0):
        raise ValueError('Stride must be positive and frame limit nonnegative')
    if any(Path(p).suffix.lower() in VIDEO_SUFFIXES for p in paths):
        if len(paths) != 1:
            raise ValueError('Select one video or an ordered image sequence')
        return _read_video(paths[0],
                           stride=stride,
                           max_frames=limit if limit is not None else 150,
                           max_size=None,
                           limit_before_stride=limit_before_stride)
    indices = np.arange(len(paths))
    end = limit or None
    indices = (indices[:end][::stride]
               if limit_before_stride else indices[::stride][:end])
    return [read_image(paths[i]) for i in indices
           ], dict(source_frame_indices=indices,
                   timestamps=np.arange(len(indices)) / 10)


def show_sequence(args, recipe, results, paths, images, metadata, **options):
    """Keep video predictions, source identity and playback in one window."""
    if len(results) == 1:
        return show_result(args, recipe, results[0], paths, images, **options)
    return show_result(
        args, recipe,
        dict(sequence_results=results, input_images=images, **metadata), paths,
        images, **options)


def show_result(args,
                recipe,
                result,
                paths,
                images=(),
                export=None,
                **visualization_options):
    """Display by default; write predictions only after an export request."""
    if isinstance(result, dict) and "class_names" in recipe:
        result = dict(result, class_names=recipe["class_names"])
    directory = None
    outputs = []
    if args.output_dir or args.save_preview:
        if not hasattr(args, "run_root"):
            root = Path(args.output_dir or "aicore-results")
            root.mkdir(parents=True, exist_ok=True)
            args.run_root = Path(tempfile.mkdtemp(prefix="run-", dir=root))
            args.receipts = []
        directory = args.run_root / str(len(args.receipts))
        outputs = _save_result(result, directory)
        if isinstance(result, dict) and 'world_points' in result:
            export_multi_view(result, directory)
        if export is not None:
            export(directory)
        outputs = sorted(str(path) for path in directory.iterdir())
    row = dict(
        task=recipe["task"],
        recipe=recipe["id"],
        status="ok",
        input_paths=list(paths),
        outputs=outputs,
        timings={"elapsed_ms": (time.perf_counter() - args.started) * 1000})
    if args.save_preview:
        visualize_result(result,
                         images,
                         recipe["id"],
                         output_dir=directory / "preview",
                         **visualization_options)
    if args.visualize:
        visualize_result(result, images, recipe["id"], **visualization_options)
    elif not args.save_preview:
        print(result_summary(result), flush=True)
    if directory is not None:
        args.receipts.append(row)
        report = args.run_root / "report.json"
        report.write_text(json.dumps(args.receipts, indent=2) + "\n",
                          encoding="utf-8")
    print(json.dumps(row, indent=2))
    return directory
