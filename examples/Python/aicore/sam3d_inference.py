# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Prepare a compatible SAM3D model bundle plus MoGe, generate Gaussians and optionally mesh."""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("sam3d", __doc__)
    parser.add_argument("--precision", choices=("f32", "f16", "q8_0", "q4_k"))
    parser.add_argument(
        "--mask",
        action="append",
        help="Optional grayscale mask image; same size as input")
    parser.add_argument(
        '--remove-background',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Build a binary foreground mask with the shared RMBG model')
    parser.add_argument(
        '--rmbg-model',
        help='RMBG asset ID or filename; defaults to its recommended model')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ss-steps", type=int, default=25)
    parser.add_argument("--slat-steps", type=int, default=25)
    parser.add_argument("--no-mesh", action="store_true")
    parser.add_argument("--scene-attributes",
                        action="store_true",
                        help="Return pose and full Gaussian attributes")
    parser.add_argument(
        "--pbr",
        action="store_true",
        help=
        "Generate PBR textures; requires native PBR support and --output-dir")
    parser.add_argument("--pbr-texture-size", type=int, default=0)
    parser.add_argument("--pbr-steps", type=int, default=0)
    parser.add_argument("--strict-ss-attention", action="store_true")
    parser.add_argument("--gs-portable-attention", action="store_true")
    parser.add_argument(
        "--philox-blocks",
        type=int,
        default=0,
        help="Explicit cross-backend Philox sampling grid; 0 uses native default"
    )
    parser.add_argument("--disable-moge-cache", action="store_true")
    parser.add_argument('--assemble-scene', action='store_true')
    parser.add_argument('--no-normalize', action='store_true')
    args = parser.parse_args(argv)
    if args.assemble_scene or (args.mask and len(args.mask) > 1):
        args.assemble_scene = True
        args.scene_attributes = True
    if args.philox_blocks < 0:
        parser.error("--philox-blocks must be nonnegative")
    if args.pbr and args.assemble_scene:
        parser.error("PBR export supports one object per run")
    if args.pbr and (not args.output_dir or args.no_mesh):
        parser.error("--pbr requires --output-dir and mesh decoding")
    recipe = select_recipe(parser, args, "sam3d")
    if recipe is None:
        return 0
    bundle = {
        role: cv.aicore.prepare_model(asset, args.data_root)
        for role, asset in recipe["models"]["bundle"].items()
    }
    directories = {str(Path(path).parent) for path in bundle.values()}
    if len(directories) != 1:
        raise ValueError("SAM3D bundle must share the native model directory")
    moge = cv.aicore.prepare_model(recipe["models"]["moge_path"],
                                   args.data_root)
    precision = args.precision or recipe.get("options", {}).get(
        "precision", "f16")
    paths = input_paths(args, recipe)
    if args.assemble_scene and len(paths) != 1:
        parser.error('--assemble-scene requires one source image')
    masks = [
        np.ascontiguousarray(np.asarray(cv.io.read_image(path)).squeeze(),
                             dtype=np.uint8) for path in (args.mask or [])
    ]
    masks = masks or [None]
    foreground = {}
    if args.remove_background and not args.mask:
        rmbg_recipe = next(row for row in cv.aicore.example_catalog()
                           if row['task'] == 'rmbg' and row['default'])
        rmbg_model = cv.aicore.prepare_model(
            args.rmbg_model or rmbg_recipe['models']['model_path'],
            args.data_root)
        # Release the matting session before loading the SAM3D bundle.
        with cv.aicore.RmbgSession(rmbg_model,
                                   device=args.device,
                                   threads=args.threads) as matting:
            for path in paths:
                image = read_image(path)
                alpha = np.asarray(matting.infer(image).alpha)
                if alpha.shape != image.shape[:2]:
                    raise ValueError(
                        'RMBG alpha must match the source image size')
                foreground[path] = np.ascontiguousarray(alpha > 0,
                                                        dtype=np.uint8) * 255
    with cv.aicore.Sam3DSession(
            directories.pop(),
            device=args.device,
            threads=args.threads,
            precision=precision,
            moge_path=moge,
            seed=args.seed,
            ss_steps=args.ss_steps,
            slat_steps=args.slat_steps,
            scene_attributes=args.scene_attributes,
            pbr=args.pbr,
            pbr_texture_size=args.pbr_texture_size,
            pbr_steps=args.pbr_steps,
            strict_ss_attention=args.strict_ss_attention,
            gs_portable_attention=args.gs_portable_attention,
            philox_blocks=args.philox_blocks,
            disable_moge_cache=args.disable_moge_cache) as session:
        if args.pbr and not session.capabilities & 4:
            parser.error(
                "This installed AICore build does not include SAM3D PBR support"
            )
        for path in paths:
            # Preserve a transparent input's alpha as the native foreground mask.
            image = np.ascontiguousarray(np.asarray(cv.io.read_image(path)))
            output_ply = ""
            if args.pbr:
                # The native PBR pipeline requires an explicit Gaussian PLY export.
                root = Path(args.output_dir).expanduser()
                root.mkdir(parents=True, exist_ok=True)
                output_ply = str(
                    Path(mkdtemp(prefix="sam3d-pbr-", dir=root)) /
                    "gaussians.ply")
            objects = [
                session.generate(
                    image,
                    mask=foreground.get(path) if mask is None else mask,
                    decode_mesh=not args.no_mesh,
                    output_ply=output_ply) for mask in masks
            ]
            result = (cv.aicore.Sam3DSession.assemble_scene(
                objects, normalize=not args.no_normalize)
                      if args.assemble_scene else objects[0])
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
