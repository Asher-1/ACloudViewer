# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose DINO, transformer, synthesizer and optional view-generation models into a mesh."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("instantmesh", __doc__)
    parser.add_argument("--rmbg-model")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance", type=float, default=0)
    parser.add_argument("--grid-resolution", type=int, default=0)
    parser.add_argument("--texture-resolution", type=int, default=0)
    parser.add_argument("--bake-texture", action="store_true")
    parser.add_argument(
        "--grid-scale",
        type=float,
        default=0,
        help="Spatial reconstruction grid scale; 0 uses the native default")
    parser.add_argument('--bake-glb', help='Explicit baked GLB output path')
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "instantmesh")
    if recipe is None:
        return 0
    weights = {
        role: cv.aicore.prepare_model(asset, args.data_root)
        for role, asset in recipe["models"]["paths"].items()
    }
    rmbg_id = args.rmbg_model or recipe["models"].get("rmbg_path")
    rmbg = cv.aicore.prepare_model(rmbg_id, args.data_root) if rmbg_id else ""
    paths = input_paths(args, recipe)
    with cv.aicore.InstantMeshSession(weights,
                                      device=args.device,
                                      threads=args.threads,
                                      rmbg_path=rmbg) as session:
        for path in paths:
            image = read_image(path, background=255)
            result = session.generate(
                image,
                steps=args.steps,
                seed=args.seed,
                guidance=args.guidance,
                grid_resolution=args.grid_resolution,
                texture_resolution=args.texture_resolution,
                bake_texture=args.bake_texture,
                grid_scale=args.grid_scale)
            if args.bake_glb:
                from pathlib import Path
                Path(args.bake_glb).write_bytes(
                    session.bake_glb(result.vertices,
                                     result.triangles,
                                     uvs=result.uv if result.uv.size else None,
                                     texture=result.texture
                                     if result.texture.size else None))
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
