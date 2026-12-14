# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose TRELLIS role-to-path weights for coarse, fine or textured cascade generation."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("trellis", __doc__)
    parser.add_argument("--pipeline",
                        type=int,
                        choices=(0, 1, 2, 3),
                        help="0 auto, 1 coarse, 2 fine, 3 cascade")
    parser.add_argument("--background",
                        type=int,
                        choices=(0, 1, 2, 3),
                        default=0)
    parser.add_argument("--rmbg-model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--texture-steps", type=int, default=12)
    parser.add_argument("--shape-dec-placement",
                        choices=("auto", "cpu", "gpu"),
                        default="auto")
    sdpa = parser.add_mutually_exclusive_group()
    sdpa.add_argument("--sdpa-exact",
                      action="store_true",
                      help="Use the native exact attention policy")
    sdpa.add_argument(
        "--sdpa-flash",
        action="store_true",
        help="Opt into flash attention; may change numerical precision")
    parser.add_argument('--bake-glb', help='Explicit baked GLB output path')
    parser.add_argument('--component-filter', type=int, default=0)
    parser.add_argument('--prepare-print', action='store_true')
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "trellis")
    if recipe is None:
        return 0
    # The native recipe supplies compatible roles; never combine arbitrary model pairs.
    weights = {
        role: cv.aicore.prepare_model(asset, args.data_root)
        for role, asset in recipe["models"]["paths"].items()
    }
    rmbg_id = args.rmbg_model or recipe["models"].get("rmbg_path")
    rmbg = cv.aicore.prepare_model(rmbg_id, args.data_root) if rmbg_id else ""
    pipeline = args.pipeline if args.pipeline is not None else recipe[
        "call"].get("pipeline", 0)
    paths = input_paths(args, recipe)
    with cv.aicore.TrellisSession(weights,
                                  device=args.device,
                                  threads=args.threads,
                                  rmbg_path=rmbg,
                                  shape_dec_placement=args.shape_dec_placement,
                                  sdpa_exact=args.sdpa_exact,
                                  sdpa_flash=args.sdpa_flash) as session:
        for path in paths:
            image = read_image(path, background=255)
            result = session.generate(image,
                                      pipeline=pipeline,
                                      background=args.background,
                                      seed=args.seed,
                                      steps=args.steps,
                                      guidance=args.guidance,
                                      texture_steps=args.texture_steps)
            if args.prepare_print:
                result = session.prepare_print_mesh(
                    result.vertices,
                    result.triangles,
                    pbr=result.pbr if result.pbr.size else None,
                    component_filter=args.component_filter)
            elif args.component_filter:
                result = session.prepare_mesh(
                    result.vertices,
                    result.triangles,
                    pbr=result.pbr if result.pbr.size else None,
                    component_filter=args.component_filter)
            if args.bake_glb:
                from pathlib import Path
                Path(args.bake_glb).write_bytes(
                    session.bake_glb(
                        result.vertices,
                        result.triangles,
                        pbr=result.pbr if result.pbr.size else None,
                        component_filter=args.component_filter))
            show_result(args, recipe, result, [path], [image])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
