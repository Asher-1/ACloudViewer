# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Estimate depth; optionally combine a second metric-depth model. Check result.metric."""

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
    from geometry_visualization import multi_view_data
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result
    from .geometry_visualization import multi_view_data


def main(argv=None):
    parser = parser_for("depth", __doc__)
    parser.add_argument("--metric-model",
                        help="Optional native metric model asset ID")
    parser.add_argument(
        "--multi-view",
        action="store_true",
        help="Infer depth and camera poses jointly for the ordered inputs")
    parser.add_argument("--force-joint-multiview", action="store_true")
    parser.add_argument("--no-fused-graph", action="store_true")
    parser.add_argument("--keep-graph-buffers", action="store_true")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "depth")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    metric_id = args.metric_model or recipe["models"].get("metric_model_path")
    metric_path = cv.aicore.prepare_model(metric_id,
                                          args.data_root) if metric_id else ""
    with cv.aicore.DepthSession(
            model_path,
            device=args.device,
            threads=args.threads,
            metric_model_path=metric_path,
            force_joint_multiview=args.force_joint_multiview,
            fused_graph=not args.no_fused_graph,
            keep_graph_buffers=args.keep_graph_buffers) as session:
        if args.multi_view:
            images = [read_image(path) for path in paths]
            result = session.infer_multi(images)
            show_result(args, recipe, multi_view_data(result, images), paths,
                        images)
            return 0
        for path in paths:
            image = read_image(path)
            result = session.infer(image)
            show_result(args, recipe, result, [path], [image])
            print("depth:", result.depth.shape, "metric:", result.metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
