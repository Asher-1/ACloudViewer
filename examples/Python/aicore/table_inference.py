# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compose OCR and table structure models into cells, text and HTML."""

from pathlib import Path

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, show_result


def main(argv=None):
    parser = parser_for("table", __doc__)
    parser.add_argument("--use-layout-regions", action="store_true")
    parser.add_argument("--layout-model")
    parser.add_argument("--minimum-region-score", type=float, default=0)
    parser.add_argument("--fallback-region-mask", type=int, default=0)
    parser.add_argument("--cell-join-mode", type=int, default=0)
    parser.add_argument('--export-html', help='Explicit HTML output path')
    parser.add_argument('--export-csv', help='Explicit CSV output path')
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "table")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    if len(paths) != 1 and (args.export_html or args.export_csv):
        parser.error("Explicit table export requires one input image")
    models = recipe["models"]
    detector = cv.aicore.prepare_model(models["detector"], args.data_root)
    recognizer = cv.aicore.prepare_model(models["recognizer"], args.data_root)
    if args.use_layout_regions and not args.layout_model:
        parser.error("--use-layout-regions requires --layout-model")
    layout = cv.aicore.prepare_model(
        args.layout_model, args.data_root) if args.layout_model else ""
    with cv.aicore.OcrSession(detector, recognizer, device=args.device, threads=args.threads,
                               layout_path=layout) as ocr, \
         cv.aicore.TableSession(model_path, device=args.device, threads=args.threads) as table:
        for path in paths:
            image = read_image(path)
            result = table.infer(image,
                                 ocr=ocr,
                                 use_layout_regions=args.use_layout_regions,
                                 minimum_region_score=args.minimum_region_score,
                                 fallback_region_mask=args.fallback_region_mask,
                                 cell_join_mode=args.cell_join_mode)
            if args.export_html:
                Path(args.export_html).write_text('\n'.join(
                    item.html for item in result.tables),
                                                  encoding='utf-8')
            if args.export_csv:
                Path(args.export_csv).write_text('\n'.join(
                    item.csv for item in result.tables),
                                                 encoding='utf-8-sig')

            def export(directory):
                outputs = []
                for i, item in enumerate(result.tables):
                    for suffix, content, encoding in (('html', item.html,
                                                       'utf-8'),
                                                      ('csv', item.csv,
                                                       'utf-8-sig')):
                        target = directory / f'{Path(path).stem}_table{i}.{suffix}'
                        target.write_text(content, encoding=encoding)
                        outputs.append(str(target))
                return outputs

            show_result(args, recipe, result, [path], [image], export=export)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
