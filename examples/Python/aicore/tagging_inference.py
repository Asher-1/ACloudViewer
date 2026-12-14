# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""RAM/RAM++ tags or Tag2Text captioning; caption generation requires a Tag2Text model."""

import csv
import json
from pathlib import Path

import cloudViewer as cv

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result


def export_results(directory, results, sources, model, device):
    """Use the RAM plugin's JSON, CSV and text schemas."""
    rows = []
    for result, source in zip(results, sources):
        tags = [{
            key: getattr(tag, key)
            for key in ('index', 'name', 'logit', 'probability', 'threshold',
                        'selected')
        }
                for tag in result.tags]
        rows.append(
            dict(source=source,
                 model=Path(model).name,
                 device=device,
                 caption=result.caption,
                 tags=tags,
                 cpu_precision='auto',
                 timings={
                     name: getattr(result.timings, name)
                     for name in ('valid_fields', 'preprocess_ms',
                                  'inference_ms', 'postprocess_ms', 'e2e_ms')
                 },
                 selected_tags=[tag['name'] for tag in tags if tag['selected']
                               ]))
    (directory / 'ram-results.json').write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (directory / 'ram-results.csv').open('w', encoding='utf-8',
                                              newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow([
            'source', 'model', 'device', 'tag', 'logit', 'probability',
            'threshold', 'selected', 'caption'
        ])
        for row in rows:
            for tag in row['tags']:
                writer.writerow([
                    row['source'], row['model'], row['device'], tag['name'],
                    tag['logit'], tag['probability'], tag['threshold'],
                    int(tag['selected']), row['caption']
                ])
    (directory / 'ram-results.txt').write_text(
        ''.join(row['source'] + '\n' + ' | '.join(row['selected_tags']) + '\n' +
                row['caption'] + '\n\n' for row in rows),
        encoding='utf-8')


def main(argv=None):
    parser = parser_for("tagging", __doc__)
    parser.add_argument("--generate-caption", action="store_true")
    parser.add_argument("--threshold", type=float, default=-1)
    parser.add_argument("--specified-tags", default="")
    parser.add_argument("--threshold-epsilon", type=float, default=0)
    parser.add_argument("--opencv-resize", action="store_true")
    args = parser.parse_args(argv)
    recipe = select_recipe(parser, args, "tagging")
    if recipe is None:
        return 0
    model_path = cv.aicore.prepare_model(recipe["models"]["model_path"],
                                         args.data_root)
    paths = input_paths(args, recipe)
    images, metadata = read_inputs(args, paths)
    results = []

    with cv.aicore.TaggingSession(
            model_path,
            device=args.device,
            threads=args.threads,
            generate_caption=args.generate_caption) as session:
        device = session.device
        for image in images:
            result = session.infer(image,
                                   threshold=args.threshold,
                                   specified_tags=args.specified_tags,
                                   threshold_epsilon=args.threshold_epsilon,
                                   opencv_resize=args.opencv_resize)
            results.append(result)
    if results:
        indices = metadata['source_frame_indices']
        sources = ([
            f'{paths[0]}#frame={index}' for index in indices
        ] if 'source_fps' in metadata else [paths[index] for index in indices])
        show_sequence(args,
                      recipe,
                      results,
                      paths,
                      images,
                      metadata,
                      export=lambda directory: export_results(
                          directory, results, sources, model_path, device))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
