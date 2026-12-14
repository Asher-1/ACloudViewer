# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Infer relationships between supplied object boxes, or encode predicates with the text student."""

import csv
import json
from contextlib import ExitStack
from pathlib import Path

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result


def export_results(directory, results, sources, model, device, detector):
    """Write the RelateAnything plugin's result schemas."""
    rows = []
    for result, source in zip(results, sources):
        names = result['labels']

        def edges(values, kind):
            return [
                dict(subject=edge.subject,
                     object=edge.object,
                     predicate_index=edge.predicate,
                     subject_name=f'{names[edge.subject]} #{edge.subject}',
                     object_name=f'{names[edge.object]} #{edge.object}',
                     predicate=result['predicates'][edge.predicate],
                     type=kind,
                     score=edge.score) for edge in values
            ]

        spatial = edges(result['spatial'], 'spatial')
        semantic = edges(result['semantic'], 'semantic')
        relations = edges(result['relations'], 'relation')
        if spatial or semantic:
            relations = sorted(spatial + semantic,
                               key=lambda edge: edge['score'],
                               reverse=True)
        rows.append(
            dict(
                source=source,
                model=Path(model).name,
                device=device,
                detector=Path(detector).name if detector else '',
                object_source='detection' if detector else 'supplied',
                temporal=False,
                tracks=[],
                objects=[
                    dict(
                        index=i,
                        name=label,
                        score=result['scores'][i] if result['scores'] else None,
                        box=list(box))
                    for i, (label,
                            box) in enumerate(zip(names, result['input_boxes']))
                ],
                relations=relations,
                spatial=spatial,
                semantic=semantic))
    (directory / 'relate-results.json').write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (directory / 'relate-results.csv').open('w',
                                                 encoding='utf-8',
                                                 newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['source', 'subject', 'predicate', 'object', 'score'])
        for row in rows:
            for edge in row['relations']:
                writer.writerow([
                    row['source'], edge['subject_name'], edge['predicate'],
                    edge['object_name'], edge['score']
                ])
    (directory / 'relate-results.txt').write_text(''.join(
        f"{row['source']}: {edge['subject_name']} {edge['predicate']} "
        f"{edge['object_name']} ({edge['score']:.5g})\n"
        for row in rows
        for edge in row['relations']),
                                                  encoding='utf-8')


def main(argv=None):
    parser = parser_for("relation", __doc__)
    parser.add_argument("--boxes",
                        type=json.loads,
                        help="Original-image pixel xyxy boxes")
    parser.add_argument("--scores", type=json.loads, default=[])
    parser.add_argument("--masks", help="uint8 (N,H,W) .npy mask array")
    parser.add_argument('--labels',
                        type=json.loads,
                        help='Names for supplied boxes')
    parser.add_argument('--detector', choices=('yolo', 'rfdetr'))
    parser.add_argument('--detector-model', help='Registered detector model ID')
    parser.add_argument('--detector-threshold', type=float, default=.5)
    parser.add_argument("--predicates", type=json.loads)
    parser.add_argument("--encode-text", type=json.loads)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--no-decompose", action="store_true")
    parser.add_argument('--relation-threshold', type=float, default=.45)
    parser.add_argument('--spatial-threshold', type=float, default=.42)
    parser.add_argument('--max-relations', type=int, default=8)
    parser.add_argument('--max-spatial', type=int, default=3)
    parser.add_argument('--max-boxes', type=int, default=24)
    args = parser.parse_args(argv)
    if args.text_only and args.encode_text is None and not args.list:
        parser.error("--text-only requires --encode-text")
    if args.detector and (args.text_only or args.boxes is not None or
                          args.masks or args.scores):
        parser.error(
            '--detector requires image inference without supplied objects')
    if bool(args.detector) != bool(args.detector_model):
        parser.error(
            '--detector and --detector-model must be supplied together')
    if not 0 <= args.detector_threshold <= 1:
        parser.error('--detector-threshold must be between 0 and 1')
    if not (0 <= args.relation_threshold <= 1 and
            0 <= args.spatial_threshold <= 1):
        parser.error('Relation thresholds must be between 0 and 1')
    if args.max_boxes < 2 or args.max_relations < 0 or args.max_spatial < 0:
        parser.error('Invalid object or relation limits')
    recipe = select_recipe(parser, args, "relation")
    if recipe is None:
        return 0
    model_path = "" if args.text_only else cv.aicore.prepare_model(
        recipe["models"]["model_path"], args.data_root)
    paths = [] if args.text_only else input_paths(args, recipe)
    images, metadata = read_inputs(args, paths)
    results = []
    models = recipe["models"]
    vocabulary = cv.aicore.prepare_model(
        models["vocabulary_path"],
        args.data_root) if "vocabulary_path" in models else ""
    names = cv.aicore.prepare_model(
        models["names_path"], args.data_root) if "names_path" in models else ""
    student = cv.aicore.prepare_model(
        models["text_student_path"],
        args.data_root) if "text_student_path" in models else ""
    tokenizer = cv.aicore.prepare_model(
        models["tokenizer_path"],
        args.data_root) if "tokenizer_path" in models else ""
    predicates = args.predicates if args.predicates is not None else recipe.get(
        "options", {}).get("predicates", [])
    detector_path = cv.aicore.prepare_model(
        args.detector_model, args.data_root) if args.detector else ''
    with ExitStack() as stack:
        detector = None
        if args.detector:
            factory = cv.aicore.YoloSession if args.detector == 'yolo' else cv.aicore.RfdetrSession
            options = dict(device=args.device, threads=args.threads)
            if args.detector == 'yolo':
                options['confidence'] = args.detector_threshold
            detector = stack.enter_context(factory(detector_path, **options))
        session = stack.enter_context(
            cv.aicore.RelationSession(student if args.text_only else model_path,
                                      device=args.device,
                                      threads=args.threads,
                                      vocabulary_path=vocabulary,
                                      names_path=names,
                                      text_student_path=student,
                                      tokenizer_path=tokenizer,
                                      predicates=predicates,
                                      text_only=args.text_only,
                                      top_k=args.top_k,
                                      decompose=not args.no_decompose))
        device = session.device
        if args.encode_text is not None:
            result = session.encode_text(args.encode_text)
            show_result(args, recipe, result, [])
        if not args.text_only:
            for image in images:
                boxes = args.boxes
                if boxes is None:
                    h, w = image.shape[:2]
                    boxes = [[x0 * w, y0 * h, x1 * w, y1 * h]
                             for x0, y0, x1, y1 in recipe["call"].get(
                                 "relative_boxes", [])]
                masks = np.load(args.masks,
                                allow_pickle=False) if args.masks else None
                labels = args.labels or ['Object'] * len(boxes)
                scores = args.scores
                if detector is not None:
                    detected = detector.detect(
                        image) if args.detector == 'yolo' else detector.detect(
                            image, threshold=args.detector_threshold)
                    accepted = [(i, item)
                                for i, item in enumerate(detected.detections)
                                if item.score >= args.detector_threshold]
                    selection = cv.aicore.select_relation_objects(
                        [[item.x1, item.y1, item.x2, item.y2]
                         for _, item in accepted],
                        [item.score for _, item in accepted],
                        image.shape[1],
                        image.shape[0],
                        max_boxes=args.max_boxes)
                    accepted = [accepted[i] for i in selection]
                    boxes = [[item.x1, item.y1, item.x2, item.y2]
                             for _, item in accepted]
                    scores = [item.score for _, item in accepted]
                    labels = [detected.labels[i] for i, _ in accepted]
                    masks = np.asarray(
                        [detected.masks[i].alpha for i, _ in accepted],
                        dtype=np.uint8) if (hasattr(detected, 'masks') and
                                            len(detected.masks) and
                                            accepted) else None
                if len(labels) != len(boxes):
                    parser.error('--labels must match the object count')
                if scores and len(scores) != len(boxes):
                    parser.error('--scores must match the object count')
                if len(boxes) > args.max_boxes:
                    parser.error('Object count exceeds --max-boxes')
                if len(boxes) < 2:
                    results.append(
                        dict(input_boxes=boxes,
                             labels=labels,
                             scores=scores,
                             relations=[],
                             predicates=[],
                             spatial=[],
                             semantic=[]))
                    continue
                # Detector confidences affect selection rank, not head scores.
                # Detected masks are overlays; only supplied masks reach the head.
                result = session.infer(
                    image,
                    boxes=boxes,
                    masks=masks if detector is None else None)
                selected = result.select_edges(
                    scores=scores,
                    threshold=args.relation_threshold,
                    spatial_threshold=args.spatial_threshold,
                    max_relations=args.max_relations,
                    max_spatial=args.max_spatial)
                decomposed = bool(result.spatial or result.semantic)
                results.append(
                    dict(
                        input_boxes=boxes,
                        labels=labels,
                        scores=scores,
                        relations=[edge for edge, _ in selected],
                        predicates=result.predicates,
                        spatial=[edge for edge, spatial in selected if spatial]
                        if decomposed else [],
                        semantic=[
                            edge for edge, spatial in selected if not spatial
                        ] if decomposed else [],
                        subjects=result.subjects,
                        objects=result.objects,
                        valid=result.valid,
                        predicate_spatial=result.predicate_spatial,
                        predicate_logits=result.predicate_logits,
                        pair_logits=result.pair_logits,
                        timings=result.timings))
    if results:
        indices = metadata['source_frame_indices']
        sources = ([
            f'{paths[0]}#frame={index}' for index in indices
        ] if 'source_fps' in metadata else [paths[index] for index in indices])
        show_sequence(
            args,
            recipe,
            results,
            paths,
            images,
            metadata,
            export=lambda directory: export_results(
                directory, results, sources, model_path, device, detector_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
