# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Infer relationships between supplied object boxes, or encode predicates with the text student."""

import json

import cloudViewer as cv
import numpy as np

if __package__ in (None, ""):
    from _common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result
else:
    from ._common import parser_for, select_recipe, input_paths, read_image, read_inputs, show_sequence, show_result


def main(argv=None):
    parser = parser_for("relation", __doc__)
    parser.add_argument("--boxes",
                        type=json.loads,
                        help="Original-image pixel xyxy boxes")
    parser.add_argument("--scores", type=json.loads, default=[])
    parser.add_argument("--masks", help="uint8 (N,H,W) .npy mask array")
    parser.add_argument("--predicates", type=json.loads)
    parser.add_argument("--encode-text", type=json.loads)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--no-decompose", action="store_true")
    args = parser.parse_args(argv)
    if args.text_only and args.encode_text is None and not args.list:
        parser.error("--text-only requires --encode-text")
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
    with cv.aicore.RelationSession(student if args.text_only else model_path,
                                   device=args.device,
                                   threads=args.threads,
                                   vocabulary_path=vocabulary,
                                   names_path=names,
                                   text_student_path=student,
                                   tokenizer_path=tokenizer,
                                   predicates=predicates,
                                   text_only=args.text_only,
                                   top_k=args.top_k,
                                   decompose=not args.no_decompose) as session:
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
                result = session.infer(image,
                                       boxes=boxes,
                                       scores=args.scores,
                                       masks=masks)
                results.append(
                    dict(input_boxes=boxes,
                         relations=result.relations,
                         predicates=result.predicates,
                         spatial=result.spatial,
                         semantic=result.semantic,
                         subjects=result.subjects,
                         objects=result.objects,
                         valid=result.valid,
                         predicate_spatial=result.predicate_spatial,
                         predicate_logits=result.predicate_logits,
                         pair_logits=result.pair_logits,
                         timings=result.timings))
    if results:
        show_sequence(args, recipe, results, paths, images, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
