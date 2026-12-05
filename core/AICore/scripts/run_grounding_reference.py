#!/usr/bin/env python3
"""Run pinned upstream GroundingDINO preprocessing, ONNX and postprocessing.

Only the original computational class is loaded from the pinned source AST;
the Qt application's import-time initialization is unnecessary for this oracle.
No class methods are rewritten. ONNX Runtime is reference-only and explicitly
uses its CPU provider. Raw inputs and outputs accompany the typed predictions.
"""

import argparse
import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from digest_utils import sha256_file as sha256

UPSTREAM_REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"
SOURCE_DIGESTS = {
    "anylabeling/services/auto_labeling/__base__/grounding_dino.py":
        "890d1854d5dada4835157a332e0f32bf2b66c26521fadaa40dd7504f9c1db8b6",
    "anylabeling/services/auto_labeling/utils/general.py":
        "75279cdecee47d833593d2a16c60837a847bbf8f4a935f068e2d008858737186",
    "anylabeling/services/auto_labeling/configs/bert/bert_base_uncased_tokenizer.json":
        "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
}
MODEL_DIGESTS = {
    "swint": "e31ff941eab79c26b038d35e6cf3fb948242bfeabec8533f421c3edfa58c3430",
    "swinb": "52395262ad790d15e83c8073c332332063b3e0b5e63fa82825e1fdbaaf113061",
    "fused": "d0d1fa1e7b0c1536c88d2359f4182801d83abf093f11aa3b5dcdb8668b8cb6c6"
}
PIPELINE_SOURCE = "anylabeling/services/auto_labeling/grounding_sam.py"
PIPELINE_DIGEST = "7dd0ba6eba4fb6afd36a4242c9d5c3c96cbdac78dd9da21ce3619afd73088b37"


def computational_class(source):
    namespace = {
        "cv2": cv2,
        "np": np,
        "Tokenizer": Tokenizer,
        "Dict": Dict,
        "List": List,
        "Tuple": Tuple,
        "logger": logging.getLogger(__name__),
    }
    names = ("Args", "GroundingDINOBase")
    for filename, name in zip(list(SOURCE_DIGESTS)[1::-1], names):
        path = source / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definition = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == name)
        exec(
            compile(ast.Module(body=[definition], type_ignores=[]), str(path),
                    "exec"), namespace)
    return namespace["GroundingDINOBase"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--text", default="person . bus . car .")
    parser.add_argument("--box-threshold", default=0.35, type=float)
    parser.add_argument("--text-threshold", default=0.25, type=float)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    for filename, digest in SOURCE_DIGESTS.items():
        if sha256(args.source / filename) != digest:
            raise ValueError("upstream source SHA-256 mismatch: " + filename)
    model_digest = sha256(args.model)
    if model_digest not in MODEL_DIGESTS.values():
        raise ValueError("GroundingDINO ONNX SHA-256 mismatch")
    fused = model_digest == MODEL_DIGESTS["fused"]
    base = computational_class(args.source)
    tokenizer = Tokenizer.from_file(str(args.source / list(SOURCE_DIGESTS)[2]))
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode reference image")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tokenized, mask, positions, caption = base.encode_text(
        args.text, tokenizer, 256)
    inputs = {
        "img": base.preprocess_image(image, (1200, 800)),
        "input_ids": tokenized["input_ids"].astype(np.int64),
        "attention_mask": tokenized["attention_mask"].astype(bool),
        "position_ids": positions.astype(np.int64),
        "token_type_ids": tokenized["token_type_ids"].astype(np.int64),
        "text_token_mask": mask.astype(bool),
    }
    if fused:
        path = args.source / PIPELINE_SOURCE
        if sha256(path) != PIPELINE_DIGEST:
            raise ValueError("GroundingSAM source SHA-256 mismatch")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owner = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "GroundingSAM")
        methods = [
            node for node in owner.body
            if isinstance(node, ast.FunctionDef) and node.name in (
                "preprocess", "postprocess")
        ]
        namespace = dict(np=np, GroundingDINOBase=base)
        exec(
            compile(ast.Module(body=methods, type_ignores=[]), str(path),
                    "exec"), namespace)
        context = SimpleNamespace(target_size=(1200, 800),
                                  net=SimpleNamespace(tokenizer=tokenizer,
                                                      max_text_len=256),
                                  box_threshold=args.box_threshold,
                                  text_threshold=args.text_threshold)
        _, inputs, caption = namespace["preprocess"](context, image, args.text)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(args.model),
                                   sess_options=options,
                                   providers=["CPUExecutionProvider"])
    logits, boxes = session.run(None, inputs)
    if fused:
        selected, phrases = namespace["postprocess"](context, (logits, boxes),
                                                     caption)
    else:
        selected, phrases = base.decode_predictions(logits,
                                                    boxes,
                                                    caption,
                                                    tokenizer,
                                                    args.box_threshold,
                                                    args.text_threshold,
                                                    apply_sigmoid=True)
    selected = base.rescale_boxes(selected, image.shape[0], image.shape[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = args.output.with_suffix(".npz")
    np.savez(arrays, **inputs, logits=logits, boxes=boxes)
    raw = {}
    for name, values in (("boxes", boxes), ("logits", logits)):
        path = args.output.with_suffix("." + name + ".f32")
        values.astype("<f4").tofile(path)
        raw[name] = dict(path=path.name,
                         shape=list(values.shape),
                         sha256=sha256(path))
    result = {
        "raw":
            raw,
        "upstream_revision":
            UPSTREAM_REVISION,
        "source_digests":
            SOURCE_DIGESTS,
        "model_sha256":
            model_digest,
        "logits_kind":
            "probabilities" if fused else "logits",
        "pipeline_source_digest":
            PIPELINE_DIGEST if fused else None,
        "image_sha256":
            sha256(args.image),
        "provider":
            session.get_providers(),
        "intra_op_num_threads":
            options.intra_op_num_threads,
        "inter_op_num_threads":
            options.inter_op_num_threads,
        "execution_mode":
            "ORT_SEQUENTIAL",
        "onnxruntime_version":
            ort.__version__,
        "opencv_version":
            cv2.__version__,
        "caption":
            caption,
        "input_ids":
            inputs["input_ids"].tolist(),
        "box_threshold":
            args.box_threshold,
        "text_threshold":
            args.text_threshold,
        "arrays": {
            "path": arrays.name,
            "sha256": sha256(arrays)
        },
        "detections": [{
            "label": phrase,
            "score": float(score),
            "box": box.tolist()
        } for box, (phrase, score) in zip(selected, phrases)],
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) +
                           "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
