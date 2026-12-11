#!/usr/bin/env python3
"""Compare the native YOLOv5/MobileSAM result with the frozen upstream adapter."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

EXPECTED_UPSTREAM_REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"
EXPECTED_SOURCE_SHA256 = {
    "anylabeling/configs/auto_labeling/yolov5s_mobile_sam_vit_h.yaml":
        "73835da932ddff532e21018d3a22d313db0955c43f982e510e04f073dd9f74cd",
    "anylabeling/services/auto_labeling/yolov5_sam.py":
        "0b66f68bead800707cf04b27b5986af8617ca3e0be9506b89e4bc9ad0275cb6b",
    "anylabeling/services/auto_labeling/__base__/yolo.py":
        "8b4dfd8ff45a45c6160e76f1c3b9a382283625b5c99bf2762f03b7fdae694fdc",
    "anylabeling/services/auto_labeling/__base__/sam.py":
        "5d6d98fd45fd240d6febc25cd405254f1737911fabc3c5035bb03a9d9871190f",
    "anylabeling/services/auto_labeling/engines/build_onnx_engine.py":
        "3034ba8576513daac3a18a0f2e25fac8abf2c4617782e3f64e24b219b8f6d800",
}
EXPECTED_MODEL_SHA256 = {
    "detector":
        "8924d3e7ad629fe01ba11bd52f5388619b2c60f4fd16c9fc8ec6061f9f662d68",
    "encoder":
        "2961df55d9092ef6a804796b02a744923797772893fa3de2ad5d9fa26685fd21",
    "decoder":
        "22cf85e35d14182f4b4712364264c06b22edbef63f065189586f080ef4e2f325",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_shapes(path):
    with Path(path).open(encoding="utf-8") as stream:
        document = json.load(stream)
    return document, document.get("shapes", [])


def polygon_mask(points, width, height, cv2, np):
    if len(points) < 4:
        raise ValueError("closed polygon must have at least four vertices")
    polygon = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    return mask


def native_points(shape):
    return [[int(point[0]), int(point[1])] for point in shape["points"]]


def upstream_points(shape):
    return [[int(point.x()), int(point.y())] for point in shape.points]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--minimum-mask-iou", type=float, default=0.98)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4:
        parser.error("--threads must be between 1 and 4")

    for path in (args.config, args.input, args.native, args.detector,
                 args.encoder, args.decoder):
        if not path.is_file():
            parser.error(f"required file does not exist: {path}")

    upstream_root = args.upstream_root.resolve()
    expected_config = (upstream_root /
                       "anylabeling/configs/auto_labeling/"
                       "yolov5s_mobile_sam_vit_h.yaml")
    if args.config.resolve() != expected_config:
        parser.error("--config must be the frozen upstream MobileSAM config")

    revision = subprocess.run(
        ["git", "-C", str(upstream_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True).stdout.strip()
    if revision != EXPECTED_UPSTREAM_REVISION:
        parser.error(f"unexpected upstream revision: {revision}")
    source_hashes = {
        relative: sha256(upstream_root / relative)
        for relative in EXPECTED_SOURCE_SHA256
    }
    for relative, expected in EXPECTED_SOURCE_SHA256.items():
        if source_hashes[relative] != expected:
            parser.error(f"upstream source hash mismatch: {relative}")
    model_hashes = {
        "detector": sha256(args.detector),
        "encoder": sha256(args.encoder),
        "decoder": sha256(args.decoder),
    }
    for role, expected in EXPECTED_MODEL_SHA256.items():
        if model_hashes[role] != expected:
            parser.error(f"pinned source model hash mismatch: {role}")

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(upstream_root))

    import cv2
    import numpy as np
    import onnxruntime as ort
    import yaml
    from anylabeling import config as anylabeling_config
    from PyQt6.QtCore import QCoreApplication
    from PyQt6.QtGui import QImage
    from anylabeling.services.auto_labeling.__base__ import yolo as yolo_base
    from anylabeling.services.auto_labeling import yolov5_sam

    app = QCoreApplication(["qanylabeling-yolov5-mobile-sam-reference"])
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config.update({
        "model_path": str(args.detector.resolve()),
        "encoder_model_path": str(args.encoder.resolve()),
        "decoder_model_path": str(args.decoder.resolve()),
        "config_file": str(args.config.resolve()),
        "max_height": 682,
        "max_width": 1024,
        "target_size": 1024,
    })
    yolo_base.__preferred_device__ = "cpu"
    yolov5_sam.__preferred_device__ = "cpu"

    original_session_options = ort.SessionOptions

    def bounded_session_options():
        options = original_session_options()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        return options

    ort.SessionOptions = bounded_session_options
    try:
        cv2.setNumThreads(args.threads)
        with tempfile.TemporaryDirectory(
                prefix="qanylabeling-mobile-sam-reference-") as temp_dir:
            user_config = Path(temp_dir) / ".xanylabelingrc"
            user_config.write_text("{}\n", encoding="utf-8")
            anylabeling_config.current_config_file = str(user_config)
            model = yolov5_sam.YOLOv5SegmentAnything(
                config, lambda _message: None)
    finally:
        ort.SessionOptions = original_session_options

    image = QImage(str(args.input.resolve()))
    if image.isNull():
        raise ValueError(f"could not decode input image: {args.input}")
    model.output_mode = "polygon"
    model.epsilon = 0.001
    result = model.predict_shapes(image, str(args.input.resolve()))
    source_shapes = result.shapes
    if not all(hasattr(shape, "points") for shape in source_shapes):
        raise ValueError("upstream adapter returned an unexpected shape list")

    native_document, native_shapes = read_shapes(args.native)
    source_labels = [shape.label for shape in source_shapes]
    native_labels = [shape.get("label", "") for shape in native_shapes]
    count_matches = len(source_shapes) == len(native_shapes)
    labels_match = source_labels == native_labels
    per_instance = []
    if count_matches:
        for index, (source_shape, native_shape) in enumerate(
                zip(source_shapes, native_shapes)):
            source_mask = polygon_mask(
                upstream_points(source_shape), image.width(), image.height(),
                cv2, np)
            native_mask = polygon_mask(
                native_points(native_shape), image.width(), image.height(),
                cv2, np)
            intersection = int(np.logical_and(source_mask, native_mask).sum())
            union = int(np.logical_or(source_mask, native_mask).sum())
            iou = intersection / union if union else 1.0
            per_instance.append({
                "index": index,
                "source_label": source_labels[index],
                "native_label": native_labels[index],
                "mask_iou": iou,
                "passed": (source_labels[index] == native_labels[index] and
                           iou >= args.minimum_mask_iou),
            })

    passed = (count_matches and labels_match and bool(per_instance) and
              all(row["passed"] for row in per_instance))
    report = {
        "schema": "qanylabeling.yolov5_mobile_sam_source_comparison.v1",
        "status": "PASS" if passed else "FAIL",
        "backend": "cpu_onnxruntime",
        "threads": args.threads,
        "upstream_root": str(args.upstream_root.resolve()),
        "upstream_revision": revision,
        "upstream_config_sha256": sha256(args.config),
        "upstream_sources": source_hashes,
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "native_result": str(args.native.resolve()),
        "native_result_sha256": sha256(args.native),
        "source_models": {
            "detector": {"path": str(args.detector.resolve()),
                          "sha256": model_hashes["detector"]},
            "encoder": {"path": str(args.encoder.resolve()),
                        "sha256": model_hashes["encoder"]},
            "decoder": {"path": str(args.decoder.resolve()),
                        "sha256": model_hashes["decoder"]},
        },
        "expected_labels": source_labels,
        "observed_labels": native_labels,
        "shape_count_matches": count_matches,
        "label_order_matches": labels_match,
        "minimum_mask_iou": args.minimum_mask_iou,
        "minimum_observed_mask_iou": min(
            (row["mask_iou"] for row in per_instance), default=None),
        "instances": per_instance,
        "native_result_document": {
            key: native_document.get(key)
            for key in ("imagePath", "imageWidth", "imageHeight", "version")
            if key in native_document
        },
    }
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
