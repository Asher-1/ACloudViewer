#!/usr/bin/env python3
"""Pinned X-AnyLabeling RF-DETR truth against the existing public typed C ABI.

ONNX Runtime is used only by this validation probe. Model and fixture downloads,
SHA verification, coverage and backend scheduling belong to validate_all.py.
"""
import argparse
import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from runtime_environment import load_shared_library


class View(C.Structure):
    _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                ("height", C.c_int32), ("stride", C.c_size_t),
                ("format", C.c_int)]


class Detection(C.Structure):
    _fields_ = [("class_id", C.c_uint32), ("class_name", C.c_char_p),
                ("score", C.c_float), ("x1", C.c_float), ("y1", C.c_float),
                ("x2", C.c_float), ("y2", C.c_float)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "lib-file", "image", "onnx", "onnx-sha256", "report"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--top-k", type=int, default=300)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 2 or args.warmup < 0 or not 0 < args.top_k <= 300:
        parser.error(
            "requires >=2 measured runs, nonnegative warmup and top-k 1..300")
    if hashlib.sha256(Path(
            args.onnx).read_bytes()).hexdigest() != args.onnx_sha256:
        parser.error("ONNX source SHA-256 mismatch")
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    lib = load_shared_library(Path(args.lib_file))

    def function(name, result, arguments):
        fn = getattr(lib, "aicore_rfdetr_" + name)
        fn.restype, fn.argtypes = result, arguments
        return fn

    options = function("options_new", C.c_void_p, [])()
    function("options_set_device", None,
             [C.c_void_p, C.c_char_p])(options, args.backend.encode())
    function("options_set_threads", None, [C.c_void_p, C.c_int])(options,
                                                                 args.threads)
    ctx = function("load_opts", C.c_void_p,
                   [C.c_char_p, C.c_void_p])(args.model.encode(), options)
    function("options_free", None, [C.c_void_p])(options)
    free = function("free", None, [C.c_void_p])
    error = function("last_error", C.c_char_p, [C.c_void_p])
    if not ctx or not function("is_ready", C.c_int, [C.c_void_p])(ctx):
        message = error(ctx)
        free(ctx)
        raise RuntimeError(message)
    try:
        device = function("context_device", C.c_char_p,
                          [C.c_void_p])(ctx).decode()
        if not device.lower().startswith(args.backend.lower()):
            raise RuntimeError(f"requested {args.backend}, resolved {device}")
        size = function("context_image_size", C.c_uint32, [C.c_void_p])(ctx)
        image = Image.open(args.image).convert("RGB")
        width, height = image.size
        resized = np.asarray(
            image.resize((size, size), Image.Resampling.BILINEAR))
        blob = resized.astype(np.float32) / 255.0
        blob = (blob - np.array([.485, .456, .406], np.float32)) / np.array(
            [.229, .224, .225], np.float32)
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(args.onnx,
                                       options,
                                       providers=["CPUExecutionProvider"])
        outputs = session.run(None, {session.get_inputs()[0].name: blob})
        boxes, logits = outputs[:2]
        scores = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
        indices = np.argsort(-scores)[:args.top_k]
        indices = indices[scores[indices] > args.threshold]
        classes = logits.shape[2]
        selected = boxes[0, indices // classes]
        xyxy = np.concatenate([
            selected[:, :2] - selected[:, 2:] / 2,
            selected[:, :2] + selected[:, 2:] / 2
        ],
                              axis=1)
        xyxy *= np.array([width, height, width, height], np.float32)
        reference = [(int(index % classes), float(scores[index]), box.tolist())
                     for index, box in zip(indices, xyxy)]
        reference_masks = []
        if len(outputs) == 3:
            for index in indices:
                # Upstream resizes mode-F logits using Pillow's default
                # bicubic filter, then thresholds; binary resize differs.
                mask = Image.fromarray(outputs[2][0, index // classes])
                reference_masks.append(
                    np.asarray(mask.resize((width, height))) > 0)
        # Padded BGR view also checks the actual borrowed stride on this path.
        rgb = np.asarray(image)
        bgr = np.zeros((height, width + 7, 3), np.uint8)
        bgr[:, :width] = rgb[:, :, ::-1]
        view = View(bgr.ctypes.data, width, height, bgr.strides[0], 4)
        detect = function(
            "detect_image", C.c_int,
            [C.c_void_p, C.POINTER(View), C.c_float, C.c_uint32])
        count = function("detection_count", C.c_int, [C.c_void_p])
        at = function(
            "detection_at", C.c_int,
            [C.c_void_p, C.c_int, C.POINTER(Detection)])
        mask_at = function("detection_mask", C.c_int, [
            C.c_void_p, C.c_int, C.c_void_p, C.c_int,
            C.POINTER(C.c_int32),
            C.POINTER(C.c_int32)
        ])
        runs = []
        mask_runs = []
        mask_ious = []
        for run in range(args.warmup + args.runs):
            if detect(ctx, C.byref(view), args.threshold, args.top_k):
                raise RuntimeError(error(ctx))
            rows = []
            mask_digests = []
            run_ious = []
            for index in range(count(ctx)):
                row = Detection()
                if at(ctx, index, C.byref(row)):
                    raise RuntimeError("detection read failed")
                rows.append(
                    (row.class_id, row.score, [row.x1, row.y1, row.x2, row.y2]))
                if len(outputs) == 3:
                    mw, mh = C.c_int32(), C.c_int32()
                    length = mask_at(ctx, index, None, 0, C.byref(mw),
                                     C.byref(mh))
                    if (mw.value, mh.value, length) != (width, height,
                                                        width * height):
                        raise RuntimeError("source mask geometry differs")
                    data = np.empty((height, width), np.uint8)
                    if mask_at(ctx, index, data.ctypes.data, length,
                               C.byref(mw), C.byref(mh)) != length:
                        raise RuntimeError("source mask read failed")
                    mask_digests.append(
                        hashlib.sha256(data.tobytes()).hexdigest())
                    if index < len(reference_masks):
                        truth = reference_masks[index]
                        union = int(np.count_nonzero((data != 0) | truth))
                        intersection = int(np.count_nonzero((data != 0) &
                                                            truth))
                        run_ious.append(intersection / union if union else 1.0)
            if run >= args.warmup:
                runs.append(rows)
                mask_runs.append(mask_digests)
                mask_ious.append(run_ious)
        candidate = runs[0]
        count_match = int(len(candidate) == len(reference))
        label_match = int(
            count_match and
            all(c[0] == r[0] for c, r in zip(candidate, reference)))
        score_delta, box_delta = 9.99, 9999.0
        if label_match:
            score_delta = max(
                [abs(c[1] - r[1]) for c, r in zip(candidate, reference)] +
                [0.0])
            box_delta = max([
                abs(a - b)
                for c, r in zip(candidate, reference)
                for a, b in zip(c[2], r[2])
            ] + [0.0])
        report = {
            "model": Path(args.model).name,
            "backend": args.backend,
            "device": device,
            "count_match": count_match,
            "label_match": label_match,
            "max_score_delta": score_delta,
            "max_box_delta_px": box_delta,
            "steady": int(all(rows == candidate for rows in runs[1:])),
            "detections": len(candidate),
            "reference_detections": len(reference),
            "threshold": args.threshold,
            "top_k": args.top_k,
            "source_sha256": args.onnx_sha256,
            "candidate": candidate,
            "reference": reference
        }
        if len(outputs) == 3:
            report.update(mask_geometry_match=1,
                          min_mask_iou=min(mask_ious[0], default=1.0),
                          mean_mask_iou=float(np.mean(mask_ious[0]))
                          if mask_ious[0] else 1.0,
                          reference_nonempty_masks=sum(
                              bool(np.any(m)) for m in reference_masks),
                          masks_steady=int(
                              all(m == mask_runs[0] for m in mask_runs[1:])),
                          mask_ious=mask_ious[0],
                          mask_sha256=mask_runs[0])
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    finally:
        free(ctx)
    print("RF-DETR source comparison recorded")


if __name__ == "__main__":
    main()
