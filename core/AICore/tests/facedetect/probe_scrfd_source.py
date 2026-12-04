#!/usr/bin/env python3
"""Pinned upstream SCRFD source truth through the existing FaceDetect C ABI.

ONNX Runtime and extracted upstream methods are offline validation only.
Asset acquisition, backend scheduling and numeric gates belong to validate_all.
"""
import argparse
import ast
import ctypes as C
import hashlib
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from runtime_environment import load_shared_library

SOURCE_SHA = "6289de5b582242f5f187afe9d868ef25f627ae5acec740506a913d62a504079c"
ADAPTER_SHA = "812f94496d1be858db16982eea58d369bcf2213968a1ba7be8fba4fa54b1cde9"


class View(C.Structure):
    _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                ("height", C.c_int32), ("stride", C.c_size_t),
                ("format", C.c_int)]


class Detection(C.Structure):
    _fields_ = [("score", C.c_float), ("x1", C.c_float), ("y1", C.c_float),
                ("x2", C.c_float), ("y2", C.c_float), ("kps", C.c_float * 10)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "lib-file", "image", "onnx", "source-root", "report"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=.5)
    parser.add_argument("--iou", type=float, default=.4)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if (args.runs < 2 or args.warmup < 0 or not 0 <= args.confidence <= 1 or
            not 0 <= args.iou <= 1):
        parser.error(
            "requires >=2 runs, nonnegative warmup and [0,1] thresholds")
    adapter = args.source_root / "anylabeling/services/auto_labeling/scrfd.py"
    for path, expected in [(args.onnx, SOURCE_SHA), (adapter, ADAPTER_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f"pinned source SHA-256 mismatch: {path}")
    import cv2
    import numpy as np
    import onnxruntime as ort

    # Compile only the pinned numeric methods; no Qt/model-manager imports,
    # inference substitutions or independently rewritten preprocessing.
    tree = ast.parse(adapter.read_text())
    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("distance2bbox",
                                                         "distance2kps")
    ]
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "SCRFD")
    cls.bases, cls.decorator_list = [], []
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in (
            "preprocess", "get_anchor_centers", "forward", "nms", "postprocess")
    ]
    nodes.append(cls)
    scope = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(adapter), "exec"),
         scope)
    source = scope["SCRFD"]()
    source.input_width = source.input_height = 640
    source.conf_thres, source.iou_thres = args.confidence, args.iou
    source.max_det, source.use_kps, source.fmc = 0, True, 3
    source.feat_stride_fpn, source.num_anchors = [8, 16, 32], 2
    source.center_cache = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(args.onnx),
                                   options,
                                   providers=["CPUExecutionProvider"])
    source.input_name = session.get_inputs()[0].name
    source.net = types.SimpleNamespace(
        get_ort_inference=lambda inputs, extract: session.run(None, inputs))
    lib = load_shared_library(args.lib_file)

    def function(name, result, arguments):
        fn = getattr(lib, "aicore_facedetect_" + name)
        fn.restype, fn.argtypes = result, arguments
        return fn

    buf, width, height = C.POINTER(C.c_uint8)(), C.c_int32(), C.c_int32()
    if function("load_path_rgb", C.c_int, [
            C.c_char_p,
            C.POINTER(C.POINTER(C.c_uint8)),
            C.POINTER(C.c_int32),
            C.POINTER(C.c_int32)
    ])(str(args.image).encode(), C.byref(buf), C.byref(width), C.byref(height)):
        raise RuntimeError("failed to decode real input")
    rgb = np.ctypeslib.as_array(buf, shape=(height.value * width.value * 3,))
    rgb = rgb.reshape(height.value, width.value, 3).copy()
    function("free_buffer", None, [C.c_void_p])(buf)
    blob, scale = source.preprocess(rgb)
    boxes, landmarks = source.postprocess(blob, scale)
    reference = np.column_stack(
        [boxes[:, 4], boxes[:, :4],
         landmarks.reshape(-1, 10)]).tolist() if len(boxes) else []
    options = function("options_new", C.c_void_p, [])()
    function("options_set_device", None,
             [C.c_void_p, C.c_char_p])(options, args.backend.encode())
    function("options_set_threads", None, [C.c_void_p, C.c_int])(options,
                                                                 args.threads)
    ctx = function("load_opts", C.c_void_p,
                   [C.c_char_p, C.c_void_p])(str(args.model).encode(), options)
    function("options_free", None, [C.c_void_p])(options)
    error = function("last_error", C.c_char_p, [C.c_void_p])
    free = function("free", None, [C.c_void_p])
    try:
        if not ctx or not function("is_ready", C.c_int, [C.c_void_p])(ctx):
            raise RuntimeError(error(ctx))
        device = function("context_device", C.c_char_p,
                          [C.c_void_p])(ctx).decode()
        if not device.lower().startswith(args.backend.lower()):
            raise RuntimeError(f"requested {args.backend}, resolved {device}")
        thresholds = function("set_detection_thresholds", C.c_int,
                              [C.c_void_p, C.c_float, C.c_float])
        if thresholds(ctx, args.confidence, args.iou):
            raise RuntimeError(error(ctx))
        # Reject invalid updates without changing the accepted thresholds.
        for confidence, iou in [(float("nan"), .4), (.5, -1), (2, .4)]:
            if thresholds(ctx, confidence, iou) != -1:
                raise RuntimeError("invalid thresholds were accepted")
        bgr = np.zeros((height.value, width.value + 7, 3), np.uint8)
        bgr[:, :width.value] = rgb[:, :, ::-1]
        view = View(bgr.ctypes.data, width.value, height.value, bgr.strides[0],
                    4)
        detect = function("detect_image", C.c_int,
                          [C.c_void_p, C.POINTER(View)])
        count = function("detection_count", C.c_size_t, [C.c_void_p])
        at = function("detection_at", C.c_int,
                      [C.c_void_p, C.c_size_t,
                       C.POINTER(Detection)])
        runs = []
        for run in range(args.warmup + args.runs):
            if detect(ctx, C.byref(view)):
                raise RuntimeError(error(ctx))
            rows = []
            for index in range(count(ctx)):
                row = Detection()
                if at(ctx, index, C.byref(row)):
                    raise RuntimeError("typed detection read failed")
                rows.append(
                    [row.score, row.x1, row.y1, row.x2, row.y2, *row.kps])
            if run >= args.warmup:
                runs.append(rows)
        candidate = runs[0]
        match = len(candidate) == len(reference)
        error_values = np.abs(np.asarray(candidate) - np.asarray(reference)) \
            if match and candidate else np.zeros((1, 15))
        report = {
            "model":
                args.model.name,
            "backend":
                args.backend,
            "device":
                device,
            "source_sha256":
                SOURCE_SHA,
            "adapter_sha256":
                ADAPTER_SHA,
            "confidence":
                args.confidence,
            "iou":
                args.iou,
            "count_match":
                int(match),
            "detections":
                len(candidate),
            "reference_detections":
                len(reference),
            "max_score_delta":
                float(error_values[:, 0].max()) if match else 9.99,
            "max_box_delta_px":
                float(error_values[:, 1:5].max()) if match else 9999.,
            "max_landmark_delta_px":
                float(error_values[:, 5:].max()) if match else 9999.,
            "steady":
                int(all(rows == candidate for rows in runs[1:])),
            "candidate":
                candidate,
            "reference":
                reference
        }
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        free(ctx)
    print("SCRFD source comparison recorded")


if __name__ == "__main__":
    main()
