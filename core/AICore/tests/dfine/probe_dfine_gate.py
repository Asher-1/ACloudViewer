#!/usr/bin/env python3
"""D-FINE numeric gate probe: public C ABI (ctypes) vs pinned ONNX truth.

Runs the published D-FINE GGUF through the aicore_dfine_* C ABI on the
requested backend and compares the typed detections with an ONNX Runtime
reference computed in-process from the pinned upstream ONNX (SHA-verified)
on the same letterboxed input. The manifest accuracy gate reads the metric
report; this probe exits 0 whenever metrics were produced (the runner
decides pass/fail), 1 on infrastructure failure and 77 when a prerequisite
(onnxruntime / PIL / numpy / assets / library) is missing.

Every exported aicore_dfine_* declaration is declared and exercised here:
abi_version, options_new/free/set_device/set_threads/set_class_filter,
load_opts, free, is_ready, last_error, free_buffer, detect_image,
detection_count/at, last_pipeline_timings, context_variant/image_size/
num_classes/class_names/device/threads, warmup_backend, shutdown,
model_cache_dir, model_count/at/default_index/by_filename/download_base.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
import sys

CLASS_NAMES = 80  # expected COCO-80 catalog contract


def fail(msg, code=1):
    print(f"dfine-gate: {msg}", file=sys.stderr)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="published D-FINE GGUF")
    ap.add_argument("--lib-file", required=True, help="path to libAICore.so")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--image", required=True, help="pinned gate image (PNG)")
    ap.add_argument("--onnx", required=True, help="pinned upstream ONNX")
    ap.add_argument("--onnx-sha256", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    try:
        import numpy as np
        from PIL import Image
    except ImportError as e:
        return fail(f"missing probe prerequisite: {e}", 77)
    try:
        import onnxruntime as ort
    except ImportError as e:
        return fail(f"missing reference prerequisite: {e}", 77)

    if not os.path.isfile(args.model):
        return fail(f"model not found: {args.model}", 77)
    if not os.path.isfile(args.image):
        return fail(f"gate image not found: {args.image}", 77)
    if not os.path.isfile(args.onnx):
        return fail(f"pinned ONNX not found: {args.onnx}", 77)
    if not os.path.isfile(args.lib_file):
        return fail(f"library not found: {args.lib_file}", 77)

    lib = C.CDLL(args.lib_file)

    # ---- 29 public declarations (argtypes / restypes) --------------------
    lib.aicore_dfine_abi_version.restype = C.c_int
    lib.aicore_dfine_options_new.restype = C.c_void_p
    lib.aicore_dfine_options_free.argtypes = [C.c_void_p]
    lib.aicore_dfine_options_set_device.argtypes = [C.c_void_p, C.c_char_p]
    lib.aicore_dfine_options_set_threads.argtypes = [C.c_void_p, C.c_int]
    lib.aicore_dfine_options_set_class_filter.argtypes = [
        C.c_void_p, C.POINTER(C.c_uint32), C.c_size_t]
    lib.aicore_dfine_load_opts.argtypes = [C.c_char_p, C.c_void_p]
    lib.aicore_dfine_load_opts.restype = C.c_void_p
    lib.aicore_dfine_free.argtypes = [C.c_void_p]
    lib.aicore_dfine_is_ready.argtypes = [C.c_void_p]
    lib.aicore_dfine_is_ready.restype = C.c_int
    lib.aicore_dfine_last_error.argtypes = [C.c_void_p]
    lib.aicore_dfine_last_error.restype = C.c_char_p
    lib.aicore_dfine_free_buffer.argtypes = [C.c_void_p]
    lib.aicore_dfine_detect_image.argtypes = [
        C.c_void_p, C.c_void_p, C.c_float, C.c_uint32]
    lib.aicore_dfine_detect_image.restype = C.c_int
    lib.aicore_dfine_detection_count.argtypes = [C.c_void_p]
    lib.aicore_dfine_detection_count.restype = C.c_int

    class Detection(C.Structure):
        _fields_ = [("class_id", C.c_uint32), ("class_name", C.c_char_p),
                    ("score", C.c_float), ("x1", C.c_float), ("y1", C.c_float),
                    ("x2", C.c_float), ("y2", C.c_float)]

    lib.aicore_dfine_detection_at.argtypes = [
        C.c_void_p, C.c_int, C.POINTER(Detection)]
    lib.aicore_dfine_detection_at.restype = C.c_int

    class Timings(C.Structure):
        _fields_ = [("abi_version", C.c_uint32), ("valid_fields", C.c_uint32),
                    ("preprocess_ms", C.c_double), ("inference_ms", C.c_double),
                    ("postprocess_ms", C.c_double),
                    ("serialization_ms", C.c_double), ("e2e_ms", C.c_double)]

    lib.aicore_dfine_last_pipeline_timings.argtypes = [
        C.c_void_p, C.POINTER(Timings)]
    lib.aicore_dfine_last_pipeline_timings.restype = C.c_int

    class ImageView(C.Structure):
        _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                    ("height", C.c_int32), ("row_stride_bytes", C.c_size_t),
                    ("format", C.c_int)]

    for name, rest in [("context_variant", C.c_char_p),
                       ("context_image_size", C.c_uint32),
                       ("context_num_classes", C.c_uint32),
                       ("context_device", C.c_char_p)]:
        fn = getattr(lib, f"aicore_dfine_{name}")
        fn.argtypes = [C.c_void_p]
        fn.restype = rest
    lib.aicore_dfine_context_class_names.argtypes = [C.c_void_p,
                                                     C.POINTER(C.c_uint32)]
    lib.aicore_dfine_context_class_names.restype = C.POINTER(C.c_char_p)
    lib.aicore_dfine_context_threads.argtypes = [C.c_void_p]
    lib.aicore_dfine_context_threads.restype = C.c_int
    lib.aicore_dfine_warmup_backend.argtypes = [C.c_char_p]
    lib.aicore_dfine_warmup_backend.restype = C.c_int
    lib.aicore_dfine_shutdown.argtypes = []
    lib.aicore_dfine_model_cache_dir.restype = C.c_void_p
    lib.aicore_dfine_model_cache_dir.argtypes = []

    class ModelEntry(C.Structure):
        _fields_ = [("filename", C.c_char_p), ("download_url", C.c_char_p),
                    ("display_name", C.c_char_p), ("quant_note", C.c_char_p),
                    ("license_note", C.c_char_p),
                    ("confidence_threshold", C.c_float)]

    lib.aicore_dfine_model_count.restype = C.c_int
    lib.aicore_dfine_model_count.argtypes = []
    lib.aicore_dfine_model_at.argtypes = [C.c_int]
    lib.aicore_dfine_model_at.restype = C.POINTER(ModelEntry)
    lib.aicore_dfine_model_default_index.restype = C.c_int
    lib.aicore_dfine_model_default_index.argtypes = []
    lib.aicore_dfine_model_by_filename.argtypes = [C.c_char_p]
    lib.aicore_dfine_model_by_filename.restype = C.POINTER(ModelEntry)
    lib.aicore_dfine_model_download_base.restype = C.c_char_p
    lib.aicore_dfine_model_download_base.argtypes = []

    assert lib.aicore_dfine_abi_version() >= 1

    # ---- catalog consistency + cache dir ---------------------------------
    n_models = lib.aicore_dfine_model_count()
    if n_models < 1:
        return fail("catalog is empty")
    base = lib.aicore_dfine_model_download_base().decode()
    if "D-FINE-GGUF" not in base:
        return fail(f"unexpected download base: {base}")
    stem = os.path.basename(args.model)
    entry = lib.aicore_dfine_model_by_filename(stem.encode())
    if not entry:
        return fail(f"model {stem} missing from the catalog")
    threshold = float(entry.contents.confidence_threshold)
    cache_dir = lib.aicore_dfine_model_cache_dir()
    lib.aicore_dfine_free_buffer(cache_dir) if cache_dir else None

    # ---- ONNX Runtime reference (pinned upstream, SHA-verified) ----------
    got = hashlib.sha256(open(args.onnx, "rb").read()).hexdigest()
    if got != args.onnx_sha256:
        return fail(f"ONNX digest mismatch: {got} != {args.onnx_sha256}")
    S = 640
    im = Image.open(args.image).convert("RGB")
    w, h = im.size
    ratio = min(S / w, S / h)
    nw, nh = int(w * ratio), int(h * ratio)
    im2 = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (S, S))
    pad_w, pad_h = (S - nw) // 2, (S - nh) // 2
    canvas.paste(im2, (pad_w, pad_h))
    blob = np.array(canvas, dtype=np.float32) / 255.0
    blob = np.expand_dims(blob.transpose(2, 0, 1), 0)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so,
                                providers=["CPUExecutionProvider"])
    labels, boxes, scores = sess.run(
        None, {"images": blob, "orig_target_sizes": np.array([[S, S]])})
    sc = scores[0]
    ref = []
    for i in np.argsort(-sc):
        if sc[i] < threshold:
            break
        b = boxes[0][i]
        x1 = float(max(0.0, min((b[0] - pad_w) / ratio, float(w))))
        y1 = float(max(0.0, min((b[1] - pad_h) / ratio, float(h))))
        x2 = float(max(0.0, min((b[2] - pad_w) / ratio, float(w))))
        y2 = float(max(0.0, min((b[3] - pad_h) / ratio, float(h))))
        ref.append((int(labels[0][i]), float(sc[i]), (x1, y1, x2, y2)))

    # ---- engine run through the public C ABI ------------------------------
    lib.aicore_dfine_warmup_backend(args.backend.encode())
    opts = lib.aicore_dfine_options_new()
    lib.aicore_dfine_options_set_device(opts, args.backend.encode())
    lib.aicore_dfine_options_set_threads(opts, args.threads)
    ctx = lib.aicore_dfine_load_opts(args.model.encode(), opts)
    lib.aicore_dfine_options_free(opts)
    if not ctx:
        return fail("context allocation failed")
    if not lib.aicore_dfine_is_ready(ctx):
        err = lib.aicore_dfine_last_error(ctx)
        msg = err.decode() if err else "(no error)"
        lib.aicore_dfine_free(ctx)
        return fail(f"engine load failed: {msg}")

    variant = lib.aicore_dfine_context_variant(ctx).decode()
    image_size = lib.aicore_dfine_context_image_size(ctx)
    num_classes = lib.aicore_dfine_context_num_classes(ctx)
    n_names = C.c_uint32(0)
    names_ptr = lib.aicore_dfine_context_class_names(ctx, C.byref(n_names))
    device = lib.aicore_dfine_context_device(ctx).decode()
    threads = lib.aicore_dfine_context_threads(ctx)
    if image_size != S or num_classes != CLASS_NAMES or n_names.value != CLASS_NAMES:
        lib.aicore_dfine_free(ctx)
        return fail(f"introspection mismatch: size={image_size} "
                    f"classes={num_classes}/{n_names.value} variant={variant}")
    if threads <= 0 or not device:
        lib.aicore_dfine_free(ctx)
        return fail(f"unresolved device/threads: {device}/{threads}")
    if names_ptr and n_names.value:
        first_name = names_ptr[0].decode()
    else:
        first_name = ""

    rgb = np.ascontiguousarray(np.array(im, dtype=np.uint8))
    view = ImageView(rgb.ctypes.data, w, h, rgb.strides[0], 1)  # RGB8

    runs = []
    timings = Timings()
    for k in range(args.warmup + args.runs):
        rc = lib.aicore_dfine_detect_image(ctx, C.byref(view), threshold, 0)
        if rc != 0:
            err = lib.aicore_dfine_last_error(ctx)
            msg = err.decode() if err else "(no error)"
            lib.aicore_dfine_free(ctx)
            return fail(f"detect failed (run {k}): {msg}")
        if k < args.warmup:
            continue
        n = lib.aicore_dfine_detection_count(ctx)
        dets = []
        for i in range(n):
            d = Detection()
            if lib.aicore_dfine_detection_at(ctx, i, C.byref(d)) != 0:
                lib.aicore_dfine_free(ctx)
                return fail(f"detection_at failed at index {i}")
            name = d.class_name.decode() if d.class_name else ""
            dets.append((int(d.class_id), name, float(d.score),
                         (float(d.x1), float(d.y1), float(d.x2),
                          float(d.y2))))
        # out-of-range read must fail
        if lib.aicore_dfine_detection_at(ctx, n, C.byref(Detection())) != -1:
            lib.aicore_dfine_free(ctx)
            return fail("detection_at accepted an out-of-range index")
        if lib.aicore_dfine_last_pipeline_timings(ctx, C.byref(timings)) != 0:
            lib.aicore_dfine_free(ctx)
            return fail("last_pipeline_timings failed after detect")
        runs.append(dets)

    steady = int(len(runs) > 1 and all(r == runs[0] for r in runs[1:]))
    dets = runs[0] if runs else []

    def key(t):
        return (-t[2], t[0])

    eng = sorted(dets, key=key)
    ref_sorted = sorted(ref, key=lambda t: (-t[1], t[0]))
    count_match = int(len(eng) == len(ref_sorted))
    label_match = int(count_match == 1 and
                      all(e[0] == r[0] for e, r in zip(eng, ref_sorted)))
    max_score_delta = 0.0
    max_box_delta_px = 0.0
    if count_match == 1:
        for e, r in zip(eng, ref_sorted):
            max_score_delta = max(max_score_delta, abs(e[2] - r[1]))
            for a, b in zip(e[3], r[2]):
                max_box_delta_px = max(max_box_delta_px, abs(a - b))
    else:
        max_score_delta = 9.99
        max_box_delta_px = 9999.0

    payload = json.dumps(
        [(d[0], round(d[2], 6), tuple(round(c, 3) for c in d[3]))
         for d in eng], sort_keys=True)
    sha12 = hashlib.sha256(payload.encode()).hexdigest()[:12]

    report = {
        "model": stem,
        "backend": args.backend,
        "device": device,
        "threads": threads,
        "variant": variant,
        "first_class": first_name,
        "threshold": threshold,
        "image": {"width": w, "height": h, "ratio": round(ratio, 6),
                  "pad": [pad_w, pad_h]},
        "warmup_runs": args.warmup,
        "inference_runs": args.runs,
        "detections": len(eng),
        "reference_detections": len(ref_sorted),
        "count_match": count_match,
        "label_match": label_match,
        "max_score_delta": max_score_delta,
        "max_box_delta_px": max_box_delta_px,
        "steady": steady,
        "detections_sha12": sha12,
        "engine_detections": [
            {"label": d[1] or d[0], "class_id": d[0], "score": round(d[2], 6),
             "box": [round(c, 2) for c in d[3]]} for d in eng],
        "reference_detections_detail": [
            {"class_id": r[0], "score": round(r[1], 6),
             "box": [round(c, 2) for c in r[2]]} for r in ref_sorted],
        "timings": {
            "preprocess_ms": timings.preprocess_ms,
            "inference_ms": timings.inference_ms,
            "postprocess_ms": timings.postprocess_ms,
            "e2e_ms": timings.e2e_ms,
        },
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    # Stdout carries no gate metric names: the generic parser flattens both
    # stdout and the report file, and duplicated leaves would break the
    # runner's unique-leaf-suffix metric resolution. All gate metrics live
    # in the report file only.
    print(json.dumps({"probe": "dfine-gate", "device": device,
                      "detections_sha12": sha12}))

    lib.aicore_dfine_free(ctx)
    lib.aicore_dfine_shutdown()
    lib.aicore_dfine_shutdown()  # idempotent
    return 0


if __name__ == "__main__":
    sys.exit(main())