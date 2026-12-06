#!/usr/bin/env python3
"""Compare original BRIA matting exports with the public RMBG image-view ABI.

ONNX Runtime is an offline reference only. The pinned upstream preprocessing
and normalization methods execute unchanged; inference uses AICore GGUF/ggml.
"""
import argparse
import ast
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from runtime_environment import load_shared_library
from digest_utils import sha256_file

SOURCE_SHA = "8cafcf770b06757c4eaced21b1a88e57fd2b66de01b8045f35f01535ba742e0f"
SOURCE_V20_SHA = "56d8cb598c3013596abd973f88470f562d60fb98bc885f10c648a4da123218ee"
SOURCE_V20_QUANT_SHA = "7465fa76db43bfa9bda7c8a971b29f75848310e7ecc9f7ccc62266eef418e54a"
ADAPTER_SHA = "8bd2a90d1ce05c47d97add4995331b848dfd1d0f33c4341b870d8b213c11caac"


class View(C.Structure):
    _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                ("height", C.c_int32), ("stride", C.c_size_t),
                ("format", C.c_int)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "lib-file", "image", "onnx", "source-root", "report"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--black", action="store_true")
    parser.add_argument("--math-profile",
                        choices=["strict", "optimized"],
                        default="optimized")
    args = parser.parse_args()
    if args.runs < 2 or args.warmup < 0:
        parser.error("requires at least two runs and nonnegative warmup")
    adapter = args.source_root / "anylabeling/services/auto_labeling/rmbg.py"
    source_sha = sha256_file(args.onnx)
    if source_sha not in (SOURCE_SHA, SOURCE_V20_SHA, SOURCE_V20_QUANT_SHA):
        raise ValueError("the original BRIA export changed")
    for path, expected in [(adapter, ADAPTER_SHA)]:
        if sha256_file(path) != expected:
            raise ValueError(f"pinned original source changed: {path}")
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    cls = next(node for node in ast.parse(adapter.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "RMBG")
    cls.bases, cls.decorator_list = [], []
    cls.body = [
        node for node in cls.body if isinstance(node, ast.FunctionDef) and
        node.name in ["preprocess", "postprocess"]
    ]
    scope = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(adapter), "exec"),
         scope)
    source = scope["RMBG"]()
    source.model_version = 1.4 if source_sha == SOURCE_SHA else 2.0
    source.input_shape = (1024, 1024)
    source.mean = .5 if source.model_version == 1.4 else np.array(
        [.485, .456, .406], np.float32)
    source.std = 1. if source.model_version == 1.4 else np.array(
        [.229, .224, .225], np.float32)
    original = Image.open(args.image).convert("RGBA")
    if args.black:
        original = Image.new("RGBA", original.size, (0, 0, 0, 255))
    rgba = np.asarray(original)
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    height, width = rgb.shape[:2]
    config = ort.SessionOptions()
    config.intra_op_num_threads, config.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(args.onnx),
                                   config,
                                   providers=["CPUExecutionProvider"])
    raw = session.run(None,
                      {session.get_inputs()[0].name: source.preprocess(rgb)})[0]
    alpha = source.postprocess(raw, (height, width))
    composite = Image.new("RGBA", original.size, (0, 0, 0, 0))
    composite.paste(original, (0, 0), Image.fromarray(alpha))
    reference = np.asarray(composite)
    del session
    lib = load_shared_library(args.lib_file)

    def function(name, result, arguments):
        fn = getattr(lib, "aicore_rmbg_" + name)
        fn.restype, fn.argtypes = result, arguments
        return fn

    options = function("options_new", C.c_void_p, [])()
    function("options_set_device", None,
             [C.c_void_p, C.c_char_p])(options, args.backend.encode())
    function("options_set_threads", None, [C.c_void_p, C.c_int])(options,
                                                                 args.threads)
    function("options_set_math_profile", None,
             [C.c_void_p, C.c_char_p])(options, args.math_profile.encode())
    function("options_set_normalized_linear_matting", None,
             [C.c_void_p, C.c_int])(options, 1)
    ctx = function("load_opts", C.c_void_p,
                   [C.c_char_p, C.c_void_p])(str(args.model).encode(), options)
    function("options_free", None, [C.c_void_p])(options)
    error = function("last_error", C.c_char_p, [C.c_void_p])
    free = function("free", None, [C.c_void_p])
    release = function("free_buffer", None, [C.c_void_p])
    try:
        if not ctx or not function("is_ready", C.c_int, [C.c_void_p])(ctx):
            raise RuntimeError(error(ctx))
        info = function("info_json", C.c_void_p, [C.c_void_p])(ctx)
        try:
            device = json.loads(C.string_at(info))["backend"]
        finally:
            release(info)
        if not device.lower().startswith(args.backend.lower()):
            raise RuntimeError(f"requested {args.backend}, resolved {device}")
        # Exercise borrowed BGRA with a non-tight row stride. The padding must
        # never become input pixels or change the source alpha channel.
        padded = np.full((height, width + 7, 4), 173, np.uint8)
        padded[:, :width] = rgba[:, :, [2, 1, 0, 3]]
        original_input = padded.copy()
        view = View(padded.ctypes.data, width, height, padded.strides[0], 5)
        infer = function("remove_background_rgba_image_view", C.c_int, [
            C.c_void_p,
            C.POINTER(View),
            C.POINTER(C.POINTER(C.c_uint8)),
            C.POINTER(C.c_int32),
            C.POINTER(C.c_int32),
            C.POINTER(C.c_int)
        ])
        hashes, timings = [], []
        candidate = None
        for run in range(args.warmup + args.runs):
            out, w, h, length = (C.POINTER(C.c_uint8)(), C.c_int32(),
                                 C.c_int32(), C.c_int())
            start = time.perf_counter()
            if infer(ctx, C.byref(view), C.byref(out), C.byref(w), C.byref(h),
                     C.byref(length)):
                raise RuntimeError(error(ctx))
            elapsed = (time.perf_counter() - start) * 1000
            try:
                if (w.value, h.value, length.value) != (width, height,
                                                        width * height * 4):
                    raise RuntimeError("incorrect composite shape")
                value = np.ctypeslib.as_array(out, shape=(length.value,)).copy()
            finally:
                release(out)
            if run >= args.warmup:
                candidate = value.reshape(height, width, 4)
                hashes.append(hashlib.sha256(value.tobytes()).hexdigest())
                timings.append(elapsed)
        delta = np.abs(candidate.astype(np.int16) - reference.astype(np.int16))
        ca, ra = candidate[:, :, 3] >= 128, reference[:, :, 3] >= 128
        union = np.count_nonzero(ca | ra)
        metrics = dict(
            max_rgba_delta=int(delta.max()),
            mean_rgba_delta=float(delta.mean()),
            mean_alpha_delta=float(delta[:, :, 3].mean()),
            mask_iou=float(np.count_nonzero(ca & ra) / union) if union else 1.,
            steady=int(len(set(hashes)) == 1),
            input_unchanged=int(np.array_equal(padded, original_input)))
        passed = (metrics["max_rgba_delta"] <= 8 and
                  metrics["mean_alpha_delta"] <= .25 and
                  metrics["mean_rgba_delta"] <= .25 and
                  metrics["mask_iou"] >= .995 and metrics["steady"] == 1 and
                  metrics["input_unchanged"] == 1)
        report = dict(metrics,
                      passed=passed,
                      backend=device,
                      source_sha256=source_sha,
                      math_profile=args.math_profile,
                      adapter_sha256=ADAPTER_SHA,
                      model_sha256=sha256_file(args.model),
                      output_sha256=hashes,
                      timing_ms=float(np.median(timings)),
                      samples_ms=timings,
                      ort_version=ort.__version__)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if not passed:
            # Preserve the first divergent pixels without another inference or
            # a private debugging ABI. The original numeric gates stay intact.
            y, x, channel = np.unravel_index(delta.argmax(), delta.shape)
            report["diagnostics"] = dict(
                max_channel_delta=delta.max(axis=(0, 1)).tolist(),
                channel_order="RGBA",
                worst_pixel=dict(x=int(x),
                                 y=int(y),
                                 channel=int(channel),
                                 candidate=candidate[y, x].tolist(),
                                 reference=reference[y, x].tolist(),
                                 original=rgba[y, x].tolist()),
                alpha_delta_quantiles=np.quantile(
                    delta[:, :, 3], [.5, .9, .99, .999, 1.]).tolist(),
                pixels_over_gate=int(np.count_nonzero(delta.max(axis=2) > 8)))
            for name, value in [("candidate", candidate),
                                ("reference", reference)]:
                Image.fromarray(value).save(args.report.with_name(name +
                                                                  ".png"))
            np.save(args.report.with_name("reference-raw.npy"), raw)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        # Gate metrics belong to the report only: the runner also parses stdout
        # and requires every metric's leaf name to resolve uniquely.
        print(json.dumps({
            "probe": "rmbg-source",
            "backend": device
        }),
              flush=True)
        return 0 if passed else 1
    finally:
        free(ctx)


if __name__ == "__main__":
    sys.exit(main())
