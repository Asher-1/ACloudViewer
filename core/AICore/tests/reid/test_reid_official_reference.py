#!/usr/bin/env python3
"""Offline ReID crop/resize accuracy against the original native ONNX encoder.

RGB input is compared with channel-preserving save_one_box and Torch's float
bilinear resize. This covers the public RGB embedding API, not the upstream
trackers' BGR adapters or the optional 448-pixel input profile.
"""

import argparse
import ctypes as c
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yolo"))
from test_yolo_official_reference import ImageView, digest, source_identity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from runtime_environment import load_shared_library, resolve_aicore_library


def native_embeddings(library, model, backend, threads, image, boxes, warmups,
                      repeats):
    lib = load_shared_library(library)
    signatures = {
        "options_new": (c.c_void_p, []),
        "options_free": (None, [c.c_void_p]),
        "options_set_device": (None, [c.c_void_p, c.c_char_p]),
        "options_set_threads": (None, [c.c_void_p, c.c_int]),
        "load_opts": (c.c_void_p, [c.c_char_p, c.c_void_p]),
        "is_ready": (c.c_int, [c.c_void_p]),
        "last_error": (c.c_char_p, [c.c_void_p]),
        "free": (None, [c.c_void_p]),
        "free_buffer": (None, [c.c_void_p]),
        "embed_image": (c.c_int, [
            c.c_void_p,
            c.POINTER(ImageView),
            c.POINTER(c.c_float), c.c_int32,
            c.POINTER(c.POINTER(c.c_float)),
            c.POINTER(c.c_int32),
            c.POINTER(c.c_int32)
        ])
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, "aicore_reid_" + name)
        function.restype, function.argtypes = result, arguments
    options = lib.aicore_reid_options_new()
    if not options:
        raise MemoryError("ReID options allocation failed")
    try:
        lib.aicore_reid_options_set_device(options, backend.encode())
        lib.aicore_reid_options_set_threads(options, threads)
        context = lib.aicore_reid_load_opts(str(model).encode("utf-8"), options)
    finally:
        lib.aicore_reid_options_free(options)
    durations, outputs = [], []
    try:
        if not context or not lib.aicore_reid_is_ready(context):
            raise RuntimeError(lib.aicore_reid_last_error(context))
        view = ImageView(image.ctypes.data_as(c.POINTER(c.c_uint8)),
                         image.shape[1], image.shape[0], image.strides[0], 1)
        for index in range(warmups + repeats):
            buffer, count, dimension = c.POINTER(
                c.c_float)(), c.c_int32(), c.c_int32()
            started = time.perf_counter()
            code = lib.aicore_reid_embed_image(
                context, c.byref(view),
                boxes.ctypes.data_as(c.POINTER(c.c_float)), len(boxes),
                c.byref(buffer), c.byref(count), c.byref(dimension))
            elapsed = (time.perf_counter() - started) * 1000
            try:
                if code or not buffer or (count.value,
                                          dimension.value) != (len(boxes), 512):
                    raise RuntimeError(lib.aicore_reid_last_error(context))
                result = np.ctypeslib.as_array(buffer,
                                               shape=(len(boxes), 512)).copy()
            finally:
                lib.aicore_reid_free_buffer(buffer)
            if index >= warmups:
                outputs.append(result)
                durations.append(elapsed)
    finally:
        lib.aicore_reid_free(context)
    return outputs, durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "model", "source", "onnx", "json-out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--onnx-sha256", required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.warmups < 0 or args.repeats < 1:
        parser.error("threads/repeats must be positive and warmups nonnegative")
    identity = source_identity(args.source, args.source_revision)
    if digest(args.onnx) != args.onnx_sha256:
        raise ValueError("original ONNX SHA-256 mismatch")
    import torch
    import onnxruntime as ort

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.source))
    from ultralytics.utils.plotting import save_one_box

    yy, xx = np.mgrid[0:480, 0:640]
    image = np.stack([xx * 255 / 640, yy * 255 / 480, (xx + yy) * 255 / 1120],
                     axis=2).astype(np.uint8)
    boxes = np.asarray(
        [[195.5, 135.5, 405.5, 345.5], [40, 60, 140, 220], [300, 100, 460, 300],
         [50, 50, 600, 450], [0, 0, 640, 480]],
        dtype=np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(args.onnx),
                                   sess_options=options,
                                   providers=["CPUExecutionProvider"])
    reference = []
    for box in boxes:
        crop = save_one_box(torch.from_numpy(box), image, BGR=True, save=False)
        tensor = torch.from_numpy(np.ascontiguousarray(crop)).permute(
            2, 0, 1)[None].float() / 255
        tensor = torch.nn.functional.interpolate(tensor,
                                                 size=(224, 224),
                                                 mode="bilinear",
                                                 align_corners=False)
        reference.append(
            session.run(None,
                        {session.get_inputs()[0].name: tensor.numpy()})[0][0])
    if torch.get_num_threads() != args.threads or torch.get_num_interop_threads(
    ) != 1:
        raise RuntimeError("upstream changed the requested thread budget")
    reference = np.asarray(reference, dtype=np.float64)
    library = resolve_aicore_library(args.build)
    outputs, durations = native_embeddings(library, args.model, args.backend,
                                           args.threads, image, boxes,
                                           args.warmups, args.repeats)
    cosines = []
    for result in outputs:
        values = result.astype(np.float64)
        norms = np.linalg.norm(values, axis=1) * np.linalg.norm(reference,
                                                                axis=1)
        if values.shape != reference.shape or not np.isfinite(
                values).all() or not (norms > 0).all():
            raise ValueError("invalid native/reference embeddings")
        cosines.extend((np.sum(values * reference, axis=1) / norms).tolist())
    metrics = dict(minimum_cosine=min(cosines),
                   stable=int(
                       all(np.array_equal(outputs[0], row) for row in outputs)),
                   batch_wall_ms=durations,
                   cosine_by_box_and_repeat=cosines)
    passed = metrics["minimum_cosine"] > 0.99 and metrics["stable"] == 1
    report = dict(
        task="reid",
        backend=args.backend,
        metrics=metrics,
        passed=passed,
        source_provenance=identity,
        input_boxes=boxes.tolist(),
        model_sha256=digest(args.model),
        onnx_sha256=digest(args.onnx),
        runtime_sha256=digest(library),
        threads=args.threads,
        warmups=args.warmups,
        repeats=args.repeats,
        scope=
        "Public RGB native nano 224-pixel embedding; no tracker BGR/448 or performance claim"
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
