#!/usr/bin/env python3
"""DA2 end-to-end relative/metric depth parity on a RAW photo. Publish gate.

Reference: upstream DepthAnythingV2.image2tensor (cv2 INTER_CUBIC, lower_bound 518,
ensure_multiple_of 14, ImageNet norm) -> net.forward -> depth at processed res.
C++: the public image-view depth C ABI with an explicit library and backend.
Compares at the processed resolution (forward() output, before infer_image's final
resize-to-original). PASS: corr > 0.999 and small p999|d| (99.9th-pct |d|)."""
import ast, ctypes as C, hashlib, json, os, sys, subprocess, time, numpy as np
from pathlib import Path
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def native_depth(library, model, image, backend, threads, runs, warmup):
    """Use the typed public result, including a padded borrowed BGR view."""

    class View(C.Structure):
        _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                    ("height", C.c_int32), ("stride", C.c_size_t),
                    ("format", C.c_int)]

    class Result(C.Structure):
        _fields_ = [("width", C.c_int), ("height", C.c_int),
                    ("depth", C.POINTER(C.c_float)),
                    ("conf", C.POINTER(C.c_float)),
                    ("sky", C.POINTER(C.c_float)), ("ext", C.c_float * 12),
                    ("intr", C.c_float * 9), ("is_metric", C.c_int)]

    lib = C.CDLL(library)
    for name, result, params in [
        ("options_new", C.c_void_p, []), ("options_free", None, [C.c_void_p]),
        ("options_set_device", None, [C.c_void_p, C.c_char_p]),
        ("options_set_threads", None, [C.c_void_p, C.c_int]),
        ("load_opts", C.c_void_p, [C.c_char_p, C.c_void_p]),
        ("last_error", C.c_char_p, [C.c_void_p]),
        ("device_name", C.c_char_p, [C.c_void_p]),
        ("depth_image", C.c_int,
         [C.c_void_p, C.POINTER(View),
          C.POINTER(Result)]), ("dense_result_free", None, [C.POINTER(Result)]),
        ("free", None, [C.c_void_p]), ("shutdown", None, [])
    ]:
        function = getattr(lib, "aicore_depth_" + name)
        function.restype, function.argtypes = result, params
    options = lib.aicore_depth_options_new()
    if not options:
        raise RuntimeError("Cannot allocate depth options")
    try:
        lib.aicore_depth_options_set_device(options, backend.encode())
        lib.aicore_depth_options_set_threads(options, threads)
        ctx = lib.aicore_depth_load_opts(os.fsencode(model), options)
    finally:
        lib.aicore_depth_options_free(options)
    if not ctx:
        raise RuntimeError("Cannot load depth GGUF")
    height, width = image.shape[:2]
    padded = np.zeros((height, width * 3 + 13), dtype=np.uint8)
    padded[:, :width * 3] = image[:, :, ::-1].reshape(height, width * 3)
    view = View(padded.ctypes.data, width, height, padded.strides[0], 4)
    hashes, elapsed = [], []
    try:
        device = lib.aicore_depth_device_name(ctx).decode()
        for i in range(warmup + runs):
            output = Result()
            started = time.perf_counter()
            try:
                if lib.aicore_depth_depth_image(ctx, C.byref(view),
                                                C.byref(output)):
                    raise RuntimeError(
                        lib.aicore_depth_last_error(ctx).decode())
                if not output.depth or output.width <= 0 or output.height <= 0:
                    raise RuntimeError("Missing typed depth output")
                depth = np.ctypeslib.as_array(output.depth,
                                              shape=(output.height *
                                                     output.width,)).copy()
                depth = depth.reshape(output.height, output.width)
                if not np.isfinite(depth).all():
                    raise RuntimeError("Non-finite depth output")
                if i >= warmup:
                    hashes.append(hashlib.sha256(depth.tobytes()).hexdigest())
                    elapsed.append((time.perf_counter() - started) * 1000)
            finally:
                lib.aicore_depth_dense_result_free(C.byref(output))
    finally:
        lib.aicore_depth_free(ctx)
        lib.aicore_depth_shutdown()
    return depth, device, hashes, elapsed


def original_onnx_reference(args, image):
    """Execute the pinned adapter's original preprocessing and CPU graph."""
    import cv2
    import onnxruntime as ort
    source = Path(args.source)
    relative = ("anylabeling/services/auto_labeling/depth_anything" +
                ("_v2" if args.onnx_version == 2 else "") + ".py")
    original = subprocess.check_output([
        "git", "-C",
        str(source), "show", args.source_revision + ":" + relative
    ])
    if (source / relative).read_bytes() != original:
        raise ValueError(
            "Original depth adapter differs from the pinned revision")
    tree = ast.parse(original)
    helper_names = {"Resize", "NormalizeImage", "PrepareForNet"}
    helpers = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in helper_names
    ]
    name = "DepthAnythingV2" if args.onnx_version == 2 else "DepthAnything"
    adapter = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == name)
    preprocess = next(
        node for node in adapter.body
        if isinstance(node, ast.FunctionDef) and node.name == "preprocess")
    scope = dict(np=np, cv2=cv2)
    exec(
        compile(ast.Module(body=helpers + [preprocess], type_ignores=[]),
                relative, "exec"), scope)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = args.threads
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(args.onnx,
                                   sess_options=settings,
                                   providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape[-2:]
    blob, _ = scope["preprocess"](SimpleNamespace(input_shape=shape), image)
    depth = session.run(None, {session.get_inputs()[0].name: blob})[0].squeeze()
    return depth, hashlib.sha256(blob.tobytes()).hexdigest()


def main():
    import argparse, cv2
    from PIL import Image as PILImage
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", nargs="?", default=None)
    ap.add_argument("--encoder", default="vitl")
    ap.add_argument("--ckpt", default="models/da2/depth_anything_v2_vitl.pth")
    ap.add_argument("--gguf", default="models/depth-anything2-large-f32.gguf")
    ap.add_argument("--max-depth", type=float, default=0.0)
    ap.add_argument("--library", required=True)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--onnx")
    ap.add_argument("--onnx-sha256")
    ap.add_argument("--onnx-version", type=int, choices=(1, 2))
    ap.add_argument("--source")
    ap.add_argument("--source-revision",
                    default="52017c623014d5c8f23bce90761d9f1df9a8a9e1")
    ap.add_argument("--report")
    a = ap.parse_args()
    if a.runs < 1 or a.warmup < 0 or a.threads < 1:
        ap.error("Invalid run or thread count")
    if a.onnx and not all(
        (a.image, a.onnx_sha256, a.onnx_version, a.source, a.report)):
        ap.error(
            "ONNX verification requires an image, digest, version, source and report"
        )
    if a.image and os.path.exists(a.image):
        arr = np.array(PILImage.open(a.image).convert("RGB"), dtype=np.uint8)
    else:
        if a.image:
            raise FileNotFoundError(a.image)
        yy, xx = np.mgrid[0:427, 0:640]
        arr = np.stack([xx % 256, yy % 256, (xx + yy) % 256],
                       axis=-1).astype(np.uint8)

    if a.onnx:
        with open(a.onnx, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        if digest != a.onnx_sha256:
            raise ValueError("Original ONNX SHA-256 mismatch")
        ref, input_sha = original_onnx_reference(a, arr)
    else:
        import torch
        from da2_reference import load_da2_model
        net = load_da2_model(a.encoder, a.ckpt, a.max_depth)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        image, _ = net.image2tensor(bgr, input_size=518)
        with torch.no_grad():
            ref = net.forward(image).squeeze().float().cpu().numpy()
    model = a.gguf if os.path.isabs(a.gguf) else os.path.join(ROOT, a.gguf)
    cpp, device, hashes, elapsed = native_depth(a.library, model, arr,
                                                a.backend, a.threads, a.runs,
                                                a.warmup)
    assert cpp.shape == ref.shape, (cpp.shape, ref.shape)

    d = np.abs(cpp - ref)
    corr = np.corrcoef(cpp.ravel(), ref.ravel())[0, 1]
    p999 = float(np.percentile(d, 99.9))
    print(
        f"e2e da2 {a.encoder}: shape={ref.shape} max|d|={d.max():.3e} mean|d|={d.mean():.3e} p999|d|={p999:.3e} corr={corr:.6f}"
    )
    # corr>0.999 is the parity signal (design-spec gate). |d|'s raw max is dominated by
    # ~0.02% single-pixel cubic-resize aliasing at depth-discontinuity edges, so the
    # robustness term uses the 99.9th percentile, not max, for DA2's unnormalized depth.
    ok = (corr > 0.999 and p999 < 5e-2 * max(1.0, ref.max()))
    ratio = float(np.max(d / (3e-3 + 3e-3 * np.abs(ref))))
    steady = len(set(hashes)) == 1
    backend_match = a.backend.lower() in device.lower()
    ok = ok and ratio <= 1 and steady and backend_match
    if a.report:
        report = dict(correlation=float(corr),
                      max_abs=float(d.max()),
                      mean_abs=float(d.mean()),
                      max_elementwise_tolerance_ratio=ratio,
                      p999_relative_error=p999 / max(1.0, float(ref.max())),
                      steady=int(steady),
                      backend_match=int(backend_match),
                      actual_backend=device,
                      output_hash=hashes[-1],
                      e2e_p50_ms=float(np.percentile(elapsed, 50)),
                      e2e_p95_ms=float(np.percentile(elapsed, 95)))
        if a.onnx:
            report.update(source_sha256=digest,
                          input_sha256=input_sha,
                          source_revision=a.source_revision)
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    print("E2E-DA2", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
