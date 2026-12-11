#!/usr/bin/env python3
"""Compare supported RMBG GGUF outputs with pinned BiRefNet framework output."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from runtime_environment import load_shared_library, resolve_aicore_library
from digest_utils import sha256_file

REFERENCE_REPO = "ZhengPeng7/BiRefNet"
REFERENCE_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
REFERENCE_WEIGHTS_SHA256 = (
    "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154")


class ImageView(C.Structure):
    _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                ("height", C.c_int32), ("stride", C.c_size_t),
                ("format", C.c_int)]


def load_reference(args):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageSegmentation

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    snapshot = Path(
        snapshot_download(repo_id=REFERENCE_REPO,
                          revision=REFERENCE_REVISION,
                          max_workers=1,
                          allow_patterns=[
                              "BiRefNet_config.py", "birefnet.py",
                              "config.json", "model.safetensors", "handler.py",
                              "requirements.txt"
                          ],
                          local_files_only=args.local_files_only))
    weights = snapshot / "model.safetensors"
    if sha256_file(weights) != REFERENCE_WEIGHTS_SHA256:
        raise ValueError("pinned BiRefNet weights SHA-256 mismatch")
    model = AutoModelForImageSegmentation.from_pretrained(
        str(snapshot), trust_remote_code=True, local_files_only=True)
    return model.eval().float().cpu(), torch


def framework_alpha(image, model, torch):
    import numpy as np
    from PIL import Image
    from torchvision import transforms

    tensor = transforms.Compose([
        transforms.Resize((1024, 1024),
                          interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(image).unsqueeze(0)
    with torch.inference_mode():
        alpha = model(tensor)[-1].sigmoid().detach().cpu()[0, 0]
    # The pinned handler uses Pillow's default BICUBIC for mode-L alpha.
    return np.asarray(transforms.ToPILImage()(alpha).resize(image.size))


def bind(lib, name, result, arguments):
    function = getattr(lib, "aicore_rmbg_" + name)
    function.restype, function.argtypes = result, arguments
    return function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "lib-file", "image", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--math-profile",
                        choices=["strict", "optimized"],
                        default="strict")
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 4:
        parser.error("threads must be between 1 and 4")
    if args.runs < 2 or args.warmup < 0:
        parser.error("requires at least two runs and nonnegative warmup")

    import numpy as np
    from PIL import Image

    print("Computing pinned BiRefNet CPU reference", flush=True)
    image = Image.open(args.image).convert("RGB")
    model, torch = load_reference(args)
    reference = framework_alpha(image, model, torch)
    del model

    print("Comparing native " + args.backend + " " + args.math_profile,
          flush=True)
    library = resolve_aicore_library(args.lib_file)
    lib = load_shared_library(library)
    options = bind(lib, "options_new", C.c_void_p, [])()
    bind(lib, "options_set_device", None,
         [C.c_void_p, C.c_char_p])(options, args.backend.encode())
    bind(lib, "options_set_threads", None, [C.c_void_p, C.c_int])(options,
                                                                  args.threads)
    bind(lib, "options_set_math_profile", None,
         [C.c_void_p, C.c_char_p])(options, args.math_profile.encode())
    load = bind(lib, "load_opts", C.c_void_p, [C.c_char_p, C.c_void_p])
    context = load(str(args.model).encode(), options)
    bind(lib, "options_free", None, [C.c_void_p])(options)
    error = bind(lib, "last_error", C.c_char_p, [C.c_void_p])
    free = bind(lib, "free", None, [C.c_void_p])
    release = bind(lib, "free_buffer", None, [C.c_void_p])
    try:
        if not context or not bind(lib, "is_ready", C.c_int,
                                   [C.c_void_p])(context):
            raise RuntimeError(error(context))
        info = bind(lib, "info_json", C.c_void_p, [C.c_void_p])(context)
        try:
            device = json.loads(C.string_at(info))["backend"]
        finally:
            release(info)
        if not device.lower().startswith(args.backend.lower()):
            raise RuntimeError(f"requested {args.backend}, resolved {device}")
        height, width = np.asarray(image).shape[:2]
        padded = np.full((height, width + 5, 3), 211, dtype=np.uint8)
        padded[:, :width] = np.asarray(image)
        original_input = padded.copy()
        view = ImageView(padded.ctypes.data, width, height, padded.strides[0],
                         1)
        infer = bind(lib, "alpha_mat_image_view", C.c_int, [
            C.c_void_p,
            C.POINTER(ImageView),
            C.POINTER(C.POINTER(C.c_uint8)),
            C.POINTER(C.c_int32),
            C.POINTER(C.c_int32)
        ])
        hashes, timings = [], []
        candidate = None
        for index in range(args.warmup + args.runs):
            output, out_width, out_height = (C.POINTER(C.c_uint8)(),
                                             C.c_int32(), C.c_int32())
            start = time.perf_counter()
            if infer(context, C.byref(view), C.byref(output),
                     C.byref(out_width), C.byref(out_height)):
                raise RuntimeError(error(context))
            elapsed = (time.perf_counter() - start) * 1000
            try:
                if (out_width.value, out_height.value) != (width, height):
                    raise RuntimeError("incorrect alpha output dimensions")
                candidate = np.ctypeslib.as_array(
                    output,
                    shape=(width * height,)).copy().reshape(height, width)
            finally:
                release(output)
            if index >= args.warmup:
                hashes.append(hashlib.sha256(candidate.tobytes()).hexdigest())
                timings.append(elapsed)

        delta = np.abs(candidate.astype(np.int16) - reference.astype(np.int16))
        candidate_mask, reference_mask = candidate >= 128, reference >= 128
        union = np.count_nonzero(candidate_mask | reference_mask)
        metrics = {
            "max_alpha_delta":
                int(delta.max()),
            "mean_alpha_delta":
                float(delta.mean()),
            "mask_iou":
                float(
                    np.count_nonzero(candidate_mask & reference_mask) /
                    union) if union else 1.0,
            "steady":
                int(len(set(hashes)) == 1),
            "input_unchanged":
                int(np.array_equal(padded, original_input)),
        }
        passed = (metrics["max_alpha_delta"] <= 8 and
                  metrics["mean_alpha_delta"] <= 0.25 and
                  metrics["mask_iou"] >= 0.995 and metrics["steady"] == 1 and
                  metrics["input_unchanged"] == 1)
        report = dict(metrics,
                      passed=passed,
                      backend=device,
                      math_profile=args.math_profile,
                      reference_repo=REFERENCE_REPO,
                      reference_revision=REFERENCE_REVISION,
                      reference_weights_sha256=REFERENCE_WEIGHTS_SHA256,
                      library=str(library),
                      library_sha256=sha256_file(library),
                      probe_sha256=sha256_file(Path(__file__)),
                      model_sha256=sha256_file(args.model),
                      image_sha256=sha256_file(args.image),
                      output_sha256=hashes,
                      timing_ms=float(np.median(timings)),
                      samples_ms=timings,
                      torch_version=torch.__version__,
                      pillow_version=Image.__version__,
                      input_resize="PIL-bilinear-antialias",
                      alpha_resize="PIL-default-bicubic-after-uint8")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if not passed:
            for name, value in (("candidate", candidate), ("reference",
                                                           reference)):
                Image.fromarray(value).save(args.report.with_name(name +
                                                                  ".png"))
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(
            dict(probe="rmbg-birefnet", backend=args.backend, **metrics)),
              flush=True)
        return 0 if passed else 1
    finally:
        free(context)


if __name__ == "__main__":
    sys.exit(main())
