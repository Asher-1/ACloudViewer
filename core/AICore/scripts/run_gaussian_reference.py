#!/usr/bin/env python3
"""Compare public Gaussian inference with the pinned original PyTorch graph.

The reference consumes the original checkpoint and verifies every GGUF tensor
against its expected stored precision without changing the reference weights.
Both implementations receive the same RGB float tensor. Reference arithmetic
uses F64, including
bounded query chunks, without CUDA, TF32 or an AICore operation. This matches
the existing hf_dump.py oracle and avoids amplifying framework F32 reduction
noise across 24 transformer blocks. Generated truth stays in the requested
report directory; it is never checked into the repository.
"""

import argparse
import ctypes as C
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image

from digest_utils import sha256_file
from runtime_environment import load_shared_library, resolve_aicore_library

REVISION = "70ef1ff0a8b618d80aab6eaad3cc580536da2ece"
SOURCE_SHA256 = "e3a50156231eaef2686e63f94933b1ce794081cccc441f3ceb142fb2131faad1"
CHECKPOINTS = {
    "scene":
        "5c45df031e4296dafc4fd6656efe3ce44b2531075ab4ea678fbebe6351025aea",
    "object":
        "2be98cc80e64dfc0bc2d20773c02565daf66ff6e77ea6995185a02a61218ac61",
    "object-2dgs":
        "b9f7b2c61d2b37f585c7bf90ae1c253b7654ee5d2295b0778a228c51cfd5ba14",
}


def original_reference(source, checkpoint, model_path, inputs, threads):
    import torch
    from gguf import GGUFReader, GGMLQuantizationType
    from gguf.quants import dequantize, quantize
    from safetensors.torch import load_file

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    def attention(q, k, v, **kwargs):
        result = torch.empty_like(q)
        for head in range(q.shape[0]):
            for start in range(0, q.shape[1], 512):
                query = q[head, start:start + 512]
                scores = query @ k[head].T / math.sqrt(q.shape[-1])
                result[head, start:start + 512] = scores.softmax(-1) @ v[head]
        return result

    xf = types.ModuleType("xformers")
    ops = types.ModuleType("xformers.ops")
    ops.memory_efficient_attention = attention
    xf.ops = ops
    sys.modules["xformers"] = xf
    sys.modules["xformers.ops"] = ops
    spec = importlib.util.spec_from_file_location("original_freesplatter",
                                                  source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = GGUFReader(str(model_path))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    metadata = lambda key: reader.fields["free-splatter." + key].contents()
    channels = metadata("vision.gaussian_channels")
    model = module.Transformer(image_size=512,
                               patch_size=8,
                               input_dim=3,
                               inner_dim=1024,
                               output_dim=channels,
                               n_heads=16,
                               depth=24).eval()
    state = {
        key.removeprefix("transformer."): value
        for key, value in load_file(str(checkpoint)).items()
    }
    model.load_state_dict(state, strict=True)
    converter_path = (Path(__file__).resolve().parents[3] / "plugins/core/"
                      "Standard/qFreeSplatter/scripts/convert.py")
    spec = importlib.util.spec_from_file_location("freesplatter_converter",
                                                  converter_path)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    mapping = [("transformer.patchify.weight", "patch_embed.weight")]
    mapping.extend(converter.build_name_map())
    assert {name for _, name in mapping} == set(tensors), "unmapped GGUF tensor"
    for original, name in mapping:
        key = original.removeprefix("transformer.")
        expected = state[key].numpy()
        if name.startswith(("pos_embed", "view_embed")):
            while expected.ndim > 1 and expected.shape[0] == 1:
                expected = expected[0]
        stored = tensors[name]
        decoded = dequantize(stored.data, stored.tensor_type)
        if stored.tensor_type == GGMLQuantizationType.Q8_0:
            expected = dequantize(quantize(expected, stored.tensor_type),
                                  stored.tensor_type)
        elif stored.tensor_type == GGMLQuantizationType.F16:
            expected = expected.astype(np.float16).astype(np.float32)
        elif stored.tensor_type != GGMLQuantizationType.F32:
            raise ValueError("unsupported Gaussian weight type: " + name)
        np.testing.assert_array_equal(decoded, expected, err_msg=name)
    model.double()
    with torch.inference_mode():
        tensor = torch.from_numpy(inputs[None]).double()
        raw = model(tensor)[0]
        if metadata("sh_residual"):
            raw[..., 3:6] += (tensor[0].permute(0, 2, 3, 1) -
                              .5) / .28209479177387814
        raw[..., 15] = raw[..., 15].sigmoid()
        end = 18 if metadata("use_2dgs") else 19
        low, high = metadata("scale_min_act"), metadata("scale_max_act")
        raw[..., 16:end] = low + (high - low) * raw[..., 16:end].sigmoid()
        raw[..., end:end + 4] = torch.nn.functional.normalize(raw[...,
                                                                  end:end + 4],
                                                              dim=-1)
    return raw.numpy(), len(mapping)


def native_result(library, model, inputs, backend, threads):
    lib = load_shared_library(resolve_aicore_library(library))
    for name, restype, argtypes in (
        ("options_new", C.c_void_p, []),
        ("options_set_device", None, [C.c_void_p, C.c_char_p]),
        ("options_set_threads", None, [C.c_void_p, C.c_int]),
        ("options_free", None, [C.c_void_p]),
        ("load_opts", C.c_void_p, [C.c_char_p, C.c_void_p]),
        ("last_error", C.c_char_p, [C.c_void_p]),
        ("run", C.c_int, [
            C.c_void_p,
            C.POINTER(C.c_float), C.c_int32, C.c_int32, C.c_int32,
            C.POINTER(C.POINTER(C.c_float)),
            C.POINTER(C.c_size_t)
        ]),
        ("free_buffer", None, [C.c_void_p]),
        ("free", None, [C.c_void_p]),
    ):
        function = getattr(lib, "aicore_gaussian_" + name)
        function.restype, function.argtypes = restype, argtypes
    opts = lib.aicore_gaussian_options_new()
    lib.aicore_gaussian_options_set_device(opts, backend.encode())
    lib.aicore_gaussian_options_set_threads(opts, threads)
    ctx = lib.aicore_gaussian_load_opts(str(model).encode(), opts)
    lib.aicore_gaussian_options_free(opts)
    if not ctx:
        raise RuntimeError(lib.aicore_gaussian_last_error(None))
    output, count = C.POINTER(C.c_float)(), C.c_size_t()
    try:
        status = lib.aicore_gaussian_run(
            ctx, inputs.ctypes.data_as(C.POINTER(C.c_float)), len(inputs), 512,
            512, C.byref(output), C.byref(count))
        if status:
            raise RuntimeError(lib.aicore_gaussian_last_error(ctx))
        return np.ctypeslib.as_array(output, shape=(count.value,)).copy()
    finally:
        lib.aicore_gaussian_free_buffer(output)
        lib.aicore_gaussian_free(ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    variant = args.model.stem.removeprefix("freesplatter-").rsplit("-", 1)[0]
    source = args.assets / "freesplatter_reference/transformer.py"
    checkpoint = args.assets / f"freesplatter_reference/freesplatter-{variant}.safetensors"
    for path, digest in ((source, SOURCE_SHA256), (checkpoint,
                                                   CHECKPOINTS[variant])):
        if not path.is_file():
            print("Missing pinned Gaussian reference: " + str(path),
                  file=sys.stderr)
            return 77
        if sha256_file(path) != digest:
            raise ValueError("Gaussian reference digest mismatch: " + str(path))
    relative = ([
        "views_to_scene/scannetpp_1/001.jpg",
        "views_to_scene/scannetpp_1/002.jpg"
    ] if variant == "scene" else [
        "views_to_3d/GSO_CASTLE_BLOCKS/002.png",
        "views_to_3d/GSO_CASTLE_BLOCKS/007.png"
    ])
    images = []
    for name in relative:
        with Image.open(args.assets / "freesplatter_examples" / name) as image:
            image = image.convert("RGBA")
            background = Image.new("RGBA", image.size, "white")
            background.alpha_composite(image)
            width, height = image.size
            side = min(width, height)
            left, top = (width - side) // 2, (height - side) // 2
            image = background.crop((left, top, left + side, top + side))
            image = image.convert("RGB").resize((512, 512),
                                                Image.Resampling.BICUBIC)
            images.append(np.asarray(image))
    inputs = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2),
                                  dtype=np.float32) / 255
    expected, weights = original_reference(source, checkpoint, args.model,
                                           inputs, args.threads)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.report.with_suffix(".reference.npz"),
             inputs=inputs,
             expected=expected)
    actual = native_result(args.library, args.model, inputs, args.backend,
                           args.threads).reshape(expected.shape)
    a = actual.reshape(-1, expected.shape[-1]).astype(np.float64)
    b = expected.reshape(a.shape).astype(np.float64)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    cosine = (a * b).sum(-1) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
    error = np.abs(a - b).max(-1) / np.maximum(np.abs(b).max(-1), 1)
    import hashlib
    result = dict(task="gaussian",
                  backend=args.backend,
                  upstream_revision=REVISION,
                  source_sha256=SOURCE_SHA256,
                  checkpoint_sha256=CHECKPOINTS[variant],
                  model_sha256=sha256_file(args.model),
                  checked_weights=weights,
                  reference_dtype="float64",
                  reference_weights="original_checkpoint",
                  input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(
                      expected.tobytes()).hexdigest(),
                  output_hash=hashlib.sha256(actual.tobytes()).hexdigest(),
                  reference_min_row_cosine=float(cosine.min()),
                  reference_max_row_error=float(error.max()))
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if cosine.min() >= .9999 and error.max() <= .01 else 1


if __name__ == "__main__":
    sys.exit(main())
