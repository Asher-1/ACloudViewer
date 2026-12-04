#!/usr/bin/env python3
"""Preserve pinned original BRIA RMBG exports in the existing graph's GGUF.

ONNX is an offline source only. The existing RMBG ggml graph owns inference;
exported convolution fusion and matrix transposition are resolved offline.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import gguf
import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from digest_utils import sha256_file

SOURCE_SHA256 = "8cafcf770b06757c4eaced21b1a88e57fd2b66de01b8045f35f01535ba742e0f"
SOURCE_V20_SHA256 = "56d8cb598c3013596abd973f88470f562d60fb98bc885f10c648a4da123218ee"
SOURCE_V20_QUANT_SHA256 = "7465fa76db43bfa9bda7c8a971b29f75848310e7ecc9f7ccc62266eef418e54a"


def runtime_name(name):
    """Map source module names to the existing RMBG weight-map names."""
    parts = name.removeprefix("/model/").removeprefix("model.").split("/")
    parts = [
        part for i, part in enumerate(parts)
        if i + 1 == len(parts) or not parts[i + 1].startswith(part + ".")
    ]
    name = "_".join(parts).replace(".", "_")
    for source, target in [("decoder_gdt_convs_attn_", "gdta"),
                           ("decoder_gdt_convs_", "gdt"),
                           ("decoder_decoder_block", "db"),
                           ("decoder_lateral_block", "lat"),
                           ("decoder_ipt_blk", "ipt"),
                           ("decoder_conv_out1_0_", "out1_"),
                           ("squeeze_module_0_", "sq0_")]:
        if name.startswith(source):
            return target + name[len(source):]
    if not name.startswith("bb_"):
        raise ValueError(f"unsupported source module: {name}")
    return name


def v20_weights(model, quantized=None):
    """Undo export-only transforms; never borrow another checkpoint's weights."""
    weights, mapping = {}, []
    quantized_values = ({
        value.name: numpy_helper.to_array(value)
        for value in quantized.graph.initializer
    } if quantized is not None else {})

    def add(name, value, source, transform="identity"):
        value = np.ascontiguousarray(value, dtype=np.float32)
        if name in weights or len(name) >= 64:
            raise ValueError(f"invalid or duplicate runtime tensor: {name}")
        weights[name] = value
        mapping.append(
            dict(source=source,
                 tensor=name,
                 shape=list(value.shape),
                 transform=transform,
                 sha256=hashlib.sha256(value.tobytes()).hexdigest()))

    for tensor in model.graph.initializer:
        value = numpy_helper.to_array(tensor)
        source, transform, scale = tensor.name, "identity", None
        if tensor.name + "_quantized" in quantized_values:
            source = tensor.name + "_quantized"
            zero = quantized_values[tensor.name + "_zero_point"]
            scale = quantized_values[tensor.name + "_scale"]
            if zero.size != 1 or scale.size != 1:
                raise ValueError(
                    "the pinned source uses per-tensor quantization")
            value = (quantized_values[source].astype(np.int32) -
                     zero.astype(np.int32)).astype(np.float32)
            transform = "centered_u8"
        elif quantized is not None and tensor.name in quantized_values:
            if not np.array_equal(value, quantized_values[tensor.name]):
                raise ValueError(
                    "the quantized source changed a floating parameter")
        if tensor.name.startswith("model."):
            name = runtime_name(tensor.name)
            patch = re.fullmatch(r"ipt([2-5])_conv1_weight", name)
            if patch:
                # The export concatenates patches in (wg hg c) order. The
                # existing graph uses (c hg wg); permute the consuming weights
                # instead of adding a second runtime patch layout.
                grid = 2**int(patch.group(1))
                out, channels, kh, kw = value.shape
                if channels != 3 * grid * grid:
                    raise ValueError("the source image-patch layout changed")
                value = value.reshape(out, grid, grid, 3, kh,
                                      kw).transpose(0, 3, 2, 1, 4,
                                                    5).reshape(value.shape)
                transform = ("centered_u8_" if scale is not None else
                             "") + "source_patch_channels_to_c_hg_wg"
            add(name, value, source, transform)
            if scale is not None:
                add(
                    name.removesuffix("_weight") + "_scale", scale.reshape(1),
                    source, "source_scale")
        elif tensor.name.endswith("/Transpose_output_0") and value.ndim == 2:
            stem = tensor.name.removesuffix("/Transpose_output_0")
            name = runtime_name(stem) + "_weight"
            add(name, value.T, source,
                "transpose" if scale is None else "centered_u8_transpose")
            if scale is not None:
                add(
                    name.removesuffix("_weight") + "_scale", scale.reshape(1),
                    source, "source_scale")
        elif (re.fullmatch(
                r"/model/bb/layers\.\d+/blocks\.\d+/attn/"
                r"Unsqueeze_\d+_output_0", tensor.name) and value.ndim == 4 and
              value.shape[0] == 1 and value.shape[2:] == (144, 144)):
            # Swin's index is a deterministic function of window coordinates.
            # Recover each of the 529 offsets and verify every expanded value.
            y, x = np.divmod(np.arange(144), 12)
            index = ((y[:, None] - y[None, :] + 11) * 23 + x[:, None] -
                     x[None, :] + 11)
            heads = value.shape[1]
            table = np.empty((529, heads), np.float32)
            table[index.reshape(-1)] = value[0].reshape(heads, -1).T
            expanded = table[index].transpose(2, 0, 1)[None]
            if not np.array_equal(expanded, value):
                raise ValueError(
                    "source relative position bias is not invertible")
            stem = runtime_name(tensor.name.rsplit("/", 1)[0])
            add(stem + "_relative_position_bias_table", table, tensor.name,
                "inverse_relative_position_gather")
            add(stem + "_relative_position_index", index, tensor.name,
                "window_coordinate_index")
    fused = 0
    for node in model.graph.node:
        if node.op_type != "Conv" or not node.output[0].endswith(
                "/BatchNormalization_output_0"):
            continue
        # The source Conv already owns the fused affine transform. Supply an
        # exact identity for the graph's existing normalization weight slots.
        prefix = runtime_name(node.output[0].rsplit("/", 1)[0]) + "_"
        channels = len(weights[runtime_name(node.input[2])])
        for suffix, fill in [("weight", 1.), ("bias", 0.), ("running_mean", 0.),
                             ("running_var", np.float32(1.) - np.float32(1e-5))
                            ]:
            add(prefix + suffix, np.full(channels, fill, np.float32), node.name,
                "identity_after_source_fusion")
        fused += 1
    if (sum(x["transform"].endswith("transpose") for x in mapping) != 99 or
            sum(x["transform"] == "inverse_relative_position_gather"
                for x in mapping) != 24 or fused != 43):
        raise ValueError("the original RMBG-2.0 export inventory changed")
    if quantized is not None and sum(
            x["transform"] == "source_scale" for x in mapping) != 200:
        raise ValueError("the original dynamic quantization inventory changed")
    return weights, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--floating-source",
        type=Path,
        help="Pinned RMBG-2.0 floating export for quantized graph mapping")
    args = parser.parse_args()
    source_sha = sha256_file(args.onnx)
    if source_sha not in (SOURCE_SHA256, SOURCE_V20_SHA256,
                          SOURCE_V20_QUANT_SHA256):
        parser.error("the input is not a pinned X-AnyLabeling BRIA export")
    model = onnx.load(args.onnx)
    quantized = None
    if source_sha == SOURCE_V20_QUANT_SHA256:
        if (args.floating_source is None or
                sha256_file(args.floating_source) != SOURCE_V20_SHA256):
            parser.error(
                "quantized conversion requires the pinned floating export")
        quantized, model = model, onnx.load(args.floating_source)
    initializers = {value.name: value for value in model.graph.initializer}
    weights = {}
    mapping = []
    for node in model.graph.node if source_sha == SOURCE_SHA256 else []:
        if node.op_type != "Conv":
            continue
        if len(node.input) != 3 or not node.name.endswith("/Conv"):
            raise ValueError(f"unsupported source convolution: {node.name}")
        prefix = node.name.removesuffix("/Conv").strip("/").replace("/", "_")
        for suffix, source in zip(("weight", "bias"), node.input[1:]):
            name = prefix + "_" + suffix
            value = numpy_helper.to_array(initializers[source])
            if value.dtype != np.float32 or name in weights:
                raise ValueError(f"unexpected source tensor: {source}")
            weights[name] = np.ascontiguousarray(value)
            mapping.append(
                dict(source=source,
                     tensor=name,
                     shape=list(value.shape),
                     sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    if source_sha != SOURCE_SHA256:
        weights, mapping = v20_weights(model, quantized)
    elif len(weights) != 228 or {row["source"] for row in mapping
                                } != set(initializers):
        raise ValueError(
            "the original 114-convolution initializer inventory changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), "rmbg")
    v14 = source_sha == SOURCE_SHA256
    writer.add_string("rmbg.architecture",
                      "bria_rmbg_1_4" if v14 else "swin_v1_l")
    writer.add_string("rmbg.source_sha256", source_sha)
    if quantized is not None:
        writer.add_string("rmbg.activation_quantization",
                          "dynamic-u8-per-tensor")
    writer.add_uint32("rmbg.input_size", 1024)
    writer.add_array("rmbg.img.mean", [0.5] * 3 if v14 else [.485, .456, .406])
    writer.add_array("rmbg.img.std", [1.0] * 3 if v14 else [.229, .224, .225])
    for name, value in weights.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    receipt = dict(source_sha256=source_sha,
                   model_sha256=sha256_file(args.output),
                   model_bytes=args.output.stat().st_size,
                   tensors=mapping)
    args.output.with_suffix(".conversion.json").write_text(
        json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
