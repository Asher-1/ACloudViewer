#!/usr/bin/env python3
"""Convert the pinned X-AnyLabeling SAM-HQ ViT-L ONNX assets to GGUF.

The encoder's dynamic activation quantization remains part of inference.
Integer kernels are stored as centered F32 integers with their source scales;
relative-position lookup tables are dequantized exactly once, as in ONNX.
The decoder retains its original F32 weights. ONNX is conversion-only.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import gguf
import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from digest_utils import sha256_file as sha256

ENCODER_SHA256 = "ffcdd1134e4078b30649a976a4ded694ffb13600bd390b8ac84f363e8d4591d8"
DECODER_SHA256 = "77a3697b68d5ce4ae9a76218cff7cbc73aab5f8b01ea570ef8eb6b4380f3e1ac"


def weights(path, encoder):
    model = onnx.load(str(path))
    values = {
        value.name: numpy_helper.to_array(value)
        for value in model.graph.initializer
    }
    consumers = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node)
        if node.op_type == "Identity" and node.input[0] in values:
            values[node.output[0]] = values[node.input[0]]

    def bias_after(node):
        pending, seen, biases = [(node.output[0], 0)], set(), set()
        while pending:
            name, depth = pending.pop()
            if depth > 3 or name in seen:
                continue
            seen.add(name)
            for consumer in consumers[name]:
                if consumer.op_type == "Add":
                    biases.update(value for value in consumer.input
                                  if value.endswith(".bias"))
                elif consumer.op_type in ("Cast", "Mul", "Reshape"):
                    pending.extend(
                        (value, depth + 1) for value in consumer.output)
        if len(biases) != 1:
            raise ValueError("ambiguous source linear bias: " + node.name)
        return next(iter(biases)).removesuffix(".bias")

    if encoder:
        count = 0
        for node in model.graph.node:
            if node.op_type not in ("ConvInteger", "MatMulInteger"):
                continue
            kernel = node.input[1]
            name = (kernel.removesuffix(".weight_quantized")
                    if node.op_type == "ConvInteger" else bias_after(node))
            scale = values[kernel.removesuffix("_quantized") + "_scale"]
            zero = values[node.input[3]]
            if scale.size != 1 or zero.size != 1:
                raise ValueError("the pinned encoder uses per-tensor scales")
            value = values[kernel].astype(np.int32) - zero.astype(np.int32)
            if node.op_type == "MatMulInteger":
                value = value.T
            yield name.removeprefix("model.") + ".weight", value
            yield name.removeprefix("model.") + ".scale", scale.reshape(1)
            count += 1
        if count != 99:
            raise ValueError("unexpected SAM-HQ quantized encoder topology")
        for name, value in values.items():
            if not name.startswith("model.image_encoder."):
                continue
            if name.endswith((".bias", ".weight", ".pos_embed")):
                yield name.removeprefix("model."), value
            elif "rel_pos_" in name and name.endswith("_quantized"):
                base = name.removesuffix("_quantized")
                yield base.removeprefix("model."), (value.astype(
                    np.int32) - values[base + "_zero_point"]).astype(
                        np.float32) * values[base + "_scale"]
        for layer, weight, bias in ((1, 10984, 10986), (3, 10988, 10990)):
            yield f"image_encoder.neck.{layer}.weight", values[
                "onnx::Mul_" + str(weight)].reshape(-1)
            yield f"image_encoder.neck.{layer}.bias", values[
                "onnx::Add_" + str(bias)].reshape(-1)
    else:
        for name, value in values.items():
            if name.startswith(("mask_decoder.", "model.prompt_encoder.")):
                yield name.removeprefix("model."), value
        for node in model.graph.node:
            if (node.op_type == "MatMul" and
                    node.input[1].startswith("onnx::MatMul_") and
                    node.input[1] in values):
                yield bias_after(node) + ".weight", values[node.input[1]].T
        for prefix, weight, bias in (
            ("embedding_encoder.1", 2070, 2072),
            ("compress_vit_feat.1", 2074, 2076),
            ("output_upscaling.1", 2137, 2139),
            ("embedding_maskfeature.1", 2141, 2143),
        ):
            yield "mask_decoder." + prefix + ".weight", values[
                "onnx::Mul_" + str(weight)].reshape(-1)
            yield "mask_decoder." + prefix + ".bias", values[
                "onnx::Add_" + str(bias)].reshape(-1)
        tokens = values["onnx::Expand_2078"].reshape(6, 256)
        yield "mask_decoder.iou_token.weight", tokens[:1]
        yield "mask_decoder.mask_tokens.weight", tokens[1:5]
        yield "mask_decoder.hf_token.weight", tokens[5:]
        yield "prompt_encoder.no_mask_embed.weight", values[
            "onnx::Mul_2068"].reshape(1, 256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path, expected in ((args.encoder, ENCODER_SHA256), (args.decoder,
                                                            DECODER_SHA256)):
        if sha256(path) != expected:
            raise ValueError("pinned SAM-HQ source SHA-256 mismatch: " +
                             str(path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), "sam-hq")
    writer.add_int32("sam3.ftype", 0)
    writer.add_string("samhq.encoder_sha256", ENCODER_SHA256)
    writer.add_string("samhq.decoder_sha256", DECODER_SHA256)
    writer.add_string("samhq.activation_quantization", "dynamic-u8-per-tensor")
    names = set()
    tensors = []
    for path, encoder in ((args.encoder, True), (args.decoder, False)):
        for name, value in weights(path, encoder):
            if name in names:
                raise ValueError("duplicate converted tensor: " + name)
            names.add(name)
            value = np.ascontiguousarray(value, dtype=np.float32)
            writer.add_tensor(name, value)
            tensors.append(dict(name=name, shape=list(value.shape)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    args.output.with_suffix(".source.json").write_text(
        json.dumps(dict(encoder_sha256=ENCODER_SHA256,
                        decoder_sha256=DECODER_SHA256,
                        output_sha256=sha256(args.output),
                        size_bytes=args.output.stat().st_size,
                        converter_sha256=sha256(__file__),
                        tensors=tensors),
                   indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
