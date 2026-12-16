#!/usr/bin/env python3
"""Convert pinned X-AnyLabeling original SAM and SAM-HQ assets to GGUF.

Floating encoder kernels retain their source values. Dynamic activation
quantization remains part of inference for quantized source encoders.
Integer kernels are stored as centered F32 integers with their source scales;
relative-position lookup tables are dequantized exactly once, as in ONNX.
Decoder projections also retain their source activation arithmetic. ONNX is
conversion-only.
"""

import argparse
import hashlib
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
SAM_ENCODER_SHA256 = "04591a344ef042b4519ca98c6084ad14df8795d6d48be8d58e37966f47536aac"
SAM_DECODER_SHA256 = "a49fff08496bc18faebd46e9268d483535feec50306c906a56a70ecf05ae4ac8"
MED2D_ENCODER_SHA256 = "b54683b12dec94a6e538de906fbf12d43f6249bf29d8b595b63d0b3d617e0919"
MED2D_DECODER_SHA256 = "7fa224f484c9fdcb2b8cbbfa82553e0d2e211da64553d54c503f6aef0ce18ef4"
EDGE_ENCODER_SHA256 = "8d35ad4c6618f8a0ee9bade08920e266759e3f33fe15cb2d2b3655359e3fad26"
EDGE_DECODER_SHA256 = "bb4eb4f915ad63ef48a5903a1f0db3019bc7055c17076feffe857f5e17bc59b6"
GECO_ENCODER_SHA256 = "7d84fc5e8dfb85ba62de860e4ce4416ea6ce20804744ea1d815a383f79c528e2"
GECO_DECODER_SHA256 = "d263748cf9d0affd7c7108c889be24af3c109067b2c02bbedb8d77b4672f7f4c"
GECO_ENCODER_DATA_SHA256 = "45f82b0f8f0a8834fad4e411fab5118ae07017525dd37927a1ace557112f436b"
EFFICIENTVIT_SOURCE_PAIRS = {
    "l0": ("9372e9883a4f14463c76d5cfe1b033dceffa88dc1b53b0abefa22d69c6590f92",
           "6337adb34eeee99e57e09d56164f5a05be7c567983e969586b1f9c66059b1ecb"),
    "l1": ("bfd8fe3c157a6971c83981987f5e899c7872137a79a788f24818c1eb872f2dab",
           "eff88fbe7ed23c15e1d028c8b94140f2579c2fa7ce8b17a0634801c9ed84c45e"),
}
SAM_SOURCE_PAIRS = {
    (SAM_ENCODER_SHA256, SAM_DECODER_SHA256),
    ("2f74af6001586a13ab1a855f5db512b710a94504d00be1e3f858da9537c467d9",
     "1a81769535ccf1d8f45f28018d84a4e7b3aa99d64468aa3cf6941af6dcee6f5e"),
    ("453b38c37763a0f615b9073c18da6d685fddae5734f81590933b8dc069a36d2e",
     "40b02c2f694bb87b8360bb04ad8aaa84eab9673f4092b4911e0513890812b42e"),
    ("8194c6e5a9d338014e5312f65e4b1ee9aa36f82c31357b26c74e44e029fc7037",
     "c46fb524ef20d5c5eac95f79a883a089d2f7057ad44186fc2496cde934e2cc33"),
    ("57a266917631ba12f1c9b7040af9e5bc0c8d346119899d936a5c28798984f5f9",
     "4865d73355fca9b8a87a1d52f3b49163b158bc7c0c19b4e85762a771d4b38c3f"),
    ("2961df55d9092ef6a804796b02a744923797772893fa3de2ad5d9fa26685fd21",
     "22cf85e35d14182f4b4712364264c06b22edbef63f065189586f080ef4e2f325"),
}


def weights(model, encoder, family="sam-hq"):
    if family == "geco" and encoder:
        # GeCo fine-tunes the SAM-HQ encoder and moves its two HQ upscalers
        # into the encoder export. Reuse the SAM tensor owner and layout.
        def rename(name):
            if name.startswith("backbone."):
                return "image_encoder." + name.removeprefix("backbone.")
            return name

        for tensor in model.graph.initializer:
            tensor.name = rename(tensor.name)
        for node in model.graph.node:
            node.name = node.name.replace("/backbone/", "/image_encoder/")
            for index, name in enumerate(node.input):
                node.input[index] = rename(name)
            for index, name in enumerate(node.output):
                node.output[index] = rename(name)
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

    def normalization_after(kernel_name, width):
        origins = [
            node for node in model.graph.node
            if node.op_type in ("Conv", "ConvInteger",
                                "ConvTranspose") and kernel_name in node.input
        ]
        if len(origins) != 1:
            raise ValueError("ambiguous source normalization kernel: " +
                             kernel_name)
        pending = [(name, 0) for name in origins[0].output]
        seen, coefficients = set(), []
        while pending:
            name, depth = pending.pop(0)
            if name in seen or depth > 10:
                continue
            seen.add(name)
            for node in consumers[name]:
                if node.op_type == "Mul":
                    for value in node.input:
                        if (value in values and values[value].size == width and
                                value.startswith("onnx::Mul_")):
                            following = [
                                item for item in consumers[node.output[0]]
                                if item.op_type == "Add"
                            ]
                            biases = [
                                value for item in following
                                for value in item.input
                                if value in values and values[value].size ==
                                width and value.startswith("onnx::Add_")
                            ]
                            if len(biases) != 1:
                                raise ValueError("ambiguous normalization bias")
                            coefficients.append((depth, value, biases[0]))
                if node.op_type not in ("Conv", "ConvInteger", "ConvTranspose"):
                    pending.extend((value, depth + 1) for value in node.output)
        if not coefficients:
            raise ValueError("missing source normalization: " + kernel_name)
        first = min(item[0] for item in coefficients)
        pairs = {(weight, bias)
                 for depth, weight, bias in coefficients
                 if depth == first}
        if len(pairs) != 1:
            raise ValueError("ambiguous source normalization: " + kernel_name)
        weight, bias = next(iter(pairs))
        return values[weight].reshape(-1), values[bias].reshape(-1)

    if encoder and family == "efficientvit_sam":
        convolutions = [node for node in model.graph.node if node.op_type == "Conv"]
        if len(convolutions) not in (69, 97):
            raise ValueError("unexpected pinned EfficientViT convolution count")
        for index, node in enumerate(convolutions):
            base = f"image_encoder.efficientvit.{index}"
            yield base + ".weight", values[node.input[1]]
            if len(node.input) == 3:
                yield base + ".bias", values[node.input[2]]
        weight, bias = normalization_after(convolutions[-1].input[1], 256)
        yield "image_encoder.efficientvit.norm.weight", weight
        yield "image_encoder.efficientvit.norm.bias", bias
    elif encoder and family == "edge_sam":
        # The pinned RepViT export already folds BatchNorm into each branch.
        # Keep the 128 backbone/FPN convolutions in source execution order;
        # retain the two neck convolutions under the shared SAM neck owner.
        count = 0
        for node in model.graph.node:
            if node.op_type != "Conv":
                continue
            base = (f"image_encoder.repvit.{count}" if count < 128 else
                    f"image_encoder.neck.{(count - 128) * 2}")
            yield base + ".weight", values[node.input[1]]
            if len(node.input) == 3:
                yield base + ".bias", values[node.input[2]]
            count += 1
        if count != 130:
            raise ValueError("unexpected pinned RepViT convolution count")
        for layer in (1, 3):
            weight, bias = normalization_after(
                f"model.image_encoder.neck.{layer - 1}.weight", 256)
            yield f"image_encoder.neck.{layer}.weight", weight
            yield f"image_encoder.neck.{layer}.bias", bias
    elif encoder and "image_encoder.layers.1.blocks.0.attn.qkv.bias" in values:
        if family != "sam":
            raise ValueError("TinyViT requires the original SAM decoder")
        convolutions = projections = biases = 0
        for node in model.graph.node:
            if node.op_type == "Conv":
                kernel = node.input[1]
                if kernel.startswith("image_encoder."):
                    name = kernel.removesuffix(".weight")
                else:
                    name = node.name.removeprefix("/").removesuffix(
                        "/c/Conv").replace("/",
                                           ".").replace(".seq.seq.", ".seq.")
                yield name + ".weight", values[kernel]
                if len(node.input) == 3:
                    yield name + ".bias", values[node.input[2]]
                convolutions += 1
            elif (node.op_type == "MatMul" and node.input[1] in values and
                  node.input[1].startswith("onnx::MatMul_")):
                yield bias_after(node) + ".weight", values[node.input[1]].T
                projections += 1
            elif node.op_type == "Constant" and node.name.endswith(
                    "/attn/Constant_5"):
                value = numpy_helper.to_array(node.attribute[0].t)
                if value.ndim != 3 or value.shape[1] != value.shape[2]:
                    raise ValueError("unexpected TinyViT attention bias")
                name = node.name.removeprefix("/").removesuffix(
                    "/Constant_5").replace("/", ".")
                yield name + ".bias", value
                biases += 1
        if (convolutions, projections, biases) != (29, 40, 10):
            raise ValueError("unexpected pinned TinyViT encoder topology")
        for name, value in values.items():
            if name.startswith("image_encoder.layers."):
                yield name, value
        for layer in (1, 3):
            weight, bias = normalization_after(
                f"image_encoder.neck.{layer - 1}.weight", 256)
            yield f"image_encoder.neck.{layer}.weight", weight
            yield f"image_encoder.neck.{layer}.bias", bias
    elif encoder:
        count = 0
        source_prefix = "" if family in ("sam", "geco") else "model."
        patch = values[source_prefix + "image_encoder.patch_embed.proj.bias"]
        dimensions = {768: 12, 1024: 24, 1280: 32}
        if patch.size not in dimensions:
            raise ValueError("unsupported SAM-HQ encoder width")
        depth = dimensions[patch.size]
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
        if count not in (0, depth * 4 + 3):
            raise ValueError("unexpected SAM-HQ quantized encoder topology")
        medical_projections = {}
        if family == "sam_med2d":
            adapters = 0
            for node in model.graph.node:
                if node.op_type != "GlobalAveragePool":
                    continue
                pending = list(node.output)
                projections = []
                while pending and len(projections) < 2:
                    name = pending.pop(0)
                    for consumer in consumers[name]:
                        if consumer.op_type == "MatMul":
                            projections.append(consumer)
                        if consumer.op_type in ("Reshape", "MatMul", "Relu"):
                            pending.extend(consumer.output)
                if len(projections) != 2:
                    raise ValueError("incomplete medical channel adapter")
                for layer, projection in zip((0, 2), projections):
                    medical_projections[projection.name] = (
                        f"image_encoder.blocks.{adapters}.Adapter.channel.{layer}")
                adapters += 1
            if adapters != 12:
                raise ValueError("unexpected medical adapter count")
        if not count:
            for node in model.graph.node:
                if (node.op_type == "MatMul" and node.input[1] in values and
                        node.input[1].startswith("onnx::MatMul_")):
                    if family == "sam_med2d" and node.name in medical_projections:
                        name = medical_projections[node.name]
                    else:
                        name = bias_after(node).removeprefix("model.")
                    yield name + ".weight", values[node.input[1]].T
        for name, value in values.items():
            if not name.startswith(source_prefix + "image_encoder."):
                continue
            if name.endswith(
                (".bias", ".weight", ".pos_embed")) or (not count and
                                                        "rel_pos_" in name):
                if (name.endswith(".pos_embed") and
                        value.shape == (1, patch.size, 64, 64)):
                    value = value.transpose(0, 2, 3, 1)
                yield name.removeprefix("model."), value
            elif "rel_pos_" in name and name.endswith("_quantized"):
                base = name.removesuffix("_quantized")
                yield base.removeprefix("model."), (value.astype(
                    np.int32) - values[base + "_zero_point"]).astype(
                        np.float32) * values[base + "_scale"]
        # Optimized source encoders fold relative-position gathers into
        # [query, key, channel] constants. Recover their original lookup table
        # only when every repeated offset has the same source value.
        for node in model.graph.node:
            if node.op_type != "Einsum" or node.input[1] not in values:
                continue
            equation = next(
                attr.s for attr in node.attribute if attr.name == "equation")
            axis = {
                b"bhwc,hkc->bhwk": "h",
                b"bhwc,wkc->bhwk": "w"
            }.get(equation)
            if axis is None:
                continue
            base = node.name.removeprefix("/").rsplit("/",
                                                      1)[0].replace("/", ".")
            if not base.startswith("image_encoder.blocks."):
                raise ValueError("unexpected folded relative-position owner")
            table = values[node.input[1]]
            if (table.ndim != 3 or table.shape[0] != table.shape[1] or
                    table.shape[2] != patch.size // {
                        768: 12,
                        1024: 16,
                        1280: 16
                    }[patch.size]):
                raise ValueError("unexpected folded relative-position shape")
            size = table.shape[0]
            lookup = np.stack([
                table[max(offset, 0), max(-offset, 0)]
                for offset in range(1 - size, size)
            ])
            indices = (np.arange(size)[:, None] - np.arange(size)[None, :] +
                       size - 1)
            if not np.array_equal(table, lookup[indices]):
                raise ValueError("inconsistent folded relative-position values")
            yield base + ".rel_pos_" + axis, lookup
        for layer in (1, 3):
            kernel = f"{source_prefix}image_encoder.neck.{layer - 1}.weight"
            if count:
                kernel += "_quantized"
            weight, bias = normalization_after(kernel, 256)
            yield f"image_encoder.neck.{layer}.weight", weight
            yield f"image_encoder.neck.{layer}.bias", bias
        if family == "geco":
            for prefix, width in (("embedding_encoder", 64),
                                  ("compress_vit_feat", 256)):
                for layer in (0, 3):
                    for suffix in ("weight", "bias"):
                        name = f"{prefix}.{layer}.{suffix}"
                        yield "mask_decoder." + name, values[name]
                weight, bias = normalization_after(prefix + ".0.weight", width)
                yield f"mask_decoder.{prefix}.1.weight", weight
                yield f"mask_decoder.{prefix}.1.bias", bias
    elif family == "geco":
        for name, value in values.items():
            if not name.startswith("onnx::"):
                yield "count_decoder." + name, value
        projections = 0
        for node in model.graph.node:
            if (node.op_type == "MatMul" and node.input[1] in values and
                    node.input[1].startswith("onnx::MatMul_")):
                yield "count_decoder." + bias_after(node) + ".weight", values[
                    node.input[1]].T
                projections += 1
        if projections != 35:
            raise ValueError("unexpected pinned GeCo decoder projections")
    else:
        quantized = any(
            node.op_type == "MatMulInteger" for node in model.graph.node)
        if quantized:
            if family != "sam":
                raise ValueError("unsupported quantized SAM-HQ decoder")
            count = 0
            gaussian = "model.prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"
            for node in model.graph.node:
                if node.op_type != "MatMulInteger":
                    continue
                kernel = node.input[1]
                base = kernel.removesuffix("_quantized")
                scale, zero = values[base + "_scale"], values[node.input[3]]
                if scale.size != 1 or zero.size != 1:
                    raise ValueError(
                        "the pinned decoder uses per-tensor scales")
                value = values[kernel].astype(np.int32) - zero.astype(np.int32)
                if base == gaussian:
                    name = gaussian.removeprefix("model.")
                else:
                    name = bias_after(node) + ".weight"
                    value = value.T
                yield name, value
                yield name.removesuffix(".weight") + ".scale", scale.reshape(1)
                count += 1
            if count != 48:
                raise ValueError(
                    "unexpected original SAM quantized decoder topology")
            dense = [
                value for value in values.values()
                if value.shape == (1, 1, 256, 64, 64)
            ]
            if len(dense) != 1:
                raise ValueError("ambiguous source dense positional embedding")
            yield "prompt_encoder.dense_pe", dense[0].reshape(256, 64,
                                                              64).transpose(
                                                                  1, 2, 0)
        for name, value in values.items():
            if quantized and (
                    name.endswith(("_quantized", "_zero_point", "_scale")) or
                    name.startswith("model.prompt_encoder.mask_downscaling.")):
                continue
            if name.startswith(("mask_decoder.", "model.prompt_encoder.")):
                yield name.removeprefix("model."), value
        medical_gaussian = None
        for node in model.graph.node:
            if (node.op_type == "MatMul" and
                    node.input[1].startswith("onnx::MatMul_") and
                    node.input[1] in values):
                value = values[node.input[1]]
                if family == "sam_med2d" and value.shape == (2, 128):
                    if medical_gaussian is None:
                        medical_gaussian = value
                        yield "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix", value
                    elif not np.array_equal(value, medical_gaussian):
                        raise ValueError("medical positional matrix alias differs")
                else:
                    yield bias_after(node) + ".weight", value.T
        for prefix, width in (
            ("embedding_encoder", 64),
            ("compress_vit_feat", 256),
            ("output_upscaling", 64),
            ("embedding_maskfeature", 64),
        ):
            if family != "sam-hq" and prefix != "output_upscaling":
                continue
            weight, bias = normalization_after(
                "mask_decoder." + prefix + ".0.weight", width)
            yield "mask_decoder." + prefix + ".1.weight", weight
            yield "mask_decoder." + prefix + ".1.bias", bias
        token_count = 6 if family == "sam-hq" else 5
        tokens = [
            value for name, value in values.items()
            if name.startswith("onnx::Expand_") and value.shape == (1,
                                                                    token_count,
                                                                    256)
        ]
        no_mask = [
            value for name, value in values.items()
            if name.startswith("onnx::Add_" if family == "edge_sam" else "onnx::Mul_") and value.shape == (1, 256, 1, 1)
        ]
        if len(tokens) != 1 or len(no_mask) != 1:
            raise ValueError(
                "ambiguous source output tokens or no-mask embedding")
        tokens = tokens[0].reshape(token_count, 256)
        yield "mask_decoder.iou_token.weight", tokens[:1]
        yield "mask_decoder.mask_tokens.weight", tokens[1:5]
        if family == "sam-hq":
            yield "mask_decoder.hf_token.weight", tokens[5:]
        yield "prompt_encoder.no_mask_embed.weight", no_mask[0].reshape(1, 256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family",
                        choices=("sam", "sam-hq", "sam_med2d", "edge_sam",
                                 "efficientvit_sam", "geco"),
                        default="sam-hq")
    parser.add_argument("--variant", choices=("l0", "l1"))
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--encoder-sha256")
    parser.add_argument("--decoder-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.family == "efficientvit_sam":
        if not args.variant or args.encoder_sha256 or args.decoder_sha256:
            raise ValueError("EfficientViT requires --variant and built-in exact pins")
        args.encoder_sha256, args.decoder_sha256 = EFFICIENTVIT_SOURCE_PAIRS[args.variant]
    elif args.variant:
        raise ValueError("--variant requires --family efficientvit_sam")
    elif args.family == "sam":
        args.encoder_sha256 = args.encoder_sha256 or SAM_ENCODER_SHA256
        args.decoder_sha256 = args.decoder_sha256 or SAM_DECODER_SHA256
        if (args.encoder_sha256, args.decoder_sha256) not in SAM_SOURCE_PAIRS:
            raise ValueError("unsupported original SAM source pair")
    elif args.family == "geco":
        if args.encoder_sha256 or args.decoder_sha256:
            raise ValueError("GeCo sources use the built-in exact pins")
        args.encoder_sha256 = GECO_ENCODER_SHA256
        args.decoder_sha256 = GECO_DECODER_SHA256
        if sha256(args.encoder.parent /
                  "GeCo_encoder_data.bin") != GECO_ENCODER_DATA_SHA256:
            raise ValueError("pinned GeCo external weight SHA-256 mismatch")
    elif args.family == "edge_sam":
        if args.encoder_sha256 or args.decoder_sha256:
            raise ValueError("EdgeSAM sources use the built-in exact pins")
        args.encoder_sha256 = EDGE_ENCODER_SHA256
        args.decoder_sha256 = EDGE_DECODER_SHA256
    elif args.family == "sam_med2d":
        if args.encoder_sha256 or args.decoder_sha256:
            raise ValueError("medical sources use the built-in exact pins")
        args.encoder_sha256 = MED2D_ENCODER_SHA256
        args.decoder_sha256 = MED2D_DECODER_SHA256
    else:
        args.encoder_sha256 = args.encoder_sha256 or ENCODER_SHA256
        args.decoder_sha256 = args.decoder_sha256 or DECODER_SHA256
    for path, expected in ((args.encoder, args.encoder_sha256),
                           (args.decoder, args.decoder_sha256)):
        if (len(expected) != 64 or
                any(c not in "0123456789abcdef" for c in expected) or
                sha256(path) != expected):
            raise ValueError("pinned SAM source SHA-256 mismatch: " + str(path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), args.family)
    writer.add_int32("sam3.ftype", 0)
    prefix = {
        "sam": "sam",
        "sam-hq": "samhq",
        "sam_med2d": "sam_med2d",
        "edge_sam": "edge_sam",
        "efficientvit_sam": "efficientvit_sam",
        "geco": "geco"
    }[args.family]
    writer.add_string(prefix + ".encoder_sha256", args.encoder_sha256)
    writer.add_string(prefix + ".decoder_sha256", args.decoder_sha256)
    if args.family == "efficientvit_sam":
        variant = int(args.variant[1])
        writer.add_string(prefix + ".variant", args.variant)
        writer.add_int32(prefix + ".variant_id", variant)
        writer.add_int32(prefix + ".stage3_depth", 4 + 2 * variant)
        writer.add_int32(prefix + ".attention_depth", 4 + 2 * variant)
        writer.add_int32(prefix + ".neck_depth", 4 + 4 * variant)
        writer.add_int32(prefix + ".input_height", 384)
        writer.add_int32(prefix + ".input_width", 512)
        writer.add_int32(prefix + ".mask_crop_height", 768)
    names = set()
    tensors = []
    quantized = False
    for path, encoder in ((args.encoder, True), (args.decoder, False)):
        model = onnx.load(str(path))
        if encoder and any(node.op_type == "LayerNormalization" and any(
                name.endswith(("image_encoder.blocks.0.norm1.weight",
                               "backbone.blocks.0.norm1.weight"))
                for name in node.input)
                           for node in model.graph.node):
            writer.add_bool(prefix + ".encoder_fused_norm", True)
        for name, value in weights(model, encoder, args.family):
            if name in names:
                raise ValueError("duplicate converted tensor: " + name)
            names.add(name)
            quantized |= name.endswith(".scale")
            value = np.ascontiguousarray(value, dtype=np.float32)
            writer.add_tensor(name, value)
            tensors.append(dict(name=name, shape=list(value.shape),
                                sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    writer.add_string(prefix + ".activation_quantization",
                      "dynamic-u8-per-tensor" if quantized else "none")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(str(args.output))
    if len(reader.tensors) != len(tensors):
        raise ValueError("GGUF tensor count did not round-trip")
    expected = {tensor["name"]: tensor for tensor in tensors}
    for tensor in reader.tensors:
        value = np.ascontiguousarray(tensor.data, dtype=np.float32)
        if (list(value.shape) != expected[tensor.name]["shape"] or
                hashlib.sha256(value.tobytes()).hexdigest() != expected[tensor.name]["sha256"]):
            raise ValueError("GGUF tensor did not round-trip: " + tensor.name)
    args.output.with_suffix(".source.json").write_text(
        json.dumps(dict(family=args.family,
                        encoder_sha256=args.encoder_sha256,
                        decoder_sha256=args.decoder_sha256,
                        output_sha256=sha256(args.output),
                        size_bytes=args.output.stat().st_size,
                        converter_sha256=sha256(__file__),
                        tensors=tensors),
                   indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
