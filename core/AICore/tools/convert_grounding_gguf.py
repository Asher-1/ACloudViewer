#!/usr/bin/env python3
"""Convert pinned GroundingDINO/CountGD assets for native grounded detection.

GroundingDINO's ONNX activation quantization is part of its model. Quantized
linear/conv kernels remain centered integers with separate float32 scales;
they are not silently turned into ordinary floating point layers. The native
graph must quantize each recorded activation before multiplying these kernels.
ONNX is a conversion input only. CountGD uses restricted checkpoint loading.
"""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import sys

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from digest_utils import sha256_file as sha256

UPSTREAM_REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"
MODEL_DIGESTS = {
    "groundingdino-swint":
        "e31ff941eab79c26b038d35e6cf3fb948242bfeabec8533f421c3edfa58c3430",
    "groundingdino-swinb":
        "52395262ad790d15e83c8073c332332063b3e0b5e63fa82825e1fdbaaf113061",
    "groundingdino-fused":
        "d0d1fa1e7b0c1536c88d2359f4182801d83abf093f11aa3b5dcdb8668b8cb6c6",
    "openvision":
        "c1bab864b17db345b4c6e3aaabb5765bc2c0a90d0bc8defb5e664a74a50aa126",
    "upn-large":
        "e0714728a94b471d5e3a6794860f300c5ff53afe9035c8c012543f12eaf41864",
}
TOKENIZER = "anylabeling/services/auto_labeling/configs/bert/bert_base_uncased_tokenizer.json"
TOKENIZER_DIGEST = "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"
COUNTGD_CONFIG = "anylabeling/services/auto_labeling/visualgd/config/cfg_fsc147.py"
COUNTGD_CONFIG_DIGEST = "2a93436732ddc8c233011e13e2917d452edef8eb13ad3d350245d0f53120575b"
UPN_CONFIG = "anylabeling/services/auto_labeling/configs/chatrex/upn_large.py"
UPN_CONFIG_DIGEST = "ecbd674a2b8b2550f40fe9a6ff3953450f9d5e23665b95e0ba1ba01947781fe2"


def grounding_weights(path, family):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    initializers = {
        value.name: numpy_helper.to_array(value)
        for value in model.graph.initializer
    }
    consumers = defaultdict(list)
    aliases = {}
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node)
        if node.op_type == "Identity":
            aliases[node.output[0]] = node.input[0]
    # The pinned exporter splits torch MultiheadAttention's packed projection
    # into anonymous Q/K/V leaves. Give those leaves their architectural role;
    # no ONNX node ids are needed by the inference implementation.
    fused = family == "groundingdino-fused"
    swinb = family in ("groundingdino-swinb", "groundingdino-fused")
    projections = {}
    for layer in range(6):
        groups = [
            ((13433 + 1554 * layer) if swinb else (9310 + 582 * layer),
             f"transformer.encoder.text_layers.{layer}.self_attn"),
            ((23146 + 1669 * layer) if swinb else (13191 + 697 * layer),
             f"transformer.decoder.layers.{layer}.self_attn"),
            ((23242 + 1669 * layer) if swinb else (13287 + 697 * layer),
             f"transformer.decoder.layers.{layer}.ca_text"),
        ]
        for first, base in groups:
            for index, role in enumerate(("q_proj", "k_proj", "v_proj")):
                projections[
                    f"MatMul_{first + 2 * index}_quant"] = base + "." + role
    linear = []
    kernels = set()
    if fused:
        producers = {
            value: node for node in model.graph.node for value in node.output
        }
        roles = {}
        converted = {}
        for node in model.graph.node:
            if node.op_type == "Attention":
                layer = int(node.name.removeprefix("Attention_"))
                base = f"bert.encoder.layer.{layer}.attention.self."
                for role, value, bias in zip(
                    ("query", "key", "value"),
                        np.split(initializers[node.input[1]], 3, axis=1),
                        np.split(initializers[node.input[2]], 3)):
                    converted[base + role + ".weight"] = value.T
                    converted[base + role + ".bias"] = bias
                kernels.update(node.input[1:3])
            if node.op_type != "MultiHeadAttention":
                continue
            base = node.name.strip("/").removesuffix(
                "/MultiHeadAttention").replace("/", ".").removesuffix("_ort")
            if len(node.input) > 3 and node.input[3]:
                if np.any(initializers[node.input[3]]):
                    raise ValueError("unexpected additional attention bias")
            for role, value in zip(("q_proj", "k_proj", "v_proj"),
                                   node.input[:3]):
                name = base + "." + role
                if value in initializers:
                    converted[name + ".constant"] = initializers[value][0]
                    kernels.add(value)
                    continue
                add = producers[value]
                if add.op_type != "Add":
                    raise ValueError("unexpected attention projection input")
                bias = [v for v in add.input if v in initializers]
                product = [producers[v] for v in add.input if v in producers]
                if len(bias) != 1 or len(
                        product) != 1 or product[0].op_type != "MatMul":
                    raise ValueError("unexpected attention projection topology")
                roles[product[0].name] = name
                aliases[name + ".bias"] = bias[0]
            output = node.output[0]
            while len(
                    consumers[output]
            ) == 1 and consumers[output][0].op_type in ("Transpose", "Reshape",
                                                        "Identity"):
                output = consumers[output][0].output[0]
            following = [v for v in consumers[output] if v.op_type == "MatMul"]
            if len(following) != 1:
                raise ValueError("unexpected attention output projection")
            roles[following[0].name] = base + ".out_proj"
        for node in model.graph.node:
            if node.op_type != "MatMul" or node.input[1] not in initializers:
                continue
            kernel = node.input[1]
            name = node.name.strip("/").removesuffix("/MatMul").replace(
                "/", ".")
            if name.startswith("backbone.backbone."):
                name = name.removeprefix("backbone.")
            biases = {
                v for consumer in consumers[node.output[0]]
                if consumer.op_type in ("Add", "BiasGelu")
                for v in consumer.input if v.endswith(".bias")
            }
            if len(biases) == 1:
                name = next(iter(biases)).removesuffix(".bias")
            name = roles.get(node.name, name)
            if node.name in roles and name + ".bias" not in aliases:
                biases = {
                    v for consumer in consumers[node.output[0]]
                    if consumer.op_type == "Add" for v in consumer.input
                    if v in initializers
                }
                if len(biases) != 1:
                    raise ValueError("unexpected attention output bias")
                aliases[name + ".bias"] = next(iter(biases))
            value = initializers[kernel].T
            target = name + ".weight"
            if target in converted and not np.array_equal(
                    converted[target], value):
                raise ValueError("inconsistent shared floating projection")
            converted[target] = value
            kernels.add(kernel)
        for name, value in converted.items():
            yield name, value
    for node in model.graph.node:
        if node.op_type not in ("MatMulInteger", "ConvInteger"):
            continue
        kernel = node.input[1]
        if kernel not in initializers or kernel in kernels:
            raise ValueError("unexpected shared/nonconstant integer kernel")
        kernels.add(kernel)
        # Retain the source node identity for the few packed-attention and
        # patch-merge kernels whose ONNX export has no named bias leaf.
        name = "source." + node.name.removesuffix("_quant")
        if node.name in projections:
            name = projections[node.name]
        merge_nodes = dict(
            zip(("MatMul_4867_quant", "MatMul_5998_quant",
                 "MatMul_11300_quant") if swinb else
                ("MatMul_3834_quant", "MatMul_4965_quant", "MatMul_7177_quant"),
                range(3)))
        if node.name in merge_nodes:
            name = "backbone.0.layers.%d.downsample.reduction" % merge_nodes[
                node.name]
        pending = [(node.output[0], 0)]
        visited = set()
        biases = set()
        constant_biases = set()
        while pending:
            current, depth = pending.pop()
            if depth > 3 or current in visited:
                continue
            visited.add(current)
            for consumer in consumers[current]:
                if consumer.op_type == "Add":
                    biases.update(value for value in consumer.input
                                  if value.endswith(".bias"))
                    constant_biases.update(value for value in consumer.input
                                           if value in initializers and
                                           initializers[value].ndim == 1)
                elif consumer.op_type in ("Cast", "Mul", "Reshape"):
                    pending.extend(
                        (value, depth + 1) for value in consumer.output)
        if len(biases) == 1:
            name = next(iter(biases)).removesuffix(".bias")
        if node.name in projections:
            if len(constant_biases) != 1:
                raise ValueError("unexpected packed-attention bias topology")
            aliases[name + ".bias"] = next(iter(constant_biases))
        if node.op_type == "ConvInteger":
            name = kernel.removesuffix(".weight_quantized")
        scale_name = kernel.removesuffix("_quantized") + "_scale"
        zero = initializers[node.input[3]]
        scale = initializers[scale_name]
        if zero.size != 1 or scale.size != 1:
            raise ValueError("the pinned model uses per-tensor quantization")
        raw = initializers[kernel].astype(np.int32) - zero.astype(np.int32)
        if node.op_type == "MatMulInteger":
            raw = raw.T
        linear.append({
            "name": name,
            "source_node": node.name,
            "source_kernel": kernel,
            "activation": node.input[0].removesuffix("_quantized"),
            "output": node.output[0],
            "kind": node.op_type,
        })
        yield name + ".weight", raw.astype(np.float32)
        yield name + ".scale", np.asarray(scale, dtype=np.float32).reshape(1)
    if len(linear) != (0 if fused else 378 if swinb else 330):
        raise ValueError("unexpected quantized GroundingDINO topology")
    # The decoder reuses the same trained projections through floating-point
    # MatMul nodes after its first iteration. Those original kernels differ
    # from the quantized copies and must retain their own execution semantics.
    floating = {}
    for node in ([] if fused else model.graph.node):
        if node.op_type != "MatMul":
            continue
        kernel = node.input[1]
        while kernel in aliases:
            kernel = aliases[kernel]
        if kernel not in initializers:
            continue
        biases = {
            value for consumer in consumers[node.output[0]]
            if consumer.op_type == "Add" for value in consumer.input
            if value.endswith(".bias")
        }
        if len(biases) != 1:
            raise ValueError("unexpected floating decoder projection")
        name = next(iter(biases)).removesuffix(".bias")
        if name in floating and floating[name] != kernel:
            raise ValueError("inconsistent shared floating decoder kernel")
        floating[name] = kernel
    if len(floating) != (0 if fused else 5):
        raise ValueError("unexpected floating decoder kernel inventory")
    for name, kernel in floating.items():
        yield name + ".floating.weight", initializers[kernel].T
    # Exported position frequencies retain the checkpoint framework's rounded
    # values. Recomputing pow() changes a few entries by one ULP and can change
    # the downstream dynamic activation quantization.
    divisors = {
        node.input[1] for node in model.graph.node if node.op_type == "Div"
    }
    frequencies = dict(initializers)
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output[0] in divisors:
            value = next(
                (attr.t for attr in node.attribute if attr.name == "value"),
                None)
            if value is not None:
                frequencies[node.output[0]] = numpy_helper.to_array(value)
    for role, count, temperature in (("image", 128, 20.), ("text", 256, 10000.),
                                     ("query", 128, 10000.)):
        expected = np.asarray(
            [temperature**(2 * (i // 2) / count) for i in range(count)],
            dtype=np.float32)
        candidates = sorted(
            name for name in divisors
            if name in frequencies and frequencies[name].shape == (count,) and
            np.allclose(frequencies[name], expected, rtol=1e-6, atol=0))
        if not candidates or any(not np.array_equal(frequencies[
                candidates[0]], frequencies[name]) for name in candidates):
            raise ValueError("inconsistent source position frequencies: " +
                             role)
        yield "transformer.position." + role + "_frequency", frequencies[
            candidates[0]]
    level_names = [
        name for name, value in initializers.items()
        if value.shape == (1, 1, 256)
    ]
    if len(level_names) != 4:
        raise ValueError("unexpected feature-level embedding inventory")
    if any(initializers[name].shape != (1, 1, 256) for name in level_names):
        raise ValueError("unexpected folded feature-level embeddings")
    yield "transformer.level_embed", np.concatenate(
        [initializers[name].reshape(1, 256) for name in level_names], axis=0)
    targets = [
        value for value in initializers.values() if value.shape == (900, 1, 256)
    ]
    if len(targets) != 1:
        raise ValueError("unexpected decoder query embedding inventory")
    target = targets[0]
    if target.shape != (900, 1, 256):
        raise ValueError("unexpected folded decoder query embeddings")
    yield "transformer.tgt_embed.weight", target.reshape(900, 256)
    # GroupNorm affine tensors were folded into broadcast-shaped constants.
    for level in range(4):
        pending = [(f"input_proj.{level}.0.bias", 0)]
        visited = set()
        affine = {}
        while pending:
            current, depth = pending.pop()
            if current in visited or depth > 8:
                continue
            visited.add(current)
            for consumer in consumers[current]:
                for value in consumer.input:
                    if value in initializers and initializers[value].shape == (
                            256, 1, 1):
                        role = {
                            "Mul": "weight",
                            "Add": "bias"
                        }.get(consumer.op_type)
                        if role:
                            affine[role] = value
                pending.extend((value, depth + 1) for value in consumer.output)
        if set(affine) != {"weight", "bias"}:
            raise ValueError("unexpected input projection GroupNorm topology")
        for role, value in affine.items():
            aliases[f"input_proj.{level}.1.{role}"] = value
    for name, value in initializers.items():
        if name in kernels or name.endswith(("_scale", "_zero_point")):
            continue
        # Exporter shape/broadcast scaffolding is not a learned runtime
        # parameter. ggml tensors have at most four axes.
        if fused and value.ndim > 4:
            if name.endswith((".weight", ".bias")):
                raise ValueError("unsupported floating parameter rank: " + name)
            continue
        if name.endswith("_quantized"):
            # Embedding lookup is followed by DequantizeLinear in the source.
            base = name.removesuffix("_quantized")
            scale, zero = initializers[base +
                                       "_scale"], initializers[base +
                                                               "_zero_point"]
            value = ((value.astype(np.int32) - zero.astype(np.int32)).astype(
                np.float32) * scale.astype(np.float32))
            name = base
        yield name, value
    relative_bias = [
        name for name, value in initializers.items()
        if value.ndim == 4 and value.shape[0] == 1 and value.shape[-2:] == (
            (144, 144) if swinb else (49, 49))
    ]
    if len(relative_bias) != (24 if swinb else 12):
        raise ValueError("unexpected pinned Swin relative-position inventory")
    yield None, {
        "aliases": aliases,
        "quantized_linear": linear,
        "floating_decoder_projections": sorted(floating),
        "swin_relative_bias": relative_bias
    }


def countgd_weights(path, upn=False):
    import torch

    # The only non-tensor checkpoint object is the standard argparse namespace.
    # Never retry with weights_only=False or load custom checkpoint classes.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    if len(state) != (701 if upn else 1146):
        raise ValueError("unexpected pinned checkpoint tensor inventory")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError("non-tensor CountGD model state: " + name)
        name = name.removeprefix("module.")
        if upn:
            name = name.replace("backbone.model.backbone.", "backbone.0.")
        value = value.detach().cpu().numpy()
        if name.endswith((".in_proj_weight", ".in_proj_bias")):
            base, role = name.rsplit(".in_proj_", 1)
            for projection, part in zip(("q_proj", "k_proj", "v_proj"),
                                        np.split(value, 3, axis=0)):
                yield base + "." + projection + "." + role, part
        else:
            yield name, value
    yield None, {"aliases": {}, "quantized_linear": []}


def convert(args):
    if sha256(args.model) != MODEL_DIGESTS[args.family]:
        raise ValueError("source model SHA-256 mismatch")
    upn = args.family == "upn-large"
    tokenizer = {}
    if not upn:
        tokenizer_path = args.source / TOKENIZER
        if sha256(tokenizer_path) != TOKENIZER_DIGEST:
            raise ValueError("source tokenizer SHA-256 mismatch")
        tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    config = {}
    if args.family == "openvision" or upn:
        path = args.source / (UPN_CONFIG if upn else COUNTGD_CONFIG)
        if sha256(path) != (UPN_CONFIG_DIGEST if upn else COUNTGD_CONFIG_DIGEST):
            raise ValueError("source configuration SHA-256 mismatch")
        if upn:
            config["source"] = path.read_text(encoding="utf-8")
        else:
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    config[node.targets[0].id] = ast.literal_eval(node.value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output),
                             "grounded_detection",
                             use_temp_file=True)
    writer.add_name(args.family)
    writer.add_string("grounding.family", args.family)
    writer.add_string("grounding.source.revision", UPSTREAM_REVISION)
    writer.add_string("grounding.source.sha256", MODEL_DIGESTS[args.family])
    writer.add_string("grounding.config", json.dumps(config, sort_keys=True))
    writer.add_string("grounding.tokenizer",
                      json.dumps(tokenizer, ensure_ascii=False))
    writer.add_string("grounding.quantization", args.quantization)
    # Reuse llama's Unicode-aware WordPiece implementation with the original
    # BERT vocabulary. Runtime input/mask/position rules belong to this task.
    vocabulary = tokenizer.get("model", {}).get("vocab", {})
    tokens = [None] * len(vocabulary)
    types = [int(gguf.TokenType.NORMAL)] * len(vocabulary)
    for token, index in vocabulary.items():
        tokens[index] = token
    for entry in tokenizer.get("added_tokens", []):
        if entry["special"]:
            types[entry["id"]] = int(gguf.TokenType.CONTROL)
    # llama WordPiece represents initial pieces with a phantom space and
    # continuation pieces without the Hugging Face ## prefix; ids stay fixed.
    tokens = [
        token if types[index] == int(gguf.TokenType.CONTROL) else
        token[2:] if token.startswith("##") else "\u2581" + token
        for index, token in enumerate(tokens)
    ]
    if not upn:
        writer.add_tokenizer_model("bert")
        writer.add_bool("tokenizer.ggml.normalizer.lowercase", True)
        writer.add_token_list(tokens)
        writer.add_token_types(types)
        writer.add_bos_token_id(vocabulary["[CLS]"])
        writer.add_eos_token_id(vocabulary["[SEP]"])
        writer.add_unk_token_id(vocabulary["[UNK]"])
        writer.add_pad_token_id(vocabulary["[PAD]"])
    weights = (grounding_weights(args.model, args.family)
               if args.family.startswith("groundingdino-") else countgd_weights(
                   args.model, upn))
    seen = set()
    for name, value in weights:
        if name is None:
            writer.add_string("grounding.parameters",
                              json.dumps(value, sort_keys=True))
            continue
        if name in seen:
            raise ValueError("duplicate converted tensor: " + name)
        seen.add(name)
        if np.issubdtype(value.dtype, np.floating):
            # Centered integer kernels are exactly representable in F16.
            dtype = np.float16 if args.quantization == "f16" and value.ndim >= 2 else np.float32
        elif value.dtype == np.int64:
            dtype = np.int64
        else:
            dtype = np.int32
        writer.add_tensor(name, np.ascontiguousarray(value, dtype=dtype))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    receipt = {
        "family": args.family,
        "quantization": args.quantization,
        "source_sha256": MODEL_DIGESTS[args.family],
        "upstream_revision": UPSTREAM_REVISION,
        "tensor_count": len(seen),
        "gguf_size_bytes": args.output.stat().st_size,
        "gguf_sha256": sha256(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".source.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=MODEL_DIGESTS)
    parser.add_argument("--quantization", choices=("f32", "f16"), default="f32")
    convert(parser.parse_args())
