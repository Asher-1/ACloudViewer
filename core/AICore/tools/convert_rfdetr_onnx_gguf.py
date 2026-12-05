#!/usr/bin/env python3
"""Recover the pinned X-AnyLabeling RF-DETR exports for existing ggml.

The published F32 GGUF supplies a pinned topology template. Every inference
weight or folded inference constant comes from the official ONNX export.
Matching checkpoint weights are checked bit for bit against the template.
Large and Seg-Preview use semantic source paths and reassembled QKV tensors.
The Base export supplies its fixed position grid and prunes unused block 11.
Training-only groups are omitted. ONNX is used only by this offline converter;
the application continues to run the existing native RF-DETR ggml graph.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

SOURCES = {
    "seg-preview": {
        "sha256":
            "1da45bfa7a0e12cab1f1c68badbc0e30fb9b40175547b3b0216f15a4f2851aa8",
        "template_sha256":
            "505787291cd341a0670a65cf4929d91d5126a451111865af46e1d0d6c03e40d6",
        "config_sha256":
            "7ac3c4d9dd59f3dbc63af25f6376864072a88296b497e8211b3dd17881241752",
        "tensors":
            400,
        "metadata": {
            "rfdetr.variant": "seg-preview",
            "rfdetr.image_size": 432,
            "rfdetr.num_queries": 200,
            "rfdetr.backbone.num_windows": 2,
            "rfdetr.backbone.pos_embed_train_size": 36
        }
    },
    "nano": {
        "sha256":
            "53935f3f3373a3c55aac7d6cb43de4c158453300faa4c780519dbdec5167a5a5",
        "template_sha256":
            "c4c76baee9f16659994f371ca382776cc1e591eab4470e5da8a894c2261c47c4",
        "config_sha256":
            "81f9e5b6957e5df6884d01dbdec53aaa29abfe2e3b683965b24c121f1e5f9ad8",
        "tensors":
            320
    },
    "small": {
        "sha256":
            "beb25bc9fe12ee1c232eef9be67be2afa4cfca41244de69f7c3ecfd6ef27e9ee",
        "template_sha256":
            "ff1c893570b2ba3c44d21fb5eb70153d8ba68069e860732b9bb83aa6f907286c",
        "config_sha256":
            "2d4d1b9298116759b530532810b2f22d747b487d98847a0209667ba796bbbaab",
        "tensors":
            342
    },
    "base": {
        "sha256":
            "8d70c50d309c8c2533c0c80a47016cd6401ead00b5ae81baf8e722c993fd558c",
        "template_sha256":
            "de752a040c776811c3dadbe1c16a5607211c3922957b39d3584fee562df6fa2e",
        "config_sha256":
            "3263035c99654de8251ad93070a253cc2f50c7e2ec549e719b2a7f49d56274e2",
        "tensors":
            324,
        "metadata": {
            "rfdetr.backbone.depth": 11,
            "rfdetr.backbone.global_attn_indices": [2, 5, 8],
            "rfdetr.backbone.pos_embed_train_size": 40
        }
    },
    "base-coco": {
        "sha256":
            "8d70c50d309c8c2533c0c80a47016cd6401ead00b5ae81baf8e722c993fd558c",
        "template_sha256":
            "de752a040c776811c3dadbe1c16a5607211c3922957b39d3584fee562df6fa2e",
        "config_sha256":
            "e44f22d505ef6de26d5b4923c73258f5f10d1e8c2597cc53df71981b81487412",
        "tensors":
            324,
        "metadata": {
            "rfdetr.backbone.depth": 11,
            "rfdetr.backbone.global_attn_indices": [2, 5, 8],
            "rfdetr.backbone.pos_embed_train_size": 40
        }
    },
    "large": {
        "sha256":
            "a07846c8eb65c4d71da50e302594cb0117a0542759cc3c416ce4f5fefa6367fd",
        "template_sha256":
            "de752a040c776811c3dadbe1c16a5607211c3922957b39d3584fee562df6fa2e",
        "config_sha256":
            "3aa2e4a38082401bbd65ac17a81cf5246e2b04896bb5205bdbe4f469fe350b6d",
        "tensors":
            370,
        "metadata": {
            "rfdetr.variant": "large",
            "rfdetr.backbone.depth": 11,
            "rfdetr.backbone.dim": 768,
            "rfdetr.backbone.heads": 12,
            "rfdetr.backbone.ffn_dim": 3072,
            "rfdetr.projector.out_dim": 384,
            "rfdetr.projector.bottleneck_dim": 192,
            "rfdetr.projector.scales": [3, 5],
            "rfdetr.decoder.model_dim": 384,
            "rfdetr.decoder.self_attn_heads": 12,
            "rfdetr.decoder.cross_attn_heads": 24,
            "rfdetr.decoder.cross_attn_n_levels": 2,
            "rfdetr.decoder.cross_attn_n_points": 4,
            "rfdetr.backbone.global_attn_indices": [2, 5, 8],
            "rfdetr.backbone.pos_embed_train_size": 40
        }
    },
    "medium": {
        "sha256":
            "141e2c5fb51a6b625b34733d216fb36fa76a6e83fe2d08918a07ff7bb143cf0a",
        "template_sha256":
            "a5582de93966fe3890777a502e988305997163c7051250af0793e44fc0459142",
        "config_sha256":
            "3176f24f672306ba155b86beb4444bd1e0902b94d6c08e25e42f761407cd538d",
        "tensors":
            364
    }
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--variant", choices=SOURCES, default="nano")
    args = parser.parse_args()
    source = SOURCES[args.variant]
    source_url = ("https://github.com/CVHub520/X-AnyLabeling/releases/download/"
                  f"v3.0.0/rf-detr-{args.variant}.onnx")
    config_file = "anylabeling/configs/auto_labeling/rfdetr_" + args.variant.replace(
        "-", "_") + ".yaml"
    for path, expected in [(args.source, source["sha256"]),
                           (args.template, source["template_sha256"]),
                           (args.upstream / config_file,
                            source["config_sha256"])]:
        if sha256(path) != expected:
            parser.error(f"source identity mismatch: {path}")
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType

    graph = onnx.load(args.source).graph
    values = {
        value.name: numpy_helper.to_array(value) for value in graph.initializer
    }
    nodes = {node.name: node for node in graph.node}
    producers = {value: node for node in graph.node for value in node.output}
    for node in graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    values[node.output[0]] = numpy_helper.to_array(attribute.t)

    def key(value):
        return value.size, hashlib.sha256(
            np.ascontiguousarray(value).tobytes()).hexdigest()

    by_content = {}
    for name, value in values.items():
        if value.dtype != np.float32:
            continue
        by_content[key(value)] = (name, "identity", value)
        if value.ndim == 2:
            by_content[key(value.T)] = (name, "transpose", value.T)
    template = GGUFReader(args.template)
    overrides = source.get("metadata", {})
    if args.variant in ("base", "base-coco", "large"):
        # The official fixed-shape export prunes unused block 11 and stores
        # the already resized 40x40 position grid. Verify the four stage taps.
        prefix = "/backbone/backbone.0/encoder/encoder/"
        for index, block in enumerate((1, 4, 7, 10)):
            suffix = "" if index == 0 else f"_{index}"
            node = nodes[prefix + f"layernorm{suffix}/LayerNormalization"]
            expected_input = prefix + f"encoder/layer.{block}/Add_1_output_0"
            if node.input[0] != expected_input:
                parser.error("official source stage topology differs")
        if any("/encoder/layer.11/" in name for name in nodes):
            parser.error("official source unexpectedly contains block 11")

    def node_input(name, op, index=1):
        node = nodes[name]
        if node.op_type != op:
            parser.error(f"official source operator differs: {name}")
        initializer = node.input[index]
        return initializer, values[initializer]

    if args.variant == "large":
        # The offset weight size alone cannot distinguish heads from points.
        # Read the export's reshape constants: [B, Q, heads, levels, points, xy].
        root = "/transformer/decoder/layers.0/cross_attn/"
        shape = [
            int(values[nodes[root + f"Constant_{i}"].output[0]].item())
            for i in (2, 3, 4, 5)
        ]
        if shape != [24, 2, 4, 2]:
            parser.error("official Large cross-attention topology differs")
        divisor = float(values[nodes[root + "Constant_15"].output[0]])
        if divisor != overrides["rfdetr.decoder.cross_attn_n_points"]:
            parser.error("official Large sampling normalization differs")

    def source_tensor(name):
        # Semantic graph paths, independent of ONNX's generated initializer ids.
        bb = "backbone.0.encoder.encoder."
        root = "/backbone/backbone.0/encoder/encoder/"
        if name.startswith("backbone.blocks."):
            layer, attr = name[len("backbone.blocks."):].split(".", 1)
            prefix = bb + f"encoder.layer.{layer}."
            node_root = root + f"encoder/layer.{layer}/"
            attrs = {
                "attn.q": "attention.attention.query",
                "attn.k": "attention.attention.key",
                "attn.v": "attention.attention.value",
                "attn.proj": "attention.output.dense"
            }
            if attr.startswith("layer_scale"):
                n = "1" if attr == "layer_scale1" else "2"
                key = prefix + f"layer_scale{n}.lambda1"
            else:
                part, kind = attr.rsplit(".", 1)
                part = attrs.get(part, part)
                if kind == "weight" and (part.startswith("attention") or
                                         part.startswith("mlp")):
                    path = node_root + part.replace(".", "/")
                    if path + "/MatMul" not in nodes:
                        # The preview export fuses Q/K/V MatMul, then splits
                        # its output in query/key/value order before biases.
                        addition = nodes[path + "/Add"]
                        bias = prefix + part + ".bias"
                        split = producers[next(
                            v for v in addition.input if v != bias)]
                        if split.op_type != "Split":
                            parser.error("official QKV projection differs")
                        product = producers[split.input[0]]
                        if product.op_type != "MatMul":
                            parser.error("official fused QKV operator differs")
                        key = product.input[1]
                        index = list(split.output).index(
                            next(v for v in addition.input if v != bias))
                        value = np.split(values[key], 3, axis=-1)[index].T
                        return value, {
                            "initializer": key,
                            "transform": f"split_qkv_{index}_transpose"
                        }
                    key, value = node_input(path + "/MatMul", "MatMul")
                    return value.T, {
                        "initializer": key,
                        "transform": "transpose"
                    }
                key = prefix + part + "." + kind
        elif name.startswith("backbone."):
            tail = name[len("backbone."):]
            key = bb + {
                "patch_embed.weight":
                    "embeddings.patch_embeddings.projection.weight",
                "patch_embed.bias":
                    "embeddings.patch_embeddings.projection.bias",
                "cls_token":
                    "embeddings.cls_token",
                "pos_embed":
                    "embeddings.position_embeddings",
                "norm.weight":
                    "layernorm.weight",
                "norm.bias":
                    "layernorm.bias"
            }[tail]
            if args.variant == "seg-preview" and tail == "cls_token":
                key = root + "embeddings/Expand_output_0"
        elif name.startswith("decoder.queries."):
            if args.variant == "seg-preview" and name.endswith("refpoints"):
                xy = nodes["/transformer/Mul_7"].input[0]
                scale = nodes["/transformer/Mul_8"].input[0]
                return np.concatenate([values[xy], values[scale]],
                                      axis=-1).squeeze(0), {
                                          "initializers": [xy, scale],
                                          "transform": "concatenate_xy_scale"
                                      }
            shape = ((1, 200, 256) if args.variant == "seg-preview" else
                     (1, 300, 384 if name.endswith("feat") else 4))
            matches = [(k, v) for k, v in values.items() if v.shape == shape]
            if len(matches) != 1:
                parser.error("official query initializer identity is ambiguous")
            key, value = matches[0]
            return value.squeeze(0), {
                "initializer": key,
                "transform": "squeeze_batch"
            }
        else:
            key = (name if name.startswith("segmentation_head.") else
                   "transformer." + name[len("two_stage."):]
                   if name.startswith("two_stage.") else name[len("heads."):]
                   if name.startswith("heads.") else "transformer." + name)
            if key not in values and name.endswith(".weight"):
                node_name = "/" + key[:-len(".weight")].replace(".",
                                                                "/") + "/MatMul"
                # Exported ModuleList indices stay attached to their module.
                node_name = re.sub(
                    r"/(layers|enc_output|enc_out_class_embed|enc_out_bbox_embed)/(\d+)",
                    r"/\1.\2", node_name)
                if node_name not in nodes:
                    bias = key[:-len("weight")] + "bias"
                    outputs = {v: n for n in graph.node for v in n.output}
                    additions = [
                        n for n in graph.node
                        if n.op_type == "Add" and bias in n.input
                    ]
                    if len(additions) != 1:
                        parser.error(
                            f"official linear projection is ambiguous: {name}")
                    product = next(v for v in additions[0].input if v != bias)
                    node_name = outputs[product].name
                key, value = node_input(node_name, "MatMul")
                return value.T, {"initializer": key, "transform": "transpose"}
        value = values[key]
        preserve = name.endswith("weight") and value.ndim == 4
        return (value if preserve else value.squeeze()), {
            "initializer": key,
            "transform": "identity" if preserve else "squeeze"
        }

    tensors = {}
    sources = {}
    for tensor in template.tensors:
        if re.match(r"two_stage\.[^.]+\.([1-9][0-9]*)\.", tensor.name):
            continue
        if args.variant in ("base", "base-coco", "large"
                           ) and tensor.name.startswith("backbone.blocks.11."):
            continue
        if args.variant in ("large", "seg-preview"):
            if tensor.name.startswith("projector."):
                continue
            if ".self_attn.in_proj." not in tensor.name:
                value, tensor_source = source_tensor(tensor.name)
                tensors[tensor.name] = np.ascontiguousarray(value)
                sources[tensor.name] = tensor_source
                continue
        expected = np.asarray(tensor.data)
        if args.variant in (
                "base", "base-coco") and tensor.name == "backbone.pos_embed":
            name = "backbone.0.encoder.encoder.embeddings.position_embeddings"
            value = values[name].squeeze(0)
            if value.shape != (1601, 384):
                parser.error("official position grid shape differs")
            tensors[tensor.name] = np.ascontiguousarray(value)
            sources[tensor.name] = {
                "initializer": name,
                "transform": "squeeze_batch"
            }
            continue
        match = re.fullmatch(
            r"decoder.layers.(\d+).self_attn.in_proj.(weight|bias)",
            tensor.name)
        if match:
            layer, kind = match.groups()
            parts, names = [], []
            folded_value = args.variant == "seg-preview" and layer == "0"
            for index in range(2 if folded_value else 3):
                suffix = "" if index == 0 else f"_{index}"
                prefix = f"/transformer/decoder/layers.{layer}/self_attn/"
                node = nodes[prefix +
                             ("MatMul" if kind == "weight" else "Add") + suffix]
                name = node.input[1 if kind == "weight" else 0]
                value = values[name]
                parts.append(value.T if kind == "weight" else value)
                names.append(name)
            value = np.concatenate(parts, axis=0)
            tensor_source = {
                "initializers": names,
                "transform": "concatenate_qkv_" + kind
            }
        else:
            found = by_content.get(key(expected))
            if found is None:
                parser.error(f"official source does not contain {tensor.name}")
            name, transform, value = found
            value = value.reshape(expected.shape)
            tensor_source = {"initializer": name, "transform": transform}
        if args.variant not in ("large", "seg-preview") and (
                value.shape != expected.shape or
                not np.array_equal(value, expected)):
            parser.error(f"source tensor differs: {tensor.name}")
        tensors[tensor.name] = np.ascontiguousarray(value)
        sources[tensor.name] = tensor_source
    if args.variant == "seg-preview":
        # First-layer V depends only on the learned query, so the export has
        # folded it. Preserve the exported constant rather than invent weights.
        key = "/transformer/decoder/layers.0/self_attn/Reshape_5_output_0"
        name = "decoder.layers.0.self_attn.value"
        tensors[name] = np.ascontiguousarray(values[key].transpose(
            0, 2, 1, 3).reshape(200, 256))
        sources[name] = {
            "initializer": key,
            "transform": "transpose_heads_flatten"
        }
    if args.variant in ("large", "seg-preview"):
        for level in range(2 if args.variant == "large" else 1):
            for tap in range(4 if args.variant == "large" else 0):
                p = f"projector.sampling.{level}.{tap}."
                base = f"backbone.0.projector.stages_sampling.{level}.{tap}.0"
                root = f"/backbone/backbone.0/projector/stages_sampling.{level}.{tap}/stages_sampling.{level}.{tap}.0"
                names = {
                    "weight":
                        (base + (".weight" if level == 0 else ".conv.weight"),
                         "squeeze")
                }
                if level == 0:
                    names["bias"] = (base + ".bias", "squeeze")
                else:
                    names["norm.weight"] = (nodes[root + "/bn/Mul"].input[0],
                                            "squeeze")
                    names["bias"] = (nodes[root + "/bn/Add_1"].input[1],
                                     "squeeze")
                for suffix, (key, transform) in names.items():
                    tensors[p + suffix] = np.ascontiguousarray(
                        values[key].squeeze())
                    sources[p + suffix] = {
                        "initializer": key,
                        "transform": transform
                    }
            for tensor in template.tensors:
                if not tensor.name.startswith("projector."):
                    continue
                suffix = tensor.name[len("projector."):]
                attr = re.sub(r"bottleneck.(\d+)", r"m.\1",
                              suffix).replace("norm.", "bn.")
                root = f"/backbone/backbone.0/projector/stages.{level}/stages.{level}."
                if args.variant == "seg-preview":
                    key = ("backbone.0.projector.stages.0.1." +
                           suffix[len("final_norm."):]
                           if suffix.startswith("final_norm.") else
                           "backbone.0.projector.stages.0.0." + attr)
                elif suffix.startswith("final_norm."):
                    root += "1"
                    op = "/Mul" if suffix.endswith("weight") else "/Add_1"
                    index = 0 if suffix.endswith("weight") else 1
                    key = nodes[root + op].input[index]
                elif ".conv.weight" in attr:
                    key = f"backbone.0.projector.stages.{level}.0." + attr
                else:
                    norm = attr.rsplit(".", 1)[0].replace(".", "/")
                    norm = re.sub(r"/m/(\d+)", r"/m.\1", "/" + norm)
                    op = "/Mul" if suffix.endswith("weight") else "/Add_1"
                    index = 0 if suffix.endswith("weight") else 1
                    key = nodes[root + "0" + norm + op].input[index]
                name = (f"projector.stage.{level}."
                        if args.variant == "large" else "projector.") + suffix
                tensors[name] = np.ascontiguousarray(values[key].squeeze(
                ) if ".conv.weight" not in attr else values[key])
                sources[name] = {
                    "initializer":
                        key,
                    "transform":
                        "identity" if ".conv.weight" in attr else "squeeze"
                }
    if len(tensors) != source["tensors"]:
        parser.error(f"unexpected inference tensor count: {len(tensors)}")
    writer = GGUFWriter(args.output, arch="rfdetr")
    for name, field in template.fields.items():
        if name.startswith("GGUF.") or name in {
                "general.architecture", "rfdetr.two_stage.n_groups",
                "rfdetr.preprocess.resize_mode"
        }:
            continue
        writer.add_key_value(name, overrides.get(name, field.contents()),
                             field.types[0],
                             field.types[1] if len(field.types) > 1 else None)
    if "rfdetr.projector.scales" in overrides:
        writer.add_array("rfdetr.projector.scales",
                         overrides["rfdetr.projector.scales"])
    writer.add_uint32("rfdetr.two_stage.n_groups", 1)
    writer.add_string("rfdetr.preprocess.resize_mode", "pil_bilinear")
    writer.add_string("rfdetr.postprocess.mode", "xanylabeling")
    if args.variant == "seg-preview":
        writer.add_string("rfdetr.decoder.refpoints_wh_mode", "scale")
        writer.add_bool("rfdetr.projector.fused_norm", True)
    writer.add_string("rfdetr.source.url", source_url)
    writer.add_string("rfdetr.source.sha256", source["sha256"])
    writer.add_string("rfdetr.source.config_file", config_file)
    writer.add_string("rfdetr.source.config_sha256", source["config_sha256"])
    for name, value in tensors.items():
        writer.add_tensor(name, value, raw_dtype=GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "tensors": len(tensors),
                "source_sha256": source["sha256"],
                "config_sha256": source["config_sha256"],
                "tensor_sources": sources
            },
            indent=2))


if __name__ == "__main__":
    main()
