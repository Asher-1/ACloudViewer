#!/usr/bin/env python3
"""Convert a pinned X-AnyLabeling D-FINE ONNX model into an AICore GGUF container.

Like the LoMa converter, this program runs only on the controlled conversion
host (it needs ``onnx``, ``numpy``, ``PyYAML`` and ``gguf``); ACloudViewer
loads the resulting GGUF through ggml and never links ONNX Runtime. Tensor
names are retained verbatim so the ggml D-FINE graph can be checked against
the audited source graph, and the ONNX topology is stored beside the weights
so the runtime lowers a checked representation instead of parsing ONNX.

The lowering contract (class count, ``reg_max``, decoder geometry, the
preprocess of the upstream ``dfine.py`` service) is derived from the graph
and the upstream config, never typed in by hand per model.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


SOURCES_PATH = Path(__file__).with_name("dfine_sources.json")


def load_sources():
    with SOURCES_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shape(value_info):
    return [dim.dim_value or dim.dim_param
            for dim in value_info.type.tensor_type.shape.dim]


def gguf_tensor_name(name: str) -> str:
    return "dfine." + re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def attribute_value(attribute):
    from onnx import AttributeProto

    if attribute.type == AttributeProto.INT:
        return attribute.i
    if attribute.type == AttributeProto.FLOAT:
        return attribute.f
    if attribute.type == AttributeProto.STRING:
        return attribute.s.decode("utf-8")
    if attribute.type == AttributeProto.INTS:
        return list(attribute.ints)
    if attribute.type == AttributeProto.FLOATS:
        return list(attribute.floats)
    if attribute.type == AttributeProto.STRINGS:
        return [value.decode("utf-8") for value in attribute.strings]
    raise SystemExit(
        f"unsupported ONNX attribute type {attribute.type} for {attribute.name}")


def graph_node(node):
    return json.dumps(
        {
            "op": node.op_type,
            "name": node.name,
            "inputs": list(node.input),
            "outputs": list(node.output),
            "attributes": {
                attribute.name: attribute_value(attribute)
                for attribute in node.attribute
            },
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def fail(message):
    raise SystemExit(f"D-FINE source graph is not the audited export: {message}")


def graph_hparams(model):
    """Return the explicit D-FINE lowering contract derived from the graph."""
    from onnx import numpy_helper

    initializers = {item.name: item for item in model.graph.initializer}
    nodes = list(model.graph.node)
    shapes = {value.name: shape(value)
              for value in list(model.graph.value_info)
              + list(model.graph.input) + list(model.graph.output)}

    images = next(value for value in model.graph.input if value.name == "images")
    canvas = shape(images)
    if canvas[2:] != [640, 640]:
        fail(f"eval spatial size {canvas}")
    score_bias = initializers.get("model.decoder.enc_score_head.bias")
    if score_bias is None:
        fail("missing model.decoder.enc_score_head.bias")
    num_classes = score_bias.dims[0]

    integral = [node for node in nodes
                if node.name == "/model/decoder/decoder/integral/MatMul"]
    if len(integral) != 1 or len(integral[0].input) != 2:
        fail("integral projection is not a single MatMul")
    project = initializers[integral[0].input[1]]
    reg_max = project.dims[0]
    values = numpy_helper.to_array(project)
    # D-FINE's integral weighting is not 0..reg_max-1: it is a symmetric,
    # strictly increasing vector with a zero centre and coarse outer bins
    # (-4, -2, ..., 2, 4). The graph uses it verbatim, so only the structure is
    # checked and the tensor is stored as exported.
    if values.shape != (reg_max,) or reg_max % 2 != 1 or \
            values[reg_max // 2] != 0.0 or \
            any(b <= a for a, b in zip(values, values[1:])) or \
            any(a != -b for a, b in zip(values, values[::-1])):
        fail(f"integral weighting is not a symmetric increasing vector: {values}")

    decoder_layers = sorted({
        int(match.group(1)) for node in nodes
        for match in [re.match(r"/model/decoder/decoder/layers\.(\d+)/", node.name)]
        if match})
    if not decoder_layers or decoder_layers != list(range(len(decoder_layers))):
        fail(f"decoder layers {decoder_layers}")
    encoder_layers = sorted({
        int(match.group(1)) for node in nodes
        for match in [re.match(r"/model/encoder/encoder\.(\d+)/", node.name)]
        if match})
    if not encoder_layers or encoder_layers != list(range(len(encoder_layers))):
        fail(f"encoder layers {encoder_layers}")

    # Deformable cross-attention geometry: the per-layer sampling offsets
    # are reshaped to (N, Q, heads, levels * points, 2); the number of
    # feature levels is the number of GridSample nodes of one layer.
    offsets = shapes.get("/model/decoder/decoder/layers.0/cross_attn/Add_output_0")
    if offsets is None or len(offsets) != 5 or offsets[4] != 2:
        fail(f"cross-attention offset shape {offsets}")
    heads, total_points = offsets[2], offsets[3]
    levels = sum(1 for node in nodes if node.op_type == "GridSample" and
                 node.name.startswith("/model/decoder/decoder/layers.0/"))
    if levels == 0 or total_points % levels != 0:
        fail(f"{levels} GridSample levels for {total_points} points")
    # Self-attention head count: the exporter computes the split at runtime
    # from Shape ops, so no value_info carries it. head_dim is the last entry
    # of the layer-0 query reshape target and heads = model_dim / head_dim.
    model_dim = initializers["model.decoder.enc_output.norm.weight"].dims[0]
    query_reshape = [node for node in nodes
                     if node.name == "/model/decoder/decoder/layers.0/self_attn/Reshape"]
    if len(query_reshape) != 1 or len(query_reshape[0].input) != 2 or \
            query_reshape[0].input[1] not in initializers:
        fail("layer-0 self-attention query reshape is missing")
    target = numpy_helper.to_array(initializers[query_reshape[0].input[1]])
    if target.shape != (3,) or int(target[2]) <= 0 or \
            model_dim % int(target[2]) != 0:
        fail(f"self-attention reshape target {target}")
    self_heads = model_dim // int(target[2])

    top_k = [node for node in nodes if node.name == "/model/decoder/TopK"]
    if len(top_k) != 1 or len(top_k[0].input) != 2:
        fail("decoder query selection TopK is missing")
    # TopK-11 (opset >= 10) takes k as its second input, not an attribute.
    if top_k[0].input[1] not in initializers:
        fail("decoder query selection TopK k is not a constant")
    k_value = numpy_helper.to_array(initializers[top_k[0].input[1]])
    if k_value.size != 1:
        fail(f"decoder query selection TopK k {k_value}")
    query_count = int(k_value.reshape(-1)[0])

    for required in ("model.decoder.reg_scale", "model.decoder.anchors"):
        if required not in initializers:
            fail(f"missing {required}")
    anchors = initializers["model.decoder.anchors"]
    if len(anchors.dims) != 3 or anchors.dims[2] != 4:
        fail(f"anchor shape {list(anchors.dims)}")

    return {
        "dfine.eval_spatial_size": 640,
        "dfine.num_classes": num_classes,
        "dfine.num_queries": query_count,
        "dfine.reg_max": reg_max,
        "dfine.encoder.layer_count": len(encoder_layers),
        "dfine.decoder.layer_count": len(decoder_layers),
        "dfine.decoder.self_attention.head_count": int(self_heads),
        "dfine.decoder.cross_attention.head_count": int(heads),
        "dfine.decoder.cross_attention.level_count": levels,
        "dfine.decoder.cross_attention.point_count": total_points // levels,
        "dfine.decoder.reg_scale_tensor": gguf_tensor_name("model.decoder.reg_scale"),
        "dfine.decoder.anchor_tensor": gguf_tensor_name("model.decoder.anchors"),
        "dfine.decoder.anchor_count": int(anchors.dims[1]),
        # Upstream dfine.py: aspect-preserving bilinear resize, centred
        # paste on a black 640x640 canvas, pixels / 255, no mean/std, and
        # orig_target_sizes is the padded canvas size, not the image size.
        "dfine.preprocess.pixel_scale": 1.0 / 255.0,
        "dfine.preprocess.mean.r": 0.0,
        "dfine.preprocess.mean.g": 0.0,
        "dfine.preprocess.mean.b": 0.0,
        "dfine.preprocess.std.r": 1.0,
        "dfine.preprocess.std.g": 1.0,
        "dfine.preprocess.std.b": 1.0,
        "dfine.preprocess.resize": "bilinear_aspect_preserving_centred_pad",
        "dfine.preprocess.orig_target_sizes": "padded_canvas_size",
        # Upstream postprocess: threshold only (D-FINE is NMS-free), boxes
        # are xyxy in the canvas frame and are mapped back with pad / ratio.
        "dfine.postprocess.nms": "none",
        "dfine.postprocess.box_format": "xyxy",
        "dfine.postprocess.score_order": "descending",
    }


def segmentation_hparams(model, config):
    """Audit the segmentation export independently of detection node names."""
    from onnx import numpy_helper

    inputs = {value.name: shape(value) for value in model.graph.input}
    outputs = {value.name: shape(value) for value in model.graph.output}
    if inputs != {"input": [1, 3, 640, 640]} or outputs != {
            "labels": [1, 300], "boxes": [1, 300, 4],
            "scores": [1, 300], "masks": [1, 300, 160, 160]}:
        fail(f"segmentation input/output contract: {inputs}, {outputs}")
    initializers = {item.name: numpy_helper.to_array(item)
                    for item in model.graph.initializer}
    bias = initializers.get("model.decoder.enc_score_head.bias")
    if bias is None or bias.ndim != 1:
        fail("segmentation score head bias is missing")
    equations = [attribute_value(attr) for node in model.graph.node
                 if node.op_type == "Einsum" for attr in node.attribute
                 if attr.name == "equation"]
    if equations != ["bqc,bchw->bqhw"]:
        fail(f"segmentation mask contraction: {equations}")
    return {
        "dfine.task": "segment",
        "dfine.eval_spatial_size": 640,
        "dfine.num_classes": int(bias.size),
        "dfine.preprocess.resize": "bilinear_stretch",
        "dfine.postprocess.nms": "class_aware",
        "dfine.postprocess.iou_threshold": float(config["iou_threshold"]),
        "dfine.postprocess.mask_threshold": float(config["mask_threshold"]),
    }


def load_classes(path: Path):
    import yaml

    with path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    classes = config.get("classes")
    if not isinstance(classes, list) or not classes or \
            not all(isinstance(name, str) for name in classes):
        raise SystemExit(f"{path}: 'classes' must be a non-empty list of names")
    threshold = config.get("conf_threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        raise SystemExit(f"{path}: 'conf_threshold' must be in [0, 1]")
    return classes, float(threshold)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", default="dfine_s_obj2coco",
                        help="key of dfine_sources.json")
    parser.add_argument("--upstream", type=Path, required=True,
                        help="X-AnyLabeling-GGML checkout holding the class "
                             "config named in dfine_sources.json")
    parser.add_argument("--sha256",
                        help="Override only for a newly audited upstream asset")
    args = parser.parse_args()

    sources = load_sources()
    source = sources["models"].get(args.variant)
    if source is None and args.sha256 is None:
        raise SystemExit(
            f"unknown D-FINE variant {args.variant!r}; add its pinned source "
            "to dfine_sources.json")
    expected_digest = args.sha256 or source["sha256"]
    if source is not None and args.sha256 is not None and \
            args.sha256.lower() != source["sha256"].lower():
        raise SystemExit(
            f"{args.variant} SHA-256 conflicts with the pinned source")
    actual_digest = sha256(args.model)
    if actual_digest.lower() != expected_digest.lower():
        raise SystemExit(
            f"digest mismatch: expected {expected_digest}, got {actual_digest}")

    try:
        import numpy as np
        import onnx
        import gguf
    except ImportError as exc:
        raise SystemExit(
            "conversion needs development-only packages onnx, numpy, PyYAML "
            f"and gguf: {exc}") from exc

    model = onnx.load(str(args.model), load_external_data=False)
    config = args.upstream / (source.get("config_file", sources["classes_yaml"])
                             if source else sources["classes_yaml"])
    if (source and source.get("config_sha256") and
            sha256(config) != source["config_sha256"]):
        raise SystemExit("upstream config SHA-256 mismatch")
    classes, threshold = load_classes(config)
    if source and source.get("task") == "segment":
        import yaml
        hparams = segmentation_hparams(model, yaml.safe_load(config.read_text()))
    else:
        hparams = graph_hparams(model)
    if hparams["dfine.num_classes"] != len(classes):
        fail(f"{hparams['dfine.num_classes']} score classes but "
             f"{len(classes)} configured class names")
    hparams["dfine.postprocess.conf_threshold"] = threshold

    initializer_names = {item.name for item in model.graph.initializer}
    # Sanitising the ONNX names can merge two distinct tensors; refuse rather
    # than store a graph whose weights cannot be addressed unambiguously.
    gguf_names = [gguf_tensor_name(item.name) for item in model.graph.initializer]
    duplicates = sorted(name for name, count in Counter(gguf_names).items()
                        if count > 1)
    if duplicates:
        fail(f"tensor names collide after sanitising: {duplicates}")

    graph_inputs = [value for value in model.graph.input
                    if value.name not in initializer_names]
    operators = Counter(node.op_type for node in model.graph.node)

    writer = gguf.GGUFWriter(str(args.output), "dfine")
    writer.add_string("general.name", f"xanylabeling-{args.variant}")
    writer.add_string("dfine.source.format", "onnx")
    writer.add_string("dfine.source.sha256", actual_digest)
    writer.add_string("dfine.source.upstream", sources["upstream"])
    if source is not None:
        writer.add_string("dfine.source.filename", source["file"])
        if source.get("config_sha256"):
            writer.add_string("dfine.source.config_sha256",
                              source["config_sha256"])
    writer.add_string("dfine.variant", args.variant)
    writer.add_uint32("dfine.onnx.ir_version", model.ir_version)
    writer.add_array("dfine.onnx.opsets", [
        f"{item.domain or 'ai.onnx'}:{item.version}"
        for item in model.opset_import
    ])
    writer.add_array("dfine.graph.inputs", [
        json.dumps({"name": value.name, "shape": shape(value)},
                   separators=(",", ":")) for value in graph_inputs
    ])
    writer.add_array("dfine.graph.outputs", [
        json.dumps({"name": value.name, "shape": shape(value)},
                   separators=(",", ":")) for value in model.graph.output
    ])
    writer.add_array("dfine.graph.operators", [
        f"{name}:{count}" for name, count in sorted(operators.items())
    ])
    # The checked topology beside the weights: the runtime lowers this
    # representation to ggml and never opens ONNX.
    writer.add_array("dfine.graph.nodes", [graph_node(node)
                                           for node in model.graph.node])
    # ggml drops the original tensor rank (scalars and leading 1-dims are
    # indistinguishable from ne alone), so pin every initializer's ONNX shape
    # beside the weights; the loader seeds static shapes from this array.
    writer.add_array("dfine.graph.initializer_shapes", [
        json.dumps({"name": gguf_tensor_name(item.name),
                    "shape": list(item.dims)},
                   separators=(",", ":"), sort_keys=True)
        for item in model.graph.initializer
    ])
    writer.add_array("dfine.class_names", classes)
    for key, value in hparams.items():
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        else:
            raise SystemExit(f"unsupported hyperparameter {key}={value!r}")

    # ggml reverses the serialized dimensions: an ONNX conv weight
    # [Cout, Cin, kh, kw] becomes ne [kw, kh, Cin, Cout] (the ggml im2col
    # layout) and a MatMul weight [in, out] becomes ne [out, in] (mul_mat).
    # The arrays are therefore written exactly as exported.
    for item in model.graph.initializer:
        array = numpy_helper_to_array(item)
        if array.dtype == np.float64:
            array = array.astype(np.float32)
        elif array.dtype not in (np.float32, np.int64, np.int32):
            array = array.astype(np.float32)
        writer.add_tensor(gguf_tensor_name(item.name), array)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{args.output}: {len(model.graph.node)} nodes, "
          f"{len(model.graph.initializer)} tensors, "
          f"{hparams['dfine.num_classes']} classes, "
          f"task {hparams.get('dfine.task', 'detect')}")
    return 0


def numpy_helper_to_array(item):
    from onnx import numpy_helper

    return numpy_helper.to_array(item)


if __name__ == "__main__":
    sys.exit(main())
