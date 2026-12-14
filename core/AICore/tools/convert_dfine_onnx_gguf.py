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

Chinese-CLIP additionally requires ``onnxruntime==1.28.0`` and
``onnxsim==0.4.36`` to freeze the reference wrapper's optimizer semantics.
Hardware layout and transpose fusions are disabled; the remaining graph is
expressed as standard operators without executing inference during conversion.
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
    return [
        dim.dim_value or dim.dim_param
        for dim in value_info.type.tensor_type.shape.dim
    ]


def gguf_tensor_name(name: str) -> str:
    return "dfine." + re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def attribute_value(attribute):
    from onnx import AttributeProto

    if attribute.type == AttributeProto.TENSOR:
        from onnx import numpy_helper
        value = numpy_helper.to_array(attribute.t)
        return {"dtype": attribute.t.data_type, "shape": list(value.shape),
                "values": value.reshape(-1).tolist()}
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
        f"unsupported ONNX attribute type {attribute.type} for {attribute.name}"
    )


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
    raise SystemExit(
        f"D-FINE source graph is not the audited export: {message}")


def graph_hparams(model):
    """Return the explicit D-FINE lowering contract derived from the graph."""
    from onnx import numpy_helper

    initializers = {item.name: item for item in model.graph.initializer}
    nodes = list(model.graph.node)
    shapes = {
        value.name: shape(value) for value in list(model.graph.value_info) +
        list(model.graph.input) + list(model.graph.output)
    }

    images = next(
        value for value in model.graph.input if value.name == "images")
    canvas = shape(images)
    if canvas[2:] != [640, 640]:
        fail(f"eval spatial size {canvas}")
    score_bias = initializers.get("model.decoder.enc_score_head.bias")
    if score_bias is None:
        fail("missing model.decoder.enc_score_head.bias")
    num_classes = score_bias.dims[0]

    integral = [
        node for node in nodes
        if node.name == "/model/decoder/decoder/integral/MatMul"
    ]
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
        fail(
            f"integral weighting is not a symmetric increasing vector: {values}"
        )

    decoder_layers = sorted({
        int(match.group(1)) for node in nodes for match in
        [re.match(r"/model/decoder/decoder/layers\.(\d+)/", node.name)] if match
    })
    if not decoder_layers or decoder_layers != list(range(len(decoder_layers))):
        fail(f"decoder layers {decoder_layers}")
    encoder_layers = sorted({
        int(match.group(1))
        for node in nodes
        for match in [re.match(r"/model/encoder/encoder\.(\d+)/", node.name)]
        if match
    })
    if not encoder_layers or encoder_layers != list(range(len(encoder_layers))):
        fail(f"encoder layers {encoder_layers}")

    # Deformable cross-attention geometry: the per-layer sampling offsets
    # are reshaped to (N, Q, heads, levels * points, 2); the number of
    # feature levels is the number of GridSample nodes of one layer.
    offsets = shapes.get(
        "/model/decoder/decoder/layers.0/cross_attn/Add_output_0")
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
    query_reshape = [
        node for node in nodes
        if node.name == "/model/decoder/decoder/layers.0/self_attn/Reshape"
    ]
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
        "dfine.eval_spatial_size":
            640,
        "dfine.num_classes":
            num_classes,
        "dfine.num_queries":
            query_count,
        "dfine.reg_max":
            reg_max,
        "dfine.encoder.layer_count":
            len(encoder_layers),
        "dfine.decoder.layer_count":
            len(decoder_layers),
        "dfine.decoder.self_attention.head_count":
            int(self_heads),
        "dfine.decoder.cross_attention.head_count":
            int(heads),
        "dfine.decoder.cross_attention.level_count":
            levels,
        "dfine.decoder.cross_attention.point_count":
            total_points // levels,
        "dfine.decoder.reg_scale_tensor":
            gguf_tensor_name("model.decoder.reg_scale"),
        "dfine.decoder.anchor_tensor":
            gguf_tensor_name("model.decoder.anchors"),
        "dfine.decoder.anchor_count":
            int(anchors.dims[1]),
        # Upstream dfine.py: aspect-preserving bilinear resize, centred
        # paste on a black 640x640 canvas, pixels / 255, no mean/std, and
        # orig_target_sizes is the padded canvas size, not the image size.
        "dfine.preprocess.pixel_scale":
            1.0 / 255.0,
        "dfine.preprocess.mean.r":
            0.0,
        "dfine.preprocess.mean.g":
            0.0,
        "dfine.preprocess.mean.b":
            0.0,
        "dfine.preprocess.std.r":
            1.0,
        "dfine.preprocess.std.g":
            1.0,
        "dfine.preprocess.std.b":
            1.0,
        "dfine.preprocess.resize":
            "bilinear_aspect_preserving_centred_pad",
        "dfine.preprocess.orig_target_sizes":
            "padded_canvas_size",
        # Upstream postprocess: threshold only (D-FINE is NMS-free), boxes
        # are xyxy in the canvas frame and are mapped back with pad / ratio.
        "dfine.postprocess.nms":
            "none",
        "dfine.postprocess.box_format":
            "xyxy",
        "dfine.postprocess.score_order":
            "descending",
    }


def segmentation_hparams(model, config):
    """Audit the segmentation export independently of detection node names."""
    from onnx import numpy_helper

    inputs = {value.name: shape(value) for value in model.graph.input}
    outputs = {value.name: shape(value) for value in model.graph.output}
    if inputs != {
            "input": [1, 3, 640, 640]
    } or outputs != {
            "labels": [1, 300],
            "boxes": [1, 300, 4],
            "scores": [1, 300],
            "masks": [1, 300, 160, 160]
    }:
        fail(f"segmentation input/output contract: {inputs}, {outputs}")
    initializers = {
        item.name: numpy_helper.to_array(item)
        for item in model.graph.initializer
    }
    bias = initializers.get("model.decoder.enc_score_head.bias")
    if bias is None or bias.ndim != 1:
        fail("segmentation score head bias is missing")
    equations = [
        attribute_value(attr) for node in model.graph.node
        if node.op_type == "Einsum" for attr in node.attribute
        if attr.name == "equation"
    ]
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


def fold_qkv_unit_batch(model):
    """Remove a unit batch axis around packed QKV without changing elements."""
    import copy
    from onnx import helper, numpy_helper

    import onnx
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: shape(v) for v in inferred.graph.value_info}
    initializers = {t.name: t for t in model.graph.initializer}
    producers = {name: n for n in model.graph.node for name in n.output}
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    removed = set()
    for index, node in enumerate(model.graph.node):
        if node.op_type != "Transpose" or not any(
                a.name == "perm" and list(a.ints) == [2, 0, 3, 1, 4]
                for a in node.attribute):
            continue
        reshape = producers[node.input[0]]
        if reshape.op_type != "Reshape" or reshape.input[1] not in initializers:
            fail("packed QKV reshape is not constant")
        target = numpy_helper.to_array(initializers[reshape.input[1]])
        if target.shape != (
                5,) or target[0] not in (1, -1) or target[2] != 3 or shapes.get(
                    reshape.output[0], [None])[0] != 1:
            fail("packed QKV has a non-unit batch or unexpected projection")
        uses = consumers[node.output[0]]
        if len(uses) != 1 or uses[0].op_type != "Split":
            fail("packed QKV transpose does not feed one split")
        split = uses[0]
        if not any(a.name == "axis" and a.i == 0
                   for a in split.attribute) or numpy_helper.to_array(
                       initializers[split.input[1]]).tolist() != [1, 1, 1]:
            fail("packed QKV split differs")
        outputs = []
        for output in split.output:
            uses = consumers[output]
            if len(uses) != 1 or uses[
                    0].op_type != "Squeeze" or numpy_helper.to_array(
                        initializers[uses[0].input[1]]).tolist() != [0]:
                fail("packed QKV does not squeeze its unit split axis")
            outputs.append(uses[0].output[0])
            removed.add(uses[0].output[0])
        name = reshape.input[1] + "_acv_unit_batch_" + str(index)
        model.graph.initializer.append(
            numpy_helper.from_array(target[1:].copy(), name))
        reshape.input[1] = name
        del node.attribute[:]
        node.attribute.append(helper.make_attribute("perm", [1, 2, 0, 3]))
        del split.output[:]
        split.output.extend(outputs)
    kept = [
        copy.deepcopy(n)
        for n in model.graph.node
        if not (n.op_type == "Squeeze" and n.output[0] in removed)
    ]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    del model.graph.value_info[:]


def normalized_rtdetr_graph(model, config):
    """Lower pinned RT-DETR deformable-attention exports to ggml ranks.

Unit batch and level axes are folded around elementwise/grid operations;
level slices restore the original GridSample input layout. Dynamic query
selection uses the existing GatherND operator. Learned F32 tensors retain
their names, shapes and exact payloads throughout normalization.
"""
    import onnx
    import onnxsim
    from onnx import TensorProto, helper, numpy_helper
    if config['type'] not in ('u_rtdetr', 'rtdetr'):
        fail('RT-DETR: unsupported source adapter')
    paddle = config['type'] == 'rtdetr'
    if not onnxsim.__version__ == '0.4.36':
        fail('RT-DETR: normalization requires onnxsim 0.4.36')

    def payload(t):
        return (tuple(t.dims), t.data_type,
                hashlib.sha256(numpy_helper.to_array(t).tobytes()).hexdigest())

    original = {
        t.name: payload(t)
        for t in model.graph.initializer
        if t.data_type == TensorProto.FLOAT
    }
    if paddle:
        normalized, valid = onnxsim.simplify(
            model,
            overwrite_input_shapes={'image': [1, 3, 640, 640]},
            check_n=0,
            skipped_optimizers=[
                'eliminate_unused_initializer',
                'eliminate_duplicate_initializer'
            ])
    else:
        normalized, valid = onnxsim.simplify(
            model,
            overwrite_input_shapes={'images': [1, 3, 640, 640]},
            check_n=0,
            perform_optimization=False)
    retained = {t.name: payload(t) for t in normalized.graph.initializer}
    if not (valid and all((retained.get(k) == v for k, v in original.items()))):
        fail('RT-DETR: normalization changed a source initializer')
    import copy
    import numpy as np
    shapes = {
        v.name: shape(v) for v in list(normalized.graph.value_info) +
        list(normalized.graph.input) + list(normalized.graph.output)
    }
    constants = {
        t.name: numpy_helper.to_array(t) for t in normalized.graph.initializer
    }
    shapes.update({t.name: list(t.dims) for t in normalized.graph.initializer})
    consumers = {}
    for n in normalized.graph.node:
        for name in n.input:
            consumers.setdefault(name, []).append(n)
    lowered = []
    aliases = {}

    def integer(value, name):
        normalized.graph.initializer.append(
            numpy_helper.from_array(np.asarray(value, np.int64), name))
        return name

    def flatten_grid(shape6):
        if not (len(shape6) == 6 and shape6[0] == 1 and (shape6[1] == 300)):
            fail('RT-DETR: deformable grid batch or query shape differs')
        if not shape6[2:5] in ([8, 3, 4], [8, 1, 4], [1, 1, 1]):
            fail('RT-DETR: deformable grid head or sampling shape differs')
        return [300, shape6[2], shape6[3] * shape6[4], shape6[5]]

    for n in normalized.graph.node:
        input_shape = shapes.get(n.input[0], []) if n.input else []
        output_shape = shapes.get(n.output[0], [])
        if n.op_type == 'Where':
            mask, zero = (constants[n.input[0]], constants[n.input[2]])
            if not mask.shape == zero.shape == (1, 8400, 256):
                fail('RT-DETR: constant-row mask contract differs')
            if not (mask.dtype == np.bool_ and
                    np.all(mask == mask[:, :, :1]) and np.all(zero == 0)):
                fail('RT-DETR: constant-row mask contract differs')
            flat, joined, selected = [
                n.name + suffix
                for suffix in ('_flat', '_with_zero', '_selected')
            ]
            zero_name = n.name + '_zero_row'
            normalized.graph.initializer.append(
                numpy_helper.from_array(zero[0, :1].copy(), zero_name))
            indices = np.where(mask[0, :, 0],
                               np.arange(8400) + 1, 0).reshape(-1, 1)
            index_name = integer(indices, n.name + '_row_indices')
            lowered.extend([
                helper.make_node(
                    'Reshape',
                    [n.input[1],
                     integer([8400, 256], n.name + '_flat_shape')], [flat],
                    name=n.name + '_flatten'),
                helper.make_node('Concat', [zero_name, flat], [joined],
                                 axis=0,
                                 name=n.name + '_zero_prefix'),
                helper.make_node('GatherND', [joined, index_name], [selected],
                                 name=n.name + '_select_rows'),
                helper.make_node('Reshape', [
                    selected,
                    integer([1, 8400, 256], n.name + '_restore_shape')
                ],
                                 list(n.output),
                                 name=n.name + '_restore')
            ])
            continue
        if len(output_shape) == 5 and output_shape[0] != 1:
            if n.op_type == 'Unsqueeze':
                if not (input_shape == [8, 32, 300, 4] and
                        output_shape == [8, 32, 300, 1, 4]):
                    fail('RT-DETR: sampled level unit-axis shape differs')
                if not all(
                    (u.op_type == 'Concat' for u in consumers[n.output[0]])):
                    fail('RT-DETR: sampled levels must feed concatenation')
                aliases[n.output[0]] = n.input[0]
            else:
                if not (n.op_type == 'Concat' and
                        output_shape == [8, 32, 300, 3, 4]):
                    fail('RT-DETR: sampled level concatenation shape differs')
                if not all(
                    (u.op_type == 'Reshape' for u in consumers[n.output[0]])):
                    fail('RT-DETR: sampled concatenation must feed reshape')
                lowered.append(
                    helper.make_node('Concat',
                                     list(n.input),
                                     list(n.output),
                                     axis=3,
                                     name=n.name + '_native_flat'))
            continue
        if len(output_shape) == 6:
            target = flatten_grid(output_shape)
            node = copy.deepcopy(n)
            if n.op_type in ('Reshape', 'Unsqueeze'):
                node = helper.make_node(
                    'Reshape',
                    [n.input[0],
                     integer(target, n.name + '_native_shape')],
                    list(n.output),
                    name=n.name + '_native_reshape')
            elif n.op_type == 'Slice':
                if paddle:
                    if not (input_shape == [1, 300, 8, 3, 4, 2] and
                            output_shape == [1, 300, 8, 1, 4, 2] and
                            constants[n.input[3]].tolist() == [3] and
                            constants[n.input[4]].tolist() == [1]):
                        fail('RT-DETR: level slice contract differs')
                    begin = int(constants[n.input[1]][0])
                    end = int(constants[n.input[2]][0])
                    if not (0 <= begin < end <= 3 and end == begin + 1):
                        fail('RT-DETR: level slice range differs')
                    node = helper.make_node('Slice', [
                        n.input[0],
                        integer([begin * 4], n.name + '_native_begin'),
                        integer([end * 4], n.name + '_native_end'),
                        integer([2], n.name + '_native_axis')
                    ],
                                            list(n.output),
                                            name=n.name + '_native_slice')
                else:
                    if constants[n.input[3]].tolist() != [5]:
                        fail(
                            'RT-DETR: grid slice must address its coordinate axis'
                        )
                    node.input[3] = integer([3], n.name + '_native_axis')
            elif not n.op_type in ('Div', 'Mul', 'Add', 'Sub'):
                fail('RT-DETR: unsupported grid arithmetic')
            lowered.append(node)
            continue
        if n.op_type == 'Squeeze' and len(input_shape) == 6:
            if not (paddle and input_shape == [1, 300, 8, 1, 4, 2] and
                    output_shape == [1, 300, 8, 4, 2]):
                fail('RT-DETR: sampled level restoration differs')
            lowered.append(
                helper.make_node('Reshape', [
                    n.input[0],
                    integer(output_shape, n.name + '_native_shape')
                ],
                                 list(n.output),
                                 name=n.name + '_native_restore'))
            continue
        if n.op_type == 'Gather' and len(input_shape) == 6:
            if not (input_shape == [1, 300, 8, 3, 4, 2] and
                    output_shape == [1, 300, 8, 4, 2]):
                fail('RT-DETR: deformable level selection shape differs')
            if not next((a.i for a in n.attribute if a.name == 'axis')) == 3:
                fail('RT-DETR: deformable level selection axis differs')
            level = int(constants[n.input[1]])
            if not 0 <= level < 3:
                fail('RT-DETR: deformable level index differs')
            flat = n.output[0] + '_native_flat'
            lowered.append(
                helper.make_node('Slice', [
                    n.input[0],
                    integer([level * 4], n.name + '_native_begin'),
                    integer([(level + 1) * 4], n.name + '_native_end'),
                    integer([2], n.name + '_native_axis')
                ], [flat],
                                 name=n.name + '_native_slice'))
            lowered.append(
                helper.make_node('Reshape', [
                    flat,
                    integer(output_shape, n.name + '_native_restore_shape')
                ],
                                 list(n.output),
                                 name=n.name + '_native_restore'))
            continue
        if n.op_type == 'Gather' and n.input[1] not in constants:
            axis = next((a.i for a in n.attribute if a.name == 'axis'), 0)
            shape0 = shapes[n.input[0]]
            if not shapes[n.input[1]] == [300]:
                fail(
                    'RT-DETR: dynamic selection must contain 300 query indices')
            data = n.input[0]
            if axis == 1:
                if not shape0 == [1, 8400, 4]:
                    fail('RT-DETR: anchor selection shape differs')
                data += '_native_unbatched'
                lowered.append(
                    helper.make_node('Squeeze', [
                        n.input[0],
                        integer([0], n.name + '_native_batch_axis')
                    ], [data],
                                     name=n.name + '_native_squeeze'))
            elif not (axis == 0 and shape0 == [8400, 256]):
                fail('RT-DETR: feature selection axis or shape differs')
            indices = n.name + '_native_indices'
            lowered.append(
                helper.make_node(
                    'Unsqueeze',
                    [n.input[1],
                     integer([1], n.name + '_native_index_axis')], [indices],
                    name=n.name + '_native_index_column'))
            output = n.output[
                0] if axis == 0 else n.output[0] + '_native_unbatched'
            lowered.append(
                helper.make_node('GatherND', [data, indices], [output],
                                 name=n.name + '_native_gather'))
            if axis == 1:
                lowered.append(
                    helper.make_node('Unsqueeze', [
                        output,
                        integer([0], n.name + '_native_output_batch_axis')
                    ],
                                     list(n.output),
                                     name=n.name + '_native_output_batch'))
            continue
        lowered.append(copy.deepcopy(n))
    for node in lowered:
        for i, name in enumerate(node.input):
            while name in aliases:
                name = aliases[name]
            node.input[i] = name
    del normalized.graph.node[:]
    normalized.graph.node.extend(lowered)
    del normalized.graph.value_info[:]
    last = normalized.graph.node[-1]
    if not (last.op_type == 'Concat' and len(last.input) == 2 and
            (last.output[0] == normalized.graph.output[0].name)):
        fail('RT-DETR: final output must concatenate boxes and scores')
    rename = dict(zip(last.input, ('boxes', 'scores')))
    if paddle:
        rename['image'] = 'images'
        normalized.graph.input[0].name = 'images'
    del normalized.graph.node[-1]
    for node in normalized.graph.node:
        for values in (node.input, node.output):
            for i, name in enumerate(values):
                values[i] = rename.get(name, name)
    for value in normalized.graph.value_info:
        value.name = rename.get(value.name, value.name)
    del normalized.graph.output[:]
    normalized.graph.output.extend([
        helper.make_tensor_value_info('boxes', TensorProto.FLOAT, [1, 300, 4]),
        helper.make_tensor_value_info('scores', TensorProto.FLOAT, [1, 300, 80])
    ])
    onnx.checker.check_model(normalized)
    hparams = {
        'dfine.eval_spatial_size': 640,
        'dfine.num_classes': len(config['classes']),
        'dfine.preprocess.resize':
            ('opencv_cubic_stretch_original_size'
             if paddle else 'opencv_linear_stretch_original_size'),
        'dfine.postprocess.box_format': 'normalized_cxcywh',
        'dfine.postprocess.nms': 'none',
    }
    if paddle:
        hparams.update({
            'dfine.postprocess.score_transform':
                'sigmoid_if_any_outside_open_unit_interval',
            'dfine.postprocess.clip_min':
                1.0
        })
    hparams.update({
        'dfine.source.normalizer': 'onnxsim-0.4.36',
        'dfine.source.learned_payloads_retained': True
    })
    return normalized, hparams


def normalized_internimage_graph(model):
    """Freeze shape plumbing without changing any original F32 weight bytes."""
    import onnx
    import onnxsim
    from onnx import numpy_helper

    inputs = list(model.graph.input)
    original = {t.name: t for t in model.graph.initializer}
    head_weight = original.get("head.weight")
    head_bias = original.get("head.bias")
    gemm = next((n for n in model.graph.node if n.op_type == "Gemm" and
                 "output" in n.output), None)
    if (onnxsim.__version__ != "0.4.36" or len(inputs) != 1 or
            shape(inputs[0])[1:] != [3, 384, 384] or
            len(model.graph.output) != 1 or gemm is None or
            not head_weight or list(head_weight.dims) != [1000, 1920] or
            not head_bias or list(head_bias.dims) != [1000] or
            any(n.domain not in ("", "ai.onnx") for n in model.graph.node)):
        fail("InternImage source input/head/output/domain contract differs")
    normalized, valid = onnxsim.simplify(
        model, overwrite_input_shapes={inputs[0].name: [1, 3, 384, 384]},
        check_n=0, perform_optimization=False)
    retained = {t.name: t for t in normalized.graph.initializer}
    for name, tensor in original.items():
        if name not in retained:
            normalized.graph.initializer.append(tensor)
        elif (tensor.data_type != retained[name].data_type or
              list(tensor.dims) != list(retained[name].dims) or
              numpy_helper.to_array(tensor).tobytes() !=
              numpy_helper.to_array(retained[name]).tobytes()):
            fail("InternImage normalization changed an original initializer")
    if not valid or sum(n.op_type == "GridSample"
                        for n in normalized.graph.node) != 37:
        fail("InternImage DCNv3 sampling topology differs")
    # The frozen export leaves Gemm output dimensions symbolic even though the
    # exact classifier head tensors pin the shape to [1, 1000].
    output_shape = normalized.graph.output[0].type.tensor_type.shape
    if len(output_shape.dim) != 2:
        fail("InternImage classifier output rank differs")
    output_shape.dim[0].dim_value = 1
    output_shape.dim[1].dim_value = 1000
    onnx.checker.check_model(normalized)
    return normalized, {
        "dfine.task": "classify",
        "dfine.eval_spatial_size": 384,
        "dfine.input_height": 384,
        "dfine.input_width": 384,
        "dfine.num_classes": 1000,
        "dfine.preprocess.resize": "opencv_linear_rgb_imagenet",
        "dfine.preprocess.mean": [0.485, 0.456, 0.406],
        "dfine.preprocess.std": [0.229, 0.224, 0.225],
        "dfine.source.normalizer": "onnxsim-0.4.36-constant-only",
        "dfine.source.learned_payloads_retained": True,
    }


def normalized_chinese_clip_graph(model, text):
    """Freeze the reference wrapper's ORT graph, then promote its payloads."""
    import tempfile
    import numpy as np
    import onnx
    import onnxsim
    import onnxruntime as ort
    from onnx import helper, numpy_helper

    expected = [1, 52] if text else [1, 3, 224, 224]
    if (onnxsim.__version__ != "0.4.36" or
        [shape(v) for v in model.graph.input] != [expected] or
        [shape(v) for v in model.graph.output] != [[1, 512]] or
            any(n.domain not in ("", "ai.onnx") for n in model.graph.node)):
        fail("Chinese-CLIP input/output/domain contract differs")
    # The frozen wrapper enables ORT optimization. In 1.28.0 its F16
    # SimplifiedLayerNorm fusion uses epsilon=1e-5, whereas the unfused
    # export contains 1.1920929e-7. Preserve that execution contract rather
    # than silently changing constants in the original ONNX graph. Session
    # construction serializes the graph only; conversion runs no inference.
    if ort.__version__ != "1.28.0":
        fail("Chinese-CLIP reference graph requires onnxruntime 1.28.0")
    with tempfile.TemporaryDirectory(prefix="chinese-clip-") as directory:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.optimized_model_filepath = str(
            Path(directory) / "optimized.onnx")
        session = ort.InferenceSession(
            model.SerializeToString(),
            options,
            providers=["CPUExecutionProvider"],
            disabled_optimizers=["NchwcTransformer", "MatmulTransposeFusion"])
        model = onnx.load(options.optimized_model_filepath)
        del session

    # Express optimizer fusions with standard ops already owned by dfine.
    nodes = []
    for index, node in enumerate(model.graph.node):
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        prefix = f"acv_clip_{index}"
        if node.op_type == "SimplifiedLayerNormalization":
            axis = attrs.get("axis", -1)
            if axis != -1 or len(node.output) != 1:
                fail("Chinese-CLIP simplified layer norm contract differs")
            for suffix, value in (("power", 2.), ("epsilon", attrs["epsilon"])):
                model.graph.initializer.append(
                    numpy_helper.from_array(np.array(value, np.float32),
                                            prefix + "_" + suffix))
            for op, inputs, output, attributes in (("Pow", [
                    node.input[0], prefix + "_power"
            ], "squared", {}), ("ReduceMean", [
                    prefix + "_squared"
            ], "variance", {
                    "axes": [-1],
                    "keepdims": 1
            }), ("Add", [prefix + "_variance", prefix + "_epsilon"], "shifted",
                 {}), ("Sqrt", [prefix + "_shifted"], "std",
                       {}), ("Div", [node.input[0],
                                     prefix + "_std"], "normalized", {})):
                nodes.append(
                    helper.make_node(op,
                                     inputs, [prefix + "_" + output],
                                     name=prefix + "_" + output,
                                     **attributes))
            nodes.append(
                helper.make_node("Mul", [prefix + "_normalized", node.input[1]],
                                 list(node.output),
                                 name=node.name))
        elif node.op_type == "Gemm":
            if any(
                    attrs.get(k, default) != default
                    for k, default in (("transA", 0), ("alpha", 1.),
                                       ("beta", 1.))) or attrs.get(
                                           "transB", 0) not in (0, 1) or len(
                                               node.input) != 3:
                fail("Chinese-CLIP optimized Gemm contract differs")
            right = node.input[1]
            if attrs.get("transB", 0):
                right = prefix + "_weight_transpose"
                nodes.append(
                    helper.make_node("Transpose", [node.input[1]], [right],
                                     name=right,
                                     perm=[1, 0]))
            nodes.append(
                helper.make_node("MatMul", [node.input[0], right],
                                 [prefix + "_matmul"],
                                 name=prefix + "_matmul"))
            nodes.append(
                helper.make_node("Add", [prefix + "_matmul", node.input[2]],
                                 list(node.output),
                                 name=node.name))
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    if any(n.domain not in ("", "ai.onnx") for n in nodes):
        fail("Chinese-CLIP optimized graph contains a private operator")
    for tensor in list(model.graph.initializer) + [
            a.t
            for n in model.graph.node
            for a in n.attribute
            if a.type == onnx.AttributeProto.TENSOR
    ]:
        if tensor.data_type == onnx.TensorProto.FLOAT16:
            tensor.CopyFrom(
                numpy_helper.from_array(
                    numpy_helper.to_array(tensor).astype(np.float32),
                    tensor.name))
    del model.graph.value_info[:]
    for value in list(model.graph.output):
        if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    nodes = []
    for index, node in enumerate(model.graph.node):
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT16:
                    output = node.output[0]
                    node.output[0] = f"acv_clip_round_{index}"
                    nodes.append(node)
                    nodes.append(
                        helper.make_node("Cast", [node.output[0]], [output],
                                         name=f"acv_clip_promote_{index}",
                                         to=1))
                    break
            else:
                nodes.append(node)
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    normalized, valid = onnxsim.simplify(model,
                                         check_n=0,
                                         perform_optimization=False)
    if not valid:
        fail("Chinese-CLIP constant normalization failed")
    onnx.checker.check_model(normalized)
    return normalized, {
        "dfine.task":
            "clip_text" if text else "clip_image",
        "dfine.eval_spatial_size":
            224,
        "dfine.num_classes":
            1,
        "dfine.clip.embedding_size":
            512,
        "dfine.clip.context_length":
            52,
        "dfine.source.normalizer":
            "ort-1.28.0-all-portable-onnxsim-0.4.36-constant-only",
        "dfine.source.weight_promotion":
            "lossless-f16-to-f32",
        "dfine.source.activation_precision":
            "f32-with-ort-f16-cast-boundaries",
    }


def normalized_rtmdet_pose_graph(model, pose):
    """Freeze only batch/constant plumbing; retain embedded NMS and RTMO DCC."""
    import onnx
    import onnxsim
    from onnx import numpy_helper

    inputs = [v for v in model.graph.input]
    expected = ["dets", "keypoints" if pose else "labels"]
    if onnxsim.__version__ != "0.4.36" or len(inputs) != 1 or \
            shape(inputs[0])[1:] != [3, 640, 640] or \
            [v.name for v in model.graph.output] != expected:
        fail("RTMDet/RTMO source input/output contract differs")
    original = {t.name: t for t in model.graph.initializer}
    normalized, valid = onnxsim.simplify(
        model, overwrite_input_shapes={inputs[0].name: [1, 3, 640, 640]},
        check_n=0, perform_optimization=False)
    retained = {t.name: t for t in normalized.graph.initializer}
    for name, tensor in original.items():
        if name not in retained:
            normalized.graph.initializer.append(tensor)
        elif tensor.data_type == onnx.TensorProto.FLOAT and (
                list(tensor.dims) != list(retained[name].dims) or
                numpy_helper.to_array(tensor).tobytes() !=
                numpy_helper.to_array(retained[name]).tobytes()):
            fail("RTMDet/RTMO normalization changed an F32 initializer")
    if not valid or sum(n.op_type == "NonMaxSuppression"
                        for n in normalized.graph.node) != 1:
        fail("RTMDet/RTMO embedded NMS contract differs")
    onnx.checker.check_model(normalized)
    return normalized, {
        "dfine.task": "pose" if pose else "detect",
        "dfine.eval_spatial_size": 640,
        "dfine.input_height": 640,
        "dfine.input_width": 640,
        "dfine.num_classes": 17 if pose else 1,
        "dfine.preprocess.resize": "opencv_linear_rgb_top_left_pad_114",
        "dfine.preprocess.mean": [0., 0., 0.] if pose else
                                 [103.53, 116.28, 123.675],
        "dfine.preprocess.std": [1., 1., 1.] if pose else
                                [57.375, 57.12, 58.395],
        "dfine.postprocess.box_format": "xyxy",
        "dfine.postprocess.nms": "embedded_onnx",
        "dfine.postprocess.score_comparison": "greater",
        "dfine.source.normalizer": "onnxsim-0.4.36-constant-only",
        "dfine.source.learned_payloads_retained": True,
    }


def normalized_pose_graph(model):
    """Freeze the audited DWPose batch axis without changing F32 payloads."""
    import onnx
    import onnxsim
    from onnx import numpy_helper

    if onnxsim.__version__ != "0.4.36" or \
            [v.name for v in model.graph.input] != ["input"] or \
            shape(model.graph.input[0])[1:] != [3, 384, 288] or \
            [v.name for v in model.graph.output] != ["simcc_x", "simcc_y"]:
        fail("DWPose source input/output contract differs")
    original = {t.name: (tuple(t.dims), numpy_helper.to_array(t).tobytes())
                for t in model.graph.initializer
                if t.data_type == onnx.TensorProto.FLOAT}
    normalized, valid = onnxsim.simplify(
        model, overwrite_input_shapes={"input": [1, 3, 384, 288]},
        check_n=0, perform_optimization=False)
    retained = {t.name: (tuple(t.dims), numpy_helper.to_array(t).tobytes())
                for t in normalized.graph.initializer}
    if not valid or any(retained.get(k) != v for k, v in original.items()):
        fail("DWPose normalization changed F32 payloads")
    # This export retains symbolic output annotations after onnxsim. Audit
    # actual source execution before freezing those annotations for batch 1.
    import numpy as np
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    reference = ort.InferenceSession(model.SerializeToString(), options,
                                     providers=["CPUExecutionProvider"])
    outputs = reference.run(None, {"input": np.zeros((1, 3, 384, 288), np.float32)})
    expected = [[1, 133, 576], [1, 133, 768]]
    if [list(v.shape) for v in outputs] != expected:
        fail("DWPose source SimCC dimensions differ")
    for value, dimensions in zip([normalized.graph.input[0]] +
                                 list(normalized.graph.output),
                                 [[1, 3, 384, 288]] + expected):
        for dim, extent in zip(value.type.tensor_type.shape.dim, dimensions):
            dim.ClearField("dim_param")
            dim.dim_value = extent
    onnx.checker.check_model(normalized)
    return normalized, {
        "dfine.task": "pose",
        "dfine.eval_spatial_size": 384,
        "dfine.input_height": 384,
        "dfine.input_width": 288,
        "dfine.num_classes": 133,
        "dfine.preprocess.resize": "opencv_affine_bgr_1.25",
        "dfine.preprocess.mean": [123.675, 116.28, 103.53],
        "dfine.preprocess.std": [58.395, 57.12, 57.375],
        "dfine.pose.simcc_split_ratio": 2.0,
        "dfine.pose.padding": 1.25,
        "dfine.source.normalizer": "onnxsim-0.4.36",
        "dfine.source.learned_payloads_retained": True,
    }


def normalized_detection_graph(model, config):
    """Normalize static shape plumbing offline, retaining all learned payloads."""
    import onnx
    import onnxsim
    from onnx import numpy_helper

    if onnxsim.__version__ != "0.4.36":
        fail("static detection conversion requires pinned onnxsim 0.4.36")
    if config.get("type") in ("u_rtdetr", "rtdetr"):
        return normalized_rtdetr_graph(model, config)
    if config.get("type") == "rio_detr":
        return normalized_rio_graph(model, config)
    if config.get("type") not in ("rtdetrv2", "deimv2", "damo_yolo", "yolox",
                                  "yolo_nas"):
        fail("normalized detection adapter type differs")
    if config["type"] in ("damo_yolo", "yolox", "yolo_nas"):
        yolox = config["type"] == "yolox"
        nas = config["type"] == "yolo_nas"
        outputs = ([[1, 8400, 4], [1, 8400, 80]] if nas else (
            [[1, 8400, 85]] if yolox else [[1, 8400, 80], [1, 8400, 4]]))
        if len(model.graph.input) != 1 or \
                shape(model.graph.input[0]) != [1, 3, 640, 640] or \
                [shape(v) for v in model.graph.output] != outputs or \
                (yolox and (config.get("p6") is not False or len(config["classes"]) != 80)):
            fail("raw-pixel detection input/output contract differs")

        def payload(tensor):
            return (tuple(tensor.dims), tensor.data_type,
                    numpy_helper.to_array(tensor).tobytes())

        original = {
            t.name: payload(t)
            for t in model.graph.initializer
            if t.data_type == onnx.TensorProto.FLOAT
        }
        normalized, valid = onnxsim.simplify(model,
                                             check_n=0,
                                             perform_optimization=False)
        retained = {t.name: payload(t) for t in normalized.graph.initializer}
        if not valid or any(retained.get(k) != v for k, v in original.items()):
            fail("integer-box normalization changed a source initializer")
        names = {normalized.graph.input[0].name: "images"}
        names.update(
            zip((value.name for value in normalized.graph.output),
                ["predictions"] if yolox else
                ["boxes", "scores"] if nas else ["scores", "boxes"]))
        for node in normalized.graph.node:
            for index, name in enumerate(node.input):
                node.input[index] = names.get(name, name)
            for index, name in enumerate(node.output):
                node.output[index] = names.get(name, name)
        for value in list(normalized.graph.input) + list(normalized.graph.output) + \
                list(normalized.graph.value_info):
            value.name = names.get(value.name, value.name)
        onnx.checker.check_model(normalized)
        hparams = {
            "dfine.eval_spatial_size": 640,
            "dfine.num_classes": len(config["classes"]),
            "dfine.preprocess.resize":
                ("opencv_linear_nas_center_pad_114_bgr"
                 if nas else "opencv_linear_top_left_pad_114"
                 if yolox else "opencv_linear_top_left_pad_one"),
            "dfine.postprocess.nms":
                ("opencv_class_agnostic_float_xywh"
                 if nas else "numpy_class_agnostic_inclusive_pixel"
                 if yolox else "opencv_class_agnostic_integer"),
            "dfine.postprocess.iou_threshold": float(config["iou_threshold"]),
            "dfine.source.normalizer": "onnxsim-0.4.36",
            "dfine.source.learned_payloads_retained": True,
        }
        if yolox:
            hparams["dfine.postprocess.box_format"] = "yolox_grid_cxcywh"
        return normalized, hparams
    if [v.name for v in model.graph.input] != ["images", "orig_target_sizes"] or \
            shape(model.graph.input[0])[1:] != [3, 640, 640] or \
            [v.name for v in model.graph.output] != ["labels", "boxes", "scores"]:
        fail("normalized detection input/output contract differs")

    def identity(tensor):
        return (tuple(tensor.dims), tensor.data_type,
                hashlib.sha256(
                    numpy_helper.to_array(tensor).tobytes()).hexdigest())

    learned = {
        identity(t)
        for t in model.graph.initializer
        if t.data_type == onnx.TensorProto.FLOAT and t.dims and t.dims[0] > 1
    }
    normalized, valid = onnxsim.simplify(model,
                                         overwrite_input_shapes={
                                             "images": [1, 3, 640, 640],
                                             "orig_target_sizes": [1, 2]
                                         },
                                         check_n=0)
    if not valid or not learned.issubset(
        {identity(t) for t in normalized.graph.initializer}):
        fail("static detection normalization changed a learned initializer")
    deim = config["type"] == "deimv2"
    if deim:
        fold_qkv_unit_batch(normalized)
    onnx.checker.check_model(normalized)
    return normalized, {
        "dfine.eval_spatial_size":
            640,
        "dfine.num_classes":
            len(config["classes"]),
        "dfine.preprocess.resize":
            ("bilinear_aspect_preserving_centred_pad"
             if deim else "opencv_linear_stretch_original_size"),
        "dfine.postprocess.score_comparison":
            "greater_equal" if deim else "greater",
        "dfine.source.normalizer":
            "onnxsim-0.4.36",
        "dfine.source.learned_payloads_retained":
            True,
    }


def normalized_rio_graph(model, config):
    """Fold only rotation batch axes; retain source weights and postprocessing."""
    import numpy as np
    import onnx
    import onnxsim
    from onnx import helper, numpy_helper

    inputs = [shape(v) for v in model.graph.input]
    if [v.name for v in model.graph.input] != ["images", "orig_target_sizes"] or \
            len(inputs) != 2 or inputs[1] != [1, 2] or \
            inputs[0] not in ([1, 3, 800, 800], [1, 3, 1024, 1024]) or \
            [v.name for v in model.graph.output] != ["labels", "boxes", "scores"] or \
            [shape(v) for v in model.graph.output] != [[1, 300], [1, 300, 5], [1, 300]]:
        fail("RiO input/output contract differs")

    def payload(t):
        return t.data_type, tuple(t.dims), numpy_helper.to_array(t).tobytes()

    original = {t.name: payload(t) for t in model.graph.initializer}
    normalized, valid = onnxsim.simplify(model,
                                         check_n=0,
                                         perform_optimization=False)
    retained = {t.name: payload(t) for t in normalized.graph.initializer}
    if not valid or any(retained.get(k) != v for k, v in original.items()):
        fail("RiO normalization changed a source initializer")
    inferred = onnx.shape_inference.infer_shapes(normalized)
    shapes = {v.name: shape(v) for v in inferred.graph.value_info}
    producers = {o: n for n in normalized.graph.node for o in n.output}
    nodes = []
    rotations = 0
    for node in normalized.graph.node:
        if node.op_type != "Einsum":
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        a, b = [shapes.get(v) for v in node.input]
        if attrs.get("equation") != b"...ij,...j->...i" or \
                not a or a[:2] != [1, 300] or a[-2:] != [2, 2] or \
                len(a) != 6 or b != a[:-1] or \
                producers[node.input[0]].op_type != "Reshape":
            fail("RiO rotation contraction differs")
        # Merge batch/query/head/sample axes without changing row-major bytes.
        # [B,2,2] @ [B,2,1] is the source's two-element contraction.
        batch = int(np.prod(a[:-2]))
        prefix = node.name + "_acv"

        def target(values, suffix):
            name = prefix + suffix
            normalized.graph.initializer.append(
                numpy_helper.from_array(np.asarray(values, dtype=np.int64),
                                        name))
            return name

        matrix = producers[node.input[0]]
        matrix.input[1] = target([1, batch, 2, 2], "_matrix_shape")
        nodes.extend([
            helper.make_node(
                "Reshape",
                [node.input[1],
                 target([1, batch, 2, 1], "_vector_shape")],
                [prefix + "_vector"],
                name=prefix + "_vector"),
            helper.make_node("MatMul", [node.input[0], prefix + "_vector"],
                             [prefix + "_product"],
                             name=prefix + "_product"),
            helper.make_node(
                "Reshape",
                [prefix + "_product",
                 target(a[:-1], "_output_shape")],
                list(node.output),
                name=prefix + "_restore"),
        ])
        rotations += 1
    if not rotations:
        fail("RiO graph has no rotation attention")
    del normalized.graph.node[:]
    normalized.graph.node.extend(nodes)
    del normalized.graph.value_info[:]
    onnx.checker.check_model(normalized)
    return normalized, {
        "dfine.task":
            "obb",
        "dfine.eval_spatial_size":
            inputs[0][2],
        "dfine.num_classes":
            len(config["classes"]),
        "dfine.preprocess.resize":
            "pil_bilinear_aspect_preserving_top_left_pad",
        "dfine.postprocess.box_format":
            "cxcywhr_original_size",
        "dfine.source.normalizer":
            "onnxsim-0.4.36-rotation-batch-fold",
        "dfine.source.learned_payloads_retained":
            True,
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
    parser.add_argument("--variant",
                        default="dfine_s_obj2coco",
                        help="key of dfine_sources.json")
    parser.add_argument("--upstream",
                        type=Path,
                        required=True,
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

    for external in source.get("external_files", []) if source else []:
        path = args.model.parent / external["file"]
        if path.name != external["file"] or sha256(path) != external["sha256"]:
            fail("external ONNX payload SHA-256 mismatch")
    model = onnx.load(str(args.model), load_external_data=True)
    config = args.upstream / (source.get("config_file", sources["classes_yaml"])
                              if source else sources["classes_yaml"])
    if (source and source.get("config_sha256") and
            sha256(config) != source["config_sha256"]):
        raise SystemExit("upstream config SHA-256 mismatch")
    import yaml
    recipe = yaml.safe_load(config.read_text())
    clip = source and source.get("task") in ("clip_text", "clip_image")
    classification = source and source.get("task") == "classify"
    lane = source and source.get("task") == "lane"
    pose = source and source.get("task") == "pose"
    dwpose_detector = source and source.get("recipe_type") == "yolox_dwpose"
    rtmdet_pose = source and source.get("recipe_type") == "rtmdet_pose"
    if clip:
        classes, threshold = ["embedding"], 0.0
        if recipe["model_type"] != "cn_clip" or recipe["model_arch"] != "ViT-B-16":
            fail("Chinese-CLIP recipe differs")
    elif classification:
        classes, threshold = recipe["classes"], 0.0
        if isinstance(classes, dict):
            if list(classes) != list(range(1000)):
                fail("InternImage class IDs must be contiguous and ordered")
            classes = list(classes.values())
        if recipe["type"] != "internimage_cls" or len(classes) != 1000:
            fail("InternImage class catalog differs")
    elif lane:
        classes, threshold = ["lane"], recipe["conf_threshold"]
    elif rtmdet_pose:
        classes = recipe["keypoints"] if pose else ["person"]
        threshold = recipe["kpt_threshold"] if pose else recipe["score_threshold"]
    elif pose:
        classes, threshold = [str(i) for i in range(133)], 0.3
    elif dwpose_detector:
        classes, threshold = recipe["det_classes"], 0.3
        recipe = dict(recipe, type="yolox", classes=classes, p6=False,
                      iou_threshold=recipe["nms_threshold"])
    else:
        classes, threshold = load_classes(config)
    if clip:
        model, hparams = normalized_chinese_clip_graph(
            model, source["task"] == "clip_text")
    elif classification:
        model, hparams = normalized_internimage_graph(model)
    elif lane:
        if (recipe["type"] != "clrnet" or
                [shape(v) for v in model.graph.input] != [[1, 3, 320, 800]] or
                [shape(v) for v in model.graph.output] != [[1, 192, 78]]):
            fail("CLRNet input/output contract differs")
        hparams = {
            "dfine.task": "lane", "dfine.eval_spatial_size": 800,
            "dfine.num_classes": 1, "dfine.input_height": 320,
            "dfine.input_width": 800,
            "dfine.preprocess.resize": "opencv_linear_clrnet_crop_bgr",
            "dfine.lane.cut_height": recipe["cut_height"],
            "dfine.lane.image_width": recipe["image_width"],
            "dfine.lane.image_height": recipe["image_height"],
            "dfine.lane.n_offsets": recipe["n_offsets"],
            "dfine.lane.n_strips": recipe["n_offsets"] - 1,
            "dfine.lane.sample_y": list(range(710, 150, -10)),
            "dfine.lane.max_lanes": recipe["max_lanes"],
            "dfine.lane.nms_threshold": float(recipe["nms_threshold"]),
        }
    elif rtmdet_pose:
        model, hparams = normalized_rtmdet_pose_graph(model, pose)
    elif pose:
        model, hparams = normalized_pose_graph(model)
    elif source and source.get("adapter") in ("rtdetrv2", "deimv2", "damo_yolo",
                                            "u_rtdetr", "rtdetr", "yolox",
                                            "yolo_nas", "rio_detr"):
        import yaml
        model, hparams = normalized_detection_graph(
            model, recipe)
    elif source and source.get("task") == "segment":
        import yaml
        hparams = segmentation_hparams(model,
                                       yaml.safe_load(config.read_text()))
    else:
        hparams = graph_hparams(model)
    if hparams["dfine.num_classes"] != len(classes):
        fail(f"{hparams['dfine.num_classes']} score classes but "
             f"{len(classes)} configured class names")
    hparams["dfine.postprocess.conf_threshold"] = threshold

    initializer_names = {item.name for item in model.graph.initializer}
    # Sanitising the ONNX names can merge two distinct tensors; refuse rather
    # than store a graph whose weights cannot be addressed unambiguously.
    gguf_names = [
        gguf_tensor_name(item.name) for item in model.graph.initializer
    ]
    duplicates = sorted(
        name for name, count in Counter(gguf_names).items() if count > 1)
    if duplicates:
        fail(f"tensor names collide after sanitising: {duplicates}")

    graph_inputs = [
        value for value in model.graph.input
        if value.name not in initializer_names
    ]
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
    if clip:
        for i, external in enumerate(source["external_files"]):
            writer.add_string(f"dfine.source.external.{i}.sha256", external["sha256"])
        if source["task"] == "clip_text":
            vocab = args.upstream / source["vocab_file"]
            if sha256(vocab) != source["vocab_sha256"]:
                fail("Chinese-CLIP vocabulary SHA-256 mismatch")
            with vocab.open(encoding="utf-8") as stream:
                tokens = [line.strip() for line in stream]
            if len(tokens) != 21128:
                fail("Chinese-CLIP vocabulary must contain 21128 lines")
            writer.add_array("tokenizer.ggml.tokens", tokens)
            writer.add_string("dfine.source.vocab_sha256", source["vocab_sha256"])
    writer.add_uint32("dfine.onnx.ir_version", model.ir_version)
    writer.add_array("dfine.onnx.opsets", [
        f"{item.domain or 'ai.onnx'}:{item.version}"
        for item in model.opset_import
    ])
    writer.add_array("dfine.graph.inputs", [
        json.dumps({
            "name": value.name,
            "shape": shape(value),
            "dtype": value.type.tensor_type.elem_type
        },
                   separators=(",", ":")) for value in graph_inputs
    ])
    writer.add_array("dfine.graph.outputs", [
        json.dumps({
            "name": value.name,
            "shape": shape(value)
        },
                   separators=(",", ":")) for value in model.graph.output
    ])
    writer.add_array(
        "dfine.graph.operators",
        [f"{name}:{count}" for name, count in sorted(operators.items())])
    # The checked topology beside the weights: the runtime lowers this
    # representation to ggml and never opens ONNX.
    writer.add_array("dfine.graph.nodes",
                     [graph_node(node) for node in model.graph.node])
    # ggml drops the original tensor rank (scalars and leading 1-dims are
    # indistinguishable from ne alone), so pin every initializer's ONNX shape
    # beside the weights; the loader seeds static shapes from this array.
    writer.add_array("dfine.graph.initializer_shapes", [
        json.dumps(
            {
                "name": gguf_tensor_name(item.name),
                "shape": list(item.dims)
            },
            separators=(",", ":"),
            sort_keys=True) for item in model.graph.initializer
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
        elif isinstance(value, list):
            writer.add_array(key, value)
        else:
            raise SystemExit(f"unsupported hyperparameter {key}={value!r}")

    # ggml reverses the serialized dimensions: an ONNX conv weight
    # [Cout, Cin, kh, kw] becomes ne [kw, kh, Cin, Cout] (the ggml im2col
    # layout) and a MatMul weight [in, out] becomes ne [out, in] (mul_mat).
    # The arrays are therefore written exactly as exported.
    payload_hashes = {}
    for item in model.graph.initializer:
        array = numpy_helper_to_array(item)
        # Preserve row-major bytes while packing leading logical axes into
        # the outermost GGML dimension. initializer_shapes retains every axis.
        if array.ndim > 4:
            array = array.reshape((-1,) + array.shape[-3:])
        if array.dtype == np.float64:
            array = array.astype(np.float32)
        elif array.dtype not in (np.float32, np.int64, np.int32):
            array = array.astype(np.float32)
        payload_hashes[gguf_tensor_name(item.name)] = hashlib.sha256(
            array.tobytes()).hexdigest()
        writer.add_tensor(gguf_tensor_name(item.name), array)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(str(args.output))
    roundtrip = {t.name: hashlib.sha256(t.data.tobytes()).hexdigest()
                 for t in reader.tensors}
    if roundtrip != payload_hashes:
        fail("GGUF tensor payload round-trip SHA-256 mismatch")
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
