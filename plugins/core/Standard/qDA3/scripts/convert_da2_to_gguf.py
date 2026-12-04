#!/usr/bin/env python3
"""Convert an upstream Depth Anything V2 checkpoint (.pth) into a single
self-contained GGUF that the existing metadata-driven engine runs via the new
DA2 relative-depth route.

DA2 is a plain DINOv2 backbone (no RoPE/QK-norm/registers/cross-view) + a standard
DPT head (output_dim=1, no UV pos-embed, no head.norm). The existing
gguf_keys.rename_backbone / rename_head map DA2's exact param names unchanged; DA2
simply omits camera_token / q_norm / head.norm. Relative models return inverse
depth (ReLU); metric models (Hypersim=20 indoor, VKITTI=80 outdoor) scale by
max_depth, recorded as head.max_depth."""
import argparse, hashlib, json, os, re, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gguf
import scripts.gguf_keys as K

INTERMEDIATE_IDX = {
    "vits": [2, 5, 8, 11],
    "vitb": [2, 5, 8, 11],
    "vitl": [4, 11, 17, 23],
    "vitg": [9, 19, 29, 39],
}

# DA2's DINOv2 carries `mask_token` (nn.Parameter, zeros) used ONLY during masked
# pretraining (`prepare_tokens_with_masks` applies it iff masks is not None, which
# never happens at depth inference). DA3's backbone does not expose it, so the
# shared K.rename_backbone has no rule for it on purpose. Skip it here (DA2-local)
# rather than adding a rule to gguf_keys.py, which would affect DA3.
_DA2_SKIP_BACKBONE = {"mask_token"}


def write_da2_gguf(net,
                   encoder,
                   output,
                   checkpoint_name,
                   max_depth=0.0,
                   out_layers=None,
                   resize_mode="lower_bound",
                   source_sha256=None):
    bb = net.pretrained
    head = net.depth_head
    embed_dim = bb.embed_dim
    depth = bb.n_blocks
    num_heads = bb.num_heads
    head_dim = embed_dim // num_heads
    mlp0 = bb.blocks[0].mlp
    if hasattr(mlp0, "w12"):
        ffn_type, mlp_hidden = "swiglu", mlp0.w3.in_features
    else:
        ffn_type, mlp_hidden = "mlp", mlp0.fc1.out_features
    pos_rows = bb.pos_embed.shape[1] - 1
    M = int(round(pos_rows**0.5))
    assert M * M == pos_rows, f"pos_embed rows {pos_rows} not a perfect square"
    qkv_bias = bb.blocks[0].attn.qkv.bias is not None
    out_layers = out_layers or INTERMEDIATE_IDX[encoder]
    head_features = int(head.scratch.layer1_rn.out_channels)
    head_out_channels = [int(head.projects[i].out_channels) for i in range(4)]

    w = gguf.GGUFWriter(output, K.ARCH)
    w.add_string(K.KV["arch"], "depthanything2")  # <-- discriminator value
    w.add_string(K.KV["checkpoint_name"], checkpoint_name)
    if source_sha256:
        w.add_string(f"{K.ARCH}.source.sha256", source_sha256)
    w.add_uint32(K.KV["patch_size"], 14)
    # --- DINOv2 backbone (vit.*) — plain: rope/alt/qknorm all -1, no registers ---
    w.add_uint32(K.KV["vit.embed_dim"], int(embed_dim))
    w.add_uint32(K.KV["vit.depth"], int(depth))
    w.add_uint32(K.KV["vit.num_heads"], int(num_heads))
    w.add_uint32(K.KV["vit.head_dim"], int(head_dim))
    w.add_uint32(K.KV["vit.mlp_hidden"], int(mlp_hidden))
    w.add_string(K.KV["vit.ffn_type"], ffn_type)
    w.add_uint32(K.KV["vit.num_register"], 0)
    w.add_float32(K.KV["vit.init_values"], 1.0)
    w.add_int32(K.KV["vit.alt_start"], -1)
    w.add_int32(K.KV["vit.rope_start"], -1)
    w.add_int32(K.KV["vit.qknorm_start"], -1)
    w.add_float32(K.KV["vit.rope_freq"], 100.0)
    w.add_bool(K.KV["vit.cat_token"], False)
    w.add_bool(K.KV["vit.qkv_bias"], bool(qkv_bias))
    w.add_float32(K.KV["vit.ln_eps"], 1e-6)
    w.add_float32(K.KV["vit.interp_offset"], float(bb.interpolate_offset))
    w.add_bool(K.KV["vit.interp_antialias"], bool(bb.interpolate_antialias))
    w.add_uint32(K.KV["vit.pos_embed_grid"], int(M))
    w.add_array(K.KV["vit.out_layers"], [int(v) for v in out_layers])
    # --- preprocessing (DA2: lower_bound 518, ImageNet) ---
    for key, values in (("img.mean", [0.485, 0.456, 0.406]),
                        ("img.std", [0.229, 0.224, 0.225])):
        if resize_mode == "fixed_cubic":
            w.add_key_value(K.KV[key],
                            values,
                            gguf.GGUFValueType.ARRAY,
                            sub_type=gguf.GGUFValueType.FLOAT64)
        else:
            w.add_array(K.KV[key], values)
    w.add_string(K.KV["img.resize_mode"], resize_mode)
    w.add_uint32(K.KV["img.resize_target"], 518)
    # --- DPT head (head.*) — single channel, no UV pos-embed, no head.norm ---
    w.add_uint32(K.KV["head.features"], head_features)
    w.add_array(K.KV["head.out_channels"], head_out_channels)
    w.add_uint32(K.KV["head.output_dim"], 1)
    w.add_bool(K.KV["head.pos_embed"], False)
    # Final activation: relative head ends in ReLU; metric head ends in Sigmoid
    # (then x max_depth). The C++ route keys on max_depth>0, but the metadata is
    # written authoritatively so the GGUF is self-describing.
    w.add_string(K.KV["head.activation"], "sigmoid" if
                 (max_depth and max_depth > 0) else "relu")
    w.add_string(K.KV["head.norm_type"], "idt")
    if max_depth and max_depth > 0:
        w.add_float32(K.KV["head.max_depth"], float(max_depth))

    # --- backbone tensors (vit.*): net.pretrained param names are already prefix-free, then rename_backbone ---
    written, skipped = 0, []
    for name, t in net.pretrained.named_parameters():
        if name in _DA2_SKIP_BACKBONE:
            continue
        g = K.rename_backbone(name)
        if g is None:
            skipped.append(name)
            continue
        w.add_tensor(
            g,
            np.ascontiguousarray(t.detach().cpu().float().numpy(),
                                 dtype=np.float32))
        written += 1
    if skipped:
        raise SystemExit(
            f"error: {len(skipped)} backbone param(s) unmapped: {skipped[:8]}")

    # --- head tensors (head.*): net.depth_head params are already prefix-free ---
    head_written, head_unmapped = 0, []
    for name, t in net.depth_head.named_parameters():
        g = K.rename_head(name)
        if g is None:
            head_unmapped.append(name)
            continue
        w.add_tensor(
            g,
            np.ascontiguousarray(t.detach().cpu().float().numpy(),
                                 dtype=np.float32))
        head_written += 1
    if head_unmapped:
        raise SystemExit(
            f"error: {len(head_unmapped)} head param(s) unmapped: {head_unmapped[:8]}"
        )

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {output}: backbone={written} head={head_written} unmapped=0 "
          f"arch=depthanything2 encoder={encoder} max_depth={max_depth}")
    return {"backbone": written, "head": head_written, "unmapped": 0}


def load_onnx_checkpoint(path, encoder, version):
    """Recover inference parameters from the original X-AnyLabeling export.

    ONNX is used only by this offline converter. Every initializer must map to
    exactly one parameter; V1 exports transpose linear weights and store the
    class position separately or alias it to the class token.
    """
    import onnx
    import torch
    from onnx import numpy_helper
    from scripts.da2_reference import DA2_CONFIGS, DA2_SRC
    sys.path.insert(0, DA2_SRC)
    from depth_anything_v2.dpt import DepthAnythingV2
    net = DepthAnythingV2(**DA2_CONFIGS[encoder])
    # The first residual unit is never called at the top fusion level. Neither
    # source graph exports its four unused parameters.
    net.depth_head.scratch.refinenet4.resConfUnit1 = torch.nn.Identity()
    model = onnx.load(path)
    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    renames = {}
    if version == 1:
        for node in model.graph.node:
            match = re.fullmatch(
                r"/(blocks\.\d+/(?:attn/(?:qkv|proj)|mlp/fc[12]))/MatMul",
                node.name)
            if match:
                renames[node.input[1]] = "pretrained." + match[1].replace(
                    "/", ".") + ".weight"
        positional = [
            name for name, array in arrays.items()
            if name.startswith("onnx::Reshape_") and array.ndim == 3
        ]
        if len(positional) != 1:
            raise ValueError(
                f"Expected one patch position embedding: {positional}")
        class_position = next(
            node.input[0]
            for node in model.graph.node
            if node.name == "/Concat_6" and node.op_type == "Concat")
        if class_position in arrays:
            class_embedding = arrays[class_position]
        else:
            alias = next(node for node in model.graph.node
                         if class_position in node.output)
            if alias.op_type != "Identity" or list(
                    alias.input) != ["pretrained.cls_token"]:
                raise ValueError("Unexpected V1 class position alias")
            class_embedding = arrays["pretrained.cls_token"]
        if class_embedding.shape != arrays["pretrained.cls_token"].shape:
            raise ValueError("Unexpected V1 class position shape")
        renames[positional[0]] = "pretrained.pos_embed"
        net.pretrained.interpolate_offset = 0.0
    state, mapping = {}, []
    for name, array in arrays.items():
        if version == 1 and name == class_position:
            mapping.append(
                dict(source=name,
                     target="pretrained.pos_embed",
                     operation="class position prefix",
                     shape=list(array.shape),
                     sha256=hashlib.sha256(array.tobytes()).hexdigest()))
            continue
        target = renames.get(name, name)
        operation = "identity"
        if name in renames:
            if target == "pretrained.pos_embed":
                array = np.concatenate([class_embedding, array], axis=1)
                operation = "prepend source class position: " + class_position
            else:
                array = array.T
                operation = "transpose"
        if target in state:
            raise ValueError(f"Duplicate parameter: {target}")
        state[target] = torch.from_numpy(np.array(array, copy=True))
        mapping.append(
            dict(source=name,
                 target=target,
                 operation=operation,
                 shape=list(array.shape),
                 sha256=hashlib.sha256(array.tobytes()).hexdigest()))
    incompatible = net.load_state_dict(state, strict=False)
    if set(incompatible.missing_keys) != {"pretrained.mask_token"
                                         } or incompatible.unexpected_keys:
        raise ValueError(f"Incomplete parameter recovery: {incompatible}")
    net.eval()
    return net, mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=list(INTERMEDIATE_IDX))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-depth", type=float, default=0.0)
    ap.add_argument(
        "--onnx-version",
        type=int,
        choices=(1, 2),
        help="Offline recovery from a pinned X-AnyLabeling V1/V2 export")
    ap.add_argument("--sha256", help="Required source digest for ONNX recovery")
    a = ap.parse_args()
    if a.onnx_version:
        if not a.sha256 or a.max_depth:
            ap.error(
                "ONNX recovery requires --sha256 and a relative-depth source")
        digest = hashlib.sha256()
        with open(a.ckpt, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        digest = digest.hexdigest()
        if digest != a.sha256:
            ap.error("Source SHA-256 mismatch")
        net, mapping = load_onnx_checkpoint(a.ckpt, a.encoder, a.onnx_version)
        layers = (list(
            range(net.pretrained.n_blocks - 4, net.pretrained.n_blocks))
                  if a.onnx_version == 1 else INTERMEDIATE_IDX[a.encoder])
        result = write_da2_gguf(net,
                                a.encoder,
                                a.output,
                                a.name or os.path.basename(a.ckpt),
                                out_layers=layers,
                                resize_mode="fixed_cubic",
                                source_sha256=digest)
        with open(a.output + ".conversion.json", "w") as stream:
            json.dump(dict(source_sha256=digest,
                           source_version=a.onnx_version,
                           out_layers=layers,
                           mapping=mapping,
                           **result),
                      stream,
                      indent=2)
            stream.write("\n")
    else:
        from scripts.da2_reference import load_da2_model
        net = load_da2_model(a.encoder, a.ckpt, a.max_depth)
        write_da2_gguf(net, a.encoder, a.output, a.name or
                       os.path.basename(a.ckpt), a.max_depth)


if __name__ == "__main__":
    main()
