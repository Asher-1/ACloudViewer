#!/usr/bin/env python3
"""Run pinned upstream OpenVision/CountGD on CPU, including visual exemplars.

The model, transforms, keyword selection and box postprocessing are unmodified
upstream code. The original extension is built without CUDA; the model's own
CPU grid_sample path performs deformable attention. No production dependency
on Python, PyTorch or ONNX is introduced by this reference-only program.
"""

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import types
from typing import List

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
from torch.utils.cpp_extension import load

from digest_utils import sha256_file as sha256

REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"
CHECKPOINT_SHA256 = "c1bab864b17db345b4c6e3aaabb5765bc2c0a90d0bc8defb5e664a74a50aa126"
TREE_SHA256 = "280c86b4f9244332368d5ec2b1f28aa69d4a90f4bf1f265a3934ee9514d33062"
ADAPTER_SHA256 = "16930a1bc02dcf4344a330796dad889d3ecbf46c43e5273594aa0ec61875cee4"
TOKENIZER_SHA256 = "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--text", default="person . bus . car")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--box-threshold", default=0.3, type=float)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--exemplar",
                        action="append",
                        default=[],
                        help="Source-image x1,y1,x2,y2")
    args = parser.parse_args()
    if transformers.__version__ != "4.41.2":
        raise ValueError(
            "the pinned CountGD reference requires transformers 4.41.2")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    source = args.source / "anylabeling/services/auto_labeling"
    visual = source / "visualgd"
    files = sorted(path for path in visual.rglob("*")
                   if path.suffix in (".py", ".h", ".cpp", ".cuh", ".cu"))
    inventory = "".join(
        str(path.relative_to(visual)) + ":" + sha256(path) + "\n"
        for path in files)
    if hashlib.sha256(inventory.encode()).hexdigest() != TREE_SHA256:
        raise ValueError("upstream CountGD source tree SHA-256 mismatch")
    adapter = source / "open_vision.py"
    tokenizer_path = source / "configs/bert/bert_base_uncased_tokenizer.json"
    if sha256(adapter) != ADAPTER_SHA256 or sha256(
            tokenizer_path) != TOKENIZER_SHA256:
        raise ValueError(
            "upstream OpenVision adapter/tokenizer SHA-256 mismatch")
    if sha256(args.model) != CHECKPOINT_SHA256:
        raise ValueError("CountGD checkpoint SHA-256 mismatch")
    torch.set_num_threads(args.threads)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    extension_dir = args.work_dir / "extension"
    extension_dir.mkdir(exist_ok=True)
    os.environ["MAX_JOBS"] = "1"
    extension = load(name="MultiScaleDeformableAttention",
                     sources=[str(visual / "model/ops/src/vision.cpp")],
                     extra_cflags=["-O0", "-g0"],
                     with_cuda=False,
                     build_directory=str(extension_dir),
                     verbose=False)
    sys.modules["MultiScaleDeformableAttention"] = extension
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(args.model,
                                map_location="cpu",
                                weights_only=True)
    state = checkpoint["model"]
    # The checkpoint owns every BERT weight. The standard base architecture
    # supplies configuration only and performs no model/network download.
    bert_dir = args.work_dir / "bert"
    language = BertModel(BertConfig())
    language.load_state_dict(
        {
            key.removeprefix("bert."): value
            for key, value in state.items()
            if key.startswith("bert.")
        },
        strict=True)
    language.save_pretrained(bert_dir)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path),
                                        unk_token="[UNK]",
                                        sep_token="[SEP]",
                                        pad_token="[PAD]",
                                        cls_token="[CLS]",
                                        mask_token="[MASK]")
    tokenizer.save_pretrained(bert_dir)
    del language
    package = types.ModuleType("openvision_reference")
    package.__path__ = [str(visual)]
    sys.modules[package.__name__] = package
    module = importlib.import_module("openvision_reference.model.groundingdino")
    transforms = importlib.import_module(
        "openvision_reference.datasets.transforms")
    config = {}
    for node in ast.parse((visual / "config/cfg_fsc147.py").read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            config[node.targets[0].id] = ast.literal_eval(node.value)
    config.update(device="cpu", text_encoder_type=str(bert_dir.resolve()))
    options = argparse.Namespace(**config)
    net = module.GroundingDINO(
        module.build_backbone(options),
        module.build_transformer(options),
        num_queries=options.num_queries,
        aux_loss=options.aux_loss,
        iter_update=True,
        query_dim=4,
        num_feature_levels=4,
        nheads=8,
        dec_pred_bbox_embed_share=True,
        two_stage_type="standard",
        two_stage_bbox_embed_share=False,
        two_stage_class_embed_share=False,
        num_patterns=0,
        dn_number=0,
        dn_box_noise_scale=options.dn_box_noise_scale,
        dn_label_noise_ratio=options.dn_label_noise_ratio,
        dn_labelbook_size=91,
        text_encoder_type=str(bert_dir.resolve()),
        sub_sentence_present=True,
        max_text_len=256)
    loaded = net.load_state_dict(state, strict=False)
    if loaded.missing_keys or len(loaded.unexpected_keys) != 38 or any(
            not key.startswith("feature_map_encoder.")
            for key in loaded.unexpected_keys):
        raise ValueError("checkpoint/model key mismatch: " + str(loaded))
    net.eval()
    del state, checkpoint
    tree = ast.parse(adapter.read_text(encoding="utf-8"))
    original = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OpenVision")
    methods = {
        "build_transforms", "get_visual_prompt", "get_boxes", "rescale_boxes",
        "get_ind_to_filter"
    }
    original.bases = []
    original.decorator_list = []
    original.body = [
        node for node in original.body
        if isinstance(node, ast.FunctionDef) and node.name in methods
    ]
    namespace = dict(
        np=np,
        torch=torch,
        Image=Image,
        List=List,
        T=transforms,
        nested_tensor_from_tensor_list=module.nested_tensor_from_tensor_list)
    exec(
        compile(ast.Module(body=[original], type_ignores=[]), str(adapter),
                "exec"), namespace)
    owner = namespace["OpenVision"]()
    owner.net, owner.device = net, "cpu"
    owner.transform = owner.build_transforms()
    owner.keywords, owner.box_threshold = args.keywords, args.box_threshold
    owner.marks = []
    for value in args.exemplar:
        box = [float(number) for number in value.split(",")]
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("invalid exemplar: " + value)
        owner.marks.append(dict(type="rectangle", data=box, label=1))
    image = Image.open(args.image).convert("RGB")
    observed = {}

    def outputs(_, inputs, result):
        observed.update(result)

    net.register_forward_hook(outputs)
    with torch.inference_mode():
        boxes = owner.get_boxes(np.asarray(image), args.text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = args.output.with_suffix(".npz")
    pixels, _ = owner.transform(image, None)
    np.savez(arrays,
             pixels=pixels.numpy(),
             boxes=observed["pred_boxes"].numpy(),
             logits=observed["pred_logits"].numpy())
    raw = {}
    for name in ("boxes", "logits"):
        values = observed["pred_" + name].numpy()
        path = args.output.with_suffix("." + name + ".f32")
        values.astype("<f4").tofile(path)
        raw[name] = dict(path=path.name,
                         shape=list(values.shape),
                         sha256=sha256(path))
    report = dict(
        raw=raw,
        upstream_revision=REVISION,
        source_tree_sha256=TREE_SHA256,
        adapter_sha256=ADAPTER_SHA256,
        model_sha256=CHECKPOINT_SHA256,
        image_sha256=sha256(args.image),
        provider="torch-cpu",
        torch_version=torch.__version__,
        text=args.text,
        keywords=args.keywords,
        exemplars=owner.marks,
        box_threshold=args.box_threshold,
        original_token_ids=observed["token"][0].ids,
        original_word_ids=observed["token"][0].word_ids,
        detections=[
            dict(label="AUTOLABEL_OBJECT", box=box.tolist()) for box in boxes
        ],
        arrays=dict(path=arrays.name, sha256=sha256(arrays)),
        unused_checkpoint_keys=loaded.unexpected_keys)
    args.output.write_text(json.dumps(report, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
