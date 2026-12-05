#!/usr/bin/env python3
"""Run the pinned official Florence-2 model and export typed reference results.

Use the reference environment's transformers 4.41.2. All source modules and
checkpoint inputs are verified before importing model code. The model executes
on CPU with float32 weights; this is framework truth, independent of AICore.
"""

import argparse
import ast
import importlib
import json
from pathlib import Path
import sys
import types

from digest_utils import sha256_file as sha256

SOURCE_REVISION = "4a12a2b54b7016a48a22037fbd62da90cd566f2a"
SOURCE_DIGESTS = {
    "configuration_florence2.py":
        "653bafddc9651eaff1583a16db4a2bb27d33ec7d541dfab7201aaa4ecaa1cfbf",
    "modeling_florence2.py":
        "5bb7aa72c6ba62e96e1bbae6bc1aaf7b4e8e28cdfc62e670de3d5b67eeab1fdf",
    "processing_florence2.py":
        "4bd7158536cbf1c7891fc8efd94437d79fd09f07f539c7398fab8a885d7d8bca",
    "config.json":
        "fa081841369aa9c6e42faf5c52368d673b561e2c5f8fa03d1256e7408cb4130e",
    "preprocessor_config.json":
        "2f5921bbc53c7cc04251e1027b45b1cec726276be6db23d1bb40641bfbe2cf29",
    "generation_config.json":
        "30e9865458ecc8ee931eeeb43f44f1d169c5ab95be39e0072142a7a6b8f31990",
    "tokenizer.json":
        "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "model.safetensors":
        "8b4e610c952eef90a836c56cda0f398a672a3a6ca7b4d96b0e09a86dee42e2c3",
}


def pack_captures(upstream, captures, output):
    """Package verified, independently generated captures outside the source tree."""
    task_file = upstream / "anylabeling/services/auto_labeling/florence2.py"
    if sha256(task_file) != (
            "6d32a03181250ef8b21ae6641df07e8ff409e41419233ff10101aa29d898dd89"):
        raise ValueError("upstream Florence task source SHA-256 mismatch")
    tree = ast.parse(task_file.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "Florence2")
    tasks = ast.literal_eval(
        next(node.value
             for node in owner.body
             if isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id == "TASK_MAPPING"
                 for target in node.targets)))
    bundle = {
        "schema": 1,
        "upstream_revision": "52017c623014d5c8f23bce90761d9f1df9a8a9e1",
        "capture":
            ("run_florence2_reference.py; unchanged original remote code; "
             "CPU float32, Pillow 13.0.0, PyTorch 2.6.0+cu118; "
             "1024 new tokens and three beams"),
        "cases": {},
    }
    images = (
        ("bus",
         "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63",
         [13, 238, 783, 714]),
        ("car",
         "4f9bbcd75efafa99b0d00d97243e75d4fee941ecedd0ebb0e032b5a7aff25fbe",
         [30, 150, 600, 400]),
    )
    for directory, (image, image_sha, region) in zip(captures, images):
        for name, task in tasks.items():
            path = directory / (name + "-official.json")
            reference = json.loads(path.read_text(encoding="utf-8"))
            expected = dict(task=task,
                            image_sha256=image_sha,
                            source_revision=SOURCE_REVISION,
                            source_files=SOURCE_DIGESTS,
                            device="cpu",
                            dtype="float32",
                            max_new_tokens=1024,
                            num_beams=3,
                            torch="2.6.0+cu118")
            if any(
                    reference.get(key) != value
                    for key, value in expected.items()):
                raise ValueError("reference capture identity mismatch: " +
                                 str(path))
            bundle["cases"][image + "-" + name] = {
                "request": {
                    "task":
                        task,
                    "text":
                        image if name in ("cap_to_pg", "refer_exp_seg",
                                          "ovd") else "",
                    "region":
                        region if name in ("region_to_cat", "region_to_desc",
                                           "region_to_seg") else [],
                },
                "capture_sha256": sha256(path),
                "reference": reference,
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps({
            "path": str(output),
            "sha256": sha256(output),
            "cases": len(bundle["cases"])
        }))


def prediction(value):
    result = {"text": value if isinstance(value, str) else "", "regions": []}
    if isinstance(value, str):
        return result
    boxes = value.get("quad_boxes", value.get("bboxes", []))
    labels = value.get("bboxes_labels", value.get("labels", []))
    for group, (coordinates, label) in enumerate(zip(boxes, labels)):
        result["regions"].append({
            "geometry": 3 if "quad_boxes" in value else 1,
            "group": group,
            "label": label,
            "points": list(map(list, zip(coordinates[::2], coordinates[1::2]))),
        })
    labels = value.get("polygons_labels", value.get("labels", []))
    for group, (components,
                label) in enumerate(zip(value.get("polygons", []), labels)):
        for coordinates in components:
            result["regions"].append({
                "geometry":
                    2,
                "group":
                    group,
                "label":
                    label,
                "points":
                    list(map(list, zip(coordinates[::2], coordinates[1::2]))),
            })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--pack-captures",
        nargs=2,
        type=Path,
        metavar=("BUS_DIR", "CAR_DIR"),
        help="Package existing CPU captures into an external golden bundle")
    parser.add_argument(
        "--upstream",
        type=Path,
        help="Pinned X-AnyLabeling-GGML checkout for --pack-captures")
    parser.add_argument("--task", default="<CAPTION>")
    parser.add_argument("--text", default="")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--beams", type=int, default=3)
    parser.add_argument("--region", nargs=4, type=float)
    args = parser.parse_args()
    if args.pack_captures:
        if not args.upstream:
            parser.error("--pack-captures requires --upstream")
        pack_captures(args.upstream, args.pack_captures, args.output)
        return
    if not args.source or not args.image:
        parser.error("reference inference requires --source and --image")
    import torch
    from PIL import Image
    from transformers import BartTokenizerFast, CLIPImageProcessor

    for name, expected in SOURCE_DIGESTS.items():
        if sha256(args.source / name) != expected:
            raise ValueError("reference source SHA-256 mismatch: " + name)
    package = types.ModuleType("florence2_verified_reference")
    package.__path__ = [str(args.source.resolve())]
    sys.modules[package.__name__] = package
    configuration = importlib.import_module(package.__name__ +
                                            ".configuration_florence2")
    modeling = importlib.import_module(package.__name__ + ".modeling_florence2")
    processing = importlib.import_module(package.__name__ +
                                         ".processing_florence2")
    torch.set_num_threads(4)
    config = configuration.Florence2Config.from_pretrained(
        str(args.source), local_files_only=True)
    model = modeling.Florence2ForConditionalGeneration.from_pretrained(
        str(args.source),
        config=config,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True).eval()
    processor = processing.Florence2Processor(
        CLIPImageProcessor.from_pretrained(str(args.source),
                                           local_files_only=True),
        BartTokenizerFast(tokenizer_file=str(args.source / "tokenizer.json")))
    image = Image.open(args.image).convert("RGB")
    text = args.text
    if args.region:
        if text:
            raise ValueError("region and text are mutually exclusive")
        text = "".join(f"<loc_{int(value * 999 / size)}>"
                       for value, size in zip(args.region, image.size * 2))
    inputs = processor(text=args.task + text, images=image, return_tensors="pt")
    with torch.inference_mode():
        generated = model.generate(input_ids=inputs["input_ids"],
                                   pixel_values=inputs["pixel_values"],
                                   max_new_tokens=args.max_new_tokens,
                                   do_sample=False,
                                   num_beams=args.beams)
    raw = processor.batch_decode(generated, skip_special_tokens=False)[0]
    result = prediction(
        processor.post_process_generation(raw,
                                          task=args.task,
                                          image_size=image.size)[args.task])
    result.update({
        "raw_text": raw,
        "tokens": generated[0].tolist(),
        "task": args.task,
        "input_ids": inputs["input_ids"][0].tolist(),
        "image_sha256": sha256(args.image),
        "source_revision": SOURCE_REVISION,
        "source_files": SOURCE_DIGESTS,
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": "float32",
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.beams,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
