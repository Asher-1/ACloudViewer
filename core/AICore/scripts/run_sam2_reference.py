#!/usr/bin/env python3
"""Run pinned X-AnyLabeling SAM image, AMG or camera-video references on CPU.

The original encoder, decoder and prompt processing run unchanged. Only the
session factory sets an explicit CPU provider and bounded reference threads.
Raw encoder inputs, decoder outputs and source-resolution masks are retained.
Video uses the original camera predictor and upstream prompt/tracking methods;
PyTorch and ONNX Runtime are offline references, never product inference paths.
"""

import argparse
import ast
from copy import deepcopy
import gc
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image

from digest_utils import sha256_file as sha256

REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"
SOURCE = "anylabeling/services/auto_labeling/__base__/sam2.py"
SOURCE_SHA256 = "1598de1aad9c4dddba497d04b6c668ee951ff0e1552b2d6f9c85aeb43f89d325"
SAM2_STANDALONE_SOURCE = "anylabeling/services/auto_labeling/segment_anything_2.py"
SAM2_STANDALONE_SHA256 = "bb9ed6f53b7435c5354abcd5abdd5d2c55f3cc33bf77fea687bac49e537c316b"
PIPELINE_SOURCE = "anylabeling/services/auto_labeling/grounding_sam2.py"
PIPELINE_SHA256 = "4e8a2e009d1580920292f0a96049bb575f795e1153458580bb1b1bee63b1a4f2"
SAM_HQ_SOURCE = "anylabeling/services/auto_labeling/grounding_sam.py"
SAM_HQ_SOURCE_SHA256 = "7dd0ba6eba4fb6afd36a4242c9d5c3c96cbdac78dd9da21ce3619afd73088b37"
SAM_HQ_ENCODER_SHA256 = "ffcdd1134e4078b30649a976a4ded694ffb13600bd390b8ac84f363e8d4591d8"
SAM_HQ_DECODER_SHA256 = "77a3697b68d5ce4ae9a76218cff7cbc73aab5f8b01ea570ef8eb6b4380f3e1ac"
SAM_HQ_STANDALONE_SOURCE = "anylabeling/services/auto_labeling/sam_hq.py"
SAM_HQ_STANDALONE_SHA256 = "5f9ebc99e1af3b2e8b9ce0832e5405b51080da775737b521c665463cbd200b0f"
SAM_SOURCE = "anylabeling/services/auto_labeling/sam_onnx.py"
SAM_SOURCE_SHA256 = "3b179cbcdd2ffd0d8f3f2171aa8f63ff1c53df31360fbde4a27f34d633a6730a"
SAM_BASE_SOURCE = "anylabeling/services/auto_labeling/__base__/sam.py"
SAM_BASE_SHA256 = "5d6d98fd45fd240d6febc25cd405254f1737911fabc3c5035bb03a9d9871190f"
YOLO_SAM_CONFIG = "anylabeling/configs/auto_labeling/yolov5s_mobile_sam_vit_h.yaml"
YOLO_SAM_CONFIG_SHA256 = "73835da932ddff532e21018d3a22d313db0955c43f982e510e04f073dd9f74cd"
SAM_SOURCE_VARIANTS = {
    "vit-b":
        ("04591a344ef042b4519ca98c6084ad14df8795d6d48be8d58e37966f47536aac",
         "a49fff08496bc18faebd46e9268d483535feec50306c906a56a70ecf05ae4ac8"),
    "vit-b-quant":
        ("453b38c37763a0f615b9073c18da6d685fddae5734f81590933b8dc069a36d2e",
         "40b02c2f694bb87b8360bb04ad8aaa84eab9673f4092b4911e0513890812b42e"),
    "vit-l":
        ("2f74af6001586a13ab1a855f5db512b710a94504d00be1e3f858da9537c467d9",
         "1a81769535ccf1d8f45f28018d84a4e7b3aa99d64468aa3cf6941af6dcee6f5e"),
    "vit-l-quant":
        ("8194c6e5a9d338014e5312f65e4b1ee9aa36f82c31357b26c74e44e029fc7037",
         "c46fb524ef20d5c5eac95f79a883a089d2f7057ad44186fc2496cde934e2cc33"),
    "vit-h-quant":
        ("57a266917631ba12f1c9b7040af9e5bc0c8d346119899d936a5c28798984f5f9",
         "4865d73355fca9b8a87a1d52f3b49163b158bc7c0c19b4e85762a771d4b38c3f"),
    "mobile":
        ("2961df55d9092ef6a804796b02a744923797772893fa3de2ad5d9fa26685fd21",
         "22cf85e35d14182f4b4712364264c06b22edbef63f065189586f080ef4e2f325"),
}
VIDEO_SOURCE = "anylabeling/services/auto_labeling/segment_anything_2_video.py"
VIDEO_SOURCE_SHA256 = "b20e4dbbc95114f4c8a6271a9fb301bf881101891851f44a8aee517a880cd069"
VIDEO_IMAGE_SOURCE = "anylabeling/views/labeling/utils/opencv.py"
VIDEO_IMAGE_SHA256 = "d632115f7d25b0fdc8d1a972cecac66f94c9933f471c6133632c81756a2d41f1"
CAMERA_REVISION = "9238368a6db458f2e693bd10919f9827a09240cf"
CAMERA_SOURCE_SHA256 = "f5bd7fcbc950eae47d8811e80e56fe3efad2aa9dcf2d144c107496077be48232"


def run_video_reference(args, prompt):
    """Capture one confirmed object, including the source's empty seed frame."""
    if not all((args.source, args.predictor_source, args.checkpoint,
                args.checkpoint_sha256, args.video_frame, prompt)):
        raise ValueError("video requires source, predictor-source, checkpoint, "
                         "checkpoint-sha256, video-frame and a point or box")
    if (args.crop or args.pack_captures or args.detector_reference or
            args.text or args.keywords or args.exemplar):
        raise ValueError("camera video does not accept detector/crop requests")
    source = args.source / VIDEO_SOURCE
    image_source = args.source / VIDEO_IMAGE_SOURCE
    if sha256(source) != VIDEO_SOURCE_SHA256:
        raise ValueError("the pinned upstream video adapter changed")
    if sha256(image_source) != VIDEO_IMAGE_SHA256:
        raise ValueError("the pinned upstream image decoder changed")
    frames = [args.image, *args.video_frame]
    if any(path.suffix.lower() not in (".jpg", ".jpeg") for path in frames):
        raise ValueError("the pinned video source accepts JPEG only")
    files = {
        str(path.relative_to(args.predictor_source)): sha256(path)
        for folder in ("sam2", "sam2_configs")
        for path in (args.predictor_source / folder).rglob("*")
        if path.is_file() and path.suffix in (".py", ".yaml")
    }
    closure = hashlib.sha256("".join(
        name + " " + digest + "\n"
        for name, digest in sorted(files.items())).encode()).hexdigest()
    if closure != CAMERA_SOURCE_SHA256:
        raise ValueError("the pinned camera predictor source closure changed")
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("video checkpoint SHA-256 mismatch")
    if "sam2" in sys.modules:
        raise ValueError("video reference requires a fresh predictor process")
    sys.path.insert(0, str(args.predictor_source.resolve()))
    import torch
    from sam2.build_sam import build_sam2_camera_predictor

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(args.threads)
    suffix = dict(tiny="t", small="s", **{"base-plus": "b+"}, large="l")
    config = "sam2_hiera_" + suffix[args.variant] + ".yaml"
    predictor = build_sam2_camera_predictor(config,
                                            str(args.checkpoint),
                                            device="cpu",
                                            apply_postprocessing=False)
    owner = next(node for node in ast.parse(source.read_text()).body
                 if isinstance(node, ast.ClassDef) and
                 node.name == "SegmentAnything2Video")
    methods = [
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in (
            "marks_to_prompts", "set_auto_labeling_prompt", "video_process")
    ]
    image_decoder = next(
        node for node in ast.parse(image_source.read_text()).body
        if isinstance(node, ast.FunctionDef) and
        node.name == "qt_img_to_rgb_cv_img")
    namespace = dict(np=np, cv2=cv2, os=os, logger=logging.getLogger(__name__))
    exec(
        compile(ast.Module(body=[image_decoder], type_ignores=[]),
                str(image_source), "exec"), namespace)
    exec(
        compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"),
        namespace)
    context = SimpleNamespace(video_predictor=predictor,
                              marks=prompt,
                              prompts=[],
                              labels=["AUTOLABEL_OBJECT"],
                              group_ids=[1],
                              is_first_init=True,
                              replace=True,
                              marks_to_prompts=None,
                              post_process=lambda mask, index: [])
    context.marks_to_prompts = lambda: namespace["marks_to_prompts"](context)
    namespace["set_auto_labeling_prompt"](context)
    observed = {}

    def capture(ids, logits):
        observed.update(object_ids=list(ids),
                        logits=logits.detach().cpu().numpy().copy())

    add_prompt, track = predictor.add_new_prompt, predictor.track

    def capture_prompt(**kwargs):
        result = add_prompt(**kwargs)
        capture(result[1], result[2])
        return result

    def capture_track(image):
        result = track(image)
        capture(*result)
        return result

    predictor.add_new_prompt, predictor.track = capture_prompt, capture_track
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status="INCOMPLETE",
                  family="sam2-video",
                  upstream_revision=REVISION,
                  source_sha256=VIDEO_SOURCE_SHA256,
                  image_decoder_sha256=VIDEO_IMAGE_SHA256,
                  predictor_revision=CAMERA_REVISION,
                  predictor_source_sha256=closure,
                  checkpoint_sha256=args.checkpoint_sha256,
                  config=config,
                  backend="cpu",
                  threads=args.threads,
                  torch_version=torch.__version__,
                  opencv_version=cv2.__version__,
                  prompt=prompt,
                  scope="Single confirmed object; raw masks, no shape export",
                  frames=[])
    with torch.inference_mode():
        for index, path in enumerate(frames):
            digest = sha256(path)
            pixels = namespace["qt_img_to_rgb_cv_img"](None, str(path))
            observed.clear()
            shapes, replace = namespace["video_process"](context, pixels,
                                                         str(path))
            logits = observed["logits"]
            if (logits.shape != (1, 1, *pixels.shape[:2]) or
                    not np.isfinite(logits).all() or shapes):
                raise ValueError("invalid original video mask capture")
            arrays = args.output.with_suffix(f".frame_{index}.npz")
            np.savez(arrays,
                     pixels=pixels,
                     logits=logits,
                     mask=(logits > 0).astype(np.uint8))
            if sha256(path) != digest:
                raise ValueError(
                    "video reference input changed during inference")
            report["frames"].append(
                dict(index=index,
                     image_sha256=digest,
                     object_ids=observed["object_ids"],
                     replace=replace,
                     seed_frame=index == 0,
                     arrays=dict(path=arrays.name, sha256=sha256(arrays))))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["status"] = "CAPTURE_COMPLETE_PENDING_CANDIDATE_COMPARISON"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def pack_video_capture(args, prompt):
    """Repack pinned CPU arrays losslessly for the public C ABI video probe."""
    box = len(prompt) == 1 and prompt[0]["type"] == "rectangle"
    points = bool(prompt) and all(
        mark["type"] == "point" and len(mark["data"]) == 2 and
        np.isfinite(mark["data"]).all() and mark["label"] in (0, 1)
        for mark in prompt)
    if (len(args.pack_captures) != 1 or not args.checkpoint_sha256 or
            not args.candidate_model_sha256 or not (box or points)):
        raise ValueError("video packing requires one capture, checkpoint and "
                         "candidate digests, and one box or labeled points")
    for digest in (args.checkpoint_sha256, args.candidate_model_sha256):
        if len(digest) != 64 or any(
                c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid video binding SHA-256")
    source = args.pack_captures[0]
    capture = json.loads(source.read_text())
    suffix = dict(tiny="t", small="s", **{"base-plus": "b+"}, large="l")
    expected = dict(status="CAPTURE_COMPLETE_PENDING_CANDIDATE_COMPARISON",
                    family="sam2-video",
                    upstream_revision=REVISION,
                    source_sha256=VIDEO_SOURCE_SHA256,
                    image_decoder_sha256=VIDEO_IMAGE_SHA256,
                    predictor_revision=CAMERA_REVISION,
                    predictor_source_sha256=CAMERA_SOURCE_SHA256,
                    checkpoint_sha256=args.checkpoint_sha256,
                    config="sam2_hiera_" + suffix[args.variant] + ".yaml",
                    backend="cpu",
                    prompt=prompt)
    if any(capture.get(key) != value for key, value in expected.items()):
        raise ValueError("incompatible original camera capture")
    frames = capture["frames"]
    if len(frames) < 2 or frames[0]["image_sha256"] != sha256(args.image):
        raise ValueError("missing camera propagation frames or wrong seed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images = args.output.parent / "frames"
    images.mkdir(exist_ok=True)
    report = dict(schema="aicore.sam2.camera-source.v1",
                  model_sha256=args.candidate_model_sha256,
                  checkpoint_sha256=args.checkpoint_sha256,
                  **({
                      "prompt_box": prompt[0]["data"]
                  } if box else {
                      "prompt_points":
                          [mark["data"] + [mark["label"]] for mark in prompt]
                  }),
                  provenance=expected,
                  source_capture_sha256=sha256(source),
                  frames=[])
    for index, frame in enumerate(frames):
        name = Path(frame["arrays"]["path"])
        if (name.name != str(name) or frame["index"] != index or
                frame["object_ids"] != [1] or
                frame["replace"] is not (index != 0) or
                frame["seed_frame"] is not (index == 0)):
            raise ValueError("invalid camera capture array path, frame order "
                             "or source object identity")
        arrays = source.parent / name
        if sha256(arrays) != frame["arrays"]["sha256"]:
            raise ValueError("camera capture array SHA-256 mismatch")
        with np.load(arrays, allow_pickle=False) as values:
            pixels = values["pixels"]
            mask = values["mask"].reshape(pixels.shape[:2])
            if (pixels.dtype != np.uint8 or pixels.ndim != 3 or
                    pixels.shape[2] != 3 or
                    not np.isin(mask, [0, 1]).all() or not np.array_equal(
                        mask, (values["logits"] > 0).reshape(mask.shape))):
                raise ValueError("invalid original camera pixels or mask")
            pixels_digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            image = images / f"camera-{index:02}.png"
            if not image.exists():
                Image.fromarray(pixels).save(image)
            restored = np.asarray(Image.open(image).convert("RGB"))
            if not np.array_equal(restored, pixels):
                raise ValueError("lossless camera pixel repacking failed")
            binary = (mask.reshape(-1) * 255).astype(np.uint8)
        edges = np.flatnonzero(binary[1:] != binary[:-1]) + 1
        runs = np.diff(np.r_[0, edges, binary.size]).tolist()
        if binary[0]:
            runs.insert(0, 0)
        report["frames"].append(
            dict(image=str(image.relative_to(args.output.parent)),
                 file_sha256=sha256(image),
                 pixels_sha256=pixels_digest,
                 width=int(pixels.shape[1]),
                 height=int(pixels.shape[0]),
                 mask_rle=runs,
                 mask_sha256=hashlib.sha256(binary.tobytes()).hexdigest(),
                 source_arrays_sha256=frame["arrays"]["sha256"],
                 source_image_sha256=frame["image_sha256"],
                 source_object_ids=frame["object_ids"],
                 source_replace=frame["replace"]))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def reference_digests(args):
    if args.family == "sam":
        if args.variant not in SAM_SOURCE_VARIANTS:
            raise ValueError("original SAM requires a pinned source variant")
        if args.sam_adapter == "yolov5" and args.variant != "mobile":
            raise ValueError("the pinned YOLOv5-SAM adapter requires MobileSAM")
        source = SAM_BASE_SHA256 if args.sam_adapter == "yolov5" else SAM_SOURCE_SHA256
        return (source, *SAM_SOURCE_VARIANTS[args.variant])
    if args.family == "sam-hq":
        if bool(args.encoder_sha256) != bool(args.decoder_sha256):
            raise ValueError("both SAM-HQ source digests must be provided")
        digests = (args.encoder_sha256 or
                   SAM_HQ_ENCODER_SHA256, args.decoder_sha256 or
                   SAM_HQ_DECODER_SHA256)
        if any(
                len(value) != 64 or any(c not in "0123456789abcdef"
                                        for c in value)
                for value in digests):
            raise ValueError("invalid SAM-HQ source SHA-256")
        source = (SAM_HQ_STANDALONE_SHA256 if args.sam_hq_adapter
                  == "standalone" else SAM_HQ_SOURCE_SHA256)
        return (source, *digests)
    catalog = Path(__file__).resolve().parents[1] / "data/sample_assets.json"
    assets = {
        asset["id"]: asset
        for asset in json.loads(catalog.read_text())["assets"]
    }
    prefix = "sam2-" + args.variant + "-source-"
    return (SOURCE_SHA256, assets[prefix + "encoder"]["sha256"],
            assets[prefix + "decoder"]["sha256"])


def pack_captures(args, prompt):
    """Package authenticated source captures without rerunning inference."""
    if args.family == "sam" and (args.crop or args.detector_reference):
        raise ValueError(
            "standalone original SAM has no detector or SAM2 crop mode")
    sam_hq = args.family == "sam-hq"
    source_digest, encoder_digest, decoder_digest = reference_digests(args)
    if sam_hq and args.crop:
        raise ValueError("the pinned SAM-HQ pipeline has no SAM2 crop mode")
    exemplars = [
        dict(type="rectangle", data=box, label=1) for box in args.exemplar
    ]
    detector = None
    if args.detector_reference:
        if sam_hq and args.sam_hq_adapter == "standalone":
            raise ValueError("standalone SAM-HQ does not consume a detector")
        if (not args.detector_reference_sha256 or sha256(
                args.detector_reference) != args.detector_reference_sha256):
            raise ValueError("detector reference SHA-256 mismatch")
        detector = json.loads(args.detector_reference.read_text())
        if (detector["upstream_revision"] != REVISION or
                detector["image_sha256"] != sha256(args.image)):
            raise ValueError("incompatible detector source reference")
        if sam_hq and detector.get(
                "pipeline_source_digest") != SAM_HQ_SOURCE_SHA256:
            raise ValueError("incompatible original GroundingSAM detector")
    if detector:
        caption = args.text.strip().lower()
        if not caption.endswith("."):
            caption += "."
        if (prompt or args.crop or
                detector.get("caption", caption) != caption or
                detector.get("text", args.text) != args.text or
                detector.get("keywords", "") != args.keywords or
                detector.get("exemplars", []) != exemplars or
                detector["box_threshold"] != args.box_threshold or
                detector.get("text_threshold",
                             args.text_threshold) != args.text_threshold):
            raise ValueError("detector reference request mismatch")
    elif args.text or args.keywords or exemplars:
        raise ValueError("conditioned requests require a detector reference")
    detections = detector["detections"] if detector else [None]
    if len(args.pack_captures) != len(detections):
        raise ValueError("one source mask capture is required per detection")
    segments, provenance = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, (path,
                detection) in enumerate(zip(args.pack_captures, detections)):
        capture = json.loads(path.read_text())
        expected_prompt = ([
            dict(type="rectangle", data=detection["box"], label=1)
        ] if detection else prompt)
        if (capture["upstream_revision"] != REVISION or
                capture.get("family", "sam2") != args.family or
                capture.get("crop", False) != args.crop or
                capture["source_sha256"] != source_digest or
                capture["encoder_sha256"] != encoder_digest or
                capture["decoder_sha256"] != decoder_digest or
                capture["image_sha256"] != sha256(args.image) or
                capture["prompt"] != expected_prompt):
            raise ValueError("incompatible segmenter source capture: " +
                             str(path))
        if args.family == "sam" and args.sam_adapter == "yolov5":
            if (capture.get("sam_input_height") != 682 or
                    capture.get("config_sha256") != YOLO_SAM_CONFIG_SHA256):
                raise ValueError("incompatible YOLOv5-SAM canvas or config")
        if args.crop and (capture["pipeline_sha256"] != PIPELINE_SHA256 or
                          capture["crop_padding"] != args.crop_padding):
            raise ValueError("source crop pipeline or padding mismatch")
        arrays = path.parent / capture["arrays"]["path"]
        if sha256(arrays) != capture["arrays"]["sha256"]:
            raise ValueError("source capture array SHA-256 mismatch")
        with np.load(arrays) as values:
            mask = values["mask"]
            if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
                raise ValueError(
                    "source mask must be binary and two-dimensional")
            mask = mask.astype(np.uint8)
        if int(mask.sum()) != capture["foreground_pixels"]:
            raise ValueError("source foreground count mismatch")
        mask_path = args.output.with_suffix(f".mask_{index}.u8")
        mask_path.write_bytes(mask.tobytes())
        score = float(
            np.asarray(
                capture["scores"]).reshape(-1)[capture["selected_index"]])
        if not np.isfinite(score):
            raise ValueError("source mask score is not finite")
        if detection:
            segment = dict(detection)
        else:
            y, x = np.nonzero(mask)
            box = [int(x.min()),
                   int(y.min()),
                   int(x.max()),
                   int(y.max())] if x.size else [0] * 4
            segment = dict(label="AUTOLABEL_OBJECT", score=1., box=box)
        segment.update(mask_score=score,
                       mask=dict(path=mask_path.name,
                                 width=mask.shape[1],
                                 height=mask.shape[0],
                                 sha256=sha256(mask_path)))
        segments.append(segment)
        provenance.append(
            dict(capture=path.name,
                 sha256=sha256(path),
                 arrays_sha256=sha256(arrays)))
    report = dict(
        upstream_revision=REVISION,
        image_sha256=sha256(args.image),
        request=dict(
            text=args.text,
            keywords=args.keywords,
            exemplars=args.exemplar,
            positive=[
                m["data"]
                for m in prompt
                if m["type"] == "point" and m["label"] == 1
            ],
            negative=[
                m["data"]
                for m in prompt
                if m["type"] == "point" and m["label"] == 0
            ],
            box=next((m["data"] for m in prompt if m["type"] == "rectangle"),
                     []),
            crop=args.crop,
            crop_padding=args.crop_padding),
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        segments=segments,
        captures=provenance)
    if detector:
        report["detector_capture_sha256"] = sha256(args.detector_reference)
    if args.family == "sam" and args.sam_adapter == "yolov5":
        report.update(sam_input_height=682,
                      config_sha256=YOLO_SAM_CONFIG_SHA256)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def run_amg_reference(args, module, model, pixels):
    """Capture the official score/NMS order for the native AMG probe."""
    adapter = args.source / SAM2_STANDALONE_SOURCE
    if sha256(adapter) != SAM2_STANDALONE_SHA256:
        raise ValueError("the pinned standalone SAM2 adapter changed")
    digest = args.candidate_model_sha256 or ""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("AMG requires a candidate-model-sha256 binding")
    if not 1 <= args.amg_points_per_side <= 46340:
        raise ValueError("invalid AMG grid size")
    if args.amg_points_per_batch < 1:
        raise ValueError("AMG points per batch must be positive")
    generator = module.AutomaticMaskGeneration(
        points_per_side=args.amg_points_per_side,
        points_per_batch=args.amg_points_per_batch,
        min_mask_region_area=100)
    embedding = model.encode(pixels)
    scores, nms_trace = [], []
    nms = generator._box_nms

    def capture_nms(boxes, values, threshold, should_stop=None):
        keep = nms(boxes, values, threshold, should_stop)
        nms_trace.append((np.asarray(values), np.asarray(keep, dtype=np.int64)))
        return keep

    def decode(points):
        logits, quality = model.predict_masks_batch(
            embedding, points, points_per_batch=generator.points_per_batch)
        scores.extend(quality.ravel().tolist())
        return logits, quality

    generator._box_nms = capture_nms
    height, width = pixels.shape[:2]
    masks = [
        generator.rle_to_mask(mask)
        for mask in generator.generate(decode, (height, width))
    ]
    ordered_scores = (nms_trace[0][0][nms_trace[0][1]]
                      if nms_trace else np.array([]))
    if len(nms_trace) > 1:
        ordered_scores = ordered_scores[nms_trace[1][1]]
    if not masks or len(masks) != len(ordered_scores):
        raise ValueError("invalid official AMG mask/score capture")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays,
                        masks=np.asarray(masks, dtype=np.uint8),
                        scores=scores,
                        final_scores=ordered_scores)
    records = []
    for mask, score in zip(masks, ordered_scores):
        flat = mask.ravel() != 0
        cuts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1], True])
        runs = np.diff(cuts).tolist()
        if flat[0]:
            runs.insert(0, 0)
        records.append(dict(rle=runs, score=float(score)))
    method = (
        "Frozen official ONNX adapter and AutomaticMaskGeneration.generate; "
        "row-major boolean RLE, masks in official score/NMS order. Official "
        f"decoding uses {generator.points_per_batch} points per batch.")
    report = dict(schema="aicore.sam2.amg-source.v1",
                  source_revision=REVISION,
                  source_file_sha256=SOURCE_SHA256,
                  adapter_file_sha256=SAM2_STANDALONE_SHA256,
                  source_arrays_sha256=sha256(arrays),
                  reference_points_per_batch=generator.points_per_batch,
                  model_sha256=digest,
                  encoder_sha256=sha256(args.encoder),
                  decoder_sha256=sha256(args.decoder),
                  image_sha256=sha256(args.image),
                  pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                  width=width,
                  height=height,
                  options=dict(
                      points_per_side=generator.points_per_side,
                      pred_iou_threshold=generator.pred_iou_thresh,
                      stability_threshold=generator.stability_score_thresh,
                      stability_offset=generator.stability_score_offset,
                      box_nms_threshold=generator.box_nms_thresh,
                      mask_threshold=generator.mask_threshold,
                      min_region_area=generator.min_mask_region_area),
                  reference_method=method,
                  masks=records)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family",
                        choices=("sam2", "sam-hq", "sam2-video", "sam",
                                 "sam2-amg"),
                        default="sam2")
    parser.add_argument("--variant",
                        choices=("tiny", "small", "base-plus", "large", "vit-b",
                                 "vit-b-quant", "vit-l", "vit-l-quant",
                                 "vit-h-quant", "mobile"),
                        default="large")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--predictor-source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--encoder-sha256")
    parser.add_argument("--decoder-sha256")
    parser.add_argument("--sam-hq-adapter",
                        choices=("grounding", "standalone"),
                        default="grounding")
    parser.add_argument("--sam-adapter", choices=("standalone", "yolov5"),
                        default="standalone")
    parser.add_argument(
        "--candidate-model-sha256",
        help="Bind a packed camera or AMG source capture to one GGUF")
    parser.add_argument("--amg-points-per-side", type=int, default=32)
    parser.add_argument("--amg-points-per-batch", type=int, default=64)
    parser.add_argument("--video-frame", type=Path, action="append", default=[])
    parser.add_argument("--pack-captures", nargs="+", type=Path)
    parser.add_argument("--detector-reference", type=Path)
    parser.add_argument("--detector-reference-sha256")
    parser.add_argument("--text", default="")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--exemplar", action="append", default=[])
    parser.add_argument("--box-threshold", type=float, default=.3)
    parser.add_argument("--text-threshold", type=float, default=.25)
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--crop-padding", type=float, default=.2)
    parser.add_argument(
        "--point",
        action="append",
        default=[],
        help="Source-image x,y,label (0 background, 1 foreground)")
    parser.add_argument("--box",
                        action="append",
                        default=[],
                        help="Source-image x1,y1,x2,y2")
    args = parser.parse_args()
    if args.sam_adapter != "standalone" and args.family != "sam":
        parser.error("--sam-adapter yolov5 requires --family sam")
    prompt = []
    for value in args.point:
        point = [float(number) for number in value.split(",")]
        if len(point) != 3 or not np.isfinite(point).all() or point[2] not in (
                0, 1):
            raise ValueError("invalid point: " + value)
        prompt.append(dict(type="point", data=point[:2], label=int(point[2])))
    for value in args.box:
        box = [float(number) for number in value.split(",")]
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("invalid box: " + value)
        prompt.append(dict(type="rectangle", data=box, label=1))
    args.exemplar = [[float(number)
                      for number in value.split(",")]
                     for value in args.exemplar]
    if any(
            len(box) != 4 or not np.isfinite(box).all()
            for box in args.exemplar):
        raise ValueError("invalid visual exemplar")
    if not 1 <= args.threads <= 6:
        parser.error("reference threads must be between one and six")
    if args.family == "sam2-amg" and (prompt or args.crop or args.pack_captures
                                      or args.detector_reference or args.text or
                                      args.keywords or args.exemplar):
        parser.error("AMG does not accept point/box/crop/detector requests")
    if args.family == "sam2-video":
        if args.pack_captures:
            pack_video_capture(args, prompt)
        else:
            run_video_reference(args, prompt)
        return
    if args.pack_captures:
        pack_captures(args, prompt)
        return
    if args.text or args.keywords or args.exemplar or args.detector_reference:
        parser.error("detector conditioning is only used with --pack-captures")
    if not all((args.source, args.encoder, args.decoder)):
        parser.error(
            "--source, --encoder and --decoder are required for inference")
    if args.threads < 1 or PIL.__version__ != "13.0.0":
        raise ValueError("positive threads and Pillow 13.0.0 are required")
    sam_hq = args.family == "sam-hq"
    sam_image = sam_hq or args.family == "sam"
    if sam_image and args.crop:
        raise ValueError(
            "the pinned SAM/SAM-HQ adapters have no SAM2 crop mode")
    source_name = ((SAM_BASE_SOURCE if args.sam_adapter == "yolov5" else
                    SAM_SOURCE) if args.family == "sam" else
                   (SAM_HQ_STANDALONE_SOURCE if args.sam_hq_adapter ==
                    "standalone" else SAM_HQ_SOURCE) if sam_hq else SOURCE)
    source_digest, encoder_digest, decoder_digest = reference_digests(args)
    for path, expected in ((args.source / source_name, source_digest),
                           (args.encoder, encoder_digest), (args.decoder,
                                                            decoder_digest)):
        if sha256(path) != expected:
            raise ValueError("reference SHA-256 mismatch: " + str(path))
    sessions = []
    observed = {}

    def cpu_session(path, device="cpu", **unused):
        if device != "cpu":
            raise ValueError("this reference is CPU-only")
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(path,
                                       sess_options=options,
                                       providers=["CPUExecutionProvider"])
        sessions.append(session)
        if sam_image:

            def capture(names, inputs):
                outputs = session.run(names, inputs)
                if "point_coords" in inputs:
                    observed.update(logits=outputs[2],
                                    scores=outputs[1],
                                    decoder_masks=outputs[0],
                                    point_coords=inputs["point_coords"],
                                    point_labels=inputs["point_labels"])
                else:
                    observed["pixels"] = inputs[session.get_inputs()[0].name]
                return outputs

            return SimpleNamespace(run=capture, get_inputs=session.get_inputs)
        return session

    if sam_image:
        source_path = args.source / source_name
        source = ast.parse(source_path.read_text(encoding="utf-8"))
        owner = next(node for node in source.body
                     if isinstance(node, ast.ClassDef) and
                     node.name == "SegmentAnythingONNX")
        namespace = dict(
            np=np,
            cv2=cv2,
            gc=gc,
            deepcopy=deepcopy,
            onnxruntime=SimpleNamespace(
                get_available_providers=lambda: ["CPUExecutionProvider"],
                SessionOptions=ort.SessionOptions,
                InferenceSession=cpu_session))
        exec(
            compile(ast.Module(body=[owner], type_ignores=[]), str(source_path),
                    "exec"), namespace)
        if args.family == "sam" and args.sam_adapter == "yolov5":
            import yaml

            config_path = args.source / YOLO_SAM_CONFIG
            if sha256(config_path) != YOLO_SAM_CONFIG_SHA256:
                raise ValueError("the pinned YOLOv5-SAM config changed")
            config = yaml.safe_load(config_path.read_text())

            def engine(path):
                session = cpu_session(str(path))

                def infer(blob, inputs=None, extract=True):
                    values = session.run(None, inputs if inputs is not None else
                                         {session.get_inputs()[0].name: blob})
                    return values[0] if extract else values

                return SimpleNamespace(get_ort_inference=infer)

            model = namespace["SegmentAnythingONNX"](
                engine(args.encoder), engine(args.decoder), config["target_size"],
                (config["max_height"], config["max_width"]))
        else:
            model = namespace["SegmentAnythingONNX"](str(args.encoder),
                                                     str(args.decoder))
    else:
        specification = importlib.util.spec_from_file_location(
            "sam2_upstream_reference", args.source / source_name)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        module._create_session = cpu_session
        model = module.SegmentAnything2ONNX(str(args.encoder),
                                            str(args.decoder), "cpu")
    pixels = np.asarray(Image.open(args.image).convert("RGB"))
    if args.family == "sam2-amg":
        run_amg_reference(args, module, model, pixels)
        return
    if not prompt:
        raise ValueError("at least one point or box is required")
    if not sam_image:
        forward = model.decoder.forward_decoder

        def capture(inputs):
            outputs = forward(inputs)
            observed.update(logits=outputs[0],
                            scores=outputs[1],
                            point_coords=inputs[3],
                            point_labels=inputs[4])
            return outputs

        model.decoder.forward_decoder = capture
    if args.crop:
        if not args.box or not np.isfinite(
                args.crop_padding) or args.crop_padding < 0:
            raise ValueError("cropping requires a box and nonnegative padding")
        source_path = args.source / PIPELINE_SOURCE
        if sha256(source_path) != PIPELINE_SHA256:
            raise ValueError("reference SHA-256 mismatch: " + str(source_path))
        source = ast.parse(source_path.read_text(encoding="utf-8"))
        owner = next(
            node for node in source.body
            if isinstance(node, ast.ClassDef) and node.name == "GroundingSAM2")
        method = next(node for node in owner.body
                      if isinstance(node, ast.FunctionDef) and
                      node.name == "predict_shapes")
        namespace = dict(np=np,
                         cv2=cv2,
                         logger=logging.getLogger(__name__),
                         traceback=traceback,
                         qt_img_to_rgb_cv_img=lambda image, path: pixels,
                         AutoLabelingResult=lambda shapes, replace: shapes)
        # Execute the original crop/prompt/restoration method unchanged. The
        # adapters replace only Qt image transport, the cache and shape export.
        exec(
            compile(ast.Module(body=[method], type_ignores=[]),
                    str(source_path), "exec"), namespace)
        encoded = {}
        encode = model.encode

        def capture_encode(image):
            value = encode(image)
            encoded.update(pixels=image, embedding=value)
            return value

        restored = {}

        def capture_mask(mask, **unused):
            restored["mask"] = mask.copy()
            return []

        model.encode = capture_encode
        cache = {}
        context = SimpleNamespace(model=model,
                                  image_embedding_cache=SimpleNamespace(
                                      get=cache.get, put=cache.__setitem__),
                                  stop_inference=False,
                                  cropping_mode=True,
                                  padding_ratio=args.crop_padding,
                                  marks=prompt,
                                  post_process=capture_mask)
        namespace["predict_shapes"](context, object(), str(args.image), None)
        if "mask" not in restored:
            raise ValueError("upstream cropping did not return a mask")
        masks = restored["mask"]
        binary = (masks > 0).astype(np.uint8)
        embedding = encoded["embedding"]
        prepared_pixels = encoded["pixels"]
    else:
        embedding = model.encode(pixels)
        if sam_hq and args.sam_hq_adapter == "grounding":
            points, labels = [], []
            for mark in prompt:
                if mark["type"] == "point":
                    points.append(mark["data"])
                    labels.append(mark["label"])
                else:
                    points.extend((mark["data"][:2], mark["data"][2:]))
                    labels.extend((2, 3))
            masks = model.predict_masks(embedding, np.asarray(points),
                                        np.asarray(labels))
        else:
            masks = model.predict_masks(embedding, prompt)
        binary = (masks[0, 0] > 0).astype(np.uint8)
        prepared_pixels = pixels
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = args.output.with_suffix(".npz")
    np.savez(arrays,
             pixels=observed.pop("pixels")
             if sam_image else model.encoder.prepare_input(prepared_pixels),
             **embedding,
             **observed,
             full_logits=masks,
             mask=binary)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    contours = [
        cv2.approxPolyDP(contour, .001 * cv2.arcLength(contour, True), True)
        for contour in contours
    ]
    mask_path = args.output.with_suffix(".mask.u8")
    mask_path.write_bytes(binary.tobytes())
    report = dict(family=args.family,
                  upstream_revision=REVISION,
                  source_sha256=source_digest,
                  pipeline_sha256=PIPELINE_SHA256 if args.crop else None,
                  crop=args.crop,
                  crop_padding=args.crop_padding if args.crop else None,
                  encoder_sha256=encoder_digest,
                  decoder_sha256=decoder_digest,
                  image_sha256=sha256(args.image),
                  prompt=prompt,
                  providers=[session.get_providers() for session in sessions],
                  threads=args.threads,
                  onnxruntime_version=ort.__version__,
                  pillow_version=PIL.__version__,
                  opencv_version=cv2.__version__,
                  scores=observed["scores"].tolist(),
                  selected_index=int(np.argmax(observed["scores"])),
                  foreground_pixels=int(binary.sum()),
                  contours=[contour[:, 0].tolist() for contour in contours],
                  arrays=dict(path=arrays.name, sha256=sha256(arrays)))
    report["mask"] = dict(path=mask_path.name,
                          width=binary.shape[1],
                          height=binary.shape[0],
                          sha256=sha256(mask_path))
    if args.family == "sam" and args.sam_adapter == "yolov5":
        report.update(sam_input_height=model.input_size[0],
                      config_sha256=YOLO_SAM_CONFIG_SHA256)
    args.output.write_text(json.dumps(report, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
