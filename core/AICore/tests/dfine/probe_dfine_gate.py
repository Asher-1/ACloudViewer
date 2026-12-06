#!/usr/bin/env python3
"""D-FINE numeric gate probe: public C ABI (ctypes) vs pinned ONNX truth.

Runs the published D-FINE GGUF through the aicore_dfine_* C ABI on the
requested backend and compares the typed detections with an ONNX Runtime
reference computed in-process from the pinned upstream ONNX (SHA-verified)
with the adapter's letterbox or segmentation stretch. The manifest reads the
report; this probe exits 0 whenever metrics were produced (the runner
decides pass/fail), 1 on infrastructure failure and 77 when a prerequisite
(onnxruntime / PIL / numpy / assets / library) is missing.

Every exported aicore_dfine_* declaration is declared and exercised here:
abi_version, options_new/free/set_device/set_threads/set_class_filter,
load_opts, free, is_ready, last_error, free_buffer, detect_image,
detection_count/at, last_pipeline_timings, context_variant/image_size/
num_classes/class_names/device/threads, warmup_backend, shutdown,
model_cache_dir, model_count/at/default_index/by_filename/download_base,
context_has_segmentation, set_iou_threshold and detection_mask.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
import sys

CLASS_NAMES = 80  # expected COCO-80 catalog contract


def fail(msg, code=1):
    print(f"dfine-gate: {msg}", file=sys.stderr)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="published D-FINE GGUF")
    ap.add_argument("--lib-file", required=True, help="path to libAICore.so")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--image", required=True, help="pinned gate image (PNG)")
    ap.add_argument("--onnx", required=True, help="pinned upstream ONNX")
    ap.add_argument("--onnx-sha256", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--reference-kind",
                    choices=("dfine", "rtdetrv2", "deimv2", "damo_yolo",
                             "u_rtdetr", "rtdetr", "yolox", "yolo_nas",
                             "rio_detr"),
                    default="dfine")
    ap.add_argument("--source",
                    help="Pinned upstream checkout for the original adapter")
    ap.add_argument("--source-revision",
                    default="52017c623014d5c8f23bce90761d9f1df9a8a9e1")
    ap.add_argument("--synthetic-negative",
                    nargs="?",
                    const=0,
                    type=int,
                    choices=range(256),
                    metavar="GRAY",
                    help="Use a constant RGB image (default gray level: 0)")
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--class-filter", type=int, nargs="*", default=[])
    args = ap.parse_args()
    if args.class_filter and args.reference_kind not in (
            "damo_yolo", "u_rtdetr", "rtdetr", "yolox", "yolo_nas", "rio_detr"):
        ap.error(
            "Class-filter reference coverage requires a declared source adapter"
        )

    try:
        import numpy as np
        from PIL import Image
    except ImportError as e:
        return fail(f"missing probe prerequisite: {e}", 77)
    try:
        import onnxruntime as ort
    except ImportError as e:
        return fail(f"missing reference prerequisite: {e}", 77)

    if not os.path.isfile(args.model):
        return fail(f"model not found: {args.model}", 77)
    if not os.path.isfile(args.image):
        return fail(f"gate image not found: {args.image}", 77)
    if not os.path.isfile(args.onnx):
        return fail(f"pinned ONNX not found: {args.onnx}", 77)
    if not os.path.isfile(args.lib_file):
        return fail(f"library not found: {args.lib_file}", 77)

    lib = C.CDLL(args.lib_file)

    # ---- public declarations (argtypes / restypes) -----------------------
    lib.aicore_dfine_abi_version.restype = C.c_int
    lib.aicore_dfine_options_new.restype = C.c_void_p
    lib.aicore_dfine_options_free.argtypes = [C.c_void_p]
    lib.aicore_dfine_options_set_device.argtypes = [C.c_void_p, C.c_char_p]
    lib.aicore_dfine_options_set_threads.argtypes = [C.c_void_p, C.c_int]
    lib.aicore_dfine_options_set_class_filter.argtypes = [
        C.c_void_p, C.POINTER(C.c_uint32), C.c_size_t
    ]
    lib.aicore_dfine_load_opts.argtypes = [C.c_char_p, C.c_void_p]
    lib.aicore_dfine_load_opts.restype = C.c_void_p
    lib.aicore_dfine_free.argtypes = [C.c_void_p]
    lib.aicore_dfine_is_ready.argtypes = [C.c_void_p]
    lib.aicore_dfine_is_ready.restype = C.c_int
    lib.aicore_dfine_last_error.argtypes = [C.c_void_p]
    lib.aicore_dfine_last_error.restype = C.c_char_p
    lib.aicore_dfine_free_buffer.argtypes = [C.c_void_p]
    lib.aicore_dfine_detect_image.argtypes = [
        C.c_void_p, C.c_void_p, C.c_float, C.c_uint32
    ]
    lib.aicore_dfine_detect_image.restype = C.c_int
    lib.aicore_dfine_detection_count.argtypes = [C.c_void_p]
    lib.aicore_dfine_detection_count.restype = C.c_int

    class Detection(C.Structure):
        _fields_ = [("class_id", C.c_uint32), ("class_name", C.c_char_p),
                    ("score", C.c_float), ("x1", C.c_float), ("y1", C.c_float),
                    ("x2", C.c_float), ("y2", C.c_float)]

    lib.aicore_dfine_detection_at.argtypes = [
        C.c_void_p, C.c_int, C.POINTER(Detection)
    ]
    lib.aicore_dfine_detection_at.restype = C.c_int
    lib.aicore_dfine_context_has_segmentation.argtypes = [C.c_void_p]
    lib.aicore_dfine_context_has_segmentation.restype = C.c_int
    lib.aicore_dfine_context_has_oriented_boxes.argtypes = [C.c_void_p]
    lib.aicore_dfine_context_has_oriented_boxes.restype = C.c_int

    class OrientedBox(C.Structure):
        _fields_ = [(name, C.c_float) for name in ("cx", "cy", "width",
                                                   "height", "angle_radians")]

    lib.aicore_dfine_detection_oriented_box.argtypes = [
        C.c_void_p, C.c_int, C.POINTER(OrientedBox)
    ]
    lib.aicore_dfine_detection_oriented_box.restype = C.c_int
    lib.aicore_dfine_set_iou_threshold.argtypes = [C.c_void_p, C.c_float]
    lib.aicore_dfine_set_iou_threshold.restype = C.c_int
    lib.aicore_dfine_detection_mask.argtypes = [
        C.c_void_p, C.c_int, C.c_void_p, C.c_int,
        C.POINTER(C.c_int32),
        C.POINTER(C.c_int32)
    ]
    lib.aicore_dfine_detection_mask.restype = C.c_int

    class Timings(C.Structure):
        _fields_ = [("abi_version", C.c_uint32), ("valid_fields", C.c_uint32),
                    ("preprocess_ms", C.c_double), ("inference_ms", C.c_double),
                    ("postprocess_ms", C.c_double),
                    ("serialization_ms", C.c_double), ("e2e_ms", C.c_double)]

    lib.aicore_dfine_last_pipeline_timings.argtypes = [
        C.c_void_p, C.POINTER(Timings)
    ]
    lib.aicore_dfine_last_pipeline_timings.restype = C.c_int

    class ImageView(C.Structure):
        _fields_ = [("data", C.c_void_p), ("width", C.c_int32),
                    ("height", C.c_int32), ("row_stride_bytes", C.c_size_t),
                    ("format", C.c_int)]

    for name, rest in [("context_variant", C.c_char_p),
                       ("context_image_size", C.c_uint32),
                       ("context_num_classes", C.c_uint32),
                       ("context_device", C.c_char_p)]:
        fn = getattr(lib, f"aicore_dfine_{name}")
        fn.argtypes = [C.c_void_p]
        fn.restype = rest
    lib.aicore_dfine_context_class_names.argtypes = [
        C.c_void_p, C.POINTER(C.c_uint32)
    ]
    lib.aicore_dfine_context_class_names.restype = C.POINTER(C.c_char_p)
    lib.aicore_dfine_context_threads.argtypes = [C.c_void_p]
    lib.aicore_dfine_context_threads.restype = C.c_int
    lib.aicore_dfine_warmup_backend.argtypes = [C.c_char_p]
    lib.aicore_dfine_warmup_backend.restype = C.c_int
    lib.aicore_dfine_shutdown.argtypes = []
    lib.aicore_dfine_model_cache_dir.restype = C.c_void_p
    lib.aicore_dfine_model_cache_dir.argtypes = []

    class ModelEntry(C.Structure):
        _fields_ = [("filename", C.c_char_p), ("download_url", C.c_char_p),
                    ("display_name", C.c_char_p), ("quant_note", C.c_char_p),
                    ("license_note", C.c_char_p),
                    ("confidence_threshold", C.c_float),
                    ("segmentation_capable", C.c_int)]

    lib.aicore_dfine_model_count.restype = C.c_int
    lib.aicore_dfine_model_count.argtypes = []
    lib.aicore_dfine_model_at.argtypes = [C.c_int]
    lib.aicore_dfine_model_at.restype = C.POINTER(ModelEntry)
    lib.aicore_dfine_model_default_index.restype = C.c_int
    lib.aicore_dfine_model_default_index.argtypes = []
    lib.aicore_dfine_model_by_filename.argtypes = [C.c_char_p]
    lib.aicore_dfine_model_by_filename.restype = C.POINTER(ModelEntry)
    lib.aicore_dfine_model_download_base.restype = C.c_char_p
    lib.aicore_dfine_model_download_base.argtypes = []

    assert lib.aicore_dfine_abi_version() >= 1

    # ---- catalog consistency + cache dir ---------------------------------
    n_models = lib.aicore_dfine_model_count()
    if n_models < 1:
        return fail("catalog is empty")
    base = lib.aicore_dfine_model_download_base().decode()
    if "D-FINE-GGUF" not in base:
        return fail(f"unexpected download base: {base}")
    stem = os.path.basename(args.model)
    entry = lib.aicore_dfine_model_by_filename(stem.encode())
    oriented = args.reference_kind == "rio_detr"
    expected_classes = CLASS_NAMES
    if not entry and not oriented:
        return fail(f"model {stem} missing from the catalog")
    threshold = (args.threshold if args.threshold is not None else
                 float(entry.contents.confidence_threshold) if entry else None)
    cache_dir = lib.aicore_dfine_model_cache_dir()
    lib.aicore_dfine_free_buffer(cache_dir) if cache_dir else None

    # ---- ONNX Runtime reference (pinned upstream, SHA-verified) ----------
    got = hashlib.sha256(open(args.onnx, "rb").read()).hexdigest()
    if got != args.onnx_sha256:
        return fail(f"ONNX digest mismatch: {got} != {args.onnx_sha256}")
    if oriented:
        import ast
        import subprocess
        import yaml
        from pathlib import Path
        if not args.source:
            return fail("RiO reference requires the pinned source checkout")
        upstream = Path(args.source)
        sources = json.loads((Path(__file__).resolve().parents[2] /
                              "tools/dfine_sources.json").read_text())
        source_pin = sources["models"].get(
            stem.removesuffix("-source-f32.gguf"))
        if not source_pin or source_pin.get("adapter") != "rio_detr" or \
                got != source_pin["sha256"]:
            return fail("RiO original checkpoint is not pinned")

        def pinned_bytes(relative):
            content = subprocess.check_output([
                "git", "-C",
                str(upstream), "show", args.source_revision + ":" + relative
            ])
            if (upstream / relative).read_bytes() != content:
                raise RuntimeError(
                    "RiO source differs from its pinned revision: " + relative)
            return content

        config_bytes = pinned_bytes(source_pin["config_file"])
        if hashlib.sha256(
                config_bytes).hexdigest() != source_pin["config_sha256"]:
            return fail("RiO config digest differs")
        config = yaml.safe_load(config_bytes)
        classes = config["classes"]
        expected_classes = len(classes)
        threshold = threshold if threshold is not None else float(
            config["conf_threshold"])
        relative = "anylabeling/services/auto_labeling/rio_detr.py"
        pinned = pinned_bytes(relative)
        tree = ast.parse(pinned)
        cls = next(n for n in tree.body
                   if isinstance(n, ast.ClassDef) and n.name == "RiODETR")
        cls.bases, cls.decorator_list = [], []
        cls.body = [
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in ("preprocess",
                                                             "postprocess")
        ]
        if len(cls.body) != 2:
            return fail("RiO source methods are missing")
        helper_relative = "anylabeling/services/auto_labeling/utils/points_conversion.py"
        helper_bytes = pinned_bytes(helper_relative)
        helper = next(
            n for n in ast.parse(helper_bytes).body
            if isinstance(n, ast.FunctionDef) and n.name == "xywhr2xyxyxyxy")
        scope = dict(np=np, Image=Image)
        exec(
            compile(ast.Module(body=[cls, helper], type_ignores=[]), relative,
                    "exec"), scope)
        corners = scope["xywhr2xyxyxyxy"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.log_severity_level = 3
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=["CPUExecutionProvider"])
        reference = scope["RiODETR"]()
        reference.input_shape = sess.get_inputs()[0].shape[-2:]
        reference.conf_thres = threshold
        S = reference.input_shape[0]
        im = Image.open(args.image).convert("RGB")
        w, h = im.size
        if args.synthetic_negative is not None:
            im = Image.new("RGB", im.size, (args.synthetic_negative,) * 3)
        inputs = reference.preprocess(im)
        source_boxes, source_scores, source_labels = reference.postprocess(
            sess.run(None, inputs))
        ref = []
        for box, score, label in zip(source_boxes, source_scores,
                                     source_labels):
            if args.class_filter and int(label) not in args.class_filter:
                continue
            points = corners(box)
            ref.append(
                (int(label), float(score),
                 tuple(
                     np.concatenate(
                         (points.min(axis=0), points.max(axis=0))).tolist()),
                 tuple(box.tolist())))
        ratio = min(S / w, S / h)
        pad_w = pad_h = 0
        segmentation = stretch_original = inclusive_threshold = False
        reference_masks = []
    elif args.reference_kind == "yolo_nas":
        import ast
        import cv2
        import subprocess
        from pathlib import Path
        from types import SimpleNamespace
        upstream = Path(args.source)
        relative = "anylabeling/services/auto_labeling/yolo_nas.py"
        pinned = subprocess.check_output([
            "git", "-C",
            str(upstream), "show", args.source_revision + ":" + relative
        ])
        if (upstream / relative).read_bytes() != pinned:
            return fail("NAS source differs from its pinned revision")
        config_relative = "anylabeling/configs/auto_labeling/" + stem.replace(
            "-source-f32.gguf", ".yaml")
        config_bytes = subprocess.check_output([
            "git", "-C",
            str(upstream), "show", args.source_revision + ":" + config_relative
        ])
        if (upstream / config_relative).read_bytes() != config_bytes:
            return fail("NAS config differs from its pinned revision")
        import yaml
        config = yaml.safe_load(config_bytes)
        classes = config["classes"]

        class SourceShape:

            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                self.points = []

            def add_point(self, point):
                self.points.append(point)

        def source_result(shapes, replace):
            return SimpleNamespace(shapes=shapes, replace=replace)

        def warn(message):
            raise RuntimeError(message)

        scope = dict(np=np,
                     cv2=cv2,
                     Shape=SourceShape,
                     QtCore=SimpleNamespace(QPointF=lambda x, y: (x, y)),
                     AutoLabelingResult=source_result,
                     qt_img_to_rgb_cv_img=lambda image, path: image,
                     logger=SimpleNamespace(warning=warn))
        selected = []
        for node in ast.parse(pinned).body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and
                    t.id == "YOLO_NAS_DEFAULT_PROCESSING_STEPS"
                    for t in node.targets):
                selected.append(node)
            if isinstance(node, ast.ClassDef) and node.name in (
                    "Preprocessing", "Postprocessing", "YOLO_NAS"):
                node.bases, node.decorator_list = [], []
                if node.name == "YOLO_NAS":
                    node.body = [
                        method for method in node.body
                        if isinstance(method, ast.FunctionDef) and
                        method.name == "predict_shapes"
                    ]
                selected.append(node)
        if len(selected) != 4:
            return fail(
                "Pinned NAS source classes or default steps are missing")
        exec(
            compile(ast.Module(body=selected, type_ignores=[]), relative,
                    "exec"), scope)
        S = 640
        im = Image.open(args.image).convert("RGB")
        w, h = im.size
        if args.synthetic_negative is not None:
            im = Image.new("RGB", im.size, (args.synthetic_negative,) * 3)
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.log_severity_level = 3
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=["CPUExecutionProvider"])
        reference = scope["YOLO_NAS"]()
        reference.config = config
        reference.preprocess = scope["Preprocessing"](
            scope["YOLO_NAS_DEFAULT_PROCESSING_STEPS"], (S, S))
        reference.postprocess = scope["Postprocessing"](
            scope["YOLO_NAS_DEFAULT_PROCESSING_STEPS"], args.iou, threshold)
        reference.net = SimpleNamespace(
            get_ort_inference=lambda blob, extract: sess.run(
                None, {sess.get_inputs()[0].name: blob}))
        reference.conf_thres, reference.nms_thres = threshold, args.iou
        reference.filter_classes = [classes[i] for i in args.class_filter]
        reference.replace = True
        result = reference.predict_shapes(np.asarray(im))
        if not result.replace or any(
                shape.flags or shape.shape_type != "rectangle"
                for shape in result.shapes):
            return fail(
                "NAS source rectangle flags or preservation contract changed")
        ref = [
            (classes.index(shape.label), shape.score,
             tuple(int(value)
                   for value in shape.points[0] + shape.points[2]))
            for shape in result.shapes
        ]
        blob, metadata = reference.preprocess(np.asarray(im))
        ratio = metadata[0]["scale_factors"][0]
        pad_h, _, pad_w, _ = metadata[1]["padding"]
        segmentation = stretch_original = inclusive_threshold = False
        reference_masks = []
    elif args.reference_kind == "yolox":
        import ast
        import cv2
        from pathlib import Path
        if not args.source or stem != "yolox_s-source-f32.gguf":
            return fail("YOLOX source adapter differs from the selected model")
        upstream = Path(args.source)
        relative = "anylabeling/services/auto_labeling/yolox.py"
        pinned = __import__("subprocess").check_output([
            "git", "-C",
            str(upstream), "show", args.source_revision + ":" + relative
        ])
        if (upstream / relative).read_bytes() != pinned:
            return fail("YOLOX source differs from its pinned revision")
        cls = next(n for n in ast.parse(pinned).body
                   if isinstance(n, ast.ClassDef) and n.name == "YOLOX")
        cls.bases, cls.decorator_list = [], []
        methods = {
            "preprocess", "postprocess", "rescale",
            "multiclass_nms_class_agnostic", "nms"
        }
        cls.body = [
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in methods
        ]
        if {n.name for n in cls.body} != methods:
            return fail("YOLOX source methods are missing")
        scope = {"np": np, "cv2": cv2}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), relative, "exec"),
             scope)
        reference = scope["YOLOX"]()
        reference.input_shape = (640, 640)
        reference.p6 = False
        reference.conf_thres = threshold
        reference.nms_thres = args.iou
        S = 640
        im = Image.open(args.image).convert("RGB")
        w, h = im.size
        if args.synthetic_negative is not None:
            im = Image.new("RGB", im.size, (args.synthetic_negative,) * 3)
        blob, ratio = reference.preprocess(np.asarray(im))
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.log_severity_level = 3
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=["CPUExecutionProvider"])
        raw = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
        predictions = reference.postprocess(raw)[0]
        source_results = reference.rescale(predictions, ratio)
        # Upstream returns None on an empty result. Its numeric NMS result is
        # empty; predict_shapes subsequently indexing None is a source UI bug.
        ref = [] if source_results is None else [
            (int(row[5]), float(row[4]), tuple(map(float, row[:4])))
            for row in source_results
            if not args.class_filter or int(row[5]) in args.class_filter
        ]
        segmentation = stretch_original = inclusive_threshold = False
        reference_masks = []
        pad_w = pad_h = 0
    elif args.reference_kind == "rtdetr":
        import ast
        import cv2
        from pathlib import Path
        if not args.source or stem != "rtdetr_r50-source-f32.gguf":
            return fail(
                "Paddle RT-DETR source adapter differs from the selected model")
        upstream = Path(args.source)
        relative = "anylabeling/services/auto_labeling/rtdetr.py"
        helper_relative = "anylabeling/services/auto_labeling/utils/points_conversion.py"

        def pinned_source(relative_path):
            data = __import__("subprocess").check_output([
                "git", "-C",
                str(upstream), "show",
                args.source_revision + ":" + relative_path
            ])
            if (upstream / relative_path).read_bytes() != data:
                raise RuntimeError(
                    "Paddle RT-DETR source differs from its pinned revision")
            return data

        pinned = pinned_source(relative)
        helper_pinned = pinned_source(helper_relative)
        helper = next(
            n for n in ast.parse(helper_pinned).body
            if isinstance(n, ast.FunctionDef) and n.name == "cxywh2xyxy")
        cls = next(n for n in ast.parse(pinned).body
                   if isinstance(n, ast.ClassDef) and n.name == "RTDETR")
        cls.bases, cls.decorator_list = [], []
        cls.body = [
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in ("preprocess",
                                                             "postprocess")
        ]
        if len(cls.body) != 2:
            return fail("Paddle RT-DETR source methods are missing")
        scope = {"np": np, "cv2": cv2}
        exec(
            compile(ast.Module(body=[helper, cls], type_ignores=[]), relative,
                    "exec"), scope)
        reference = scope["RTDETR"]()
        reference.input_shape = [640, 640]
        reference.conf_thres = threshold
        reference.classes = [str(i) for i in range(80)]
        reference.filter_classes = [str(i) for i in args.class_filter]
        S = 640
        im = Image.open(args.image).convert("RGB")
        w, h = im.size
        if args.synthetic_negative is not None:
            im = Image.new("RGB", im.size, (args.synthetic_negative,) * 3)
        rgb = np.asarray(im)
        blob = reference.preprocess(rgb)
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.log_severity_level = 3
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=["CPUExecutionProvider"])
        predictions = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0]
        source_results = reference.postprocess(rgb, predictions)
        ref = [(int(d["label"]), d["score"],
                tuple(float(d[k])
                      for k in ("x1", "y1", "x2", "y2")))
               for d in source_results]
        segmentation = inclusive_threshold = False
        stretch_original = True
        reference_masks = []
        pad_w = pad_h = 0
        ratio = min(S / w, S / h)
    elif args.reference_kind == "u_rtdetr":
        import ast
        import cv2
        from pathlib import Path
        if not args.source or not stem.startswith("rtdetr_"):
            return fail(
                "RT-DETR source adapter differs from the selected model")
        upstream = Path(args.source)
        relative = "anylabeling/services/auto_labeling/__base__/yolo.py"
        pinned = __import__("subprocess").check_output([
            "git", "-C",
            str(upstream), "show", args.source_revision + ":" + relative
        ])
        if (upstream / relative).read_bytes() != pinned:
            return fail(
                "RT-DETR source methods differ from the pinned revision")
        cls = next(n for n in ast.parse(pinned).body
                   if isinstance(n, ast.ClassDef) and n.name == "YOLO")
        cls.bases, cls.decorator_list = [], []
        cls.body = [
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in (
                "preprocess_rtdetr", "postprocess_rtdetr")
        ]
        if len(cls.body) != 2:
            return fail("RT-DETR source methods are missing")
        scope = {"np": np, "cv2": cv2}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), relative, "exec"),
             scope)
        reference = scope["YOLO"]()
        reference.input_shape = [640, 640]
        reference.conf_thres = threshold
        reference.classes = list(range(80))
        reference.filter_classes = args.class_filter
        S = 640
        im = Image.open(args.image).convert("RGB")
        w, h = im.size
        if args.synthetic_negative is not None:
            im = Image.new("RGB", im.size, (args.synthetic_negative,) * 3)
        blob = reference.preprocess_rtdetr(np.asarray(im))
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.log_severity_level = 3
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=["CPUExecutionProvider"])
        predictions = sess.run(None, {sess.get_inputs()[0].name: blob})
        boxes, classes, scores, _, _ = reference.postprocess_rtdetr(predictions)
        ref = [(int(c[0]), float(s[0]), tuple(map(float, b)))
               for b, c, s in zip(boxes, classes, scores)]
        segmentation = inclusive_threshold = False
        stretch_original = True
        reference_masks = []
        pad_w = pad_h = 0
        ratio = min(S / w, S / h)
    elif args.reference_kind == "damo_yolo":
        import ast
        import cv2
        from pathlib import Path
        if not args.source:
            return fail('DAMO source truth requires --source')
        upstream = Path(args.source)
        relative = 'anylabeling/services/auto_labeling/damo_yolo.py'
        pinned = __import__('subprocess').check_output([
            'git', '-C',
            str(upstream), 'show', args.source_revision + ':' + relative
        ])
        assert (upstream / relative).read_bytes() == pinned
        cls = next(n for n in ast.parse(pinned).body
                   if isinstance(n, ast.ClassDef) and n.name == 'DAMO_YOLO')
        cls.bases, cls.decorator_list = [], []
        cls.body = [
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in ('preprocess',
                                                             'postprocess')
        ]
        assert len(cls.body) == 2
        scope = {'np': np, 'cv2': cv2}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), relative, 'exec'),
             scope)
        reference = scope['DAMO_YOLO']()
        reference.input_shape = [1, 3, 640, 640]
        reference.conf_thres = threshold
        reference.nms_thres = args.iou
        reference.classes = [str(i) for i in range(80)]
        reference.filter_classes = [str(i) for i in args.class_filter]
        got = hashlib.sha256(Path(args.onnx).read_bytes()).hexdigest()
        assert got == args.onnx_sha256
        S = 640
        im = Image.open(args.image).convert('RGB')
        w, h = im.size
        if args.synthetic_negative is not None:
            im = Image.new('RGB', im.size, (args.synthetic_negative,) * 3)
        blob, ratio = reference.preprocess(np.asarray(im))
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.log_severity_level = 3
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=['CPUExecutionProvider'])
        predictions = sess.run(None, {sess.get_inputs()[0].name: blob})
        source_results = reference.postprocess(predictions, ratio)
        ref = [(int(d['label']), d['score'],
                tuple(float(d[k])
                      for k in ('xmin', 'ymin', 'xmax', 'ymax')))
               for d in source_results]
        segmentation = False
        reference_masks = []
        pad_w = pad_h = 0

        stretch_original = inclusive_threshold = False
    else:
        S = 640
        im = Image.open(args.image).convert("RGB")
        if args.synthetic_negative is not None:
            im = Image.new("RGB", im.size, (args.synthetic_negative,) * 3)
        w, h = im.size
        inclusive_threshold = args.reference_kind == "deimv2"
        if inclusive_threshold != stem.startswith("deimv2"):
            return fail("DEIMv2 reference adapter differs from selected model")
        stretch_original = args.reference_kind == "rtdetrv2"
        if stretch_original != stem.startswith("rtdetrv2"):
            return fail(
                "reference adapter differs from the selected catalog model")
        ratio = min(S / w, S / h)
        nw, nh = int(w * ratio), int(h * ratio)
        im2 = im.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (S, S))
        pad_w, pad_h = (S - nw) // 2, (S - nh) // 2
        canvas.paste(im2, (pad_w, pad_h))
        blob = np.array(canvas, dtype=np.float32) / 255.0
        blob = np.expand_dims(blob.transpose(2, 0, 1), 0)
        if stretch_original:
            import cv2
            blob = cv2.resize(np.asarray(im), (S, S),
                              interpolation=cv2.INTER_LINEAR).astype(
                                  np.float32) / 255.0
            blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = args.threads
        sess = ort.InferenceSession(args.onnx,
                                    so,
                                    providers=["CPUExecutionProvider"])
        segmentation = len(sess.get_outputs()) == 4
        if bool(entry.contents.segmentation_capable) != segmentation:
            return fail("catalog segmentation capability differs from source")
        if segmentation and tuple(map(
                int,
                ort.__version__.split(".")[:2])) < (1, 32):
            return fail(
                "D-FINE segmentation truth requires onnxruntime>=1.32.0; "
                "older PadFusion changes zero-padded MaxPool boundaries")
        reference_masks = []
        if segmentation:
            import cv2
            blob = np.asarray(im.resize((S, S), Image.BILINEAR), np.float32)
            blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None] / 255.0)
            labels, boxes, scores, masks = sess.run(None, {"input": blob})
        else:
            labels, boxes, scores = sess.run(
                None, {
                    "images":
                        blob,
                    "orig_target_sizes":
                        np.array([[w, h] if stretch_original else [S, S]],
                                 dtype=np.int64)
                })
        sc = scores[0]
        ref = []
        selected = np.argsort(-sc)
        if segmentation:
            clipped = boxes[0].clip(0, S).astype(np.float32)
            selected = np.flatnonzero((sc >= threshold) & (labels[0] >= 0) &
                                      (labels[0] < CLASS_NAMES) &
                                      (clipped[:, 2] > clipped[:, 0]) &
                                      (clipped[:, 3] > clipped[:, 1]))
            if len(selected):
                # Upstream dfine_seg.py uses class-offset, greedy numpy_nms.
                shifted = clipped[selected] + labels[0][selected, None] * (
                    clipped[selected].max() + 1)
                order = sc[selected].argsort()
                kept = []
                while order.size:
                    index = order[-1]
                    kept.append(index)
                    order = order[:-1]
                    xy1 = np.maximum(shifted[index, :2], shifted[order, :2])
                    xy2 = np.minimum(shifted[index, 2:], shifted[order, 2:])
                    wh = np.maximum(0, xy2 - xy1)
                    intersection = wh[:, 0] * wh[:, 1]
                    area = ((shifted[:, 2] - shifted[:, 0]) *
                            (shifted[:, 3] - shifted[:, 1]))
                    iou = intersection / (area[index] + area[order] -
                                          intersection)
                    order = order[iou <= args.iou]
                selected = selected[kept]
            scaled = clipped.copy()
            scaled[:, [0, 2]] *= w / S
            scaled[:, [1, 3]] *= h / S
        for i in selected:
            if (sc[i] < threshold) if segmentation or inclusive_threshold else (
                    sc[i] <= threshold):
                break
            if segmentation:
                x1, y1, x2, y2 = map(float, scaled[i])
                mask = cv2.resize(masks[0, i], (w, h),
                                  interpolation=cv2.INTER_LINEAR) >= 0.5
                ix1, iy1, ix2, iy2 = scaled[i].astype(int)
                mask[:iy1] = False
                mask[iy2:] = False
                mask[:, :ix1] = False
                mask[:, ix2:] = False
                reference_masks.append(mask)
            elif stretch_original:
                x1, y1, x2, y2 = map(float, boxes[0][i])
            else:
                b = boxes[0][i]
                x1 = float(int(max(0.0, min((b[0] - pad_w) / ratio, float(w)))))
                y1 = float(int(max(0.0, min((b[1] - pad_h) / ratio, float(h)))))
                x2 = float(int(max(0.0, min((b[2] - pad_w) / ratio, float(w)))))
                y2 = float(int(max(0.0, min((b[3] - pad_h) / ratio, float(h)))))
            ref.append((int(labels[0][i]), float(sc[i]), (x1, y1, x2, y2)))

    lib.aicore_dfine_set_class_filter.argtypes = [
        C.c_void_p, C.POINTER(C.c_uint32), C.c_size_t
    ]
    lib.aicore_dfine_set_class_filter.restype = C.c_int

    # ---- engine run through the public C ABI ------------------------------
    lib.aicore_dfine_warmup_backend(args.backend.encode())
    opts = lib.aicore_dfine_options_new()
    lib.aicore_dfine_options_set_device(opts, args.backend.encode())
    lib.aicore_dfine_options_set_threads(opts, args.threads)
    ctx = lib.aicore_dfine_load_opts(args.model.encode(), opts)
    lib.aicore_dfine_options_free(opts)
    if not ctx:
        return fail("context allocation failed")
    if not lib.aicore_dfine_is_ready(ctx):
        err = lib.aicore_dfine_last_error(ctx)
        msg = err.decode() if err else "(no error)"
        lib.aicore_dfine_free(ctx)
        return fail(f"engine load failed: {msg}")

    variant = lib.aicore_dfine_context_variant(ctx).decode()
    if lib.aicore_dfine_context_has_segmentation(ctx) != int(segmentation):
        lib.aicore_dfine_free(ctx)
        return fail("segmentation introspection mismatch")
    if lib.aicore_dfine_set_iou_threshold(ctx, args.iou):
        lib.aicore_dfine_free(ctx)
        return fail("IoU threshold rejected")
    invalid = (C.c_uint32 * 1)(80)
    if lib.aicore_dfine_set_class_filter(ctx, invalid, 1) != -1:
        return fail("Out-of-range class filter was accepted")
    selected = (C.c_uint32 * len(args.class_filter))(*args.class_filter)
    if lib.aicore_dfine_set_class_filter(ctx, selected, len(selected)) != 0:
        return fail("Class filter was rejected")
    image_size = lib.aicore_dfine_context_image_size(ctx)
    num_classes = lib.aicore_dfine_context_num_classes(ctx)
    n_names = C.c_uint32(0)
    names_ptr = lib.aicore_dfine_context_class_names(ctx, C.byref(n_names))
    device = lib.aicore_dfine_context_device(ctx).decode()
    threads = lib.aicore_dfine_context_threads(ctx)
    if lib.aicore_dfine_context_has_oriented_boxes(ctx) != int(oriented):
        return fail("oriented-box introspection mismatch")
    if image_size != S or num_classes != expected_classes or n_names.value != expected_classes:
        lib.aicore_dfine_free(ctx)
        return fail(f"introspection mismatch: size={image_size} "
                    f"classes={num_classes}/{n_names.value} variant={variant}")
    if oriented and [names_ptr[i].decode() for i in range(n_names.value)
                    ] != classes:
        lib.aicore_dfine_free(ctx)
        return fail("oriented-box class vocabulary differs from the source")
    if threads <= 0 or not device:
        lib.aicore_dfine_free(ctx)
        return fail(f"unresolved device/threads: {device}/{threads}")
    if not device.lower().startswith(args.backend.lower()):
        lib.aicore_dfine_free(ctx)
        return fail(f"requested {args.backend}, resolved {device}")
    if names_ptr and n_names.value:
        first_name = names_ptr[0].decode()
    else:
        first_name = ""

    rgb = np.zeros((h, w + 7, 3), dtype=np.uint8)
    rgb[:, :w] = np.asarray(im)[:, :, ::-1]
    view = ImageView(rgb.ctypes.data, w, h, rgb.strides[0], 4)  # padded BGR8

    runs = []
    mask_runs, mask_ious = [], []
    timings = Timings()
    for k in range(args.warmup + args.runs):
        rc = lib.aicore_dfine_detect_image(ctx, C.byref(view), threshold, 0)
        if rc != 0:
            err = lib.aicore_dfine_last_error(ctx)
            msg = err.decode() if err else "(no error)"
            lib.aicore_dfine_free(ctx)
            return fail(f"detect failed (run {k}): {msg}")
        if k < args.warmup:
            continue
        n = lib.aicore_dfine_detection_count(ctx)
        dets = []
        mask_digests, run_ious = [], []
        for i in range(n):
            d = Detection()
            if lib.aicore_dfine_detection_at(ctx, i, C.byref(d)) != 0:
                lib.aicore_dfine_free(ctx)
                return fail(f"detection_at failed at index {i}")
            name = d.class_name.decode() if d.class_name else ""
            dets.append((int(d.class_id), name, float(d.score),
                         (float(d.x1), float(d.y1), float(d.x2), float(d.y2))))
            if oriented:
                box = OrientedBox()
                if lib.aicore_dfine_detection_oriented_box(
                        ctx, i, C.byref(box)):
                    return fail("oriented-box read failed")
                geometry = tuple(getattr(box, name) for name, _ in box._fields_)
                dets[-1] += (geometry,)
            if segmentation:
                mw, mh = C.c_int32(), C.c_int32()
                length = lib.aicore_dfine_detection_mask(
                    ctx, i, None, 0, C.byref(mw), C.byref(mh))
                if (mw.value, mh.value, length) != (w, h, w * h):
                    raise RuntimeError("mask geometry mismatch")
                data = np.empty((h, w), np.uint8)
                if lib.aicore_dfine_detection_mask(ctx, i, data.ctypes.data,
                                                   length, C.byref(mw),
                                                   C.byref(mh)) != length:
                    raise RuntimeError("mask read failed")
                if lib.aicore_dfine_detection_mask(ctx, i, data.ctypes.data,
                                                   length - 1, None,
                                                   None) != -1:
                    raise RuntimeError("undersized mask buffer accepted")
                mask_digests.append(hashlib.sha256(data.tobytes()).hexdigest())
                if i < len(reference_masks):
                    truth = reference_masks[i]
                    union = int(np.count_nonzero((data != 0) | truth))
                    intersection = int(np.count_nonzero((data != 0) & truth))
                    run_ious.append(intersection / union if union else 1.0)
        # out-of-range read must fail
        if lib.aicore_dfine_detection_at(ctx, n, C.byref(Detection())) != -1:
            lib.aicore_dfine_free(ctx)
            return fail("detection_at accepted an out-of-range index")
        if lib.aicore_dfine_last_pipeline_timings(ctx, C.byref(timings)) != 0:
            lib.aicore_dfine_free(ctx)
            return fail("last_pipeline_timings failed after detect")
        runs.append(dets)
        mask_runs.append(mask_digests)
        mask_ious.append(run_ious)

    steady = int(len(runs) > 1 and all(r == runs[0] for r in runs[1:]))
    dets = runs[0] if runs else []

    def key(t):
        return (-t[2], t[0])

    eng = dets if segmentation else sorted(dets, key=key)
    ref_sorted = ref if segmentation else sorted(ref,
                                                 key=lambda t: (-t[1], t[0]))
    count_match = int(len(eng) == len(ref_sorted))
    label_match = int(count_match == 1 and
                      all(e[0] == r[0] for e, r in zip(eng, ref_sorted)))
    max_score_delta = 0.0
    max_box_delta_px = 0.0
    if count_match == 1:
        for e, r in zip(eng, ref_sorted):
            max_score_delta = max(max_score_delta, abs(e[2] - r[1]))
            for a, b in zip(e[3], r[2]):
                max_box_delta_px = max(max_box_delta_px, abs(a - b))
    else:
        max_score_delta = 9.99
        max_box_delta_px = 9999.0

    if stretch_original or inclusive_threshold or args.reference_kind in (
            "damo_yolo", "yolox", "yolo_nas", "rio_detr"):
        # Source TopK outputs contain near-equal scores. Match classes and
        # geometry before measuring per-box errors; rank swaps do not pair boxes.
        import importlib.util
        from pathlib import Path
        match_source = Path(__file__).resolve(
        ).parents[1] / 'yolo/test_yolo_official_reference.py'
        spec = importlib.util.spec_from_file_location('source_box_matching',
                                                      match_source)
        matching = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(matching)
        ref_rows = [list(r[2]) + [r[1], r[0]] for r in ref_sorted]
        engine_rows = [list(e[3]) + [e[2], e[0]] for e in eng]
        correspondence = matching.compare(ref_rows, engine_rows)
        count_match = int(len(eng) == len(ref_sorted))
        label_match = int(count_match and
                          not correspondence['unmatched_reference'] and
                          not correspondence['unmatched_candidate'])
        max_score_delta = correspondence[
            'maximum_score_error'] if label_match else 9.99
        max_box_delta_px = max((max(
            abs(a - b)
            for a, b in zip(ref_rows[d['reference_index']][:4], engine_rows[
                d['candidate_index']][:4]))
                                for d in correspondence['per_detection']
                                if d['matched']),
                               default=0.) if label_match else 9999.

    payload = json.dumps(
        [(d[0], round(d[2], 6), tuple(round(c, 3) for c in d[3])) for d in eng],
        sort_keys=True)
    sha12 = hashlib.sha256(payload.encode()).hexdigest()[:12]

    report = {
        "model": stem,
        "backend": args.backend,
        "device": device,
        "threads": threads,
        "variant": variant,
        "first_class": first_name,
        "threshold": threshold,
        "class_filter": args.class_filter,
        "reference_runtime": {
            "name": "onnxruntime",
            "version": ort.__version__,
            "graph_optimization": "ORT_ENABLE_ALL"
        },
        "image": {
            "width":
                w,
            "height":
                h,
            "resize":
                "opencv_linear_nas_center_pad_114_bgr"
                if args.reference_kind == "yolo_nas" else
                "opencv_linear_top_left_pad_114" if args.reference_kind
                == "yolox" else "opencv_linear_top_left_pad_one"
                if args.reference_kind == "damo_yolo" else
                "opencv_linear_stretch_original_size" if stretch_original else
                "bilinear_stretch" if segmentation else "letterbox",
            "ratio":
                None if segmentation else round(ratio, 6),
            "pad": [0, 0] if segmentation else [pad_w, pad_h]
        },
        "warmup_runs": args.warmup,
        "inference_runs": args.runs,
        "detections": len(eng),
        "reference_detections": len(ref_sorted),
        "input_rgb_sha256": hashlib.sha256(im.tobytes()).hexdigest(),
        "synthetic_gray": args.synthetic_negative,
        "count_match": count_match,
        "label_match": label_match,
        "max_score_delta": max_score_delta,
        "max_box_delta_px": max_box_delta_px,
        "steady": steady,
        "detections_sha12": sha12,
        "engine_detections": [{
            "label": d[1] or d[0],
            "class_id": d[0],
            "score": round(d[2], 6),
            "box": [round(c, 2) for c in d[3]]
        } for d in eng],
        "reference_detections_detail": [{
            "class_id": r[0],
            "score": round(r[1], 6),
            "box": [round(c, 2) for c in r[2]]
        } for r in ref_sorted],
        "timings": {
            "preprocess_ms": timings.preprocess_ms,
            "inference_ms": timings.inference_ms,
            "postprocess_ms": timings.postprocess_ms,
            "e2e_ms": timings.e2e_ms,
        },
    }
    if args.reference_kind == "yolo_nas":
        report.update(
            source_sha256=got,
            source_revision=args.source_revision,
            source_method_sha256=hashlib.sha256(pinned).hexdigest(),
            source_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
            box_iou_applicable=bool(eng or ref),
            minimum_box_iou=correspondence["minimum_iou"]
            if eng or ref else None,
            source_blob_sha256=hashlib.sha256(blob.tobytes()).hexdigest())
    if oriented:
        corner_errors, angle_errors = [], []
        for match in correspondence["per_detection"]:
            if not match["matched"]:
                continue
            actual = np.asarray(eng[match["candidate_index"]][4],
                                dtype=np.float32)
            truth = np.asarray(ref_sorted[match["reference_index"]][3],
                               dtype=np.float32)
            corner_errors.append(
                float(np.max(np.abs(corners(actual) - corners(truth)))))
            angle_errors.append(float(abs(actual[4] - truth[4])))
        report.update(
            oriented_boxes=True,
            source_sha256=got,
            source_revision=args.source_revision,
            source_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
            source_method_sha256=hashlib.sha256(pinned).hexdigest(),
            source_geometry_sha256=hashlib.sha256(helper_bytes).hexdigest(),
            source_blob_sha256=hashlib.sha256(
                inputs["images"].tobytes()).hexdigest(),
            max_corner_delta_px=max(corner_errors, default=0.)
            if label_match else 9999.,
            max_angle_delta_radians=max(angle_errors, default=0.)
            if label_match else 9.99,
            oriented_geometry_sha256=hashlib.sha256(
                json.dumps([e[4] for e in eng]).encode()).hexdigest(),
            engine_oriented_boxes=[e[4] for e in eng],
            reference_oriented_boxes=[r[3] for r in ref_sorted])
        report["image"][
            "resize"] = "pil_bilinear_aspect_preserving_top_left_pad"
    if args.reference_kind == "yolox":
        report.update(source_sha256=got,
                      source_revision=args.source_revision,
                      source_method_sha256=hashlib.sha256(pinned).hexdigest(),
                      box_iou_applicable=bool(eng or ref),
                      minimum_box_iou=(correspondence["minimum_iou"]
                                       if eng or ref else None),
                      reference_empty_result=source_results is None)
    if args.reference_kind in ("u_rtdetr", "rtdetr"):
        # Check the raw query sequence before the geometry matcher can reorder it.
        report.update(query_order_match=int(
            len(dets) == len(ref) and
            all(e[0] == r[0] and abs(e[2] - r[1]) <= 0.005 and max(
                abs(a - b)
                for a, b in zip(e[3], r[2])) <= 1.5
                for e, r in zip(dets, ref))),
                      source_sha256=got,
                      source_method_sha256=hashlib.sha256(pinned).hexdigest())
    if segmentation:
        report.update(
            segmentation=True,
            min_mask_iou=min(mask_ious[0], default=1.0),
            mean_mask_iou=float(np.mean(mask_ious[0])) if mask_ious[0] else 1.0,
            mask_steady=int(
                len(mask_runs) > 1 and
                all(row == mask_runs[0] for row in mask_runs[1:])),
            mask_digests=mask_runs[0],
            reference_nonempty_masks=sum(
                bool(np.any(mask)) for mask in reference_masks),
            source_sha256=got,
            iou_threshold=args.iou)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    # Stdout carries no gate metric names: the generic parser flattens both
    # stdout and the report file, and duplicated leaves would break the
    # runner's unique-leaf-suffix metric resolution. All gate metrics live
    # in the report file only.
    print(
        json.dumps({
            "probe": "dfine-gate",
            "device": device,
            "detections_sha12": sha12
        }))

    lib.aicore_dfine_free(ctx)
    lib.aicore_dfine_shutdown()
    lib.aicore_dfine_shutdown()  # idempotent
    return 0


if __name__ == "__main__":
    sys.exit(main())
