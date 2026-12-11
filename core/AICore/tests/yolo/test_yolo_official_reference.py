#!/usr/bin/env python3
"""Offline framework truth with identical decoded pixels through the YOLO C ABI."""
from __future__ import annotations

import argparse
import ast
import base64
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time


class ImageView(c.Structure):
    _fields_ = [("data", c.POINTER(c.c_uint8)), ("width", c.c_int32),
                ("height", c.c_int32), ("stride", c.c_size_t),
                ("format", c.c_int)]


class Detection(c.Structure):
    _fields_ = [("x1", c.c_float), ("y1", c.c_float), ("x2", c.c_float),
                ("y2", c.c_float), ("score", c.c_float),
                ("class_id", c.c_int32)]


class ClassifiedDetection(c.Structure):
    _fields_ = [("detection", Detection), ("class_id", c.c_int32),
                ("probability", c.c_float)]


class Plane(c.Structure):
    _fields_ = [("data", c.c_void_p), ("width", c.c_int32),
                ("height", c.c_int32), ("row_stride_bytes", c.c_size_t)]


class MaskWindow(c.Structure):
    _fields_ = [("plane", Plane), ("x", c.c_int32), ("y", c.c_int32),
                ("canvas_width", c.c_int32), ("canvas_height", c.c_int32)]


class Keypoint(c.Structure):
    _fields_ = [("x", c.c_float), ("y", c.c_float), ("visibility", c.c_float)]


class OrientedPolygon(c.Structure):
    _fields_ = [("xy", c.c_double * 8)]


class OrientedBox(c.Structure):
    _fields_ = [("cx", c.c_float), ("cy", c.c_float), ("w", c.c_float),
                ("h", c.c_float), ("angle", c.c_float), ("score", c.c_float),
                ("class_id", c.c_int32)]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runtime_library(build):
    """Select runtime libraries only from the specified build, with no host-install fallback."""
    for directory in (build / "bin", build / "bin/Release",
                      build / "bin/Debug"):
        for name in ("AICore.dll", "AICore_d.dll", "libAICore.so",
                     "libAICore.dylib"):
            path = directory / name
            if path.is_file():
                return path
    raise FileNotFoundError(f"AICore runtime unavailable in {build}")


def source_identity(source, expected_revision, consumed_root="ultralytics"):
    """Audit consumed Python sources; record ggml diffs not consumed by PyTorch separately."""
    git = ["git", "-C", str(source)]
    revision = subprocess.check_output(git +
                                       ["rev-parse", "HEAD"]).decode().strip()
    if revision != expected_revision:
        raise RuntimeError("official source revision mismatch")
    consumed = subprocess.check_output(
        git +
        ["status", "--porcelain", "--untracked-files=all", "--", consumed_root])
    # Python caches are not sources; added .py/.yaml files can change loading behavior and must also be rejected.
    changes = [
        line for line in consumed.decode().splitlines()
        if "__pycache__/" not in line and not line.endswith((".pyc", ".pyo"))
    ]
    if changes:
        raise RuntimeError("modified official Python reference: " +
                           "; ".join(changes))
    status = subprocess.check_output(
        git + ["status", "--porcelain", "--untracked-files=no"])
    submodules = subprocess.check_output(git +
                                         ["submodule", "status", "--recursive"])
    delta = subprocess.check_output(
        git + ["diff", "HEAD", "--binary", "--submodule=diff"])
    return {
        "source_revision": revision,
        "consumed_python_clean": True,
        "working_tree_status": status.decode(),
        "submodule_status": submodules.decode(),
        "working_tree_diff_sha256": hashlib.sha256(delta).hexdigest()
    }


def xanylabeling_reference(args, rgb):
    """Execute pinned numeric methods without importing the upstream Qt UI."""
    import cv2
    import numpy as np
    import onnxruntime as ort
    import yaml

    scope = {"np": np, "cv2": cv2}
    files = {}

    def read(relative):
        path = args.source / "anylabeling" / relative
        # Compare consumed bytes with the requested commit, including config.
        pinned = subprocess.check_output([
            "git", "-C",
            str(args.source), "show",
            f"{args.source_revision}:anylabeling/{relative}"
        ])
        if path.read_bytes() != pinned:
            raise RuntimeError(f"modified upstream reference: {path}")
        files[relative] = hashlib.sha256(pinned).hexdigest()
        return pinned.decode()

    prefix = "services/auto_labeling/"
    config = yaml.safe_load(read("configs/auto_labeling/" + args.source_config))
    if config['type'] == 'yolov5_resnet' and args.task == 'classify':
        relative = prefix + 'yolov5_resnet.py'
        adapter = next(
            n for n in ast.parse(read(relative)).body
            if isinstance(n, ast.ClassDef) and n.name == 'YOLOv5_ResNet')
        methods = [
            n for n in adapter.body
            if isinstance(n, ast.FunctionDef) and n.name in ('cls_preprocess',
                                                             'cls_postprocess')
        ]
        if len(methods) != 2:
            raise RuntimeError('missing pinned ResNet classification methods')
        functions = [
            n for n in ast.parse(read(prefix + 'utils/general.py')).body
            if isinstance(n, ast.FunctionDef) and n.name == 'softmax'
        ]
        if len(functions) != 1:
            raise RuntimeError('missing pinned classification softmax')
        exec(
            compile(ast.Module(body=functions + methods, type_ignores=[]),
                    relative, 'exec'), scope)
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
        session = ort.InferenceSession(str(args.checkpoint),
                                       options,
                                       providers=['CPUExecutionProvider'])
        shape = session.get_inputs()[0].shape
        classes = config['cls_classes']
        if shape != [1, 3, 224, 224] or sorted(classes) != list(range(1000)):
            raise RuntimeError('pinned ResNet input/class contract differs')
        from types import SimpleNamespace
        source = SimpleNamespace(cls_input_shape=shape[2:], cls_classes=classes)
        blob = scope['cls_preprocess'](source, rgb)
        outputs = session.run(None, {session.get_inputs()[0].name: blob})
        probabilities = scope['softmax'](np.asarray(outputs))
        if probabilities.shape != (1000,):
            raise RuntimeError('pinned ResNet probability dimensions differ')
        label = scope['cls_postprocess'](source, outputs)
        args.class_names = [classes[i] for i in range(1000)]
        return probabilities.astype(float).tolist(), list(shape[2:]), {
            'consumed_files_sha256': files,
            'config_name': config['name'],
            'checkpoint_url': config['cls_model_path'],
            'reference_runtime': ort.__version__,
            'probability_space': 'adapter_softmax_logits',
            'preprocessing': 'full_linear_resize_imagenet',
            'predicted_label': label,
            'flags': {
                name: name == label for name in args.class_names
            }
        }
    if config['type'] == 'yolov5_obb':
        from types import SimpleNamespace
        if getattr(args, 'task', 'detect') != 'obb' or args.filter_class:
            raise RuntimeError('CSL source requires its unfiltered OBB task')
        scope['math'] = math
        for relative, names in (('utils/general.py', ('letterbox',)),
                                ('utils/points_conversion.py', ('rbox2poly',))):
            nodes = [
                n for n in ast.parse(read(prefix + relative)).body
                if isinstance(n, ast.FunctionDef) and n.name in names
            ]
            if len(nodes) != len(names):
                raise RuntimeError('missing pinned CSL numeric functions')
            exec(
                compile(ast.Module(body=nodes, type_ignores=[]), relative,
                        'exec'), scope)
        relative = prefix + 'yolov5_obb.py'
        owner = next(n for n in ast.parse(read(relative)).body
                     if isinstance(n, ast.ClassDef) and n.name == 'YOLOv5OBB')
        methods = ('preprocess', 'postprocess', 'predict_shapes', 'scale_polys',
                   'calculate_rotation_theta')
        owner.bases, owner.decorator_list = [], []
        owner.body = [
            n for n in owner.body
            if isinstance(n, ast.FunctionDef) and n.name in methods
        ]
        if len(owner.body) != len(methods):
            raise RuntimeError('pinned CSL source methods differ')
        exec(
            compile(ast.Module(body=[owner], type_ignores=[]), relative,
                    'exec'), scope)
        source = scope['YOLOv5OBB']()
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
        session = ort.InferenceSession(str(args.checkpoint),
                                       options,
                                       providers=['CPUExecutionProvider'])
        shape = session.get_inputs()[0].shape
        if shape[:2] != [1, 3] or len(shape) != 4 or shape[2:] not in ([
                864, 864
        ], [1024, 1024]) or shape[2] != args.size:
            raise RuntimeError('pinned CSL input canvas differs')
        source.input_shape, source.stride = tuple(shape[2:]), config['stride']
        source.conf_thres, source.nms_thres = args.confidence, args.iou
        source.classes, source.replace = config['classes'], True
        args.source_canvas = list(shape[2:])
        captured = {}

        class Shape:

            def __init__(self, label, shape_type, direction):
                self.label, self.shape_type, self.direction = label, shape_type, direction
                self.points = []

            def add_point(self, point):
                self.points.append(point)

        def inference(blob):
            outputs = session.run(None, {session.get_inputs()[0].name: blob})
            if len(outputs) != 1 or outputs[0].ndim != 3 or outputs[0].shape[
                    0] != 1 or outputs[0].shape[2] != 5 + len(
                        source.classes) + 180:
                raise RuntimeError('pinned CSL prediction dimensions differ')
            captured.update(
                canvas=list(blob.shape[2:]),
                blob_sha256=hashlib.sha256(blob.tobytes()).hexdigest(),
                raw_sha256=hashlib.sha256(outputs[0].tobytes()).hexdigest())
            return outputs[0]

        postprocess = source.postprocess

        def record_postprocess(outputs, old_shape):
            result = postprocess(outputs, old_shape)
            captured['postprocess'] = np.asarray(result).tolist()
            return result

        source.postprocess = record_postprocess
        source.net = SimpleNamespace(get_ort_inference=inference)
        scope.update(
            Shape=Shape,
            QtCore=SimpleNamespace(QPointF=lambda x, y: (float(x), float(y))),
            qt_img_to_rgb_cv_img=lambda image, path: image,
            AutoLabelingResult=lambda shapes, replace: SimpleNamespace(
                shapes=shapes, replace=replace))
        result = source.predict_shapes(rgb)
        rows = list(reversed(captured['postprocess']))
        if not result.replace or len(rows) != len(result.shapes):
            raise RuntimeError('pinned CSL source shape count differs')
        reference, shapes = [], []
        for row, item in zip(rows, result.shapes):
            points = np.asarray(row[:8], dtype=float).reshape(4, 2)
            if item.shape_type != 'rotation' or item.label != str(
                    source.classes[int(
                        row[-1])]) or not np.array_equal(points, item.points):
                raise RuntimeError('pinned CSL source polygon emission differs')
            center = points.mean(axis=0)
            width = np.linalg.norm(points[1] - points[0])
            height = np.linalg.norm(points[2] - points[1])
            reference.append([
                *center,
                float(width),
                float(height),
                float(row[-2]),
                float(row[-1]),
                float(item.direction)
            ])
            shapes.append(
                dict(label=item.label,
                     shape_type=item.shape_type,
                     direction=item.direction,
                     points=item.points))
        return reference, captured['canvas'], dict(
            consumed_files_sha256=files,
            config_name=config['name'],
            checkpoint_url=config['model_path'],
            reference_runtime=ort.__version__,
            obb_profile='yolov5_csl',
            intra_op_num_threads=args.threads,
            inter_op_num_threads=1,
            source_shapes=shapes,
            input_shape=shape,
            **captured)
    for relative, names in (("utils/general.py", [
            "letterbox", "refine_contours", "softmax", "resolve_end2end"
    ]), ("utils/points_conversion.py", [
            "xywh2xyxy", "scale_boxes", "clip_boxes", "scale_coords",
            "clip_coords", "masks2segments", "rescale_box_and_landmark"
    ]), ("utils/box.py", [
            "box_area", "box_iou", "numpy_nms", "non_max_suppression_v5",
            "non_max_suppression_v8", "numpy_nms_rotated", "batch_probiou",
            "_get_covariance_matrix", "non_max_suppression_end2end"
    ])):
        nodes = [
            n for n in ast.parse(read(prefix + relative)).body
            if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        if len(nodes) != len(names):
            raise RuntimeError(f"missing pinned numeric functions: {relative}")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, "exec"),
             scope)
    relative = prefix + "__base__/yolo.py"
    cls = next(n for n in ast.parse(read(relative)).body
               if isinstance(n, ast.ClassDef) and n.name == "YOLO")
    source_init = next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    methods = ("preprocess", "postprocess", "process_mask", "crop_mask_np")
    if config["type"] in ("yolov10", "doclayout_yolo"):
        methods += ("postprocess_v10",)
    cls.bases, cls.decorator_list = [], []
    cls.body = [
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in methods
    ]
    if len(cls.body) != len(methods):
        raise RuntimeError("missing pinned YOLO preprocessing/postprocessing")
    exec(compile(ast.Module(body=[cls], type_ignores=[]), relative, "exec"),
         scope)
    config = yaml.safe_load(read("configs/auto_labeling/" + args.source_config))
    task = getattr(args, "task", "detect")
    pose = task == "pose"
    allowed = {
        "detect": ("yolov8", "yolo11", "yolo26", "yolow", "yolov10", "yolov9",
                   "yolo12", "yolov5", "yolov6", "yolov7", "gold_yolo",
                   "doclayout_yolo", "yolov5_ram", "yolow_ram", "yolov8_sam2",
                   "yolov5_resnet"),
        "classify": (
            "yolov5_cls",
            "yolov8_cls",
            "yolo11_cls",
        ),
        "pose": ("yolov8_pose", "yolo11_pose", "yolo26_pose", "yolov6_face"),
        "obb": ("yolov8_obb", "yolo11_obb", "yolo26_obb", "yolov8_obb_track",
                "yolo11_obb_track"),
        "seg": ("yolov5_seg", "yolov8_seg", "yolo11_seg", "yolo26_seg")
    }[task]
    if config["type"] not in allowed:
        raise RuntimeError(
            "source config does not match the qualified probe task")
    face = config["type"] == "yolov6_face"
    if face:
        relative = prefix + "yolov6_face.py"
        adapter = next(
            n for n in ast.parse(read(relative)).body
            if isinstance(n, ast.ClassDef) and n.name == "YOLOv6Face")
        adapter.body = [
            n for n in adapter.body
            if isinstance(n, ast.FunctionDef) and n.name in ("postprocess",
                                                             "predict_shapes")
        ]
        if (len(adapter.body) != 2 or len(adapter.bases) != 1 or
                not isinstance(adapter.bases[0], ast.Name) or
                adapter.bases[0].id != 'YOLO'):
            raise RuntimeError("missing pinned YOLOv6Face output methods")
        exec(
            compile(ast.Module(body=[adapter], type_ignores=[]), relative,
                    "exec"), scope)
    if config["type"] in ("yolow", "yolov9", "yolo12", "yolov5", "yolov6",
                          "yolov7", "gold_yolo", "yolov5_seg",
                          "yolov8_obb_track", "yolo11_obb_track"):
        adapter = next(
            n for n in ast.parse(read(prefix + config["type"] + ".py")).body
            if isinstance(n, ast.ClassDef) and n.name == ({
                "yolow": "YOLOW",
                "yolov9": "YOLOv9",
                "yolo12": "YOLO12",
                "yolov5": "YOLOv5",
                "yolov5_seg": "YOLOv5_Seg",
                "yolov6": "YOLOv6",
                "yolov7": "YOLOv7",
                "gold_yolo": "Gold_YOLO",
                "yolov8_obb_track": "YOLOv8_Obb_Tracker",
                "yolo11_obb_track": "YOLO11_Obb_Tracker"
            }[config["type"]]))
        if (len(adapter.bases) != 1 or
                not isinstance(adapter.bases[0], ast.Name) or
                adapter.bases[0].id != "YOLO" or len(adapter.body) != 1 or
                not isinstance(adapter.body[0], ast.Pass)):
            raise RuntimeError(
                "pinned adapter no longer inherits YOLO unchanged")
    if config["type"] in ("yolov10", "doclayout_yolo"):
        adapter = next(n for n in ast.parse(read(prefix + "yolov10.py")).body
                       if isinstance(n, ast.ClassDef) and n.name == "YOLOv10")
        if (len(adapter.bases) != 1 or
                not isinstance(adapter.bases[0], ast.Name) or
                adapter.bases[0].id != "YOLO" or len(adapter.body) != 1 or
                not isinstance(adapter.body[0], ast.ClassDef) or
                adapter.body[0].name != "Meta"):
            raise RuntimeError(
                "pinned YOLOv10 adapter no longer inherits numeric methods unchanged"
            )
    if config["type"] == "doclayout_yolo":
        adapter = next(
            n for n in ast.parse(read(prefix + "doclayout_yolo.py")).body
            if isinstance(n, ast.ClassDef) and n.name == "DocLayoutYOLO")
        if len(adapter.bases) != 1 or not isinstance(
                adapter.bases[0],
                ast.Name) or adapter.bases[0].id != 'YOLOv10' or len(
                    adapter.body) != 1 or not isinstance(
                        adapter.body[0], ast.Pass):
            raise RuntimeError('Pinned DocLayout adapter inheritance differs')
    if config["type"] == "yolov5_resnet":
        if not args.classifier_model:
            raise RuntimeError(
                "ResNet source requires its composition consumer")
        config["classes"] = config["det_classes"]
    source = scope["YOLOv6Face" if face else "YOLO"]()
    source.input_width = source.input_height = args.size
    source.input_shape = (args.size, args.size)
    source.model_type, source.task = config[
        "type"], "det" if task == "detect" else task
    source.image_shape = rgb.shape
    source.end2end = config.get("end2end", False)
    source.anchors = config.get("anchors", [])
    source.conf_thres, source.iou_thres = args.confidence, args.iou
    if config["type"] in ("yolov5_ram", "yolow_ram"):
        if not getattr(args, "tagging_model", None):
            raise RuntimeError("composite source requires its tagging consumer")
        # These wrappers inherit detector preprocessing/NMS unchanged. Their
        # separate crop/text wrappers need workflow acceptance; component truth
        # below does not claim full wrapper equivalence.
        read(prefix + config["type"] + ".py")
        args.filter_class = args.filter_class or config.get(
            "filter_classes", [])
    source.filter_classes = args.filter_class if face else (
        [config["classes"].index(name) for name in args.filter_class]
        if args.filter_class else None)
    source.agnostic = False
    source.max_det, source.nc = config.get("max_det",
                                           300), len(config["classes"])
    source.classes = config["classes"]
    if task == "classify":
        # Run the pinned constructor's final class-dictionary normalization.
        exec(
            compile(ast.Module(body=[source_init.body[-1]], type_ignores=[]),
                    relative, "exec"), {"self": source})
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(args.checkpoint),
                                   options,
                                   providers=["CPUExecutionProvider"])
    if face:
        from types import SimpleNamespace
        shape = session.get_inputs()[0].shape
        if (len(shape) != 4 or shape[:2] != [1, 3] or
                any(type(value) is not int or value <= 0 for value in shape) or
                max(shape[2:]) != args.size or
                list(config["classes"]) != ["face"] or
                len(config["classes"]["face"]) != 5):
            raise RuntimeError(
                "pinned face input/class/keypoint contract differs")
        source.input_height, source.input_width = shape[2:]
        source.input_shape = tuple(shape[2:])
        source.classes = list(config["classes"])
        source.keypoint_name = config["classes"]
        args.source_canvas, args.keypoint_count = list(shape[2:]), 5
        captured = {}

        class Shape:
            # Only the Qt value boundary is replaced. The pinned source owns
            # inference, NMS, rounding, ordering, labels and grouping.
            def __init__(self, label, shape_type, group_id, score=None):
                self.label, self.shape_type = label, shape_type
                self.group_id, self.score = group_id, score
                self.points = []

            def add_point(self, point):
                self.points.append(point)

        def inference(blob):
            prediction = session.run(None, {session.get_inputs()[0].name: blob})
            if len(prediction) != 1 or prediction[0].ndim != 3 or \
                    prediction[0].shape[0] != 1 or prediction[0].shape[2] != 16:
                raise RuntimeError("pinned face prediction dimensions differ")
            captured.update(
                canvas=list(blob.shape[2:]),
                blob_sha256=hashlib.sha256(blob.tobytes()).hexdigest(),
                raw_sha256=hashlib.sha256(prediction[0].tobytes()).hexdigest())
            args.reference_prediction = prediction[0].copy()
            args.reference_blob = blob.copy()
            return prediction[0]

        scope.update(
            Shape=Shape,
            QtCore=SimpleNamespace(QPointF=lambda x, y: (float(x), float(y))),
            qt_img_to_rgb_cv_img=lambda image, path: image,
            AutoLabelingResult=lambda shapes, replace: SimpleNamespace(
                shapes=shapes, replace=replace))
        source.net = SimpleNamespace(get_ort_inference=inference)
        result = source.predict_shapes(rgb)
        if not result.replace or len(result.shapes) % 6:
            raise RuntimeError("pinned face shape grouping differs")
        reference = []
        shapes = []
        for offset in range(0, len(result.shapes), 6):
            box, *points = result.shapes[offset:offset + 6]
            labels = [point.label for point in points]
            if (box.shape_type != "rectangle" or len(box.points) != 4 or
                    box.label != "face" or box.group_id != offset // 6 or
                    labels != source.keypoint_name[box.label] or
                    any(point.shape_type != "point" or len(point.points) != 1 or
                        point.group_id != box.group_id for point in points)):
                raise RuntimeError("pinned face shape labels/order differ")
            row = [*box.points[0], *box.points[2], float(box.score), 0.]
            for point in points:
                row.extend([*point.points[0], 1.])
            reference.append(row)
            shapes.extend(
                dict(label=item.label,
                     shape_type=item.shape_type,
                     group_id=item.group_id,
                     score=item.score,
                     points=item.points) for item in [box, *points])
        return reference, captured['canvas'], {
            "consumed_files_sha256": files,
            "config_name": config["name"],
            "checkpoint_url": config["model_path"],
            "reference_runtime": ort.__version__,
            "intra_op_num_threads": args.threads,
            "inter_op_num_threads": 1,
            "pose_profile": "yolov6_face",
            "keypoint_count": 5,
            "keypoint_names": source.keypoint_name['face'],
            "source_shapes": shapes,
            "input_shape": shape,
            **captured
        }
    blob = source.preprocess(
        rgb, "centercrop" if task == "classify" else "letterbox")
    if config["type"] in ("yolov10", "doclayout_yolo"):
        # Execute the pinned constructor's metadata resolution, whose default
        # is true for older end-to-end exports without an end2end metadata key.
        from types import SimpleNamespace
        net = SimpleNamespace(get_metadata_info=lambda name: session.
                              get_modelmeta().custom_metadata_map.get(name))
        source.end2end = scope["resolve_end2end"](net, config.get("end2end"))
    if pose:
        shape = session.get_modelmeta().custom_metadata_map.get("kpt_shape")
        source.kpt_shape = ast.literal_eval(shape) if shape is not None else [
            max(len(names) for names in config["classes"].values()),
            3 if config.get("has_visible", True) else 2
        ]
        if source.kpt_shape != [17, 3]:
            raise RuntimeError(
                "source pose probe requires the declared COCO-17 shape")
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    if task == "classify":
        relative = prefix + "yolov5_cls.py"
        cls = next(n for n in ast.parse(read(relative)).body
                   if isinstance(n, ast.ClassDef) and n.name == "YOLOv5_CLS")
        method = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "postprocess")
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), relative,
                    "exec"), scope)
        logits = config["type"] == "yolov5_cls"
        probabilities = (scope["softmax"](np.asarray(outputs))
                         if logits else np.asarray(outputs[0]).reshape(-1))
        if len(probabilities) != len(source.classes):
            raise RuntimeError(
                "source classification dimensions do not match its classes")
        label = scope["postprocess"](source, outputs)
        args.class_names = list(source.classes)
        return probabilities.astype(float).tolist(), list(blob.shape[2:]), {
            "consumed_files_sha256": files,
            "config_name": config["name"],
            "checkpoint_url": config["model_path"],
            "reference_runtime": ort.__version__,
            "probability_space":
                ("adapter_softmax_logits" if logits else "export_softmax"),
            "preprocessing": "crop_then_linear_resize",
            "predicted_label": label,
            "flags": {
                str(name): str(name) == label for name in source.classes
            }
        }
    boxes, classes, scores, masks, keypoints = source.postprocess(outputs)
    postprocess_boxes = boxes.copy()
    canvas_boxes = task == "seg" and not source.end2end
    if canvas_boxes:
        # The non-end-to-end segmentation branch leaves boxes on the canvas;
        # typed native results use source-image coordinates. Normalize units
        # with the pinned owner while retaining the original returned boxes.
        boxes = scope["scale_boxes"](blob.shape[2:], boxes.copy(), rgb.shape)
    reference = np.column_stack([boxes[:, :4], scores, classes]).astype(float)
    if task == "obb":
        reference = np.column_stack([reference, boxes[:, 4]])
    if pose:
        points = np.asarray(keypoints).reshape(len(boxes), 51)
        reference = np.column_stack([reference, points])
    if task == "seg":
        if masks is None:
            if len(boxes):
                raise RuntimeError(
                    "source returned boxes without segmentation masks")
            # The pinned postprocessor represents no detections with None.
            args.reference_masks = np.empty((0, *blob.shape[2:]),
                                            dtype=np.uint8)
        else:
            args.reference_masks = np.asarray(masks, dtype=np.uint8).reshape(
                len(boxes), *blob.shape[2:])
        args.reference_polygons = [
            scope["scale_coords"](blob.shape[2:], points, rgb.shape).tolist()
            for points in scope["masks2segments"](args.reference_masks, .005)
        ]
    reference = reference.tolist()
    composition = None
    if getattr(args, "sam2_model", None):
        if config["type"] != "yolov8_sam2":
            raise RuntimeError("SAM2 composition requires its original config")
        composition = xanylabeling_sam2_reference(args, rgb, source, session,
                                                  read, scope)
    if args.classifier_model:
        if config["type"] != "yolov5_resnet":
            raise RuntimeError(
                "classifier composition requires its original config")
        composition = xanylabeling_resnet_reference(args, rgb, source, session,
                                                    read, scope)
    return reference, list(blob.shape[2:]), {
        "consumed_files_sha256":
            files,
        "config_name":
            config["name"],
        "checkpoint_url":
            config["model_path"],
        **(composition or ({
            "component_scope": "detector_before_sam2",
            "segmentation_acceptance": False
        } if config["type"] == "yolov8_sam2" else {})),
        "reference_runtime":
            ort.__version__,
        # The ResNet wrapper owns its historical threshold spellings.
        "config_confidence":
            config.get("confidence_threshold", 0.25) if config["type"]
            == "yolov5_resnet" else config.get("conf_threshold", 0.25),
        "config_iou":
            config.get("nms_threshold", 0.45) if config["type"]
            == "yolov5_resnet" else config.get("iou_threshold", 0.45),
        "config_end2end":
            source.end2end,
        "config_max_det":
            source.max_det,
        "postprocess_box_space":
            "canvas" if canvas_boxes else "source_image",
        "comparison_box_space":
            "source_image",
        "postprocess_boxes":
            postprocess_boxes.tolist(),
        **({
            "component_scope": "obb_detector_before_tracking",
            "tracking_acceptance": False,
            "tracker_configuration": config["tracker"]
        } if config["type"] in ("yolov8_obb_track", "yolo11_obb_track") else {})
    }


def xanylabeling_resnet_reference(args, rgb, detector, session, read, scope):
    """Execute unchanged detection/crop/classification wrapper at value boundaries."""
    from types import SimpleNamespace
    import onnxruntime as ort
    import yaml

    relative = "services/auto_labeling/yolov5_resnet.py"
    wrapper = next(
        node for node in ast.parse(read(relative)).body
        if isinstance(node, ast.ClassDef) and node.name == "YOLOv5_ResNet")
    wrapper.body = [
        node for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name in (
            "predict_shapes", "cls_preprocess", "cls_postprocess")
    ]
    if len(wrapper.body) != 3:
        raise RuntimeError("missing frozen ResNet composition methods")
    config = yaml.safe_load(read("configs/auto_labeling/" + args.source_config))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    classifier = ort.InferenceSession(str(args.classifier_checkpoint),
                                      options,
                                      providers=["CPUExecutionProvider"])

    class Shape:

        def __init__(self, label, shape_type):
            self.label, self.shape_type, self.points = label, shape_type, []

        def add_point(self, point):
            self.points.append(list(point))

    warnings = []
    scope.update(
        Shape=Shape,
        QtCore=SimpleNamespace(QPointF=lambda x, y: (float(x), float(y))),
        qt_img_to_rgb_cv_img=lambda image, path: image,
        logger=SimpleNamespace(warning=warnings.append),
        AutoLabelingResult=lambda shapes, replace: SimpleNamespace(
            shapes=shapes, replace=replace))
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), relative, "exec"),
         scope)
    composed = scope["YOLOv5_ResNet"]()
    composed.__dict__.update(detector.__dict__)
    composed.cls_input_shape = classifier.get_inputs()[0].shape[-2:]
    composed.cls_classes = config["cls_classes"]
    composed.net = SimpleNamespace(
        get_ort_inference=lambda blob, extract: session.run(
            None, {session.get_inputs()[0].name: blob}))
    composed.cls_net = SimpleNamespace(
        get_ort_inference=lambda blob, extract: classifier.run(
            None, {classifier.get_inputs()[0].name: blob}))
    result = composed.predict_shapes(rgb, "joint-reference-image")
    if warnings or not result.replace or any(
            shape.shape_type != "rectangle" or len(shape.points) != 4
            for shape in result.shapes):
        raise RuntimeError("frozen ResNet composition failed: " + str(warnings))
    return dict(component_scope="detector_and_resnet_crop_classification",
                ordered_source_shapes=[
                    dict(label=shape.label,
                         shape_type=shape.shape_type,
                         points=shape.points) for shape in result.shapes
                ],
                source_replace=result.replace,
                classifier_checkpoint_url=config["cls_model_path"],
                classifier_checkpoint_sha256=digest(args.classifier_checkpoint))


def xanylabeling_sam2_reference(args, rgb, detector, session, read, scope):
    """Run the frozen composed wrapper, retaining masks before contour mutation."""
    from types import SimpleNamespace
    import numpy as np
    import onnxruntime as ort
    import traceback

    relative = "services/auto_labeling/__base__/sam2.py"
    sam_scope = {}
    exec(compile(read(relative), relative, "exec"), sam_scope)

    def create_session(*positional, **kwargs):
        options = kwargs["sess_options"]
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        return ort.InferenceSession(*positional, **kwargs)

    # Keep the frozen session factory and all numeric methods; only constrain
    # the reference thread budget, as the detector reference does above.
    sam_scope["ort"] = SimpleNamespace(
        SessionOptions=ort.SessionOptions,
        set_default_logger_severity=ort.set_default_logger_severity,
        InferenceSession=create_session)
    sam = sam_scope["SegmentAnything2ONNX"](str(args.sam2_encoder),
                                            str(args.sam2_decoder), "cpu")
    relative = "services/auto_labeling/lru_cache.py"
    cache_scope = {}
    exec(compile(read(relative), relative, "exec"), cache_scope)
    relative = "views/labeling/utils/opencv.py"
    bounds = [
        node for node in ast.parse(read(relative)).body if
        isinstance(node, ast.FunctionDef) and node.name == "get_bounding_boxes"
    ]
    if len(bounds) != 1:
        raise RuntimeError("missing frozen bounding-box conversion")
    exec(compile(ast.Module(body=bounds, type_ignores=[]), relative, "exec"),
         scope)
    relative = "services/auto_labeling/yolov8_sam2.py"
    wrapper = next(node for node in ast.parse(read(relative)).body
                   if isinstance(node, ast.ClassDef) and
                   node.name == "YOLOv8SegmentAnything2")
    if len(wrapper.bases) != 1 or not isinstance(wrapper.bases[0], ast.Name) or \
            wrapper.bases[0].id != "YOLO":
        raise RuntimeError("frozen SAM2 wrapper inheritance differs")
    wrapper.body = [
        node for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name in ("predict_shapes",
                                                               "post_process")
    ]
    if len(wrapper.body) != 2:
        raise RuntimeError("missing frozen SAM2 composition methods")

    class Shape:

        def __init__(self, flags):
            self.points, self.flags = [], flags

        def add_point(self, point):
            self.points.append(point)

    warnings = []
    scope.update(
        Shape=Shape,
        traceback=traceback,
        QtCore=SimpleNamespace(QPointF=lambda x, y: (float(x), float(y))),
        qt_img_to_rgb_cv_img=lambda image, path: image,
        logger=SimpleNamespace(warning=warnings.append),
        AutoLabelingResult=lambda shapes, replace: SimpleNamespace(
            shapes=shapes, replace=replace))
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), relative, "exec"),
         scope)
    original_masks = []

    def predict_masks(embedding, marks):
        masks = sam.predict_masks(embedding, marks)
        original_masks.append((masks[0][0] > 0).astype(np.uint8))
        return masks

    composed = scope["YOLOv8SegmentAnything2"]()
    composed.__dict__.update(detector.__dict__)
    composed.model = SimpleNamespace(encode=sam.encode,
                                     predict_masks=predict_masks)
    composed.net = SimpleNamespace(
        get_ort_inference=lambda blob, extract: session.run(
            None, {session.get_inputs()[0].name: blob}))
    composed.image_embedding_cache = cache_scope["LRUCache"](10)
    composed.stop_inference, composed.replace = False, True
    composed.output_mode = "polygon"
    result = composed.predict_shapes(rgb, "joint-reference-image")
    if warnings or not result.replace or len(
            result.shapes) != len(original_masks):
        raise RuntimeError("frozen SAM2 wrapper failed: " + str(warnings))
    args.reference_sam2_masks = np.asarray(original_masks,
                                           dtype=np.uint8).reshape(
                                               -1, *rgb.shape[:2])
    return dict(component_scope="detector_and_sam2_masks",
                segmentation_acceptance=True,
                annotation_geometry_acceptance=False,
                sam2_encoder_sha256=digest(args.sam2_encoder),
                sam2_decoder_sha256=digest(args.sam2_decoder),
                source_shapes=[
                    dict(label=shape.label,
                         shape_type=shape.shape_type,
                         points=shape.points,
                         closed=shape.closed) for shape in result.shapes
                ])


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * \
                   max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + \
            max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def oriented_overlap(a, b):
    """Exact polygon intersection of two small rotated rectangles."""
    import cv2
    rectangle_a = ((a[0], a[1]), (a[2], a[3]), math.degrees(a[6]))
    rectangle_b = ((b[0], b[1]), (b[2], b[3]), math.degrees(b[6]))
    _, polygon = cv2.rotatedRectangleIntersection(rectangle_a, rectangle_b)
    area = abs(cv2.contourArea(polygon)) if polygon is not None else 0.0
    union = a[2] * a[3] + b[2] * b[3] - area
    return area / union if union > 0 else 0.0


def compare(reference, candidate, *, pose=False, obb=False, keypoint_count=17):
    """O(R*C): match small detection sets by same-class IoU, preserving per-box errors that averages could hide."""
    if obb and any(
            len(row) != 7 or not all(math.isfinite(v)
                                     for v in row) or row[2] <= 0 or row[3] <= 0
            for row in reference + candidate):
        raise RuntimeError("invalid oriented-box geometry")
    intersection = oriented_overlap if obb else overlap
    used = set()
    rows = []
    for index, expected in enumerate(reference):
        choices = []
        for j, actual in enumerate(candidate):
            if j in used or int(actual[5]) != int(expected[5]):
                continue
            iou = intersection(expected, actual)
            coordinate_error = None
            if not obb:
                # Clipping at the source-image boundary can collapse either
                # box axis. IoU is undefined for two zero-area boxes; require
                # the same collapsed axes and sub-millipixel corner equality.
                axes = tuple(expected[k] == expected[k + 2] for k in (0, 1))
                if any(axes) and axes == tuple(
                        actual[k] == actual[k + 2] for k in (0, 1)):
                    error = max(abs(expected[k] - actual[k]) for k in range(4))
                    if error <= .001:
                        coordinate_error = error
            choices.append((1.0 if coordinate_error is not None else iou, j,
                            coordinate_error))
        iou, match, coordinate_error = max(choices, default=(0.0, -1, None))
        if match < 0 or iou < 0.9:
            rows.append({"reference_index": index, "matched": False})
            continue
        used.add(match)
        actual = candidate[match]
        center = max(
            abs((expected[0] + expected[2] - actual[0] - actual[2]) / 2),
            abs((expected[1] + expected[3] - actual[1] - actual[3]) / 2))
        if obb:
            center = max(abs(expected[k] - actual[k]) for k in (0, 1))
        row = {
            "reference_index": index,
            "candidate_index": match,
            "matched": True,
            "iou": iou if coordinate_error is None else None,
            "score_error": abs(expected[4] - actual[4]),
            "center_error_px": center
        }
        if coordinate_error is not None:
            row["degenerate_coordinate_error_px"] = coordinate_error
        if obb:
            row["size_error_px"] = max(
                abs(expected[k] - actual[k]) for k in (2, 3))
            row["angle_error_rad"] = abs(
                (expected[6] - actual[6] + math.pi / 2) % math.pi - math.pi / 2)
        if pose:
            width = 6 + 3 * keypoint_count
            finite = (keypoint_count > 0 and
                      len(expected) == len(actual) == width and
                      all(math.isfinite(v) for v in expected + actual))
            valid = (finite and all(0 <= values[k] <= 1
                                    for values in (expected, actual)
                                    for k in range(8, width, 3)))
            row["invalid_keypoints"] = int(not valid)
            row["maximum_keypoint_error_px"] = max(
                (math.hypot(expected[k] - actual[k], expected[k + 1] -
                            actual[k + 1]) for k in range(6, width, 3)),
                default=0.0) if finite else 0.0
            row["maximum_visibility_error"] = max(
                (abs(expected[k] - actual[k]) for k in range(8, width, 3)),
                default=0.0) if finite else 0.0
        rows.append(row)
    matches = [row for row in rows if row["matched"]]
    report = {
        "reference_count":
            len(reference),
        "candidate_count":
            len(candidate),
        "unmatched_reference":
            len(reference) - len(matches),
        "unmatched_candidate":
            len(candidate) - len(used),
        "minimum_iou":
            min((row["iou"] for row in matches if row["iou"] is not None),
                default=0.0),
        "maximum_score_error":
            max((row["score_error"] for row in matches), default=0.0),
        "maximum_center_error_px":
            max((row["center_error_px"] for row in matches), default=0.0),
        "per_detection":
            rows
    }
    if pose:
        report.update({
            "invalid_keypoints":
                sum(r["invalid_keypoints"] for r in matches),
            "maximum_keypoint_error_px":
                max((r["maximum_keypoint_error_px"] for r in matches),
                    default=0.0),
            "maximum_visibility_error":
                max((r["maximum_visibility_error"] for r in matches),
                    default=0.0)
        })
    if obb:
        report.update({
            "maximum_size_error_px":
                max((r["size_error_px"] for r in matches), default=0.0),
            "maximum_angle_error_rad":
                max((r["angle_error_rad"] for r in matches), default=0.0)
        })
    return report


def bind(library):
    signatures = {
        "options_new": (c.c_void_p, []),
        "options_free": (None, [c.c_void_p]),
        "options_set_device": (None, [c.c_void_p, c.c_char_p]),
        "options_set_threads": (None, [c.c_void_p, c.c_int]),
        "options_set_conf_thres": (None, [c.c_void_p, c.c_float]),
        "options_set_iou_thres": (None, [c.c_void_p, c.c_float]),
        "options_set_input_size": (None, [c.c_void_p, c.c_int, c.c_int]),
        "load_opts": (c.c_void_p, [c.c_char_p, c.c_void_p]),
        "is_ready": (c.c_int, [c.c_void_p]),
        "free": (None, [c.c_void_p]),
        "last_error": (c.c_char_p, [c.c_void_p]),
        "context_device": (c.c_char_p, [c.c_void_p]),
        "detect_image": (c.c_int, [c.c_void_p, c.POINTER(ImageView)]),
        "detection_count": (c.c_int, [c.c_void_p]),
        "detection_at": (Detection, [c.c_void_p, c.c_int]),
        "pose_image": (c.c_void_p, [c.c_void_p,
                                    c.POINTER(ImageView)]),
        "pose_det_count": (c.c_int, [c.c_void_p]),
        "pose_det_at": (Detection, [c.c_void_p, c.c_int]),
        "pose_kpt_count": (c.c_int, [c.c_void_p]),
        "pose_kpt_name": (c.c_char_p, [c.c_void_p, c.c_int]),
        "pose_annotation_style": (c.c_char_p, [c.c_void_p]),
        "pose_kpt_at": (Keypoint, [c.c_void_p, c.c_int, c.c_int]),
        "pose_result_free": (None, [c.c_void_p]),
        "options_set_mask_policy": (c.c_int, [c.c_void_p, c.c_int]),
        "options_get_mask_policy": (c.c_int, [c.c_void_p]),
        "seg_image": (c.c_void_p, [c.c_void_p, c.POINTER(ImageView)]),
        "seg_det_count": (c.c_int, [c.c_void_p]),
        "seg_det_at": (Detection, [c.c_void_p, c.c_int]),
        "seg_det_class_name": (c.c_char_p, [c.c_void_p, c.c_int]),
        "seg_mask_at": (Plane, [c.c_void_p, c.c_int]),
        "seg_canvas_mask_at": (MaskWindow, [c.c_void_p, c.c_int]),
        "seg_result_free": (None, [c.c_void_p]),
        "obb_image": (c.c_void_p, [c.c_void_p, c.POINTER(ImageView)]),
        "obb_count": (c.c_int, [c.c_void_p]),
        "obb_at": (OrientedBox, [c.c_void_p, c.c_int]),
        "obb_result_free": (None, [c.c_void_p]),
        "classify_image": (c.c_void_p, [c.c_void_p,
                                        c.POINTER(ImageView)]),
        "classify_count": (c.c_int, [c.c_void_p]),
        "classify_prob_at": (c.c_float, [c.c_void_p, c.c_int]),
        "classify_class_name": (c.c_char_p, [c.c_void_p, c.c_int]),
        "classify_result_free": (None, [c.c_void_p]),
    }
    for name, (result, arguments) in signatures.items():
        symbol = getattr(library, "aicore_yolo_" + name, None)
        if symbol is None and name in ("options_set_mask_policy",
                                       "options_get_mask_policy",
                                       "seg_canvas_mask_at"):
            continue
        symbol.restype, symbol.argtypes = result, arguments
    setter = getattr(library, "aicore_yolo_options_set_letterbox_auto", None)
    if setter is not None:
        setter.restype, setter.argtypes = None, [c.c_void_p, c.c_int]
    # Frozen old libraries validate the original mode only; a missing API does not mean mode 1 took effect.
    for name, arguments in (('options_set_attention_accumulation',
                             [c.c_void_p, c.c_int]),
                            ('context_attention_accumulation', [c.c_void_p])):
        symbol = getattr(library, 'aicore_yolo_' + name, None)
        if symbol is not None:
            symbol.restype, symbol.argtypes = c.c_int, arguments
    setter = getattr(library, "aicore_yolo_set_class_filter", None)
    if setter is not None:
        setter.restype, setter.argtypes = c.c_int, [
            c.c_void_p, c.POINTER(c.c_char_p), c.c_size_t
        ]
    return library


def infer(lib, args, rgb):
    csl = getattr(args, 'source_obb_profile', '') == 'yolov5_csl'
    if csl:
        lib.aicore_yolo_obb_polygon_at.restype = c.c_int
        lib.aicore_yolo_obb_polygon_at.argtypes = [
            c.c_void_p, c.c_int,
            c.POINTER(OrientedPolygon)
        ]
    view = ImageView(rgb.ctypes.data_as(c.POINTER(c.c_uint8)), rgb.shape[1],
                     rgb.shape[0], rgb.strides[0], 1)
    options = lib.aicore_yolo_options_new()
    if not options:
        raise RuntimeError("cannot allocate YOLO options")
    context, segmenter, classifier = None, None, None
    try:
        lib.aicore_yolo_options_set_device(options, args.backend.encode())
        lib.aicore_yolo_options_set_threads(options, args.threads)
        lib.aicore_yolo_options_set_conf_thres(options, args.confidence)
        lib.aicore_yolo_options_set_iou_thres(options,
                                              getattr(args, "iou", 0.7))
        canvas_h, canvas_w = getattr(args, 'source_canvas',
                                     (args.size, args.size))
        lib.aicore_yolo_options_set_input_size(options, canvas_w, canvas_h)
        if getattr(args, "reference_kind", "ultralytics") == "xanylabeling":
            lib.aicore_yolo_options_set_letterbox_auto(options, 0)
        segment = getattr(args, "task", "detect") == "seg"
        if segment:
            if lib.aicore_yolo_options_set_mask_policy(options, 2) != 0 or \
                    lib.aicore_yolo_options_get_mask_policy(options) != 2:
                raise RuntimeError(
                    "runtime rejected source probability mask policy")
        requested_mode = getattr(args, 'attention_accumulation', 0)
        setter = getattr(lib, 'aicore_yolo_options_set_attention_accumulation',
                         None)
        getter = getattr(lib, 'aicore_yolo_context_attention_accumulation',
                         None)
        if setter is None or getter is None:
            if requested_mode != 0:
                raise RuntimeError(
                    'runtime does not support explicit attention accumulation')
        elif setter(options, requested_mode) != 0:
            raise RuntimeError('runtime rejected attention accumulation mode')
        context = lib.aicore_yolo_load_opts(str(args.model).encode(), options)
        if not context or not lib.aicore_yolo_is_ready(context):
            raise RuntimeError(lib.aicore_yolo_last_error(context).decode())
        selected = getattr(args, "filter_class", [])
        if selected:
            setter = getattr(lib, "aicore_yolo_set_class_filter", None)
            names = (c.c_char_p *
                     len(selected))(*(name.encode() for name in selected))
            if setter is None or setter(context, names, len(selected)) != 0:
                raise RuntimeError("runtime rejected the class filter")
        configured_mode = getter(context) if getter is not None else 0
        if configured_mode != requested_mode:
            raise RuntimeError('loaded context attention accumulation mismatch')
        device = lib.aicore_yolo_context_device(context).decode()
        if args.backend.lower() not in device.lower():
            raise RuntimeError(f"requested {args.backend}, resolved {device}")
        if getattr(args, "sam2_model", None):
            for name, result, arguments in (("options_new", c.c_void_p,
                                             []), ("options_free", None,
                                                   [c.c_void_p]),
                                            ("options_set_device", None,
                                             [c.c_void_p, c.c_char_p
                                             ]), ("options_set_threads", None,
                                                  [c.c_void_p, c.c_int]),
                                            ("options_set_sam2_profile",
                                             c.c_int, [c.c_void_p, c.c_int]),
                                            ("load_opts", c.c_void_p,
                                             [c.c_char_p, c.c_void_p
                                             ]), ("is_ready", c.c_int,
                                                  [c.c_void_p
                                                  ]), ("last_error", c.c_char_p,
                                                       [c.c_void_p]),
                                            ("context_backend_name", c.c_char_p,
                                             [c.c_void_p]), ("free", None,
                                                             [c.c_void_p])):
                function = getattr(lib, "aicore_sam3_" + name)
                function.restype, function.argtypes = result, arguments
            lib.aicore_yolo_sam2_segment_image.restype = c.c_void_p
            lib.aicore_yolo_sam2_segment_image.argtypes = [
                c.c_void_p, c.c_void_p,
                c.POINTER(ImageView)
            ]
            sam_options = lib.aicore_sam3_options_new()
            if not sam_options:
                raise RuntimeError("cannot allocate SAM2 options")
            try:
                lib.aicore_sam3_options_set_device(sam_options,
                                                   args.backend.encode())
                lib.aicore_sam3_options_set_threads(sam_options, args.threads)
                if lib.aicore_sam3_options_set_sam2_profile(sam_options,
                                                            1) != 0:
                    raise RuntimeError(
                        "runtime rejected the SAM2 source profile")
                segmenter = lib.aicore_sam3_load_opts(
                    str(args.sam2_model).encode(), sam_options)
                if not segmenter or not lib.aicore_sam3_is_ready(segmenter):
                    raise RuntimeError(
                        lib.aicore_sam3_last_error(segmenter).decode())
            finally:
                lib.aicore_sam3_options_free(sam_options)
            args.sam2_device = lib.aicore_sam3_context_backend_name(
                segmenter).decode()
            if args.backend.lower() not in args.sam2_device.lower():
                raise RuntimeError("SAM2 resolved an unexpected backend")
        if args.classifier_model:
            for name, result, arguments in (("image", c.c_void_p, [
                    c.c_void_p, c.c_void_p,
                    c.POINTER(ImageView)
            ]), ("count", c.c_int, [c.c_void_p]), ("at", ClassifiedDetection, [
                    c.c_void_p, c.c_int
            ]), ("class_name", c.c_char_p,
                 [c.c_void_p, c.c_int]), ("result_free", None, [c.c_void_p])):
                function = getattr(lib, "aicore_yolo_detect_classify_" + name)
                function.restype, function.argtypes = result, arguments
            lib.aicore_yolo_options_set_input_size(options, 224, 224)
            classifier = lib.aicore_yolo_load_opts(
                str(args.classifier_model).encode(), options)
            if not classifier or not lib.aicore_yolo_is_ready(classifier):
                raise RuntimeError(
                    lib.aicore_yolo_last_error(classifier).decode())
            args.classifier_device = lib.aicore_yolo_context_device(
                classifier).decode()
            if args.backend.lower() not in args.classifier_device.lower():
                raise RuntimeError("classifier resolved an unexpected backend")
        hashes, durations, first = [], [], None
        for iteration in range(args.warmups + args.repeats):
            start = time.perf_counter()
            detections = []
            mask_bytes = b""
            if getattr(args, "task", "detect") == "classify":
                result = lib.aicore_yolo_classify_image(context, c.byref(view))
                if not result:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                try:
                    count = lib.aicore_yolo_classify_count(result)
                    names = [
                        lib.aicore_yolo_classify_class_name(result, k).decode()
                        for k in range(count)
                    ]
                    if names != args.class_names:
                        raise RuntimeError(
                            "native classification class ordering differs from the source"
                        )
                    detections = [
                        lib.aicore_yolo_classify_prob_at(result, k)
                        for k in range(count)
                    ]
                finally:
                    lib.aicore_yolo_classify_result_free(result)
            elif classifier:
                result = lib.aicore_yolo_detect_classify_image(
                    context, classifier, c.byref(view))
                if not result:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                try:
                    shapes = []
                    for index in range(
                            lib.aicore_yolo_detect_classify_count(result)):
                        row = lib.aicore_yolo_detect_classify_at(result, index)
                        box = row.detection
                        label = lib.aicore_yolo_detect_classify_class_name(
                            result, index)
                        if label is None:
                            raise RuntimeError(
                                "composed class name is unavailable")
                        shapes.append(
                            dict(label=label.decode(),
                                 shape_type="rectangle",
                                 points=[[box.x1, box.y1], [box.x2, box.y1],
                                         [box.x2, box.y2], [box.x1, box.y2]]))
                        detections.append([
                            box.x1, box.y1, box.x2, box.y2, box.score,
                            box.class_id
                        ])
                    args.candidate_classified_shapes = shapes
                    mask_bytes = json.dumps(shapes).encode()
                finally:
                    lib.aicore_yolo_detect_classify_result_free(result)
            elif segmenter:
                import numpy as np
                result = lib.aicore_yolo_sam2_segment_image(
                    context, segmenter, c.byref(view))
                if not result:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                masks, labels = [], []
                try:
                    for index in range(lib.aicore_yolo_seg_det_count(result)):
                        row = lib.aicore_yolo_seg_det_at(result, index)
                        detections.append([
                            row.x1, row.y1, row.x2, row.y2, row.score,
                            row.class_id
                        ])
                        name = lib.aicore_yolo_seg_det_class_name(result, index)
                        if name is None:
                            raise RuntimeError(
                                "composed class name is unavailable")
                        labels.append(name.decode())
                        plane = lib.aicore_yolo_seg_mask_at(result, index)
                        if not plane.data or (plane.width, plane.height) != \
                                (rgb.shape[1], rgb.shape[0]) or \
                                plane.row_stride_bytes < plane.width:
                            raise RuntimeError(
                                "invalid composed source-image mask")
                        data = c.string_at(
                            plane.data, plane.row_stride_bytes * plane.height)
                        mask = np.frombuffer(data, np.uint8).reshape(
                            plane.height,
                            plane.row_stride_bytes)[:, :plane.width].copy()
                        if not np.isin(mask, [0, 1]).all():
                            raise RuntimeError("composed mask is not binary")
                        masks.append(mask)
                        mask_bytes += mask.tobytes()
                    mask_bytes += json.dumps(labels).encode()
                finally:
                    lib.aicore_yolo_seg_result_free(result)
                if iteration == args.warmups:
                    args.candidate_sam2_labels = labels
                    args.candidate_sam2_masks = np.asarray(
                        masks, dtype=np.uint8).reshape(-1, *rgb.shape[:2])
            elif segment:
                import numpy as np
                result = lib.aicore_yolo_seg_image(context, c.byref(view))
                if not result:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                windows = []
                try:
                    for index in range(lib.aicore_yolo_seg_det_count(result)):
                        row = lib.aicore_yolo_seg_det_at(result, index)
                        detections.append([
                            row.x1, row.y1, row.x2, row.y2, row.score,
                            row.class_id
                        ])
                        window = lib.aicore_yolo_seg_canvas_mask_at(
                            result, index)
                        plane = window.plane
                        if not plane.data or min(plane.width, plane.height) <= 0 or \
                                plane.row_stride_bytes < plane.width or \
                                window.x < 0 or window.y < 0 or \
                                window.x + plane.width > window.canvas_width or \
                                window.y + plane.height > window.canvas_height:
                            raise RuntimeError(
                                "invalid borrowed canvas mask window")
                        data = c.string_at(
                            plane.data, plane.row_stride_bytes * plane.height)
                        if not np.isin(np.frombuffer(data, np.uint8),
                                       [0, 1]).all():
                            raise RuntimeError("native mask is not binary")
                        source = lib.aicore_yolo_seg_mask_at(result, index)
                        if (source.width, source.height) != (rgb.shape[1], rgb.shape[0]) or \
                                source.row_stride_bytes < source.width or not source.data:
                            raise RuntimeError(
                                "source-image mask contract changed")
                        mask_bytes += data + c.string_at(
                            source.data,
                            source.row_stride_bytes * source.height)
                        windows.append({
                            "width": plane.width,
                            "height": plane.height,
                            "stride": plane.row_stride_bytes,
                            "x": window.x,
                            "y": window.y,
                            "canvas_width": window.canvas_width,
                            "canvas_height": window.canvas_height,
                            "epsilon": .005,
                            "data": base64.b64encode(data).decode()
                        })
                finally:
                    lib.aicore_yolo_seg_result_free(result)
                if iteration == args.warmups:
                    args.candidate_windows = windows
            elif getattr(args, "task", "detect") == "pose":
                result = lib.aicore_yolo_pose_image(context, c.byref(view))
                if not result:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                try:
                    count = getattr(args, 'keypoint_count', 17)
                    if lib.aicore_yolo_pose_kpt_count(result) != count:
                        raise RuntimeError(
                            "native pose keypoint count differs from the source"
                        )
                    if getattr(args, 'source_pose_profile',
                               '') == 'yolov6_face':
                        expected_names = args.source_keypoint_names
                        names = [
                            lib.aicore_yolo_pose_kpt_name(result, k)
                            for k in range(count)
                        ]
                        if names != [name.encode() for name in expected_names] or \
                                lib.aicore_yolo_pose_annotation_style(result) != b'face_landmarks':
                            raise RuntimeError(
                                'native face annotation metadata differs from the source'
                            )
                        if lib.aicore_yolo_pose_kpt_name(result, -1) or \
                                lib.aicore_yolo_pose_kpt_name(result, count):
                            raise RuntimeError(
                                'out-of-range keypoint name is not null')
                    for index in range(lib.aicore_yolo_pose_det_count(result)):
                        row = lib.aicore_yolo_pose_det_at(result, index)
                        values = [
                            row.x1, row.y1, row.x2, row.y2, row.score,
                            row.class_id
                        ]
                        for k in range(count):
                            point = lib.aicore_yolo_pose_kpt_at(
                                result, index, k)
                            values.extend([point.x, point.y, point.visibility])
                        detections.append(values)
                finally:
                    lib.aicore_yolo_pose_result_free(result)
            elif getattr(args, "task", "detect") == "obb":
                result = lib.aicore_yolo_obb_image(context, c.byref(view))
                if not result:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                try:
                    polygons = []
                    for index in range(lib.aicore_yolo_obb_count(result)):
                        row = lib.aicore_yolo_obb_at(result, index)
                        detections.append([
                            row.cx, row.cy, row.w, row.h, row.score,
                            row.class_id, row.angle
                        ])
                        if csl:
                            polygon = OrientedPolygon()
                            if lib.aicore_yolo_obb_polygon_at(
                                    result, index, c.byref(polygon)) != 0:
                                raise RuntimeError(
                                    'native OBB polygon unavailable')
                            polygons.append(
                                [[polygon.xy[2 * k], polygon.xy[2 * k + 1]]
                                 for k in range(4)])
                    if csl:
                        args.candidate_polygons = polygons
                        mask_bytes = json.dumps(polygons).encode()
                finally:
                    lib.aicore_yolo_obb_result_free(result)
            else:
                if lib.aicore_yolo_detect_image(context, c.byref(view)) < 0:
                    raise RuntimeError(
                        lib.aicore_yolo_last_error(context).decode())
                for index in range(lib.aicore_yolo_detection_count(context)):
                    row = lib.aicore_yolo_detection_at(context, index)
                    detections.append([
                        row.x1, row.y1, row.x2, row.y2, row.score, row.class_id
                    ])
            if iteration >= args.warmups:
                durations.append((time.perf_counter() - start) * 1000)
                hashes.append(
                    hashlib.sha256(
                        json.dumps(detections).encode() +
                        mask_bytes).hexdigest())
                if first is None:
                    first = detections
        return first, device, hashes, durations, configured_mode
    finally:
        lib.aicore_yolo_free(classifier)
        if segmenter:
            lib.aicore_sam3_free(segmenter)
        lib.aicore_yolo_free(context)
        lib.aicore_yolo_options_free(options)


def compare_segment(args, report, rgb):
    """Compare original canvas masks and restored source polygons per instance."""
    import numpy as np
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    fixture = args.json_out.with_suffix(".mask-windows.json")
    polygons = args.json_out.with_suffix(".polygons.json")
    fixture.write_text(json.dumps(args.candidate_windows) + "\n")
    subprocess.run([
        str(args.polygon_probe), "--mask-fixture",
        str(fixture),
        str(polygons)
    ],
                   check=True)
    actual_polygons = json.loads(polygons.read_text())
    if len(actual_polygons) != len(args.candidate_windows):
        raise RuntimeError("contour probe result count mismatch")
    minimum_iou, maximum_distance, unmatched = 1., 0., 0
    for item in report["per_detection"]:
        if not item["matched"]:
            continue
        index, native = item["reference_index"], item["candidate_index"]
        window = args.candidate_windows[native]
        expected = args.reference_masks[index].astype(bool)
        if expected.shape != (window["canvas_height"], window["canvas_width"]):
            raise RuntimeError("source and native mask canvas mismatch")
        plane = np.frombuffer(base64.b64decode(window["data"]),
                              np.uint8).reshape(
                                  window["height"],
                                  window["stride"])[:, :window["width"]]
        actual = np.zeros(expected.shape, np.uint8)
        actual[window["y"]:window["y"] + window["height"],
               window["x"]:window["x"] + window["width"]] = plane
        union = np.logical_or(expected, actual).sum()
        iou = float(np.logical_and(expected, actual).sum() /
                    union) if union else 1.
        item["mask_iou"] = iou
        minimum_iou = min(minimum_iou, iou)
        points = np.asarray(actual_polygons[native],
                            dtype=np.float32).reshape(-1, 2)
        gain = min(window["canvas_height"] / rgb.shape[0],
                   window["canvas_width"] / rgb.shape[1])
        points[:, 0] += window["x"]
        points[:, 1] += window["y"]
        points[:, 0] -= (window["canvas_width"] - rgb.shape[1] * gain) / 2
        points[:, 1] -= (window["canvas_height"] - rgb.shape[0] * gain) / 2
        points /= gain
        points[:, 0] = points[:, 0].clip(0, rgb.shape[1])
        points[:, 1] = points[:, 1].clip(0, rgb.shape[0])
        actual_polygons[native] = points.tolist()
        source = np.asarray(args.reference_polygons[index]).reshape(-1, 2)
        # The pinned source omits a polygon when an instance mask is empty.
        # Matching absences have no closure or vertex distance to compare.
        if not len(points) and not len(source) and not union:
            item["polygon_absent_match"] = True
            item["polygon_vertex_count_match"] = True
            item["polygon_distance_px"] = 0.0
            continue
        closed = (len(points) >= 4 and len(source) >= 4 and
                  np.array_equal(points[0], points[-1]) and
                  np.array_equal(source[0], source[-1]))
        item["polygon_closed"] = closed
        if len(points) != len(source) or not closed:
            unmatched += 1
            item["polygon_vertex_count_match"] = False
            continue
        # O(V^2), small simplified contours: preserve cyclic ordering and
        # orientation; a nearest-point average could hide a missing vertex.
        # The repeated endpoint encodes closure, not another vertex. Include
        # it in the closure check above, then compare cyclic starts once each.
        distance = min(
            float(
                np.linalg.norm(source[:-1] -
                               np.roll(points[:-1], shift, axis=0),
                               axis=1).max())
            for shift in range(len(points) - 1))
        item["polygon_vertex_count_match"] = True
        item["polygon_distance_px"] = distance
        maximum_distance = max(maximum_distance, distance)
    report.update(minimum_mask_iou=minimum_iou,
                  maximum_polygon_distance_px=maximum_distance,
                  unmatched_polygons=unmatched,
                  official_polygons=args.reference_polygons,
                  candidate_polygons=actual_polygons,
                  polygon_probe_sha256=digest(args.polygon_probe),
                  mask_policy="sigmoid-proto-crop-bilinear-probabilities",
                  mask_fixture_sha256=digest(fixture))


def compare_tagging_components(args, report, rgb):
    """Compare original RAM weights on every exactly matched integer crop.

    This is joint component truth, not a repaired-wrapper reference. Original
    YOLOv5-RAM fails uint8 in-place division. Its component truth uses the
    pinned base RAM preprocessor, and never repairs or executes that wrapper.
    """
    from PIL import Image
    import yaml
    config_path = args.source / "anylabeling/configs/auto_labeling" / args.source_config
    config = yaml.safe_load(config_path.read_text())
    if config["type"] not in ("yolov5_ram", "yolow_ram"):
        raise RuntimeError(
            "tagging consumer requires an original composite config")
    probe = args.tagging_probe
    for path in (args.tagging_model, args.tagging_checkpoint, probe):
        if not path or not path.is_file():
            raise FileNotFoundError(f"missing composite tagging input: {path}")
    if digest(args.tagging_checkpoint) != args.tagging_checkpoint_sha256:
        raise RuntimeError("composite tagging checkpoint pin mismatch")
    directory = args.json_out.with_suffix(".tagging")
    directory.mkdir(parents=True, exist_ok=True)
    rows, mismatch = [], 0
    wrapper_gap = "uint8_inplace_divide" if config[
        "type"] == "yolov5_ram" else None
    for match in report["per_detection"]:
        if not match["matched"]:
            mismatch += 1
            continue
        expected = report["official_detections"][match["reference_index"]]
        candidate = report["candidate_detections"][match["candidate_index"]]
        original_box, native_box = list(map(int, expected[:4])), list(
            map(int, candidate[:4]))
        if original_box != native_box:
            mismatch += 1
            rows.append(
                dict(reference_index=match["reference_index"],
                     source_box=original_box,
                     candidate_box=native_box,
                     error="integer crop endpoints differ"))
            continue
        x1, y1, x2, y2 = native_box
        if not (0 <= x1 < x2 <= rgb.shape[1] and 0 <= y1 < y2 <= rgb.shape[0]):
            raise RuntimeError("invalid source half-open integer crop")
        image = directory / f"crop-{match['reference_index']}.png"
        Image.fromarray(rgb[y1:y2, x1:x2]).save(image)
        command = [
            sys.executable,
            str(
                Path(__file__).resolve().parents[1] /
                "tagging/demo_reference_probe.py"), "--probe",
            str(probe), "--model",
            str(args.tagging_model), "--backend", args.backend, "--image",
            str(image), "--threads",
            str(args.threads), "--resize-mode", "1", "--annotation-upstream",
            str(args.source), "--annotation-checkpoint",
            str(args.tagging_checkpoint), "--annotation-checkpoint-sha256",
            args.tagging_checkpoint_sha256, "--warmup",
            str(args.warmups), "--repeat",
            str(args.repeats)
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        log = image.with_suffix(".log")
        log.write_text(result.stdout + "\n" + result.stderr)
        if result.returncode not in (0, 1) or not result.stdout.strip():
            raise RuntimeError(f"tagging reference failed: {log}")
        value = json.loads(result.stdout.strip().splitlines()[-1])
        if any(key not in value
               for key in ("selected_tag_mismatch_count", "original_tag_match",
                           "stable", "pass", "token_hash")):
            raise RuntimeError(
                f"missing original selected-tag comparison: {log}")
        rows.append(
            dict(reference_index=match["reference_index"],
                 source_box=original_box,
                 candidate_box=native_box,
                 crop_sha256=digest(image),
                 report=value,
                 exit_code=result.returncode))
    selected_mismatch = sum(
        row.get("report", {}).get("selected_tag_mismatch_count", 0)
        for row in rows)
    stable = all(row.get("report", {}).get("stable", False) for row in rows)
    passing = (
        mismatch == 0 and selected_mismatch == 0 and stable and
        len(rows) == report["reference_count"] and
        report["unmatched_candidate"] == 0 and all(
            row.get("exit_code") == 0 and row.get("report", {}).get("pass") and
            row.get("report", {}).get("original_tag_match") == 1
            for row in rows))
    report.update(
        tagging_component_scope=
        "Original detector and RAM component weights on identical crops; original wrapper failure retained separately",
        source_wrapper_gap=wrapper_gap,
        full_source_wrapper_acceptance=False,
        tagging_model_sha256=digest(args.tagging_model),
        tagging_checkpoint_sha256=args.tagging_checkpoint_sha256,
        tagging_checkpoint_url=config["tag_model_path"],
        tagging_probe_sha256=digest(probe),
        integer_crop_mismatch_count=mismatch,
        selected_tag_mismatch_count=selected_mismatch,
        joint_component_pass=passing,
        tagging_components=rows)
    report["token_hash"] = hashlib.sha256(
        json.dumps([
            report["token_hash"],
            [row.get("report", {}).get("token_hash") for row in rows]
        ],
                   separators=(",", ":")).encode()).hexdigest()
    report["stable"] = report["stable"] and stable
    report["pass"] = report["pass"] and passing and stable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime = parser.add_mutually_exclusive_group(required=True)
    runtime.add_argument("--library", type=Path)
    runtime.add_argument("--build", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--reference-kind",
                        choices=("ultralytics", "xanylabeling"),
                        default="ultralytics")
    parser.add_argument("--source-config", default="yolov8s.yaml")
    parser.add_argument("--task",
                        choices=("detect", "pose", "obb", "seg", "classify"),
                        default="detect")
    parser.add_argument(
        "--polygon-probe",
        type=Path,
        help="Built qAnyLabeling mask-contour probe, required for segmentation")
    parser.add_argument("--tagging-model", type=Path)
    parser.add_argument("--tagging-checkpoint", type=Path)
    parser.add_argument("--tagging-checkpoint-sha256")
    parser.add_argument("--tagging-probe", type=Path)
    parser.add_argument("--classifier-model", type=Path)
    parser.add_argument("--classifier-checkpoint", type=Path)
    parser.add_argument("--classifier-checkpoint-sha256")
    parser.add_argument("--sam2-model", type=Path)
    parser.add_argument("--sam2-encoder", type=Path)
    parser.add_argument("--sam2-encoder-sha256")
    parser.add_argument("--sam2-decoder", type=Path)
    parser.add_argument("--sam2-decoder-sha256")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--backend",
                        choices=("cpu", "cuda", "vulkan"),
                        required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument(
        "--attention-accumulation",
        type=int,
        choices=(0, 1),
        default=0,
        help=
        "PSA accumulation request: 0 retains upstream, 1 requests F32; storage types are unchanged"
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--filter-class", action="append", default=[])
    parser.add_argument(
        "--synthetic-negative",
        action="store_true",
        help=
        "Use a zero RGB image with the real input's dimensions on both sides")
    parser.add_argument(
        "--canonical-canvas",
        action="store_true",
        help=
        "Diagnostic: both sides consume the same official LetterBox uint8 canvas, isolating resize differences"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if args.tagging_model and (args.task != "detect" or
                               args.reference_kind != "xanylabeling" or
                               not args.tagging_checkpoint or
                               not args.tagging_checkpoint_sha256 or
                               not args.tagging_probe):
        parser.error(
            "composite tagging requires source detection, checkpoint pin and probe"
        )
    sam2_inputs = (args.sam2_model, args.sam2_encoder, args.sam2_encoder_sha256,
                   args.sam2_decoder, args.sam2_decoder_sha256)
    if any(sam2_inputs) and (not all(sam2_inputs) or args.task != "detect" or
                             args.reference_kind != "xanylabeling" or
                             args.tagging_model):
        parser.error(
            "SAM2 composition requires source detection and both pinned exports"
        )
    classifier_inputs = (args.classifier_model, args.classifier_checkpoint,
                         args.classifier_checkpoint_sha256)
    if any(classifier_inputs) and (not all(classifier_inputs) or
                                   args.task != "detect" or
                                   args.reference_kind != "xanylabeling" or
                                   args.tagging_model or args.sam2_model):
        parser.error(
            "classifier composition requires source detection and pinned checkpoint"
        )
    if not args.source:
        print(
            "official source unavailable: configure --reference ultralytics=PATH",
            file=sys.stderr)
        return 77
    args.source = Path(args.source)
    if args.build:
        args.library = runtime_library(args.build)
    for path in (args.library, args.model, args.image, args.checkpoint,
                 args.source):
        if not path.exists():
            print(f"reference asset unavailable: {path}", file=sys.stderr)
            return 77
    if args.repeats < 1 or args.warmups < 0 or args.size <= 0:
        parser.error("invalid repeat/warmup/canvas size")
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1 or args.threads < 1:
        parser.error("invalid confidence/IoU/thread count")
    if args.reference_kind == "xanylabeling" and args.canonical_canvas:
        parser.error("source acceptance requires the original decoded image")
    if args.task == "seg" and (not args.polygon_probe or
                               not args.polygon_probe.is_file()):
        parser.error("segmentation requires the owning Qt polygon probe")
    if args.task != "detect" and args.reference_kind != "xanylabeling":
        parser.error(
            "pose/OBB/segment source acceptance requires the pinned X-AnyLabeling methods"
        )
    identity = source_identity(
        args.source, args.source_revision, "anylabeling"
        if args.reference_kind == "xanylabeling" else "ultralytics")
    actual_revision = identity["source_revision"]
    if digest(args.checkpoint) != args.checkpoint_sha256:
        raise RuntimeError("official checkpoint pin mismatch")
    if args.classifier_model:
        if not args.classifier_model.is_file() or digest(
                args.classifier_checkpoint
        ) != args.classifier_checkpoint_sha256:
            raise RuntimeError("classifier checkpoint/model identity mismatch")
    if args.sam2_model:
        for path, expected in ((args.sam2_encoder, args.sam2_encoder_sha256),
                               (args.sam2_decoder, args.sam2_decoder_sha256)):
            if digest(path) != expected:
                raise RuntimeError("official SAM2 export pin mismatch: " +
                                   str(path))
        if not args.sam2_model.is_file():
            raise FileNotFoundError(args.sam2_model)
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(args.image).convert("RGB")).copy()
    if args.synthetic_negative:
        rgb.fill(0)
    decoded_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
    if args.canonical_canvas:
        from ultralytics.data.augment import LetterBox
        rgb = LetterBox(args.size, auto=True, stride=32)(image=rgb)
    if args.reference_kind == "xanylabeling":
        reference, canvas, provenance = xanylabeling_reference(args, rgb)
        identity.update(provenance)
    else:
        import torch
        from ultralytics import YOLO
        import ultralytics
        if not Path(ultralytics.__file__).resolve().is_relative_to(
                args.source.resolve()):
            raise RuntimeError("wrong ultralytics module loaded")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        # Original checkpoint inference uses stride-reduced rectangular padding.
        model = YOLO(str(args.checkpoint))
        official = model.predict(
            source=rgb[:, :, ::-1].copy(),
            imgsz=args.size,
            rect=True,
            conf=args.confidence,
            iou=args.iou,
            max_det=300,
            # A resolved device preserves the requested
            # thread budget in upstream select_device.
            device=torch.device("cpu"),
            verbose=False)[0]
        identity["reference_intra_op_threads"] = torch.get_num_threads()
        identity["reference_inter_op_threads"] = torch.get_num_interop_threads()
        if (torch.get_num_threads() != args.threads or
                torch.get_num_interop_threads() != 1):
            raise RuntimeError("official reference changed its thread budget")
        reference = official.boxes.data.cpu().numpy().astype(float).tolist()
        canvas = list(
            model.predictor.pre_transform([rgb[:, :, ::-1]])[0].shape[:2])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from runtime_environment import load_shared_library
    lib = bind(load_shared_library(args.library))
    args.source_pose_profile = identity.get('pose_profile', '')
    args.source_keypoint_names = identity.get('keypoint_names', [])
    args.source_obb_profile = identity.get('obb_profile', '')
    candidate, device, hashes, times, configured_mode = infer(lib, args, rgb)
    quant = next((q for q in ("f32", "f16", "q8_0")
                  if f"-{q}." in args.model.name.lower()), None)
    if quant is None:
        raise RuntimeError("model quantization must be explicit: f32/f16/q8_0")
    if args.task == "classify":
        if len(reference) != len(candidate) or not reference:
            raise RuntimeError("classification result dimensions differ")
        expected, actual = np.asarray(reference), np.asarray(candidate)
        valid = bool(
            np.isfinite([expected, actual]).all() and
            min(expected.min(), actual.min()) >= 0 and
            max(expected.max(), actual.max()) <= 1 and
            abs(expected.sum() - 1) <= 1e-5 and abs(actual.sum() - 1) <= 1e-5)
        label = args.class_names[int(actual.argmax())]
        flags = {name: name == label for name in args.class_names}
        report = {
            "reference_count": len(reference),
            "candidate_count": len(candidate),
            "probabilities_valid": valid,
            "maximum_probability_error": float(np.abs(expected - actual).max()),
            "top1_match": int(expected.argmax()) == int(actual.argmax()),
            "flags_match": flags == identity["flags"],
            "predicted_label": label,
            "candidate_flags": flags
        }
    else:
        report = compare(reference,
                         candidate,
                         pose=args.task == "pose",
                         obb=args.task == "obb",
                         keypoint_count=getattr(args, 'keypoint_count', 17))
    report.update({
        "reference_id":
            f"{args.reference_kind}@{actual_revision}:{args.checkpoint_sha256}",
        "source_provenance":
            identity,
        "runtime_sha256":
            digest(args.library),
        "model_sha256":
            digest(args.model),
        "image_sha256":
            digest(args.image),
        "decoded_sha256":
            decoded_hash,
        "pixel_sha256":
            hashlib.sha256(rgb.tobytes()).hexdigest(),
        "input_mode":
            "canonical_canvas" if args.canonical_canvas else "decoded_image",
        "device":
            device,
        "quantization":
            quant,
        "attention_accumulation_requested":
            args.attention_accumulation,
        "attention_accumulation_configured":
            configured_mode,
        "attention_accumulation":
            "f32" if configured_mode == 1 else "upstream",
        "attention_options_api":
            hasattr(lib, 'aicore_yolo_options_set_attention_accumulation'),
        "filter_classes":
            args.filter_class,
        "requested_size":
            args.size,
        "letterbox_auto":
            args.reference_kind != "xanylabeling",
        "canvas":
            canvas,
        "synthetic_negative":
            args.synthetic_negative,
        "confidence":
            args.confidence,
        "iou":
            args.iou,
        "warmups":
            args.warmups,
        "task":
            args.task,
        "repeats":
            args.repeats,
        "token_hash":
            hashes[0],
        "stable":
            len(set(hashes)) == 1,
        "e2e_p50_ms":
            float(np.percentile(times, 50)),
        "e2e_p95_ms":
            float(np.percentile(times, 95)),
        "official_detections":
            reference,
        "candidate_detections":
            candidate
    })
    if args.task == "classify":
        report["pass"] = (report["stable"] and report["probabilities_valid"] and
                          report["top1_match"] and report["flags_match"] and
                          report["maximum_probability_error"]
                          <= (0.005 if quant == "f32" else 0.02))
    else:
        # Retain every existing per-box bound; averages must not hide errors.
        report["pass"] = (report["stable"] and
                          report["unmatched_reference"] == 0 and
                          report["unmatched_candidate"] == 0 and
                          (not args.synthetic_negative or not reference) and
                          report["maximum_score_error"]
                          <= (0.005 if quant == "f32" else 0.02) and
                          report["maximum_center_error_px"]
                          <= (1.0 if quant == "f32" else 2.5))
    if args.task == "pose":
        # Preserve the existing per-box limits; additionally bound every
        # keypoint, including occluded ones, and every visibility value.
        report["pass"] = (report["pass"] and
                          report["invalid_keypoints"] == 0 and
                          report["maximum_keypoint_error_px"]
                          <= (2.0 if quant == "f32" else 5.0) and
                          report["maximum_visibility_error"]
                          <= (0.005 if quant == "f32" else 0.02))
        if identity.get('pose_profile') == 'yolov6_face':
            # Source shapes expose rounded integers in reverse-NMS order.
            # The generic pose distance bound alone cannot certify this UI
            # contract, even when the predicted landmarks are close.
            report['ordered_source_geometry_match'] = (
                len(reference) == len(candidate) and
                all(expected[:4] == actual[:4] and expected[5:] == actual[5:]
                    for expected, actual in zip(reference, candidate)))
            report['pass'] = report['pass'] and report[
                'ordered_source_geometry_match']
    if args.task == "obb":
        report["pass"] = (report["pass"] and report["maximum_size_error_px"]
                          <= (2.0 if quant == "f32" else 5.0) and
                          report["maximum_angle_error_rad"]
                          <= (0.005 if quant == "f32" else 0.02))
        if identity.get('obb_profile') == 'yolov5_csl':
            # Class-matched IoU alone cannot certify source vertex order or
            # the first-edge direction. Check the ordered typed polygons too.
            errors = []
            ordered = len(reference) == len(candidate) == len(
                args.candidate_polygons)
            for expected, actual, points, shape in zip(
                    reference, candidate, args.candidate_polygons,
                    identity['source_shapes']):
                x, y, w, h, score, cls, angle = actual
                ordered = ordered and cls == expected[5]
                errors.extend(
                    math.hypot(a[0] - b[0], a[1] - b[1])
                    for a, b in zip(points, shape['points']))
                ordered = ordered and abs(
                    (angle - shape['direction'] + math.pi) %
                    (2 * math.pi) - math.pi) <= .005
            report['ordered_source_geometry_match'] = ordered
            report['maximum_ordered_vertex_error_px'] = max(errors, default=0.0)
            report['candidate_polygons'] = args.candidate_polygons
            report['pass'] = (report['pass'] and ordered and
                              report['maximum_ordered_vertex_error_px'] <= 1)
    if args.task == "seg":
        compare_segment(args, report, rgb)
        report["pass"] = (report["pass"] and report["minimum_mask_iou"]
                          >= (.995 if quant == "f32" else .98) and
                          report["maximum_polygon_distance_px"]
                          <= (2 if quant == "f32" else 5) and
                          report["unmatched_polygons"] == 0)
    if args.tagging_model:
        compare_tagging_components(args, report, rgb)
    if args.sam2_model:
        minimum = 1.
        ordered = (len(reference) == len(candidate) and
                   args.candidate_sam2_labels
                   == [shape['label'] for shape in identity['source_shapes']])
        for row in report["per_detection"]:
            ordered = ordered and row["matched"] and \
                row["reference_index"] == row.get("candidate_index")
            if not row["matched"]:
                continue
            expected = args.reference_sam2_masks[row["reference_index"]] > 0
            actual = args.candidate_sam2_masks[row["candidate_index"]] > 0
            union = np.logical_or(expected, actual).sum()
            row["mask_iou"] = float(
                np.logical_and(expected, actual).sum() / union) if union else 1.
            minimum = min(minimum, row["mask_iou"])
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        masks = args.json_out.with_suffix(".sam2-masks.npz")
        np.savez_compressed(masks,
                            reference=args.reference_sam2_masks,
                            candidate=args.candidate_sam2_masks)
        report.update(minimum_mask_iou=minimum,
                      ordered_composition_equal=ordered,
                      sam2_model_sha256=digest(args.sam2_model),
                      sam2_device=args.sam2_device,
                      sam2_masks_sha256=digest(masks))
        report["pass"] = report["pass"] and ordered and minimum >= .98
    if args.classifier_model:
        ordered = args.candidate_classified_shapes == identity[
            "ordered_source_shapes"]
        report.update(ordered_composition_equal=ordered,
                      classifier_model_sha256=digest(args.classifier_model),
                      classifier_device=args.classifier_device,
                      candidate_shapes=args.candidate_classified_shapes)
        report["pass"] = report["pass"] and ordered
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
