#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Inventory pinned GGUF/ONNX pairs and benchmark supported paired adapters.

Dry-run performs metadata and filesystem inspection only. It never loads a model,
imports ONNX Runtime, downloads assets, builds targets, or initializes a backend.
The native catalog dumper only enumerates catalog records. Cached filename
matches without an authenticated manifest pairing are explicitly NOT ready.

Timing covers preprocess, synchronous inference and typed result extraction on
both sides, with image decoding and model loading outside the timed loops.
Execution adapters are enabled only when a family-specific paired worker exists;
metadata discovery never promotes a cached filename into an executable pair.
"""
from __future__ import annotations

import argparse
import ast
import __future__
import copy
import types
import ctypes as C
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'core/AICore/scripts'))
from runtime_environment import binary_runtime_directories, prepend_runtime_paths

import validate_all as validation

FAMILIES = ('yolo', 'sam3', 'dfine', 'rfdetr', 'ocr', 'rmbg', 'depth', 'upn',
            'dwpose')
SOURCE = Path('/home/ludahai/develop/code/github/dl/X-AnyLabeling-GGML')
REVISION = '52017c623014d5c8f23bce90761d9f1df9a8a9e1'


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--build', type=Path, default=Path('build_app'))
    result.add_argument('--backend',
                        choices=('cuda', 'vulkan', 'cpu'),
                        default='cuda')
    result.add_argument('--families', default=','.join(FAMILIES))
    result.add_argument('--models', default='*')
    result.add_argument('--warmups', type=int, default=3)
    result.add_argument('--iters', type=int, default=10)
    result.add_argument('--threads', type=int, choices=range(1, 5), default=4)
    result.add_argument('--ort-python',
                        type=Path,
                        default=Path('/home/ludahai/anaconda3/envs/'
                                     'xanylabeling/bin/python'))
    result.add_argument('--dry-run', action='store_true')
    result.add_argument('--output-json',
                        type=Path,
                        default=Path('ggml_vs_onnx.json'))
    result.add_argument('--output-md',
                        type=Path,
                        default=Path('ggml_vs_onnx.md'))
    result.add_argument('--assets',
                        type=Path,
                        default=Path.home() / 'cloudViewer_data/extract')
    result.add_argument('--source', type=Path, default=SOURCE)
    result.add_argument('--worker',
                        choices=('native', 'onnx'),
                        help=argparse.SUPPRESS)
    result.add_argument('--pair-json', type=Path, help=argparse.SUPPRESS)
    return result


def timing(samples):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError('latencies must be finite and positive')
    ordered = sorted(samples)
    rank = (len(ordered) - 1) * .95
    lo, hi = math.floor(rank), math.ceil(rank)
    return {
        'p50_ms': statistics.median(ordered),
        'p95_ms': ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo),
        'samples_ms': samples
    }


def aggregate(native, onnx, metrics, checks):
    left, right = timing(native), timing(onnx)
    failures = []
    operations = {
        '<=': lambda x, y: x <= y,
        '>=': lambda x, y: x >= y,
        '==': lambda x, y: x == y
    }
    operations.update({'>': lambda x, y: x > y, '<': lambda x, y: x < y})
    for check in checks:
        value = metrics.get(check['metric'])
        operation = operations.get(check['op'])
        if (not isinstance(value, (int, float)) or not math.isfinite(value) or
                operation is None or not operation(value, check['value'])):
            failures.append(check['metric'])
    return {
        'ggml': left,
        'onnx': right,
        'speedup': right['p50_ms'] / left['p50_ms'],
        'metrics': metrics,
        'failed_checks': failures,
        'verdict': 'PASS' if checks and not failures else 'FAIL'
    }


def markdown(report):
    lines = [
        '# GGML vs official ONNX paired benchmark', '',
        f"Mode: {report['mode']}; backend: {report['backend']}; "
        f"verdict: {report['verdict']}", '',
        'Ready means launch prerequisites exist; hashes and providers are '
        'verified before inference. Dry-run is not accuracy acceptance.', '',
        '| Family / model | Readiness | GGUF | Pinned ONNX | Missing |',
        '| --- | --- | --- | --- | --- |'
    ]
    for row in report['pairs']:
        cells = [
            row['family'] + ' / ' + row['model'], row['status'],
            row.get('gguf', ''), ', '.join(row['onnx']),
            '; '.join(row['missing'])
        ]
        lines.append('| ' + ' | '.join(
            str(x).replace('|', '\\|').replace('\n', ' ') for x in cells) +
                     ' |')
    lines += [
        '', '| Model | GGML p50/p95 ms | ONNX p50/p95 ms | Speedup | '
        'Accuracy |', '| --- | --- | --- | --- | --- |'
    ]
    for row in report.get('results', []):
        lines.append(f"| {row['model']} | {row['ggml']['p50_ms']:.3f} / "
                     f"{row['ggml']['p95_ms']:.3f} | "
                     f"{row['onnx']['p50_ms']:.3f} / "
                     f"{row['onnx']['p95_ms']:.3f} | {row['speedup']:.3f} | "
                     f"{row['verdict']} |")
    return '\n'.join(lines) + '\n'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def task_family(task, model):
    if 'dwpose' in model or 'dw-ll' in model:
        return 'dwpose'
    if 'upn' in model:
        return 'upn'
    return task


def fixture_mapping(args):
    """Read the validation CLI defaults without preparing or loading assets."""
    with patch.object(sys, 'argv', [
            'validate_all.py', '--assets',
            str(args.assets), '--build',
            str(args.build)
    ]):
        defaults = validation.parse_args()
    mapping = {
        key: str(value)
        for key, value in vars(defaults).items()
        if isinstance(value, (str, Path, int, float))
    }
    # These aliases are used by external manifests; the canonical manifest
    # currently spells their fixture paths explicitly.
    mapping.update(rmbg_image=str(args.assets /
                                  'objects_detection_data/images/bus.jpg'),
                   ocr_image=str(args.assets /
                                 'ppocr_testdata/tables/ppstructure_table.jpg'))
    return mapping


def argument(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def pair_artifacts(scenario, manifest, resolve):
    """Collect only explicitly paired, SHA-pinned ONNX artifacts."""
    argv = scenario.get('args', [])
    inputs = {item['id']: item for item in manifest.get('input_assets', [])}
    pinned = {}
    for identity in scenario.get('input_ids', []):
        item = inputs.get(identity, {})
        path = item.get('relative_path', '')
        if path.endswith('.onnx'):
            pinned[resolve('{assets}/' + path)] = item.get('sha256', '')
    result = []
    for flag in ('onnx', 'checkpoint', 'encoder-onnx', 'decoder-onnx',
                 'source'):
        value = argument(argv, '--' + flag)
        if not value or not value.endswith('.onnx'):
            continue
        path = resolve(value)
        sha = argument(argv, '--' + flag + '-sha256', pinned.get(path))
        if path in pinned and sha != pinned[path]:
            raise ValueError('conflicting ONNX pins: ' + path)
        result.append({'role': flag, 'path': path, 'sha256': sha or ''})
    # Multi-artifact scenarios sometimes refer to the cached files only by id.
    for path, sha in pinned.items():
        if path not in {item['path'] for item in result}:
            result.append({'role': 'input', 'path': path, 'sha256': sha})
    # Reject the entire bundle when even one declared graph lacks a valid pin.
    if any(
            len(x['sha256']) != 64 or any(c not in '0123456789abcdef'
                                          for c in x['sha256'].lower())
            for x in result):
        return []
    return result


def adapter_kind(family, scenario):
    if not scenario:
        return None
    argv = scenario.get('args', [])
    probe = Path(argv[0]).name if argv else ''
    if family == 'dfine' and scenario['id'] in ('dfine-s-obj2coco-f32',
                                                'dfine-m-obj2coco-f32',
                                                'dfine-l-obj2coco-f32',
                                                'dfine-x-obj2coco-f32'):
        return 'dfine'
    if family == 'rfdetr' and probe == 'probe_rfdetr_source.py':
        return 'rfdetr'
    if family == 'yolo' and probe == 'test_yolo_official_reference.py':
        config = argument(argv, '--source-config', '')
        task = argument(argv, '--task', 'detect')
        if (config.startswith(('yolov8', 'yolo11')) and
                not any(x in config for x in ('sam', 'ram', 'track', 'cls')) and
                task in ('detect', 'pose', 'obb')):
            return 'yolo'
    if family == 'ocr' and probe == 'run_ocr_source_pipeline.py':
        if '--ground-truth' not in argv and '--selected-regions' not in argv:
            return 'ocr'
    if family == 'sam3' and scenario['id'].startswith(
        ('sam3-original-', 'sam3-yolov5-mobile-682-')):
        if '--text' in argv and argument(argv, '--text') == '':
            return 'sam3'
    if family == 'rmbg' and probe == 'probe_rmbg_source.py':
        return 'rmbg'
    return None


def inspect_pairs(args, manifest, catalog, cached_onnx):
    families = {x.strip() for x in args.families.split(',') if x.strip()}
    unknown = families - set(FAMILIES)
    if unknown:
        raise ValueError('unknown families: ' + ', '.join(sorted(unknown)))
    filters = [x.strip() for x in args.models.split(',') if x.strip()]
    rows = []
    mapping = fixture_mapping(args)
    for asset in catalog:
        model = str(asset.relative_path)
        family = task_family(asset.task, model)
        if family not in families or not any(
                fnmatch.fnmatchcase(model, x) or
                fnmatch.fnmatchcase(Path(model).name, x) for x in filters):
            continue
        scenarios = [
            s for s in manifest['scenarios'] if s['task'] == asset.task and any(
                fnmatch.fnmatchcase(model, g)
                for g in validation._scenario_accuracy_patterns(s))
        ]
        mapping['model'] = str(args.assets / model)
        resolve = lambda value: value.format_map(mapping)
        explicit = [(scenario, pair_artifacts(scenario, manifest, resolve))
                    for scenario in scenarios]
        explicit = [(scenario, artifacts)
                    for scenario, artifacts in explicit
                    if artifacts]

        # Prefer a supported, fully cached scenario over a missing first row.
        def preference(item):
            scenario, artifacts = item
            image = argument(scenario.get('args', []), '--image')
            return (bool(adapter_kind(family, scenario)),
                    all(Path(x['path']).is_file() for x in artifacts),
                    bool(image and Path(resolve(image)).is_file()),
                    not any(x in scenario['id'] for x in ('negative', 'black')))

        selected = max(explicit, key=preference) if explicit else (None, [])
        scenario, artifacts = selected
        native = args.assets / model
        missing = []
        if args.backend not in ('cpu', 'cuda'):
            missing.append('ORT supports only explicit cpu/cuda comparison')
        if not native.is_file():
            missing.append('GGUF cache')
        onnx = [item['path'] for item in artifacts]
        sha = artifacts[0]['sha256'] if artifacts else None
        argv = scenario.get('args', []) if scenario else []
        image_arg = argument(argv, '--image')
        image = resolve(image_arg) if image_arg else (
            mapping['ocr_image']
            if adapter_kind(family, scenario) == 'ocr' else None)
        if not onnx:
            missing.append('explicit pinned ONNX pair / input mapping')
        elif any(not Path(path).is_file() for path in onnx):
            missing.append('pinned ONNX cache')
        if not image or not Path(image).is_file():
            missing.append('paired image fixture')
        adapter = adapter_kind(family, scenario)
        if not adapter:
            missing.append('paired timing adapter')
        library = args.build.resolve() / 'bin/libAICore.so'
        if not library.is_file():
            missing.append('libAICore')
        if not args.ort_python.is_file():
            missing.append('ORT interpreter')
        source_file = {
            'dfine': 'dfine.py',
            'rfdetr': 'rfdetr.py',
            'rmbg': 'rmbg.py',
            'yolo': '__base__/yolo.py',
            'ocr': 'ppocr_v4.py',
            'sam3': 'sam_onnx.py'
        }.get(adapter)
        if source_file and not (args.source /
                                'anylabeling/services/auto_labeling' /
                                source_file).is_file():
            missing.append('pinned official source')
        companions = []
        dictionary = None
        if adapter == 'ocr':
            stem = argument(argv, '--stem')
            quant = argument(argv, '--quant', 'f32')
            det_quant = argument(argv, '--det-quant', quant)
            detector = 'ppocrv4-source' if stem == 'ppocrv3-japan' else stem
            names = [
                f'{detector}-det-{det_quant}.gguf', f'{stem}-rec-{quant}.gguf',
                f'ppocr-cls-{quant}.gguf'
            ]
            for name in names:
                entry = next(
                    (x for x in catalog if Path(x.relative_path).name == name),
                    None)
                if not entry or not (args.assets /
                                     entry.relative_path).is_file():
                    missing.append('OCR companion GGUF: ' + name)
                elif entry:
                    companions.append(
                        dict(path=str(args.assets / entry.relative_path),
                             sha256=entry.sha256))
            pins = json.loads(
                (REPO / 'core/AICore/tools/ocr_onnx_sources.json').read_text())
            rec = next((x for x in artifacts if '_rec_infer' in x['path']),
                       None)
            pin = next((x.get('dictionary')
                        for x in pins['assets']
                        if rec and x['name'] == Path(rec['path']).name), None)
            if pin:
                value = argument(argv, '--dictionary')
                path = Path(
                    resolve(value)) if value else args.source / pin['path']
                dictionary = dict(path=str(path), sha256=pin['sha256'])
            if not dictionary or not Path(dictionary['path']).is_file():
                missing.append('pinned OCR dictionary')
            if len(artifacts) != 3:
                missing.append('OCR det/rec/cls ONNX bundle')
        if adapter == 'sam3' and (
                len(artifacts) != 2 or
                not any('encoder' in x['path'] for x in artifacts) or
                not any('decoder' in x['path'] for x in artifacts)):
            missing.append('SAM encoder/decoder ONNX bundle')
        stem = Path(model).stem
        for suffix in ('-source-f32', '-q8_0', '-f16', '-f32'):
            stem = stem.removesuffix(suffix)
        candidates = [str(p) for p in cached_onnx if stem in p.stem]
        binaries = [
            str(p)
            for p in (args.build / 'bin').glob(f'**/*{asset.task}*')
            if p.is_file() and os.access(p, os.X_OK)
        ]
        rows.append({
            'family': family,
            'model': model,
            'gguf': str(native),
            'gguf_sha256': asset.sha256,
            'onnx': onnx,
            'onnx_sha256': sha,
            'artifacts': artifacts,
            'adapter': adapter,
            'companions': companions,
            'dictionary': dictionary,
            'scenario_args': argv,
            'onnx_candidates': candidates,
            'image': image,
            'library': str(library),
            'scenario': scenario['id'] if scenario else None,
            'checks': scenario['accuracy']['checks'] if scenario else [],
            'binaries': binaries,
            'status': 'MISSING' if missing else 'READY',
            'missing': missing
        })
    for family in sorted(families - {row['family'] for row in rows}):
        rows.append({
            'family': family,
            'model': '(no catalog entry)',
            'gguf': '',
            'onnx': [],
            'onnx_candidates': [],
            'status': 'MISSING',
            'missing': ['catalog model / pinned pair / adapter']
        })
    return rows


class ImageView(C.Structure):
    _fields_ = [('data', C.c_void_p), ('width', C.c_int32),
                ('height', C.c_int32), ('row_stride_bytes', C.c_size_t),
                ('format', C.c_int)]


class Detection(C.Structure):
    _fields_ = [('class_id', C.c_uint32), ('class_name', C.c_char_p),
                ('score', C.c_float), ('x1', C.c_float), ('y1', C.c_float),
                ('x2', C.c_float), ('y2', C.c_float)]


def box_iou(left, right):
    area = lambda r: max(0., r['x2'] - r['x1']) * max(0., r['y2'] - r['y1'])
    intersection = max(
        0.,
        min(left['x2'], right['x2']) - max(left['x1'], right['x1'])) * max(
            0.,
            min(left['y2'], right['y2']) - max(left['y1'], right['y1']))
    union = area(left) + area(right) - intersection
    return intersection / union if union else float(left == right)


def mask_metrics(left, right):
    import numpy as np
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or not np.isfinite(
            left).all() or not np.isfinite(right).all():
        raise ValueError('mask shape or finite-value mismatch')
    a, b = left >= 128, right >= 128
    union = int(np.count_nonzero(a | b))
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return {
        'mask_iou': float(np.count_nonzero(a & b) / union) if union else 1.,
        'mask_mae': float(delta.mean()),
        'mask_max_abs': float(delta.max())
    }


def ocr_metrics(left, right):
    metrics = detection_metrics(left, right)
    metrics['text_match'] = int(
        len(left) == len(right) and
        all(a['text'] == b['text'] for a, b in zip(left, right)))
    return metrics


def paired_metrics(pair, left, right):
    if pair.get('adapter') == 'yolo':
        sys.path.insert(0, str(REPO / 'core/AICore/tests/yolo'))
        from test_yolo_official_reference import compare
        task = argument(pair['scenario_args'], '--task', 'detect')
        return compare(right, left, pose=task == 'pose', obb=task == 'obb')
    if pair.get('adapter') == 'rmbg':
        import numpy as np
        a, b = np.asarray(left), np.asarray(right)
        metrics = mask_metrics(a[:, :, 3], b[:, :, 3])
        delta = np.abs(a.astype(float) - b.astype(float))
        metrics.update(max_rgba_delta=float(delta.max()),
                       mean_rgba_delta=float(delta.mean()),
                       mean_alpha_delta=metrics['mask_mae'],
                       input_unchanged=1)
        return metrics
    if pair.get('adapter') == 'rfdetr':
        sys.path.insert(0, str(REPO / 'core/AICore/tests/rfdetr'))
        from probe_rfdetr_source import compare_detections
        rows = lambda data: [(r['label'], r['score'],
                              [r[k]
                               for k in ('x1', 'y1', 'x2', 'y2')])
                             for r in data['detections']]
        metrics = compare_detections(rows(right), rows(left))
        matches = metrics['correspondence']['per_detection']
        values = [
            mask_metrics(left['masks'][m['candidate_index']],
                         right['masks'][m['reference_index']])['mask_iou']
            for m in matches
            if m['matched'] and left['masks'] and right['masks']
        ]
        metrics['min_mask_iou'] = min(
            values,
            default=1. if not left['masks'] and not right['masks'] else 0.)
        return metrics
    return detection_metrics(left, right)


def frozen_numeric(source, filename, owner, methods, dependencies=()):
    """Execute byte-verified upstream numerical methods, without Qt imports."""
    import numpy as np
    import cv2
    from PIL import Image
    namespace = dict(np=np,
                     cv2=cv2,
                     Image=Image,
                     deepcopy=copy.deepcopy,
                     math=math,
                     os=os,
                     Args=SimpleNamespace)
    prefix = 'anylabeling/services/auto_labeling/'
    for relative, names in dependencies:
        data = frozen_bytes(source, prefix + relative)
        nodes = [
            n for n in ast.parse(data).body
            if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        if len(nodes) != len(names):
            raise ValueError('missing pinned numerical dependency: ' + relative)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, 'exec'),
             namespace)
    data = frozen_bytes(source, prefix + filename)
    cls = next(n for n in ast.parse(data).body
               if isinstance(n, ast.ClassDef) and n.name == owner)
    cls.bases, cls.decorator_list = [], []
    cls.body = [
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in methods
    ]
    if len(cls.body) != len(methods):
        raise ValueError('missing pinned numerical method: ' + filename)
    exec(
        compile(ast.Module(body=[cls], type_ignores=[]),
                filename,
                'exec',
                flags=__future__.annotations.compiler_flag), namespace)
    return namespace[owner]()


def frozen_bytes(source, relative):
    data = subprocess.check_output(
        ['git', '-C',
         str(source), 'show', f'{REVISION}:{relative}'])
    if (source / relative).read_bytes() != data:
        raise ValueError('upstream source differs from pinned revision: ' +
                         relative)
    return data


def ort_session(args, path):
    import onnxruntime as ort
    if args.backend not in ('cuda', 'cpu'):
        raise ValueError(
            'ORT comparison requires an explicit cuda or cpu backend')
    provider = 'CUDAExecutionProvider' if args.backend == 'cuda' else 'CPUExecutionProvider'
    if provider not in ort.get_available_providers():
        raise RuntimeError('required ORT provider unavailable: ' + provider)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    if args.backend == 'cuda':
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    providers = [(provider, {
        'use_tf32': '0'
    })] if args.backend == 'cuda' else [provider]
    session = ort.InferenceSession(path, options, providers=providers)
    if session.get_providers()[0] != provider:
        raise RuntimeError('ORT changed the requested provider')
    return session, provider, ort.__version__


def yolo_worker(args, pair):
    """Pair the frozen base YOLO numerical owner with its typed native API."""
    import numpy as np
    import yaml
    from PIL import Image
    sys.path.insert(0, str(REPO / 'core/AICore/tests/yolo'))
    import test_yolo_official_reference as truth
    argv = pair['scenario_args']
    task = argument(argv, '--task', 'detect')
    confidence = float(argument(argv, '--confidence', '.25'))
    iou = float(argument(argv, '--iou', '.45'))
    size = int(argument(argv, '--size', '640'))
    image = Image.open(pair['image']).convert('RGB')
    image.load()
    pixels = np.ascontiguousarray(image, dtype=np.uint8)
    if '--synthetic-negative' in argv:
        pixels.fill(0)
    if args.worker == 'onnx':
        config = yaml.safe_load(
            frozen_bytes(
                args.source, 'anylabeling/configs/auto_labeling/' +
                argument(argv, '--source-config')))
        dependencies = (('utils/general.py', ('letterbox', 'refine_contours',
                                              'softmax', 'resolve_end2end')),
                        ('utils/points_conversion.py',
                         ('xywh2xyxy', 'scale_boxes', 'clip_boxes',
                          'scale_coords', 'clip_coords', 'masks2segments',
                          'rescale_box_and_landmark')),
                        ('utils/box.py',
                         ('box_area', 'box_iou', 'numpy_nms',
                          'non_max_suppression_v5', 'non_max_suppression_v8',
                          'numpy_nms_rotated', 'batch_probiou',
                          '_get_covariance_matrix',
                          'non_max_suppression_end2end')))
        adapter = frozen_numeric(
            args.source, '__base__/yolo.py', 'YOLO',
            ('preprocess', 'postprocess', 'process_mask', 'crop_mask_np'),
            dependencies)
        adapter.input_width = adapter.input_height = size
        adapter.input_shape = (size, size)
        adapter.model_type, adapter.task = config[
            'type'], 'det' if task == 'detect' else task
        adapter.image_shape = pixels.shape
        adapter.end2end, adapter.anchors = config.get('end2end',
                                                      False), config.get(
                                                          'anchors', [])
        adapter.conf_thres, adapter.iou_thres = confidence, iou
        adapter.filter_classes, adapter.agnostic = None, False
        adapter.max_det, adapter.nc = config.get('max_det',
                                                 300), len(config['classes'])
        adapter.classes = list(config['classes'])
        session, provider, version = ort_session(args, pair['onnx'][0])
        if task == 'pose':
            adapter.kpt_shape = ast.literal_eval(
                session.get_modelmeta().custom_metadata_map.get(
                    'kpt_shape', '[17, 3]'))

        def infer():
            blob = adapter.preprocess(pixels)
            outputs = session.run(None, {session.get_inputs()[0].name: blob})
            boxes, classes, scores, masks, keypoints = adapter.postprocess(
                outputs)
            rows = np.column_stack([boxes[:, :4], scores,
                                    classes]).astype(float)
            if task == 'obb':
                rows = np.column_stack([rows, boxes[:, 4]])
            if task == 'pose':
                rows = np.column_stack(
                    [rows, np.asarray(keypoints).reshape(len(boxes), 51)])
            return rows.tolist()

        result = measure(infer, args)
        result.update(provider=provider, runtime_version=version)
        return result
    lib = truth.bind(C.CDLL(pair['library']))
    options = lib.aicore_yolo_options_new()
    if not options:
        raise RuntimeError('native options allocation failed')
    try:
        lib.aicore_yolo_options_set_device(options, args.backend.encode())
        lib.aicore_yolo_options_set_threads(options, args.threads)
        lib.aicore_yolo_options_set_conf_thres(options, confidence)
        lib.aicore_yolo_options_set_iou_thres(options, iou)
        lib.aicore_yolo_options_set_input_size(options, size, size)
        lib.aicore_yolo_options_set_letterbox_auto(options, 0)
        context = lib.aicore_yolo_load_opts(pair['gguf'].encode(), options)
    finally:
        lib.aicore_yolo_options_free(options)
    try:
        if not context or not lib.aicore_yolo_is_ready(context):
            raise RuntimeError(lib.aicore_yolo_last_error(context))
        device = lib.aicore_yolo_context_device(context).decode()
        if not device.lower().startswith(args.backend):
            raise RuntimeError('native backend fallback: ' + device)
        view = truth.ImageView(pixels.ctypes.data_as(C.POINTER(C.c_uint8)),
                               image.width, image.height, pixels.strides[0], 1)

        def infer():
            if task == 'detect':
                if lib.aicore_yolo_detect_image(context, C.byref(view)):
                    raise RuntimeError(lib.aicore_yolo_last_error(context))
                return [[r.x1, r.y1, r.x2, r.y2, r.score, r.class_id] for r in (
                    lib.aicore_yolo_detection_at(context, i)
                    for i in range(lib.aicore_yolo_detection_count(context)))]
            result = getattr(lib,
                             'aicore_yolo_' + task + '_image')(context,
                                                               C.byref(view))
            if not result:
                raise RuntimeError(lib.aicore_yolo_last_error(context))
            try:
                rows = []
                count = getattr(
                    lib, 'aicore_yolo_' + ('pose_det_count' if task == 'pose'
                                           else 'obb_count'))(result)
                for i in range(count):
                    if task == 'obb':
                        r = lib.aicore_yolo_obb_at(result, i)
                        rows.append([
                            r.cx, r.cy, r.w, r.h, r.score, r.class_id, r.angle
                        ])
                    else:
                        r = lib.aicore_yolo_pose_det_at(result, i)
                        row = [r.x1, r.y1, r.x2, r.y2, r.score, r.class_id]
                        if lib.aicore_yolo_pose_kpt_count(result) != 17:
                            raise RuntimeError(
                                'source requires COCO-17 keypoints')
                        for k in range(17):
                            point = lib.aicore_yolo_pose_kpt_at(result, i, k)
                            row.extend([point.x, point.y, point.visibility])
                        rows.append(row)
                return rows
            finally:
                getattr(lib, 'aicore_yolo_' + task + '_result_free')(result)

        result = measure(infer, args)
        result['device'] = device
        return result
    finally:
        lib.aicore_yolo_free(context)


def family_worker(args, pair):
    import numpy as np
    from PIL import Image
    family = pair['adapter']
    argv = pair['scenario_args']
    image = Image.open(pair['image']).convert('RGB')
    image.load()
    pixels = np.ascontiguousarray(image, dtype=np.uint8)
    if '--black' in argv:
        pixels.fill(0)
        image = Image.fromarray(pixels)
    width, height = image.size
    threshold = float(argument(argv, '--threshold', '.5'))
    top_k = int(argument(argv, '--top-k', '300'))
    if args.worker == 'onnx':
        session, provider, version = ort_session(args, pair['onnx'][0])
        if family == 'rfdetr':
            adapter = frozen_numeric(args.source, 'rfdetr.py', 'RFDETR',
                                     ('preprocess', 'postprocess'),
                                     (('utils/general.py', ('sigmoid',)),
                                      ('utils/points_conversion.py',
                                       ('cxcywh2xyxy',))))
            shape = session.get_inputs()[0].shape
            adapter.input_shape = tuple(shape[2:][::-1])
            adapter.conf_thres, adapter.num_select = threshold, top_k

            def infer():
                blob = adapter.preprocess(image)
                boxes, scores, labels, masks = adapter.postprocess(
                    session.run(None, {session.get_inputs()[0].name: blob}),
                    (height, width))
                rows = [
                    dict(label=int(label),
                         score=float(score),
                         **dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, box))))
                    for label, score, box in zip(labels, scores, boxes)
                ]
                return {
                    'detections': rows,
                    'masks': [] if masks is None else masks.tolist()
                }
        else:
            adapter = frozen_numeric(args.source, 'rmbg.py', 'RMBG',
                                     ('preprocess', 'postprocess'))
            adapter.model_version = 1.4 if '1.4' in pair['model'] else 2.0
            adapter.input_shape = (1024, 1024)
            adapter.mean = .5 if adapter.model_version == 1.4 else np.array(
                [.485, .456, .406], np.float32)
            adapter.std = 1. if adapter.model_version == 1.4 else np.array(
                [.229, .224, .225], np.float32)
            original = image.convert('RGBA')

            def infer():
                blob = adapter.preprocess(pixels)
                raw = session.run(None, {session.get_inputs()[0].name: blob})[0]
                alpha = adapter.postprocess(raw, (height, width))
                composite = Image.new('RGBA', image.size, (0, 0, 0, 0))
                composite.paste(original, (0, 0), Image.fromarray(alpha))
                return np.asarray(composite).tolist()

        result = measure(infer, args)
        result.update(provider=provider, runtime_version=version)
        return result
    lib = C.CDLL(pair['library'])

    def bind(name, result, arguments):
        function = getattr(lib, 'aicore_' + family + '_' + name)
        function.restype, function.argtypes = result, arguments
        return function

    options = bind('options_new', C.c_void_p, [])()
    if not options:
        raise RuntimeError('native options allocation failed')
    try:
        bind('options_set_device', None,
             [C.c_void_p, C.c_char_p])(options, args.backend.encode())
        bind('options_set_threads', None, [C.c_void_p, C.c_int])(options,
                                                                 args.threads)
        if family == 'rmbg':
            bind('options_set_normalized_linear_matting', None,
                 [C.c_void_p, C.c_int])(options, 1)
            bind('options_set_math_profile', None,
                 [C.c_void_p, C.c_char_p])(options,
                                           argument(argv, '--math-profile',
                                                    'optimized').encode())
        context = bind('load_opts', C.c_void_p,
                       [C.c_char_p, C.c_void_p])(pair['gguf'].encode(), options)
    finally:
        bind('options_free', None, [C.c_void_p])(options)
    try:
        error = bind('last_error', C.c_char_p, [C.c_void_p])
        if not context or not bind('is_ready', C.c_int, [C.c_void_p])(context):
            raise RuntimeError(error(context))
        if family == 'rfdetr':
            device = bind('context_device', C.c_char_p,
                          [C.c_void_p])(context).decode()
        else:
            pointer = bind('info_json', C.c_void_p, [C.c_void_p])(context)
            try:
                device = json.loads(C.string_at(pointer))['backend']
            finally:
                bind('free_buffer', None, [C.c_void_p])(pointer)
        if not device.lower().startswith(args.backend):
            raise RuntimeError('native backend fallback: ' + device)
        view = ImageView(pixels.ctypes.data, width, height, pixels.strides[0],
                         1)
        before = pixels.tobytes()
        if family == 'rfdetr':
            detect = bind(
                'detect_image', C.c_int,
                [C.c_void_p,
                 C.POINTER(ImageView), C.c_float, C.c_uint32])
            count = bind('detection_count', C.c_int, [C.c_void_p])
            at = bind(
                'detection_at', C.c_int,
                [C.c_void_p, C.c_int, C.POINTER(Detection)])
            has_masks = bind('context_has_segmentation', C.c_int,
                             [C.c_void_p])(context)
            mask_at = bind('detection_mask', C.c_int, [
                C.c_void_p, C.c_int, C.c_void_p, C.c_int,
                C.POINTER(C.c_int32),
                C.POINTER(C.c_int32)
            ])

            def infer():
                if detect(context, C.byref(view), threshold, top_k):
                    raise RuntimeError(error(context))
                rows, masks = [], []
                for index in range(count(context)):
                    row = Detection()
                    if at(context, index, C.byref(row)):
                        raise RuntimeError('native detection read failed')
                    rows.append(
                        dict(label=row.class_id,
                             **{
                                 k: getattr(row, k)
                                 for k in ('score', 'x1', 'y1', 'x2', 'y2')
                             }))
                    if has_masks:
                        mask = np.empty((height, width), np.uint8)
                        w, h = C.c_int32(), C.c_int32()
                        length = mask_at(context, index, mask.ctypes.data,
                                         mask.size, C.byref(w), C.byref(h))
                        if (w.value, h.value, length) != (width, height,
                                                          mask.size):
                            raise RuntimeError('native mask geometry mismatch')
                        masks.append(mask.tolist())
                return {'detections': rows, 'masks': masks}
        else:
            remove = bind('remove_background_rgba_image_view', C.c_int, [
                C.c_void_p,
                C.POINTER(ImageView),
                C.POINTER(C.POINTER(C.c_uint8)),
                C.POINTER(C.c_int32),
                C.POINTER(C.c_int32),
                C.POINTER(C.c_int)
            ])
            release = bind('free_buffer', None, [C.c_void_p])

            def infer():
                out, w, h, length = C.POINTER(
                    C.c_uint8)(), C.c_int32(), C.c_int32(), C.c_int()
                if remove(context, C.byref(view), C.byref(out), C.byref(w),
                          C.byref(h), C.byref(length)):
                    raise RuntimeError(error(context))
                try:
                    if (w.value, h.value, length.value) != (width, height,
                                                            width * height * 4):
                        raise RuntimeError('native RGBA geometry mismatch')
                    return np.ctypeslib.as_array(out,
                                                 shape=(length.value,)).reshape(
                                                     height, width, 4).tolist()
                finally:
                    release(out)

        result = measure(infer, args)
        if pixels.tobytes() != before:
            raise RuntimeError('native borrowed input changed')
        result['device'] = device
        return result
    finally:
        bind('free', None, [C.c_void_p])(context)


def measure(function, args):
    samples, output, first, stable = [], None, None, True
    for index in range(args.warmups + args.iters):
        start = time.perf_counter_ns()
        output = function()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if index >= args.warmups:
            samples.append(elapsed)
            if first is None:
                first = output
            stable = stable and output == first
    return {'samples': samples, 'output': output, 'steady': int(stable)}


def official_adapter(source):
    """Reuse the frozen upstream numerical methods without importing Qt."""
    relative = 'anylabeling/services/auto_labeling/dfine.py'
    frozen = subprocess.run(
        ['git', '-C',
         str(source), 'show', f'{REVISION}:{relative}'],
        check=True,
        capture_output=True).stdout
    if (source / relative).read_bytes() != frozen:
        raise ValueError('official DFINE source differs from pinned revision')
    tree = ast.parse(frozen)
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == 'DFINE')
    owner.body = [
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in ('preprocess',
                                                               'postprocess')
    ]
    owner.bases = []
    import numpy as np
    from PIL import Image
    namespace = {'np': np, 'Image': Image}
    exec(compile(ast.Module(body=[owner], type_ignores=[]), relative, 'exec'),
         namespace)
    return namespace['DFINE']()


def worker(args, pair):
    if pair.get('adapter') == 'ocr':
        return ocr_worker(args, pair)
    if pair.get('adapter') == 'sam3':
        return sam_worker(args, pair)
    if pair.get('adapter') not in ('yolo', 'rfdetr', 'rmbg', 'dfine'):
        raise ValueError('unsupported paired timing adapter')
    if pair.get('adapter') == 'yolo':
        return yolo_worker(args, pair)
    if pair.get('adapter') in ('rfdetr', 'rmbg'):
        return family_worker(args, pair)
    import numpy as np
    from PIL import Image
    # The same file is decoded to RGB outside both timed loops.
    image = Image.open(pair['image']).convert('RGB')
    image.load()
    pixels = np.ascontiguousarray(image, dtype=np.uint8)
    if args.worker == 'onnx':
        import onnxruntime as ort
        provider = ('CUDAExecutionProvider'
                    if args.backend == 'cuda' else 'CPUExecutionProvider')
        if provider not in ort.get_available_providers():
            raise RuntimeError('required ORT provider unavailable: ' + provider)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        if provider == 'CUDAExecutionProvider':
            options.add_session_config_entry('session.disable_cpu_ep_fallback',
                                             '1')
        session = ort.InferenceSession(pair['onnx'][0],
                                       options,
                                       providers=[provider])
        if session.get_providers()[0] != provider:
            raise RuntimeError('ORT changed the requested provider')
        adapter = official_adapter(args.source)
        adapter.input_shape = (640, 640)
        adapter.conf_thres = .3
        adapter.classes = list(range(80))
        adapter.filter_classes = None

        def infer():
            blob, size, ratio, pad_w, pad_h = adapter.preprocess(image)
            outputs = session.run(None, {
                'images': blob,
                'orig_target_sizes': size
            })
            return adapter.postprocess(outputs, image.size, ratio,
                                       (pad_w, pad_h))

        result = measure(infer, args)
        result['provider'] = provider
        result['runtime_version'] = ort.__version__
    else:
        lib = C.CDLL(pair['library'])
        declarations = {
            'options_new': (C.c_void_p, []),
            'options_free': (None, [C.c_void_p]),
            'options_set_device': (None, [C.c_void_p, C.c_char_p]),
            'options_set_threads': (None, [C.c_void_p, C.c_int]),
            'load_opts': (C.c_void_p, [C.c_char_p, C.c_void_p]),
            'is_ready': (C.c_int, [C.c_void_p]),
            'context_device': (C.c_char_p, [C.c_void_p]),
            'last_error': (C.c_char_p, [C.c_void_p]),
            'free': (None, [C.c_void_p]),
            'detection_count': (C.c_int, [C.c_void_p]),
        }
        for name, (restype, argtypes) in declarations.items():
            function = getattr(lib, 'aicore_dfine_' + name)
            function.restype, function.argtypes = restype, argtypes

        class View(C.Structure):
            _fields_ = [('data', C.c_void_p), ('width', C.c_int32),
                        ('height', C.c_int32), ('row_stride_bytes', C.c_size_t),
                        ('format', C.c_int)]

        class Detection(C.Structure):
            _fields_ = [('class_id', C.c_uint32), ('class_name', C.c_char_p),
                        ('score', C.c_float), ('x1', C.c_float),
                        ('y1', C.c_float), ('x2', C.c_float), ('y2', C.c_float)]

        lib.aicore_dfine_detect_image.argtypes = [
            C.c_void_p, C.POINTER(View), C.c_float, C.c_uint32
        ]
        lib.aicore_dfine_detect_image.restype = C.c_int
        lib.aicore_dfine_detection_at.argtypes = [
            C.c_void_p, C.c_int, C.POINTER(Detection)
        ]
        lib.aicore_dfine_detection_at.restype = C.c_int
        options = lib.aicore_dfine_options_new()
        if not options:
            raise RuntimeError('native options allocation failed')
        lib.aicore_dfine_options_set_device(options, args.backend.encode())
        lib.aicore_dfine_options_set_threads(options, args.threads)
        try:
            context = lib.aicore_dfine_load_opts(pair['gguf'].encode(), options)
        finally:
            lib.aicore_dfine_options_free(options)
        try:
            if not context or not lib.aicore_dfine_is_ready(context):
                raise RuntimeError('native model is not ready')
            device = lib.aicore_dfine_context_device(context).decode()
            if not device.lower().startswith(args.backend):
                raise RuntimeError('native backend fallback: ' + device)
            view = View(pixels.ctypes.data, image.width, image.height,
                        pixels.strides[0], 1)

            def infer():
                if lib.aicore_dfine_detect_image(context, C.byref(view), .3, 0):
                    raise RuntimeError(lib.aicore_dfine_last_error(context))
                detections = []
                for index in range(lib.aicore_dfine_detection_count(context)):
                    detection = Detection()
                    if lib.aicore_dfine_detection_at(context, index,
                                                     C.byref(detection)):
                        raise RuntimeError('native typed result read failed')
                    detections.append({
                        name: getattr(detection, name)
                        for name in ('score', 'x1', 'y1', 'x2', 'y2')
                    })
                    detections[-1]['label'] = detection.class_id
                return detections

            result = measure(infer, args)
            result['device'] = device
        finally:
            lib.aicore_dfine_free(context)
    return result


def detection_metrics(native, onnx):
    # Stable semantic ordering avoids treating runtime score sorting as identity.
    key = lambda row: (row['label'], row['x1'], row['y1'], row['x2'], row['y2'])
    left, right = sorted(native, key=key), sorted(onnx, key=key)
    same_count = len(left) == len(right)
    labels = same_count and all(
        x['label'] == y['label'] for x, y in zip(left, right))
    boxes = max((abs(x[k] - y[k])
                 for x, y in zip(left, right)
                 for k in ('x1', 'y1', 'x2', 'y2')),
                default=0.)
    scores = max((abs(x['score'] - y['score']) for x, y in zip(left, right)),
                 default=0.)
    return {
        'count_match':
            int(same_count),
        'label_match':
            int(labels),
        'box_max_abs':
            boxes,
        'max_box_delta_px':
            boxes,
        'max_score_delta':
            scores,
        'detections':
            len(left),
        'minimum_iou':
            min((box_iou(x, y) for x, y in zip(left, right)), default=1.)
            if labels else 0.
    }


def run_pair(args, pair):
    if digest(pair['gguf']) != pair['gguf_sha256'] or any(
            digest(item['path']) != item['sha256']
            for item in pair['artifacts'] + pair.get('companions', []) +
        ([pair['dictionary']] if pair.get('dictionary') else [])):
        raise ValueError('model pair SHA-256 mismatch: ' + pair['model'])
    outputs = []
    stem = args.output_json.parent / (args.output_json.stem + '.' +
                                      Path(pair['model']).stem)
    pair_file = stem.with_name(stem.name + '.pair.json')
    pair_file.write_text(json.dumps(pair), encoding='utf-8')
    try:
        for kind, python in (('native', sys.executable), ('onnx',
                                                          args.ort_python)):
            output = stem.with_name(stem.name + '.' + kind + '.json')
            command = [
                str(python),
                str(Path(__file__).resolve()), '--worker', kind, '--pair-json',
                str(pair_file), '--backend', args.backend, '--threads',
                str(args.threads), '--warmups',
                str(args.warmups), '--iters',
                str(args.iters), '--source',
                str(args.source), '--output-json',
                str(output)
            ]
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS=str(args.threads),
                       OPENBLAS_NUM_THREADS=str(args.threads),
                       PYTHONDONTWRITEBYTECODE='1')
            prepend_runtime_paths(
                env, binary_runtime_directories(Path(pair['library'])))
            completed = subprocess.run(command,
                                       env=env,
                                       capture_output=True,
                                       text=True)
            stem.with_name(stem.name + '.' + kind + '.log').write_text(
                completed.stdout + completed.stderr, encoding='utf-8')
            if completed.returncode:
                raise RuntimeError(f'{kind} worker failed: '
                                   f'{completed.returncode}; see worker log')
            outputs.append(json.loads(output.read_text()))
    finally:
        pair_file.unlink(missing_ok=True)
    metrics = paired_metrics(pair, outputs[0]['output'], outputs[1]['output'])
    metrics['steady'] = int(all(x['steady'] for x in outputs))
    metrics['stable'] = metrics['steady']
    checks = pair['checks']
    result = aggregate(outputs[0]['samples'], outputs[1]['samples'], metrics,
                       checks)
    result.update(model=pair['model'],
                  workers=outputs,
                  timing_scope='decoded RGB -> preprocess/inference/results',
                  fixture_sha256=digest(pair['image']))
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.iters < 1 or args.warmups < 0:
        raise ValueError('iters must be positive; warmups must be non-negative')
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    if args.worker:
        result = worker(args, json.loads(args.pair_json.read_text()))
        args.output_json.write_text(json.dumps(result, indent=2) + '\n')
        return 0
    manifest = validation.load_manifest(
        Path(__file__).with_name('validation_manifest.json'))
    binary = args.build.resolve() / 'bin/aicore_tests/test_catalog_dump_urls'
    env = os.environ.copy()
    prepend_runtime_paths(env, binary_runtime_directories(binary))
    metadata_errors = []
    try:
        catalog_run = subprocess.run([str(binary), '--json'],
                                     env=env,
                                     capture_output=True,
                                     text=True,
                                     check=True)
        tasks = {
            json.loads(line)['task']
            for line in catalog_run.stdout.splitlines()
            if line.strip()
        }
        catalog = validation.parse_catalog_output(catalog_run.stdout, tasks)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        metadata_errors.append('catalog unavailable: ' + str(error))
        catalog = []
    cached_onnx = sorted((args.assets.parent).rglob('*.onnx'))
    pairs = inspect_pairs(args, manifest, catalog, cached_onnx)
    results, errors = [], list(metadata_errors)
    if not args.dry_run:
        for pair in pairs:
            if pair['status'] == 'READY':
                try:
                    results.append(run_pair(args, pair))
                except (OSError, ValueError, RuntimeError) as error:
                    errors.append(str(error))
    complete = bool(results) and len(results) == len(pairs) and not errors
    verdict = ('PASS' if complete and
               all(x['verdict'] == 'PASS' for x in results) else 'INCOMPLETE')
    report = {
        'schema':
            1,
        'mode':
            'dry-run' if args.dry_run else 'paired',
        'backend':
            args.backend,
        'source_revision':
            REVISION,
        'warmups':
            args.warmups,
        'iters':
            args.iters,
        'threads':
            args.threads,
        'pairs':
            pairs,
        'results':
            results,
        'errors':
            errors,
        'verdict':
            verdict,
        'cached_onnx': [str(x) for x in cached_onnx],
        'cached_gguf': [
            str(x) for x in sorted(args.assets.parent.rglob('*.gguf'))
        ]
    }
    args.output_json.write_text(json.dumps(report, indent=2) + '\n')
    args.output_md.write_text(markdown(report))
    print(f"{len(pairs)} rows; {sum(x['status'] == 'READY' for x in pairs)} "
          f"ready; {verdict}; {args.output_json}")
    return 0 if args.dry_run or verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
