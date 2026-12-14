#!/usr/bin/env python3
"""Compare the public RTMDet + RTMO pose ABI against independent frozen ORT fixtures."""
import argparse
import ctypes as C
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from digest_utils import sha256_file


def max_abs(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if (actual.shape != expected.shape or not np.isfinite(actual).all() or
            not np.isfinite(expected).all()):
        raise ValueError('non-finite values or mismatched reference shape')
    return float(np.max(np.abs(actual - expected), initial=0))


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('width', C.c_int32),
                ('height', C.c_int32), ('stride', C.c_size_t),
                ('format', C.c_int)]


class Detection(C.Structure):
    _fields_ = [('class_id', C.c_uint32), ('name', C.c_char_p),
                ('score', C.c_float), ('x1', C.c_float), ('y1', C.c_float),
                ('x2', C.c_float), ('y2', C.c_float)]


class Point(C.Structure):
    _fields_ = [('x', C.c_float), ('y', C.c_float), ('score', C.c_float)]


class Timing(C.Structure):
    _fields_ = [('abi', C.c_uint32), ('valid', C.c_uint32)] + [
        (k, C.c_double) for k in ('pre', 'infer', 'post', 'serialize', 'e2e')
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--manifest-sha256')
    ap.add_argument('--model-sha256', action='append')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--backend',
                    choices=['cpu', 'cuda', 'cuda:0', 'vulkan', 'vulkan:0'],
                    required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--case', action='append')
    args = ap.parse_args()
    args.backend = {
        'cuda': 'cuda:0',
        'vulkan': 'vulkan:0'
    }.get(args.backend, args.backend)
    if args.threads < 1:
        ap.error('--threads must be positive')
    manifest_sha = sha256_file(args.manifest)
    if args.manifest_sha256 and manifest_sha != args.manifest_sha256:
        ap.error('reference manifest SHA-256 mismatch')
    manifest = json.loads(Path(args.manifest).read_text())
    cases = [
        c for c in manifest.get('cases', [])
        if not args.case or c['name'] in args.case
    ]
    if not cases or (args.case and set(args.case) - {c['name'] for c in cases}):
        ap.error('at least one selected fixture is required; unknown case')
    model_names = ('rtmdet_m_coco_person-source-f32.gguf',
                   'rtmo_m-source-f32.gguf')
    model_shas = [sha256_file(Path(args.cache) / name) for name in model_names]
    if args.model_sha256 and args.model_sha256 != model_shas:
        ap.error('model SHA-256 mismatch')
    expected_device = {
        'cpu': 'cpu',
        'cuda:0': 'cuda',
        'vulkan:0': 'vulkan'
    }[args.backend]
    expected_backend = {
        'cpu': 'cpu',
        'cuda:0': 'cuda0',
        'vulkan:0': 'vulkan0'
    }[args.backend]
    lib = C.CDLL(args.lib)
    ptr, integer, text = C.c_void_p, C.c_int, C.c_char_p

    def bind(name, ret, *types):
        f = getattr(lib, 'aicore_dfine_' + name)
        f.restype, f.argtypes = ret, list(types)
        return f

    options = bind('options_new', ptr)()
    bind('options_set_device', None, ptr, text)(options, args.backend.encode())
    bind('options_set_threads', None, ptr, integer)(options, args.threads)
    bind('options_set_class_filter', None, ptr, C.POINTER(C.c_uint32),
         C.c_size_t)(options, (C.c_uint32 * 1)(0), 1)
    load = bind('load_opts', ptr, text, ptr)
    pipeline = bind('load_pose_pipeline_opts', ptr, text, ptr)
    free = bind('free', None, ptr)
    ready = bind('is_ready', integer, ptr)
    error = bind('last_error', text, ptr)
    device = bind('context_device', text, ptr)
    stage_backend = bind('context_stage_backend', text, ptr, integer)
    detect = bind('detect_image', integer, ptr, C.POINTER(View), C.c_float,
                  C.c_uint32)
    pose = bind('pose_image', integer, ptr, C.POINTER(View),
                C.POINTER(C.c_float))
    count = bind('detection_count', integer, ptr)
    detection = bind('detection_at', integer, ptr, integer,
                     C.POINTER(Detection))
    point_count = bind('detection_keypoint_count', integer, ptr, integer)
    point = bind('detection_keypoint_at', integer, ptr, integer, integer,
                 C.POINTER(Point))
    name = bind('detection_keypoint_name', text, ptr, integer, integer)
    raw = bind('detection_pose_raw', integer, ptr, integer, integer,
               C.POINTER(C.c_float), integer)
    timings = bind('last_pipeline_timings', integer, ptr, C.POINTER(Timing))
    COCO = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
        'right_knee', 'left_ankle', 'right_ankle'
    ]
    contexts = []
    report = {
        'backend_requested': args.backend,
        'manifest_sha256': manifest_sha,
        'model_sha256': dict(zip(model_names, model_shas)),
        'library_sha256': sha256_file(args.lib),
        'status': 'failed',
        'cases': [],
        'tolerances': {
            'boxes_px': .01,
            'det_score': 1e-4,
            'raw_keypoint_px': .01,
            'keypoint_px': .01,
            'keypoint_score': 1e-3
        }
    }

    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    def context(filename, full=False):
        ctx = (pipeline if full else load)(str(Path(args.cache) /
                                               filename).encode(), options)
        contexts.append(ctx)
        check(ctx and ready(ctx), f'load {filename}: {error(ctx)}')
        resolved = device(ctx).decode()
        check(resolved.lower() == expected_device,
              f'backend fallback: {resolved}')
        report.setdefault('devices', []).append(resolved)
        physical = [
            stage_backend(ctx, stage).decode()
            for stage in range(2 if full else 1)
        ]
        check(all(p.lower() == expected_backend for p in physical),
              f'physical backend mismatch: {physical}')
        report.setdefault('physical_backends', []).append(physical)
        return ctx

    def read(ctx, with_pose):
        result = []
        for i in range(count(ctx)):
            d = Detection()
            check(detection(ctx, i, C.byref(d)) == 0, 'read detection')
            rec = {
                'box': [d.x1, d.y1, d.x2, d.y2],
                'score': d.score,
                'class_id': d.class_id
            }
            if with_pose:
                npoints = point_count(ctx, i)
                check(npoints in (0, 17), 'COCO-17 points or empty pose')
                points = []
                for k in range(npoints):
                    p = Point()
                    check(
                        point(ctx, i, k, C.byref(p)) == 0 and
                        name(ctx, i, k).decode() == COCO[k], 'typed point/name')
                    points.append([p.x, p.y, p.score])
                rec['points'] = points
                for axis in range(2):
                    n = raw(ctx, i, axis, None, 0)
                    a = np.empty(n, np.float32)
                    check(
                        raw(ctx, i, axis,
                            a.ctypes.data_as(C.POINTER(C.c_float)), n) == n,
                        'raw RTMO copy')
                    rec[f'raw_{axis}'] = a
            result.append(rec)
        t = Timing()
        check(
            timings(ctx, C.byref(t)) == 0 and t.valid == 23 and t.abi == 1,
            f'truthful timing mask {t.valid}')
        check(t.pre >= 0 and t.infer > 0 and t.post >= 0 and t.e2e >= t.infer,
              'timing stages')
        return result, {k: getattr(t, k) for k, _ in t._fields_}

    def compare_points(actual, expected):
        a = np.asarray(actual['points']).reshape(-1, 3)
        kp = np.asarray(expected['keypoints']).reshape(-1, 17, 2)
        sc = np.asarray(expected['scores']).reshape(-1, 17)
        if not len(kp):
            check(not len(a), 'empty pose')
            return {'status': 'passed', 'points': 0}
        offset = np.asarray(expected['integer_crop'][:2])
        b = np.column_stack([kp[0] + offset, sc[0]])
        check(a.shape == b.shape, 'point shape')
        pixels = max_abs(a[:, :2], b[:, :2])
        scores = max_abs(a[:, 2], b[:, 2])
        visibility = bool(np.array_equal(a[:, 2] >= .3, b[:, 2] >= .3))
        passed = pixels <= .01 and scores <= 1e-3 and visibility
        if not passed:
            report.setdefault('numeric_failures', []).append({
                'pixel_max_abs': pixels,
                'score_max_abs': scores,
                'visibility_equal': visibility
            })
        return {
            'pixel_max_abs': pixels,
            'score_max_abs': scores,
            'visibility_equal': visibility,
            'status': 'passed' if passed else 'failed'
        }

    try:
        detector = context('rtmdet_m_coco_person-source-f32.gguf')
        bind('set_iou_threshold', integer, ptr, C.c_float)(detector, .45)
        poser = context('rtmo_m-source-f32.gguf')
        combined = context('rtmdet_m_coco_person-source-f32.gguf', True)
        for case in cases:
            path = Path(case['arrays']['path'])
            check(sha256_file(path) == case['arrays']['sha256'], 'fixture hash')
            data = np.load(path)
            rgb = data['image_rgb']
            stride = case['input_strides'][0]
            padded = np.zeros((rgb.shape[0], stride), np.uint8)
            padded[:, :rgb.shape[1] * 3] = rgb.reshape(rgb.shape[0], -1)
            view = View(padded.ctypes.data, rgb.shape[1], rgb.shape[0], stride,
                        1)
            failure_start = len(report.get('numeric_failures', []))
            row = {'name': case['name'], 'pose_stages': []}
            report['cases'].append(row)
            print('case', case['name'], 'stage1', flush=True)
            check(
                sha256_file(case['image_path']) == case['image_sha256'],
                'image fixture hash')
            check(
                detect(detector, C.byref(view), .45, 0) == 0,
                f'detector: {error(detector)}')
            ds, row['stage1_timings'] = read(detector, False)
            row['stage1_detections'] = ds
            expected = np.column_stack([
                np.asarray(case['stage1_person_boxes']).reshape(-1, 4),
                case['stage1_person_scores']
            ])
            check(
                len(ds) == len(expected),
                f'person count {len(ds)} != {len(expected)}')
            if len(ds):
                boxes = np.array([d['box'] for d in ds])
                scores = np.array([d['score'] for d in ds])
                row['stage1_box_max_abs'] = max_abs(boxes, expected[:, :4])
                row['stage1_score_max_abs'] = max_abs(scores, expected[:, 4])
                check(
                    row['stage1_box_max_abs'] <= .01 and
                    row['stage1_score_max_abs'] <= 1e-4, f'stage1 {row}')
            for i, expected_pose in enumerate(case['persons']):
                print('case', case['name'], 'stage2', i, flush=True)
                box = (C.c_float * 4)(*expected_pose['bbox'])
                check(
                    pose(poser, C.byref(view), box) == 0,
                    f'pose: {error(poser)}')
                actual, timing = read(poser, True)
                metrics = {}
                row['pose_stages'].append(metrics)
                for axis in range(2):
                    reference = data[f'pose_{i}_raw_{axis}']
                    observed = actual[0][f'raw_{axis}']
                    check(observed.size == reference.size, 'raw output shape')
                    metrics[f'raw_{axis}_max_abs'] = max_abs(
                        observed.reshape(reference.shape), reference)
                    diff = np.abs(observed.reshape(reference.shape) - reference)
                    score_diff = diff[..., -1]
                    score_limit = 1e-4 if axis == 0 else 1e-3
                    check(
                        float(score_diff.max(initial=0)) <= score_limit,
                        'raw score parity')
                    metrics[f'raw_{axis}_score_max_abs'] = float(
                        score_diff.max(initial=0))
                    metrics[f'raw_{axis}_rms'] = float(np.sqrt(np.mean(
                        diff**2))) if diff.size else 0
                    limit = .01 if axis == 0 else .01
                    if diff.size and diff.max() > limit:
                        report.setdefault('numeric_failures', []).append({
                            'raw_axis': axis,
                            'max_abs': float(diff.max(initial=0))
                        })
                    np.save(
                        Path(args.report).with_suffix(
                            f'.{case["name"]}.{i}.{axis}.npy'),
                        actual[0][f'raw_{axis}'])
                metrics.update(compare_points(actual[0], expected_pose))
                metrics['actual_points'] = actual[0]['points']
            print('case', case['name'], 'composition', flush=True)
            check(
                detect(combined, C.byref(view), .45, 0) == 0,
                f'composition: {error(combined)}')
            actual, row['composition_timings'] = read(combined, True)
            check(len(actual) == len(expected), 'composition count')
            if actual:
                row['composition_box_max_abs'] = max_abs(
                    [d['box'] for d in actual], expected[:, :4])
                row['composition_score_max_abs'] = max_abs(
                    [d['score'] for d in actual], expected[:, 4])
                check(
                    row['composition_box_max_abs'] <= .01 and
                    row['composition_score_max_abs'] <= 1e-4,
                    'composition detector parity')
            row['composition_points'] = [
                compare_points(a, b) for a, b in zip(actual, case['persons'])
            ]
            row['composition_detections'] = [{
                k: v for k, v in d.items() if not k.startswith('raw_')
            } for d in actual]
            fingerprint = [(d['box'], d['score'], d['points']) for d in actual]
            check(
                detect(combined, C.byref(view), .45, 0) == 0,
                'repeat composition')
            repeat, _ = read(combined, True)
            check(
                fingerprint == [
                    (d['box'], d['score'], d['points']) for d in repeat
                ], 'determinism')
            row['deterministic'] = True
            check(
                detect(combined, None, .45, 0) != 0 and count(combined) == 0,
                'error clears stale results')
            check(point_count(combined, 0) == -1, 'error clears pose')
            row['error_path'] = True
            row['status'] = 'passed' if len(report.get(
                'numeric_failures', [])) == failure_start else 'failed'
        check(bool(report['cases']), 'at least one selected fixture')
        free(contexts.pop())
        reloaded = context('rtmdet_m_coco_person-source-f32.gguf', True)
        check(
            detect(reloaded, C.byref(view), .45, 0) == 0,
            'reloaded pipeline inference')
        reread, _ = read(reloaded, True)
        check(
            fingerprint == [(d['box'], d['score'], d['points']) for d in reread
                           ], 'reload result equality')
        report['reload'] = True
        check(
            sha256_file(args.lib) == report['library_sha256'],
            'production library changed during verification')
        check(not report.get('numeric_failures'),
              'Strict numeric parity failed; see per-stage metrics')
        pose_rows = [p for c in report['cases'] for p in c['pose_stages']]
        point_rows = pose_rows + [
            p for c in report['cases'] for p in c['composition_points']
        ]
        report['metrics'] = {
            'boxes_max_abs':
                max(
                    max(c.get('stage1_box_max_abs', 0.),
                        c.get('composition_box_max_abs', 0.))
                    for c in report['cases']),
            'det_score_max_abs':
                max(
                    max(c.get('stage1_score_max_abs', 0.),
                        c.get('composition_score_max_abs', 0.))
                    for c in report['cases']),
            'raw_max_abs':
                max((p[f'raw_{axis}_max_abs']
                     for p in pose_rows
                     for axis in range(2)),
                    default=0.),
            'raw_0_score_max_abs':
                max((p['raw_0_score_max_abs'] for p in pose_rows), default=0.),
            'raw_1_score_max_abs':
                max((p['raw_1_score_max_abs'] for p in pose_rows), default=0.),
            'keypoint_max_abs':
                max((p.get('pixel_max_abs', 0.) for p in point_rows),
                    default=0.),
            'keypoint_score_max_abs':
                max((p.get('score_max_abs', 0.) for p in point_rows),
                    default=0.),
            'exact_case_count':
                len(report['cases'])
        }
        report['status'] = 'passed'
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        for ctx in contexts:
            free(ctx)
        bind('options_free', None, ptr)(options)
        bind('shutdown', None)()
        Path(args.report).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
