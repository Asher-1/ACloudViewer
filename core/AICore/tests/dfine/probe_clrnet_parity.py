#!/usr/bin/env python3
"""Compare the production typed lane ABI with independent frozen CLRNet ORT fixtures."""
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


class Point(C.Structure):
    _fields_ = [('x', C.c_float), ('y', C.c_float)]


class Timing(C.Structure):
    _fields_ = [('abi', C.c_uint32), ('valid', C.c_uint32)] + [
        (k, C.c_double) for k in ('pre', 'infer', 'post', 'serialize', 'e2e')
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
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
    model_path = Path(args.cache) / 'clrnet_tusimple_r18-source-f32.gguf'
    model_sha = sha256_file(model_path)
    if args.model_sha256 and args.model_sha256 != [model_sha]:
        ap.error('model SHA-256 mismatch')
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

    opts = bind('options_new', ptr)()
    bind('options_set_device', None, ptr, text)(opts, args.backend.encode())
    bind('options_set_threads', None, ptr, integer)(opts, args.threads)
    load = bind('load_opts', ptr, text, ptr)
    free = bind('free', None, ptr)
    ready = bind('is_ready', integer, ptr)
    error = bind('last_error', text, ptr)
    physical = bind('context_stage_backend', text, ptr, integer)
    detect = bind('detect_lanes_image', integer, ptr, C.POINTER(View))
    count = bind('lane_count', integer, ptr)
    score = bind('lane_score', C.c_float, ptr, integer)
    point_count = bind('lane_point_count', integer, ptr, integer)
    point = bind('lane_point_at', integer, ptr, integer, integer,
                 C.POINTER(Point))
    spline_count = bind('lane_spline_point_count', integer, ptr, integer)
    spline = bind('lane_spline_point_at', integer, ptr, integer, integer,
                  C.POINTER(Point))
    raw = bind('lane_raw', integer, ptr, C.POINTER(C.c_float), integer)
    timing = bind('last_pipeline_timings', integer, ptr, C.POINTER(Timing))
    report = {
        'status': 'failed',
        'backend_requested': args.backend,
        'manifest_sha256': manifest_sha,
        'model_sha256': {
            model_path.name: model_sha
        },
        'library_sha256': sha256_file(args.lib),
        'tolerances': {
            'raw_max_abs': .001,
            'score_max_abs': .0001,
            'spline_px': .01,
            'restored_px': .01
        },
        'cases': []
    }
    ctx = None

    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    def context():
        c = load(str(model_path).encode(), opts)
        check(c and ready(c), f'load: {error(c)}')
        backend = physical(c, 0).decode()
        check(backend.lower() == expected_backend,
              f'physical backend fallback: {backend}')
        report['physical_backend'] = backend
        return c

    def read_points(i, n, fn):
        points = []
        for j in range(n):
            p = Point()
            check(fn(ctx, i, j, C.byref(p)) == 0, 'typed point read')
            points.append([p.x, p.y])
        return points

    def read():
        n = raw(ctx, None, 0)
        a = np.empty(n, np.float32)
        check(
            raw(ctx, a.ctypes.data_as(C.POINTER(C.c_float)), n) == n,
            'raw copy')
        lanes = [{
            'score': score(ctx, i),
            'points': read_points(i, point_count(ctx, i), point),
            'spline': read_points(i, spline_count(ctx, i), spline)
        } for i in range(count(ctx))]
        t = Timing()
        check(
            timing(ctx, C.byref(t)) == 0 and t.abi == 1 and t.valid == 23,
            f'truthful timing mask {t.valid}')
        check(
            t.pre >= 0 and t.infer > 0 and t.post >= 0 and t.serialize == 0 and
            t.e2e >= t.infer, 'timing stages')
        check(
            bind('detection_count', integer, ptr)(ctx) == 0,
            'lanes must never be boxes')
        return a, lanes, {k: getattr(t, k) for k, _ in t._fields_}

    try:
        ctx = context()
        baseline = None
        for case in cases:
            path = Path(case['arrays']['path'])
            check(sha256_file(path) == case['arrays']['sha256'], 'fixture SHA')
            data = np.load(path)
            rgb = data['image_rgb']
            buffer = np.zeros((rgb.shape[0], case['input_strides'][0]),
                              np.uint8)
            buffer[:, :rgb.shape[1] * 3] = rgb.reshape(rgb.shape[0], -1)
            view = View(buffer.ctypes.data, rgb.shape[1], rgb.shape[0],
                        buffer.shape[1], 1)
            row = {'name': case['name']}
            report['cases'].append(row)
            check(detect(ctx, C.byref(view)) == 0, f'inference: {error(ctx)}')
            a, lanes, row['timings'] = read()
            row['raw_max_abs'] = max_abs(a, data['raw'].ravel())
            row.update(restored_max_abs=0.,
                       endpoint_max_abs=0.,
                       score_max_abs=0.)
            row['lanes'] = lanes
            check(row['raw_max_abs'] <= .001,
                  f'raw max abs {row["raw_max_abs"]}')
            check(len(lanes) == len(case['shapes']), f'lane count {len(lanes)}')
            expected = sorted(zip(case['splines'],
                                  data.get('nms_predictions', [])),
                              key=lambda v: int(v[0][0][0]))
            for i, lane in enumerate(lanes):
                points = np.asarray(lane['points'])
                # Frozen source sorts by the first canonical integer x and emits endpoints only.
                shape = case['shapes'][i]
                check(points.shape[0] >= 2, 'line needs endpoints')
                ref_points = np.asarray(case['lanes'][i]['points'])
                check(points.shape == ref_points.shape,
                      'restored lane sample count')
                delta = max_abs(points, ref_points)
                row['restored_max_abs'] = max(row['restored_max_abs'], delta)
                check(delta <= .01, 'complete restored lane array')
                delta = max_abs(points[[0, -1]], shape['points'])
                row['endpoint_max_abs'] = max(row['endpoint_max_abs'], delta)
                check(delta <= .01, 'exact restored endpoints')
                ref_spline, pred = expected[i]
                b = np.asarray(ref_spline)
                check(
                    np.asarray(lane['spline']).shape == b.shape,
                    'spline sample count')
                delta = max_abs(lane['spline'], b)
                row.setdefault('spline_max_abs', []).append(delta)
                check(delta <= .01, f'spline pixel error {delta}')
                logits = pred[:2]
                exp = np.exp(logits - np.max(logits))
                ref_score = float(exp[1] / exp.sum())
                delta = max_abs(lane['score'], ref_score)
                row['score_max_abs'] = max(row['score_max_abs'], delta)
                check(delta <= .0001, 'lane score')
            if case['name'] == 'positive_tusimple':
                baseline = a.copy()
            if case['name'] == 'padded_stride' and baseline is not None:
                check(np.array_equal(a, baseline),
                      'padded row stride equivalence')
            check(detect(ctx, C.byref(view)) == 0, 'repeat inference')
            repeated, repeated_lanes, _ = read()
            check(
                np.array_equal(a, repeated) and lanes == repeated_lanes,
                'repeated determinism')
            check(
                detect(ctx, None) == -1 and count(ctx) == 0 and
                raw(ctx, None, 0) == 0 and error(ctx),
                'clear failed inference results')
            check(
                detect(ctx, C.byref(view)) == 0 and error(ctx) == b'',
                'error clearing')
            free(ctx)
            ctx = None
            ctx = context()
            check(detect(ctx, C.byref(view)) == 0, 'reload inference')
            reloaded, reload_lanes, _ = read()
            check(
                np.array_equal(a, reloaded) and lanes == reload_lanes,
                'reload determinism')
            row['status'] = 'passed'
            print(case['name'], 'passed', flush=True)
        report['metrics'] = {
            key: max(c[key] for c in report['cases'])
            for key in ('raw_max_abs', 'restored_max_abs', 'endpoint_max_abs',
                        'score_max_abs')
        }
        report['metrics']['spline_max_abs'] = max(
            (v for c in report['cases'] for v in c.get('spline_max_abs', [])),
            default=0.)
        report['metrics']['exact_case_count'] = len(report['cases'])
        check(
            sha256_file(args.lib) == report['library_sha256'],
            'production library changed during verification')
        report['status'] = 'passed'
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        if ctx:
            free(ctx)
        bind('options_free', None, ptr)(opts)
        bind('shutdown', None)()
        Path(args.report).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
