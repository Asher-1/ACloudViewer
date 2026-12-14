#!/usr/bin/env python3
"""Compare native InternImage classification against frozen-source ORT fixtures."""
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


class Classification(C.Structure):
    _fields_ = [('class_id', C.c_uint32), ('class_name', C.c_char_p),
                ('probability', C.c_float), ('logit', C.c_float)]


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
    if not manifest.get('cases'):
        ap.error('at least one reference fixture is required')
    model_path = Path(args.cache) / 'internimage_l_22kto1k_384-source-f32.gguf'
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
        function = getattr(lib, 'aicore_dfine_' + name)
        function.restype, function.argtypes = ret, list(types)
        return function

    opts = bind('options_new', ptr)()
    bind('options_set_device', None, ptr, text)(opts, args.backend.encode())
    bind('options_set_threads', None, ptr, integer)(opts, args.threads)
    load = bind('load_opts', ptr, text, ptr)
    free = bind('free', None, ptr)
    ready = bind('is_ready', integer, ptr)
    error = bind('last_error', text, ptr)
    physical = bind('context_stage_backend', text, ptr, integer)
    classify = bind('classify_image', integer, ptr, C.POINTER(View))
    count = bind('classification_count', integer, ptr)
    item = bind('classification_at', integer, ptr, integer,
                C.POINTER(Classification))
    raw = bind('classification_logits', integer, ptr, C.POINTER(C.c_float),
               integer)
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
            'logits_max_abs': .001,
            'logits_cosine_min': .999999,
            'probability_max_abs': .0001
        },
        'cases': []
    }
    ctx = None

    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    def context():
        value = load(str(model_path).encode(), opts)
        check(value and ready(value), f'load: {error(value)}')
        backend = physical(value, 0).decode()
        check(backend.lower() == expected_backend,
              f'physical backend fallback: {backend}')
        report['physical_backend'] = backend
        check(
            bind('context_has_classification', integer, ptr)(value) == 1,
            'typed classification capability')
        return value

    def read():
        check(
            count(ctx) == 1000 and raw(ctx, None, 0) == 1000,
            'exact 1000-class output')
        logits = np.empty(1000, np.float32)
        check(
            raw(ctx, logits.ctypes.data_as(C.POINTER(C.c_float)), 1000) == 1000,
            'raw logit copy')
        check(
            raw(ctx, logits.ctypes.data_as(C.POINTER(C.c_float)), 999) == -1,
            'short output capacity rejected')
        probabilities, names = [], []
        for index in range(1000):
            result = Classification()
            check(
                item(ctx, index, C.byref(result)) == 0 and
                result.class_id == index and result.logit == logits[index],
                'typed class identity/logit')
            probabilities.append(result.probability)
            names.append(result.class_name.decode())
        check(
            item(ctx, 1000, C.byref(Classification())) == -1,
            'out-of-range classification rejected')
        t = Timing()
        check(
            timing(ctx, C.byref(t)) == 0 and t.abi == 1 and t.valid == 23,
            f'truthful timing mask {t.valid}')
        check(
            t.pre >= 0 and t.infer > 0 and t.post >= 0 and t.serialize == 0 and
            t.e2e >= t.infer, 'timing stages')
        check(
            bind('detection_count', integer, ptr)(ctx) == 0 and
            bind('lane_count', integer, ptr)(ctx) == -1 and
            bind('context_has_pose', integer, ptr)(ctx) == 0 and
            bind('context_has_lanes', integer, ptr)(ctx) == 0,
            'no box, pose or lane leakage')
        return logits, np.asarray(probabilities), names, {
            key: getattr(t, key) for key, _ in t._fields_
        }

    try:
        ctx = context()
        for case in manifest['cases']:
            path = Path(case['path'])
            check(sha256_file(path) == case['sha256'], 'reference SHA-256')
            data = np.load(path)
            rgb = data['image_rgb']
            stride = max(case['strides'][0], rgb.shape[1] * 3)
            buffer = np.zeros((rgb.shape[0], stride), np.uint8)
            buffer[:, :rgb.shape[1] * 3] = rgb.reshape(rgb.shape[0], -1)
            view = View(buffer.ctypes.data, rgb.shape[1], rgb.shape[0], stride,
                        1)
            row = {'name': case['name']}
            report['cases'].append(row)
            check(classify(ctx, C.byref(view)) == 0, f'inference: {error(ctx)}')
            logits, probabilities, names, row['timings'] = read()
            ref = data['logits'].ravel().astype(np.float64)
            row['logits_max_abs'] = max_abs(logits, ref)
            row['logits_cosine'] = float(
                np.dot(logits, ref) /
                (np.linalg.norm(logits) * np.linalg.norm(ref)))
            row['probability_max_abs'] = max_abs(probabilities,
                                                 data['probabilities'].ravel())
            ids = np.argsort(-probabilities, kind='stable')[:5].tolist()
            row['top5_ids'] = ids
            row['top5_names'] = [names[i] for i in ids]
            check(
                row['logits_max_abs'] <= .001 and
                row['logits_cosine'] >= .999999, f'logit parity: {row}')
            check(row['probability_max_abs'] <= .0001, 'softmax parity')
            check(
                ids == case['top5_ids'] and
                row['top5_names'] == case['top5_names'],
                'exact top-1/top-5 IDs and names')
            flags = {name: index == ids[0] for index, name in enumerate(names)}
            check(
                flags == case['flags'] and case['shapes'] == [] and
                case['replace'] is False, 'frozen AutoLabelingResult semantics')
            check(classify(ctx, C.byref(view)) == 0, 'repeat inference')
            repeated, repeated_prob, _, _ = read()
            check(
                np.array_equal(logits, repeated) and
                np.array_equal(probabilities, repeated_prob), 'determinism')
            tight = np.ascontiguousarray(rgb)
            tight_view = View(tight.ctypes.data, rgb.shape[1], rgb.shape[0],
                              rgb.shape[1] * 3, 1)
            check(classify(ctx, C.byref(tight_view)) == 0, 'tight row input')
            check(np.array_equal(logits,
                                 read()[0]), 'padded row-stride equivalence')
            check(
                classify(ctx, None) == -1 and count(ctx) == 0 and
                raw(ctx, None, 0) == 0 and timing(ctx, C.byref(Timing())) == -1,
                'failed inference clears results and timing')
            check(
                classify(ctx, C.byref(view)) == 0 and not error(ctx),
                'success clears error')
            free(ctx)
            ctx = None
            ctx = context()
            check(
                classify(ctx, C.byref(view)) == 0 and
                np.array_equal(logits,
                               read()[0]), 'reload equivalence')
            row.update(status='passed',
                       flags=True,
                       stride=True,
                       deterministic=True,
                       error_clearing=True,
                       reload=True,
                       no_result_leakage=True)
        report['metrics'] = {
            'logits_max_abs':
                max(c['logits_max_abs'] for c in report['cases']),
            'logits_min_cosine':
                min(c['logits_cosine'] for c in report['cases']),
            'probability_max_abs':
                max(c['probability_max_abs'] for c in report['cases']),
            'exact_case_count':
                len(report['cases'])
        }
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
        Path(args.report).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
