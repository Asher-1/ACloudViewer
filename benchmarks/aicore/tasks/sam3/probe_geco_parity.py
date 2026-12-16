#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Compare native GeCo with independently pinned upstream GPU fixtures.

This gate consumes references; it never runs a reference inference framework.
All native graph nodes must stay on the requested physical GPU backend.
"""
import argparse
import ctypes as C
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('width', C.c_int32),
                ('height', C.c_int32), ('stride', C.c_size_t),
                ('format', C.c_int)]


class Box(C.Structure):
    _fields_ = [(name, C.c_float) for name in ('x0', 'y0', 'x1', 'y1')]


class Timings(C.Structure):
    _fields_ = [('abi_version', C.c_uint32), ('valid_fields', C.c_uint32),
                ('preprocess_ms', C.c_double), ('inference_ms', C.c_double),
                ('postprocess_ms', C.c_double),
                ('serialization_ms', C.c_double), ('e2e_ms', C.c_double)]


class LegacyTimings(C.Structure):
    _fields_ = [(name, C.c_double) for name in ('preprocess_ms', 'inference_ms',
                                                'postprocess_ms', 'e2e_ms')]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lib', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--backend',
                        choices=['cuda', 'cuda:0', 'vulkan', 'vulkan:0'],
                        required=True)
    captures = parser.add_mutually_exclusive_group(required=True)
    captures.add_argument(
        '--features',
        nargs=2,
        metavar=('PIGEONS_JSON', 'BLANK_JSON'),
        help='Retained encoder/HQ captures from the GPU probe')
    captures.add_argument('--feature-probe',
                          help='Built bench_sam3_backend_acceptance executable')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--model-sha256')
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    if ':' not in args.backend:
        args.backend += ':0'
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.manifest or not Path(args.manifest).is_file():
        report_path.write_text(
            json.dumps(
                dict(status='incomplete',
                     error='Pinned GeCo GPU reference is unavailable')) + '\n')
        raise SystemExit(77)
    report = dict(status='failed',
                  backend_requested=args.backend,
                  library_sha256=digest(args.lib),
                  model_sha256=digest(args.model),
                  manifest_sha256=digest(args.manifest),
                  cases=[],
                  tolerances=dict(candidate_box_max_abs=.0001,
                                  candidate_score_max_abs=.0001,
                                  final_box_max_abs_px=.01,
                                  feature_max_abs=.001,
                                  feature_min_cosine=.999999))
    lib = C.CDLL(args.lib)
    ptr, integer = C.c_void_p, C.c_int

    def bind(name, ret, *types):
        fn = getattr(lib, 'aicore_sam3_' + name)
        fn.restype, fn.argtypes = ret, list(types)
        return fn

    opts = bind('options_new', ptr)()
    bind('options_set_device', None, ptr, C.c_char_p)(opts,
                                                      args.backend.encode())
    bind('options_set_threads', None, ptr, integer)(opts, 4)
    load = bind('load_opts', ptr, C.c_char_p, ptr)
    free = bind('free', None, ptr)
    error = bind('last_error', C.c_char_p, ptr)
    physical = bind('context_backend_name', C.c_char_p, ptr)
    model_type = bind('context_model_type', integer, ptr)
    image_count = bind('count_image_view', ptr, ptr, C.POINTER(Box), integer,
                       C.POINTER(View))
    count = bind('count_exemplars', ptr, ptr, C.POINTER(Box), integer)
    result_free = bind('count_result_free', None, ptr)
    result_size = bind('count_result_size', integer, ptr)
    candidate_size = bind('count_candidate_size', integer, ptr)
    result_box = bind('count_result_box', integer, ptr, integer, C.POINTER(Box),
                      C.POINTER(C.c_float))
    candidate_box = bind('count_candidate_box', integer, ptr, integer,
                         C.POINTER(Box), C.POINTER(C.c_float))
    clear = bind('clear_image', integer, ptr)
    timing = bind('last_pipeline_timings', integer, ptr, C.POINTER(Timings))
    legacy_timing = bind('last_timings', integer, ptr, C.POINTER(LegacyTimings))
    ctx = None

    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    def open_context():
        value = load(str(args.model).encode(), opts)
        check(value, f'load: {error(None)}')
        try:
            name = physical(value).decode()
            expected = 'CUDA0' if args.backend == 'cuda:0' else 'Vulkan0'
            check(name.lower() == expected.lower(), f'physical backend: {name}')
            check(model_type(value) == 8, 'GeCo model capability')
            report['physical_backend'] = name
        except Exception:
            free(value)
            raise
        return value

    def view_of(rgb, padding=0):
        height, width = rgb.shape[:2]
        buffer = np.zeros((height, width * 3 + padding), np.uint8)
        buffer[:, :width * 3] = rgb.reshape(height, width * 3)
        return buffer, View(buffer.ctypes.data, width, height,
                            buffer.strides[0], 1)

    def unpack(result, raw=False):
        n = (candidate_size if raw else result_size)(result)
        boxes, scores = np.empty((n, 4), np.float32), np.empty(n, np.float32)
        for i in range(n):
            box, score = Box(), C.c_float()
            check((candidate_box if raw else result_box)(result, i,
                                                         C.byref(box),
                                                         C.byref(score)) == 0,
                  'typed result access')
            boxes[i] = [getattr(box, name) for name, _ in Box._fields_]
            scores[i] = score.value
        check(
            np.isfinite(boxes).all() and np.isfinite(scores).all(),
            'finite output')
        return boxes, scores

    def infer(boxes, view):
        result = image_count(ctx, boxes, len(boxes), C.byref(view))
        check(result, f'count: {error(ctx)}')
        try:
            return (*unpack(result, True), *unpack(result))
        finally:
            result_free(result)

    def delta(actual, expected, label):
        check(actual.shape == expected.shape,
              f'{label}: shape {actual.shape} vs {expected.shape}')
        return float(np.max(np.abs(actual - expected))) if actual.size else 0.

    def stages():
        value = Timings()
        check(
            timing(ctx, C.byref(value)) == 0 and value.abi_version == 1 and
            value.valid_fields == 23, 'truthful timing field mask')
        values = {name: getattr(value, name) for name, _ in Timings._fields_}
        durations = [
            value.preprocess_ms, value.inference_ms, value.postprocess_ms,
            value.e2e_ms
        ]
        check(
            np.isfinite(durations).all() and min(durations) >= 0 and
            value.inference_ms > 0 and value.serialization_ms == 0 and
            value.e2e_ms + .001 >= sum(durations[:3]), 'timing boundaries')
        return values

    try:
        check(
            not args.manifest_sha256 or
            report['manifest_sha256'] == args.manifest_sha256,
            'pinned independent reference manifest digest')
        check(
            not args.model_sha256 or
            report['model_sha256'] == args.model_sha256,
            'pinned native model digest')
        manifest = json.loads(Path(args.manifest).read_text())
        check(
            manifest['status'] == 'passed' and not manifest['cpu_ep_fallback'],
            'independent GPU reference passed without CPU fallback')
        image = manifest['image']
        check(
            digest(image['path']) == image['sha256'], 'reference image digest')
        rgb = cv2.cvtColor(cv2.imread(image['path']), cv2.COLOR_BGR2RGB)
        check(rgb is not None, 'reference image decodes')
        if args.feature_probe:
            blank_path = report_path.with_suffix('.blank.png')
            check(cv2.imwrite(str(blank_path), np.zeros_like(rgb)),
                  'write the exact blank encoder fixture')
            args.features = []
            for name, image_path in [('pigeons', image['path']),
                                     ('blank', str(blank_path))]:
                prefix = report_path.with_suffix('.' + name)
                command = [
                    args.feature_probe, '--geco-features', args.model,
                    report['model_sha256'], image_path,
                    args.backend.split(':')[0],
                    str(prefix)
                ]
                log_path = prefix.with_suffix(prefix.suffix + '.log')
                with log_path.open('w') as log:
                    result = subprocess.run(command,
                                            stdout=log,
                                            stderr=subprocess.STDOUT,
                                            timeout=1200,
                                            check=False)
                check(result.returncode == 0,
                      'GeCo GPU feature capture failed: ' + str(log_path))
                capture = next(
                    json.loads(line)
                    for line in reversed(log_path.read_text().splitlines())
                    if line.strip().startswith('{'))
                capture_path = prefix.with_suffix(prefix.suffix + '.json')
                capture_path.write_text(json.dumps(capture, indent=2) + '\n')
                args.features.append(str(capture_path))
        report['encoder_cases'] = []
        for case, capture_path in zip(manifest['encoder_cases'], args.features):
            check(
                digest(case['npz']) == case['sha256'],
                'encoder reference digest')
            capture = json.loads(Path(capture_path).read_text())
            expected_backend = 'CUDA0' if args.backend == 'cuda:0' else 'Vulkan0'
            check(
                capture['status'] == 'passed' and
                capture['physical_backend'].lower() == expected_backend.lower()
                and capture['model_sha256'] == report['model_sha256'],
                'encoder capture model and physical GPU')
            check(
                digest(capture['image']) == capture['image_sha256'],
                'encoder capture input digest')
            if case['name'] == 'pigeons':
                check(capture['image_sha256'] == image['sha256'],
                      'encoder capture image digest')
            else:
                blank = cv2.imread(capture['image'])
                check(
                    case['name'] == 'blank' and blank is not None and
                    blank.shape == rgb.shape and not np.any(blank),
                    'blank encoder capture contains the exact zero image')
            with np.load(case['npz']) as reference:
                for item in capture['tensors']:
                    check(
                        digest(item['path']) == item['sha256'],
                        'retained encoder tensor digest')
                    actual = np.fromfile(
                        item['path'], dtype=np.float32).reshape(item['shape'])
                    key = {
                        'sam_hq_image_embedding': 'image_embeddings',
                        'geco_hq_features': 'hq_features'
                    }[item['name']]
                    expected = reference[key].transpose(0, 2, 3, 1)
                    error_max = delta(actual, expected, key)
                    x, y = actual.ravel().astype(
                        np.float64), expected.ravel().astype(np.float64)
                    cosine = float(
                        np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
                    row = dict(name=case['name'],
                               tensor=key,
                               status='failed',
                               max_abs=error_max,
                               cosine=cosine,
                               capture_sha256=digest(capture_path))
                    report['encoder_cases'].append(row)
                    check(
                        np.isfinite(actual).all() and error_max <= .001 and
                        cosine >= .999999, f'encoder/HQ feature parity: {row}')
                    row['status'] = 'passed'
            check({item['name'] for item in capture['tensors']
                  } == {'sam_hq_image_embedding', 'geco_hq_features'},
                  'both retained GeCo encoder outputs are audited')
        check(
            len(report['encoder_cases']) == 4,
            'pigeons and blank encoder/HQ acceptance coverage')
        ctx = open_context()
        for case in manifest['cases']:
            check(
                digest(case['npz']) == case['sha256'],
                'reference tensor digest')
            with np.load(case['npz']) as reference:
                expected = {k: reference[k].copy() for k in reference.files}
            pixels = np.zeros_like(rgb) if case['name'] == 'blank' else rgb
            buffer, view = view_of(pixels, 29)
            prompts = (Box * len(case['prompt']))(
                *(Box(*p['data']) for p in case['prompt']))
            a = infer(prompts, view)
            row = dict(name=case['name'],
                       status='failed',
                       candidate_count=len(a[0]),
                       final_count=len(a[2]),
                       candidate_box_max_abs=delta(a[0],
                                                   expected['pred_boxes'][0],
                                                   'candidate boxes'),
                       candidate_score_max_abs=delta(a[1], expected['box_v'][0],
                                                     'candidate scores'),
                       final_box_max_abs_px=delta(a[2], expected['final_boxes'],
                                                  'NMS and restored boxes'),
                       timings=stages())
            report['cases'].append(row)
            check(
                row['candidate_box_max_abs'] <= .0001 and
                row['candidate_score_max_abs'] <= .0001 and
                row['final_box_max_abs_px'] <= .01,
                f'upstream GeCo parity: {row}')
            b = infer(prompts, view)
            check(all(np.array_equal(x, y) for x, y in zip(a, b)),
                  'deterministic repeated counting')
            legacy = LegacyTimings()
            check(
                legacy_timing(ctx, C.byref(legacy)) == 0 and
                legacy.preprocess_ms == 0, 'identical image reuses encoder')
            tight_buffer, tight_view = view_of(pixels)
            c = infer(prompts, tight_view)
            check(all(np.array_equal(x, y) for x, y in zip(a, c)),
                  'padded and tight image views match')
            check(
                legacy_timing(ctx, C.byref(legacy)) == 0 and
                legacy.preprocess_ms == 0,
                'stride changes preserve content cache')
            check(
                not image_count(ctx, prompts, len(prompts), None) and
                error(ctx), 'invalid image reports an error')
            check(not count(ctx, None, 0) and error(ctx),
                  'empty exemplars rejected')
            invalid = (Box * 1)(Box(20, 20, 10, 10))
            check(not count(ctx, invalid, 1) and error(ctx),
                  'negative-area exemplars rejected')
            d = infer(prompts, view)
            check(
                not error(ctx) and
                all(np.array_equal(x, y) for x, y in zip(a, d)),
                'valid input clears error without corrupting features')
            row.update(status='passed',
                       deterministic=True,
                       stride=True,
                       cache=True,
                       error_clearing=True,
                       output_sha256=hashlib.sha256(b''.join(
                           x.tobytes() for x in a)).hexdigest())
        check(
            clear(ctx) == 0 and not count(ctx, prompts, len(prompts)),
            'clear releases image features')
        fresh = infer(prompts, view)
        check(
            legacy_timing(ctx, C.byref(legacy)) == 0 and
            legacy.preprocess_ms > 0, 'clear requires a fresh encode')
        check(all(np.array_equal(x, y) for x, y in zip(d, fresh)),
              'clear preserves model and numeric behavior')
        token_new = lib.aicore_cancel_token_new
        token_new.restype, token_new.argtypes = ptr, []
        token = token_new()
        check(token, 'cancellation token')
        for name in ('request', 'free'):
            fn = getattr(lib, 'aicore_cancel_token_' + name)
            fn.restype, fn.argtypes = None, [ptr]
        for name in ('begin', 'end'):
            fn = getattr(lib, 'aicore_cancel_scope_' + name)
            fn.restype, fn.argtypes = None, [ptr]
        try:
            lib.aicore_cancel_token_request(token)
            lib.aicore_cancel_scope_begin(token)
            try:
                check(
                    not image_count(ctx, prompts, len(prompts), C.byref(view))
                    and b'cancel' in error(ctx).lower(),
                    'pre-requested cancellation')
            finally:
                lib.aicore_cancel_scope_end(token)
        finally:
            lib.aicore_cancel_token_free(token)
        recovered = infer(prompts, view)
        check(
            not error(ctx) and
            all(np.array_equal(x, y) for x, y in zip(fresh, recovered)),
            'cancelled scope does not poison subsequent inference')
        free(ctx)
        ctx = None
        ctx = open_context()
        reloaded = infer(prompts, view)
        check(all(np.array_equal(x, y) for x, y in zip(fresh, reloaded)),
              'model reload preserves numeric results')
        report['metrics'] = dict(
            encoder_feature_max_abs=max(
                x['max_abs'] for x in report['encoder_cases']),
            encoder_feature_min_cosine=min(
                x['cosine'] for x in report['encoder_cases']),
            candidate_box_error=max(
                x['candidate_box_max_abs'] for x in report['cases']),
            candidate_score_error=max(
                x['candidate_score_max_abs'] for x in report['cases']),
            final_box_error_px=max(
                x['final_box_max_abs_px'] for x in report['cases']),
            exact_case_count=len(report['cases']))
        report.update(status='passed',
                      clear=True,
                      reload=True,
                      cancellation=True)
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        if ctx:
            free(ctx)
        bind('options_free', None, ptr)(opts)
        Path(args.report).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
