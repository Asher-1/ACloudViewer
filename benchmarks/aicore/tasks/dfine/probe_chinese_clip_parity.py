#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Check native Chinese-CLIP against pinned, independently generated fixtures.

GPU acceptance only. Reference generation is a separate upstream operation;
this gate never imports an inference framework or changes its reference data.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('width', C.c_int32),
                ('height', C.c_int32), ('stride', C.c_size_t),
                ('format', C.c_int)]


class Timings(C.Structure):
    _fields_ = [('abi_version', C.c_uint32), ('valid_fields', C.c_uint32),
                ('preprocess_ms', C.c_double), ('inference_ms', C.c_double),
                ('postprocess_ms', C.c_double),
                ('serialization_ms', C.c_double), ('e2e_ms', C.c_double)]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def max_abs(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if (actual.shape != expected.shape or not np.isfinite(actual).all() or
            not np.isfinite(expected).all()):
        raise ValueError('non-finite values or mismatched reference shape')
    return float(np.max(np.abs(actual - expected), initial=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lib', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--model-sha256', action='append')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--backend',
                        choices=['cuda', 'cuda:0', 'vulkan', 'vulkan:0'],
                        required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    args.backend = {
        'cuda': 'cuda:0',
        'vulkan': 'vulkan:0'
    }.get(args.backend, args.backend)
    if args.threads < 1:
        parser.error('--threads must be positive')
    manifest_sha = digest(args.manifest)
    if args.manifest_sha256 and manifest_sha != args.manifest_sha256:
        parser.error('reference manifest SHA-256 mismatch')
    manifest = json.loads(Path(args.manifest).read_text())
    if not manifest.get('fixture_classes') or not manifest.get('cases'):
        parser.error('at least one text and image fixture is required')
    model_sha = {
        role:
            digest(
                Path(args.cache) /
                ('chinese_clip_vit_b16_' + role + '-source-f32.gguf'))
        for role in ('image', 'text')
    }
    if args.model_sha256 and args.model_sha256 != list(model_sha.values()):
        parser.error('model SHA-256 mismatch; expected image then text')
    lib = C.CDLL(args.lib)
    ptr, integer, text = C.c_void_p, C.c_int, C.c_char_p
    float_ptr = C.POINTER(C.c_float)

    def bind(name, ret, *types):
        function = getattr(lib, 'aicore_dfine_' + name)
        function.restype, function.argtypes = ret, list(types)
        return function

    opts = bind('options_new', ptr)()
    bind('options_set_device', None, ptr, text)(opts, args.backend.encode())
    bind('options_set_threads', None, ptr, integer)(opts, args.threads)
    free = bind('free', None, ptr)
    load = bind('load_clip_opts', ptr, text, text, ptr)
    ready = bind('is_ready', integer, ptr)
    error = bind('last_error', text, ptr)
    physical = bind('context_stage_backend', text, ptr, integer)
    encode_text = bind('clip_encode_text', integer, ptr, text)
    encode_image = bind('clip_encode_image', integer, ptr, C.POINTER(View))
    tokens = bind('clip_tokens', integer, ptr, C.POINTER(C.c_int32), integer)
    embedding = bind('clip_embedding', float_ptr, ptr, integer, integer,
                     C.POINTER(C.c_size_t))
    set_classes = bind('clip_set_classes', integer, ptr, C.POINTER(text),
                       C.c_size_t)
    classify = bind('clip_classify_image', integer, ptr, C.POINTER(View))
    probabilities = bind('clip_probabilities', float_ptr, ptr,
                         C.POINTER(C.c_size_t))
    timings = bind('last_pipeline_timings', integer, ptr, C.POINTER(Timings))
    report = dict(status='failed',
                  backend_requested=args.backend,
                  library_sha256=digest(args.lib),
                  manifest_sha256=manifest_sha,
                  model_sha256=model_sha,
                  tolerances=dict(raw_max_abs=.001,
                                  cosine_min=.999999,
                                  normalized_max_abs=.0001,
                                  probability_max_abs=.0001),
                  cases=[])
    ctx = None

    def check(ok, message):
        if not ok:
            raise AssertionError(message)

    def fixture(path, sha):
        check(digest(path) == sha, f'reference digest: {path}')
        return np.load(path)

    def read_embedding(is_text, normalized):
        count = C.c_size_t()
        data = embedding(ctx, is_text, normalized, C.byref(count))
        check(bool(data) and count.value == 512, 'typed 512-vector')
        values = np.ctypeslib.as_array(data, shape=(512,)).copy()
        check(np.isfinite(values).all(), 'finite embedding')
        return values

    def compare(raw, norm, expected_raw, expected_norm, name):
        a, b = raw.astype(np.float64), expected_raw.ravel().astype(np.float64)
        row = dict(name=name,
                   raw_max_abs=max_abs(a, b),
                   cosine=float(
                       np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)),
                   normalized_max_abs=max_abs(norm, expected_norm.ravel()))
        report['cases'].append(row)
        check(
            row['raw_max_abs'] <= .001 and row['cosine'] >= .999999 and
            row['normalized_max_abs'] <= .0001, f'embedding parity: {row}')
        row['status'] = 'passed'
        return row

    def view_of(rgb, padding=0):
        height, width = rgb.shape[:2]
        buffer = np.zeros((height, width * 3 + padding), np.uint8)
        buffer[:, :width * 3] = rgb.reshape(height, -1)
        return buffer, View(buffer.ctypes.data, width, height,
                            buffer.strides[0], 1)

    def open_context():
        cache = Path(args.cache)
        value = load(
            str(cache / 'chinese_clip_vit_b16_image-source-f32.gguf').encode(),
            str(cache / 'chinese_clip_vit_b16_text-source-f32.gguf').encode(),
            opts)
        if not value or not ready(value):
            message = error(value)
            if value:
                free(value)
            raise AssertionError(f'load: {message}')
        backends = [physical(value, i).decode() for i in range(2)]
        expected = 'CUDA0' if args.backend == 'cuda:0' else 'Vulkan0'
        check(all(b.lower() == expected.lower() for b in backends),
              f'physical backend fallback: {backends}')
        report['physical_backends'] = backends
        check(
            bind('context_has_clip', integer, ptr)(value) == 1,
            'paired CLIP capability')
        return value

    try:
        ctx = open_context()
        labels = manifest['fixture_classes']
        reference = fixture(manifest['text']['path'],
                            manifest['text']['sha256'])
        for i, label in enumerate(labels):
            check(encode_text(ctx, label.encode()) == 0, f'text: {error(ctx)}')
            ids = np.empty(52, np.int32)
            check(
                tokens(ctx, ids.ctypes.data_as(C.POINTER(C.c_int32)), 52) == 52,
                'token copy')
            check(np.array_equal(ids, reference['tokens'][i]),
                  f'exact frozen WordPiece tokens: {label}, {ids}')
            compare(read_embedding(1, 0), read_embedding(1, 1),
                    reference['raw_embeddings'][i], reference['embeddings'][i],
                    'text:' + label)
        names = (text * len(labels))(*(s.encode() for s in labels))
        check(
            set_classes(ctx, names, len(labels)) == 0, f'labels: {error(ctx)}')
        cases = [(r, False) for r in manifest['cases']]
        cases += [(dict(name=r['edge_reference'] + ':' + r['mode'],
                        path=r['numeric_path'],
                        sha256=r['numeric_sha256'],
                        argmax=r['argmax']), True)
                  for r in manifest['composition']
                  if 'numeric_path' in r]
        for case, crop in cases:
            data = fixture(case['path'], case['sha256'])
            rgb = data['crop_rgb' if crop else 'image_rgb']
            buffer, view = view_of(rgb, 29)
            check(classify(ctx, C.byref(view)) == 0, f'image: {error(ctx)}')
            raw, norm = read_embedding(0, 0), read_embedding(0, 1)
            if not crop:
                row = compare(raw, norm, data['raw_embeddings'],
                              data['embeddings'], case['name'])
            else:
                row = dict(name=case['name'],
                           normalized_max_abs=max_abs(
                               norm, data['image_embedding'].ravel()))
                report['cases'].append(row)
                check(row['normalized_max_abs'] <= .0001,
                      f'crop embedding: {row}')
            count = C.c_size_t()
            values = probabilities(ctx, C.byref(count))
            check(count.value == len(labels), 'probability count')
            probs = np.ctypeslib.as_array(values, shape=(len(labels),)).copy()
            row['probability_max_abs'] = max_abs(probs,
                                                 data['probabilities'].ravel())
            row['argmax'] = int(probs.argmax())
            check(
                row['probability_max_abs'] <= .0001 and
                row['argmax'] == case['argmax'], f'crop classification: {row}')
            stages = Timings()
            check(
                timings(ctx, C.byref(stages)) == 0 and
                stages.abi_version == 1 and stages.valid_fields == 23,
                'truthful native pipeline timing fields')
            measured = [
                stages.preprocess_ms, stages.inference_ms,
                stages.postprocess_ms, stages.e2e_ms
            ]
            check(
                np.isfinite(measured).all() and min(measured) >= 0 and
                stages.inference_ms > 0 and
                stages.e2e_ms >= sum(measured[:3]) - .001 and
                stages.serialization_ms == 0, 'pipeline timing boundaries')
            row['timings'] = dict(
                zip([
                    'preprocess_ms', 'inference_ms', 'postprocess_ms', 'e2e_ms'
                ], measured))
            check(
                classify(ctx, C.byref(view)) == 0 and
                np.array_equal(raw, read_embedding(0, 0)), 'determinism')
            tight, tight_view = view_of(rgb)
            check(
                encode_image(ctx, C.byref(tight_view)) == 0 and
                np.array_equal(raw, read_embedding(0, 0)), 'stride equivalence')
            check(
                encode_image(ctx, None) == -1 and
                not embedding(ctx, 0, 0, C.byref(count)) and
                count.value == 0 and not probabilities(ctx, C.byref(count)) and
                count.value == 0, 'invalid input clears results')
            check(
                encode_image(ctx, C.byref(view)) == 0 and not error(ctx),
                'success clears error')
            row.update(status='passed',
                       stride=True,
                       deterministic=True,
                       error_clearing=True)
        check(set_classes(ctx, None, 1) == -1, 'NULL label array rejected')
        check(
            classify(ctx, C.byref(view)) == -1 and
            not probabilities(ctx, C.byref(count)), 'failed labels clear cache')
        check(set_classes(ctx, names, len(labels)) == 0, 'label reload')
        free(ctx)
        ctx = None
        ctx = open_context()
        check(encode_text(ctx, labels[0].encode()) == 0, 'context reload')
        compare(read_embedding(1, 0), read_embedding(1, 1),
                reference['raw_embeddings'][0], reference['embeddings'][0],
                'reload:' + labels[0])
        report['metrics'] = dict(
            raw_max_abs=max(
                row.get('raw_max_abs', 0.) for row in report['cases']),
            cosine_min=min(
                row['cosine'] for row in report['cases'] if 'cosine' in row),
            normalized_max_abs=max(
                row['normalized_max_abs'] for row in report['cases']),
            probability_max_abs=max(
                row.get('probability_max_abs', 0.) for row in report['cases']),
            exact_case_count=len(report['cases']))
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
