#!/usr/bin/env python3
"""Compare real-image LightGlue matching with its pinned original forward.

The existing AICore asset service supplies pinned source, weights and images.
This adapter executes the original full-depth forward and public typed C APIs;
reference inference uses CPU and never downloads during construction.
"""
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np

from digest_utils import sha256_file
from runtime_environment import load_shared_library, resolve_aicore_library


class Point(C.Structure):
    _fields_ = [(name, C.c_float) for name in ('x', 'y', 'scale', 'orientation')
               ]


class Features(C.Structure):
    _fields_ = [('keypoints', C.POINTER(Point)), ('n_keypoints', C.c_int32),
                ('descriptors', C.POINTER(C.c_float)),
                ('descriptor_dim', C.c_int32), ('image_width', C.c_int32),
                ('image_height', C.c_int32)]


class Match(C.Structure):
    _fields_ = [('idx1', C.c_int32), ('idx2', C.c_int32), ('score', C.c_float)]


class ImageView(C.Structure):
    _fields_ = [('data', C.c_void_p), ('width', C.c_int32),
                ('height', C.c_int32), ('row_stride_bytes', C.c_size_t),
                ('format', C.c_int)]


def function(library, name, result, arguments):
    method = getattr(library, name)
    method.restype, method.argtypes = result, arguments
    return method


def native_context(library, task, model, backend, threads):
    prefix = 'aicore_' + task + '_'
    options = function(library, prefix + 'options_new', C.c_void_p, [])()
    if not options:
        raise MemoryError('native options allocation failed')
    try:
        function(library, prefix + 'options_set_device', None,
                 [C.c_void_p, C.c_char_p])(options, backend.encode())
        function(library, prefix + 'options_set_threads', None,
                 [C.c_void_p, C.c_int])(options, threads)
        if task == 'aliked':
            function(library, prefix + 'options_set_max_keypoints', None,
                     [C.c_void_p, C.c_int32])(options, 512)
            function(library, prefix + 'options_set_resize_long_edge', None,
                     [C.c_void_p, C.c_int32])(options, 0)
        else:
            function(library, prefix + 'options_set_min_score', None,
                     [C.c_void_p, C.c_double])(options, 0.5)
        ctx = function(library, prefix + 'load_opts', C.c_void_p,
                       [C.c_char_p, C.c_void_p])(str(model).encode('utf-8'),
                                                 options)
    finally:
        function(library, prefix + 'options_free', None, [C.c_void_p])(options)
    if not ctx or not function(library, prefix + 'is_ready', C.c_int,
                               [C.c_void_p])(ctx):
        message = function(library, prefix + 'last_error', C.c_char_p,
                           [C.c_void_p])(ctx)
        function(library, prefix + 'free', None, [C.c_void_p])(ctx)
        raise RuntimeError(
            message.decode('utf-8', 'replace'
                          ) if message else 'native model load failed')
    return ctx


def extract_features(library, images, family, model, threads):
    if family == 'sift':
        import cv2
        cv2.setNumThreads(threads)
        extractor = cv2.SIFT_create(nfeatures=512)
        result = []
        for image in images:
            points, descriptors = extractor.detectAndCompute(
                cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
            if descriptors is None or not points:
                raise ValueError('no SIFT input features')
            descriptors = descriptors[:512].astype(np.float32)
            descriptors = np.sqrt(
                descriptors /
                np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))
            points = np.array(
                [(p.pt[0], p.pt[1], p.size / 2, p.angle * np.pi / 180)
                 for p in points[:512]],
                dtype=np.float32)
            result.append((points, np.ascontiguousarray(descriptors)))
        return result
    ctx = native_context(library, 'aliked', model, 'cpu', threads)
    extract = function(
        library, 'aicore_aliked_extract_image_view', C.c_int,
        [C.c_void_p, C.POINTER(ImageView),
         C.POINTER(Features)])
    release = function(library, 'aicore_lightglue_free_features', None,
                       [C.POINTER(Features)])
    result = []
    try:
        for image in images:
            output = Features()
            try:
                view = ImageView(image.ctypes.data, image.shape[1],
                                 image.shape[0], image.strides[0], 1)
                status = extract(ctx, C.byref(view), C.byref(output))
                if status or output.n_keypoints <= 0 or output.descriptor_dim != 128:
                    raise RuntimeError(
                        'native ALIKED feature extraction failed')
                points = np.array(
                    [(p.x, p.y, p.scale, p.orientation)
                     for p in output.keypoints[:output.n_keypoints]],
                    dtype=np.float32)
                descriptors = np.ctypeslib.as_array(output.descriptors,
                                                    shape=(output.n_keypoints,
                                                           128)).copy()
                result.append((points, descriptors))
            finally:
                release(C.byref(output))
    finally:
        function(library, 'aicore_aliked_free', None, [C.c_void_p])(ctx)
    return result


def compare_matches(actual, expected, feature_counts):

    def indexed(output):
        indices, scores = output
        if (scores.ndim != 1 or indices.ndim != 2 or
                indices.shape != (len(scores), 2) or not len(scores) or
                not np.issubdtype(indices.dtype, np.integer) or
                not np.isfinite(scores).all() or (scores < 0).any() or
            (scores > 1).any()):
            raise ValueError('empty or invalid match outputs')
        result = {
            tuple(map(int, pair)): float(score)
            for pair, score in zip(indices, scores)
        }
        if (len(result) != len(scores) or (indices < 0).any() or
            (indices >= np.asarray(feature_counts)[None]).any() or
                len(set(indices[:, 0])) != len(scores) or
                len(set(indices[:, 1])) != len(scores)):
            raise ValueError('invalid or non-mutual match indices')
        return result

    candidate, reference = indexed(actual), indexed(expected)
    common = candidate.keys() & reference.keys()
    if not common:
        raise ValueError('no common original/native matches')
    return dict(precision=len(common) / len(candidate),
                recall=len(common) / len(reference),
                max_score_error=max(
                    abs(candidate[p] - reference[p]) for p in common),
                reference_count=len(reference),
                native_count=len(candidate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'model', 'source-root', 'image', 'image2', 'report'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--extractor-model', type=Path)
    parser.add_argument('--backend', required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--warmup-runs', type=int, default=1)
    parser.add_argument('--inference-runs', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 6 or args.warmup_runs < 0 or args.inference_runs < 1:
        parser.error(
            'require threads 1..6, nonnegative warmups and positive runs')
    family = args.model.name.split('-')[0]
    if family not in ('aliked', 'sift') or (family == 'aliked' and
                                            args.extractor_model is None):
        parser.error(
            'require an ALIKED/SIFT matcher and the ALIKED extractor when needed'
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        status='FAIL',
        failures=[],
        samples=[],
        backend=args.backend,
        scope=
        'Independent pinned original full-depth matcher on identical real-image features, 256x256 center crops and at most 512 points. ALIKED inputs use the same CPU F16 extractor for both matchers. Matcher accuracy is separate from detector accuracy and performance.'
    )

    def save():
        args.report.with_suffix('.detail.json').write_text(
            json.dumps(report, indent=2, allow_nan=False) + '\n')
        args.report.write_text(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ('samples', 'identities')
                },
                indent=2,
                allow_nan=False) + '\n')

    save()
    identities = {}
    try:
        from PIL import Image
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        catalog = Path(
            __file__).resolve().parents[1] / "data/sample_assets.json"
        metadata = {
            row['id']: row for row in json.loads(catalog.read_text())['assets']
        }
        entries = [
            metadata[key]
            for key in ('lightglue-source-model', 'lightglue-source-' + family,
                        'aliked-source-lightglue-license')
        ]
        paths = [
            args.source_root.parent / row['relative_path'] for row in entries
        ]
        for path, entry in zip(paths, entries):
            if (path.stat().st_size != entry['size_bytes'] or
                    sha256_file(path) != entry['sha256']):
                raise ValueError('pinned original source mismatch: ' +
                                 str(path))
            identities[str(path)] = entry['sha256']
        library_path = resolve_aicore_library(args.build)
        for path in (library_path, args.model, args.image, args.image2,
                     Path(__file__), catalog):
            identities[str(path)] = sha256_file(path)
        if args.extractor_model:
            identities[str(args.extractor_model)] = sha256_file(
                args.extractor_model)
        images = []
        for path in (args.image, args.image2):
            with Image.open(path) as original:
                image = original.convert('RGB')
            width, height = image.size
            side = min(width, height)
            image = image.crop(((width - side) // 2, (height - side) // 2,
                                (width + side) // 2, (height + side) // 2))
            images.append(
                np.array(image.resize((256, 256), Image.Resampling.LANCZOS)))
        library = load_shared_library(library_path)
        features = extract_features(library, images, family,
                                    args.extractor_model, args.threads)
        fixture = args.report.with_suffix('.features.npz')
        np.savez(fixture,
                 points0=features[0][0],
                 descriptors0=features[0][1],
                 points1=features[1][0],
                 descriptors1=features[1][1])
        identities[str(fixture)] = sha256_file(fixture)
        name = 'aicore_original_lightglue'
        spec = importlib.util.spec_from_file_location(name, paths[0])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        checkpoint = torch.load(paths[1], map_location='cpu', weights_only=True)
        loaded = []
        original_load = module.LightGlue.load_state_dict

        def load_parameters(model, *arguments, **keywords):
            result = original_load(model, *arguments, **keywords)
            loaded.append(result)
            return result

        # Keep original checkpoint migration intact, but reject a partial load.
        with patch.object(module.LightGlue,
                          'load_state_dict',
                          new=load_parameters), patch.object(
                              torch.hub,
                              'load_state_dict_from_url',
                              return_value=checkpoint) as transport:
            model = module.LightGlue(features=family,
                                     depth_confidence=-1,
                                     width_confidence=-1,
                                     filter_threshold=0.5,
                                     flash=False,
                                     mp=False).eval()
            if transport.call_count != 1 or not loaded:
                raise ValueError('unexpected original checkpoint transport')
            missing = set(loaded[-1].missing_keys)
            # The original computes this nonlearned buffer in its constructor.
            # It is unused with full depth and point pruning disabled here.
            if (missing - {'confidence_thresholds'} or
                    loaded[-1].unexpected_keys):
                raise ValueError('incomplete original checkpoint: ' +
                                 str(loaded[-1]))
            thresholds = torch.tensor([
                model.confidence_threshold(i)
                for i in range(model.conf.n_layers)
            ],
                                      dtype=model.confidence_thresholds.dtype)
            if not torch.equal(model.confidence_thresholds, thresholds):
                raise ValueError('original confidence buffer was changed')
            report['original_nonlearned_missing_buffers'] = sorted(missing)
        inputs = {}
        for index, (points, descriptors) in enumerate(features):
            inputs['image' + str(index)] = dict(
                keypoints=torch.from_numpy(points[:, :2].copy())[None],
                descriptors=torch.from_numpy(descriptors.copy())[None],
                image_size=torch.tensor([[256, 256]], dtype=torch.float32),
                scales=torch.from_numpy(points[:, 2].copy())[None],
                oris=torch.from_numpy(points[:, 3].copy())[None])
        start = time.perf_counter()
        with torch.inference_mode():
            output = model(inputs)
        expected = output['matches'][0].numpy().copy(
        ), output['scores'][0].numpy().copy()
        report.update(reference_seconds=time.perf_counter() - start,
                      reference_runtime=torch.__version__,
                      reference_count=len(expected[0]),
                      feature_counts=[len(f[0]) for f in features],
                      identities=identities)
        reference_output = args.report.with_suffix('.original.npz')
        np.savez(reference_output, indices=expected[0], scores=expected[1])
        identities[str(reference_output)] = sha256_file(reference_output)
        views = [
            Features(points.ctypes.data_as(C.POINTER(Point)), len(points),
                     descriptors.ctypes.data_as(C.POINTER(C.c_float)), 128, 256,
                     256) for points, descriptors in features
        ]
        match = function(library, 'aicore_lightglue_run_match', C.c_int, [
            C.c_void_p,
            C.POINTER(Features),
            C.POINTER(Features),
            C.POINTER(C.POINTER(Match)),
            C.POINTER(C.c_int32)
        ])
        free = function(library, 'aicore_lightglue_free_matches', None,
                        [C.POINTER(Match)])
        timings, hashes, metrics_all = [], [], []
        for index in range(args.warmup_runs + args.inference_runs):
            ctx = native_context(library, 'lightglue', args.model, args.backend,
                                 args.threads)
            output, count = C.POINTER(Match)(), C.c_int32()
            try:
                start = time.perf_counter()
                status = match(ctx, C.byref(views[0]), C.byref(views[1]),
                               C.byref(output), C.byref(count))
                elapsed = (time.perf_counter() - start) * 1000
                if status or count.value <= 0:
                    raise RuntimeError(
                        'native matcher failed or returned no matches')
                actual = (np.array(
                    [(p.idx1, p.idx2) for p in output[:count.value]],
                    dtype=np.int32),
                          np.array([p.score for p in output[:count.value]],
                                   dtype=np.float32))
            finally:
                free(output)
                function(library, 'aicore_lightglue_free', None,
                         [C.c_void_p])(ctx)
            metrics = compare_matches(actual, expected,
                                      [len(f[0]) for f in features])
            native_output = args.report.with_suffix(f'.native-{index}.npz')
            np.savez(native_output, indices=actual[0], scores=actual[1])
            identities[str(native_output)] = sha256_file(native_output)
            fingerprint = hashlib.sha256(actual[0].tobytes() +
                                         actual[1].tobytes()).hexdigest()
            report['samples'].append(
                dict(metrics,
                     e2e_ms=elapsed,
                     output_hash=fingerprint,
                     warmup=index < args.warmup_runs))
            if index >= args.warmup_runs:
                timings.append(elapsed)
                hashes.append(fingerprint)
                metrics_all.append(metrics)
            save()
        report.update(precision=min(m['precision'] for m in metrics_all),
                      recall=min(m['recall'] for m in metrics_all),
                      max_score_error=max(
                          m['max_score_error'] for m in metrics_all),
                      stable=int(len(set(hashes)) == 1),
                      output_hash=hashes[0],
                      e2e_ms=statistics.median(timings))
        if report['precision'] < 0.995 or report['recall'] < 0.995 or report[
                'max_score_error'] > 0.001 or not report['stable']:
            raise ValueError(
                'independent LightGlue numerical/stability gate failed')
        report['status'] = 'PASS'
    except Exception as error:
        report['failures'].append(repr(error))
    for path, digest in identities.items():
        if not Path(path).is_file() or sha256_file(Path(path)) != digest:
            report['failures'].append('verification input changed: ' + path)
            report['status'] = 'FAIL'
    save()
    print('LightGlue independent reference:', report['status'], args.report)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
