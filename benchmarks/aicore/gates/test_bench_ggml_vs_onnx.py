#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Hermetic paired benchmark metadata and aggregation contracts."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import bench_ggml_vs_onnx as bench


def test_defaults_and_selection():
    args = bench.parser().parse_args([])
    assert (args.warmups, args.iters, args.threads) == (3, 10, 4)
    assert args.ort_python == Path(
        '/home/ludahai/anaconda3/envs/xanylabeling/bin/python')
    args = bench.parser().parse_args([
        '--backend', 'vulkan', '--families', 'yolo,ocr', '--models', '*q8*',
        '--dry-run'
    ])
    assert args.backend == 'vulkan' and args.dry_run
    with pytest.raises(SystemExit):
        bench.parser().parse_args(['--threads', '5'])


def test_timing_and_accuracy_are_independent():
    checks = [{'metric': 'mask_iou', 'op': '>=', 'value': .98}]
    result = bench.aggregate([1, 2, 3], [4, 8, 12], {'mask_iou': 1}, checks)
    assert result['speedup'] == 4
    assert result['ggml']['p50_ms'] == 2
    assert result['ggml']['p95_ms'] == pytest.approx(2.9)
    assert result['verdict'] == 'PASS'
    assert bench.aggregate([1], [10], {'mask_iou': .5},
                           checks)['verdict'] == 'FAIL'
    assert bench.aggregate([1], [10], {}, checks)['verdict'] == 'FAIL'
    assert bench.aggregate([1], [10], {}, [])['verdict'] == 'FAIL'
    with pytest.raises(ValueError):
        bench.timing([float('nan')])


def test_detection_count_label_and_coordinate_failures():
    row = {'label': 0, 'score': .8, 'x1': 1, 'y1': 2, 'x2': 3, 'y2': 4}
    metrics = bench.detection_metrics([row], [{**row, 'x2': 5}])
    assert metrics['box_max_abs'] == 2
    assert metrics['count_match'] == 1
    assert bench.detection_metrics([row], [])['count_match'] == 0
    assert bench.detection_metrics([row], [{
        **row, 'label': 1
    }])['label_match'] == 0


def test_dry_run_never_executes_inference_or_loads_native_library(tmp_path):
    catalog = json.dumps({
        'task': 'yolo',
        'relative_path': 'yolo_models/yolo11n-q8_0.gguf',
        'url': 'https://example.invalid/model.gguf',
        'sha256': 'a' * 64,
        'size_bytes': 100
    })
    calls = []

    def metadata_only(command, **kwargs):
        calls.append(command)
        assert command[-1] == '--json'
        assert Path(command[0]).name == 'test_catalog_dump_urls'
        return SimpleNamespace(stdout=catalog, returncode=0)

    output = tmp_path / 'out.json'
    scorecard = tmp_path / 'out.md'
    with patch.object(bench.subprocess, 'run', side_effect=metadata_only), \
            patch.object(bench, 'worker', side_effect=AssertionError), \
            patch.object(bench.C, 'CDLL', side_effect=AssertionError):
        assert bench.main([
            '--build',
            str(tmp_path), '--assets',
            str(tmp_path / 'assets'), '--families', 'yolo', '--dry-run',
            '--output-json',
            str(output), '--output-md',
            str(scorecard)
        ]) == 0
    report = json.loads(output.read_text())
    assert len(calls) == 1
    assert report['results'] == []
    assert report['pairs'][0]['status'] == 'MISSING'
    assert report['verdict'] == 'INCOMPLETE'
    assert '| Family / model |' in scorecard.read_text()
    assert 'paired timing adapter' in scorecard.read_text()


def test_filename_similarity_never_establishes_pinned_pair(tmp_path):
    args = bench.parser().parse_args(
        ['--families', 'dfine', '--assets',
         str(tmp_path)])
    asset = SimpleNamespace(task='dfine',
                            relative_path=Path('dfine.gguf'),
                            sha256='a' * 64)
    rows = bench.inspect_pairs(args, {'scenarios': []}, [asset],
                               [tmp_path / 'dfine.onnx'])
    assert rows[0]['onnx'] == []
    assert rows[0]['onnx_candidates'] == [str(tmp_path / 'dfine.onnx')]
    assert rows[0]['status'] == 'MISSING'


def test_measure_retains_repeat_stability_without_decoding():
    args = SimpleNamespace(warmups=1, iters=3)
    result = bench.measure(lambda: [1, 2], args)
    assert len(result['samples']) == 3 and result['steady'] == 1
    values = iter(range(4))
    assert bench.measure(lambda: next(values), args)['steady'] == 0


def test_missing_build_is_reported_without_inference(tmp_path):
    output = tmp_path / 'out.json'
    with patch.object(bench.subprocess, 'run', side_effect=FileNotFoundError), \
            patch.object(bench, 'worker', side_effect=AssertionError):
        assert bench.main([
            '--build',
            str(tmp_path), '--assets',
            str(tmp_path / 'assets'), '--dry-run', '--output-json',
            str(output), '--output-md',
            str(tmp_path / 'out.md')
        ]) == 0
    report = json.loads(output.read_text())
    assert report['errors'] and report['verdict'] == 'INCOMPLETE'
    assert all(row['status'] == 'MISSING' for row in report['pairs'])


@pytest.mark.parametrize(
    'token,relative',
    [('yolo_image', 'objects_detection_data/images/bus.jpg'),
     ('sam_image', 'sam_test_data/images/cand1.jpg'),
     ('face_image', 'friends_faces/query/friends1.jpg'),
     ('image', 'lightglue_test_images/sacre_coeur1.jpg'),
     ('rmbg_image', 'objects_detection_data/images/bus.jpg'),
     ('ocr_image', 'ppocr_testdata/tables/ppstructure_table.jpg')])
def test_validation_fixture_defaults(tmp_path, token, relative):
    args = bench.parser().parse_args(['--assets', str(tmp_path)])
    assert bench.fixture_mapping(args)[token] == str(tmp_path / relative)


def test_multi_artifact_pair_and_input_ids(tmp_path):
    resolve = lambda text: text.replace('{assets}', str(tmp_path))
    manifest = {
        'input_assets': [{
            'id': 'encoder',
            'relative_path': 'encoder.onnx',
            'sha256': 'a' * 64
        }, {
            'id': 'decoder',
            'relative_path': 'decoder.onnx',
            'sha256': 'b' * 64
        }]
    }
    scenario = {
        'args': [
            '--encoder-onnx', '{assets}/encoder.onnx', '--decoder-onnx',
            '{assets}/decoder.onnx'
        ],
        'input_ids': ['encoder', 'decoder']
    }
    artifacts = bench.pair_artifacts(scenario, manifest, resolve)
    assert [x['role'] for x in artifacts] == ['encoder-onnx', 'decoder-onnx']
    assert [x['sha256'] for x in artifacts] == ['a' * 64, 'b' * 64]
    scenario['args'] = []
    assert len(bench.pair_artifacts(scenario, manifest, resolve)) == 2
    assert bench.pair_artifacts({'args': ['--onnx', 'untrusted.onnx']}, {},
                                resolve) == []


@pytest.mark.parametrize(
    'family,probe,scenario_id',
    [('yolo', 'test_yolo_official_reference.py', 'yolov8s-source'),
     ('rfdetr', 'probe_rfdetr_source.py', 'rfdetr-small-source-bus'),
     ('rmbg', 'probe_rmbg_source.py', 'rmbg-v14-source'),
     ('dfine', 'probe_dfine_gate.py', 'dfine-s-obj2coco-f32')])
def test_supported_family_readiness(tmp_path, family, probe, scenario_id):
    args = bench.parser().parse_args([
        '--assets',
        str(tmp_path), '--build',
        str(tmp_path), '--source',
        str(tmp_path), '--ort-python',
        str(tmp_path / 'python'), '--families', family
    ])
    for relative in ('model.gguf', 'model.onnx', 'bin/libAICore.so', 'python',
                     'objects_detection_data/images/bus.jpg',
                     'anylabeling/services/auto_labeling/__base__/yolo.py',
                     'anylabeling/services/auto_labeling/rfdetr.py',
                     'anylabeling/services/auto_labeling/rmbg.py',
                     'anylabeling/services/auto_labeling/dfine.py'):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    scenario = {
        'id': scenario_id,
        'task': family,
        'model_glob': 'model.gguf',
        'for_each_model': True,
        'args': [
            probe, '--onnx', '{assets}/model.onnx', '--onnx-sha256', 'a' * 64,
            '--image', '{yolo_image}', '--source-config', 'yolov8s.yaml',
            '--confidence', '.25', '--iou', '.45'
        ],
        'accuracy': {
            'checks': [{
                'metric': 'steady',
                'op': '==',
                'value': 1
            }]
        }
    }
    asset = SimpleNamespace(task=family,
                            relative_path=Path('model.gguf'),
                            sha256='b' * 64)
    with patch.object(bench.C, 'CDLL', side_effect=AssertionError):
        row = bench.inspect_pairs(args, {'scenarios': [scenario]}, [asset],
                                  [tmp_path / 'model.onnx'])[0]
    assert row['status'] == 'READY'
    assert row['image'] == str(tmp_path /
                               'objects_detection_data/images/bus.jpg')
    assert row['adapter'] == family
    assert row['scenario_args'] == scenario['args']


def test_ctypes_layout_matches_public_headers():
    import ctypes as c
    import re
    root = bench.REPO / 'core/AICore/include/aicore'
    cases = [(bench.ImageView, 'image_view.h', 'aicore_image_view'),
             (bench.Detection, 'rfdetr_capi.h', 'aicore_rfdetr_detection'),
             (bench.Detection, 'dfine_capi.h', 'aicore_dfine_detection')]
    types = {
        'const uint8_t*': c.c_void_p,
        'int32_t': c.c_int32,
        'size_t': c.c_size_t,
        'aicore_image_format': c.c_int,
        'uint32_t': c.c_uint32,
        'const char*': c.c_char_p,
        'float': c.c_float
    }
    for structure, filename, name in cases:
        header = (root / filename).read_text()
        body = re.search(r'typedef struct ' + name + r'\s*\{(.*?)\}', header,
                         re.S)[1]
        body = re.sub(r'/\*.*?\*/|//[^\n]*', '', body, flags=re.S)
        fields = []
        for declaration in body.split(';'):
            declaration = declaration.strip()
            if not declaration:
                continue
            match = re.fullmatch(r'(.+?\*?)\s*(\w+(?:\s*,\s*\w+)*)',
                                 declaration)
            assert match, declaration
            typename, names = match.groups()
            fields.extend((field.strip(), types[typename.strip()])
                          for field in names.split(','))
        assert structure._fields_ == fields
        expected = type('Expected', (c.Structure,), {'_fields_': fields})
        assert c.sizeof(structure) == c.sizeof(expected)
        assert c.alignment(structure) == c.alignment(expected)
        for field, _ in fields:
            assert getattr(structure, field).offset == getattr(expected,
                                                               field).offset


def test_masks_and_ocr_metrics():
    import numpy as np
    empty = np.zeros((2, 2), np.uint8)
    full = np.full((2, 2), 255, np.uint8)
    assert bench.mask_metrics(empty, empty)['mask_iou'] == 1
    assert bench.mask_metrics(empty, full) == {
        'mask_iou': 0,
        'mask_mae': 255,
        'mask_max_abs': 255
    }
    with pytest.raises(ValueError):
        bench.mask_metrics(empty, full[:1])
    row = dict(label=0, score=.9, x1=0, y1=0, x2=2, y2=2, text='test')
    assert bench.ocr_metrics([row], [row])['text_match'] == 1
    assert bench.ocr_metrics([row], [{
        **row, 'text': 'other'
    }])['text_match'] == 0
    assert bench.box_iou(row, {**row, 'x1': 1}) == .5


def test_all_pinned_files_verified_before_worker(tmp_path):
    pair = dict(model='test',
                gguf='native',
                gguf_sha256='a',
                artifacts=[{
                    'path': 'encoder',
                    'sha256': 'a'
                }, {
                    'path': 'decoder',
                    'sha256': 'b'
                }])
    with patch.object(bench, 'digest', return_value='a'), \
            patch.object(bench.subprocess, 'run', side_effect=AssertionError):
        with pytest.raises(ValueError, match='SHA-256 mismatch'):
            bench.run_pair(SimpleNamespace(), pair)


def test_strict_checks_and_markdown_escape():
    assert bench.aggregate([1], [2], {'count': 1}, [{
        'metric': 'count',
        'op': '>',
        'value': 0
    }])['verdict'] == 'PASS'
    report = dict(mode='dry-run',
                  backend='cuda',
                  verdict='INCOMPLETE',
                  pairs=[
                      dict(family='yolo',
                           model='a|b',
                           status='MISSING',
                           onnx=[],
                           missing=['fixture\nmissing'])
                  ])
    text = bench.markdown(report)
    assert 'a\\|b' in text and 'fixture missing' in text


def test_unsupported_families_never_get_fake_adapters():
    for family in ('sam3', 'ocr', 'depth', 'upn', 'dwpose'):
        assert bench.adapter_kind(family, {
            'id': 'source',
            'args': ['probe.py']
        }) is None
    assert bench.adapter_kind(
        'yolo', {
            'id':
                'seg',
            'args': [
                'test_yolo_official_reference.py', '--source-config',
                'yolov8s_seg.yaml', '--task', 'seg'
            ]
        }) is None
