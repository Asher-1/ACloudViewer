# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Batch policy regressions without importing or downloading model runtimes."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


def load_orchestrator():
    path = Path(__file__).parents[2] / "cloudViewer/_aicore_examples.py"
    spec = importlib.util.spec_from_file_location("aicore_examples_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_api():
    prepared_models, prepared_samples, closed = [], [], []

    class Session:

        def __init__(self, **options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(self.options["model_path"])

        def infer(self, image):
            return SimpleNamespace(depth=np.ones((2, 3), dtype=np.float32),
                                   label="saved after context destruction")

    recipes = [{
        "id": "depth/" + model,
        "task": "depth",
        "default": True,
        "primary_model": model,
        "session": "DepthSession",
        "method": "infer",
        "models": {
            "model_path": model,
            "metric_model_path": "shared"
        },
        "inputs": [{
            "asset": "scene",
            "path": "images/input.png"
        }],
        "call": {}
    } for model in ("one", "two")]

    def prepare_model(identity, root):
        prepared_models.append(identity)
        return "/verified/" + identity

    def prepare_sample(identity, root):
        prepared_samples.append(identity)
        return ["/verified/images/input.png"]

    ai = SimpleNamespace(DepthSession=Session,
                         is_device_available=lambda device: device in
                         ("auto", "cpu"),
                         model_catalog=lambda: [{
                             "task": "depth",
                             "id": name
                         } for name in ("one", "two", "shared")],
                         example_catalog=lambda: recipes,
                         prepare_model=prepare_model,
                         prepare_sample=prepare_sample)
    return ai, prepared_models, prepared_samples, closed


def test_import_and_install_do_not_prepare_assets():
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    module._install(ai)
    assert ai.tasks() == ["depth"]
    assert models == samples == []


def test_dfine_pose_bundle_prepares_both_roles_before_loading(monkeypatch):
    module = load_orchestrator()
    events = []

    class Session:

        def __init__(self, **options):
            assert events == ['detector', 'pose']
            assert options == dict(model_path='/verified/detector',
                                   device='cuda',
                                   threads=4,
                                   pose_pipeline=True)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append('closed')

        def detect_pose(self, image):
            assert image.shape == (2, 3, 3)
            return 'pose result'

    recipe = dict(session='DfineSession',
                  method='detect_pose',
                  models={'bundle': {
                      'detector': 'detector',
                      'pose': 'pose'
                  }},
                  inputs=[],
                  options=dict(pose_pipeline=True, threads=4))
    ai = SimpleNamespace(DfineSession=Session,
                         prepare_model=lambda identity, root: events.append(
                             identity) or '/verified/' + identity)
    paths, _ = module._prepare_recipe(ai, recipe, None, {}, {})
    monkeypatch.setattr(module, '_read_image', lambda *args, **kwargs: np.zeros(
        (2, 3, 3), np.uint8))
    assert module._execute(ai, recipe, paths, ['input.png'], 'cuda',
                           {}) == 'pose result'
    assert events == ['detector', 'pose', 'closed']
    paths['bundle']['pose'] = '/elsewhere/pose'
    with pytest.raises(RuntimeError, match='share their native directory'):
        module._execute(ai, recipe, paths, ['input.png'], 'cuda', {})


def test_dfine_clip_class_cache_and_text_dispatch(monkeypatch):
    module = load_orchestrator()
    events = []

    class Session:

        def __init__(self, **options):
            assert options == dict(model_path='image',
                                   text_model_path='text',
                                   device='vulkan',
                                   threads=4)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append('closed')

        def set_classes(self, labels):
            events.append(labels)

        def classify(self, image):
            assert events == [['cat', 'dog']]
            return 'classes'

        def encode_text(self, text, normalized):
            assert text == '' and not normalized
            return 'embedding'

    ai = SimpleNamespace(DfineSession=Session)
    paths = dict(model_path='image', text_model_path='text')
    recipe = dict(session='DfineSession',
                  method='classify',
                  options=dict(threads=4),
                  call=dict(labels=['cat', 'dog']))
    monkeypatch.setattr(module, '_read_image', lambda *args, **kwargs: np.ones(
        (2, 3, 3), np.uint8))
    assert module._execute(ai, recipe, paths, ['input.png'], 'vulkan',
                           {}) == 'classes'
    assert events == [['cat', 'dog'], 'closed']
    recipe = dict(recipe,
                  method='encode_text',
                  call=dict(text='', normalized=False))
    assert module._execute(ai, recipe, paths, [], 'vulkan', {}) == 'embedding'
    assert events[-1] == 'closed'


@pytest.mark.parametrize("input_paths", [None, []])
def test_dfine_text_recipe_accepts_no_input_files(tmp_path, monkeypatch,
                                                  input_paths):
    module = load_orchestrator()
    ai, models, samples, closed = make_api()
    recipe = ai.example_catalog()[0]
    recipe.update(session='DfineSession',
                  method='encode_text',
                  inputs=[],
                  call=dict(text='', normalized=False))

    class Session(ai.DepthSession):

        def encode_text(self, text, normalized):
            assert text == '' and not normalized
            return SimpleNamespace(embeddings=np.ones((1, 512), np.float32))

    ai.DfineSession = Session
    ai.is_device_available = lambda device: device == 'vulkan'
    module._install(ai)
    monkeypatch.setattr(
        module, '_read_image', lambda *args, **kwargs: pytest.fail(
            'A text-only recipe must not read an image'))
    row = ai.run_recipe('depth/one',
                        input_paths=input_paths,
                        device='vulkan',
                        output_dir=tmp_path)
    assert row['status'] == 'ok' and row['input_paths'] == []
    assert models == ['one', 'shared'] and samples == []
    assert closed == ['/verified/one']
    metadata = json.loads(Path(row['outputs'][0]).read_text())
    with np.load(Path(row['outputs'][0]).parent / 'arrays.npz') as arrays:
        np.testing.assert_array_equal(arrays[metadata['embeddings']['npz_key']],
                                      np.ones((1, 512)))


@pytest.mark.parametrize("channels", [None, 1, 3, 4])
def test_recipe_image_adapter_normalizes_rgb(monkeypatch, channels):
    shape = (2, 3) if channels is None else (2, 3, channels)
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    monkeypatch.setitem(
        sys.modules, "cloudViewer",
        SimpleNamespace(io=SimpleNamespace(read_image=lambda path: pixels)))
    rgb = load_orchestrator()._read_image("local.png")
    assert rgb.shape == (2, 3, 3) and rgb.flags.c_contiguous
    expected = pixels[..., :3] if channels in (3, 4) else np.stack(
        [pixels.reshape(2, 3)] * 3, axis=-1)
    np.testing.assert_array_equal(rgb, expected)


@pytest.mark.parametrize("prepare_only", [False, True])
def test_native_recipes_deduplicate_dependencies_and_preserve_owned_outputs(
        tmp_path, prepare_only):
    module = load_orchestrator()
    ai, models, samples, closed = make_api()
    module._install(ai)
    if prepare_only:
        ai.is_device_available = lambda device: pytest.fail(
            "Preparation must not initialize a backend")
    with patch.object(module, "_read_image") as read:
        read.return_value = np.zeros((2, 3, 3), dtype=np.uint8)
        execute = ai.prepare_examples if prepare_only else ai.run_examples
        rows = execute(models="all", output_dir=tmp_path)
        assert read.call_count == (0 if prepare_only else 2)
    assert len(rows) == 2
    assert all(row["status"] == "ok" for row in rows)
    assert models == ["one", "shared", "two"]
    assert samples == ["scene"]
    assert closed == ([]
                      if prepare_only else ["/verified/one", "/verified/two"])
    for row in rows:
        assert row["model_paths"] == {
            "model_path": "/verified/" + row["model"],
            "metric_model_path": "/verified/shared"
        }
        assert row["input_paths"] == ["/verified/images/input.png"]
        if prepare_only:
            assert row["outputs"] == []
            assert set(row["timings"]) == {"prepare_ms", "total_ms"}
            continue
        assert all(Path(path).is_file() for path in row["outputs"])
        metadata = json.loads(Path(row["outputs"][0]).read_text())
        with np.load(row["outputs"][1], allow_pickle=False) as arrays:
            assert np.array_equal(arrays[metadata["depth"]["npz_key"]],
                                  np.ones((2, 3)))
        assert row["timings"]["total_ms"] >= row["timings"]["load_ms"]


@pytest.mark.parametrize("method", ["run_examples", "prepare_examples"])
def test_all_reports_uncovered_catalog_entries(tmp_path, method):
    module = load_orchestrator()
    ai, models, _, _ = make_api()
    catalog = ai.model_catalog() + [{"task": "depth", "id": "uncovered"}]
    ai.model_catalog = lambda: catalog
    module._install(ai)
    with pytest.raises(module.ExampleRunError) as caught:
        getattr(ai, method)(models="all", output_dir=tmp_path)
    assert caught.value.results[0]["model"] == "uncovered"
    assert caught.value.results[0]["status"] == "error"
    assert models == []
    reports = list(tmp_path.glob("run-*/report.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text()) == caught.value.results


@pytest.mark.parametrize("selection", [{
    "tasks": "unknown"
}, {
    "models": "absent.gguf"
}, {
    "models": []
}, {
    "on_error": "skip"
}, {
    "device": "cuda"
}])
def test_invalid_scope_fails_before_preparation(tmp_path, selection):
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    module._install(ai)
    with pytest.raises(ValueError):
        ai.run_examples(output_dir=tmp_path, **selection)
    assert models == samples == []
    assert not list(tmp_path.iterdir())


def test_explicit_model_selection_is_not_cartesian():
    module = load_orchestrator()
    ai, _, _, _ = make_api()
    recipes, missing = module._selection(ai, ["depth"], ["two"])
    assert [r["primary_model"] for r in recipes] == ["two"]
    assert missing == []


def test_querysplat_example_runs_tto_and_exports_refined_renders():
    module = load_orchestrator()
    calls = []

    class QuerySplat:

        def __init__(self, **options):
            calls.append(("open", options))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append(("close",))

        def infer(self, images):
            calls.append(("infer", len(images)))
            return SimpleNamespace(views=2)

        def run_tto(self, steps):
            calls.append(("tto", steps))
            return SimpleNamespace(steps=steps)

        def render(self, view):
            calls.append(("render", view))
            return np.full((3,), view, dtype=np.float32)

    ai = SimpleNamespace(QuerySplatSession=QuerySplat)
    recipe = {
        "session": "QuerySplatSession",
        "method": "infer",
        "models": {
            "encoder_path": "/verified/encoder",
            "decoder_path": "/verified/decoder",
            "lpips_path": "/verified/lpips"
        },
        "options": {},
        "call": {
            "tto_steps": 2
        }
    }
    timings = {}
    with patch.object(module,
                      "_read_image",
                      return_value=np.zeros((2, 3, 3), dtype=np.uint8)):
        result = module._execute(ai, recipe, recipe["models"],
                                 ["first.png", "second.png"], "cpu", timings)
    assert calls[0][1]["lpips_path"] == "/verified/lpips"
    assert calls[1:5] == [("infer", 2), ("tto", 2), ("render", 0),
                          ("render", 1)]
    assert calls[-1] == ("close",)
    assert result["tto"].steps == 2
    assert len(result["renders"]) == 2
    assert "inference_ms" in timings


def test_matching_export_retains_coordinates_without_descriptors(tmp_path):
    from contextlib import nullcontext
    module = load_orchestrator()
    features = SimpleNamespace(width=10,
                               height=8,
                               keypoints=np.array([[2, 3, 1, 0]],
                                                  dtype=np.float32))
    matched = SimpleNamespace(indices=[[0, 0]], scores=[0.9], timings={})
    ai = SimpleNamespace(AlikedSession=lambda **kwargs: nullcontext(
        SimpleNamespace(extract=lambda image: features)),
                         LightGlueSession=lambda **kwargs: nullcontext(
                             SimpleNamespace(match=lambda *args: matched)))
    recipe = dict(session="LightGlueSession", method="match", call={})
    with patch.object(module,
                      "_read_image",
                      return_value=np.zeros((8, 10, 3), dtype=np.uint8)):
        result = module._execute(
            ai, recipe, dict(detector="detector", model_path="matcher"),
            ["a.png", "b.png"], "cpu", {})
    assert result["indices"] == matched.indices
    assert np.array_equal(result["keypoints0"], features.keypoints)
    assert result["image_sizes"] == [[10, 8], [10, 8]]
    assert "descriptors" not in result
    outputs = module._save_result(result, tmp_path / "match")
    assert len(outputs) == 2
    assert "keypoints1" in json.loads(Path(outputs[0]).read_text())


@pytest.mark.parametrize("method", ["run_examples", "prepare_examples"])
def test_failed_asset_is_an_error_and_continue_keeps_scope(tmp_path, method):
    module = load_orchestrator()
    ai, _, _, _ = make_api()

    def unavailable(*args):
        raise RuntimeError("SHA-256 mismatch")

    ai.prepare_model = unavailable
    module._install(ai)
    rows = getattr(ai, method)(output_dir=tmp_path, on_error="continue")
    assert len(rows) == 2
    assert all(r["status"] == "error" and r["error"] == "SHA-256 mismatch"
               for r in rows)
    assert all(r["outputs"] == [] for r in rows)


def test_custom_recipe_reuses_owner_and_skips_sample_downloads(tmp_path):
    module = load_orchestrator()
    ai, models, samples, closed = make_api()
    catalog_models = ai.model_catalog() + [{
        "task": "another-task",
        "id": "another-model"
    }]
    ai.model_catalog = lambda: catalog_models
    module._install(ai)
    image = tmp_path / "local.png"
    image.touch()
    catalog = ai.example_catalog()
    with patch.object(module,
                      "_read_image",
                      return_value=np.zeros((2, 3, 3), np.uint8)) as read:
        row = ai.run_recipe("depth/one",
                            input_paths=[image],
                            device="cpu",
                            output_dir=tmp_path,
                            session_options={"threads": 4})
    assert row["status"] == "ok" and row["recipe"] == "depth/one"
    assert models == ["one", "shared"] and samples == []
    assert closed == ["/verified/one"]
    read.assert_called_once_with(str(image.resolve()), background=None)
    assert ai.example_catalog() == catalog


@pytest.mark.parametrize("inputs", [[], ["missing.png"]])
def test_custom_recipe_missing_inputs_fail_before_preparation(tmp_path, inputs):
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    module._install(ai)
    with pytest.raises(ValueError):
        ai.run_recipe("depth/one", input_paths=inputs, output_dir=tmp_path)
    assert models == samples == [] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("expected", [0, 1])
def test_fixed_input_recipe_rejects_extra_files_before_preparation(
        tmp_path, expected):
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    recipe = ai.example_catalog()[0]
    recipe['inputs'] = recipe['inputs'][:expected]
    module._install(ai)
    image = tmp_path / "input.png"
    image.touch()
    with pytest.raises(ValueError, match=f"requires {expected} local input"):
        ai.run_recipe("depth/one",
                      input_paths=[image] * (expected + 1),
                      output_dir=tmp_path / "outputs")
    assert models == samples == []
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("tasks", ["depth", ["depth"]])
def test_explicit_task_without_default_is_not_empty_success(tmp_path, tasks):
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    for recipe in ai.example_catalog():
        recipe["default"] = False
    module._install(ai)
    with pytest.raises(ValueError, match="No default example.*depth"):
        ai.run_examples(tasks=tasks, output_dir=tmp_path)
    assert models == samples == [] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind,count", [("QuerySplatSession", 2),
                                        ("LlmSession", 0)])
def test_variable_input_recipe_preserves_local_group(tmp_path, kind, count):
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    ai.example_catalog()[0]["session"] = kind
    module._install(ai)
    image = tmp_path / "input.png"
    image.touch()
    with patch.object(module, "_execute", return_value={"ok": True}) as run:
        row = ai.run_recipe("depth/one",
                            input_paths=[image] * count,
                            output_dir=tmp_path / "outputs")
    assert row["status"] == "ok" and samples == []
    assert run.call_args.args[3] == [str(image.resolve())] * count


def test_custom_recipe_requires_exact_identity(tmp_path):
    module = load_orchestrator()
    ai, models, samples, _ = make_api()
    module._install(ai)
    with pytest.raises(ValueError):
        ai.run_recipe("depth/*", output_dir=tmp_path)
    assert models == samples == []


def test_batch_options_apply_to_each_recipe_without_changing_defaults(tmp_path):
    module = load_orchestrator()
    ai, models, samples, closed = make_api()
    recipes = ai.example_catalog()
    for recipe in recipes:
        recipe["options"] = {"threads": 1}
        recipe["call"] = {"threshold": 0.2}
    calls = []
    base = ai.DepthSession

    class Session(base):

        def infer(self, image, threshold):
            calls.append((dict(self.options), threshold))
            return super().infer(image)

    ai.DepthSession = Session
    module._install(ai)
    with patch.object(module,
                      "_read_image",
                      return_value=np.zeros((2, 3, 3), np.uint8)):
        rows = ai.run_examples(models="all",
                               device="cpu",
                               output_dir=tmp_path,
                               session_options={"threads": 4},
                               call_options={"threshold": 0.7})
    assert all(row["status"] == "ok" for row in rows)
    assert len(calls) == 2
    assert all(options["threads"] == 4 and threshold == 0.7
               for options, threshold in calls)
    assert [options["model_path"] for options, _ in calls] == closed
    assert models == ["one", "shared", "two"] and samples == ["scene"]
    assert all(recipe["options"] == {"threads": 1} and
               recipe["call"] == {"threshold": 0.2} for recipe in recipes)


def test_batch_rejects_unsupported_method_options_under_error_policy(tmp_path):
    module = load_orchestrator()
    ai, _, _, closed = make_api()
    module._install(ai)
    with patch.object(module,
                      "_read_image",
                      return_value=np.zeros((2, 3, 3), np.uint8)):
        rows = ai.run_examples(output_dir=tmp_path,
                               on_error="continue",
                               call_options={"unsupported_keyword": True})
    assert len(rows) == 2 and len(closed) == 2
    assert all(
        row["status"] == "error" and "unsupported_keyword" in row["error"]
        for row in rows)


@pytest.mark.parametrize("kind,paths,auxiliary", [
    ("LightGlueSession", dict(model_path="matcher",
                              detector="detector"), ["AlikedSession"]),
    ("LomaMatcherSession",
     dict(model_path="matcher", detector="detector", descriptor="descriptor"),
     ["LomaDetectorSession", "LomaDescriptorSession"]),
    ("TableSession",
     dict(model_path="table", detector="detector",
          recognizer="recognizer"), ["OcrSession"]),
    ("FaceSession", dict(model_path="face",
                         landmark_model="landmarks"), ["FaceSession"]),
])
def test_explicit_threads_apply_to_all_composed_sessions(
        kind, paths, auxiliary):
    from contextlib import nullcontext
    module = load_orchestrator()
    calls = []

    def constructor(name):

        def create(**options):
            calls.append((name, options))
            if len(calls) == len(auxiliary) + 1:
                raise RuntimeError("all sessions constructed")
            return nullcontext(SimpleNamespace())

        return create

    ai = SimpleNamespace(
        **{name: constructor(name) for name in [*auxiliary, kind]})
    recipe = dict(session=kind, options=dict(threads=4))
    with pytest.raises(RuntimeError, match="all sessions constructed"):
        module._execute(ai, recipe, paths, [], "cpu", {})
    assert [name for name, _ in calls] == [*auxiliary, kind]
    assert all(options["threads"] == 4 and options["device"] == "cpu"
               for _, options in calls)
