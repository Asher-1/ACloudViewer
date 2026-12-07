# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Example entry points stay importable, use public APIs and fail bad batches."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest

EXAMPLES = Path(__file__).resolve().parents[3] / "examples/Python/aicore"


def load_example(name):
    spec = importlib.util.spec_from_file_location("aicore_example_" + name,
                                                  EXAMPLES / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", [
    "model_zoo", "task", "rmbg_background_removal",
    "lightglue_feature_matching", "sam3_prompt_segmentation",
    "querysplat_reconstruction", "visualize_results"
])
def test_example_help_needs_no_models_or_package(name, tmp_path):
    completed = subprocess.run(
        [sys.executable,
         str(EXAMPLES / (name + ".py")), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True)
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout and not list(tmp_path.iterdir())


@pytest.mark.parametrize("action", ["prepare", "run"])
@pytest.mark.parametrize("failed", [False, True])
def test_model_zoo_preserves_selection_and_error_exit(monkeypatch, tmp_path,
                                                      action, failed):
    calls = []

    def execute(**kwargs):
        calls.append(kwargs)
        return [dict(status="error" if failed else "ok")]

    class BatchError(RuntimeError):
        pass

    ai = SimpleNamespace(prepare_examples=execute,
                         run_examples=execute,
                         ExampleRunError=BatchError)
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    code = load_example("model_zoo").main([
        action, "--tasks", "aliked,lightglue", "--models", "recipe-a,recipe-b",
        "--keep-going", "--device", "cpu", "--output-dir",
        str(tmp_path)
    ])
    assert code == int(failed)
    assert calls[0]["tasks"] == ["aliked", "lightglue"]
    assert calls[0]["models"] == ["recipe-a", "recipe-b"]
    assert calls[0]["on_error"] == "continue"


def test_selection_default_uses_native_defaults_and_all_keeps_full_matrix():
    from cloudViewer._aicore_examples import _selection

    ai = SimpleNamespace(model_catalog=lambda: [{
        "task": "demo",
        "id": "model-q8.gguf"
    }, {
        "task": "demo",
        "id": "model-f32.gguf"
    }, {
        "task": "large",
        "id": "model-q8.gguf"
    }, {
        "task": "unused",
        "id": "unused-model.gguf"
    }],
                         example_catalog=lambda: [{
                             "task": "demo",
                             "id": "demo/model-q8.gguf",
                             "primary_model": "model-q8.gguf",
                             "models": {
                                 "model_path": "model-q8.gguf"
                             },
                             "inputs": [],
                             "default": True
                         }, {
                             "task": "demo",
                             "id": "demo/model-f32.gguf",
                             "primary_model": "model-f32.gguf",
                             "models": {
                                 "model_path": "model-f32.gguf"
                             },
                             "inputs": [],
                             "default": False
                         }, {
                             "task": "large",
                             "id": "large/model-q8.gguf",
                             "primary_model": "model-q8.gguf",
                             "models": {
                                 "vision_path": "model-q8.gguf",
                                 "llm_path": "large-llm-q8.gguf"
                             },
                             "inputs": [],
                             "default": False
                         }])

    defaults, missing = _selection(ai, "all", "default")
    assert [row["primary_model"] for row in defaults] == ["model-q8.gguf"]
    assert missing == []
    complete, missing = _selection(ai, "all", "all")
    assert {row["primary_model"] for row in complete
           } == {"model-q8.gguf", "model-f32.gguf"}
    assert all(row["task"] != "large" for row in defaults)
    assert any(row["task"] == "large" for row in complete)
    assert missing == [("unused", "unused-model.gguf")]


def test_wevisone_mask_recipe_is_explicit_only(ai):
    from cloudViewer._aicore_examples import _selection

    recipes = ai.example_catalog()
    mask_recipes = [
        row for row in recipes if row["id"].startswith("wevisone-mask/")
    ]
    assert mask_recipes
    assert not any(row["default"] for row in mask_recipes)

    selected, missing = _selection(ai, "wevisone", mask_recipes[0]["id"])
    assert [row["id"] for row in selected] == [mask_recipes[0]["id"]]
    assert missing == []


def test_local_task_passes_ordered_inputs_and_options(monkeypatch):
    calls = []

    def execute(*args, **kwargs):
        calls.append((args, kwargs))
        return dict(status="ok")

    monkeypatch.setitem(
        sys.modules, "cloudViewer",
        SimpleNamespace(aicore=SimpleNamespace(run_recipe=execute)))
    assert load_example("task").main([
        "exact-recipe", "--input", "first.png", "--input", "second.png",
        "--session-options", '{"threads":4}', "--call-options",
        '{"tto_steps":2}'
    ]) == 0
    assert calls[0][0] == ("exact-recipe",)
    assert calls[0][1]["input_paths"] == ["first.png", "second.png"]
    assert calls[0][1]["session_options"] == dict(threads=4)
    assert calls[0][1]["call_options"] == dict(tto_steps=2)


@pytest.mark.parametrize("tool", ["task", "model_zoo"])
def test_batch_tools_forward_public_options(monkeypatch, tool):
    calls = []

    def execute(**kwargs):
        calls.append(kwargs)
        return [dict(status="ok")]

    ai = SimpleNamespace(
        run_examples=execute,
        example_catalog=lambda: [dict(task="depth", id="selected")],
        ExampleRunError=RuntimeError)
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    args = [
        "--models", "all", "--session-options", '{"threads":4}',
        "--call-options", '{"threshold":0.5}'
    ]
    module = load_example(tool)
    code = (module.task_main("depth", args) if tool == "task" else module.main(
        ["run", "--tasks", "depth", *args]))
    assert code == 0
    assert calls[0]["session_options"] == {"threads": 4}
    assert calls[0]["call_options"] == {"threshold": 0.5}


@pytest.mark.parametrize("tool", ["task", "model_zoo"])
def test_preparation_rejects_unused_session_options(monkeypatch, tool):

    def unexpected(**kwargs):
        pytest.fail("Invalid options must fail before preparing assets")

    ai = SimpleNamespace(
        prepare_examples=unexpected,
        example_catalog=lambda: [dict(task="depth", id="selected")])
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    args = ["--session-options", '{"threads":4}']
    module = load_example(tool)
    with pytest.raises(SystemExit) as error:
        if tool == "task":
            module.task_main("depth", ["--prepare", *args])
        else:
            module.main(["prepare", *args])
    assert error.value.code == 2


@pytest.mark.parametrize("path",
                         sorted(EXAMPLES.glob("*_inference.py")),
                         ids=lambda p: p.stem)
def test_task_tool_help_without_import(path, tmp_path):
    result = subprocess.run(
        [sys.executable, str(path), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True)
    assert result.returncode == 0, result.stderr
    assert path.stem.removesuffix("_inference") in result.stdout
    assert "--models" in result.stdout and "--prepare" in result.stdout
    assert not list(tmp_path.iterdir())


def test_native_tasks_have_matching_source_test_and_example_modules(ai):
    repo = Path(__file__).resolve().parents[3]
    assert {
        path.stem.removesuffix("_inference")
        for path in EXAMPLES.glob("*_inference.py")
    } == set(ai.tasks())
    for task in ai.tasks():
        assert (Path(__file__).with_name("test_" + task + ".py")).is_file()
        assert (EXAMPLES / (task + "_inference.py")).is_file()
        assert (repo / "libs/cloudViewer/aicore" / task).is_dir()
        assert (repo / "libs/Python/pybind/aicore" / task).is_dir()


@pytest.mark.parametrize("prepare,failed", [(False, False), (False, True),
                                            (True, False)])
def test_task_command_preserves_task_scope(monkeypatch, prepare, failed):
    calls = []

    def execute(**kwargs):
        calls.append(kwargs)
        return [dict(status="error" if failed else "ok")]

    def prepare_examples(tasks, models, data_root, output_dir, on_error):
        return execute(tasks=tasks,
                       models=models,
                       data_root=data_root,
                       output_dir=output_dir,
                       on_error=on_error)

    def run_examples(tasks, models, device, data_root, output_dir, on_error):
        return execute(tasks=tasks,
                       models=models,
                       device=device,
                       data_root=data_root,
                       output_dir=output_dir,
                       on_error=on_error)

    ai = SimpleNamespace(
        example_catalog=lambda: [dict(task="aliked", id="selected")],
        prepare_examples=prepare_examples,
        run_examples=run_examples)
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    args = ["--models", "one,two", "--keep-going"]
    if prepare:
        args.append("--prepare")
    code = load_example("task").task_main("aliked", args)
    assert code == int(failed)
    assert calls[0]["tasks"] == "aliked"
    assert calls[0]["models"] == ["one", "two"]
    assert calls[0]["on_error"] == "continue"
    if prepare:
        assert "device" not in calls[0]
    else:
        assert calls[0]["device"] == "auto"


def test_task_command_rejects_foreign_recipe_before_preparation(monkeypatch):

    def unexpected(**kwargs):
        pytest.fail("A foreign recipe must not prepare or execute assets")

    ai = SimpleNamespace(
        example_catalog=lambda: [dict(task="yolo", id="foreign")],
        prepare_examples=unexpected,
        run_examples=unexpected,
        run_recipe=unexpected)
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    with pytest.raises(SystemExit) as error:
        load_example("task").task_main("aliked", ["foreign"])
    assert error.value.code == 2


def test_each_task_tool_lists_only_its_native_recipes(ai, capsys):
    import json
    for task in ai.tasks():
        module = load_example(task + "_inference")
        assert module.main(["--list"]) == 0
        rows = json.loads(capsys.readouterr().out)
        assert rows == [
            row for row in ai.example_catalog() if row["task"] == task
        ]


@pytest.mark.parametrize(
    "tool", ["lightglue_feature_matching", "sam3_prompt_segmentation"])
@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 1), (2, 2, 3), (2, 2, 4)])
def test_rgb_session_tools_convert_decoded_image_formats(
        monkeypatch, tmp_path, tool, shape):
    from contextlib import nullcontext
    import numpy as np

    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    gray = image if image.ndim == 2 else image[..., 0]
    expected = (np.stack([gray] * 3, axis=-1)
                if len(shape) == 2 or shape[-1] == 1 else image[..., :3])
    seen = []

    def extract(value, **kwargs):
        seen.append(value.copy())
        return SimpleNamespace(keypoints=np.zeros((0, 4), np.float32),
                               boxes=[],
                               scores=[],
                               instance_ids=[],
                               masks=[])

    session = SimpleNamespace(
        extract=extract,
        segment=extract,
        match=lambda first, second: SimpleNamespace(
            indices=np.zeros((0, 2), np.int32), scores=np.zeros(0, np.float32)))
    constructor = lambda *args, **kwargs: nullcontext(session)
    ai = SimpleNamespace(is_device_available=lambda device: True,
                         prepare_model=lambda asset, root: asset,
                         AlikedSession=constructor,
                         LightGlueSession=constructor,
                         SamSession=constructor)
    monkeypatch.setitem(
        sys.modules, "cloudViewer",
        SimpleNamespace(aicore=ai,
                        io=SimpleNamespace(read_image=lambda path: image)))
    paths = [tmp_path / name for name in ("first.png", "second.png")]
    for path in paths:
        path.touch()
    module = load_example(tool)
    if tool == "lightglue_feature_matching":
        outputs = module.match_sequence(paths,
                                        "detector",
                                        "matcher",
                                        tmp_path / "output",
                                        threads=4)
        assert len(outputs) == 1
    else:
        outputs = module.segment_frames(paths,
                                        "sam",
                                        tmp_path / "output",
                                        threads=4)
        assert len(outputs) == 2
    assert len(seen) == 2
    for value in seen:
        assert value.flags.c_contiguous
        np.testing.assert_array_equal(value, expected)
    assert all(Path(path).is_file() for path in outputs)


def test_sam_tracking_archive_keeps_assigned_instance_id(monkeypatch, tmp_path):
    from contextlib import nullcontext
    import numpy as np

    def result(instance_id):
        return SimpleNamespace(
            boxes=[[0, 0, 2, 2]],
            scores=[0.9],
            instance_ids=[instance_id],
            masks=[SimpleNamespace(alpha=np.ones((2, 2), dtype=np.uint8))])

    session = SimpleNamespace(
        track=lambda image, text, propagate: result(7 if propagate else -1),
        add_instance=lambda points, box: 7,
        segment_tracked_frame=lambda **kwargs: result(-1),
        reset_tracker=lambda: None)
    ai = SimpleNamespace(
        is_device_available=lambda device: True,
        prepare_model=lambda asset, root: asset,
        SamSession=lambda *args, **kwargs: nullcontext(session))
    monkeypatch.setitem(
        sys.modules, "cloudViewer",
        SimpleNamespace(
            aicore=ai,
            io=SimpleNamespace(
                read_image=lambda path: np.zeros((2, 2, 3), np.uint8))))
    paths = [tmp_path / name for name in ("first.png", "second.png")]
    for path in paths:
        path.touch()
    outputs = load_example("sam3_prompt_segmentation").segment_frames(
        paths, "sam", tmp_path / "output", points=[[1, 1]], track=True)
    for path in outputs:
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["instance_ids"], [7])


@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 1), (2, 2, 3), (2, 2, 4)])
@pytest.mark.parametrize("lpips,weight", [("lpips", 0.05), ("", 0.0)])
@pytest.mark.parametrize("visualize", [False, True])
def test_querysplat_refinement_archive_needs_no_pickle(monkeypatch, tmp_path,
                                                       lpips, weight, shape,
                                                       visualize):
    import numpy as np

    image_path = tmp_path / "view.png"
    image_path.touch()
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    output_dir = tmp_path / "output"
    gaussians = np.arange(28, dtype=np.float32).reshape(2, 14)
    result = SimpleNamespace(gaussians=gaussians,
                             intrinsics=np.eye(3),
                             cam2world=np.eye(4),
                             height=2,
                             width=2,
                             views=1)
    render = np.arange(12, dtype=np.float32) / 16
    displayed = []
    monkeypatch.setitem(
        sys.modules, "visualize_results",
        SimpleNamespace(
            show_result=lambda value, *a, **kw: displayed.append(value)))

    class Session:

        def __init__(self, *args, **kwargs):
            assert kwargs["tto_lr"] == 0.001
            assert kwargs["tto_lpips_weight"] == weight
            assert kwargs["lpips_path"] == lpips

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def infer(self, images):
            assert len(images) == 1
            np.testing.assert_array_equal(images[0], image)
            return result

        def run_tto(self, steps):
            assert steps == 2
            return SimpleNamespace(gaussians=gaussians,
                                   losses=[
                                       SimpleNamespace(l1=0.1,
                                                       ssim=0.8,
                                                       lpips=0.3),
                                       SimpleNamespace(l1=0.05,
                                                       ssim=0.9,
                                                       lpips=0.2)
                                   ])

        def export_ply(self, path):
            pass

        def render(self, view):
            return render.copy()

    ai = SimpleNamespace(is_device_available=lambda device: True,
                         prepare_model=lambda asset, data_root: asset,
                         QuerySplatSession=Session)
    monkeypatch.setitem(
        sys.modules, "cloudViewer",
        SimpleNamespace(aicore=ai,
                        io=SimpleNamespace(read_image=lambda path: image)))
    load_example("querysplat_reconstruction").reconstruct(
        [image_path],
        "encoder",
        "decoder",
        output_dir,
        lpips=lpips,
        steps=2,
        threads=4,
        visualize=visualize,
        tto_lr=0.001,
        tto_lpips_weight=weight)
    np.testing.assert_array_equal(np.load(output_dir / "render-000.npy"),
                                  render)
    if visualize:
        assert len(displayed) == 3
        assert displayed[-1]["height"] == 2 and displayed[-1]["width"] == 2
        np.testing.assert_array_equal(displayed[-1]["renders"][0], render)
    else:
        assert not displayed
    with np.load(output_dir / "refinement.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["gaussians"], gaussians)
        np.testing.assert_array_equal(saved["losses"],
                                      [[0.1, 0.8, 0.3], [0.05, 0.9, 0.2]])
