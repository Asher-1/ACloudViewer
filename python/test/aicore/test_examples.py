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
