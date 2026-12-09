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


@pytest.fixture(autouse=True)
def example_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    names = ("_common", "visualize_results", "image_visualization",
             "geometry_visualization")
    for name in names:
        sys.modules.pop(name, None)
    yield
    for name in names:
        sys.modules.pop(name, None)


def load_example(name):
    spec = importlib.util.spec_from_file_location("aicore_example_" + name,
                                                  EXAMPLES / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", [
    "batch_task", "task", "rmbg_background_removal",
    "lightglue_feature_matching", "sam3_prompt_segmentation",
    "querysplat_reconstruction", "visualize_results"
])
def test_example_help_needs_no_models(name, tmp_path):
    completed = subprocess.run(
        [sys.executable,
         str(EXAMPLES / (name + ".py")), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True)
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout and not list(tmp_path.iterdir())


@pytest.mark.parametrize("export", [False, True])
def test_recipe_exports_only_when_requested(monkeypatch, tmp_path, export):
    from cloudViewer import _aicore_examples as examples

    recipe = dict(id="demo/small",
                  task="demo",
                  primary_model="small",
                  session="DemoSession",
                  inputs=[],
                  models={},
                  options={},
                  call={})
    monkeypatch.setattr(examples, "_selection", lambda *a: ([recipe], []))
    monkeypatch.setattr(examples, "_prepare_recipe", lambda *a: ({}, []))
    result = {"text": "prediction"}
    monkeypatch.setattr(examples, "_execute", lambda *a: result)
    monkeypatch.chdir(tmp_path)
    ai = SimpleNamespace(is_device_available=lambda device: True)
    examples._install(ai)
    seen = []
    row = ai.run_recipe("demo/small",
                        output_dir=tmp_path if export else None,
                        on_result=lambda *args: seen.append(args))
    assert seen == [(recipe, result, [])]
    assert bool(row["outputs"]) == export
    assert bool(list(tmp_path.iterdir())) == export
    if export:
        assert len(list(tmp_path.glob("run-*/report.json"))) == 1


def test_direct_example_defaults_to_display_without_export(
        monkeypatch, tmp_path):
    common = load_example("_common")
    parser = common.parser_for("demo", "example")
    args = parser.parse_args([])
    recipe = dict(id="demo/small", task="demo", default=True)
    monkeypatch.setattr(common.cv.aicore, "example_catalog", lambda: [recipe])
    monkeypatch.setattr(common.cv.aicore, "is_device_available", lambda d: True)
    assert common.select_recipe(parser, args, "demo") == recipe
    displayed = []
    monkeypatch.setattr(common, "visualize_result",
                        lambda *a: displayed.append(a))
    monkeypatch.chdir(tmp_path)
    assert common.show_result(args, recipe, {"text": "prediction"}, []) is None
    assert len(displayed) == 1
    assert not list(tmp_path.iterdir())


def test_gaussian_transparent_input_uses_white_background(monkeypatch):
    import numpy as np
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _read_image

    rgba = np.array([[[10, 20, 30, 0], [40, 50, 60, 255]]], dtype=np.uint8)
    monkeypatch.setattr(cv.io, "read_image", lambda path: rgba)
    np.testing.assert_array_equal(_read_image("example.png", background=255),
                                  [[[255, 255, 255], [40, 50, 60]]])


def test_direct_image_reader_does_not_require_new_private_wheel_signature(
        monkeypatch):
    import numpy as np
    from cloudViewer import _aicore_examples

    common = load_example("_common")
    monkeypatch.setattr(_aicore_examples, "_read_image", lambda path: None)
    rgba = np.array([[[10, 20, 30, 0], [40, 50, 60, 255]]], dtype=np.uint8)
    monkeypatch.setattr(common.cv.io, "read_image", lambda path: rgba)
    np.testing.assert_array_equal(
        common.read_image("sample.png", background=255),
        [[[255, 255, 255], [40, 50, 60]]])


@pytest.mark.parametrize("action", ["prepare", "run"])
@pytest.mark.parametrize("failed", [False, True])
def test_batch_task_preserves_selection_and_error_exit(monkeypatch, tmp_path,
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
    command = [action] if action == "prepare" else []
    code = load_example("batch_task").main(command + [
        "--tasks", "aliked,lightglue", "--models", "recipe-a,recipe-b",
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


def test_batch_tool_forwards_public_options(monkeypatch):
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
    code = load_example("batch_task").main(["run", "--tasks", "depth", *args])
    assert code == 0
    assert calls[0]["session_options"] == {"threads": 4}
    assert calls[0]["call_options"] == {"threshold": 0.5}


def test_preparation_rejects_unused_session_options(monkeypatch):

    def unexpected(**kwargs):
        pytest.fail("Invalid options must fail before preparing assets")

    ai = SimpleNamespace(
        prepare_examples=unexpected,
        example_catalog=lambda: [dict(task="depth", id="selected")])
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    args = ["--session-options", '{"threads":4}']
    with pytest.raises(SystemExit) as error:
        load_example("batch_task").main(["prepare", *args])
    assert error.value.code == 2


@pytest.mark.parametrize("path",
                         sorted(EXAMPLES.glob("*_inference.py")),
                         ids=lambda p: p.stem)
def test_task_tool_help_without_model_loading(path, tmp_path):
    result = subprocess.run(
        [sys.executable, str(path), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True)
    assert result.returncode == 0, result.stderr
    assert path.stem.removesuffix("_inference") in result.stdout
    assert "--recipe" in result.stdout and "--threads" in result.stdout
    assert "--save-preview" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("path",
                         sorted(EXAMPLES.glob("*_inference.py")),
                         ids=lambda p: p.stem)
def test_direct_task_arguments_match_parser(path):
    # Catch misspelled/unregistered CLI attributes before costly model loading.
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    common = ast.parse((EXAMPLES / "_common.py").read_text(encoding="utf-8"))
    registered, consumed = set(), set()
    for node in [*ast.walk(tree), *ast.walk(common)]:
        if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(
                        arg.value, str) and arg.value.startswith("--"):
                    registered.add(arg.value[2:].replace("-", "_"))
            registered.update(
                k.value.value
                for k in node.keywords
                if k.arg == "dest" and isinstance(k.value, ast.Constant))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(
                node.value, ast.Name) and node.value.id == "args":
            consumed.add(node.attr)
    assert consumed <= registered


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


@pytest.mark.parametrize("path",
                         sorted(EXAMPLES.glob("*_inference.py")),
                         ids=lambda path: path.stem)
def test_no_argument_task_selects_native_default(ai, path, monkeypatch,
                                                 tmp_path):
    task = path.stem.removesuffix("_inference")
    recipe = next(row for row in ai.example_catalog()
                  if row["task"] == task and row["default"])
    if task == "openpcdet":
        assert recipe["class_names"] == {
            "1": "Car",
            "2": "Pedestrian",
            "3": "Cyclist"
        }
    from cloudViewer._aicore_examples import _model_ids
    selected = []

    def stop_before_preparation(model, *args):
        selected.append(model)
        raise RuntimeError("default selected before preparation")

    monkeypatch.setattr(ai, "prepare_model", stop_before_preparation)
    monkeypatch.setattr(ai, "is_device_available", lambda device: True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError,
                       match="default selected before preparation"):
        load_example(path.stem).main([])
    assert selected[0] in set(_model_ids(recipe["models"]))
    assert not list(tmp_path.iterdir())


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

    def run_examples(tasks,
                     models,
                     device,
                     data_root,
                     output_dir,
                     on_error,
                     on_result=None):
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
    args = [
        "prepare" if prepare else "run", "--tasks", "aliked", "--models",
        "one,two", "--keep-going"
    ]
    code = load_example("batch_task").main(args)
    assert code == int(failed)
    assert calls[0]["tasks"] == ["aliked"]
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
        load_example("aliked_inference").main(["--recipe", "foreign"])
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


@pytest.mark.aicore_model
def test_direct_example_execution(recipe, data_root, model_execution, request,
                                  tmp_path):
    """Exercise each direct installed example, including non-image inputs.

    These are functional/export checks, not task-specific numeric acceptance.
    The native recipe fixture determines coverage; no simulated model results.
    """
    import json
    import os
    env = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    env.update(OMP_NUM_THREADS="1",
               OMP_THREAD_LIMIT="6",
               OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    command = [
        sys.executable, "-I", "-m",
        "cloudViewer.examples.aicore." + recipe["task"] + "_inference",
        "--recipe", recipe["id"], "--device",
        request.config.getoption("--aicore-device"), "--threads",
        str(request.config.getoption("--aicore-threads")), "--save-preview",
        "--output-dir",
        str(tmp_path / "results")
    ]
    if data_root:
        command += ["--data-root", data_root]
    result = subprocess.run(command,
                            cwd=tmp_path,
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=600)
    (tmp_path / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (tmp_path / "stderr.log").write_text(result.stderr, encoding="utf-8")
    assert result.returncode == 0, (result.returncode, result.stdout[-4000:],
                                    result.stderr[-4000:])
    reports = list((tmp_path / "results").glob("run-*/report.json"))
    assert len(reports) == 1
    rows = json.loads(reports[0].read_text(encoding="utf-8"))
    assert rows and all(row["status"] == "ok" for row in rows)
    for row in rows:
        assert row["recipe"] == recipe["id"]
        assert row["timings"]["elapsed_ms"] > 0
        assert all(Path(path).is_file() for path in row["outputs"])
        for output in row["outputs"]:
            if output.endswith(".npz"):
                import numpy as np
                with np.load(output, allow_pickle=False) as arrays:
                    assert all(
                        array.dtype != object for array in arrays.values())
    if recipe["task"] == "rmbg":
        import numpy as np
        import cloudViewer as cv
        for row in rows:
            directory = Path(row["outputs"][0]).parent
            metadata = json.loads((directory / "result.json").read_text())
            with np.load(directory / "arrays.npz",
                         allow_pickle=False) as arrays:
                alpha = arrays[metadata["alpha"]["npz_key"]]
            rgba = np.asarray(
                cv.io.read_image(str(directory / "foreground.png")))
            assert rgba.shape[2] == 4
            np.testing.assert_array_equal(rgba[:, :, 3], alpha)
    if recipe["task"] in ("gaussian", "querysplat"):
        ply = list((tmp_path / "results").rglob("gaussians.ply"))
        assert len(ply) == 1 and ply[0].stat().st_size > 256
    if recipe["task"] in ("gaussian", "openpcdet", "multi_view_recon"):
        assert list((tmp_path / "results").rglob("preview/*.ply"))
    if recipe["task"] == "sam3" and "sam2" in recipe["id"]:
        # The direct tracker example must pass prompts after refinement.
        # Mask initialization returns an ID, not an unprompted prediction.
        import cloudViewer as cv
        import numpy as np
        directory = Path(rows[0]["outputs"][0]).parent
        metadata = json.loads((directory / "result.json").read_text())
        with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
            mask = arrays[metadata["masks"][0]["alpha"]["npz_key"]]
        mask_path = tmp_path / "initial-mask.png"
        assert cv.io.write_image(str(mask_path), cv.geometry.Image(mask))
        prompts = ("--points", "[[100,100]]", "--refine-points", "[[110,110]]")
        for mode, options in (("points", prompts), ("mask", ("--initial-mask",
                                                             str(mask_path)))):
            tracked = command.copy()
            output_dir = tmp_path / mode
            tracked[tracked.index("--output-dir") + 1] = str(output_dir)
            tracked += [
                "--track", "--input", rows[0]["input_paths"][0], "--input",
                rows[0]["input_paths"][0], *options
            ]
            process = subprocess.run(tracked,
                                     cwd=tmp_path,
                                     env=env,
                                     capture_output=True,
                                     text=True,
                                     timeout=600)
            (tmp_path / (mode + ".log")).write_text(process.stdout +
                                                    process.stderr,
                                                    encoding="utf-8")
            assert process.returncode == 0, process.stderr[-4000:]
            tracking_report, = output_dir.glob("run-*/report.json")
            tracking_rows = json.loads(tracking_report.read_text())
            assert len(tracking_rows) == 2
            assert all(row["status"] == "ok" for row in tracking_rows)
