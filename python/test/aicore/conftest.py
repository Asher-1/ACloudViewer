# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Installed-wheel tests; selection always comes from the native recipe owner."""

from pathlib import Path
import json
import pytest


def pytest_addoption(parser):
    group = parser.getgroup("aicore")
    group.addoption("--aicore-tasks", default="all")
    group.addoption("--aicore-models", default="all")
    group.addoption("--aicore-device", default="cpu")
    group.addoption("--aicore-threads",
                    type=int,
                    default=4,
                    help="Native numeric probe thread count (default: 4).")
    group.addoption("--aicore-data-root", default=None)
    group.addoption("--aicore-run-models",
                    action="store_true",
                    help="Prepare assets and execute every selected recipe.")
    group.addoption(
        "--aicore-require-assets",
        action="store_true",
        help="Fail every selected model without pinned remote metadata.")
    group.addoption("--aicore-native-build", default=None)
    group.addoption("--aicore-baseline-build", default=None)
    group.addoption("--aicore-reference", action="append", default=[])
    group.addoption("--aicore-report",
                    default=None,
                    help="Write exact selected pytest case outcomes as JSON.")
    group.addoption(
        "--aicore-acceptance",
        action="store_true",
        help=
        "Require model execution and the existing release/full gate; no skips.")


def pytest_configure(config):
    config._aicore_results = []
    if config.getoption("--aicore-threads") < 1:
        raise pytest.UsageError("--aicore-threads must be positive")
    for marker in ("aicore_model: real model and sample preparation/inference",
                   "aicore_numeric: existing native numerical acceptance gate"):
        config.addinivalue_line("markers", marker)
    if config.getoption("--aicore-acceptance"):
        if not config.getoption(
                "--aicore-native-build") or not config.getoption(
                    "--aicore-baseline-build"):
            raise pytest.UsageError(
                "AICore acceptance requires --aicore-native-build and "
                "--aicore-baseline-build; see aicore/README.md")


def _api(config=None):
    import cloudViewer as cv
    if not cv._build_config.get("AICore_ENABLED") or not hasattr(cv, "aicore"):
        if config and any(
                config.getoption(name)
                for name in ("--aicore-run-models", "--aicore-acceptance",
                             "--aicore-require-assets",
                             "--aicore-native-build")):
            raise pytest.UsageError(
                "Install an AICore-enabled cloudViewer wheel")
        pytest.skip("AICore is disabled in this optional build",
                    allow_module_level=True)
    return cv.aicore


def _scope(config):
    if hasattr(config, "_aicore_scope"):
        return config._aicore_scope
    from cloudViewer._aicore_examples import _model_ids, _selection
    ai = _api(config)
    tasks = config.getoption("--aicore-tasks")
    models = config.getoption("--aicore-models")
    recipes, missing = _selection(
        ai, tasks if tasks == "all" else tasks.split(","),
        models if models in ("all", "default") else models.split(","))
    if missing:
        raise pytest.UsageError("Uncovered native catalog selection: " +
                                str(missing))
    # Include dependencies owned by another task; do not silently exclude them.
    identities = {
        value for row in recipes for value in _model_ids(row["models"])
    }
    selected = [row for row in ai.model_catalog() if row["id"] in identities]
    samples = {value["asset"] for row in recipes for value in row["inputs"]}
    catalog = ai.sample_catalog()
    if models == "all":
        # Full task coverage includes native numeric fixtures as well as the
        # smaller set used by functional Python recipes.
        selected_tasks = {row["task"] for row in recipes}
        samples.update(row["id"]
                       for row in catalog
                       if selected_tasks.intersection(row["tasks"]))
    config._aicore_scope = recipes, selected, [
        row for row in catalog if row["id"] in samples
    ]
    return config._aicore_scope


def pytest_ignore_collect(collection_path, config):
    root = Path(__file__).parent
    if not collection_path.is_relative_to(root):
        return None
    if collection_path.parent != root or not collection_path.name.startswith(
            "test_") or collection_path.suffix != ".py":
        return None
    task = collection_path.stem.removeprefix("test_")
    if task in _api(config).tasks():
        selected = {row["task"] for row in _scope(config)[0]}
        return task not in selected
    return None


def pytest_generate_tests(metafunc):
    names = {"recipe", "model", "sample", "catalog_sample",
             "session_type"}.intersection(metafunc.fixturenames)
    if not names:
        return
    recipes, models, samples = _scope(metafunc.config)
    task = Path(metafunc.module.__file__).stem.removeprefix("test_")
    if task in _api(metafunc.config).tasks():
        recipes = [row for row in recipes if row["task"] == task]
    values = dict(recipe=recipes, model=models, sample=samples)
    values["catalog_sample"] = (
        _api().sample_catalog()
        if metafunc.config.getoption("--aicore-tasks") == "all" and
        metafunc.config.getoption("--aicore-models") == "all" else samples)
    values["session_type"] = sorted((getattr(_api(), name)
                                     for name in dir(_api())
                                     if name.endswith("Session")),
                                    key=lambda value: value.__name__)
    for name in sorted(names):
        rows = values[name]
        metafunc.parametrize(
            name,
            rows,
            ids=[
                r.__name__ if name == "session_type" else
                (r["task"] + "/" if name == "model" else "") + r["id"]
                for r in rows
            ])


def pytest_collection_finish(session):
    if not session.config.getoption("--aicore-acceptance"):
        return
    from collections import Counter
    recipes, models, samples = _scope(session.config)
    required = dict(test_native_numeric_acceptance=1,
                    test_recipe_inference=len(recipes),
                    test_prepare_model=len(models),
                    test_published_model_metadata=len(models),
                    test_prepare_sample=len(samples))
    counts = Counter(item.originalname for item in session.items)
    missing = {
        name: expected
        for name, expected in required.items()
        if not expected or counts[name] != expected
    }
    if missing:
        raise pytest.UsageError(
            "AICore acceptance requires the complete selected asset, inference "
            "and native numeric tests; do not deselect them: " + str(missing))


@pytest.fixture(scope="session")
def ai(request):
    return _api(request.config)


@pytest.fixture(scope="session")
def data_root(request):
    value = request.config.getoption("--aicore-data-root")
    return "" if value is None else str(Path(value).resolve())


@pytest.fixture
def model_execution(request):
    if not (request.config.getoption("--aicore-run-models") or
            request.config.getoption("--aicore-acceptance")):
        pytest.skip("Real model execution requires --aicore-run-models")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (item.config.getoption("--aicore-acceptance") and
            item.path.is_relative_to(Path(__file__).parent) and report.skipped):
        report.outcome = "failed"
        report.longrepr = "AICore acceptance cannot pass with skipped cases: " + str(
            report.longrepr)
    if item.path.is_relative_to(Path(__file__).parent) and (
            report.when == "call" or
        (report.when == "setup" and not report.passed)):
        item.config._aicore_results.append(
            dict(case=report.nodeid, outcome=report.outcome))


def pytest_sessionfinish(session, exitstatus):
    rows = session.config._aicore_results
    if session.config.getoption("--aicore-acceptance") and exitstatus == 0:
        numeric_pass = any("::test_native_numeric_acceptance" in row["case"] and
                           row["outcome"] == "passed" for row in rows)
        if not numeric_pass or any(row["outcome"] != "passed" for row in rows):
            session.exitstatus = exitstatus = 1
    target = session.config.getoption("--aicore-report")
    if not target:
        return
    failed = exitstatus != 0 or any(row["outcome"] == "failed" for row in rows)
    incomplete = not rows or any(row["outcome"] == "skipped" for row in rows)
    verdict = "FAIL" if failed else "INCOMPLETE" if incomplete else "PASS"
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    import hashlib
    import sys
    package = sys.modules.get("cloudViewer")
    artifact = None
    if package is not None and getattr(package, "__file__", None):
        root = Path(package.__file__).resolve().parent
        artifact = dict(package=str(root),
                        runtime_sha256={
                            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (root / "lib").glob("*AICore*")
                            if p.is_file()
                        })
    path.write_text(json.dumps(dict(
        verdict=verdict,
        exit_code=int(exitstatus),
        acceptance=session.config.getoption("--aicore-acceptance"),
        artifact=artifact,
        scope={
            name: session.config.getoption("--aicore-" + name)
            for name in ("tasks", "models", "device")
        },
        cases=rows),
                               indent=2) + "\n",
                    encoding="utf-8")
