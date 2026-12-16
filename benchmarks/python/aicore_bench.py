# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Benchmark the installed public Python API and its native recipe owner."""
from pathlib import Path
import argparse
from contextlib import contextmanager
import os
import re
import importlib
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cloudViewer_benchmark import runtime_operations, TrackingOperation
from schema import stability_stats, finalize, report, runtime_hashes, verify_runtime_identity, write_report


def measure(function, repeats):
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        values.append((time.perf_counter() - start) * 1000)
    return values


def summary(values):
    if not values:
        raise ValueError("Benchmark summary requires at least one sample")
    ordered = sorted(values)
    return dict(mean_ms=statistics.mean(values),
                p50_ms=statistics.median(values),
                p95_ms=ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))])


def peak_rss_mib():
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    except ImportError:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)
                       ] + [(name, ctypes.c_size_t)
                            for name in ("peak", "working", "peak_paged",
                                         "paged", "peak_nonpaged", "nonpaged",
                                         "pagefile", "peak_pagefile")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters), wintypes.DWORD
        ]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                          ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.peak / (1024 * 1024)


def cache_root(args):
    return Path(args.data_root or os.environ.get("CLOUDVIEWER_DATA_ROOT") or
                Path.home() / "cloudViewer_data") / "extract"


def local_recipe_assets(ai, recipes, root):
    """Resolve the complete native recipe dependency closure without preparation."""
    models = {
        entry["id"]: root / entry["relative_path"]
        for entry in ai.model_catalog()
    } if hasattr(ai, "model_catalog") else {}
    samples = {
        entry["id"]: [root / path for path in entry["relative_paths"]]
        for entry in ai.sample_catalog()
    } if hasattr(ai, "sample_catalog") else {}
    missing = []

    def model_ids(value):
        if isinstance(value, dict):
            return [
                identity for item in value.values()
                for identity in model_ids(item)
            ]
        return [value]

    for recipe in recipes:
        if "models" not in recipe or "inputs" not in recipe:
            missing.append("Offline recipe has no asset manifest: " +
                           recipe["id"])
        for identity in model_ids(recipe.get("models", {})):
            if identity not in models or not models[identity].is_file():
                missing.append("Offline model missing: " + str(identity))
        for item in recipe.get("inputs", []):
            paths = samples.get(item["asset"], [root / item["path"]])
            if not paths or any(not path.is_file() for path in paths):
                missing.append("Offline sample missing: " + item["asset"])
            else:
                samples[item["asset"]] = paths
    return models, samples, missing


@contextmanager
def offline_preparation(ai, models, samples):
    """Keep the native recipe executor, replacing only its downloading boundaries."""
    saved = {
        key: getattr(ai, key, None)
        for key in ("prepare_model", "prepare_sample")
    }
    ai.prepare_model = lambda identity, *args: str(models[identity])
    ai.prepare_sample = lambda identity, *args: list(map(
        str, samples[identity]))
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                delattr(ai, key)
            else:
                setattr(ai, key, value)


SESSION_APIS = {
    "yolo": ("YoloSession", "detect"),
    "rmbg": ("RmbgSession", "infer"),
    "aliked": ("AlikedSession", "extract"),
    "depth": ("DepthSession", "infer"),
    "rfdetr": ("RfdetrSession", "detect"),
    "dfine": ("DfineSession", "detect"),
    "facedetect": ("FaceSession", "detect"),
    "ocr": ("OcrSession", "infer"),
    "table": ("TableSession", "infer"),
    "sam3": ("SamSession", "encode")
}


def session_rows(args, ai, data, pattern):
    import numpy as np
    tasks = ["tracking", *SESSION_APIS
            ] if args.tasks == "all" else args.tasks.split(",")
    explicit = getattr(args, "model_path", None)
    if explicit and len(tasks) != 1:
        raise ValueError("--model-path requires exactly one session task")
    for task in tasks:
        identity = "py/session/" + task
        if pattern and not pattern.search(identity):
            continue
        if task != "tracking" and task not in SESSION_APIS:
            data["incomplete_reasons"].append("Unsupported session task: " +
                                              task)
            continue
        session = None
        try:
            if task == "tracking":
                started = time.perf_counter()
                operation = TrackingOperation(ai)
                session = operation.session
            else:
                catalog = [
                    entry for entry in ai.model_catalog()
                    if entry["task"] == task
                ] if not explicit else []

                def cached(role=""):
                    return next(
                        (str(cache_root(args) / entry["relative_path"])
                         for entry in catalog
                         if role in Path(entry["relative_path"]).name and
                         (cache_root(args) / entry["relative_path"]).is_file()),
                        None)

                path = explicit or cached("det" if task == "ocr" else "")
                paths = dict(model_path=path)
                if task == "ocr":
                    # A comma-separated explicit pair selects detector and recognizer.
                    pair = explicit.split(",") if explicit else [
                        path, cached("rec")
                    ]
                    paths = dict(
                        detector_path=pair[0],
                        recognizer_path=pair[1] if len(pair) == 2 else None)
                if any(not path or not Path(path).is_file()
                       for path in paths.values()):
                    data["incomplete_reasons"].append(
                        "Local session model missing: " + task +
                        (" (offline)" if args.offline else ""))
                    continue
                name, method = SESSION_APIS[task]
                if getattr(args, "image", None):
                    from PIL import Image
                    with Image.open(args.image) as source:
                        image = np.asarray(source.convert("RGB")).copy()
                else:
                    image = np.zeros((480, 640, 3), dtype=np.uint8)
                started = time.perf_counter()
                session = getattr(ai, name)(device=args.device,
                                            threads=args.threads,
                                            **paths)
                operation = lambda: getattr(session, method)(image)
            load_ms = operation.load_ms if task == "tracking" else (
                time.perf_counter() - started) * 1000
            for _ in range(args.warmup_runs):
                operation()
            values, timings = [], []
            for _ in range(args.repeats * args.inference_runs):
                started = time.perf_counter()
                result = operation()
                values.append((time.perf_counter() - started) * 1000)
                native = getattr(result, "timings", None)
                if native is not None:
                    timings.append(native)
            metrics = summary(values)
            metrics.update(load_ms=load_ms,
                           fps=1000 /
                           metrics["mean_ms"] if metrics["mean_ms"] else 0.0,
                           peak_rss_mib=peak_rss_mib())
            for key in ("preprocess_ms", "inference_ms", "postprocess_ms",
                        "e2e_ms"):
                stages = []
                for timing in timings:
                    value = timing.get(key) if isinstance(
                        timing, dict) else getattr(timing, key, None)
                    if value is not None:
                        stages.append(value)
                if stages:
                    metrics[key] = statistics.mean(stages)
            if "e2e_ms" in metrics:
                metrics["pybind_overhead_ms"] = max(
                    0.0, metrics["mean_ms"] - metrics["e2e_ms"])
            data["rows"].append(
                dict(id=identity,
                     lane="python_session",
                     status="PASS",
                     metrics=metrics,
                     samples_ms=values,
                     stability=stability_stats(values)))
        except Exception as error:
            data["failures"].append(identity + ": " + str(error))
        finally:
            if session is not None:
                session.close()


def run(args, ai=None):
    installed_metadata = {}
    if ai is None:
        cv = importlib.import_module("cloudViewer")
        if not cv._build_config.get("AICore_ENABLED"):
            raise ValueError("Installed cloudViewer wheel must enable AICore")
        ai = cv.aicore
        installed_metadata = dict(package=str(Path(cv.__file__).resolve()),
                                  runtime_sha256=runtime_hashes(
                                      Path(cv.__file__).resolve().parent /
                                      "lib"))
        if args.native_build:
            verify_runtime_identity(
                Path(cv.__file__).resolve().parent / "lib", args.native_build)
    data = report(
        dict(lane=args.lane,
             device=args.device,
             threads=args.threads,
             repeats=args.repeats,
             warmup_runs=args.warmup_runs,
             inference_runs=args.inference_runs,
             tasks=args.tasks,
             models=args.models))
    for key in ("model_path", "image", "data_root", "offline"):
        value = getattr(args, key, None)
        if value is not None:
            data["protocol"][key] = value
    pattern = re.compile(args.filter) if getattr(args, "filter", None) else None
    if pattern:
        data["protocol"]["filter"] = args.filter
    data["metadata"].update(installed_metadata)
    if args.lane in ("micro", "both"):
        for name, function in runtime_operations(ai):
            try:
                if pattern and not pattern.search(name):
                    continue
                for _ in range(args.warmup_runs):
                    function()
                values = measure(function, args.repeats)
                data["rows"].append(
                    dict(id="py/" + name,
                         lane="python_micro",
                         status="PASS",
                         metrics=summary(values),
                         samples_ms=values,
                         stability=stability_stats(values)))
            finally:
                if hasattr(function, "close"):
                    function.close()
    if args.lane == "session":
        session_rows(args, ai, data, pattern)
    if args.lane in ("models", "both"):
        from cloudViewer._aicore_examples import _selection
        tasks = args.tasks.split(",") if args.tasks != "all" else "all"
        models = args.models.split(",") if args.models not in (
            "all", "default") else args.models
        recipes, missing = _selection(ai, tasks, models)
        if pattern:
            recipes = [
                recipe for recipe in recipes if any(
                    pattern.search(str(recipe.get(key, "")))
                    for key in ("id", "recipe_id", "task", "model"))
            ]
        data["failures"].extend("Uncovered recipe: " + str(m) for m in missing)
        if args.offline:
            local_models, local_samples, missing = local_recipe_assets(
                ai, recipes, cache_root(args))
            data["incomplete_reasons"].extend(missing)
            if missing:
                return finalize(data)
        else:
            try:
                ai.prepare_examples(tasks=tasks,
                                    models=models,
                                    data_root=args.data_root)
            except Exception as error:
                data["failures"].append("Example preparation: " + str(error))
                return finalize(data)
        for recipe in recipes:

            def infer():

                def execute():
                    return ai.run_recipe(
                        recipe["id"],
                        device=args.device,
                        data_root=args.data_root,
                        session_options={"threads": args.threads})

                if args.offline:
                    with offline_preparation(ai, local_models, local_samples):
                        return execute()
                return execute()

            try:
                for _ in range(args.warmup_runs):
                    infer()
                receipts, elapsed = [], []
                for _ in range(args.repeats):
                    for _ in range(args.inference_runs):
                        start = time.perf_counter()
                        receipt = infer()
                        elapsed.append((time.perf_counter() - start) * 1000)
                        if receipt["status"] != "ok":
                            raise ValueError(str(receipt))
                        receipts.append(receipt)
                metrics = summary(elapsed)
                for key in ("load_ms", "inference_ms", "total_ms"):
                    metrics[key] = statistics.mean(
                        r["timings"][key] for r in receipts)
                metrics["python_overhead_ms"] = max(
                    0, metrics["mean_ms"] - metrics["total_ms"])
                metrics["fps"] = 1000 / metrics["inference_ms"] if metrics[
                    "inference_ms"] > 0 else 0.0
                metrics["peak_rss_mib"] = peak_rss_mib()
                data["rows"].append(
                    dict(id=recipe["id"],
                         lane="python_models",
                         status="PASS",
                         metrics=metrics,
                         receipts=receipts,
                         stability=stability_stats(elapsed)))
            except Exception as error:
                data["failures"].append(recipe["id"] + ": " + str(error))
    return finalize(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane",
                        choices=("micro", "session", "models", "both"),
                        default="micro")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--inference-runs", type=int, default=2)
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--models", default="default")
    parser.add_argument("--data-root")
    parser.add_argument("--model-path")
    parser.add_argument("--image")
    parser.add_argument("--filter")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--native-build")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.filter is not None:
        re.compile(args.filter)
    if min(args.threads, args.repeats,
           args.inference_runs) < 1 or args.warmup_runs < 0:
        parser.error("Invalid run counts")
    data = run(args)
    write_report(data, args.output)
    return 0 if data["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
