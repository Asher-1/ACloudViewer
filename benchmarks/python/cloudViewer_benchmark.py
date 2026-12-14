# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Open3D-style helpers; the fallback fixture needs only the standard library."""
import importlib.util
from pathlib import Path
import statistics
import time


class TrackingOperation:
    """Own one tracker and deterministic moving inputs across hot calls."""

    def __init__(self, ai, count=64):
        import numpy as np
        self.detections = np.zeros((count, 8), dtype=np.float64)
        self.detections[:, 0] = np.arange(count) % 8 * 64 + 32
        self.detections[:, 1] = np.arange(count) // 8 * 48 + 24
        self.detections[:, 2:4] = 24
        self.detections[:, 5] = .9
        self.detections[:, 7] = np.arange(count)
        started = time.perf_counter()
        self.session = ai.TrackingSession(ai.TrackingConfig("bytetrack"))
        self.load_ms = (time.perf_counter() - started) * 1000
        self.frame = 0

    def __call__(self):
        self.frame += 1
        # Bounded motion keeps arbitrarily long runs in the same image extent.
        self.detections[:, 0] += .25 if self.frame % 128 < 64 else -.25
        return self.session.update(self.detections)

    def close(self):
        self.session.close()


def runtime_operations(ai):
    """The same public API selection feeds pytest and schema-reporting lanes."""
    operations = [("runtime/devices", ai.devices),
                  ("catalog/model_catalog", ai.model_catalog),
                  ("catalog/sample_catalog", ai.sample_catalog),
                  ("catalog/example_catalog", ai.example_catalog),
                  ("catalog/tasks", ai.tasks)]
    if hasattr(ai, "is_device_available"):
        operations.append(("runtime/is_device_available",
                           lambda: ai.is_device_available("cpu")))
    if hasattr(ai, "auto_device_order"):
        operations.append(("runtime/auto_device_order", ai.auto_device_order))
    if hasattr(ai, "TrackingSession") and hasattr(ai, "TrackingConfig"):
        operations.append(
            ("tracking/bytetrack_update_64", TrackingOperation(ai)))
    if hasattr(ai, "FeatureResult"):
        import numpy as np
        kp = np.zeros((1024, 4), dtype=np.float32)
        desc = np.zeros((1024, 128), dtype=np.float32)
        operations.extend([
            ("binding/feature_result_contiguous",
             lambda: ai.FeatureResult(kp, desc, 640, 480)),
            ("binding/feature_result_strided",
             lambda: ai.FeatureResult(np.ascontiguousarray(
                 kp[::2]), np.ascontiguousarray(desc[::2]), 640, 480))
        ])
    return operations


def list_aicore_devices(ai=None):
    if ai is None:
        from cloudViewer import aicore as ai
    return ai.devices()


def core_utilities():
    """Reuse the existing CVViewer dtype/device/input owner lazily."""
    path = Path(__file__).resolve(
    ).parents[2] / "python/benchmarks/cloudViewer_benchmark.py"
    spec = importlib.util.spec_from_file_location("cvviewer_tensor_benchmark",
                                                  path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def list_devices():
    return core_utilities().list_devices()


def list_float_dtypes():
    return core_utilities().list_float_dtypes()


def list_non_bool_dtypes():
    return core_utilities().list_non_bool_dtypes()


def list_tensor_sizes():
    return core_utilities().list_tensor_sizes()


def to_numpy_dtype(dtype):
    return core_utilities().to_numpy_dtype(dtype)


class SimpleBenchmarkFixture:
    """Callable pytest-benchmark subset for model-free API measurements."""

    def __init__(self, rounds=5, synchronize=None):
        if rounds < 1:
            raise ValueError("rounds must be positive")
        self.rounds = rounds
        self.samples = []
        self.stats = {}
        self.extra_info = {}
        self.synchronize = synchronize or (lambda: None)

    def __call__(self, function, *args, **kwargs):
        return self.pedantic(function,
                             args=args,
                             kwargs=kwargs,
                             rounds=self.rounds)

    def pedantic(self,
                 function,
                 args=(),
                 kwargs=None,
                 rounds=1,
                 iterations=1,
                 warmup_rounds=0):
        if rounds < 1 or iterations < 1 or warmup_rounds < 0:
            raise ValueError("invalid benchmark sampling counts")
        kwargs = kwargs or {}
        for _ in range(warmup_rounds):
            function(*args, **kwargs)
        self.samples = []
        for _ in range(rounds):
            self.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                result = function(*args, **kwargs)
            self.synchronize()
            self.samples.append((time.perf_counter() - start) / iterations)
        self.stats = dict(mean=statistics.mean(self.samples),
                          median=statistics.median(self.samples),
                          rounds=rounds)
        return result


def run_core_pytest(output, filter=None, backend=None):
    """Run the existing tensor suite with a portable fixture and v1 receipts."""
    import sys
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
    from schema import ROOT, finalize, report, write_report
    data = report(dict(lane="cvviewer_python"))
    synchronize = None
    if backend is not None:
        data["protocol"]["backend"] = backend
        if backend not in ("cpu", "cuda"):
            data["failures"].append("CVViewer tensors support cpu/cuda, not " +
                                    backend)
            write_report(finalize(data), output)
            return 1
        try:
            import cloudViewer as cv3d
        except ImportError as error:
            data["failures"].append(str(error))
            write_report(finalize(data), output)
            return 1
        if backend == "cuda":
            if not cv3d.core.cuda.is_available():
                data["failures"].append("CVViewer CUDA device unavailable")
                write_report(finalize(data), output)
                return 1
            synchronize = cv3d.core.cuda.synchronize
    if filter is not None:
        import re
        re.compile(filter)
        data["protocol"]["filter"] = filter

    class Recorder:

        def __init__(self):
            self.fixtures = {}

        @pytest.fixture
        def benchmark(self, request):
            fixture = SimpleBenchmarkFixture(synchronize=synchronize)
            self.fixtures[request.node.nodeid] = fixture
            return fixture

        def pytest_collection_modifyitems(self, config, items):
            if backend is None:
                return
            selected, deselected = [], []
            for item in items:
                params = getattr(getattr(item, "callspec", None), "params", {})
                device = str(params.get("device",
                                        "CPU:0")).lower().split(":")[0]
                (selected if device == backend else deselected).append(item)
            config.hook.pytest_deselected(items=deselected)
            items[:] = selected

        def pytest_runtest_logreport(self, report):
            if report.when != "call" and not report.failed and not report.skipped:
                return
            fixture = self.fixtures.get(report.nodeid)
            metrics = dict(mean_ms=fixture.stats["mean"] *
                           1000) if fixture and fixture.stats else {}
            data["rows"].append(
                dict(id=report.nodeid,
                     lane="cvviewer_python",
                     status="FAIL"
                     if report.failed else "SKIP" if report.skipped else "PASS",
                     metrics=metrics))
            if report.skipped:
                data["incomplete_reasons"].append(str(report.longrepr))
            if report.failed:
                data["failures"].append(str(report.longrepr))

    status = pytest.main(
        [str(ROOT / "python/benchmarks/core"), "-p", "no:benchmark"] +
        (["-k", filter] if filter else []),
        plugins=[Recorder()])
    if status:
        data["failures"].append("CVViewer pytest exited " + str(status))
    write_report(finalize(data), output)
    return 0 if data["verdict"] == "PASS" else 1


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filter")
    parser.add_argument("--backend",
                        default="cpu",
                        choices=("cpu", "cuda", "vulkan", "metal"))
    args = parser.parse_args()
    raise SystemExit(run_core_pytest(args.output, args.filter, args.backend))
