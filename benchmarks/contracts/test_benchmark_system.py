# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Model-free contracts for registration adapters and strict receipts."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import os
import re
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/core"))
sys.path.insert(0, str(ROOT / "benchmarks/python"))
from compare import compare, direction, mann_whitney_u_pvalue, markdown
from schema import SCHEMA, adapt_validation, finalize, google_rows, report, verify_runtime_identity
from runner import main, parser, selection


def receipt(value=10, metric="inference_ms"):
    return dict(schema=SCHEMA,
                protocol={"device": "cpu"},
                verdict="PASS",
                rows=[
                    dict(id="model",
                         lane="cpp_micro",
                         status="PASS",
                         metrics={metric: value})
                ])


@pytest.mark.parametrize("metric", [
    "total_ms", "peak_rss_mib", "x_mae", "x_rmse", "x_error", "x_diff", "x_cer",
    "x_wer"
])
def test_lower_direction(metric):
    assert direction(metric) == -1
    assert compare(receipt(10, metric), receipt(12,
                                                metric))["verdict"] == "FAIL"


@pytest.mark.parametrize("metric", [
    "items_per_second", "x_fps", "x_ips", "x_iou", "x_cosine", "x_psnr",
    "x_teds", "x_f1", "x_accuracy", "x_score"
])
def test_higher_direction(metric):
    assert direction(metric) == 1
    assert compare(receipt(10, metric), receipt(8, metric))["verdict"] == "FAIL"


def test_noise_floor():
    assert compare(receipt(0.01), receipt(0.02),
                   noise_floor=0.1)["verdict"] == "PASS"


def test_mann_whitney_separated_and_overlapping():
    assert mann_whitney_u_pvalue(range(10), range(20, 30)) < 0.01
    assert mann_whitney_u_pvalue(range(10), range(1, 11)) > 0.2
    assert mann_whitney_u_pvalue(range(10), range(10)) > 0.2
    assert mann_whitney_u_pvalue([3, 3], [3, 3]) == 1.0


def test_mann_whitney_ties_and_symmetry():
    # U=0, tie correction=24, variance=80/7; continuity correction subtracts 0.5.
    import math
    xs, ys = [1, 1, 2, 2], [3, 3, 4, 4]
    expected = math.erfc(7.5 / math.sqrt(160 / 7))
    assert mann_whitney_u_pvalue(xs, ys) == pytest.approx(expected)
    assert mann_whitney_u_pvalue(ys, xs) == pytest.approx(expected)


@pytest.mark.parametrize("xs,ys", [([], [1, 2]), ([1], [1, 2]), ([1, 2], [1]),
                                   ([1, float("nan")], [1, 2]),
                                   ([1, 2], [1, float("inf")])])
def test_mann_whitney_unavailable(xs, ys):
    assert mann_whitney_u_pvalue(xs, ys) is None


@pytest.mark.parametrize("alpha", [0, 1, -0.1, float("nan"), float("inf")])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha must be finite and in"):
        compare(receipt(), receipt(), alpha=alpha)


@pytest.mark.parametrize("significant", [False, True])
def test_significance_gating_preserves_legacy(significant):
    a, b = receipt(10), receipt(12)
    if significant:
        a["rows"][0]["samples_ms"] = [9.9, 10, 10.1] * 4
        b["rows"][0]["samples_ms"] = [11.9, 12, 12.1] * 4
    else:
        a["rows"][0]["samples_ms"] = [1, 5, 10, 15, 19]
        b["rows"][0]["samples_ms"] = [3, 7, 12, 17, 21]
    result = compare(a, b, alpha=0.05)
    assert result["verdict"] == ("FAIL" if significant else "PASS")
    assert (result["rows"][0]["p_value"] <= 0.05) == significant
    assert compare(a, b, alpha=None)["verdict"] == "FAIL"


def test_significance_only_gates_primary_metric_and_needs_samples():
    a, b = receipt(10, "real_time_ms"), receipt(12, "real_time_ms")
    a["rows"][0].update(samples_ms=[1, 5, 10, 15, 19])
    b["rows"][0].update(samples_ms=[3, 7, 12, 17, 21])
    a["rows"][0]["metrics"]["fps"] = 100
    b["rows"][0]["metrics"]["fps"] = 50
    rows = {r["metric"]: r for r in compare(a, b, alpha=0.05)["rows"]}
    assert rows["real_time_ms"]["status"] == "PASS"
    assert rows["fps"]["status"] == "FAIL"
    assert "p_value" not in rows["fps"]
    assert compare(receipt(10), receipt(12), alpha=0.05)["verdict"] == "FAIL"


def test_regressed_measurements_deduplicate_metrics():
    a, b = receipt(), receipt()
    a["rows"][0]["metrics"] = dict(real_time_ms=10,
                                   fps=100,
                                   items_per_second=100)
    b["rows"][0]["metrics"] = dict(real_time_ms=12, fps=80, items_per_second=80)
    result = compare(a, b)
    assert sum(r["status"] == "FAIL" for r in result["rows"]) == 3
    assert result["regressed_measurements"] == ["cpp_micro/model"]
    assert "Unique regressed measurements: 1" in markdown(result)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_google_repetition_samples_ms(count):
    samples = [
        dict(name="sample", real_time=i + 1, time_unit="us")
        for i in range(count)
    ]
    row = google_rows(dict(benchmarks=samples), "cpp_micro")[0]
    if count < 2:
        assert "samples_ms" not in row
    else:
        assert row["samples_ms"] == pytest.approx([
            (i + 1) / 1000 for i in range(count)
        ])


def test_alpha_forwarded_by_scorecard_and_cli(tmp_path):
    from scorecard import build_leaderboard
    a, b = receipt(10), receipt(12)
    a["rows"][0]["samples_ms"] = [1, 5, 10, 15, 19]
    b["rows"][0]["samples_ms"] = [3, 7, 12, 17, 21]
    assert build_leaderboard(a, [b], alpha=0.05)["verdict"] == "PASS"
    assert build_leaderboard(a, [b])["verdict"] == "FAIL"
    paths = [tmp_path / name for name in ("a.json", "b.json")]
    for path, data in zip(paths, (a, b)):
        path.write_text(json.dumps(data))
    for mode in ("--compare-only", "--leaderboard"):
        output = tmp_path / (mode[2:] + ".json")
        assert main([
            mode, *map(str, paths), "--alpha", "0.05", "--output",
            str(output)
        ]) == 0
        assert json.loads(output.read_text())["verdict"] == "PASS"


def test_protocol_missing_and_duplicate():
    a, b = receipt(), receipt()
    b["protocol"] = {"device": "vulkan"}
    assert compare(a, b)["verdict"] == "FAIL"
    b = receipt()
    b["rows"] = []
    assert compare(a, b)["verdict"] == "INCOMPLETE"
    b["rows"] = a["rows"] * 2
    assert compare(a, b)["verdict"] == "FAIL"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite(value):
    assert compare(receipt(), receipt(value))["verdict"] == "FAIL"


@pytest.mark.parametrize("threshold,noise", [(-1, 0), (1, -1),
                                             (float("nan"), 0)])
def test_invalid_tolerance(threshold, noise):
    with pytest.raises(ValueError):
        compare(receipt(), receipt(), threshold, noise)


def test_google_units_counters_errors():
    raw = dict(benchmarks=[
        dict(name="test",
             real_time=2000,
             cpu_time=1000,
             time_unit="us",
             inference_ms=1.5,
             error_occurred=True)
    ])
    row = google_rows(raw, "cpp_micro")[0]
    assert row["metrics"] == dict(real_time_ms=2,
                                  cpu_time_ms=1,
                                  inference_ms=1.5)
    assert row["status"] == "FAIL"
    assert row["raw"] == raw["benchmarks"][0]
    with pytest.raises(ValueError):
        google_rows({"benchmarks": []}, "cpp_micro")


def test_lossless_validation_adapter():
    owner = dict(results=[{
        "accuracy": {
            "checks": [1]
        },
        "delta": -2
    }],
                 verdict="FAIL",
                 failures=["accuracy"],
                 incomplete_reasons=["missing"],
                 interleaved_baseline_results=[1, 2])
    adapted = adapt_validation(owner)
    assert adapted["owner_report"] is owner
    assert adapted["rows"][0]["raw"] is owner["results"][0]
    assert adapted["verdict"] == "FAIL"


def test_runtime_identity(tmp_path):
    installed = tmp_path / "installed"
    native = tmp_path / "native/bin"
    installed.mkdir()
    native.mkdir(parents=True)
    for name in ("libAICore.so", "libggml-vulkan.so"):
        for folder in (installed, native):
            (folder / name).write_bytes(b"identical")
    assert verify_runtime_identity(installed, native.parent)
    (native / "libggml-vulkan.so").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        verify_runtime_identity(installed, native.parent)


def test_offline_compare_cli(tmp_path):
    for name in ("a", "b"):
        (tmp_path / (name + ".json")).write_text(json.dumps(receipt()))
    output = tmp_path / "diff.json"
    assert main([
        "--compare-only",
        str(tmp_path / "a.json"),
        str(tmp_path / "b.json"), "--output",
        str(output)
    ]) == 0
    assert output.with_suffix(".md").exists()
    assert json.loads(output.read_text())["geomean_speedup"] == 1


def test_strict_incomplete_cli(tmp_path):
    a, b = receipt(), receipt()
    b["rows"] = []
    for name, value in (("a", a), ("b", b)):
        (tmp_path / (name + ".json")).write_text(json.dumps(value))
    args = [
        "--compare-only",
        str(tmp_path / "a.json"),
        str(tmp_path / "b.json"), "--output",
        str(tmp_path / "diff.json")
    ]
    assert main(args) == 1
    assert main(args + ["--allow-incomplete"]) == 0
    assert main(args + ["--allow-incomplete", "--profile", "release"]) == 1


def test_gate_forwarding():
    spec = importlib.util.spec_from_file_location(
        "adapter", ROOT / "benchmarks/aicore/run_aicore_benchmarks.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    args = parser().parse_args([
        "--build", "/tmp/build", "--baseline-build", "/tmp/before", "--mode",
        "upgrade", "--output", "/tmp/out"
    ])
    forwarded = [
        "--reference", "a=b", "--scenarios", "native", "--clean-model-cache"
    ]
    command = adapter.gate_command(args, forwarded, Path("/tmp/raw"))
    assert command[-len(forwarded):] == forwarded
    assert "--full" in command and "--baseline-build" in command
    assert "validate_all.py" in command[1]


def test_python_micro_mock_schema():
    spec = importlib.util.spec_from_file_location(
        "python_bench", ROOT / "benchmarks/python/aicore_bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ai = SimpleNamespace(
        **{
            name: lambda: []
            for name in ("devices", "model_catalog", "sample_catalog",
                         "example_catalog", "tasks")
        })
    args = SimpleNamespace(lane="micro",
                           device="cpu",
                           threads=4,
                           repeats=2,
                           warmup_runs=1,
                           inference_runs=1,
                           tasks="all",
                           models="default")
    data = module.run(args, ai)
    assert data["schema"] == SCHEMA and data["verdict"] == "PASS"
    assert len(data["rows"]) == 5
    assert all(len(row["samples_ms"]) == 2 for row in data["rows"])


def test_selection_and_finalize():
    args = parser().parse_args(["--output", "/tmp/out", "--mode", "both"])
    assert selection(args) == ["cpp_micro", "python_micro"]
    args.lanes = "unknown"
    with pytest.raises(ValueError):
        selection(args)
    data = report({})
    assert finalize(data)["verdict"] == "INCOMPLETE"
    assert "Verdict" in markdown(data)


def test_error_row_and_invalid_metric_receipt(tmp_path):
    from schema import write_report
    broken = receipt(float("nan"))
    broken.update(failures=[], incomplete_reasons=[])
    assert finalize(broken)["verdict"] == "FAIL"
    output = tmp_path / "invalid.json"
    write_report(broken, output)
    assert json.loads(output.read_text())["verdict"] == "FAIL"
    broken = receipt()
    broken["rows"][0]["status"] = "FAIL"
    assert compare(receipt(), broken)["verdict"] == "FAIL"


def test_native_packaging_replay_preserves_original(tmp_path):
    import shutil
    from schema import digest
    patcher = shutil.which("patchelf")
    if sys.platform != "linux" or not patcher:
        pytest.skip("Linux packaging replay needs patchelf")
    installed, native = tmp_path / "installed", tmp_path / "build/bin"
    installed.mkdir()
    native.mkdir(parents=True)
    binary = native / "libAICore.so"
    shutil.copyfile("/bin/true", binary)
    subprocess.run([patcher, "--set-rpath", "/build/only",
                    str(binary)],
                   check=True)
    original = digest(binary)
    shutil.copyfile(binary, installed / binary.name)
    subprocess.run(
        [patcher, "--set-rpath", "$ORIGIN",
         str(installed / binary.name)],
        check=True)
    assert verify_runtime_identity(installed, native.parent)
    assert digest(binary) == original


def test_all_gate_options_forward_without_reinterpretation():
    spec = importlib.util.spec_from_file_location(
        "adapter", ROOT / "benchmarks/aicore/run_aicore_benchmarks.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    arguments = [
        "--tasks", "yolo", "--models", "*q8*", "--scenarios", "test", "--full",
        "--model-budget-mib", "100", "--repeats", "3", "--warmup-runs", "1",
        "--inference-runs", "2", "--threads", "4", "--jobs", "1", "--timeout",
        "60", "--assets", "/cache", "--offline", "--reference",
        "truth=/upstream", "--list", "--clean-probe-outputs",
        "--clean-model-cache"
    ]
    args, unknown = parser().parse_known_args(
        ["--build", "/tmp/build", "--output", "/tmp/out"] + arguments)
    command = adapter.gate_command(args, unknown, Path("/tmp/raw"))
    assert command[-len(arguments):] == arguments


@pytest.mark.parametrize("raw,normalized", [("pass", "PASS"), ("fail", "FAIL"),
                                            ("unstable", "FAIL"),
                                            ("skipped", "SKIP"),
                                            ("vram_skipped", "SKIP"),
                                            ("custom", "CUSTOM")])
def test_validation_identity_metrics_status(raw, normalized):
    owner = dict(results=[
        dict(key="yolo/model/cpu",
             task="yolo",
             model_id="m",
             status=raw,
             metrics=dict(inference_ms=3.5,
                          items_per_second=2,
                          accuracy=True,
                          detail="text")),
        dict(task="rmbg", model_id="m"), {}
    ],
                 accuracy_gates={"truth": "unchanged"},
                 interleaved_baseline_results=[dict(delta=-2)])
    adapted = adapt_validation(owner)
    row = adapted["rows"][0]
    assert row["id"] == "yolo/model/cpu"
    assert row["metrics"] == dict(inference_ms=3.5, items_per_second=2)
    assert row["status"] == normalized
    assert [r["id"] for r in adapted["rows"][1:]] == ["rmbg/m", "unknown/2"]
    assert row["raw"] is owner["results"][0]
    assert adapted["owner_report"] is owner
    data = report({})
    data["validation"] = adapted["owner_report"]
    data["rows"] = adapted["rows"]
    assert finalize(data)["verdict"] == ("FAIL" if normalized == "FAIL" else
                                         "INCOMPLETE")
    assert data["validation"] is owner


@pytest.mark.parametrize("after,exit_code", [(10, 0), (12, 1)])
def test_gate_compare_only_metrics(tmp_path, after, exit_code):
    for name, value in (("baseline", 10), ("candidate", after)):
        owner = dict(results=[
            dict(key="yolo/m/cpu",
                 status="pass",
                 metrics=dict(inference_ms=value))
        ],
                     verdict="PASS")
        adapted = adapt_validation(owner)
        data = report({"lanes": ["cpp_gate"]})
        data.update(rows=adapted["rows"], validation=adapted["owner_report"])
        (tmp_path / (name + ".json")).write_text(json.dumps(finalize(data)))
    output = tmp_path / "diff.json"
    assert main([
        "--compare-only",
        str(tmp_path / "baseline.json"),
        str(tmp_path / "candidate.json"), "--output",
        str(output)
    ]) == exit_code
    diff = json.loads(output.read_text())
    assert len(diff["rows"]) == 1
    assert diff["rows"][0]["id"] == "yolo/m/cpu/inference_ms"
    assert diff["rows"][0]["after"] == after
    assert "inference_ms" in output.with_suffix(".md").read_text()
    assert not diff["incomplete_reasons"]


def test_failed_run_never_downgraded_by_incomplete_comparison(
        tmp_path, monkeypatch):
    import runner
    baseline = tmp_path / "baseline.json"
    before = receipt()
    before["protocol"]["lanes"] = ["cpp_micro"]
    baseline.write_text(json.dumps(before))
    failed = receipt()
    failed["protocol"]["lanes"] = ["cpp_micro", "cpp_gate"]
    failed.update(
        rows=[dict(id="gate", lane="cpp_gate", status="FAIL", metrics={})],
        verdict="FAIL",
        failures=["existing failure"],
        incomplete_reasons=[])
    monkeypatch.setattr(runner, "run", lambda *args: failed)
    output = tmp_path / "out.json"
    assert main([
        "--baseline",
        str(baseline), "--output",
        str(output), "--allow-incomplete", "--lanes", "cpp_micro,cpp_gate"
    ]) == 1
    data = json.loads(output.read_text())
    assert data["verdict"] == "FAIL"
    assert data["comparison"]["verdict"] == "FAIL"
    assert "existing failure" in data["failures"]
    assert any(
        reason.startswith("Comparison: Missing row")
        for reason in data["incomplete_reasons"])


def test_fold_comparison_strict_precedence():
    from runner import fold_comparison
    data = dict(verdict="FAIL",
                failures=["existing failure"],
                incomplete_reasons=[])
    fold_comparison(
        data,
        dict(verdict="INCOMPLETE",
             failures=[],
             incomplete_reasons=["missing metric"]))
    assert data["verdict"] == "FAIL"
    assert data["failures"] == ["existing failure"]
    assert data["incomplete_reasons"] == ["Comparison: missing metric"]
    fold_comparison(
        data,
        dict(verdict="FAIL", failures=["regression"], incomplete_reasons=[]))
    assert data["failures"] == ["existing failure", "Comparison: regression"]


def test_baseline_flags_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as error:
        main([
            "--baseline", "before.json", "--baseline-build", "before",
            "--output", "out.json"
        ])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_metadata_missing_bin(tmp_path):
    from schema import metadata, runtime_hashes
    assert runtime_hashes(tmp_path / "bin") == {}
    assert metadata(tmp_path)["runtime_sha256"] == {}


def test_metadata_multiconfig_fallback(tmp_path, monkeypatch):
    from schema import digest, metadata
    monkeypatch.setenv("AICORE_BUILD_CONFIG", "Debug")
    for folder, content in (("bin", b"flat"), ("bin/Release", b"release"),
                            ("bin/Debug", b"debug")):
        path = tmp_path / folder / "AICore.dll"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for folder in ("bin/Debug", "bin/Release", "bin"):
        path = tmp_path / folder / "AICore.dll"
        assert metadata(tmp_path)["runtime_sha256"] == {
            "AICore.dll": digest(path)
        }
        path.unlink()
    assert metadata(tmp_path)["runtime_sha256"] == {}


@pytest.mark.parametrize("baseline_kind", ["--baseline", "--baseline-build"])
def test_mixed_lanes_compare_non_gate(tmp_path, monkeypatch, baseline_kind):
    import copy
    import runner
    baseline = receipt(10)
    baseline.update(failures=[], incomplete_reasons=[])
    baseline["protocol"]["lanes"] = ["cpp_micro"]
    candidate = copy.deepcopy(baseline)
    candidate["protocol"]["lanes"].append("cpp_gate")
    candidate["rows"][0]["metrics"]["inference_ms"] = 12
    candidate["rows"].append(
        dict(id="gate",
             lane="cpp_gate",
             status="PASS",
             metrics={"inference_ms": 20}))
    candidate["validation"] = {
        "interleaved_baseline_results": ["owned by gate"]
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline))
    calls = []

    def run(args, passthrough):
        calls.append(args)
        return candidate if len(calls) == 1 else baseline

    monkeypatch.setattr(runner, "run", run)
    output = tmp_path / "mixed.json"
    assert main([
        "--lanes", "cpp_micro,cpp_gate", baseline_kind,
        str(baseline_path), "--output",
        str(output)
    ]) == 1
    data = json.loads(output.read_text())
    assert data["verdict"] == "FAIL"
    assert len(data["comparison"]["rows"]) == 1
    assert data["comparison"]["rows"][0]["lane"] == "cpp_micro"
    assert data["comparison"]["failures"] == ["Regression: model/inference_ms"]
    assert data["validation"] == candidate["validation"]
    if baseline_kind == "--baseline-build":
        assert calls[1].lanes == "cpp_micro"
        assert calls[1].baseline_build is None
        assert calls[1].build == baseline_path


def test_gate_receives_verbatim_owner_baseline(tmp_path, monkeypatch):
    import runner
    owner = dict(
        results=[dict(key="m", status="pass", metrics={"inference_ms": 1})],
        verdict="PASS",
        interleaved_baseline_results=[{
            "delta": 0
        }])
    baseline = tmp_path / "before.json"
    baseline.write_text(json.dumps(dict(schema=SCHEMA, validation=owner)))
    calls = []

    def execute(command, *unused, **kwargs):
        calls.append(command)
        forwarded = Path(command[command.index("--baseline") + 1])
        assert json.loads(forwarded.read_text()) == owner
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(owner))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    output = tmp_path / "out.json"
    assert main([
        "--mode", "gate", "--build",
        str(tmp_path / "build"), "--baseline",
        str(baseline), "--output",
        str(output)
    ]) == 0
    assert len(calls) == 1
    assert json.loads(output.read_text())["validation"] == owner


@pytest.mark.parametrize("suite,lanes",
                         [("cvviewer", ["cvviewer_micro"]),
                          ("all", ["cpp_micro", "cpp_gate", "cvviewer_micro"]),
                          ("aicore", ["cpp_micro", "cpp_gate"])])
def test_ab_lane_selection(suite, lanes):
    args = parser().parse_args(
        ["--suite", suite, "--mode", "ab", "--output", "out"])
    assert selection(args) == lanes


def boundary_checker():
    spec = importlib.util.spec_from_file_location(
        "benchmark_boundaries",
        ROOT / "benchmarks/contracts/check_benchmark_boundaries.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repository_benchmark_boundaries():
    assert boundary_checker().check(ROOT) == []


@pytest.mark.parametrize("name", [
    "bench_latency.cpp",
    "latency_perf.cpp",
    "test_latency_performance.cpp",
    "probe_backend_acceptance.cpp",
    "probe_backend_ab.py",
    "run_speed_matrix.py",
    "run_speed_ab.py",
    "validate_all.py",
    "validation_manifest.json",
    "run_yolo_model_matrix.py",
    "bench_compare.py",
])
def test_boundary_rejects_misplaced_files(tmp_path, name):
    path = tmp_path / "core/AICore/tests" / name
    path.parent.mkdir(parents=True)
    path.touch()
    assert boundary_checker().check(tmp_path)


@pytest.mark.parametrize("source", [
    "add_executable(bench_latency latency.cpp)",
    "add_custom_target(aicore-validate-all COMMAND python3 validate_all.py)",
    "add_custom_target(aicore-yolo-model-matrix COMMAND python3 matrix.py)",
    '#include <benchmark/benchmark.h>',
])
def test_boundary_rejects_production_dependencies(tmp_path, source):
    path = tmp_path / "core/AICore/CMakeLists.txt"
    path.parent.mkdir(parents=True)
    path.write_text(source)
    assert boundary_checker().check(tmp_path)


@pytest.mark.parametrize("include", [
    '"ggml.h"', '<QImage>', '"src/tasks/model.hpp"', '"private.hpp"',
    '<aicore/private.hpp>', '<ggml.h>', '<cuda.h>', '<opencv.hpp>'
])
def test_boundary_rejects_private_micro_headers(tmp_path, include):
    path = tmp_path / "benchmarks/aicore/runtime/Micro.cpp"
    path.parent.mkdir(parents=True)
    path.write_text(
        f'#include {include}\nnamespace cloudViewer::benchmarks::aicore {{}}\n')
    assert any(
        "non-public" in issue for issue in boundary_checker().check(tmp_path))


def test_boundary_namespace_and_manifest_references(tmp_path):
    checker = boundary_checker()
    path = tmp_path / "benchmarks/aicore/inference/Micro.cpp"
    path.parent.mkdir(parents=True)
    path.write_text('#include "aicore/yolo_capi.h"\nvoid benchmark() {}')
    assert any("namespace" in issue for issue in checker.check(tmp_path))
    path.write_text(
        '#include "aicore/yolo_capi.h"\nnamespace cloudViewer { namespace benchmarks { namespace aicore {}}}'
    )
    manifest = tmp_path / "benchmarks/aicore/gates/validation_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"args": ["{repo}/missing.py"]}))
    assert any("broken repository reference" in issue
               for issue in checker.check(tmp_path))
    (tmp_path / "missing.py").touch()
    assert checker.check(tmp_path) == []


def test_simple_benchmark_fixture():
    spec = importlib.util.spec_from_file_location(
        "shared_python_benchmark",
        ROOT / "benchmarks/python/cloudViewer_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fixture = module.SimpleBenchmarkFixture(rounds=3)
    assert fixture(lambda value: value + 1, 4) == 5
    assert len(fixture.samples) == 3
    assert fixture.stats["mean"] >= 0
    assert fixture.pedantic(lambda: "result",
                            rounds=2,
                            iterations=3,
                            warmup_rounds=1) == "result"
    assert len(fixture.samples) == 2
    with pytest.raises(ValueError):
        module.SimpleBenchmarkFixture(0)


def test_upgrade_uses_shared_benchmark_runtime_layout(tmp_path, monkeypatch):
    import os
    spec = importlib.util.spec_from_file_location(
        "benchmark_upgrade_contract",
        ROOT / "benchmarks/aicore/gates/ggml_upgrade_verify.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setenv("AICORE_BUILD_CONFIG", "Debug")
    tool = tmp_path / "bin/benchmarks/Debug/bench_yolo_capi_performance"
    tool.parent.mkdir(parents=True)
    tool.write_text("fixture")
    tool.chmod(0o755)
    assert module.find_binary(tmp_path, tool.name) == tool.resolve()
    assert module.find_binary(tmp_path, "absent") is None
    args = SimpleNamespace(qt_lib="")
    assert str(tool.parent) in module.build_loader_path(tmp_path,
                                                        args).split(os.pathsep)


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def upgrade():
    return load_module("upgrade_audit",
                       "benchmarks/aicore/gates/ggml_upgrade_verify.py")


@pytest.fixture
def python_bench():
    return load_module("python_audit", "benchmarks/python/aicore_bench.py")


@pytest.mark.parametrize("metric", [
    "json0/max_diff", "cer", "wer", "mae", "rmse", "elapsed_s", "wall_s", "s",
    "ms", "peak_mb", "x_excess"
])
def test_exact_and_nested_lower(metric):
    assert direction(metric) == -1


@pytest.mark.parametrize("metric", [
    "json0/argmax_match", "ssim", "iou", "cosine", "psnr", "teds", "f1",
    "accuracy", "score", "ips", "x_ssim", "x_agreement", "x_jaccard"
])
def test_exact_and_nested_higher(metric):
    assert direction(metric) == 1


@pytest.mark.parametrize(
    "metric",
    ["success", "errors", "times", "ceremony", "diffusion", "unknown"])
def test_direction_does_not_match_words(metric):
    assert direction(metric) == 0


@pytest.mark.parametrize("metric",
                         ["mean_ms", "p50_ms", "e2e_ms", "json0/p50_ms"])
def test_one_primary_speedup_per_row(metric):
    a, b = receipt(20, metric), receipt(10, metric)
    a["rows"][0]["metrics"]["cpu_time_ms"] = 1000
    b["rows"][0]["metrics"]["cpu_time_ms"] = 1
    assert compare(a, b)["geomean_speedup"] == 2
    a["rows"][0]["metrics"]["real_time_ms"] = 30
    b["rows"][0]["metrics"]["real_time_ms"] = 10
    assert compare(a, b)["geomean_speedup"] == pytest.approx(3)


@pytest.mark.parametrize("aggregate", ["median", "mean"])
def test_google_repetitions(aggregate):
    samples = [
        dict(name="BM/test",
             run_name="BM/test",
             real_time=value,
             time_unit="ms",
             repetition_index=i) for i, value in enumerate((9, 10, 11))
    ]
    samples += [
        dict(name="BM/test_" + aggregate,
             run_type="aggregate",
             aggregate_name=aggregate,
             real_time=10,
             time_unit="ms"),
        dict(name="BM/test_stddev",
             run_type="aggregate",
             aggregate_name="stddev",
             real_time=1,
             time_unit="ms")
    ]
    rows = google_rows(dict(benchmarks=samples), "cpp_micro")
    assert len(rows) == 1 and rows[0]["id"] == "BM/test"
    assert len(rows[0]["raw"]["repetitions"]) == 5
    assert rows[0]["metrics"]["real_time_ms"] == 10
    a = receipt()
    a["rows"] = rows
    assert compare(a, a)["verdict"] == "PASS"
    samples.append(
        dict(name="BM/test_median",
             run_name="BM/test",
             run_type="aggregate",
             aggregate_name="median",
             real_time=8,
             time_unit="ms"))
    assert google_rows(dict(benchmarks=samples),
                       "cpp_micro")[0]["metrics"]["real_time_ms"] == 8


def test_runtime_case_and_all_configurations(tmp_path, monkeypatch):
    from schema import runtime_hashes, metadata
    for config in ("RelWithDebInfo", "Debug", "MinSizeRel", "Custom"):
        folder = tmp_path / config / "bin" / config
        folder.mkdir(parents=True)
        (folder / "AICore.DLL").write_bytes(b"runtime")
        (folder / "ggml.DLL").write_bytes(b"backend")
        monkeypatch.setenv("AICORE_BUILD_CONFIG", config)
        assert len(runtime_hashes(folder)) == 2
        assert len(metadata(tmp_path / config)["runtime_sha256"]) == 2


@pytest.mark.parametrize("mode,lanes",
                         [("python", ["cvviewer_python"]),
                          ("both", ["cvviewer_micro", "cvviewer_python"]),
                          ("ab", ["cvviewer_micro"])])
def test_cvviewer_python_selection(mode, lanes):
    args = parser().parse_args(
        ["--suite", "cvviewer", "--mode", mode, "--output", "out.json"])
    assert selection(args) == lanes


@pytest.mark.parametrize("lane",
                         ["python_micro", "python_models", "cvviewer_python"])
def test_installed_wheel_baseline_build_rejected(lane):
    args = parser().parse_args([
        "--suite", "all", "--lanes", lane, "--baseline-build", "before",
        "--output", "out.json"
    ])
    with pytest.raises(ValueError, match="cannot switch an installed wheel"):
        selection(args)


def test_broken_baseline_projection():
    from runner import comparison_view
    for verdict in ("FAIL", "INCOMPLETE"):
        data = receipt()
        data.update(verdict=verdict, failures=[], incomplete_reasons=[])
        assert comparison_view(data, ["cpp_micro"])["verdict"] == verdict
    data["failures"] = ["broken baseline"]
    assert comparison_view(data,
                           ["cpp_micro"])["failures"] == ["broken baseline"]
    data.update(verdict="FAIL",
                failures=[],
                incomplete_reasons=["missing lane"])
    assert comparison_view(data, ["cpp_micro"])["verdict"] == "FAIL"


def test_missing_catalog_and_option(tmp_path):
    from runner import catalog_entry, option_value
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    (folder / "catalog-.json").write_text("[]")
    with pytest.raises(ValueError, match="Benchmark 'missing' not found"):
        catalog_entry(tmp_path, "missing")
    for tokens in (["--threads"], ["--models", "--offline"]):
        with pytest.raises(ValueError, match="Missing value"):
            option_value(tokens, 0)


@pytest.fixture
def model_args():
    return SimpleNamespace(lane="models",
                           device="cpu",
                           threads=4,
                           repeats=2,
                           warmup_runs=1,
                           inference_runs=2,
                           tasks="all",
                           models="default",
                           data_root=None,
                           offline=False,
                           native_build=None)


def mock_models(monkeypatch, status="ok", inference=1):
    from unittest.mock import Mock
    module = SimpleNamespace(_selection=lambda *args: ([dict(id="recipe")], []))
    monkeypatch.setitem(sys.modules, "cloudViewer._aicore_examples", module)
    return SimpleNamespace(
        prepare_examples=Mock(),
        run_recipe=Mock(return_value=dict(status=status,
                                          timings=dict(load_ms=0,
                                                       inference_ms=inference,
                                                       total_ms=inference))))


def test_python_model_receipts(python_bench, model_args, monkeypatch):
    ai = mock_models(monkeypatch, inference=0)
    model_args.tasks = "yolo,rmbg"
    model_args.models = "one,two"
    data = python_bench.run(model_args, ai)
    assert data["verdict"] == "PASS" and data["rows"][0]["metrics"]["fps"] == 0
    assert ai.run_recipe.call_count == 5
    ai.prepare_examples.side_effect = RuntimeError("download failed")
    assert "download failed" in python_bench.run(model_args, ai)["failures"][0]
    ai.prepare_examples.side_effect = None
    ai.run_recipe.return_value["status"] = "error"
    assert python_bench.run(model_args, ai)["verdict"] == "FAIL"
    model_args.offline = True
    assert python_bench.run(model_args, ai)["verdict"] == "INCOMPLETE"
    with pytest.raises(ValueError, match="at least one sample"):
        python_bench.summary([])


def test_python_cli_models_failure(python_bench, model_args, monkeypatch,
                                   tmp_path):
    ai = mock_models(monkeypatch)
    ai.prepare_examples.side_effect = RuntimeError("prepare failed")
    cv = SimpleNamespace(__file__=str(tmp_path / "cloudViewer/__init__.py"),
                         _build_config={"AICore_ENABLED": True},
                         aicore=ai)
    monkeypatch.setattr(python_bench.importlib, "import_module",
                        lambda name: cv)
    monkeypatch.setattr(sys, "argv", [
        "aicore_bench.py", "--lane", "models", "--output",
        str(tmp_path / "receipt.json")
    ])
    assert python_bench.main() == 1
    assert json.loads(
        (tmp_path / "receipt.json").read_text())["verdict"] == "FAIL"
    assert (tmp_path / "receipt.md").exists()
    cv._build_config = {}
    with pytest.raises(ValueError, match="enable AICore"):
        python_bench.run(model_args)
    cv._build_config = {"AICore_ENABLED": True}
    model_args.native_build = tmp_path
    monkeypatch.setattr(python_bench, "verify_runtime_identity",
                        lambda *args: None)
    assert python_bench.run(model_args)["verdict"] == "FAIL"
    monkeypatch.setattr(
        sys, "argv",
        ["aicore_bench.py", "--threads", "0", "--output", "unused"])
    with pytest.raises(SystemExit):
        python_bench.main()


def test_upgrade_parsers(upgrade):
    row = dict(suite="yolo",
               file="one",
               task="detect",
               graph_ms={"mean": 2},
               e2e_ms={"mean": 3})
    assert upgrade.parse_yolo_json('noise\n{"suite"broken\n' +
                                   json.dumps(row)) == {
                                       "one:detect/graph_ms": 2,
                                       "one:detect/e2e_ms": 3
                                   }
    row = dict(runs=3,
               cpu={
                   "load": {
                       "median_ms": 2
                   },
                   "peak_vram_mib": 4
               },
               mask_iou=.99,
               gates_passed=True)
    assert upgrade.parse_sam3_json(json.dumps(row))["cpu/load_ms"] == 2
    assert upgrade.parse_sam3_json('{"runs"bad') == {}
    assert upgrade.parse_rfdetr_text(
        "  forward (A+topK+B): 2.1\n  detect-total : 3") == {
            "forward_A+topK+B_ms": 2.1,
            "detect-total_ms": 3
        }
    assert upgrade.parse_parity_text(
        "relative MAE 1e-3 (limit 0.1)\nrelative MAE 0.02 (limit 0.1)") == {
            "worst_rel_mae": .02
        }
    assert upgrade.parse_parity_text("no metrics") == {}
    assert upgrade.median_metrics([]) == {}
    assert upgrade.median_metrics([{"ms": 2}]) == {"ms": 2}
    assert upgrade.median_metrics([{
        "ms": 2
    }, {
        "ms": 4,
        "other": 5
    }]) == {
        "ms": 3,
        "other": 5
    }


@pytest.mark.parametrize("status", ["ok", "fail", "skipped"])
def test_upgrade_merge(upgrade, status):
    result = upgrade.ProbeResult("x",
                                 status, {"ms": 2},
                                 note="detail",
                                 duration_s=1)
    merged = upgrade.merge_results("x", [result, result])
    assert merged.status == status and merged.metrics == {
        "ms": 2
    } and merged.duration_s == 2


def test_upgrade_comparison(upgrade):
    R = upgrade.ProbeResult
    for status in ("skipped", "fail"):
        assert upgrade.compare(R("x", "ok"), R("x", status), 5)[0] == status
    assert upgrade.compare(R("x", "fail"), R("x", "ok"), 5)[0] == "no-baseline"
    a = R("x", "ok",
          dict(mask_iou=.99, gates_passed=1, time_ms=10, zero=0, faster=20))
    b = R(
        "x", "ok",
        dict(mask_iou=.97, gates_passed=0, time_ms=12, zero=1, faster=10,
             new=4))
    assert upgrade.compare(a, b, 5)[0] == "regression"
    assert upgrade.ABSOLUTE_GATES["mask_iou"] == .98
    a.metrics = {"mask_iou": .99}
    b.metrics = {"mask_iou": .99}
    assert upgrade.compare(a, b, 5)[0] == "ok"
    pct, missing = upgrade.coverage({
        name: R(name, "ok") for name, *_ in upgrade.PROBES
    })
    assert pct > 50 and len(missing) < len(upgrade.COVERAGE_UNIVERSE)


@pytest.fixture
def upgrade_args(tmp_path):
    return SimpleNamespace(repo=ROOT,
                           device="cpu",
                           qt_lib="",
                           timeout=1,
                           iters=2)


def test_upgrade_loader_and_environment(upgrade, upgrade_args, monkeypatch,
                                        tmp_path):
    env = upgrade.probe_env(upgrade_args, {"EXTRA": "yes"})
    assert env["EXTRA"] == "yes" and env["AICORE_TEST_DEVICE"]
    monkeypatch.setattr(upgrade, "configured_qt_library_dir",
                        lambda build: tmp_path)
    assert str(tmp_path) in upgrade.build_loader_path(tmp_path, upgrade_args)
    monkeypatch.setattr(upgrade, "configured_qt_library_dir",
                        lambda build: None)
    monkeypatch.setattr(upgrade, "embedded_qt_library_dir",
                        lambda build: tmp_path)
    assert str(tmp_path) in upgrade.build_loader_path(tmp_path, upgrade_args)
    monkeypatch.setattr(upgrade.sys, "platform", "darwin")
    assert upgrade.loader_variable() == "DYLD_LIBRARY_PATH"
    monkeypatch.setattr(upgrade.os, "name", "nt")
    assert upgrade.loader_variable() == "PATH"


@pytest.mark.parametrize("name,family", [
    (name, family)
    for name, family, *_ in [("yolo_cpu",
                              "yolo-json"), ("yolo_vulkan", "yolo-json"),
                             ("rfdetr_vulkan",
                              "rfdetr-text"), ("aliked_parity_q8", "exit-code"),
                             ("sam3_acceptance",
                              "sam3-json"), ("depth_parity", "parity-text")]
])
def test_upgrade_probe_dispatch(upgrade, upgrade_args, monkeypatch, tmp_path,
                                name, family):
    binary = tmp_path / "probe"
    monkeypatch.setattr(upgrade, "find_binary", lambda *args: binary)
    monkeypatch.setenv("AICORE_TEST_SAM3_GGUF", "model")
    monkeypatch.setenv("AICORE_TEST_SAM3_IMAGE", "image")
    commands = []

    def run(command, env, timeout):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(upgrade, "run", run)
    result = upgrade.run_probe(name, family, "binary", [], tmp_path,
                               upgrade_args)
    assert result.status == ("ok" if family == "exit-code" else "skipped")
    if name == "aliked_parity_q8":
        assert commands[0][1].endswith("aliked-n16rot-q8_0.gguf")
        assert commands[0][-2:] == ["1024", "1024"]
    monkeypatch.setattr(upgrade, "find_binary", lambda *args: None)
    assert upgrade.run_probe(name, family, "missing", [], tmp_path,
                             upgrade_args).status == "skipped"


@pytest.mark.parametrize("code,stdout", [
    (77, ""), (1, ""), (1, "crash"),
    (1,
     '{"suite":"yolo","file":"f","task":"t","graph_ms":{"mean":1},"e2e_ms":{"mean":2}}'
    ),
    (0,
     '{"suite":"yolo","file":"f","task":"t","graph_ms":{"mean":1},"e2e_ms":{"mean":2}}'
    )
])
def test_upgrade_probe_outcomes(upgrade, upgrade_args, monkeypatch, tmp_path,
                                code, stdout):
    monkeypatch.setattr(upgrade, "find_binary",
                        lambda *args: tmp_path / "binary")
    monkeypatch.setattr(
        upgrade, "run", lambda *args: SimpleNamespace(
            returncode=code, stdout=stdout, stderr=""))
    result = upgrade.run_probe("yolo_cpu", "yolo-json", "binary", [], tmp_path,
                               upgrade_args)
    assert result.status == ("skipped"
                             if code == 77 else "fail" if code else "ok")


def test_upgrade_timeout_and_missing_sam_assets(upgrade, upgrade_args,
                                                monkeypatch, tmp_path):
    monkeypatch.setattr(upgrade, "find_binary",
                        lambda *args: tmp_path / "binary")
    monkeypatch.delenv("AICORE_TEST_SAM3_GGUF", raising=False)
    assert upgrade.run_probe("sam3_acceptance", "sam3-json", "binary", [],
                             tmp_path, upgrade_args).status == "skipped"

    def timeout(*args):
        raise subprocess.TimeoutExpired("probe", 1)

    monkeypatch.setattr(upgrade, "run", timeout)
    assert upgrade.run_probe("x", "exit-code", "binary", [], tmp_path,
                             upgrade_args).status == "fail"


@pytest.mark.parametrize("failed", [False, True])
def test_upgrade_cli(upgrade, monkeypatch, tmp_path, failed):
    monkeypatch.setattr(sys, "argv", [
        "upgrade", "--baseline", "before", "--candidate", "after", "--only",
        "yolo_cpu", "--report",
        str(tmp_path / "report.md")
    ])
    monkeypatch.setattr(
        upgrade, "run_probe", lambda name, *args: upgrade.ProbeResult(
            name, "fail" if failed else "ok", {"time_ms": 1}))
    assert upgrade.main() == int(failed)
    assert (tmp_path / "report.md").exists()


@pytest.mark.parametrize("lane", [
    "cpp_micro", "cvviewer_micro", "python_micro", "python_models",
    "cvviewer_python"
])
def test_runner_executes_real_lane_protocol(tmp_path, monkeypatch, lane):
    import runner
    import os
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    for relative in ("bin/Debug", "qt", "cuda"):
        (tmp_path / relative).mkdir(parents=True)
    (folder / "runtime-Debug.json").write_text(
        json.dumps(
            dict(AICORE_QT_LIBRARY_DIR=str(tmp_path / "qt"),
                 AICORE_CUDA_LIBRARY_DIR=str(tmp_path / "cuda"))))
    (folder / "catalog-Debug.json").write_text(
        json.dumps([
            dict(name=name,
                 suite="aicore" if name == "aicore_cpp_micro" else "cvviewer",
                 kind="micro",
                 command=[name],
                 working_directory=str(tmp_path))
            for name in ("aicore_cpp_micro", "cvviewer_micro")
        ]))
    monkeypatch.delenv("AICORE_BUILD_CONFIG", raising=False)
    calls = []

    def execute(command, log, env=None, cwd=None, timeout=None):
        calls.append((command, env, cwd))
        if "--benchmark_list_tests=true" in command:
            Path(log).write_text("native/CPU\nnative/CUDA\n")
            return 0
        if "--benchmark_out_format=json" in command:
            path = next(
                token.split("=", 1)[1]
                for token in command
                if token.startswith("--benchmark_out="))
            payload = dict(context=dict(aicore_abi="1",
                                        device="cpu",
                                        threads="4",
                                        image="synthetic"),
                           benchmarks=[dict(name="native", real_time=10)])
        else:
            path = command[command.index("--output") + 1]
            payload = receipt()
            payload.update(failures=[], incomplete_reasons=[])
            payload["rows"][0]["lane"] = lane
        Path(path).write_text(json.dumps(payload))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "all", "--lanes", lane, "--build",
        str(tmp_path), "--isolated-python", "--verify-runtime-identity",
        "--output",
        str(tmp_path / "out.json")
    ])
    data = runner.run(args, [
        "--threads", "4", "--threads=4", "--models=one", "--tasks", "yolo",
        "--offline"
    ])
    assert data["verdict"] == "PASS"
    paths = calls[0][1]["LD_LIBRARY_PATH"].split(os.pathsep)
    assert paths[:4] == [
        str(tmp_path / "bin/Debug"),
        str(tmp_path / "bin"),
        str(tmp_path / "qt"),
        str(tmp_path / "cuda")
    ]
    if lane == "cpp_micro":
        assert "--aicore-threads=4" in calls[0][0]
        assert data["protocol"]["native_context"][lane]["device"] == "cpu"


@pytest.mark.parametrize("mutation", ["unchanged", "replace", "remove", "add"])
def test_runner_external_runtime_identity(tmp_path, monkeypatch, mutation):
    import runner
    from schema import digest
    build = tmp_path / "build"
    external = tmp_path / "external"
    external.mkdir()
    runtime = external / "libAICore.so"
    runtime.write_bytes(b"before")
    before = digest(runtime)
    (build / "benchmarks").mkdir(parents=True)
    (build / "benchmarks/runtime-Release.json").write_text(
        json.dumps(dict(BENCHMARK_EXTRA_LIB_DIRS=str(external))))
    monkeypatch.delenv("AICORE_BUILD_CONFIG", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    def execute_lane(args, passthrough, lane, raw, log, env, data, timeout):
        assert data["metadata"]["runtime_sha256"] == {"libAICore.so": before}
        if mutation == "replace":
            runtime.write_bytes(b"after")
        elif mutation == "remove":
            runtime.unlink()
        elif mutation == "add":
            (external / "libggml.so").write_bytes(b"backend")
        data["rows"] = receipt()["rows"]
        return 0, None

    monkeypatch.setattr(runner, "_run_cpp_micro_lane", execute_lane)
    args = parser().parse_args(
        ["--build",
         str(build), "--output",
         str(tmp_path / "out.json")])
    data = runner.run(args, [])
    assert data["verdict"] == ("PASS" if mutation == "unchanged" else "FAIL")
    assert data["metadata"]["runtime_sha256"] == {"libAICore.so": before}
    if mutation != "unchanged":
        assert "AICore/ggml runtime changed during execution" in data[
            "failures"]
        assert "runtime_sha256_after" in data["metadata"]


def test_runtime_search_order(tmp_path):
    import runner
    from schema import digest
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "AICore.dll").write_text(name)
    paths = os.pathsep.join(
        str(tmp_path / name) for name in ("first", "second"))
    env = dict(PATH=paths, LD_LIBRARY_PATH=paths, DYLD_LIBRARY_PATH=paths)
    assert runner._runtime_hashes(env) == {
        "AICore.dll": digest(tmp_path / "first/AICore.dll")
    }


@pytest.mark.parametrize("lane,options", [("cpp_micro", ["--threads"]),
                                          ("python_models", ["--tasks"])])
def test_runner_trailing_options_are_reported(tmp_path, monkeypatch, lane,
                                              options):
    import runner
    monkeypatch.setattr(runner, "catalog_micro_lanes",
                        lambda *args: {"cpp_micro": [dict(command=["binary"])]})
    args = parser().parse_args([
        "--lanes", lane, "--build",
        str(tmp_path), "--output",
        str(tmp_path / "out.json")
    ])
    data = runner.run(args, options)
    assert data["verdict"] == "FAIL"
    assert "Missing value" in data["failures"][0]


@pytest.mark.parametrize("verdict,status,listing", [("PASS", 0, False),
                                                    ("FAIL", 1, False),
                                                    ("INCOMPLETE", 1, False),
                                                    ("PASS", 0, True)])
def test_runner_gate_owner_outcomes(tmp_path, monkeypatch, verdict, status,
                                    listing):
    import runner

    def execute(command, log, env=None, cwd=None, timeout=None):
        Path(log).write_text("owner list")
        path = command[command.index("--output") + 1]
        Path(path).write_text(
            json.dumps(
                dict(verdict=verdict,
                     results=[
                         dict(key="task/model",
                              status="pass",
                              metrics={"inference_ms": 1})
                     ])))
        return status

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--mode", "gate", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "out.json")
    ])
    data = runner.run(args, ["--list"] if listing else [])
    assert data["verdict"] == ("INCOMPLETE" if listing else verdict)
    if listing:
        assert data["listing"] == "owner list"


@pytest.mark.parametrize("lane", ["python_micro", "cvviewer_python"])
def test_runner_child_failure_and_incomplete(tmp_path, monkeypatch, lane):
    import runner

    def execute(command, log, env=None, cwd=None, timeout=None):
        child = receipt()
        child.update(verdict="INCOMPLETE",
                     failures=[],
                     incomplete_reasons=["missing assets"])
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(child))
        return 1

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "all", "--lanes", lane, "--output",
        str(tmp_path / "out.json")
    ])
    assert runner.run(args, [])["verdict"] == "INCOMPLETE"
    args.verify_runtime_identity = True
    with pytest.raises(ValueError, match="requires --build"):
        runner.run(args, [])


def test_runner_selection_guards_and_execute(tmp_path):
    import runner
    assert runner.execute([sys.executable, "-c", "print('receipt')"],
                          tmp_path / "command.log") == 0
    assert (tmp_path / "command.log").read_text().strip() == "receipt"
    for suite, lane in (("aicore", "cvviewer_python"), ("cvviewer",
                                                        "cpp_micro")):
        args = parser().parse_args(
            ["--suite", suite, "--lanes", lane, "--output", "out"])
        with pytest.raises(ValueError, match="does not belong"):
            selection(args)
    args = parser().parse_args(["--mode", "cpp", "--output", "out"])
    assert selection(args) == ["cpp_micro", "cpp_gate"]
    args = parser().parse_args(["--mode", "python", "--output", "out"])
    # Python mode includes the persistent hot-session lane.
    assert selection(args) == [
        "python_micro", "python_session", "python_models"
    ]


def test_shared_python_utilities(monkeypatch):
    import cloudViewer_benchmark as shared
    ai = SimpleNamespace(devices=lambda: ["cpu"])
    monkeypatch.setitem(sys.modules, "cloudViewer", SimpleNamespace(aicore=ai))
    assert shared.list_aicore_devices() == ["cpu"]
    module = SimpleNamespace(list_devices=lambda: ["cpu"],
                             list_float_dtypes=lambda: ["float"],
                             list_non_bool_dtypes=lambda: ["int"],
                             list_tensor_sizes=lambda: [10],
                             to_numpy_dtype=lambda dtype: dtype)
    original = shared.core_utilities
    monkeypatch.setattr(
        shared.importlib.util, "spec_from_file_location",
        lambda *args: SimpleNamespace(loader=SimpleNamespace(exec_module=lambda
                                                             module: None)))
    monkeypatch.setattr(shared.importlib.util, "module_from_spec",
                        lambda spec: module)
    assert original() is module
    monkeypatch.setattr(shared, "core_utilities", lambda: module)
    assert shared.list_devices() == ["cpu"]
    assert shared.list_float_dtypes() == ["float"]
    assert shared.list_non_bool_dtypes() == ["int"]
    assert shared.list_tensor_sizes() == [10]
    assert shared.to_numpy_dtype("float") == "float"
    fixture = shared.SimpleBenchmarkFixture()
    assert fixture.pedantic(lambda: 3, warmup_rounds=1) == 3


@pytest.mark.parametrize("status", ["passed", "failed", "skipped"])
def test_cvviewer_pytest_schema(tmp_path, monkeypatch, status):
    import cloudViewer_benchmark as shared

    def pytest_main(args, plugins):
        plugin = plugins[0]
        plugin.benchmark.__wrapped__(
            plugin, SimpleNamespace(node=SimpleNamespace(nodeid="test")))
        plugin.fixtures["test"].stats = dict(mean=.001,
                                             p50_ms=1,
                                             p95_ms=1,
                                             stability=dict(cv_pct=0, iqr_ms=0))
        plugin.pytest_runtest_logreport(
            SimpleNamespace(when="setup", failed=False, skipped=False))
        plugin.pytest_runtest_logreport(
            SimpleNamespace(when="call",
                            nodeid="test",
                            failed=status == "failed",
                            skipped=status == "skipped",
                            longrepr="reason"))
        return int(status == "failed")

    monkeypatch.setattr(pytest, "main", pytest_main)
    output = tmp_path / "cvviewer.json"
    assert shared.run_core_pytest(output) == int(status != "passed")
    data = json.loads(output.read_text())
    assert data["rows"][0]["metrics"] == dict(mean_ms=1, p50_ms=1, p95_ms=1)
    assert data["rows"][0]["stability"] == dict(cv_pct=0, iqr_ms=0)
    assert data["verdict"] == {
        "passed": "PASS",
        "failed": "FAIL",
        "skipped": "INCOMPLETE"
    }[status]


def test_boundary_cli_and_invalid_manifest(tmp_path, capsys):
    checker = load_module("boundary_audit",
                          "benchmarks/contracts/check_benchmark_boundaries.py")
    assert checker.main(["--root", str(tmp_path)]) == 0
    manifest = tmp_path / "benchmarks/aicore/gates/validation_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("bad")
    assert checker.main(["--root", str(tmp_path)]) == 1
    assert "invalid manifest" in capsys.readouterr().out


def test_schema_replay_errors(tmp_path, monkeypatch):
    import schema
    installed = tmp_path / "installed"
    installed.mkdir()
    with pytest.raises(ValueError, match="Cannot identify"):
        verify_runtime_identity(installed, tmp_path)
    native = tmp_path / "build/bin"
    native.mkdir(parents=True)
    (installed / "libAICore.so").write_bytes(b"different")
    (native / "libAICore.so").write_bytes(b"\x7fELFfixture")
    monkeypatch.setattr(schema.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="requires patchelf"):
        verify_runtime_identity(installed, native.parent)
    monkeypatch.setattr(schema.sys, "platform", "darwin")
    with pytest.raises(ValueError, match="mismatch"):
        verify_runtime_identity(installed, native.parent)
    with pytest.raises(ValueError, match="lack median/mean"):
        google_rows(
            dict(benchmarks=[
                dict(name="BM_stddev",
                     run_type="aggregate",
                     aggregate_name="stddev")
            ]), "cpp_micro")


def test_comparison_host_schema_and_missing_metric():
    a, b = receipt(), receipt()
    a["metadata"] = dict(host="a")
    b["metadata"] = dict(host="b")
    b["schema"] = "wrong"
    assert len(compare(a, b)["failures"]) == 2
    b = receipt()
    b["rows"][0]["metrics"] = {"new_ms": 2}
    assert compare(receipt(), b)["verdict"] == "INCOMPLETE"


def test_adapter_missing_build_and_optional_flags(tmp_path):
    module = load_module("adapter_audit",
                         "benchmarks/aicore/run_aicore_benchmarks.py")
    args = parser().parse_args([
        "--mode", "upgrade", "--build",
        str(tmp_path), "--baseline-build", "before", "--allow-incomplete",
        "--output", "out"
    ])
    command = module.gate_command(args, [], tmp_path / "out")
    assert "--full" in command and "--allow-incomplete" in command and "--baseline-build" in command
    args.build = None
    with pytest.raises(ValueError, match="requires --build"):
        module.gate_command(args, [], tmp_path / "out")


def test_cli_entry_points(tmp_path, monkeypatch):
    import runpy
    import runner
    for name in ("baseline", "candidate"):
        (tmp_path / (name + ".json")).write_text(json.dumps(receipt()))
    command = [
        "runner", "--compare-only",
        str(tmp_path / "baseline.json"),
        str(tmp_path / "candidate.json"), "--output",
        str(tmp_path / "diff.json")
    ]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(ROOT / "benchmarks/core/runner.py"),
                       run_name="__main__")
    assert result.value.code == 0
    monkeypatch.setattr(runner, "main", lambda: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(ROOT / "benchmarks/aicore/run_aicore_benchmarks.py"),
                       run_name="__main__")
    assert result.value.code == 0
    monkeypatch.setattr(
        sys, "argv",
        ["core", "--output", str(tmp_path / "core.json")])
    monkeypatch.setattr(pytest, "main", lambda *args, **kwargs: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(ROOT / "benchmarks/python/cloudViewer_benchmark.py"),
                       run_name="__main__")
    assert result.value.code == 1  # Empty test collection cannot claim PASS.


def test_upgrade_subprocess_wrapper(upgrade, monkeypatch):
    monkeypatch.setattr(upgrade.subprocess, "run",
                        lambda *args, **kwargs: kwargs)
    assert upgrade.run(["probe"], {}, 3)["timeout"] == 3


def test_upgrade_round_failures_cannot_be_masked(upgrade):
    R = upgrade.ProbeResult
    assert upgrade.merge_results(
        "x", [R("x", "fail"), R("x", "ok", {"ms": 1})]).status == "fail"
    assert upgrade.merge_results(
        "x", [R("x", "skipped"), R("x", "ok", {"ms": 1})]).status == "skipped"
    assert upgrade.parse_parity_text("relative MAE 0 (limit 0.1)") == {
        "worst_rel_mae": 0
    }


@pytest.mark.parametrize("quantization", ["f16", "q8_0"])
def test_vlx_wedetect_catalog_consumers(quantization):
    manifest = json.loads(
        (ROOT / "benchmarks/aicore/gates/validation_manifest.json").read_text())
    row = next(s for s in manifest["scenarios"]
               if s["id"] == "vlxseek-detection-wedetect-" + quantization)
    assert row["task"] == "vlx_seek"
    assert row["executable"] == "binary:test_vlx_probe"
    assert row["args"][row["args"].index("--wedetect") +
                       1] == "{assets}/" + row["model_glob"]
    assert row["owned_globs"] == [row["model_glob"]]
    assert all(
        "{assets}/" + model in row["args"] for model in row["covered_globs"])
    assert row["accuracy"]["reference"] == "probe_invariant"


@pytest.mark.parametrize("metric,before,after,delta,speedup,sign", [
    ("mean_ms", 10, 5, -50, 2, -1),
    ("fps", 10, 20, 100, 2, 1),
    ("unknown", 10, 20, 100, None, 0),
    ("mean_ms", 0, 1, None, None, -1),
])
def test_comparison_scorecard_values(metric, before, after, delta, speedup,
                                     sign):
    result = compare(receipt(before, metric), receipt(after, metric))
    row = result["rows"][0]
    assert (row["delta_pct"], row["speedup"],
            row["direction"]) == (delta, speedup, sign)
    text = markdown(result)
    assert "| Before | After | Delta % | Speedup |" in text
    if speedup and speedup > 1:
        assert "Top speedups" in text


def test_leaderboard_policy_and_artifacts(tmp_path):
    from scorecard import build_leaderboard, write_leaderboard
    baseline = receipt()
    baseline["metadata"] = dict(revision="base", patch_manifest_sha256="hash")
    board = build_leaderboard(
        baseline, [receipt(5), receipt(7), receipt(20)],
        ["fast", "medium", "slow"])
    assert board["verdict"] == "FAIL"
    assert board["baseline"]["revision"] == "base"
    assert board["matrix"][0]["best"] == "fast"
    assert board["candidates"][0]["geomean_speedup"] == 2
    assert board["candidates"][2]["regressions"] == 1
    output = tmp_path / "nested/board.json"
    write_leaderboard(board, output)
    assert json.loads(output.read_text()) == board
    assert "Best" in output.with_suffix(".md").read_text()
    assert "Failures" in output.with_suffix(".md").read_text()


def test_leaderboard_rejected_nonfinite_receipt(tmp_path):
    from scorecard import build_leaderboard, write_leaderboard
    board = build_leaderboard(receipt(), [receipt(float("nan"))])
    assert board["verdict"] == "FAIL"
    output = tmp_path / "failed.json"
    write_leaderboard(board, output)
    saved = json.loads(output.read_text())
    assert saved["matrix"][0]["candidates"]["candidate-1"]["after"] == "nan"
    assert "Non-finite metric" in output.with_suffix(".md").read_text()


@pytest.mark.parametrize("candidates,labels", [([], None), ([{}], []),
                                               ([{}, {}], ["x", "x"]),
                                               ([{}], [""])])
def test_leaderboard_invalid_labels(candidates, labels):
    from scorecard import build_leaderboard
    with pytest.raises(ValueError):
        build_leaderboard(receipt(), candidates, labels)


def test_leaderboard_missing_unknown_and_higher_metrics():
    from scorecard import build_leaderboard, leaderboard_markdown
    base = receipt(10, "fps")
    missing = receipt()
    missing["rows"] = []
    board = build_leaderboard(base, [receipt(20, "fps"), missing])
    assert board["verdict"] == "INCOMPLETE"
    assert board["matrix"][0]["best"] == "candidate-1"
    assert "MISSING" in leaderboard_markdown(board)
    assert board["candidates"][1]["missing_metrics"]
    board = build_leaderboard(receipt(metric="unknown"),
                              [receipt(metric="unknown")])
    assert board["matrix"][0]["best"] is None
    base["verdict"] = "BROKEN"
    assert build_leaderboard(base, [receipt(20, "fps")])["verdict"] == "FAIL"
    assert build_leaderboard(
        receipt(), [receipt(metric="fps")])["matrix"][0]["best"] is None


def test_runner_leaderboard_cli(tmp_path):
    baseline, candidate = tmp_path / "base.json", tmp_path / "next.json"
    baseline.write_text(json.dumps(receipt()))
    candidate.write_text(json.dumps(receipt(5)))
    output = tmp_path / "board.json"
    assert main([
        "--leaderboard",
        str(baseline),
        str(candidate), "--label", "new", "--output",
        str(output)
    ]) == 0
    assert json.loads(output.read_text())["candidates"][0]["label"] == "new"
    assert main([
        "--leaderboard",
        str(baseline),
        str(candidate), "--output",
        str(output)
    ]) == 0
    assert json.loads(output.read_text())["candidates"][0]["label"] == "next"
    assert main([
        "--leaderboard",
        str(baseline),
        str(candidate),
        str(candidate), "--output",
        str(output)
    ]) == 0


@pytest.mark.parametrize(
    "args", [[], ["--compare-only", "a", "b"], ["--leaderboard", "a", "b"],
             ["--list-catalog"], ["--leaderboard", "a", "--output", "out"],
             ["--compare-only", "a", "b", "--list-catalog"]])
def test_runner_special_mode_guards(args):
    with pytest.raises(SystemExit):
        main(args)


def test_runner_list_catalog(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("AICORE_BUILD_CONFIG", raising=False)
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    entries = [
        dict(name="native",
             suite="fixture",
             kind="micro",
             build_targets=["native"],
             description="fast|safe\nreceipt"),
        dict(name="empty", suite="fixture", kind="tool")
    ]
    (folder / "catalog-.json").write_text(json.dumps(entries))
    assert main(["--list-catalog", "--build", str(tmp_path)]) == 0
    assert "fast/safe receipt" in capsys.readouterr().out
    output = tmp_path / "out/catalog.json"
    assert main(
        ["--list-catalog", "--build",
         str(tmp_path), "--output",
         str(output)]) == 0
    assert json.loads(output.read_text()) == entries


def test_owner_list_flag_is_not_catalog_abbreviation():
    args, unknown = parser().parse_known_args(["--list"])
    assert not args.list_catalog
    assert unknown == ["--list"]


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_lane_timeout_invalid(value):
    import runner
    args = parser().parse_args(["--lane-timeout=" + value])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        runner.selection(args)


def test_execute_timeout_log(tmp_path):
    import runner
    log = tmp_path / "timeout.log"
    with pytest.raises(TimeoutError, match="Timed out after"):
        runner.execute([sys.executable, "-c", "import time; time.sleep(2)"],
                       log,
                       timeout=.02)
    assert "Timed out after 0.02s" in log.read_text()


@pytest.mark.parametrize("timeout,expected", [(None, 1800), (0, None), (2, 2)])
@pytest.mark.parametrize("lane", ["cpp_micro", "cpp_gate", "python_micro"])
def test_lane_timeout_dispatch(tmp_path, monkeypatch, timeout, expected, lane):
    import runner
    calls = []

    def helper(*args):
        calls.append(args[-1])
        raise TimeoutError("sample timeout")

    for name in ("_run_cpp_micro_lane", "_run_cpp_gate_lane",
                 "_run_python_aicore_lane"):
        monkeypatch.setattr(runner, name, helper)
    args = parser().parse_args(
        ["--lanes", lane, "--output",
         str(tmp_path / "r.json")])
    args.lane_timeout = timeout
    data = runner.run(args, [])
    assert calls == ([None]
                     if timeout is None and lane == "cpp_gate" else [expected])
    assert data["verdict"] == "FAIL" and "sample timeout" in data["failures"][0]


def test_atomic_cleanup_and_manifest(tmp_path, monkeypatch):
    import schema
    path = tmp_path / "report.json"
    schema.atomic_write_text(path, "original")
    with monkeypatch.context() as patch:
        patch.setattr(schema.os, "replace", lambda *args:
                      (_ for _ in ()).throw(OSError("replace")))
        with pytest.raises(OSError, match="replace"):
            schema.atomic_write_text(path, "broken")
    assert path.read_text() == "original"
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(schema, "ROOT", tmp_path)
    assert schema.metadata()["patch_manifest_sha256"] is None


@pytest.mark.parametrize("names,expected", [
    (["v1/report.json", "v2/report.json", "v3/report.json"], ["v1", "v2", "v3"
                                                             ]),
    (["v1/a.json", "v2/a.json", "b.json"], ["v1/a", "v2/a", "b"]),
    (["v1/report.json", "v1/report.json"], ["label-1", "label-2"]),
    (["x/v1/report.json", "y/v1/report.json"], ["x/v1", "y/v1"]),
])
def test_derive_labels(names, expected):
    from runner import derive_labels
    assert derive_labels(list(map(Path, names))) == expected


def test_duplicate_snapshot_leaderboard(tmp_path):
    paths = [tmp_path / name / "report.json" for name in ("v1", "v2", "v3")]
    for path in paths:
        path.parent.mkdir()
        path.write_text(json.dumps(receipt()))
    output = tmp_path / "board.json"
    assert main(["--leaderboard", *map(str, paths), "--output",
                 str(output)]) == 0
    board = json.loads(output.read_text())
    assert board["baseline"]["label"] == "v1"
    assert [row["label"] for row in board["candidates"]] == ["v2", "v3"]


def custom_catalog(tmp_path):
    folder = tmp_path / "benchmarks"
    folder.mkdir(exist_ok=True)
    entries = [
        dict(name="reconstruction_" + str(i),
             suite="reconstruction",
             kind="micro",
             command=["native"],
             working_directory="") for i in range(2)
    ]
    (folder / "catalog-.json").write_text(json.dumps(entries))
    return entries


@pytest.mark.parametrize("suite", ["reconstruction", "all"])
def test_custom_suite_execution(tmp_path, monkeypatch, suite):
    import runner
    entries = custom_catalog(tmp_path)
    calls = []

    def execute(command, log, env=None, cwd=None, timeout=None):
        calls.append(command)
        raw = next(
            token.split("=", 1)[1]
            for token in command
            if token.startswith("--benchmark_out="))
        Path(raw).write_text(
            json.dumps(dict(benchmarks=[dict(name="work", real_time=1)])))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", suite, "--mode", "micro", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "out.json"), "--fast", "--filter", "work"
    ])
    data = runner.run(args, [])
    assert data["verdict"] == "PASS"
    rows = [
        row for row in data["rows"] if row["lane"] == "reconstruction_micro"
    ]
    assert [row["id"] for row in rows
           ] == ["reconstruction_0/work", "reconstruction_1/work"]
    assert all("--benchmark_min_time=0.05" in call and
               "--benchmark_filter=work" in call for call in calls)
    assert data["protocol"]["fast"] and data["protocol"]["filter"] == "work"
    other = dict(data, protocol=dict(data["protocol"], fast=False))
    assert compare(data, other)["verdict"] == "FAIL"


def test_mixed_gpu_and_cpu_only_suites(tmp_path, monkeypatch):
    import runner
    entries = custom_catalog(tmp_path)
    entries.append(
        dict(name="aicore_cpp_micro",
             suite="aicore",
             kind="micro",
             command=["aicore"],
             working_directory=""))
    (tmp_path / "benchmarks/catalog-.json").write_text(json.dumps(entries))
    calls = []

    def execute(command, log, env=None, cwd=None, timeout=None):
        calls.append(command)
        raw = next(
            token.split("=", 1)[1]
            for token in command
            if token.startswith("--benchmark_out="))
        Path(raw).write_text(
            json.dumps(dict(benchmarks=[dict(name="work", real_time=1)])))
        return 0

    monkeypatch.delenv("AICORE_BUILD_CONFIG", raising=False)
    monkeypatch.setattr(runner, "execute", execute)
    common = [
        "--backend", "vulkan", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "out.json")
    ]
    data = runner.run(
        parser().parse_args(["--suite", "reconstruction"] + common), [])
    assert data["verdict"] == "FAIL"
    assert "has no vulkan compute backend" in str(data["failures"])
    assert not calls
    data = runner.run(
        parser().parse_args(
            ["--suite", "all", "--lanes", "reconstruction_micro,cpp_micro"] +
            common), [])
    assert data["verdict"] == "PASS"
    assert {row["lane"] for row in data["rows"]
           } == {"reconstruction_micro", "cpp_micro"}
    assert len(calls) == 3
    assert all(("--aicore-device=vulkan" in call) == (call[0] == "aicore")
               for call in calls)


@pytest.mark.parametrize("raw_text", [None, '{"benchmarks": [', '{}'])
def test_micro_crash_preserves_exit_and_entry_log(tmp_path, monkeypatch,
                                                  raw_text):
    import runner
    custom_catalog(tmp_path)
    outputs = []

    def execute(command, log, *args, **kwargs):
        raw = Path(
            next(
                token.split("=", 1)[1]
                for token in command
                if token.startswith("--benchmark_out=")))
        if raw_text is not None:
            raw.write_text(raw_text)
        log.write_text("native crash")
        outputs.append((raw, log))
        return -11

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "reconstruction", "--mode", "micro", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "out.json")
    ])
    data = runner.run(args, [])
    assert data["verdict"] == "FAIL" and not data["rows"]
    assert len(outputs) == 1
    raw, log = outputs[0]
    assert "reconstruction_0 exited -11; see " + str(log) in data["failures"][0]
    assert log.read_text() == "native crash"
    assert raw.read_text(
    ) == raw_text if raw_text is not None else not raw.exists()


def test_micro_arguments_explicit_and_invalid_filter():
    import runner
    args = parser().parse_args([
        "--fast", "--filter", "a", "--benchmark-arg=--benchmark_min_time=1",
        "--benchmark-arg=--benchmark_filter=b"
    ])
    assert runner.micro_arguments(args) == args.benchmark_arg
    with pytest.raises(Exception):
        runner.selection(parser().parse_args(["--filter", "["]))
    with pytest.raises(ValueError, match="identifier"):
        runner.selection(parser().parse_args(["--suite", "bad/path"]))


@pytest.mark.parametrize("lane",
                         ["python_micro", "python_models", "cvviewer_python"])
def test_fast_python_filter_forwarding(tmp_path, monkeypatch, lane):
    import runner
    calls = []

    def execute(command, *args, **kwargs):
        calls.append(command)
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(
                dict(verdict="PASS",
                     rows=[],
                     failures=[],
                     incomplete_reasons=[])))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "all", "--lanes", lane, "--fast", "--filter", "catalog",
        "--output",
        str(tmp_path / "r.json")
    ])
    runner.run(args, ["--repeats", "7"])
    command = calls[0]
    assert command[command.index("--filter") + 1] == "catalog"
    if lane != "cvviewer_python":
        assert command[command.index("--repeats") + 1] == "7"
        assert command[command.index("--warmup-runs") + 1] == "0"
        assert command[command.index("--inference-runs") + 1] == "1"


def test_upstream_portable_defaults(monkeypatch):
    module = load_module(
        "portable_upstream",
        ROOT / "benchmarks/aicore/tasks/yolo/run_upstream_parity.py")
    monkeypatch.delenv("UPSTREAM_REPO", raising=False)
    args = module.parser().parse_args([])
    assert args.upstream_bench is None and args.models_dir is None and args.image is None
    with pytest.raises(ValueError, match="UPSTREAM_REPO"):
        module.run(args)
    monkeypatch.setenv("UPSTREAM_REPO", "/portable/upstream")
    assert module.parser().parse_args(
        []).image == Path("/portable/upstream/ultralytics/assets/bus.jpg")


def test_label_fallback_cannot_collide():
    from runner import derive_labels
    assert derive_labels([]) == []
    paths = list(map(Path, ["a/a.json", "a/a.json", "label-1.json"]))
    labels = derive_labels(paths)
    assert len(set(labels)) == 3 and labels[2] == "label-1"


def test_custom_suite_rejects_other_lane(tmp_path):
    custom_catalog(tmp_path)
    with pytest.raises(ValueError, match="does not belong"):
        selection(parser().parse_args([
            "--suite", "reconstruction", "--build",
            str(tmp_path), "--lanes", "python_micro"
        ]))


def test_empty_micro_catalog_fails_cleanly(tmp_path):
    import runner
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    (folder / "catalog-.json").write_text("[]")
    args = parser().parse_args(
        ["--build",
         str(tmp_path), "--output",
         str(tmp_path / "r.json")])
    data = runner.run(args, [])
    assert data["verdict"] == "FAIL"
    assert "No registered micro" in data["failures"][0]


def test_python_micro_and_model_filters(python_bench, model_args, monkeypatch):
    from unittest.mock import Mock
    ai = mock_models(monkeypatch)
    operation = Mock()
    monkeypatch.setattr(
        python_bench, "runtime_operations", lambda ai: [("chosen", operation),
                                                        ("other", operation)])
    model_args.lane = "micro"
    model_args.filter = "chosen"
    data = python_bench.run(model_args, ai)
    assert [row["id"] for row in data["rows"]] == ["py/chosen"]
    assert data["protocol"]["filter"] == "chosen"
    recipes = [
        dict(id="recipe", task="detect", model="small"),
        dict(id="other", task="depth", model="large")
    ]
    monkeypatch.setitem(sys.modules, "cloudViewer._aicore_examples",
                        SimpleNamespace(_selection=lambda *args: (recipes, [])))
    model_args.lane = "models"
    for pattern in ("recipe", "detect", "small"):
        model_args.filter = pattern
        data = python_bench.run(model_args, ai)
        assert [row["id"] for row in data["rows"]] == ["recipe"]
    model_args.filter = "["
    with pytest.raises(Exception):
        python_bench.run(model_args, ai)


def test_cvviewer_pytest_filter(tmp_path, monkeypatch):
    import cloudViewer_benchmark as shared
    calls = []
    monkeypatch.setattr(pytest, "main",
                        lambda args, plugins: calls.append(args) or 0)
    output = tmp_path / "out.json"
    shared.run_core_pytest(output, "matmul")
    assert calls[0][-2:] == ["-k", "matmul"]
    assert json.loads(output.read_text())["protocol"]["filter"] == "matmul"
    with pytest.raises(Exception):
        shared.run_core_pytest(output, "[")


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_cvviewer_native_device_selection(tmp_path, monkeypatch, backend):
    import runner
    names = [
        "BinaryEW/Add__CPU_Float32__100", "BinaryEW/Add__CUDA_Float32__100",
        "HashMap/Slab/100", "HashMap/StdGPU/100", "ParallelForScalar/CPU100"
    ]
    calls = []

    def execute(command, log, *args, **kwargs):
        Path(log).write_text("\n".join(names))
        if "--benchmark_list_tests=true" in command:
            return 0
        pattern = next(
            token.split("=", 1)[1]
            for token in command
            if token.startswith("--benchmark_filter="))
        chosen = [name for name in names if re.fullmatch(pattern, name)]
        calls.extend(chosen)
        output = next(
            token.split("=", 1)[1]
            for token in command
            if token.startswith("--benchmark_out="))
        Path(output).write_text(
            json.dumps(
                dict(context={},
                     benchmarks=[dict(name=name) for name in chosen])))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    raw, log = tmp_path / "raw.json", tmp_path / "native.log"
    runner._run_cvviewer_micro(
        ["native", "--benchmark_filter", ".*", "--benchmark_out=unused"], raw,
        log, {}, tmp_path, 10, backend)
    assert calls == ([names[0], names[4]] if backend == "cpu" else names[1:4])
    assert json.loads(raw.read_text())["context"]["device"] == backend
    with pytest.raises(ValueError, match="support cpu/cuda"):
        runner._run_cvviewer_micro(["native"], raw, log, {}, tmp_path, 10,
                                   "vulkan")


def test_cvviewer_python_gpu_completion_and_selection(tmp_path, monkeypatch):
    import cloudViewer_benchmark as shared
    clock = [0.0]
    monkeypatch.setattr(shared.time, "perf_counter", lambda: clock[0])

    # Simulate completion deferred until synchronization, as on CUDA.
    def synchronize():
        clock[0] += .003

    fixture = shared.SimpleBenchmarkFixture(synchronize=synchronize)
    fixture.pedantic(lambda: None, rounds=2)
    assert fixture.samples == pytest.approx([.003, .003])
    monkeypatch.setitem(
        sys.modules, "cloudViewer",
        SimpleNamespace(core=SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True, synchronize=synchronize))))

    def pytest_main(args, plugins):
        items = [
            SimpleNamespace(callspec=SimpleNamespace(params=dict(device=d)))
            for d in ("CPU:0", "CUDA:0")
        ]
        deselected = []
        config = SimpleNamespace(hook=SimpleNamespace(
            pytest_deselected=lambda items: deselected.extend(items)))
        plugins[0].pytest_collection_modifyitems(config, items)
        assert [str(item.callspec.params["device"]) for item in items
               ] == ["CUDA:0"]
        assert len(deselected) == 1
        return 0

    monkeypatch.setattr(pytest, "main", pytest_main)
    shared.run_core_pytest(tmp_path / "cuda.json", backend="cuda")
    shared.run_core_pytest(tmp_path / "vulkan.json", backend="vulkan")
    assert "support cpu/cuda" in json.loads(
        (tmp_path / "vulkan.json").read_text())["failures"][0]


@pytest.fixture
def yolo_compare():
    return load_module("yolo_compare_audit",
                       "benchmarks/aicore/tasks/yolo/bench_compare.py")


def test_yolo_compare_parsing(yolo_compare, tmp_path, capsys):
    source = tmp_path / "rows.jsonl"
    source.write_text('# comment\n\n{"model":"yolo"}\ninvalid\n')
    assert yolo_compare.load_jsonl(source) == [dict(model="yolo")]
    assert "malformed" in capsys.readouterr().err
    for value, expected in [(None, "cpu"), ("CUDA:0", "cuda"),
                            ("Vulkan0", "vulkan"), ("Metal", "metal"),
                            ("XPU", "xpu")]:
        assert yolo_compare.norm_backend(value) == expected
    for suffix in ("-f16", "-f32", "-q8_0", ""):
        assert yolo_compare.model_of_aicore(dict(file="yolo" + suffix +
                                                 ".gguf")) == "yolo"
    assert yolo_compare.p50(dict(e2e_ms=dict(mean=2)), "e2e_ms") == 2
    assert yolo_compare.p50({}, "e2e_ms") is None


@pytest.mark.parametrize("after,graph,extra,expected",
                         [(10, 10, [], 0), (12, 10, [], 1),
                          (10, 12, ["--graph-limit", "5"], 1),
                          (10, 12, ["--graph-limit", "30"], 0),
                          (None, None, [], 0), (0, 0, [], 0)])
def test_yolo_compare_gates(yolo_compare, tmp_path, monkeypatch, capsys, after,
                            graph, extra, expected):
    up = dict(model="yolo",
              task="detect",
              dtype="q8_0",
              backend="cuda",
              e2e_ms=dict(p50=10),
              graph_ms=dict(p50=10))
    ai = dict(file="yolo-q8_0.gguf", task="detect", dtype="q8_0", device="cuda")
    if after is not None:
        ai.update(e2e_ms=dict(p50=after), graph_ms=dict(p50=graph))
    upstream, candidate = tmp_path / "up.jsonl", tmp_path / "ai.jsonl"
    upstream.write_text(
        json.dumps(up) + '\n' + json.dumps(dict(up, model="missing")))
    candidate.write_text(
        json.dumps(ai) + '\n' + json.dumps(dict(ai, file="extra.gguf")))
    monkeypatch.setattr(sys, "argv", [
        "bench_compare", "--upstream",
        str(upstream), "--aicore",
        str(candidate), *extra
    ])
    assert yolo_compare.main() == expected
    output = capsys.readouterr().out
    assert "missing from" in output and "AICore-only" in output


@pytest.fixture
def yolo_matrix():
    return load_module("yolo_matrix_audit",
                       "benchmarks/aicore/tasks/yolo/run_yolo_model_matrix.py")


def test_yolo_matrix_helpers(yolo_matrix, monkeypatch):
    assert yolo_matrix.benchmark_rows(
        'log\n{invalid\n{"suite":"other"}\n{"suite":"aicore"}') == [
            dict(suite="aicore")
        ]
    assert [
        yolo_matrix.text_role(name)
        for name in ("yoloe-x", "yoloe-pf-x", "yolo-world", "yolo")
    ] == ["yoloe", "", "world", ""]
    calls = []

    def run(command, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(returncode=int(command[0] == "fail"),
                               stdout=" result \n")

    monkeypatch.setattr(yolo_matrix.subprocess, "run", run)
    assert yolo_matrix.run(["ok"], {}).returncode == 0
    assert yolo_matrix.command_output(["ok"]) == "result"
    assert yolo_matrix.command_output(["fail"]) == ""
    assert calls[0]["env"] == {}


@pytest.mark.parametrize("case,expected", [("unset", 77), ("missing", 77),
                                           ("empty", 77), ("filtered", 77),
                                           ("classes", 1), ("text", 1),
                                           ("semantic", 1)])
def test_yolo_matrix_guards(yolo_matrix, tmp_path, monkeypatch, case, expected):
    for key in list(os.environ):
        if key.startswith("AICORE_TEST_YOLO"):
            monkeypatch.delenv(key)
    argv = ["matrix", "--benchmark", "bench", "--parity", "parity"]
    image, models = tmp_path / "image.png", tmp_path / "models"
    if case != "unset":
        argv += ["--models-dir", str(models), "--image", str(image)]
    if case not in ("unset", "missing"):
        models.mkdir()
        image.write_bytes(b"image")
        (models / "clip-ignore.gguf").touch()
    if case in ("filtered", "classes", "text", "semantic"):
        (models /
         ("yolo-world.gguf" if case in ("classes",
                                        "text") else "yolo.gguf")).touch()
    if case == "filtered":
        argv += ["--model-globs", "nomatch*"]
    if case == "text":
        argv += ["--classes", "person"]
    if case == "semantic":
        argv += ["--semantic-reference", str(tmp_path / "missing")]
    monkeypatch.setattr(sys, "argv", argv)
    assert yolo_matrix.main() == expected


@pytest.mark.parametrize("failed", [False, True])
def test_yolo_matrix_execution(yolo_matrix, tmp_path, monkeypatch, failed):
    models = tmp_path / "models"
    models.mkdir()
    for name in ("yolo-world-f16.gguf", "yoloe-q8_0.gguf", "yolo-q8_0.gguf",
                 "clip-text.gguf"):
        (models / name).write_bytes(b"model")
    image, text, semantic = tmp_path / "image.png", models / "clip-text.gguf", tmp_path / "classes.bin"
    image.touch()
    semantic.touch()
    output = tmp_path / "reports/matrix.json"
    calls = []

    def run(command, env):
        calls.append((command, env))
        if command[0] == "bench":
            name = Path(command[1]).name
            missing = failed and env[
                "AICORE_TEST_YOLO_DEVICE"] == "cuda" and name == "yolo-q8_0.gguf"
            row = dict(suite="aicore",
                       file=name,
                       task="unique" if name == "yolo-q8_0.gguf" else "detect",
                       dtype="q8_0")
            return SimpleNamespace(returncode=int(missing),
                                   stdout="" if missing else json.dumps(row) +
                                   "\n")
        return SimpleNamespace(
            returncode=int(failed),
            stdout="[yolo-parity] done: fixture\nFAIL: fixture\n")

    monkeypatch.setattr(yolo_matrix, "run", run)
    monkeypatch.setattr(yolo_matrix, "command_output", lambda *args: "fixture")
    monkeypatch.setattr(sys, "argv", [
        "matrix", "--benchmark", "bench", "--parity", "parity", "--models-dir",
        str(models), "--image",
        str(image), "--backends", "cpu,cuda", "--classes", "person",
        "--text-model",
        str(text), "--semantic-reference",
        str(semantic), "--model-globs", "yolo*", "--report",
        str(output)
    ])
    assert yolo_matrix.main() == int(failed)
    data = json.loads(output.read_text())
    assert len(
        data["model_assets"]) == 3 and data["backends"] == ["cpu", "cuda"]
    assert len(calls) == 9
    assert bool(data["failures"]) == failed
    assert bool(data["missing_model_backend"]) == failed
    assert bool(data["missing_task_quant_backend"]) == failed
    assert all(env["AICORE_TEST_YOLO_TEXT_MODEL"] == str(text)
               for _, env in calls
               if "AICORE_TEST_YOLO_CLASSES" in env)


@pytest.mark.parametrize("values,cv,iqr,noisy",
                         [([], 0, 0, False), ([0], 0, 0, False),
                          ([4, 4], 0, 0, False),
                          ([1, 2, 3, 4], 44.72135955, 1.5, True)])
def test_sample_stability(values, cv, iqr, noisy):
    from schema import stability_stats
    original = values[:]
    result = stability_stats(values)
    assert result == dict(repetitions=len(values),
                          cv_pct=pytest.approx(cv),
                          iqr_ms=iqr,
                          noisy=noisy)
    assert values == original


def test_cpp_process_metrics(tmp_path):
    """Compile the public benchmark helper without AICore or a model asset."""
    import shutil
    compiler = shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    stub = tmp_path / "benchmark"
    stub.mkdir()
    (stub / "benchmark.h").write_text('''#pragma once
#include <cstdint>
#include <map>
#include <string>
namespace benchmark {
struct State {
    std::map<std::string, double> counters;
    int64_t processed = 0;
    int64_t iterations() const { return 7; }
    void SetItemsProcessed(int64_t value) { processed = value; }
};
}
''')
    source = tmp_path / "metrics.cpp"
    source.write_text('''#include "benchmark_utilities/BenchmarkMetrics.h"
#include <cassert>
#include <cstdlib>
#include <new>
static size_t sample_allocations = 0;
void* operator new(size_t size) {
    if (size == 8192 * sizeof(double)) ++sample_allocations;
    if (void* pointer = std::malloc(size)) return pointer;
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, size_t) noexcept { std::free(pointer); }
int main() {
    using namespace cloudViewer::benchmarks;
    auto empty = ComputeSampleStats({});
    assert(empty.p50_ms == 0 && empty.p95_ms == 0 && empty.cv_pct == 0 && empty.iqr_ms == 0);
    auto singleton = ComputeSampleStats({0});
    assert(singleton.cv_pct == 0 && singleton.iqr_ms == 0);
    auto stats = ComputeSampleStats({4, 1, 3, 2});
    assert(std::abs(stats.p50_ms - 2.5) < 1e-9);
    assert(std::abs(stats.p95_ms - 3.85) < 1e-9);
    assert(std::abs(stats.cv_pct - 44.72135955) < 1e-7);
    assert(stats.iqr_ms == 1.5);
    std::vector<double> samples(8192);
    for (size_t i = 0; i < samples.size(); ++i) samples[i] = (i * 13) % 127;
    const auto expected = ComputeSampleStats(samples);
    const auto count = samples.size();
    const auto total = std::accumulate(samples.begin(), samples.end(), 0.0);
    benchmark::State state;
    sample_allocations = 0;
    RecordSamples(state, samples, 3);
    assert(sample_allocations == 0);
    assert(state.counters["p50_ms"] == expected.p50_ms);
    assert(state.counters["p95_ms"] == expected.p95_ms);
    assert(state.counters["cv_pct"] == expected.cv_pct);
    assert(state.counters["iqr_ms"] == expected.iqr_ms);
    assert(state.counters["fps"] == 1000 * count / total);
    assert(state.processed == 21);
    // A sorted-order sum would round differently for this input.
    std::vector<double> ordered{1e16, 1, 1, 1};
    const auto ordered_sum = std::accumulate(ordered.begin(), ordered.end(), 0.0);
    RecordSamples(state, ordered, 1);
    assert(state.counters["fps"] == 4000 / ordered_sum);
    std::vector<double> no_samples;
    RecordSamples(state, no_samples, 0);
    assert(state.counters["fps"] == 0);
    assert(CurrentPeakRssMiB() > 0);
}
''')
    binary = tmp_path / "metrics"
    command = [
        compiler, "-std=c++17", "-I" + str(tmp_path),
        "-I" + str(ROOT / "benchmarks"),
        str(source), "-o",
        str(binary)
    ]
    if sys.platform == "win32":
        command.append("-lpsapi")
    subprocess.run(command, check=True, capture_output=True)
    subprocess.run([str(binary)], check=True, capture_output=True)


def test_cpp_sample_recorder_bounded_memory(tmp_path):
    import shutil
    compiler = shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    stub = tmp_path / "benchmark"
    stub.mkdir()
    (stub / "benchmark.h").write_text('''#pragma once
#include <cstdint>
#include <map>
#include <string>
namespace benchmark {
struct State {
    std::map<std::string, double> counters;
    int64_t processed = 0;
    int64_t iterations() const { return 100000; }
    void SetItemsProcessed(int64_t value) { processed = value; }
};
}
''')
    source = tmp_path / "recorder.cpp"
    source.write_text('''#include "benchmark_utilities/BenchmarkMetrics.h"
#include <cassert>
#include <cstdlib>
#include <new>
static size_t allocations = 0;
void* operator new(size_t size) {
    ++allocations;
    if (void* pointer = std::malloc(size)) return pointer;
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, size_t) noexcept { std::free(pointer); }
int main() {
    using namespace cloudViewer::benchmarks;
    SampleRecorder samples;
    const auto before = allocations;
    constexpr int n = 100000;
    for (int i = 1; i <= n; ++i) {
        samples.Add(i);
        assert(samples.RetainedCount() <= SampleRecorder::kMaxRetained);
    }
    assert(allocations == before);
    assert(samples.RetainedCount() == 4096);
    benchmark::State state;
    samples.Record(state, 3);
    const double mean = (n + 1.0) / 2;
    const double cv = std::sqrt((double(n) * n - 1) / 12) / mean * 100;
    assert(std::abs(state.counters["fps"] - 1000 / mean) < 1e-12);
    assert(std::abs(state.counters["cv_pct"] - cv) < 1e-10);
    // Reservoir quantiles are estimates; these bounds cover sampling error
    // while rejecting an unchanged first-4096 buffer or a sliding window.
    assert(std::abs(state.counters["p50_ms"] - mean) < 3000);
    assert(std::abs(state.counters["p95_ms"] - 95000.05) < 3000);
    assert(std::abs(state.counters["iqr_ms"] - 49999.5) < 4000);
    assert(state.processed == n * 3);
    SampleRecorder exact;
    for (double value : {4., 1., 3., 2.}) exact.Add(value);
    exact.Record(state, 1);
    assert(state.counters["p50_ms"] == 2.5);
    assert(std::abs(state.counters["p95_ms"] - 3.85) < 1e-12);
    assert(state.counters["iqr_ms"] == 1.5);
    SampleRecorder empty;
    empty.Record(state, 0);
    assert(state.counters["fps"] == 0 && state.counters["cv_pct"] == 0);
}
''')
    binary = tmp_path / "recorder"
    command = [
        compiler, "-std=c++17", "-I" + str(tmp_path),
        "-I" + str(ROOT / "benchmarks"),
        str(source), "-o",
        str(binary)
    ]
    if sys.platform == "win32":
        command.append("-lpsapi")
    subprocess.run(command, check=True, capture_output=True)
    subprocess.run([str(binary)], check=True, capture_output=True)


@pytest.mark.parametrize("metric", ["load_ms", "ttft_ms", "pybind_overhead_ms"])
def test_phase1_lower_metrics(metric):
    assert direction(metric) == -1


@pytest.mark.parametrize("metric",
                         ["tokens_per_second", "tok_per_s", "scenes_per_s"])
def test_phase1_throughput_metrics(metric):
    assert direction(metric) == 1
    assert compare(receipt(10, metric), receipt(8, metric))["verdict"] == "FAIL"


@pytest.mark.parametrize("key,backend,expected",
                         [("build_type", "cpu", "FAIL"),
                          ("compiler", "cpu", "FAIL"),
                          ("compiler", "vulkan", "FAIL"),
                          ("cpu_model", "cpu", "FAIL"),
                          ("cpu_model", "vulkan", "FAIL"),
                          ("cpu_affinity", "cpu", "FAIL"),
                          ("cpu_affinity", "vulkan", "FAIL"),
                          ("gpu_info", "vulkan", "FAIL"),
                          ("gpu_info", "cpu", "PASS")])
def test_provenance_rejection(key, backend, expected):
    a, b = receipt(), receipt()
    for data, value in ((a, "before"), (b, "after")):
        data["metadata"] = {key: value}
        data["protocol"]["backend"] = backend
    result = compare(a, b)
    assert result["verdict"] == expected
    if expected == "FAIL":
        assert "Host protocol mismatch: " + key in result["failures"]
    b["metadata"][key] = "before"
    assert compare(a, b)["verdict"] == "PASS"
    b["metadata"][key] = "after"
    a["metadata"][key] = None
    assert compare(a, b)["verdict"] == "PASS"
    a["metadata"][key] = "before"
    b["metadata"][key] = None
    assert compare(a, b)["verdict"] == "PASS"


def test_noisy_warning_preserves_regressions():
    a, b = receipt(), receipt(20)
    for data in (a, b):
        data["rows"][0]["stability"] = dict(noisy=True)
    result = compare(a, b)
    assert result["verdict"] == "FAIL"
    assert result["noisy_metrics"] == ["cpp_micro/model"]
    assert "## Noisy metrics\n- cpp_micro/model" in markdown(result)
    assert compare(receipt(), receipt())["noisy_metrics"] == []


def test_metadata_machine_provenance(tmp_path, monkeypatch):
    import schema
    (tmp_path / "CMakeCache.txt").write_text(
        "# Comment\n// Doc\nCMAKE_BUILD_TYPE:STRING=Release\n"
        "CMAKE_CXX_COMPILER_ID:STRING=Clang\nCMAKE_CXX_COMPILER_VERSION:STRING=18.1\n"
    )
    monkeypatch.delenv("AICORE_BUILD_CONFIG", raising=False)
    original = schema.subprocess.run

    def run(command, **kwargs):
        if command[0] == "nvidia-smi":
            assert kwargs["timeout"] == 2
            return SimpleNamespace(returncode=0, stdout="GPU, 555.1\n")
        return original(command, **kwargs)

    monkeypatch.setattr(schema.subprocess, "run", run)
    monkeypatch.setattr(schema.os,
                        "sched_getaffinity",
                        lambda pid: {3, 1},
                        raising=False)
    result = schema.metadata(tmp_path)
    assert result["build_type"] == "Release" and result[
        "compiler"] == "Clang 18.1"
    assert result["cpu_model"] and result["gpu_info"] == "GPU, 555.1"
    assert result["cpu_affinity"] == [1, 3]
    monkeypatch.setenv("AICORE_BUILD_CONFIG", "Debug")
    assert schema.metadata(tmp_path)["build_type"] == "Debug"
    for failure in (FileNotFoundError(),
                    subprocess.TimeoutExpired("nvidia-smi", 2)):

        def unavailable(command, **kwargs):
            if command[0] == "nvidia-smi":
                raise failure
            return original(command, **kwargs)

        monkeypatch.setattr(schema.subprocess, "run", unavailable)
        assert schema.metadata()["gpu_info"] is None
    monkeypatch.delattr(schema.os, "sched_getaffinity")
    assert schema.metadata()["cpu_affinity"] is None


def test_google_stability_and_phase1_counters():
    from schema import stability_stats
    counters = dict(load_ms=2,
                    p50_ms=1,
                    p95_ms=3,
                    fps=1000,
                    cv_pct=20,
                    iqr_ms=.5,
                    peak_rss_mib=32)
    raw = [
        dict(name="work", real_time=value, time_unit=unit, **counters)
        for value, unit in ((1000, "us"), (.003, "s"))
    ]
    raw.append(
        dict(name="work_mean",
             run_name="work",
             run_type="aggregate",
             aggregate_name="mean",
             real_time=2,
             time_unit="ms",
             **counters))
    row = google_rows(dict(benchmarks=raw), "cpp_micro")[0]
    assert row["stability"] == dict(stability_stats([1, 3]),
                                    within_run_cv_pct=20)
    assert all(row["metrics"][key] == value for key, value in counters.items())


@pytest.mark.parametrize("cvs", [[10], [20], [1, 20, 1]])
def test_google_within_run_noise_survives_stable_repetition_means(cvs):
    rows = google_rows(
        dict(benchmarks=[
            dict(name="work", real_time=1, time_unit="ms", cv_pct=cv)
            for cv in cvs
        ]), "cpp_micro")
    assert rows[0]["stability"]["cv_pct"] == 0
    assert rows[0]["stability"]["within_run_cv_pct"] == max(cvs)
    assert rows[0]["stability"]["noisy"] == (max(cvs) > 10)
    baseline, candidate = receipt(), receipt()
    baseline["rows"] = rows
    candidate["rows"] = google_rows(
        dict(benchmarks=[
            dict(name="work", real_time=2, time_unit="ms", cv_pct=cv)
            for cv in cvs
        ]), "cpp_micro")
    result = compare(baseline, candidate)
    assert result["verdict"] == "FAIL"
    assert result["noisy_metrics"] == (["cpp_micro/work"]
                                       if max(cvs) > 10 else [])


@pytest.mark.parametrize("explicit", [False, True])
def test_release_micro_sampling_defaults(explicit):
    import runner
    args = parser().parse_args(["--preset", "release"] + ([
        "--benchmark-arg=--benchmark_min_time=2",
        "--benchmark-arg=--benchmark_repetitions=9"
    ] if explicit else []))
    selection(args)
    assert runner.micro_arguments(args) == ([
        "--benchmark_min_time=2", "--benchmark_repetitions=9"
    ] if explicit else ["--benchmark_min_time=1", "--benchmark_repetitions=7"])


@pytest.mark.parametrize("preset,mode,lanes", [
    ("smoke", "micro", ["cpp_micro"]),
    ("smoke", "both", ["cpp_micro", "python_micro"]),
    ("pr-fast", "both", ["cpp_micro", "python_micro", "python_session"]),
    ("pr-fast", "python", ["python_micro", "python_session"]),
    ("release", "python", ["python_micro", "python_session", "python_models"])
])
def test_presets(preset, mode, lanes):
    args = parser().parse_args(["--preset", preset, "--mode", mode])
    assert selection(args) == lanes
    assert args.fast == (preset != "release")
    assert args.profile == ("release" if preset == "release" else "developer")
    with pytest.raises(ValueError, match="cannot be combined"):
        selection(parser().parse_args(["--preset", "release", "--fast"]))
    explicit = parser().parse_args(
        ["--preset", "smoke", "--lanes", "python_session"])
    assert selection(explicit) == ["python_session"]


@pytest.mark.parametrize("display,xvfb", [(True, True), (False, True),
                                          (False, False)])
def test_label_filters_and_graphics(tmp_path, monkeypatch, display, xvfb):
    import runner
    entries = custom_catalog(tmp_path)
    entries[0]["labels"] = ["graphics", "gl"]
    entries[1]["labels"] = ["cpu"]
    (tmp_path / "benchmarks/catalog-.json").write_text(json.dumps(entries))
    if display:
        monkeypatch.setenv("DISPLAY", ":99")
    else:
        monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(runner.sys, "platform", "linux")
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/bin/xvfb-run"
                        if xvfb else None)
    calls = []

    def execute(command, log, env, *args, **kwargs):
        calls.append((command, env))
        raw = next(
            token.split("=", 1)[1]
            for token in command
            if token.startswith("--benchmark_out="))
        Path(raw).write_text(
            json.dumps(dict(benchmarks=[dict(name="frame", real_time=1)])))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "reconstruction", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "result.json"), "--include-labels", "graphics,cpu",
        "--exclude-labels", "cpu", "--preset", "smoke"
    ])
    data = runner.run(args, [])
    if not display and not xvfb:
        assert not calls and data["verdict"] == "FAIL"
        assert "Graphics benchmark requires DISPLAY or xvfb-run" in data[
            "failures"][0]
    else:
        assert len(calls) == 1 and data["verdict"] == "PASS"
        if not display:
            assert calls[0][0][:2] == ["xvfb-run", "-a"]
            assert calls[0][1]["QT_QPA_PLATFORM"] == "xcb"
        else:
            assert calls[0][0][0] == "native"
    assert data["protocol"]["include_labels"] == "graphics,cpu"
    assert data["protocol"]["exclude_labels"] == "cpu"
    assert data["protocol"]["preset"] == "smoke"
    args.include_labels = "unmatched"
    assert "No registered micro" in runner.run(args, [])["failures"][0]


@pytest.mark.parametrize("lane,explicit", [("python_session", False),
                                           ("python_session", True),
                                           ("cpp_gate", False),
                                           ("cpp_gate", True)])
def test_pr_fast_task_defaults(tmp_path, monkeypatch, lane, explicit):
    import runner
    calls = []

    def execute(command, *args, **kwargs):
        calls.append(command)
        child = dict(verdict="PASS",
                     results=[],
                     rows=[],
                     failures=[],
                     incomplete_reasons=[])
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(child))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--lanes", lane, "--preset", "pr-fast", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "result.json")
    ])
    forwarded = ["--tasks=yolo", "--model-path=x.gguf", "--image", "image.png"
                ] if explicit else []
    runner.run(args, forwarded)
    command = calls[0]
    if explicit:
        assert "--tasks=yolo" in command and command.count("--tasks") == 0
        if lane == "python_session":
            assert "--model-path=x.gguf" in command and "image.png" in command
    else:
        assert command[command.index("--tasks") +
                       1] == ("tracking" if lane == "python_session" else
                              "yolo,rmbg,aliked")


def tracking_mock():
    from unittest.mock import Mock
    session = SimpleNamespace(update=Mock(return_value=[]), close=Mock())
    return SimpleNamespace(TrackingConfig=Mock(side_effect=lambda name: name),
                           TrackingSession=Mock(return_value=session)), session


def test_expanded_runtime_operations():
    import numpy as np
    from cloudViewer_benchmark import runtime_operations
    from unittest.mock import Mock
    ai, session = tracking_mock()
    for name in ("devices", "model_catalog", "sample_catalog",
                 "example_catalog", "tasks", "auto_device_order"):
        setattr(ai, name, Mock(return_value=[]))
    ai.is_device_available = Mock(return_value=True)
    ai.FeatureResult = Mock(return_value="features")
    operations = dict(runtime_operations(ai))
    assert len(operations) == 10
    assert operations["runtime/is_device_available"]() is True
    ai.is_device_available.assert_called_once_with("cpu")
    for name in ("binding/feature_result_contiguous",
                 "binding/feature_result_strided"):
        assert operations[name]() == "features"
        kp, desc, width, height = ai.FeatureResult.call_args.args
        assert kp.dtype == desc.dtype == np.float32 and kp.flags.c_contiguous and desc.flags.c_contiguous
        assert kp.shape[0] == (512 if name.endswith("strided") else 1024)
        assert desc.shape[1] == 128 and (width, height) == (640, 480)
    tracker = operations["tracking/bytetrack_update_64"]
    for _ in range(130):
        assert tracker() == []
    detections = session.update.call_args.args[0]
    assert detections.shape == (64, 8) and detections.dtype == np.float64
    tracker.close()
    session.close.assert_called_once()
    ai.TrackingSession.assert_called_once_with("bytetrack")


def test_python_tracking_session(python_bench, model_args):
    ai, session = tracking_mock()
    model_args.lane, model_args.tasks, model_args.offline = "session", "tracking", True
    data = python_bench.run(model_args, ai)
    assert data["verdict"] == "PASS"
    row = data["rows"][0]
    assert row["lane"] == "python_session" and row["stability"][
        "repetitions"] == 4
    assert len(row["samples_ms"]) == 4
    assert all(key in row["metrics"]
               for key in ("load_ms", "mean_ms", "p50_ms", "p95_ms", "fps",
                           "peak_rss_mib"))
    assert session.update.call_count == 5
    ai.TrackingSession.assert_called_once()
    session.close.assert_called_once()


@pytest.mark.parametrize("task", [
    "yolo", "rmbg", "aliked", "depth", "rfdetr", "dfine", "facedetect", "ocr",
    "table", "sam3"
])
@pytest.mark.parametrize("explicit", [False, True])
def test_python_vision_sessions(python_bench, model_args, monkeypatch, tmp_path,
                                task, explicit):
    import numpy as np
    from unittest.mock import Mock
    from PIL import Image
    model = tmp_path / "extract" / (task + "-det.gguf")
    model.parent.mkdir()
    model.write_bytes(b"fixture")
    rec = model.with_name("ocr-rec.gguf")
    rec.write_bytes(b"recognizer")
    image = tmp_path / "input.png"
    Image.fromarray(np.zeros((12, 20, 3), dtype=np.uint8)).save(image)
    name, method = python_bench.SESSION_APIS[task]
    timing = dict(preprocess_ms=.1,
                  inference_ms=.2,
                  postprocess_ms=.1,
                  e2e_ms=.4)
    native = timing if explicit else SimpleNamespace(**timing)
    hot = Mock(return_value=SimpleNamespace(timings=native))
    session = SimpleNamespace(**{method: hot, "close": Mock()})
    ai = SimpleNamespace(**{name: Mock(return_value=session)})
    if not explicit:
        ai.model_catalog = lambda: [
            dict(task=task, relative_path=model.name),
            dict(task="ocr", relative_path=rec.name)
        ]
    model_args.lane, model_args.tasks, model_args.data_root = "session", task, str(
        tmp_path)
    model_args.offline = True
    if explicit:
        model_args.model_path = str(model) + (
            ("," + str(rec)) if task == "ocr" else "")
        model_args.image = str(image)
    data = python_bench.run(model_args, ai)
    assert data["verdict"] == "PASS", data["failures"]
    row = data["rows"][0]
    assert row["metrics"]["e2e_ms"] == .4 and row["metrics"][
        "pybind_overhead_ms"] >= 0
    assert row["stability"]["repetitions"] == 4
    assert hot.call_count == 5
    assert hot.call_args.args[0].shape == ((12, 20, 3) if explicit else
                                           (480, 640, 3))
    getattr(ai, name).assert_called_once()
    session.close.assert_called_once()


def test_session_missing_filters_and_failures(python_bench, model_args,
                                              tmp_path):
    from unittest.mock import Mock
    model_args.lane, model_args.tasks, model_args.offline = "session", "yolo,unknown", True
    ai = SimpleNamespace(model_catalog=lambda: [])
    data = python_bench.run(model_args, ai)
    assert data["verdict"] == "INCOMPLETE"
    assert len(data["incomplete_reasons"]
              ) >= 2 and "offline" in data["incomplete_reasons"][0]
    model_args.tasks = "all"
    model_args.filter = "does-not-match"
    assert python_bench.run(model_args, ai)["verdict"] == "INCOMPLETE"
    model_args.model_path = "missing"
    with pytest.raises(ValueError, match="exactly one"):
        python_bench.run(model_args, ai)
    model_args.model_path, model_args.filter, model_args.tasks = None, None, "tracking"
    ai, session = tracking_mock()
    session.update.side_effect = RuntimeError("hot call failed")
    data = python_bench.run(model_args, ai)
    assert "hot call failed" in data["failures"][0]
    session.close.assert_called_once()


def test_offline_models_cache_hit_and_miss(python_bench, model_args,
                                           monkeypatch, tmp_path):
    from unittest.mock import Mock
    root = tmp_path / "extract"
    root.mkdir()
    model, image = root / "model.gguf", root / "image.png"
    model.write_bytes(b"fixture")
    image.write_bytes(b"sample")
    recipe = dict(id="recipe",
                  models={
                      "first": "model",
                      "nested": {
                          "shared": "model"
                      }
                  },
                  inputs=[dict(asset="sample", path="image.png")])
    monkeypatch.setitem(
        sys.modules, "cloudViewer._aicore_examples",
        SimpleNamespace(_selection=lambda *args: ([recipe], [])))

    def run_recipe(*args, **kwargs):
        assert ai.prepare_model("model", tmp_path) == str(model)
        assert ai.prepare_sample("sample", tmp_path) == [str(image)]
        return dict(status="ok",
                    timings=dict(load_ms=0, inference_ms=1, total_ms=1))

    prepare = Mock(side_effect=AssertionError("Offline must never download"))
    ai = SimpleNamespace(
        model_catalog=lambda: [dict(id="model", relative_path="model.gguf")],
        sample_catalog=lambda:
        [dict(id="sample", relative_paths=["image.png"])],
        prepare_examples=prepare,
        prepare_model=prepare,
        run_recipe=run_recipe)
    model_args.offline, model_args.data_root = True, str(tmp_path)
    data = python_bench.run(model_args, ai)
    assert data["verdict"] == "PASS" and data["rows"][0]["stability"][
        "repetitions"] == 4
    assert ai.prepare_model is prepare and not hasattr(ai, "prepare_sample")
    prepare.assert_not_called()
    image.unlink()
    assert "Offline sample missing" in python_bench.run(
        model_args, ai)["incomplete_reasons"][0]
    model.unlink()
    assert "Offline model missing" in python_bench.run(
        model_args, ai)["incomplete_reasons"][0]
    # Recipe paths cover sample fixtures even on wheels without a sample catalog.
    image.write_bytes(b"sample")
    models, samples, missing = python_bench.local_recipe_assets(
        SimpleNamespace(), [recipe], root)
    assert "sample" in samples and "model" not in models and missing


@pytest.mark.parametrize("success", [True, False])
def test_peak_rss_windows_fallback(python_bench, monkeypatch, success):
    import builtins
    import ctypes
    from unittest.mock import Mock
    original_import = builtins.__import__

    def windows_import(name, *args, **kwargs):
        if name == "resource":
            raise ImportError("Windows has no resource module")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", windows_import)

    def memory_info(handle, counters, size):
        assert handle == 42 and size > 0
        counters._obj.peak = 3 * 1024 * 1024
        return success

    kernel = SimpleNamespace(GetCurrentProcess=Mock(return_value=42))
    psapi = SimpleNamespace(GetProcessMemoryInfo=Mock(side_effect=memory_info))
    monkeypatch.setattr(ctypes,
                        "WinDLL",
                        lambda name, **kwargs: kernel
                        if name == "kernel32" else psapi,
                        raising=False)
    if success:
        assert python_bench.peak_rss_mib() == 3
    else:
        with pytest.raises(OSError, match="GetProcessMemoryInfo failed"):
            python_bench.peak_rss_mib()


def test_peak_rss_apple_units(python_bench, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(
        sys.modules, "resource",
        SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _: SimpleNamespace(ru_maxrss=2 * 1024 * 1024)))
    assert python_bench.peak_rss_mib() == 2


def test_metadata_cmake_compiler_identity(tmp_path):
    from schema import metadata
    info = tmp_path / "CMakeFiles/3.24/CMakeCXXCompiler.cmake"
    info.parent.mkdir(parents=True)
    info.write_text(
        'set(CMAKE_CXX_COMPILER_ID "GNU")\nset(CMAKE_CXX_COMPILER_VERSION "12.3.0")\n'
    )
    assert metadata(tmp_path)["compiler"] == "GNU 12.3.0"
    (tmp_path / "CMakeCache.txt").write_text(
        'CMAKE_CXX_COMPILER_ID:STRING=Clang\nCMAKE_CXX_COMPILER_VERSION:STRING=18\n'
    )
    assert metadata(tmp_path)["compiler"] == "Clang 18"


def test_multi_entry_receipts_are_independent(tmp_path, monkeypatch):
    import runner
    monkeypatch.setenv("QT_HASH_SEED", "123")
    entries = custom_catalog(tmp_path)
    calls = []

    def execute(command, log, env, *args, **kwargs):
        index = len(calls)
        assert env["QT_HASH_SEED"] == "0"
        assert "--benchmark_min_time=1" in command
        assert "--benchmark_repetitions=7" in command
        raw = Path(
            next(
                token.split("=", 1)[1]
                for token in command
                if token.startswith("--benchmark_out=")))
        calls.append((raw, log))
        raw.write_text(
            json.dumps(
                dict(context=dict(entry=entries[index]["name"],
                                  threads=str(index + 1)),
                     benchmarks=[
                         dict(name="frame",
                              real_time=index + 1,
                              time_unit="ms",
                              actors=10 + index,
                              views=2)
                     ])))
        log.write_text("entry " + str(index))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "reconstruction", "--build",
        str(tmp_path), "--output",
        str(tmp_path / "out.json"), "--preset", "release"
    ])
    data = runner.run(args, [])
    assert data["verdict"] == "PASS"
    assert os.environ["QT_HASH_SEED"] == "123"
    assert data["protocol"]["benchmark_args"] == [
        "--benchmark_min_time=1", "--benchmark_repetitions=7"
    ]
    assert len({raw for raw, log in calls}) == 2
    assert len({log for raw, log in calls}) == 2
    for index, entry in enumerate(entries):
        stem = "out-reconstruction_micro-" + entry["name"]
        raw, log = calls[index]
        assert raw.name == stem + ".json" and log.name == stem + ".log"
        assert json.loads(raw.read_text())["context"]["entry"] == entry["name"]
        assert log.read_text() == "entry " + str(index)
        key = "reconstruction_micro/" + entry["name"]
        assert data["contexts"][key]["entry"] == entry["name"]
        assert data["protocol"]["native_context"][key] == dict(
            threads=str(index + 1), qt_hash_seed=0)
        assert data["rows"][index]["id"] == entry["name"] + "/frame"
        assert data["rows"][index]["metrics"]["actors"] == 10 + index
        assert data["rows"][index]["metrics"]["views"] == 2
    assert not (tmp_path / "out-reconstruction_micro.json").exists()
    assert compare(data, data)["verdict"] == "PASS"
    different_seed = json.loads(json.dumps(data))
    different_seed["protocol"]["native_context"][key]["qt_hash_seed"] = 1
    assert "Protocol mismatch" in compare(data, different_seed)["failures"]
    assert runner.comparison_view(
        data,
        ["reconstruction_micro"
        ])["protocol"]["native_context"] == data["protocol"]["native_context"]
    # Repeated runs must replace each entry's own receipt and preserve siblings.
    calls.clear()
    assert runner.run(args, [])["contexts"] == data["contexts"]


@pytest.mark.parametrize("label_flag,label", [("--exclude-labels", "graphics"),
                                              ("--include-labels", "headless")])
def test_all_suites_skip_filtered_graphics_lane(tmp_path, monkeypatch,
                                                label_flag, label):
    import runner
    entries = custom_catalog(tmp_path)
    entries[0].update(suite="vtkengine", labels=["headless"])
    entries[1].update(suite="multiview", labels=["graphics"])
    (tmp_path / "benchmarks/catalog-.json").write_text(json.dumps(entries))
    calls = []

    def execute(command, log, env, *args, **kwargs):
        calls.append(command)
        raw = Path(
            next(
                token.split("=", 1)[1]
                for token in command
                if token.startswith("--benchmark_out=")))
        raw.write_text(
            json.dumps(
                dict(context=dict(mode="headless"),
                     benchmarks=[dict(name="work", real_time=1)])))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "all", "--build",
        str(tmp_path), "--mode", "micro", "--output",
        str(tmp_path / "out.json"), label_flag, label
    ])
    data = runner.run(args, [])
    assert data["verdict"] == "PASS" and len(calls) == 1
    assert data["contexts"] == {"vtkengine_micro": dict(mode="headless")}
    assert [row["id"] for row in data["rows"]] == ["work"]
    assert data["rows"][0]["lane"] == "vtkengine_micro"
    args.suite = "multiview"
    assert runner.run(args, [])["verdict"] == "FAIL"


def test_runtime_extra_library_directories(tmp_path, monkeypatch):
    import runner
    monkeypatch.delenv("AICORE_BUILD_CONFIG", raising=False)
    monkeypatch.setattr(runner.sys, "platform", "linux")
    folders = [tmp_path / name for name in ("vtk", "qt", "one", "two")]
    for folder in folders:
        folder.mkdir()
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks/runtime-Release.json").write_text(
        json.dumps(
            dict(VTK_LIBRARY_DIR=str(folders[0]),
                 QT_LIBRARY_DIR=str(folders[1]),
                 BENCHMARK_EXTRA_LIB_DIRS=";".join(map(str, folders[2:])) +
                 ":" + str(folders[0]) + ";" + str(tmp_path / "missing"))))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/library")
    args = parser().parse_args(["--build", str(tmp_path)])
    env = runner._build_runtime_env(args)
    assert env["LD_LIBRARY_PATH"].split(":") == [
        *map(str, folders), "/existing/library"
    ]
    assert env["VTK_LIBRARY_DIR"] == str(folders[0])


def test_google_render_counters():
    row = google_rows(
        dict(benchmarks=[
            dict(name="frame",
                 real_time=10,
                 time_unit="ms",
                 render_call_ms=7,
                 completion_wait_ms=3,
                 actors=601,
                 views=2)
        ]), "vtkengine_micro")[0]
    assert row["metrics"] == dict(real_time_ms=10,
                                  render_call_ms=7,
                                  completion_wait_ms=3,
                                  actors=601,
                                  views=2)


@pytest.mark.parametrize("metric",
                         ["cv_pct", "iqr_ms", "native/cv_pct", "native/iqr_ms"])
def test_dispersion_is_diagnostic(metric):
    assert direction(metric) == 0
    before, after = receipt(1, metric), receipt(100, metric)
    after["rows"][0]["stability"] = {"noisy": True}
    result = compare(before, after)
    assert result["verdict"] == "PASS"
    assert result["rows"][0]["direction"] == 0
    assert result["noisy_metrics"] == ["cpp_micro/model"]
    assert "## Noisy metrics" in markdown(result)
    after["rows"][0]["metrics"][metric] = float("nan")
    assert compare(before, after)["verdict"] == "FAIL"


@pytest.mark.parametrize("metric", [
    "real_time_ms", "cpu_time_ms", "p50_ms", "p95_ms", "fps",
    "items_per_second", "peak_rss_mib"
])
def test_performance_checks_remain_directional(metric):
    sign = direction(metric)
    assert sign != 0
    assert compare(receipt(10, metric), receipt(10 - 2 * sign,
                                                metric))["verdict"] == "FAIL"


@pytest.mark.parametrize(
    "folder", ["libs/VtkEngine", "app", "plugins/core/Standard/qAnyLabeling"])
@pytest.mark.parametrize(
    "filename,source",
    [("example.cpp", "#include <benchmark/benchmark.h>"),
     ("CMakeLists.txt", "add_executable(bench_example example.cpp)")])
def test_expanded_production_boundaries(tmp_path, folder, filename, source):
    owner = tmp_path / folder
    owner.mkdir(parents=True)
    (owner / filename).write_text(source)
    issues = boundary_checker().check(tmp_path)
    assert len(issues) == 1 and folder in issues[0]
    (owner / filename).unlink()
    # Correctness performance probes remain in their existing owning test suite.
    (owner / "test_facet_scene_perf.cpp"
    ).write_text("// Correctness probe, no benchmark dependency.\n")
    assert boundary_checker().check(tmp_path) == []


def test_final_multi_suite_catalog_discovery(tmp_path, monkeypatch, capsys):
    import runner
    entries = custom_catalog(tmp_path)
    entries = [
        dict(entries[0], name=suite + "_cpp_micro", suite=suite, labels=labels)
        for suite, labels in [(
            "aicore", ["headless"]), (
                "vtkengine",
                ["headless"]), ("multiview",
                                ["graphics"]), ("annotation", ["headless"])]
    ]
    (tmp_path / "benchmarks/catalog-.json").write_text(json.dumps(entries))
    catalog_path = tmp_path / "catalog.json"
    assert main([
        "--build",
        str(tmp_path), "--list-catalog", "--output",
        str(catalog_path)
    ]) == 0
    catalog = json.loads(catalog_path.read_text())
    assert {entry["suite"] for entry in catalog
           } == {"aicore", "vtkengine", "multiview", "annotation"}
    calls = []

    def execute(command, log, env, *args, **kwargs):
        calls.append(command)
        raw = Path(
            next(
                token.split("=", 1)[1]
                for token in command
                if token.startswith("--benchmark_out=")))
        raw.write_text(
            json.dumps(
                dict(
                    context={},
                    benchmarks=[dict(name="work", real_time=1,
                                     time_unit="ms")])))
        return 0

    monkeypatch.setattr(runner, "execute", execute)
    args = parser().parse_args([
        "--suite", "all", "--mode", "micro", "--exclude-labels", "graphics",
        "--build",
        str(tmp_path), "--output",
        str(tmp_path / "all.json")
    ])
    data = runner.run(args, [])
    assert data["verdict"] == "PASS" and len(calls) == 3
    assert {row["lane"] for row in data["rows"]
           } == {"cpp_micro", "vtkengine_micro", "annotation_micro"}


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_skip_metrics_cannot_pass(side):
    baseline, candidate = receipt(), receipt()
    source = baseline if side == "baseline" else candidate
    source["rows"][0]["status"] = "SKIP"
    assert compare(baseline, candidate)["verdict"] == "INCOMPLETE"
    data = report({})
    data["rows"] = source["rows"]
    assert finalize(data)["verdict"] == "INCOMPLETE"
    reasons = list(data["incomplete_reasons"])
    assert finalize(data)["incomplete_reasons"] == reasons


@pytest.mark.parametrize("fast", [False, True])
def test_cvviewer_python_forwards_fast(tmp_path, monkeypatch, fast):
    import runner
    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps(
            dict(verdict="PASS", rows=[], failures=[], incomplete_reasons=[])))
    commands = []
    monkeypatch.setattr(
        runner, "execute",
        lambda command, *args, **kwargs: commands.append(command) or 0)
    args = SimpleNamespace(python_executable=sys.executable,
                           isolated_python=False,
                           backend="cpu",
                           filter=None,
                           fast=fast)
    runner._run_cvviewer_python_lane(args, [], "cvviewer_python", raw,
                                     tmp_path / "run.log", None, report({}), 1)
    assert ("--fast" in commands[0]) == fast


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_execute_timeout_kills_grandchild(tmp_path):
    import runner
    import time
    ready = tmp_path / "ready"
    survivor = tmp_path / "survivor"
    grandchild = ("import signal,time,pathlib; "
                  "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                  f"pathlib.Path({str(ready)!r}).touch(); "
                  "time.sleep(2); "
                  f"pathlib.Path({str(survivor)!r}).touch()")
    parent = ("import subprocess,sys,time,pathlib; "
              f"subprocess.Popen([sys.executable, '-c', {grandchild!r}]); "
              f"p=pathlib.Path({str(ready)!r}); "
              "time.sleep(20)")
    with pytest.raises(TimeoutError):
        runner.execute([sys.executable, "-c", parent],
                       tmp_path / "timeout.log",
                       timeout=1)
    assert ready.exists(), "grandchild must start before the timeout"
    time.sleep(1.5)
    assert not survivor.exists(), "grandchild survived timeout cleanup"
    assert "process group terminated" in (tmp_path / "timeout.log").read_text()


@pytest.mark.parametrize('explicit', [None, 'filter', 'benchmark-arg'])
def test_pr_fast_cvviewer_core_filter(tmp_path, monkeypatch, explicit):
    import runner
    args = parser().parse_args(
        ['--build', str(tmp_path), '--preset', 'pr-fast'])
    if explicit == 'filter':
        args.filter = 'custom'
    elif explicit:
        args.benchmark_arg = ['--benchmark_filter=custom']
    calls = []
    monkeypatch.setattr(
        runner, 'catalog_micro_lanes', lambda _: {
            'cvviewer_micro':
                [dict(name='cvviewer', command=['binary'], labels=[])]
        })

    def execute(command, *unused, **kwargs):
        calls.append(command)
        output = next(
            t.split('=', 1)[1]
            for t in command
            if t.startswith('--benchmark_out='))
        Path(output).write_text(
            json.dumps(
                dict(context={}, benchmarks=[dict(name='custom',
                                                  real_time=1)])))
        return 0

    monkeypatch.setattr(runner, '_run_cvviewer_micro', execute)
    data = dict(protocol={}, rows=[])
    runner._run_cpp_micro_lane(args, [], 'cvviewer_micro',
                               tmp_path / 'raw.json', tmp_path / 'raw.log', {},
                               data, 240)
    filters = [t for t in calls[0] if t.startswith('--benchmark_filter=')]
    assert filters == [
        '--benchmark_filter=' +
        ('custom' if explicit else runner.PR_FAST_CVVIEWER_FILTER)
    ]
    pattern = re.compile(runner.PR_FAST_CVVIEWER_FILTER)
    for name in ('ParallelForScalar/CPU100',
                 'BinaryEW/Add__CUDA_Float32__100000',
                 'UnaryEW/Sqrt__CPU_Float32__100000',
                 'HashInsertInt/HashBackendType::TBB_100000_1',
                 'HashInsertInt/HashBackendType::Slab_100000_4',
                 'NNS_KnnSearch/CUDA_10000_k8/real_time',
                 'BM_TestKDTreeLine0/32/1024'):
        assert pattern.fullmatch(name)
    for name in ('LoadDataset/CPU', 'BenchmarkDopplerICP/CPU',
                 'NNS_KnnBuild/CPU_10000'):
        assert not pattern.fullmatch(name)


def test_trend_chronology_and_cli(tmp_path, capsys):
    from scorecard import build_trend_report, TREND_SCHEMA
    receipts = []
    for i, value in enumerate((10, 12, 9)):
        data = receipt(value)
        data['metadata'] = dict(revision=str(i),
                                timestamp=f'2026-12-{10+i}T00:00:00+00:00',
                                platform='host')
        data['protocol']['preset'] = 'pr-fast'
        receipts.append(data)
    trend = build_trend_report(receipts[::-1])
    assert trend['schema'] == TREND_SCHEMA
    assert trend['verdict'] == 'PASS'
    row = trend['rows'][0]
    assert [v['value'] for v in row['values']] == [10, 12, 9]
    assert row['latest_vs_previous_pct'] == -25
    assert row['latest_vs_first_pct'] == -10
    inputs = []
    for i, data in enumerate(receipts):
        path = tmp_path / f'run{i}.json'
        path.write_text(json.dumps(data))
        inputs.append(str(path))
    output = tmp_path / 'trend.json'
    assert main(['--trend', *inputs, '--output', str(output)]) == 0
    assert json.loads(output.read_text())['schema'] == TREND_SCHEMA
    assert '| Measurement |' in output.with_suffix('.md').read_text()
    assert 'cpp_micro/model' in capsys.readouterr().out


@pytest.mark.parametrize('change', ['missing', 'skip', 'platform', 'preset'])
def test_trend_does_not_bridge_incomparable_observations(change):
    from scorecard import build_trend_report
    a, b = receipt(), receipt(12)
    if change == 'missing':
        b['rows'] = []
    elif change == 'skip':
        b['rows'][0]['status'] = 'SKIP'
    elif change == 'platform':
        b['metadata'] = dict(platform='different')
    else:
        b['protocol']['preset'] = 'different'
    result = build_trend_report([a, b])
    assert result['rows'][0]['latest_vs_previous_pct'] is None
    if change in ('missing', 'skip'):
        assert result['verdict'] == 'INCOMPLETE'
