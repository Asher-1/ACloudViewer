# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Unified benchmark entry. Numerical gates belong to validate_all.py."""
from pathlib import Path
import argparse
import copy
import json
import os
import math
import re
import shutil
import signal
import time
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare
from scorecard import build_leaderboard, write_leaderboard, build_trend_report, write_trend_report
from schema import ROOT, atomic_write_text, adapt_validation, finalize, google_rows, report, runtime_hashes, write_report

LANES = {
    "cpp_micro", "cpp_gate", "python_micro", "python_session", "python_models",
    "cvviewer_micro", "cvviewer_python"
}

# Capture names are owned by the native suite. Hash maps label CPU as TBB.
PR_FAST_CVVIEWER_FILTER = (
    r"^(ParallelForScalar/CPU100|"
    r"BinaryEW/Add__(CPU|CUDA)_Float32__100000|"
    r"UnaryEW/Sqrt__(CPU|CUDA)_Float32__100000|"
    r"HashInsertInt/HashBackendType::(TBB|Slab|StdGPU)_100000_[0-9]+|"
    r"NNS_KnnSearch/(CPU|CUDA).*|BM_TestKDTreeLine0/32/1024)$")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--suite", default="aicore")
    p.add_argument("--mode",
                   choices=("micro", "gate", "matrix", "python", "cpp", "both",
                            "ab", "upgrade"),
                   default="micro")
    p.add_argument("--lanes")
    p.add_argument("--preset", choices=("smoke", "pr-fast", "release"))
    p.add_argument("--include-labels")
    p.add_argument("--exclude-labels")
    p.add_argument("--lane-timeout", type=float)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--filter")
    p.add_argument("--build", type=Path)
    baseline = p.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-build", type=Path)
    baseline.add_argument("--baseline", type=Path)
    p.add_argument("--python-executable", default=sys.executable)
    p.add_argument("--isolated-python", action="store_true")
    p.add_argument("--verify-runtime-identity", action="store_true")
    p.add_argument("--backend", default="cpu")
    p.add_argument("--profile",
                   choices=("developer", "release"),
                   default="developer")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--threshold", type=float, default=5)
    p.add_argument("--noise-floor", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=None)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--compare-only", nargs=2, type=Path)
    modes.add_argument("--leaderboard", nargs="+", type=Path)
    modes.add_argument("--trend", nargs="+", type=Path)
    modes.add_argument("--list-catalog", action="store_true")
    p.add_argument("--label", action="append")
    p.add_argument("--output", type=Path)
    p.add_argument("--benchmark-arg", action="append", default=[])
    return p


def catalog_micro_lanes(build):
    if not build:
        return {}
    _, entries = read_catalog(build)
    suites = {}
    for entry in entries:
        if entry["kind"] == "micro":
            suite = entry["suite"]
            lane = "cpp_micro" if suite == "aicore" else suite + "_micro"
            suites.setdefault(lane, []).append(entry)
    return suites


def validate_options(args):
    if args.preset == "release":
        if args.fast:
            raise ValueError("--preset release cannot be combined with --fast")
        args.profile = "release"
    elif args.preset in ("smoke", "pr-fast"):
        args.fast = True
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.suite):
        raise ValueError("Invalid suite identifier: " + args.suite)
    if args.lane_timeout is not None and (not math.isfinite(args.lane_timeout)
                                          or args.lane_timeout < 0):
        raise ValueError("--lane-timeout must be finite and nonnegative")
    if args.filter is not None:
        re.compile(args.filter)


def selection(args):
    validate_options(args)
    if args.lanes:
        lanes = args.lanes.split(",")
    elif args.mode == "micro":
        lanes = ["cpp_micro"]
    elif args.mode == "ab":
        lanes = ["cpp_micro", "cpp_gate"]
    elif args.mode in ("gate", "matrix", "upgrade"):
        lanes = ["cpp_gate"]
    elif args.mode == "python":
        lanes = ["python_micro", "python_session"
                ] + ([] if args.preset == "pr-fast" else ["python_models"])
    elif args.mode == "cpp":
        lanes = ["cpp_micro", "cpp_gate"]
    else:
        lanes = ["cpp_micro", "python_micro"]
    if not args.lanes and args.preset == "smoke" and args.suite == "aicore":
        lanes = ["cpp_micro", "python_micro"
                ] if args.mode == "both" else ["cpp_micro"]
    if not args.lanes and args.preset == "pr-fast" and args.suite == "aicore" and args.mode == "both":
        lanes = ["cpp_micro", "python_micro", "python_session"]
    if args.suite == "cvviewer":
        if not args.lanes:
            lanes = (["cvviewer_python"] if args.mode == "python" else
                     ["cvviewer_micro", "cvviewer_python"]
                     if args.mode == "both" else ["cvviewer_micro"])
    elif args.suite == "all" and not args.lanes:
        lanes.append("cvviewer_micro")
    custom = args.suite not in ("aicore", "cvviewer", "all")
    discovered = catalog_micro_lanes(
        args.build) if custom or args.suite == "all" else {}
    if not args.lanes and args.mode in ("micro", "ab", "cpp", "both"):
        if custom:
            lanes = [args.suite + "_micro"]
        elif args.suite == "all":
            # Enabled suites come from this build, including builds without AICore.
            lanes = (list(discovered) if args.build and args.mode == "micro"
                     else list(dict.fromkeys(lanes + list(discovered))))
    registered = LANES | set(discovered)
    if not lanes or set(lanes) - registered or len(lanes) != len(set(lanes)):
        raise ValueError("Select unique registered lanes: " +
                         ",".join(sorted(LANES)))
    if args.suite == "aicore" and any(
            lane.startswith("cvviewer_")
            for lane in lanes) or args.suite == "cvviewer" and any(
                not lane.startswith("cvviewer_") for lane in lanes):
        raise ValueError("Lane does not belong to selected suite")
    if custom and any(lane != args.suite + "_micro" for lane in lanes):
        raise ValueError("Lane does not belong to selected suite")
    if args.baseline_build and set(lanes) <= {
            "python_micro", "python_session", "python_models", "cvviewer_python"
    }:
        raise ValueError(
            "--baseline-build cannot switch an installed wheel; use --baseline <before.json> instead"
        )
    return lanes


def execute(command, log, env=None, cwd=None, timeout=None):
    with Path(log).open("w") as stream:
        options = dict(start_new_session=True) if os.name == "posix" else dict(
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        proc = subprocess.Popen(list(map(str, command)),
                                stdout=stream,
                                stderr=subprocess.STDOUT,
                                env=env,
                                cwd=cwd,
                                **options)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                # Give descendants time to exit even if the direct child exits first.
                time.sleep(.2)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            proc.wait()
            stream.write(
                f"\nTimed out after {timeout}s; process group terminated\n")
            raise TimeoutError(
                f"Timed out after {timeout}s; see {log}") from error


def read_catalog(build):
    catalogs = sorted((build / "benchmarks").glob("catalog-*.json"))
    config = os.environ.get("AICORE_BUILD_CONFIG", "")
    preferred = build / "benchmarks" / ("catalog-" + config + ".json")
    if preferred.exists():
        catalogs = [preferred]
    if len(catalogs) != 1:
        raise ValueError(
            "Select exactly one generated benchmark catalog/config")
    return catalogs[0], json.loads(catalogs[0].read_text())


def catalog_entry(build, name):
    catalog, entries = read_catalog(build)
    for row in entries:
        if row["name"] == name:
            return row
    raise ValueError(f"Benchmark {name!r} not found in {catalog}")


def option_value(tokens, index):
    if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
        raise ValueError("Missing value for " + tokens[index])
    return tokens[index + 1]


def micro_arguments(args):
    options = list(args.benchmark_arg)
    supplied = {token.split("=")[0] for token in options}
    if args.fast and "--benchmark_min_time" not in supplied:
        options.append("--benchmark_min_time=0.05")
    if args.preset == "release":
        for option, value in (("--benchmark_min_time", "1"),
                              ("--benchmark_repetitions", "7")):
            if option not in supplied:
                options.append(option + "=" + value)
    if args.filter and "--benchmark_filter" not in supplied:
        options.append("--benchmark_filter=" + args.filter)
    return options


def _build_runtime_env(args):
    env = os.environ.copy()
    if args.build:
        config = os.environ.get("AICORE_BUILD_CONFIG", "")
        runtime_file = args.build / "benchmarks" / ("runtime-" + config +
                                                    ".json")
        candidates = list((args.build / "benchmarks").glob("runtime-*.json"))
        if not runtime_file.exists() and len(candidates) == 1:
            runtime_file = candidates[0]
        if runtime_file.exists():
            env.update(json.loads(runtime_file.read_text()))
            if not config:
                config = runtime_file.stem.removeprefix("runtime-")
        folders = [
            args.build.resolve() / "bin" / config,
            args.build.resolve() / "bin"
        ]
        folders += [
            Path(folder)
            for key in ("AICORE_QT_LIBRARY_DIR", "AICORE_CUDA_LIBRARY_DIR",
                        "VTK_LIBRARY_DIR", "QT_LIBRARY_DIR",
                        "BENCHMARK_EXTRA_LIB_DIRS")
            for folder in env.get(key, "").replace(";", os.pathsep).split(
                os.pathsep)
            if folder
        ]
        variable = "PATH" if sys.platform == "win32" else "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        paths = [str(path) for path in folders if path.is_dir()]
        env[variable] = os.pathsep.join(
            dict.fromkeys(paths + [env.get(variable, "")]))
    return env


def _runtime_hashes(env):
    variable = "PATH" if sys.platform == "win32" else "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    hashes = {}
    for folder in env.get(variable, "").split(os.pathsep):
        if folder:
            for name, sha in runtime_hashes(folder).items():
                hashes.setdefault(name, sha)
    return hashes


def _run_cvviewer_micro(command, raw, log, env, cwd, timeout, backend):
    """Intersect the native Google Benchmark filter with the requested device.

    Discover names using the binary's own regex engine (POSIX on Unix). CUDA
    hash-map captures use Slab/StdGPU rather than CUDA in their names. Bounded
    batches also keep the exact-name filters within Windows command limits.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("CVViewer tensors support cpu/cuda, not " + backend)
    listing = log.with_name(log.stem + "-list.log")
    status = execute(command + ["--benchmark_list_tests=true"],
                     listing,
                     env,
                     cwd,
                     timeout=timeout)
    if status:
        raise RuntimeError(f"CVViewer discovery exited {status}; see {listing}")
    names = [
        line.strip()
        for line in listing.read_text().splitlines()
        if re.match(r"^[A-Za-z_][A-Za-z_0-9:]*/", line)
    ]
    selected = [
        name for name in names
        if bool(re.search(r"CUDA|Slab|StdGPU", name)) == (backend == "cuda")
    ]
    if not selected:
        raise ValueError(
            "No CVViewer benchmarks match the filter and backend " + backend)
    base = []
    skip = False
    for token in command:
        if skip:
            skip = False
            continue
        if token in ("--benchmark_filter", "--benchmark_out"):
            skip = True
        elif not token.startswith(("--benchmark_filter=", "--benchmark_out=")):
            base.append(token)
    batches = [[]]
    size = 0
    for name in selected:
        # Escape only regex metacharacters shared by POSIX and std::regex.
        escaped = re.sub(r"([.\\^$*+?{}\[\]()|])", r"\\\1", name)
        if size + len(escaped) > 8000 and batches[-1]:
            batches.append([])
            size = 0
        batches[-1].append(escaped)
        size += len(escaped) + 1
    measurements = None
    for index, batch in enumerate(batches):
        batch_raw = raw.with_name(f"{raw.stem}-batch{index}.json")
        batch_log = log.with_name(f"{log.stem}-batch{index}.log")
        batch_raw.unlink(missing_ok=True)
        status = execute(base + [
            "--benchmark_out=" + str(batch_raw),
            "--benchmark_filter=^(" + "|".join(batch) + ")$"
        ],
                         batch_log,
                         env,
                         cwd,
                         timeout=timeout)
        if status:
            raise RuntimeError(f"CVViewer exited {status}; see {batch_log}")
        chunk = json.loads(batch_raw.read_text())
        if measurements is None:
            measurements = chunk
        else:
            measurements["benchmarks"].extend(chunk["benchmarks"])
    measurements["context"]["device"] = backend
    raw.write_text(json.dumps(measurements, indent=2) + "\n")
    log.write_text("\n".join(
        str(log.with_name(f"{log.stem}-batch{i}.log"))
        for i in range(len(batches))) + "\n")
    return 0


def _run_cpp_micro_lane(args, passthrough, lane, raw, log, env, data, timeout):
    child_verdict = None
    if not args.build:
        raise ValueError("C++ benchmarks require --build")
    entries = catalog_micro_lanes(args.build).get(lane, [])
    entries = [
        entry for entry in entries
        if (not args.include_labels or set(args.include_labels.split(",")) &
            set(entry.get("labels", []))) and not (set(
                (args.exclude_labels or "").split(",")) &
                                                   set(entry.get("labels", [])))
    ]
    if not entries:
        if args.suite == "all":
            return 0, None
        raise ValueError("No registered micro benchmarks for " + lane)
    data["protocol"]["benchmark_args"] = micro_arguments(args)
    for entry in entries:
        if args.suite != "all" and lane not in (
                "cpp_micro", "cvviewer_micro") and args.backend != "cpu":
            raise ValueError(entry["name"] + " has no " + args.backend +
                             " compute backend; select aicore or cvviewer")
        entry_raw = raw.with_name(f"{raw.stem}-{entry['name']}.json") if len(
            entries) > 1 else raw
        entry_log = log.with_name(f"{log.stem}-{entry['name']}.log") if len(
            entries) > 1 else log
        entry_raw.unlink(missing_ok=True)
        command = entry["command"] + [
            "--benchmark_out=" + str(entry_raw), "--benchmark_out_format=json"
        ] + data["protocol"]["benchmark_args"]
        if lane == "cvviewer_micro" and args.preset == "smoke" and not args.filter and not any(
                token.startswith("--benchmark_filter")
                for token in args.benchmark_arg):
            # Avoid data downloads and large tensor allocations in CI smoke.
            command += [
                "--benchmark_filter=^(ParallelForScalar/CPU100|"
                "BinaryEW/Add__(CPU|CUDA)_Float32__100)$"
            ]
        if lane == "cvviewer_micro" and args.preset == "pr-fast" and not args.filter and not any(
                token.split("=")[0] == "--benchmark_filter"
                for token in args.benchmark_arg):
            command += ["--benchmark_filter=" + PR_FAST_CVVIEWER_FILTER]
        if lane == "cpp_micro":
            command += ["--aicore-device=" + args.backend]
            for i, token in enumerate(passthrough):
                if token == "--threads":
                    command += [
                        "--aicore-threads=" + option_value(passthrough, i)
                    ]
                elif token.startswith("--threads="):
                    command += ["--aicore-threads=" + token.split("=", 1)[1]]
        entry_env = env.copy()
        # Keep QHash/QSet workloads identical across benchmark processes.
        entry_env["QT_HASH_SEED"] = "0"
        if "graphics" in entry.get(
                "labels",
            []) and sys.platform == "linux" and not entry_env.get("DISPLAY"):
            if not shutil.which("xvfb-run"):
                raise RuntimeError(
                    "Graphics benchmark requires DISPLAY or xvfb-run")
            command = ["xvfb-run", "-a"] + command
            entry_env["QT_QPA_PLATFORM"] = "xcb"
        status = _run_cvviewer_micro(
            command, entry_raw, entry_log, entry_env,
            entry.get("working_directory") or None, timeout,
            args.backend) if lane == "cvviewer_micro" else execute(
                command,
                entry_log,
                entry_env,
                entry.get("working_directory") or None,
                timeout=timeout)
        if status:
            raise RuntimeError(
                f"{entry['name']} exited {status}; see {entry_log}")
        measurements = json.loads(entry_raw.read_text())
        context = measurements.get("context", {})
        context_key = f"{lane}/{entry['name']}" if len(entries) > 1 else lane
        data.setdefault("contexts", {})[context_key] = context
        data["protocol"].setdefault("native_context", {})[context_key] = dict(
            qt_hash_seed=0,
            **{
                key: context[key]
                for key in ("aicore_abi", "device", "threads", "image")
                if key in context
            })
        rows = google_rows(measurements, lane)
        if len(entries) > 1:
            for row in rows:
                row["id"] = entry["name"] + "/" + row["id"]
        data["rows"].extend(rows)
    return status, child_verdict


def _run_cpp_gate_lane(args, passthrough, lane, raw, log, env, data, timeout):
    child_verdict = None
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(
        "aicore_benchmark_adapter",
        ROOT / "benchmarks/aicore/run_aicore_benchmarks.py")
    adapter = module_from_spec(spec)
    spec.loader.exec_module(adapter)
    gate_args = copy.copy(args)
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        if baseline.get("schema") == "cloudviewer.benchmark.v1":
            if "validation" not in baseline:
                raise ValueError(
                    "Gate baseline report is missing validation owner_report")
            gate_args.baseline = raw.with_name(raw.stem + "-baseline.json")
            gate_args.baseline.write_text(json.dumps(baseline["validation"]))
    status = execute(adapter.gate_command(
        gate_args, passthrough +
        (["--tasks", "yolo,rmbg,aliked"] if args.preset == "pr-fast" and
         not any(t.split("=")[0] == "--tasks" for t in passthrough) else []),
        raw),
                     log,
                     env,
                     timeout=timeout)
    if "--list" in passthrough and status == 0:
        data["listing"] = log.read_text()
        data["incomplete_reasons"].append(
            "Listing only; no measurements executed")
        return status, None
    owner = adapt_validation(json.loads(raw.read_text()))
    child_verdict = owner["verdict"]
    if child_verdict == "FAIL":
        data["failures"].append("Numerical gate verdict: FAIL")
    data["validation"] = owner["owner_report"]
    data["rows"].extend(owner["rows"])
    data["failures"].extend(owner["failures"])
    data["incomplete_reasons"].extend(owner["incomplete_reasons"])
    if owner["verdict"] != "PASS" and not owner["failures"] and not owner[
            "incomplete_reasons"]:
        data["incomplete_reasons"].append("Owner verdict: " + owner["verdict"])
    return status, child_verdict


def _run_cvviewer_python_lane(args, passthrough, lane, raw, log, env, data,
                              timeout):
    child_verdict = None
    command = [args.python_executable]
    if args.isolated_python:
        command.append("-I")
    command += [
        str(ROOT / "benchmarks/python/cloudViewer_benchmark.py"), "--output",
        str(raw), "--backend", args.backend
    ]
    if args.filter:
        command += ["--filter", args.filter]
    if args.fast:
        command.append("--fast")
    status = execute(command, log, env, timeout=timeout)
    child = json.loads(raw.read_text())
    child_verdict = child["verdict"]
    for key in ("rows", "failures", "incomplete_reasons"):
        data[key].extend(child[key])
    return status, child_verdict


def _run_python_aicore_lane(args, passthrough, lane, raw, log, env, data,
                            timeout):
    child_verdict = None
    command = [args.python_executable]
    if args.isolated_python:
        command += ["-I"]
    command += [
        str(ROOT / "benchmarks/python/aicore_bench.py"), "--lane", {
            "python_micro": "micro",
            "python_session": "session",
            "python_models": "models"
        }[lane], "--device", args.backend, "--output",
        str(raw)
    ]
    # Shared model/run options are passed unchanged to the Python lane.
    allowed = {
        "--tasks", "--models", "--threads", "--repeats", "--warmup-runs",
        "--inference-runs", "--data-root", "--model-path", "--image"
    }
    i = 0
    while i < len(passthrough):
        option = passthrough[i].split("=")[0]
        if option in allowed:
            command.append(passthrough[i])
            if "=" not in passthrough[i]:
                command.append(option_value(passthrough, i))
                i += 1
        elif option == "--offline":
            command.append("--offline")
        i += 1
    if args.preset == "pr-fast" and lane == "python_session" and not any(
            t.split("=")[0] == "--tasks" for t in passthrough):
        command += ["--tasks", "tracking"]
    if args.fast:
        provided = {token.split("=")[0] for token in passthrough}
        for option, value in (("--repeats", "2"), ("--warmup-runs", "0"),
                              ("--inference-runs", "1")):
            if option not in provided:
                command += [option, value]
    if args.verify_runtime_identity:
        command += ["--native-build", str(args.build)]
    if args.filter:
        command += ["--filter", args.filter]
    status = execute(command, log, env, timeout=timeout)
    child = json.loads(raw.read_text())
    child_verdict = child["verdict"]
    data["rows"].extend(child["rows"])
    data["failures"].extend(child["failures"])
    data["incomplete_reasons"].extend(child["incomplete_reasons"])
    return status, child_verdict


def run(args, passthrough):
    lanes = selection(args)
    if args.verify_runtime_identity and not args.build:
        raise ValueError("Runtime identity requires --build")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = report(
        dict(suite=args.suite,
             lanes=lanes,
             backend=args.backend,
             profile=args.profile,
             options=passthrough,
             benchmark_args=args.benchmark_arg,
             fast=args.fast,
             **({
                 "filter": args.filter
             } if args.filter else {})), args.build)
    for key in ("preset", "include_labels", "exclude_labels"):
        if getattr(args, key):
            data["protocol"][key] = getattr(args, key)
    env = _build_runtime_env(args)
    data["metadata"]["runtime_sha256"] = _runtime_hashes(env)
    for lane in lanes:
        raw = args.output.with_name(args.output.stem + "-" + lane + ".json")
        log = raw.with_suffix(".log")
        try:
            child_verdict = None
            raw.unlink(missing_ok=True)
            helper = (_run_cpp_gate_lane
                      if lane == "cpp_gate" else _run_cvviewer_python_lane
                      if lane == "cvviewer_python" else _run_python_aicore_lane
                      if lane.startswith("python_") else _run_cpp_micro_lane)
            timeout = args.lane_timeout
            if timeout is None:
                timeout = None if lane == "cpp_gate" else 1800.0
            status, child_verdict = helper(args, passthrough, lane, raw, log,
                                           env, data, timeout or None)
            if status:
                # Owner INCOMPLETE is preserved; crashes and failed commands fail.
                if child_verdict != "INCOMPLETE":
                    data["failures"].append(lane + " exited " + str(status) +
                                            "; see " + str(log))
        except Exception as error:
            data["failures"].append(lane + ": " + str(error))
    after = _runtime_hashes(env)
    if after != data["metadata"]["runtime_sha256"]:
        data["metadata"]["runtime_sha256_after"] = after
        data["failures"].append("AICore/ggml runtime changed during execution")
    return finalize(data)


def comparison_view(data, lanes):
    """Project mixed receipts onto non-gate lanes without rewriting owner data."""
    view = dict(
        data,
        rows=[row for row in data["rows"] if row["lane"] in lanes],
        protocol=dict(data["protocol"]),
        failures=[
            reason for reason in data.get("failures", [])
            if reason == "" or not (str(reason).startswith(
                ("Numerical gate verdict:", "cpp_gate:",
                 "cpp_gate exited")) or any(
                     str(reason) == "Failed row: " + row["id"]
                     for row in data["rows"] if row["lane"] == "cpp_gate"))
        ],
        incomplete_reasons=list(data.get("incomplete_reasons", [])))
    view["protocol"]["lanes"] = lanes
    if "native_context" in view["protocol"]:
        view["protocol"]["native_context"] = {
            lane: context
            for lane, context in view["protocol"]["native_context"].items()
            if lane.split("/", 1)[0] in lanes
        }
    # Incomplete diagnostics cannot explain away a failing source verdict.
    if data.get("verdict") != "PASS" and not data.get("failures") and (
            data.get("verdict") == "FAIL" or
            not data.get("incomplete_reasons")):
        key = "failures" if data.get(
            "verdict") == "FAIL" else "incomplete_reasons"
        view[key].append("Source verdict: " + str(data.get("verdict")))
    return finalize(view)


def fold_comparison(data, comparison):
    """A comparison can only strengthen the combined verdict."""
    data["comparison"] = comparison
    for key in ("failures", "incomplete_reasons"):
        data[key].extend(
            "Comparison: " + str(reason) for reason in comparison[key])
    precedence = {"PASS": 0, "INCOMPLETE": 1, "FAIL": 2}
    data["verdict"] = max((data["verdict"], comparison["verdict"]),
                          key=precedence.__getitem__)


def derive_labels(paths):
    """Expand colliding stems only as far as needed, including the baseline."""
    if not paths:
        return []
    labels = [path.stem for path in paths]
    identical_stems = len(set(labels)) == 1
    for depth in range(1, max(len(path.parts) for path in paths)):
        duplicate = {label for label in labels if labels.count(label) > 1}
        if not duplicate:
            break
        for i, path in enumerate(paths):
            if labels[i] in duplicate:
                parent = "/".join(path.parent.parts[-depth:])
                labels[
                    i] = parent if identical_stems else parent + "/" + path.stem
    duplicate = {label for label in labels if labels.count(label) > 1}
    reserved = {label for label in labels if label and label not in duplicate}
    for i, label in enumerate(labels):
        if label in duplicate or not label:
            number = i + 1
            while f"label-{number}" in reserved:
                number += 1
            labels[i] = f"label-{number}"
            reserved.add(labels[i])
    return labels


def main(argv=None):
    cli = parser()
    args, passthrough = cli.parse_known_args(argv)
    validate_options(args)
    if not args.output and not args.list_catalog:
        cli.error("--output is required except with --list-catalog")
    if args.list_catalog:
        if not args.build:
            cli.error("--list-catalog requires --build")
        _, entries = read_catalog(args.build)
        print("| Name | Suite | Kind | Build targets | Description |")
        print("| --- | --- | --- | --- | --- |")
        for entry in entries:
            cells = [
                entry["name"], entry["suite"], entry["kind"],
                ", ".join(entry.get("build_targets", [])),
                entry.get("description", "")
            ]
            print("| " + " | ".join(
                str(cell).replace("|", "/").replace("\n", " ")
                for cell in cells) + " |")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(args.output, json.dumps(entries, indent=2) + "\n")
        return 0
    if args.trend:
        data = build_trend_report(
            [json.loads(path.read_text()) for path in args.trend],
            args.label if args.label is not None else derive_labels(args.trend))
        write_trend_report(data, args.output)
        print(args.output.with_suffix(".md").read_text(), end="")
    elif args.leaderboard:
        if len(args.leaderboard) < 2:
            cli.error(
                "--leaderboard requires a baseline and at least one candidate")
        baseline, *candidates = [
            json.loads(path.read_text()) for path in args.leaderboard
        ]
        automatic = derive_labels(args.leaderboard)
        baseline["label"] = automatic[0]
        labels = args.label if args.label is not None else automatic[1:]
        data = build_leaderboard(baseline,
                                 candidates,
                                 labels,
                                 args.threshold,
                                 args.noise_floor,
                                 alpha=args.alpha)
        write_leaderboard(data, args.output)
    elif args.compare_only:
        data = compare(*(json.loads(p.read_text()) for p in args.compare_only),
                       threshold=args.threshold,
                       noise_floor=args.noise_floor,
                       alpha=args.alpha)
    else:
        data = run(args, passthrough)
        lanes = [lane for lane in selection(args) if lane != "cpp_gate"]
        if lanes and (args.baseline or args.baseline_build):
            if args.baseline_build:
                before_args = copy.copy(args)
                before_args.build = args.baseline_build
                before_args.baseline_build = None
                before_args.lanes = ",".join(lanes)
                before_args.output = args.output.with_name(args.output.stem +
                                                           "-baseline.json")
                baseline = run(before_args, passthrough)
                write_report(baseline, before_args.output)
            else:
                baseline = json.loads(args.baseline.read_text())
            # Pure non-gate reports retain their original failure diagnostics.
            candidate = comparison_view(
                data, lanes) if "cpp_gate" in selection(args) else data
            if any(row["lane"] == "cpp_gate"
                   for row in baseline.get("rows", [])):
                baseline = comparison_view(baseline, lanes)
            fold_comparison(
                data,
                compare(baseline,
                        candidate,
                        args.threshold,
                        args.noise_floor,
                        alpha=args.alpha))
    if not args.leaderboard and not args.trend:
        write_report(data, args.output)
    print(data["verdict"] + ": " + str(args.output))
    return 0 if data["verdict"] == "PASS" or (
        data["verdict"] == "INCOMPLETE" and args.allow_incomplete and
        args.profile == "developer") else 1


if __name__ == "__main__":
    sys.exit(main())
