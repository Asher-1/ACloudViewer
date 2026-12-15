# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Shared benchmark receipts and lossless adapters; no numerical policy."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import statistics

SCHEMA = "cloudviewer.benchmark.v1"
ROOT = Path(__file__).resolve().parents[2]


def stability_stats(samples_ms):
    """Population dispersion with linearly interpolated quartiles."""
    values = sorted(samples_ms)
    n = len(values)

    def percentile(q):
        index = (n - 1) * q
        lower = int(index)
        return values[lower] + (values[min(lower + 1, n - 1)] -
                                values[lower]) * (index - lower)

    mean = statistics.mean(values) if n else 0.0
    cv = statistics.pstdev(values) / abs(mean) * 100 if mean else 0.0
    return dict(repetitions=n,
                cv_pct=cv,
                iqr_ms=percentile(.75) - percentile(.25) if n else 0.0,
                noisy=cv > 10.0)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def runtime_hashes(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return {}
    return {
        p.name: digest(p)
        for p in sorted(Path(folder).iterdir())
        if p.is_file() and p.name.lower().startswith(("libaicore", "aicore.dll",
                                                      "libggml", "ggml")) and
        (".so" in p.name or p.suffix.lower() in (".dll", ".dylib"))
    }


def verify_runtime_identity(installed, build):
    expected = runtime_hashes(installed)
    names = {"libAICore.so", "libAICore.dylib", "AICore.dll"}
    main = names.intersection(expected)
    if len(main) != 1:
        raise ValueError("Cannot identify installed AICore runtime")

    def matches(path, sha):
        if not path.is_file():
            return False
        if digest(path) == sha:
            return True
        if sys.platform != "linux" or path.read_bytes()[:4] != b"\x7fELF":
            return False
        patcher = shutil.which("patchelf")
        if not patcher:
            raise ValueError("Runtime identity replay requires patchelf")
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / path.name
            shutil.copyfile(path, copy)
            subprocess.run([patcher, "--set-rpath", "$ORIGIN",
                            str(copy)],
                           check=True,
                           capture_output=True)
            return digest(copy) == sha

    for runtime in (Path(build) / "bin").rglob(next(iter(main))):
        if all(matches(runtime.parent / n, sha) for n, sha in expected.items()):
            return expected
    raise ValueError("AICore and ggml runtime identity mismatch")


def metadata(build=None):

    def git(*args):
        result = subprocess.run(["git", "-C", str(ROOT), *args],
                                capture_output=True,
                                text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    manifest = ROOT / "3rdparty/llama/llama-patches/manifest.yaml"
    result = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        host=platform.node(),
        platform=platform.platform(),
        python=sys.version,
        revision=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        patch_manifest_sha256=digest(manifest) if manifest.is_file() else None)
    cache_values = {}
    if build and (Path(build) / "CMakeCache.txt").is_file():
        for line in (Path(build) / "CMakeCache.txt").read_text().splitlines():
            if ":" in line and "=" in line and not line.startswith(("#", "//")):
                key, value = line.split("=", 1)
                cache_values[key.split(":", 1)[0]] = value
    # CMake normally stores compiler identity outside CMakeCache.txt.
    if build:
        for info in sorted(
            (Path(build) / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake")):
            for key, value in re.findall(
                    r'set\((CMAKE_CXX_COMPILER_(?:ID|VERSION)) "([^"\n]*)"\)',
                    info.read_text()):
                cache_values.setdefault(key, value)
    result["build_type"] = os.environ.get(
        "AICORE_BUILD_CONFIG") or cache_values.get("CMAKE_BUILD_TYPE") or None
    result["compiler"] = " ".join(
        cache_values.get(key, "")
        for key in ("CMAKE_CXX_COMPILER_ID",
                    "CMAKE_CXX_COMPILER_VERSION")).strip() or None
    result["cpu_model"] = platform.processor()
    result["cpu_affinity"] = sorted(os.sched_getaffinity(0)) if hasattr(
        os, "sched_getaffinity") else None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        result["cpu_model"] = next(
            (line.split(":", 1)[1].strip()
             for line in cpuinfo.read_text().splitlines()
             if line.startswith("model name")), result["cpu_model"])
    result["gpu_info"] = None
    try:
        gpu = subprocess.run([
            "nvidia-smi", "--query-gpu=name,driver_version",
            "--format=csv,noheader"
        ],
                             capture_output=True,
                             text=True,
                             timeout=2)
        if gpu.returncode == 0:
            result["gpu_info"] = gpu.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    if build:
        result["build"] = str(Path(build).resolve())
        cache = Path(build) / "CMakeCache.txt"
        result["cache_sha256"] = digest(cache) if cache.exists() else None
        folders = [Path(build) / "bin" / os.environ["AICORE_BUILD_CONFIG"]
                  ] if os.environ.get("AICORE_BUILD_CONFIG") else []
        folders += [
            Path(build) / "bin" / config
            for config in ("Release", "RelWithDebInfo", "Debug", "MinSizeRel",
                           "")
        ]
        result["runtime_sha256"] = next((
            hashes for folder in folders if (hashes := runtime_hashes(folder))),
                                        {})
    return result


def report(protocol, build=None):
    return dict(schema=SCHEMA,
                protocol=protocol,
                metadata=metadata(build),
                rows=[],
                failures=[],
                incomplete_reasons=[],
                verdict="PASS")


def google_rows(data, lane):
    rows = []
    units = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1000}
    groups = {}
    for item in data.get("benchmarks", []):
        name = item.get("run_name", item["name"])
        if item.get("run_type") == "aggregate" and not item.get("run_name"):
            suffix = "_" + item.get("aggregate_name", "")
            if name.endswith(suffix):
                name = name[:-len(suffix)]
        groups.setdefault(name, []).append(item)
    for name, samples in groups.items():
        aggregates = {
            item.get("aggregate_name"): item
            for item in samples
            if item.get("run_type") == "aggregate"
        }
        if aggregates:
            item = aggregates.get("median", aggregates.get("mean"))
            if item is None:
                raise ValueError(
                    "Google Benchmark aggregates lack median/mean: " + name)
        else:
            item = samples[0]
        scale = units[item.get("time_unit", "ns")]
        metrics = {
            name + "_ms": item[name] * scale
            for name in ("real_time", "cpu_time")
            if name in item
        }
        metrics.update({
            k: v
            for k, v in item.items()
            if k.endswith("_ms") or k in ("items_per_second", "fps", "cv_pct",
                                          "peak_rss_mib", "actors", "views")
        })
        rows.append(
            dict(id=name,
                 lane=lane,
                 metrics=metrics,
                 status="FAIL" if any(
                     sample.get("error_occurred") for sample in samples) else
                 "PASS",
                 raw=dict(selected=item, repetitions=samples)
                 if aggregates else item))
        repetitions = [
            sample["real_time"] * units[sample.get("time_unit", "ns")]
            for sample in samples
            if sample.get("run_type") != "aggregate" and "real_time" in sample
        ]
        within_run_cv = [
            sample["cv_pct"]
            for sample in samples
            if sample.get("run_type") != "aggregate" and "cv_pct" in sample
        ]
        if len(repetitions) >= 2:
            rows[-1]["samples_ms"] = repetitions
        if len(repetitions) >= 2 or within_run_cv:
            stability = stability_stats(repetitions)
            if within_run_cv:
                stability["within_run_cv_pct"] = max(within_run_cv)
                stability["noisy"] |= stability["within_run_cv_pct"] > 10.0
            rows[-1]["stability"] = stability
    if not rows:
        raise ValueError("Google Benchmark returned no measurements")
    return rows


def adapt_validation(data):
    # Preserve accuracy, failures, coverage, and interleaved A/B verbatim.
    statuses = {
        "pass": "PASS",
        "fail": "FAIL",
        "unstable": "FAIL",
        "skipped": "SKIP",
        "vram_skipped": "SKIP"
    }
    rows = []
    for i, row in enumerate(data.get("results", [])):
        raw_status = row.get("status", "unknown")
        rows.append(
            dict(id=row.get("key") or
                 f"{row.get('task', 'unknown')}/{row.get('model_id', i)}",
                 lane="cpp_gate",
                 raw=row,
                 metrics={
                     k: v
                     for k, v in row.get("metrics", {}).items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool)
                 },
                 status=statuses.get(raw_status,
                                     str(raw_status).upper())))
    return dict(lane="cpp_gate",
                owner_report=data,
                rows=rows,
                verdict=data.get("verdict", "INCOMPLETE"),
                failures=data.get("failures", []),
                incomplete_reasons=data.get("incomplete_reasons", []))


def finalize(data):
    import math
    for row in data["rows"]:
        if row.get("status") == "FAIL":
            data["failures"].append("Failed row: " + row["id"])
        if row.get("status") not in ("PASS", "FAIL"):
            reason = f"Non-PASS row: {row['id']} ({row.get('status')})"
            if reason not in data["incomplete_reasons"]:
                data["incomplete_reasons"].append(reason)
        if any(not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in row.get("metrics", {}).values()):
            data["failures"].append("Invalid metrics: " + row["id"])
    if not data["rows"]:
        data["incomplete_reasons"].append("No benchmark rows")
    data["verdict"] = ("FAIL" if data["failures"] else
                       "INCOMPLETE" if data["incomplete_reasons"] else "PASS")
    return data


def finite_json(value):
    """Keep rejected non-finite measurements inspectable in valid JSON receipts."""
    import math
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    return value


def atomic_write_text(path, text):
    """Replace one receipt atomically, cleaning temporary files on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w",
                                         encoding="utf-8",
                                         dir=path.parent,
                                         prefix="." + path.name + ".",
                                         suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def write_report(data, output):
    from compare import markdown
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    atomic_write_text(
        output,
        json.dumps(finite_json(data), indent=2, allow_nan=False) + "\n")
    atomic_write_text(output.with_suffix(".md"), markdown(data))
