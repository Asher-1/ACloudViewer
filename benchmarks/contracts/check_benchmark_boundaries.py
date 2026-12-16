# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Enforce benchmark ownership and the public-header microbenchmark boundary."""
import argparse
import fnmatch
import json
from pathlib import Path
import re

FORBIDDEN = (
    "bench_*",
    "*_perf.cpp",
    "*_performance.cpp",
    "*_backend_acceptance.cpp",
    "*_backend_ab.py",
    "*_speed_matrix.py",
    "*_speed_ab.py",
    "validate_all.py",
    "validation_manifest.json",
    "run_yolo_model_matrix.py",
    "bench_compare.py",
    "ggml_upgrade_verify.py",
    "run_upstream_parity.*",
    "test_run_upstream_parity.py",
    "cuda_build_compare.sh",
)

# Standard-library includes allowed alongside the public C ABI and benchmark API.
STANDARD_HEADERS = set("""
algorithm any array atomic bit bitset cassert cctype cerrno cfenv cfloat charconv
chrono cinttypes climits clocale cmath codecvt compare complex concepts condition_variable
coroutine csetjmp csignal cstdarg cstddef cstdint cstdio cstdlib cstring ctime
cuchar cwchar cwctype deque exception execution filesystem format forward_list
fstream functional future initializer_list iomanip ios iosfwd iostream istream
iterator latch limits list map memory memory_resource mutex new numbers numeric
optional ostream queue random ranges ratio regex scoped_allocator semaphore set
shared_mutex source_location span sstream stack stdexcept stop_token streambuf
string string_view syncstream system_error thread tuple type_traits typeindex
typeinfo unordered_map unordered_set utility valarray variant vector version
""".split())


def check(root):
    root = Path(root).resolve()
    issues = []
    production = ("core/AICore", "libs/VtkEngine", "app",
                  "plugins/core/Standard/qAnyLabeling")
    for path in sorted(
            p for folder in production for p in (root / folder).rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        name = path.relative_to(root).as_posix()
        if "core/AICore" in name and any(
                fnmatch.fnmatchcase(path.name, pattern)
                for pattern in FORBIDDEN):
            issues.append(f"{name}: benchmark/gate belongs under benchmarks/")
        if path.suffix not in (".cpp", ".h", ".hpp",
                               ".cmake") and path.name != "CMakeLists.txt":
            continue
        text = path.read_text(encoding="utf-8")
        # Ignore prose when checking executable target declarations.
        cmake = re.sub(r"(?m)^\s*#.*$", "", text)
        if re.search(r"\badd_executable\s*\(\s*bench_", cmake, re.I):
            issues.append(
                f"{name}: benchmark executable in production/test CMake")
        if re.search(
                r"\badd_custom_target\s*\(\s*aicore-(?:validate-all|yolo-model-matrix)\b",
                cmake, re.I):
            issues.append(
                f"{name}: numerical gate target belongs under benchmarks/")
        if re.search(r'#\s*include\s*[<"]benchmark/benchmark\.h[>"]', text):
            issues.append(
                f"{name}: Google Benchmark dependency in production/tests")
    for folder in ("runtime", "inference"):
        for path in sorted(
            (root / "benchmarks/aicore" / folder).rglob("*.cpp")):
            name = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8")
            text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
            qualified = r"namespace\s+cloudViewer\s*::\s*benchmarks\s*::\s*aicore\s*\{"
            nested = r"namespace\s+cloudViewer\s*\{\s*namespace\s+benchmarks\s*\{\s*namespace\s+aicore\s*\{"
            if not re.search(qualified + "|" + nested, text):
                issues.append(
                    f"{name}: missing cloudViewer::benchmarks::aicore namespace"
                )
            for delimiter, header in re.findall(
                    r'#\s*include\s*([<"])([^>"\n]+)[>"]', text):
                allowed = (header == "benchmark/benchmark.h" or header
                           in ("benchmark_utilities/Config.h",
                               "benchmark_utilities/ProcessMetrics.h",
                               "benchmark_utilities/ValidationProbe.h") or
                           re.fullmatch(r"aicore/[A-Za-z0-9_]+\.h", header) or
                           delimiter == "<" and header in STANDARD_HEADERS)
                if not allowed:
                    issues.append(
                        f"{name}: non-public microbenchmark include {header}")
    manifest = root / "benchmarks/aicore/gates/validation_manifest.json"
    if manifest.is_file():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            issues.append(
                f"{manifest.relative_to(root)}: invalid manifest: {error}")
        else:

            def visit(value):
                if isinstance(value, dict):
                    for item in value.values():
                        visit(item)
                elif isinstance(value, list):
                    for item in value:
                        visit(item)
                elif isinstance(value, str):
                    for relative in re.findall(r"\{repo\}/([^\s{}]+)", value):
                        if not (root / relative).exists():
                            issues.append(
                                f"{manifest.relative_to(root)}: broken repository reference {relative}"
                            )

            visit(payload)
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",
                        type=Path,
                        default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    issues = check(args.root)
    for issue in issues:
        print(issue)
    print(
        f"Benchmark boundaries: {'FAIL' if issues else 'PASS'} ({len(issues)} issues)"
    )
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
