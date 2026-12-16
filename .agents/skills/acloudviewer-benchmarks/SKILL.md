---
name: acloudviewer-benchmarks
description: "Implement or run ACloudViewer's root benchmark system: BUILD_BENCHMARKS, Open3D-style C++/Python suites, COLMAP/Google ownership boundaries, AICore numerical gates, backend acceptance, performance matrices, controlled A/B and llama/ggml upgrade verification. Use when adding a benchmark suite, moving performance tooling or interpreting benchmark receipts."
---

# Unified benchmark engineering contract

Read `benchmarks/README.md` and the relevant existing suite before editing.
Current source, CMake targets and fresh receipts override historical prose.
All new or changed engineering text must be English. Preserve existing user
changes and never rewrite frozen `3rdparty/llama/validation/` or
`3rdparty/llama/experimental/` receipts.

## Ownership and configuration

Follow Google/COLMAP separation and Open3D structure:

- Root `benchmarks/` is the single owner of performance tools, backend
  acceptance, speed/A-B matrices, numerical gates and upgrade verification.
  Never add them under AICore or another production library.
- `core/AICore/include` and `src` own production inference, public C ABI and
  model catalogs. `tests` owns unit, ABI, whitebox and parity correctness;
  `tools` owns offline converters, quantizers, fixtures and calibration/QAT.
- `BUILD_BENCHMARKS=OFF` is a strict no-op: no benchmark targets, tests or
  dependency downloads. Configure `-DBUILD_BENCHMARKS=ON` explicitly for any
  benchmark or gate build. Enable `AICore_BUILD_TESTS` for correctness probes
  consumed by acceptance; reuse global `AICORE_VALIDATION_TARGETS`.
- Reuse `benchmarks/aicore/gates/validate_all.py` and its adjacent
  `validation_manifest.json`. Never copy thresholds, catalogs or probes.
  Reuse native Python `cloudViewer.aicore` catalogs/selection/recipes.

## C++ and Python layout

`benchmarks/aicore/Main.cpp` owns Google Benchmark argument parsing and runtime
shutdown. `runtime/` and `inference/` contribute sources with `target_sources`;
use `namespace cloudViewer::benchmarks::aicore`, `BENCHMARK` and
`BENCHMARK_CAPTURE`. Include `benchmark_utilities/Config.h` and use public
`aicore/*.h` only. No Qt, ggml or private task types cross the ABI. The explicit
legacy RF-DETR whitebox tool under `tasks/` alone links `AICore_test` when present.

The C++ hot paths accept `--aicore-yolo-model=`, `--aicore-rmbg-model=`,
`--aicore-aliked-model=`, `--aicore-depth-model=`, `--aicore-rfdetr-model=`,
`--aicore-dfine-model=` and `--aicore-facedetect-model=`. The shared helper
owns image lifetime, warmups and timing counters. `--aicore-enable-models`
resolves cached public catalog entries for all seven families without downloads.
Headless `BUILD_GUI=OFF` builds without Qt targets skip only the Qt-dependent
SAM3/SAM3D acceptance tools; other public tools and microbenchmarks remain.

`benchmark_utilities/ValidationProbe.h` owns probe reporting/thread/hash helpers;
legacy correctness includes forward to it. Put task acceptance executables and
speed scripts in `benchmarks/aicore/tasks/<task>/`. Every executable uses
`cloudviewer_set_benchmark_runtime_layout` and registers via
`cloudviewer_add_benchmark`, linking the utility target and its actual owners.

`benchmarks/python/cloudViewer_benchmark.py` provides shared helpers and a
stdlib `SimpleBenchmarkFixture` fallback. Add parameterized pytest functions
under `benchmarks/python/<suite>/` using the `benchmark` fixture. Keep schema
receipts in the CLI adapter. Reuse existing `python/benchmarks/` CVViewer files
through registration rather than copying them. Check both plain pytest and
pytest-benchmark fixture compatibility.

## Run and assess

On shared workstations, run heavy builds and benchmarks sequentially and keep
build jobs, model workers and inference threads bounded by available resources.
Inspect existing build caches and downloads; use an isolated `/tmp` build tree
rather than reconfiguring user trees. Resource-limited runs prove execution,
not controlled performance gains.

```sh
cmake -DBUILD_DIR=/path/to/build -DSUITE=aicore -DMODE=micro -DJOBS=4 \
  -P benchmarks/Run.cmake
python3 benchmarks/core/runner.py --suite aicore --mode both \
  --build /path/to/build --python-executable /venv/bin/python \
  --isolated-python --threads 4 --output /tmp/paired.json
python3 -m pytest benchmarks/python/aicore/ -v
cmake -DPYTHON_EXECUTABLE=/venv/bin/python -DOUTPUT_DIR=/tmp/python-micro \
  -DMODE=micro -P benchmarks/RunPython.cmake
python3 benchmarks/core/runner.py --suite aicore --mode gate \
  --build /path/to/build --backend cpu --jobs 1 --threads 4 \
  --output /tmp/gate.json
python3 benchmarks/core/runner.py --suite aicore --mode upgrade \
  --build /path/to/after --baseline-build /path/to/before --backend vulkan \
  --jobs 1 --threads 4 --output /tmp/upgrade.json
python3 benchmarks/core/runner.py --compare-only /tmp/before.json /tmp/after.json \
  --output /tmp/diff.json
```

Use `--build <build> --list-catalog` to inspect all registrations; only this
mode allows omitting `--output`. `--leaderboard <baseline.json> <candidate.json>
[more.json ...] --output <board.json>` writes a multi-snapshot JSON/Markdown
scorecard using the shared comparison policy. Repeat `--label <name>` once per
candidate or use unique file stems. Catalog listing, comparison and leaderboard
modes are mutually exclusive. Best candidates must have a PASS comparison;
missing measurements and failures remain visible.

Both CMake runners accept `BASELINE_REPORT=<before.json>` for saved receipts.
`Run.cmake` rejects combining it with `BASELINE_BUILD_DIR`; `RunPython.cmake`
rejects `BASELINE_BUILD_DIR` because it cannot switch an installed wheel.

`matrix` and `upgrade` select the full owner matrix. `ab` delegates interleaved
baseline/candidate gating to that same owner. The migrated
`benchmarks/aicore/gates/ggml_upgrade_verify.py` also provides the existing
focused diagnostic protocol; it does not replace full release acceptance.
Check each claimed backend and quantization with independent numeric truth,
matched model/input/compiler/protocol, same-host baseline, warmups and repeated
samples. Record provenance, accuracy checks, p50/p95 and stability. PASS only
means the selected scope passed. INCOMPLETE, exit77, parity alone and synthetic
micro runs do not prove release accuracy or performance. Runtime-identity replay
uses disposable copies and never modifies installed or native libraries.

## Add another module

CVViewer retains its C++ owner at `libs/CVViewer/benchmarks` and Python owner at
`python/benchmarks/core`. Register existing executables and commands with unique
`NAME`, `SUITE`, `KIND`, `BUILD_TARGETS` and labels. Reconstruction/COLMAP and
plugins follow the same root ownership: add a root suite/subdirectory, reuse
public APIs and existing correctness probes, and normalize a new report format
only when needed. No module-local second catalogs, thresholds or runtimes.
Root finalization validates dependencies and emits config-qualified JSON/TSV
catalogs plus per-suite/per-kind build closures.

## Required review checks

```sh
python3 benchmarks/contracts/check_benchmark_boundaries.py --root .
python3 -m pytest benchmarks/contracts/test_benchmark_system.py -v
cmake -DSOURCE_DIR="$PWD/benchmarks/contracts" -DOUTPUT_DIR=/tmp/cv-bench-contracts \
  -P benchmarks/contracts/verify.cmake
python3 benchmarks/aicore/gates/test_validate_all.py
```

Verify all affected correctness helpers and real migrated C++/installed-wheel
entry points. Check formatting with clang-format18 and yapf0.43. Audit stale
paths across CMake, imports, scripts, docs, rules and skills; historical receipts
are the only excluded consumers. Report exact pass/skip counts and limitations.

### Fast and extensible verification

Use `--fast` for short C++ samples (0.05 seconds per benchmark) and Python
samples (two repeats, no warmup, one inference); explicit sampling options
take precedence. `--filter OptionsLifecycle` selects C++ measurements; AICore
Python filters match operation names or recipe identifiers, tasks and models.
CVViewer Python forwards the filter to pytest `-k`. Sampling mode and filters
are recorded in the protocol so incompatible receipts cannot compare silently.

`--lane-timeout SECONDS` limits every selected subprocess; zero disables the
limit. By default, micro and Python lanes have a 1800-second limit, while
`cpp_gate` retains the numerical owner's per-probe `--timeout` policy. Timeout
failures preserve logs and produce a failing receipt. Reports are replaced
atomically.

For iterative runs against an already built tree, pass `-DNO_BUILD=ON` to
`benchmarks/Run.cmake`, optionally with `-DBENCH_ARGS=--fast`. Leaderboards
automatically derive unique labels from parent directories when snapshots
share a filename, such as `v1/report.json`, `v2/report.json`, `v3/report.json`.
Explicit `--label` values remain unique, nonempty candidate labels.

A new module registers `SUITE reconstruction KIND micro` through
`cloudviewer_add_benchmark`; the catalog automatically supplies its aggregate
and `run-benchmarks-reconstruction-micro` forwarding targets. Both
`--suite reconstruction --mode micro` and `--suite all --mode micro` discover
the registration without central runner edits. Multiple micro registrations
within a suite run in registration order with distinct measurement identifiers.


### Graphics, annotation, and persistent-session coverage

The catalog supports `aicore`, `cvviewer`, `vtkengine`, `multiview`, and
`annotation` according to enabled production targets. VtkEngine separates
headless selection/3D annotation from facet OpenGL rendering. Multi-view
benchmarks compile production layout sources and verify split/close cleanup,
shared-scene rendering, camera links, selection, and layout serialization.
Layout round-trips must mutate the live layout, call its production restore path,
and verify the restored state and view count.
Annotation separates pure mask/polygon/import/export/cuboid/document algorithms
from AnnotationCanvas painting and interaction. Keep these benchmarks under
root `benchmarks/`; never add Google Benchmark dependencies to VtkEngine, app,
or qAnyLabeling production/test owners.

Use `--include-labels` / `--exclude-labels` with comma-separated labels.
`--suite all --exclude-labels graphics` skips graphics-only lanes. Linux
graphics entries without `DISPLAY` require automatic `xvfb-run -a` with
`QT_QPA_PLATFORM=xcb`. Multiple entries get independent raw/log files, prefixed
measurement IDs, and per-entry contexts; runtime manifests carry VTK/Qt/extra
library directories. Verify both selected entries and their combined lane.
Render fixtures must include their complete geometry without requiring optional
triangulation dependencies. Report nonzero native exits before decoding raw JSON,
retain interrupted raw output, and name the failing entry's actual log.

`--preset smoke` implies fast micro work; `pr-fast` includes persistent tracking
in AICore Python/both modes and omits model recipes. `release` selects the
release profile and rejects `--fast`. `python_session` constructs once and
measures hot calls on the same session; tracking is hermetic, while vision
sessions resolve explicit or locally cached models. Offline missing assets
remain incomplete. Python `--lane both` retains micro-plus-model compatibility.

Release native micro defaults are one second and seven repetitions, unless
explicit benchmark arguments override them. Native micro processes fix
`QT_HASH_SEED=0` and record it in each protocol context. Inspect both within-run
CV and dispersion between repetition means; short fast captures can undersample
p95 and do not establish repeat-performance acceptance.

Provenance records build type, compiler, CPU, and optional GPU/driver. Known
build-type conflicts and non-CPU GPU identity conflicts fail comparison.
CPU-affinity conflicts also fail comparison when the platform exposes
`sched_getaffinity`; unsupported platforms record a null affinity.
`cv_pct` and `iqr_ms` are non-directional diagnostics, with CV above 10% reported
as a noisy-metrics warning. Never disable latency, throughput, percentile, or
RSS regression checks to make repeated fast runs pass. Report exact comparison
and leaderboard verdicts, including retained timing failures. Resource-limited
desktop evidence demonstrates execution, not controlled performance gains.
