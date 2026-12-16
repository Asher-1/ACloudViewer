# Unified benchmarks

`BUILD_BENCHMARKS=OFF` is the default. The registration API returns immediately
and the root directory is never entered: no new targets, downloads or tests.
Opt in with `-DBUILD_BENCHMARKS=ON`. Google Benchmark remains owned by the
existing `3rdparty/benchmark` integration; CVViewer's executable stays in its
existing directory. AICore's micro executable uses only public C headers.

The root adds the existing `libs/CVViewer/benchmarks` source directory after
the production targets are available. CVViewer no longer starts a second
benchmark subtree from its production CMake owner. Its C++ and existing
`python/benchmarks/core` entries share the root catalog, runner and reports.

## Registration and build

Include `Benchmarks.cmake` before component directories. Owners register a
unique `NAME`, `SUITE`, `KIND` (`micro`, `gate`, `matrix`, `python`, `tool`),
`COMMAND`, `BUILD_TARGETS`, optional `LABELS`, `WORKING_DIRECTORY`, and
`DESCRIPTION`. Target commands and `$<TARGET_FILE:...>` references contribute
to the build closure. The root finalizer rejects missing targets and writes
`build/benchmarks/catalog-<config>.{json,tsv}`.

Build groups are `benchmarks-all`, `benchmarks-micro`, `benchmarks-<suite>` and
`benchmarks-<suite>-<kind>`. AICore additionally exposes
`run-benchmarks-aicore-micro` and `run-benchmarks-aicore-gate`. CVViewer exposes
`run-benchmarks-cvviewer-micro` when its micro target is available.
`check-benchmark-system` runs standalone registration contracts.
The executable is placed in `bin/benchmarks` (configuration subdirectory on
MSVC). Existing CVViewer output layout is preserved.

```sh
cmake -DBUILD_DIR=/path/to/build -DSUITE=aicore -DMODE=micro -DJOBS=4 \
  -P benchmarks/Run.cmake
python3 benchmarks/core/runner.py --suite aicore --mode micro \
  --build /path/to/build --output /tmp/micro.json
python3 benchmarks/core/runner.py --suite cvviewer --mode micro \
  --build /path/to/build --output /tmp/cvviewer.json
```

On shared workstations, run heavy builds and benchmarks sequentially and keep
jobs and threads bounded by available resources. Resource-limited measurements
establish execution, not controlled speedup.

## C++ hot paths

The default suite is hermetic: device/catalog queries, options, cancellation,
and device scheduling. Assets are never implicitly downloaded by the C++ suite.
Explicit model paths enable vision APIs including YOLO detection, RMBG alpha
matting, ALIKED features, depth, RF-DETR, D-FINE and face detection; see
Phase 1 coverage below for the additional SAM3, table and OCR hot paths.
Use `--aicore-{yolo,rmbg,aliked,depth,rfdetr,dfine,facedetect}-model=<path>`
(one flag per task). Paths relative to `--aicore-data-root` are supported. Model execution
uses two warmups, borrowed RGB views, typed results and common timing validity
bits. Without an image it uses a deterministic, clearly tagged synthetic image.
`--aicore-enable-models` resolves existing local files through the public native
catalog and cache directories (or `data-root/extract`). Missing models produce
error rows. Explicit paths override this selection. No model list is copied.

```sh
build/bin/benchmarks/benchmarks_aicore --aicore-device=vulkan \
  --aicore-threads=4 --aicore-yolo-model=/cache/model.gguf \
  --aicore-image=/data/input.jpg --benchmark_out=/tmp/yolo.json \
  --benchmark_out_format=json
```

## Python installed wheel

The isolated Python entry checks an installed AICore-enabled `cloudViewer`.
It never loads an in-tree extension via PYTHONPATH. `micro` measures the
available public runtime/device/catalog operations; `models` selects native
recipes through the installed `_selection` owner, prepares them through
`prepare_examples` when online, and calls `run_recipe`. Each recipe call includes
construction; these are recipe measurements, not persistent-session throughput.
Receipts preserve native load/inference/total timings and report wrapper overhead,
p50/p95/mean, FPS
and process-lifetime peak RSS where available.

```sh
cmake -DPYTHON_EXECUTABLE=/venv/bin/python -DOUTPUT_DIR=/tmp/python-micro \
  -DMODE=micro -P benchmarks/RunPython.cmake
python3 benchmarks/core/runner.py --suite aicore --mode both \
  --build /path/to/build --python-executable /venv/bin/python \
  --isolated-python --output /tmp/paired.json
```

`RunPython.cmake MODE=both` means Python micro plus models; root runner
`--mode both` means paired C++/Python micro. Use `--lanes` to override explicitly:
`cpp_micro,cpp_gate,python_micro,python_session,python_models,cvviewer_micro,cvviewer_python`.
`--verify-runtime-identity` compares installed AICore and ggml SHA-256 values
with `--build`; on Linux it replays the packager's `patchelf --set-rpath
$ORIGIN` on disposable copies only. Originals are never modified.
The public recipe preparation API currently has no offline policy switch;
`--suite cvviewer --mode python` runs the existing tensor pytest suite with
a portable benchmark fixture and schema v1 receipts; `--mode both` includes
its C++ micro-suite. An installed wheel cannot be switched by
`--baseline-build` for Python-only lanes: capture the old wheel with
`--baseline <before.json>` instead.

`--offline` on Python models verifies the complete selected local model/sample
asset closure and bypasses download preparation. Missing assets produce
INCOMPLETE before execution; complete cached recipes run without downloading.

## Numerical matrix and A/B

`benchmarks/aicore/gates/validate_all.py` is the only matrix, threshold, upstream accuracy and
interleaved A/B owner. The benchmark adapter forwards its arguments unchanged
and embeds its entire report under `validation`, including accuracy checks,
failures, incomplete reasons and interleaved baseline results. AICore test
CMake exports the existing probe target closure; it must be enabled to build
those probes. No matrix or golden thresholds are copied here.

```sh
python3 benchmarks/core/runner.py --suite aicore --mode gate \
  --build /path/to/build --backend vulkan --tasks yolo --output /tmp/gate.json
python3 benchmarks/core/runner.py --suite aicore --mode upgrade \
  --build /path/to/after --baseline-build /path/to/before --backend vulkan \
  --jobs 1 --threads 4 --output /tmp/upgrade.json
python3 benchmarks/core/runner.py --compare-only /tmp/before.json /tmp/after.json \
  --threshold 5 --noise-floor 0.1 --output /tmp/diff.json
```

For llama/ggml upgrades and operator switches preserve separate builds with
identical compiler, backend, fixtures, options, patch provenance and idle-device
conditions. `matrix`/`upgrade` adds `--full`; `ab` forwards `--baseline-build`
without weakening owner policy. Every validate_all option (including assets,
models, scenarios, references, cleanup, offline, budget and list) can be passed
to the gate lane. The adapter does not reinterpret numerical results.

## Catalog and multi-snapshot leaderboard

```sh
python3 benchmarks/core/runner.py --build /path/to/build --list-catalog
python3 benchmarks/core/runner.py --leaderboard /tmp/before.json /tmp/v1.json /tmp/v2.json \
  --label version-1 --label ops-switch --output /tmp/leaderboard.json
cmake -DBUILD_DIR=/path/to/build -DBASELINE_REPORT=/tmp/before.json \
  -DSUITE=aicore -DMODE=micro -P benchmarks/Run.cmake
cmake -DPYTHON_EXECUTABLE=/venv/bin/python -DOUTPUT_DIR=/tmp/python-after \
  -DBASELINE_REPORT=/tmp/python-before.json -DMODE=micro -P benchmarks/RunPython.cmake
```

`--list-catalog` requires a build tree and prints each registration's name,
suite, kind, build closure and description; optional `--output` exports JSON.
Every other mode requires `--output`. Catalog listing, offline comparison and
leaderboards are mutually exclusive. Repeat `--label` once per candidate;
default labels are candidate file stems and must be unique. The baseline label
is its file stem. Leaderboards use `cloudviewer.benchmark.leaderboard.v1`, reuse
comparison tolerances, and write JSON plus Markdown summary and metric matrix.
Each comparison row records before/after, delta percentage, direction and
speedup. Only comparable PASS snapshots compete for the Best column; missing
measurements remain visible. Verdicts use FAIL > INCOMPLETE > PASS.

Both CMake runners validate `BASELINE_REPORT` and forward it to `--baseline`.
`Run.cmake` rejects combining it with `BASELINE_BUILD_DIR`; `RunPython.cmake`
rejects `BASELINE_BUILD_DIR` because installed wheels must be captured separately.

## Reports and verdicts

Reports use `cloudviewer.benchmark.v1`, record host/git/cache/runtime/patch
manifest provenance, and write a neighboring Markdown scorecard. Comparison
requires matching protocols and row/metric coverage, rejects non-finite values,
and evaluates regression only beyond both the percentage tolerance and absolute
noise floor. Metric suffixes select direction. Unknown metrics are retained
without inventing a direction. Repeated Google Benchmark runs select the median aggregate (mean fallback)
while retaining raw repetition statistics. Timing geomeans use one primary
metric per row to avoid counting the same workload twice.
Reports include per-lane counts, geomean timing
speedup, and metric-point highlights. Separate raw lane JSON and command logs
are retained alongside the unified report. Exit zero requires PASS; only an
explicit developer `--allow-incomplete` permits INCOMPLETE. FAIL always fails.

## Contracts and future modules

```sh
cmake -DSOURCE_DIR="$PWD/benchmarks/contracts" -DOUTPUT_DIR=/tmp/cv-bench-contracts \
  -P benchmarks/contracts/verify.cmake
python3 -m pytest benchmarks/contracts/test_benchmark_system.py -v
```

Future modules register their existing executable at its owner. Add a lane
adapter only when a different output format needs normalization. Reuse existing
catalogs and numerical gates; keep correctness probes in their owner and move
performance/acceptance tools into root suites without recreating inventories. Keep hermetic micro receipts separate from accuracy acceptance.

## Verification scope

The pilot was compiled in an isolated CMake consumer against an existing real
AICore runtime, with a disposable copy of the cached Google Benchmark sources.
This verifies the public-header/link contract without reconfiguring production
build directories. It does not establish full-repository rebuild, cross-platform
acceptance, model accuracy, GPU throughput, or Python/native runtime equivalence.
Use the existing native gate and explicit runtime identity verification for those
claims. `3rdparty/benchmark` uses Google Benchmark v1.9.1, which includes the upstream
custom-context JSON fix without local patches.

## Open3D/COLMAP ownership and layout

All AICore performance, backend acceptance, speed/A-B matrices and numerical
regression tooling lives here. Production `core/AICore/include`/`src` owns
inference, ABI and catalogs; `tests` owns correctness; `tools` owns offline
artifact producers. `BUILD_BENCHMARKS=ON` is required for all benchmark targets,
including the relocated `aicore-validate-all` and `aicore-yolo-model-matrix`.

- `benchmark_utilities/`: INTERFACE utility target, namespaced `Config` and
  canonical `ValidationProbe` helpers; correctness probes use a forwarding header.
- `aicore/Main.cpp`, `aicore/runtime/`, `aicore/inference/`: modular
  `target_sources` Google Benchmarks in `cloudViewer::benchmarks::aicore`.
- `aicore/tasks/<task>/`: eight legacy performance/acceptance sources and nine
  Python speed/A-B tools. Five public executables build without Qt.
  With `BUILD_GUI=OFF` and no Qt Core/Gui targets, only the two Qt-dependent
  SAM3/SAM3D tools are skipped with a configure status message. RF-DETR
  additionally requires the existing `AICore_test` whitebox target.
- `aicore/gates/`: the single `validate_all.py`, `validation_manifest.json`,
  their unit tests and `ggml_upgrade_verify.py`. No policy copies remain in AICore.
- `python/aicore/`: Open3D-style parameterized pytest benchmarks. Shared
  `cloudViewer_benchmark.py` reuses existing CVViewer helpers and offers a stdlib
  fixture when pytest-benchmark is absent. The root catalog includes existing
  `python/benchmarks/core/` as `cvviewer_python_micro` without copying sources.

```sh
python3 -m pytest benchmarks/python/aicore/test_aicore_runtime.py -v
cmake --build /path/to/build --target benchmarks-aicore-tool --parallel 4
python3 benchmarks/aicore/gates/ggml_upgrade_verify.py \
  --baseline /path/to/before --candidate /path/to/after --report /tmp/focused.md
python3 benchmarks/contracts/check_benchmark_boundaries.py --root .
```

The focused upgrade script preserves its existing diagnostic protocol. Use the
unified `--mode upgrade` full matrix for release scope. The boundary checker
rejects misplaced files/targets, private micro-suite dependencies and broken
manifest script references; it runs in contract verification and opt-in CTest.
The authoritative agent contract is
[acloudviewer-benchmarks](../.agents/skills/acloudviewer-benchmarks/SKILL.md).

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

## Phase 1 coverage and tiered presets

The AICore C++ micro suite covers all 20 public model-kind device queries and
weight-free ByteTrack updates with 32 and 128 moving detections. Optional hot
inference registrations cover YOLO, RMBG, ALIKED, depth, RF-DETR, D-FINE,
face detection, SAM3 image encoding, table structure, and OCR. In addition to
the existing model flags, use `--aicore-sam3-model`, `--aicore-table-model`,
`--aicore-ocr-det-model`, and `--aicore-ocr-rec-model`. Each flag takes `=PATH`.
`--aicore-enable-models` resolves these models from the public native catalog
and existing local cache; it does not download weights. Context creation has a
separate `load_ms` measurement. Hot calls report native stage timings where
valid, wall-clock percentiles, FPS, population CV, IQR, and peak process RSS.
Peak RSS is the process high-water mark, not an allocation delta for one model.

The installed-wheel micro lane executes ten operations when the complete API
is available. The new `python_session` lane loads once, warms up, and measures
all hot calls on the same session. The `tracking` task needs no model assets.
Vision session tasks use explicit local `--model-path` weights or existing
catalog files under `--data-root` (or `CLOUDVIEWER_DATA_ROOT`). OCR accepts a
comma-separated detector/recognizer pair. `--image` selects a real input;
otherwise vision sessions use a deterministic zero image. Missing local models
are explicitly incomplete, including under `--offline`. Offline recipe runs
resolve the complete selected model/sample asset closure and bypass download
preparation only when all required local files exist.

```sh
python3 benchmarks/core/runner.py --suite aicore --preset smoke \
  --build /path/to/build --output /tmp/smoke.json
python3 benchmarks/core/runner.py --suite aicore --mode both --preset pr-fast \
  --build /path/to/build --isolated-python --output /tmp/pr-fast.json
python3 benchmarks/python/aicore_bench.py --lane session --tasks tracking \
  --offline --threads 4 --output /tmp/tracking-session.json
```

`smoke` implies `--fast` and selects hermetic C++ micro work (plus Python micro
with `--mode both`). `pr-fast` adds persistent tracking to `--mode both` and
`--mode python`, unless passthrough `--tasks` explicitly selects other session
tasks. Its gate lane defaults to `yolo,rmbg,aliked`. `release` selects the
release profile and rejects `--fast`. `--mode python` now selects micro,
persistent sessions, and model recipes; `pr-fast` omits model recipes. The
Python script's `--lane both` retains its original micro-plus-model semantics.
Explicit `--lanes` overrides preset lane selection. Catalog micro entries can
be filtered by comma-separated `--include-labels` (any included label) and
`--exclude-labels` (any excluded label). On Linux, graphics-labeled micro
entries without `DISPLAY` require `xvfb-run -a` with `QT_QPA_PLATFORM=xcb`.

The release preset defaults native micro benchmarks to one second per repetition
and seven repetitions; explicit `--benchmark-arg` values override these defaults.
Fast captures are execution checks and can contain too few iterations for stable
p95 comparisons. Native micro processes use `QT_HASH_SEED=0` so Qt hash-based
workloads repeat the same layout; the seed is recorded in each native protocol
context. Noise warnings include the maximum within-repetition CV as well as
dispersion between repetition means, without suppressing any regression checks.

Reports record build type, compiler, CPU model, and optional GPU name/driver.
On platforms with `sched_getaffinity`, reports also record the inherited CPU
affinity; comparisons reject conflicting known affinity lists on every backend.
The runner records AICore/ggml hashes in runtime search-path order, including
external library directories, and fails if those files change during execution.
Use private runtime copies for a capture pair when another build can replace
shared libraries; retain the before/after hashes with both captures.
Comparisons reject conflicting known build types, compiler identities, CPU
models, and conflicting known GPU identity on non-CPU backends. Every Python
row and repeated C++ row records population CV and interpolated IQR; CV above
10% produces an informational noisy-metrics warning. Noise never suppresses
regression failures. Resource
limited desktop runs verify execution and reporting only; they are not
controlled performance comparisons or model-accuracy acceptance.

## VtkEngine selection, annotation, and graphics benchmarks

With `USE_VTK_BACKEND` and `QVTK_ENGINE_LIB` enabled, the `vtkengine` suite
registers two micro executables. `benchmarks_vtkengine` uses `QCoreApplication`
and measures selection algebra, geometric/attribute filters, extraction,
attributed source-cloud export, overlay caching, cross-view resolution, and
3D annotation geometry, persistence, and pick-slice algebra without rendering.
Selection and pick-slice samples include destruction of temporary results,
matching the complete iteration measured by Google Benchmark.
`benchmarks_vtkengine_graphics` creates a native Qt OpenGL view and measures
facet scene synchronization and completed composite/dedicated render frames.
Its optional `--vtk-facets=N` argument defaults to 200 positive-count facets
and can be forwarded with `--benchmark-arg=--vtk-facets=N`.

```sh
python3 benchmarks/core/runner.py --suite vtkengine --mode micro --fast \
  --exclude-labels graphics --build /path/to/build --output /tmp/vtk-headless.json
python3 benchmarks/core/runner.py --suite vtkengine --mode micro --fast \
  --include-labels graphics --build /path/to/build --output /tmp/vtk-graphics.json
python3 benchmarks/core/runner.py --suite vtkengine --mode micro --fast \
  --build /path/to/build --output /tmp/vtk-all.json
```

Multiple selected entries in one lane receive separate raw JSON and log files
suffixed with their catalog names. Their measurement IDs and context keys also
include the catalog names. Single-entry runs retain the original paths and
context key. Under `--suite all`, label filters skip lanes whose entries are
all excluded; an explicitly selected suite still fails when no entry matches.
Runtime manifests accept `VTK_LIBRARY_DIR`, `QT_LIBRARY_DIR`, and
`BENCHMARK_EXTRA_LIB_DIRS` with colon/semicolon-separated directories in addition
to the existing AICore library directories. Graphics runs without `DISPLAY` on
Linux automatically use Xvfb with the native `xcb` Qt platform. Frame counters
separate the render call from completion waiting and include actor counts.
Facet rendering uses explicit quad geometry so optional CGAL triangulation does
not change the fixture. A native process failure is reported with its exit status
and entry-specific log before parsing its possibly incomplete raw JSON.
These resource-limited desktop runs verify execution and receipt integrity;
controlled performance claims require a separate controlled A/B run.


## Multi-view and qAnyLabeling annotation suites

The root catalog covers `aicore`, `cvviewer`, `vtkengine`, `multiview`,
`annotation`, and `reconstruction` when their production dependencies are enabled. `multiview`
requires `BUILD_GUI`, the VTK backend, and the production layout sources. Its
OpenGL micro executable measures split/close lifecycle, shared-scene rendering,
linked cameras with synchronization checks, qualified cross-view selection,
and layout JSON serialization. The layout round-trip mutates the split fraction,
calls the production restore path, and verifies the restored state and view count.
View counts are recorded alongside latency,
FPS, dispersion, and peak RSS. Production layout sources are compiled into the
benchmark executable; the application itself is not modified.

`annotation` requires the qAnyLabeling plugin target and sources. Its headless
executable uses only a core Qt application for raster masks, polygon extraction,
YOLO/COCO round trips, cuboid geometry, point containment/fitting, mesh generation,
and persistence. Its separate graphics executable measures AnnotationCanvas
painting, zooming, and hover dispatch. Both compile the existing algorithm or
widget sources directly without linking the plugin entry point.

```sh
python3 benchmarks/core/runner.py --suite all --mode micro --fast \
  --exclude-labels graphics --build /path/to/build --output /tmp/headless.json
python3 benchmarks/core/runner.py --suite multiview --mode micro --fast \
  --build /path/to/build --output /tmp/multiview.json
python3 benchmarks/core/runner.py --suite annotation --mode micro --fast \
  --build /path/to/build --output /tmp/annotation.json
```

On the managed desktop, wrap each heavy command once with
`/home/ludahai/.local/bin/paseo-heavy --`; build with `-j4` and keep inference
threads at most four. Graphics entries automatically use `xvfb-run -a` and
`QT_QPA_PLATFORM=xcb` when Linux has no `DISPLAY`. Headless all-suite label
filtering skips graphics-only suites cleanly.

`cv_pct` and `iqr_ms` are non-directional stability diagnostics. Their values
remain in reports and CV above 10% still produces noisy-metrics warnings;
changes in dispersion do not independently fail a comparison. Real latency,
throughput, percentiles, and peak RSS retain their regression checks, including
in fast runs. Use repeated captures with matched protocol and provenance for
comparison and leaderboard inputs; fast resource-limited captures can still
fail on real timing variation and do not establish a controlled speedup.

Pass `--alpha 0.05` to optionally require two-sided Mann-Whitney U significance
as well as the magnitude threshold for the primary timing metric when both
captures contain repeated samples. Without `--alpha`, deterministic threshold
gating is unchanged. Comparison receipts include `p_value` for repeated primary
timings and a deduplicated `regressed_measurements` summary; other metrics retain
their magnitude checks.

The ownership guard also scans VtkEngine, app, and qAnyLabeling sources for
accidental Google Benchmark dependencies or benchmark executable declarations.
Existing correctness probes stay in their owning test trees.

## Native CI smoke coverage

The existing Ubuntu CPU app matrix (focal, jammy, noble, resolute), macOS
conda app lane, and Windows CPU/CUDA Release app cells opt in with
`CI_BUILD_BENCHMARKS=ON`. App helpers default to ON for native CPU/CUDA builds;
wheel helpers retain OFF. The Ubuntu headless correctness lane also
explicitly configures `BUILD_BENCHMARKS=ON`.

These lanes build all enabled native micro suites through
`benchmarks/Run.cmake` and execute `--preset smoke --backend cpu` without model
assets, excluding graphics entries. Docker runners with an exposed NVIDIA GPU
also execute a separate CVViewer CUDA smoke receipt. Reports, raw Google
Benchmark JSON, process logs, and generated catalogs
are retained as CI artifacts, including on failure. This is native API/runtime
execution coverage. The separate CUDA receipt covers CVViewer Tensor execution;
neither smoke receipt establishes model accuracy or controlled performance A/B.
CI wiring alone does not establish
that any platform has passed; inspect fresh same-revision job receipts.

### Backend coverage and Open3D alignment

Open3D's native CI helper enables `BUILD_BENCHMARKS`; its wheel helpers disable
it. Its benchmark target follows the compiled CPU/CUDA/SYCL configuration.
The reference workflows compile that target but do not run a multi-backend
benchmark timing gate. ACloudViewer follows the native/wheel switch policy
and additionally runs native smoke measurements. The CMake option itself
still defaults to OFF outside the CI helpers.

CVViewer Tensor benchmarks support CPU and CUDA; they have no Vulkan or Metal
Tensor implementation. `--suite cvviewer --backend cuda` discovers the native
names, intersects the requested filter with CUDA captures, and fails if none
match. Python selects CUDA device parameters and synchronizes completion inside
each timed sample. A request for an unsupported backend fails rather than
recording CPU work under a GPU label. The smoke preset selects small,
download-free Tensor operations.

Dataset-backed CVViewer cases prepare their inputs when the selected benchmark
starts, outside its timed loop. Listing the binary and running the smoke preset
do not construct datasets during static initialization. Native I/O output stays
in the suite's build directory. Read cases prepare their own files, so filtering
to a read case does not require a preceding write case. Tensor voxel-downsample
names include CPU/CUDA to keep backend selection and report identities unique.

AICore model benchmarks and numerical gates support the production
CUDA/Vulkan/Metal backends independently of CVViewer Tensor. For example:

```sh
python3 benchmarks/core/runner.py --suite cvviewer --mode micro \
  --build /path/to/cuda-build --backend cuda --preset smoke \
  --output /tmp/cvviewer-cuda.json
python3 benchmarks/core/runner.py --suite aicore --mode gate \
  --build /path/to/vulkan-build --backend vulkan --tasks yolo,rmbg \
  --jobs 1 --threads 4 --output /tmp/aicore-vulkan.json
```

The Ubuntu CUDA workflow's manual `gpu_benchmarks` input enables a serialized
CUDA/Vulkan gate matrix on a `[self-hosted, linux, x64, gpu]` runner with the
native dependencies, SDKs, drivers and model-cache space installed. It runs
the selected YOLO/RMBG catalog scope, retaining failures and numeric/timing
receipts. Hosted CUDA build jobs have no GPU; compiling there is not GPU
execution evidence. Metal remains available through the same runner on a
provisioned macOS GPU host; the ordinary macOS CI job only runs native smoke.

### Module coverage boundaries

`--suite all --mode micro` discovers this build's registered native modules:
CVViewer (core, geometry, I/O, pipelines and Tensor geometry/I/O/pipelines),
AICore, VtkEngine, multiview, annotation, and Reconstruction when their
production owners are enabled. Reconstruction adds production COLMAP two-view
and multi-view triangulation with geometry checks outside the timed loop.
`--list-catalog` is the build-specific inventory, not a promise that every
module or plugin has a benchmark. Reconstruction currently covers
triangulation, not complete SfM/MVS; plugin coverage currently focuses on
qAnyLabeling and the shared AICore runtime. Other plugin workflows and
interactive GUI performance still require dedicated fixtures and acceptance.

The reconstruction micro suite also covers AutoDiff versus analytic reprojection
cost functions for Pinhole, SimpleRadial and OpenCV camera models, and deterministic
synthetic Ceres bundle adjustment. Residual/Jacobian agreement and reprojection
error reduction are checked outside the timed loops.

The `cvcore` micro suite covers synthetic octree build/search, sampling, local plane normals, curvature and cloud-to-cloud distance without dataset downloads. CVViewer also registers CPU/CUDA nearest-neighbor index and query benchmarks.

`--preset pr-fast` selects a network-free CVViewer core regression set. `--trend receipt1.json receipt2.json --output trend.json` writes chronological per-measurement JSON and Markdown with percentage changes; CI retains these receipts for 90 days. Trend deltas are descriptive, not controlled performance comparisons.
