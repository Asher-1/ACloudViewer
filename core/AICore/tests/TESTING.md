# AICore Model Test Matrix

## Benchmark ownership

Performance, backend acceptance, model matrices and numerical regression gates are registered by root `benchmarks/aicore/`, never by this correctness-test directory. Configure `-DBUILD_BENCHMARKS=ON` for `bench_*`, `aicore-validate-all` and `aicore-yolo-model-matrix`. Run `python3 benchmarks/contracts/check_benchmark_boundaries.py --root .` to enforce ownership.

Model tests use the application's native cache automatically: Linux/macOS use
`$HOME/cloudViewer_data/extract`, Windows uses
`%USERPROFILE%/cloudViewer_data/extract`, and `CLOUDVIEWER_DATA_ROOT` changes
that base exactly as it does at runtime. `AICORE_TEST_ASSET_ROOT` overrides it.
Model downloading is opt-in. After enabling `AICore_BUILD_TESTS`, pass
`-DAICORE_TEST_AUTO_DOWNLOAD=ON` only for an explicit test run; then
CTest's asset fixture downloads missing fixture models, the fixed LightGlue
image pair, and `friends_faces` data immediately before an asset-dependent
test runs. Normal configure and normal application builds never access the
network. With the option disabled, direct `ctest` runs keep the existing `77`
skip behavior when assets are absent.

Use one portable root rather than exporting a collection of individual paths:

```bash
cmake -S . -B build_app \
  -DAICore_ENABLED=ON -DAICore_BUILD_TESTS=ON \
  -DAICORE_TEST_AUTO_DOWNLOAD=ON \
  -DAICORE_TEST_ASSET_ROOT=/path/to/cloudViewer_data/extract \
  -DAICORE_TEST_DEVICE=cpu
ctest --test-dir build_app --output-on-failure -L model
```

The root contains the task model directories referenced by
`benchmarks/aicore/gates/validation_manifest.json` (including depth, gaussian, feature,
detection, segmentation, background-removal, SAM3, TRELLIS, and YOLO assets)
plus their fixed test images. Individual `AICORE_TEST_*` variables still
override this convention when a specialized fixture is required.

Use `cuda` or `vulkan` only on a self-hosted Linux/Windows GPU runner, and
`metal` only on macOS. Run the strict backend checks separately:

```bash
ctest --test-dir build_app --output-on-failure -L parity
ctest --test-dir build_app --output-on-failure -L e2e
```

For a reproducible ALIKED 1024 graph profile, use the strict parity fixture;
it reports wall time for upload, backbone subgraphs, DKD, and SDDH without
changing the input resolution or acceptance thresholds (the historical
`AICORE_ALIKED_STAGE_BENCH` env gate was removed in the env cleanup; the
probe is dormant until an explicit API re-enables it):

```bash
ctest --test-dir build_app -R '^test_aliked_capi_parity$' -V
```

Performance changes are accepted only after that test keeps its keypoint and
descriptor parity gates. The `1 s` target is a self-hosted GPU gate, not a
GitHub-hosted CI assertion.

GitHub-hosted runners default `AICORE_TEST_ENABLE_MODEL_TESTS=OFF` and
`AICORE_TEST_AUTO_DOWNLOAD=OFF`; the root `ci` profile excludes model, GPU,
graphics and other non-headless requirements. The focused developer target
`aicore-contract-tests` retains its own contract selection. A missing GPU must not
be recorded as a parity pass. Cache the downloaded model bundle by a manifest
checksum on self-hosted GPU runners, enable both options, and inject its path
as `CLOUDVIEWER_AICORE_TEST_ASSETS` or `AICORE_TEST_ASSET_ROOT`. The GPU matrix
is Linux CUDA, Linux/Windows Vulkan, and macOS Metal. It is a required
protected-branch check only where the corresponding hardware label exists.

## Complete model/task regression gate

`benchmarks/aicore/gates/validate_all.py` is the one-click gate to run after changing or
adding a ggml operation. Before expanding the task matrix, it enumerates every
supported GGUF from the built AICore catalogs, verifies the pinned SHA-256, and
also verifies/downloads the pinned image and archive fixtures required by each
task. Models are cached in `~/cloudViewer_data/extract`; shared fixture archives
are cached in `~/cloudViewer_data/download` and their consumed extracted files
are SHA-256 checked in `extract`.
downloads missing or corrupt models into the corresponding directory under
`~/cloudViewer_data/extract`. Downloads use temporary files and an atomic rename,
so an interrupted transfer never becomes a cached model. By default, a catalog
mismatch or download failure stops the gate before inference; it is never
converted to a skip. The runner then executes each model or model bundle serially and writes
JSON plus Markdown reports. A missing backend, exit 77, an uncovered new model,
an accuracy failure, or unstable repeated output also makes a complete run fail.
Structured accuracy checks are evaluated for every process repetition before
metrics are summarized. The JSON `attempts` entries retain each repetition's
metrics and failure evidence; a passing median cannot hide a failed inference.

```bash
# Developer profile: two process repeats, one warmup, and two timed forwards.
# It is a fast local diagnostic loop, not release evidence. The release profile
# requires a same-host baseline and uses three repeats, two warmups, and ten
# timed forwards. It also rejects `--allow-incomplete` and every selected row
# that still has only legacy `accuracy_gate` prose instead of a structured,
# machine-evaluated `accuracy` contract. The default tier is LIGHT: tasks that declare a lightweight
# subset run only that subset and their heavy scenarios are skipped. Pass
# --full for the complete matrix.
python3 benchmarks/aicore/gates/validate_all.py \
  --profile developer \
  --build build_app --backend cuda \
  --output build_app/Testing/aicore_validation.json

# Controlled release A/B (required for release/regression or speed claims).
python3 benchmarks/aicore/gates/validate_all.py \
  --profile release --build build_app --baseline-build build_app.before \
  --backend cuda --output build_app/Testing/aicore_validation-release.json

# Complete matrix (all sam3/trellis models and pipeline scenarios). This is
# required for a complete coverage claim; release claims also require the
# release profile and a controlled baseline.
python3 benchmarks/aicore/gates/validate_all.py \
  --profile developer \
  --build build_app --backend cuda --full \
  --output build_app/Testing/aicore_validation.json

# Equivalent CMake entry after configuring AICORE_TEST_DEVICE (light tier;
# add --full via a direct invocation for the complete matrix).
cmake --build build_app --target aicore-validate-all -j1
```

The light tier exists because the sam3 and trellis model families are large
and slow: sam3 defaults to the two tiny q8_0 SAM variants, trellis defaults
to the coarse q8 pipeline scenario, and the remaining heavy models/scenarios
are skipped unless `--full` is passed. Tiered tasks declare their subset in
`validation_manifest.json` (`"light": true` marks a light scenario,
`"light_globs"` restricts a per-model scenario); the model-cache preflight,
coverage audit, and scenario expansion all shrink to that subset, so the
light run neither downloads nor audits the heavy models. Baseline A/B
comparisons (`--baseline`, `--baseline-build`) require matching tiers; the
report records which tier produced it.

Probe outputs and the model cache are kept by default for inspection. On
space-constrained hosts such as CI runners, pass `--clean-probe-outputs` to
delete each task's raw per-probe JSON files under `Testing/probes/` and
`Testing/baseline-probes/` as soon as its rows are summarized (the metrics
and fingerprints they contained are already folded into the report rows),
and `--clean-model-cache` to delete the model files this run consumed for
that task from the asset cache root. The model prune only removes files the
run's tier consumed, in the pinned catalog layout (`<*_models>/<name>.gguf`
inside the assets root), and shared models survive until their last
referencing task finishes; deleting them means the next run re-downloads.
Shared fixture archives under `~/cloudViewer_data/download` and their
extracted consumed files are never deleted.

RAM / RAM++ / Tag2Text use the `tagging` task. Its full tier includes all nine
published GGUFs, all four upstream datasets, and all three caption models.
The test-only `AICORE_TEST_RAM_UPSTREAM` checkout supplies original GGML and
official PyTorch references. See [qRAM validation](../../../plugins/core/Standard/qRAM/README.md#validation)
for reference preparation, numeric gates, shared sample provenance, and the
real Qt image/video/device-switch workflow. Timing p50/p95 in its dataset
reports describe per-image means of repeated forwards from two resident-model
processes in ABBA order; they are distinct from the demo probe's individual
forward percentiles.

For an optimization gate, retain the before and after build directories and
run the preferred controlled A/B form below. It alternates the old and new
probe order on every repeat, so changes in machine load are less likely to be
misclassified as an operator regression. Use the same assets and backend for
both builds.

```bash
python3 benchmarks/aicore/gates/validate_all.py \
  --profile release \
  --build build-after --backend cuda \
  --baseline-build build-before \
  --output build-after/Testing/aicore_validation.json
```

The performance gate requires both a `+5%` relative increase and an absolute
increase above `3` metric units (`ms` for latency, `MiB` for memory). Task
probes own their numeric accuracy gates. New manifest rows use a structured
`accuracy` object with a reference, checks, and required metrics; the legacy
`accuracy_gate` string is display text only. Deterministic probes require an
exact cross-build output fingerprint; ALIKED, SAM3, and YOLO instead run
explicit CPU/backend numeric parity gates and use fingerprints for same-build
stability only. A previously captured report can still be supplied with
`--baseline report.json` for archival comparisons, but that mode cannot
control for load changes between the two runs.

### SAM 3D CUDA fast-math parity boundary

`AICore_CUDA_FAST_MATH=ON` keeps the pristine CUDA default for MultiViewRecon, while
`sam3d_merged/0005-sam3d-precise-math-twins.patch` routes `sam3d_*` nodes through
fast-math-free CUDA twins so they match the fast-math-OFF SAM 3D reference. The
only valid exact gates for this boundary are the Gaussian count and the 352
stage dumps that are deterministic in an OFF-vs-OFF control. Do not gate on
`e2e_slat_feats` or Gaussian-decoder PLY properties: their atomic accumulation
is non-deterministic even when both executions use the same OFF build.

The route is intentionally explicit. When a SAM 3D graph starts using a
transcendental operator implemented outside `unary.cu`, or a GQA/masked
attention layout that reaches generic `fattn`, add the required precise twin
and dispatch case to `sam3d-precise-dispatch.cu` (and expand the matching gate)
before accepting the graph. Otherwise `compute_forward()` returns `false` and
the node silently falls back to a fast-math kernel, invalidating the exact
parity claim.

YOLO text catalog models are separate scenarios: CLIP and M-CLIP are paired
with a YOLO-World detector, while MobileCLIP is paired with YOLOE. Their first
load/text-encoding latency and exact end-to-end output hash are both gated;
the main YOLO matrix rejects missing or incompatible role-specific text
towers instead of silently skipping those models.

Use `--tasks rmbg,yolo` for a focused development loop and `--list` to populate
and audit that subset's model and input caches without inference. Pass
`--models` (comma-separated fnmatch patterns against model file names, with or
without the `.gguf` suffix, or bundle scenario ids such as
`trellis-coarse-q8`) to run individual models inside a task; an explicit
selection bypasses the light tier for the selected tasks, narrows the
model-cache preflight and the coverage audit to the selection, and a pattern
that matches nothing is an error. `--offline`
performs the same complete SHA-256 cache audit but fails instead of downloading.
`--allow-incomplete`
is local-diagnosis only: downloads are still attempted, but unavailable models,
their dependent scenarios, and exit-77 probes are recorded and skipped while
the remaining rows continue. Its verdict is `INCOMPLETE`, and it must not be
used for a regression-free claim. Combining `--offline --allow-incomplete`
checks only the models already available in the local cache.

The published catalog is the mandatory model set. TRELLIS uses the AICore
runtime catalog as its single source of truth for the complete Hugging Face
`Asher-1/Trellis2-models` release: every f16, q8, and published f32 GGUF has a
resolver URL, exact LFS size, and SHA-256. The full gate (`--full`) downloads
missing TRELLIS pipeline files into `~/cloudViewer_data/extract/trellis_models`,
validates them, and runs f16, q8, and f32 pipeline scenarios; the default
light gate exercises only the coarse q8 pipeline. RMBG is a shared
Trellis dependency: its files are downloaded and exercised once from
`~/cloudViewer_data/extract/rmbg_models`. qTrellis consumes that same catalog;
it must not introduce a private URL, size, or digest table.

The YOLO inference matrix (one bundle scenario over every non-text-tower
GGUF, each with CPU/CUDA benchmark and CPU-vs-GPU parity) is tiered the same
way: the light gate runs a per-task-head subset (detection, segmentation,
classification, OBB, pose, depth, semantic, plus the YOLO-World open-vocabulary
representative, all q8_0) declared via `light_globs` and handed to the matrix
script through `--model-globs`; `--full` or `--models` restores or narrows the
complete matrix. The text-tower scenarios (CLIP, MobileCLIP, M-CLIP pairings)
run in both tiers.

## YOLO upstream-parity benchmark

`benchmarks/aicore/tasks/yolo/run_upstream_parity.sh` runs `bench_yolo_capi_performance` on one or
more devices (cuda/vulkan/cpu) against the canonical upstream checkout
(`dl/ultralytics-ggml`, models in `cpp_ggml/models/gguf`, image
`ultralytics/assets/bus.jpg`) and gates the result with `benchmarks/aicore/tasks/yolo/bench_compare.py`:

```bash
benchmarks/aicore/tasks/yolo/run_upstream_parity.sh          # full matrix
benchmarks/aicore/tasks/yolo/run_upstream_parity.sh --devices cuda --limit 5
```

- The join key is `(model, task, dtype, backend)`; upstream `device`
  (`cuda|vulkan|cpu`) is matched against the AICore resolved device name
  (`CUDA0|Vulkan0|cpu`), and model names are normalized (`-f16/-f32/-q8_0`
  suffixes stripped).
- The gate is **e2e p50 regression ≤ 5%** (integration-plan §12.5); exit code 1
  lists every failing row.
- Thread parity matters: the upstream matrix used 32 threads for cuda/vulkan
  and 8 for cpu. The script sets `AICORE_TEST_YOLO_THREADS` per device
  (`YOLO_GPU_THREADS`/`YOLO_CPU_THREADS` overridable); running GPU rows with
the default 1 thread regresses preprocess ~7× and the CUDA graph ~50% purely
as a harness artifact.

## Controlled CUDA build comparison

`benchmarks/aicore/tasks/yolo/cuda_build_compare.sh` collects per-op profiles, compile-definition
differences, and optional SASS dumps for an integrated/upstream comparison:

```bash
benchmarks/aicore/tasks/yolo/cuda_build_compare.sh --upstream dl/ultralytics-ggml
```

The former small-kernel regression was traced to forcing
`GGML_CUDA_FORCE_MMQ`; the public `AICore_CUDA_FORCE_MMQ` option now defaults
OFF for upstream path parity. Driver-only deployments may enable it explicitly,
but that is a different benchmark configuration and must be reported as such.

Each experiment must re-run `run_upstream_parity.sh --devices cuda --limit 5`
and keep the +5% e2e gate. Do not hand-edit build-tree ggml sources; durable
changes go through `3rdparty/llama/ggml-patches/`.

## Evidence semantics

- Contract tests prove ABI, ownership, NULL safety, stride handling, timing
  semantics, and lifecycle; they do not prove inference accuracy.
- CPU/GPU parity proves agreement between backends; it does not prove agreement
  with the originating framework.
- Stable hashes prove determinism, not semantic correctness.
- Graph time is not plugin end-to-end time. Keep preprocess, inference,
  postprocess, compatibility serialization, queue, decode, and render scopes
  separate.
- A complete claim requires every requested pipeline, model, quantization,
  backend, and platform row. Exit 77 and missing assets remain incomplete rows.
- Percentage speed claims require a clean controlled A/B on the same hardware,
  model, input, backend, thread count, warmups, and iteration protocol.

## Env hygiene guard

AICore reads/writes process environment variables only in two sanctioned
files: `src/common/data_root_util.cpp` (deployment `CLOUDVIEWER_DATA_ROOT`
convention) and `src/common/ggml_env_bridge.cpp` (the single writer of
ggml-side variables, translating explicit options into env before a backend
instance is created). `tests/check_no_env_getenv.sh` enforces this whitelist
and runs in CTest as `test_no_env_getenv` (label `capi`); a `getenv`/`setenv`
in any other source file fails the guard.

## RelateAnything

`test_relation_capi_contract` checks the versioned public ABI and catalog without
models. `test_relation_probe` consumes original-pixel regions from the pinned
100-sample catalog and checks ownership, cancellation, stride, format, live
shutdown and stable raw tensors. `test_relate_workflow --real --download-sample`
checks the shared image/video autofill, detector/relation pipeline, exports,
paced video and cancel/reopen lifecycle.

For numeric and performance evidence, set `AICORE_TEST_RELATE_UPSTREAM` to the
pinned upstream checkout and run `validate_all.py --tasks relation --full` on
each enabled backend. The manifest consumes all twelve published GGUFs plus
the pinned tokenizer and all declared archive members. The wrapper generates
PyTorch truth from original checkpoints outside source control; native upstream
runs bracket the candidate under identical weights, inputs and options.
The LIGHT tier exercises upstream default arithmetic in 16 expanded rows;
`--full` also runs the 16 strict-mode rows, including all text students,
custom predicates and masks/scores/decomposition.

## Unified Registration and CI

Enabled C++ unit suites use GoogleTest and register through the root
[tests module](../../../tests/README.md). From the repository root:

```bash
cmake -DBUILD_DIR=build_app -DJOBS=4 -P tests/Run.cmake
cmake -DBUILD_DIR=build_app -DJOBS=4 -DPROFILE=model -P tests/Run.cmake
```

The entry builds prerequisites; direct CTest examples in this guide are
focused diagnostics after building their executables. The default `ci` profile
excludes model/GPU/graphics/e2e/network/benchmark/slow requirements. Hosted native
CI uses this profile; `aicore-contract-tests` remains a focused developer target.
Model/profile skips are not strict accuracy acceptance. Isolated `cumesh-cmake`
CUDA build/parity probes are standalone integration fixtures, not GoogleTest
unit suites; they retain their isolated toolchain contract.
