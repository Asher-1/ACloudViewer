# AICore wheel tests

UPN coarse/fine recipes use `GroundingSession.propose()`. The selected model
test additionally checks padded image rows, zero score/IoU thresholds, all 900
raw proposals, owned `(900, 4)` boxes and `(900, 1)` logits, invalid parameters,
and result lifetime after session closure. These checks require an explicit GPU
backend; implementation and signatures alone do not establish installed-wheel
or upstream numerical acceptance.

Like Open3D's `python/test/data` and module-specific suites, these tests import
the installed package and exercise public Python APIs. Install an AICore-enabled
wheel and the existing `python/requirements_test.txt`. There is no build-tree
extension fallback that could silently test another binary.

The root [tests/RunAICorePython.cmake](../../../tests/RunAICorePython.cmake)
also invokes this suite with an explicit installed-wheel interpreter and retains
JSON/JUnit reports. It forwards `PYTEST_ARGS` directly to the existing pytest
selection and acceptance rules; native CTest keeps its separate build closure.

```bash
# Interface, catalog, lifetime, owned arrays, recipe signatures and batch policy.
python -m pytest python/test/aicore -q --aicore-report=contracts.json

# Selected small-weight functional run, including preparation, inference and interface tests.
# Numeric acceptance is the separate command below.
python -m pytest python/test/aicore -q --aicore-run-models \
  --ignore=python/test/aicore/test_native_acceptance.py --aicore-require-assets \
  --aicore-tasks=aliked --aicore-models=aliked-n16rot-f16.gguf \
  --aicore-device=cpu --aicore-data-root=/tmp/aliked-python-cache \
  --aicore-report=aliked.json --junitxml=aliked-junit.xml

# List every selected model/recipe as an individual pytest case before execution.
python -m pytest python/test/aicore --collect-only -q \
  --aicore-tasks=ocr --aicore-models=all

# Audit remote metadata without downloading. Unqualified catalog entries FAIL.
python -m pytest python/test/aicore/test_assets.py \
  -k published_model_metadata --aicore-models=all --aicore-require-assets \
  --aicore-report=assets.json

# Selected native numeric gate through pytest, using the exact wheel runtime.
python -m pytest python/test/aicore/test_native_acceptance.py \
  --aicore-native-build=build_aicore_wheel_cpu --aicore-device=vulkan \
  --aicore-tasks=aliked --aicore-models=aliked-n16rot-f16.gguf \
  --aicore-scenarios=aliked-original --aicore-threads=4

# Selected low-weight release acceptance: real Python models + existing numeric gate.
python -m pytest python/test/aicore --aicore-acceptance \
  --aicore-native-build=build_aicore_wheel_cpu \
  --aicore-baseline-build=build_aicore_before --aicore-device=vulkan \
  --aicore-reference=querysplat_ggml=/path/to/pinned/reference \
  --aicore-reference=querysplat_cli=/path/to/independent/querysplat-cli \
  --aicore-report=release.json --junitxml=release-junit.xml
```

Default collection uses curated low-weight recipes from registered families,
preferring quantized models and smaller model families where available.
QuerySplat TTO, VLX Seek's paired 10B vision/LLM models, high-memory
diagnostics and documented failing variants with qualified small replacements
remain available by explicit ID but are excluded from that profile. Other
default recipes still need independent numerical qualification; membership in
the profile does not establish an accuracy pass or a runtime memory bound.
The catalog keeps separate `default` and `batch_default` flags: direct task
scripts can retain a usable no-argument model while the all-task batch profile
omits a model family whose smallest complete composition is still too large.

Nondefault-control regressions live in the existing task suites. Depth compares
strided in-memory multi-view input against the installed runtime's path entry,
checks camera inverses and exercises reconstruction export. Detection tests
check score filtering, top-k/box limits and input dimensions; tracker tests
exercise association, propagation and reset. SAM3D checks retained scene
attributes, owned outputs and the optional PBR capability/error boundary.
QuerySplat checks custom render dimensions/background, PLY opacity filtering,
configured TTO steps and requested checkpoints; SAM3D exercises its strict
attention, portable decoder, explicit Philox and MoGe cache controls during a
repeated same-image call. InstantMesh and TRELLIS recipe tests pass explicit
grid/placement/attention controls. Run these functional checks on each
available wheel backend; they do
not replace the independent numerical gate:

```bash
python -m pytest python/test/aicore -q --aicore-run-models \
  --aicore-tasks=depth,openpcdet,yolo,sam3,lightglue --aicore-device=cpu \
  -k 'multiview_matches_native_paths or detection_limits or canvas_and_top_k or tracker_controls_lifecycle or match_score_filter' \
  --aicore-report=options-cpu.json --junitxml=options-cpu.xml
```

Repeat with `--aicore-device=vulkan` or `metal` when that native backend is
available. Successful SAM3D PBR generation additionally requires its optional
native CUDA/vendor build; the default CPU/Vulkan wheel must reject that request
without creating an output file.

For a CPU-only single-view QuerySplat TTO check, select its explicit recipe
and the existing render/lifetime test. This uses the first registered input,
Q8 encoder/decoder and two refinement steps, while leaving the default profile
unchanged:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest python/test/aicore/test_querysplat.py -q \
  -k test_single_view_render --aicore-run-models --aicore-require-assets \
  --aicore-tasks=querysplat \
  --aicore-models=querysplat-tto/querysplat-paper-q8_0.gguf \
  --aicore-device=cpu --aicore-threads=4 \
  --aicore-data-root="$HOME/cloudViewer_data" \
  --basetemp=/tmp/querysplat-single-view-tto \
  --aicore-report=querysplat-single-view-tto.json
```

The test checks finite, decreasing native loss, owned result arrays, retained
results after session closure, rendering and PLY export from refined state.
Its temporary case directory retains `tto-gaussians.bin`, `tto-renders.bin`
and `tto.json` with the actual single-call timing and loss values. Pass those
raw outputs and separately qualified reference bins to the existing
`core/AICore/tests/querysplat/compare_upstream_bins.py` for the unchanged
Pearson >= 0.9995 and per-view PSNR >= 20 dB gates. The functional test alone
does not establish numerical accuracy, release sampling or performance.
This CPU case is slow and consumes substantial host RAM; it does not qualify
GPU TTO or establish a low-VRAM bound for the four-view recipe.
On 2026-12-10, the installed CPU wheel completed this two-step, single-view
case in 2320.81 s with four inference threads and a measured process high-water
RSS of 34,238,680 kB (about 32.65 GiB). This is one host-specific functional
observation; the 24.6 GiB graph estimate below is not a process-RSS limit.

The numeric bridge expands `--aicore-models=default` to the selected recipes'
exact native model IDs before invoking the existing validator. Tasks/models are
explicit comma-separated filters; exact recipe IDs select composed recipes,
while a dependency filename can select multiple consumers. Dependencies of a
selected recipe stay in scope even when another task owns them. The numeric
gate accepts its existing native model/scenario selectors, not arbitrary
recipe IDs; use shared model filenames when running both layers together.
Use `--aicore-scenarios` to forward exact scenario IDs to the native gate;
the JSON report records this narrower numeric scope separately from Python
recipe selection. For example, `--aicore-tasks=querysplat
--aicore-models=querysplat-paper-q8_0.gguf --aicore-scenarios=querysplat`
selects Q8 forward accuracy without selecting `querysplat-tto`, whose backward
graph requires about 24.6 GiB even with Q8 weights. The Python selection still
runs its matching recipes; use the native test file alone when checking only
forward numerics. Omitting the scenario selector keeps every matching native
scenario, including TTO, in scope. An unavailable selected scenario still fails.
`--aicore-models=default` selects the curated profile for functional and
numeric tests. `--aicore-models=all` selects every model and also includes every native sample
asset belonging to the selected tasks, including their numeric fixtures;
an explicit model filter prepares only the selected recipes' input samples.
The complete catalog identity tests also inspect shared/UI-only assets with
an intentionally empty task list; inference acceptance does not download them.

Ordinary tests skip real-model and numeric execution unless requested. Their
JSON report is `INCOMPLETE` when cases were skipped. `--aicore-acceptance`
requires both build paths, enables every selected asset/inference case and
turns all skips into failures. It invokes the existing `validate_all.py`
release/full gate without `--allow-incomplete`; missing assets, references,
scenarios, numeric metrics or baselines fail. The installed AICore runtime
and ggml libraries must match the native candidate build by SHA-256. On Linux,
when necessary, identity checking replays the existing packager's `$ORIGIN`
RPATH transformation on a temporary build copy before comparing whole files;
put the packager's `patchelf` on `PATH`. Originals remain unchanged, and changed
backend code still fails identity checks. The native bridge uses one probe and
one download worker and forwards `--aicore-threads` (default 4). Functional
recipe tests pass the same count to primary and auxiliary sessions. No golden
values, thresholds or scenario matrices are duplicated here. Preserve pytest's
temporary native reports/logs with `--basetemp=<new-directory>` when collecting
evidence.

The Linux packaging identity regression reuses the installed wheel's AICore
and CPU-backend ELF files; it does not compile a synthetic library. It applies
the packager's `--set-rpath` operation to disposable copies, verifies their
complete-file identity and rejects a changed executable backend byte. Ordinary
inference cannot establish that a separately built numeric probe contains the
same kernels. Run this check with the existing packaging tool on `PATH`:

```bash
python -m pytest python/test/aicore/test_native_acceptance.py -q \
  -k runtime_identity
```

`patchelf` is a Linux wheel assembly tool and is also used by this regression;
it is not a dependency needed to import or use an installed wheel. If the tool
is unavailable, this regression reports a skip; do not count that as a pass or
install tools merely to change the report. The native identity check still
fails when mismatching ELF files cannot be verified. Record the wheel hash,
installed library hashes and source snapshot with every acceptance report;
source edits after a build do not inherit an earlier artifact's results.

The RMBG process-exit regression runs the installed example in three sequential
isolated subprocesses, verifies successful exits and checks saved reports and
outputs. This covers Vulkan-driver teardown after inference, which an assertion
inside a still-running pytest process cannot observe. It strips host library
search overrides and needs neither a compiler nor a packaging tool:

```bash
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest python/test/aicore/test_rmbg.py -q \
  -k test_example_process_exit --aicore-run-models --aicore-tasks=rmbg \
  --aicore-models=default --aicore-device=vulkan --aicore-threads=4 \
  --aicore-report=rmbg-vulkan-exit.json
```

Direct `validate_all.py` runs also default to four threads and require a positive
`--threads` value, as both native and framework reference probes need an explicit
budget. The runner forwards it to legacy native probes through the existing
test-only `AICORE_TEST_THREADS` variable. This does not change the Python session
API's `threads=0` automatic setting or production runtime options.

The ALIKED real-model test also covers `maximum_keypoints`, explicit small
resolution, `resize_long_edge=0`, read-only and strided images, owned results
and closed sessions. Invalid extraction options must fail before looking up
a missing model or creating a cache. The separate `aliked-original` native
scenario runs the pinned original PyTorch forward on identical 256-pixel
input, alongside the existing backend-parity scenario. Its reference assets
use the AICore asset service. Run it with an existing PyTorch, torchvision,
Kornia and Pillow reference environment; these are validation dependencies,
not wheel dependencies. Feature-count mismatches and the unchanged
0.005-pixel / 0.9996-cosine thresholds fail that scenario.

For this pytest command, install the exact candidate wheel in the reference
environment as well: both the Python import and the original framework run
under that interpreter. An existing reference Python can create an isolated
`python -m venv --system-site-packages /path/to/reference-venv`, followed by
`/path/to/reference-venv/bin/python -m pip install --no-index --no-deps
/path/to/exact-candidate.whl`. This reuses already installed reference packages;
the ordinary wheel environment does not need them. Keep `--basetemp` and
`--aicore-report` outputs when collecting evidence. F16 is the qualified small
ALIKED default; explicitly selecting Q8 still runs its strict failing numerical
gate.

The `lightglue-aliked-original` and `lightglue-sift-original` scenarios compare
all registered matcher precisions with the pinned original LightGlue forward.
Both implementations receive identical real-image features from 256-pixel
center crops, capped at 512 points. These gates require mutual-match precision
and recall of at least 0.995, score error at most 0.001, and deterministic
recreated contexts. They retain original and native NPZ outputs and input
identities. ALIKED inputs share the existing F16 extractor; detector accuracy
remains a separate gate. Reference source and checkpoints use the existing
asset service. PyTorch, Pillow and OpenCV are reference-environment tools, not
new wheel dependencies. A functional example or synthetic self-match does not
qualify matcher accuracy. Failed quantized variants remain failures.

The native `reid-native-original-rgb` scenario compares F32/F16/Q8 for each
YOLO26 n/s/m/l/x encoder with its own pinned original ONNX. Five RGB boxes
cover interior, non-square, downsampled and border-clipped inputs. It requires
cosine strictly greater than 0.99 for every box and exact repeated outputs.
The original ONNX asset is prepared by the existing AICore service; the pinned
Ultralytics source is supplied with `--reference ultralytics=/path/to/source`.
This gate covers 224-pixel RGB embeddings, not tracker BGR adapters or the
448-pixel profile. Raw NPZ files retain the input, boxes, original embeddings
and native outputs. The public ReID tests separately check empty batches,
input errors, NumPy ownership, repeat calls, the resolved `session.device` and
use after session closure.

The separate `reid-classify-original-rgb` scenario covers the 24 registered
YOLO classification GGUFs accepted by the same ReID context loader. It reads
the pooled feature before the final linear classifier from the pinned original
YOLO26 checkpoints or the original YOLOv5/v8/v11 ONNX graphs, then applies the
same RGB crop path and strict per-box cosine gate. These remain classification
models in the YOLO catalog; this compatibility does not identify them as the
dedicated YOLO26 ReID encoder family above. The report records the source asset
identity, selected backend, repeated outputs and recreated-context results.

The `rfdetr-nano-source-*` scenarios use the pinned original Nano ONNX export
for a positive image, an empty image and 300 low-threshold detections. The
comparator pairs detections one-to-one by class and geometry before applying
the unchanged 0.005 score and 1.5-pixel corner thresholds. A close-score rank
swap cannot pair unrelated boxes; missing, duplicated or wrong-class instances
still fail. Segmentation scenarios use the same correspondence for masks and
retain the minimum 0.99 IoU requirement. These source F32 scenarios do not
qualify the distinct native quantized RF-DETR weights.
The public RF-DETR inference test additionally checks a read-only padded image,
invalid dtype/channels/top-k, typed detections and owned NumPy masks after
closing the session. Select the source Nano and Seg-Preview GGUF filenames
with `--aicore-models` to cover detection and segmentation independently.

The default ALIKED/SIFT matchers use F32, with the shared F16 ALIKED detector.
F32 passes the original matcher gates on CPU and Vulkan for this fixture;
F16/Q8 score drift remains a numerical failure. The Vulkan strict-F32 fix
applies to the existing shared matcher graph, leaving the CPU path unchanged.

`--aicore-native-timeout` forwards the native per-scenario deadline in seconds
(default 3600). It includes the independent reference process. CPU QuerySplat
TTO can need longer; use an explicit value such as
`--aicore-native-timeout=172800` for that scope. The native CLI equivalent is
`validate_all.py --timeout 172800`. This changes the deadline only, preserving
the release sampling and numerical thresholds.

For QuerySplat TTO, the probe applies the requested warmup and measured counts
to refinement as well as forward inference. Each refinement starts from the
same freshly inferred KV state, rather than extending the preceding optimizer
run. Its native receipt records actual counts, median and nearest-rank p95;
the comparator rejects missing counts or fewer TTO samples than requested.
The default release protocol therefore includes two TTO warmups and ten
measured refinements in each of three processes. A single two-step numerical
comparison does not establish that release stability or timing protocol.

Timed-out native scenarios terminate their own adapter/reference process tree
before the next attempt, so an expired adapter cannot leave hidden inference
running alongside later rows. This does not change host resource settings or
touch unrelated processes.

The native whitebox suite also registers `test_querysplat_lpips` when
`AICore_BUILD_WHITEBOX_TESTS=ON`. It creates two different synthetic LPIPS
models and checks loss/gradient isolation across live sessions, destruction
and reload. This is a session-ownership regression test, not the independent
real-model QuerySplat precision/TTO gate.

Native preflight failures also write a `FAIL` JSON/Markdown receipt with the
requested selection, failure phase and `execution_started=false`. No inference
ran in that case; a previous successful report at that output path is replaced.
Strict selected/full validation rejects both structure-only `probe_invariant`
checks and CPU/backend-only reference comparisons as accuracy evidence. Keep
those useful diagnostics, but provide an independent upstream or fixed golden
numeric reference for each selected scenario before claiming full acceptance.

The coverage layers have different meanings:

| Test | What it establishes |
| --- | --- |
| Catalog and binding tests | Every native model/recipe is visible; constructor/method keywords bind correctly |
| Asset tests | Pinned metadata, actual SHA-256, cache reuse and data adapter identity |
| Recipe tests | Real preparation, inference, finite owned export and per-item timing |
| Lifetime/array tests | Invalid inputs, stride handling, ownership after close and idempotent cleanup |
| Native acceptance | Existing task-specific numerical, stability and controlled A/B gates |

The task recipe cases also exercise stateful calls that are not the recipe's
primary inference method: D-FINE class/IoU setters and restoration, Relation
text embeddings and ownership, LingBot stream reset, SAM instance addition,
propagation and reset (including SAM-HQ's explicit tracker rejection), and
QuerySplat Gaussian PLY export. These checks require `--aicore-run-models`;
collecting them or passing a default run with skips is not execution evidence.
The PLY check reads the written vertex count and binary coordinates, rather
than merely checking that a file appeared. QuerySplat TTO accuracy remains a
separate native numerical gate.

`test_querysplat.py::test_single_view_render` separately exercises one real
input view, copied CHW render buffers, PLY coordinates, render bounds and
closed-session errors. The explicit TTO recipe sets `tto_steps=2`, calls
no-argument `run_tto()`, and verifies the configured seed/final PLY snapshots;
the non-TTO recipe confirms that TTO remains disabled by default. Select the
non-TTO recipe below to keep this interface check independent of the
multiview/TTO workload:

```bash
python -m pytest python/test/aicore/test_querysplat.py -q \
  -k single_view_render --aicore-tasks=querysplat \
  --aicore-models=querysplat/querysplat-paper-q8_0.gguf \
  --aicore-run-models --aicore-require-assets \
  --aicore-device=cpu --aicore-threads=4
```

This is an explicit single-view interface test, not proof of multiview or TTO
accuracy. Quantized encoder/decoder files still require substantial host
memory for their computation graphs.

The SAM real-model case also covers `segment_tracked_frame()`,
`add_instance_from_mask()`, `refine_instance()` and `tracker_frame_index`,
including padded mask rows, invalid dtype, calls before tracking and calls
after session closure. Run the small quantized tracker on each backend:

```bash
python -m pytest python/test/aicore/test_sam3.py -q \
  --aicore-tasks=sam3 --aicore-models=sam2.1_hiera_tiny_q8_0.gguf \
  --aicore-run-models --aicore-device=cpu --aicore-threads=2
# Repeat with --aicore-device=vulkan for the separate Vulkan scope.
```

These are real inference and interface checks. They do not establish the
separate original-framework mask accuracy or release performance gates.

Relation exports preserve the native fixed-size pair slots: `valid` masks
unused rows, and their `pair_logits` may be negative infinity. Tests require
finite logits for valid rows and reject NaN/positive infinity everywhere;
other exported arrays still require finite values.

Run every claimed backend/platform separately. A Linux CPU pass does not
accept Vulkan, CUDA, Windows or macOS. An example completing is not upstream
accuracy. The previously recorded unqualified assets and QuerySplat/reference
failures remain blockers until these tests and their native oracles pass;
they are not xfailed, skipped in acceptance mode or replaced with synthetic
expected values. New models enter parametrization through the native catalog
and recipes without adding a second Python inventory.

`test_yolo.py` checks invalid `attention_accumulation` values without loading
a model. Its real YOLO recipe cases check the default `"upstream"` request,
explicit `"f32"`, the read-only loaded-session property and errors after
closure. ReID recipes keep their own session type. Run both small families
through the installed wheel:

```bash
python -m pytest python/test/aicore/test_yolo.py -q \
  --aicore-tasks=yolo \
  --aicore-models=yolo26n-f16.gguf,reid-yolo26n-q8_0.gguf \
  --aicore-run-models --aicore-device=cpu --aicore-threads=2
# Repeat with --aicore-device=vulkan for its separate device scope.
```

These are functional checks. The existing independent YOLO score/box gate
still applies separately; changing the accumulation request does not qualify
every quantized model or backend.

## Task source layout

Each `aicore/test_<native-task>.py` owns its signature adaptation and one
inference case per native recipe. Shared assertions live in `signatures.py` and
`inference.py`; asset/runtime/lifetime checks, batch policy and the existing
numeric gate bridge remain separate `test_*.py` files in the same directory.
`conftest.py` alone selects parameters from task filenames and records case
outcomes. No model inventory or accuracy thresholds are copied into test files.

For example, `python -m pytest python/test/aicore/test_aliked.py -q` collects ALIKED
recipes only. For complete selected acceptance, run the suite root with
`--aicore-tasks=aliked` so shared asset and numeric gates remain mandatory.


## Direct task examples, including non-image tasks

`test_examples.py::test_direct_example_execution` runs the installed
`cloudViewer.examples.aicore.<task>_inference` module in an isolated subprocess
for each selected native recipe. It checks process exit, persisted typed
results, lossless NPZ loading without pickle, and noninteractive previews.
FreeSplatter additionally must write its Gaussian PLY; LiDAR and multiview
examples must export 3D preview geometry. This complements the public batch
API tests instead of substituting mocked inference.

For SAM2 recipes, the same test additionally runs two-frame tracking with
point refinement and with a saved initial mask. These exercise the actual
installed command, including prompt requirements and propagation after mask
initialization. They do not replace the task's separate numerical gate.

```bash
# FreeSplatter (gaussian), LiDAR and pure-text inputs, using registered assets.
python -m pytest python/test/aicore/test_examples.py -q \
  -k test_direct_example_execution --aicore-run-models \
  --aicore-tasks=gaussian,openpcdet,llm \
  --aicore-models=gaussian/freesplatter-scene-q8_0.gguf,openpcdet/kitti_pointpillar.q8_0.gguf,llm-text/qwen2.5-0.5b-instruct-q8_0.gguf \
  --aicore-device=vulkan --aicore-threads=4 --aicore-report=direct-examples.json
```

Without `--aicore-run-models` these real-model cases are explicitly skipped.

Session constructor tests require the native `auto` default for every binding.
No inference test requires CUDA: `--aicore-device` chooses the test backend and
defaults to CPU for reproducible numerical checks. Run explicit Vulkan and Metal
cases on capable hosts; examples and ordinary API calls independently default
to native automatic selection. A CUDA-unavailable negative test uses a mocked
CPU-only API and does not load CUDA. `BUILD_CUDA_MODULE` and `AICore_USE_CUDA` are
independent build options.
The fast CLI tests still check help without package/model imports, task-scoped
selection and option/error handling. Passing direct examples is functional
integration evidence; it does not qualify the native numerical matrix, optional
TTO, or all argument combinations. Use the separate numerical gate above.

## D-FINE typed modes and two-tower recipes

`test_dfine.py` now covers the explicit DWPose/RTMO pipelines and standalone
pose, CLRNet lane points, InternImage classification and Chinese-CLIP image/text
embeddings. The typed-mode tests check physical GPU stage names, owned results
after reuse and close, invalid pose boxes, class-cache replacement and clearing,
52-token text sequences, normalized embeddings and truthful text timings.
Recipe signatures and the runner also cover preparation of both pose model
roles and rejection of split model directories before session creation.

Run these cases only with a newly installed wheel built from the changed
source and an explicitly selected supported GPU backend. For example, from
inside the host's serialized heavy-task wrapper:

```bash
python -m pytest python/test/aicore/test_dfine.py -q \
  --aicore-run-models --aicore-require-assets --aicore-tasks=dfine \
  --aicore-models='dfine-pose-*/*,dfine-lane/*,dfine-classify/*,dfine-clip*/*' \
  --aicore-device=vulkan --aicore-threads=4 \
  --aicore-report=dfine-typed-vulkan.json --junitxml=dfine-typed-vulkan.xml
```

Repeat with `--aicore-device=cuda` and separate report names for CUDA coverage.
Do not substitute CPU execution when a selected GPU backend is unavailable.
The new model entries are local-only: preparation verifies their pinned local
files and must fail clearly if they are absent. Functional typed-result tests
do not replace the independent upstream numerical gate.

The source metadata audit verified eight templates, nine expanded recipes,
eight native model dependencies and four input identities. The 36 model-free
runner checks and 13 overlay checks passed using the existing installed wheel
where required. The new C++ facade, pybind methods, compiled recipe expansion,
real GPU model cases and plugin/wheel comparison remain unverified until the
new build and installation run. See `/tmp/opencode/wheel-dfine-73/report.json`
for the exact provenance and evidence scope.
