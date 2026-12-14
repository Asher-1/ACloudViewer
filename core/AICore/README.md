# AICore

## Benchmark ownership

All AICore benchmarks, runtime performance/acceptance executables, speed/A-B scripts and numerical gates live in root `benchmarks/aicore/`. Enable `-DBUILD_BENCHMARKS=ON` for `aicore-validate-all`, `aicore-yolo-model-matrix` and `bench_*` targets. This directory owns production inference/catalogs, correctness tests, shared probe helpers and offline artifact tools only.

AICore is ACloudViewer's monolithic inference runtime. Plugins, reconstruction
code, tools, and bindings link one shared library and consume a stable C ABI;
ggml and its CPU/GPU backends remain private implementation details.

## Documentation Ownership

| Need | Source of truth |
|---|---|
| Runtime topology, ownership, and data flow | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Python bindings, batch inference, and wheel integration | [`../../libs/cloudViewer/aicore/README.md`](../../libs/cloudViewer/aicore/README.md) (implemented source layout); [`docs/PYTHON_BINDINGS_DESIGN.md`](docs/PYTHON_BINDINGS_DESIGN.md) (design history); release qualification remains separate |
| Model, parity, and performance tests | [`tests/TESTING.md`](tests/TESTING.md) |
| Build switches | [`../../BUILD.md`](../../BUILD.md), [`../../cmake/AICoreOptions.cmake`](../../cmake/AICoreOptions.cmake) |
| ggml version and archive digest | [`../../3rdparty/llama/llama_cpp.cmake`](../../3rdparty/llama/llama_cpp.cmake) |
| Ordered downstream ggml changes | [`../../3rdparty/llama/llama-patches/manifest.yaml`](../../3rdparty/llama/llama-patches/manifest.yaml) |
| Agent engineering contract | [`../../.agents/skills/acloudviewer-aicore-plugin/SKILL.md`](../../.agents/skills/acloudviewer-aicore-plugin/SKILL.md) |

Do not duplicate current version numbers, patch counts, or benchmark snapshots
outside their owning source. Historical reports do not override current code or
test output.

## Dependency Boundary

Consumers link only `AICore` and include only `include/aicore/`:

```cmake
target_link_libraries(my_app_or_plugin PRIVATE AICore)
```

Do not include ggml headers from plugins, COLMAP, Python bindings, or public
tools. Exceptions, STL containers, Qt/OpenCV types, backend handles, and ggml
types must not cross the C ABI.

```text
Qt plugin / reconstruction / tool / binding
                    |
             public aicore C ABI
                    |
            one libAICore shared library
                    |
      task sessions + common runtime services
                    |
       private ggml core and backend modules
```

`AICore_capi_link` exists only to close direct C-API executable links when
dynamic backend loading leaves backend symbols unresolved. It is not a public
replacement for `AICore`.

## Common Contracts

The preferred decoded-image path is:

```text
borrowed pixels + width/height + row stride + channel format
  -> aicore_image_view
  -> task preprocess/upload
  -> typed result
```

- [`image_view.h`](include/aicore/image_view.h) supports RGB8, RGBA8, GRAY8,
  BGR8, and BGRA8 without requiring tightly packed rows.
- [`pipeline_timing.h`](include/aicore/pipeline_timing.h) defines common
  preprocess, inference, postprocess, optional serialization, and end-to-end
  fields. Consumers must inspect `valid_fields`.
- [`runtime_capi.h`](include/aicore/runtime_capi.h) provides caller-owned
  cancellation, per-device scheduling, and idempotent
  `aicore_runtime_shutdown()`.
- Task-specific typed results own their allocation contract. Compatibility
  path/RGB/JSON functions are not the preferred plugin inference path.

## Public Modules

| Header | Responsibility |
|---|---|
| `backend_capi.h` | Device discovery, resolution, warmup, capabilities |
| `runtime_capi.h` | Cancellation, device queues, process cleanup |
| `model_catalog_capi.h` | Shared read-only model metadata (role, URL, digest) for plugin/UI consumers |
| `image_view.h` | Borrowed decoded-image input |
| `pipeline_timing.h` | Common timing ABI |
| `export.h` | `AICORE_CAPI` / `AICORE_CXX_API` export macros |
| `runtime_raii.h` | Header-only C++ RAII helpers (`DeviceTaskLock`, `CancelScope`); Qt-free |
| `depth_image.h` | Qt convenience layer for depth (the single documented Qt exception) |
| `inference_log.h` | CVLog logging helpers; intentionally not umbrella-included (depends on `CVLog.h`) |
| `asset_digests.h` | Generated SHA-256 source table; plugins consume digests through exported catalogs/shared integrity helpers |
| `aliked_capi.h` | ALIKED feature extraction |
| `deeplsd_capi.h` | DeepLSD line extraction |
| `depth_capi.h` | Depth, pose, reconstruction, and export |
| `facedetect_capi.h` | Detection, landmarks, analysis, embedding, verification |
| `gaussian_capi.h` | FreeSplatter Gaussian reconstruction |
| `gkd_capi.h` | GKDT general keypoint detection (text / visual / multimodal prompts) |
| `lightglue_capi.h` | Sparse feature matching |
| `lingbot_capi.h` | LingBot-Map (GCT) streaming 3D reconstruction: depth, pose, native sky masking |
| `llm_capi.h` | Local chat LLM / VLM generation over the pinned libllama + libmtmd (optional mmproj, streaming, cancel, stop sequences); contract in [`docs/llm_vlm_task_design.md`](docs/llm_vlm_task_design.md) |
| `loma_capi.h` | LoMa feature detection, description, and matching (COLMAP-aligned) |
| `querysplat_capi.h` | QuerySplat multi-view image-to-3DGS prediction: VGGT-Omega encoder (in-tree multi_view_recon builder), decoder graph, gsplat-semantics CPU rendering, KV-memory TTO, 3DGS PLY / cameras JSON / depth point-cloud exports; accuracy gates in the validation manifest |
| `rfdetr_capi.h` | RF-DETR detection and segmentation |
| `rmbg_capi.h` | RMBG alpha matte and RGBA composition |
| `sam3_capi.h` | SAM3 segmentation and tracking |
| `sam3d_capi.h` | SAM 3D Objects image-to-3D generation (Gaussian PLY + FlexiCubes mesh) |
| `tagging_capi.h` | RAM/RAM++ tags, logits and scores; Tag2Text captions |
| `attribute_capi.h` | PULC person/vehicle multi-attribute: read-only stride-aware image, complete Sigmoid probabilities, independently owned typed attributes and full-image geometry, common timing/cancel/shutdown; published F32 assets include pinned URLs, digests and sizes; publication alone does not qualify inference accuracy |
| `relation_capi.h` | RelateAnything typed edges, raw predicate/pair logits and native CLIP text embeddings | `aicore_image_view` plus borrowed object regions |
| `tracking_capi.h` | Model-free stateful multi-object association and native GMC; shared plugin/wheel implementation |
| `trellis_capi.h` | TRELLIS image-to-3D generation |
| `vlx_seek_capi.h` | VLX-Seek fine-grained region-retrieval grounding (WeDetect-Uni proposals, Qwen3.5-VL + C-RADIOv4/SimpleFPN/HFRE vision stack, qwen3_5 LLM via the pinned libllama; seven en/zh task templates, typed boxes + answer, common timing/shutdown) |
| `wevisone_capi.h` | WeVisOne-VL full-chain unified visual perception (Qwen3-VL ViT + LLM over the pinned libllama/libmtmd; eleven prompt-family tasks — detection/referring/point/count_box/count_point/ocr/ocr_grounding/segmentation/matting/visual_prompt/freeform — greedy coordinate-token boxes/points/counts, optional pixel-decoder binary masks and continuous alpha mattes, single-source model catalog `src/tasks/wevisone/wevisone_model_catalog.cpp`, common timing/shutdown) |
| `yolo_capi.h` | YOLO detection, segment, pose, OBB, semantic, classify, depth, and prompts |

The individual task header is authoritative. The umbrella `aicore.h` is a
complete convenience include for public task contracts and must be updated
when a task is added. New code should still include only the headers it uses.
`inference_log.h` is deliberately excluded because it depends on `CVLog.h`.

Tagging keeps the original `aicore_tagging_request` layout and by-value default
request ABI frozen. The original inference entry retains official Pillow
bilinear/antialias preprocessing. Consumers requiring X-AnyLabeling's uint8
OpenCV INTER_LINEAR resize use `aicore_tagging_default_request_v2()` and
`aicore_tagging_infer_image_v2()` with `AICORE_TAGGING_RESIZE_OPENCV`.

## Source Layout

```text
core/AICore/
  include/aicore/       public ABI only
  src/common/           runtime, backend registry, logging, shared validation
  src/tasks/<task>/     task-owned loader, graph, preprocess, postprocess, C API
  tests/common/         shared ABI/image/timing/runtime contracts
  tests/<task>/         task contracts, whitebox and parity correctness tests
  scripts/              shared runtime/artifact helpers and correctness adapters
  tools/                offline converters, quantizers and fixture producers

benchmarks/aicore/       opt-in runtime/inference, tasks and numerical gates
```

A new task is added to the existing `AICore` target in
`core/AICore/CMakeLists.txt`. Do not create a task-specific shared library.

`common/paddle_graph` is the Qt-free graph-interpreter owner shared by OCR,
table and attribute; OCR's CTC and its dedicated preprocessing stay in the OCR
task, while the attribute threshold/argmax and the model source identity stay in
the attribute context. The public `aicore_attribute_preset_at` describes local
F32 recipes only, and `aicore_attribute_model_cache_dir` returns
`extract/attribute_models` under the shared `CLOUDVIEWER_DATA_ROOT` without
creating directories or downloading files. Unpublished files never enter the
download catalog. The real C ABI test accepts
`AICORE_TEST_ATTRIBUTE_{PERSON,VEHICLE}_{GGUF,REFERENCE}`,
`AICORE_TEST_ATTRIBUTE_IMAGE` and `AICORE_TEST_DEVICE`; the reference is a
build-local pinned source output, and model logits/truth files are not committed
into the source tree. A missing model or reference skips the ctest row with
exit 77 (Skipped, never Passed); `aicore_configure_model_test_assets` binds those
variables only once `attribute_models/pulc-{person,vehicle}-f32.gguf` and the
matching `pulc-{family}-reference.json` are cached. To keep the reference for
the ctest row, run the probe wrapper once with `--keep-reference
~/cloudViewer_data/extract/attribute_models`.

The F32 weights are regenerated locally from the pinned PULC source ONNX
models registered in `core/AICore/tools/ocr_onnx_sources.json` (role `cls`;
the SHA-256 values match the pinned recipe identities byte for byte):

```bash
python3 core/AICore/tools/convert_onnx_ocr_gguf.py SOURCE.onnx OUT_STEM \
  --role cls --source-sha256 SOURCE_SHA256 --quants f32
```

The validation matrix owns the local-recipe evidence path: the two
`local_only` scenarios (`pulc-attribute-{person,vehicle}-f32`) download the
pinned source ONNX files into `extract/attribute_onnx`, regenerate the
independent onnxruntime reference next to the scenario report, and gate the
public probe on per-output error `<0.001` plus exact attribute agreement:

Publication update (2026-12-04): both F32 GGUFs are now pinned to
`Asher-1/AnyLabeling-GGUF` revision
`7d5471e6ce4781d4c21a116ec999e184f9b2e6fa`. The task-owned preset appends
download URL, GGUF SHA-256 and byte size after the original ABI prefix;
`source_sha256` continues to identify the ONNX source. Both scenarios now
require catalog download preflight. Source regeneration and the numerical
thresholds above remain mandatory; publication does not establish accuracy.
The earlier local-only description records the pre-publication workflow.

Additional catalog publication (2026-12-04): the task-owned YOLO and D-FINE
entries for eight newly registered files use immutable revision
`832d14445627a223324666ff8431b97428ff2e8f` in the same asset repository.
The supplemental manifest preserves exact source/conversion identities and
original Apache/GPL/AGPL terms. ReID reuses the YOLO classification entries;
no separate model inventory or download implementation is introduced.

```bash
python3 benchmarks/aicore/gates/validate_all.py --build build_app \
  --backend cpu --tasks attribute \
  --output build_app/Testing/aicore_validation_attribute_cpu.json
```

No truth files are committed; a missing source environment (cv2/onnxruntime)
skips the row with exit 77 instead of failing the gate.

Release/full runs reject that exit-77 outcome and any unexecuted selected row;
an optional local CTest skip is never release acceptance.

### LoMa independent numerical references

The LoMa matrix uses the existing detector, descriptor, matcher and real-image
pipeline reference gates. `run_loma_reference.py` connects their ONNX exporters
to the common runner; it does not implement inference or downloads. The eight
original ONNX models are pinned in `tools/loma_sources.json` and registered as
native sample assets in `data/sample_assets.json`. Preparation uses the normal
asset service and `extract/loma_reference_models` cache. These reference models
are development inputs, not wheel dependencies or inference-recipe downloads.

Use the existing NumPy, Pillow and ONNX Runtime development environment:

```bash
cmake --build build_app --parallel 4 --target \
  test_loma_detector_reference_gate test_loma_descriptor_reference_gate \
  test_loma_matcher_reference_gate test_loma_b128_e2e_reference_gate
python3 benchmarks/aicore/gates/validate_all.py --build build_app \
  --backend cpu --tasks loma --full --threads 4 --jobs 1 --download-jobs 1 \
  --output build_app/Testing/loma-reference-cpu.json
```

Run Vulkan separately with `--backend vulkan`. The full selection covers every
published LoMa artifact plus the declared 128D and 256D real-image pipelines;
the historical B128 fixture/probe name now accepts both descriptor dimensions.
Thresholds remain in the existing probes and structured manifest checks.
Each scenario retains source and input SHA-256 values, exporter identity,
reference binaries, native logs and repeat fingerprints beside its report.
Generated truth stays in the build tree. Missing source inputs, non-finite
values, native skips, unstable output or failed accuracy checks fail the gate.
Context recreation is sampled sequentially; native pipeline wall time excludes
model loading and is not a persistent-session throughput measurement.

The frozen three-backend 11-image common margin remains 48/66 and FAIL on each
backend, and the numeric/attribute gates together with the Q8 failures are kept
in full; only an isolated candidate has been accepted so far, and the official
build and complete release status are in the
[llama validation receipts](../../3rdparty/llama/README.md#current-gate-status).

### DeepLSD independent dense-field reference

`run_deeplsd_reference.py` compares every native distance/angle value with
the original wireframe or MegaDepth PyTorch checkpoint. The sample catalog
pins both official checkpoints, their MIT license and the original forward
and VGGUNet source at revision `f7d9d6258c0cd25d4f6eea882853565403d289be`.
The adapter executes those upstream methods unchanged on the exact grayscale
bytes captured by the existing native probe. It does not download assets,
reimplement the network or add an inference dependency to the wheel.

Use the existing PyTorch, NumPy and OmegaConf development environment:

```bash
cmake --build build_app --parallel 4 --target test_deeplsd_capi_load
python3 benchmarks/aicore/gates/validate_all.py --build build_app \
  --backend cpu --tasks deeplsd --full --threads 4 --jobs 1 --download-jobs 1 \
  --output build_app/Testing/deeplsd-reference-cpu.json
```

Run Vulkan separately with `--backend vulkan`. The manifest enforces normalized
distance relative L2 <= 0.01, physical distance MAE <= 0.05 pixels and angle
MAE <= 0.01 radians for every selected quantization. Orientation errors use
the shorter distance modulo pi, matching the original training loss.
The existing native RGB/grayscale equivalence and invalid-stride checks remain
active. Raw native
captures, reference fields, source/input/runtime identities and repeated
output fingerprints remain beside the scenario report. A registered gate is
not passing evidence until those real executions succeed; dense-field parity
does not establish labelled line-segment accuracy or release performance.

### QuerySplat independent TTO reference

The registered comparator pins QuerySplat revision
`6b6f5b42763bb2e7195fcbb9db8e09f1825c83f8`, its recursive submodules, decoder
configuration and reference executable. It rejects stale binaries, extra source
changes, missing views and non-finite reference outputs. Gaussian Pearson must
remain at least 0.9995 and every selected render view must reach 20 dB PSNR.

That upstream revision's linear backward directly transposes block-quantized
weights. Its Q8 TTO can therefore produce invalid memory accesses or non-finite
gradients. The reviewed
[`reference-tto-linear-vjp.patch`](tests/querysplat/reference-tto-linear-vjp.patch)
casts the effective weights to F32 before transposing, as required by the
linear VJP. Apply it only to a separate pinned reference checkout and rebuild
the upstream CLI there; preserve the original source, binary and failed report.
The comparator accepts exactly this full-index source-diff SHA-256:
`9ec253768bdabec04afa015a39fa67ee57dbe76bd561a476fd8c459bb79ae5ac`.
It records the correction and diff digest in every report. This does not allow
other edits, alter checkpoints, losses or thresholds, or turn an old failed
reference run into a pass. The corrected reference still requires real-model
execution and numerical validation.

CPU TTO can exceed the runner's default 3,600-second scenario deadline. Set
`--timeout` explicitly for this selected scope; the deadline includes both
the candidate and its independent reference. For example, use
`--tasks querysplat --scenarios querysplat-tto --timeout 172800 --threads 4
--jobs 1` with the existing `validate_all.py` command and both `--reference`
paths. Keep the release profile's repeats, warmups and forwards when collecting
release evidence. Increasing the deadline does not change numerical gates.
The probe reports `querysplat_tto_sampling` with actual warmup/measured counts,
median and nearest-rank p95 around complete native refinement calls, separately
from forward inference and reference execution. Every TTO sample resets the
inferred KV state; refined fingerprints must agree within and across process
repeats. The comparator rejects missing or mismatched sampling receipts.

`test_querysplat_tto_matmul` checks the graph-local CPU reduction hint against
the existing vector-dot path and independent double-precision products,
including batched, broadcast and strided inputs. It also checks that a hinted
operation leaves subsequent unannotated dispatch unchanged. This operator
regression does not replace full-resolution encoder, decoder and TTO gates.

## Runtime Artifacts

| Artifact | Policy |
|---|---|
| `libAICore` | The only inference library linked by consumers |
| ggml core/base | Private, version-locked AICore runtime |
| ggml CPU backend | Required CPU fallback |
| Vulkan backend | Linux/Windows default when configured; not supported on macOS |
| Metal backend | macOS default |
| CUDA backend | Optional; dynamically loaded without a mandatory `libAICore` CUDA dependency |
| SYCL/OpenCL | Explicit opt-in development backends |

Backend modules are loaded from the AICore runtime directory. Do not copy
`libggml*.so` into `bin/plugins/`; that directory is reserved for application
plugin modules.

Auto device order is CUDA -> Vulkan -> CPU on Linux/Windows when CUDA is built,
Vulkan -> CPU otherwise, and Metal -> CPU on macOS. Device discovery alone does
not prove that a model graph is accurate on that backend; parity tests remain
authoritative.

## Build

```bash
cmake -S . -B build_app \
  -DAICore_ENABLED=ON \
  -DAICore_BUILD_TESTS=ON
cmake --build build_app --target AICore aicore-contract-tests -j4
```

Use only `AICore_*` public options. Internal `GGML_*` cache entries are derived
by `cmake/AICoreOptions.cmake`; do not pass them as user configuration.
The unified library compiles every public task contract. Task-specific plugin
switches control Qt consumers only and never remove a task contract from AICore.

ggml is an ExternalProject. Persistent modifications are ordered unified diff
patches in `3rdparty/llama/llama-patches/manifest.yaml`. Extracted sources under any
`build*/ggml/` tree are disposable and must not be committed.

## Test Entry Points

```bash
# Fast public ABI/runtime contracts, no model assets
cmake --build build_app --target aicore-contract-tests -j4

# Focused C API selection; assets/device requirements follow each test label.
# The model-asset members (probe_*, *_capi_load, *_e2e) skip (77) unless
# CLOUDVIEWER_TEST_RUN_HEAVY=1 is set; hermetic members always run.
ctest --test-dir build_app -L capi --output-on-failure -j1

# Real-asset matrix for one backend (default light tier; add --full for the
# complete matrix including all sam3/trellis models)
python3 benchmarks/aicore/gates/validate_all.py \
  --build build_app --backend cuda \
  --output build_app/Testing/aicore_validation.json
```

Missing assets use exit 77 only in tests configured to skip. A complete
validation claim must reject missing task/model/quantization/backend rows. See
[`tests/TESTING.md`](tests/TESTING.md) for the evidence and benchmark protocol.

The model matrix must run without plugin targets. qRelateAnything's model-free
temporal tracker and replay comparisons remain in that plugin's existing
`test_relate_temporal` and `test_relate_temporal_upstream` CTest entries; they
are not AICore inference capabilities or Python-wheel numeric scenarios.
Relation model coverage and its independent upstream checks remain in the
native manifest.

## Unified C++ CI

The root [tests module](../../tests/README.md) owns registration, prerequisites
and CI profiles. Run the common headless gate from the repository root:

```bash
cmake -DBUILD_DIR=build_app -DJOBS=4 -P tests/Run.cmake
```

`aicore-contract-tests` remains an AICore-only developer target. Direct CTest
examples assume prerequisites are built; they do not cover every repository
module or replace strict real-model numeric validation.
