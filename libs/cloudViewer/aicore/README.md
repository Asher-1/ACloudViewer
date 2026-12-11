# AICore facade source layout

This directory adapts the public AICore C ABI to owned C++ results and RAII
sessions. It remains one `aicore` object target assembled into CloudViewer;
task folders are source boundaries, not additional runtime libraries.

```text
aicore/
  AICore.h                 convenience include for existing C++ callers
  assets/                  native catalog and explicit model preparation
  common/                  runtime, shared value types and private copy helpers
  <native-task>/           task session, options and task-owned result types
```

Task folder names match `core/AICore/src/tasks`. Include the owning header,
for example `cloudViewer/aicore/depth/Depth.h`, when only one task is needed.
Shared results live under `common/` only when multiple tasks consume them.
The table pipeline explicitly composes OCR: public table types include OCR
results, and `ocr/OcrPrivate.hpp` owns the private context and result-copy
contract. Private `.hpp` files are excluded by the existing SDK header install
rule. AICore itself never includes or links this facade.

The matching `libs/Python/pybind/aicore/<native-task>/` directory owns each
Python binding. Its small registration entry installs shared types before task
contracts and OCR before Table. The existing `cloudViewer.aicore` API remains
flat; source layout does not change Python names. Binding-only scalar list
adapters preserve Python lists while using the module's canonical opaque
container declarations consistently across translation units.

Tests live in `python/test/aicore/test_<native-task>.py`, and executable examples
under `examples/Python/aicore/<native-task>_inference.py`. Both read the native
recipe catalog; neither registers another model table or downloader. Shared
selection, asset preparation and reports keep one implementation in their
existing owner.

To extend a task, update its AICore ABI/catalog first, then its facade and
binding files, task tests and examples. Add explicit source entries to these
module CMake files. Do not change root packaging helpers or add task libraries.

The public header dependency graph is acyclic. Existing callers can retain the
aggregate include; task implementations and task bindings include their owning
headers directly. The module CMake files are the only build registration points
changed by this source split; SDK header installation remains recursive through
the existing CloudViewer install rule.

## Linux verification, 2026-12-04

The installed CPU wheel used for these checks has SHA-256
`ca1050919be8126c2195645ead0d6f1332c4ddc7620c9d211baa64b6a21c9f33`.
Its AICore runtime matches the native candidate by SHA-256. Local reports are
under `build_aicore_wheel_cpu/Testing/release-closure-20261204/`.

| Check | Evidence and limits |
| --- | --- |
| Installed wheel dependencies | 130 native payloads checked; CPU/Vulkan present; no plugin, app, VTK GUI, libarchive or ggml CUDA dependency |
| Python API suite | 2296 passed, 3009 skipped; the report remains INCOMPLETE |
| Attribute Python inference | Both published recipes passed on CPU and Vulkan; 173 tests per selected backend |
| Attribute standalone batch example | Copied task example uses the installed wheel, reuses both cached recipes with network syscalls denied, and exports every JSON/NPZ result on CPU and Vulkan |
| Published ReID subset | Eight recipes passed preparation, inference and exports on CPU and Vulkan; functional scope, without numerical or release performance acceptance |
| Attribute native accuracy/stability | Both models passed on CPU and Vulkan against pinned original ONNX outputs; developer profile, without release performance acceptance |
| Installed SDK consumer | Actual installed exports work after moving the prefix; the external consumer links and calls the facade and C ABI without build-directory paths |
| SDK full installation | Incomplete: the recorded root install stopped while rewriting a copied Colmap executable's old build-directory RPATH. Rebuild that target before repeating installation; this failure does not establish a packaging defect. App targets are also outside the completed wheel build, and the successful SDK link check does not close full installation |
| Publication metadata | The installed 871-record snapshot passed 868 rows; its three missing YOLO-NAS URLs are now published at immutable revision `cdbd61af50552f67923c11dd4924c73a92915b25` after owner confirmation of redistribution permission. Source catalog and contract assertions are updated; the frozen wheel still needs rebuilding |
| YOLO-NAS cold downloads | All three published S/M/L assets passed independent size and SHA-256 checks after preparation through the AICore asset service from an initially absent cache |
| QuerySplat earlier decoder-mismatched diagnostic | The initial reference lacked JPEG headers and silently used stb for JPEG fixtures named `.png`; its F16/F32 Pearson values near 0.989 are retained as failed diagnostics, superseded by the matched-decoder runs below |
| QuerySplat reference decoding | The rebuilt pinned reference uses existing libjpeg. Its 3,145,728 preprocessed float values match the wheel's Qt-decoded input exactly. The comparator rejects missing JPEG/WebP support for selected inputs, including extension/content mismatches |
| QuerySplat matched-decoder CPU forward | Q8, F16 and F32 each pass the strict four-view Gaussian and render gates: Gaussian and render buffers are byte-identical to the independent pinned executable, with two repeat forwards per precision. Reports and buffer identities are in `querysplat/remote-linux/wheel-candidate-jpeg-forward-{q8_0,f16,f32}/`; this does not certify TTO, Vulkan or performance |
| QuerySplat image formats | Corrected RGB output row offsets for GRAY/RGBA/BGRA inputs; padded format regressions pass the root CTest registration and ASan/UBSan. This source fix is not yet in the identified wheel |
| QuerySplat TTO | Failed: matched-decoder two-step Q8 reference output contains 7,340,032 non-finite Gaussian values; native output is finite. F32 is finite but Gaussian Pearson is 0.991399, below 0.9995, despite render PSNR 38.239 dB. Both reports and reference logs are retained under `querysplat/remote-linux/wheel-candidate-jpeg-tto-{q8_0,f32}/`; reduced-shape gradient checks cannot replace the registered full-model oracle |
| Florence2 interrupted cold download | The original failed transport receipt is retained; resuming the partial file through AICore completed with the exact published size and SHA-256. All 169 original/supplement files are now present; `assets/publication-cold-resume-florence-results.json` records recovery |
| New RT-DETR-OBB publication | Ten open RT-DETR-OBB source-F32 conversions are pinned to `2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009`, retaining Apache-2.0 terms and bitwise conversion evidence; publication is separate from model/backend acceptance |
| RT-DETR-OBB cold downloads | All ten files passed native asset preparation from an initially absent cache and independent final size/SHA-256 verification; `assets/rio-cold-results.json` retains each result |
| Aggregate published transfer integrity | All 182 unique files (24,578,901,504 bytes) from the four publication batches pass independent final size/SHA-256 verification in `assets/publication-cold-complete.json`. The report records the original Florence2 transport timeout and successful native continuation separately; it does not certify inference |
| Published scenario migration | Removed `local_only` from the 27 NAS and 50 RT-DETR-OBB numeric scenarios after publication, so they participate in automatic downloads and release coverage. The existing validator regression suite passes all 186 tests |
| Published NAS/RiO installed CPU inference | All 13 selected models pass 226 functional tests in installed r2 wheel `f7eeb213200ffaa04f8dcb76c8bee14f2c0024b7f288403a59b43b3cf433e55c`, including oriented output, class filtering and top-k. The report is `installed-wheel/published-nas-rio-20261204/python-cpu.json`; numerical/backend acceptance remains separate |
| Existing RMBG SDK reuse | An external consumer of the relocated installed `CloudViewer::CloudViewer` and `CloudViewer::AICore` targets enumerates and prepares the three existing RMBG-2.0 F32/F16/Q8 cached files successfully. It uses the first identified runtime, retains its dependency audit, and adds no weights or download table; `sdk-consumer/existing-rmbg-consumer/receipt.json` records this limited scope |
| Existing RMBG standalone batch example | A copied example uses the installed r2 wheel and the existing F16 asset in one two-thread CPU session for two images. Both RGBA PNGs preserve the original RGB exactly, match the input dimensions and contain alpha values spanning 0 through 255; `installed-wheel/existing-rmbg-batch-r2-20261204/` records input/output digests and checks. This verifies batch execution and export, not upstream numerical accuracy |
| Existing RMBG installed r3 CPU/Vulkan | The three existing F32/F16/Q8 recipes each run with explicit two-thread sessions; CPU and Vulkan independently pass all 174 selected functional tests without skips. `installed-wheel/existing-rmbg-bounded-20261204/` records exact session-thread arguments and outputs. The native numerical gate was explicitly deselected and remains separate |
| Rebuilt CPU wheel r2 | Wheel `f7eeb213200ffaa04f8dcb76c8bee14f2c0024b7f288403a59b43b3cf433e55c` passes installed dynamic dependency auditing, the four selected native contracts and the root Python test bridge. Its API suite fails 123 new YOLO option assertions against the older binding; the failure is retained pending r3 rebuilding, rather than counted as acceptance |
| Rebuilt CPU wheel r3 | Frozen wheel `ef6bcde6fa598697f9b2ca91a35ba551fc2e44220e84c71d047604edf5100316` and runtime `7a52112482c0520771c4156f0865134ac6903c4c559668e09314acd86b0b6662` pass installed dependency auditing, four native contracts, the root Python test bridge and all 2332 executed API tests. The 3053 skipped model/numerical cases remain INCOMPLETE, and the full catalog still fails the separate unpublished RMBG-1.4 entry |
| Gold-YOLO portrait input | Reproduced a tensor-shape assertion caused by the facade omitting the existing native `letterbox_auto` option. Passing the original source-export setting fixes the minimal CPU/Vulkan reproducer. The facade now forwards that option and the existing segmentation mask policy; installed-wheel matrix verification is pending |
| MultiViewRecon explicit device selection | Removed the task-local GPU discovery and silent CPU fallback; the task now acquires the existing strict `BackendLease` directly. Its extended native contract and installed C ABI checks reject unavailable/unknown explicit devices before model loading, while CPU, Vulkan and auto retain their canonical resolved identities |
| Initial CUDA experimental artifact | Failed installed-runtime identity: a copied CPU binding retained its original build RPATH and the packager selected that older runtime. The failed receipt is preserved in `installed-wheel/cuda-final-installed-bounded-20261204/`. Rebuilding both binding variants through the existing same-directory CPU/CUDA sequence resolves this experimental-copy issue without changing the packaging mechanism |
| Final installed CUDA wheel | Frozen wheel `2eb5ed05601c16395c83007b7856184b7fa860809a2fa4c9a884405b72e3ab04` uses runtime `1836e062ca96c8fbc3f026f199c363975e7c0698f7f6eede224a2ec6d2ba273b`. All 131 ELF payloads pass dependency auditing, all 18 AICore/ggml files match the candidate, five native contracts and two CUDA tensor checks pass, and the API suite has 2332 passes with 3053 skips. Attribute functional tests pass 173 cases per CPU/Vulkan backend. The whole receipt remains FAIL for the unpublished RMBG-1.4 URL |
| CUDA wheel without a visible CUDA device | A fresh isolated process with `CUDA_VISIBLE_DEVICES` empty imports the CPU binding and enumerates AICore models/recipes successfully, using the exact same identified runtime. `installed-wheel/cuda-two-pass-installed-bounded-20261204/provenance-and-cpu-import.json` records this scope; it does not certify model inference on a driver-free host |
| Final installed CPU wheel r4 | Frozen wheel `ed91c72bb1262409a2cc95e8083f990ec46e61e8ef034a3b0c5fa1d6cf0576a5` uses the same `1836e062ca96c8fbc3f026f199c363975e7c0698f7f6eede224a2ec6d2ba273b` runtime. Installed runtime/kernel identities, dependency closure, strict device selection, five native contracts and all six selected root test-bridge checks pass. Its API suite has 2332 passes with 3053 skips; the full metadata audit still fails the one RMBG-1.4 URL. Source hashes are unchanged during this build; `installed-wheel/cpu-r4-installed-bounded-20261204/` preserves every step |
| Published YOLO installed r4 CPU/Vulkan | Each backend passes all 828 selected functional checks, including inference and exports for 128 published recipes, with no skips and explicit two-thread sessions. `installed-wheel/published-yolo-r4-bounded-20261204/` records the 224 excluded recipes, exact runtime identity and per-session thread arguments. The numerical gate is deselected and remains separate; this result closes the Gold-YOLO portrait functional regression without claiming full YOLO numerical acceptance |
| Frozen CPU wheel r6 identity | Wheel `6f3380cdd72dcb60f60158abec05bab6bf160796b7241c07c2b23e97f63fe367` contains runtime `94c162e49519f6bb7889df9bca5f17ad7c05fa3dc47e230e15caf5e635a814c3`. The corresponding artifact and receipt are under `installed-wheel/cpu-r6-layout-viewers-retry2-20261204/`; later source fixes do not retroactively qualify this artifact |
| Current batch/API examples | Explicit batch constructor/method overrides, auxiliary session thread forwarding and numeric QuerySplat NPZ loss export pass 83 focused checks with one numeric case deselected. `installed-wheel/coverage-audit-r7/batch-options-unit-v2.{log,xml}` tests current orchestration/examples with frozen native metadata; it is not a newly packaged wheel or real-model matrix pass |
| Independent-reference contract | All 188 validator unit checks pass. Strict CPU and Vulkan full preflights each reject 65 scenario contracts across 22 tasks, before inference (`execution_started=false`). Both `full-numeric-*-independent.json` reports remain FAIL under `installed-wheel/coverage-audit-r7/`; structural invariants and backend-only parity cannot establish upstream accuracy |
| Frozen r6 F32 QuerySplat TTO | Matched-decoder, one-view, two-step CPU diagnostics fail Gaussian Pearson at `0.9914316106 < 0.9995`; render PSNR is 38.091 dB. `installed-wheel/coverage-audit-r7/querysplat-r6-tto-f32/` preserves the independent pinned reference, inputs, outputs and failure. One run without warmup is not release stability or performance evidence |
| QuerySplat LPIPS session ownership | Replaced the process-static first-model host weights with model-session-owned weights. The private before/after regression reproduces nonzero loss from a zero-linear-weight second model before the fix and exact zero afterward. Its receipt is `installed-wheel/coverage-audit-r7/querysplat-r6-tto-f32/lpips-regression.json`; the root-registered whitebox test and newly packaged artifact require separate verification |
| Installed CPU wheel r7 | Wheel `35e0de8133c22232373ef3f3aa5804440ad644d91866b1b1b575b429d33d868c` contains runtime `7a64152a0d12ea075443cefc65a781d376ebf707933fdf66c4393f6c85e2d994`. Runtime/kernel identities, dependency closure, backend policy, six native contracts and the root test bridge pass. Python tests report 2371 passes and 3061 skips, so the model/numerical verdict remains INCOMPLETE; `installed-wheel/cpu-r7-api-lpips-bounded-20261204/receipt.json` records unchanged source hashes during packaging |
| Installed r7 usage and documentation | The installed CLI runs both existing PULC recipes on CPU and Vulkan with explicit four-thread session overrides and verified output files. Sphinx builds the tutorial and 96 public-member pages with warnings treated as errors, using only the installed package. Receipts are `installed-wheel/coverage-audit-r7/installed-api-r7/receipt.json` and `api-doc-installed-r7.json`; these are functional/documentation checks |
| Registered LPIPS ownership regression | `test_querysplat_lpips` builds and passes through root CTest (1/1). `installed-wheel/coverage-audit-r7/lpips-registered-{build-retry,ctest}.log` records the synthetic model-isolation regression; real-model TTO remains a separate gate |
| Frozen r6 Q8 QuerySplat TTO | The repeated strict one-view, two-step CPU comparison fails: native Gaussian values are finite, while the pinned reference returns 7,340,032 non-finite values. `installed-wheel/coverage-audit-r7/querysplat-r6-tto-q8_0/` preserves commands, model/runtime hashes and the failed report; a reference failure cannot qualify as a pass |
| LPIPS numerical isolation diagnostic | For a deterministic 32x32 image pair and the real pinned LPIPS weights, current native, clean upstream and upstream compiled with AVX2 produce byte-identical loss and all 3072 gradients on the same host. `installed-wheel/coverage-audit-r7/querysplat-r6-tto-f32/lpips-differential-remote/` excludes this particular compiler-flag hypothesis, without claiming full-resolution or end-to-end TTO acceptance |
| Full-shape QuerySplat decoder isolation | The full F32 decoder runs with 8192 Gaussian tokens, equal memory, inputs and output gradients. All four memory-gradient relative L2 errors are below 4.1e-6, and the minimum updated-memory Pearson is 0.9999999984. `installed-wheel/coverage-audit-r7/querysplat-r6-tto-f32/gradient-full-remote/` is a decoder diagnostic, not end-to-end TTO acceptance |
| QuerySplat host backward isolation | Identical 524288-Gaussian inputs produce byte-identical renders, SSIM/L1 losses and image gradients. At one host thread all five Gaussian-gradient fields are also byte-identical, including repeat runs. At four threads the pinned upstream varies against itself (rotation-gradient relative L2 about 0.001); `installed-wheel/coverage-audit-r7/querysplat-r6-tto-f32/host-differential-remote/` records both implementations and repeats. The exact r7 end-to-end recheck remains mandatory |
| Installed r7 independent PULC accuracy | Both published person/vehicle models pass pinned original ONNX comparisons on CPU and Vulkan (four sequential cases, four inference threads). Maximum probability errors range from 2.98e-7 through 7.75e-7, below 0.001; decoded attributes match and repeated output is stable. `installed-wheel/coverage-audit-r7/pulc-independent-r7-bounded/receipt.json` is scoped numerical evidence, not a complete matrix or release performance pass |
| Installed CPU wheel r10 and API help | Wheel `c850259b35e1361c5307643563be1b9dbb3e3065fbc8e23de0788c4da987de20` contains runtime `9645f6df661424dfe2f8e8647130cb6e9fe51903b8e45a6606ffe6836fbfdbf5`. Runtime/kernel identities, dependencies, backend policy, seven native contracts and the root Python bridge pass. Python tests report 2413 passes and 3069 skips, so model acceptance remains INCOMPLETE. All 34 session constructors/public methods have help, and 96 installed API pages build with Sphinx warnings treated as errors; `installed-wheel/cpu-r10-constructor-docs-bounded-20261205/` and `installed-wheel/coverage-audit-r7/api-doc-installed-r10/` retain the receipts |
| Complete LoMa independent numerical scope | The r9 runtime executes all 22 catalog models and two compositions on each backend with pinned ONNX models and real images. CPU passes 21/24 cases and Vulkan passes 17/24; both verdicts are FAIL, without missing models or skips. `installed-wheel/coverage-audit-r7/loma-r9-independent/` preserves separate CPU/Vulkan raw evidence. These developer-profile runs do not establish release performance |
| LoMa precision diagnosis and pending fix | In a process-local experiment, preserving F32 convolution columns and requesting strict F32 matrix operands reduces the Vulkan F32 DeDoDe-B maximum error from 0.018143415 to 0.0000042915344, passing the unchanged gate. The CPU F16 experiment still fails. `installed-wheel/coverage-audit-r7/loma-f16-cpu-conv-diagnostic/` records unchanged model/reference/runtime identities. The task-owned GPU graph fix requires a rebuilt candidate and numerical revalidation; this diagnostic does not certify the source change or resolve quantized-model errors |
| Installed r11 and LoMa follow-up | Wheel `4eac0406fed78fea5f03a7b59782686c1439e02e3597ba18c230b0d513ba09f7` contains runtime `5fdd05c74147cbbc73e51a8d84441fb66fb23293b519af82c62434384afbf28b`; packaging, runtime/kernel identity, dependency, backend, native contract and default Python checks pass. Both F32 Vulkan descriptor gates now pass, but the B128 pipeline still fails. Process-local convolution and strict-matrix experiments restore both compositions to precision/recall 1.0; the source fix still requires a new candidate and full numerical revalidation. Receipts are `installed-wheel/cpu-r11-loma-precision-bounded-20261205/`, `coverage-audit-r7/loma-r11-focused/` and `loma-r11-conv-matmul-diagnostic/` |
| Real stateful Python methods on r11 CPU | Two D-FINE recipes pass class/IoU state restoration, SAM2 tiny passes instance propagation/reset and SAM-HQ passes explicit tracker rejection. Relation's first run exposed the generic test's incorrect treatment of native masked padding as a numeric failure; after preserving its documented negative-infinity sentinel contract, the same recipe passes real text encoding and ownership checks. `coverage-audit-r7/stateful-real-r11-cpu.json` retains the failed attempt and `stateful-relation-r11-cpu.json` its correction. This is selected functional coverage, not complete model accuracy |
| Actual-input QuerySplat TTO seed | With the same real one-view input and F32 weights, the pre-update TTO Gaussian Pearson is 0.9999992601; geometry-head relative L2 is 5.41e-6 and color-head relative L2 is 0.00397. `coverage-audit-r7/querysplat-actual-r10-seed/` preserves layer tokens, cameras, four KV memories and heads from the unchanged candidate and pinned independent source. This narrows the remaining divergence to the optimization path but does not close the failed two-step TTO gate |
| Installed r12 and real LoMa F32 Vulkan pipelines | Wheel `e3e9d33be656314f9fad0d2ebe47b51bf885bbc5e51d97fce5df931db1a3676a` contains runtime `f12ee36721f57482293695ed4f2f500670c2fc970f50857fc1ecdde21150ed61`. Eight native contracts, dependency/backend checks and the installed Python suite pass (2413 passed, 3069 skipped). Both F32 Vulkan descriptors and both real-image compositions pass their unchanged independent ONNX gates, with matching precision/recall 1.0; the B128 maximum score error is 0.000037759542. `installed-wheel/cpu-r12-loma-pipeline-bounded-20261205/receipt.json` and `coverage-audit-r7/loma-r12-focused/receipt.json` identify the exact candidate. F16/Q8, the complete backend matrices and QuerySplat TTO remain unaccepted |
| Installed r12 Python surface | Live metadata inspection finds 32 tasks, 884 model entries, 823 recipes, 479 samples and 34 sessions with 88 public methods including `close()`. Every model has a declared recipe consumer, and every session constructor/public method has explanatory help. `coverage-audit-r7/installed-r12-api-inventory.json` records the installed package path and inventory; this is interface visibility, not execution of every model/method |
| Installed r12 usage documentation | The expanded tutorial covers explicit preparation, recipe selection, reusable sessions, local inputs, batch errors and visualization. Sphinx builds it and 96 API pages with warnings treated as errors against the installed package; `coverage-audit-r7/api-doc-installed-r12b/receipt.json` passes. The preceding failed underline-length attempt is retained separately. This checks documentation and help, not real-model accuracy |
| Current full numerical preflight | CPU and Vulkan each reject 59 insufficient independent accuracy contracts across 20 tasks before inference, with `execution_started=false`. `coverage-audit-r7/full-matrix-r12/{cpu,vulkan}/validation.json` retains both nonzero failures. All 188 validator unit cases pass; two plugin-only Relation temporal rows were removed from the wheel matrix, while its 52 genuine numeric scenarios remain registered |
| Actual-input first QuerySplat TTO step | The pinned independent reference and exact r12 candidate complete the same real one-view, full-resolution first step. Pre-update Gaussian Pearson is 0.9999992601, but image-gradient relative L2 reaches 0.06339 and the first geometry-memory gradient reaches 0.39403; the first updated-memory maximum difference is 0.01004. `coverage-audit-r7/querysplat-actual-r12-step/` retains 34 stage buffers and comparisons. This isolates error amplification and does not close the failed end-to-end two-step gate |
| QuerySplat CPU reduction isolation | With identical pinned encoder outputs, cameras and four KV seeds, the r12 TTO forward differs from the independent reference. Redirecting only non-aligned F32 CPU matrix reductions from the newly enabled SGEMM tail path to the existing vector-dot path restores byte-identical geometry heads, color heads and all 7,340,032 Gaussian values. `coverage-audit-r7/querysplat-{injected,tail}-r12/` preserves both experiments. The private diagnostic library is not packaged; this identifies a root cause but does not certify a production fix, real-encoder TTO or release performance |
| QuerySplat CPU encoder rounding isolation | Explicit fused online-softmax sum updates restore all 154 real-image encoder stages, including 8,527,872 final token values and the camera pose, byte-for-byte against the pinned independent reference. `coverage-audit-r7/querysplat-softmax-fma-r13/` retains the private diagnostic. Production patch `0040-acv-cpu-f32-attention-fma.patch` applies this arithmetic only to explicitly F32 attention nodes; the shared encoder marks these nodes only for its session-local accuracy option. Default MultiViewRecon policy is unchanged. All five ordered patch chains pass forward, reverse and idempotent replay in `querysplat-attention-r14b-patch-replay/` |
| Reviewed independent Q8 TTO reference correction | The original reference transposes block-quantized weights directly, causing non-finite Q8 TTO outputs. The three-line `tests/querysplat/reference-tto-linear-vjp.patch` casts the effective weights before transposition. The comparator accepts only that exact reviewed diff and records its identity; model inputs, losses and acceptance thresholds are unchanged. The original failing source/build is preserved. `coverage-audit-r7/querysplat-reference-vjp-r13b-build/` identifies the corrected reference; a successful reference build alone does not establish TTO acceptance |
| Installed r14 CPU attention candidate | Wheel `37cf98d539f610e1423efb8a5323e37b0e9d57f94713911cd10e0f961143fb1c` contains runtime `89465ad50f8c1af63541daefd91b35a9a7c10e582cfe80c0c1f4eb7221479220`. All 11 native contracts pass, including graph-local attention and non-aligned TTO reduction regressions. Runtime/kernel identities, dependency closure, backend policy, the root Python bridge and 2413 Python cases pass; 3069 real-model cases are skipped, so their verdict remains INCOMPLETE. `installed-wheel/cpu-r14-querysplat-attention-bounded-20261205/receipt.json` records the candidate and unchanged consumed source snapshots. Full real-model TTO and the complete numerical matrix still need passing reports |
| Fresh r14 CPU F32 TTO | The original 512-pixel, one-view scene completes two refinement steps with the pinned independent reference. All 7,340,032 final Gaussian values and the 786,432 rendered RGB values are byte-identical, verified by paired SHA-256; Gaussian Pearson is 1.0 and render PSNR uses the exact-match sentinel 99 dB. `coverage-audit-r7/querysplat-r14-tto-f32/{receipt,numeric-report,byte-identities}.json` retains the exact candidate, inputs and reviewed reference identity. This single execution closes this F32 numerical case only; registered Q8 TTO, Vulkan, repeated stability and release A/B remain separate |
| Fresh r14 CPU Q8 TTO | The same full-resolution, one-view scene completes two refinement steps with the independently built, reviewed Q8 reference correction. All 7,340,032 final Gaussian values and 786,432 rendered RGB values are byte-identical, confirmed by paired SHA-256. Gaussian Pearson is effectively 1.0 and exact-match render PSNR is 99 dB; unchanged gates remain 0.9995 and 20 dB. `coverage-audit-r7/querysplat-r14-tto-q8_0/{receipt,numeric-report,byte-identities}.json` preserves inputs, candidate and reference identities. Together with F32 this closes these two CPU numerical cases only, without certifying Vulkan, repeated release stability or performance A/B |
| Installed r15 Python/image contracts | Wheel `fd584fb76b2c7e650211cbe0c5acb01958b74359bff4331a67f4ae79fc736b5d` preserves all 14 packaged AICore/ggml payload identities from r14. It fixes grayscale/RGBA adaptation in RGB-only tools and flat QuerySplat CHW render display without changing saved arrays. All 2442 executed Python cases, dependency/backend checks and warning-clean Sphinx tutorial/API generation pass; 3069 skipped model cases keep the Python report INCOMPLETE. `installed-wheel/cpu-r15-image-contracts-bounded-20261205/{receipt,runtime-equals-r14}.json` records unchanged consumed build/test/doc inputs |
| Installed r15 actual image/3D viewers | The saved, numerically checked F32 TTO render and 9,893 sampled Gaussian centers display in the installed wheel's native image/geometry viewers under software GLX. Both captured buffers are finite and nonblank; the screenshots were inspected. `coverage-audit-r7/installed-native-viewer-r15/receipt.json` binds them to the actual TTO output digest. This checks these two display paths, not every model's visual result or rendering performance |
| Installed r16 reference-gate candidate | Wheel `eefbeddf37d59d2ad463eed46b786f734dabf32f69766984c404ed7df3e54777` contains runtime `3c25972f884e13da2bda45680182e682e0cbd1ceb46f4c67aabfc437a21ca73d`. All 12 native contracts, validator/comparator/reference units, dependency and backend checks, 2453 Python cases and warning-clean installed API/tutorial documentation pass. Dense face point previews, strict release sampling, native deadline forwarding and owned timeout-tree cleanup are included. The five new pinned DeepLSD reference assets change the catalog/runtime identity; r14 numerical receipts remain tied to r14. `installed-wheel/cpu-r16-reference-gates-bounded-20261205/receipt.json` records unchanged consumed sources. The 3074 skipped model cases keep the ordinary Python verdict INCOMPLETE |
| DeepLSD r16 complete CPU model selection | All six published models execute against their pinned original PyTorch checkpoint, with two context repeats, one warmup and two timed forwards. Both families' F32/F16 models pass; both Q8 models fail reproducibly, including distance-field error, so the verdict is FAIL. MegaDepth Q8 normalized-distance relative L2 is 0.0621884 and wireframe Q8 is 0.0317581, against the unchanged 0.01 gate. `coverage-audit-r7/deeplsd-r16-full/cpu/validation.json` preserves the actual runs and the original adapter. This report predates the correction to circular orientation error matching the upstream loss; that correction does not resolve either Q8 distance failure |
| DeepLSD Q8 weight-loss isolation | Running the original network with the actual public Q8 effective weights also fails (MegaDepth relative L2 0.0624811), while native versus those effective weights passes (0.00348998). Restoring only the first encoder block's 37,440 weight values in an isolated experiment restores the original-checkpoint gate on that sample. `coverage-audit-r7/deeplsd-r16-full/{quantization-isolation-md,sensitive-weights-isolation-md}.json` records this diagnosis. The existing task quantizer now preserves that block for Q8 only; no published model has yet been replaced, and the new assets require both-family, second-image and backend validation before acceptance |
| QuerySplat TTO sampling correction | The previous probe repeated forward inference but refined only once. The source probe now resets inferred KV state between TTO samples, applies the requested warmup/measured counts, checks refined fingerprints and reports median/p95; its comparator rejects absent or mismatched native counts. Rebuilding and real-model verification remain required. Historical single-run r14 numerical receipts are unchanged and do not establish release sampling |
| Installed r17 quantizer and sampling candidate | Wheel `f84769e6d9c8e35ca16e25cde937f7b3a87d6a1c065092305ec3d60a63e0ddbe` contains runtime `481bd427137ce2ec08b070348a134936974aab769a4257494b599506d2bbc98d`. All 13 native contracts, 13 QuerySplat comparator cases, 192 validator cases, eight DeepLSD reference cases, 2453 Python cases and warning-clean installed API/tutorial documentation pass. The first-block Q8 policy is exercised through the public task quantizer; TTO receipt validation rejects incorrect measured counts. `installed-wheel/cpu-r17-deeplsd-quantizer-bounded-20261205/receipt.json` records the frozen build and verification inputs. The 3074 skipped Python model cases keep that report INCOMPLETE; neither a new quantized asset nor repeated real-model TTO is accepted by these checks |
| DeepLSD isolated r17 Q8 candidates | Both original checkpoint families and all six catalog model variants pass the unchanged CPU PyTorch dense-field gates in two process repeats. The corrected Q8 candidates also pass a second held-out image for both families. `coverage-audit-r7/deeplsd-r17-candidates-v2/{cpu/validation.json,heldout-cpu/}` retains the full outputs, source/checkpoint identities and candidate hashes. These candidates have not passed Vulkan or publication/cold-cache acceptance and have not replaced the current catalog assets |
| LoMa r16 complete CPU selection | All 22 catalog models and both declared real-image compositions execute with two process repeats, one warmup and two measured forwards. Twenty-one of 24 scenarios pass, including all matchers, both detector quantizations, both F32 descriptors and both compositions. DeDoDe-B F16, DeDoDe-G F16 and DeDoDe-G Q8 fail their unchanged original ONNX gates in both processes. `coverage-audit-r7/loma-r16-independent/{receipt.json,cpu/validation.json}` retains the nonzero FAIL and exact runtime/input identities; quantization and backend diagnosis remain open |
| Open3D-style feature arrays and batch validation r21 | The unpublished API now returns independent C-contiguous NumPy arrays for keypoints (`float32`, N by 4), match indices (`int32`, M by 2) and scores (`float32`, M). Empty feature dimensions and ownership after result destruction are tested. Fixed-input recipes reject surplus files before preparation; an explicit task without a default recipe raises instead of returning an empty success. Local Open3D's registration feature and nearest-neighbor bindings provide the naming, named-argument and array-documentation precedents; owned copies and session methods follow AICore's actual lifetime/inference semantics |
| Installed CPU wheel r21 | Frozen wheel `290f20609db11526a9116dd1d86c3f26060d0d869833b79bf487156b59e9c335` contains runtime `1a6357aa9fb98a80e93ada37af12ec1e433d0c3f440728364f60bbfd0e77c284`. Dependency/kernel identities, backend defaults, 13 native contracts, the root Python bridge and strict four-worker installed Sphinx API/tutorial generation pass. Full-catalog interface checks report 2469 passed and 3071 skipped; skipped asset/inference/numeric cases remain INCOMPLETE. `installed-wheel/cpu-r21-open3d-api-ci-20261206/receipt.json` records unchanged consumed source snapshots; `Testing/open3d-api-ci-r21/python-api-all.{json,xml,log}` records the complete catalog selection. The earlier r20 attempt is retained as FAIL because source files changed during its build |
| Current QuerySplat Q8 CPU TTO diagnosis | The one-view 512-pixel, two-step r19 run exits successfully, but its independent-bin comparison fails Gaussian Pearson (`0.9929261613 < 0.9995`); render PSNR is 38.088 dB. `Testing/querysplat-q8-cpu-tto-r19-attention/{receipt,numeric-report}.json` retains this failure. The new decoder attention annotation produces the same result as r18 and therefore does not resolve it. Historical reference bins were produced on a different Linux CPU; a pinned reference built and run on the current host is required to distinguish a candidate regression from architecture-dependent reference arithmetic. Historical passing reports do not qualify the current runtime |
| Static CI compatibility r21 | Eight actual workflow YAML files parse, 86 AICore Python API/test/example files parse with Python 3.10 syntax, shared Unix helpers pass shell syntax checks, and task layout/lowercase pybind filename checks pass. `Testing/open3d-api-ci-r21/static-ci.json` pins inspected source hashes and lists limitations. These checks do not execute Linux app/Qt6/CUDA wheel jobs, native Windows/macOS, the full documentation workflow or remote CI; no push or dispatch was performed |
| Installed r21 matching functionality | The installed r21 wheel executes all 15 selected default LightGlue/LoMa asset, real-inference and saved-array checks on CPU, then all 15 on Vulkan, without skips. `Testing/open3d-api-ci-r21/matching-{cpu,vulkan}.{json,xml,log}` records the exact runtime and selected scope. This validates NumPy output integration, not the independent numerical gates for those models |
| Default recipe accuracy correction | The native sample owner now selects DeepLSD wireframe F16 and the full F32 B128 LoMa composition. The published Q8 DeepLSD, F16/Q8 LoMa descriptor and Q8 B128 composition failures remain explicit in the catalog and numerical reports. The Q8 B128 matcher with an F32 descriptor fails the original real-image gates on both CPU and Vulkan in `Testing/open3d-api-ci-r21/qualified-defaults-numeric-r22/`; this failure prevents that combination from becoming the default. Existing recipe contract checks assert the policy; a rebuilt installed candidate and real-model validation are required before qualifying the changed defaults |
| Rechecked F32 LoMa default composition | The r22 native runtime `77839dcb43d0ff7604c1e0a809afd747a3ad987a30d1479ad5ebeb5a26d6fd7c` passes the original ONNX real-image composition gate on CPU and Vulkan using the F32 DaD, DeDoDe-B and B128 models. Each backend executes one warmup and two measured context runs with two threads; matching precision/recall and detector-point recall are 1.0, and measured outputs are stable. `Testing/open3d-api-ci-r21/qualified-defaults-f32-numeric-r22/{receipt,cpu,vulkan}.json` preserves commands, model/reference hashes and actual score errors. This selected composition result does not accept Q8, other LoMa variants, a rebuilt default catalog or release performance |
| Frozen r23 default-policy wheel | Wheel `1c9fb39ddd6f810ded0f8da2ce133282fa421cb3f7d0dacd7c0e6986033ed325` contains runtime `a8ed1aae976e4a2f7125089dd38d4e9c45e5cbecb574e6541cffdfdf50cb58e1`. All 19 sequential build/install/verification steps pass, including dependency/kernel identities, CPU/Vulkan enabled with ggml CUDA disabled, 13 native contracts, the root Python bridge, 456 default API checks and strict four-worker Sphinx generation of 96 installed public-member pages and the tutorial. The 274 skipped Python cases remain INCOMPLETE. `installed-wheel/cpu-r23-qualified-defaults-20261206/receipt.json` records unchanged build, test and documentation source snapshots; the current ledger update does not change the artifact |
| Installed r23 complete interface and metadata audit | The full recipe selection reports 2468 interface passes and 3072 skipped asset/inference/numerical cases, so its verdict remains INCOMPLETE. Strict download metadata checks report 877 passes and one failure for the separately introduced `rmbg_models/bria-rmbg-1.4-source-f32.gguf`, which still has no URL. `Testing/open3d-api-ci-r21/installed-r23-catalog/{receipt,interfaces,published-metadata}.json` binds both scopes to r23. This metadata check does not download every asset or certify URL reachability; the missing publication remains a release blocker |
| Installed r23 changed-default functionality | All 13 selected asset/preparation, inference and saved-output checks pass without skips on CPU and then Vulkan. The four recipes are DeepLSD wireframe F16, ALIKED-LightGlue Q8, SIFT-LightGlue Q8 and the full F32 B128 LoMa composition. `Testing/open3d-api-ci-r21/installed-r23-catalog/default-functional-{cpu,vulkan}.{json,xml,log}` preserves exact installed runtime identity and scope. These tests execute real models with two-thread sessions; they do not substitute for independent numerical acceptance |
| Installed r23 LoMa default independent accuracy | The exact r23 native runtime passes the original ONNX real-image gate for F32 DaD, DeDoDe-B and B128 on CPU and Vulkan, with one warmup and two measured runs per backend. Precision/recall are 1.0, maximum score errors are `4.9173832e-05` and `3.7759542e-05`, and measured outputs are stable. `Testing/open3d-api-ci-r21/qualified-defaults-f32-numeric-r23/{receipt,cpu,vulkan}.json` records the actual model/reference/runtime identities and commands. This closes the selected changed-default accuracy check, not the remaining LoMa variants, complete numerical matrix or release performance sampling |
| Installed r23 DeepLSD default independent fields | The published wireframe F16 default passes the original pinned PyTorch dense-field gate on CPU and Vulkan, with one warmup and two measured native context runs per backend. Normalized-distance relative L2 is `0.00279396` and `0.00301388` against `0.01`; pixel-distance MAE is `0.00313237` and `0.00380462` against `0.05`; circular angle MAE is `0.00478552` and `0.00544022` against `0.01`. Repeated native outputs are stable. `Testing/open3d-api-ci-r21/installed-r23-catalog/deeplsd-default-{cpu,vulkan}.{json,detail.json,log}` records exact source/checkpoint/model/runtime identities. This is selected dense-field accuracy, not line-segment accuracy, Q8 qualification or release performance evidence |
| QuerySplat r23 same-host forward isolation | The frozen r23 runtime and the pinned independent reference built on this Linux host produce byte-identical Q8 one-view 512-pixel forward Gaussian and render buffers: Gaussian Pearson is `1.0`, every field has zero absolute difference, and render PSNR is `99` dB. `Testing/open3d-api-ci-r21/querysplat-samehost-r23-tto0-qt/{receipt,numeric-report}.json` records model, input, runtime and reference identities and sequential four-thread commands. This is one measured forward without warmup, not repeated stability, TTO, Vulkan or performance acceptance. The earlier stripped-environment attempt is retained separately as a Qt decoding startup failure; selecting the configured Qt prefix in the diagnostic process resolves mixed Qt Core/Gui libraries without changing production linkage |
| Refreshed CI source audit | At `4f32d609607455a028ae3c94d0b612d4d7d7d45f` with the current working tree, 203 relevant Python files parse with the Python 3.10 grammar, all 87 AICore pybind source/header names are lowercase, the example/test layouts are flat, the shared Unix helper passes shell parsing, and eight actual workflow definitions parse. `Testing/open3d-api-ci-r21/static-ci-r23-current.json` records their hashes and actual job/step names. Previously audited CI inputs have no drift. This is static compatibility evidence; Python 3.10/3.12/3.13 native imports, Windows/macOS builds and remote CI execution remain unverified |
| Current r23 same-host CPU Q8 TTO | The frozen runtime `a8ed1aae976e4a2f7125089dd38d4e9c45e5cbecb574e6541cffdfdf50cb58e1` completes the one-view, 512-pixel, two-step Q8 case in 2684.96 seconds with four graph threads and one OMP/BLAS thread. All 7,340,032 final Gaussian values and 786,432 rendered values are byte-identical to the independently built, pinned same-host reference. Gaussian Pearson is `1.0`, and render PSNR is `99` dB against the unchanged `0.9995` and `20` dB gates. `Testing/open3d-api-ci-r21/querysplat-current-r23-tto2-samehost/{receipt,numeric-report}.json` records commands and candidate/reference/input/output hashes. This closes this CPU numerical case only: one measured TTO with zero warmups does not qualify repeated stability, Vulkan, release sampling or performance. The earlier cross-host failure remains preserved |
| SAM tracker API completion in source | The existing native tracker is now exposed through `segment_tracked_frame`, `add_instance_from_mask`, `refine_instance` and the read-only `tracker_frame_index` property. The existing per-task test exercises mask strides, prompt refinement, propagation, owned results and closed-session errors; the tutorial includes a tiny Q8 tracking sequence. These changes still require the r24 wheel rebuild and real CPU/Vulkan model checks before being counted as installed functionality |
| Native validation thread budget | `Testing/open3d-api-ci-r21/thread-budget-fix-r23-v6/receipt.json` passes the unchanged-runtime regression: all 26 affected native targets compiled in v5, the two sources that changed during that build were rebuilt in v6, and the final source hashes remained unchanged. Native host-parallel tests, 196 validator tests, 20 Paddle adapter tests and real ALIKED Q8 CPU inference pass; the ONNX adapter suite reports 23 passes and two optional real-orientation cases skipped. `AICORE_TEST_THREADS=2junk` returns the required exit code 1. Builds use one worker, graph execution uses two threads and OMP/BLAS use one. The existing reference Python runs OCR tests because the wheel-only environment has no `cv2`; the earlier exit-77 receipt remains a failure. This is resource-policy and functional evidence, not real OCR orientation, independent ALIKED accuracy or performance acceptance |
| DeepLSD six-model Vulkan fields | All six selected dense-field models pass the pinned original PyTorch reference in `Testing/open3d-api-ci-r21/deeplsd-vulkan-candidates-r23-v5/{receipt,validation}.json`, using the unchanged runtime `a8ed1aae976e4a2f7125089dd38d4e9c45e5cbecb574e6541cffdfdf50cb58e1`, two process repeats, one warmup and two measured forwards each. The isolated corrected Q8 candidates remain developer assets; the published Q8 files and catalog are unchanged. This closes the selected Vulkan dense-field comparison, not publication, cold-cache preparation, line-segment accuracy, release sampling or performance |
| Installed r24 SAM tracker wheel | Frozen wheel `5abf1ea06d8c7a1b18e0992be43d14df8f0017912669a08aa7f97cda9660d97e` retains the same AICore runtime and passes all 22 sequential build/install checks in `installed-wheel/cpu-r24-sam-tracker-retry3-20261206/receipt.json`. Both CPU and Vulkan pass all three selected SAM2.1 tiny Q8 tests without skips, including the four newly bound tracker methods/properties, mask strides, prompt refinement, propagation, reset and closed-session errors. The installed two-frame example saves two NPZ outputs. Dependency/backend checks, 13 native contracts, the root Python bridge, 456 default API checks and strict four-worker Sphinx generation of 96 public-member pages pass. The 274 skipped model cases remain INCOMPLETE. Build, test and documentation input hashes are unchanged; this is selected installed functionality, not independent SAM numerical or full-matrix acceptance |
| Installed r26 ALIKED wheel | Wheel `17023e1085a461fc9a890cc1eab429c156e869923bddfd61ed3c2a544f00d83c` contains runtime `d08c96d7f671ef5849f26f2e4f4b45aa9cb60baed65dab4955f8efdfabf4c3a7`. All 26 sequential checks pass: actual build/install, runtime/kernel/dependency identities, backend defaults, 17 native contracts, root Python bridge, 463 ordinary API checks, and strict four-worker Sphinx generation of 96 public-member pages and the tutorial. ALIKED F16 and Q8 each pass nine real functional tests per CPU/Vulkan backend; LightGlue Q8 passes two per backend. The installed F16 example saves its output. `installed-wheel/cpu-r26-qualified-aliked/receipt.json` freezes consumed source identities. The 274 ordinary model skips remain INCOMPLETE; functional Q8 success does not resolve its numerical failure |
| Current r26 original ALIKED accuracy | The existing native validator passes F32 and F16 on both CPU and Vulkan after correcting SDDH patch origins and the adapter's duplicate metric/missing fingerprint protocol. F16 keypoint median errors are `0.000797883` / `0.000796094` px and descriptor cosine medians exceed `0.9999989`, against unchanged `0.005` / `0.9996` thresholds. Q8 fails both backends with 470 native versus 463 original features; the full selected three-model report remains FAIL. `Testing/open3d-api-ci-r21/aliked-original-current-r26/{receipt,cpu,vulkan}.json` retains all six outcomes, exact inputs and stable measured fingerprints. The tiny published F16 becomes the default and LightGlue extractor dependency; no weights or download framework are added |
| Installed r26 original pytest bridge | `Testing/open3d-api-ci-r21/installed-r26-original-pytest/receipt.json` passes the exact wheel's native numerical pytest bridge for ALIKED F16 on CPU then Vulkan. Each backend uses two independent processes, one warmup and two measured runs per process, with two native threads and OMP/BLAS one. The isolated reference venv reuses existing framework packages and installs only the exact wheel with `--no-index --no-deps`. This is scoped independent numerical/stability evidence; it does not qualify full-matrix or release performance sampling |
| Current ordinary Linux app/SDK installation | The ordinary VTK/Qt5 app build, complete `cmake --install`, moved install prefix, external `find_package(CloudViewer)` consumer linking `CloudViewer::CloudViewer` and `CloudViewer::AICore`, and three existing RMBG-2.0 preparations all pass. `Testing/open3d-api-ci-r21/normal-sdk-r26-qualified-aliked/receipt.json` records actual normal installation, matching built/installed runtime hashes, unchanged sources and absence of build-directory or missing dynamic dependencies. The independent all-catalog consumer still returns 2 for the unpublished BRIA entry. This supersedes the earlier incomplete normal-install evidence for this CPU/Vulkan, Qt5, reconstruction-disabled configuration; it does not certify every app/plugin/CUDA/Qt6 configuration |
| Installed r26 complete catalog audit | Full-catalog interface collection reports 2480 passed and 3077 skipped; its functional verdict remains INCOMPLETE. Strict published metadata reports 877 passed and one failure: the independently introduced `rmbg_models/bria-rmbg-1.4-source-f32.gguf` has no URL. `Testing/open3d-api-ci-r21/installed-r26-catalog/{receipt,interfaces,published-metadata}.json` pins the r26 runtime. Its 878 catalog records are the current inventory; historical inventory counts remain historical. This audit does not download all weights or close the separate publication failure |
| Refreshed r26 CI static audit | `Testing/open3d-api-ci-r21/static-ci-r26-current.json` passes Python 3.10 syntax for 203 files, all 87 lowercase binding filenames, facade include boundaries, shared Unix shell syntax, and ten actual workflows including app prebuild dependencies and wheel VTK packaging. It records current source hashes and job/step names. No push, dispatch, remote CI, native Windows/macOS/CUDA wheel, other Python-version import or Qt6 execution was performed |
| Installed r27 headless previews | Wheel `8e63c3b37d83bd4fc419b52741497af7edbf8204ac314bca80907338adebd52e` retains the exact r26 AICore runtime. All 30 sequential build/install/check steps pass, including 465 ordinary API cases, 17 native contracts, strict installed documentation, three real default ALIKED/LightGlue recipes on each of CPU and Vulkan, and saved PNG previews. Seventeen visualization tests include native PNG and point/mesh/line PLY roundtrips, original-output preservation and file-creation failure. `installed-wheel/cpu-r27-headless-previews/receipt.json` records frozen inputs. The 274 skipped ordinary model cases remain INCOMPLETE; previews do not establish model accuracy |
| Installed r27 cold small-model preparation | `Testing/open3d-api-ci-r21/cold-small-r27-v2/receipt.json` passes actual native preparation from a previously absent cache: three published models and two sample images, exact catalog SHA-256 values, one shared F16 extractor, and three real recipes on CPU then Vulkan. All saved predictions and headless PNG panels exist, and file hashes/sizes/mtimes remain unchanged during inference. The earlier attempt is retained as FAIL: its diagnostic incorrectly treated unspecified catalog size zero as an exact zero-byte file; correcting that harness assertion does not change production integrity rules. This scope does not download or qualify the complete model catalog |

| Check | Evidence and limits |
| --- | --- |
| Installed r30 CPU and CUDA wheels | Canonical builds, exact-wheel installations, native/runtime identities, dynamic closure, backend policy, 465 ordinary API checks, strict installed Sphinx and three qualified default recipes with saved PNG previews pass in `Testing/open3d-api-ci-r21/{cpu-r30,cuda-r30}/receipt.json`. Runtime SHA-256 is `2689cae9ccd96406e7f0843970b2c877370ef238a01d6a787d420aa5a37961f7`; CPU wheel SHA-256 is `f652d54091be614e59e4454a50dd4d21918e45dcbbb96132bbe7c5fa7a52649d`, CUDA wheel SHA-256 is `38e4eb21ba55124a263081bc60e936f50c7ce2a4efca7bd028e1678189cfdd60`. Both receipts remain FAIL solely for strict metadata: the separately introduced BRIA 1.4 record has no URL. The 274 skipped ordinary model checks remain INCOMPLETE |
| Installed r30 independent default accuracy | The exact CPU and CUDA distributions each pass the original-reference pytest bridge for both F32 LightGlue families and the shared F16 ALIKED extractor on CPU and Vulkan. Each uses two independent contexts, one warmup and two measured forwards, with two native threads and OMP/BLAS one. `Testing/open3d-api-ci-r21/installed-{cpu-r30-original-pytest,r30-original-pytest}/receipt.json` records commands, model/input/reference identities and per-backend results. This qualifies these selected default numerical/stability cases, not the complete catalog or performance |
| Installed r30 real cold cache and SAM tracker | `Testing/open3d-api-ci-r21/cold-small-r30/receipt.json` passes native download/preparation from an absent root for three models and two images; shared F16 extractor dependencies are deduplicated, three recipes infer on CPU/Vulkan, and warm use leaves payload hashes/sizes/mtimes unchanged. `extra-functional-r30/receipt.json` passes all three tiny SAM2.1 Q8 functional cases per backend and saves two tracked-frame NPZ outputs. Its root test entry reports 2486 interface passes and 3079 skips, hence INCOMPLETE. Cold-cache functionality and SAM interface tests do not substitute for independent model accuracy |
| Current r30 remaining numerical gates | `Testing/open3d-api-ci-r21/lightglue-common-r30/receipt.json` preserves a nonzero FAIL: all four F32 original-reference backend cases pass, while eight F16/Q8 cases fail unchanged thresholds. `default-accuracy-contracts-r30.json` rejects 39 selected scenario contracts per backend before inference because they lack an independent numerical oracle or threshold. No structural/parity result is promoted to accuracy acceptance; these reports keep release acceptance open |
| Current r30 static CI scope | `Testing/open3d-api-ci-r21/static-ci-r30-current.json` passes Python 3.10 syntax for 205 files, all 87 lowercase binding source/header names, facade boundaries, three shared shell scripts and ten actual workflow definitions. `style-r30-current.json` passes 261 scoped files with pinned sequential formatters. This is static evidence only; no push, dispatch, remote CI or native Windows/macOS run was performed |


| Current r31 native cache and Qt consumers | `Testing/open3d-api-ci-r21/assets-local-copy-r31-v2/receipt.json` passes all 18 registered native and Qt-only CTest commands across Qt5 and Qt6. The native asset executable contains 17 cases, including real loopback transfers, Range-ignore restart, cancellation, archive safety, interrupted publication and cache rollback. `cold-small-r31/receipt.json` separately passes absent-cache download, SHA-256 verification, dependency deduplication and CPU/Vulkan inference for three selected published recipes. These are scoped asset and functional results, not complete model accuracy |
| Installed r31 asset disk/commit faults | `Testing/open3d-api-ci-r21/asset-faults-r31-v2/receipt.json` passes real separate-process locking and process-local ENOSPC/EIO injection against runtime `54735a44f900d4a387d126dfec54cdd2fb38184a6e41cc4cef0c550cd873c80a`. Both local-file and pinned-ZIP publication preserve old payloads and integrity records byte-for-byte after staged-write, promotion and final-commit failure; the ZIP second-member case also restores the already replaced first member and preserves unrelated cache. Injection changes only diagnostic child environments. The first attempt remains FAIL because its pathname filter missed Qt's anonymous `O_TMPFILE`; the retained syscall trace identifies the actual descriptor path, and the corrected diagnostic requires a fault marker before accepting a result |
| Current r31 ordinary app and moved SDK | `Testing/open3d-api-ci-r21/normal-sdk-r31/receipt.json` passes the normal Qt5 app build and complete ordinary installation, relocation, external exported-target consumer, three existing RMBG-2.0 preparations and ELF closure. The separate all-catalog consumer still fails for the unpublished BRIA record. This configuration does not certify a Qt6 app, every plugin, GUI interaction or reconstruction-enabled app installation |
| Current r31 CPU wheel payload regression | `Testing/open3d-api-ci-r21/cpu-payload-policy-r31.json` records a real packaging failure in frozen CPU wheel `2caf15a571c6640248d0cbc4854239a47f5a33ee54ed58b0956f67895b346789`: the existing packager copies a retained CUDA sibling despite `BUILD_CUDA_MODULE=False`, adding 688,273,944 uncompressed bytes. The new test in the existing `python/test/test_flags.py` fails on this installed artifact (`cpu-payload-negative-control-r31.xml`). The repair conditions the existing copy loop on the selected configuration and must be verified by actual CPU/CUDA packaging while retaining the stale sibling; prior import/dependency success did not test this payload invariant |
| Current r31 CUDA functional scope | Canonical wheel `acf572372805b12408abf10d0ec71642ebca8d867d9cd7865d5db6f9eadc89e8` installs and imports both CUDA and hidden-GPU CPU fallback bindings, with matching native runtime/ggml identities. `Testing/open3d-api-ci-r21/cuda-r31/receipt.json` passes dynamic closure, 465 ordinary API cases and three selected default recipes plus PNG previews on CPU and Vulkan. Its 274 skipped model cases remain INCOMPLETE, and the receipt remains FAIL for one unpublished BRIA URL. Packaging-regression and current independent-reference checks are separate |

The r26 read-only format audit passes 259 scoped facade, binding, Python,
test, example and changed ALIKED core files using clang-format 18.1.8 and
YAPF 0.43.0 sequentially (`Testing/open3d-api-ci-r21/style-r26-current.json`).
Subsequent preview changes require their own updated format and installed checks.
The separate strict
default-model selection audit still fails 40 native scenario accuracy contracts
on each of CPU and Vulkan before execution
(`Testing/open3d-api-ci-r21/default-accuracy-contracts-r26.json`). Shared models
can select additional native scenarios, so this is a model-selection preflight,
not a count of failed Python recipes or executed numerical tests.

RMBG wheel integration reuses the existing qRMBG RMBG-2.0 catalog, URLs and
cache. The concurrently introduced `bria-rmbg-1.4-source-f32.gguf` belongs to a
separate original-source parity effort and is not published by this wheel work.
The r2 full catalog audit reports 882 records, with that one missing URL; its
189 references to the four publication batches all match. Selecting the three
existing RMBG-2.0 files for verification does not turn that full audit into a
pass.

The previously missing 167 records have reviewed immutable publication URLs;
remote LFS sizes and SHA-256 values were checked, and all published files completed
cold preparation or documented native continuation. The complete model/backend
numerical matrix, QuerySplat TTO, and the CUDA wheel
still require their own passing reports. Windows/macOS have static compatibility
review only; native acceptance on those platforms is left to the user as agreed.

## Python and shared visualization audit, 2026-12-09

Task discovery is complete for the installed catalog, but option and capability
parity is not. The audit finds 32 native catalog tasks, 887 model records, 885
recipes and 35 Python session classes. Every catalog model has a recipe consumer,
and the advertised recipe methods are bound. This is interface evidence, not
execution or independent accuracy for every model. In particular:

- OpenPCDet does not expose native score/NMS thresholds or the maximum box count.
- DepthSession exposes single-image depth, not the depth C ABI's multi-view/pose
  and joint-attention entry points.
- YOLO does not expose native top-k or input-size overrides.
- SAM3 does not expose all native tracking association, keep-alive,
  reconditioning and hole-fill controls.
- SAM3D copies available UV/texture results but cannot request scene attributes
  or the separately gated CUDA PBR assembly through its Python constructor.
- Optional InstantMesh grid scale, LightGlue score, QuerySplat render/export
  controls and TRELLIS placement/SDPA controls still need delivery decisions.

### Delivery of the six option findings

The six findings above describe the pre-delivery snapshot. The corresponding
sessions, Python bindings and executable examples now expose these native
controls through optional keyword arguments:

| Owner | Added controls and outputs |
|---|---|
| Depth | `infer_multi(images)` returns owned depth, world-to-camera pose, inverse camera transforms and intrinsics; joint attention, fused graphs and graph-buffer retention remain native options. The example reuses the reconstruction camera/point-map/export adapter |
| OpenPCDet | Score/NMS thresholds and maximum boxes. Unspecified thresholds retain the native per-model defaults; `max_boxes=0` preserves native configuration |
| YOLO | `top_k` and `input_size=(width,height)`; zero values preserve native defaults |
| SAM3 | Tracker score/NMS, association IoU, hot-start delay, maximum keep-alive, reconditioning interval and hole-fill area reach native tracker creation. `original_sam_input_height` preserves the native 684 default; 682 selects the YOLOv5-MobileSAM affine canvas, with native rejection for non-original-SAM models |
| SAM3D | Scene attributes, optional PBR texture size/steps, capability bits and owned `pbr_glb` bytes. PBR still requires a native PBR-enabled CUDA build, mesh decoding and an explicitly requested PLY path |
| Other optional controls | InstantMesh `grid_scale`, LightGlue minimum score and matcher type, QuerySplat `(height,width)` and RGB render background plus PLY opacity threshold, and TRELLIS shape-decoder placement/SDPA overrides |

Existing positional arguments remain valid. Device selection stays in AICore;
these controls add no shared visualization dependency. Optional PBR support is
not implied by the default CPU/Vulkan wheel. Binary export follows the existing
explicit-output boundary, and empty PBR results create no additional file.

The rebuilt Linux CPython 3.11 CPU/Vulkan GUI wheel has SHA-256
`b59916070d6670b2ee93b31d1267c247703392ad4cacf6d80207f83576530544`.
It includes the concurrent YOLO confidence-default correction and matching
native car/bus OBB recipe metadata. The original wheel, intermediate
Python-only refresh and final member comparison are retained. The facade
extension is unchanged; the final runtime matches the native gate artifact.
Installed functional results, command exit statuses, initial failed diagnostics,
model outputs and artifact identities are retained under
`/tmp/opencode/aicore-options-20261209/receipt.json`. The final wheel passes
400 interface/example checks, 54 visualization adapter checks and eight
native contract executables. The selected nondefault inference controls pass
8/8 CPU and 9/9 Vulkan cases, including normal CPU TRELLIS process exit.
The original batches and exit diagnostic were interrupted at the user's
resource-convergence request; their logs and partial outputs remain recorded
as interrupted. Their replacements ran serially through one outer
`~/.local/bin/paseo-heavy` entry, with at most six logical CPUs and four
inference threads. Both model batches and the outer launcher exited zero;
`queued-reruns.json` links each interrupted item to its replacement. These
resource-limited runs are functional evidence, not performance evidence.
The saved CPU/Vulkan InstantMesh and TRELLIS outputs also pass finite-coordinate,
nonempty-mesh and triangle-index checks; their file hashes are retained.
The independent CPU/Vulkan gate
still fails for missing authenticated scheduler provenance and pinned SAM2 AMG
goldens; its model budget also leaves larger scenarios outside execution.
This CUDA-disabled artifact does not establish CUDA numerical or float-sweep
acceptance.
SAM3D scene attributes have a positive Vulkan run with the valid 25/12 sampling
trajectory; that full CPU trajectory and successful optional CUDA PBR assembly
remain unverified. These limits do not turn signature or backend parity checks
into independent numerical acceptance.

Setter-name matching alone is not a parity test. InstantMesh generation fields,
SAM3 score/NMS prompt fields and QuerySplat TTO steps are already exposed through
methods. WeVisOne and VLX Seek precision/component selection uses explicit
catalog-resolved model paths. Native tensor dumps and frozen-input diagnostics
need not become public example flags. The mandatory inventory and delivery gate
now lives in the AICore skill's `references/python-wheel.md`.

### Earlier shared visualization evidence

The shared visualization diff contains general renderer/widget fixes; task
layout, filtering, playback and exports remain in the example adapters. None of
the shared changes introduces an AICore dependency or task-specific branch.
Comparison used the corresponding local Open3D GUI/rendering owners, with the
following ACloudViewer-specific reasons and boundaries:

| Shared owner | Reason and preserved behavior |
|---|---|
| LineSetBuffers | ACloudViewer stores a uniform LineSet color on the entity and clears its per-line array. Use that color instead of unconditional white; per-line colors still take precedence and the default entity remains white. Both thin and thick paths are covered |
| PointCloudBuffers | Match the existing tensor path for a single point or coincident points: only an empty renderable bounding box receives a small extent. Point coordinates and ordinary cloud bounds are unchanged |
| defaultUnlitTransparency | FilamentScene already sets `srgbColor` for both unlit shaders. Declare the missing parameter and use the opaque shader's conversion, keeping the default conversion disabled and retaining the alpha formula. Python verifies the default color path; the C++ `sRGB_vertex_color` true branch is not exposed as a Python property and is not claimed as exercised |
| StackedWidget / TabControl | Match mouse dispatch to the page actually drawn so hidden image widgets cannot consume visible-page events. Keep the tab strip under ImGui control |
| Window / FilamentRenderer | Queue native mouse transitions so a full click between slow frames survives; retain redraw requests from the second layout pass and retry skipped Filament frames. Restore the original public `void Renderer::BeginFrame()` contract and query Filament's existing frame state through a nonvirtual accessor |
| GLFW resources/window | Package the existing application icon and set the Linux X11 class/instance. This adds no Qt or inference dependency. Native Dock/Wayland and other-platform appearance still require platform acceptance |

The rebuilt CPU/Vulkan GUI wheel differs from the previous candidate only in
its Python extension and wheel RECORD; `libAICore` and every other packaged member
are unchanged. Installed checks pass for ordinary geometry colors/depth,
transparent-material switching, hidden-page mouse routing, queued clicks,
offset/dense labels, multiple windows and three successive GUI runs. A separate
legacy Visualizer check passes add/update, image/depth capture, remove and
destroy. Interface/catalog tests retain their skipped inference/numeric rows;
these checks do not certify all visualization features, native Windows/macOS,
the full Qt application, or the full independent numerical matrix.

The reported multi-view process hang is not yet reproduced in the tested clean
environment. The real installed default module entry exits with code zero after
native window closure in three consecutive runs. The actual File/Close action
and Pi4 scene-key/playback followed by closure also exit normally without
replacing the example's run/tick handlers. No forced process exit or global
renderer teardown was introduced. Closing a window is not sufficient evidence
to close the reported finding: the failing interpreter/artifact and close path
still need to be identified and its blocked thread stack captured.

Current evidence and artifact hashes are retained under
`/tmp/opencode/aicore-wheel-audit-20261209/`: `artifact-diff.json`, `coverage.json`,
`coverage-findings.json`, the installed pytest JUnit reports, native-close
receipts and `visualization-final.patch`. These are scoped Linux wheel checks;
the existing incomplete numerical and native-platform acceptance entries above
remain open.

### Numerical owner follow-up (2026-12-10)

The native BiRefNet F16/F32 optimized/strict gate now passes four rows on each
of CPU, CUDA and Vulkan. CUDA optimized convolution preserves F32 input and
weights; explicit fast profiles retain F16 convolution. The original published
Q8 checkpoint remains excluded after failing its unchanged maximum alpha error
limit. SAM2's repository-owned 32-by-32 automatic-mask reference also passes
CPU, CUDA and Vulkan with 21 masks and minimum matched-mask IoU 1.0.

The separate BRIA source dynamic-U8 export now passes its original ONNX gate
with maximum RGBA error 1 after reusing the existing centered, Welford and
residual normalization owners for the corresponding source operators. Its
source-specific CPU routing is unchanged; requested CUDA/Vulkan regressions
do not establish GPU kernel parity. BRIA F32 Vulkan optimized also passes with
maximum RGBA error 1 after removal of the inaccurate legacy cooperative
matmul whitelist. Direct convolution and flash attention remain enabled.
The same change passes all four BiRefNet Vulkan rows and the three native
RMBG contract/image/preprocessing tests.

Receipts are under
`/tmp/opencode/aicore-coverage-20261210/continuation/`: `owner-fix/`,
`norm-fix/`, `vulkan-fix/` and `matrix/`. Earlier failed or interrupted attempts
retain their original verdicts in `interruption-ledger.json`. These are
resource-limited correctness checks, not performance measurements. The next
installed-wheel rerun must still verify current artifact identity, six
nondefault inference controls, ordinary visualization regressions and actual
module-window closure. Full independent numerical and native-platform
acceptance remain separate open gates.

### Installed-wheel stuck review (2026-12-10)

The subsequent source audit found a new native SAM affine-input control missing
from the installed facade. `original_sam_input_height` now passes through the
existing `SamSession`, pybind constructor and SAM example, retaining the native
684 default and 1..1024 bounds. Height 682 has positive installed-wheel CPU and
Vulkan inference checks; non-original SAM models reject this nondefault value.
These checks establish option delivery, not upstream mask accuracy.

The rebuilt Linux CPU/Vulkan GUI wheel has SHA-256
`86b0252f10e4c568d9a72e61a2d289c560d4cb21e0e97c55a3ad555c9c265c75`.
Its interface/example checks and ordinary GUI regressions pass, while skipped
model cases remain unaccepted. Both the isolated environment and default Python
now load this artifact. Three unmodified no-argument multi-view module runs and
one Pi4 run exit after native window closure; the default interpreter also passes
the no-argument close path and corrected-Q8 RMBG selection without output files.
The native icon matches the packaged resource. The owned X server is explicitly
reaped and the outer shared launcher exits zero. Earlier title-assumption and
X-server-cleanup attempts remain interrupted/incomplete; they are not passes.
The original intermittent desktop hang remains unreproduced.

Gaussian Q8 diagnosis separates stored-weight error from native CPU arithmetic:
on the pinned input, native output closely matches an upstream forward using
the decoded Q8 weights, while both fail the original-checkpoint gate. Retaining
only the output projection as F32 also fails that unchanged gate, so it is not
a qualified repair. The diagnostic reference never replaces upstream truth or
changes a default model. Further quantization work needs layer-local sensitivity
and calibration against the original checkpoint before another candidate.

Current full-matrix metadata preflight still rejects 46 accuracy contracts on
each backend, across 11 tasks; it executes no inference. Native Windows/macOS,
the complete Qt application and full numerical acceptance remain open. The
original complete CPU option selection, including the valid SAM3D 25/12
trajectory, is retained in the retry queue without shortened sampling.
Reports, source/artifact identities and interrupted-attempt receipts are under
`/tmp/opencode/aicore-stuck-review-20261210/`; `sam-wheel-completion.json`,
`default-wheel-run-receipt.json`, `current-contract-*.json`,
`gaussian-q8-diagnosis.json`, `gaussian-head-candidate-receipt.json` and
`retry-queue.json` distinguish each scope. Resource-limited checks establish no
performance gain. Candidate optimization owners are the existing Pi4 track
refresh loop and Gaussian bounded-attention chunk assembly; both require
matched-output checks and controlled A/B evidence before a speed claim.
