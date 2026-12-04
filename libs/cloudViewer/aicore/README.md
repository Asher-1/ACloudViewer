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
| MapAnything explicit device selection | Removed the task-local GPU discovery and silent CPU fallback; the task now acquires the existing strict `BackendLease` directly. Its extended native contract and installed C ABI checks reject unavailable/unknown explicit devices before model loading, while CPU, Vulkan and auto retain their canonical resolved identities |
| Initial CUDA experimental artifact | Failed installed-runtime identity: a copied CPU binding retained its original build RPATH and the packager selected that older runtime. The failed receipt is preserved in `installed-wheel/cuda-final-installed-bounded-20261204/`. Rebuilding both binding variants through the existing same-directory CPU/CUDA sequence resolves this experimental-copy issue without changing the packaging mechanism |
| Final installed CUDA wheel | Frozen wheel `2eb5ed05601c16395c83007b7856184b7fa860809a2fa4c9a884405b72e3ab04` uses runtime `1836e062ca96c8fbc3f026f199c363975e7c0698f7f6eede224a2ec6d2ba273b`. All 131 ELF payloads pass dependency auditing, all 18 AICore/ggml files match the candidate, five native contracts and two CUDA tensor checks pass, and the API suite has 2332 passes with 3053 skips. Attribute functional tests pass 173 cases per CPU/Vulkan backend. The whole receipt remains FAIL for the unpublished RMBG-1.4 URL |
| CUDA wheel without a visible CUDA device | A fresh isolated process with `CUDA_VISIBLE_DEVICES` empty imports the CPU binding and enumerates AICore models/recipes successfully, using the exact same identified runtime. `installed-wheel/cuda-two-pass-installed-bounded-20261204/provenance-and-cpu-import.json` records this scope; it does not certify model inference on a driver-free host |
| Final installed CPU wheel r4 | Frozen wheel `ed91c72bb1262409a2cc95e8083f990ec46e61e8ef034a3b0c5fa1d6cf0576a5` uses the same `1836e062ca96c8fbc3f026f199c363975e7c0698f7f6eede224a2ec6d2ba273b` runtime. Installed runtime/kernel identities, dependency closure, strict device selection, five native contracts and all six selected root test-bridge checks pass. Its API suite has 2332 passes with 3053 skips; the full metadata audit still fails the one RMBG-1.4 URL. Source hashes are unchanged during this build; `installed-wheel/cpu-r4-installed-bounded-20261204/` preserves every step |
| Published YOLO installed r4 CPU/Vulkan | Each backend passes all 828 selected functional checks, including inference and exports for 128 published recipes, with no skips and explicit two-thread sessions. `installed-wheel/published-yolo-r4-bounded-20261204/` records the 224 excluded recipes, exact runtime identity and per-session thread arguments. The numerical gate is deselected and remains separate; this result closes the Gold-YOLO portrait functional regression without claiming full YOLO numerical acceptance |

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
