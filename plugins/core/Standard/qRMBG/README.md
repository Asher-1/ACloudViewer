# qRMBG

## Benchmark ownership

Enable `BUILD_BENCHMARKS=ON` for `bench_rmbg_capi_performance`; its source is `benchmarks/aicore/tasks/rmbg/` and its output is `bin/benchmarks/`. Numerical acceptance is owned by `benchmarks/aicore/gates/validate_all.py`.

![Plugin icon](images/qRMBG.svg)

BiRefNet and BRIA background removal for ACloudViewer — **native C++ GGML**.

**User guide:** [docs/guides/plugins/qRMBG.md](../../../../docs/guides/plugins/qRMBG.md)

```
Image/Video → borrowed image view → AICore background-removal model → raw RGBA/alpha → ccImage / PNG export
```

![One-click background removal](images/qRMBG.jpg)

*Image tab — the shared BiRefNet corrected Q8 model removes the background in one click; the transparent RGBA result is added to the DB tree (metadata includes alpha mean / foreground ratio) and can be saved as PNG.*

## Build

```bash
cmake -DBUILD_GUI=ON \
  -DAICore_ENABLED=ON \
  -DPLUGIN_STANDARD_QRMBG=ON \
  ..
make -j4 QRMBG_PLUGIN
```

RMBG-2.0 GGML sources live in `core/AICore/src/tasks/rmbg/` (in-tree port of
[RMBG-2.0-GGML](https://github.com/Asher-1/RMBG-2.0-GGML)). The custom CUDA /
Vulkan operators are applied as ggml patches (`3rdparty/ggml/patches/rmbg_merged/`);
CPU and Metal fall back to vanilla ggml operators automatically.

The interactive path preserves the Qt row stride through `aicore_image_view`
and consumes raw RGBA or alpha output. It does not allocate a tightly packed
RGB copy or encode/decode PNG between inference and preview; PNG is generated
only for an explicit save/export request.

### Backend profiles and timing

CUDA and Vulkan use the upstream optimized graph and kernels by default. The
math profile and per-kernel switches are **explicit options**, not environment
variables (AICore no longer reads `RMBG_VULKAN_MODE`, `RMBG_STRICT_MATH`,
`RMBG_VULKAN_STRICT`, `RMBG_VULKAN_FAST`, `RMBG_VK_*` / `GGML_VK_*` — see
`core/AICore/src/common/ggml_env_bridge.hpp`, the single sanctioned bridge
that translates explicit options into the ggml-side variables before a
backend instance is created):

- `aicore_rmbg_options_set_math_profile("default"|"optimized"|"strict"|"fast"|"unsafe-fast")`
  selects the preset (default "optimized", the historical default behavior).
- Per-kernel fine-tuning setters: `set_cuda_f16_gemm`, `set_cuda_f16_min_stage`,
  `set_cuda_nn_gemm`, `set_vulkan_direct_conv`, `set_vulkan_qkv_layout`,
  `set_vulkan_deform_project("off"|"on"|"coop")`,
  `set_vulkan_flash_attn("off"|"on"|"coop"|"coop0..3")`.

`unsafe-fast` enables all available Vulkan fast-math paths and should only be
used after validating output parity on the target GPU.

The reported `Runtime (ms)` is only `graph->forward()`, matching the upstream
benchmark. Separate preprocess, postprocess and total values are stored in the
result metadata.

### Unit tests (pure helpers)

Alpha statistics, checkerboard preview and catalog mirror (no GGUF model
required):

```bash
cmake -DBUILD_GUI=ON -DAICore_ENABLED=ON -DPLUGIN_STANDARD_QRMBG=ON \
  -DBUILD_UNIT_TESTS=ON ..
cmake --build build_app --target test_qrmbg_helpers -j4
ctest -R test_qrmbg_helpers --output-on-failure
```

The real-model regression test uses two warmups and seven measured runs. A
hardware-specific median ceiling can be enabled in CI or locally:

```bash
AICORE_TEST_RMBG_GGUF=/path/to/rmbg_f16.gguf \
AICORE_TEST_RMBG_MAX_MEDIAN_MS=660 \
./build_app/bin/benchmarks/bench_rmbg_capi_performance cuda
```

## Models

See [models/MODEL_CARD.md](models/MODEL_CARD.md). The model combo lists three
variants of the unified encoder+decoder BiRefNet GGUF:

- [`rmbg_q8_corrected.gguf`](https://github.com/Asher-1/cloudViewer_downloads/releases/download/trellis2-ggml/rmbg_q8_corrected.gguf)
  (368,469,600 bytes) — shared Q8 + Q4 residual default

- [`rmbg_f16.gguf`](https://github.com/Asher-1/cloudViewer_downloads/releases/download/trellis2-ggml/rmbg_f16.gguf)
  (~420 MB) — optional half precision
- [`rmbg_f32.gguf`](https://github.com/Asher-1/cloudViewer_downloads/releases/download/trellis2-ggml/rmbg_f32.gguf)
  (~840 MB) — float32 reference
The original, uncorrected upstream Q8 artifact is excluded: its pinned BiRefNet CPU comparison has
maximum alpha error 105 (limit 8), despite passing mean error and mask IoU.
It is not offered in the model combo. The catalog also
contains BRIA source conversions with separate CC BY-NC licensing; see the
model card.

## Usage

### Image tab

1. **Plugins → RMBG Remove Background**
2. Select the model (auto-downloads on first Run if missing)
3. Pick an image from disk or DB tree → **Run**
4. The transparent RGBA result is added to the DB tree and/or saved as PNG

The image preview shows the result composited over a checkerboard so removed
background is clearly visible.

### Live (camera / video) tab

Play a video file or use the camera. Playback is inference-paced: the next frame
is decoded only after the current background-removal result has been displayed.
Snapshot the current result into the DB tree with the capture button.

![RMBG live video background removal](images/qRMBG_video.jpg)

*Live tab — video background removal; the preview composites the result over a checkerboard so removed regions are clearly visible.*

## Outputs

- **DB tree**: `ccImage` named `RMBG_<source>_<device>`, metadata includes
  alpha mean / foreground ratio, runtime, backend, device and model filename.
- **PNG**: optional save of the RGBA composite to a user-selected directory.

## References

- [RMBG-2.0](https://github.com/Bria-AI/RMBG-2.0) (upstream PyTorch)
- [RMBG-2.0-GGML](https://github.com/Asher-1/RMBG-2.0-GGML) (upstream ggml)

### Corrected shared Q8 default

The shared catalog default is `rmbg_q8_corrected.gguf`: Q8_0 primary weights
plus Q4_0 quantization-error residuals (368,469,600 bytes), reconstructed once
by the RMBG loader before backend upload. It is smaller than the F16 file
(441,451,648 bytes); this is a download-size claim, not a runtime-memory or
speed claim. qRMBG, qSAM3D, qInstantMesh, qTrellis and the Python recipe read
the shared default. Explicit F16/F32 selections remain available.

This corrected artifact is distinct from the original failing Q8 release.
It was published on 2026-12-10 without replacing existing assets. Its
reproducible conversion and verification are documented
in [the model card](models/MODEL_CARD.md#corrected-q8-artifact).
