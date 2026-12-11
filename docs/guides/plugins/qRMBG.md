# qRMBG — RMBG-2.0 Background Removal Plugin

<p align="center">
  <img src="https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qRMBG/images/qRMBG.jpg" width="49%" alt="qRMBG image tab">
  <img src="https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qRMBG/images/qRMBG_video.jpg" width="49%" alt="qRMBG live tab">
</p>

Run **RMBG-2.0 (BiRefNet-Swin-L) GGUF** in ACloudViewer (C++ / [ggml](https://github.com/ggml-org/llama.cpp)) for high-quality image background removal with transparent output.

## Architecture

```
GUI (RMBG dialog) ──► libAICore (rmbg_capi) ──► GGML BiRefNet
                     ├── remove_background_rgba_image_view → raw RGBA
                     └── alpha_mat_image_view              → raw 8-bit alpha matte
```

| Component | Path |
|-----------|------|
| Inference library | `core/AICore/` → `libAICore.so` |
| GGML RMBG-2.0 engine | `core/AICore/src/tasks/rmbg/` (port of [RMBG-2.0-GGML](https://github.com/Asher-1/RMBG-2.0-GGML)) |
| Plugin | `plugins/core/Standard/qRMBG/` |
| ggml patch | `3rdparty/ggml/patches/rmbg_merged/` (CUDA kernels + Vulkan shaders) |

`aicore_rmbg_*` is the **foundational background-removal module**: the raw
alpha matte API lets future plugins threshold / feather / re-composite at
their own resolution.

Interactive image and live-video paths borrow the source pixels through a
stride-aware `aicore_image_view` and consume raw RGBA or alpha output. This
avoids both plugin-side tight-RGB packing and a PNG encode/decode round trip;
PNG remains an explicit save/export format.

## Enable and build

```bash
cmake -B build_app \
  -DBUILD_GUI=ON \
  -DAICore_ENABLED=ON \
  -DPLUGIN_STANDARD_QRMBG=ON \
  .

cmake --build build_app --target QRMBG_PLUGIN ACloudViewer -j$(nproc)
```

| CMake option | Description |
|--------------|-------------|
| `AICore_ENABLED` | Build `libAICore.so` (shared with qDA3, qDeepLSD, qLightGlue, qFreeSplatter, qRFDetr) |
| `PLUGIN_STANDARD_QRMBG` | This plugin |

Example outputs: `build_app/bin/libAICore.so`, `build_app/bin/plugins/libQRMBG_PLUGIN.so`.

## GUI usage

**Menu:** Plugins → **RMBG Remove Background**

### Image tab

1. Select the model (shared default candidate `rmbg_q8_corrected.gguf`; F16, F32 and BRIA source variants are also offered in the combo).
2. Set **Device** (`Auto` / CUDA / Vulkan / CPU) and **Threads** (0 = auto).
3. Pick an input image from disk or the DB tree (collapsible DB list, or select in the main DB tree).
4. Click **Run** — the model downloads from cloudViewer_downloads on first use.

The transparent RGBA result is added to the DB tree as `RMBG_<source>_<device>`
(metadata: alpha mean, foreground ratio, runtime, backend, device, model).
Optionally save the PNG to a directory of your choice. The preview composites
the result over a checkerboard so removed background is clearly visible.

### Live (camera / video) tab

1. Start the camera or open a video file (reuses `video_base` playback).
2. Playback is inference-paced: a decoded frame is displayed only after its background-removal result has been drawn, so the preview always matches the current frame over the checkerboard.
3. **Capture** stores the current RGBA snapshot into the DB tree.

## Models

BiRefNet weights: [cloudViewer_downloads trellis2-ggml release](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/trellis2-ggml) — unified encoder + decoder GGUF in F16 and F32.

| Filename | Size (approx.) | Notes |
|----------|----------------|-------|
| `rmbg_q8_corrected.gguf` | 368,469,600 B | Shared Q8 + Q4 residual default candidate; publication pending |
| `rmbg_f16.gguf` | ~420 MB | Optional half precision |
| `rmbg_f32.gguf` | ~840 MB | float32 reference |

The published Q8 conversion exceeds the pinned BiRefNet CPU maximum alpha-error
bound (105 versus 8), despite passing mean error and mask IoU; it is not offered
as a selectable model.

The corrected artifact preserves Q8 primary matrices and adds Q4 residuals;
the loader reconstructs them before backend upload. Its independent-checkpoint
CPU/CUDA/Vulkan checks retain the original maximum alpha-error bound of 8.
Remote publication is still required for first-use downloads; see the model
card for its exact SHA-256 and reproduction command. Smaller storage does not
establish reduced runtime memory or latency.

Model cache directory: `rmbg_models/`.

See [MODEL_CARD.md](https://github.com/Asher-1/ACloudViewer/blob/main/plugins/core/Standard/qRMBG/models/MODEL_CARD.md) for download links and licensing.

## Backends

- **CUDA**: custom `rmbg-deform-im2col` / `rmbg-conv2d` / `rmbg-swin` kernels
- **Vulkan**: 7 custom shaders
- **CPU / Metal**: automatic vanilla ggml operator fallback

Device selection follows AICore's `Auto` order (CUDA → Vulkan → CPU on
Linux/Windows, Metal → CPU on macOS) and can be overridden in the dialog.
