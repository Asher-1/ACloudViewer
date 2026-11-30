# qFreeSplatter — FreeSplatter 3D Gaussian Splatting

![Plugin icon](images/qFreeSplatter.svg)

![qFreeSplatter plugin](images/qFreeSplatter.png)

Turn ordinary photos into **3D Gaussian splatting** point clouds — no camera poses and no Python runtime. Distribution builds use Vulkan/CPU on Linux/Windows and Metal/CPU on macOS.

> **Build index:** see [plugins/README.md](../../README.md) (shares `libAICore.so` with qDA3).

User guide (Sphinx): [docs/guides/plugins/qFreeSplatter.md](../../../../docs/guides/plugins/qFreeSplatter.md)

![qFreeSplatter guided face capture](images/qFreeSplatter_video.png)

---

## Overview

qFreeSplatter integrates the [FreeSplatter](https://github.com/TencentARC/FreeSplatter) network via [ggml](https://github.com/ggml-org/ggml) inside `libAICore.so`, exports **SIBR-compatible PLY**, and can launch the **qSIBR Gaussian Viewer** in one click.

```mermaid
flowchart LR
    IMG[Input images 2+] --> UI[FreeSplatterDialog]
    UI --> WRK[FreeSplatterWorker]
    WRK --> AI[libAICore / aicore/gaussian_capi.h]
    AI --> PLY[PLY export]
    PLY --> DB[ACloudViewer DB tree]
    PLY --> SIBR[qSIBR Gaussian Viewer]
```

---

## GUI workflow

**Menu:** Plugins → **FreeSplatter 3D Reconstruction**

```mermaid
sequenceDiagram
    participant U as User
    participant D as FreeSplatterDialog
    participant W as FreeSplatterWorker
    participant A as libAICore

    U->>D: Choose Scene/Object model
    U->>D: Add images (files/folder/DB)
    U->>D: Device Auto / Metal (macOS) | SYCL|Vulkan (Linux/Win) / CPU
    U->>D: Run
    D->>W: Settings
    W->>A: aicore_gaussian_* inference
    A-->>W: Gaussian parameters
    W-->>D: PLY + log
    U->>D: Visualize (requires qSIBR build)
```

| Step | Action | Notes |
|------|--------|-------|
| 1 | Choose **Model** | Scene (2 views) or Object (3+ views) |
| 2 | Select **GGUF model** | Six built-in variants; auto-download from GitHub Release on first use |
| 3 | **Add Images** | Files, folder, or DB tree selection |
| 4 | **Device** | `Auto` / `metal` / `sycl` / `vulkan` / `cuda` / `cpu` (available entries only) |
| 5 | **Run** | Center-crop and resize to 512×512, then infer |
| 6 | **Export PLY** | Write PLY to disk; optional **Add to DB** |
| 6b | **Visualize (SIBR)** | Shown only when `PLUGIN_STANDARD_QSIBR=ON`; launches qSIBR |

### Inference device (Device)

| Option | Behavior |
|--------|----------|
| **Auto** | First compiled GPU backend by platform priority; CPU fallback |
| **GPU (Metal)** | Force Metal (macOS only) |
| **GPU (SYCL)** | Force Intel GPU SYCL |
| **GPU (Vulkan)** | Force cross-vendor Vulkan (Linux/Windows only; unsupported on macOS) |
| **GPU (CUDA)** | Developer opt-in (`AICore_USE_CUDA=ON`) |
| **CPU** | Force the pure ggml CPU backend |

**Auto priority (runtime):**

| Platform | Order |
|----------|-------|
| **macOS** | Metal → CPU |
| **Linux / Windows** | Vulkan → CPU |

`aicore_gaussian_warmup_backend` runs on the UI thread before **Run**; an unavailable release GPU backend falls through to CPU in Auto mode. SYCL/CUDA are explicit developer selections.

### Input constraints

| Model type | Minimum images | Typical use |
|------------|----------------|-------------|
| **Scene** | exactly **2** | Indoor / outdoor scenes |
| **Object** | **3** or more | Single-object reconstruction |

Optional: **Estimate poses** (PnP), **Opacity threshold**, Basic / Full PLY fields.

---

## Face Capture tab

Available when OpenCV is linked (`BUILD_OPENCV=ON` → compile flag `HAS_OPENCV_FACE_CAPTURE`). Adds a second input tab beside **Images** for webcam-based **guided face capture** (five angles: front, left/right 45°, up/down 15°). Captured 512×512 crops are exported to a temp folder, added to the reconstruction input list, and reconstruction can auto-start when settings are valid.

```mermaid
flowchart LR
    CAM[Webcam] --> DET[Face detector]
    DET -->|OpenCV Haar| CROP[Crop 512x512]
    DET -->|AICore GGML| CROP
    CROP --> IN[Input image list]
    IN --> FS[FreeSplatter Object model]
```

### Face detector dropdown

| Entry | Backend | Download |
|-------|---------|----------|
| **OpenCV Haar Cascade** | Bundled `haarcascade_frontalface_alt2.xml` | None |
| **Buffalo L** (default GGML when listed) | `aicore_facedetect_*` on `libAICore.so` | [cloudViewer_downloads qFaceDetect](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/qFaceDetect) |
| Buffalo M / S / SC, AntelopeV2, YuNet+SFace | Same | Same cache dir as qFaceDetect |

Catalog API: `aicore_facedetect_detector_model_count()` / `_at()` in [`facedetect_capi.h`](../../../../core/AICore/include/aicore/facedetect_capi.h). Cache: `~/cloudViewer_data/extract/facedetect_models`. Downloads use `ecvModelDownloader` (same helper as qFaceDetect).

**Does not require `PLUGIN_STANDARD_QFACEDETECT`** — only `AICore_ENABLED` + OpenCV. The qFaceDetect plugin is optional documentation/UI for the same GGUF packs.

### Runtime behavior

| Topic | Behavior |
|-------|----------|
| OpenCV detector | Haar on every preview frame (~30 FPS timer) |
| GGML detector | Inference every **2** frames; last bbox reused on skipped frames |
| Auto-capture | Requires stable face detections before shutter; manual **Capture** after 3 consecutive hits |
| No detector / load failure | Full-frame timed auto-capture fallback |
| Model switch | Stops and restarts camera; GGML context reloaded from cache |
| Recommended splat model | **Object** (5 views ≥ minimum 3) |
| Recommended detector | **Buffalo L** or **Buffalo SC**; **YuNet+SFace** for Apache-2.0 |

See [qFaceDetect MODEL_CARD](../qFaceDetect/models/MODEL_CARD.md) for pack sizes, licenses, and accuracy trade-offs.

---

## Models

Models are cached automatically. Download source: [cloudViewer_downloads/3dgs](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/3dgs).

See [models/MODEL_CARD.md](models/MODEL_CARD.md) for sizes and recommendations.

### Scene (2-view)

| File | Quant | Size |
|------|-------|------|
| `freesplatter-scene-f16.gguf` | F16 (recommended) | ~400 MB |
| `freesplatter-scene-f32.gguf` | F32 | ~800 MB |
| `freesplatter-scene-q8_0.gguf` | Q8_0 | ~200 MB |

### Object (3+ view)

| File | Quant | Size |
|------|-------|------|
| `freesplatter-object-f16.gguf` | F16 (recommended) | ~400 MB |
| `freesplatter-object-f32.gguf` | F32 | ~800 MB |
| `freesplatter-object-q8_0.gguf` | Q8_0 | ~200 MB |

---

## Build

```bash
cmake -B build_app \
  -DBUILD_GUI=ON \
  -DBUILD_OPENCV=ON \
  -DAICore_ENABLED=ON \
  -DPLUGIN_STANDARD_QFREESPLATTER=ON \
  -DPLUGIN_STANDARD_QSIBR=ON \
  ..

cmake --build build_app --target QFREESPLATTER_PLUGIN -j$(nproc)
```

| Option | Description |
|--------|-------------|
| `BUILD_OPENCV` | Enables **Face Capture** (`HAS_OPENCV_FACE_CAPTURE`) |
| `AICore_ENABLED` | Build `libAICore.so` (FreeSplatter + face-detect for GGML detector) |
| `PLUGIN_STANDARD_QFREESPLATTER` | This plugin |
| `PLUGIN_STANDARD_QSIBR` | Optional; enables **Visualize (SIBR)** (runtime call, no static link) |
| `AICore_USE_CUDA` | OFF; developer NVIDIA backend |
| `AICore_USE_OPENCL` | OFF; legacy/Adreno developer backend |
| `AICore_USE_VULKAN` | ON on Linux/Windows when build tools are available |
| `AICore_USE_SYCL` | OFF; Intel GPU with validated oneAPI runtime |
| `AICore_USE_METAL` | ON by default on Apple (primary GPU path on macOS) |

---

## Output format

### Per-pixel Gaussians (Scene, 23 channels)

| Channels | Field |
|----------|-------|
| 0–2 | xyz (OpenCV coordinates) |
| 3–14 | SH coefficients (degree 1) |
| 15 | opacity |
| 16–18 | scale |
| 19–22 | quaternion rotation |

### PLY (SIBR compatible)

- Position, SH DC + rest, opacity (logit), scale (log), rotation (quaternion)
- Coordinates converted to OpenGL (y up)

---

## Tests and CLI

### CMake toggles (off by default)

```bash
cmake -B build \
  -DAICore_ENABLED=ON \
  -DAICore_BUILD_TESTS=ON \
  -DPLUGIN_STANDARD_QFREESPLATTER=ON \
  -DPLUGIN_STANDARD_QFREESPLATTER_TOOLS=ON \
  ...
cmake --build build
```

Unit tests live under [`core/AICore/tests/gaussian/`](../../../../core/AICore/tests/gaussian/) (organized by capability, not plugin name). CLI: [`tools/free_splatter-cli.cpp`](tools/free_splatter-cli.cpp) (OpenCV image decode, same path as the plugin).

### Test tiers

| Binary | Label | Requires | Description |
|--------|-------|----------|-------------|
| `test_loader` | fast | no model | Synthetic GGUF KV round-trip |
| `test_graph_blocks` | fast | no model | ggml op golden pins |
| `test_image` | fast | no model | Untrusted image input validation |
| `test_pose` | fast | no model | Focal length / alignment / PnP math |
| `test_parity` | `model` | GGUF + fixtures | Layer-wise parity vs PyTorch reference |

**Fast gate (no model assets):**

```bash
cmake -DBUILD_DIR=build -DJOBS=4 -P tests/Run.cmake
# Root headless gate; focused binaries remain under build/bin/aicore_tests/
```

**Full parity (needs model + fixtures):**

```bash
export FREE_SPLATTER_GGUF=/path/to/freesplatter-scene-f16.gguf
export FREE_SPLATTER_FIXTURES=/path/to/scripts/fixtures
# The model tier skips (77) under a bare ctest; the opt-in runs it.
CLOUDVIEWER_TEST_RUN_HEAVY=1 ctest -L model
```

Limit blocks with `FREE_SPLATTER_MAX_BLOCKS` to shorten `test_parity`.

---

## Performance (reference)

| Device | 2 views 512×512 F16 |
|--------|---------------------|
| GPU CUDA | ~0.1 s (GPU dependent) |
| GPU Metal (macOS) | ~0.2 s |
| CPU 12 threads | ~14 s |

---

## qSIBR integration

1. Run FreeSplatter to produce a PLY
2. Click **Visualize**, or manually: Plugins → SIBR → **3D Gaussian Splatting Viewer**
3. Pass `--model-path` to the exported Gaussian directory / PLY

---

## References

- [FreeSplatter](https://github.com/TencentARC/FreeSplatter)
- [free-splatter.cpp](https://github.com/LocalAI-io/free-splatter.cpp)
- Face detector packs (Face Capture GGML backend): [qFaceDetect MODEL_CARD](../qFaceDetect/models/MODEL_CARD.md)
- [ggml](https://github.com/ggml-org/ggml)
- [SIBR](https://sibr.gitlabpages.inria.fr/)

## License

Apache-2.0. Model weights from [TencentARC/FreeSplatter](https://github.com/TencentARC/FreeSplatter) (Apache-2.0).
