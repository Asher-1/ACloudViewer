# qDA3 — Depth Anything V3

![Plugin icon](images/qDA3.svg)

![qDA3 dialog and depth result](images/qDA3.png)

*The DA3 dialog in **Depth (single)** mode: the estimated depth map and the 3D-unprojected point cloud are added to the DB tree and rendered in the viewer.*

Integrates [Depth Anything 3](https://github.com/DepthAnything/Depth-Anything-V3) into ACloudViewer. Runs **GGUF models** via C++17 / [ggml](https://github.com/ggml-org/ggml) (derived from [depth-anything.cpp](https://github.com/mudler/depth-anything.cpp)) with no Python/PyTorch runtime.

> **Build index:** see [plugins/README.md](../../../README.md).

[![Model on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg)](https://huggingface.co/mudler/depth-anything.cpp-gguf)

User guide (Sphinx): [docs/guides/plugins/qDA3.md](../../../../docs/guides/plugins/qDA3.md)

---

## Architecture

```mermaid
flowchart TB
    subgraph ACloudViewer
        GUI[qDA3 plugin GUI]
        AR[Automatic Reconstruction]
    end
    subgraph libAICore
        CAPI[aicore/depth_capi.h]
        ENG[DA3 Engine]
        GGML[ggml]
    end
    GUI --> CAPI
    AR --> CAPI
    CAPI --> ENG --> GGML
```

| Component | Path | Role |
|-----------|------|------|
| `libAICore.so` | `core/AICore/` | Monolithic runtime shared by every AICore task and plugin |
| `QDA3_PLUGIN` | This directory | Interactive depth / pose / export |
| `DA3DepthController` | `libs/Reconstruction/` | Automatic reconstruction pipeline hook |

---

## GUI usage

**Menu:** Plugins → **Depth Anything V3 (DA3)** → **DA3 Depth Estimation**

```mermaid
flowchart TD
    START[Open DA3 dialog] --> MODE{Select mode}
    MODE --> D1[Depth single]
    MODE --> D2[Depth + Pose]
    MODE --> D3[Multi-view Depth + Pose]
    MODE --> D4[3D Reconstruct Giant]
    MODE --> D5[Export GLB / COLMAP]
    MODE --> D6[Quantize / Model Info]
    D1 --> MODEL[Select or download GGUF]
    D2 --> MODEL
    D3 --> MODEL
    MODEL --> INPUT[Input: files or DB tree images]
    INPUT --> RUN[Run]
    RUN --> OUT[Depth / point cloud / exports → DB]
```

### Modes

| Mode | Output |
|------|--------|
| **Depth (single)** | Grayscale / pseudo-color depth → DB tree |
| **Depth + Pose** | Depth + 3×4 extrinsics / 3×3 intrinsics |
| **Multi-view depth + pose** | Multi-view depth and cameras |
| **3D Reconstruct (Gaussian)** | Giant-model point cloud |
| **Export GLB** | glTF 2.0 binary point cloud |
| **Export COLMAP** | `cameras/` / `images/` / `points3D` |
| **Quantize Model** | Convert to f16 / q8_0 / q4_k GGUF |
| **Model Info** | GGUF JSON metadata |

### Visual results

Depth maps for every model family / quantization pair (small → giant, f32 →
q4_k) are pre-rendered under `examples/demos/`; one photo through all of them:

![DA3 depth comparison across models](https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qDA3/examples/demos/comparison/canyon_all_models.png)

*Same canyon photo, depth maps from all shipped model / quantization combos — see [`examples/demos/BENCHMARK.md`](examples/demos/BENCHMARK.md).*

### Typical workflow

1. Select one or more images in the DB tree, or click **Browse**.
2. Choose a **Model** from the combo box (use **Download** on first run).
3. Set **Device** (`Auto` / Metal / SYCL / Vulkan / CUDA / CPU, available entries only), **Threads** (0 = auto), **Invert depth**, **Unproject 3D**, etc.
4. Click **Run**; progress appears in the log window.
5. Depth results are added as `ccImage` child nodes; use **Export depth** to save to disk.

### Inference device (Device)

| Option | Behavior |
|--------|----------|
| **Auto** | Pick the first compiled GPU backend by platform priority; fall back to CPU (see table below) |
| **GPU (Metal)** | Force Metal (macOS only; `-DAICore_USE_METAL=ON`) |
| **GPU (SYCL)** | Force Intel GPU SYCL (`-DAICore_USE_SYCL=ON`) |
| **GPU (Vulkan)** | Force cross-vendor Vulkan |
| **GPU (CUDA)** | Developer opt-in (`-DAICore_USE_CUDA=ON`) |
| **CPU** | Force the pure ggml CPU backend |

**Auto priority (runtime):**

| Platform | Order |
|----------|-------|
| **macOS** | Metal → CPU |
| **Linux / Windows** | Vulkan → CPU |

Same as **qFreeSplatter**: backend warmup runs on the UI thread before **Run**; if GPU init fails and the user did not force CPU, the job completes on CPU.

Override with `DA_DEVICE`: `auto`, `cpu`, `sycl[:N]`, `vulkan[:N]`, `cuda[:N]`, or `metal`. SYCL/CUDA are explicit developer devices and are not selected by Auto.

### Automatic Reconstruction integration

**Reconstruction → Automatic Reconstruction** (requires `-DAICore_ENABLED=ON`):

| Setting | Options |
|---------|---------|
| Sparse model | **COLMAP (native SfM)** or **DA3 (depth+pose)** / hybrid (≥3 images: COLMAP poses + DA3 depth) |
| Stereo / dense | **DA3 depth inference** (Nested AnyView/Metric) or **COLMAP PatchMatch** (CUDA only) |
| Model | Base / Large / Giant / Nested Metric / Nested AnyView |

**Portable pipeline (Vulkan / CPU / Metal):** when `AICore_ENABLED=ON`, DA3 sparse and stereo do not require CUDA; dense processing is **undistort → DA3 depth → DA3 voxel fusion → Poisson/Delaunay mesh → texturing** without PatchMatch. If the UI still selects COLMAP PatchMatch, runtime switches to DA3 stereo via `EffectiveStereoPipelineMode`.

**With CUDA:** hybrid mode (≥3 images) can use COLMAP sparse poses + DA3 depth priors + optional PatchMatch geometric refine + StereoFusion.

**Dense coordinate frame:** fused point clouds, textured meshes, and Delaunay meshes are stored in **COLMAP world coordinates** in the DB tree so they align when the scene is rotated.

Model cache (shared with the plugin):

| Platform | Default path |
|----------|--------------|
| Linux | `$HOME/cloudViewer_data/extract/da3_models` |
| Windows | `%USERPROFILE%\cloudViewer_data\extract\da3_models` |
| Override | `CLOUDVIEWER_DATA_ROOT` → `<root>/extract/da3_models` |

Manual download example:

```bash
pip install -U "huggingface_hub[cli]"
hf download mudler/depth-anything.cpp-gguf depth-anything-base-q8_0.gguf \
  --local-dir ~/cloudViewer_data/extract/da3_models
```

---

## Build

```bash
cmake -B build_app \
  -DBUILD_GUI=ON \
  -DAICore_ENABLED=ON \
  -DPLUGIN_STANDARD_QDA3=ON \
  -DBUILD_RECONSTRUCTION=ON \
  .

cmake --build build_app --target QDA3_PLUGIN AICore -j$(nproc)
```

### CMake options

| Option | Default | Description |
|--------|---------|-------------|
| `AICore_ENABLED` | OFF | Build `libAICore.so` |
| `PLUGIN_STANDARD_QDA3` | OFF | This plugin |
| `BUILD_RECONSTRUCTION` | — | `DA3DepthController` / automatic reconstruction |
| `AICore_USE_METAL` | Apple: ON | Metal backend (macOS/iOS only) |
| `AICore_USE_VULKAN` | Linux/Win: ON | Default distributable cross-vendor GPU backend |
| `AICore_USE_CUDA` | OFF | Developer NVIDIA CUDA backend |
| `AICore_USE_SYCL` | OFF | Intel GPU; enable only with a validated oneAPI runtime bundle |
| `AICore_USE_OPENCL` | OFF | Legacy/Adreno developer backend |

**Multi-backend ggml:** backends are private runtime modules and configure prints the actual packaged set and Auto order. macOS packages Metal/CPU; desktop OpenCL and the partial-graph BLAS backend are disabled.

**Outputs:**

- Linux: `build_app/bin/libAICore.so`, `build_app/bin/plugins/libQDA3_PLUGIN.so`
- macOS: `build_app/bin/libAICore.dylib`, `build_app/CloudViewer.app/.../PlugIns/libQDA3_PLUGIN.dylib`

Smaller CUDA builds: `-DCMAKE_CUDA_ARCHITECTURES=86-real` (target GPU arch only).

---

## Model quick reference

Full list: [mudler/depth-anything.cpp-gguf](https://huggingface.co/mudler/depth-anything.cpp-gguf)

| Use case | Recommended model |
|----------|-------------------|
| Quick try / CPU | `depth-anything-base-q4_k.gguf` |
| Default quality | `depth-anything-base-q8_0.gguf` |
| Best quality + 3D Gaussians | `depth-anything-giant-f32.gguf` |
| Automatic reconstruction metric depth | `depth-anything-nested-anyview.gguf` + `depth-anything-nested-metric.gguf` |

See also [models/MODEL_CARD.md](models/MODEL_CARD.md).

---

## C API example

Header: `core/AICore/include/aicore/depth_capi.h`

```c
#include "aicore/depth_capi.h"

aicore_depth_options* opts = aicore_depth_options_new();
aicore_depth_options_set_threads(opts, 8);
aicore_depth_options_set_device(opts, "auto");
aicore_depth_ctx* ctx = aicore_depth_load_opts("model.gguf", opts);
aicore_depth_options_free(opts);
int rc;
aicore_depth_dense_result dense{};
rc = aicore_depth_depth_dense(ctx, "photo.jpg", &dense);
/* dense.depth [H*W], dense.conf, dense.ext[12], dense.intr[9],
   dense.is_metric (see aicore_depth_dense_result) */
aicore_depth_dense_result_free(&dense);
aicore_depth_free(ctx);
```

---

## Tests

Sources under [`tests/`](tests/) (~40+ `test_*.cpp` files). Tests link `AICore` and use environment variables for GGUF and parity baselines; exit code **77** skips when assets are missing.

### Test assets

At repo root (or under `qDA3/`):

```text
models/
  depth-anything-base-f32.gguf
  depth-anything-giant-f32.gguf
  depth-anything-nested-metric.gguf
  depth-anything-nested-anyview.gguf
  ... (asset setup is owned by core/AICore/tests)
dumps/
  reference.gguf
  reference_mv.gguf
  reference_giant.gguf
  ...
```

Download GGUF from HuggingFace; baselines are generated with Python tools under `scripts/`.

### Build a single test (example)

Depth C API tests are built by AICore and registered through the root tests module:

```bash
cmake --build build_app --target test_depth_capi_model_contract --parallel 4
export AICORE_TEST_DEPTH_GGUF=$HOME/cloudViewer_data/extract/da3_models/depth-anything-base-f32.gguf
export AICORE_TEST_DEPTH_IMAGE=plugins/core/Standard/qDA3/dumps/native_input.png
# Use an absolute asset path when CTest runs from its build directory.
export AICORE_TEST_DEPTH_IMAGE="$PWD/$AICORE_TEST_DEPTH_IMAGE"
# This model-asset contract skips (77) under a bare ctest.
CLOUDVIEWER_TEST_RUN_HEAVY=1 ctest --test-dir build_app -R '^test_depth_capi_model_contract$' --output-on-failure
```

The former plugin-local C API programs have been retired. Current depth suites
live under `core/AICore/tests/depth` and register through the root
[tests module](../../../../tests/README.md). Do not add a plugin test
subdirectory or revive the removed `test_capi` target:

```bash
cmake -B build_app -DAICore_ENABLED=ON -DAICore_BUILD_TESTS=ON -DAICore_BUILD_WHITEBOX_TESTS=ON ...
cmake -DBUILD_DIR=build_app -DJOBS=4 -P tests/Run.cmake
# Model-dependent suites need assets and explicit selection:
cmake -DBUILD_DIR=build_app -DJOBS=4 -DPROFILE=model -P tests/Run.cmake
```

### Test categories

| Category | Examples | Validates |
|----------|----------|-----------|
| **C API** | `test_depth_capi_contract`, `test_depth_capi_load`, `test_depth_capi_model_contract` | `aicore_depth_*` load, info, export |
| **Backbone** | `test_backbone`, `test_backbone_mv`, `test_backbone_giant`, … | ViT backbone vs baseline tensors |
| **Head / Blocks** | `test_dpt_head`, `test_dpt_blocks`, `test_metric_head`, … | Decoder numerical parity |
| **Engine E2E** | `test_engine_depth`, `test_engine_pose`, `test_engine_mv`, … | Full-image inference |
| **Geometry** | `test_cam_pose`, `test_ray_pose`, `test_rope2d`, … | Pose and geometry modules |
| **Preprocess** | `test_preprocess`, `test_preprocess_real` | Image preprocessing |
| **Quantize** | `test_quantize`, `test_quantize_accuracy` | GGUF quantization |
| **Nested** | `test_nested_align`, `test_fused_depth` | Dual-model metric alignment |
| **Reconstruct** | `test_reconstruct`, `test_giant_depth_pose` | 3D / Giant output |
| **Low-level** | `test_backend`, `test_ggml_extend`, `test_winograd`, … | ggml backends and loader |

### Standalone parity tools (not ctest)

| Tool | Use with |
|------|----------|
| `glb_parity_dump` | `scripts/parity_glb.py` |
| `colmap_parity_dump` | `scripts/parity_colmap.py` |

Upstream benchmarks: [`examples/demos/BENCHMARK.md`](examples/demos/BENCHMARK.md).

### Python scripts (convert / validate; not runtime deps)

```bash
cd plugins/core/Standard/qDA3
python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
python scripts/download_model.py --repo depth-anything/DA3-BASE --out models/DA3-BASE
python scripts/convert_da3_to_gguf.py --model models/DA3-BASE --output models/depth-anything-base-f32.gguf
```

---

## Supported model families

| Family | Output |
|--------|--------|
| DA3-SMALL / BASE / LARGE | depth + conf + pose |
| DA3-GIANT | depth + conf + pose + 3D Gaussians |
| DA3MONO-LARGE | depth + sky |
| DA3METRIC-LARGE | metric depth + sky |
| DA3NESTED | dual GGUF metric-aligned depth + pose |
| Depth Anything V2 | depth only |

---

## References

- [Depth Anything 3](https://github.com/DepthAnything/Depth-Anything-V3)
- [depth-anything.cpp](https://github.com/mudler/depth-anything.cpp)
- [GGUF weights](https://huggingface.co/mudler/depth-anything.cpp-gguf)

## License

Integration code follows the ACloudViewer project license. DA3 weights are **Apache-2.0**; upstream engine is **MIT**.
