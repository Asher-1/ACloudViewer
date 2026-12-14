# qLightGlue

![Plugin icon](images/qLightGlue.svg)

Sparse feature matching for ACloudViewer — **SIFT / ALIKED LightGlue** on shared **`libAICore.so`**:

```
Image pair ──► SIFT LightGlue   : OpenCV RootSIFT → sift-lightglue-*.gguf
            ──► ALIKED LightGlue: AICore ALIKED   → aliked-lightglue-*.gguf
```

Same architectural split as [COLMAP](https://github.com/colmap/colmap) and [LightGlue-GGML](https://github.com/Asher-1/LightGlue-GGML): **feature extraction** and **matching** are separate stages.

![LightGlue two-image matching](images/qLightGlue.png)

*SIFT LightGlue (F16) matching two views of the same scene: 368 mutual matches in ~0.6 s, drawn as green keypoint lines and stored as a match-visualization entity in the DB tree.*

## Features

- Two-image matching from DB tree or disk (dual preview panels, click-to-zoom thumbnails)
- **Two matcher families**, each with F16 / Q8_0 / F32 variants:
  - **SIFT LightGlue** — OpenCV RootSIFT + GGML matcher
  - **ALIKED LightGlue** — AICore GGML extractor + GGML matcher
- Built-in GGUF download & cache
- Match visualization entity in DB tree (green keypoint lines)
- Export matches as JSON; Model Info mode for any GGUF

## Build

```bash
cmake -DBUILD_GUI=ON \
  -DAICore_ENABLED=ON \
  -DPLUGIN_STANDARD_QLIGHTGLUE=ON \
  -DBUILD_OPENCV=ON \
  ..
make -j4 QLIGHTGLUE_PLUGIN
```

| Option | Role |
|--------|------|
| `AICore_ENABLED` | GGML inference in `libAICore.so` (LightGlue, ALIKED) |
| `PLUGIN_STANDARD_QLIGHTGLUE` | This plugin |
| `BUILD_OPENCV=ON` | **Required** for SIFT LightGlue extraction |

## Usage

1. **Plugins → LightGlue Feature Matching**
2. Select model variant — **F32 (default)**; downloads on first Run if missing
3. Pick two images → **Run**

### Model families

| Family | Extractor | Model GGUF | Cache directory |
|--------|-----------|------------|-----------------|
| SIFT LightGlue | OpenCV RootSIFT | `sift-lightglue-{f16,q8_0,f32}.gguf` | `~/cloudViewer_data/extract/lightglue_models/` |
| ALIKED LightGlue | `aliked-n16rot-{f16,q8_0,f32}.gguf` | `aliked-lightglue-{f16,q8_0,f32}.gguf` | `~/cloudViewer_data/extract/lightglue_models/` |

### Pipeline (COLMAP-aligned)

| Stage | SIFT path | ALIKED path |
|-------|-----------|-------------|
| Feature extraction | OpenCV RootSIFT (C++) | AICore GGML (`aliked-n16rot-*.gguf`) |
| LightGlue matcher | **GGML** (`sift-lightglue-*.gguf`) | **GGML** (`aliked-lightglue-*.gguf`) |

## Models

| Card | Content |
|------|---------|
| [models/MODEL_CARD.md](models/MODEL_CARD.md) | SIFT + ALIKED LightGlue matchers and ALIKED extractor |

Default matching models:

- SIFT: [sift-lightglue-f32.gguf](https://github.com/Asher-1/cloudViewer_downloads/releases/download/LightGlue/sift-lightglue-f32.gguf)
- ALIKED: [aliked-lightglue-f32.gguf](https://github.com/Asher-1/cloudViewer_downloads/releases/download/LightGlue/aliked-lightglue-f32.gguf) + `aliked-n16rot-f16.gguf`

User guide: [docs/guides/plugins/qLightGlue.md](../../../../docs/guides/plugins/qLightGlue.md)

## References

- [LightGlue (ICCV 2023)](https://github.com/cvg/LightGlue)
- [LightGlue-GGML](https://github.com/Asher-1/LightGlue-GGML)

### Default precision audit (Phase 1)

Fresh GUI and batch defaults use `sift-lightglue-f32.gguf`, matching the wheel
SIFT recipe. An explicit model/quantization choice or saved GUI selection still
wins. The 2026-12-10 audit receipts (`lightglue-cpu.json` and
`lightglue-vulkan.json`) measured SIFT F16 maximum score errors of
0.0025309920 / 0.0025144219 against the pinned original LightGlue reference,
exceeding the unchanged 0.001 bound. SIFT F32 passed at
0.0000185370 / 0.0000364184. ALIKED matcher F16 also failed
(0.0019112229 / 0.0019066334); its F32 wheel recipe passed. These are historical
CPU/Vulkan receipts, not a new wheel, CUDA, or dataset-quality qualification.
Explicit F16 and Q8 variants remain available; the underlying quantization
accuracy issue is still open. The ALIKED detector is a separate model.
