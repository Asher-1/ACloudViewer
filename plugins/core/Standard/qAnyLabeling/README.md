<p align="center">
  <img src="images/icon.png" alt="qAnyLabeling" width="180">
</p>

# qAnyLabeling

<h4>
    <a href="docs/en/user_guide.md">User guide</a> |
    <a href="docs/zh_cn/user_guide.md">中文指南</a> |
    <a href="ENGINEERING.md">Engineering notes</a> |
    <a href="UPSTREAM_PARITY_AUDIT.md">Parity audit</a> |
    <a href="MODEL_MATRIX.md">Model matrix</a> |
    <a href="https://github.com/CVHub520/X-AnyLabeling">Upstream project</a>
</h4>

[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](UPSTREAM-LICENSE)
[![Upstream](https://img.shields.io/badge/inspired%20by-X--AnyLabeling-blue)](https://github.com/CVHub520/X-AnyLabeling)
[![Runtime](https://img.shields.io/badge/runtime-AICore%20GGML-orange)](../../../../README.md)

![Workspace overview](docs/images/overview.png)

*The annotation workspace: image list, canvas with labels, scores and
descriptions, the embedded model panel and the object list.*

## Introduction

**qAnyLabeling** is a native Qt image annotation workspace inspired by
[X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling), embedded in
ACloudViewer as an AICore plugin. It combines versatile shape tools,
automated labeling workflows, flexible multi-format import/export and video /
point-cloud workspaces. Local AI assistance runs through the AICore GGML
runtime; published model assets use the shared verified catalog/cache pipeline.
Local conversions and imported GGUFs retain their per-model acceptance limits.
Remote assistance uses the selected service, and optional training uses the
existing external Python worker. Installation and upgrades follow ACloudViewer.

## Key Features

* **Annotate everything** — polygon, rectangle, rotation, quadrilateral,
  circle, line, point, line strip and cuboid shapes with live measurements;
  brush paint/erase with per-class targets; magic wand; group/ungroup and
  shape union; rename / lock / visibility; label change manager (`Alt+L`);
  image tags; session-persistent settings and undo/redo.
* **AI-assisted labeling** — one embedded model panel (`Ctrl+A`) over the
  shared AICore catalogs with transient prompts, editable results, batch
  Auto Run (`Ctrl+B`), per-catalog quantization and device/backend rows.
* **Video toolchain** — SAM3 video tracking with timeline review, refinement
  and mask-archive export/import; video classifier with segment editing and
  MP4 / rawframe dataset export; annotation visualization MP4.
* **3D point cloud annotation** — native Qt/OpenGL workspace over KITTI
  `.bin` / PLY + `.label` files with semantic / instance / intensity / RGB
  coloring, brush and through-selection, and cuboid editors in the three
  orthographic views and the main view.
* **Interchange** — X-AnyLabeling JSON sidecars round-trip unchanged (unknown
  fields preserved); YOLO / VOC / COCO / DOTA / MOT / MASK / PPOCR / ODVG /
  VLM-R1 / Datumaro import and export.
* **Optional remote services** — Chatbot (`Ctrl+1`) and VQA (`Ctrl+2`) over
  OpenAI-compatible endpoints (Ollama by default); local vision-language
  captioning via **AI Describe**.
* **Headless automation** — `-ANYLABEL_INFER` and `LLM_GENERATE` batch
  commands with `HELP` / `RESULT_JSON` schemas for scripts and CI.

## Demo

The interaction demos below are the upstream X-AnyLabeling references; they
also serve as the layout-parity baselines for this port
([docs/images](docs/images)).

![Magic wand](docs/images/magic_wand.gif)

*Magic wand — a seed-connected color region becomes an editable polygon in
one click.*

![Brush editing](docs/images/brush_polygon.gif)

*Brush — paint / erase / invert with a per-target class, one-pixel wheel
radius steps and stroke undo/redo.*

![Canvas shape selection](docs/images/canvas_shape_selection.gif)

*Canvas selection — multi-select, grouped shapes and exclusive display modes
(color by label / instance / group, binary-mask render).*

![Annotation opacity](docs/images/annotation_opacity.gif)

*Semantic masks with adjustable opacity — exact alpha pixels, holes and
disconnected areas are preserved.*

![Compare view](docs/images/compare_view.gif)

*Compare view — a same-size reference image (visible / infrared pair) with
shared canvas transforms.*

![Navigator](docs/images/navigator.png)

*Navigator dock — minimap, current-viewport rectangle and drag navigation.*

More interaction loops (brightness / contrast controls, label looping) live
in [docs/images](docs/images).

## Model panel

The embedded model panel (`Ctrl+A`) consumes the public AICore catalogs; the
runtime catalog remains the single source of truth for selectable files
([MODEL_MATRIX.md](MODEL_MATRIX.md)).

Current parity status (2026-12-11): the frozen upstream inventory contains
204 configurations, 91 registered adapters and two custom-only loaders. The
ledger has 185 configurations with declared checkpoint matches, 187 with
verified source-role bindings, seventeen with unbound roles, and zero fully
accepted configurations; these counts do not establish completed workflows.
The rebuilt Qt5 `build_app` candidate passed all 176 registered qAnyLabeling
tests and every recorded selected upstream comparison. Its strict runner receipt
remains `INCOMPLETE` because an unrelated AICore source file changed after that
build; the exact tested candidate artifact verdict is retained separately.
The later cleanup of obsolete translation messages has passed XML parsing but
still needs a Qt5 resource rebuild.
Complete numeric/backend, Qt5 visual/interaction, Qt6 visual/interaction and
native three-platform host delivery acceptance remain open. Python wheel
bindings, tests and distribution belong to another workspace and are outside
this plugin workstream. See [UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md).

Only GGUF models with an AICore catalog entry are selectable for local
inference. The upstream ONNX and TensorRT inventory is tracked as a migration
backlog, not loaded as a second inference engine. The catalog-derived model
picker groups tasks, families and exact GGUF files, with search and persistent
favorites; its Qt5/Qt6 acceptance is tracked alongside the still-open
per-model download-state controls in
[MODEL_MATRIX.md](MODEL_MATRIX.md).
The browser also exposes the existing GroundingDINO API and Remote Server
service entries; local inference remains restricted to catalog-owned GGUFs.

For the SAM2.1 tiny negative-point precision repair, the existing browser's
**Import GGUF** action accepts a local model for the selected catalog family.
Regenerate mixed-Q8 from the pinned floating source with the public
`aicore_sam3_quantize_gguf(source, output, "q8_0")` entry point, then select
`sam2.1_hiera_tiny_q8_0.gguf` in the browser and import the regenerated file.
The original Q8 file cannot recover precision by requantization. The verified
local candidate has SHA-256
`41d254573dd87e7a36e6fdaa3589a40ab180a85622b52b965548d537d3840495`;
the source digest, runnable conversion harness, CPU/CUDA/Vulkan numerical
reports and Qt5/Qt6 import/save/reopen evidence are recorded in
[UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md). The default downloaded
Q8 remains unchanged and fails the negative-point accuracy gate until a
verified replacement is published and registered.

| Task | Models in the panel |
| :--- | :--- |
| Object detection | YOLO family (detect), RF-DETR |
| Instance segmentation | YOLO-Seg, RF-DETR-Seg |
| Semantic segmentation | YOLO26 class maps as editable exact masks |
| Oriented detection | YOLO-OBB |
| Pose estimation | YOLO-Pose |
| Classification / attributes | YOLO-Cls; PULC person / vehicle attributes |
| Interactive segmentation | SAM 2.1 point/box prompts; SAM 3 text prompts; SAM 3 Visual and YOLOE SAVPE visual prompts |
| Video tracking | SAM3 video tracker (per-instance masks, archive export/import) |
| Depth estimation | DA3 (Nested AnyView metric variants) |
| Line detection | DeepLSD |
| Keypoints & matching | ALIKED proposals; LoMa; LightGlue bridge; GKD top-down keypoints |
| Face estimation | FaceDetect boxes + 5 landmarks; dense mode with 106 2D / 68 3D points |
| Image matting | RMBG-2.0 alpha mattes as editable foreground polygons |
| Tagging | RAM, RAM++, Tag2Text; YOLO-World / YOLOE per-box object descriptions |
| OCR | PP-OCRv4 (ch / en), PP-OCRv3 (ja), PP-OCRv5, PP-OCRv6 Tiny/Small/Medium |
| Relation recognition | RelateAnything (relsgg families) |
| Vision-language | AI Describe (local `llm` catalog, SmolVLM by default); Chatbot / VQA over OpenAI-compatible endpoints |
| WeVisOne-VL | Local `wevisone-vlm-2b` / `wevisone-vlm-4b` families: detection, referring localization, pointing, counting, OCR, text grounding / segmentation / matting, visual prompting, freeform VQA |
| GroundingDINO (API) | Cloud `grounding_dino_api`: GroundingDino 1.5 / 1.6 Pro and Edge through the DeepDataSpace task API (detection POST, status polling); rectangles only, no local weights |
| Florence-2-large-ft | Native local DaViT/BART inference for the 14 upstream tasks, including captions, detection, OCR and region prompts; requires converted GGUF weights |
| GroundingDINO (local) | Native SwinT / SwinB source-quantized detection with BERT text prompts; confidence 0.3 and text-token threshold 0.25 by default |
| Open Vision | Native CountGD text / visual-exemplar detection followed by SAM2.1, or direct point segmentation; appends shapes and defaults to rectangle output |
| GroundingSAM2 | Native SwinT detection followed by SAM2.1; text, point and box prompts, polygon default, mask fineness and optional box cropping with 20% padding |
| GroundingSAM | Original floating-point fused GroundingDINO followed by SAM-HQ ViT-L; text, point and box prompts, polygon default and cropped rotation output |

Florence-2 and local GroundingDINO / CountGD expose reproducible
local-conversion presets through the AICore catalog. The detector GGUFs use
their catalog URLs and integrity digests; the original framework checkpoints
remain separate reference assets for numerical comparison. Their shared cache
folders are `extract/florence2_models` and `extract/grounding_models`.
OpenVision resolves SAM2.1 from the existing `extract/sam3_models` catalog.
CPU bring-up evidence and the remaining multi-image/backend release gates
are tracked in [ENGINEERING.md](ENGINEERING.md).

The WeVisOne-VL families and their mmproj / mask-decoder partners are
published catalog rows (`aicore/wevisone_capi.h`, `aicore/asset_digests.h`)
cached by the shared downloader under `extract/wevisone_models`; selecting a
family downloads its partners next to it, nothing is republished.

Panel controls that follow the upstream model `Meta.widgets` membership:

| Control | Shown for | Behaviour |
| :--- | :--- | :--- |
| **Replace (On) / Replace (Off)** | YOLO family, RF-DETR, SAM 3, FaceDetect, YOLOE, YOLO-World, WeVisOne-VL, remote server | Replace (On) clears the unlocked canvas shapes before loading results (upstream `replace=self.replace`, the default); Replace (Off) appends. Attribute and OCR always replace; RMBG, GKD, RAM and RelateAnything never do. |
| **Mask fineness** slider (1–100, default 10) | SAM 3, RF-DETR-Seg, WeVisOne-VL matting, remote server | Douglas-Peucker tolerance factor `0.0001 + (v - 1) * (0.01 - 0.0001) / 99` of the contour perimeter; lower is finer. The remote server receives it as `epsilon_factor`. |
| **GroundingDINO model** combo, **Set API token...** | GroundingDINO (API) | Upstream `gd_select_combobox` (1.6 Pro default, 1.6 / 1.5 Edge, 1.5 Pro; remembered) and `button_set_api_token` (password prompt, stored in the application settings). The shared text field takes English words separated by `.` (trailing dots removed, anything else rejected before any request); the shared confidence / IoU boxes ride the request as `bbox_threshold` / `iou_threshold`. Frames are uploaded to `api.deepdataspace.com` as PNG data URIs and the task status is polled once per second, at most 30 times. |
| **Florence-2 task** | Florence-2-large-ft | Select an upstream task; text and region tasks require their corresponding prompt before model preparation. |
| **Keywords (optional)** and output geometry | Open Vision | Comma-separated keywords filter CountGD tokens. Rectangle is the upstream default; polygon output preserves external contour order. Rotation output remains pending. |
| **AMG / Cancel AMG** | SAM2 | Generate masks for the current image without prompts, using the upstream 32×32 point grid. The first run asks for confirmation. Cancel AMG or closing the window discards unfinished results; completed objects receive `objectN` labels and use ordinary annotation saving. |
| **Cropping** and output geometry | SAM2 | Cropping uses the prompt box with 20% padding, then restores masks to image coordinates. Point-only prompts use the full image. Choose polygon (default), rectangle, rotation or contour; AMG uses polygons for rectangle/rotation, as upstream does, and contour output uses line strips. |

Implementation update (2026-12-02): Open Vision, GroundingSAM and GroundingSAM2
support rotation output through the shared minimum-area-rectangle geometry
owner. Independent OpenCV geometry, native CLI output and three real Run
repetitions on each Qt major pass; this supersedes the pending rotation note
above. GroundingSAM resolves the separate local SAM-HQ conversion from
`extract/sam3_models`. Full backend acceptance and public model downloads remain
tracked in [ENGINEERING.md](ENGINEERING.md).

Acceptance update (2026-12-02): Florence's complete developer-profile matrix
passes all 56 consumers on each of CPU, CUDA and Vulkan, with independent
source truth and stable repeats. Grounding's combined CPU matrix passes all
23 detector, prompting and composed-pipeline consumers. Grounding GPU matrices
and complete dual-Qt runtime aggregates are still in progress. Task-owned
publication URL consumers are implemented; the seven converted GGUF files
still require publication and real shared-cache download acceptance.

## Data interchange

| Direction | Formats |
| :--- | :--- |
| Sidecar | X-AnyLabeling JSON, round-trip with unknown fields preserved |
| Import | YOLO hbb / seg / obb / pose, VOC detection / segmentation, DOTA, COCO detection / segmentation / keypoints (lossless RLE), RGB / grayscale masks, MOT / MOTS, ODVG, VLM-R1 OVD, PaddleOCR rec / KIE, SAM3 tracking archives, Datumaro / KITTI Raw / Sly point-cloud ZIPs |
| Export | the same label sets plus native JSON, RLE masks, visualization MP4, video datasets (MP4 / rawframes with `label_map.txt`), PaddleOCR `crop_img` bundles, point-cloud dataset ZIPs |

## Quick start

```bash
# 1. Configure with the AICore runtime and the plugin enabled
cmake -DBUILD_GUI=ON -DAICore_ENABLED=ON -DPLUGIN_STANDARD_QANYLABELING=ON ..

# 2. Build
cmake --build build_app -j 4

# 3. Open Plugins -> X-AnyLabeling Annotation, then File -> Use Test Data
```

**Use Test Data** now selects the official input for the visible AI model's
task; with the AI panel hidden it uses the current canvas tool (Edit defaults
to horizontal boxes; brush editing selects instance segmentation). The File
menu also offers **Choose an official task sample** and the original all-image,
point-cloud, video-tracking and compare-view entries, plus point-cloud semantic
segmentation and unlabeled video classification. Model weights are neither
selected nor downloaded by this action.

The shared repository downloads and verifies the additive
[`anylabeling-test-data-v2` release](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/anylabeling-test-data-v2)
(`anylabeling_test_data_v2.zip`, 13,429,923 bytes) once. Its `tasks.json` maps
sample inputs, not model families or weight URLs. All 26 image inputs, formats,
PaddleOCR, KITTI, LLVIP and video samples are reusable offline; verified ZIP-only
and partially removed extracted caches are repaired through the same readiness
owner. Old release assets and the v1 cache are retained.

Edits go to `cloudViewer_data/anylabeling_demo`, never the extracted cache.
New members are merged without replacing existing files or sidecars; removing
that session directory explicitly restores the pristine examples. Upstream
annotations, the four hand-placed sidecars and DOTA conversion are identified
per file in `MANIFEST.txt`. Official face/depth/matting/attribute/counting inputs
remain unlabeled; depth/matting reference outputs are kept separately. Counting
is an input example, not a newly implemented inference model. The video
classifier accepts the upstream video without fabricated classification labels.
Remote-server model tasks without a known sample report that limitation and can
use the explicit chooser instead.

## Documentation

Bundled upstream reference docs (the port follows these workflows; tracked
gaps are listed in the [parity audit](UPSTREAM_PARITY_AUDIT.md)):

0. [Installation & quickstart](docs/en/get_started.md) — [中文](docs/zh_cn/get_started.md)
1. [User guide](docs/en/user_guide.md) — [中文](docs/zh_cn/user_guide.md)
2. [3D point cloud annotation](docs/en/point_cloud.md) — [中文](docs/zh_cn/point_cloud.md)
3. [Video classifier](docs/en/video_classifier.md) — [中文](docs/zh_cn/video_classifier.md)
4. [Chatbot](docs/en/chatbot.md) — [中文](docs/zh_cn/chatbot.md)
5. [VQA](docs/en/vqa.md) — [中文](docs/zh_cn/vqa.md)
6. [Image classifier](docs/en/image_classifier.md) — [中文](docs/zh_cn/image_classifier.md)
7. [Command line interface](docs/en/cli.md) — [中文](docs/zh_cn/cli.md)
8. [Model zoo (upstream reference)](docs/en/model_zoo.md)

Companion documents: [Engineering notes](ENGINEERING.md) (implementation,
validation, licenses) and [Model matrix](MODEL_MATRIX.md).

## Acknowledgement

This workspace reuses the UI assets, interaction baselines and bundled
documentation from [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)
(commit `926017d09b22564a78c55eb2f368c7b20faa0466`), which itself builds on
[AnyLabeling](https://github.com/vietanhdev/anylabeling),
[LabelMe](https://github.com/wkentaro/labelme),
[LabelImg](https://github.com/tzutalin/labelImg),
[roLabelImg](https://github.com/cgvict/roLabelImg),
[PPOCRLabel](https://github.com/PFCCLab/PPOCRLabel) and
[CVAT](https://github.com/opencv/cvat). The C++ implementation and the AICore
integration are independently written.

## License

All reused upstream files in `images/` and the adapted sources remain under
the upstream GPL-3.0-only license (see [UPSTREAM-LICENSE](UPSTREAM-LICENSE));
the complete attribution list is in [ENGINEERING.md](ENGINEERING.md). Other
C++ code is independently written against Qt and AICore.

Compatibility update (2026-12-02): GroundingSAM2 and Open Vision reuse AICore's
existing SAM2 context and the published `Asher-1/sam3-gguf` files. Their explicit
X-AnyLabeling execution profile selects the upstream float-image resampling and
source-sensitive matrix precision. Existing SAM2 callers retain the native
profile by default. SAM-HQ has separate model parameters and still-image
capabilities within the same SAM task; it is excluded from video tracking.
Research, exact model identities and current acceptance evidence are recorded
in [UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md).

SAM2 numerical update (2026-12-07): the X-AnyLabeling profile also uses the
existing source-compatible score rounding before selecting a multimask.
This fixes the demonstrated Small F16/mixed-Q8 negative-point selection
error. Local mixed-Q8 candidates and published legacy Q8 files remain
distinct; a model's presence in the browser is not an accuracy certificate.
Current model/prompt/backend evidence and remaining publication/workflow
gaps are recorded in [MODEL_MATRIX.md](MODEL_MATRIX.md) and the
[parity audit](UPSTREAM_PARITY_AUDIT.md).
