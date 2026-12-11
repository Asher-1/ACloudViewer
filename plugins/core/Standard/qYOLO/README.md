# qYOLO — YOLO Detect, Segment, Depth, Pose, OBB, Classify, Semantic, World, YOLOE & Tracking

![Plugin icon](images/qYOLO.svg)

Ultralytics YOLO object detection (COCO 80 classes — see full list below),
instance segmentation, metric depth, keypoint pose (COCO-17), oriented boxes
(DOTA-15), image classification (ImageNet-1000), semantic segmentation
(Cityscapes-19), and the open-vocabulary YOLO-World (CLIP text) / YOLOE
(MobileCLIP text) families for ACloudViewer — **native C++ GGML**.

Each task family has its own panel in the plugin dialog (a grouped task
list on the left selects the panel on the right; Device / Threads are shared
global controls); the world / yoloe panels
additionally offer a class-list field and a text-encoder model selection
(CLIP ViT-B/32 for World, MobileCLIP2-B for YOLOE — the text tower is fixed
per detector family and cannot be mixed, per docs.ultralytics.com),
following the qSAM3 text-prompt interaction. The World tab also accepts the
`Multilingual CLIP Bridge` text tower (`mclip-labse-vitb32-q8_0.gguf`
default / `-f16.gguf`, a DistilBERT tower projected into the CLIP ViT-B/32
space): prompts in 100+ languages (including Chinese) reach the same
detection head unchanged. Bridged prompts score ~4x lower than
native-English ones, so selecting the bridge automatically sets the panel
confidence to 0.03 on every tower switch (measured on the party-hats scene:
ZH max 0.046 vs EN 0.186 — all detections at 0.03 hit the prompted
subjects) and restores 0.25 on a native tower. For pure-English prompts the
native CLIP tower scores ~3x higher on the same prompt (0.166 vs 0.053) —
the bridge hint calls this out while English text is entered, and CLIP-style
heads bind attributes weakly (short category nouns rank more reliably than
long phrases). Prompt-free (`-pf`) YOLOE
checkpoints disable the class list (they match against the built-in 4585
vocabulary); a leftover class list is dropped at run time and the backend
ignores `set_classes` for non-text models so the stored 4585-entry
class-name table always reaches the labels. The YOLOE tab also offers a
**Visual prompt** mode (official SAVPE): switch the prompt mode, draw one
example box per target, and the checkpoint's SAVPE encoder
derives the class embeddings (results labeled object0, object1, …).
Selecting the mode swaps a full-width drawing canvas in below the config
row (re-fits with the dialog) — drag the boxes there.
Visual prompts need a non-`-pf` YOLOE GGUF converted with savpe weights
(`yolo.savpe = 1`, regenerate via
`core/AICore/src/tasks/yolo/tools/convert_yoloe_savpe_gguf.py`; the loader rejects mismatched
weights) and take precedence over the class list when both are set. Because
the upstream `*-seg.pt` checkpoints report nc=80 numeric placeholder names
without `set_classes` (zero-embedding fallback), an empty YOLOE class list
is rejected at Run time with an actionable hint (enter classes, draw visual
prompts, or pick the `-pf` checkpoint of the same scale — the official
no-input path). Loading the official test image or video auto-fills the
open-vocabulary class list (e.g. `person, party hat` on party_hats.jpg), so
a zero-input Run demonstrates text prompting out of the box. Device parity
on real GGUFs is enforced by
`test_yolo_capi_parity` (CUDA and Vulkan: all task families PASS, including
YOLOE/World text-conditioned masks; bisect tool `test_yolo_world_optrace`
compares every user-op output across CPU/GPU devices). The savpe run path is
exercised by `test_yolo_capi_savpe` (model tier; skips without assets).

**User guide:** [docs/guides/plugins/qYOLO.md](../../../../docs/guides/plugins/qYOLO.md)

```
Image/Video → borrowed image view → AICore YOLO GGML → typed task result → annotated ccImage → DB tree
```

## Task gallery

One dialog, every YOLO task family — closed-set tasks plus the open-vocabulary
World / YOLOE panels. Every result lands as an annotated `ccImage` entity in
the DB tree with full per-detection metadata.

### Closed-set tasks

| Instance segmentation (mask tint + per-instance mask viewer) | Metric depth (turbo colormap + legend) |
|:---:|:---:|
| ![YOLO instance segmentation](images/yolo-seg.jpg) | ![YOLO metric depth](images/yolo-depth.jpg) |
| **Pose (COCO-17 keypoints)** | **Oriented boxes (DOTA-15)** |
| ![YOLO pose keypoints](images/yolo-pose.jpg) | ![YOLO oriented boxes](images/yolo-obb.jpg) |
| **Classification (ImageNet top-5)** | **Live (camera / video)** |
| ![YOLO classification](images/yolo-cls.jpg) | ![YOLO live video segmentation](images/yolo-video-seg.jpg) |
| **Tracking (multi-object, stable IDs across frames)** | **ReID (appearance embedding for track association)** |
| ![YOLO multi-object tracking](images/yolo-track.jpg) | ![YOLO ReID appearance embedding](images/yolo-reid.jpg) |

*Track assigns stable IDs across frames (all six official Ultralytics tracker modes supported). ReID encoder extracts appearance features for occlusion-aware re-association (used by deepocsort / botsort).*

### Open-vocabulary — YOLO-World (CLIP text)

| English prompt via the native CLIP tower | Chinese prompt via the Multilingual CLIP Bridge (100+ languages) |
|:---:|:---:|
| ![YOLO-World English prompt](images/yolo-world-english-prompt.jpg) | ![YOLO-World Chinese prompt](images/yolo-world-chinese-prompt.jpg) |

A multi-class prompt list (`person, bus, car`) detects every listed class in
one run:

![YOLO-World multi-class prompt](images/yolo-world-no-prompt.jpg)

### Open-vocabulary — YOLOE (MobileCLIP text / visual / prompt-free)

| Text prompt (`hats`) with the MobileCLIP2-B tower | Visual prompt (official SAVPE example boxes) |
|:---:|:---:|
| ![YOLOE text prompt](images/yoloe-text.jpg) | ![YOLOE visual prompt](images/yoloe-visual.jpg) |

The prompt-free `-pf` checkpoints need no input at all — they match against
the built-in 4585-class vocabulary (20 segments on the same scene):

![YOLOE prompt-free](images/yoloe-prompt-free.jpg)

## Build

```bash
cmake -DBUILD_GUI=ON \
  -DAICore_ENABLED=ON \
  -DPLUGIN_STANDARD_QYOLO=ON \
  ..
make -j4 QYOLO_PLUGIN
```

YOLO GGML sources live in `core/AICore/src/tasks/yolo/` (in-tree port of
ultralytics-ggml). Required backend integration is applied from
`3rdparty/ggml/patches/yolo_merged/` through the central patch manifest.

### Unit tests (pure helpers)

Typed-result conversion, row-stride image handling, palette, depth-name
detection, catalog mirror and turbo depth colorization (no GGUF model
required):

```bash
cmake -DBUILD_GUI=ON -DAICore_ENABLED=ON -DPLUGIN_STANDARD_QYOLO=ON \
  -DBUILD_UNIT_TESTS=ON ..
cmake --build build_app --target test_qyolo_helpers test_qyolo_tracker -j4
ctest -R "test_qyolo_(helpers|tracker)" --output-on-failure
```

`test_qyolo_tracker` exercises the multi-object tracker port directly
(official-YAML defaults, all six tracker backends, deterministic detection
replay, reset semantics, OBB angle pass-through — no GGUF model required).

## Models

See [models/MODEL_CARD.md](models/MODEL_CARD.md). Recommended default:

[`yolov8n-f16.gguf`](https://github.com/Asher-1/cloudViewer_downloads/releases/download/yolo_gguf_models/yolov8n-f16.gguf)

Seventy-two variants (detection, segmentation, metric depth, pose, OBB,
classify, semantic, plus the open-vocabulary World / YOLOE families and the
text towers — see [models/MODEL_CARD.md](models/MODEL_CARD.md) for the full
table), each in 3 quantizations (f32 / f16 / q8_0) — 215 models total — on
[cloudViewer_downloads yolo_gguf_models](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/yolo_gguf_models)
are listed in the model combos. The OBB and semantic families ship both the
640 canonical speed graphs and the checkpoint-native **1024 resolution**
rebuilds (`yolo26*-obb-1024` / `yolo26*-sem-1024`; the 1024 GGUFs carry
their input size in the model metadata, so no extra configuration is
needed). Each task tab shows only its own task's
models (the task is a property of the model, not a runtime switch); the
Live tab lists the closed-set real-time families (detection / segmentation /
depth / pose / OBB). Note for the YOLOE tab: the non-`-pf` checkpoints ship no stored
vocabulary, so a class list is required before Run (the `-pf` checkpoints
use the built-in vocabulary and need no class list; Run rejects an empty
class list with an actionable hint instead of switching models on its
own); the
**Visual prompt** mode (SAVPE example boxes) is the third no-text option —
see above.

## Detection Classes

All YOLO detection and segmentation models are pretrained on the **COCO
dataset** with **80 object classes** — identical to the official Ultralytics
YOLO releases. The class names are embedded in each GGUF model under the
`yolo.class_names` metadata key and are read at runtime (model metadata
default: `yolo.nc` = 80).

```
 0: person         1: bicycle        2: car            3: motorcycle
 4: airplane       5: bus            6: train          7: truck
 8: boat           9: traffic light  10: fire hydrant  11: stop sign
12: parking meter  13: bench         14: bird          15: cat
16: dog           17: horse         18: sheep         19: cow
20: elephant      21: bear          22: zebra         23: giraffe
24: backpack      25: umbrella      26: handbag       27: tie
28: suitcase      29: frisbee       30: skis          31: snowboard
32: sports ball   33: kite          34: baseball bat  35: baseball glove
36: skateboard    37: surfboard     38: tennis racket 39: bottle
40: wine glass    41: cup           42: fork          43: knife
44: spoon         45: bowl          46: banana        47: apple
48: sandwich      49: orange        50: broccoli      51: carrot
52: hot dog       53: pizza         54: donut         55: cake
56: chair         57: couch         58: potted plant  59: bed
60: dining table  61: toilet        62: tv            63: laptop
64: mouse         65: remote        66: keyboard      67: cell phone
68: microwave     69: oven          70: toaster       71: sink
72: refrigerator  73: book          74: clock         75: vase
76: scissors      77: teddy bear    78: hair drier    79: toothbrush
```

**Note:** The Metric Depth model (`yolo26n-depth`) does not produce detection
classes — it outputs a per-pixel absolute depth map in meters.

## Performance

Full benchmark charts (latency by backend, speed by dtype/model, segment
latency) are in [models/MODEL_CARD.md](models/MODEL_CARD.md).

Qualitatively:

- nano -> xlarge trades speed for recall; start with the nano variants and
  step up only when needed.
- Detector and ReID inference support CPU, CUDA and Vulkan where those
  backends are built. Association and native GMC run on the CPU. Speed depends
  on the model, frame, device and transfer costs; use a controlled comparison
  for the selected workload rather than a general speedup factor.
- f16 is the recommended quantization: half the f32 download with no
  measured recall loss.

Benchmark source: [ultralytics-ggml](https://github.com/Asher-1/ultralytics-ggml)
(commit `8c356b7a`).

## Usage

### Image tabs (Object Detection / Instance Segmentation / Metric Depth)

1. **Plugins -> YOLO Detect, Segment & Depth**
2. Pick the task tab — **Object detection**, **Instance segmentation** or
   **Metric depth**; each tab's model combo lists only that task's models
   (the task is a property of the model, not a runtime switch)
3. Select a variant (downloads on first Run if missing); detection/segment
   models take confidence / IoU / top-K, depth models hide the threshold row
4. Pick an image from disk or DB tree -> **Run** (or click **Try sample
   data** to load the task's default sample image from the shared
   `objects_detection_data` cache: `cat.jpg` for Classification,
   `aerial_airport.jpg` for Oriented Boxes, `000000087038.jpg` (people in
   dynamic poses) for Pose, `party_hats.jpg` (one differently colored party
   hat per person — text-prompt selectivity demo) for World / YOLOE,
   `000000397133.jpg` elsewhere)
5. An annotated ccImage is added to the DB tree: boxes + class/score labels
   for detection, a mask tint overlay for segmentation, a turbo colormap with
   a legend for depth

### Live (camera / video) tab

Play a video file or use the camera. The model combo lists the closed-set
real-time families (detection / segmentation / depth / pose / OBB — the
classify / semantic / world / yoloe models run in their dedicated task
tabs); the threshold row (Conf/IoU/Top-K) appears for detect/segment
models and hides automatically for depth models. Playback is display-paced: an
async worker infers on the latest decoded frame and the overlay (detection
boxes, segment masks, pose skeletons, rotated OBB rectangles, or the turbo
depth blend at 65% opacity) refreshes on
completion. The capture button pushes the current annotated frame into the DB
tree.

### Multi-object tracking (Live tab)

Enable **Track** on the Live tab to assign a stable id to every detection
across frames — supported by all six official Ultralytics tracker modes,
ported from `ultralytics/trackers` through ultralytics-ggml into the
shared AICore tracking implementation consumed by qYOLO, qAnyLabeling and
Python `TrackingSession`. `base/tracking_base` is only a plugin transport
adapter to the public `tracking_capi.h` ABI:

| Type | Notes |
|------|-------|
| `tracktrack` | default; occlusion-aware re-association with typed loose-NMS recovery rows from AICore |
| `bytetrack` | two-stage high/low score association |
| `botsort` | ByteTrack + camera-motion compensation (GMC) + appearance gating |
| `ocsort` | observation-centered SORT with velocity inertia |
| `deepocsort` | observation-centered association with optional caller-provided appearance features |
| `fasttrack` | occlusion-aware FAST tracker |

Defaults mirror the official `ultralytics/cfg/trackers/*.yaml` values and
can be tuned in the parameter area (high/low/new thresholds, lost-track
buffer, match threshold). **GMC** (global motion compensation, used by
botsort / deepocsort / tracktrack) runs native CPU `sparseOptFlow`, `orb`,
`sift` or `ecc`; `none` disables it. All methods are available without OpenCV.
The GMC combo is enabled only for tracker types that consume it. Invalid
configuration logs a one-time "Tracking disabled" reason. Video decoding
continues to use the host's optional OpenCV video I/O; tracking accepts already
decoded images independently. Tracking applies to detect / segment / pose / OBB
families; the track state resets automatically on source switch, seek,
loop and restart. Tracked frames are labeled `#<id> class score` in the
preview overlay and in the captured DB image.

#### Tracking backend boundaries

The same model-free `aicore_tracking_*` state machine serves plugins and
Python wheels without OpenCV. The caller selects the detector/ReID backend,
then supplies detections and optional embeddings to that state machine.
An explicit Live ReID GGUF loads on the worker with the detector's device
and thread settings; a load or embedding error fails the frame instead of
silently dropping appearance features. An empty ReID path selects detector
features before the current frame runs. `aicore_reid_context_device()` reports
the encoder's actual backend; a requested backend string alone is not evidence
that it ran there.
The wheel exposes the same information as the read-only `ReidSession.device`
property. Live results carry the explicit encoder's resolved device separately
from the detector device.

Hardware research (2026-12-09):

- [ggml backend configuration](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
  permits CPU, CUDA and Vulkan in the same build. Model/operator support and
  actual runtime selection still require task-specific checks.
- [NVIDIA DeepStream tracking](https://docs.nvidia.com/deepstream/text/DS_plugin_gst-nvtracker)
  also separates CPU association/state management from optional visual/ReID
  work on the GPU. Its NVIDIA deployment stack does not provide this project's
  portable CPU/CUDA/Vulkan inference contract.
- [NVIDIA Optical Flow SDK](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note/index.html)
  has CUDA and Vulkan interfaces to a dedicated NVIDIA flow engine. This is
  hardware-specific and has generation/API restrictions: NVOFA hardware starts
  with Turing (except TU117), and the Vulkan optical-flow interface does not
  support Turing GPUs. It is not a portable implementation of the original
  sparse flow/ORB/SIFT/ECC algorithms, for which this tracker retains a CPU
  path.
- [VK_NV_optical_flow](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_optical_flow.html)
  is a vendor device extension, not a universal Vulkan capability or CPU path.
- [LightGlue](https://github.com/cvg/LightGlue) matches local features between
  images. It can supply correspondences for a separately qualified GMC method,
  but cannot replace a multi-object tracker's state, association or the original
  GMC algorithms while retaining their numerical contract. The existing AICore
  port remains the owner for any future optional integration.

One AICore build can include CPU, CUDA and Vulkan backends; each inference
context resolves to one selected backend at a time, and CPU remains explicitly
selectable when an accelerator is unavailable or unsupported. The tracker
state/association and current GMC implementations remain CPU algorithms,
while detector and optional ReID model inference use the selected AICore
backend. Backend-specific correctness and end-to-end latency need separate
evidence; a GPU detector does not imply GPU execution of every stage.

Cross-backend ReID verification (2026-12-09) covers all 39 registered encoder
variants: 24 shared classifier-derived GGUFs and 15 native YOLO26 ReID GGUFs.
Each was compared with its pinned original PyTorch/ONNX pooled feature on the
same RGB crop; both repeats and context recreation were checked. CPU passes
40/40 selected rows including the model-free tracking state case (minimum
ReID cosine 0.9937866); CUDA and Vulkan each pass 39/39 ReID rows (minimum
cosines 0.9945822 and 0.9946309). Every selected ReID context reports the
requested backend. The same Linux AICore runtime enumerates CPU, CUDA and
Vulkan together on an RTX 3060 host. These are accuracy and backend-selection
results, not throughput claims or proof that association/GMC runs on the GPU.
Raw validation reports and probe JSON/NPZ files are retained under
`/tmp/opencode/tracking-hardware-20261209/{cpu,cuda,vulkan}/`.

The installed Linux `cloudviewer_cpu` wheel was built with AICore CUDA and
Vulkan runtime libraries enabled while `BUILD_CUDA_MODULE=OFF` kept the
Python/core binding CPU-only. In an isolated install with Python import paths
and `LD_LIBRARY_PATH` unset, `ReidSession` selected and ran on CPU, CUDA and
Vulkan, `TrackingSession` passed, and installed tracking/binding suites passed
123/123. The process loaded no OpenCV shared library. This validates sharing
the tracking/inference APIs in that wheel without an OpenCV runtime dependency;
it does not validate every detector/ReID/tracker composition or accelerate the
CPU association algorithm.

This self-contained multi-backend artifact is 694,994,685 bytes, versus
189,326,236 bytes for the retained CPU-only wheel. The validated build enabled
`AICore_BUNDLE_CUDA_RUNTIME=ON`; its wheel carries `libcublasLt.so.11` (574.6
MB uncompressed, 354.2 MB compressed), `libcublas.so.11`, and
`libggml-cuda.so`. That size is the cost of the bundled CUDA runtime/backend,
not OpenCV. The shared tracker remains usable by the smaller CPU-only wheel;
the combined artifact is a separate packaging choice for users who need both
GPU inference backends in one install.

## Headless / agent tracking (-YOLO_TRACK)

The plugin registers a `-SILENT` CLI command mirroring the upstream
`yolo-cli track` subcommand. Agents and automation must use the
`cli-anything-acloudviewer` harness; the JSON-RPC plugin exposes the same
entry as the `yolo.track` method. The following native command documents the
underlying application interface; obtain automation parameters from HELP
through the harness:

```bash
ACloudViewer -SILENT -NO_TIMESTAMP -YOLO_TRACK \
    MODEL yolo26n-f16.gguf \
    VIDEO input.mp4                     # or FRAMES_DIR frames/ (Qt decode) \
    TRACKER tracktrack                  # bytetrack|botsort|ocsort|deepocsort|fasttrack|tracktrack \
    GMC sparseOptFlow                   # sparseOptFlow|orb|sift|ecc|none (native, no OpenCV dependency) \
    CONF 0.1 IOU 0.7 MAX_DET 300        # CONF defaults to the upstream track-mode 0.1 \
    DEVICE auto THREADS 0 \
    TRACKS_JSON tracks.jsonl            # per-frame detections, dets_del and tracked rows
```

- Tasks: detect / segment / pose / obb (the task is a property of the
  model, exactly like the upstream track mode)
- `detections_del`: loose-NMS recovery rows for TrackTrack (upstream
  `compute_dets_del`, _LOOSE_NMS_IOU 0.95 / _LOOSE_NMS_DEDUP_IOU 0.97);
  always empty for end2end heads (no NMS to loosen) and box-only by
  design, in both the upstream and this port
- Frames of one source must share the first frame's size (same
  requirement as the upstream track pipeline)

## Outputs

- **DB tree**: `ccImage` named `YOLO_<model>_<source>_<device>` (detection/segmentation)
  or `YOLODepth_<model>_<source>_<device>` (metric depth), with metadata covering the
  per-detection class / score / box / mask, count, runtime, device and model
  filename; depth results additionally store the depth map size, the
  min / max / mean / p95 depth (meters) and the valid-pixel count under the
  `YOLO/` metadata namespace.

## References

- [ultralytics](https://github.com/ultralytics/ultralytics) (upstream PyTorch)
- [ultralytics-ggml](https://github.com/Asher-1/ultralytics-ggml) (upstream ggml)
