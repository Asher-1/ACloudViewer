# qAnyLabeling — Engineering Notes

Detailed implementation, parity, and validation state for the qAnyLabeling
plugin. The user-facing introduction lives in [README.md](README.md); the
upstream parity audit in [UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md)
and the model/workflow matrix in [MODEL_MATRIX.md](MODEL_MATRIX.md).

Implementation descriptions below do not establish complete upstream
acceptance. The [current open-scope index](UPSTREAM_PARITY_AUDIT.md#current-open-scope-index--2026-12-10)
separates each configuration's binding, numeric, workflow, visual, automation
and delivery evidence, including historical candidate results.

### Current continuation — 2026-12-11

The frozen upstream inventory remains 204 configurations and 91 registered
adapters. The current ledger records 185 configurations with declared
checkpoint matches, 187 with verified source-role bindings, seventeen with
unbound roles and zero fully accepted configurations. The YOLO11s car/bus OBB
checkpoint typo is resolved through the frozen model-zoo attachment and an
independent CPU source comparison. The YOLOv5s/MobileSAM configuration now
has a current-source composition receipt: the original ONNX pipeline and the
native result agree on five ordered labels and five masks at IoU 1.0 for one
COCO bus input, with Qt5 and Qt6 plugin workflows repeated three times each.
Other inputs, quantization variants, GPU composition, complete visual and
lifecycle parity, real services, native three-platform installation and host
upgrade remain open. Python wheel bindings, wheel tests and distribution are
owned by another workspace and are outside this workstream. See the
[current open-scope audit](UPSTREAM_PARITY_AUDIT.md#current-open-scope-index--2026-12-10)
and its linked source-comparison and resource-review receipts.

The rebuilt Qt5 `build_app` candidate passes all 176 registered qAnyLabeling
tests with no skips and all 36 recorded selected model/workflow comparisons.
The strict runner receipt remains `INCOMPLETE`: a separate AICore multi-view
source file received progress-log additions after the candidate build. The
plugin, AICore library and test binary hashes remained unchanged during the
gate, so the selected artifact verdict is PASS while exact latest-source
identity is not certified. This does not close original-model numeric rows,
all services, all 204 configurations or native host delivery. A later
slot-guarded Qt5 rerun rebuilt `QANYLABELING_PLUGIN` and `test_qyolo_tracker`,
then passed `test_qanylabeling_plugin` and `test_qyolo_tracker` serially (2/2,
zero skips; outer `paseo-heavy` exit 0). This verifies the cleaned translation
resources and shared tracker test on the current Qt5 build. It does not change
the earlier full-gate source-identity verdict or close the remaining parity
matrix. See the latest Qt5 follow-up receipt in
`/tmp/opencode/qany-qt5-full-20261211/qt5-followup/attempt-2/receipt.json`.

## Implementation

The current implementation supports local image/folder navigation, X-AnyLabeling
JSON sidecars, object/label lists, template-driven image-flag checking, checked
state, undo/redo,
current-image close (`Ctrl+W`), label-only Save As (`Ctrl+Shift+S`), and
confirmed label-file deletion (`Ctrl+Delete`),
cursor-anchored zoom, panning, object renaming/locking/visibility, canvas
Ctrl-click and list multi-selection, group/ungroup, rectangle/polygon union,
and creation
of polygon, rectangle, rotation, quadrilateral, circle, line, point, line
strip, and cuboid geometry. Rotation has a drag handle; rectangle corner edits
preserve right angles, and cuboid JSON includes the upstream `cuboid3d` depth
metadata. Rectangle and rotation creation hold Shift for a source-style square
constraint bounded to the image, release or press of Shift re-syncs the live
endpoint, and cuboid/rectangle/rotation drawing reports live width and height
in the status bar; line/line-strip drawing reports segment length (and the
line-strip total), circle drawing reports radius and circumference. The right
button pans while drawing a shape and only finishes the shape when released
without a drag. The main toolbar carries the source visualization toggles
(masks, texts, labels, scores, degrees, attributes, linking, groups) and the
exclusive display-mode group: color by label, color by instance, color by
group, and the binary-mask render (white shapes over black). The magic wand
selects a seed-connected color region and converts it
to a polygon. Brush editing supports Paint/Erase/Invert, target class
selection, Ctrl-held erase, `R` paint/erase switching, right-click exit,
one-pixel wheel radius steps, stroke undo/redo, commit, and Escape
cancellation. With
no selected instance, a non-empty target class creates a new polygon from the
first committed stroke. For semantic masks, painting a target class removes
overlapping pixels from other editable classes. Erasing restores class 0 only
when it is named `background`; otherwise it leaves pixels unassigned rather
than guessing a replacement class. Exact alpha masks
preserve holes and disconnected areas.
The View menu's Settings action (`Ctrl+0`) groups shortcuts, general behavior,
shape brush controls and canvas display controls. Brush radius and operation,
mask opacity, shape/mask/label visibility, and keep-previous behavior persist
between sessions. The shortcut table reflects the active Qt actions.
Unknown per-shape and top-level JSON fields are retained on save.

The plugin contributes one host action, **X-AnyLabeling Annotation**. Image,
video, point-cloud and AI tools remain modes inside the opened workspace, so
the host menu does not receive duplicate actions for each mode. The workspace
File, Upload and Export menus follow the source action order and use the
official qAnyLabeling icons.
One ACloudViewer-only annotation extension lives beside the source actions:
**AI Describe** (Edit menu and the toolbar additions section) runs the local
vision model of the public `llm` catalog (the recommended SmolVLM 500M Q8_0
row in the current catalog) on the current image through the shared
verified-download pipeline and stores the caption as the image-level
`description`, driving the same dirty/save flow as the RAM caption. With one
or more shapes selected the same action switches to the per-object pass:
each selected shape is cropped from the source-resolution view, captioned
by the local vision model ("AI Describe: running <model> (i/n)" progress),
and its caption lands in that shape's `description` (the same sink the OCR
recognition flow writes), so per-instance documentation is one click.
Selection behavior update (2026-12-11): AI Describe uses the catalog row
marked recommended even when another vision row is already downloaded. Its
model and projector still use the shared verified cache and download path.
The request runs on the LocalChatEngine worker thread; the toolbar action stays
disabled while the client is busy. `Upload > Image Flags` imports a UTF-8 text
template with one flag per line; the Flags dock is shown only after a template
is loaded, and checked values are persisted in the image sidecar.
**Use Test Data** (File menu, four entries) fills the requested annotation
mode with the official
X-AnyLabeling demo collection: the shared test-data repository
downloads and verifies `anylabeling_test_data.zip` (assembled from the
upstream demo assets by [scripts/build_test_data.py](scripts/build_test_data.py),
provenance pinned per file in the archive's `MANIFEST.txt` and in the common
validation manifest). **Image annotation modes** copies the bundle to
`cloudViewer_data/anylabeling_demo` so edits never touch the cache, and opens
`image_modes/` — one image plus a
ready-made sidecar per annotation mode (rectangle, polygon, rotation,
line/line-strip, point/pose, shape/image-level flags, tags, OCR, group IDs,
cuboid with shape descriptions, KIE linking, circle, quadrilateral) alongside
`formats/` import-export samples, PaddleOCR KIE/rec pages,
the LLVIP compare pair, the tracking video and the KITTI 3D cuboid sample.
**Point cloud (KITTI cuboids)** opens the point-cloud window on the bundled
KITTI frame, **Video tracking demo** loads the official clip into the SAM3
video tab, and **Compare view (infrared pair)** opens the visible half and
pairs it with the same-name infrared frame. The first fill downloads about
8.7 MB; afterwards every entry is offline. Delete
`cloudViewer_data/anylabeling_demo` to restore the pristine demo.
The Label Change Manager (`Alt+L`) can rename, remove, hide, or recolor a
category across an inclusive image range. Category color changes are stored in
the compatible `acloudviewer_color` shape extension as RGBA values. Existing
mask pixels change RGB only: per-pixel alpha, holes, and disconnected regions
remain intact. Files with no actual changes are not rewritten.
The image-tags strip below the canvas edits the ordered top-level `tags` array.
It is visible by default (upstream v4.2.1 behavior; `Ctrl+Shift+T` hides it).
It supports add (with the official `tag`, `tag1`, ... defaults), inline edit,
Escape cancel, focus-out commit, multi-select/delete, batch-delete mode with
selected-tag strike-through, copy-all, drag ordering, and `Ctrl+Shift+T`
visibility. Edits
enter the same atomic save flow as object annotations. Invalid, blank, and
duplicate values are normalized before they are written.
The File menu imports YOLO horizontal boxes, instance segments, oriented boxes,
YOLO Pose, VOC detection/segmentation, and DOTA oriented boxes from a label folder,
plus COCO detection/instance segmentation/keypoints from a JSON file. COCO
uncompressed and compressed RLE instance masks are decoded losslessly; native
exact masks are exported as RLE so holes and disconnected components survive a
round-trip.
Mask import reads RGB or grayscale PNG/JPG masks with the source JSON color map.
MOT tracking import/export uses frame numbers in image names and persistent
group IDs; export writes the source `gt.txt`, `det.txt`, and `seqinfo.ini` set.
MOTS polygon export writes `custom_gt.txt` and `seqinfo.ini`.
ODVG detection import/export reads JSONL records and writes `od.json` plus
`label_map.json`.
VLM-R1 OVD imports JSONL conversations with valid, fenced, `<answer>`-wrapped,
and common JSON5-style box answers and exports the same conversation structure
with an optional class filter and image prefix. Structurally invalid JSONL rows
remain errors so a damaged dataset is not silently accepted.
`Ctrl+4` opens a dedicated PaddleOCR document workspace with the upstream
1560×920 default window, 1200×760 minimum and 240-pixel sidebar. It supports
image/PDF upload to the official asynchronous PaddleOCR API, recent files,
favorites, search/status/type filtering, newest/oldest sorting, linked image
blocks, text corrections, JSON export and Markdown ZIP bundles with cropped
images and layout previews. The default service model is `PaddleOCR-VL-1.6`;
API settings and document records use `~/xanylabeling_data/paddleocr/`.
The saved custom API URL is used by subsequent submissions.
Local text annotation inference remains in the AICore-backed model picker.
Table blocks support inline source token/HTML/TSV editing, merged cells,
formatting, clipboard operations and undo/redo, with source light/dark toolbar
styles and viewport-limited height. Save/Cancel and stale-document guards keep
edits scoped to their source record.
Native PDF rendering, formula/rich-text editors and exact
window visuals are still open. ZIP export
requires locally available page images; its layout rendering is not a pixel
parity claim against the upstream Pillow renderer.

PPOCR Rec/KIE imports and exports the source tab-separated JSON annotation
records, preserving transcription, quadrilateral/polygon geometry, difficulty,
labels, group IDs, and KIE linking metadata. The native export intentionally
creates the source-compatible `crop_img` directory, perspective-corrected
recognition crops, `Label.txt`, and `rec_gt.txt` atomically. KIE keeps its
source annotation stream and linking metadata.
Imports validate the complete batch before replacing any existing image sidecars.
It exports a loaded image folder to YOLO horizontal boxes, instance
segments, or oriented boxes using the selected classes file, plus VOC detection,
VOC segmentation, DOTA oriented boxes, COCO detection/instance segmentation/
keypoints, and YOLO Pose using the source pose-classes YAML layout. Pose export
preserves group IDs, visibility flags, and missing-keypoint padding. RGB and
grayscale mask export reads the source JSON color map, applies label priorities,
and can include empty images or limit output to checked images.
Optional image
copying, skipping empty labels, and keeping out-of-bounds oriented boxes match
the source export workflow. Existing output folders are merged without deletion.

The model panel consumes the AICore DA3, DeepLSD, ALIKED, YOLO, RF-DETR, SAM,
RMBG, GKD, FaceDetect and LoMa catalogs for depth estimation, line and
local-keypoint proposals, detection,
instance and semantic segmentation, pose, oriented boxes, classification, and interactive
segmentation. It is a plain section embedded between the instruction bar and
the canvas — no dock chrome, floating, or title bar — and the left toolbar's
**Auto Labeling** action (`Ctrl+A`) toggles it. SAM point mode uses left-click
positive and right-click negative
prompts; box mode uses a drag rectangle. Full SAM 3 models also accept text
prompts in the model bar. Prompts remain transient, and SAM results are editable
polygons. The panel exposes each catalog quantization and available runtime
backend, uses the shared
downloader and each catalog's cache path, and reuses a worker-thread context.
Selecting one or more visible detection rectangles with no manual prompt runs
the same SAM3 box request once per rectangle and keeps each returned mask linked
to its source class and group.
DA3 depth results are written as sibling `x-anylabeling-depth` PNG files.
Nested AnyView Q8_0/Q4_K selections verify and load the separate metric GGUF.
Typed segmentation masks retain exact alpha pixels in native JSON; a largest
contour polygon remains available for polygon-only interchange. Pose becomes grouped boxes and
points; classification updates image-level flags. RF-DETR masks are generated
at model resolution and mapped to source-image coordinates. RMBG-2.0 alpha
mattes become editable foreground polygons.
YOLO26 semantic class maps become one editable exact mask per present class,
including class 0 and disconnected regions; each shape retains its numeric
`class_id`. These are category regions, not tracked object instances.
GKD accepts comma-separated keypoint names and an optional prompt box. Select
one or more existing rectangles to run top-down keypoint detection in their
ROIs; multiple selections use AICore's shared-prompt batch. Accepted points
keep the source rectangle's group ID and confidence score.
For 1-shot visual prompting, select visible point annotations on an example
image and press **Use selected points**. The support image and ordered points
remain available when browsing target images. Clear the text field for
visual-only inference, or provide one comma-separated name per support point
for multimodal inference; the same support also works with batch and multi-ROI
runs. Press **Clear visual support** to return to text-only prompting.
FaceDetect boxes and five landmarks share a group ID. Selecting a catalog
landmark model enables the paired dense mode: each face additionally emits
the 106 2D and 68 3D points as editable grouped point annotations, with the
3D depth stored in the point's `z` attribute. The detector and landmark files
are downloaded and verified through the shared AICore catalog/cache. YOLO-World and YOLOE
text models expose the published text-encoder quantizations alongside the main
weight quantization. YOLOE prompt-free checkpoints run without a text encoder.
YOLOE checkpoints that carry AICore SAVPE weights also accept one or more
selected visible rectangle annotations as image prompts. The plugin preserves
their source-image pixel bounds, skips the text encoder for that run, and
labels the returned masks as `object0`, `object1`, and so on. A checkpoint
without `yolo.savpe=1` is rejected with an explicit capability error.

RAM, RAM++ and Tag2Text appear in the model picker from the public AICore
catalog. Runs replace the sidecar's top-level `tags` array using the embedded
per-class thresholds; the generic confidence control is disabled. RAM Options
supports English/Chinese output, English delete-tags and keep-only lists. Delete
has priority over keep, and filtering happens before translation. Saved tags
are trimmed and deduplicated like upstream; unchanged tags preserve reviewed
state. Single-image and folder Auto Run preserve existing object shapes.
RAM/RAM++ selects the source OpenCV INTER_LINEAR preprocessing through the v2
public tagging request. The original API and qRAM retain official Pillow
bilinear/antialias preprocessing. Tag2Text additionally saves its caption as the
image description. Exact source ONNX checkpoint equality is not established.
YOLO-World's Object Descriptions selector composes the same RAM catalog with
integer, half-open detection crops. Tag Options also applies to these per-box
descriptions, including Chinese output and filtering; it does not replace the
image-level tags. The source's dedicated composite-model picker/configuration
and exact detector/RAM checkpoint pair remain separate parity items.

OCR uses the public AICore OCR implementation. The picker exposes published
PP-OCRv4 Chinese/English recognition and task-owned recipes for the exact source
Chinese PP-OCRv4, Japanese PP-OCRv3, PP-OCRv5 and PP-OCRv6
Tiny/Small/Medium detector/recognizer pairs. All six source recipes and the
shared direction classifier are published in the AICore catalog with download
URLs, SHA-256 digests and the shared `extract/ocr_models` cache. Missing files
still report the expected cache path. Conversion and source pins are documented
in [the OCR runtime guide](../../../../core/AICore/src/tasks/ocr/README.md).
This closes the old asset-publication finding only; original Paddle numerical
comparison, quantization and complete backend/workflow acceptance remain open.
**Text orientation** is on by default, as upstream: 0/180-degree classification
runs after perspective cropping, rotates only above confidence 0.9, and also
applies to Skip Detection. Turning it off retains recognition without a classifier.
Recipes own the source DB thresholds, candidate limits and batch defaults.
Layout is explicitly off by default; choose a published CDLA layout model to add
regions with their real class labels and reading order. Detection results
replace the current shapes. Skip Detection is the upstream checkable toggle:
it changes its On/Off label and active color without starting inference; the
ordinary Run button uses every existing supported visible, unlocked rectangle,
rotation or polygon as an OCR region while the toggle is on for the upstream
PP-OCRv4/v5/v6 families. Other presets, including Japanese PP-OCRv3, retain
normal detection even if the toggle remains on. The plugin keeps locked and
hidden shapes unchanged, and recognition preserves eligible regions' geometry
and metadata with autosave and undo/redo. The shared OCR task applies
the source integer/minimum-area normalization and reading order; border-crossing
crops use replicated pixels, and results retain input ownership. Turning the
toggle off restores ordinary text detection. The new toggle GUI path has a
focused Qt5 CPU real-model check; existing OCR backend gates remain separate,
and v5/v6 GUI behavior still needs explicit verification. PP-OCR KIE annotation
import/export preserves entity labels, directed links, integer-truncated points
and explicit null group IDs. This matches the source annotation workflow;
automatic SER/RE inference is not an active source model and remains reserved
in AICore. All six active source OCR presets have local F32 recipes; new-model
publication/quantization, complete window visuals and dataset accuracy gates
remain open.

Save Visualization Video exports the folder's image annotations to MP4 with
source defaults: 25 FPS (1..120), explicit shape-type selection, five overlay
options and Skip Empty Files off. The default destination is
`../visualizations/<folder>_visualization.mp4`, relative to the first frame's
folder. It streams frames with bounded memory and
preserves an existing destination if cancelled or failed. All frames must have
the same size; MP4 encoding requires even width and height. The action is
available when OpenCV video support or the existing FFmpeg executable can
encode MP4. Builds without OpenCV stream RGB rows to FFmpeg and keep the same
temporary-file and cancellation behavior; a focused test compiles this encoder
path without linking video_base.

RelateAnything appears as the `relsgg-*` families. Objects come from either of
two sources. With two or more rectangles selected they are the relation objects
and no detector runs. Otherwise the official detector stage of
RelateAnything-GGML runs. The detector is chosen in the Options popup from the
same catalog as the standalone plugin (YOLOE prompt-free, YOLOE, YOLO-World,
YOLO segment, RF-DETR, YOLO detect; F16 and Q8_0 rows). The default is the
official YOLOE prompt-free segmenter; YOLO-World and YOLOE with a class list
bake the official 497 object names through their text encoder, and each
family keeps its official confidence (prompt-free 0.25, YOLO-World 0.15).
Missing detector files are downloaded and verified on the first run. The stage
keeps the best objects after the official class-agnostic
dedupe at IoU 0.7 and the near-full-frame filter, and adds them to the canvas as
ordinary rectangles. Those rectangles are real annotations: they are saved with
the sidecar like any other, and a re-run does not remove them.
The **Options...** button (shown for RelateAnything only) opens a popup with the
two official operating points (video reel: floors 0.45 / 0.42, 8 edges of which
3 spatial, two-graph decode; image demo: one graph, floor 0.5, 10 edges), every
threshold, the detector confidence / NMS IoU / largest-object fraction /
maximum objects, and a predicate vocabulary (official video list, official
image-demo list, the model's full list, or custom text). Custom predicates are
encoded by the relation model's own text student and CLIP tokenizer, so no
retraining is needed; they must already be in the model cache. Editing a number
switches the operating point to Custom. The choices persist between sessions.
Edges use the calibrated score and the shared selection logic of the standalone
plugin (`RelateAnythingDecode.h`). They are drawn as a transient overlay of
curved arrows with predicate chips and listed in the Relation Filter panel
(type, minimum score, text search, CSV export; clicking a row highlights the
edge and selects its subject). The overlay refers to shape indices, so it is
cleared on any shape edit or image change and is never written to the sidecar;
the detector-stage rectangles themselves are saved. Relation Filter rows export
to CSV atomically, with RFC 4180 quoting and a leading apostrophe on cells that
start with `=`, `+`, `-` or `@`. RelateAnything is refused in Auto Run with a
message (the official demos are single-image, video or camera), and the
text-student and tokenizer assets are not listed as models. Video smoothing
stays in the standalone qRelateAnything plugin. `test_qanylabeling_run_path`
drives RAM, the selected-rectangle flow, the detector stage (YOLOE, RF-DETR
and YOLO-World choices) and custom predicates through the real Run button with cached models (skipped when the
models are absent).

The **SAM3 video tracking** action reuses the qSAM3 AICore tracker and shared
video frame reader. It supports text, box, positive/negative point prompts,
model quantization/device/backend selection (the standalone qAnyLabeling
window exposes its own device/backend row), playback, step/seek/reset,
per-instance masks and track IDs, timeline review, refinement, and DB export.
`Track and export video...` runs the consumer-driven tracker from the current
frame through the end and writes one PNG mask per instance plus an atomic
`manifest.json` containing frame numbers, IDs, scores and boxes. Cancelled or
failed runs retain completed frames and are marked `complete:false`. When
exporting from a later frame, the range dialog can export only the remaining
frames or reset the tracker to frame 0. Reset clears manual instance prompts;
add them on the first frame and start export again for a full clip. The manifest's
`complete` field covers the selected start frame through the end; `full_video`
is true only when the entire clip was exported from frame 0. Each mask filename
also contains a detection index so repeated instance IDs cannot overwrite data.
The Import menu accepts this `manifest.json` format and converts every archived
frame into the normal image sidecar format. Stable instance IDs become
`group_id` values, the PNG mask is retained as an exact editable mask (including
holes), and an external outline is generated for polygon tools and MOTS export.
**Open SAM3 archive workspace** extracts the archived source video into an
ordered frame folder beside the archive and opens the resulting editable image
workspace. It checks source path when still available, the source SHA-256 in
new archives, video frame count and dimensions, archived masks, and every decoded frame. Frames and sidecars are
published together only after successful extraction; masks are converted and
written one frame at a time, and cancellation removes the temporary work. A
moved source video can be selected when its old path is no longer available.
Older manifests without `source_sha256` remain readable, while new manifests
reject a same-size, same-frame-count video with different content.
An archive with no detected instances still opens all source frames for manual
labeling; importing it into an existing image folder reports that there are no
instance masks to add.
The separate **SAM3 tracking archive** import adds annotations to an already
extracted folder. That folder must contain every video frame in order from
frame 0, at the archive's dimensions. Partial archives map their recorded
frame indices into that list. The importer checks dimensions and mask paths
before writing sidecars.
The Video Classifier opens the official `video_classification` sidecar format
through the shared video playback component. It supports label colors, a
background-decoded thumbnail timeline, range creation, frame-snapped segment
move and boundary handles, overlap
prevention, segment time and description editing, label settings with UTF-8
text import, playback controls and atomic save. The image and video workflows
refuse to overwrite each other's same-name JSON sidecars. A selected segment
can be exported as an AVI/MP4 clip or sequential JPEG frames using its
frame-snapped start and end times; cancellation leaves no partial output.
The Dataset action exports every labeled segment from the current editor state
into per-label `videos/` MP4 clips and/or `rawframes/` JPEG sequences. It
supports raw-frame FPS selection, `label_map.txt`, `metadata.json`, and an
optional ZIP archive. The exporter validates normalized label and segment
names before writing, accepts Unicode labels, and publishes the dataset only
after all segment outputs and the ZIP are complete. One settings dialog
configures the output and formats. Clips use FFmpeg stream copy by default for
fast keyframe-aligned cuts. Frame-accurate re-encoding uses the source
`libx264`, `veryfast`, CRF 23 settings when FFmpeg is available. OpenCV remains
the fallback for either failed FFmpeg path; metadata records the requested
mode and separate fallback counts.

The **Point cloud annotation** action opens a native Qt/OpenGL point-cloud
workspace. It reads source `.bin` XYZI and ASCII/binary PLY files, discovers
adjacent or `labels/` `.label` files, and writes source-compatible little-endian
32-bit label streams atomically. The low 16 bits store semantic class IDs and
the high 16 bits store instance IDs. The workspace has orbit/pan/zoom,
top/front/side views, semantic/intensity/RGB/instance coloring, point and brush
size controls, polygon and through-selection, semantic/instance assignment,
frame navigation, and undo/redo. Class and instance visibility lists filter the
rendered points without changing labels. Version-1 source class definition JSON
files can be loaded and saved, including semantic names and `#RRGGBB` colors.
Classes can also be created, edited, and removed; removing a class clears its
current-frame semantic and instance labels through the document undo history.

Validated locally with offscreen Qt canvas/plugin/mask-contour tests and a real
image/JSON sidecar round-trip. Two consecutive YOLO `yolo26n-q8_0` detections
passed on CPU, CUDA, and Vulkan. Additional two-forward checks passed for
`yolov8n-seg-q8_0` on CPU/CUDA with `bus.jpg`, `yolo26s-pose-q8_0` on CPU/CUDA
with `bus.jpg`, `yolo26n-obb-f16` on CUDA/Vulkan with `aerial_airport.jpg`,
and `yolo26n-cls-f32` on CUDA/Vulkan with `bus.jpg`. RF-DETR Nano Q8 detection
passed two forwards on CPU/CUDA; Seg-Small Q8 segmentation passed two on CUDA,
both with `bus.jpg`. SAM 2.1 Tiny Q4 point, box, and mixed positive/negative
prompts each passed two forwards on CUDA with `bus.jpg`; point prompts also
passed on CPU and Vulkan. SAM 3 Q8 text prompt passed two forwards on CUDA.
GKD Q4_K returned editable points twice on CPU; FaceDetect buffalo_sc returned
six face groups twice on CPU. YOLO-World Q8_0 with CLIP F16, YOLOE prompt-free
Q8_0, and YOLOE text F16 with MobileCLIP F32 each passed two CUDA forwards.
The real `yoloe-26n-seg-q8_0.gguf` SAVPE checkpoint also returned one editable
visual-prompt mask on two CPU forwards using the `bus.jpg` fixture.
DA3 Base Q4_K depth returned a valid depth image on two CPU forwards using
`SampleRedwoodRGBDImages/color/00000.jpg`; SAM3 Visual Q4_0 returned an
editable instance mask on two CPU box-prompt forwards using `cats_on_sofa.jpg`.
The optional `SAM3PrecisionContract.TrackDistinctVideoFrames` real-video test
passes the first three distinct frames on CPU with a SAM3 Visual Q4_0
checkpoint: the prompted instance keeps its ID and produces non-empty masks on
both later frames. Full-clip mode processes and archives every decoded frame,
including legitimate occlusion/lost-association frames, and checks monotonic
tracker advancement. After adding or refining
an instance, the video worker replays the conditioning frame before advancing
the decoder, matching the AICore tracker frame-index contract. Run the test
with `AICORE_SAM3_TEST_VIDEO=<clip>` and `AICORE_SAM3_TEST_MODEL=<gguf>` set
on `build_app/bin/test_sam3_contract`.
The LoMa bridge automatically uses the shared pinned Sacre-Coeur image pair in
`test_qanylabeling_loma_bridge`; missing/corrupt fixtures or F16 models fail the
test. CPU/CUDA/Vulkan return 578/581/578 reviewed correspondences on this host.
Use `QANY_LOMA_BACKEND=cpu|cuda|vulkan` to select the test backend;
`QANY_LOMA_IMAGE_A/B` optionally override the images, and
`QANY_LOMA_TEST_STALE=1` also tests replacing an image during inference.
Input/model changes invalidate old matches before they can be accepted. This
The paired-image bridge now runs ALIKED proposals through the separate
LightGlue matcher as well as LoMa. CPU/CUDA/Vulkan bridge tests cover the
shared pair and stale-input invalidation; SIFT is intentionally not exposed as
an alternate upstream backend.
The 250-frame CUDA video contract completes
with monotonic frame advancement and 248 non-empty tracked frames. CPU full
clip execution exceeded the 30-minute test budget, so it is recorded as a
performance limitation rather than a pass. The repository CUDA catalog report
and the retained CPU/Vulkan per-row probes are integration evidence; the
expanded cross-backend model matrix remains a release gate and must be
resumed to produce a complete report before release.

For a repeatable real-model smoke probe, build `test_qanylabeling_inference`
and pass explicit paths:
`build_app/bin/plugin_test/test_qanylabeling_inference MODEL IMAGE [DEVICE] [TASK] [PROMPT_OR_TEXT_MODEL]`.
The probe performs two forwards and validates typed geometry, group ownership,
backend selection, and prompt generations. It is intentionally a manual probe
because it requires a downloaded checkpoint and fixture image.

The annotation workspace includes a native Navigator dock and Compare View
(File menu) with shared canvas transforms and same-size reference-image
matching. The View menu follows the source order: Navigator, Image Tags,
Fill Drawing Polygon, Loop Through/Select Labels, Zoom In/Out/Original Size,
Keep Previous Scale/Brightness/Contrast, mutually exclusive Fit Window/Fit
Width (kept enabled only while an image is loaded), and the show/hide
visibility group. `Keep Previous Scale` reuses the previous zoom when loading
the next image. Image-dependent commands (save, navigation, Delete File,
Mark as Checked, Auto Run, zoom and fit actions) start disabled and follow the
image, file-list, sidecar and model-panel lifecycle. The Edit menu includes
persistent digit-key mappings for drawing mode
and label, with a canvas-scoped 0-9 shortcut. Source-compatible `Auto Run`
(`Ctrl+B`) opens an inclusive image-range
dialog and cancellable progress view for supported catalog models; each image
is replaced and saved atomically before the next inference reuses the worker
context. Image files can be removed with the source-compatible
`Ctrl+Shift+Delete` action; the image and its sidecar are moved to a sibling
`_delete_` directory after confirmation. The Shape Manager (`Alt+S`) batches
annotation deletion, image moves, removal of matching shapes and addition of
selected shapes over an inclusive range. It honors the output directory,
preserves locked shapes during removal, rejects out-of-bounds additions and
avoids duplicates. Batch image moves use the parent folder's `_delete_`
directory, as upstream does; existing destination files are preserved and
reported as errors. Complete OCR visuals, advanced VQA/chatbot workflows,
training and additional source-specific formats remain open.
Point-cloud cuboid geometry, sidecars, orthographic views and detection-mode
controls are implemented and tested. Top/Side/Front editors match the source
handle hit order and hover cursors, Shift rotation in 15-degree steps, final
release position and initiating-button ownership. Leaving the view, moving
outside it or losing that button commits the last valid edit once. A source
comparison executes the upstream gesture methods for 87 cases; cross-view
edit previews update the main GL view, other side views and camera without
changing the document until release. Escape restores the original geometry.
Full orthographic visuals remain open. The standalone `PointCloudCamera` utility
parses the upstream calibration schema, projects points with depth sorting, and
clips cuboid edges for `none`/`opencv5` distortion; its KITTI fixture comparison
has a maximum coordinate delta of `1.14e-13` over three synthetic/KITTI cases
with 1,018 cuboid segments, and identical depth-palette RGB values. The
point-cloud window supports multiple camera sources, configuration validation,
hover navigation arrows, basename frame matching and point/cuboid toggles.
The camera image floats at the upper right, with a lower-left resize handle,
cursor-anchored wheel zoom, hand drag and double-click fit. Manual zoom/pan
survives label/cuboid edits; four decoded images are retained in an LRU cache.
Its settings menu persists depth/point-cloud color, point size and opacity, with
independent resets and a depth-percentile legend. Point-cloud colors follow the
main view's semantic, intensity, RGB or instance mode, including hidden instances.
The camera also projects the live creation preview and removes it on cancel.
Fifteen source-camera scene comparisons match every pixel across image scales,
point styles, opacity, selected/occluded cuboids, creation and edit previews; window
chrome and fonts are outside this comparison. The core `PointCloudDatasetExporter` writes the
upstream Datumaro, KITTI Raw and Sly Point Cloud ZIP contracts, including PCD
payloads, cuboid metadata and Sly key maps, and is covered by cancellation and
ZIP-integrity regression. `PointCloudDatasetImporter` safely parses those three
archive contracts, validates frame/class/cuboid records and supports
cancellation. Its prepare/apply API uniquely matches frames, merges classes
while reserving IDs used by existing cuboids, previews sidecar/config changes
and applies them with staged writes and rollback. It preserves segmentation
configuration and rejects changes made after the preview; cancelled/failed
exports preserve the previous ZIP. The actual upstream modules validate five
archive cases and the JSON import plan. All three dataset dialogs now apply
those transactions to the live window, reject stale/reentrant workspace edits,
and preserve unsaved segmentation. Detection/segmentation class tables are
separate, including grouped version-1 save/load and legacy migration. Import
applies annotations to the open local sequence, following upstream; archive
PCD decoding is not required by that contract. The main camera follows the
upstream Z-up basis, default perspective and scale limits, with orthographic
switching, pan/orbit/zoom, cuboid focus and oriented ray-box selection.
Main-view creation previews the nearest visible point along the upstream
one-metre ray cylinder; double-click commits a one-metre cuboid and Esc cancels.
GPU surface selection reads an RGBA8 point-owner buffer with depth, preserving
occlusion, equal-depth ties and point footprints. Brush strokes cover the full
segment between mouse events; Through includes hidden layers. Camera
configuration has a debounced source preview with an eight-thumbnail cache.
Renderer tile caching now reuses a 16-pixel projection index across brush
events, while the GPU owner/depth path remains the source of visible-pixel
truth. The source loads complete frames asynchronously; chunked streaming is
an optional optimization. Focus animation is implemented; exact side-view/handle/dialog
visuals and complete screenshot/gesture parity remain open.
See the "Source models with no matching AICore catalog" map in
[MODEL_MATRIX.md](MODEL_MATRIX.md) for absent AICore models, and the
"Open parity gap ledger" in [UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md)
for still-pending supported workflows. The pose config reader currently
accepts the source example's indented schema but not every valid YAML construct.
Image cuboid editing includes the source front-corner and edge-center resize
controls, visible rear-endpoint height controls, rear-center depth control,
and left/right/back face drags. It preserves the front/back vertex order,
minimum dimensions, locked state, undo/redo and `cuboid3d` metadata; controls
and whole cuboids can move outside the image. The canvas and visualization
export draw separate front/back faces with dashed rear edges and an orientation
edge. The canvas now has the source-style bottom-left Canvas Display
panel with collapsible Opacity, Brightness and Contrast controls. Brightness and
contrast rebuild a display-only cache (including the source 16-bit grayscale
formula); opacity applies to masks and geometry while labels remain readable.
The original image, prompts, masks and sidecars are not modified by these
controls. The magic wand uses a local CIELAB conversion and the largest
connected external contour; exact source-region parity and full theme/menu
fixture parity remain open. Performance relative to X-AnyLabeling has not been
measured.

The catalog-to-workflow and validation state is summarized in
[MODEL_MATRIX.md](MODEL_MATRIX.md); the runtime AICore catalog remains the
single source of truth for the selectable model files.

The 2026-10-16 follow-up uses local X-AnyLabeling-GGML v4.1.3
(`745f6c355f94cddb06f6965b3a4118f82033e935`) for interaction comparison.
Run `test_qanylabeling_cuboid` for the focused mouse/geometry regression and
`test_qanylabeling_plugin` for the real-window save/undo/redo workflow. To
compare geometry with the actual upstream Python methods, use its Python
environment (including PyQt6) from the ACloudViewer repository root:

```bash
python plugins/core/Standard/qAnyLabeling/tests/compare_cuboid_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_cuboid \
  --output build_app/Testing/qanylabeling-cuboid-upstream.json
```

The script checks the deterministic image-cuboid scenarios, including both
depth directions, rotated faces, non-uniform back offsets, degenerate edges
and size limits. Generated references stay in the build tree and include the
upstream revision and Python source SHA-256 values. The point-cloud cuboid
probe is a separate `compare_pointcloud_cuboid_upstream.py` check; its core
geometry and window workflow are landed. Compare the calibration/projection
core against the upstream KITTI fixture with:

```bash
python plugins/core/Standard/qAnyLabeling/tests/compare_pointcloud_camera_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_pointcloud_camera \
  --output build_app/Testing/qanylabeling-pointcloud-camera-upstream.json
```

The real-window regression covers dataset dialogs, confirmation/cancellation,
class migration, segmentation preservation, multi-camera configuration and
overlay pixels, GPU surface selection and main-view cuboid creation/cancel.
With PyQt6 and NumPy available in the reference Python environment, compare
camera scene pixels using the executed source widgets and overlay/color methods:

```bash
QT_QPA_PLATFORM=offscreen python plugins/core/Standard/qAnyLabeling/tests/compare_pointcloud_camera_render_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_pointcloud_ui \
  --output build_app/Testing/qanylabeling-camera-render-upstream.json
QT_QPA_PLATFORM=offscreen python plugins/core/Standard/qAnyLabeling/tests/compare_pointcloud_gestures_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_pointcloud_ui \
  --output build_app/Testing/qanylabeling-cuboid-gestures-upstream.json
```

The second comparison dispatches real Qt events to all three orthographic
editors and executes the source event handlers in a fixed-camera shell. It
compares box geometry, commit counts and cursors over 87 cases, including
positive/negative half-step rotation snapping. Both reports record the probe,
comparison script and executed source fingerprints.

The view comparison includes 18,216 creation-ray queries (maximum center delta
`7.11e-15`) and 5,208 oriented ray-box queries. Remaining renderer/streaming and complete visual/interaction
parity stay tracked in the "Open parity gap ledger" of
[UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md). Run the view-math comparison with
`compare_pointcloud_view_upstream.py` using the same `--upstream`, `--probe`
and `--output` arguments as the camera comparison above. The core archive and
atomic sidecar/config transaction probes can be run with:

```bash
build_app/bin/plugin_test/test_qanylabeling_pointcloud_dataset
build_app/bin/plugin_test/test_qanylabeling_pointcloud_dataset_importer
python plugins/core/Standard/qAnyLabeling/tests/compare_pointcloud_dataset_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_pointcloud_dataset_importer \
  --output build_app/Testing/qanylabeling-pointcloud-dataset-upstream.json
```

Opening or dropping annotation JSON now resolves relative/absolute image paths,
the local basename fallback and embedded-image precedence using the upstream
label-file rules. Image-first loading explicitly overrides stale `imagePath`.
Decoding finishes before replacing the active document, and saves retain the
opened JSON identity and write image paths relative to the destination JSON.
The default file-list checkbox setting is false, matching upstream.

The controlled point-cloud GL geometry comparison has exact framebuffer parity
in six Top/Front/Side/perspective cases; full-window screenshot and streaming
parity remain open.

The orthographic cuboid views now share the main viewport's filtered point
indices and active semantic/instance/RGB/intensity point colors. Point size
uses the upstream device-pixel rule. The depth-crop action is enabled by
default, applies to Side/Front with the 0.1 m margin, and is bypassed for Top
and cuboid creation. Each view has a hover expand/restore button; expansion
fills the center viewport area by hiding the perspective view, and restoration
returns the three-view splitter to its saved sizes. `test_qanylabeling_pointcloud_ui`
regresses rendered point masks, color/size pixels and real window controls.
Handle-icon, panel/dialog and full-window visual parity remain open.

Two additional comparisons execute the actual upstream Python methods:

```bash
python plugins/core/Standard/qAnyLabeling/tests/compare_document_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_document \
  --output build_app/Testing/qanylabeling-document-upstream.json
python plugins/core/Standard/qAnyLabeling/tests/compare_shape_batch_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_shape_batch \
  --output build_app/Testing/qanylabeling-shape-batch-upstream.json
```

Each checks eight cases and records the upstream commit and source hashes.
The batch comparison covers all four operations with default and alternate
output directories. Run the plugin regressions with
`ctest --test-dir build_app -R '^test_qanylabeling_' --output-on-failure`;
the model-asset corpus probe in that selection skips under a bare ctest, so
export `CLOUDVIEWER_TEST_RUN_HEAVY=1` to include it.

The 2026-10-17 default/interaction comparison uses the same v4.1.3 revision.
`AnnotationDefaults.inc` records the source configuration and its SHA-256;
`AnnotationConfig.h` supplies those defaults to controls and canvas settings.
Saved user preferences continue to override defaults. `move_mode` selects the
label popup's cursor/screen-center position. The main model picker reads its
confidence and IoU defaults through the public AICore catalogs. IoU changes
reach the existing worker/context, including the valid endpoints 0 and 1.

Run the cold-start controls and real upstream drawing comparisons using the
upstream Python environment with PyQt6, PyYAML, NumPy and Pillow installed:

```bash
python plugins/core/Standard/qAnyLabeling/tests/compare_config_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_config \
  --plugin build_app/bin/plugins/libQANYLABELING_PLUGIN.so \
  --output build_app/Testing/qanylabeling-config-upstream.json
python plugins/core/Standard/qAnyLabeling/tests/compare_render_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/probe_qanylabeling_render \
  --output build_app/Testing/qanylabeling-render-upstream
```

The current control comparison covers 80 shortcut groups, 35 exact model
threshold defaults, 13 checkable actions and five docks. The rendering probe
checks 768 palette indices and the original 36 rectangle/polygon/circle/line/point/rotation
scenarios, including labels, scores, descriptions, attributes, difficult
annotations and mask visibility. Its 18 geometry-only cases require exact
pixels. Text cases permit one-pixel Qt 5/6 font-metric differences, with both
whole-image and cropped error gates; reports retain reference, C++ and diff
images. These checks do not establish full-window/theme or all-state parity.

2026-10-28: on top of the original 36 cases and the original tolerances, eight
anchor, edge, display-toggle, prompt and multi-label-order regressions were
added; the real Qt5.10.1/Qt5.15.2/Qt6.5.3 runs each pass 44/44. Canvas export
and interaction share the merged-caption, edge-avoidance and leader drawing
rules. The comparator still pins 96 DPI; the test probe explicitly sets the
shared AA_Use96Dpi so fonts under older Qt offscreen follow that protocol too,
and production fonts are unchanged. The report adds native Qt/font metrics, the
reference Qt version and the probe SHA. The original RED, the intermediate DPI
failure and the GREEN receipts remain in the git history of the retired
`OCR_RELEASE_GATES.md` ledger; after the rebuild the config
comparison still FAILs, and the review tri-state, the new canvas modes and all
window/native-platform acceptance remain open.

Image Classifier (`Ctrl+3`) now edits the active document's image flags. It
supports MultiClass/MultiLabel, category search/editing, A/D navigation,
Ctrl+A/Ctrl+D navigation to unclassified images, numeric category shortcuts,
statistics and class-directory export. AI Assistant and AutoRun use the shared
Chat/VQA service configuration for arbitrary user-category VLM classification,
with the source MultiClass/MultiLabel prompt and editable instructions. Local
model > Run/AutoRun retains the AICore classification catalog and shared
worker/download/batch flow for trained categories. Both paths preserve object
geometry and unrelated metadata. Closing, canceling or changing the source
image invalidates pending results; malformed batch sidecars are reported and
preserved.
`test_qanylabeling_plugin` exercises manual flag changes/navigation/export;
`test_qanylabeling_classifier_run_path` exercises the real YOLO26n q8 model,
1000 categories, two-image batch, metadata preservation and stale-result
rejection. The model and image fixtures come from the shared cache.

The initial RAM/OCR consumer checkpoint (2026-10-17) reused the merged OCR
runtime. Its selected full-quantization scenarios passed on CPU, CUDA and Vulkan:
15 published-weight OCR rows per backend (12 catalog models) and 15 tagging rows per backend
(nine official-preprocess models plus six RAM/RAM++ OpenCV-preprocess rows).
These use the developer profile, two process repeats, one warmup and two
measured forwards. They do not establish release performance, the separate RAM
dataset/caption matrix, or equality to X-AnyLabeling's original ONNX weights.

```bash
python plugins/core/Standard/qAnyLabeling/tests/compare_tagging_upstream.py \
  --upstream /path/to/X-AnyLabeling-GGML \
  --probe build_app/bin/plugin_test/test_qanylabeling_tagging \
  --output build_app/Testing/qanylabeling-tagging-upstream.json
AICORE_TEST_RAM_UPSTREAM=/path/to/recognize-anything-ggml \
python benchmarks/aicore/gates/validate_all.py --build build_app \
  --tasks tagging --scenarios ram-upstream-demo1,ram-anylabeling-preprocess \
  --full --backend cpu --threads 4 \
  --reference anylabeling=/path/to/X-AnyLabeling-GGML \
  --output build_app/Testing/qanylabeling-tagging-full-cpu.json
python benchmarks/aicore/gates/validate_all.py --build build_app \
  --tasks ocr --full --backend cpu --threads 4 \
  --reference xanylabeling=/path/to/X-AnyLabeling-GGML \
  --output build_app/Testing/qanylabeling-ocr-core-full-cpu.json
ctest --test-dir build_app -R '^test_qanylabeling_' --output-on-failure
```

Repeat the two model commands with `--backend cuda` and `--backend vulkan`
and distinct output names. The actual-window OCR test also accepts
`test_qanylabeling_run_path <absolute-plugin-path> --ocr <backend>`; the
YOLO-World/RAM workflow accepts `--tagged <backend>`. These verify autosave,
replacement (including empty results), metadata, undo/redo and stale results.
The local PULC person/vehicle F32 recipes reach the same worker through the
public attribute ABI. `ANYLABEL_INFER TASK attribute` keeps the existing
`anylabel` command identity and the shared HELP/RESULT_JSON schema;
`LIST_MODELS 1` lists the owning public recipes' local file names, cache paths
and cache state. These recipes have no download URL and no published GGUF
digest; a missing file fails explicitly even with `DOWNLOAD 1`. The default
local model is person; `MODEL pulc-vehicle-f32.gguf` switches to vehicle and the
complete attributes are written to a full-image rectangle rather than as
classification flags. `CONFIDENCE` does not change the task's built-in attribute
thresholds.

Publication update (2026-12-11): the preceding local-only limitation is
superseded by the owning attribute catalog's published F32 URLs and GGUF
SHA-256 values. GUI selection and `ANYLABEL_INFER` now project those public
fields, including a size check before reading the ABI's appended fields.
Missing published weights use the shared verified downloader with `DOWNLOAD 1`;
`DOWNLOAD 0` fails without creating a cache entry. The batch gate checks both
cold downloads against the existing original-model file digests. The current
Qt5 rebuild and complete rerun are pending; publication does not qualify the
remaining original-reference, backend, workflow or delivery matrix.

Focused result (2026-12-11): the rebuilt Qt5 attribute batch entry passes,
including real person/vehicle cold downloads and digest checks. The complete
five-entry attempt remains incomplete because the unrelated original OBB
asset preparation failed; the complete Qt5 selection still needs its own
current-candidate receipt. See `qt5-verified/focused.xml` under
`/tmp/opencode/qany-qt5-full-20261211/`.

Current gate update (2026-12-11): the isolated OBB source conversion and cache
transaction passed, all five focused checks passed, and the rebuilt Qt5
candidate completed 176/176 registered qAnyLabeling tests with zero skips.
Its four-scenario OBB CPU source comparison and all recorded workflow/UI
comparisons passed. The strict whole-source receipt remains `INCOMPLETE`
because another workspace added progress logging to the unrelated
`multi_view_recon_graph.cpp` after the build; the tested binaries did not
change. This artifact result does not qualify the remaining source-model,
backend, service, full-204 or delivery matrix. See the current evidence and
source-drift adjudication in `UPSTREAM_PARITY_AUDIT.md`.

```bash
ACloudViewer -SILENT -ANYLABEL_INFER TASK attribute HELP RESULT_JSON schema.json
ACloudViewer -SILENT -ANYLABEL_INFER TASK attribute LIST_MODELS 1 RESULT_JSON models.json
ACloudViewer -SILENT -ANYLABEL_INFER TASK attribute MODEL pulc-person-f32.gguf \
  IMAGE /path/to/image.jpg DEVICE cpu OUT_DIR /path/to/output
```

The maintained `test_qanylabeling_attribute_batch <absolute-plugin-path>
[backend]` consumes the native command registered by the real plugin and
verifies the schema, the local list, that a missing model is not downloaded,
two models/two images, the task thresholds and the error manifest. External
models and inputs are injected through
`AICORE_TEST_ATTRIBUTE_{PERSON,VEHICLE}_GGUF` and
`AICORE_TEST_ATTRIBUTE_IMAGE`; the test stages them under a temporary shared
data root and does not touch the default model cache. The current per-gate state
of the public C ABI, the basic UI, the common runner and release is in
[MODEL_MATRIX.md](MODEL_MATRIX.md); a local recipe is not treated as a published
asset.

`ANYLABEL_INFER TASK classify-vlm` is the headless form of the upstream
`auto_run_batch` chat classification: the saved GUI chat selection (provider,
API address, key, model, temperature, max length, system prompt) is the
default; `URL`, `API_KEY` and `MODEL` override it. `TEXT` is the comma-separated
class list, `SINGLE_LABEL 1` requires exactly one true class, and every image
is sent as `@image` with the shared classifier prompt. The answer is parsed
strictly (key set equal to the class list, boolean values) and the flags are
committed to `OUT_DIR/<stem>.json` as unchecked, exactly like the GUI batch; an
invalid answer fails the item without writing. `LIST_MODELS 1` asks the
service `/models` endpoint; there is no AICore catalog. `API_KEY` is written as
`***` into `RESULT_JSON`.

```bash
ACloudViewer -SILENT -ANYLABEL_INFER TASK classify-vlm HELP RESULT_JSON schema.json
ACloudViewer -SILENT -ANYLABEL_INFER TASK classify-vlm LIST_MODELS 1 RESULT_JSON models.json
ACloudViewer -SILENT -ANYLABEL_INFER TASK classify-vlm TEXT cat,dog SINGLE_LABEL 1 \
  IMAGE /path/to/image.jpg OUT_DIR /path/to/output RESULT_JSON result.json
```

`test_qanylabeling_classify_batch <absolute-plugin-path>` runs the task against
an in-process OpenAI-compatible mock and loads no model.

The current source also registers the independent `LLM_GENERATE` command,
consuming the public LLM/VLM C ABI rather than an `ANYLABEL_INFER TASK`.
Use the agent toolchain to discover the selected binary's schema before running
it; binaries built before this adapter report a missing command.

```bash
cli-anything-acloudviewer --json --mode headless ai schema llm
cli-anything-acloudviewer --json --mode headless ai run llm \
  --model qwen2.5-0.5b-instruct-q8_0.gguf --device cpu --threads 4 \
  --out-dir ./llm-out --option 'PROMPT=What is the capital of France?' \
  --option MAX_TOKENS=32 --option TEMPERATURE=0
```

Text requests need no image. Image requests reuse one context and decode one
current RGB image at a time with its actual row stride; unset `MMPROJ` uses the
public catalog recommendation, while a text-only model rejects images.
`SYSTEM` is optional; output token/temperature defaults come from the public
request API. Models, projector URLs, roles and digests remain catalog-owned;
known files are size/SHA-256 checked without rewriting their integrity records.
The shared manifest exports text, finish reason, token counts and valid timing
fields. Cancellation is failure, not a successful partial result.

The existing real-plugin host additionally accepts `--llm-schema` (no model)
and `--llm-model [backend]`. Its model test requires resolved external assets
in `AICORE_TEST_LLM_TEXT_MODEL`, `AICORE_TEST_LLM_VISION_MODEL` and
`AICORE_TEST_LLM_MMPROJ`; missing assets fail rather than skip. Tests cover
repeated text commands, two row-padded RGB images, text-model image rejection
and corrupt-image stop/error manifest behavior. Source contracts and discovery
do not prove these model tests passed: the live gate list is the OCR block of
the "Open parity gap ledger" in
[UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md), the gates themselves are the structured
`validation_manifest.json` OCR rows executed by `validate_all.py`, and fresh
reports live under `build_app/Testing/aicore_validation_ocr_*.json`.

Runtime library paths must match the configured build; leave Qt's offscreen
selection to CTest so its OpenGL point-cloud fixture can use Xvfb.
The original exact-source OCR extension covered 30 F32 graph, orientation,
page and selected-polygon scenarios. It now includes F16/Q8_0 candidates and
labelled-page gates; gate ownership lives in the structured
`validation_manifest.json` OCR rows (executed by `validate_all.py`, fresh
reports under `build_app/Testing/aicore_validation_ocr_*.json`) and the open
rows are listed in the "Open parity gap ledger" of
[UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md). These candidates
require the named source checkout and its pinned ONNX assets. Corrected
2026-11-28: the F16/Q8_0 candidates are published PP-OCR release assets in the
OCR catalog with the shared automatic cache; what stays open is the
original-source Paddle comparison, which needs the reference interpreter
(`{reference:ocr_paddle}` / `{reference:ocr_paddle_gpu}`; an unconfigured
reference makes those probes exit 77).

`images/` carries only the icons the plugin actually resolves at runtime.
Upstream-named files come from X-AnyLabeling-GGML commit
`926017d09b22564a78c55eb2f368c7b20faa0466` and remain under that
project's GPL-3.0-only license; upstream icons for features the plugin does
not implement, and upstream icons the plugin never references, are
intentionally absent. The twelve canvas-toggle/display-mode SVGs
(`badge-percent.svg`, `component.svg`, `contrast.svg`, `layers.svg`,
`link.svg`, `list-checks.svg`, `network.svg`, `ruler.svg`, `scan-text.svg`,
`swatch-book.svg`, `tag.svg`, `tags.svg`) are plugin-owned artwork for the
ported canvas controls, and `settings.svg` keeps the upstream artwork with
its viewBox cropped to the glyph for small buttons. The chat provider logos
(`alibaba.png`, `anthropic.png`, `deepseek.png`, `google.png`,
`ollama.png`, `openai.png`, `openrouter.png`) are taken from the same
pinned commit. Bundled `docs/` keeps the upstream documentation set as
reference (these upstream guides describe the source application the port
follows; plugin-specific gaps stay in this file and the parity audit), and
`docs/images/` keeps the upstream
`assets/resources` baselines used by the parity audit. See
`UPSTREAM-LICENSE`. `AnnotationCuboid.h/.cpp`
adapt the upstream image-cuboid interaction rules and carry the same license
and source attribution. The configuration snapshot, label palette and reused
upstream translations also retain their source attribution and GPL-3.0-only
provenance. The paired RAM presentation vocabularies retain their source
revision, hashes and license in `resources/ram/README.md`. The source classifier prompt in `AnnotationClassifierPrompt.h` and window
stylesheet in `resources/theme/` carry the same GPL-3.0-only attribution.
`PpocrRichTextEditor.h/.cpp` also adapt the rich-text block editor in upstream
`anylabeling/views/labeling/ppocr/editors.py` under GPL-3.0-only. Its source
serialization and heading metrics are checked against that file by
`tests/compare_ppocr_rich_upstream.py`.
Other C++ code is independently written against Qt and AICore.


Remote annotation services and embedded resources (2026-10-17):

- Chatbot (`Ctrl+1`), VQA (`Ctrl+2`) and Image Classifier AI Assistant/AutoRun
  share a Qt Network OpenAI-compatible service client. Choose a provider,
  address, API key and model in the dialog; refresh queries `/models`. The
  initial provider is Ollama at `http://localhost:11434/v1`, temperature 1.0,
  with no model or max-token override. Settings persist across dialogs and
  provider switches. The eight source provider defaults and configuration JSON
  import/export preserve provider/model fields. No model is downloaded by the
  service transport.
- Chat supports streaming UTF-8 SSE, image references, multi-turn messages,
  message editing, deletion, copying, regeneration and resending,
  stop, per-image history reload, history JSON import/export and directory-wide
  ShareGPT multimodal dataset import/ZIP export (messages, image paths and
  original images), and folder AutoRun with bounded concurrency. AutoRun
  preserves unrelated sidecar fields and cancels on source changes. Dataset
  import creates/replaces source-format annotation documents for the selected
  images; malformed records and path escapes fail before writes.
  Its sidecar
  stores upstream `chat_history` role/content/image entries; base64 is sent
  only in requests. VQA supports all four source component types, manual
  values, editable component schemas, AI preview/apply, references and
  folder-wide JSONL export with selected/renamed fields. Component JSON
  import/export preserves the upstream schema; component ordering, title and
  option migration and removal update current-task annotations. Malformed
  sidecars block migration before any writes; each output is saved atomically.
  VQA includes the 11 source-default prompt templates and user-template
  add/edit/delete/selection. Source-compatible component/template files are
  loaded from `~/xanylabeling_data/vqa/{components,prompts}.json` (or the
  configured `qAnyLabeling/workDirectory`). Invalid files are preserved;
  explicit component import can replace an invalid component configuration.
  Classification accepts configured JSON boolean
  flags, ignores unknown categories and preserves object geometry/metadata.
  Bad JSON and canceled/stale requests do not change annotations.
- This is remote service support. Local Florence2/VLM graphs, the full source
  Chat/VQA layout and third-party model
  accuracy remain open. VQA prompt references read the actual sidecar
  and preserve Python value formatting and replacement order. Dedicated
  prompt/loading/result dialogs include cancellation and stale-source guards. Native Anthropic Messages
  is not a separate protocol here; configured endpoints must implement the
  OpenAI-compatible contract.
- RAM GGUFs embed English tags and thresholds, not Chinese presentation tags.
  The paired resource files provide English-to-Chinese display lookup only.
  RAM labels, themes, icons and compiled translations are embedded in the
  plugin with Qt RCC and travel inside its installed binary. No resource
  source-folder or working-directory lookup exists. The current Linux
  generated install rule, RPATH removal, stripping and Unicode-path
  relocation pass real plugin loading; complete installers and native
  Windows/macOS execution remain open. See `resources/ram/README.md`.

`test_qanylabeling_chat` runs an in-process HTTP server and the actual plugin
windows to check service requests, streaming, timeout/error/cancellation,
VQA component IO and preview/apply, history round trips and custom-category
classification single/batch/cancel/invalid-sidecar behavior. No live service
credentials are required. `compare_config_upstream.py` additionally compares
six source classifier prompts, 48 palette roles, eight panel styles and
light/dark canvas pixels. The complete regression remains:

```bash
ctest --test-dir build_app -R '^test_qanylabeling_' --output-on-failure -j1
```

Evidence is under `build_app/Testing/qanylabeling-service-*`,
`qanylabeling-resource-install.{json,log}` and `qanylabeling-vlm-chat.log`.
The full-window dark snapshots (`qanylabeling-window-dark.png` and
`qanylabeling-upstream-window-dark.png`) retain visible layout/font differences;
passing style/default gates are not a full-window parity verdict.

## 2026-11-29: window-level proofs, upstream point-cloud map, OCR reference contract

`test_qanylabeling_training_dialog` (`tests/`) loads the real plugin with
`QPluginLoader`, opens the Ultralytics training dialog and drives the three
`proceed_to_config` cases plus the export/stop/recover flow through the
worker's real `eventReceived` connections. Mutation proofs on
`UltralyticsTrainDialog.cpp`: M1 always replace the project directory, M2
replace only when empty, M3 `stopExport` without recovery, M4 `export_stopped`
without the dialog reset — all killed. The Replace toggle / mask fineness
mutants (M1 `replaceShapes` ignores `preserveShapes`, M2 constant mask
epsilon, M3 `annotationHasMaskFineness` without the WeVisOne term) are killed
by `test_qanylabeling_wevisone_run_path`. Restoring a header after a mutation
must `touch` it: a `copy2` restore keeps the backup mtime, the build then
skips recompiling objects compiled from the mutant and the relinked binary
keeps the mutated behaviour. The full `ctest -R qanylabeling` suite is 50/50.

`tests/upstream_pointcloud_test_map.json` maps the 368 tests of the upstream
`pointcloud` suite at `52017c62` to local counterparts. Reconciled 2026-12-11:
247 covered / 114 adapted / 7 excluded / 0 gap. The former 205-gap count was
a historical snapshot. `tests/check_pointcloud_upstream_map.py` validates
source identities and test owners; it does not execute those tests. The 114
adapted rows retain their documented host/subset limitations, and complete
GL screenshot/interaction parity remains open.

OCR `--full` matrix references: `--reference ocr_paddle=<venv>/bin/python`
and `ocr_paddle_gpu=<venv>/bin/python` take the Paddle interpreter, while
`ocr_cuda` is consumed as `--source-benchmark-root` / `--source-root` and
takes the onnxruntime-gpu **venv directory** (`parse_references` re-appends
the final path component, so passing its `bin/python` yields
`bin/python/bin/python` and the row fails with "GPU accuracy requires a
working original-source CUDA interpreter"). The orientation rows also
read `{reference:xanylabeling}` (the upstream checkout that owns the OCR
dictionaries; pass its repository root) and fail with rc=1 when it is absent,
while the source-pipeline rows exit 77 (skipped) without it. An
unconfigured `ocr_cuda` makes the 113 ONNX rows fail with rc=1 rather than
skip.

## 2026-12-05: current-source audit supersedes historical backlog counts

The point-cloud map at the pinned upstream revision now has 368 rows:
247 covered, 114 adapted, seven excluded and zero gaps. The static map/owner
checker passes with `--upstream ... --fail-on-gap`; it does not execute GUI
tests. Earlier counts of 205 gaps describe an older snapshot.

Rich-text block editing is implemented by `PpocrRichTextEditor`. Remaining
document-workspace gaps include rendering an uncached PDF locally and the
upstream formula preview: the current PDF path consumes cached page images,
and formula correction uses a multiline text dialog. Complete window visual,
gesture and native-platform acceptance remains a separate surface.

The detailed v813 findings and all 48 unmatched source declarations are in
[UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md). Florence-2-large-ft,
custom GGUF/file management and original-export RMBG-2.0 have scoped passing
evidence; they must not be described as unstarted ports. Complete current
204-config qualification, retained grounding numeric failures and repeated
current-artifact aggregates remain open.


The original YOLOv6Lite Face F32 models are now published at
[Asher-1/YOLOv6Face-GGUF](https://huggingface.co/Asher-1/YOLOv6Face-GGUF/tree/cf23001e6d98efd3c715dbb11631086a07f10b5e).
All 18 reviewed files passed anonymous full-download hash verification.
Built-in catalog/digest entries and twelve common source scenarios are still
prepared candidates: schema and prior-receipt checks pass, while current
builds, cold preparation, process repeats and catalog UI acceptance wait for
the existing serial queue. F16/Q8_0 remain unqualified. Exact-source Hyper-YOLO
and CC3M native candidates also await their numerical gates; acquisition and
static graph inspection alone do not qualify either model. See the incremental
v824-v828 audit in UPSTREAM_PARITY_AUDIT.md for evidence and remaining limits.

The v829 source binding uses the existing inventory checker and shared sample
catalog to bind the registered Florence repository id to one immutable eight-file
snapshot. All 56 existing scenarios require that snapshot; 33 parser/unit checks
and both manifest views pass. Evidence lives in florence-v829-source-binding.
The resulting 157/204 count measures checkpoint-dependency declarations only;
it does not promote historical numerical evidence to current workflow acceptance.

## Detector class selection in automation

Use the installed harness to query the actual plugin schema before running a
batch. `FILTER_CLASSES` repeats a class name from the selected model's own
vocabulary; omitting it selects all classes. Detection and segmentation retain
the model's original class IDs, result order and scores.

```bash
cli-anything-acloudviewer --json --mode headless ai schema anylabel
cli-anything-acloudviewer --json --mode headless ai run anylabel \
  --model /path/to/dfine_seg_n_coco.gguf --device cpu --threads 4 \
  --image frame-1.jpg --image frame-2.jpg --out-dir ./annotations \
  --result-json ./annotations/result.json \
  --option TASK=dfine-segment --option CONFIDENCE=0.5 \
  --option FILTER_CLASSES=bus --option FILTER_CLASSES=person \
  --option PROMPT_FILE=prompts.json
```

The per-image `filter_classes` field accepts an array of exact class names.
An absent field inherits the global selection; an empty array clears it for
that image without changing later images. For example, `prompts.json` can
contain:

```json
{
  "frame-1.jpg": {"filter_classes": ["person"]},
  "frame-2.jpg": {"filter_classes": []}
}
```

Strings, null, objects and arrays containing non-string values fail that
image explicitly. `CONTINUE_ON_ERROR=1` allows subsequent images to run with
the unchanged global selection. MCP `run_ai_batch` and JSON-RPC
`aicore.batch` accept the same native schema; pass `FILTER_CLASSES` as an
array such as `["bus", "person"]`. D-FINE and RF-DETR segmentation use the
same source-compatible `masks2segments` contour owner as the existing worker
flows, including ordered contour selection, fineness and explicit closure.

`MASK_EPSILON` exposes that existing fineness control to automation. Its default
is `0.001`; the accepted range `0.0001` through `0.01` matches the GUI slider.
Lower values retain finer contours. A per-image numeric `mask_epsilon` overrides
the global value for that image. Missing values inherit it; invalid types,
nonfinite values and values outside the range are errors. For example:

```json
{
  "frame-1.jpg": {"mask_epsilon": 0.0001},
  "frame-2.jpg": {"mask_epsilon": 0.01}
}
```

`TASK=dfine-obb` routes the existing oriented DFine executor and RiO-DETR catalog
models through the same worker as the GUI. `LIST_MODELS=1` reports their
`dfine-obb` role from the public owning catalog query. Omitting `MODEL` for a
DFine task selects the first catalog model with that task's role; a segmentation
or oriented task no longer defaults to a horizontal detector. Explicit model
paths retain the existing custom-model behavior. Source-backed acceptance of
individual models, quantizations and installed platforms remains separate.

For catalogued detector models, omitted `CONFIDENCE` now uses the public task
catalog value, matching model selection in the GUI. Explicit values still
win. Grounding and YOLO/SAM2 pipeline defaults retain their existing owners;
an uncatalogued model retains the `0.5` fallback. HELP describes the selected
model default instead of advertising one fixed threshold for every model.

Omitted `IOU` also follows its existing model owner. YOLO reads the public
catalog recommendation; DFine sends the public API's nonpositive sentinel so
its GGUF metadata selects the NMS threshold. YOLO/SAM2 retains its pipeline
value. Explicit `IOU` values win; uncatalogued YOLO models retain the `0.7`
fallback. HELP leaves the fixed default empty and describes this selection.

The annotation output selector is rebuilt by `refreshQuantizations()` from the
selected model's existing capabilities. SAM, SAM-HQ, SAM2, Grounding/SAM and
YOLO/SAM2 list Polygon, Rectangle and Rotation in source order; SAM2 additionally
offers Contour. D-FINE segmentation offers Polygon then Rectangle. OpenVision
keeps Rectangle, Polygon and Rotation. Remote Server hides the selector and
retains its Rectangle default; the existing hidden RF-DETR segmentation control
retains its Polygon default. Switching away and back restores the selected
model's default instead of retaining another model's item order.

Annotation model search applies the source's case-insensitive substring or
SequenceMatcher-compatible match to each row's model family and display name
separately, with threshold `0.7`. Whitespace is part of the query. It reuses
`AnnotationChatConfig::modelNameMatches()`; Chat retains its `0.4` default.
The catalog remains owned by AICore. Search matching does not imply that the
host's model browser layout or every original preset binding is aligned.

When annotation model filtering finds no visible row, the browser shows the
source's `No models found.` message. Clearing the query restores its rows.
Selection, import and cache actions use the filtered selection, so a hidden
model cannot remain actionable. The message uses the workspace theme, which
is already initialized when the transient browser dialog is constructed.

The Chat model menu's empty message also reads the initialized parent panel's
palette. Its own popup palette is not yet polished while rows are rebuilt.
Visual checks compare the displayed label region with the original popup
stylesheet, including its background; a transparent standalone label capture
does not represent the visible popup.

PPOCRv6 source-reference dictionaries use the shared sample-asset catalog:
`ppocrv6-tiny-dictionary` and `ppocrv6-dictionary` resolve immutable files from
the frozen upstream revision into `ocr_dictionaries/`. Source pipeline probes
verify the selected dictionary's recipe SHA-256 and byte length before ONNX
inference, and include that identity in their reports. Their manifest rows
declare the consumed asset explicitly. These files belong to independent
reference execution; local GGUF recognizers keep their embedded vocabulary.

The opt-in real-training dialog probe accepts `--task=Classify`, `Segment`,
`Pose` or `OBB` alongside its existing default `Detect`. It selects the actual
task control before following the normal training and export dialogs. Training
evidence must include an optimizer update and changed shared parameters, not
only completed epochs or an exported file. For a tiny dataset, account for the
original trainer's nominal batch size and warmup: two epochs with batch two can
finish without a nonzero parameter update. The selected four-head acceptance
fixture explicitly uses CPU, batch 64, two epochs, SGD and zero warmup; these
are fixture settings, not changes to production defaults or a quality claim.


The native PDF path has now run with matching QtPdf components on both tested
Qt majors: Qt 5.15.2 and Qt 6.4.2. The Qt5 component was built from the official
5.15.2 source into an isolated prefix; the application Qt prefix was not
modified. The actual dynamically loaded plugin imports an uncached two-page
PDF, navigates in page order and restores the first cached page after reopen.
The selected fractional-page fixture also matches the frozen original
`ensure_pdf_pages()` output exactly on both runtimes. This does not establish
complex-document coverage, real Paddle service accuracy or installed delivery;
QtPdf availability and packaging remain part of the host's delivery contract.


The Chat model popup now follows the source search-icon inset, provider badge,
header and row alignment, separator fill and empty-result position. Toolbar
icons reuse the workspace's existing themed SVG rasterizer through
`annotationIcon()`; the source's two non-toolbar SVGs retain direct Qt icon
rendering. The selected single-model fixture has exact full-popup RGBA matches
for both themes and default, fuzzy-filtered, empty and hover states on Qt 5.15.2
and Qt 6.4.2, repeated three times. This is stronger than the earlier cropped
empty-label comparison, but does not qualify multiple-model/provider behavior
or the separate annotation task/family browser.


The selected five-model Chat fixture now covers both Ollama and Custom
providers. Search preserves the complete favorites section whenever any
provider row matches, including a match outside favorites. Custom uses the
source's direct 16px application icon rather than a circular provider badge;
its resource aliases the already bundled, upstream-identical icon. The wrong
duplicate bitmap was removed. Both runtimes and themes pass all five popup
states three times with exact RGBA. Model insertion order is tracked by a
separate original-JSON fixture and is not implied by these sorted fixtures.


Chat model rows use the existing raw JSON member-order reader rather than
`QJsonObject` iteration. Configuration writes preserve existing object order,
remove unavailable model IDs and append newly discovered IDs in server order.
Unknown fields retain their JSON values. Ordered serialization materializes
its final `QByteArray` before writing: with `QT_USE_QSTRINGBUILDER`, storing the
concatenation in `auto` can retain a reference to an expired temporary.
Discovery updates the model choices only; it must preserve address/key edits
made while the reply is pending. The existing Chat workflow test covers both
ordered configuration round trips and that asynchronous edit boundary.


The selected nonalphabetical Chat insertion-order fixture has completed the
merged Qt5 build and the same five native test groups three times. Its final
Qt5/Qt6 receipts each include three actual loaded-plugin workflows and 30
complete, zero-difference popup comparisons. A persistent readiness-checked
Xvfb avoids repeatedly restarting the display between reference processes;
failed display starts remain separate evidence. These receipts qualify the
recorded Linux runtime identities and selected popup states only.


### Original ResNet detection/classification composition — 2026-12-08

The frozen `yolov5s_resnet50.yaml` combines the original YOLOv5s detector
with the original 1,000-class ResNet50 checkpoint, using half-open integer
crops, a full 224-pixel linear resize and ImageNet normalization. The YOLO
owner now expresses that preprocessing explicitly and offers a typed, owned
composition result; the plugin and native command consume the same public
pipeline recipes. Classification remains in the existing GGML YOLO graph.
The classifier checkpoint SHA-256 is
`0892020811f9ff566426b4a3e1e77b83619147e6cdaedfdf8d9fd064474e17d0`.
The original detector checkpoint remains
`8924d3e7ad629fe01ba11bd52f5388619b2c60f4fd16c9fc8ec6061f9f662d68`.

The local F32/F16 conversions retain all 108 classifier parameter tensors;
F32 bytes and F16 casts are checked independently. Twelve component and
12 composition CPU comparisons cover three real images and zero-image
controls. The canonical full selected CPU matrix has eight scenarios with
two process attempts each. Nonempty output retains the existing numeric
thresholds; empty cases require both detection counts to be zero, no
unmatched objects, stable output and exact ordered source shapes. The
frozen wrapper itself supplies the independent crop/classification result.

Selected Qt5 and Qt6 actual-plugin receipts cover Run, repeated replacement, unknown
annotation fields, save, close/reopen, the Run-only upstream controls and
native HELP/list/default-parameter execution. Eighteen retained GUI/native/empty-result
comparisons per Qt major match the frozen wrapper's ordered labels and integer corners
on the exact GUI-decoded RGB pixels. PNG encoder bytes differ across
Qt majors; decoded RGB arrays are compared exactly before reusing the
independent source oracle. Both builds pass the five focused native/plugin/
configuration/chat gates three times with XCB GL. The integrated Qt5-linked
runtime also passes independent original-model composition probes. The classifier is verified through the shared
asset service even when its publication URL is empty; a present local file
must reach that service before any missing-URL diagnostic.

Receipts are under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/resnet-original/`:
`stored-parameter-tests.json`, `component-cpu-tests.json`,
`composition-cpu-tests.json`, `canonical-cpu-tests.json`,
`composition-gui-tests.json`, `gui-native-original-tests.json`,
`candidate-manifest-native-contract-tests.json` and
`candidate-boundary-tests.json`, `composition-qt5-gui-tests.json`,
`qt5-gui-native-original-tests.json`, `composition-qt5-cpu-tests.json`,
`qt5-focused-ctest.xml` and `qt6-focused-ctest.xml`. The source/binary identity receipt binds
the tested candidate; earlier failed attempts remain alongside it. The
pinned inventory has 168 dependency declarations and 36 unmatched
configurations. These are dependency declarations, not 168 completed
workflows.

Current limits: the converted ResNet files have no fabricated release URL;
publication, affected GPU/full-family gates, full visual layout comparisons
and installed Linux/Windows/macOS acceptance remain open. No
performance improvement or complete upstream parity is claimed.

### Interim shared-tracking dependency isolation — 2026-12-08

Historical intermediate candidate. The later "Shared native tracking owner"
section supersedes its ownership, dependency and wheel limitations; its raw
receipts remain evidence for that earlier candidate only.

qYOLO and qAnyLabeling share the existing association implementation through
`plugins/core/Standard/base/tracking_base`, a static, uninstalled target with
`EXCLUDE_FROM_ALL`. Its optional OpenCV camera-motion dependency stays private
to that target. CVCoreLib contains neither the tracking implementation nor an
OpenCV link; its source/header/install lists match the pre-tracking baseline.
Tracking must not add an OpenCV dependency to CVCoreLib or the Python wheel
closure. This relocation isolates the existing dependency; it does not expose
tracking to AICore or wheel callers. Promotion of dependency-free association
through the monolithic AICore public ABI remains unfinished.

The tracker owns its configuration snapshot. Retaining a reference to the
worker's factory-local configuration caused thresholds to change after that
scope ended. The factory regression fails before the ownership correction
and passes afterward, including a build with no OpenCV target.

The selected Linux Qt5/Qt6 candidates pass three repetitions of the tracker,
YOLO ABI and mask-coordinate gates. Each actual CVCoreLib ELF and its loader
closure excludes OpenCV; generated build links and install exports exclude the
plugin tracker. Two original car/bus OBB tracking recipes pass sixteen-frame
worker sequences, twelve original association comparisons and twelve actual
GUI workflows. Independent frozen-source prediction/tracking/shape comparisons
also pass for all twelve GUI runs. These receipts qualify the selected CPU
recipes and Linux builds, not other models, backends or installed platforms.
Evidence and source/binary identities are retained under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/tracking-layer-fix/`.


The shared-tracker correction is also covered by native command, CLI, RPC and
MCP workflows. Native HELP/model listing and two fresh three-frame batches
are part of the two registered OBB tracking CTest cases; both Qt majors pass
three repetitions. Actual CLI batches match the original eight-frame oracle;
real MCP stdio and isolated-host RPC batches match the qualified CLI shapes
exactly. RPC remains responsive during child inference. The refreshed
inventory has 169 checkpoint declarations out of 204 registered configurations;
its overall verdict remains PARTIAL. See the adjacent parity audit and the
`tracking-layer-fix/` evidence receipts for the exact qualified scope.


### Tracking dependency audit and wheel reuse — 2026-12-08

Historical audit before native GMC correction and AICore promotion. The
0.2327123 px failure below is retained, not treated as the current verdict.
See "Shared native tracking owner" for the replacement and current limits.

The irreducible association input is detections plus previous track state;
its output is updated state and stable IDs. Kalman prediction, IoU/probIoU,
assignment, lost-track management and appearance-distance gating in
`base/tracking_base` use standard C++ only. OpenCV currently supplies the
optional image-to-camera-transform stage, not the association algorithm.

| Current consumer | OpenCV operations / modules | Dependency-free counterpart or remaining gap |
|---|---|---|
| Sparse-flow GMC | Gray conversion, resize, corners (`imgproc`), pyramidal LK (`video`), similarity RANSAC (`calib3d`) | Existing native fallback builds, but failed the frozen original GMC numeric gate |
| ORB / SIFT GMC | FAST/ORB/SIFT and BFMatcher (`features2d`), similarity RANSAC (`calib3d`), image operations (`imgproc`) | ALIKED + LightGlue is a different correspondence algorithm; no qualified original-method replacement |
| ECC GMC | `findTransformECC` (`video`), blur/resize (`imgproc`) | LightGlue does not implement ECC |
| qYOLO / qAnyLabeling video paths | Decode/capture/write (`videoio`), color conversion and dataset-frame export (`imgproc` / `imgcodecs`) | Separate I/O responsibility; wheel association can accept decoded borrowed images |
| qLightGlue SIFT front end | SIFT, image loading and conversion | The existing AICore ALIKED and LightGlue engines do not call OpenCV |
| qAnyLabeling mask raster/contour conversion | Fill/contour operations (`imgproc`) | Separate annotation behavior, outside tracker association |
| Optional SAM3D PBR in AICore | Telea texture inpainting (`photo` / `core`) | Independent opt-in dependency; removing tracker OpenCV does not remove this link |

`opencv_tracking` (the contrib single-object tracking module) is not used by
this association implementation. ReID is also distinct from camera matching:
qYOLO already supplies object embeddings through `reid_capi.h` or detector
features; LightGlue matches scene points, not object identities.

Two migration leftovers were corrected: the qYOLO production target lost its
`QYOLO_WITH_OPENCV` definition although native video input and the GMC UI
still test that macro; and a qAnyLabeling-only bundled build did not select
`features2d`, `calib3d` or `video` for its original GMC path. Those modules now
follow either tracking plugin's option. A no-plugin configuration keeps all
four probed optional modules off; this is not an unconditional core/wheel
OpenCV dependency. The stale ECC module comment and the general dependency
consumer comment were corrected too. Tests already had the qYOLO macro, which
explains why their successful builds did not catch the production omission.

The native fallback was built with no `3rdparty_opencv` target and compared
with the unchanged frozen X-AnyLabeling source and existing gates. Both
72-frame state sequences pass; both 18-frame GMC sequences fail the 0.005 px
geometry limit (maximum error 0.2327123 px, IDs unchanged). Repeated runs are
stable. Prior original-GMC qualifications used OpenCV and remain limited to
that implementation. Basic no-OpenCV unit success must not be promoted to
GMC numerical equivalence, and the tolerance was not relaxed.

A feasibility experiment reused the existing public `aliked_capi.h` and
`lightglue_capi.h` on CPU, with catalog-verified F16 files, a borrowed RGB8
view and explicit result release. Two translated versions of the pinned bus
image produce 346 matches / 346 RANSAC inliers. An independent NumPy 4-DoF
similarity fit has a maximum corner error of 0.110104 px against the known
(12, 8) translation, below this experiment's declared 1 px gate. The PBR-off
Qt6 libAICore and the running process load no OpenCV. This single synthetic
pair demonstrates feasibility only; moving foreground, parallax, rotation,
low texture, empty matches, resets and complete MOT quality remain untested.
No runtime speed or original GMC equivalence is inferred. The current host
Qt5 libAICore independently links OpenCV because SAM3D PBR is enabled there;
its ELF cannot be described as universally OpenCV-free.

Primary-source research, checked on 2026-12-08:

- [ByteTrack](https://github.com/FoundationVision/ByteTrack) provides the
  high/low-confidence association baseline. The standalone
  [ByteTrack-cpp build](https://github.com/Vertical-Beach/ByteTrack-cpp/blob/main/CMakeLists.txt)
  links Eigen, not OpenCV; no replacement library is needed for our existing
  association implementation.
- [OC-SORT](https://github.com/noahcao/OC_SORT) is a motion-only candidate;
  [BoT-SORT](https://github.com/NirAharon/BoT-SORT) combines motion,
  appearance and camera compensation. Neither name establishes a universal
  winner for our videos or OBB contract.
- [TrackTrack](https://github.com/kamkyu94/TrackTrack) is a strong online
  candidate with a detector/appearance/tracker reference pipeline. Existing
  upstream recipes must retain their selected tracker and original defaults.
- [BoostTrack](https://github.com/vukasin-stanojevic/BoostTrack) and
  [ARC-SORT](https://github.com/Athlitix/arcsort) are additional benchmark
  candidates. ARC-SORT's reported full pipeline includes interpolation and
  offline tracklet merging; comparing that score with an online-only path
  would change the acceptance protocol.
- [BoxMOT C++ build requirements](https://github.com/mikel-brostrom/boxmot/blob/master/docs/guides/troubleshooting.md)
  include OpenCV and Eigen, so adopting that implementation does not remove
  the dependency.
- [MOTIP](https://github.com/MCG-NJU/MOTIP) learns ID prediction on a
  Deformable-DETR/MOTR-derived stack; introducing that model family would be
  a new inference task, not a dependency-only replacement for association.
  [Roboflow Trackers](https://github.com/roboflow/trackers) is another
  modular implementation to study, not evidence that our frozen original
  outputs are preserved by switching implementations.
- [LightGlue's input/output contract](https://github.com/cvg/LightGlue)
  consumes keypoints/descriptors and returns correspondence indices. It can
  replace a GMC correspondence stage with ALIKED, background filtering and
  robust similarity estimation, not a tracker, ReID encoder or ECC solver.

The resulting architecture direction is to promote the existing pure
association owner into the monolithic AICore and expose a typed stateful C ABI
and thin Python session. Separate decoded-image I/O and GMC providers; reuse
existing ALIKED/LightGlue and ReID contexts/catalogs instead of importing a
second inference stack. Keep original-method GMC qualification explicit and
separate from learned-GMC quality. Replacing all upstream recipes with a new
"best tracker" would violate the frozen parity requirement. Controlled
comparisons must hold detections/embeddings, online/offline protocol and
inputs fixed, and measure HOTA, IDF1, ID switches, OBB geometry and end-to-end
p50/p95 before choosing optional defaults.

This audit does not implement that promotion. Tracking recipe metadata in
`yolo_capi.h` is not a stateful association API, and the wheel still cannot
reuse these six plugin-local trackers. Remaining work includes the public
lifecycle/result contract, original/native/learned GMC qualification and
installed wheel workflows. Raw commands, hashes, unchanged reference outputs,
failed comparisons, CMake option probes and process maps are retained under
`/tmp/opencode/tracking-audit-20261208/`.


The follow-up real qYOLO `VIDEO` harness probe exposed a previously disabled
path: `process()` opened a local VideoCapture while `decodeNextFrame()` read
a same-named member, reporting success with zero processed frames. Its normal
3-channel frames also bypassed BGR-to-RGB conversion. Decoder buffers, file
iterator and capture now belong to one command invocation; the existing decoder
was relocated into that scope and the duplicate member state removed. This
also prevents a repeated registered command from inheriting an exhausted file
iterator. The video path always converts decoded BGR to the borrowed RGB
contract before inference/GMC. This fixes ownership and image semantics,
without adding a fallback or another decoder abstraction.

After rebuilding the actual Qt5 and Qt6 plugins, one registered command was
invoked four times per major (VIDEO twice, then FRAMES_DIR twice). All eight
runs process all three frames with nonempty tracks and identical ordered
detections, IDs and geometry. An independent real CLI-harness invocation also
matches the same AVI's decoded PNG sequence exactly. The initial zero-frame
CLI receipt is retained. The final Qt5 workflow rerun follows completion of
linking: a prior overlapping build temporarily truncated a loaded dependency,
and its failed receipt is retained rather than counted as a workflow pass.
These are selected CPU decoder/lifecycle checks, not full wheel, backend or
installed-platform acceptance.


### Shared native tracking owner — 2026-12-08

The six association engines and all original GMC methods now belong to
`core/AICore/src/tasks/tracking` in the existing monolithic libAICore.
`tracking_capi.h` is the stateful public contract. The uninstalled
`base/tracking_base` target is a thin adapter to that ABI; it contains no
association implementation or OpenCV link. The wheel's C++ facade and
`TrackingConfig` / `TrackingSession` / `TrackingResult` bindings call the
same ABI. CVCoreLib remains outside this dependency path.

Native GMC implements sparse pyramidal LK, FAST/ORB, SIFT, similarity RANSAC
and affine ECC without OpenCV. Corrections preserve the frozen reference's
RGB input / gray-conversion convention, ORB descriptor orientation, Gaussian
rounding and RANSAC sampling. ECC retains the frozen first-frame template
and downscaled translation behavior. The original OpenCV compatibility
branches were removed, rather than selected with a build flag. The ORB
sampling table's BSD notice is retained in source and both delivery licenses.

Association and GMC run on CPU. Detector and object-ReID inference remain
external AICore tasks with their own backends and catalogs. LightGlue is
not substituted for the original GMC algorithms: its separately qualified
scene-point correspondence experiment remains optional research evidence.
Video decoding, annotation rasterization, the qLightGlue SIFT frontend and
optional SAM3D PBR retain their independent OpenCV responsibilities. The
bundled dependency configuration no longer enables video/features2d/calib3d
for tracking. qYOLO/qAnyLabeling may still select videoio for video input;
other genuine consumers may independently select features2d/calib3d/photo.

A context owns IDs, track state, appearance dimensions and GMC history.
Decoded images are borrowed with their actual stride and format; detections,
optional ReID rows and TrackTrack recovery boxes are typed inputs. Results
are explicitly owned and survive reset/close. Invalid inputs preserve state;
algorithm/allocation failures reset it. Cancellation is latched until reset,
checked before computation and publication, and suppresses cancelled results.
Source/generation are echoed without implicitly resetting state. The C ABI
requires per-context update/reset/free serialization; the Python facade
serializes updates and waits for active calls before closing.

Selected current evidence is under
`/tmp/opencode/tracking-shared-20261208/`. The frozen 72-frame state and
18-frame GMC comparisons for both original OBB recipes pass through both
rebuilt Qt adapters at the unchanged 0.005 px geometry, 0.0005 score and
1e-5 rad angle thresholds, with exact IDs/classes/indices. The additional
natural bus translation/rotation probe passes all four GMC methods: maximum
corner errors are 0.00005673 px (sparse), 0.00000387 px (ORB), 0.00060403 px
(SIFT) and 0.00154488 px (ECC), all below the same 0.005 px gate. These are
specified scenes, not proof for every camera motion. The actual installed
Linux CPU wheel passes all seven lifecycle/state/input regression cases.
Earlier failed receipts remain alongside the corrected results.

The installed wheel also passes the shared Python session/API contracts:
123 cases pass across `test_tracking.py` and `test_bindings.py`. Both original
state/GMC recipe pairs pass through that installed wheel. All 209 ELF members
in the CPU wheel have been inspected: none declares an OpenCV dependency,
no OpenCV shared library is packaged, and the running installed tracker maps
no OpenCV library. The packaged license matches `python/LICENSE.txt`, including
the ORB sampling notice. An existing optional OpenCV pose-estimation example
is not a runtime dependency.

`test_tracking_capi_contract` contains a frozen original 72-frame BoT-SORT
reference (105 compared rows), separately from the six lifecycle checks.
The `tracking-native-state-and-lifecycle` model-free scenario now participates
in `validate_all.py`; its full CPU selection passes for Qt5, Qt6 and the CPU
wheel build with the original numeric limits. This scenario qualifies that
sequence, not GMC images or every detector/ReID composition. The runner keeps
the normal catalog obligation for mixed/empty tasks and rejects model-free
scenarios that declare weights; its 201 regression cases pass.

For the two original source-F32 OBB recipes, the real worker's 16-frame
composition (reset, empty image, filtering, replacement/preservation,
cancellation, missing model/recovery and task changes) passes on CPU, CUDA
and Vulkan. Each of the six combinations verifies its actual inference
device and compares the original predictor, tracker and saved shapes together.
The initial CUDA attempt loaded the environment's CUDA 11.1 runtime and
failed actual-device verification; the loader reproduced a missing
`cudaLaunchKernelExC` symbol. Re-running with the build's CUDA 11.8 runtime
passes. Both sequence and still-image test entries now share the same
backend-availability preflight. These selected F32 compositions do not cover
every tracking model or quantization.

The real Qt5 and Qt6 plugin workflows pass three consecutive runs per recipe,
and all five GMC controls remain available in both actual plugin UIs across
three runs. The relevant five CTest entries pass for each Qt major. The final
worker helper was rebuilt after a stale static helper still referenced the
removed OpenCV implementation; its failed launch is retained in the evidence
directory rather than counted as a native-tracker result.

All six association engines also pass the same 72-frame synthetic axis-aligned
state sequence, including empty updates, against Ultralytics 8.4.135 through
Qt5, Qt6 and the installed wheel (18 comparisons). This is association evidence,
not a frozen-original detector/GMC/ReID comparison. The wheel launcher clears
the inherited host library search path and verifies the loaded package AICore
hash; the earlier contaminated launch, which loaded the host PBR-on runtime,
is retained as a failed isolation check.

Complete model/quantization/backend composition coverage and installed native
Windows/macOS delivery remain separate, unfinished acceptance items. A
PBR-on AICore may still load OpenCV for Telea inpainting; tracking removal
does not establish a universal OpenCV-free build. No performance improvement
or complete upstream/workflow/platform parity is claimed.

### Tracker YAML parse follow-up — 2026-12-09

The public AICore tracker YAML loader now rejects malformed or overflowing
numeric values and invalid boolean tokens. It parses into a temporary config
and publishes the override only after the full file succeeds, so an error
preserves the caller's existing configuration. The qYOLO regression covers
trailing text, non-finite floats, integer overflow and malformed booleans.
`test_qyolo_tracker` and `test_tracking_capi_contract` pass on the Qt5 and Qt6
Linux builds; JUnit receipts are in
`/tmp/opencode/tracking-followup/qt5-targets-final.xml` and
`/tmp/opencode/tracking-followup/qt6-targets-final.xml`.

The Qt6 point-cloud display save-failure regression also passes when executed
as the ordinary container user. Its earlier root-run failure did not exercise
the intended permission error because root could still write to the directory.
This corrects that focused result; it is not a rerun of the full GUI suite.

### 2026-12-09: tracking hardware and ReID source gates

The shared tracker keeps association/state and GMC on CPU; its API has no
OpenCV dependency. CPU, CUDA and Vulkan acceleration applies to detector and
optional ReID inference. AICore's runtime device enumeration in this Linux
build exposed all three simultaneously: CUDA and Vulkan each identified the
NVIDIA GeForce RTX 3060, and CPU identified the AMD Ryzen 9 5950X. The caller
selects one inference backend per context; there is no implicit hybrid or GPU
association path.

The new original-feature ReID gate covers all 39 registered encoders: 24
classifier-derived variants checked against pinned PyTorch/ONNX source models,
and 15 native YOLO26 ReID variants checked against their official ONNX source.
The same save-one-box RGB crop and 224-pixel bilinear input are used, comparing
pooled features before the final classifier. All rows require cosine >0.99,
exact repeated output and context-recreation equality. CPU passes 40/40 rows
including the model-free tracking state scenario; CUDA and Vulkan pass 39/39
ReID rows each. Minimum ReID cosines are 0.9937866 (CPU), 0.9945822 (CUDA),
and 0.9946309 (Vulkan). Reports pin model/source/runtime hashes and retain raw
probe outputs under `/tmp/opencode/tracking-hardware-20261209/`.

The AICore C ABI has been checked on this host with CPU, CUDA and Vulkan all
available in one runtime. The two original source-F32 OBB live compositions
also pass on each backend, as recorded above, but the complete detector ×
ReID × quantization × backend composition matrix remains open. The current
Linux `cloudviewer_cpu` wheel was built with AICore CUDA and Vulkan enabled; it
contains the CPU Python binding plus the AICore, CUDA and Vulkan runtime
libraries. Installed in an isolated venv without inherited library or Python
search paths, the installed `test_tracking.py` and `test_bindings.py` suites
pass 123/123 cases. A separate smoke check runs ReID inference on CPU, CUDA
and Vulkan; each session reports the requested backend and repeats exactly.
No OpenCV library appears in the running process map. Receipts are
`/tmp/opencode/tracking-hardware-20261209/wheel-gpu-tracking-api.xml` and
`wheel-gpu-install-smoke.log` in the same directory.
The validation-runner unit suite also passes 201 tests and 5,766 subtests
(`validate-all-runner.xml`).
The self-contained combined wheel is 694,994,685 bytes; the retained CPU-only
wheel is 189,326,236 bytes. This build enabled `AICore_BUNDLE_CUDA_RUNTIME=ON`
and includes `libcublasLt.so.11` (574,565,016 bytes uncompressed),
`libcublas.so.11` and `libggml-cuda.so`. No OpenCV runtime library is packaged.
Native Windows/macOS installation and upgrade acceptance remain unverified.
These selected tests do not close the 204-configuration qAnyLabeling parity
audit and make no performance claim.

### Current-source dual-Qt rebuild and video export — 2026-12-09

The deleted-source Qt6 build cache is superseded by a fresh Release build in
the existing Ubuntu 24.04 container: Qt 6.4.2, VTK 9.4.2 and PCL 1.15.1.
Its source snapshot was compared with all 17,401 candidate input files;
the only differences were three unrelated Python example files. The native
plugin, worker, task catalogs, inference sources and tests matched the checkout.
The Qt5 5.15.2 build and this Qt6 build each pass the same 43 selected CTests
three consecutive times, without CTest skips. This includes 40 non-model
entries and the real Hyper-YOLO detection, segmentation and frozen CC3M
YOLO-World plugin workflows. It is not every model-dependent CTest.

The video options dialog uses the source layouts directly and embeds the
original light/dark export, spinbox and message-box styles through the existing
style generator. At matching runtime and DPI, all 25 captured control
geometries and fonts equal the original handler on each Qt major. Qt5's initial
2-4 px differences were reproduced by forcing 96 DPI in only the reference;
the native Xvfb environment reports about 100.037 DPI. Removing that reference
override restores exact control geometry. Qt6 compares at 6.4.2. These checks
do not claim pixel-identical platform window decorations or all dialogs.
Both actual MP4 exports retain their frame-count, skip-empty and unchanged
annotation-file assertions.

The point-cloud save-failure test now makes the output directory unwritable
before editing or pumping GL events, so its 350 ms autosave cannot preempt the
intended failure. Qt6 executes this test as an ordinary user with real Xvfb/xcb
GL and the optional framebuffer capture enabled. Assertions are unchanged.
The worker also forward-declares its private tracker and defines construction
out of line, avoiding an implementation-header dependency in unrelated helpers.

Receipts are under `/tmp/opencode/qany-full-closure-20261209/`:
`qt5-candidate-{1,2,3}.xml`, `qt6-qualified-{1,2,3}.xml`,
`qt5-contracts-final.xml`, `qt6-contracts-final.xml`,
`candidate-full-source-sync.json`, `candidate-runtime-identities.json` and
`qt{5,6}-geometry-comparison-final.json`. Earlier stale-artifact-directory and
missing-target attempts remain recorded. Complete original-model, service,
backend/quantization and native three-platform acceptance remain separate.

The actual `ACloudViewer` target subsequently built successfully in both root
projects. After rebuilding its host dependencies, the same 43-test selection
passed three further times on each Qt major (258 executions, no CTest skips).
Use `qt{5,6}-host-build.log`, `qt{5,6}-host-build-exit.json`,
`qt{5,6}-host-qualified-{1,2,3}.xml` and `dual-qt-host-tests.xml` for this
later qualification. Optional model-dependent assertions skipped inside a test
are not established by the absence of CTest skips. Host, plugin and shared
dependency hashes and resolved dynamic dependencies are retained separately in
`candidate-host-runtime-identities.json` and `qt{5,6}-host-*-ldd.log`.

The installed CLI initially resolved an older installation; both candidate
checks therefore set `ACV_BINARY` explicitly. The actual hosts expose identical
45-option `ANYLABEL_INFER` HELP schemas. Through the CLI harness, both hosts
run the three new original-model normal-image workflows and save annotations.
Those six saved outputs pass the independent pinned-source comparison:
detection uses the existing box-IoU, score and center gates; segmentation
compares all closed polygon vertices and scores. Qt6 uses a private evidence
launcher that copies the container's original result manifest and annotation
files back to the host; it does not change command or result semantics.
`dual-qt-host-schema-comparison.json`, `qt{5,6}-host-cli-model-execution.json`
and `dual-qt-cli-original-comparison.json` retain the receipts. These selected
CPU workflows do not establish every input or model-dependent plugin test.

The tracking source paths remain free of OpenCV calls and includes, and the
rebuilt `CVCoreLib` has no OpenCV dynamic dependency. The general GUI AICore
build still uses OpenCV for other optional tasks; the tracking dependency
claim does not apply to every inference task. `find_dependencies.cmake`
matches HEAD. The remaining `opencv_build.cmake` change removes obsolete
tracking module selectors while retaining actual media and SIFT consumers.
See `tracking-dependency-audit.json` for the exact audited paths and binaries.

### 2026-12-09: current MobileSAM and actual dual-Qt continuation

The existing SAM owner now catalogs `sam-mobile-source-f32.gguf` as a local
conversion, with its exact 44,093,216-byte size and SHA-256
`5e14241ad83da6e9224f90d9b906a844b142cc15df9079586c3fe2d1a271f60b`.
The two exact v0.2.0 original ONNX inputs are registered in the shared sample
catalog; no download URL is invented for the unpublished GGUF. The existing
converter, runtime, model picker and custom-import path remain the owners.

Four independently regenerated pinned-source cases (point, box, mixed and
negative) pass the public validation manifest on actual CPU, CUDA and Vulkan:
12 scenario/backend rows, two fresh processes per row, unchanged mask IoU
>= 0.98 and mask-score error <= 0.005. Both actual host binaries also save the
point workflow through `cli-anything-acloudviewer`; their binary masks match
the original ONNX reference exactly and pass the existing score gate. These
cases do not establish all images, source variants or quantizations.

After rebuilding both actual hosts and their dependencies, the 44-test
selection passes three times on each Qt major (264 executions, no CTest skips).
It comprises 40 non-model entries and four real original-model plugin paths:
Hyper-YOLO detection/segmentation, CC3M and MobileSAM. Optional model branches
inside the other tests remain outside this claim. The MobileSAM path covers
negative prompts with/without a selected manual box, stale-running/latest
pending preview, confirmation/save/reopen, rectangle/rotation and box prompts.
The shared negative-prompt test now calculates identical image coordinates
across changing viewport layouts and asserts those coordinates explicitly;
the exact saved-mask equality requirement is retained. The first diagnostic
compile failed because the test lacked `AnnotationCanvas.h`; the later
compiled and repeated runs are the qualifying receipts. Qt6's first MobileSAM
preparation attempt used a root-owned cache fixture; correcting its ordinary
user ownership allowed the unchanged production preparation path to run.

Evidence: `/tmp/opencode/qany-full-closure-20261209/sam/`, specifically
`public/{cpu,cuda,vulkan}/validation.json`, `reference-execution.json`,
`cli-original-comparison.json`, `dual-qt-tests.xml`,
`qt5-qualified-{1,2,3}.xml`, `qt6-mobile-qualified-{1,2,3}.xml`,
`qt{5,6}-final-build-exit.json` and `candidate-host-runtime-identities.json`.
Public-header, SAM/catalog/tracking contracts, inventory and strict plugin
boundary checks also pass on both builds, with their individual JUnit receipts.

The complete 204-row declaration inventory now matches 173 configurations;
31 remain unbound. This count measures complete original-role declarations,
not completed user capabilities. The MobileSAM/YOLOv5 composition still lacks
its own complete scenario and must not inherit standalone MobileSAM acceptance.
The machine-readable `configuration-acceptance-mobile.json` retains each
configuration's original hashes/defaults, owners, declarations and open gaps.

The earlier original-SAM/SAM-HQ failure paragraphs are historical observations,
not proof of a current failure: later December 7/8 selected passes are already
recorded above. Their deleted artifacts and changed implementation identity
prevent promoting those historical passes to current complete acceptance.
The freshly regenerated MobileSAM receipts above establish only their stated
cases. Complete SAM/SAM-HQ variant and workflow qualification remains open.

The previous 12-failure strict check selected a task subset. The source-bound
inventory task selection, including SAM, currently reports 13 unqualified
accuracy contracts; the unrestricted `validate_all.py --full --offline` check
reports 54 on each backend. All stop at preflight with
`execution_started=false`; none is a completed full model matrix. See
`inventory-full-{cpu,cuda,vulkan}.json` and
`all-tasks-full-{cpu,cuda,vulkan}.json` in the same evidence directory.
No contract was excluded, weakened or replaced with finite/hash/backend-only
checks to obtain a passing verdict. Native Windows/macOS installation, real
service workflows, remaining original models and complete input/quantization
acceptance still prevent full parity and host-delivery completion.

The shared video consumer was then checked explicitly. `qSAM3/VideoTab` is
also compiled into qAnyLabeling; its catalog now excludes both original SAM
and SAM-HQ from the video-memory selector. Previously only SAM-HQ was excluded,
so adding MobileSAM exposed an unsupported video choice. The existing owning
filter and its header description were extended; no tracker implementation or
public ABI was duplicated. A temporary native widget probe compiled against
each actual plugin checks the entire video catalog against supported SAM2/3
families and excludes both still-image families. All three Xvfb/xcb runs per
major pass (`sam/video-probe-execution.json`). Both plugin targets are rebuilt;
affected video/plugin/MobileSAM workflows are repeated after this final filter
change. The earlier 264-execution receipt predates only this filter change.

The final post-filter workflow selection passes all four tests three times on
both majors (24 executions): plugin load/export/layout, video controls,
MobileSAM real inference and the strict plugin boundary. Both shared-plugin
native video catalog probes also pass three fresh Xvfb/xcb runs after the final
rebuild. See `sam/qt{5,6}-video-final.xml`, the corresponding raw logs (which
retain every CTest repeat), `final-video-tests.json` and
`video-probe-final-execution.json`. These receipts qualify the last shared
consumer change; they do not extend the selected workflows to all 204 models.

The earlier Hyper-YOLO/CC3M and PPOCR numeric selection was then rerun against
the MobileSAM candidate AICore identity: all 42 scenario/backend rows pass
again. Together with the 12 MobileSAM rows, 54 selected original-source rows
pass on CPU/CUDA/Vulkan with their existing independent numeric gates and two
fresh processes each. Current paths are `sam/requalified/{hyper,ocr}/`,
`sam/requalified-execution.json` and `sam/all-selected-numeric-tests.json`.
The 204-row acceptance JSON now references these later numeric and dual-Qt
workflow receipts. The 54 passing selected rows are distinct from the 54
unqualified contracts reported by the unrestricted full preflight.

### Current parity checkpoint — 2026-12-09

The pinned upstream source inventory is regenerated at revision
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. It contains 204 configurations
and 91 adapter modules. The current machine-readable acceptance ledger is
`/tmp/opencode/qany-original-sam-20261209/configuration-acceptance.json`; it
records each configuration's source hashes, defaults, owner, model roles and
open evidence. The ledger intentionally remains incomplete: the current
candidate has 185 declared bindings and nineteen configurations with unbound
source roles, and complete native Windows/macOS delivery, real service
workflows and host upgrade evidence are still open.

Five original Segment Anything encoder/decoder pairs are now source-preserving
local GGUF conversions with exact pinned source identities. Independent point
comparisons are exercised through the host CLI on both Qt majors. The point,
box, mixed and negative CPU, CUDA and Vulkan matrices run from the current
candidate; only rows with a passing validator receipt are
eligible for acceptance. The local conversions are validation assets and are
not published download artifacts until the host delivery and cold-cache model
workflow are qualified.

The original SAM encoder and quantized decoder paths now use the same Welford
normalization and separate affine operations as the pinned reference. The SAM
translation unit is compiled with `-ffp-contract=off` for GNU/Clang to prevent
compiler-specific contraction from changing dynamic quantization bytes. The
controlled FMA experiment changed 486 decoder values by up to 1.52587890625e-5
with contraction enabled; the fixed path was exact. The Qt6 portability rebuild
produced byte-identical host, AICore and plugin binaries. The Qt5 whole-library rebuild
changed its AICore binary identity despite byte-identical SAM objects. Mixed
identity runs remain unqualified; numerical requalification uses the frozen
post-rebuild runtime in `candidate-build/`, with its complete file digest
manifest in `immutable-candidate.json`.

A chat test fixture race was corrected by holding the delayed mock response
until both model-refresh requests and the busy state are observed. Three fresh
chat repetitions pass on each Qt major. The earlier full-suite failure remains in
its original receipt; this fix does not promote unrelated suite failures to a
full 49-case pass.

The unrestricted full validation preflight still reports 54 unqualified
accuracy contracts per backend, while the source-bound inventory selection
reports 13. These are contract failures before inference (`execution_started`
is false), not successful full matrices. No threshold was weakened and no
finite/hash/backend-only check substitutes for an independent accuracy
reference.


### Original CSL OBB continuation — 2026-12-09

The current manifest declares 182 of the 204 frozen configurations; the 22
remaining source bindings and all incomplete acceptance surfaces remain open.
This is a declaration count, not a completed-function count. Four original
YOLOv5 CSL checkpoints now have pinned source assets, source-preserving F32
conversions, local catalog identities and twelve independent source scenarios:
DOTA 1.5 medium, DOTA 2.0 medium, DroneVehicle nano and DOTA 1.0 small. Their
source confidence/IoU defaults are 0.25/0.2. The installed Python recipe uses
the existing `YoloSession.detect_oriented` owner with those defaults and the
pinned harbor fixture; no additional inference runtime is introduced.

All twelve CPU diagnostic cases pass against the frozen X-AnyLabeling ONNX
adapters: normal, zero-image and confidence 0.8 for each checkpoint. Normal
counts are 648, 628, 247 and 513, with maximum ordered vertex error below
0.00014 pixels. These explicit-path probes use the immutable pre-catalog
runtime; they do not qualify a subsequently rebuilt delivery artifact. Logs,
commands, source/conversion identities and reports are under
`/tmp/opencode/qany-original-sam-20261209/csl/`, with execution receipts in
`csl-numeric-cpu-execution.json` and `csl-extended-cpu-execution.json`.

The existing plugin workflow test now covers catalog defaults, ordered
replacement, reopening, source control visibility, confidence changes,
empty-image save and image restoration for these four entries. The source
YOLOv5OBB adapter does not expose a Classes control; the plugin must retain
that hidden state. Dual-Qt rebuilt workflows,
CUDA/Vulkan numerical rows, installed-wheel execution, published conversions
and native installation acceptance remain unqualified at this checkpoint.

### Standalone SAM-HQ source variants — 2026-12-09

The shared SAM owner now catalogs the original ViT-B, ViT-L float and ViT-H
quantized-source conversions alongside the existing ViT-L quantized source.
Their encoder/decoder inputs are pinned in the shared sample catalog; sixteen
point, box, mixed and negative-only scenarios use the independently captured
standalone `sam_hq.py` adapter. GroundingSAM captures are not interchangeable
with these standalone references. The existing generic Python `SamSession`
recipe and plugin prompt worker consume the same catalog; no parallel runtime
or plugin model table was added. The three new conversions are local-only
assets, with no fabricated download URL.

The initial ViT-B diagnostics meet all four numeric gates. ViT-H quantized
source meets the point, box and mixed gates but fails negative-only prompting:
mask IoU 0.8668122270742358 (required 0.98), mask-score error
0.014244705438613892 (maximum 0.005). A zero probe exit only means the probe
ran; `samhq-new-cpu-qualified.json` records this numeric failure. It remains
open while encoder/decoder isolation is performed, without threshold changes.

The CSL/SAM-HQ catalog rebuilds pass the seven public ABI, asset, catalog,
inventory and strict plugin-boundary tests on both Qt majors. CSL host CLI
inference passes for all four original models on both Qt majors using the
catalog defaults; its Qt6 GUI workflows pass three real-GL repetitions. The
existing Python extension passes four recipe signatures and four real CSL
inferences when loaded with the rebuilt private AICore runtime, whose loaded
path and hash are checked. This is build-tree compatibility evidence, not an
installed-wheel release. Evidence is under
`/tmp/opencode/qany-original-sam-20261209/`, including
`csl-hq-contracts-qt5.xml`, `csl-hq-contracts-qt6.xml`,
`csl/python-compatibility.xml` and `csl/python-compatibility-identity.json`.

The original-SAM CPU attempt had twenty passing numeric rows but a failing
whole-run verdict because its shared manifest changed during execution. That
attempt is retained in `frozen-manifest-mutated-attempt/`; requalification uses
the independent `frozen-validation-manifest.json`. GPU runs interrupted by
insufficient free VRAM remain failed/incomplete in
`frozen-resource-interrupted-attempt/`; serial retries do not qualify any row
until their own validator receipts pass.

### CSL qualified subset and interrupted continuations — 2026-12-09

The rebuilt CSL candidate now passes all twelve CPU source scenarios. Five
empty-output scenarios require exactly zero reference and candidate objects,
zero unmatched objects and stable repeated output. Pairwise IoU is undefined
for those empty sets; all nonempty geometric and score limits are unchanged.
The original failed contract attempt remains in
`csl/invalid-empty-contract-attempt/`. Both Qt majors pass three real-GL
repetitions of all four model workflows. All 32 saved results (eight CLI and
24 GUI) retain the original ordered labels, vertices, directions and scores.
The final receipts are `csl/delivery/cpu/validation.json`,
`csl-saved-original-comparison.json` and `csl-qt{5,6}-{1,2,3}.xml` under the
evidence root above. These are selected Linux workflows, not 204 completed
configurations or three-platform delivery.

The subsequent resource-convergence instruction terminated all 34 selected
background processes, including model workers, GUI workers and waiting
controllers. Original-SAM CPU and standalone SAM-HQ CPU full runs, both
encoder-isolation experiments and unfinished SAM-HQ GUI repetitions are
`interrupted`; none counts as a passing gate. The Vulkan retry had already
failed with five passing rows and fifteen insufficient-VRAM skips and retains
its failed verdict. `resource-convergence/interruption.json`,
`termination-verification.json`, `preserved-evidence.json` and
`rerun-queue.json` retain process identities, termination verification, log
hashes and restart obligations. The completed CSL receipts remain intact.

Every new local heavy command uses the shared foreground `paseo-heavy` entry:
one slot across workspaces, at most six logical CPUs, model jobs and CTest
parallelism one, inference threads at most four and build jobs four. No
background continuation is started inside that entry. Resource-limited runs
do not support performance claims. The first serial retry checks the SAM-HQ
ViT-H normalization hypothesis: model width must not invent a fused-normalizer
metadata value absent from the original export. The one-line loader deletion
is pending numeric qualification and is not a verified fix at this checkpoint.

The first foreground serial diagnostic subsequently passes all four ViT-H
prompt cases after that deletion: every mask IoU is 1.0 and the negative-only
mask-score error is 0.000001043081283569336. The original 0.98 / 0.005 gates
are unchanged. `serial-20261209/normalization-fix.json` records the source
and diagnostic-runtime identities; `samhq-source-normalization/result.json`
records all four observations. This establishes the normalization cause in
the isolated runtime. Fresh Qt5/Qt6 application builds, numeric matrices and
GUI qualification are still required and remain separate receipts.

### Guarded rerun entries and fresh dual-Qt builds — 2026-12-09

The corrected SAM-HQ loader is now built into fresh Qt5 and Qt6 candidates;
all seven focused ABI, catalog, asset, inventory and plugin-boundary checks
pass on each Qt major. The native candidate freezes the entire rebuilt bin
closure, including the current CVPluginAPI, in
`serial-20261209/native-runtime-closure.json`; the corresponding Qt6 identity
is `serial-20261209/qt6-runtime.json`. This supersedes the earlier mixed
CVPluginAPI closure for subsequent runs, without rewriting old receipts.

The executable rerun entries are `serial-20261209/run_numeric.py` (jobs one,
four inference threads) and `serial-20261209/run_gui.py` (serial CTest and
three sequential repetitions). Both require the shared foreground slot.
The Qt6 GUI entry applies the launcher CPU list and explicit thread limits
to its individual Docker exec, verifies affinity inside the container and
then replaces that process with CTest. It does not change container-wide
resource settings. Exit 125 is incomplete. The actual command arrays are
recorded in `serial-20261209/gui-qt6-commands.json`.

Historical temporary entries, including `run_matrix_frozen.py`,
`run_delivery_numeric.py` and `run_samhq_gui.py`, now refuse execution with
exit 125; their original bytes and SHA-256 values remain archived as text.
`resource-convergence/entry-audit.json` lists all active and retired paths,
and `review-checks.json` records the six no-child retirement checks. The
rerun queue now explicitly includes ten obligations, including the prior
MobileSAM, Hyper/CC3M and OCR GPU regressions. Pending entries remain
incomplete. Numeric and GUI receipts on the fresh candidates are separate
from the successful build and contract receipts.

### MobileSAM native batch composition — 2026-12-10

`ANYLABEL_INFER TASK yolov5-sam-mobile` is now registered alongside the GUI
recipe. The command resolves `yolov5s-source-f32.gguf` through the YOLO model
catalog and `sam-mobile-source-f32.gguf` through the original-SAM catalog,
preserving the upstream 0.25 confidence and 0.45 NMS defaults. A detector
filename mismatch is rejected before inference. The real MobileSAM path
checks this HELP/LIST_MODELS contract before its GUI run; the focused CTest
output was 1/1, while the outer guarded run is INCOMPLETE (exit 125) because
resource cleanup observed an adopted historical zombie. See
`/tmp/opencode/qany-mobile-sam-20261210/batch/ctest.json` and the corresponding
build logs. This is a composition closure, not a 204-row or Qt6 acceptance.

### Video sidecar basename binding — 2026-12-10

The native `saveVideoSidecar` path now normalizes `video` to the actual video
basename before atomic serialization, matching upstream `save_sidecar` even
when a direct caller supplies stale metadata. `test_video_sidecar` covers the
regression, creates missing parent directories before the atomic write and
uses Python-compatible ties-to-even frame rounding at half-frame boundaries.
This is a narrow format fix and does not change the open 204-row, full-model,
service or Qt6 acceptance status.

### YOLOv5-MobileSAM canvas parity — 2026-12-10

The frozen `yolov5s_mobile_sam_vit_h.yaml` config sets `max_height=682` and
`max_width=1024`; standalone original SAM defaults to a 684-row canvas. The
shared original-SAM C API now exposes the input height, defaults to 684, and
qAnyLabeling selects 682 only for its YOLOv5-MobileSAM task. The affine input,
prompt scaling and mask restoration use the configured height, while SAM-HQ
and all existing callers retain 684. The original ONNX adapter and config
hashes are pinned in the reference runner.

Point, box, mixed and negative prompts for both 682 and 684 passed independent
CPU ONNX comparisons on CPU/CUDA/Vulkan, two process attempts per row. All 8
rows per backend (24 total) pass unchanged gates (`min_mask_iou=1.0`, maximum
mask-score error below `1.02e-6`, box error 0). The four 682 prompt cases are
registered in `benchmarks/aicore/gates/validation_manifest.json` with their
captured reference digests; they remain partial composition coverage because
their numeric probe does not run YOLO detections. The real YOLOv5/MobileSAM
GUI composition passes three Xvfb repetitions in Qt5 and three in Qt6; each
run preserves the five upstream detections and selected polygon/default
controls. The four registered 682 prompt rows now pass the checked-in manifest
on CPU, CUDA and Vulkan (12/12 rows, two inferences per row), matching manifest
SHA-256 `7cf394c7ecf28808ae084d8239749e829e68319cddb9d538dfe941f07abbfa8e`
and the candidate runtime identity. They test SAM geometry only, not the YOLO
detector or the end-to-end composition. Focused SAM C API and plugin protocol
tests pass on both Qt majors. A first Qt6 GUI launcher
attempt is retained as INCOMPLETE because it assumed the test binary lived in
`bin/plugins`; the corrected runner discovers the actual CMake target path
and passes all three repetitions. Full SAM variants, complete image and
quantization matrices, and 204-row parity remain open. Receipts and raw reports
are in `/tmp/opencode/qany-mobile-geometry-20261210/`.

## 2026-12-11: Wave 1 and Wave 2 interaction parity

Reference: local X-AnyLabeling-GGML revision
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. The upstream files were read
before implementing each slice. All edits stay in qAnyLabeling; public AICore
bindings and CMake source lists are unchanged.

Wave 1 aligns selected-region OCR Skip Det (preserving unselected and locked
annotations), GroundingSAM mask fineness/epsilon, video and remote-video batch
review-status behavior without erasing saved image-batch preferences, ordinary
edit Escape deselection, local embedded prompt controls/Box threshold wording,
prediction busy-state freezing, and SAM2 AMD pointer coalescing/cancellation.
AMD has one inference in flight and reuses the worker-owned image embedding.
Its lifecycle tests cover movement throttling, coalescing and clean reset;
complete real-model AMD mask/visual parity remains outside these receipts.

Wave 2 gives Ctrl+G its own dataset Overview dialog; Navigator/F9 remains
separate. The 1-based inclusive range updates live, reads project sidecars and
uses the current canvas for unsaved geometry, counts supported shape types by
label with totals, and exports UTF-8 RFC-4180 CSV with atomic writes and clear
read/write errors. The public invokable `exportOverviewCsv` is the programmatic
export path while Overview is open. Classifier statistics now has four KPI
cards and count/percentage/progress-bar distribution rows, using true image
flags and the labeled-image denominator across modes. As upstream does,
Multi-Task hides the category tools (including Statistics); it does not
introduce an object-attribute statistics action.

Model Browser accepts GGUF/YAML/YML. `importCustomModelRecipe` uses the shared
YAML parser, resolves relative paths, projects supported adapter types onto
existing native catalog templates, preserves display names (disambiguating
collisions), thresholds and class filters, and restores them through existing
custom-model settings. Unsupported adapters, non-GGUF/missing/unreadable
weights, invalid thresholds and conflicting known catalog filenames fail
explicitly. Import integrity checks validate GGUF magic/minimum size, as the
existing raw-GGUF importer does; they do not prove architecture or numerical
parity. The actual native loader remains authoritative for arbitrary custom
weights. Template-owned companion models remain catalog-owned.
Depth Anything V2 has no matching template in this build and is rejected;
it is never substituted with Depth Anything V3. SAM3's upstream Meta.widgets
still enables text/send and comments out visual prompts, so Wave 2 adds no
SAM3 visual buttons.

The three locale catalogs cover all 29 added source strings (87 translated
entries), with XML parsing, placeholder checks and zero missing/duplicate/
unreferenced added entries. Point-cloud mapping currently has 368 rows:
247 covered / 114 adapted / 7 excluded / 0 gap. The source/owner checker is
static evidence; the 114 adapted rows retain host/subset limitations and
complete GL visual parity remains open.

Verification commands and final receipts are recorded below. This UI work does not close the plan's 11 missing AICore
family findings or six unverified-binding findings; those counts identify the
plan's baseline, not a fresh model acceptance inventory. Existing dated
family corrections in this audit remain authoritative. Original-source visual
screenshots, full model/backend/quantization matrices, Qt6 and installed-wheel
acceptance are outside this local Qt5 scope.

Qt5 acceptance: six existing targets rebuilt successfully, eight focused CTests
passed with zero failures and zero skips, and outer `paseo-heavy` exit 0.
The Python entry is an owned Linux child subreaper; it reaps the Xvfb/test
children before returning. The final receipt confirms no surviving owned
children. Heavy steps execute serially inside one slot; no Qt6 or full-build
commands were run. Exact outer command:

```bash
/home/ludahai/.local/bin/paseo-heavy -- python3 /tmp/opencode/wave2/run-acceptance.py > /tmp/opencode/wave2/acceptance-final.log 2>&1
```

The entry runs `/tmp/opencode/wave2/build-existing.sh` and then CTest. Its
scoped build commands, from `build_app`, are:

```bash
for target in QANYLABELING_PLUGIN test_qanylabeling_canvas test_qanylabeling_plugin test_qanylabeling_remote test_qanylabeling_run_path test_qanylabeling_wevisone; do
    make -j4 "${target}_autogen/fast"
    make -j4 "${target}/fast"
done
```

These existing generated targets explicitly refresh MOC and translations and
compile/link without triggering the unrelated benchmark CMake regeneration
failure; they do not add sources or alter any CMake files. The test command,
with `CLOUDVIEWER_TEST_RUN_HEAVY=1`, `OMP_NUM_THREADS=4` and
`OPENBLAS_NUM_THREADS=4`, is:

```bash
ctest --test-dir /home/ludahai/develop/code/github/ACloudViewer/build_app -j1 --output-on-failure --output-junit /tmp/opencode/wave2/ctest-clean.xml -R '^test_qanylabeling_(canvas|plugin|remote|remote_controls|remote_marks|ocr_run_path|wevisone|mask_polygon)$'
```

`clang-format --dry-run --Werror` passes on all ten Wave 1/2 C++ headers and
sources; its fully expanded command, the clean scoped `git diff --check`,
translation audit and point-cloud checker commands/exit codes are recorded in
`/tmp/opencode/wave2/source-checks.json`. Wave 1's corresponding outer entry,
`/home/ludahai/.local/bin/paseo-heavy -- python3 /tmp/opencode/wave1/run-acceptance.py`,
also passed eight focused CTests with outer exit 0
(`/tmp/opencode/wave1/ctest-clean.xml`). Wave 2 additionally validates the
actual Ctrl+G shortcut, separate Navigator, live unsaved canvas counts, range
updates, exact escaped CSV and write errors, classifier KPI/bar counts, relative
GGUF YAML import/defaults/classes, reload and explicit incompatible-weight,
missing-family, threshold and catalog-family mismatch rejection.

Earlier Wave 2 attempt 1 is retained as incomplete: its GUI callback fired
before the shortcut opened Overview, leaving that test waiting; the owned
test process was terminated and the outer command returned 8. Correcting the
test timer ordering yielded a 1/1 plugin pass (outer 0, attempt 2), followed
by the final 8/8 pass above. None of those earlier incomplete results is
counted as final acceptance. Logs, JUnit XML, exact file list and remaining
boundaries are in `/tmp/opencode/wave2/report.json` and adjacent artifacts.


## Wave 3 runtime controls, interaction audit and Phase 3 dispatch — 2026-12-11

This section supersedes the earlier point-cloud inventory and AMD acceptance
limits for this local Qt5 run. Source truth remains upstream
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`; no AICore, qSAM3, CMake or
benchmark source is changed in Wave 3. Existing staged/unstaged Waves 1/2
remain in place.

### Inline download lifecycle

Read `auto_labeling.py:1025–1118` and the UI download row before changing the
existing window owner. The model panel now owns `AnnotationDownloadRow`,
`AnnotationDownloadLabel`, `AnnotationDownloadProgress` and
`AnnotationDownloadCancel`. It shows before each native download dispatch
(including synchronous cache hits), displays shared formatted byte progress,
uses 0–100 for a known total and 0–0 for an unknown total, and hides on every
finished result. Cancel calls the shared downloader and clears run-after-
download, automatic-mask and pending-prompt continuations; an active batch
also receives its cancellation request. The downloader's real `isBusy()`
participates in the existing control freeze, while inline Cancel stays usable.
No second downloader or invented model binding is introduced.

The plugin GUI regression drives a real owned downloader against loopback,
injects known/unknown progress through its production signals, checks control
freezing, cancels and checks success/failure completion hiding. It explicitly
selects the window's direct child downloader, since the chat widget owns a
separate one. Wave 3 introduces **zero new translation source strings**:
the button reuses `AnnotationWindow::tr("Cancel")`, already translated in
all three locale catalogs. Fresh source extraction also rechecks all 29
Wave 2 additions for reference, translation, duplicates and placeholders.
This is an added-string audit, not a claim that all historical catalog entries
have been reconciled.

### Real SAM2 AMD receipt

The SAM2 run-path now exercises the actual checkable AMD button, an initial
positive point and eight rapid pointer moves exceeding five image pixels.
It waits for the throttled/coalesced inference, requires non-empty polygon
geometry, checks one additional request, and verifies public SAM timing
`preprocess_ms == 0` on the accepted result. The native cache owner sets this
field to zero on a matching image-content/dimensions/neck cache hit; the test
therefore checks image-embedding reuse, not just repeated graph execution.
Toggle-off and Escape both prevent later pointer moves from scheduling work
and Escape clears marks. Existing worker cancellation/generation guards and
four-thread inference limits continue to own execution.

The locally cached model is
`/home/ludahai/cloudViewer_data/extract/sam3_models/sam2.1_hiera_tiny_q8_0.gguf`
(42,597,504 bytes), SHA-256
`601e539ae95ac79753f6f35f9f76783708ffaaa842aa89f35d11431e92ecb839`.
`AnnotationInference::samEncodeMs` and the window's
`samEncodeMilliseconds` property expose the existing public timing for this
regression; neither changes the AICore ABI. This single CPU/q8 fixture is not
acceptance for every SAM2 model/backend/quantization or video propagation.

### Video workflow boundaries

Read the complete `segment_anything_2_video.py`, the Open Video action in
`label_widget.py`, `utils/video.py`, the batch video branch, native
`Video*.cpp`, the window's video entry and the reused qSAM3 tracker owner.
Upstream Open Video extracts a frame folder (with explicit overwrite
confirmation); SAM2 video requires numerically ordered JPEG frames, owns
image/camera predictors, object prompts/IDs, reset-tracker state, preserve-
existing/replace semantics and mask fineness. Initial propagation registers
objects before subsequent frames produce their label/group-linked contours.
These semantics must not be inferred from an unrelated video classifier test.

Native tracking intentionally enters the existing dedicated qSAM3 VideoTab,
which offers native SAM2 tracking; qAnyLabeling `Video*.cpp` instead owns
video classification/temporal segments, datasets and sidecars. Wave 1 already
prevents review-status skipping for remote video batch and preserves saved
image-batch preferences. There is no newly proven low-risk video defect to
patch in this pass. Exact frame-folder propagation into ordinary annotation
JSON, stable upstream object/group IDs, reset/preserve-existing and fineness
interaction in that workflow remain structural integration boundaries;
rewriting the shared tracker outside this plugin is outside Wave 3 authority.
The three focused video CTests are regression evidence for their named native
owners, not a source-framework SAM2 video numerical/interaction oracle.

### Audit of every adapted point-cloud row

All **114** original adapted entries and their native owners/notes were
reviewed. Starting creation was a confirmed interaction difference:
`pointcloud/detection.py:755–784` initializes the main preview from the current
global pointer immediately, while native creation waited for a subsequent
move. The existing window now initializes only the main view after focus,
matching upstream. `CreationStartsAtCurrentPointer` checks immediate preview,
no committed edit and cancellation. `DeleteUnselectedKeepsSelectionAndCount`
adds the previously absent assertion that deleting another cuboid preserves
selection/count, with Undo and selected-object deletion checks; the native
behavior was already correct. These two rows are promoted only after adding
their owning tests.

The current map is **368 = 249 covered / 112 adapted / 7 excluded / 0 gap**.
Earlier 247/114 inventories are dated snapshots. A zero `gap` field means
all declarations have an owner/disposition; it does not mean identical visual
or complete behavioral coverage. The static map checker does not execute
comparison scripts or prove screenshots match.

Concrete remaining plugin-interaction **coverage candidates**, rather than
confirmed bugs, include:

| Upstream test / area | Remaining isolated assertion or workflow |
|---|---|
| `test_copy_across_frames_and_output_directory` | Current owner checks copy/paste on one frame; cross-frame/output-directory preservation needs its own exercise |
| `test_cuboid_autosave_does_not_write_point_labels` | Cuboid autosave is asserted, point-label non-write is not |
| Overview drag / side-view focus / expanded-view edit | Selection retention during orbit, manual animation interruption and editing while expanded are not all isolated |
| Class deletion and camera clearing/task changes | Other-task class retention, calibration-change clearing and camera configuration retention across tasks need independent assertions |
| Brush cancellation / filter snapshot / color cache | Whole path commit is covered; cancelled strokes, frozen filter snapshot and color-only cache reuse need isolated checks |
| Multi-camera scroll and geometry persistence | Two sources are covered, not every >3-source scroll case; some synthetic cuboid comparisons omit save/reload |
| Frame replacement/save veto and unknown IDs | Some mapped owners cover only a subset of cancel/save-failure, load variants or unknown-ID branches |

Other adapted rows intentionally use native surfaces: QSaveFile failures
instead of Python fsync/os.replace injection; public index vectors instead of
NumPy boolean masks/read-only arrays/SelectionSnapshot; integer brush radii
instead of injected NaN; float32 GL geometry instead of fabricated float64
depth/owner snapshots; synchronous cancellable dataset dialogs instead of a
Python worker-join seam; host toolbar/dialog layout instead of exact upstream
widget placement. Qt5 cannot pre-render a hidden QOpenGLWidget, and the native
missing-GL path reports an error rather than constructing a software renderer.
Pixel/gesture comparisons and complete original-source GL screenshots remain
open. A row marked adapted is retained unless all of its source assertions
have an equivalent verified native test; it is not silently relabeled covered.

### Phase 3 readiness and dispatch

The complete per-configuration URL/asset-role, source hash, bounded cache,
architecture/pre/postprocessing, missing operator/ABI work and staged execution
matrix is appended to [MODEL_MATRIX.md](MODEL_MATRIX.md#phase-3-porting-readiness--2026-12-11).
The frozen “11 missing families” count actually describes **11 configurations
across nine adapter families**, plus six unverified configurations. All 17 YAML
hashes match the baseline; none of those bindings is closed by a readiness
plan. Zero exact-basename candidates were found for 34 unique active asset
URLs in the declared cache roots; renamed/unmounted files and remote URL
availability are not certified.

Dispatch Phase 3A.0 source acquisition/operator inventory, then plain EdgeSAM,
SAM-Med2D and EfficientViT L0/L1 in the SAM owner. Follow with detector/pose
compositions, CLRNet/UPN, and custom-op/composition-heavy InternImage/GeCo/
legacy YOLOE. Qualify the two services, six-role SAM3 export and TensorRT source
identity independently. The D-FINE graph executor is reusable internal
machinery with restricted loader/converter contracts, not an arbitrary ONNX
loader. Each family still needs exact assets, original-framework numeric
fixtures, converter/catalog/digests/validation coverage, supported backend and
quantization gates, and additive typed APIs only where necessary. No Phase 3
AICore implementation or permission/configuration change occurs in Wave 3.

### Wave 3 Qt5 verification

The final Qt5 receipt is `/tmp/opencode/wave3/acceptance-final.log` with
JUnit `/tmp/opencode/wave3/ctest-clean.xml`: ten configured targets compile/link,
13 focused CTests pass, zero failures, zero CTest or embedded GTest skips,
and outer `paseo-heavy` exit 0. The point-cloud registration runs 158 native
GUI cases including the two new regressions; the full output is retained in
`/tmp/opencode/wave3/LastTest-final.log`, since CTest truncates successful
JUnit output. The owned Linux child subreaper reports all children reaped
before releasing the heavy slot. This says nothing about unrelated processes
owned by other desktop sessions.

Exact outer entry (one slot, sequential build and tests):

```bash
/home/ludahai/.local/bin/paseo-heavy -- python3 /tmp/opencode/wave3/run-acceptance.py > /tmp/opencode/wave3/acceptance-final.log 2>&1
```

The entry runs the following existing generated Qt5 targets from `build_app`:

```bash
for target in QANYLABELING_PLUGIN test_qanylabeling_canvas test_qanylabeling_plugin test_qanylabeling_remote test_qanylabeling_run_path test_qanylabeling_wevisone test_qanylabeling_pointcloud_ui test_qanylabeling_video_ui test_qanylabeling_video_dataset test_qanylabeling_video_sidecar; do
    make -j4 "${target}_autogen/fast"
    directory=plugins/core/Standard/qAnyLabeling
    if [ "$target" != QANYLABELING_PLUGIN ]; then directory="$directory/tests"; fi
    make -f "$directory/CMakeFiles/$target.dir/build.make" "$directory/CMakeFiles/$target.dir/depend"
    make -j4 "${target}/fast"
done
```

Refreshing each generated `depend` rule is necessary: `/fast` alone does not
refresh the compiler header dependencies. This rebuilds every consumer of
changed class/worker layouts while avoiding unrelated root benchmark CMake
regeneration. No CMake file is modified. The focused command uses
`CLOUDVIEWER_TEST_RUN_HEAVY=1`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`
and the existing run-path's four-thread CPU backend:

```bash
ctest --test-dir /home/ludahai/develop/code/github/ACloudViewer/build_app -j1 --output-on-failure --output-junit /tmp/opencode/wave3/ctest-clean.xml -R '^test_qanylabeling_(canvas|plugin|remote|remote_controls|remote_marks|ocr_run_path|wevisone|mask_polygon|sam_negative_run_path|pointcloud_ui|video_ui|video_dataset|video_sidecar)$'
```

`python3 /tmp/opencode/wave3/check-source.py` records fully expanded commands
and exits in `source-checks.json`: `clang-format --dry-run --Werror` on all
14 currently modified C++/H files (including Waves 1/2), scoped
`git diff --check`, three XML/added-string audits, and
`python3 plugins/core/Standard/qAnyLabeling/tests/check_pointcloud_upstream_map.py --upstream /home/ludahai/develop/code/github/dl/X-AnyLabeling-GGML --fail-on-gap`.
All return 0. The staged scoped diff check also returns 0.

Earlier Wave 3 attempts are retained honestly: attempt 1 returned outer 2
from a misplaced local download lambda (fixed at its owning dispatch path);
attempt 2 returned outer 8 with four test failures, exposing stale header
consumers under `/fast` and the ambiguous downloader test lookup. Explicit
dependency refresh and direct-child lookup corrected those causes. Attempt 3
then passed 13/13 with outer 0. The final run repeats 13/13 after strengthening
the AMD test to require a successful result status and a valid timing property.
Failed attempts are not acceptance receipts. Exact Wave 3 file deltas,
commands, exits and remaining boundaries are in `/tmp/opencode/wave3/report.json`.

Remaining acceptance surfaces are original-asset/operator qualification and
implementation for the 17 configurations, source-equivalent SAM2 video frame-
folder integration, the 112 adapted point-cloud subsets/surfaces, full original
GL screenshot/gesture parity, all-model/backend/quantization matrices, Qt6 and
installed wheels. No performance or complete upstream parity claim follows
from this local Qt5 run.


### Phase 3A execution receipt — 2026-12-11

This execution follows the authorized SAM-Med2D-first order, superseding only
this run's ordering in the earlier readiness plan. Frozen upstream remains
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. SAM-Med2D is verified locally as
F32 on CPU/CUDA and through the loaded Qt 5.15.2 plugin; this is not full
configuration/backend/quantization/visual acceptance. EdgeSAM has complete
original-source inventory and independent CPU references, with no partial
native implementation introduced.

Implementation extends existing compiled owners: `sam3.cpp`/`sam3.h` implement
Med2D hparams, adapters, normalization/geometry and decoder/restoration;
`sam3_capi.cpp` owns additive model dispatch, local catalog and cancellation;
`sam3_capi.h` adds enum value 5 without layout/signature changes, and
`asset_digests.h` pins the converted artifact. The existing offline
`convert_samhq_gguf.py --family sam_med2d` validates the exact encoder/decoder
SHA-256 pair before writing, emits `general.architecture = sam_med2d`, retains
all learned tensors as F32, then verifies tensor shape/count/checksums.

`AnnotationWindow.cpp` extends the existing YAML and catalog picker path;
`AnnotationWorker.cpp` reuses public `sam3-pvs` inference and source contour
rules. `test_run_path.cpp --sam-med2d <fixture.json>` loads the real Qt5 plugin
and compares nonempty point/box polygons against independent geometry.
`test_sam3_capi_contract.cpp` extends the existing unpublished-local URL
expectation to `sam-med2d`. No new C++ source, shared library or CMake file was
added. Existing staged content and concurrent benchmark/wheel edits were
preserved; `/tmp/opencode/phase3a/before/` and `preservation.json` record this.

Reproducible source/reference/conversion entry points (each heavy command
runs serially through the foreground queue; never nest the wrapper):

```bash
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a/reference_edge.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a/reference_med.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 core/AICore/tools/convert_samhq_gguf.py --family sam_med2d --encoder /tmp/opencode/phase3a/assets/sam-med2d_b.encoder.onnx --decoder /tmp/opencode/phase3a/assets/sam-med2d_b.decoder.onnx --output "$HOME/cloudViewer_data/extract/sam3_models/sam-med2d-vit-b-source-f32.gguf"
```

The converter defaults to the pinned Med2D pair and rejects digest overrides
that do not match it. Adjacent `.source.json` is the round-trip receipt.
Reference harnesses and fixtures remain local acceptance artifacts, not a
second production inference path.

Build entry `build-core.sh` refreshes generated dependencies then runs
`make -j4 AICore/fast`. `run-plugin.py` rebuilds affected plugin consumers via
`build-plugin.sh` (autogen, explicit `depend`, `make -j4 <target>/fast`), runs
`ctest --test-dir /tmp/opencode/phase3a/ctest -j1 --output-on-failure
--output-junit /tmp/opencode/phase3a/ctest-qt5.xml`, and owns/reaps only its
Xvfb/test descendants using a Linux child subreaper. The external overlay
copies existing focused registrations and adds the new real Med2D case,
avoiding unrelated broken root benchmark CMake regeneration. No persistent
registration was added; integrate it into the existing test/benchmark owners
when that scope is reopened.

Final combined CPU/build/plugin gate (`final-gates-v3.log`, outer exit 0):

```bash
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 bash -c 'set -e; cd /home/ludahai/develop/code/github/ACloudViewer/build_app; make -f core/AICore/tests/CMakeFiles/test_sam3_capi_contract.dir/build.make core/AICore/tests/CMakeFiles/test_sam3_capi_contract.dir/depend; make -j4 test_sam3_capi_contract/fast; python3 /tmp/opencode/phase3a/build-diag.py; export LD_LIBRARY_PATH=/opt/qt515/lib:/home/ludahai/develop/code/github/ACloudViewer/build_app/bin; python3 /tmp/opencode/phase3a/numeric.py; python3 /tmp/opencode/phase3a/run-plugin.py'
```

CUDA comparison uses the matching installed runtime and refuses CPU fallback:

```bash
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a/run-cuda.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a/run-cuda.py /home/ludahai/develop/code/github/ACloudViewer/build_app/bin/libAICore.so
```

Both CUDA entries exit 0 (`cuda-gate-v2.log`, `cuda-production.log`) and leave
no compute process in the postflight audit. `run-cuda.py` sets
`LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:/opt/qt515/lib:<repo>/build_app/bin`.
The earlier attempt's old cudart could not load `libggml-cuda.so`; that failed
attempt is retained as `cuda-gate.log`, not counted as passing evidence.
CPU/CUDA metrics, pins and achieved scope are in the appended MODEL_MATRIX.md
receipt; machine-readable summaries and exact exits are in
`/tmp/opencode/phase3a/report.json` and `source-checks.json`.

Remaining: Qt6 SDK/build trees are absent (the historical Qt6 tree points at
removed `/tmp/acv-parity-qt6-src` and Qt 6.5.3 SDK); Qt 6.4/6.10 trees are also
absent. Thus the cross-Qt compatibility gate is incomplete. Vulkan, additional
quantizations, full visual/gesture parity, installed wheels and benchmark-owned
full-matrix registration are not verified. No timing/speedup claim is made.
EdgeSAM has a complete source/fixture handoff and no half-finished native code.

### Phase 3A.2 EdgeSAM implementation and receipts — 2026-12-11

Plain `edge_sam-r20231213` now extends the existing SAM compiled owners in
`libAICore`; no new translation unit, library or CMake registration is added.
Public/private enum value 6 is additive; public structs/signatures are unchanged.
`convert_samhq_gguf.py --family edge_sam` validates the exact frozen source pair,
preserves 387 F32 tensors, records architecture `edge_sam`, and verifies tensor
count/shape/SHA round trips. Model cache, catalog and asset digest ownership
remain shared; unpublished local GGUF URL is NULL. The frozen FPN projections
126/127 have no biases and are registered accordingly.

Source pins: encoder
`8d35ad4c6618f8a0ee9bade08920e266759e3f33fe15cb2d2b3655359e3fad26`,
decoder
`bb4eb4f915ad63ef48a5903a1f0db3019bc7055c17076feffe857f5e17bc59b6`.
Local `edge-sam-source-f32.gguf`: 38,247,808 bytes, SHA-256
`d6109b200bd3cd35446d3e78050f6f6714e8a72f6d60a5da8ae1dabf736642bd`.

```bash
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 core/AICore/tools/convert_samhq_gguf.py --family edge_sam --encoder /tmp/opencode/phase3a/assets/edge_sam_encoder.onnx --decoder /tmp/opencode/phase3a/assets/edge_sam_decoder.onnx --output "$HOME/cloudViewer_data/extract/sam3_models/edge-sam-source-f32.gguf"
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a2/run-final-gates.py
```

Both completed commands exit 0 (`conversion-v2.log`, `final-gates.log`). The
final script serially builds the temporary diagnostic library, compares seven
CPU/CUDA ORT cases, builds production `libAICore`, repeats production CPU/CUDA
checks, extracts independent plugin contours, builds plugin/tests, and runs
nine focused Qt5 CTests. `final-gates.json` records exact child argv/exits.
`build-core.sh` refreshes dependencies and uses `make -j4 AICore/fast` to avoid
unrelated root CMake regeneration. The plugin build uses existing autogen/
depend/fast targets at -j4. CTest executes -j1 through the external
`/tmp/opencode/phase3a2/ctest` overlay, writing `ctest-qt5.xml`. The runner owns
and reaps only its test/Xvfb descendants; no foreign PID is touched.

| Backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum all-candidate logit absolute error | Maximum raw IoU-head absolute error | Maximum stability absolute error |
|---|---|---|---|---|---|---|
| CPU F32 | 1.0 | 0.9999999999976039 | 3.5762786865234375e-06 | 9.72747802734375e-05 | 5.960464477539062e-07 | 0.0 |
| CUDA F32 | 1.0 | 0.9999999999971668 | 4.0531158447265625e-06 | 9.822845458984375e-05 | 5.960464477539062e-07 | 0.0 |

All seven final masks are bit-identical to CPU ORT on both backends. The public
F32 stability score error is <=2.8923688222270982e-08. Preprocessing is exact;
stability selection and all four decoder outputs are independently checked.
Production CPU/CUDA pass cache reuse (`preprocess_ms == 0`), dimension/content
reset, pre-request/in-flight cancellation with no result, and reload. CUDA
uses `/usr/local/cuda-11.8/lib64`, asserts CUDA0, and saves clean pre/postflight
compute-process audits. Resource-capped times do not establish performance.

`AnnotationWindow.cpp` maps custom `edge_sam` YAML to the existing catalog
family and `sam3-pvs`; `AnnotationWorker.cpp` uses the additive type and existing
refined contour path. The shared source-SAM test covers Med2D and EdgeSAM via
`--sam-med2d` / `--edge-sam`. Loaded Qt5 EdgeSAM point/box polygon IoUs are 1.0;
all nine focused tests pass, zero failures/skips and outer exit 0.

Formatting dry-run, scoped staged/unstaged diff checks and converter py_compile
pass (`source-checks.json`). `preservation.json`, `before/`,
`modified-files.json` and `phase3a2.patch` preserve/review existing staged,
Wave 1-3 and Med2D work plus concurrent unrelated edits. No benchmark/CMake
source was edited. Failed early probes are retained and excluded from passes.
Machine-readable handoff: `/tmp/opencode/phase3a2/report.json`.

Remaining boundaries: Qt6 SDK/trees and full cross-platform compatibility,
Vulkan/Metal, additional quantizations, complete visual/gesture corpus,
installed-wheel qualification, public artifact publication, and durable test/
benchmark-matrix registration. Chinese-CLIP composition stays a separate task.


### Phase 3A.3 EfficientViT-SAM L0/L1 execution receipt — 2026-12-11

Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
This receipt covers `efficientvit_sam_l0_vit_h-r20230920` and
`efficientvit_sam_l1_vit_h-r20230920` as separate original exports. Enum value 7
is additive in both SAM owners; values 0–6, public C struct layouts and function
signatures are unchanged. All production inference remains in one `libAICore`
ggml runtime; ONNX Runtime is used only for independent offline references.

`AnnotationWindow.cpp` selects both local entries from the existing catalog,
maps `efficientvit_sam` recipes to `sam3-pvs`, and identifies exactly one L0/L1
variant from recipe name/model_path. Existing embedded SAM prompt controls are
reused. `AnnotationWorker.cpp` routes enum 7 through the existing refined mask
contour owner. The shared source-SAM loaded-plugin test accepts
`--efficientvit-sam l0|l1 manifest.json`; both catalog rows have focused CAPI
contract checks (family, size, digest, NULL URL). No parallel model table,
task library or public diagnostic interface was added.

The offline `--family efficientvit_sam --variant l0|l1` converter rejects
source digest overrides, validates the exact built-in source pair before
writing, stores explicit architecture `efficientvit_sam`, variant/stage/resize/
crop hparams, and round-trips every F32 tensor's shape and SHA-256. Adjacent
`.source.json` receipts record tensor inventories and checksums. Both files
live in `~/cloudViewer_data/extract/sam3_models/`; the single public catalog
family is `efficientvit-sam` and both download URLs stay NULL until published.
Converted tensor counts: L0 261, L1 311.

| Asset | Bytes | SHA-256 |
|---|---|---|
| `efficientvit_sam_l0_vit_h.encoder.onnx` | 122945733 | `9372e9883a4f14463c76d5cfe1b033dceffa88dc1b53b0abefa22d69c6590f92` |
| `efficientvit_sam_l0_vit_h.decoder.onnx` | 16391002 | `6337adb34eeee99e57e09d56164f5a05be7c567983e969586b1f9c66059b1ecb` |
| `efficientvit_sam_l1_vit_h.encoder.onnx` | 174388803 | `bfd8fe3c157a6971c83981987f5e899c7872137a79a788f24818c1eb872f2dab` |
| `efficientvit_sam_l1_vit_h.decoder.onnx` | 16391194 | `eff88fbe7ed23c15e1d028c8b94140f2579c2fa7ce8b17a0634801c9ed84c45e` |
| `efficientvit-sam-l0-vit-h-source-f32.gguf` | 139149248 | `00603b125425f3ce4c5f22403f63281f19fb58de9a890bc2454ce4bc7ecda995` |
| `efficientvit-sam-l1-vit-h-source-f32.gguf` | 190564224 | `0f37c33d61dd75067e668f119818d56acff7801677446ce705749723e3ac3b48` |

The pinned graphs, rather than assumed dynamic preprocessing, define this
port: uint8 RGB HWC input is transposed/cast, resized to **fixed 384x512** with
the exported `pytorch_half_pixel` arithmetic, rounded to even, cast to uint8,
normalized with ImageNet mean/std and zero-padded at the bottom to 512x512.
The coordinate calculation divides by the rounded F32 resize scale. This
distinction changes 37 input values in the non-square reference if replaced by
multiplication with a reciprocal. Native preprocessing matches all reference
tensor values exactly. Prompts still use the frozen Python longest-side 1024
round-half-up, independent x/y scaling. Decoder normalization epsilon is 1e-6.
The first of four mask scores receives `(point_count - 2.5) * 1000` before
argmax; selected low logits resize to 1024 square, crop to **fixed 768x1024**,
restore the original image size, and threshold at zero. These fixed export
semantics are deliberately preserved for non-square inputs.

Native encoder lowering includes fused/MBConv/depthwise/grouped convolutions,
export-order tanh GELU, multi-scale LiteMLA linear attention, bicubic FPN and
neck normalization. L0 and L1 have distinct 4/6 attention/stage depths and 4/8
neck depths. Each source encoder and decoder is independently pinned; their
decoder file digests differ and no decoder or model alias is assumed.

All downloads, conversions, model probes, builds and CTests ran serially
through one outer `paseo-heavy` wrapper per job, builds at -j4, CTest at -j1,
inference threads at most four. Successful final commands (outer exit 0):

```bash
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a3/acquire.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a3/reference.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a3/convert.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a3/augment-reference.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a3/run-diag-cuda.py
/home/ludahai/.local/bin/paseo-heavy -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 /tmp/opencode/phase3a3/production.py
```

The diagnostic command builds an instrumented temporary library and compares
both variants on CUDA. `production.py` rebuilds production AICore, reruns the
final CPU diagnostic plus production CPU/CUDA lifecycle/numeric checks, builds
the plugin/tests and invokes eleven CTests through `run-plugin.py`. Existing
Make dependency/autogen/fast targets avoid unrelated root CMake regeneration;
no new compiled translation unit or CMake edit was introduced.

Each variant has seven independent CPU ORT fixtures: positive point,
positive/negative point, box, mixed box/point, non-square RGB with padded row
stride, second same-sized image, and return to the first image. The original
unmodified frozen encoder/decoder classes execute in CPU ORT (four intra-op,
one inter-op thread); graph output taps separately capture preprocessing and
all four decoder logits/scores. Full original ONNX opset/domain/operator/
attribute/initializer/tensor inventories are in
`/tmp/opencode/phase3a3/inventory.json`; references and hashes are in
`/tmp/opencode/phase3a3/references/{l0,l1}/manifest.json`.

| Variant / backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum all-candidate logits absolute error | Maximum raw score absolute error |
|---|---|---|---|---|---|
| L0 / CPU F32 | 1.0 | 0.9999999999683008 | 1.214444637298584e-05 | 0.00167083740234375 | 1.4573335647583008e-05 |
| L0 / CUDA0 F32 | 0.9999829030603522 | 0.9999999999541795 | 2.0019710063934326e-05 | 0.00296783447265625 | 2.804398536682129e-05 |
| L1 / CPU F32 | 0.9999860633004892 | 0.9999999998791717 | 2.250075340270996e-05 | 0.0045680999755859375 | 2.9921531677246094e-05 |
| L1 / CUDA0 F32 | 1.0 | 0.9999999998297938 | 3.159046173095703e-05 | 0.0009050369262695312 | 3.2782554626464844e-06 |


Production `build_app/bin/libAICore.so` independently passes all fourteen mask/
score comparisons on CPU and explicit `cuda:0` resolved as `CUDA0`, plus cache
hits (`preprocess_ms == 0`), dimension and same-dimension content invalidation,
two-image reset, pre-request and in-flight cancellation returning no stale
result, and reload. CUDA uses `/usr/local/cuda-11.8/lib64`; before/after GPU
audits contain no compute processes and no foreign PID is touched. CUDA
fallback is not counted as a pass. The encoder's existing scheduler can place
custom normalization on its CPU support backend; this receipt does not claim
every operation executes on GPU. Diagnostic tensor exports exist only in the
temporary diagnostic library; they do not extend the production C ABI.

Loaded Qt 5.15.2 plugin point/box polygon IoUs against independent ORT/OpenCV
contours are L0 1.0/1.0 and L1
1.0/1.0. Eleven focused CTests pass,
zero failures/skips, outer exit 0, with owned test/Xvfb descendants reaped.
The selection includes SAM2.1 negative prompting, original SAM, SAM-HQ,
SAM-Med2D, EdgeSAM, CAPI, canvas, polygon and loaded-plugin regressions.

Machine-readable handoff: `/tmp/opencode/phase3a3/report.json`. Supporting
evidence includes `acquisition.json`, `inventory.json`, `numeric/{l0,l1}/
{cpu,cuda:0}/{diagnostic,production}/receipt.json`, CUDA pre/postflight audits,
`production-qt5-final.log`, `ctest-qt5.xml`, `source-checks.json`,
`preservation.json`, `modified-files.json` and `phase3a3.patch`. Formatting
dry-run, scoped staged/unstaged `git diff --check`, and converter `py_compile`
pass. The original staged patch is byte-identical; existing Wave 1–3, Med2D
and EdgeSAM code is extended in place. Unrelated concurrent edits are retained;
their current byte equality is not asserted. No unrelated benchmark/CMake,
wheel, workflow or depth file was edited by this task.

Acceptance is limited to these local CPU F32 / CUDA0 F32 / Qt5 point-box
checks. Qt6 production trees (6.4/6.10), native Windows/macOS, Vulkan/Metal,
additional quantizations, full visual/gesture corpus, installed-wheel
qualification and public GGUF publication remain unverified. The available
`build_app_qt6` is an isolated temporary Qt 6.5 harness, not a production
qAnyLabeling tree; it is not counted as the cross-Qt gate. New model CTests use
an external overlay because benchmark/CMake changes were explicitly excluded;
durable registration is deferred. Resource-capped timings establish no
performance claim. Earlier failed development probes remain in their logs and
are excluded from final pass receipts.


## Phase 3B.0 / 3B.1 — exact YOLOX-L + DWPose (strict acceptance incomplete)

Frozen source: `X-AnyLabeling-GGML@52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
Step 3B.0 acquisition, inventories and independent CPU ORT references are
available for both recipes. Step 3B.1 is implemented and builds, but **has not
passed strict decoded-keypoint/composition or loaded Qt5 plugin parity**.
Do not count this entry as a completed upstream-parity row or release evidence.

The exact frozen YAML SHA-256 values are
`2d514abd8c8d5cdd454d184463b497274672bd4b3aa454ee5a4349e9ff50c900`
(YOLOX-L/DWPose) and
`b189fb115fc100d7f298923c3334bff3f3a702c4941289b40df28b770f09cd57`
(RTMDet-M/RTMO-M). Original release URLs, source-module hashes and complete
ONNX opset/domain/operator/attribute/tensor inventories are recorded in
`/tmp/opencode/phase3b/{acquisition,inventory}.json`.

| Exact original asset | Bytes | SHA-256 |
|---|---|---|
| `yolox_l.onnx` | 216746733 | `7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411` |
| `dw-ll_ucoco_384.onnx` | 134399116 | `724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843` |
| `rtmdet_m_640-8xb32_coco-person.onnx` | 109314529 | `a97c18335d99de33662cab14f865af7732c38548b264f7083cef9a8e9538d111` |
| `rtmo_m.onnx` | 89269977 | `750d872151ff4652f02c738efc3a547e112ce9b688fe920bc17f948e8c3afdac` |

Independent frozen-source CPU ORT fixtures live in
`/tmp/opencode/phase3b/references/{yolox_dwpose,rtmdet_pose}/manifest.json`.
They cover the pinned bus image, single-person non-square crop, empty negative,
and padded row-stride input, with per-stage raw outputs, crop/affine metadata,
ordered points and final shapes. `threshold-boundaries.json` captures float32
values below/equal/above the recipe thresholds: YOLOX/DWPose strict `>0.3`,
RTMDet strict `>0.45`, and RTMO's frozen `>=0.3` visibility behavior. RTMDet
references were regenerated with the exact YAML detector threshold `0.45`;
the superseded `0.3` reference is retained under
`reference-threshold-correction/` and is not current evidence.
The requested negative contract is zero people (the frozen YOLOX wrapper has
an empty-detection undefined-local/fallback defect). Requested per-person
`group_id`s are added to frozen numeric point labels; the frozen point-shape
constructor itself omitted group IDs. The original DWPose wrapper uses OpenCV
DNN; these independent references intentionally use requested CPU ORT.

Both local conversions preserve F32 initializer bytes with round-trip SHA
checks; DWPose batch specialization/shape normalization is validated against
original ONNX CPU ORT. Cache: `~/cloudViewer_data/extract/dfine_models/`.
`yolox_l-source-f32.gguf` SHA-256:
`821e8c0ba4874a27116f4ef34fed75baef50306aae43abc1331de2c57b7597a0`.
`dwpose_ll_ucoco_384-source-f32.gguf` SHA-256:
`174252e9e42253e4405817c0d2be928ac98216019fa726dbdbe3f6092d6d67a1`.
Both catalog URLs remain NULL; no YOLOX-S or YOLO-pose substitution is used.

The existing compiled dfine owners now support non-square 384x288 DWPose,
audited GlobalAveragePool/HardSigmoid/broadcast lowering, BGR per-channel
normalization, 1.25 affine crop padding, SimCC argmax/split-ratio decoding,
neck insertion and 133-to-134 MMPose/OpenPose reordering. Public C ABI additions
provide pipeline/catalog queries, typed keypoints, raw SimCC access and actual
stage-backend queries; no existing layout, field order, signature or enum value
was changed. The catalog-driven plugin picker and `yolox_dwpose` YAML mapping
use this public pipeline; the worker emits numeric `point` labels with strict
`>0.3` visibility and per-person group IDs. No CMake or benchmark owner was
changed and no new compiled C++ file was added.

Latest strict numerical receipts: `cpu-final.json` (exit 1), `cuda-full.json`
(exit 1), summarized in `yolox_dwpose_numeric_receipt.json`. Thresholds are
boxes 0.01 px, detector score 1e-4, raw SimCC 1e-3, points 0.01 px and point
score 1e-3, with exact visibility/order. Maximum absolute errors:

| Backend | Stage 1 box px | Stage 1 score | Stage 2 raw SimCC | Stage 2 decoded point px | Composition point px | Verdict |
|---|---|---|---|---|---|---|
| CPU F32 | 9.1552734375e-05 | 1.78813934326e-07 | 3.36766242981e-06 | 0.788153092066 | 0.788137833277 | FAIL |
| CUDA0 F32 | 0.000152587890625 | 3.57627868652e-07 | 8.24779272079e-06 | 0.788153092066 | 0.788137833277 | FAIL |

Stage 1 boxes/scores and Stage 2 logits pass their numeric limits, but decoded
points fail. In the single-person fixture, original SimCC point 56 y bins
138/139 differ by only `8.940696716308594e-8` in the reference, and both native
backends choose the neighboring bin (reordered point 57; visible score about
0.470008). Independent ORT with optimizations disabled also chooses that bin;
this diagnostic is not a replacement reference. Small detector-box differences
also change quantized affine samples and can flip composition keypoints.
`composition-diagnosis.json` isolates native-box ORT inference; additional
crop diagnosis is in `native-crop-diagnosis.json`. The final owner-local fix
reproduces the frozen three-point double LU affine solve and fixed-point warp
sampling, rather than the algebraically equivalent analytic inverse. This fixes
the CPU multi-person/stride composition error (0.762798 px before the fix;
9.473165e-05 px maximum after it). `affine-matrix-diagnosis.json` verifies zero
sample differences for the LU formulation on all ten tested native boxes.
Latest per-case results: CPU multi-person, negative and stride pass; CPU single
fails. CUDA negative passes; CUDA single fails decoded parity and CUDA multi/
stride fail composition (0.735881 px). In the CUDA person-2 diagnostic, frozen
ORT on the native detector box reproduces the 0.735879 px shift, with native
pose versus that independent ORT within 3.016e-05 px. Superseded receipts are
preserved in `before-lu-affine-fix/`. No tolerance, argmax bias, reference
optimization or fixture selection was changed to hide these failures.

Negative zero detections, padded-stride equivalence, repeated determinism,
error clearing, reload, and timing valid-fields checks pass in both probes.
CUDA explicitly loads `/usr/local/cuda-11.8/lib64`, requests `cuda:0`, resolves
both stages as `CUDA0`, and rejects unsupported operations/CPU graph fallback.
GPU compute audits before/after are empty. Stage timings are reported with
valid_fields 23; resource-capped runs establish no performance claim.

Production `libAICore.so`, `QANYLABELING_PLUGIN`, dfine contract and loaded-plugin
test targets build successfully (`build-lu-affine.log`, build exit 0).
Focused Qt 5.15.2 CTest has **1 pass, 1 failure, 0 skips**, exit 8:
`phase3b_dfine_contract` passes all six cases; `phase3b_qt5_dwpose` fails strict
point geometry. Loaded-plugin captures retain 458/132/0/458 shapes for the four
fixtures, matching numeric labels, person group IDs and visibility counts;
these partial checks do not override the geometry failure. Evidence:
`ctest-qt5.xml`, `ctest-qt5.log`, `plugin-captures/`, `gpu-qt-exits.json`.
The final build/CPU/CUDA/Qt driver (`affine-fix-exits.json`) exits 1;
CPU and CUDA probes exit 1, and CTest exits 8; owned Xvfb is reaped and remaining
owned children are zero. The requested outer-exit-0/zero-failure gate is unmet.

Step 3B.2 is ready for a separate runtime dispatch: exact RTMDet-M/RTMO-M assets,
complete inventories and four-case references are present; no partial native
RTMDet/RTMO runtime was added. RTMDet exports dynamic post-NMS detections/labels
(including NonMaxSuppression, TopK, Where, Expand/Tile); RTMO exports dynamic
pose detections/keypoints (including Erf, Gemm, ReduceMean, Pow, Cos/Sin, Range
and NonMaxSuppression). Preserve frozen integer crop, first returned pose and
point-coordinate conventions; do not substitute YOLO pose.

Handoff: `/tmp/opencode/phase3b/report.json`; scoped delta and preservation
receipt: `phase3b.patch`, `preservation.json`, `modified-files.json`.
Formatting dry-run, scoped staged/unstaged diff checks, converter/probe
`py_compile` and additive-header diff checks are recorded in `source-checks.json`.
The original staged patch remains byte-identical; concurrent edits are retained,
not attributed to this task. Preexisting untracked-file bytes were not fully
snapshotted, so their byte equality is not asserted. No reset/stash/staging or
unrelated CMake/benchmark/wheel/workflow/depth edit was performed by this task.

Remaining acceptance: resolve near-tied raw SimCC argmax and composition crop
sensitivity without weakening the frozen reference, then rerun CPU/CUDA0 and
loaded-plugin gates. Full existing dfine/YOLOX-S regression selection, dedicated
custom-YAML execution, Qt6 production 6.4/6.10, Windows/macOS, Vulkan/Metal,
other quantizations, installed-wheel and public artifact qualification are
unverified. `tested-binaries.json` records hashes captured immediately after
the final run; there was no independent before/after binary-identity audit of
the shared build tree, so they do not guarantee identity after concurrent builds. External CTest overlay registration is
local evidence only; durable registration remains outside the permitted CMake
scope. Numerical backend accumulation research may require a separately scoped
ggml kernel/ordered-patch change; this phase does not modify those owners.


## Phase 3B.2 — RTMDet-M + RTMO-M native F32 acceptance (2026-12-12)

This section records the separate `rtmdet_m_coco_person_rtmo_m-r20240112`
pipeline against frozen X-AnyLabeling-GGML
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. It does not change the
preceding Phase 3B.1 DWPose tie/discontinuity verdict. Evidence root:
`/tmp/opencode/phase3b2/`; final handoff: `report.json`; combined machine-readable
numerical receipt: `rtmdet_pose_numeric_receipt.json`.

Conversion preserves every original F32 initializer byte and shape, including
unused initializers, with GGUF round-trip SHA verification (`conversion.log`).
Batch/constant plumbing is frozen by the pinned onnxsim 0.4.36 pass; embedded
NMS remains part of both graphs. No ONNX runtime is used in production.
The existing dfine owners implement grouped convolution/device segments and
explicit dynamic selector boundaries, including exact ONNX NMS/TopK tie order,
zero-sized broadcast/Expand and dynamic shapes. CUDA upload leaves are pinned
to the GPU before allocation: a folded bbox constant formerly remained in a
CPU buffer feeding a device view/contiguous copy. The diagnostic failure is
preserved in `before-final-upload-pin/` and `cuda-node-trace.log`.

RTMDet uses RGB top-left 114 padding, frozen double-precision channel
normalization before F32 packing, and strict score > 0.45. RTMO uses the
frozen integer crop, top-left 114 padding without normalization, first
returned pose > 0.3, and COCO-17 visibility >= 0.3. The plugin retains each
person rectangle and applies integer local-point truncation before adding
crop offsets. RTMO crops borrow the original channel/stride-aware subview;
the first plugin run exposed hardcoded RGB copying of RGBA input. That
failed run is preserved in `before-rgba-crop-fix/`; all final plugin runs
pass after the owner-local crop fix. DWPose's existing 134-point path is
retained. The public header adds only `aicore_dfine_detection_pose_raw` to
expose original embedded pose outputs for independent verification; no
existing declarations, struct layouts, enum values or signatures change.

No new compiled source, CMake edit, benchmark, wheel, workflow or depth edit
was made by this phase. Preservation and scoped source checks are recorded in
`preservation-audit.json` and `source-checks.json`; `phase3b2-only.diff` isolates
this task from the already dirty workspace. Staged bytes remain identical.

Pinned artifacts (SHA-256; local GGUF catalog URLs remain `NULL`):

- `rtmdet_m_640-8xb32_coco-person.onnx`: `a97c18335d99de33662cab14f865af7732c38548b264f7083cef9a8e9538d111`
- `rtmo_m.onnx`: `750d872151ff4652f02c738efc3a547e112ce9b688fe920bc17f948e8c3afdac`
- `rtmdet_m_coco_person-source-f32.gguf`: `3717eeeb1af9a125a43080e9c743e8fca220f48c06be294b155b3a97639cf174`
- `rtmo_m-source-f32.gguf`: `63a563d573daef13034e038e50719f553f8f63d3e7ff011823aaafb57249e874`

Independent frozen CPU ORT references, with maximum absolute errors below.
The negative fixture returns zero people (zero entries below mean no outputs).
All thresholds remain unchanged: boxes/raw/decoded keypoints <= 0.01 px, detector
scores <= 1e-4, keypoint scores <= 1e-3, exact COCO-17 names and visibility >= 0.3.

| Backend | Fixture | Box px | Det score | Raw pose px | Decoded px | Pose score | Composition px |
|---|---|---:|---:|---:|---:|---:|---:|
| cpu | multi_person | 0.00039672852 | 1.1920929e-07 | 0.0010375977 | 0.00024032593 | 1.0728836e-06 | 0.00024032593 |
| cpu | single_person_nonsquare | 6.1035156e-05 | 5.364418e-07 | 0.00042724609 | 7.6293945e-05 | 5.9604645e-07 | 7.6293945e-05 |
| cpu | negative | 0 | 0 | 0 | 0 | 0 | 0 |
| cpu | stride_aware | 0.00039672852 | 1.1920929e-07 | 0.0010375977 | 0.00024032593 | 1.0728836e-06 | 0.00024032593 |
| CUDA0 | multi_person | 0.00039672852 | 2.3841858e-07 | 0.00071716309 | 0.00020217896 | 1.7285347e-06 | 0.00020217896 |
| CUDA0 | single_person_nonsquare | 4.5776367e-05 | 8.3446503e-07 | 0.00054931641 | 0.0001373291 | 1.3113022e-06 | 0.0001373291 |
| CUDA0 | negative | 0 | 0 | 0 | 0 | 0 | 0 |
| CUDA0 | stride_aware | 0.00039672852 | 2.3841858e-07 | 0.00071716309 | 0.00020217896 | 1.7285347e-06 | 0.00020217896 |

Production Qt 5.15.2 build of `AICore`, `QANYLABELING_PLUGIN`,
`test_dfine_capi_contract` and `test_qanylabeling_run_path` passes
(`build-final.log`). CPU and explicit `cuda:0` probes each pass all four
fixtures (`cpu-final.json`, `cuda-full.json`). Both physical stage backends
are asserted CPU or CUDA0 as requested; GPU graph operations reject CPU
fallback. CPU selector/shape boundaries are explicit. CUDA uses
`/usr/local/cuda-11.8/lib64` first in `LD_LIBRARY_PATH`; GPU compute audits
before/after are empty. Timing valid_fields is 23; repeat, error clearing and
reload checks pass. These capped runs establish no performance claim.

Loaded Qt5 plugin CTest and the seven-case dfine C ABI contract each pass three
consecutive runs, 0 failures, 0 skips (`ctest-qt5.xml`, `ctest-qt5.log`).
Real RGBA plugin sidecars contain 42/7/0/42 ordered shapes for multi-person,
single non-square, empty negative and padded-stride fixtures, including exact
labels, group IDs, integer rectangle corners and point geometry. Captures:
`qt5-shapes/`. The final serial `paseo-heavy` driver exits 0; owned Xvfb is
reaped and remaining owned children are zero (`gpu-qt-exits.json`). Binary
hashes are identical before/after verification (`tested-binaries-*.json`).

Remaining boundaries: Qt6 production 6.4/6.10 acceptance is unverified: the
local Qt6 cache points to deleted `/tmp/acv-parity-qt6-src`, and the available
Qt6 6.5.3 setup is not either required production tree. No Windows/macOS,
Vulkan/Metal, quantized variants, installed-wheel, published-asset or complete
existing D-FINE/YOLOX-S regression matrix is claimed. Custom YAML mapping is
implemented; dedicated custom-YAML execution was not run. The external CTest
overlay is local registration because CMake changes are outside this scope.
The earlier DWPose raw SimCC tie remains an independent unresolved boundary.


## Phase 3C.0 / 3C.1 — exact CLRNet native lane port and UPN readiness (2026-12-12)

Frozen source: X-AnyLabeling-GGML `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
Evidence root: `/tmp/opencode/phase3c/`; final handoff: `report.json`;
combined numeric receipt: `clrnet_numeric_receipt.json`. This selected CLRNet
acceptance supersedes earlier unbound/DeepLSD-substitution rows for
`clrnet_tusimple_r18-r20230901`; DeepLSD is not used by this lane path.

Implementation stays in the already compiled dfine owners: lane metadata and
catalog, audited operator lowering (including rank-3 depthwise pointwise Conv,
Tan, ScatterND and padded begins), typed lane session/postprocessing and C ABI.
No CMake, new compiled .cpp, benchmark, wheel, workflow or depth file was edited.
The public lane point/result/accessor additions preserve all prior structs,
enum values and signatures. Contexts clear lane results after errors and expose
raw lane output and sampled splines without pretending they are detections.
The single model picker uses `dfine-lane`; custom `clrnet` YAML maps to the
pinned lane recipe; AnnotationWorker calls the typed lane ABI.

The converter retains all previous family guards and adds only the exact
CLRNet profile: F32 input 320x800, canonical 1280x720, cut_height 160, 72 offsets,
71 strips, sample_y 710..160, confidence 0.4, NMS 50 and maximum five lanes.
Every original F32 initializer is checked by round-trip tensor SHA. Local
GGUF SHA is `8511bd0aabcf9ff1be29455e424d814be0689d3b84b84b4de09245ee0539fe5c`;
catalog URL remains NULL. No production ORT or upstream Python dependency is
introduced. Frozen positional cv2.resize actually executes INTER_LINEAR, so
using explicit cubic would break source parity; this distinction is recorded
in the reference manifest and parity audit.

Production targets AICore, QANYLABELING_PLUGIN, test_dfine_capi_contract and
test_qanylabeling_run_path build with -j4 (`build-final.log`). The serial final
heavy wrapper (`final-verification-r2.log`) exits 0. CPU/CUDA0 native probes,
CUDA0 RTMDet numeric regression and real Qt5 plugin tests pass. Three registered
CTests each repeat three times, 0 failures and 0 skips (`ctest-qt5.xml`).
Threads are capped at four; CTest parallelism is one. CUDA selects
`/usr/local/cuda-11.8/lib64`, physical CUDA0 is asserted and device-compute CPU
fallback is rejected. GPU compute audits are empty; owned Xvfb is reaped and
remaining children are zero (`gpu-qt-exits.json`). Tested binary SHA values
are unchanged before/after. Timing valid_fields=23; no performance claim is made.

Independent frozen CPU ORT fixtures cover positive canonical/non-square input,
blank zero-lane input and padded stride. All restored points are exact; maximum
CPU/CUDA0 spline errors are 0.000191460 / 0.000556380 px, below the unchanged
0.01-px gate. Actual upstream output is `line`, `lane1...`, first/last lane
points. The reference uses frozen Shape defaults (group_id=None, score=None);
the plugin retains null group_id and omits unset score. The earlier reference
adapter/default mismatch is preserved under `attempt-qt5-reference-default/`.

UPN acquisition and 701-entry state/architecture inventory are ready in
`upn_inventory.json`; original PTH SHA is
`e0714728a94b471d5e3a6794860f300c5ff53afe9035c8c012543f12eaf41864`.
No UPN runtime was added. CPU references are blocked by absent external
chatrex/mmengine and frozen hardcoded CUDA. Exact traces, original sources and
CPU deformable-attention fallback prerequisites are recorded; no unexecuted
custom-op failure is claimed. The UPN manifest is explicitly blocked.

The mandatory Qt6 6.4/6.10 gate remains incomplete because those production
trees are absent and the standalone Qt6 cache references deleted temporary
source/prefix paths. No out-of-scope build-system repair was attempted. No
Windows/macOS, Vulkan/Metal, quantized, wheel, full existing D-FINE/YOLOX family
matrix or dedicated custom-YAML execution acceptance is claimed. CTest uses a
local registration overlay because CMake edits are excluded from this phase.
Formatting, Python compile, scoped diff and preservation receipts are in
`source-checks.json` and `preservation-audit.json`; `phase3c-only.patch` isolates
this phase from pre-existing edits and the staged patch remains byte-identical.

### Phase 3D.1 InternImage acceptance receipt — 2026-12-12

The exact frozen InternImage ONNX is standard-domain opset 16 with DCNv3 decomposed into 37 `GridSample` nodes; CPU ORT loads it. The native classification path and additive typed C ABI are present in the existing D-FINE owner, but parity gates fail: CPU max absolute logit error 13.7780323, cosine 0.999813864 and max softmax error 0.198199868. CUDA0 physically resolves as `CUDA0` but errors on unsupported `CONV_2D`. Therefore this phase remains incomplete, and no end-to-end plugin or CUDA acceptance is claimed. Detailed inventories, references and report are under `/tmp/opencode/phase3d1/`.

Phase 3D.2 readiness: all four Chinese-CLIP graph/external-data files plus frozen source/helper/tokenizer/config were acquired and inventoried; CPU ORT text/image/crop-composition references are recorded. The planned pivot was not taken because InternImage has no custom ONNX domain preventing CPU ORT references.


### Phase 3D.1 verification update — 2026-12-12

The completed rebuild of `AICore`, `QANYLABELING_PLUGIN`, `test_dfine_capi_contract` and `test_qanylabeling_run_path` exited 0 (`/tmp/opencode/phase3d1/build-acceptance-20261212.log`). The current production library passed all four frozen CPU ORT fixtures: worst max-absolute logit error `1.7166138e-5`, minimum cosine `0.9999999324`, worst softmax error `1.4305115e-6`; timing `valid_fields=23`, padded-stride equivalence, determinism, error clearing, reload and typed-result checks passed (`/tmp/opencode/phase3d1/internimage_cpu_final.json`).

The C ABI contract and loaded Qt5 run-path CTests passed serially, 2/2, zero failures and zero skips. Formatting, staged/unstaged `git diff --check` and Python compilation passed. `graph.cpp` now materializes convolution views, uses the contiguous depthwise initializer layout, gates strict `SUM_ROWS` to 256-wide rows and uses folded 3D axis handling; temporary `AICORE_DFINE_DEBUG_*` hooks are absent.

CUDA0 acceptance remains incomplete. The required preflight found external GPU compute clients before inference, so no new CUDA probe was launched; an earlier attempt ended in a generic ggml CUDA error inside `CONV_2D`, without a numerical result. We did not terminate external processes. CLRNet/RTMDet/RTMO regression reruns, loaded Qt5 `--internimage` sidecar inference, and owned Xvfb/child cleanup receipts are also not established. Production Qt6 6.4/6.10 remains unavailable. Chinese-CLIP inventory and independent ORT fixtures remain ready for Phase 3D.2. Machine-readable current evidence is in `/tmp/opencode/phase3d1/report.json`.


### Phase 3D.1 final CPU / CUDA0 / Qt5 receipt — 2026-12-12

This receipt supersedes the incomplete Phase 3D.1 entries above; their failed logs and receipts remain archived under `/tmp/opencode/phase3d1/before-fix/`. Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`. InternImage-L uses standard ONNX opset 16 with 37 `GridSample` nodes. The exact local source-F32 GGUF keeps its catalog URL NULL. All 854 original initializer payloads (835 F32 and 19 int64) match their source SHA-256; all 1000 class names and classification metadata match the frozen YAML.

Production `libAICore.so` SHA-256 `1b40aeb7a854224b987c91fc6844703b306aa0478deec98ba079c5e522265f84` passes all four independent CPU ORT fixtures on both CPU F32 and physical CUDA0 F32. CPU worst logit error is `1.71661377e-05`, minimum cosine `0.9999999324`, and worst probability error `1.430511475e-06`. CUDA0 values are `1.525878906e-05`, `0.9999999271`, and `1.25169754e-06` respectively. The unchanged gates are 0.001 / 0.999999 / 0.0001. Exact top-1/top-5 IDs and names, one-hot flags, zero generated shapes, replace=false, padded stride, determinism, error clearing, reload and timing valid_fields=23 pass. Every executable device graph node is pinned to and checked against CUDA0; device-compute CPU fallback is rejected.

All four production/plugin/test targets rebuild with -j4. CLRNet and RTMDet/RTMO each pass four fixtures on CPU and CUDA0. The final five CTests pass serially with zero failures and zero skips: the C ABI contract, general loaded-plugin run path, and real Qt5 InternImage, CLRNet and RTMDet/RTMO inference. InternImage sidecars contain exactly 1000 one-hot flags, preserve seeded manual shapes and metadata, and remain deterministic on repeat. All heavy steps run serially through paseo-heavy with at most four inference threads and CTest --parallel 1. CUDA explicitly selects `/usr/local/cuda-11.8/lib64`; before/after compute-process audits are empty. Owned Xvfb is terminated and waited for. Commands, exit codes, numeric receipts, sidecars, JUnit, source checks and preservation audit are linked from `/tmp/opencode/phase3d1/report.json`.

Qt6 6.4/6.10 production trees remain unavailable; cross-Qt-major acceptance is unverified. Chinese-CLIP assets, inventories and independent CPU ORT text/image/crop plus EdgeSAM composition fixtures are ready for Phase 3D.2; no native Chinese-CLIP completion is claimed. No benchmark, CMake, ggml patch, quantized-model, wheel, Vulkan/Metal or performance result is added by this receipt.

The remaining CUDA failure was a Softmax launch dimension: logical [9,1,92160,1] exceeded grid.y=65535. The existing dfine lowering now flattens independent rows into ne1 and restores their shape after softmax. Contiguous convolution inputs/depthwise weights, safe high-rank axes and the width-256-only strict SUM_ROWS hint remain in the existing compiled owner. Temporary AICORE_DFINE_DEBUG_* hooks are absent. A real sidecar regression also exposed stale flag merging; only dfine-classify now replaces its full flags object, preserving shapes and unrelated metadata. No existing C ABI layout or signature is changed.

Final source checks pass: `clang-format --dry-run --Werror`, staged and unstaged scoped `git diff --check`, and `py_compile`. The preservation audit checked 17449 tracked files and confirms the staged index is byte-identical; unrelated work is preserved. The final outer runner exits 0, and its observed owned descendants leave zero leaked processes (`owned_children_final.json`).

### Phase 3D.2 — EdgeSAM with Chinese-CLIP (2026-12-12)

The existing D-FINE owner now loads paired native Chinese-CLIP ViT-B/16 image
and text GGUFs through additive typed C APIs. It owns the 21128-entry Chinese
WordPiece vocabulary, 52-token input, 512-element embeddings and cached ordered
class embeddings. A pair load is atomic; changing model/device releases its
cache. Explicit GPU requests reject unsupported graph nodes instead of falling
back to CPU computation. The production runtime does not load ONNX Runtime.

The existing EdgeSAM worker classifies the first contour's inclusive crop for
rectangle and rotation output, retains `cache_label` until the normal finish
action, and preserves the upstream polygon path. Custom YAML binds
`model_type: cn_clip`, `model_arch: ViT-B-16`, `img_model_path`,
`txt_model_path` and ordered `classes`; persisted recipes retain both native
paths. Five added messages have completed zh_CN/ja_JP/ko_KR translations.

Conversion deliberately matches the frozen ORT 1.28.0 optimized reference
semantics. Source F16 weights are promoted losslessly to F32 storage, while
source F16 activation cast boundaries remain. The optimized text graph uses
25 simplified layer normalizations with epsilon 1e-5; treating its unfused
F16 epsilon as equivalent fails the unchanged numerical gate. Portable
normalization excludes private NCHW and transBatchB fusions and decomposes the
remaining normalization/Gemm nodes into standard operations. ORT is used only
for offline graph serialization, without running CPU inference. The 350
non-scalar source-weight audit is complete, including exact fixed-context
gathers and image projection transposes.

The production library passes strict CUDA0 and Vulkan0 Chinese-CLIP text,
image, crop, stride, determinism, reload and cache/error checks against the
previously frozen independent ORT fixtures. Twelve loaded Qt5 plugin tests
pass across three serial rounds of EdgeSAM+CLIP, InternImage, CLRNet and
RTMDet/RTMO. The C ABI contract and the latter three CUDA numeric regressions
also pass. All new inference runs use GPU backends, at most four inference
threads and the shared `paseo-heavy` slot. Qt6 receives static compatibility
review only, per the revised task scope. Raw evidence and final source/build
provenance are collected in **unavailable receipt E015** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

These receipts do not establish quantized variants, Metal execution, installed
wheel delivery, a full visual comparison, or complete model-family coverage.
The four fixture-specific plugin registrations currently use a local CTest
overlay; persistent registration remains in the final integration workstream.

### Phase 3Q — local cloud protocol receipt (2026-12-12)

Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
Grounding DINO API now preserves its frozen RGB-array/OpenCV PNG channel
semantics, waits before the first poll, and fails at the final bounded poll.
The remote client retains original file bytes for arbitrary file extensions,
preserves model-specific image prompt whitespace, strips video prompt periods
for every model, validates cutout dimensions before creating output files,
and consumes a final SSE line without a newline at clean EOF. The existing
window owner forwards untrimmed remote prompts.

The registered `grounding_dino_api`, `remote`, `remote_controls` and
`remote_marks` CTests pass in three serial Qt5 rounds: twelve executions,
zero failures and zero skips. Tests use local TCP mocks; no external service
request, API key or online acceptance is claimed. Build, JUnit and static
source evidence are linked from **unavailable receipt E022** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).
Qt6 remains static review only under the revised user scope.

### Persistent source-model plugin fixtures (2026-12-13)

The source-model CTest registrations consume independent reference JSON at
`<build>/Testing/qanylabeling_<mode>.json`. Stage existing reference annotations
with the test-owned fixture preparer; it copies images, rebases recipe/model
paths and records input SHA-256 values without executing inference or generating
expectations from the native implementation. This belongs beside the plugin
tests; the existing UI asset generator owns themes and defaults only.

```bash
python3 plugins/core/Standard/qAnyLabeling/tests/prepare_run_path_fixtures.py \
  --output build_app/Testing \
  --fixture edge-sam=/path/to/independent/plugin_fixture.json \
  --fixture internimage=/path/to/independent/plugin_manifest.json
```

Repeat `--fixture MODE=JSON` for each registered source family. The preparer
leaves expected polygons, boxes, scores and flags unchanged. GeCo requires an
independently validated decoder reference before its fixture can be staged.
Source SAM run-path tests now explicitly select CUDA, matching the existing
classification, pose, lane and GeCo paths. Earlier plain Source SAM plugin
receipts selected CPU through the shared test helper and therefore do not
establish GPU plugin acceptance; those paths require a fresh GPU run. Fixture
staging, source inspection and CTest registration alone are not runtime passes.

### Original MobileCLIP and SAM3 tokenizer receipts (2026-12-13)

The original YOLOE MobileCLIP-B(LT) text tower is converted without loss to
`mobileclip-blt-source-f32.gguf` (255,413,760 bytes, SHA-256
`9240b2e54f8681ece782091ad9cb10853d018e86309d63b734b8c55240d0c97b`).
Its frozen source uses `<start_of_text>` / `<end_of_text>` vocabulary keys.
The shared GKD tokenizer now resolves either existing vocabulary convention
without inserting missing keys, clears cached state on initialization, and
recognizes only special tokens actually present in the loaded vocabulary.

**unavailable receipt E021** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) records ten independent
original PyTorch CUDA references on each of physical CUDA0 and Vulkan0. All
77 token IDs match, direct string encoding matches token-based encoding,
and repeat/reload outputs are exact. Both native graphs have 485 GPU nodes
and zero CPU nodes; maximum embedding errors are 1.1921e-7 and 2.5053e-7,
respectively. Failed earlier attempts remain archived. This closes the text
tower comparison only; the four original YOLOE detector/visual-prompt modes
still require their own references and plugin receipts.

SAM3 text preprocessing now follows the frozen standard-Python-regex path:
Unicode word groups, exact special-token handling, double HTML unescape,
whitespace collapse and lowercase, with rejection of overlength context.
The existing PPOCR HTML5 entity decoder and its 2,231-entry table move to
the shared core helper, retaining the same decoding semantics for the table
editor. C API entry points contain tokenizer exceptions and preserve error
reporting for text and box-only calls.

[preserved phase3q-original-assets-01/tokenizer-comparison-01.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/846c8208d402198573a94284df4337bea3770f2eb86d871e94023a12d134aa51.json) passes
all 26 frozen-source cases, including Unicode, named/numeric entities,
underscore/digit groups, contractions and accepted/rejected context lengths.
This receipt executes text preprocessing only. Full PPOCR editor regression,
SAM3 six-role numeric comparison and installed-wheel delivery remain separate
gates.


### GeCo GPU runtime and persistent gate receipts (2026-12-13)

**unavailable receipt E020** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and
`native_sequence_11.json` pass the original GeCo/SAM-HQ encoder, HQ features,
multi-exemplar decoder, exact filtered counts and typed counting lifecycle on
physical CUDA0 and Vulkan0 with no CPU graph fallback. The F32 GGUF is
2,569,442,848 bytes, SHA-256
`9007b74ba30c03e335cd5624cc1cdc87deb4fbd05b40b7f2d440200d90d628d5`.
The independent reference manifest SHA-256 is
`d85e8e9ab40b7dadb2073e14b10adc58e78f86b72838afd079e2fb724ef44687`.

The CUDA encoder feature maximum absolute error is 3.4333e-5 and final box
error is 8.7739e-5 pixels; Vulkan values are 4.1485e-5 and 4.3107e-4 pixels.
All three single/multi-exemplar and blank scenarios retain exact counts.
Clear, reload, cancellation, padded input, cache reuse and common timing
contracts pass. Both Python bindings and three rounds of the five real Qt5
plugin scenarios pass with zero skips. InternImage, CLRNet, RTMDet/RTMO and
Chinese-CLIP CUDA regressions also pass in that receipt.

The registered `sam3-geco-original-gpu` scenario subsequently passes on each
backend, including both stability repetitions, in
**unavailable receipt E019** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). The local reference
and model are explicitly hash-pinned; an absent reference fails rather than
substituting a second native result. GPU audits are empty before and after,
and the outer runner joins all adopted children. Earlier interrupted or
failed attempts remain archived and are superseded only for this scope.
These resource-limited runs establish numerical/runtime behavior, not speed.

### Shared HTML decoder editor regression (2026-12-13)

**unavailable receipt E017** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) passes the shared HTML5
codec differential fixtures (5,284 cases), 100 additional deterministic random
table cases, the real PPOCR table editor and upstream comparison in three rounds.
JUnit reports zero failures/skips and the owned Xvfb is reaped. This closes
the editor regression left open in the preceding tokenizer receipt; SAM3
six-role numerical parity, the full visual matrix and installed-wheel delivery
remain separate gates. Qt6 and Metal are reviewed statically only.

### Continuation audit: backend and Python owners (2026-12-13)

Keep GRID_SAMPLE backend changes in the ordered ggml patches. The current
rebuild is pending; its planned operator and three-family GPU gates must
validate the resulting libraries before persistent regression registration.
The Metal review found no implementation in the pinned source or patch set
(**unavailable receipt E007** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))). Qt6 source review and
three replacements with `qtCompatMouseEventPosInt` are recorded separately
in **unavailable receipt E023** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)), pending the focused Qt5 tests.

The D-FINE wheel extension belongs in the existing facade, pybind, native
recipes and example/test consumers. The current generic recipe incorrectly
selects the new stage assets for `detect`; pose, lane, classification and
Chinese-CLIP need their actual typed routes and installed-wheel evidence.
The source hashes and exact selected assets are in
**unavailable receipt E030** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). Static coverage and native
model receipts must remain distinct from packaged-wheel acceptance.

### GRID_SAMPLE GPU operator receipt (2026-12-13)

The ordered Vulkan GRID_SAMPLE patch and contiguous D-FINE input lowering
have been rebuilt successfully. Clean replay of the CUDA/Vulkan and Vulkan
manifests and the AICore build are recorded in
[preserved opencode/operator66.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/735da0d452f65c9a8035f9cc0caef3c692eac4a22d162b21fab2324f9cdf386d.json); the earlier failed build is
retained separately. The independent operator gate in
**unavailable receipt E004** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) passes four cases on each of
physical CUDA0 and Vulkan0 against PyTorch 2.6.0 CUDA `grid_sample` with
bilinear sampling, zero padding and `align_corners=False`.

All eight comparisons are bit-exact, including batched/channel-distinct,
DCNv3-shaped, boundary and singleton inputs. Offset views, deterministic
repetition and rejection of unsupported noncontiguous inputs pass. The
fixed maximum-error threshold remains 5e-6. The library/probe hashes are
unchanged across execution, GPU compute audits are empty and the outer
runner exits successfully with no outstanding adopted workers
([preserved opencode/operator59.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/44ad66746bf796bb1bf3555c73bcbd28833118ae58c4f81f1e0a05618a4c898c.json)). Three-family model regression
and permanent test registration remain pending for this rebuilt runtime.

### Metal GRID_SAMPLE source integration (2026-12-13)

The earlier missing-Metal-operator finding is addressed in source by
`0068-acv-metal-grid-sample.patch`, appended to `metal-manifest.yaml`.
It extends the existing Metal support query, encoder, pipeline and
`upscale.metal` shader. The accepted domain is contiguous F32 NCHW input
and NHW2 grid, bilinear sampling, zero padding and `align_corners=false`;
the encoder retains tensor buffer offsets. Scoped safe math and explicit
FMA preserve the intended arithmetic and nonfinite-coordinate checks
without changing other kernels' floating-point mode.

**unavailable receipt E006** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) records successful clean forward,
idempotent, reverse and reapply checks for all 27 Metal patches. Reverse
replay restores the pinned archive's files byte-for-byte, and reapplication
matches the first forward tree. Packaging, argument layout, dispatch and
source-domain checks also pass. This is static evidence only: macOS SDK
compilation, older compiler pragma support and Metal device execution were
not tested. The shared GPU operator regression draft includes a Metal
selection; permanent registration and execution remain pending.

### Three-family regression after GRID_SAMPLE rebuild (2026-12-13)

**unavailable receipt E002** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) passes the existing
`dfine-internimage-original-f32`, `dfine-clrnet-original-f32` and
`dfine-rtmdet-pose-original-f32` scenarios on CUDA0 and Vulkan0, each with
two independent probe invocations and four frozen-reference fixtures. No
threshold or reference was changed, and no graph computation used CPU.
InternImage maximum logit errors are 1.5259e-5 and 3.0518e-5; CLRNet integer
points/endpoints are exact and its maximum spline error is 5.5638e-4 pixels
on each backend. RTMDet/RTMO maximum keypoint errors are 1.7166e-4 and
2.7084e-4 pixels.

All recorded library, probe and reference hashes match before/after; GPU
audits and adopted-worker cleanup pass. The outer receipt
[preserved opencode/operator63.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/78ca99021543b40e61dd511f6ab657e48fb08fee045f94d5c87bd61d18a2cd7f.json) returns zero. This closes the
rebuilt runtime's three-family numerical regression, not permanent operator
registration, installed-wheel delivery or the remaining model matrix.
The desktop resource cap makes these correctness receipts, not controlled
performance measurements.

### UPN near-tied proposal scores (2026-12-13)

Saved CUDA trace analysis in **unavailable receipt E029** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) finds the
same 900 selected proposals with four changed rank positions, across two
near-tied pairs. There are no exact source-score ties in the selected range.
Maximum score error is 1.7405e-4; comparing initial references by proposal
identity reduces maximum error from 0.3672174 to 3.8147e-6. The learned query
embedding is rank-indexed, so these swaps can alter subsequent decoding.

This analysis executes no model and changes no reference or acceptance gate.
It narrows the next investigation to score fidelity before selection rather
than treating the large reference-box difference as a proven box-head defect.
The UPN graph now exists in the grounding owner; the older inventory-only
entry remains historical. Native coarse/fine and dual-GPU acceptance are open.

### SAM3 PCS geometry execution audit (2026-12-13)

Static inspection finds that `sam3_precompute_geom_input()` still reads
learned weights back to the host and computes box projections, image and
token normalization, and pooled-feature projections there. The final learned
projection also executes when no exemplar boxes are supplied. The subsequent
geometry graph starts from this already-computed input, so its GPU node count
does not establish GPU-only execution of the complete PCS pipeline.

Evidence is recorded in [preserved opencode/sam3-geometry-audit-113.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/486a155727d52c56edb3a7d3dcb4da4e93159518529cbeae28c04a24699eb4a2.json) and the
original ONNX topology extract [preserved opencode/sam3-geometry-topology-114.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/944376407e4bf7de6cf892aa5f6c6a0366244599107014cec2de325f4832a3bb.json).
Correction belongs in the existing SAM3 geometry graph; the GeCo path already
provides an in-owner example of GPU feature gathering and pooling. These are
source findings only. Original-reference geometry and end-to-end GPU
acceptance remain open, including ROI, label and token-packing semantics.

### GPU GridSample contract and UPN same-input diagnostic (2026-12-13)

The physical CUDA and Vulkan `test_grid_sample` contract cases now pass with no
skips (**unavailable receipt E005** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))). Coverage includes
zero-padding bilinear values, singleton inputs, independent batches/channels,
strided storage, and non-finite coordinates. The repair is limited to mapping
physical device names to backend acquisition aliases in the test; production
operator code was not changed. Metal is unverified.

The UPN diagnostic **unavailable receipt E028** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))
compares 20 same-input GPU runs. Five examined GGUF projection weight/bias pairs
are byte-identical to checkpoint tensors. Native CUDA layout variants reproduce
their matching matrix arithmetic, but bias placement does not remove later
source convolution differences (maximum 1.4038e-3); Vulkan outputs are identical
across the two placement variants. This narrows the cause without accepting the
UPN pipeline: coarse/fine end-to-end gates remain open and unchanged.

### Explicit strict F32 Vulkan arithmetic (2026-12-13)

`0069-acv-vulkan-strict-f32-sqrt-div.patch` routes only F32 nodes marked with
`GGML_HINT_STRICT_F32` to integer-significand, round-to-nearest-even square root
and division. It requires neither shader float64 nor int64. Default arithmetic
continues through the existing shaders. Clean forward/reverse/idempotent replay
and the AICore build pass in [preserved opencode/operator96.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/0f82231c603b4121ebf4247e23b25d7b443f5b006cf7a39598281d3e3441b3d6.json).

The frozen-before/live-after GPU comparison is
**unavailable receipt E026** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)): square root, division and
broadcast division each match 8,192 reference values on CUDA0 and Vulkan0 for
the strict policy (NaN payloads use classification), while every default-policy
output is byte-identical to baseline. Exact repetition, physical devices,
zero CPU compute nodes, unchanged runtime hashes during execution and clean GPU
audits pass. This validates the operator change, not downstream model accuracy
or installed-wheel delivery; those retain their own gates.

### Post-arithmetic model regression and first-C2f causal boundary (2026-12-13)

The focused common-gate regression now passes InternImage-L, CLRNet and
RTMDet/RTMO against their unchanged original references on CUDA and Vulkan,
with two independent probes per scenario/backend. Receipts are
**unavailable receipt E003** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and
[preserved opencode/operator103.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/ac71cacfeae7b67f4bbdb207923dd845af596f9f95e6e1718d41cb3f11842e7d.json); the outer run, adopted-worker
cleanup, artifact stability and final GPU compute audit pass. These results
accept this three-family regression for the recorded runtime only; wheel,
full-model, visual, Metal and performance gates retain their own scope.

The first-C2f diagnostic **unavailable receipt E001** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) compares
fused-text and unfused-visual YOLOE-v8l on both GPU backends. All 48 examined
parameter tensors per model agree byte-for-byte from checkpoint through GGUF
to loaded host/device storage. Production and instrumented graphs agree on
final outputs. CUDA input, cv1 and split outputs are exact; a same-input replay
first diverges at the bottleneck 3x3 convolution. The boundary supports an
arithmetic cause there without proving that source-compatible arithmetic cannot
meet the fixed full-model gate. Keep later semantic checks and YOLOE acceptance
open; no threshold, reference or output order was changed.

### SAM3 geometry owner migration prepared (2026-12-13)

`sam3_build_geom_input()` replaces the former host precompute owner with GGML
operations for learned projections, ROI sampling and normalization. Host inputs
contain prompt coordinates, interpolation coefficients and indices only. The
existing geometry transformer consumes the resulting graph tensor directly.
The frozen positive label is 1, and unaligned ROI width/height are at least one
feature pixel. The change removes the old host projection and weight-readback
loops without adding a public ABI.

Preparation and the source delta are retained under
`/tmp/opencode/sam3-geometry-123/`. Compilation and same-input original-F32
ONNX versus native CUDA/Vulkan checks have not run while wheel117 owns the
heavy slot. These pending checks do not constitute complete SAM3 acceptance,
and the earlier wheel source snapshot remains a separate artifact.

### Permanent fixtures and Qt5 receipt reconciliation (2026-12-13)

The current source and configured build register all eleven source-model
plugin modes permanently. The missing DWPose and GeCo fixture JSONs have now
been staged through `tests/prepare_run_path_fixtures.py`; all eleven configured
fixture paths are present. GeCo prompts and boxes match the hashed independent
CUDA reference. DWPose retains its historical original reference and its open
discrete-boundary failures. Staging does not establish inference acceptance or
a clean-configuration pass. Evidence is retained in
**unavailable receipt E024** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and
**unavailable receipt E025** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

The existing operator69 receipt and three JUnit files confirm the focused Qt5
PPOCR document, table and rich-text regression passed all three rounds, with
zero failures or skips. All 140 recorded source/build-shim hashes still match
the preceding audit, including 138 production files. This reconciles existing
runtime evidence; no new model, Qt6 build or Qt6 test was executed.

### Independent YOLOE parameter reconstruction (2026-12-13)

The audit in **unavailable receipt E031** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) reconstructs the
four original model graphs and 2,708 F32 parameter tensors from the frozen
model hierarchy without importing the converter or its GraphBuilder. The
151-file source-tree digest is
`aab76308ad1b60a1fd80ff0453c39e816427a3c68b7cc86b87467ae4c6ed6844`.
Parameters, topology metadata and layer endpoints agree with the GGUF files.
The BN scale/shift and exponential derivations retain the frozen exporter's
arithmetic; untransformed parameters are compared byte-for-byte.

The twelve text/visual load plans require physical CUDA0 or Vulkan0 and read
allocated tensors back through the backend API. Every loaded parameter agrees
with host/GGUF bytes; unallocated parameters remain explicitly marked unused.
The foreground wrapper exits successfully, runtime/source artifacts retain
their hashes, and GPU compute audits are empty after teardown. No graph
forward executes. This closes the examined full parameter-mapping question,
while convolution arithmetic and the unchanged whole-model gate remain open.

### Translation duplicate ownership (2026-12-13)

The three translation resources now keep only the located `AnnotationWindow`
message for `Image Classifier`. Each removed copy had the same context, source,
comment and translation as its retained entry. The before snapshots and exact
payload-deletion checks are retained under
`/tmp/opencode/translation-contract-151/` and
`/tmp/opencode/translation-contract-152/`. XML, placeholder and source-key
checks pass for all three languages. These static checks do not certify Qt5
resource compilation, plugin execution or visual parity.

### Qt5 translation compiler encoding and full-key lookup (2026-12-13)

The literal TS-to-QM-to-TS comparison in `translation-qt5-153` failed because
the object-label format loses its redundant disambiguation comment in the
roundtrip representation. The independent runtime follow-up preserves the
source and tests each original full key against the compiled QM, both directly
and after installing the translator. All 5,151 queries and missing-key controls
pass; the comment-bearing object-label query is explicitly recorded.
Evidence: [preserved translation-qt5-156/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/d59f898a63368581ee101de47112860a1b49c1d75e075ff57746a845d82a9908.json) and the clean outer
receipt [preserved opencode/operator156.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/8525dd6eb2ae22659b22df300aa4ef0881dab6c196b4ce11f0c1614ace7a4a62.json). Keep the failed roundtrip
receipt; it describes a representation difference, not a failed tested lookup.
This scope does not establish loaded-plugin, visual or Qt6 runtime acceptance.

### Installed-wheel adapter provenance and functional check (2026-12-13)

Wheel161 applies the WebP/BMP adapter fix in the existing Python owners and
retains all 282 native members byte-for-byte from wheel141/frozen100. Its
`source/` folder is a partial Python overlay, so native probe helpers must be
resolved from the complete frozen100 source manifest, not inferred from that
overlay. The wheel SHA-256 is
`6329d9649f5d82b0f292211962b8dc0db7f66f27cc199afefec44c5bdc2513fc`.

The fresh installation passes CUDA0 and Vulkan0 functional tests, 27 each,
plus 10 image-adapter and 18 asset-contract cases. Nine selected recipes on
each backend verify physical stage identity and installed native-library
origins. Evidence is [preserved wheel-dfine-162/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/c983e7e201d54f2c16e581e35c0e1d0a74575b408308237ab59fd5f0ba9bfe9c.json) and its JUnit,
identity and `outer-exit-audit.json` receipts. The persistent wrapper event
records exit 0 with clean GPU and child teardown. Preserve failed157 and the
historical wheel161 build status; this separate follow-up establishes only
the selected functional scope, not numerical or complete release acceptance.


### Installed-wheel original numerical provenance (2026-12-13)

The operator163 continuation reuses frozen100 probe sources and the existing
original-framework references and numeric gates while loading only wheel161
native libraries. InternImage-L, CLRNet, RTMDet/RTMO and Chinese-CLIP each pass
two independent processes on physical CUDA0 and Vulkan0 (16/16 total; zero
failures, errors or skips). All process loader receipts confirm installed
origins; native libraries, inputs and models retain their hashes. All 32
before/after GPU compute audits are empty. The independent outer-exit audit
confirms the persistent wrapper's exit 0 and complete child teardown.

Evidence is retained under `/tmp/opencode/wheel-dfine-numeric-163/`, including
`report.json`, `junit.xml`, per-process `loader.json` and
`outer-exit-audit.json`. This follows the separately recorded functional
acceptance and does not overwrite the historical wheel build report or any
failed receipt. Only these selected original F32 probes are numerically
qualified; broader release and remaining-model gates are still open.


### SAM3 original CUDA reference and retained diagnostics (2026-12-13)

Operator189 completes the original-reference chain with all six decoder cases
(text, box, point, nonsquare, blank and absent-class inputs) repeating exactly.
The independent CUDA profiles contain 25,212 decoder node executions with no
non-CUDA nodes; the authenticated image and language captures contribute
12,840 and 17,514 CUDA executions respectively. Concrete input-shape
specialization, caller-owned image dimensions and the audited schema
partitions preserve the original learned nodes and initializer bytes. Evidence:
[preserved sam3-decoder-189/manifest.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/ce53257533ed9e7b7e0d3e5e46bcf0fe862b3ebbe3ba09defa50741500af5167.json) and
[preserved opencode/operator189.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/16be769da48bc91fa5e9af27ae3ea7d314b346978ddea5c55379aefbd7669c2e.json) (exit 0, clean child teardown and
empty post-exit GPU audit). Earlier failed reference attempts remain preserved.

These references do not establish native SAM3 acceptance. Operator178 captures
the full three-layer geometry diagnostic on CUDA0 and Vulkan0 using 70
byte-exact uploaded original parameters; all 3,050 reference node executions
use CUDA. Operator187 captures three native encoder inputs on both GPUs with
exact repeats, but compares native F16 storage against original F32 ONNX:
feature maximum absolute differences reach 1.000485 on CUDA and 1.673331 on
Vulkan. Both wrappers exit 0 with clean GPU teardown; their reports explicitly
remain diagnostics, not full-model accuracy passes. Evidence is retained in
[preserved sam3-geometry-178/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/d3d890e5a93f9af5aee6f3dd9f523deef57aa566023898a425f85fc191467a2a.json) and
[preserved sam3-encoder-187/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/dac3f4019876b3b32052aa35578a2ca6b43a06bed3ed63ab5af5385628621940.json). Original-F32 storage isolation,
native language/decoder alignment and complete PCS acceptance remain open.


### SAM3 production CUDA ViT alignment (2026-12-13)

The original-F32 production ViT now matches all 35 frozen CUDA boundaries
bit-for-bit, including the patch convolution, position addition, entry
LayerNorm and 32 transformer blocks. Two forwards execute 3,022 GPU graph
nodes each with zero CPU nodes, finite outputs and identical repeated bytes.
The focused C API contract also passes. The foreground wrapper exits zero,
with no remaining children and empty before/after GPU compute audits.
Evidence: [preserved sam3-production-252/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/446a65137ab105aa385b58364c1e82994d72523194be2cfa8eabd3e469016967.json), `foreground.json`
and `capi.xml`; the production build receipt is under
[preserved sam3-production-251/build-foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/817182dc6820565f04e44cb6ed4dd6df70b18eb7ff6faba42dd0c91d5d2d8401.json).

The first production discrepancy was caused by in-place LayerNorm affine
nodes preventing CUDA norm/multiply/add fusion. Same-input replay in
[preserved sam3-norm-graph-250/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/34f923db9415921ac4d02ddc4d66ab97c66c3af9f73108970c2b9e238d33c3ea.json) reproduces the old discrepancy
(maximum absolute difference 1.9073486328125e-6), while non-in-place affine
nodes match exactly. The existing `sam3_layer_norm` owner now preserves
fusion for its ONNX-F32 path. Reference bytes and thresholds are unchanged;
the failed production245 receipt remains retained. These results qualify
only the observed production ViT boundaries and C API contract. Full encoder
neck, native language/decoder, Vulkan, plugin and complete model acceptance
remain open.


### Alignment experiment retention and cleanup (2026-12-13)

The requested cleanup removed 66,195,177,472 allocated bytes (61.649 GiB):
1,311 superseded SAM3 raw tensor files and four obsolete wheel build,
staging or dependency directories. Original models, frozen references,
experiment scripts, failure logs, the final wheel and its installed
validation environment remain available. Other workstreams, including
`wheel-main-acceptance` and `phase6bc`, were excluded. No source was changed
by the cleanup. Evidence: `/tmp/opencode/alignment-cleanup-20261213/`
(`manifest.json`, `report.json`, `summary.json` and retained build logs).
Removed raw outputs require regeneration; historical wheel scripts that
reference deleted build or staging directories require those directories
to be rebuilt. Historical receipts retain their original scope and status.

`core/src/HtmlEntities.inc` remains required production data: the shared
`StringUnescapeHtml` implementation compiles its 2,231 HTML5 named references
into the library for OCR table text and SAM3 text normalization. It is not
an experimental output or a runtime Python dependency.

### SAM3 original-image preprocessing and CUDA neck diagnostic (2026-12-13)

The SAM3 image owner now reuses `cv_resize_linear_u8` for the frozen wrapper's
OpenCV uint8 resize and multiplies by the float32 reciprocal of 255 before
normalization. The existing SAM2 resize path remains separate. The data-only
candidate receipt [preserved sam3-preprocess-candidate-266/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/59aff283d5f43e7c7821fd5701615ff01e1caa5852643d7075025c0b44c27f21.json)
records that all three resized images and normalized inputs match the frozen bytes.

The CUDA F32 neck uses weight-first im2col/matmul with the existing strict F32
operator path. Build267 and raw-image diagnostic268 both exit zero. The latter
links the existing diagnostic static library built from production source;
it does not establish public C API model inference or plugin acceptance.
For bus, nonsquare and blank inputs, two fresh states reproduce exactly;
uploaded normalized inputs and the finest neck feature match their frozen
references bit-for-bit. The bus ViT output also matches exactly. The other
neck features retain maximum absolute differences of 1.9073486328125e-5
and 9.298324584960938e-6 across these inputs. Each forward executes 3,306 GPU
nodes and zero CPU nodes, with unchanged artifacts and empty GPU audits.
The C API contract passes all 13 internal cases (one CTest, zero skips).
Evidence: [preserved sam3-raw-production-268/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/a93cbc72ed505bf351fed54858b86a86b12c25ace90c76bddb09112f38f9f887.json),
`foreground.json`, `capi.xml` and build267's `build-foreground.json`.
These are bounded diagnostics with unchanged references and no new error
tolerance. Positional encodings, text/geometry encoders, mask decoding,
Vulkan and full-model acceptance remain open.

### SAM3 text LayerNorm isolation (2026-12-13)

The source-clone diagnostic in `/tmp/opencode/sam3-text-norm-270/` compares
the unchanged production text graph with a candidate that uses the existing
ONNX F32 LayerNorm path at the text encoder's three call sites. Both variants
run nine text cases twice on physical CUDA0, with exact tokenizer output,
repeatable tensors, no CPU model execution and empty GPU compute audits.
The foreground wrapper exits zero. The first LayerNorm is bit-exact in all
nine candidate cases; the baseline maximum absolute difference is
1.9073486328125e-6. The next discrepancy is QKV projection. Final text feature
maximum error changes from 2.130866050720215e-5 to 1.800060272216797e-5, but
intermediate errors do not improve uniformly. No text change has been applied
to production from this experiment, and no acceptance threshold has changed.
This is source-inclusion diagnostic evidence, not a production binary or
full-model acceptance result.

### SAM3 text QKV mapping and arithmetic diagnostic (2026-12-13)

Experiment271 reuses the LayerNorm candidate and changes only QKV GEMM to
the existing ONNX F32 layout. All nine texts match the frozen first-layer
QKV bytes exactly. The actual GPU-loaded QKV weight and bias also match the
original ONNX initializers byte-for-byte after the declared transpose.
The first observed difference is now the attention output after projection;
final text features retain a maximum absolute difference of
1.214444637298584e-5. Two forwards per text are deterministic, with physical
CUDA0, zero CPU graph nodes, clean GPU audits and outer exit zero. This is
a source-clone diagnostic, not a production change or complete acceptance.
Evidence: `/tmp/opencode/sam3-text-qkv-271/` (`report.json`, `summary.json`,
`weight-audit.json` and `foreground.json`). References and thresholds remain
unchanged.

### SAM3 text output projection diagnostic (2026-12-13)

`/tmp/opencode/sam3-text-outproj-272/` isolates the existing ONNX F32 GEMM
layout hint on the text attention output projection, retaining the preceding
LayerNorm and QKV diagnostic changes. All nine CUDA0 text cases ran twice
with exact repeats and no CPU model nodes; the foreground wrapper exited 0
and the before/after GPU compute audits were empty. The first LayerNorm and
QKV outputs remain byte-exact. The attention output maximum absolute error
is 1.9073486328125e-6, while the final feature maximum is
1.722574234008789e-5. This is not a uniform improvement over experiment 271.
The candidate is a source clone, not a production change or model acceptance.
The next isolation checks the frozen ONNX attention scale and captures the
attention probabilities and value product separately; references and gates
remain unchanged.

### SAM3 text attention scale diagnostic (2026-12-13)

Experiment273 verifies that the frozen optimized ONNX graph's attention
matmul alpha is 0.1249999925494194, the F32 product of its original Q/K
scale factors. Applying that product in the source clone reduces the first
attention probability maximum difference from 2.980232238769531e-7 to
1.1920928955078125e-7 across nine texts. The value product remains non-exact;
the final feature maximum is 1.5288591384887695e-5. Both variants repeat
exactly, execute on CUDA0 with zero CPU nodes, and leave empty GPU compute
audits. The wrapper exits zero. This is bounded diagnostic evidence, not
production inference or full-model acceptance. The next isolation separates
F32 scale/mask operations from softmax using the existing ONNX F32 kernel.
Evidence: [preserved sam3-text-scale-273/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/f0172e5dfc7a9d051b7a707692b193a78bbbd3f31b407eb2bc8465947c17e772.json), `report.json`,
`foreground.json` and the pinned ORT 1.23.2 sources under `source-audit/`.

### SAM3 text masked-softmax isolation (2026-12-13)

Experiment274 reuses the scale candidate and the existing ONNX F32 softmax
path after explicit F32 scaling and additive masking. First-layer attention
probabilities, value products, output projections, residuals and the second
LayerNorm are now bit-exact for all nine texts. The first captured difference
is MLP FC1; final text features retain a maximum error of
1.3083219528198242e-5. Each case runs twice with exact repeats on physical
CUDA0, zero CPU model nodes, empty compute audits and wrapper exit zero.
Evidence: [preserved sam3-text-softmax-274/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/388db4b05e994ec104a652cbe38a8c65d73600d5cec7db07c422bf9b70663db8.json), `report.json`
and `foreground.json`. This remains source-clone evidence, with no production
text change or complete-model acceptance claim.

### Current evidence and qualification contract (2026-12-14)

The compact evidence archive is
`~/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/index.json`.
It preserves 120 available artifacts as content-addressed copies and records
32 unavailable historical receipts. Missing receipts do not support current
acceptance; their historical citations are retained for provenance only.
The archive does not recreate missing PASS results or retain large raw tensors.
Preservation hashes authenticate saved bytes, not inference correctness.

`core/AICore/tools/upstream_inventory.py` now reports separate source-binding,
production-consumer, GPU-numerical, plugin, installed-wheel and release
qualification fields. Its 185 complete dependency matches among 204 frozen
registrations certify declarations only. All execution and delivery fields
remain `not_established` until the corresponding evidence is supplied; a
manifest row or model-family name never certifies a configuration.

Workflow, protocol and training verification can proceed independently of
unfinished original-model arithmetic. Final shared-binary acceptance still
requires a frozen candidate, exact source/binary/model/input identities,
supported GPU execution without CPU fallback, unchanged numerical gates and
a successful foreground wrapper. The historical wheel163 result covers only
its four selected F32 families and does not certify the current candidate,
other configurations, quantization variants or release delivery.

### Completed causal isolation and queued production checks (2026-12-14)

The [follow-up 03 index](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/index.json)
preserves completed diagnostics separately from prepared, unexecuted inputs.
The [current causal report](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/cd5d9e8be142446eb1e9da5df6f93f5dab43b88afae108301ac0fb812a372c80.json)
retains six open findings and three evidence/qualification corrections; it
does not certify the pending common candidate.

UPN's 725 mapped checkpoint tensors and 20 uploaded projection parameters
match their source bytes. Identical-input projection isolation finds the
remaining differences in convolution; GroupNorm and the production affine
output match when given identical convolution output. Observing the unit
normalization changes affine-fusion eligibility, so the diagnostic records
that observation control separately. Both proposed convolution alternatives
still require completed GPU measurements and full coarse/fine ranking gates.

Original YOLOE's four normal/PF conversions match 2,708 checkpoint parameters.
Ten uploaded convolution parameter pairs also match. The first C2f's cv1
and channel slices are exact; its first 3x3 convolution differs with identical
input and parameter bytes (maximum 1.71661376953125e-5). Replaying those operands
through the frozen cuDNN path is exact. This establishes a local arithmetic
difference, not an impossibility result for the unchanged complete gates.

The SAM3 geometry isolation matches all 70 uploaded parameters to the frozen
ONNX. Existing ONNX F32 normalization and unbatched GEMM reduce the box-prompt
geometry error from 5.1602721214294434e-5 to 4.172325134277344e-6. The production
candidate awaits its six-scenario C API rerun. DWPose's identical-input retry
also awaits execution after fixing ORT's static batch override. Workflow,
visual and EdgeSAM/Chinese-CLIP composition inputs are prepared or queued;
none are additional accepted configurations. References and gates are unchanged.

### Completed encoder isolation and pending workspace-owner fixes (2026-12-14)

The [follow-up 04 evidence index](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/index.json)
retains the latest bounded executions and pending source snapshots. UPN's
725 actual GPU-loaded parameters match the original checkpoint. All five
projection outputs, positional tensors and encoder inputs are exact in safe
single-output prefixes; the first encoder layer differs by 2.3603439331054688e-5.
Unobserved full-source outputs remain exact across observation. This narrows
the next crossover to first-attention operands and sampling arithmetic while
leaving full coarse/fine and full-graph kernel equivalence open.

The Qt5 workflow run passes 45 first-round tests and two seven-test GUI/GL
repeat rounds, with a successful foreground wrapper and child cleanup. The
six-workspace official/native captures still require visual correction and
review. The video owner-palette and VQA child-resize fixes are source changes
awaiting their pinned build and three-round focused regressions. They do not
change the host application palette. No missing historical result, numerical
tolerance, proposal ordering or argmax rule is replaced by these follow-ups.

### Executed GPU sampling and workspace follow-up (2026-12-14)

The [follow-up 07 evidence index](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-07/index.json)
preserves 282 compact artifacts, including failed precursors, with bounded
execution scopes. Three evidence/tracking findings are corrected; six
acceptance findings remain open. The 32 unavailable historical receipts
remain unavailable, and neither source declarations nor captured screenshots
establish configuration acceptance.

UPN's source-order fused CUDA sampler executes in the production graph.
All six retained bus/non-square/blank coarse/fine cases preserve the official
typed integer boxes and rounded scores, including padded input and repeat
checks. Raw logits still differ by up to 0.0030007362365722656, so complete raw
numerical acceptance remains open. A completed isolated Vulkan crossover
locates coordinate FMA and bilinear contraction differences: the retained
first-encoder sample and boundary-coordinate sample become byte-exact to the
frozen CUDA operator. The ordered Vulkan and Metal corrections are applied;
production CUDA/Vulkan verification is queued, and Metal is static-only.
An isolated sampler pass does not certify the complete UPN graph.

The matching Qt5 palette candidate passes chat, loaded-plugin and document
tests in three fresh rounds (nine selected test executions, zero failures or
skips). Applying the workspace palette on Show reaches owned dialogs without
changing the host palette. The 52 settled official/native light/dark captures
are reviewed, with filename counters, empty point-cloud instructions, panel
shades and matched compact model controls still requiring correction. The
official loaded-cloud capture omits point geometry, so native geometry
assertions cannot certify that visual comparison. Native Qt6 remains a static
compatibility review under the requested scope.

The earlier Qt5 training candidate completes two real CUDA epochs, dialog
TorchScript export and finite CUDA inference of the exported artifact on its
six-image fixture. It precedes the palette candidate and does not establish
model quality, full training coverage or common-candidate acceptance. The
installed-wheel candidate is prepared but unexecuted. Original YOLOE, SAM3
and historical DWPose numerical findings remain open; their fixed references,
thresholds, proposal order and argmax rules are unchanged.
