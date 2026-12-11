# qAnyLabeling — Engineering Notes

Detailed implementation, parity, and validation state for the qAnyLabeling
plugin. The user-facing introduction lives in [README.md](README.md); the
upstream parity audit in [UPSTREAM_PARITY_AUDIT.md](UPSTREAM_PARITY_AUDIT.md)
and the model/workflow matrix in [MODEL_MATRIX.md](MODEL_MATRIX.md).

Implementation descriptions below do not establish complete upstream
acceptance. The [current open-scope index](UPSTREAM_PARITY_AUDIT.md#current-open-scope-index--2026-12-10)
separates each configuration's binding, numeric, workflow, visual, automation
and delivery evidence, including historical candidate results.

### Current continuation — 2026-12-10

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
replace the current shapes. Skip Detection updates only the descriptions of
selected, visible, unlocked rectangles or polygons with at least three points,
preserving their geometry and metadata, autosave and undo/redo. The shared OCR
task applies the source integer/minimum-area normalization and reading order;
border-crossing crops use replicated pixels, and results retain input ownership.
The next ordinary Run returns to detection. CPU/CUDA/Vulkan window checks cover these paths. PP-OCR KIE annotation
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
python core/AICore/scripts/validate_all.py --build build_app \
  --tasks tagging --scenarios ram-upstream-demo1,ram-anylabeling-preprocess \
  --full --backend cpu --threads 4 \
  --reference anylabeling=/path/to/X-AnyLabeling-GGML \
  --output build_app/Testing/qanylabeling-tagging-full-cpu.json
python core/AICore/scripts/validate_all.py --build build_app \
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
  accuracy remain open in TODO. VQA prompt references read the actual sidecar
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
`pointcloud` suite at `52017c62` to local counterparts (77 covered, 82
adapted, 205 gap, 4 excluded). `tests/check_pointcloud_upstream_map.py`
validates it (every upstream id exactly once, referenced local tests exist in
the CTest set, every gap row names a reason). The 205 gap rows are the
backlog, not a parity claim.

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
current-artifact aggregates remain open. Both root TODO documents are needed.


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
registered in `core/AICore/scripts/validation_manifest.json` with their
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
