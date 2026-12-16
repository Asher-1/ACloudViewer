# qAnyLabeling upstream parity audit

This file is the current owner of the open parity ledger. Literal references
to `TODO.md`, `TODOS.md` and `TODOS2.md` in dated historical entries name
retired ledgers and remain only for provenance; those files are no longer
present. Current status is in the open-scope index below, not in those names.

### YOLO11s OBB source-role correction — 2026-12-10

The frozen `yolo11s_obb_botsort.yaml` URL spells the release filename as
`yolo11s_obb_car_bus.onnx`, while both English and Chinese model-zoo tables at
the same pinned revision list
`yolov11s_obb_car_bus.onnx` for this exact YOLO11s OBB recipe. The canonical
v2.4.4 attachment is pinned in the AICore shared asset catalog by SHA-256
`866cd3ee41978f019e69482c426a67751a01abb65c88672c57cc8cc15ccb3173` and exact
size; its source-preserving F32 conversion is independently compared with the
frozen ONNX adapter on the bus fixture. Two CPU attempts pass with 13 matching
detections, minimum rotated-box IoU `0.99999119`, maximum center error
`0.00008488 px`, maximum size error `0.00010059 px`, score error below
`0.000001`, and angle error below `0.00000036 rad`.

This resolves the source-role identity ambiguity and one CPU detector scenario;
it does not qualify the full detector-plus-BoT-SORT video sequence, other
inputs or thresholds, CUDA/Vulkan, quantization, GUI parity or delivery. The
former unbound entry for this configuration is removed from the current
unbound list. Its prior Qt5 XML showed a passing test body but its outer
`paseo-heavy` exit was 125 because `xvfb-run` left Xvfb alive, so the result is
incomplete. The serial re-run is queued in
`/tmp/opencode/qany-original-sam-20261209/resource-convergence/rerun-queue.json`
and uses an owned Xvfb process that is waited and reaped.

The source-role receipt is
`/tmp/opencode/qany-obb-20261210/source-role-binding-receipt.json`; model bytes,
converter identity and the numeric report are in the adjacent
`/tmp/opencode/qany-obb-20261210/` evidence directory.

### New interaction-string translations — 2026-12-10

A source-to-translation audit found thirteen newly added qAnyLabeling messages
missing from the Chinese, Japanese and Korean catalogs. The missing entries
covered cancelled inference/tracking, tracker reset and creation errors,
classification model preparation, YOLO/MobileSAM validation, video export,
shape-type validation, model verification and visualization options. All
thirty-nine locale entries now appear exactly once in the owning
`AnnotationWindow` or `AnnotationWorker` contexts. The three TS files parse as
XML and pass `git diff --check`. This closes those added strings only; it does
not establish full layout, interaction or translation parity across all 204
configurations.

### OpenVision stale finding reconciliation — 2026-12-10

The frozen upstream `open_vision-r20241010` configuration is no longer an
unimplemented local family in the current tree. Its source roles are now
represented by the existing AICore grounding owner: the
`openvision-countgd-f32.gguf` detector, the `sam2.1_hiera_large_f16.gguf`
segmenter and the pinned `open_vision_fsc147.pth` source-checkpoint reference.
The `openvision` pipeline is exposed through the public grounding catalog,
uses the OpenVision-specific 800/1333 resize and token filtering rules, and
qAnyLabeling wires its text, keyword, visual-box, point, rectangle, polygon
and rotation controls through `AnnotationWorker`.

The plugin-side model picker and batch path have an explicit
`open_vision-r20241010` row, and `tests/test_run_path.cpp` covers the exact
detector/segmenter cache paths, picker selection, default rectangle mode and
keyword controls. This closes the old “no local AICore task / no picker”
finding only. It does not qualify the row as complete parity: an independent
comparison against the original PyTorch OpenVision checkpoint, every
declared backend and quantization, repeated UI/video lifecycle coverage, and
the complete 204-row acceptance receipt are still open. The old missing-family
paragraphs below remain historical diagnostics and must not be used as the
current implementation status.

### YOLOv5s-MobileSAM plugin continuation — 2026-12-10

The upstream `yolov5s_mobile_sam_vit_h.yaml` composition is now represented by
the existing qAnyLabeling worker and AICore owners as
`yolov5s-MobileSAM (ViT-Huge)`. It reuses the catalog's original YOLOv5s and
MobileSAM source-converted weights, applies the upstream 0.25 confidence and
0.45 NMS defaults, truncates detector box coordinates before the SAM box
prompt, and preserves the source polygon/rectangle output selection. The first
automatic pass replaces annotations; subsequent point/box prompts reuse the
image embedding and append a manual object. CPU worker threads are bounded to
four and cancellation is checked on both stages.

The current Qt5 Release loaded-plugin workflow passes 1/1 focused CTest after
the fixture cache-directory correction. Its guarded runner reaped its owned
Xvfb child and the outer `paseo-heavy` process exited 0. Evidence is under
`/tmp/opencode/qany-mobile-sam-20261210/attempt-3/`; this is a plugin workflow
pass only, not an independent ONNX numerical comparison or full 204-row
acceptance.

The Qt6 continuation remains INCOMPLETE. The retained container has Qt6 and
the candidate binaries, but its old cache pointed at a deleted temporary source
tree. Repointing the cache exposed that the `/src` bind is read-only while
CMake must generate version headers; the writable-copy attempt was interrupted
after prolonged storage wait and its owned container processes were terminated.
The source hashes and all receipts are retained under
`/tmp/opencode/qany-mobile-sam-20261210/qt6/`. That attempt is incomplete and
was superseded by the current-source Qt6 GUI run recorded in the canvas-parity
continuation below; it remains historical evidence of the failed build path.

This continuation remains within qAnyLabeling plugin scope. Python wheel
bindings, installed-wheel tests and wheel delivery are owned by another
workspace and are excluded from this acceptance ledger.

### MobileSAM batch composition ownership — 2026-12-10

The native `ANYLABEL_INFER` command now exposes the upstream
`yolov5-sam-mobile` task. Its detector is listed from the YOLO catalog as
`yolov5s-source-f32.gguf`; its `METRIC_MODEL` defaults to the SAM catalog's
`sam-mobile-source-f32.gguf`, so the two model roles cannot silently resolve
from the same cache or be replaced by a different detector. The command uses
the upstream `.25` confidence, `.45` NMS and polygon defaults, and rejects a
non-source YOLOv5s detector before inference. The existing real MobileSAM
CTest now checks HELP and LIST_MODELS before exercising the GUI workflow.

The rebuilt Qt5 target passed the focused CTest output (1/1), but the outer
`paseo-heavy` invocation returned 125 while cleaning an adopted historical
zombie; that guarded run is recorded as INCOMPLETE at
`/tmp/opencode/qany-mobile-sam-20261210/batch/ctest.json`. At that point this
proved batch registration and compilation only. The later current-source Qt6
GUI pass is recorded below; neither result closes the 204-row verdict.

### OCR stale publication wording reconciliation — 2026-12-10

The current OCR owner already publishes the six source detector/recognizer
recipes and the direction classifier through `core/AICore/src/tasks/ocr/model_catalog.cpp`.
Each catalog row resolves a release URL and has a digest in
`core/AICore/include/aicore/asset_digests.h`; the shared cache is
`extract/ocr_models`. The earlier `ENGINEERING.md` wording that called these
files unpublished was stale and is corrected. This only closes the asset
availability/documentation finding. Original Paddle numeric comparison,
quantized rows, all backend combinations and complete UI/document workflow
acceptance remain separate open gates.

### Stale finding reconciliation — 2026-12-10

Several older paragraphs in this append-only audit describe source states that
were superseded by the current plugin tree. They remain useful as historical
diagnostics, but must not be read as current source findings:

* MM-Grounding-DINO import is active in `AnnotationWindow::importMmgdLabels`:
  the menu action opens the class/threshold dialog, reads the per-image JSON
  directory and installs filtered shapes through `importMmgd`. The action,
  dialog validation and malformed/threshold/export cases are covered by
  `tests/test_plugin.cpp` and `tests/test_exporter.cpp`.
* PDF preview is no longer cache-only when QtPdf is available. The current
  `PpocrDocument::ensurePdfPages` renders a cold PDF into a complete temporary
  page set before publishing the cache; `tests/test_ppocr_document.cpp` covers
  cold render, cache reuse and forced regeneration. Builds without QtPdf still
  report an explicit capability error and are not counted as PDF parity.
* Formula editing uses the rendered `PpocrLatexBlockEditor` and its source,
  preview, save/cancel and schema-preservation tests. The plain-dialog wording
  in an earlier finding is therefore historical.
* COCO pose output now uses the task-owned keypoint names, the upstream 0.25
  visibility rule and grouped detector/keypoint shapes in
  `AnnotationWorker.cpp`; the remaining pose entries are model and backend
  acceptance work, not the old fixed-label source bug.

These corrections do not close the complete 204-configuration matrix,
independent original-model comparisons, live services or native host delivery.
The frozen YOLOv5s/MobileSAM ONNX composition now passes its selected
independent source comparison on both current Qt candidates; its remaining
inputs, quantization, backend, visual and lifecycle coverage is still open.

### Current open-scope index — 2026-12-10

The frozen reference remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`:
204 configurations, 91 registered adapters and two custom-only loaders.
The current inventory has 185 configurations with declared checkpoint
matches, 187 configurations with verified source-role bindings (one additional
configuration verified by a composition receipt and one by a canonical
attachment receipt), and seventeen configurations with at least one unbound
source role. **Complete upstream
parity remains unaccepted.** None of the 204 configurations has a complete
matching receipt for all numeric, quantization, workflow, visual, automation
and native-host delivery requirements of the current serial candidate.

The machine-readable evidence is under
`/tmp/opencode/qany-original-sam-20261209/`. Its acceptance index records each
configuration's source/config hashes, original asset roles, defaults,
declared consumers, integration owner and open acceptance stages.
`all-unaccepted-configurations.json` contains all 204 open configuration
records; `remaining-configurations.json` and
`unbound-configuration-reasons.json` contain the seventeen configurations with
unbound roles. `all-open-acceptance-scope.json` additionally retains both
custom loaders, thirteen workflow scopes and the older complete-surface
audit. Unqualified means that this checkpoint has no complete matching
acceptance receipt; it does not erase implemented behavior or earlier scoped
tests.

The unbound configurations are CLRNet; EdgeSAM with and without Chinese
CLIP; EfficientViT-SAM L0/L1; GeCo; GroundingDINO API; InternImage; Remote
Server; RTMDet/RTMO; the six-role SAM3 ONNX preset; SAM-Med2D; UPN;
YOLO26s TensorRT; YOLOE-11s/V8l; and YOLOX-L/DWPose.
`unbound-configuration-reasons.json` records their exact registered IDs and
source roles. A similar filename, different checkpoint, component-only pass
or mock service does not close these bindings. The YOLOv5/MobileSAM
configuration is no longer unbound: its current-source receipt verifies all
three upstream ONNX assets and compares the complete detector-to-mask
composition on one COCO bus input. Qt5 and Qt6 each match the ordered five
labels and all five masks at IoU 1.0 against the frozen ONNX implementation
(minimum 0.98); the plugin workflow also verifies annotation replacement and
manual refinement preservation. The underlying 682-row SAM geometry remains
separately qualified on CPU/CUDA/Vulkan.

The composition evidence is
`/tmp/opencode/qany-mobile-geometry-20261210/composition-numeric-current-20261210/receipt.json`;
the resource review record is
`/tmp/opencode/qany-original-sam-20261209/resource-convergence/review-checks.json`.
The receipt records the frozen revision and source hashes, both Qt runtime
identities, the per-Qt input hashes, the three repeated GUI runs per major,
and the serial `/home/ludahai/.local/bin/paseo-heavy` entry with a six-CPU
affinity and four-thread inference cap. This selected case does not qualify
other inputs, quantization variants, GPU composition or the full model matrix.

The workflow acceptance scope includes manual annotation and data recovery;
image/video classification; shared native tracking and interactive video
segmentation; point clouds and multiple cameras; OCR/PDF/table/formula;
Chat/VQA and local VLM; real training and all source export formats; real
services; model download/cache/import/removal; format interchange; complete
layout/interaction/lifecycle checks; CLI/RPC/MCP; and native Linux/Windows/macOS
installation plus host upgrade. Python wheel bindings, installed-wheel tests
and wheel distribution are owned by another workspace and are excluded from
this workstream. Existing selected Linux tracking and point-cloud receipts
retain their original identities; they do not establish this entire scope.

A lightweight canonical full-release metadata preflight over the thirteen
source-bound AICore tasks rejects thirteen scenario declarations on each of
CPU, CUDA and Vulkan. These are the two generic depth parity rows, three
FaceDetect rows, generic RF-DETR, two RMBG rows, generic SAM, three YOLO text
encoder rows and generic YOLO matrix. They lack an independent reference or
structured numeric threshold accepted by the release gate. The exact
diagnostics and validator/manifest hashes are retained in
`release-accuracy-declaration-audit.json`. This is a declaration failure,
not a newly executed model failure; task-specific numeric passes remain
separately scoped. No accuracy assertion or release requirement was relaxed.

The current native runtime is
`33704c9f091bf51a8881288be24f595b981051eeeacb0763ce4d546721b5e86b`;
the Qt6 runtime is
`ad9b14d751b2d3e4186310d68707d43a9f431659204ee8e71dc15f98c7865aca`.
Prior candidate receipts now live in a separate historical evidence field.
Current numeric qualification additionally requires matching frozen manifest,
source and runtime identities, all expected rows, and a successful outer
heavy-launcher exit. Cancellation, a running validator, partial passing rows
or launcher exit 125 cannot qualify a gate. Serial execution status is
recorded under `serial-20261209/`; subsequent results are appended below.

### Continuation v531-v561: current depth and SAM2 source acceptance

The current depth numeric CPU matrix passes 20/20 on both Qt majors. Existing
SAM2 tiny/small F16 models pass six source-mask cases and are registered without
adding an inference engine. Exact checkpoint declarations reach 127/204 and
remain PARTIAL. The GELAN precision recipe, failed receipts, full-matrix
continuations and exact evidence paths are recorded in the v531-v561 section of
`MODEL_MATRIX.md`; queued gates are not passing evidence. Full 204 migration,
remaining strict numeric failures and platform/publication acceptance remain
open.

### Continuation v513-v530: Paddle RT-DETR R50 and current acceptance

- Cleanup remains **127.982 GiB** reclaimed; approximately 198 GiB is free
  at this checkpoint. Source checkpoints, failure receipts and active frozen
  runtimes are retained.
- Inventory `upstream-52017c-v527-inventory.json` records
  **119/204 declared checkpoint matches**, PARTIAL. Full workflow and publication
  acceptance remain separate requirements.
- v527 registers the exact Paddle R50 checkpoint through the existing D-FINE
  executor, catalog and typed API, with five source-pinned scenarios. The
  original 416 F32 tensors are preserved. Source behavior includes cubic
  RGB input, conditional sigmoid, confidence 0.25, query order, class filtering
  and coordinate lower bound 1. The UI hides the inapplicable IoU control.
- The v512 geometry-only success did not satisfy query order: its low-score
  result swapped adjacent queries. v523/v525 resolve this with explicitly
  ordered cubic arithmetic and pass **5/5 formal CPU scenarios**, including
  all 280 low-threshold detections. Score and box gates remain 0.005 and
  1.5 pixels. The compiled cubic kernel matches source bus/Zidane bytes;
  an odd random image retains 46 one-byte differences, so this is not a
  general bit-exact OpenCV resize claim.
- The shared cubic owner preserves the depth task's previous separate
  arithmetic. v523 verifies **42 format/stride/shape cases byte-identically**
  against the old depth implementation. Full affected depth gates remain
  required. v526 reconverts RT-DETR L/X byte-identically to v503.
- v504 failed a test-side catalog ownership error: D-FINE entries had been
  added to qYOLO's expected counts. v514 restores the unchanged YOLO counts
  (353 total / 123 detection), retaining the original failures. Both corrected
  Qt sequences remain active. v528 builds the R50 version for **86 cases x3**
  per Qt major, followed by loader and original-source sample audits.
- v529 executes the current **176-row** native CPU matrix; v530 queues its
  Vulkan/CUDA matrices after v511. These commands remain pending and are
  not counted as passing evidence. v507/v491 and OCR/aggregate gates continue.
- DocLayout v489 completes **82 cases x3 on both Qt majors**, plus loader
  and original-sample audits. Native v459 completes **140/140 Vulkan PASS**
  and **140/140 CUDA PASS**. YOLOv9 and DAMO continue serially in v483.
- Runner tests pass **186/186** and the strict public plugin-boundary audit
  passes after R50 registration. No RF-DETR or SAM implementation is changed
  by this continuation. Complete 204 migration, remaining numeric failures,
  publication and full platform acceptance remain open.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
  (`rtdetr-v514-catalog-owner`, `rtdetr-r50-v523-kernel`,
  `rtdetr-r50-v525-focused`, `rtdetr-v526-conversion-regression`,
  `rtdetr-r50-v527-registration`, `rtdetr-r50-v528-build`,
  `rtdetr-r50-v529-source`, `rtdetr-r50-v530-gpu`, `gpu-v483-continuation`).

### Continuation v493-v512: RT-DETR source graph reuse

- Cleanup remains **127.982 GiB** reclaimed; approximately 204 GiB is free.
  Pinned source checkpoints, failed numeric evidence and active frozen
  runtimes remain retained. New runtime snapshots share unchanged files.
- Inventory `upstream-52017c-v503-inventory.json` records **118/204 declared
  checkpoint matches**, PARTIAL. These declarations do not certify complete
  migration or workflow acceptance.
- v503 integrates RT-DETR L/X through the existing D-FINE graph, session,
  catalog and public result API. All original F32 payloads are preserved.
  Source confidence filtering, query order, float32 coordinate restoration,
  class selection and preserve/replace controls are retained. Ten additional
  manifest declarations cover bus, Zidane, empty, low-confidence and class
  filtering. Both entries remain local-only pending publication acceptance.
- Independent v502 source experiments show stable counts/labels and scores
  within the existing D-FINE band. X low-confidence has one one-pixel corner
  difference; its stricter experimental failure is retained. The formal
  gate remains unchanged at 0.005 score and 1.5-pixel box error and additionally
  requires source query order. This is not a bit-exact equivalence claim.
- v504 builds and freezes both Qt majors for 84 registrations repeated 3x,
  loader checks and two original public-checkpoint sample audits. v507 runs
  the complete 171-row current native-owner CPU matrix. v511 queues its
  Vulkan/CUDA matrix behind the serialized v505 continuation. All remain
  pending; queued commands are not acceptance evidence.
- v489 Qt6 completes 82 registrations 3x plus loader and sample audits;
  Qt5 remains active. Native v459 Vulkan completes **140/140 PASS**; CUDA,
  YOLOv9 and DAMO remain serialized in v483. v506 ensures the verified
  reserved GPU parent is resumed if v483 reaches its missing cleanup helper;
  an orchestration failure must remain distinct from numeric row results.
- Paddle RT-DETR R50 is a separate source contract: cubic input resize,
  conditional sigmoid, query order and coordinate lower bound 1. v508
  preserves all 416 F32 tensors during static normalization. The first
  isolated native candidate fails at constant-mask Where; v512 lowers this
  to exact zero/original-row selection through existing GatherND. R50 is
  not registered or counted yet; independent numeric acceptance is pending.
- Full 204 migration, strict numeric failures, OCR and aggregate/UI gates,
  remaining native backend acceptance and model publication stay open. Evidence:
  `build_app/Testing/parity-continuation/model-port-inspection/`
  (`rtdetr-v503-registration`, `rtdetr-v504-build`, `rtdetr-v507-source`,
  `rtdetr-v511-gpu`, `rtdetr-r50-v508-inspection`, `rtdetr-r50-v512-lowering`,
  `gpu-v483-continuation`).

### Continuation v486-v492: DocLayout source migration

- Cleanup remains **127.982 GiB** reclaimed; approximately 209 GiB remains
  free. Original source checkpoints, failed gates and active frozen binaries
  are retained. This continuation uses shared payload links for new runtimes.
- v488 inventory records **116/204 declared checkpoint matches**, PARTIAL.
  Declaration coverage does not establish complete workflow acceptance.
- Formal DocLayout conversion v486 is byte-identical to the qualified v485
  F32 container: SHA-256 `908bac2484c6282efdd2b1a1decf948fdfc016197c3db3ae5e946fa60128212a`.
  Both official document pages, low confidence and empty input pass CPU
  source truth (4/4); maximum box-center error is 0.0001220703125 pixels.
- v488 extends the existing YOLO converter, graph, catalog, public C ABI,
  shared assets, worker and class dialog. Five pinned manifest declarations
  cover document pages, low/empty results and source class selection.
  End-to-end TopK precedes class filtering; NMS class selection precedes its
  caps. A focused geometry fixture protects this order. The source adapter
  declares multiple output modes but always creates detection rectangles;
  no invented point/polygon conversion is substituted for that behavior.
- v489 builds and freezes both Qt majors for 82 registrations repeated 3x,
  followed by loader and public-sample audits. v491 will run the 161-row
  current native-owner CPU matrix, including the new document scenarios.
  These gates are active; three-backend completion remains pending.
- DAMO v484 completes **63/63 CPU PASS**; v477 Qt6 completes **81 cases x3**
  and loader/sample audits. The Qt5 third round remains active.
- Gold v487 proves the source and native letterbox tensors byte-identical
  across 1,228,800 floats. The remaining Gold-N GPU corner error is therefore
  downstream of input preparation; strict thresholds remain unchanged.
- v492 acquires the three exact RT-DETR upstream checkpoints independently;
  Ultralytics and Paddle adapters have different numeric contracts and are
  not treated as interchangeable. Acquisition is not migration acceptance.
- Runner tests pass **186/186** and strict plugin ABI-boundary audit passes. Full
  204 migration, OCR/aggregate gates, serialized GPU acceptance and remaining
  strict numeric failures are still open.

### Native variant continuation — 2026-12-04 (v473-v485)

The current pinned inventory reports **115/204 declared checkpoint matches**
and PARTIAL. These declarations do not certify complete workflow parity.
Cleanup has reclaimed **127.982 GiB**, with about 209 GiB currently free.

DEIMv2 passes 73 registrations three times on both Qt majors; Gold passes
77 registrations three times on both majors, with loader and sample audits.
The corrected native source matrix completes CPU **140/140 PASS**; unchanged
Vulkan/CUDA commands continue through the repaired serialized v483 queue.

DAMO T/S/M/L pass native CPU 12/12 and Vulkan/CUDA 24/24; the existing 47-row
D-FINE CPU matrix also passes. They are registered through the same executor
and catalog, with pre-NMS class filtering and source-preserving uncapped
outputs. The expanded 63-row source matrix and 81-case repeated dual-Qt
gates remain active. Gold-N low-threshold GPU precision remains unresolved;
the isolated scalar-Div candidate also fails and was not integrated.

DocLayout-YOLO's original dilated/gated graph is being checked against two
pinned official document pages before registration. Application inference
remains GGML/GGUF. Full migration, remaining numerical failures, OCR and
aggregate/UI acceptance remain open; publication stays held.
Evidence: continuation v473-v485 and
`build_app/Testing/parity-continuation/model-port-inspection/`.

### Native variant continuation — 2026-12-04 (v460-v472)

The current pinned inventory has **111/204 declared checkpoint matches** and
remains PARTIAL. It does not certify complete upstream workflow parity.
RT-DETRv2, DEIMv2 and Gold-YOLO extend existing task owners; application
inference stays GGML/GGUF. ONNX/ORT are offline conversion and independent
reference tools only. Existing Grounding 23-scenario three-backend evidence
and the user's vendor-service deferral remain unchanged.

Gold N/S/M/L pass CPU 12/12. Combined Vulkan/CUDA pass 22/24; Gold-N
low-threshold collapsed-box coordinate errors remain unresolved under the
unchanged gate. Gold dual-Qt 77-case repeated gates are active. DEIMv2 Qt6
passes 73 cases three times plus loader/sample audits; Qt5 and the corrected
140-row three-backend source acceptance are not yet complete. DAMO's four
native prototypes pass CPU 12/12 and await serialized GPU qualification and
existing-model regression before production registration.

Cleanup has reclaimed 127.982 GiB. Receipts and remaining failures are in
continuation v460-v472 and its referenced
`build_app/Testing/parity-continuation/model-port-inspection/` artifacts.
The full migration, strict numeric failures and remaining aggregate/UI gates
remain open; publication stays held.

Audit baseline: the ACloudViewer worktree and local upstream
`/home/ludahai/develop/code/github/dl/X-AnyLabeling-GGML`, commit
`745f6c355f94cddb06f6965b3a4118f82033e935` (v4.1.3). The live upstream HEAD
is `52017c623014d5c8f23bce90761d9f1df9a8a9e1` (v4.3.4); every range up to it is
recorded in the sections below. Feature parity, model
publication, numerical/performance acceptance and packaging are separate
contracts. A focused pass does not establish complete upstream parity.

- **Aligned within scope**: implementation, source comparison and reproducible evidence exist.
- **Partial**: the main workflow exists, with remaining model, visual, quantization or platform coverage.
- **Open**: no equivalent implementation or qualification is complete.
- **Matches upstream absence**: upstream has no registered workflow; do not invent one and claim parity.


## Full-page layout alignment pass (upstream `ff0838a2`)

Scope: UI/layout layer only against the local upstream checkout. No AICore C
ABI, inference worker, or document/sidecar format change. Qt5/Qt6 divergent
APIs go through `QtCompat.h`. Evidence is the registered offscreen ctest subset
(46/46 PASS) plus the manual `compare_*_upstream.py` source-execution tools.

Landed this pass:

- Bottom image-tag bar: faithful `ImageTagsWidget` port (flow-layout rounded
  chips, inline circular +/−/© buttons, inline add/edit editor, batch mode),
  replacing the old full-width button row + `QListWidget`. Upstream object
  names and the 28 px / 3-row geometry are asserted offscreen.
- Central workspace: canvas `RoundedPanel`, inline `CompareViewSlider` between
  canvas and tags, status-bar checkbox removed (review state carried by the
  window-title marker and sidecar), `[checked]` title marker.
- Settings dialog shell: frameless translucent 920×600 minimum, custom nav
  items, bottom status strip.
- Right sidebar: upstream `thumbnail_container` preview added.
- `LabelDialog`: upstream grid/review layout, 24 px controls, radius-8 choices
  panel and button QSS; geometry asserted in `test_plugin`.
- Config data layer: `AnnotationDefaults.inc` now byte-matches the upstream
  YAML (`canvas/attributes/font_size`=8 and colors, `canvas/wheel_navigation_mode`,
  root `image_jump_step`); reader key paths aligned; `compare_config_upstream`
  PASS (defaults, shortcuts incl. the `undo_last_point` proxy's shared Ctrl+Z,
  dark palette/QSS, canvas background, classifier prompts).
- Attribute overlay rendering rewritten to upstream `canvas.py` L5306 (see the
  attribute-font-size note above); `compare_render_upstream` attribute cases
  dropped from MAE 20–42 to 0.4–3.7.

Evidence status / honest boundaries:

- Chat/VQA, PPOCR table/rich/pipeline, tagging, cuboid, document and shape-batch
  source comparisons PASS. Chat dataset-import normalizes the fork-pinned
  document version (sidecar format is a hard constraint).
- Point cloud: 8/9 source comparisons PASS (view, camera, camera-render,
  gestures, dataset, colors, mesh, cuboid). The GL-framebuffer reference
  comparison (`compare_pointcloud_render_upstream`) needs a GL-capable upstream
  PyQt6 reference environment; offscreen here leaves the source `_gl` widget
  uninitialized. The plugin-side GL regression `test_qanylabeling_pointcloud_ui`
  passes; full-window GL/streaming visual parity stays open under gap #7.
  - Update (2026-11-29): `compare_pointcloud_render_upstream` now runs its
    upstream reference on this host and PASSes (6 rows); see the
    "Point Cloud io parity" section below. Full-window streaming parity is
    still open under gap #7.
- `compare_render_upstream` still flags rotation-handle and description-text
  raster differences (MAE ~1–10) and borderline Qt5/Qt6 label font-metric
  deltas. These are canvas drawing-algorithm/font-raster differences outside the
  layout layer; tracked under gap #6, not regressed by this pass.
- Popup, Navigator, RelationFilter/RelateOptions, Video, Classifier and Remote
  pages are covered by their registered offscreen tests
  (`popup_probe`, `relation_filter`, `relate_options`, `video_ui`,
  `classifier_run_path`, `remote`), all PASS. Train/Loma bridge have no upstream
  counterpart; internal-consistency checks only (`loma_bridge` PASS).


## Open parity gap ledger (2026-11-05)

This ledger owns the remaining upstream alignment rows (it moved
here when `TODO.md` was retired; the closed-row evidence lives in
the sections above and in git history).

| # | Area | Gap | Owner / landing | Status |
|---|------|-----|-----------------|--------|
| 1 | OCR interaction | `Skip Det (On/Off)` persistent toggle; ordinary Run recognizes selected existing OCR shapes | Public `aicore_ocr_recognize_regions`; preserve each supported shape's geometry and metadata, autosave and undo/redo | Qt5 real-model interaction path passes for selected PP-OCRv4 rectangles/polygon, untouched unselected/locked annotations and toggle-off detection restore. Preset-ID gate matches source v4/v5/v6 allowlist; Japanese v3 runtime, v5/v6 GUI, rotation GUI, screenshot parity and full OCR/backend matrix remain untested |
| 2 | OCR interaction | Direction classifier `cls` (`use_angle_cls`, 0/180 flip before recognition) | Public AICore optional classifier/options/typed orientations; task-owned recipes and local converted F32 weights | Implemented for run/recognize and enabled by default. Corrected 2026-11-28: nothing is left to publish — `ppocr-cls-{f32,f16,q8_0}.gguf` are published PP-OCR release assets of the AICore catalog with pinned digests and the shared automatic cache. The only open part is the original-source Paddle comparison, which needs a reference interpreter this host does not have (see the v4.3.3 → v4.3.4 section below). Corrected 2026-11-29: the reference interpreter exists on this host (`~/cloudViewer_data/reference/ocr_paddle/bin/python`, CPU and CUDA Paddle); the `--full` OCR matrix ran against it on CUDA and the classifier row passes (see the 2026-11-29 section below) |
| 3 | OCR geometry | Full source det/rec polygon and transcription equality on a shared corpus | Consume the merged upstream OCR implementation; retain source integer corners and exact rectangle classification in the annotation adapter | LANDED (2026-11-05): `test_qanylabeling_ppocr_corpus` drives the PaddleOCR TableRec val split — 100 real-document pages, 5373 cells — through a full PPOCR det adapter round trip (import keeps exact integer corners and transcriptions, export restores them); dataset-level inference accuracy stays with the AICore gate |
| 4a | OCR evidence | Current model/backend acceptance | Merged public OCR catalog: det-ch, rec-ch, rec-en and CDLA layout, F32/F16/Q8_0. Current common-runner results are 15/15 on each of CPU/CUDA/Vulkan, plus real-window checks on all three. Gate ownership moved fully into `validation_manifest.json` (structured OCR scenarios incl. the WER/CER/Hmean source-comparison rows) executed by `validate_all.py`; the retired OCR_RELEASE_GATES.md ledger is superseded (2026-11-05). **Tiny accuracy gates fixed (2026-11-05)**: the four open rows were traced to the tiny containers' residual quantized weights (each tiny Q8_0 container held exactly ONE weight tensor and the F16 detector's rounding shifted DB decision-boundary pixels on 3 of the 50 labelled pages). Fix: reconverted the tiny F16 containers with the detector graph and sigmoid path pinned F32 (policy `keep_f32`), published the new detector/recognizer F16 GGUFs (release 398339658, pins `45e2072c…`/`1cfbb886…` in `asset_digests.h`), and retired the tiny Q8_0 and tiny-detector-F16 variants (catalog `model_catalog.cpp` skips them; manifest rows removed; pipeline gained `--det-quant` for the mixed F32-detector + F16-recognizer rows). Fresh CPU tiny matrix: **13/13 PASS** (`aicore_validation_ocr_tiny_cpu.json`), incl. labelled-scenes-F16 with `hmean_delta=0.0, e2e_wer_delta=0.0`. Open: the GPU original-source comparison still needs the original-source Paddle GPU reference interpreter (`{reference:ocr_paddle_gpu}` in the manifest). Corrected 2026-11-29: that interpreter exists on this host (`~/cloudViewer_data/reference/ocr_paddle/bin/python`, Paddle 3.0.0 GPU) and the 36 `ocr_paddle_gpu` rows pass with it; the remaining open part was the `{reference:ocr_cuda}` venv, see the 2026-11-29 section. Corrected 2026-11-28: the token was written `{reference:ocr_cuda}`, and an unconfigured reference now makes the layout and det/rec probes exit 77, so the runner reports SKIP instead of a failed row. Corrected 2026-11-29: that exit-77 contract holds for the layout and det/rec probes, but the 113 ONNX original/stored-weight and source-pipeline rows that take `{reference:ocr_cuda}` as `--source-benchmark-root` still raise `ValueError` (rc=1 FAIL, not SKIP) when the reference is unconfigured; on this host the reference exists only as the Paddle interpreter (`ocr_paddle`), not as the dedicated onnxruntime-gpu venv, so the first `--full` CUDA run reported 113 environment failures against 48 passes (see the 2026-11-29 section) | Closed-row ledger below records the pre-migration history; the open rows above are the live gate list |
| 4 | Region/KIE | Optional layout, PP-OCR KIE annotation format and source v5/v6 recipes | Layout is off by default; preserve real classes/reading order. Entity/link format round trip is implemented; source registers no SER/RE auto model. All six active source OCR presets have local F32 recipes through public OCR | Local workflows implemented. Corrected 2026-11-28: no weight is unpublished — the CDLA and PPLCNet layout families, all six source presets and the direction classifier are published in the PP-OCR release and enumerated by the catalog (F32/F16/Q8_0, `test_catalog_remote_assets`), cached under `extract/ocr_models`. The dataset/quantization gates execute as the same manifest rows as 4a; the original-source Paddle graph rows need the reference interpreter. Corrected 2026-11-29: the Paddle reference interpreter exists and the `ocr_paddle` / `ocr_paddle_gpu` rows pass against it; the dedicated onnxruntime-gpu venv for the 113 `ocr_cuda` rows is recorded in the 2026-11-29 section |
| 6 | Visual parity | Screenshot-level layout comparison against the in-tree upstream references | Manual fixture pass per panel using `docs/images/*` baselines; controlled GL geometry comparison is separate | Partial (2026-11-05): `test_qanylabeling_canvas_gate` adds rendering-difference gates for display modes, the overlay grid and fill-only opacity through the loaded plugin; full-window theme/typography fixture pass remains open. Rechecked 2026-11-28: the rotation-arrow restyle, button captions and description text are visual-only surface with no behaviour change; the row stays open until screenshot baselines exist. 2026-11-28 (v4.3.4 pass): the group overlay and KIE linking are now single owners ported from the source (`paintGroups` from `_paint_groups`, `paintLinking` from the KIE block, shared by the live canvas and the exported image), with pixel tests and eight mutation proofs in `test_qanylabeling_canvas` |
| 13 | Baseline evolution | Upstream v4.2.1 → v4.3.1 (27 commits, `cd26942a..4601c0e0`) landed after row 12 | Feature/fix commits verified in UPSTREAM_PARITY_AUDIT.md (Fresh observation 2026-11-05, second pass): landed check-status panel controls, attribute font size, overlay grid, image jump step, fill-only opacity; Unlimited-OCR-2/WeVisOne-VL await catalog weights (corrected 2026-11-28: the WeVisOne-VL catalog weights were already published and its local path landed, see "Local WeVisOne-VL" below; Unlimited-OCR-2 has no upstream local path); upstream batch-panel and Python-window fixes have no plugin counterpart | Checked — no reopened rows |
| 14 | Baseline evolution | Upstream v4.3.1 → v4.3.3 (22 commits, `4601c0e0..ff0838a2`) plus the v4.3.1-range items that the second pass classified as visual-only or counterpart-less (sticky rotation `c0fa744d`, batch skip statuses `69f8d438`, relation management `f2d6f4cd`) | Feature/fix commits landed in the plugin in this pass; see "Upstream baseline evolution: v4.3.1 → v4.3.3" below | Checked (2026-11-27) — rows reopened by the correction note are closed; YOLO end-to-end export (`4fe748c5`) was already implemented, the legacy end2end loader default (`ff0838a2`) and the brush polygon mode / polygon hit prefilter (`6c4bc687`, `974ad8d7`, `85b53c5c`, `f25112a1`) are recorded in the v4.3.1 → v4.3.3 section. Unlimited-OCR-2/WeVisOne-VL remote surface and the headless remote VLM classification landed 2026-11-28 (see the 2026-11-28 section below); local weights for the two models stay open (corrected 2026-11-28: the WeVisOne-VL local path landed on the published 12-file catalog, see "Local WeVisOne-VL" below; Unlimited-OCR-2 is server-side only upstream, so remote parity is its complete desktop surface) |
| 7 | Point cloud | Remaining camera panels, shortcut/gesture and full-window rendering details | Cuboid geometry/sidecars/orthogonal editing, task classes, dataset transactions, multi-camera configuration and preview are implemented. GPU RGBA/depth ownership picking now covers occlusion, equal-depth ties, point footprints and continuous brush strokes. Selection projection now caches 16-pixel tiles and reuses them across brush events; 18,216 creation-ray queries match | Partial — background frame loading, bounded prefetch, selection tiles and focus animation are implemented; complete camera-panel and visual/interaction parity remain. Rechecked 2026-11-28: no camera-panel commit in the v4.3.1 → v4.3.3 range. 2026-11-28 (v4.3.4 pass): the camera-panel remainder landed against the unchanged upstream `camera.py` / `icons.py` — see "Camera panel parity" in the v4.3.3 → v4.3.4 section below. Remaining: the GL-framebuffer reference comparison (needs a GL-capable upstream reference environment). 2026-11-29: the per-test mapping of the upstream point-cloud suite is recorded in `tests/upstream_pointcloud_test_map.json` (current Wave 3 2026-12-11 inventory: 368 upstream tests, 249 covered / 112 adapted / 7 excluded / 0 gap) with `check_pointcloud_upstream_map.py` as the static source/owner checker; the former 205-gap count is historical. Adapted host/subset limitations and full GL visual parity remain open |
| 9 | External services | Remaining live services and multi-model source pipelines | Remote Server transport, ChatBot/VQA and the local OpenVision/CountGD + SAM2.1 composition have separate owners; service inference remains remote and local inference remains in AICore | Partial. The OpenVision local owner and qAnyLabeling picker/batch path are landed; live Remote Server/GroundingDINO service acceptance, the remaining source pipelines, independent model comparisons and complete lifecycle evidence remain open. The old “OpenVision is a confirmed-missing local family” note is historical and superseded by the 2026-12-10 reconciliation above |
| 10 | Config module | Upstream `configs/auto_labeling/*.yaml` carries per-model interaction defaults (display_name, conf/iou thresholds, input size) that the picker should surface per model | AICore catalog owns model facts (ownership map): extend catalog entries with the interaction-default fields, plugin reads them from the catalog — never a private yaml table in the plugin | LANDED: facedetect 2026-09-30; the yolo catalog carries `confidence_threshold`/`iou_threshold` per entry and the picker applies them (`model.confDefault/iouDefault = entry->…` in AnnotationWindow, applied at selection); rfdetr entries carry `confidence_threshold`; the ocr preset entries carry the full source threshold set (det_thresh/box_thresh/unclip_ratio/max_side/rec_batch/cls_batch/drop_score) consumed by the OCR workflow |
| 11 | Packaging | Run/.exe/.app installers must carry the plugin resources (translations qm, docs) and rely on catalog remote-download for models; default model per task must match upstream | Existing docker/build scripts + qrc resources; verify installer contents per platform (Linux/Windows/macOS) | Linux generated plugin install rules, stripping and Unicode-path relocation are verified below; complete Linux installer and native Windows/macOS package verification remain open. 2026-11-28: Linux DESTDIR staging of the classify-vlm build verified (`plugins/libQANYLABELING_PLUGIN.so`, embedded zh/ja/ko catalogs, mock suite 5/5 against the staged copy); the installer itself and native packages stay open |
| 12 | Baseline evolution | Upstream v4.1.3 → v4.2.1 (43 commits, `745f6c35..cd26942a`) landed after this table was drafted | Feature/fix commits verified against the plugin tree in UPSTREAM_PARITY_AUDIT.md (Fresh observation 2026-11-05); visual overhaul tracked by gap #6 | Checked — no reopened rows; the Use Test Data bundle and the explicit-parameter attribute tests are plugin-side additions recorded in the same audit note |
| 15 | Baseline evolution | Upstream v4.3.3 → v4.3.4 (10 commits, `ff0838a2..52017c62`), the v4.3.3-range `9ebe2609` the previous pass did not list, and the camera-panel remainder of gap #7 against the unchanged upstream `camera.py` | Feature/fix commits landed in the plugin in this pass; see "Upstream baseline evolution: v4.3.3 → v4.3.4" below | Checked (2026-11-28) — training dialog project and export state, dataset YAML validation, tilted PPOCR boxes, rotation boundary reset, smooth zoom / free panning / boundary clipping, the camera panel and the group/KIE overlay landed. Relinked 2026-11-29: the `.so` is rebuilt after the concurrent `PointCloudWindow.cpp` edit settled, the 49 runtime tests that load it pass, and the Replace / mask-fineness and training-dialog window-level checks ran with mutation proofs (see the 2026-11-29 section below) |

## Fresh observation (2026-11-05, second pass)

Note: the historical observations below reference the retired
`OCR_RELEASE_GATES.md` ledger; its full text stays in this repository's git
history, and the live OCR gate ownership is the structured
`validation_manifest.json` OCR rows executed by `validate_all.py`.

### Upstream baseline evolution: v4.2.1 → v4.3.1 (27 commits)

Upstream moved from `cd26942a` (v4.2.1) to `4601c0e0` (v4.3.1): 27 commits,
128 files. All feature/fix commits were checked against the plugin tree.

Landed in the plugin during this pass:

- Canvas-panel annotation check status controls (upstream `98c40c9d`):
  pass/fail/pending buttons on the `canvas_adjustment` panel wired to the
  existing `setAnnotationChecked` owner, mirrored in `syncAnnotationChecked`.
- Configurable attribute-overlay font size (upstream `15a30881`): the
  `canvas/attributes/font_size` key (default 8) plus an adjustment-panel slider
  feed `drawAnnotationAttributes`; the startup push applies the configured size
  to the canvas. The overlay itself now matches upstream `canvas.py` L5306:
  normal-weight Arial, 4/2 padding, `horizontalAdvance` width, shape-right
  placement with overflow flip and bounds clamp, and a 4 px rounded box.
- Adjustable overlay grid (upstream `05ad5927`): `setGridOptions` draws the
  fixed-size image-space grid with visible-cell culling, optional coordinate
  labels once cells exceed the text threshold, and panel controls
  (`AnnotationGridCheck`, size spin, color combo, labels, opacity).
- Configurable image jump step (upstream `421dfa9e`):
  `image_jump_step` (default 10) drives the new
  "Forward/Back %1 Images" commands.
- Fill-only opacity (upstream `faab50b2`): the opacity slider now adjusts
  annotation fills only — the global paint opacity was removed, fills draw
  in their own pass at the slider value, strokes stay fully opaque, and
  masks keep the fill-class adjustment.
- Wheel navigation mode (upstream `27ec8fa8`): the
  `canvas/wheel_navigation_mode` key ("direct" default keeps cursor-anchored
  zoom; "traditional" pans the viewport with the wheel) plus
  `setWheelNavigationMode` on the canvas, wired through the settings/config
  chain like the other wheel options.
- Verified already present: File-menu Settings entry (`9ad69a93`), directed
  relation arrows (`f2d6f4cd` rendering), keep-tool interactions, three-state
  review shortcuts, wheel rectangle editing.

Recorded without a plugin counterpart (honest boundaries):

- Unlimited-OCR-2 multi-page PDF parsing (upstream `66ef84a0`) and
  WeVisOne-VL previews (`0e91016e`) need new published weights and AICore
  task support; the plugin consumes catalogs, it does not host model tables.
  Superseded 2026-11-28 for the remote half: the Remote Server surface now
  carries both (joint document inference, task selection, artifact/preview
  export; see "Remote document/VLM parity and headless VLM classification"
  below). Local weights for the two models are still
  unpublished, so there is no local AICore task to consume yet (open).
  Corrected 2026-11-28: that verdict was wrong. Upstream serves both models
  through X-AnyLabeling-Server only (`configs/models.yaml`; Unlimited-OCR-2
  runs `transformers` or `sglang` on the server), so it publishes no desktop
  local path for either. This repository already published the 12-file
  WeVisOne-VL catalog (`aicore_wevisone_model_*`, Hugging Face / GitHub
  release URLs with the shared automatic cache); the local plugin path that
  consumes it landed the same day ("Local WeVisOne-VL" below). Unlimited-OCR-2
  keeps the remote surface as its complete desktop counterpart.
- Concurrent multi-image classifier batching (upstream `beff01ff`) and
  batch-processing skip-status filters (upstream `69f8d438`) belong to the
  upstream auto-labeling batch panel; the plugin's GUI inference is
  per-image (AutoRun) and its headless batch command has no image loop yet,
  so there is no corresponding consumer to extend without inventing a new
  panel. Superseded 2026-11-28: the classifier MultiTask and concurrent batch
  half landed in the Image Classifier ("Classifier MultiTask and concurrent
  AI batches" below). The headless `AnyLabelingBatchCommand` does iterate
  images (`collectItems` + `runBatch`, one model load per run); what it lacks
  is a remote vision-language classification task, which upstream itself only
  exposes in the GUI classifier (no headless CLI upstream). Superseded
  2026-11-28 (headless half): `ANYLABEL_INFER TASK classify-vlm` runs the same
  classifier batch headlessly against the saved or an explicit chat service
  (same section below).
- UI-scale oscillation (`ff667b3a`) and dialog-exit restore (`537086d8`)
  are Python-widget-specific fixes; the Qt C++ window/parent activation
  path does not have the defect surface.
- Workflow list reorder (`ab045172`) and the rotation-arrow restyle plus
  auto-labeling button captions (`c0fa744d`) are visual/copy surface inside
  the upstream widget system; the plugin has its own theme and rotation
  direction rendering (gap #6 owns pixel-level acceptance).
- Hidden-control shortcut guards (`83dc8fad`) patch the upstream pattern of
  shortcuts that simulate clicks on panel buttons; every plugin shortcut is
  a QAction command (`registerShortcut`), so no hidden-widget trigger
  surface exists.
- PPOCR export directory (`ce284215`) is already stronger in the plugin:
  `exportPpocr` opens an explicit directory dialog pre-filled from
  `m_outputDir` instead of silently picking a directory.

New corpus and visual gates (gaps #3/#6 progress):

- `test_qanylabeling_ppocr_corpus`: the PaddleOCR TableRec val split (100
  real-document pages, 5373 cells) drives a full PPOCR det adapter round
  trip — exact integer corners, exact transcriptions, exact rectangle
  classification, both directions. Honest skip when the shared archive is
  absent.
- `test_qanylabeling_canvas_gate`: rendering-difference gates through the
  loaded plugin — display modes, the overlay grid and the fill-only opacity
  semantics (annotation-free frames must not react to the slider).
- `test_plugin` now pins the v4.3.1 surfaces end to end: the check-status
  buttons, the attribute font slider, the grid checkbox and the
  Forward/Back 10 Images commands.

### Upstream baseline evolution: v4.3.1 → v4.3.3 (22 commits, 2026-11-27)

Upstream moved from `4601c0e0` (v4.3.1) to `ff0838a2` (v4.3.3): 22 commits.
The audit target is the upstream HEAD, so this pass also corrects two
v4.3.1-range conclusions above that were drawn from the older baseline.

Correction to "Recorded without a plugin counterpart" (second pass):

- `c0fa744d` is not only visual/copy surface: it also adds the sticky
  rotation handle, Shift-accelerated grouped nudge with bounds clamping and
  Alt-wheel rectangle/brush-radius editing. These landed now (below); the
  rotation-arrow restyle and button captions remain gap #6 surface.
- `69f8d438` does have a consumer: the plugin's Auto Run panel is the image
  loop, so the skip-status filter landed there (below). The multi-image
  classifier batching half landed on 2026-11-28: see "Classifier MultiTask
  and concurrent AI batches" below.
- Directed relation arrows were present, but `f2d6f4cd` also ships relation
  editing, deletion and management; only the arrows had been ported. Landed
  now (below).

Landed in the plugin during this pass:

- classes.txt UTF-8 BOM handling (upstream `ef46fb85`): the single
  `splitLabelTextLines` helper drops a leading BOM so the first class
  survives; pinned by `YoloImportDropsLeadingUtf8Bom`.
- DOTA `imagesource`/`gsd` headers (upstream `8de0ab6b`) with malformed rows
  still reported (`788b191f`), covered in the exporter tests.
- Alt-wheel rectangle/brush-radius editing (upstream `4481c8c6`): plain
  wheel keeps zoom, Alt+wheel resizes.
- Canvas editing (upstream `07753945`, `c0fa744d`, `116e1480`): Ctrl rubber-band
  box selection, arrow-key nudge (Shift ×10 only for a complete group,
  clamped to the image), one undo step per key burst, sticky rotation handle
  and Alt-drag vertex erasing.
- Export review-status filters (upstream `d5839eda`): YOLO and VOC exports
  gained the Save with images / Skip empty labels / Skip unchecked / Skip
  passed / Skip failed options; DOTA stays option-less like upstream.
- Auto Run skip statuses (upstream `69f8d438`): Pending/Passed/Failed
  checkboxes persisted under `batch/skip_statuses`, skipped rows excluded
  from the batch with a "%1 to process, %2 skipped" summary.
- Relation management (upstream `f2d6f4cd`): "Manage Relations" action
  (list, canvas preview, Edit/double-click), an Edit Relation dialog with
  Delete, double-click on a selected relation chip to edit, Delete key on a
  selected chip to remove, and the review state reset on every relation
  create/edit/delete. The sidecar schema follows upstream `f2d6f4cd`: a
  relation is `{subject_id, object_id, label, score}` and the ids are the
  shapes' `other_data["shape_id"]` (32 hex chars, assigned lazily when a shape
  joins a relation; a pasted shape drops its id). The Relation Filter, canvas
  overlay and CSV export keep consuming resolved index rows built from those
  ids, so deleting or reordering shapes no longer misaddresses a relation. A
  sidecar written with the earlier `subject_index`/`object_index` form still
  resolves by position until the relation is edited. RelateAnything inference
  output stays a transient table (never written to the sidecar), and upstream
  has no local RelateAnything model: its only automatic relation source is the
  remote server (`remote_server.py`), which emits the same id-based schema.
- PPOCR naming (upstream `a43a9905`): "Document Parser" window title,
  "PPOCR API Settings" dialog and "Open document parser dialog" status tip.

Recorded without a plugin counterpart (honest boundaries):

- Configurable YOLO end-to-end export (`4fe748c5`) is already implemented:
  the Ultralytics training dialog exposes the end-to-end switch through
  `ExportFormatDialog` / `selectedEnd2end()` and the training worker passes it
  to `get_export_kwargs`, matching upstream. Legacy end2end inference
  (`ff0838a2`) differs on the loader side only: AICore reads `end2end` from the
  GGUF operator metadata (default off), while upstream `resolve_end2end` applies
  config > metadata > default on, so a GGUF exported without the metadata flag
  must be confirmed against its operator metadata. Checked (2026-11-28)
  against the cached published yolo26 assets: every detect/obb/pose file
  carries `op.<N>.end2end = 1`, only cls/depth files omit the key (they never
  run the end2end post-process), so the loader default does not change any
  published matrix row. A detect-family GGUF without the key would still
  default to NMS in AICore and to end2end upstream (AICore boundary, open).
- Brush polygon lifecycle fixes (`10ce61ad`, `6c4bc687`, `974ad8d7`) and the
  hover hit-testing work (`85b53c5c`, `f25112a1`) are now covered: the hover
  clear has no crash surface in the C++ canvas, the polygon bounding-box
  prefilter landed in `hitShape`, and "Create Brush Polygons" (Ctrl+N) is a
  checkable freehand polygon mode (vertex every `canvas/brush/point_distance`
  screen pixels, closes at the start point, latched across strokes, left with
  the edit tool or an image change). The plugin's raster mask brush keeps its
  own toggle; it no longer owns the Ctrl+N shortcut.
- Export option captions now carry the upstream question marks ("Save with
  images?", "Skip empty labels?", "Skip unchecked?", "Skip passed?",
  "Skip failed?") in source and the three translations.

Verification: `cmake --build` of the plugin plus the canvas/cuboid/inference/
run-path/exporter/relation-filter targets and `probe_qanylabeling_render`,
`ctest -R qanylabeling` 45/46 and `check_style.py` pass for the plugin files.
The remaining `test_qanylabeling_plugin` row is a link failure owned by the
concurrent label-manager lock test (`findChild<AnnotationCanvas*>()` needs the
canvas metaobject, which the plugin-loading test does not link); it predates
this pass and is unrelated to the changes above.

### v4.3.1 examples/assets increment triage (2026-11-05)

The upstream examples/assets additions were triaged against the Use Test
Data bundle contract (plugin-consumable entry + official data + bounded
size + clean annotation surface):

- No existing bundle member changed upstream: the 73-member zip and its
  pinned digest stay valid.
- `examples/relation/relateanything/.data/relateanything.jpg` is the only
  increment tied to a shipped plugin capability (relation annotation), but
  it is an upstream UI screenshot (window chrome plus rendered labels), not
  a clean annotation surface — it would break the all-clean image_modes
  sequence and its baked-in labels would collide with real annotations.
  Recorded for follow-up if upstream publishes a clean scene frame.
- `unlimited_ocr_2`, `wevisone_vl` and `batch_assistance` assets were bound
  to unpublished model weights (same boundary as the rows above); model
  data flows through the AICore catalog chain, never the demo zip.
  Corrected 2026-11-28: `wevisone_vl` weights are published in the AICore
  catalog and the local plugin path consumes them; `unlimited_ocr_2` has no
  upstream local weights because it is a server-side model.

### Upstream baseline evolution: v4.1.3 → v4.2.1 (43 commits)

The audit baseline above (`745f6c35`, v4.1.3) is an ancestor of the live
upstream HEAD `cd26942a` (v4.2.1). All 43 in-between commits were checked
against the current plugin tree (feature/fix commits verified by code or
test evidence; test-only, docs-only and release-bump commits need no plugin
counterpart; visual-overhaul commits land through the plugin's own theme and
panel system and are covered by the screenshot gate, gap #6, not by
per-pixel tracking):

- Implemented and evidenced: display modes label/instance/group/binary-mask
  (`AnnotationCanvas.h` `DisplayMode`), square-constrained rectangle/rotation
  with Shift press/release resync (`AnnotationCanvas.cpp` shift handling),
  live status measurements H/W, segment length + linestrip total, circle
  radius + circumference (`shapeMeasured`/`lineMeasured`/`circleMeasured`
  wiring in `AnnotationWindow.cpp`), right-button panning while drawing,
  toolbar visualization toggles, three-state annotation review with
  shortcuts and search filters, session-only locking with bulk
  visibility/lock controls (`Upstream 289befba/8f092a58` note), expandable
  description editor, double-click polygon vertex editing, image-tags panel
  default-on, toolbar horizontal wheel scrolling.
- No plugin counterpart required: upstream test changes (`6d250499`),
  docs-only (`cd26942a`), release bump (`d0c47e16`).
- Visual overhaul set (`9dc0d990`, `3586a2ea`, `2cf04ecf`, `9977bf9e`,
  `b517be1a`, `e3bcc2b9`, `d8ec076a`, `c818f1d7`, `1e1596e0`, `93518ca4`,
  `05808579`, `e802fcd1`, `b117399f`, `3f63d06d`) is implemented through the
  plugin workspace theme/panel system; remaining pixel-level acceptance is
  gap #6 (screenshot gate), unchanged.

### Use Test Data bundle (ACloudViewer-side extension)

`File > Use Test Data` is an ACloudViewer-only workflow. Its prominent
button captures the visible AI model task, or the current canvas tool when
the AI panel is hidden. The menu retains all-image, point-cloud detection,
tracking and compare entries and adds a sample chooser, point-cloud semantic
segmentation and unlabeled video classification. The sample catalog is not
a second model catalog and never downloads weights.

The immutable v2 archive is built from the Git tree at
`cd26942a007b6ce7bd521de801a6cfd455d7fd9b`, not the upstream working tree.
Its 102 members include 26 image inputs and 28 image/format choices; all
original image and auxiliary bytes have pinned provenance, with upstream
JSON edits limited to `imagePath`. The four curated sidecars and DOTA
conversion remain explicit. Added inputs cover binary/multiclass semantic
segmentation, face detection, depth, matting, person/vehicle attributes,
shape tags and counting; counting does not imply a new inference backend.
Depth and matting reference outputs are separate from unlabeled inputs.
KITTI semantic data, classes, the tracking video and LLVIP pair reuse the
existing workspace owners.

The additive cloudViewer_downloads release `anylabeling-test-data-v2` is
pinned by `ecvTestDataRepository.cpp` and the existing
`validation_manifest.json` fixture row. The previous release and cache are
retained. Readiness always goes through the shared repository, including a
ZIP-only cache. Session files under `anylabeling_demo` merge missing members
without replacing user edits. Root-registered workspace tests cover cold and
warm selection, click-time task capture, ZIP-only extraction, missing-member
repair, hiding during preparation and session/cache separation; transport
and pinned-member tests remain in `test_qanylabeling_testdata`.

### Attribute tests are explicit-parameter now

`test_qanylabeling_attribute_run_path` / `test_qanylabeling_attribute_batch`
no longer read `AICORE_TEST_ATTRIBUTE_*` environment variables: the
converted PULC weights resolve through the AICore attribute catalog cache
(`aicore_attribute_model_cache_dir()`), the real input image through the
shared ObjectsDetection dataset, all resolved before the isolated data root
takes over and passed as explicit arguments. Missing inputs skip honestly
with return code 77 and generation guidance; these rows remain dedicated
runner tests (the GitHub CI ctest set does not include them).

### Open items carried forward

- 306 new translation strings (Use Test Data menu, statuses) were marked
  `unfinished` in the three `.ts` catalogs at the time of that pass. Verified
  2026-11-28: `grep -c unfinished` is 0 in `zh_CN/ja_JP/ko_KR`; the fallback
  no longer applies.
- Video classification opens the official raw demo video as an empty editable
  document. The previous claim that `VideoAnnotationDialog::openVideo` requires
  a sidecar was incorrect. No official classification labels are fabricated;
  loading inputs is not a classification-accuracy claim.
- All other open rows are owned by the "Open parity gap ledger" section,
  MODEL_MATRIX.md and the validation manifest; nothing in this pass reopens
  them.

## Fresh observation (2026-10-29)

### Actual queue results

Original OCR v3/v4 completed. v4's original 168 scenarios give 161 PASS,
7 FAIL, 0 SKIP; developer 2×1×2/threads=0, 48 models and 241 inputs are unchanged.
After-run 521-name identity verification and old-receipt protection pass;
orientation rc=0 does not bypass the structured failures=2 gate. Passing receipts
exist for LLM native schema, two installed HELP/MCP checks, 22 contracts and
real CPU text/repeat/two-image/rejection/error batches; live RPC and original
release gates remain open. `qal-canvas-render-v12/report.json` is PASS,
errors=[] in its existing scope. Original GL v13 fails Qt xcb initialization
before framebuffer comparison. All historical FAILs remain.

`openpcdet-target-recompile-v2.log` forces all 5 qOpenPCDet helper objects to
recompile/relink and passes CTest. qPythonRuntime has strict ODR RED and GREEN
for unified entry, real dual-TU references, UTF-8 and Qt consumer headers;
all-plugin-TU rebuild/strict-LTO link and real argv/QString pass.
`plugin-targets-forced-recompile-v5.log` repeats all 5 helper objects and all
qPythonRuntime TUs, retains -flto/-Werror=odr and passes subsequent 2/2 CTest.
New-library argv positive/negative and QString diagnostics were rerun.
Original normal_distribution exact Float32 assertions failed again before
changes; logs remain. The user then approved only this fixture correction:
identify ScalarType at an independent ScalarField boundary and convert NumPy
expectations exactly, without tolerance. The real script exits 0 (v6), followed
by 2/2 CTest. Core config/API/model gates remain unchanged; only this current
Double-build path is demonstrated.
Relate progressed from valid seven-route RED to candidate GREEN: two CUDA TU
builds/links, four-chain replay, 256 numeric cases per backend and all seven
routes pass. An independent monolithic host library was built/linked; all 28
sample-0 real-consumer combinations are RAFO byte-identical. Both receipts
retain four Vulkan p95 failures above 1.05 and missing large-F32; independent
checkpoint/frozen-release acceptance is not closed.
The seven original OCR failures were checked against real metrics/branches:
graph Q8 stored comparison does not clear source-probability failure;
orientation's two failures are text equality, not rotation thresholds.
Page/field WER and F16 detection/full-pipeline gates remain FAIL; no original
gate changed. Formal RPC harness `methods` is connection-refused; `info`
metadata is not live RPC success. Default registry remains 18 entries and
rejects llm; explicit workspace harness native HELP returns LLM_GENERATE,
batch/1 and 18 options. No global installation changed; source schema does
not clear default-package/live-RPC gaps. Remaining gates are owned by
the "Open parity gap ledger" section and Relate; the OCR gate execution moved into the
structured `validation_manifest.json` rows via `validate_all.py` (the
`OCR_RELEASE_GATES.md` ledger referenced by the older observations below was
retired on 2026-11-05 and remains in git history).

Earlier observations below retain their original boundary; actual results
above supersede stale waiting progress.

The corresponding-module continuation freshly re-runs the actual plugin's main
config, review save/reopen/navigation and existing model-free workspace test:
`qal-config-current-v14.json`, `qal-review-current-v14.log` and
`qal-plugin-current-v14.log` pass within those scopes. The old 15-error config
and missing review implementation entries are historical, not current defects.
Fresh native `qal-chat-current-v15/` fixtures pass all six existing Chat/VQA
source comparators and eight provider-comparator behavior tests; five recorded
artifact SHA values match after execution. Its isolated empty data root skips
local generation, so no model result is claimed. The failed v14 artifact-directory
launch is retained. Three native PPOCR tests and three source comparators in
`qal-ppocr-current-v14/` also pass, with all three native SHA values unchanged.
The original table 123 cases and rich-editor bounds are retained.

Offscreen-QPA limitations and inotify watch failures remain in the native logs.
A separate syscall probe reproduces successful inotify initialization followed
by `inotify_add_watch` errno 28, while disk has 244 GiB free; no sysctl or other
process is changed. These passes do not qualify native file monitoring or the
complete window. Original OCR v3 is now executing 133/168, Medium SROIE F32,
with no final report/after identity. The already queued v4 preparation now has
`run_ocr_v4_after_prepare_v1.sh` as its serial follow-up: verify snapshot, require
the original real F32 consumer to pass, then invoke the unchanged original full
matrix launcher. Only syntax is checked so far; 18000 MiB RAM, GPU-idle and the
original lock still gate execution. LLM native and GL/canvas queues still wait.
No new production port, model, threshold, baseline or old FAIL is changed.

The earlier observation below retains its original execution boundary.
The original OCR v3 matrix is still running at 128/168; final results and
identity-after verification remain pending. Python backend/CLI/MCP tests pass
209/209, integration source contracts 22/22, OCR/relation policy tests 40 plus
67 subtests, and strict plugin boundaries pass. Native LLM build/models/RPC,
GL/canvas and v4 preparation still wait; none is promoted to a complete PASS.
Current autogen parallelism remains 16 until the queued configure applies and
verifies the requested limit of 2. Available memory is about 34 GiB with 5.9 GiB
swap used and OCR group RSS about 1.05 GiB. External compilation overlaps OCR;
this session starts no competing compiler/model or claims of quiet performance.

The user's RelateAnything completeness question was checked against actual
local Git trees and generated/runtime backend symbols. DW7 is integrated, but
host direct-bias/GELU hints and CUDA ADD/GELU fusion are still absent. See the
[owning synchronization record](../../../../3rdparty/llama/RELATEANYTHING_SYNC.md).
No newly expanded host/backend port or gate relaxation is performed.
The subsequent user approval authorizes the bounded host/CUDA-fusion follow-up;
only seven trace modes/256 numeric test cases and an isolated test-only queue
are written so far. Real RED and production changes still wait for the original
lock. Latest OCR observation is 130/168 with no final verdict; original source,
model, numeric/performance and baseline gates remain unchanged.

## Latest authorized scoped continuation (2026-10-28)

### Executable registry inventory (stage 0)

`core/AICore/tools/upstream_inventory.py` extracts the pinned
`cd26942a007b6ce7bd521de801a6cfd455d7fd9b` registry from Git objects without
executing upstream code: 204 active `models.yaml` rows over 91 loader families.
Unregistered YAML files and loader-only families are listed separately and are
not active defaults. The pinned llama archive `707616fe` (SHA-256 verified) adds
162 architectures, converter roles/classes, tool directories with their CMake
conditions, server routes and registered mtmd sources.

With `--manifest`, a row is consumed only when one validation scenario consumes
every URL checkpoint of that row through assets pinned by exact URL and SHA-256.
File-name matches, mirrors and digest-less pins never bind. A URL alias binds
only when its downloaded bytes equal a pinned asset; the PP-OCR classifier
`v0.2.2` alias was re-downloaded and matched `cf443393...` (582663 bytes).
The receipt `upstream-inventory-v4-manifest-aliases.json` is **PARTIAL**:
6/204 rows (PP-OCRv4, Japanese, PP-OCRv5 and PP-OCRv6 Tiny/Small/Medium) have
an exact-checkpoint scenario; 195 rows have no pinned source checkpoint; Florence-2,
Grounding-DINO API and the remote server have no URL checkpoint. Several
OCR source pins still name the historical `745f6c35` audit revision; their URL and
digest are the identity. A consumed checkpoint is not a passed numeric gate,
default-option check, UI path or release verdict. The current llama owner build
produces `libllama`/`libmtmd` only; common, tools, server and video input are
not built. The current catalog dump also has 200/670 rows on mutable
`resolve/main` URLs and 480 rows without a declared size.

The subsequent fail-closed receipt `upstream-inventory-v5-declarations.json`
corrects the v4 binding scope: `input_ids` alone only declares dependencies.
Its 6 matching checkpoint declarations do not prove an executable inference
consumer; all 204 inference-consumer qualifications remain unverified. The tool
now separates `declared_consumer` from `consumer` and requires local byte/size
verification before using an alias. Negative tests reject a fabricated digest,
corrupt alias bytes and dependency-only consumer claims. v4 remains retained;
its 6/204 count is not execution evidence.

`upstream-inventory-v6-inputs.json` rebinds the inventory to the current owning
manifest after adding the four original Chinese-word/book input dependencies.
It remains **PARTIAL**, with 204 active rows, 91 families, 162 architectures
and all 204 inference-consumer qualifications unverified. The fresh inventory
suite is 31/31; input completeness and exact checkpoint declarations do not
clear model-family execution, default, license, UI or release gates. The original
seven OCR failures have passing new mixed-precision subset candidates, but the
parallel full matrix and original release vetoes remain open; see the OCR ledger.

Against current upstream `cd26942a007b6ce7bd521de801a6cfd455d7fd9b`, main config
now passes in `upstream-cd26942-config-green-v8.json`. Three-state review,
immediate saving/search/navigation and inference review invalidation have real
plugin coverage. The dark-to-light workspace/dialog palette restore went
RED to GREEN without altering expected colors. The full registered suite is
39/39 after rebuilding all plugin/test consumers at `-j4`, recorded in
`qal-suite-version-v9.log`; original asset-less and earlier 34/39 failures stay.

The user approved two additional bounded changes: retain the local AICore
provider, check every source provider exactly and validate all five local
fields separately; align new documents with source version 4.2.1 through
`annotationFormatVersion()`, while preserving existing explicit 4.1.3 fields.
The provider comparator's eight real behavior cases pass, including rejection
of a missing local provider that the old whole-table comparison accepted.
The actual new-import version regression also went RED to GREEN.
`qal-chat-upstream-current-v10/` contains fresh native fixtures/screenshots and
six passing existing Chat/VQA source comparisons for config, layout, messages,
ShareGPT export/import and VQA workflow/QSS. Earlier v6 config/import failures
remain retained. None is a complete full-window pixel/font/IME/DPI or native
platform gate; `complete_upstream_parity` remains **false**.

Original LLM/OCR numeric, performance and frozen-baseline failures remain owned
by `OCR_RELEASE_GATES.md`, including CPU v3 Q8 p95 +12.66% and the earlier F16
+8.77%. Snapshot SHA equality does not establish a quiet host: an external
OpenPCDet benchmark overlapped the v3 measurement.

Four more existing current-source comparators pass in
`build_app/Testing/qal-v11-{cuboid,document,shape_batch,tagging}.json`.
`qal-chat-upstream-current-v10/identity-after.json` verifies the four recorded
artifacts against their before-run checksums; it is not a transitive loader
claim. The user chose the original matrices first and deferred new
Markdown/code/math and window-input test expansion. The full CPU v4 replay is
12/12 correctness/stability but overall FAIL: 500M F16 describe decode p50
+5.59%. OCR v2 full168 finishes with 39 PASS/129 FAIL/no skips and unchanged
503-name/protected-report checks; the stale private tensor ABI (0xf8 vs 0x258)
is a consumer defect, not a model-quality diagnosis. The existing consumer has
been rebuilt at -j4; DW bias and the real F32 rec fixture pass (max_diff=0.000007,
argmax match and slot reuse). V3 now uses the clean original 745f6c35 OCR
reference; its private probe loads models but skips Vulkan discovery because
its executable-directory module aliases were omitted. V3 remains unchanged;
a new v4 preparer repairs only the snapshot's internal module layout.

The existing PPOCR pipeline/rich/table comparisons all pass with the three
recorded native probe SHA values matching before/after. Pointcloud has five v11
passes and three corrected-launcher v12 passes (view214/colors32864/mesh96).
Render v12 still fails before capture with libLLVM-12's unresolved
ffi_type_sint32@LIBFFI_BASE_7.0; a process-local system-libffi replay is queued.
No package, Qt renderer, original pixel gate, model or baseline is changed.
All full-window, original accuracy/performance, baseline-veto and native-platform
gaps remain open; complete_upstream_parity remains false.

### Approved LLM entry and memory-bounded execution

The user approved a separate `LLM_GENERATE` native adapter over the existing
public LLM C ABI and batch/schema/CLI/RPC/MCP flow; this is not an annotation
TASK or a new inference runtime. Python registry/backend/CLI/MCP discovery went
six real RED to six GREEN, and `llm-harness-regression-v3.log` passes 209/209
across those three test files. Later actual native HELP and MCP schema calls
both fail on the missing binary command. The adapter source, plugin/CMake
registration, RPC whitelist and integration row are now written; 22 focused
source/registry/tool contracts and the strict plugin boundary pass. Compilation,
real model batching and live RPC verification still wait: the -j2 scoped queue
requires at least 18000 MiB available after taking the same lock. Native tests
include text/repeat, two row-padded RGB images, text-model image rejection and
corrupt-image stop/manifest behavior, with missing real assets failing.
No native or complete automation PASS is claimed.

Original OCR v3 remains in progress, last observed at 119/168. Its tiny F16
report identifies `val_img_59.jpg`: source/native detector matches 3/2, with
`NOW` recognized on both sides but different polygons. Q8 fixed-GT recognition
on `val_img_337.jpg` introduces `SpoOn`/`SOup` for `Spoon`/`Soup`; this accounts
for two word edits and is not detector failure. Common source/native errors
must not be confused with these added errors. Original case-sensitive GT, IoU,
metrics, assets and baseline are retained; arithmetic cause is not established.

Recent MemAvailable is 22-23 GiB, swap usage 6.3-6.4 GiB, OCR process-group RSS
about 1.16 GiB. The -j1 schema-test build waits on the original lock and checks
memory/compiler activity after acquiring it. Heavy builds/inference remain
serial; other sessions are not stopped. GL/canvas and v4 preparation still wait;
original/full-window/native-platform acceptance remains open. Details and
receipts stay in `OCR_RELEASE_GATES.md`.

## Current assessment (2026-10-28; earlier continuation record)

The upstream actually compared in this round is
`cd26942a007b6ce7bd521de801a6cfd455d7fd9b`. The `745f6c35` named at the top is
the historical audit baseline and is not proof that every module is currently
aligned. The first re-verification observed ACloudViewer HEAD
`a624587d7af8f6b11c44339de55cdc0f8b85d860` with a dirty work tree; the later v4
snapshot and this round's render fix observed `660a39c2…`. Different identities
are not merged into one build.

`build_app/Testing/upstream-cd26942-config-red-v2.json` really ran FAIL:
`clear_annotation_checked` and `fail_annotation_checked` were missing, the
defaults differed from the current YAML, and nine palette plus four panel styles
differed. The source `checked` field was verified to support
`false/true/"failed"`; review/checked attribute search, the rectangle wheel
disabled by default, image tags shown by default and the new canvas modes still
need alignment, and local file search currently only matches name substrings.
The user first chose re-verification evidence and then authorized only the fix
for the existing render differences; the new tri-state and the new canvas modes
remained deferred, and the behavior gap was not masked by copying defaults.

The OCR picker published-set regression went RED->GREEN: it compares the public
presets' rec filename set item by item, keeps catalog F32/F16/Q8_0 together with
the download metadata and no duplicates, and falls back to a local F32 only when
the catalog is missing. `ocr-picker-catalog-red-v1.log` reproduces the
quantizations hidden by the allowlist; after the fix
`ocr-picker-catalog-green-v2.log` passes both items, and with the original
attribute F32 assets present `ocr-picker-catalog-suite-v3.log` is 38/38. The old
single-F32 test is obsolete, and the old 38/38 does not prove published-set
coverage. Publication facts, the picker projection and independent
accuracy/release qualification remain three separate contracts.

Additional real measurements against the same `cd26942a`:
`upstream-cd26942-document-v1.json` passes its 8 LabelFile path/pixel-priority
cases, and `upstream-cd26942-tagging-v1.json` passes its 4585 bilingual labels
and 16 presentation/filter cases; neither covers the review tri-state or
inference quality. `upstream-cd26942-render-v1/report.json` is an overall FAIL
over its 36 drawing cases with 19 errors: three polygon geometry-only pixel
inequalities plus 16 text/color/position results beyond the original bounds. The
original one-pixel font tolerance and numeric bounds are unchanged; geometry,
fonts and the new canvas modes must not be conflated into a full-window pass.
The associated source diff is kept in
`upstream-cd26942-render-source-diff-v1.log`: the new `Shape.paint` does not draw
the first point for a closed polygon that is neither selected nor highlighted,
and the difference image localizes to that first point as well, while the local
export still draws that marker unconditionally. The new canvas merges label,
group id, score and description into `car (4) · 0.87 · description` and changes
the anchor/edge-avoidance and leader line, while the local code still uses the
old separated description and `id:4 car 0.87`. These confirmed rule gaps cannot
be attributed to Qt major/font metrics alone; no fix was implemented at that
time. The fix was authorized later and its evidence follows, and the original
render FAIL is retained.
`ocr-picker-sibling-qocr-v1.log` passes both items;
`evidence-continuation-capi-contract-v2.log` passes 40/40 model-independent
contracts. The broad capi run without complete assets injected is kept as
diagnosis only: 16 of 80 items skipped and one attribute E2E failure from a
missing asset; after supplying the original source reference,
`evidence-continuation-attribute-v3.log` passes that single item, which is not
back-written as 80/80 for the whole suite.

`complete_upstream_parity` remains **false**. The public local LLM/VLM task,
optional projector, catalog and worker exist; PULC person/vehicle also have a
public attribute task. Their implementation must not be described as absent,
but neither implementation proves full independent accuracy/release acceptance.

Real Linux Qt5.10.1 and Qt6.5.3 focused builds exercise shared helpers,
canvas/navigation and OCR document/table/rich-text consumers. These checks do
not certify complete window layouts, IME/DPI, old-Qt Markdown import or native
Windows/macOS packages. Runtime-copy/install tests cover DLL/alias naming and
failure propagation, not those platforms' loader/SDK/device behavior.

The continued complete CUDA receipt `llm-current-full-cuda-v1/report.json` ran
the original 12 rows as 3x2x10 with threads=4; the candidate is 12 PASS, but the
original frozen baseline FAILs four text rows and there is also a cache
execution-identity veto, so the overall verdict is FAIL. The before library is
`2c7cee1b…` and the runner did not save the after identity; only the cache change
is reported, and the earlier library-identity difference must not be attributed
to a library swap during sampling. After CUDA finished, the current library was
updated again to `d11d2dcc…` (mtime 13:08:11), so later matrices must not inherit
that CUDA candidate. The continued CPU/Vulkan offline preflight completed; during
the CPU `llm-current-full-cpu-v2/` run the library changed again to `9e23f7fb…`
and `922a68a5…`, only this side's runner was aborted, the original logs/outputs
are retained, there is no complete report, and Vulkan was never started. Another
process was then confirmed to be building in the shared tree
(`AICore bench_openpcdet_perf -j6`) and the runner sources had also been
modified. This side did not terminate that build or change the inference
sources; a later run needs an isolated candidate or coordination with the
writer. Complete SHA values and boundaries are in the release ledger.

The user then authorized an independent verification snapshot: v4's 262 sources
and 451 copy names were re-checked against the main probe/reference loader; only
after refreshing the stale catalog binary with `-j4` did the real `--json` return
0, and the original preparation/empty-summary failures are retained. The v4
runtime is `54d0db4d…` and the manifest is `c0d03d46…`, with HEAD observed as
`660a39c2…`, so earlier report identities cannot be inherited. The serial queue
of the original complete protocol has now been executed on all three backends:
CUDA/Vulkan/CPU each pass candidate correctness/stability on 12 rows with no
skips, but all three overall verdicts are FAIL; CUDA has four original-baseline
row failures plus one performance alarm, Vulkan eight and CPU five performance
alarms. All three execution identities are unchanged, and the SHA re-check of
all 451 copy names passes. The original host logs still show external
compilation overlapping with sampling; a snapshot is not a load lock, and the
CPU alarms require an isolated re-measurement under the original protocol.
The existing shared rich-text export/reopen fidelity regression was re-run 1/1 on
the real Qt5.10.1/Qt6.5.3 rich targets; it covers only images, links, underline
and lists and does not prove complete Markdown/code/math or full-window
alignment. An environment snapshot is not release, upstream-UI or new OpenPCDet
qualification; the previously deferred new behavior was still not implemented in
that round. New evidence details and the remaining gates are in the release
ledger.

The render sub-gate that the user later authorized has now gone RED->GREEN: the
original 36 cases reproduced 19 errors, and after adding eight
anchor/edge/display-toggle/prompt/multi-label-order cases there were 27 RED
items; the shared Canvas owner fixes the closed-polygon first point, the merged
caption and the leader/background/text order. The real Qt5.10.1/Qt5.15.2/Qt6.5.3
`upstream-cd26942-render-{qt510,qt515,qt6}-green-v6/report.json` are each 44/44
PASS, the original 18 geometry-only cases are exactly equal, and every original
tolerance is retained. The six attribute failures on the first Qt5.10 run were
localized by real metrics to offscreen 100 DPI; the original 96-DPI protocol was
restored in the test probe only, with no change to production fonts or
attributes. The official plugin and the probe/canvas targets were rebuilt, the
three canvas interaction regressions are 1/1 each, and the strict plugin boundary
check PASSes. After rebuilding the real plugin,
`upstream-cd26942-config-after-render-v6.json` still FAILs (15 items); the review
tri-state, the new modes, the complete window and the native platforms are not
promoted to done by a drawing sub-gate.

After the build exited, the v4 CPU capital F16/Q8 rows were re-measured under the
original release protocol: correctness/stability are 2 PASS, but the overall
verdict is FAIL: F16 e2e p95 154.422 -> 167.962 ms (+8.77%). The original decode
p50 +8.13% did not trigger again; the old complete FAIL is not withdrawn. The
observation window had no additional compiler activity but was not a full trace;
the remaining failures still need an isolated re-measurement under the original
protocol. See `cpu-capital-isolated-v2/report.json` and the release ledger.

The original LLM CPU performance, full CUDA text, YOLO Q8 checkpoint, OCR GT
and Vulkan original-baseline veto remain open. See the latest assessment in
`OCR_RELEASE_GATES.md` (retired; current gate declarations are in [validation_manifest.json](../../../../benchmarks/aicore/gates/validation_manifest.json)) and the llama evidence index.
Keep both ledgers until their original acceptance surfaces are closed.

## What the original twelve F32 files represent

The local/unpublished table below is a historical source record from before
publication. The current public OCR catalog has 48 rows; the publication facts
for the 36 new files and the one replacement from 2026-10-25 are in the release
ledger. This round does not re-upload or replace anything; the current picker
already covers the published rec set, and the original numeric/speed FAILs are
unchanged.

These are local source-ONNX conversion outputs, separate from the twelve already
published OCR text/layout files:

| File | Upstream role | State |
| --- | --- | --- |
| `ppocr-cls-f32.gguf` | PP-OCR 0/180-degree orientation classifier | Local; unpublished |
| `ppocrv4-source-det-f32.gguf` | Chinese PP-OCRv4 detector | Local; unpublished |
| `ppocrv4-source-rec-f32.gguf` | Chinese PP-OCRv4 recognizer | Local; unpublished |
| `ppocrv3-japan-rec-f32.gguf` | Japanese PP-OCRv3 recognizer | Local; unpublished |
| `ppocrv5-mobile-det-f32.gguf` | PP-OCRv5 mobile detector | Local; unpublished |
| `ppocrv5-mobile-rec-f32.gguf` | PP-OCRv5 mobile recognizer | Local; unpublished |
| `ppocrv6-tiny-det-f32.gguf` | PP-OCRv6 Tiny detector | Local; unpublished |
| `ppocrv6-tiny-rec-f32.gguf` | PP-OCRv6 Tiny recognizer | Local; unpublished |
| `ppocrv6-small-det-f32.gguf` | PP-OCRv6 Small detector | Local; unpublished |
| `ppocrv6-small-rec-f32.gguf` | PP-OCRv6 Small recognizer | Local; unpublished |
| `ppocrv6-medium-det-f32.gguf` | PP-OCRv6 Medium detector | Local; unpublished |
| `ppocrv6-medium-rec-f32.gguf` | PP-OCRv6 Medium recognizer | Local; unpublished |

All twelve stems now have F32/F16/Q8_0 conversions: **36 new GGUFs**, plus two
separate public-Q8 repair candidates. All 38 are staged persistently at
`build_app/Testing/ocr-storage-reference/ocr-release-candidates-20261019/`.
`inventory.json` records original/resolved paths, size, SHA and real dtype
composition; `SHA256SUMS` covers all files. Latest blockers are tracked in
`OCR_RELEASE_GATES.md` (retired; current gate declarations are in [validation_manifest.json](../../../../benchmarks/aicore/gates/validation_manifest.json)). Historical v7/v17/v19 experiments
are not complete release acceptance.

Source ONNX URL/size/SHA/revision are pinned in
[`ocr_onnx_sources.json`](../../../../core/AICore/tools/ocr_onnx_sources.json).
Orientation, six source presets, selected polygons and source-page formal
consumers passed on CPU/CUDA/Vulkan: 18 worker/window return codes were zero in
`build_app/Testing/qanylabeling-ocr-formal-{cpu,cuda,vulkan}` and
`check_ocr_formal_consumers.py`. This covers local F32 wiring only.

Conversion supports explicit source-SHA-pinned mixed precision.
`core/AICore/tools/ocr_quantization_policies.json` remains experimental, outside
the product download catalog. The 24 v7 quantized conversions replayed identical
SHAs; each backend passed 22/24 multi-input graphs and 33/36 including orientation.
Later Tiny F16, v4 Q8, v5 F16/Q8 and v19 Tiny Q8 repairs have separate identities
and evidence below. Original failed files do not inherit their results.

Published `ppocr-det-ch`, `ppocr-rec-ch`, `ppocr-rec-en`, `pplcnet-layout` each
have F32/F16/Q8_0 files, twelve in total, at:

```text
https://github.com/Asher-1/cloudViewer_downloads/releases/download/PP-OCR/<file>.gguf
```

The user authorized uploading all individually qualified files to this existing
tag. First pass all required numerical/page/performance gates, then upload,
verify release-asset SHA and update `asset_digests.h`, catalog dump, manifest and
cold-cache download. A local ZIP or candidate directory is not a release URL.
The pre-publication snapshot recorded zero newly qualified uploads. The later
2026-10-25 Plan B publication record (36 new files plus one replacement) is
preserved in the release ledger; it does not close current stricter revalidation.

## Complete parity surface

| Scope | Upstream contract | Current implementation/evidence | State | Remaining work |
| --- | --- | --- | --- | --- |
| Published OCR weights | Four roles, three dtypes under `PP-OCR` | Catalog/SHA/cache and historical matrix exist | Published; stricter revalidation open | Recheck exact existing files under current gates |
| Twelve source F32 roles | v4/v5/v6/Japanese/orientation YAMLs and source code | Three backends 12/12 source graphs; older CUDA developer 42/42; local-only files | Partial | Current-build pages, controlled performance, upload/SHA/catalog/download |
| Source F16/Q8_0 | Original ONNX/Paddle truth; no upstream GGML quantization contract | Failed old candidates retained; v17 Small F16/v19 Tiny Q8 have separate graph/page evidence | Partial | Remaining page combinations/XFUND/performance; disclose mixed storage |
| Orientation | Source crops, BGR, `use_angle_cls`, strict `score > 0.9` rotation | Optional public cls ABI, batch/threshold/angle/selected-region results | Aligned within scope | Quantized release and full-window visuals |
| Dedicated OCR window | `views/labeling/ppocr/*`, `ppocr_dialog.py`, PDF/layout/table/formula/API/remote service | Separate 1560x920 window, minimum 1200x760, sidebar 240; async API, JSON/JSONL, favorites/search/status, upload, discovery, remote image cache, block editing, JSON/Markdown/ZIP, table editor; Qt5/mock/plugin tests | Partial | Native PDF, formula/rich-text details, complete visual/interaction states |
| Composite presets | Source detector/recognizer/cls/dictionary/defaults | Eight AICore presets; the published rec picker set regression and the 38-item suite pass | Partial | All det/rec/cls quantization combinations, source defaults, independent accuracy and complete-window acceptance |
| KIE | Entity/link import/export; no active automatic SER/RE registration | Empty IDs, directional links and coordinates aligned; ABI retains KIE fields and rejects nonempty model option | Matches upstream absence | Add automatic flow only if upstream registers one |
| OCR accuracy | Independent original framework and real pages | Original and stored-weight source comparison, 50 receipts; failures retained | Partial | All pages/backends/controlled A/B; graph pass cannot cover page failure |
| Point-cloud 3D data | Cuboid/segmentation sidecars, KITTI/DATUMARO/Sly | C++ sidecars, class workspace, three ZIP formats, transactional preview/rollback, 87 gestures | Aligned within scope | Full windows and native cross-platform events |
| Point-cloud cameras | Camera panel, Z-up, distortion/depth order/preview | 15/15 scene pixels, calibration/projection/crop/live preview | Partial | Full-window fonts/DPI/icons/panel overlap |
| Orthographic views | Top/Side/Front handles, crop depth/colors/point size/expand | Borrowed visible indices, Side/Front +0.1m crop, Top/create bypass, semantic/instance/RGB/intensity, device-pixel sizing, expand/restore | Aligned within scope | Complete focus/overlap/keyboard/window states |
| Point-cloud streaming | Upstream asynchronously loads complete frames, no chunk protocol | Complete-frame loading | Matches upstream absence | Chunking is an optional optimization, not missing source parity |
| Chatbot | Streaming history/stop/images/providers/messages/UI | Qt Network/SSE, cancellation/timeouts, edit/delete/copy/resend/regenerate, bounded folder AutoRun, ShareGPT, eight providers, model search/favorites/discovery | Partial | Full Markdown/code/math and complete layouts; upstream has no Alpaca export |
| VQA | Templates/component migration/AI preview/apply/references/folder JSONL | Four component kinds, manual/AI values, disk references, field selection/renaming, import/export/sort/migration, eleven system templates/user templates, source-style dialogs/config | Partial | Complete visuals and Qt6/platform acceptance |
| VLM-R1 OVD | JSONL and dialog-annotation format | `AnnotationVlm` import/export/actions | Aligned within scope | Format support is not local VLM inference |
| Local LLM/VLM | Text model plus optional multimodal projector | Public `llm` C ABI, catalog/cache, local worker and model-backed probes | Partial | Original CPU/CUDA release, complete UI and native platform qualification; not a Florence-2 substitute |
| PULC attributes | Person/vehicle classification | Public attribute ABI/catalog and real plugin batch/UI consumers; PA100K val/test F32 pass, original F16/Q8 fail | Partial | Original quantized independent-checkpoint gates, vehicle licensed GT and complete release/UI |
| Other exact local families | `florence2_large_ft`, `grounding_dino_api`, four Grounding-DINO/SAM combinations, InternImage | No complete qualification for these exact registered checkpoints | Open | Exact model task/ABI/catalog/digest/defaults/numeric/performance/UI |
| DEIMv2/DINOv3 | S/M DINOv3 and HGNetv2-N official checkpoints | Other detection semantics exist, not these exact checkpoints | Open | Conversion/publication/catalog/manifest/backend gates |
| Other exact families | DAMO/Gold/YOLO-NAS, YOLO6/7/9/10/12/YOLOX, RT-DETR/v2/u_rtdetr/DFINE/RIO, RTMDet pose, UPN, CLRNet, DWPose and YOLO5/11 combinations | Some semantics/different checkpoints only; no exact consumer for all lanes/whole-body/tracking/SAHI/SAM/RAM combinations | Open | Record exact checkpoints vs substitutes; never silently substitute |
| Defaults/theme/resources | Shortcuts/palette/panels/themes/icons/RAM presentation | Current cd26942 main config and tri-state review pass, freshly re-run in v14; old config FAIL retained | Partial | New canvas display/measurement modes, full-window font/DPI/Qt6/platform packaging and native file-monitoring acceptance |
| RAM resources | GGUF embeds English tags; Chinese mapping remains separate | `resources/ram/*` is presentation mapping embedded in RCC; no source-path lookup | Aligned within scope | Use a public API if future GGUFs provide Chinese mapping, then remove fallback |
| Linux relocation | Plugin/RCC/RPATH/Unicode prefix | `qanylabeling-resource-install.json` passed actual install block/RPATH removal/relocation | Partial | Complete current package inspection/clean-machine/release profile |
| Linux staging 2026-11-28 | `build_app/app/cmake_install.cmake` with `DESTDIR` | `plugins/libQANYLABELING_PLUGIN.so` installed; the three catalogs are rcc-embedded in the plugin (`:/qAnyLabeling/translations/qanylabeling_%1.qm`), not separate files; `test_qanylabeling_classify_batch` passed 5/5 with the staged copy as the plugin argument. The script strips only under `CMAKE_INSTALL_DO_STRIP`; the staged copy is unstripped | Partial | Strip/CPack path, clean machine, native Windows/macOS packages |
| Windows/macOS packages | Native installer/DMG/update workflows | No current native qAnyLabeling package/build/relocation receipt | Open | Native configure/build/install/relocate/start/resource checks |
| Qt5/Qt6 visuals | Upstream PyQt6, host Qt5.10–Qt6 | Real Linux Qt5.10.1/Qt6.5.3 focused consumer builds/tests; Qt5.15 app regression | Partial | Complete fonts/IME/DPI/resources/screenshots and native Windows/macOS acceptance |

## 2026-10-19: Per-model historical snapshot

The table retains v7 identities. F32 covers multi-input source graphs on all
three backends. F16/Q8 columns show CPU maximum probability errors, whose
PASS/FAIL was rechecked on both GPUs; none establishes full release eligibility.
Detectors use two real pages, recognizers four Chinese/English word images,
classifiers five word images plus 180-degree counterparts, ten inputs total.
Recognizers/classifiers require every timestep argmax; detectors also gate mean
error. Stored-weight ONNX comparisons distinguish runtime from quantization.

| Stem | F32 CPU/CUDA/Vulkan | F16 CPU max error | Q8 CPU max error | Release |
| --- | --- | --- | --- | --- |
| `ppocr-cls` | PASS/PASS/PASS | PASS 0.000174344 | PASS 0.000956574 | Blocked |
| `ppocrv4-source-det` | PASS/PASS/PASS | PASS 0.020687461 | PASS 0.106714340 | Blocked |
| `ppocrv4-source-rec` | PASS/PASS/PASS | PASS 0.000802502 | PASS 0.002008081 | Blocked |
| `ppocrv3-japan-rec` | PASS/PASS/PASS | PASS 0.000351965 | PASS 0.002486408 | Blocked |
| `ppocrv5-mobile-det` | PASS/PASS/PASS | PASS 0.020731091 | PASS 0.035158217 | Blocked |
| `ppocrv5-mobile-rec` | PASS/PASS/PASS | PASS 0.000558376 | PASS 0.003126979 | Blocked |
| `ppocrv6-tiny-det` | PASS/PASS/PASS | PASS 0.013615757 | PASS 0.075072199 | Blocked |
| `ppocrv6-tiny-rec` | PASS/PASS/PASS | FAIL 0.006315589 | FAIL 0.890249828; argmax 0.975 | Blocked |
| `ppocrv6-small-det` | PASS/PASS/PASS | PASS 0.014678866 | PASS 0.064754665 | Blocked |
| `ppocrv6-small-rec` | PASS/PASS/PASS | PASS 0.000339448 | PASS 0.002089202 | Blocked |
| `ppocrv6-medium-det` | PASS/PASS/PASS | PASS 0.003221691 | PASS 0.019202054 | Blocked |
| `ppocrv6-medium-rec` | PASS/PASS/PASS | PASS 0.000140548 | PASS 0.002930522 | Blocked |

Detector budgets: F16 max <0.1 and mean <0.0001; Q8 max <0.6 and mean <0.0005.
Recognizer/classifier max budgets: F16 <0.001, Q8 <0.005. Stored-source and
native-CPU diagnostics require max <0.001 and relevant argmax=1. These are
role-specific budgets, not interchangeable max-error rankings.

Reports under `build_app/Testing/ocr-storage-reference/`:

| Report | Historical result and limit |
| --- | --- |
| `f32-cpu-current-graphs/matrix.json` | 12/12 source graphs |
| `f32-vulkan-current-graphs/matrix.json` | 12/12 source graphs |
| `f32-cuda-current/matrix.json` | 42/42 before detector-filter repair; pages not current-build release evidence |
| `quant-v7-{cpu,cuda,vulkan}/matrix.json` | Each 33 PASS / 3 FAIL; Tiny F16/Q8 graphs and Tiny Q8 orientation failed |
| `quant-policy-replay-v7.json` | All 24 conversion SHAs replayed |
| `full-native-regressions.log` | 35/35, no skips |
| `source-detector-filter-native-tests.log` | 12/12 affected OCR/table/plugin/validation, no skips |
| `registered-gate-sroie-tests.log` | Runner 96, GT seven, probability seven, GPU audit seven tests |

Scene GT consists of 201 nonignored word boxes on 50 official validation images.
Detection Hmean, fixed-GT-region CER/WER and complete-pipeline CER/WER each gate
source degradation <=0.005. Word-GT vs line-detection granularity limits absolute
Hmean; these are not official leaderboard scores. XFUND Chinese/Japanese each
use 50 semantic-field pages for region recognition, not detection/automatic KIE.
SROIE contributor receipts have 50 full scans / 2,779 annotations / 18 composite
scenarios with 100 pinned image/CSV SHAs and annotation-directory digest.
See [DATA_CARD.md](../../../../core/AICore/tests/ocr/DATA_CARD.md) for selection,
IoU and provenance. This is not the official held-out/DetEval competition set.
Pinned input/archive/dictionary downloads do not establish model downloads.

Source `TextDetector.filter_tag_det_res` also reorders by first extrema, clips
to width-1/height-1 and removes short edges. The local source path had omitted
that. Equal extrema in a diamond can repeat corners; the singular OpenCV warp
samples the top-left pixel. The local implementation now reproduces that actual
behavior. Thirteen source-generated filter fixtures, singular crops and geometry
goldens passed. The graph is unchanged but pages require a new runtime identity.
Older CPU/receipt/v9 cohorts were stopped with interrupted receipts. New
`filter-v7-cuda` ran 36 scene/receipt cases; `.progress` files are excluded from
final metrics. v8/v9 results must retain their build identity.

The following use production runtime
`154a0b62460edbe0273deeb17f766bd0d949aefc63a4782b0d9c3251665105cf`
and page probe
`30c2bca6387f9f13b22e0ababf1716c4886c8ad4454cd0870211380fc3f81bee`:

| Candidate SHA prefix | Source graph | Page evidence | Limit |
| --- | --- | --- | --- |
| v8 v4-det Q8 `a62a8e2b86cb` | PASS; CPU max/mean 0.102772355/0.000298230 | Chinese/Japanese scenes CPU/Vulkan; CUDA scenes/receipts four checks | `filter-v8-{cpu,cuda,vulkan}`, CUDA 5/5; v8 replay identical |
| v12 v5-rec F16 `a5ce8f19f598` | Five inputs PASS, max 0.000957310, argmax 1 | CUDA scenes/receipts | Actual F16 21.23%, F32 78.77% |
| v14 v5-rec Q8 `72d723b5c8e2` | Five inputs PASS, max 0.004976571, argmax 1 | CUDA scenes/receipts | Q8 2.10%, F16 19.13%, F32 78.77%; near budget; v12/v14 replay identical |
| v15 Tiny-rec F16 `b5a7a723e105` | Four inputs PASS, max 0.000872791, argmax 1 | CUDA orientation/receipts; scenes with old F16 detector failed | Hmean -0.005540166; e2e WER +0.009803922 |
| v16 Tiny-det F16 `804a564ad2db` | Two inputs, all backends PASS | CUDA scenes/receipts with v15 recognizer | `conv2d_112.w_0` retained F32; v15/v16 replay identical; other pages/XFUND open at this snapshot |

The v5 recognizer added the real perspective crop `val_img_7.jpg`, increasing
inputs four to five. Old v7 Q8 max 0.042550772 / argmax 0.975 failed on all
backends (`v5-hard-crop-f32-q8-*`), so old four-input PASS cannot close the new
gate. F32 passed all five inputs on all backends. The 36-file current inventory
was `ocr-candidate-inventory-v16.json`; no public asset was automatically added.

Historical detector graphs used max-side 320, while default pages use 960.
All 15 detector graph scenarios were moved explicitly to 960; release probes
require 960 and reject 320/640 performance substitution. Old graph PASS does not
cover new input sizes. CPU 960 first pass was 14 PASS / 1 FAIL: Small F16 mean
0.000101013 exceeded 0.0001, while stored-source max was only 0.000008106,
identifying storage error. v17 keeps `conv2d_122.w_0` F32, SHA
`73efc76d8b6427363b19c5a88ecf7075febfd5bbbef0b5b7ff67ac4d8f5330c1`.
CPU graph max/mean was 0.010192215/0.000082143, all five scene deltas zero,
receipt maximum degradation 0.000733810: `filter-v17-cpu` 3/3; replay identical.
The 36-case default-size matrix later gave 35 PASS / 1 FAIL on every backend,
only old Tiny Q8 failing. New Small F16 GPU scenes/receipts each passed 2/2
(`filter-v17-pages-{cuda,vulkan}`). Public-current graph/layout rows passed
15/15 per backend under their historical budgets, not the stricter new release
gates. Twelve public files passed cold download/SHA/offline preflight at
`public-cold-download-0zhcaspv/report.json`, excluding new weights.

Reacquired original Paddle v4 det/Chinese-rec/English-rec parameters matched
public-GGUF source SHAs. Regenerated probabilities differed by at most
0.000016630/0.000000119/0.000000358; recognizer argmax matched exactly.

| Recipe | Fifty-page set | Hmean | Fixed-region CER/WER | E2E CER/WER | Maximum source degradation |
| --- | --- | ---: | --- | --- | ---: |
| v4 Q8 v8 | Scenes | 0.402332 | 0.157105 / 0.348039 | 1.240071 / 1.313725 | 0.004902 |
| v4 Q8 v8 | Receipts | 0.888528 | 0.270009 / 0.619240 | 0.363424 / 0.676187 | 0.000526 |
| v3-Japanese Q8 v8 | Scenes | 0.402332 | 0.659312 / 0.901961 | 1.235658 / 1.357843 | 0.004644 |
| v3-Japanese Q8 v8 | Receipts | 0.888528 | 0.579618 / 0.923953 | 0.587812 / 0.945681 | 0.000702 |
| v5 F16 v12 | Scenes | 0.377465 | 0.184466 / 0.406863 | 1.246249 / 1.362745 | 0.004902 |
| v5 F16 v12 | Receipts | 0.837987 | 0.274992 / 0.631155 | 0.403291 / 0.714211 | 0.000000 |
| v5 Q8 v14 | Scenes | 0.376404 | 0.183583 / 0.406863 | 1.245366 / 1.357843 | 0.001060 |
| v5 Q8 v14 | Receipts | 0.837038 | 0.275026 / 0.630979 | 0.405197 / 0.715437 | 0.001605 |
| v6 Tiny F16 v15/v16 | Scenes | 0.349030 | 0.176523 / 0.397059 | 1.338041 / 1.470588 | 0.004902 |
| v6 Tiny F16 v15/v16 | Receipts | 0.856725 | 0.245393 / 0.489224 | 0.374628 / 0.609077 | 0.000350 |

CER/WER is lower-is-better and can exceed one under mixed word/line granularity.
Maximum degradation is the maximum of five independently gated deltas; averages
never hide failure. These are not leaderboard accuracies.

Tiny Q8 scaling/block least-squares/block weight-MSE/single-kernel and transposed
linear-storage diagnostics failed the four-input budgets without changing the
formal quantizer/gates. v19 instead used explicit conversion-time activation
feedback from 256 pinned annotated train crops from PaddleX, observing original
ONNX activations and emitting ordinary Q8 blocks. Detector SHA
`fa5f6f6efdc79c4a2363c7719d6dd5d7ca999e14cbc71132a65d30ce834c4988`,
recognizer SHA
`f9e6c3793c95fa7e84b10d5fa277f56e22b059c4e1517ba93a223f83fa41d960`.
`filter-v19-cpu` passed four graph/scene/receipt checks; scene degradations were
nonpositive, receipt max 0.000208960, conversion replay byte-identical.
CUDA/Vulkan passed the same four each in `filter-v19-pages-{cuda,vulkan}`.
Detector Q8/F16/F32 ratios are 0.23903%/98.50118%/1.25979%; recognizer ratios
0.57945%/14.95273%/84.46782%. These are not pure Q8 or evidence of speedup.
Experimental policy SHA was
`3f8700eb6ab5672f396ff3c93b73c649ca480de4ec59cb0d2c14b3369d22ccc4`;
product defaults/public catalog/cache were unchanged. Full page combinations,
controlled performance and publication remained open.

GPU performance records native/original-CUDA graph latency, p50/p95, sampled
process VRAM and external activity. Sampled high water is not exact allocator
peak. Three old/new classifier attempts were activity-rejected. Original CUDA
I/O-binding smoke differed from CPU by max 0.000016362; shared-host time is not
controlled evidence. `controlled-cls-f32-current-cuda/matrix.json` also failed
source-phase activity despite some valid native samples. Own page queues resumed.
Audits now retain unique attempt IDs/raw JSON even on idle timeout; repeated
runs no longer overwrite telemetry. Fast tests passed runner 96, GT seven,
probability eleven, GPU audit eight.

Runner identity tracking later fixed executable/Python, runtime libraries,
CMake and parsed-manifest byte SHAs before execution and checks changed/added/
removed files afterwards. It is not a complete loader trace. Runner tests then
passed 98/98; `artifact-provenance-cpu` passed with
`execution_artifacts.unchanged=true`. Old processes do not inherit new identity
gates. New uploads remained zero.

## 2026-10-19: Published weights against original Paddle

Program/parameters/dictionary-YAML SHAs are separately pinned. A config archive
supplies YAML only; re-exported archive weights cannot replace published-file
source weights. `ocr_paddle_sources.json`/manifest register inputs; cold download
and offline verification passed. `run_ocr_paddle_probe.py` runs Paddle 3.0.0
in a normal-exiting independent process before native comparison.

`public-paddle-graphs-v4-{cpu,cuda,vulkan}/matrix.json` passed 9/9 each, 27/27 total.
Recognizer timestep argmax matched exactly. Historical CPU max probabilities:

| Public role | F32 | F16 | Q8 | Qualification limit |
| --- | ---: | ---: | ---: | --- |
| `ppocr-det-ch` | 0.000022560 | 0.061641514 | 0.490858376 | Original CPU graph, max and mean budgets |
| `ppocr-rec-ch` | 0.000006616 | 0.000072360 | 0.000119507 | Original CPU graph, exact argmax |
| `ppocr-rec-en` | 0.000000358 | 0.000573993 | 0.003898740 | Original CPU graph, exact argmax |
| `pplcnet-layout` | Original graph passes | Strict argmax FAIL | Strict argmax FAIL | Eight-head gate below supersedes old budget PASS |

Public pages use pinned PaddleOCR/PaddleX 3.0.1 and Paddle 3.0.0. Fixed GT quads
use Paddle's public quad recognizer, not X-AnyLabeling's selected-region bounding
rectangle. Six difficult crops passed at
`public-paddle-crop-contract-54p0tts4/result.json`; Chinese F32 50-scene pages
passed all five zero-delta checks under
`public-paddle-pages-v2-cpu-0/probes/ocr/ppocr-public-ch-labelled-scenes-f32/`.
A later source-CPU heap-corruption exit stopped v2; keep
`public-paddle-pages-v2-aborted.json`, not an all-page PASS.

GPU-wheel exit double free was traced to inherited
`GLOG_log_dir=/sandbox/logfiles/`; Valgrind/GDB receipts are
`paddle-import-memcheck-tiy9rwq9/` and `paddle-gpu-exit-gdb-w6q4uuuu/`.
Removing GLOG/MLOG only in children restored normal inference/cleanup/exit,
without skipping destructors or ignoring status. Paddle 3.0.0 ignored the old
`FLAGS_allow_tf32_*` names. `NVIDIA_TF32_OVERRIDE=0` now precedes GPU library init.
`public-paddle-gpu-no-tf32-_ux2mkyf/result.json` max CPU-fixture differences were
0.000017583/0.000006557/0.000000238, recognizer argmax one, all exits normal.
This shared-GPU smoke is not performance qualification. Source benchmark,
libpaddle, dependencies and math mode are recorded, including in-run code checks.

`requirements-ocr-paddle-gpu-reference.txt` pins wheel SHA and dependencies.
Fresh `pip check`/three graph checks exited normally with elementwise-identical
outputs in `ocr-paddle-gpu-minimal-4s9ttxya/validation.json`.
Graph/pages share `ocr_paddle_environment.py`; page success is written by the
parent only after normal source exit. Cached source references are reusable only
after rechecking code/library/dependencies/language/threads/evaluation/config/
GT/full coverage/per-image SHAs. Every native dtype/backend still runs itself.
Seven completed original-source families eventually included held-out SROIE.

Dependency enumeration had let vendored `typing_extensions 4.12.2` overwrite the
actual 4.16.0 selection. `ocr_paddle_metadata.py` records selected normalized
versions, every candidate and its own SHA. v3 evidence retains its old identity;
it is not retroactively upgraded. Source-reference tests passed 27/27.

### Published Q8 page failures

| Composition | Hmean degradation | Region CER degradation | E2E CER degradation | Verdict |
| --- | ---: | ---: | ---: | --- |
| Chinese Q8 | 0.002077406 | 0.000882613 | 0.009708738 | FAIL, limit 0.005 |
| English Q8 | 0.002077406 | -0.003530450 | 0.005295675 | FAIL, limit 0.005 |

`public-paddle-pages-v3-cpu-ppocr-public-{ch,en}-labelled-scenes/matrix.json`
consumed exact release SHAs. F32/F16 passed their 50-page groups. Source deltas
are not competition scores. `public-q8-stage-attribution-194al707/completed.json`
reran all 50 pages with one changed stage: Q8 detector/F32 recognizer e2e CER
increased 0.011473963 for both languages; F32 detector/Q8 recognizer passed.
That identifies detector storage for this scene failure, not every dataset.

`controlled-classifiers-current-v2-cuda` still failed baseline idle after own
queues were drained: GNOME Shell used about 27% SM through 265 wait samples.
The cohort was interrupted with raw audit and `interrupted.json` retained; own
queues resumed in finally. External jobs and idle thresholds were untouched.

### Multi-output layout gate

`run_ocr_paddle_layout_probe.py` pairs four class/four regression heads by unique
shape and exports all outputs from the same forward. Program/parameters/config
are pinned; cold downloads verified twelve public models and ten layout inputs,
then offline reuse. `public-layout-original-zfzv7xec/{cpu,cuda,vulkan}-v2/matrix.json`
had F32 PASS and F16/Q8 FAIL on every backend:

| File | Max error | Mean error | Worst-head argmax | Strict gate |
| --- | ---: | ---: | ---: | --- |
| F32 | 0.000015497 | 0.000000417 | 1 | PASS |
| F16 | 0.030360460 | 0.000918314 | 0.992307692 | FAIL |
| Q8 | 0.499403417 | 0.010272793 | 0.969230769 | FAIL |

Native GPU/CPU differences were below 0.000021 with identical argmax, so backend
agreement does not replace original truth. Original Paddle-GPU smoke max was
0.000020504, argmax one, normal exit (`public-layout-source-gpu-mn0d0bza/result.json`).
Injected real-graph NaN failed as required at `layout-nonfinite-mzdt15vc/result.json`.
Only isolated probes were relinked; active binaries/cache stayed frozen.
`layout-rounding-attribution-wd1mprzf/report.json` tested eight interventions
from bit-identical source F32 weights: norm-only F16 already flipped winners;
retaining norm F32 still had worst agreement 0.997894737. Keeping depthwise or
output heads alone also failed. These are fixed-fixture diagnostics, not repairs.

## Current verifiable conclusions and subsequent evidence

| Scope | Evidence | Still required |
| --- | --- | --- |
| Public det/ch-rec/en-rec, three dtypes | `public-paddle-graphs-v5-lf69oukv`: 9/9 per backend with selected/candidate metadata | Full pages/release stability/controlled A/B |
| Layout | Four independent eight-bin DFL edge argmax/softmax checks plus channel argmax; F32 PASS, quantized FAIL | Precision repair/GT/performance |
| 36 new files | `current-v19-graphs-6qbolt_5/cpu/matrix.json` 36/36; first CUDA 16 plus retry 20, Vulkan retry 36 | Initial VRAM-skipped INCOMPLETE retained; developer is not release |
| SLANet graphs | `current-table-graphs-aenvh0zm` 3/3 per backend | Separate TEDS/TEDS-S and controlled performance |
| Public detector single-layer attribution | `public-det-single-layer-pages-cmchzcrs/completed.json`, 14 layers/two languages, four F16-retained candidates pass scenes | Selected on existing regression pages, not independent validation |
| Public Q8 receipts | `public-det-layer-sroie-07gsu_x2`: Chinese repairs pass; English region/e2e WER +0.006833713/+0.008936394 fail | English recognizer repair |
| English F32/F16 controls | `public-sroie-en-cuda-controls-aernoeca/matrix.json` 2/2; F32 deltas zero; F16 WER +0.000175223/+0.001051340 | v3 metadata limits and performance remain |
| English-rec single-layer attribution | `public-rec-layer-sroie-_7968rya/completed.json`: only extra F16 `conv2d_161.w_0` among eight passed, WER -0.005431926/-0.000350447 | With det `conv2d_397.w_0`, old-identity GPU six pages/CPU scene pass; independent receipts/new identity/performance required |
| Initial GPU retries | `current-v19-graphs-retry-ovrm7450`: CUDA 20/20, Vulkan 36/36 | First CUDA 20 skips/Vulkan 36 unexecuted retained; no VRAM/audit bypass |
| CPU Medium pages | Some XFUND runs timed out at 3600s, rc124; single-page 8/4/2/1 threads about 57/20/19/25s, 44 boxes identical | CPU queues interrupted with receipts, not a GPU gate |
| Tests/publication | Source identity/head/failure tests 31/31; runner 98/98 | New uploads zero |

Page metadata now records selected versions, duplicate candidates and helper SHA,
rejects old replay identity and requires unchanged code/model/environment before/
after plus integer exit zero. `public-pages-v4-18iwva6p` source families passed.
Its CUDA and Vulkan playback each had 24 PASS / 4 FAIL, unchanged execution IDs:

| Published Q8 flow | Failing delta |
| --- | --- |
| Chinese scene | E2E CER +0.009708738 |
| English scene | E2E CER +0.005295675 |
| English SROIE 000–049 | Region/e2e WER +0.006833713/+0.009286841 |
| English SROIE 050–099 | Region/e2e WER +0.006207675/+0.006395786 |

Two repair SHAs passed all seven combined-page scenarios on each GPU without
held-out retuning. Held-out Chinese region/e2e CER deltas were
-0.000279779/+0.001259005, English -0.000384696/-0.000104917; Hmean delta
-0.000751945 both. The SROIE 050–099 split pins 100 image/GT files before
inference, disjoint by filename from 000–049. GT digest:
`8f085fedd59d4421352b4e1b37839f55515b74f75a89eae183fd810b03ecdc47`.
This contributor split is not an official competition test and does not prove
absence of model-training overlap. Common-runner cold preflight downloaded it.
Extension Vulkan pages later passed 48/48 in
`current-v19-pages-vulkan-0/matrix.json`, unchanged build identity. CPU timeout/
interruption records are not upgraded.

The 51-file index plus two repairs separates exact SHA, storage ratios, backend
pages, missing gates and weight-matched historical results with incomplete build
identity. See `OCR_RELEASE_GATES.md` (retired; current gate declarations are in [validation_manifest.json](../../../../benchmarks/aicore/gates/validation_manifest.json)). v3 metadata gaps and
older library results cannot be upgraded to current/release evidence.

Native OCR/qAnyLabeling regression passed 35/35, then 12/12 after crop repairs,
without skips, only within implemented scope. Source-F32 formal consumers are
six presets plus three window paths per backend. Point-cloud comparisons are
15/15 scene pixels and 87/87 gestures, excluding full chrome/fonts/DPI.
Overall `complete_upstream_parity=false` remains: release, quantization, remaining
OCR/Chat/VQA/VLM workflows, full visuals and native packages are incomplete.

## Remaining sequence

1. Finish original probability/argmax, independent page metrics and controlled
   CUDA/Vulkan latency/throughput/VRAM/stability for each exact required file.
   CPU remains diagnostic under the later user instruction.
2. Upload only qualified files to `PP-OCR`, verify actual release SHA, register
   catalog/manifest/digest and test cold download. Upload authorization exists.
3. Finish dedicated OCR/VQA/Chat source workflows and screenshot/interaction/
   migration comparisons.
4. Complete exact local-model consumers and native package acceptance.
   Later user-authorized large-model waivers apply to llama compatibility scope,
   not to OCR release precision/performance gates.

### 2026-10-19: OCR document window

`ppocr-window-build-182bxflk` tests real Qt multipart submission, nested job IDs,
JSONL results, API error/cancel/timeout/restart, duplicate block IDs, unknown
fields, atomic save, favorites/reopen and actual menu/Ctrl+4 window reuse.
No paid external API is invoked; mocks are not official-service/full-visual tests.
`QT_USE_QSTRINGBUILDER` was enabled to match production Qt5 and fix temporary
string/byte-array expression lifetimes. Window/service, plugin entry, video UI
and dataset-export groups passed.

Document ZIP export preserves page/block order and revised text, generates
source-compatible `doc_0.md`, `imgs/` crops and `layout_det_res_N.jpg`, and reuses
the streaming ZIP writer without changing video top-level rules. Independent
Python checked CRC/JPEG dimensions/content; a two-page revised-Chinese/repeated-
image fixture matched actual upstream renderer text/names. Layout-font/JPEG
pixels are not yet equivalent. Custom API URL, image/PDF filters and sort order
are saved and consumed by subsequent submissions; real settings/HTTP mocks
cover in-flight record switches, cancellation and reparse. Precise deadline/poll
timers avoid early extra polling. Four groups in
`native-integration-results.json` returned zero. Native PDF/formula/remaining
visuals and real-service/native-package acceptance remain separate.

### 2026-10-19: VQA export, migration and templates

Native plugin tests cover component JSON import/export/sort, two-image title
rename, positional radio rename, checkbox option deletion/reset, component
delete and preservation of unrelated fields. Types remain immutable in edit;
text components disable option input. Every pending sidecar is parsed before
modification. Corrupt later sidecars prevent current changes; saves are atomic
per file but do not promise directory-wide rollback on disk failure.
Folder JSONL handles selected/renamed fields, unlabeled defaults and duplicate
columns in source overwrite order. Real `VQADialog.export_labels` and four
migration methods match two-page fixtures, with file UI substituted only.
Evidence: `vqa-export-reference-fpckst1b/{comparison.json,migration-comparison.json}`
and `ppocr-window-build-182bxflk/chat-integration-{result,commands}.json`.
VQA source SHA: `31189935ffcfcba8b6b3209db59560769bdee4f5492fff4ddae86d9247a36749`.

Eleven system templates are read-only; user add/double-click-edit/delete/exclusive
selection and all default names/prompts match `vqa/config.py`, SHA
`02a95ae49e2623f51fe8c95b78438c1dfb515a5c3841525a5fcfdb06f5305081`.
Components/prompts use upstream `xanylabeling_data/vqa/{components,prompts}.json`
under the home directory, ahead of old QSettings. Reopen/corrupt-preserve/explicit-
import recovery tests pass. ShareGPT export uses the shared 64KiB streaming ZIP
writer; four turns, `images/second.png` and image SHA match the actual nested
source exporter. Corrupt annotations fail and preserve the prior ZIP rather
than silently skip. Only local image basenames are supported; subpaths/remote
images report errors. Upstream has no Alpaca export.
Evidence: `vqa-export-reference-wemgqolp/`, including ShareGPT comparison/ZIP;
Chat source SHA `541936f68f9d0f0a218f81320cd10d9819f5412abd1089cc2eb4d3295c19578c`,
plugin SHA `a702b8dbba2844a47435c25672e8b4bbd80469c01654bd5d1a48171749179aca`.

CLS F32 CUDA release retry `cls-release-cuda-retry-4it5kq8o/matrix.json` failed:
first two candidate idle audits rejected; third native samples passed but source
GPU samples were contaminated. Vulkan `cls-release-vulkan-rnby3lq0` also failed
baseline/candidate idle. Partial cohorts cannot be combined into release PASS.

### 2026-10-19: VQA references/cancellation and Chat data

VQA reads actual current-task disk sidecars, including custom output roots,
ordered label/vqaData fields, nested Python str/repr, floats and Unicode14
escapes. It substitutes `@text`, `@widget`, `@label`, `@image` in source order.
Corrupt JSON blocks the request without overwriting; memory state is not disk
truth. Source-like prompt minimum width 600, margins24, input height120–160,
reference highlight/templates, 420x180 cancellable modal loading and preview/
apply were added. Image changes/cancel/close/Esc invalidate prior requests.

Bounded folder AutoRun keeps per-image history/error counts/cancellation epochs.
ShareGPT import preserves system/user/assistant and uses the first existing image
for sidecars; export preserves original images/multiturn messages. New sidecars
use source version 4.1.3. `vqa-export-reference-e_9wn16g/` records seven comparisons
from three source scripts in `upstream-comparison-results.json`; native plugin
SHA `5a45728107989e13ce0b2bade761c96fab76b0e83eef83d74b24cfaa436bb835`.
Four OCR/plugin/video regressions returned zero; strict plugin ABI boundary passed.
`vqa-python-repr-97_a3mxr/comparison.json` compared CPython3.11 across all
0x110000 code points/random binary64/nested values: 1,124,117 cases, zero deltas.
This establishes serialization, not inference/visual quality.

Layout diagnostics `layout-rounding-527jk1k0` (six) and
`layout-rounding-stage-u7tge9i8` (twelve) remain failed. Head-only F16 with
98.809% F32 parameters still had argmax 0.998421 and zero Q8; it cannot be called
a Q8 repair. No raw-head threshold was relaxed.

### 2026-10-19: Inline editors and provider configuration

Thirty-eight candidates were copied by exact SHA into persistent staging.
At 13:39 UTC extension page snapshot was CPU21/54, CUDA42/54, Vulkan54/54;
CPU/CUDA were still running. Two repair SHAs had all-backend graph/page developer
evidence; the English recognizer participates in only three of seven shared
page scenarios, not all seven. A 13:28 performance drain encountered a returning
external calibration job, so timing did not start, numerical queues resumed and
`gpu-queue-performance-pause.json` was kept. No valid controlled cohort/upload.

The inline table editor supports token/HTML/TSV, text/font, merge/split,
row/column edits, default3x3, clipboard and 120-state history. Formula editor
precedence, Python splitlines, and separate empty-table/paste undo steps match
source. All 2,231 HTML5 entities/numeric replacements are compiled into RCC/code,
without runtime external resources. Actual upstream parser/token serializer
comparisons cover 5,407 cases and native text/style/spans/two-round parsing;
Qt rendering objects were stand-ins, not full-window validation.
Evidence: `ppocr-table-inline-reference-hiodxzlw`. Native operations cover
paste undo/font/merge/split/rows/columns/branch redo; document Save/Cancel,
atomic save and unknown fields pass. Six source geometry methods, two theme
styles, icon toolbar, Cancel/Save order,16px margins, selection/right-click/
shortcut state and inherited palette match without changing host theme.
The result-block QFrame uses viewport/horizontal-scroll/20px bottom allowance;
six source height methods pass. Document/generation guards reject stale saves.

`vqa-export-reference-uy_4sw1l` covers eight provider defaults, nullable/unknown
fields, import/export/corruption, selected/favorite,45 capability cases and
1,060 searches using the actual SequenceMatcher source. Five source scripts
cover messages/ShareGPT/VQA. Delayed VQA destruction overwriting new Chat config
and Anthropic discovery headers were repaired. Four native integration groups
and Chat/VQA passed after relink, plugin SHA
`2714c02dd171715ae2a876928a0c2ee47156cd4c15086c73f8140eaefcbcd8a4`.

The 18-row SLANet page matrix covers three dtypes/two page paths/three backends
on100 real tables. CPU crop F32 TEDS/TEDS-S was0.9645975/0.9959180. A signal during
combined pages left INCOMPLETE; frozen SHAs were rechecked before resuming,
without claiming a confirmed signal cause. See `current-table-pages-4r6llgbn/`.
Remaining PDF/formula/rich-text/Markdown/math/local exact models/Qt6/native
packages are not closed by focused editor tests.

## 2026-10-20: Updated gaps and evidence

Later user direction makes CUDA/Vulkan the release backends; native CPU remains
diagnostic. Independent original frameworks, not backend agreement, define truth.

| Area | Current evidence | Limits |
| --- | --- | --- |
| Remote synchronization | Branch `5a6a40c06`, mainline `7bc6520bd`, HEAD `8db589b2d`; no conflict entries;289 unique scenarios | Merges/unrelated user work not pushed; later remote commits outside receipt |
| New real pages | Old runtime `154a0b62`54/54 each GPU, CPU diagnostic | Merged `9f2548ef` required new checks/stability/performance |
| SLANet | Old GPU12/12, CPU6; crop0.9645975/0.9959180, combined0.5431670/0.5917242 | New identity/release stability/performance separate |
| Original CUDA graphs | New36/36 per GPU; public10PASS/2FAIL per GPU | Layout quantized fails; developer time unqualified |
| CPU policy | Removed native-CPU accuracy requirement from48 graph rows;31 probe/100 runner tests pass | Original-source and GPU audit thresholds unchanged |
| Controlled performance | `gpu-release-20261020-py6cqztd` rejected three attempts/backend before timing | Clean controlled source/baseline/candidate sampling required |
| Rich text | Inline Markdown/HTML,H1-H6,format/save/cancel;13 serialization,6 heading,12 paste,3 crop,6 height,two themes,popup/icons/selection/scroll/delete | Full visual/formula/native PDF incomplete |
| Testing cleanup | Removed four obsolete environments/wheel caches/accepted temp payloads,16.87GiB freed; kept live envs/GGUF/logs/digests/deletion inventory | Never delete active inputs; cleanup is not model qualification |
| Packaging reassessment | Actual remote focal build/package/post-install passed;21 existing files restored and five new removed | Historical CI does not cover current uncommitted plugin changes |
| Publication | No new uploads | Full gates/catalog/SHA/manifest/cold download/local VLM/native packages |

Records: `cleanup-20261020/`, `gpu-release-20261020-py6cqztd/`,
`gpu-official-truth-20261020-5mjkehld/`, `gpu-paddle-truth-fixed-20261020-67514g3z/`
and `acceptance-20261020.json` under the OCR reference directory.
A Japanese XFUND F32 run had zero CER/WER delta but failed overall when formal
configure changed CMakeCache identity; preserve that failure. Fresh serial queues
must run against frozen builds. `merged-gpu-followup-path.txt` identifies them.
`merged-clean-installer-path.txt` points to a cancelled installer queue, not a
pending package. Native rich-text exports do not prove Qt5/Qt6 pixel identity.

### SLANet original graph and storage diagnostics

Official `SLANet_plus_infer.tar` SHA:
`68526c5c6573a8a17cdc14805e026f11c2545e42d89a1317bb58d3e1e4b58318`;
parameter SHA `012986b0e2bfe90410618bfb4b7cf4fcb6c978caefd84c63c2934f8387b09ab8`
matches published GGUF provenance. Original JSON/PIR outputs are locations and
structure probabilities; retain EOS, discard later padding. CPU first-input
max probability/location errors were1.847744e-6/3.576279e-7, exact structure.
`run_table_paddle_probe.py` uses independent original CUDA for GPU rows without
native CPU comparison, exports raw probabilities/locations and verifies sampling,
GPU audit/source timing and unchanged input/program/parameters/probe identities.
Twenty-seven tests passed; three existing `table-structure-*` consumers changed
without adding duplicate scenarios. See `table-original-graph-path.txt`.

Two predeclared held-out images exposed fixed-input layout overfit. F32 controls
matched argmax1; F16 candidate was0.9923076923/0.9994736842, another was
0.9923076923/1. The latter had only F32/F16, no Q8 tensors. Neither was promoted.
See `layout-tensor-rounding-path.txt` and `layout-rounding-holdout-path.txt`.

Isolated SLANet compilation with production definitions passed three CPU graph
inputs: max probability1.33365393e-6/location1.31130219e-6, argmax1. Earlier mixed
object/definition failures were retained. Formal CMake build later passed with
the same definitions. See `table-probe-isolated-path.txt`/`closure-report.json`.
Common-runner archive extraction also fixed leading `./` members: only pinned
members normalize, rejecting absolute/parent/symlink/normalized-duplicate paths.
102 runner tests and a real7,997,440-byte cold download passed, with three source
SHAs. See `slanet-common-archive-path.txt`.

Six GPU original-graph cases passed with three inputs each: F32/F16/Q8 CUDA
max probabilities2.32458e-6/0.00122018/0.0168662; Vulkan
0.000192106/0.00113231/0.0167495; all structure argmax1.
See `slanet-common-gpu-path.txt` and its two `matrix.json` files. This is
developer precision, not complete pages/stability/performance/release.

### Remote CI reassessment and packaging restoration

The previous inference from a stale local installation to a focal release defect
was unsupported and withdrawn after checking actual jobs/logs.

| Actual evidence | Conclusion and scope |
| --- | --- |
| [Ubuntu39273926284](https://github.com/Asher-1/ACloudViewer/actions/runs/39273926284), commit `5d14860893` | focal/jammy/noble Docker build/package/upload/test passed; focal Python845PASS/14skip |
| [focal installed artifact](https://github.com/Asher-1/ACloudViewer/actions/runs/39273926284/job/118215154142) | Actual .run installation at `/home/runner/ACloudViewer`;headless126PASS/1skip,JSON-RPC138PASS; host ubuntu-latest, not a pure minimal focal runtime |
| [CUDA39273926321](https://github.com/Asher-1/ACloudViewer/actions/runs/39273926321) | Three CUDA distro build/package/Docker/post-install jobs passed; not model GPU precision/performance qualification |
| Local Oct14 installation | Zero-byte executable/current plugin missing only proves stale local output is unusable |
| Additional local DESTDIR/space-path/dependency injections | Different conditions from CI `/root/install`/ordinary home; cannot establish same-condition focal failure |

Twenty-one existing paths were restored to synchronized HEAD: root CMake/
PostInstall/Linux packaging/CUDA bundler/launchers/IFW/platform helpers/plugin
toggles/CodeQL/macOS container/config/docs. New InstallStaging plus four packaging
tests were removed. Both index and worktree matched HEAD there; committed remote
updates were kept. Before-images/index/patches/job metadata/raw logs/excerpts are
under `packaging-reassessment-20261020/`, including `restoration.json`.
New local installer/container queues were cancelled. AnyLabeling uses AICore,
not independent qRAM/qOCR/qRelateAnything plugins; release-toggle expansion was
also reverted. Twelve old local packaging tests remain historical, not current
acceptance. Future worktree changes still need the existing CI.

### Shared OCR cache and integrity

`ocr_capi.h` and `src/tasks/ocr/model_catalog.cpp` own URLs/catalog/cache.
qOCR/AnyLabeling use public catalog plus shared `ecvModelDownloader` and
`ecvAssetIntegrity`; no private cache state machine is needed. Unpublished local
conversions cannot be registered as downloadable before qualified upload.
A fresh space-containing `CLOUDVIEWER_DATA_ROOT` returned the same OCR/table C-ABI
path, downloaded public F32 detector4,857,440bytes with SHA `aaad25f6…e06b11b9fd`,
reused offline without download and rejected offline tampering. See
`ocr-shared-cache-cold-path.txt`; this covers one public file, not unpublished
weights or plugin download interaction.

Real Qt cold-cache testing then found a bug: a modified previously SHA-verified
file invalidated its ledger, but deleting the ledger let header/size-only checks
accept it next time. Shared integrity now retains stale verification evidence
and repeatedly rejects quick hits until explicit successful `DeepVerify` refresh.
Warm valid caches still use stat, not a full hash each query. qOCR `modelPresent()`
uses shared integrity instead of size only; AnyLabeling already did. Legacy
files with no evidence follow the existing miss policy, not a false SHA claim.

The old failing receipt is preserved. New Qt tests passed cold public-catalog
transport/SHA/ledger, warm no-transport reuse, tamper rejection and explicit
recovery, with unchanged executable/libs. See `ocr-qt-shared-cache-before-path.txt`
and `ocr-qt-shared-cache-path.txt`. Regression covers repeated quick query,
empty-pin requests, persistent rejection after failed deep verification and pin
updates. Shared/TRELLIS compatibility plus seven AnyLabeling CTests passed9/9;
AICore/OCR probe SHAs unchanged. `merged-clean-package-path.txt` identifies
`build-result.json`, `tests-result.json`, `tests.log`; its historical directory
name does not mean a package was built.

### Chat/VQA automatic model discovery

Existing config and `ChatServiceClient` now cover initialization/provider switch/
menu opening. Shared in-process provider counters match actual source behavior:
Ollama queries each time, others use source `get_models_data` cache/timer rules;
manual refresh bypasses. A separate instance of the same client avoids cancelling
chat, writes existing `models.json` and uses source5s timeout without new caches.
`EventTracker.reset(provider)` sets timer0, so after the first300s interval,
later calls keep refreshing rather than implementing recurring cooldown.
Fifteen controlled time/cache/case/provider comparisons matched real Python;
native HTTP mocks cover forced/automatic/cache/switch/concurrent chat and async
empty-menu fill. Source workflow plus formal2/2 passed, probe SHAs unchanged.
See `chat-model-refresh-path.txt`. Popup upward anchor/available-height matches
actual source placement; both themes/formal2/2 passed at
`chat-model-position-path.txt`. This does not close whole settings/message visuals.

### Layout flips and independent human page evaluation

Read-only original arrays gave CUDA/Vulkan identical F32zero, F16class22/DFL40,
Q8class253/DFL419 flips. Original max class scores at flipped positions were
at most0.00922464/0.0403007. Low scores and intermediate distributions are still
in the user's strict gate. See `layout-flip-margins-path.txt`; no weights/gates/
catalog were changed.

CDLA pins all1,000 official validation pages/8,711 human regions and the
2,165,389,258-byte archive in `ocr_cdla_validation.json`. Official conversion/
rasterization matches every category/bbox/area; positive COCO IDs avoid sentinel
zero. Source score/NMS remain0.5/0.5. Native typed borrowed-image/region ABI is
used; DB text threshold1 forces zero text boxes only to isolate layout on the
original whole image, not to claim full-OCR quality/performance. Seventeen
evaluator tests passed. CPU source1,000/native3-page checks were diagnostic;
common cold download2,000 file hashes/offline zero-download passed.
See `layout-cdla-source-path.txt`.

Original CUDA and six GPU/dtype exports later completed every page normally.
Source mAP50:95=0.8546702421; native F32 CUDA/Vulkan deltas
-3.951446e-7/-4.016570e-7, F16+6.319819e-5, Q8-0.0009133202.
Formal CDLA CTest passed. These close page measurements, not the strict argmax
failure, reviewed release tolerances/public consumers/performance. Original-CUDA
selection repairs passed184 production-script tests; GPU rows run independently,
never inheriting CPU source qualification.

### 2026-10-20: Chat layout, messages and VQA interactions

Chat adds three-column widths/stretch, preview/settings splitter, Backend/
Generation, temperature slider/model popup and21 source light/dark QSS pairs.
Actual theme/provider colors, dynamic QTextEdit height,Enter/Shift+Enter,
@image highlight, shared send/stop, empty-input disable and default-No clear
confirmation pass. Native workflow,nine source construction/theme comparisons,
six formal CTests passed; frozen OCR identities unchanged.
See `chat-three-columns-path.txt`. Markdown/code/math/font/DPI/full visuals open.

Message source styles expanded to33 pairs: user bubble, assistant icon, actions
and editor. Context-menu order,one-second copy feedback and existing persistence
paths match. Theme colors, image-switch teardown while menu open,copy/edit/timer
pass native tests plus12 source comparisons/six formal tests;28 OCR dependency
SHAs unchanged. See `chat-message-source-path.txt`.

VQA adds1-based page navigation, disabled end controls,empty-input restoration,
upper-bound clipping, persistent sidebar collapse,default-No current clear and
left/right refresh. Existing image-load code rereads external JSON while keeping
unknown fields. Native tests match actual source page/clear/value/save methods;
six formal tests pass,28 OCR SHAs unchanged. See `vqa-navigation-source-path.txt`
and `vqa-refresh-source-path.txt`. Full component/popup/font/Qt-version visuals open.

Fourteen additional light/dark QSS pairs bring Chat/VQA total47, applied to file
labels,image containers,preview,pagination,splitters,navigation/actions with
source spacing. A palette-before-clearing-QSS ordering bug restored stale dark
colors; a native minimal reproducer confirmed it and the order was corrected.
Chat reads workspace theme. Actual fourteen-widget QSS/source execution,
selected colors/workflows/six formal tests passed,28 OCR SHAs unchanged.
See `vqa-styles-source-path.txt`; full Qt6/window equivalence is not claimed.

The latest original-CUDA graph/orientation snapshot was128/132, with the four
layout-quantized failures retained. `layout-backend-attribution.json` confirms
identical two-GPU flip positions and max delta<0.000021;
`layout-decision-confidence.json` records1/2 threshold crossings.
Eight controlled retry preflights retained source CUDA,old baseline,3/2/10
sampling/audit and separate repair SHAs; matching old SLANet probe was still
missing at that historical point. See `gpu-controlled-retry-path.txt`.
Subsequent work and exact current release state are in
`OCR_RELEASE_GATES.md` (retired; current gate declarations are in [validation_manifest.json](../../../../benchmarks/aicore/gates/validation_manifest.json)); queued work is never PASS.

## 2026-11-27: LabelDialog context fields and tool strip parity

- `LabelDialog` now mirrors upstream `widgets/label_dialog.py` beyond the
  shell: 4:2 field grid (label edit + centered numeric Group ID; linking
  input at 8 pt + Add), hidden-until-populated linking list (4 rows +
  frame), 50 px description `QTextEdit`, `useDifficult` checkbox with the
  primary-fill/white-check indicator, and check/undo icons on OK/Cancel
  (`new_icon` currentColor substitution rasterized at 96x96). No window
  title is set, matching upstream. The label list is never filtered by
  typing; completion moved to a `QCompleter` on the edit
  (startswith -> InlineCompletion, contains -> PopupCompletion +
  MatchContains). List single-click fills the edit, double-click validates,
  OK accepts only a non-empty trimmed label, Delete removes selected
  linking pairs, and Add validates two-integer JSON pairs with duplicate
  warnings.
- `AnnotationLabelContext` (group_id/description/difficult/kie_linking)
  travels through `openLabelDialog` at both call sites (creation popup and
  `editSelectedLabel`), read from and written back to the shape `extra`
  object; defaults are dropped from `extra` and re-emitted by
  `AnnotationShape::toJson` as the labelme-style explicit defaults.
  `test_plugin` asserts the field layout, the unfiltered list + completer,
  the linking/difficult round trip into the sidecar, Delete removal, and
  the restored serialized defaults; offscreen grab saved as
  `label-dialog.png` under `QAL_UI_ARTIFACT_DIR`.
- Tool strip: the scroll strip height follows the upstream dynamic
  contract (26 px plus 6 while the horizontal scrollbar has a live range),
  and the 2 px spacing / zero margins are re-asserted inside `applyTheme`
  after the stylesheet, because `setStyleSheet` triggers a StyleChange
  that resets `QToolBar` layout spacing from the style's
  `PM_ToolBarItemSpacing`. The instruction label stays hidden and out of
  the layout. `toolbar-strip.png` records the aligned strip.
- Evidence: `ctest -R qanylabeling` 46/46 PASS; `util/check_style.py` clean.

## 2026-11-28: Classifier MultiTask and concurrent AI batches (upstream `beff01ff`)

`AnnotationWindow::openImageClassifier` follows upstream
`classifier_dialog.py`, `classifier/widgets.py` and `classifier/utils.py`:

- MultiTask mode (`set_multitask_mode`): the checkable MultiTask button
  hides the category search/list, Export, MultiClass/MultiLabel and the
  classification shortcuts, and shows the object row (label, `Attributes...`
  loader, object combo with leading "All objects" and `label (group_id)`
  items, previous/next buttons, AI Assistant) plus the attribute form. The
  preview (`ClassifierPreview`) draws object outlines, label tags in All
  objects mode, selected vertices, and a click on an outline or its 10 px
  stroke selects that object while a blank click returns to All objects.
- `MultiTaskForm`: attributes come from the shared shape-attribute
  configuration; `group_id` is skipped in the AI schema; lineedit, combobox
  (leading empty item), radiobutton and group_id (existing ids) widgets are
  built per attribute. Edits are written to the current canvas shape through
  `AnnotationCanvas::setShapeExtra` and snapshot the undo stack once per text
  edit.
- Object AI (`ai_multitask_current`): no selection means the current image's
  configured objects are processed as a batch; the crop is the object bounds
  grown by 10% of `max(w, h, 20)` and clipped to the image; the prompt embeds
  the object category and the attribute schema; only schema-conforming
  non-empty string values (text, or a listed option) are written, other
  names are reported as "Skipped attributes".
- AutoRun (`select_batch_image_range`, `MultiTaskAIDialog`,
  `OverwriteConfirmationDialog`): image range dialog (current..last default),
  model/prompt dialog with 1-8 concurrent requests (default 2, shared by
  ChatPromptDialog and the Chat AutoRun), a remembered overwrite warning per
  mode, and a concurrent batch driven by the existing `ChatServiceClient`.
  Results are strict: classification results must match the label set with
  boolean values (exactly one true in MultiClass mode) and a changed
  reviewed image returns to `checked=false`; MultiTask results are validated
  against the schema and against the object's label/points. Images without
  a sidecar or objects without attributes are skipped. The summary is
  "Completed / Skipped / Failed" with a cancellation prefix and the first
  five errors; a successful MultiTask batch selects the first object.
- Tests: `test_qanylabeling_chat` now drives the range dialog and the
  overwrite confirmation, asserts that an unknown-flag result fails both
  rows without touching the sidecars, and checks the `Failed: 0/1` summary.
  `zh_CN/ja_JP/ko_KR` catalogs carry the new strings.

Landed 2026-11-28 (second pass over `widgets.py` /
`classifier_dialog.py` / `utils.py`):

- Preview controls (upstream `preview_controls`): four checkable 24 px
  buttons in the title row, visible only in MultiTask mode - Show Labels (on),
  Mask Background (off, black outside the selected object; line types use a
  10 px stroke), Fit Window (on) and Fit Width. `Fit Window (Ctrl+F)` and
  `Fit Width (Ctrl+Shift+F)` read the shared `fit_window` / `fit_width`
  shortcuts from `annotationConfig::shortcuts` and are registered as
  `fit-window` / `fit-width` commands; both reset the zoom and return to All
  objects (`reset_preview_fit`).
- Zoom / pan (upstream `ObjectPreviewMixin`): the wheel zooms around the
  cursor by `1.15^(delta/120)` clamped to 0.1..20, dragging pans, a click
  without a drag selects, a double-click selects and focuses
  (`focus_selected_object`: 75% of the 10.5 px-margined viewport). Stepping
  with previous/next and a successful object batch also focus the object.
- Combobox option search (upstream `MultiTaskForm.show_object` /
  `filter_options`): a "Search options..." box in the attribute title row
  hides non-matching rows of the popup (the leading empty item stays).
- Byte-level change detection (upstream `ClassificationBatch.files` /
  `MultiTaskBatch.files`): the sidecar bytes read when a batch is prepared are
  kept per path and refreshed after each commit; a sidecar whose bytes differ
  at commit time fails with "Annotation changed during processing" and is
  not overwritten. The current image (in-memory document) still only checks
  that the object exists, as upstream does.
- Tests: `test_qanylabeling_chat` gained a mock response that rewrites a
  second sidecar while the first inference is in flight and asserts the
  failure row plus the untouched concurrent edit.

Not ported (honest boundaries): none of the `beff01ff` classifier surface
remains open.
- Evidence: `ctest -R qanylabeling` 46/46 PASS; `util/check_style.py` clean.

## 2026-11-28: Remote document/VLM parity and headless VLM classification

Landed in the plugin:

- Remote Server model/task selection (upstream `remote_task_select_combobox`,
  `set_model_id` / `set_task`): `RemoteServerDialog` gains a task combo per
  model (`available_tasks`, restored on reopen);
  `RemoteServerClient::setModelId/setTask` ride every predict as
  `filter_classes` / `current_task`, and `batchProcessingMode()` resolves
  the task-level mode over the model-level one.
- WeVisOne-VL previews (`0e91016e`): the `wevisone_vl` text prompt is sent
  verbatim; `_save_artifacts` validates alpha/mask/cutout PNGs into
  `<stem>_outputs_XXXX` (`remote_outputs_XXXX` without an image), composes
  `preview.png` from the cutouts (maximum alpha per pixel) and
  `previewPath()` returns the preview of the current (model, task, image);
  `predictResult` exposes the response `data` (shapes, description, replace,
  relations, artifacts).
- Unlimited-OCR-2 joint document parsing (`66ef84a0`): a model whose
  `capabilities.document_inference` is true receives every page in one
  `POST /v1/predict/document` request with its own 3600 s deadline; the
  per-page tail (block crops, markdown image keys, page sizes, layout list)
  is shared with the per-page path and the document-level markdown is kept
  beside the page results.
- Tests: `test_qanylabeling_remote` (eight cases over an in-process
  `QTcpServer` mock: models, predict, video session/SSE, artifacts, tasks)
  and `test_qanylabeling_ppocr_document` cover the wire protocol; each
  assertion was mutation-checked.

Headless remote VLM classification (the headless half of `beff01ff`):

- `ANYLABEL_INFER TASK classify-vlm` runs the GUI classifier batch without a
  window: `TEXT` is the comma-separated class list, `SINGLE_LABEL 1` selects
  single-label validation, `URL`/`API_KEY`/`MODEL` override the saved GUI
  chat selection (`AnnotationChatConfig::selection`, the same
  `providers.json`/`models.json` the ServicePanel reads) and `LIST_MODELS`
  asks the service `/models`. Results go through the same strict validation
  and the same sidecar commit as the GUI (`classifierBatchFlags`,
  `commitAnnotationFlags`: `OUT_DIR/<stem>.json`, `checked=false` on a flag
  change).
- An explicit `URL` without `API_KEY` keeps the built-in placeholder key
  instead of sending the saved key to another service; `RESULT_JSON`
  manifests redact `API_KEY`/`PASSWORD`/`TOKEN` values.
- Shared owners: `classifierParseObject`/`classifierBatchFlags` moved from
  `AnnotationClassifier.cpp` to `AnnotationClassifierPrompt.h`, and the
  sidecar commit moved from the GUI lambda into `AnnotationDocument` (the GUI
  path keeps its byte-level concurrent-edit check).
- Tests: `test_qanylabeling_classify_batch` (GoogleTest, real plugin,
  in-process OpenAI-compatible mock): saved selection as default (bearer
  key, model, temperature/max tokens/system prompt), explicit override and
  redaction, single-label strict failure without a sidecar, early validation
  (`needs TEXT`, duplicate classes, `needs MODEL`) and `LIST_MODELS` without
  `OUT_DIR`. Mutation proofs: removing the single-label check, the
  redaction, the `checked` reset, the explicit-URL key rule or the sidecar
  commit each fails the test.
- Boundary: no new native command name is added (the agent-integration
  harness pairs command names exactly), and upstream has no headless CLI for
  this task at all.

## 2026-11-28: Local WeVisOne-VL on the published catalog

Upstream `examples/vision_foundation/wevisone_vl/README.md` (v4.3.4,
`52017c62`) runs WeVisOne-VL through X-AnyLabeling-Server only. The earlier
"needs new published weights" verdict in this audit was wrong: the 12-file
catalog (`wevisone-vlm-{2b,4b}-{f16,q8_0,q4_K_M}`, `mmproj-wevisone-vl-{2b,4b}-f16`,
`wevisone-mask-decoder-{2b,4b}-{f32,f16}`) was already published with URLs and
SHA-256 digests in `aicore/wevisone_capi.h` and `aicore/asset_digests.h`,
cached by the shared chain under `extract/wevisone_models`. This pass makes
the plugin consume it; no weight was republished.

- AICore: `aicore_wevisone_result_item` carries `label` and the point kind,
  `aicore_wevisone_result_item_at` exposes typed items, and the answer parser
  links `<ref>` text to its coordinate block.
- Panel: the VLM families `wevisone-vlm-2b` / `wevisone-vlm-4b` join the local
  model list from the catalog. A task combo ("WeVisOne-VL task") follows the
  upstream task table order: Object Detection, Referring Localization,
  Pointing, Counting with Boxes, Counting with Points, OCR, Text Grounding,
  Text Segmentation, Text Matting, Visual Prompting, Freeform. No confidence
  or IoU control, as upstream.
- Prompt rules (upstream `wevisone_vl.py`): Object Detection splits the text
  on comma, period or newline into one category per line and keeps the trailing
  period rule out (WeVisOne-VL does not strip `.`); OCR, Freeform and Visual
  Prompting need no text; Visual Prompting requires at least one selected
  rectangle, sent as the reference boxes.
- Results replace the current shapes by default (upstream `replace=self.replace`;
  the panel Replace toggle below drives it). Box items become rectangles, point
  items become points, the first `<OBJ>` item of Text Matting becomes the matte
  polygon with its instance mask, and Counting / Freeform answers become the
  image description with coordinate tokens stripped.
- Downloads: the mmproj and decoder partners are read from the catalog (same
  family, fixed role) and fetched next to the selected VLM file through the
  shared `ecvModelDownloader` with the pinned digests; no plugin-private URL
  or digest table.
- Real-asset gate: `validate_all.py --tasks wevisone --scenarios
  wevisone-detection-2b-q8_0,wevisone-matting-2b-q8_0 --backend cuda` is a
  cold-download PASS (0 cached / 3 downloaded). Both rows are `light: true`,
  so the default LIGHT tier covers them.
- Tests: `test_qanylabeling_wevisone` (GoogleTest, seven cases over the task
  table, prompt rules, catalog partners and typed-result mapping) and
  `test_qanylabeling_wevisone_run_path --wevisone` (real plugin on CUDA0:
  detection replaces a prior manual shape, OCR without a prompt, matting
  polygon with mask, Visual Prompting blocked without a reference box).
  Mutation proofs: dropping the class split, demanding text for every task,
  and appending instead of replacing each turn a test red.

Honest boundaries:

- Box Matting has no local AICore contract and is not offered in the local
  task combo.
- The upstream server `mask_threshold` has no local counterpart; the plugin
  binarizes the matte at a fixed 0.5 and keeps the largest contour polygon.
  The contour fineness slider landed on 2026-11-28 (see the section below).
- The upstream matting artifacts (`<stem>_outputs_XXXX` cutouts, `preview.png`)
  are remote-surface exports; the local path yields the polygon and its
  `acloudviewer_mask_png` instance mask only.
- "Preserve existing annotations" landed on 2026-11-28 as the panel Replace
  toggle (see the section below).
- The partner cold download through the plugin window was not exercised end
  to end (the gate had already cached the three files); the URL/digest contract
  is unit-tested and the transport is the shared downloader.

## 2026-11-28: Panel Replace toggle and mask fineness

Two generic upstream auto-labeling controls were missing from the panel.

- `toggle_preserve_existing_annotations` ("Replace (On)" / "Replace (Off)") is
  shown for every model whose `Meta.widgets` declares it: the YOLO family,
  RF-DETR, SAM 3, SCRFD face detection, YOLOE, YOLO-World and the remote server
  with its local WeVisOne-VL path. Upstream those models return
  `replace=self.replace`, so the default Replace (On) overwrites the canvas
  shapes; the plugin used to append plain detections, which was a real
  divergence. Replace (Off) appends. Attribute and OCR replace unconditionally
  (hardcoded upstream); RMBG, GKD, RAM and RelateAnything never replace. An
  explicit remote `replace` wins over the toggle, as upstream.
- `mask_fineness_slider` (1-100, default 10) maps linearly to the
  Douglas-Peucker tolerance factor `0.0001 + (v - 1) * (0.01 - 0.0001) / 99`
  (default 0.001) applied to the closed contour perimeter, like upstream
  `refine_contours`. It is shown for the models declaring it: SAM 3, RF-DETR
  segmentation and the remote server (whose request now carries the slider
  value as `epsilon_factor`). YOLOE declares neither the slider nor any contour
  refinement upstream, and the YOLO segmentation heads keep their raw contour.
- Membership lives in one place (`annotationHasReplaceToggle` /
  `annotationHasMaskFineness`) shared by the panel visibility and the worker.
- Tests: `test_qanylabeling_mask_polygon` (simplification at and below the
  perimeter fraction, pixel tolerance, non-positive tolerance),
  `test_qanylabeling_wevisone` (widget membership), and
  `test_qanylabeling_wevisone_run_path --wevisone` (default widget state, the
  epsilon label, Replace (Off) appending, a coarser matting polygon).

## 2026-11-28: Upstream baseline evolution: v4.3.3 → v4.3.4

Upstream moved from `ff0838a2` (v4.3.3) to `52017c62` (v4.3.4): 10 commits, none of
them in the point-cloud or camera code. `9ebe2609` is recorded here as well: it is
an ancestor of `ff0838a2` that the v4.3.1 → v4.3.3 section did not list.

Landed in the plugin during this pass:

- Training dialog project directory (upstream `b123e692`, `e725c365`, merge
  `82701239`): on Next the project field is replaced only when it is empty or
  equals the default directory of any task type (normalized comparison); a
  custom project directory survives.
- Export state races (upstream `53a902db`): a Stop that lands after the export
  worker already ended still recovers a dialog left in its stop/exporting state,
  and `export_stopped` resets only a dialog still waiting on the stop.
- Dataset YAML validation (upstream `cb59b833`, `74f6da12`): train/val/test
  accept a path, a list of paths or a `.txt` listing file, and a names-only YAML
  does not declare a dataset, so an invalid custom dataset is rejected instead
  of falling back to the snapshot (`PreparedDatasetAcceptsSplitListsAndListingFiles`,
  `NamesOnlyDataFileDoesNotDeclareADataset`).
- Tilted PPOCR detection boxes (upstream `1b820ca2`): a detected quad becomes a
  rectangle only when it is exactly axis-aligned
  (`OcrQuadIsRectangleOnlyWhenAxisAligned`).
- Rotation boundary reset (upstream `ecd44cb7`): the
  `canvas/rotation/reset_out_of_bounds` setting ("Reset rotation boxes outside the
  image to axis-aligned", off by default) makes a rotation drag that leaves the
  image bounds reset the shape to its clipped extents;
  `AnnotationCanvas::resetRotationWithinBounds` is the pure function
  (`ResetRotationWithinBoundsUsesClippedExtents`,
  `RotationDragResetsOutOfBoundsOnlyWhenEnabled`).
- Smooth zoom, free panning and boundary clipping (upstream `9ebe2609`): zoom is
  an absolute scale clamped to 10 %–1000 %, shared by the Navigator zoom row and
  the Zoom In / Zoom Out actions; `zoomRequest` applies `1.1 ** (delta / 120)`
  anchored at the cursor with a 90 ms animation and `setZoomFactor` stops the
  animation; `panBy` pans freely in the direct wheel mode and `constrainPan`
  bounds each axis to the image; `clipShapeToPixmap` clamps rectangles and
  rotation boxes to the axis-aligned box of their clipped extents and
  Sutherland-Hodgman-clips polygons; the selection context menu offers "Copy
  here" / "Move here" and Ctrl+right-drag shows the copy shadow
  (`ClipShapeToPixmapMatchesSourceBoundaryClipping`,
  `TraditionalNavigationBoundsPanToImageExtent`).

Camera panel parity (gap #7 remainder, against upstream `camera.py` /
`icons.py` at `52017c62`):

- `PointCloudCameraConfigurationDialog` is rewritten from the upstream
  `CameraConfigurationDialog` inside `PointCloudCameraPanel`: one row per camera
  (image directory and optional calibration JSON, titled by the directory
  name), Add / Remove / Browse, inline validation naming the failing camera, and
  a live preview that cycles one thumbnail per configured directory with the
  wheel. The Create task wizard embeds it and validates through
  `readConfiguration()`; the window keeps only the wiring.
- `CameraImageView` follows the upstream `CameraView` contract: hand drag,
  cursor-anchored 1.2× zoom within absolute scale bounds, double-click fit, and a
  wheel-driven camera stepper when zoom is disabled (the preview).
- The camera header uses the upstream `icons.py` glyphs (`PointCloudIcons`), and
  the projection settings menu is the upstream rounded, translucent,
  palette-driven menu with the depth / point-cloud color choice, the point-size
  and opacity sliders and their reset buttons.
- Tests: `test_qanylabeling_pointcloud_ui` (the
  `CameraProjectionSourcesConfigurationAndViewportState` case: add / remove,
  validation error, preview caption and wheel stepping, settings-menu style and
  toggle rules; 47/47 cases), three mutation proofs, three-language catalogs.

OCR publication correction (gaps #2 / #4):

- The earlier "new weights unpublished / publication remains open" verdicts were
  wrong. The direction classifier, the CDLA and PPLCNet layout families and all
  six source presets are published PP-OCR release assets enumerated by the OCR
  catalog (download base + file name, SHA-256 in `asset_digests.h`), verified by
  `test_catalog_remote_assets` and cached under `extract/ocr_models`. No weight
  needs to be republished.
- Evidence on this host: the classifier CPU ONNX comparison 3/3, the layout
  regions 3/3 and the PPLCNet layout fixture 3/3 PASS. The original-source
  Paddle rows (classifier on CUDA, `ocr-paddle-layout-*`, the det/rec graph
  comparisons) need a Paddle reference interpreter that is not installed.
- Runner contract fix: an unconfigured `{reference:ocr_paddle}` /
  `{reference:ocr_paddle_gpu}` expands to an empty path, which `Path('')`
  normalizes to `.`, so the `if not python` guard in
  `run_ocr_paddle_layout_probe.py` / `run_ocr_paddle_probe.py` never fired and the
  runner reported `[Errno 13] Permission denied: '.'` as a failed row. Both
  probes now exit 77 like `run_table_paddle_probe.py`, so the row is a SKIP
  (`--allow-incomplete` then reports verdict INCOMPLETE). Covered by a unit test
  in both probe test modules, mutation-checked.

Historical boundaries at the 2026-11-29 checkpoint (the 2026-11-28 relink
limitation is closed below; OpenVision status is superseded by the
2026-12-10 reconciliation at the top of this audit):

- `open_vision` had no local AICore task at this historical checkpoint. The
  current native owner, catalog binding and qAnyLabeling path are recorded at
  the top of this audit.
- Screenshot baselines (gap #6) and the GL-framebuffer reference comparison
  (gap #7) remain open.
- The `grounding_dino`, `dfine`/`dfine_seg` and `florence2` local families
  still need their own source contracts at this checkpoint; OpenVision was
  subsequently landed through the existing AICore grounding owner. The
  2026-11-29 landing decision remains historical for those other families.
- The complete OCR `--full` matrix with every reference configured is in
  progress (90/161 on CUDA, every candidate rc=0, when this was written);
  it is not a pass until the three backend reports carry their verdicts.

## 2026-11-29: Relink, window-level mutation proofs, OCR asset repin

Everything the 2026-11-28 section left pending on the concurrent
`PointCloudWindow.cpp` edit is closed now that the edit settled.

Plugin relink and runtime tests:

- `libQANYLABELING_PLUGIN.so` is relinked from the settled sources (the old
  link still referenced the removed `AnnotationCanvas::contextMenu()`; no
  reference to it remains in the tree). The full `ctest -R qanylabeling`
  suite passes on the relinked binary: `ctest -R qanylabeling -j4` is
  50/50 (0 failed, 138 s).
- `PointCloudWorkspaceTest.CuboidEditing…` (the one failure the previous
  pass saw on a test binary rebuilt mid-rewrite) passes on the settled
  sources; it was not bisected at the time because it sat inside the
  concurrent rewrite.

Training dialog (upstream `b123e692` / `53a902db`) window-level proof:

- `test_qanylabeling_training_dialog` loads the real plugin with
  `QPluginLoader`, opens the Ultralytics training dialog, drives Data →
  Config with "Use Test Data", and checks the three `proceed_to_config`
  cases (custom project directory kept, `runs/segment` replaced by
  `runs/detect`, empty value replaced). It then injects the worker's
  `eventReceived` signals through the real connections
  (`QMetaObject::invokeMethod`, `Qt::DirectConnection`) to put a fake
  `<project>/<name>/weights/best.pt` behind "Existing Model Detected", enter
  the export dialog, start an export, stop it with the Confirm Stop question
  answered Yes, and verify the dialog recovers ("Export" caption, "No export
  is in progress" log line), that `export_stopped` resets a waiting dialog,
  and that Cancel is blocked in the stop state.
- Mutation proofs on `UltralyticsTrainDialog.cpp`, each killed by that test:
  M1 always replace the project directory; M2 replace only when empty (never
  the task default); M3 `stopExport` without the stop/exporting recovery;
  M4 `export_stopped` without the dialog reset. Sources were restored
  byte-identical and the plugin rebuilt before the final run.

Replace toggle / mask fineness (2026-11-28 section) mutation proofs:

- M1 `replaceShapes` ignores `preserveShapes`; M2 mask epsilon constant
  `0.001`; M3 `annotationHasMaskFineness` without the WeVisOne term. All three
  are killed by `test_qanylabeling_wevisone_run_path` (M3 also by
  `test_qanylabeling_wevisone`). The first M3 run produced an unbalanced
  mutant (script defect) and was redone; the restore of a header must
  `touch` it, because a `copy2` restore keeps the old mtime and the
  following build then skips recompiling the objects that were compiled from
  the mutant.

Upstream point-cloud test mapping (gap #7 remainder):

- `tests/upstream_pointcloud_test_map.json` maps every one of the 368
  tests of the upstream `pointcloud` suite at `52017c62` to a local
  counterpart. Reconciled 2026-12-11: 247 covered / 114 adapted / 7 excluded / 0 gap; the previous 77 / 82 / 205 / 4 snapshot is historical.
  `tests/check_pointcloud_upstream_map.py` validates the mapping (every
  upstream id present exactly once, every referenced local test exists in
  the CTest set, every gap row names the reason) and was itself
  mutation-checked with eight mutants (dropped row, duplicated id, unknown
  local test, status without evidence, ...), all killed. The 114 adapted rows
  retain documented host/subset limitations; full GL visual parity is open.

OCR asset repin (`ppocr-rec-en-q8_0.gguf`, gaps #2 / #4 / #4a):

- The published Q8_0 English recognizer had drifted from the repository's
  `ocr_quantization_policies.json`: `ocr.conv2d_161.w_0` (480x480) is pinned
  F16 but the published file (SHA-256 `d336e48f…`) still carried it as Q8_0;
  a GGUF tensor diff shows that single tensor as the only difference. With
  the old file the two English SROIE receipt rows failed the source GT gate
  on `wer_delta` (+0.006834 / +0.006208) and `e2e_wer_delta` (+0.008936 /
  +0.006584) against 0.005 while CER/Hmean passed. The asset was reconverted
  with the unchanged policy, republished under the same release and name,
  and `asset_digests.h` repinned (`695bdcbb…`, 3,787,968 bytes). The three
  English q8_0 source GT rows now pass with negative WER deltas. Details in
  `core/AICore/src/tasks/ocr/README.md` (2026-11-29 section).
- The source-pipeline runner (`run_ocr_source_pipeline.py`) compares against
  the upstream checkout and requires it to be at the commit pinned in
  `core/AICore/tools/ocr_onnx_sources.json`; that pin was still `4601c0e0`
  (v4.3.1) while this pass aligned the plugin to `52017c62` (v4.3.4), so the
  12 source-pipeline / selected-regions rows failed with "source checkout
  revision mismatch". `git diff 4601c0e0..52017c62` shows no change under
  `services/auto_labeling/ppocr*` or `configs/ppocr` (the only OCR-adjacent
  edit, the `ppocr_v4.py` shape-type classification, is not on the
  TextSystem path), so the pin was repinned to `52017c62` together with the
  `reference_id` of the 87 OCR manifest rows; the `description` of the 11
  release-asset `input_assets` rows (9 OCR and the 2 PULC attribute rows)
  now names the real source, corrected 2026-11-29: the binaries are
  CVHub520/X-AnyLabeling release assets (OCR v3.0.0, PULC v2.0.0), not files
  of the X-AnyLabeling-GGML checkout (which holds no `.onnx`); `4601c0e0` is
  only the commit whose upstream config carried the URL and digest, and the
  upstream `configs/auto_labeling` directory changed only by ten `yolo26*`
  lines between `4601c0e0` and `52017c62`. The single-row probe passes with the
  repin. The manifest edit and this correction were re-applied after the
  23:20 merge had restored the earlier text.
- Complete OCR matrix (`validate_all.py --tasks ocr --full`, 161 rows):
  the CUDA rerun with every reference configured ended 2026-11-30
  (generated_at 04:57:09+0800) with **every row passing** — 161/161 rows,
  every candidate rc=0, zero `incomplete_reasons` (grouped by status and
  return codes: `161 status=pass rcs=[0, 0]`). Its `verdict: FAIL` is
  exclusively pollution-class, never a data row: `failures[]` holds six
  integrity entries for files concurrent builds of this tree relinked or
  edited mid-run (validation manifest, test_ocr_runtime, libAICore.so,
  libggml-cuda.so, run_ocr_onnx_probe.py, validate_all.py). The CPU rerun
  was aborted without producing a report (the validate_all process died at
  row 136/161 on 2026-11-30 and wrote no JSON), so no CPU or Vulkan verdict
  exists yet; clean reruns on the final build are scheduled. Per the
  integrity note below, even the CUDA row pass is not a clean single-build
  pass: a pass claim requires reruns on the final build whose `failures[]`
  is empty. The first `--full` run
  (`aicore_validation-ocr-paddle-cuda-repin.json`, without the `ocr_cuda`
  and `xanylabeling` references) is not evidence: 113 environment failures,
  48 passes.
- Matrix integrity note (2026-11-30): `build_app/bin/libAICore.so` was
  relinked repeatedly by concurrent builds of this tree during the CUDA
  pass (23:48 and 00:41) and during the aborted CPU pass (13:49, 15:14 and
  16:37 — the latter two through header-dependency closures pulled by
  targeted test builds), so the rows before and after those relinks did
  not run against one binary, and the CPU run additionally ended without a
  report. The CUDA report therefore cannot be read as a pass of a single
  build; the whole pass must be rerun on the final build with nothing else
  building in this tree before any parity or release claim.
- The 113 rows that take `{reference:ocr_cuda}` are the ONNX
  original/stored-weight and source-pipeline GPU comparisons; they need the
  dedicated onnxruntime-gpu venv (`requirements-ocr-onnx-gpu-reference.txt`)
  passed as `--reference ocr_cuda=<venv>`. That venv was created on this host
  (`~/cloudViewer_data/reference/ocr_onnx_gpu`, CPython 3.11, onnxruntime-gpu
  1.18.1 with `CUDAExecutionProvider`, onnx 1.16.2, gguf 0.19.0) from
  `requirements-ocr-onnx-gpu-reference.txt`; the single-row probe
  `ppocr-cls-onnx-f32` passes against it (33 s per candidate). The reference
  is the venv **directory**, not its `bin/python`: `parse_references`
  re-appends the last path component, so the interpreter path becomes
  `bin/python/bin/python` and the row fails with the "working original-source
  CUDA interpreter" error. The orientation rows also need
  `--reference xanylabeling=<upstream checkout>` for the OCR dictionaries.
- `test_catalog_remote_assets` is 677/690; the 13 failures were all
  qMultiViewRecon HuggingFace 404s, outside this pass and
  unrelated to the OCR change. **Closed** (re-checked 2026-12-07): the catalog
  dump emits 25 `Asher-1/multi_view_recon` URLs; all 25 answer `200` to a HEAD
  request that follows redirects, so this line's 13-row gap is no longer
  reproducible on this tree. The 25 are the `multi_view_recon` task-catalog
  rows (9 variants, 2-3 published quantizations each). The `mapanything-*.gguf`
  file names in those rows keep the model-family spelling and are not rename
  residues.

Four missing local families, verified upstream form (gap #9 and the
MODEL_MATRIX missing list):

- `dfine` / `dfine_seg` (9 configs): ONNX models from the CVHub520 release
  run through `OnnxBaseModel`; locally that is a first-party GGUF converter
  for the D-FINE decoder plus a task contract. The deformable cross-attention
  it needs is already implemented task-privately in the `rfdetr` decoder
  (`decoder.hpp`, `MSDeformAttn`), so the old "needs the deformable-attention
  operator in ggml" prerequisite is void.
- `grounding_dino` has two upstream forms: the three local ONNX variants
  (`groundingdino_swint_ogc_quant`, `groundingdino_swinb_cogcoor_quant`,
  `groundingdino_swinb_attn_fuse_sam_hq_vit_l_quant`) need a BERT text
  tower (the sam3 / yolo / tagging tasks already carry BERT-class text
  encoders) plus the same deformable decoder; `grounding_dino_api` is not a
  local model at all — it posts to the third-party cloud
  `https://api.deepdataspace.com/v2/task/grounding_dino/detection` with an
  API token, which is a policy decision (external service), not a converter.
- `florence2_large_ft`: upstream loads `microsoft/Florence-2-large-ft`
  through HuggingFace `transformers` (`AutoModelForCausalLM`, PyTorch);
  locally that is a DaViT encoder plus an encoder-decoder language head,
  i.e. the largest of the four converter efforts.
- `open_vision`: upstream loads `open_vision_fsc147.pth` with PyTorch and
  `SegmentAnything2ONNX` (`__base__/sam2.py`) with a BERT text encoder;
  locally the SAM2.1 encoder/decoder graph is already served by the sam3 /
  sam3d lineage, so the converter work is the Open Vision head.

Decision (2026-11-29) for the four families:

- `dfine` / `dfine_seg` land first; `grounding_dino` (local ONNX variants)
  and `florence2_large_ft` stay on the backlog with the verified forms above.
  OpenVision was later landed through the existing AICore grounding owner;
  its current status is recorded at the top of this audit.
- `grounding_dino_api` is wired into Remote Server as one of its backends
  (API token configuration, request/response mapping, error paths).
- The upstream D-FINE ONNX (`dfine_s_obj2coco.onnx`, CVHub520 v3.0.0,
  opset 17, 10,354,403 parameters, 439 initializers) was inspected to size
  the task: inputs `images` (N, 3, 640, 640) and `orig_target_sizes`,
  outputs `labels` / `boxes` / `scores` (300 each); HGNetv2 backbone with
  learnable-abbreviated BatchNorm (ReLU → scale → bias after every
  convolution), a hybrid encoder, a 3-layer pre-LN decoder whose deformable
  cross-attention is exported as nine `GridSample` nodes (3 layers x 3),
  `LayerNormalization` x12, and the top-300 selection fused into the graph
  (`TopK` / `GatherElements`). The rfdetr sampling kernel is bound to the
  LWDETR layout, so D-FINE is its own task (graph, FGL/GOID distribution
  heads, first-party converter, catalog/digest, probe and manifest rows),
  and the sampling kernel is promoted to shared AICore code only when this
  task becomes its second consumer.

Historical backlog (2026-11-29) for `florence2_large_ft` and `open_vision`:
Florence-2 remains identified and incomplete. OpenVision was subsequently
landed through the existing AICore grounding owner; no partial port is used
as its current acceptance evidence.

- `florence2_large_ft`: upstream `florence2_large_ft.yaml` has no
  CVHub520 release asset at all; `model_path` is the HuggingFace repository
  `microsoft/Florence-2-large-ft`, loaded through `transformers`. The trigger
  is that repository (weights, tokenizer and processor configs) being reachable
  with stable digests; the work then is a DaViT encoder plus the
  encoder-decoder language head, the largest of the four converters.
- `open_vision`: upstream `open_vision.yaml` already names CVHub520 v2.5.0
  release assets (`open_vision_fsc147.pth`, `sam2.1_hiera_large.encoder.onnx`,
  `sam2.1_hiera_large.decoder.onnx`). The trigger is those three downloads
  being reachable and digest-pinned; the work then is the Open Vision head on
  the SAM2.1 encoder/decoder plus the BERT text encoder, not the SAM2.1 graph.

D-FINE landing, slice one (2026-11-29):

- `core/AICore/tools/convert_dfine_onnx_gguf.py` and `dfine_sources.json` are
  the first-party converter for the pinned `dfine_s_obj2coco.onnx` (CVHub520
  v3.0.0, SHA-256 `b0667e9e...8fa8c8`). The GGUF keeps the 439 initializers
  under verbatim `dfine.`-prefixed names, stores the 883-node topology, the
  operator table, the 80 class names of the upstream yaml, and a lowering
  contract derived from the graph (640 input, 300 queries, `reg_max` 33, 1
  encoder and 3 decoder layers, self-attention 8 heads, cross-attention 8
  heads x 3 levels x 4 points, 8,400 anchors, the upstream preprocess and the
  threshold-only postprocess).
- `core/AICore/include/aicore/dfine_capi.h` declares the public ABI (29 entry
  points, rfdetr-shaped, `aicore_dfine_detect_image` on a borrowed
  `aicore_image_view` as the only frame entry point) and
  `core/AICore/src/tasks/dfine/README.md` is the task contract (ownership,
  options, errors, timing boundaries, lowering scope, planned numeric gate).
  No build target includes the header yet, so no symbol is linked or exported.
- One correction to the upstream form recorded above (the audit task text
  also asked for NMS): the `dfine` detection service has no NMS (NMS belongs
  to `dfine_seg`), `orig_target_sizes` carries the padded canvas size and the
  `(box - pad) / ratio` mapping is service code. Measured while converting:
  the encoder is one transformer layer over 400 tokens of width 256 (D-FINE-S),
  and the integral weights are the non-uniform symmetric vector
  `-4, -2, ..., 0, ..., 2, 4`, not `0..32`.
- Evidence: the GGUF read back with 439 tensors bit-equal to the ONNX
  initializers, 883 nodes with zero op/name/input/output mismatches and 80
  class names; the digest, tensor-name-collision and class-count guards were
  each shown to refuse and write no output; the header passes
  `g++ -fsyntax-only -Wall -Wextra` and clang-format.
- Delivered 2026-11-30 (the section above records the gate numbers): the
  ggml engine, the C API closure (`capi.cpp` / `model_catalog.cpp`, 29
  exported symbols), the CMake closure, `AICORE_MODEL_DFINE = 18`, the
  catalog / `asset_digests.h` / `test_catalog_dump_urls` row, the manifest
  task/scenario/input-asset rows, the probe
  (`core/AICore/tests/dfine/probe_dfine_gate.py`) and the contract test
  (all 29 declarations referenced; `check_capi_coverage.py` still PASS at
  95%), the plugin consumer (task `dfine-detect`), and manifest scenario
  rows that PASS on cpu, cuda and vulkan. The blob-injection hook was
  deleted; the ratio=1 gate fixture needs no injection. Accuracy and
  backend claims are scoped to the pinned gate fixture against the pinned
  upstream ONNX; the speed claim awaits a comparable baseline (none exists
  for a new task).

GroundingDINO API as an upstream-shaped model (2026-11-30):

This supersedes the 2026-11-29 decision above that `grounding_dino_api`
would be wired into Remote Server; the upstream shape was chosen instead (an
independent model type in the annotation window, not a Remote Server
backend).

- Upstream form at `52017c62`:
  `anylabeling/services/auto_labeling/grounding_dino_api.py` and
  `configs/auto_labeling/grounding_dino_api.yaml`. It is a cloud task, not a
  local model: `POST {base}/v2/task/grounding_dino/detection` with the
  `Token` header and a JSON body (model, PNG data URI, text prompt,
  `targets`, box and IoU thresholds), then `GET {base}/v2/task_status/{uuid}`
  once per second at most 30 times; rectangles only. No local asset exists, so
  there is no catalog, digest, download or AICore task: the client is a
  transport in the plugin, tagged `aicore-boundary:
  remote-inference-transport`.
- Owner: `plugins/core/Standard/qAnyLabeling/{include,src}/GroundingDinoApiClient.{h,cpp}`
  is the single protocol owner (mode-to-model mapping, pre-request
  validation, polling budget, object mapping). `AnnotationWindow` reuses its
  shared widgets (text prompt, confidence, IoU, preserve-existing toggle) and
  adds only the two upstream-specific controls (`gd_select_combobox`, the
  API-token button) to the prompt row. The model is a task-only `Model` entry
  (`grounding_dino_api`, defaults 0.25 / 0.80 from the yaml), dispatched by
  `runDetection` / `startInference` to `startGroundingDinoInference`, which
  shares the remote-inference busy flag and the generation / prompt-revision
  stale checks. The token and the mode persist under
  `qAnyLabeling/groundingDinoToken` and `qAnyLabeling/groundingDinoMode`.
- Deliberate deviations from the upstream Python: upstream swallows every
  exception into an empty result; here the failure text reaches the status
  bar and the console. The `GROUNDING_DINO_API_TOKEN` environment fallback is
  not implemented; the token comes from the settings key only.
- Tests: `tests/test_grounding_dino_api.cpp` drives the client against a
  keep-alive `QTcpServer` mock (real wire bytes): model mapping, the
  detection round trip (waiting → running → success, headers, body fields,
  truncation, malformed objects), service error, poll timeout, initiate /
  poll error codes, pre-request validation sending nothing, empty success.
  13 source mutations were all killed; two survived the first round and
  exposed test gaps (a five-element bbox, an initiate error that still
  carries `task_uuid`), and the first run exposed four client defects
  (missing keys are `Undefined`, not `null`; string scores decode to 0;
  numeric categories; a dead finiteness check). In-tree
  `ctest -R "test_qanylabeling_grounding_dino_api|test_qanylabeling_remote|test_qanylabeling_plugin|test_qanylabeling_canvas"`
  is 5/5 against the plugin relinked with the change. No live call to the
  cloud service was made, so end-to-end behaviour against the vendor is not
  claimed.
- Gates (2026-11-30): `check_plugin_aicore_boundaries.py --root . --strict`
  passes; it had first refused the client `.cpp` because the
  `aicore-boundary: remote-inference-transport` tag was only in the header
  and the checker exempts `QNetworkReply` per file, so the tag now sits in
  the `.cpp` like the other transport clients. `ctest -R qanylabeling` is
  51/51 when run alone. Two timing-sensitive tests
  (`test_qanylabeling_ppocr_document`, `test_qanylabeling_wevisone_run_path`)
  failed once when the set ran next to a 32-process style check and pass in
  isolation and in the clean full run; that is contention, not a verdict on
  them under load. `check_style.py` still lists 20 files; none is new here
  and the only hunk of the one this change touches (`AnnotationWorker.h`) is
  its older include order.
- Qt5 / Qt6: `QRegularExpression` is used directly because both majors share
  the API; `QtCompat.h` pulls Widgets in and is not included by the client.

## 2026-11-29: Point Cloud io parity and the binary PLY vertex defect

Scope: the Point Cloud document I/O layer (`src/PointCloudDocument.cpp`,
`src/PointCloudCuboid.cpp`) against upstream
`anylabeling/views/labeling/pointcloud/io.py` at `52017c62` and its
`tests/test_pointcloud/test_io.py`. No AICore C ABI or UI-layout change.

Defects found while porting the upstream `test_io.py` cases. Unless it is
listed under "Open" below, each is asserted by a case of
`test_qanylabeling_pointcloud`:

- **Binary PLY vertex records were skipped.** `readPly` applied the
  "fixed-size records are skipped whole" path to every element, `vertex`
  included. Every `binary_little_endian` / `binary_big_endian` PLY whose
  vertex element has no list property (the common real-world form) loaded
  zero points and reported success. Upstream `_skip_ply_records` runs for
  the non-vertex elements only. Found by the twelve-case encoding test plus
  an ASan diagnostic binary; the earlier PLY tests only covered ASCII.
- Natural frame order: `02.bin` sorted after `2.bin` because digit runs of
  unequal length were compared by length before value. Upstream `_natural_key`
  compares `int()` values, so the order is `1.PLY, 02.bin, 2.bin, 3.pCd,
  10.bin` (ties fall back to the name).
- The label candidates of a scan inside a `velodyne` folder were reported
  with a `velodyne/../labels/...` segment; upstream `Path.parent` is
  lexical. `labelPath` now equals the real file path.
- Saving labels, the class configuration and cuboids into a missing directory
  failed; upstream `_atomic_write` creates the parent directory first.
- Hidden files were not discovered (upstream `iterdir()` lists them).
- Error text: PCD errors carried no path; an ASCII PLY vertex row with a
  wrong width now fails first with upstream's `np.loadtxt` message (`PLY
  vertex count or property count mismatch.`).

Ported upstream `test_io.py` behavior (13 new gtest cases): incomplete BIN
payloads, invalid coordinate indices (first ten), nonfinite intensity and
instance warnings, corrupt label sizes, explicit/legacy/adjacent label
candidates with velodyne, label symlinks (alias and dangling), source alias
(hard link) and count-mismatch save rejection, natural discovery, twelve
PLY encoding/intensity/face-list cases, truncated and trailing PLY data, six
invalid PLY headers and integer range errors, PLY RGB. Two test-side defects
were found by the same ASan binary and fixed: a `const auto` that deduced a
dangling `QStringBuilder` temporary (a real SIGSEGV under the release
build) and a label vector longer than the frame.

Build closure: `test_qanylabeling_pointcloud_camera`, `_dataset` and
`_dataset_importer` compile `PointCloudCuboid.cpp` without
`PointCloudDocument.cpp`; since `savePointCloudCuboids` calls
`pointCloudSameFile` they failed to link until the source was added to the
three targets (`tests/CMakeLists.txt`).

Evidence (this host, rebuilt binaries, 2026-11-29):

- `test_qanylabeling_pointcloud`: 20/20 PASS, also under an unregistered
  ASan+UBSan build of the same three sources (no sanitizer report).
- `ctest -R qanylabeling -j2`: 50/50 PASS, 167 s.
- Nine Point Cloud source comparisons against the executed upstream
  reference, all PASS: `compare_pointcloud_view_upstream` (214 cases, 1600
  camera motion commands), `camera` (8 point cases, depth color max delta
  0), `colors` (32,864 cases, 0 differing channels), `cuboid` (167 cases,
  1920 sequential edits), `mesh` (96 cases, 19,976 vertices, float32 delta
  0), `dataset` (12 checks), `render` (6 rows), `gestures` (87 rows),
  `camera_render` (15 rows). Each ran with its own probe target
  (`_camera`, `_pointcloud`, `_cuboid`, `_dataset_importer`; the three pixel
  comparisons with `_ui`) under `xvfb-run`.
- `tests/upstream_pointcloud_test_map.json`: 89 covered, 83 adapted, 192 gap,
  4 excluded (was 77 / 82 / 205 / 4). For `test_io.py`: 18 covered, 6
  adapted, 8 gap, 1 excluded. `tests/check_pointcloud_upstream_map.py`
  passes against the upstream checkout.
- `docs/en|zh_cn/point_cloud.md` now describe the natural frame order; the
  `No BIN, PLY, or PCD files found` entry without a source string was
  removed from the `zh_CN`, `ja_JP` and `ko_KR` catalogs.

Open (still gap or adapted, not claimed):

- Upstream `_check_unchanged` (source, label or file replaced during read:
  three tests), the atomic save and fsync failure injections (two), the
  label permission failure, and `test_pcd_labels_use_header_point_count`.
- `label_candidates` is not exposed, so the candidate list itself is only
  asserted through `labelPath` (four adapted rows).
- Not asserted by a test yet (code review only): the discovery of hidden
  files, the parent-directory creation of the class-configuration and
  cuboid saves (the label save is asserted), and the `path: ` prefix of the
  class-configuration errors (`test_invalid_class_entries_report_path` stays
  a gap).
- The fixtures are synthetic. No real LiDAR sequence was loaded after the
  binary PLY fix; the upstream reference execution is the parity evidence.

## 2026-11-29: Point Cloud io stage one - read consistency, atomic save, class configuration

Scope: the eight `test_io.py` rows that the previous section left as gaps,
against upstream `anylabeling/views/labeling/pointcloud/io.py` at `52017c62`
(`_check_unchanged`, `_path_present`, `save_labels`, `_atomic_write`,
`load_classes`, `_validate_classes`). Production change is confined to
`src/PointCloudDocument.cpp`; no AICore C ABI or UI-layout change.

Defects found while porting the eight cases. Each is asserted by a case of
`test_qanylabeling_pointcloud` (five new cases, 25 in total):

- **A file that changed during the read was accepted.** A point cloud or label
  file appended to or replaced while it was read loaded silently, with points
  and labels from two different versions of the data. `loadPointCloudFrame`
  now takes a path `stat` and a handle `fstat` signature
  (device, inode, size, mtime, ctime) when each file is opened and compares
  both again after the points and after the labels; a difference rejects the
  frame with `file changed during loading; retry loading.`
  (`SourceChangedDuringReadIsRejected`)
- **An unreadable label was loaded as "no labels".** The label candidate
  check used `QFileInfo::exists`, which is also false for a directory or file
  the process cannot stat, so a permission failure on the `labels` directory
  or on a label file loaded the frame without its labels; the next save would
  then overwrite labels the user never saw. The presence check is a three-way
  `stat` result now: present, missing, or an error that names the label path
  and the OS reason. (`LabelPermissionFailureIsNotTreatedAsMissing`)
- **Labels were saved with the in-memory point count.** A source file that
  shrank, grew or was removed after the frame was loaded still accepted the
  old label vector, which left a label file that no longer matched its point
  cloud. `savePointCloudLabels` re-reads the source header (BIN size, PLY
  `vertex` count, PCD `POINTS`) as upstream does and rejects a mismatch with
  `N labels do not match M points.` (`SavedLabelCountComesFromTheSourceHeader`)
- **A class ID written as a non-integer literal was accepted.** QJson stores
  every number as a double, and the literal check was not anchored, so
  `"id": 0.0`, `1e2` and `1.5` passed the "IDs must be integers." rule (the
  pattern matched the trailing `0`). The literal is now matched with an
  anchored pattern. (`InvalidClassEntriesReportPath`)
- **A class configuration could leave a partial result.** When the requested
  task section was valid and another section of the same file was not, the
  load reported a failure but left the classes filled in; a failed load now
  returns no classes. The other section is validated in the same pass, the
  error order and texts follow `_validate_classes`, and every message is
  prefixed with the configuration path. Two extra local rejections that
  upstream does not have were removed: a duplicate detection class name is
  accepted (only the ID must be unique), and saving a configuration with
  duplicate class names is allowed.

Behavior verified without a production change:

- Atomic save: the save goes through `QSaveFile`; `strace` of a commit on this
  host shows `openat(O_TMPFILE)` → `fdatasync` → `linkat`, which is the
  upstream `_atomic_write` sequence (temporary file, `os.fsync`, `os.replace`).
  A target that is a directory and a read-only directory both fail the save,
  leave the previous label bytes complete and keep the document dirty
  (`AtomicSaveFailureKeepsTargetAndDirtyState`).

Adapted, not claimed as a one-to-one port:

- `test_load_with_different_path_and_handle_ctime` monkey-patches `os.fstat`
  and `os.stat` in Python. There is no such seam in the C++ loader, so the
  handle signature is exercised by the append branch and the path signature by
  the rename branch of `SourceChangedDuringReadIsRejected`; the ctime field on
  its own is not isolated.
- `test_atomic_fsync_failure_leaves_existing_target_complete` patches
  `os.fsync` to fail. The fsync failure cannot be injected into `QSaveFile`;
  the read-only directory case (temporary file cannot be created) is the
  closest equivalent and is what the row records.
- The replace branch is skipped on Windows, where an open file cannot be
  replaced (`#ifdef Q_OS_WIN`); the permission case is skipped as root, which
  bypasses mode bits.

Two of the three failures of the first test run were test defects, not
implementation defects: a "chmod 000" on the scan directory made the point
cloud `stat` fail first (the correct behavior, wrong case), and the source
file replaced after the read was expected to fail the next load, which is
only true for an appended file. The third failure was the unanchored ID
pattern above.

Evidence (this host, rebuilt binaries, 2026-11-29):

- `test_qanylabeling_pointcloud`: 25/25 PASS, also under ASan+UBSan+
  LeakSanitizer (no report).
- The five other targets that compile `PointCloudDocument.cpp` were rebuilt
  and pass: `_camera` 8/8, `_cuboid` 2/2, `_dataset` 1/1,
  `_dataset_importer` 1/1, `_ui` 9/9.
- `ctest -R qanylabeling -j4`: 50/50 PASS, 158 s.
- `tests/upstream_pointcloud_test_map.json`: 95 covered, 85 adapted, 184 gap,
  4 excluded (was 89 / 83 / 192 / 4). For `test_io.py`: 24 covered, 8 adapted,
  0 gap, 1 excluded. `tests/check_pointcloud_upstream_map.py` passes against
  the upstream checkout.

This closes the first "Open" bullet of the previous section and the
`path: ` prefix item of its third bullet. Still open from that section: the
`label_candidates` list (four adapted rows), the untested discovery of hidden
files and the parent-directory creation of the class-configuration and cuboid
saves, and the synthetic fixtures. The 184 remaining gap rows are the rest of
the upstream suite (cuboids 20, autosave 16, selection 14, task dialog 13,
  dialog 12, viewport 11, controls 10, integration 10, workspace controls 10,
  camera controls 8, display updates 8, ui details 8, cuboid interaction 8,
  model 7, detection panel 6, perspective 4, export 4, navigation 3,
  import 3, export dialog 3, camera 2, dialog review 2, import dialog 1,
  multicamera 1); they are
  the backlog of stage two, not a parity claim.

## 2026-11-29: Point Cloud stage two, model cluster - instance identity and single-edit merge

Scope: the seven gap rows of `tests/test_pointcloud/test_model.py`, against
upstream `anylabeling/views/labeling/pointcloud/model.py` (`_validate_id`,
`_key`, `_commit`, `_allocate_instance`, `assign_semantic`, `create_instance`,
`add_to_instance`, `split_instance`, `merge_instances`, `delete_instance`)
and the merge and delete handlers of `widgets/pointcloud_dialog.py`. Production
change: `src/PointCloudDocument.cpp`, `include/PointCloudDocument.h` and the
two handlers in `src/PointCloudWindow.cpp`. No AICore C ABI or UI-layout
change.

Defects found while porting the cases, each asserted by a case of
`test_qanylabeling_pointcloud` (six new cases, 31 in total). Three of them
failed on the previous implementation first:

- **Adding points to an instance that does not exist created it.** `operate()`
  only checked the class, so "add to instance" on an ID that had no points
  left, or that belonged to another class, labelled the points with that ID
  and recorded an undo step; upstream `_key` rejects it with `The selected
  instance no longer exists.` (`InvalidInstanceOperationsAreAtomic`)
- **An instance of the unlabeled class could not be removed or deleted.** The
  loader reports a label with class 0 and a nonzero instance ID as a warning
  and upstream keeps it until an explicit edit, but every instance operation
  except a class assignment refused class 0, so the only way to clear it was to
  assign a class. Instance operations now require an existing instance ID
  only; the class restriction stays where upstream has it (create).
  (`SpecialZeroSemanticInstanceIsPreservedUntilExplicitEdit`)
- **Error texts and atomicity differed from upstream.** The rejection messages
  were not the upstream ones, the exhaustion of the 16-bit instance range was
  not reported, a merge was applied as one edit per source instance (one
  undo step each, and a partial result when a later source was invalid), and
  an out-of-range index reported a different text. `deleteInstance` and
  `mergeInstances` are document edits now: they validate every instance first
  and change all points in one undo step, with the upstream messages.
  (`IdExhaustionAndMaximumIdNeverWrapAround`, `MergeAndDeleteAreSingleUndoSteps`)

The same `_commit` path now backs every edit: a point that already carries the
value is skipped (duplicate indices included), a new edit clears the redo
stack and trims the undo stack. The dirty flag is recomputed from the labels
after the edit.

Window handlers aligned with `pointcloud_dialog.py`, compiled into the plugin
but **not asserted by a UI test** (the dialog handlers are private slots; the
remaining dialog gap rows are their backlog):

- Merge rejects the whole request through the status bar when any selected
  instance is locked, before a point changes; the confirmation counts the
  points of the source instances only, as upstream does (the previous count
  included the retained target); an open polygon is cancelled and the merge is
  one document call.
- Delete uses `deleteInstance`, so a failed delete reports the document error
  instead of staying silent.

Rows recorded as excluded or adapted, not claimed as a one-to-one port:

- `test_invalid_labels_never_silently_wrap`: the labels are a
  `QVector<quint32>`, so the negative, overflowing, float and two-dimensional
  inputs of the upstream parametrization cannot be stored. The count rule of
  upstream `Frame.__post_init__` holds because the loader is the only producer
  of a frame and sizes the labels to the points; the view has one unguarded
  `labels[i]` read (creation preview) that relies on this invariant.
- `test_edit_revisions_...` and `test_cached_counts_...`: there is no revision
  counter and no cached counts. The view borrows the frame and the window
  recounts on every refresh, which is what the upstream cache is invalidated
  for.
- The history limit is fixed to the upstream default of 50, so the dirty
  test uses 70 edits instead of 26.
- A repeated class-0 assignment yields no edit like upstream, but the C++ API
  reports success instead of a change count.

Evidence (this host, rebuilt binaries, 2026-11-29):

- Before the change, on the previous implementation: 3 of the 5 new cases
  that existed in that run failed
  (`InvalidInstanceOperationsAreAtomic`,
  `SpecialZeroSemanticInstanceIsPreservedUntilExplicitEdit`,
  `IdExhaustionAndMaximumIdNeverWrapAround`); the add operation returned
  `true` and changed the labels and the dirty state.
- `test_qanylabeling_pointcloud`: 31/31 PASS, also under ASan+UBSan+
  LeakSanitizer (no report).
- The five other targets that compile `PointCloudDocument.cpp` and the plugin
  were rebuilt and pass: `_camera` 8/8, `_cuboid` 2/2, `_dataset` 1/1,
  `_dataset_importer` 1/1, `_ui` 9/9.
- `ctest -R qanylabeling`: 50/50 PASS, 192 s.
- `tests/upstream_pointcloud_test_map.json`: 97 covered, 87 adapted, 177 gap,
  7 excluded (was 95 / 85 / 184 / 4). For `test_model.py`: 5 covered,
  6 adapted, 0 gap, 5 excluded. `tests/check_pointcloud_upstream_map.py`
  passes against the upstream checkout.

Two new status-bar strings of the merge and delete handlers are not yet in the
`.ts` catalogs; the catalogs are updated once at the end of stage two.

## 2026-11-29: Point Cloud stage two, export cluster - source protection

Scope: the four gap rows of `tests/test_pointcloud/test_export.py`, against
upstream `anylabeling/views/labeling/pointcloud/export.py` (`_export_entries`,
`export_frame_names`, the three formats) and `io.py` (`cuboid_source_path`).
Production change: `src/PointCloudDatasetExporter.cpp` only. No AICore C ABI or
UI-layout change.

Defects found while porting the cases, asserted by
`test_qanylabeling_pointcloud_dataset:PointCloudDatasetExporter.DuplicateNamesStayUniqueAndSourcesAreProtected`.
Both failed on the previous implementation first:

- **A hard link of a frame was accepted as the export destination.** The source
  protection compared absolute paths only. The export did not modify the
  frame (the atomic rename replaces the linked directory entry), but upstream
  refuses the export through `samefile()`. The protection now uses
  `pointCloudSameFile`: an equal absolute path, a symbolic link, or a hard
  link of a frame, its label file, or its cuboid file is refused with the
  upstream message.
- **A symbolic link to a frame was refused with the wrong message.** The
  early "regular file" check ran before the source protection, so the user
  got a destination error for what is an attempt to overwrite a frame. The
  check moved into `writeZipArchive`, after the source protection.

Difference kept on purpose, recorded in the map: a symbolic link to a file
that is not a source is refused as well, where upstream replaces the link
itself. A probe on this host (`QSaveFile` with the direct write fallback
disabled) showed that the commit writes through the link into the linked
file, so allowing the link would overwrite its target.

Two behaviours were already correct and only unasserted, both on the previous
implementation:

- The cuboids of a frame come from memory. A frame whose in-memory cuboids are
  empty exports no annotation although its cuboid file still holds a box on
  disk, in all three formats (`CurrentCuboidsComeFromMemoryNotFromDisk`).
- A class the configuration does not list exports under `Class {id}`
  (`UnknownClassesGetDefaultNames`). The loader half of the upstream case,
  `cuboid_source_path` falling back from the label to the source and to a
  saved preferred path, is asserted by
  `test_qanylabeling_pointcloud:PointCloudDocumentTest.CuboidPathFollowsTheLabelThenTheSource`.

Differences that keep two rows adapted rather than covered:

- The exporter receives the cuboids in memory and never reads a cuboid file.
  A corrupt cuboid file is refused by `loadPointCloudFrame`, which the window
  calls for the other frames before the export starts; the case asserts the
  loader error (matching upstream on `cuboids`) and that no archive exists
  (`InvalidCuboidCreatesNoArchive`). An invalid in-memory cuboid is rejected
  before the archive is created.
- Same file names get distinct item IDs as upstream. The KITTI item of the
  first frame, the class order (by ID) and the image and calibration export
  of upstream are not changed by this cluster.

Test-side corrections made during the port, before any case was trusted: the
archive reader used for the assertions read the local header name and extra
lengths at the wrong offsets, the dataset fixture derived the cuboid file name
by truncating the frame path, and a `savePointCloudCuboids` call had its
source and box arguments swapped. Each produced failures that were not
product defects.

Evidence (this host, rebuilt binaries, 2026-11-29):

- Before the change, on the previous implementation: 4 of the 5 cases passed;
  `DuplicateNamesStayUniqueAndSourcesAreProtected` failed twice (wrong message
  for a link to a frame, export accepted on a hard link of a frame).
- `test_qanylabeling_pointcloud`: 32/32 PASS. The three test targets that
  compile the exporter were rebuilt with it and pass: `_dataset` 5/5,
  `_dataset_importer` 1/1, `_ui` 9/9, as was the plugin. `_camera` 8/8 and
  `_cuboid` 2/2 do not compile it and pass unchanged.
- `test_qanylabeling_pointcloud_dataset` under ASan+UBSan+LeakSanitizer
  (built from the four sources in `/tmp`): 5/5 PASS, no report.
- `ctest -R qanylabeling`: 50/50 PASS, 156 s, run after the exporter change.
  One assertion of `InvalidCuboidCreatesNoArchive` was tightened afterwards to
  the upstream error match; the rebuilt target passes 5/5 and its ctest case
  passes again.
- `tests/upstream_pointcloud_test_map.json`: 99 covered, 89 adapted, 173 gap,
  7 excluded (was 97 / 87 / 177 / 7). For `test_export.py`: 3 covered,
  4 adapted, 0 gap. `tests/check_pointcloud_upstream_map.py` passes against
  the upstream checkout.

## 2026-11-29: Point Cloud stage two, export dialog cluster - path validation and retry

Scope: the three gap rows of `tests/test_pointcloud/test_export_dialog.py`,
against upstream `anylabeling/views/labeling/pointcloud/export_dialog.py`
(`PointCloudExportDialog.accept`, `_finished`). Production change:
`src/PointCloudWindow.cpp` (`datasetDialog`), `src/PointCloudCamera.cpp` and
`include/PointCloudCamera.h` (one helper promoted, see below). No AICore C ABI
or layout change.

Defects found while porting the cases, asserted by
`test_qanylabeling_pointcloud_ui:PointCloudWorkspaceTest`. Both failed on the
previous implementation first:

- **The export path was not validated by the dialog.** Any text was accepted
  and the dialog closed; a path without the `.zip` suffix, a path in a missing
  directory or a directory itself failed afterwards inside the exporter, away
  from the dialog. Upstream refuses such paths in `accept()` with the warning
  "Choose a ZIP file in an existing directory." and keeps the dialog open. The
  local accept path now completes a missing `.zip` suffix, refuses the three
  invalid forms with the same warning and keeps the dialog open, and asks
  before replacing an existing archive (`InvalidExportPathKeepsTheDialogOpen`).
- **A failed export could not be retried.** The dialog was already closed when
  the exporter reported the error. A failed export now reports the error and
  returns to the dialog, as upstream `_finished` does; the user can correct the
  path or cancel (`FailedExportAllowsRetry`).

One reuse instead of a new helper: upstream applies `Path.expanduser()` to the
path. `PointCloudCamera.cpp` already had that behaviour as a file-local
`expandUser` for the camera source. The same function was promoted to the
public `expandUserPath` and the dialog calls it; no second implementation was
added. `test_qanylabeling_pointcloud_camera:PointCloudPath.ExpandUserNamesTheHomeDirectory`
asserts it.

Differences that keep one row adapted rather than covered:

- `test_cancel_waits_for_worker_and_does_not_accept`: there is no worker
  thread. The export runs inside a progress dialog, so the ignored close and
  the disabled cancel button of the upstream dialog have no counterpart. The
  case asserts what upstream asserts about the result: a cancelled export
  leaves no archive and reports neither success nor an error
  (`CancelledExportCreatesNoArchiveAndReportsNothing`).
- The retry half of `test_invalid_path_and_worker_error_allow_retry` is
  asserted with a real read failure of the source frame instead of the patched
  `OSError` of the upstream case.

Test-side correction made during the port, before the cases were trusted: the
first driver clicked OK and closed the expected warning box from one timer,
and the test hung. A probe (`/tmp/pc_s2/same_timer_probe.cpp`) showed that a
`QTimer` does not fire again while its own timeout handler is on the stack, so
the nested loop of the warning box never saw the close click. The driver now
uses a second timer for the warning box. The hang was in the test driver, not
in the product code.

Evidence (this host, rebuilt binaries, 2026-11-29):

- Before the change, on the previous implementation: 2 of the 4 cases passed;
  `InvalidExportPathKeepsTheDialogOpen` and `FailedExportAllowsRetry` failed.
- `test_qanylabeling_pointcloud_ui`: 13/13 PASS (was 9).
  `test_qanylabeling_pointcloud_camera`: 9/9 PASS (one new case).
  The plugin was rebuilt with them. `_pointcloud` 32/32, `_cuboid` 2/2,
  `_dataset` 5/5 and `_dataset_importer` 1/1 do not compile the two files and
  pass unchanged.
- The UI target under ASan+UBSan+LeakSanitizer (built from its 12 sources in
  `/tmp`): 13/13 PASS, no AddressSanitizer or UBSan report. LeakSanitizer
  reports 2194 bytes in 33 allocations, the identical count with the four new
  cases removed (9 cases) and 368 bytes in 7 allocations with no case at all;
  the stacks are in the Qt offscreen platform plugin, fontconfig and
  `QOpenGLWidget` teardown. This is older than this cluster and is not fixed
  here.
- `ctest -R qanylabeling`: 50/50 PASS, 191 s. A first run was 49/50 with
  `test_qanylabeling_wevisone_run_path` failing on "requested backend is
  enumerated". That failure is an environment fact of the calling shell, not
  a product regression: `libggml-cuda.so` needs `cudaLaunchKernelExC`, which
  only the 11.8 runtime exports, and the calling shell had an `LD_LIBRARY_PATH`
  without `/usr/local/cuda/lib64`, so the loader took the 11.1 runtime from the
  `ldconfig` cache (`dlopen` probe: "undefined symbol: cudaLaunchKernelExC,
  version libcudart.so.11.0"; the same probe succeeds with the 11.8 directory
  first, and `aicore_device_count` goes from 3 to 4). ctest prepends to the
  inherited `LD_LIBRARY_PATH` instead of replacing it, so this test's result
  follows the caller's environment. The 50/50 run restores that directory for
  the ctest command only; no system setting was changed.
- `tests/upstream_pointcloud_test_map.json`: 101 covered, 90 adapted, 170 gap,
  7 excluded (was 99 / 89 / 173 / 7). For `test_export_dialog.py`: 2 covered,
  2 adapted, 0 gap. `tests/check_pointcloud_upstream_map.py` passes against
  the upstream checkout.
- The two new translatable strings of the dialog wait for the `lupdate` pass
  at the end of stage two.

## 2026-11-29: Point Cloud stage two, cuboid data cluster - destination, instance box

Scope: five gap rows of `tests/test_pointcloud/test_cuboids.py`, against
upstream `anylabeling/views/labeling/widgets/pointcloud_dialog.py`
(`_confirm_cuboid_output`, `_save_cuboids`, `_refresh`) and
`anylabeling/views/labeling/widgets/pointcloud/detection.py`
(`from_instance`, `instance_action`). Production change: `src/PointCloudWindow.cpp`
(`saveAnnotations`, `refresh`, `refreshCuboids`, `setupCuboids`, the new
`currentInstanceKey` and `createCuboidFromInstance`), `include/PointCloudWindow.h`,
`include/PointCloudCuboid.h` and `src/PointCloudCuboid.cpp` (the file-local
minimum size became the public `kCuboidMinimumSize`, which the new box uses).
No AICore C ABI or layout change.

What the port found:

- **A failed cuboid save did not name its destination.** The warning held the
  bare error of the file. Upstream `_save_cuboids` reports "Could not save
  cuboids to {path}: {error}". The warning now carries the destination
  (`SaveFailureRetainsCuboidDirtyState`). The rest of that case already held:
  a failed write keeps the dirty state and the previous cuboid file.
- **"Create box from current instance" was missing.** Upstream `from_instance`
  makes an axis-aligned box of the class of the current instance around its
  points, with the upstream minimum side of 0.01. The plugin now has the same
  action, the same minimum and the same focus on the new box. Two differences
  from upstream are deliberate and keep the row adapted: upstream creates
  `instance_action` but never adds it to any widget, so a user cannot reach it
  there; the plugin adds it to the context menu of the object list, enabled
  while the current instance exists. And the plugin rebuilds the instance list
  in both tasks, as upstream `_refresh` does, because the action reads the
  selection of that list (`CreateBoxFromInstancePreservesLabels`).
- The confirmation before a cuboid file that appeared since the load, and the
  cuboid path of the output folder, were already right and only lacked an
  assertion. The old note of the two path rows ("no output-directory session in
  the plugin window") was wrong: the frame loader has taken an output label
  path since the io work.

The four new cases were not run on the previous binaries. They cannot have
passed there: the action did not exist, so `findChild` returned null, and the
warning of a failed save had no path to find.

Evidence (this host, rebuilt binaries, 2026-11-29):

- `test_qanylabeling_pointcloud`: 33/33 PASS (one new case,
  `DestinationCuboidsOverrideUnreadableSource`).
  `test_qanylabeling_pointcloud_ui`: 16/16 PASS (three new cases).
  `_pointcloud_cuboid` 2/2, `_pointcloud_dataset` 5/5 and `_pointcloud_dataset_importer`
  1/1 compile `PointCloudCuboid.cpp` too and pass; `_pointcloud_camera` 9/9
  passes. The plugin was rebuilt with them.
- `SaveFailureRetainsCuboidDirtyState` fails the write with a read-only output
  folder instead of the patched `OSError` of upstream. The case skips, and says
  so, where folder permissions are not enforced; it ran, not skipped, here.
- ASan+UBSan+LeakSanitizer: `_pointcloud_ui` 16/16, `_pointcloud` 33/33, no
  AddressSanitizer or UBSan report. LeakSanitizer reports 2194 bytes in 33
  allocations for the UI binary, the identical count of the previous cluster.
- `ctest -R qanylabeling`: 50/50 PASS, 197 s, with `/usr/local/cuda/lib64`
  prepended for the ctest command as explained above.
- `tests/upstream_pointcloud_test_map.json`: 104 covered, 92 adapted, 165 gap,
  7 excluded (was 101 / 90 / 170 / 7). For `test_cuboids.py`: 3 covered, 2
  adapted, 15 gap. `tests/check_pointcloud_upstream_map.py` passes against the
  upstream checkout.
- The two new translatable strings wait for the `lupdate` pass at the end of
  stage two. No user document lists the commands of the object list.

## 2026-11-29: Point Cloud gap triage for the remaining rows

The gap rows were triaged by assertion surface (the keyword dump of every
upstream test body joined with the map): of the 165 gap rows the join
resolves, 133 are pure logic (no `QTest`, no wait, no pixel read), 21 drive
widgets, 8 read a framebuffer or pixel, and 3 are timing. The 19 unresolved
rows are class-prefixed names the dump stores differently. Consequence for
the disposition rule: the 133 pure-logic rows are portable behaviour
assertions and must be ported, not marked "upstream Qt Widgets specific /
not applicable". That label is reserved for rows that assert an
implementation fact of the upstream widget tree with no plugin counterpart
(the theme colour of one icon, the Windows shell icon lookup of the file
choosers, an icon being visually distinct); the candidates are
`test_upload_icon_uses_one_theme_color`,
`test_file_and_folder_choosers_use_qt_without_shell_icon_lookup` and
`test_draw_cuboid_icon_is_distinct_from_view_icons`, each to be judged when
its cluster is ported. The next clusters by portable mass are
`test_selection.py` (14), `test_cuboids.py` (15), `test_dialog.py` (12),
`test_integration.py` (10) and `test_task_dialog.py` (10, owned by the
concurrent window rewrite). The map and the plugin point-cloud test sources
were being rewritten by the concurrent session while this was written, so
no row was changed here; the triage is the input for the next stage.

## 2026-11-30: Point Cloud stage two, cuboid zoom, gesture and side-view cluster

Scope: 16 rows of `tests/test_pointcloud/test_cuboids.py`: the three zoom-limit
rows (two open, one adapted) and the thirteen gesture and side-view rows,
against upstream
`anylabeling/views/labeling/pointcloud/cuboid_viewport.py` and
`anylabeling/views/labeling/pointcloud/viewport.py`. Production change:
`include/PointCloudView.h` (new; the perspective view is its own class and is
no longer declared inside `PointCloudWindow.h`), `include/PointCloudWindow.h`,
`src/PointCloudWindow.cpp`, `include/PointCloudCuboidView.h` and
`src/PointCloudCuboidView.cpp`. No AICore C ABI or layout change. This cluster
adds no translatable string.

What the port found:

- **The zoom limits were private numbers.** Upstream `_scale_limits` is one
  contract for the loaded cloud, the cuboid focus and the wheel. The plugin had
  the same clamp spelled separately in each path. They now share the named
  `PointCloudViewTransform::perspectiveMinimumScale` /
  `perspectiveMaximumScale` and the `minimumScale` / `maximumScale` of the
  orthographic view, and the three rows are covered.
- **A main-view drag lost its last segment.** Upstream `viewport.py` applies the
  motion up to the releasing position. The plugin applied the motion only in
  `mouseMoveEvent`, so a quick drag that released at a new position stopped
  short of it. The release now carries the remaining motion.
- **Any released button ended a navigation drag, and a second pressed button
  restarted it.** Upstream tracks the button that started the drag. The plugin
  now ends the drag only when that button is released, and ignores other
  buttons while it is active.
- **Selecting another box, or clearing the selection, jumped the side views.**
  Upstream animates the focus of the side views from the camera they have when
  the selection changes. The plugin moved them at once, and a cleared selection
  moved them to the origin. The side views now animate from their current
  camera, and keep it when the selection is cleared.
- **The side views did not follow an edited box.** After a commit the edited box
  was off the center of the side views until the next selection. The commit now
  centers each side view on the box, as upstream does.
- **Cancelling a side-view edit left the view rotated.** Escape restores the
  side view to the box of the document: origin, orientation and the projected
  cloud return to what they were before the gesture.

Two rows are adapted, not covered. `test_three_view_toggle_stays_at_toolbar_right`
asserts a placement in the upstream scrollable view toolbar; the plugin has an
overlay toolbar row and no such toolbar, so only the show and hide behaviour is
asserted (`CuboidEditingPreviewUndoCreationAndLoadCancellation`).
`test_segmentation_filters_do_not_hide_detection_points` unchecks a class in
the segmentation task; the plugin keeps one class list for both tasks, so the
case checks the filtered count on the segmentation task, the unfiltered count
on the detection task, and the restored filter after switching back
(`SegmentationFiltersDoNotHideDetectionPoints`).

The twelve new cases were not run on the previous binaries. Most of them
cannot have passed there: the side views jumped instead of animating, a
released drag stopped short, and the edit did not center the side views.

Defects found in the new cases while they were written, all in the cases and
not in the product: a `QTest`-style filter without the leading `*` ran one case
instead of twelve; the side views are named `CuboidView_0_1`, `CuboidView_0_2`
and `CuboidView_1_2`, not the names first assumed; the Undo and Redo actions
carry an icon name and no object name, so they are triggered by text; the
fixture decodes a 4-byte float before it widens it to the double of the vector.

Evidence (this host, rebuilt binaries, 2026-11-30):

- `test_qanylabeling_pointcloud_ui`: 29 PASS, 1 skipped
  (`NativeFixtureAndCompositedScreenshotRetainProjectedGeometry`, skipped as
  before), 30 tests in total, 12 new. `test_qanylabeling_pointcloud` 33/33,
  `_pointcloud_camera` 10/10 (one new case), `_pointcloud_cuboid` 2/2,
  `_pointcloud_dataset` 5/5 and `_pointcloud_dataset_importer` 1/1 pass. The
  plugin was rebuilt with them.
- ASan+UBSan+LeakSanitizer: `_pointcloud_ui` 29/29, no AddressSanitizer or
  UBSan report. LeakSanitizer reports 2194 bytes in 33 allocations, the
  identical count of the previous clusters, all in fontconfig and Qt frames.
- `ctest -R qanylabeling`: 50/51 PASS. The one failure is
  `test_qanylabeling_loma_bridge`, an image-matching inference test that is not
  part of the Point Cloud work (`LoMa bridge failed: finished=1 success=0
  matches=0`); it was neither changed nor investigated here.
- `tests/upstream_pointcloud_test_map.json`: 118 covered, 93 adapted, 150 gap,
  7 excluded (was 104 / 92 / 165 / 7 at the commit). For `test_cuboids.py`:
  57 rows, 33 covered, 24 adapted, 0 open.
  `tests/check_pointcloud_upstream_map.py` passes against the upstream checkout
  at `52017c62`.

## 2026-11-30: Point Cloud stage two, autosave cluster

Scope: the 16 open rows of `tests/test_pointcloud/test_autosave.py`, against
upstream `anylabeling/views/labeling/pointcloud/window.py` (`_autosave`,
`_leave_decision`, `_confirm`, `save_work`, `_save_labels`, `_request_frame`)
and `frame_loader.py`. Production change: `core/include/QtCompat.h`,
`src/PointCloudDocument.cpp`, `src/PointCloudWindow.cpp`. Test change:
`tests/test_pointcloud_ui.cpp` (14 new `PointCloudAutosaveTest` cases). No
AICore C ABI or layout change. Four translatable strings were added by the
product code of this cluster (`Change output directory`, `Point Cloud`,
`Replace the existing label file at %1?`, `Could not save labels to %1: %2`);
they wait for the `lupdate` pass at the end of stage two, as the previous
clusters did.

What the port found:

- **`qtCompatFileDialogSelectAndAccept` hung on Qt 5.** The helper had a
  `QT_VERSION` branch: Qt 6 waited for `selectedFiles()` to match the requested
  path, Qt 5 called `accept()` at once on the assumption that `selectFile()`
  takes effect synchronously. Measured on Qt 5.15 with
  `QFileDialog::getExistingDirectory` (file mode `DirectoryOnly`): the first
  timer tick after `selectFile()` reports `selectedFiles().size() == 0` and
  `accept()` returns without closing the dialog, because the directory's
  `QFileSystemModel` has not loaded and the root index is still invalid; the
  next tick reports the requested directory. The Qt 5 branch therefore left
  the modal loop running forever. Both majors now share the one
  wait-for-the-selection path, and the version branch is deleted — the
  asynchronous directory model is a fact of both majors, not a Qt 6 change.
- **An output-directory fallback never read the source labels.**
  `PointCloudDocument` computed the fallback read path correctly but then
  gated the read on `loaded.labelExists`, which the same fallback had just set
  to false. A frame bound to an absent output label loaded an all-zero label
  vector instead of the source labels. The read now follows `readPresent`;
  `labelExists` keeps its single meaning, the existence of the bound target.
  Upstream separates the two facts the same way (`read_path` versus
  `label_exists`).
- **`openFile` lost the requested row.** The staged refactor of `openFile`
  replaced `loadFrame(frames, row)` with a lambda that always loaded index 0,
  so opening a specific file of a sequence kept the first frame. The lambda
  takes the index again. This was a regression of the refactor, not of the
  autosave work; the cuboid case
  `NewlyAppearedCuboidOutputIsNotOverwrittenWithoutConfirmation` found it.

Two corrections belong to the cases, not to the product. Upstream's fixture
replaces `window._error` with a list append, so a report (`_error`, one Ok
button) and a question (`_confirm`, `Ok|Cancel`) or a leave decision
(`Save|Discard|Cancel`) are three separate channels; the modal driver now
records single-Ok boxes as warnings and every decision box as a confirmation.
With that separation the failed-autosave oracle is three reports for `Save`
and two for `Cancel`/`Discard`: the periodic save fails, the pre-leave
`_autosave()` inside `_leave_decision` fails again, and `Save` retries once
more. The previous oracle counted decision boxes as reports and missed the
pre-leave attempt.

The two class-config-only rows stay `gap` with a reason instead of a bare
"not ported": the plugin window has no class-only dirty state, class
definitions are loaded from an explicit file and are not autosaved, so neither
a class-only autosave nor a partial autosave that leaves a failed class write
dirty can occur.

Evidence (this host, rebuilt binaries, 2026-11-30):

- `cmake --build build_app -j8`: full tree rebuilt, no `error:` line in the
  log.
- `test_qanylabeling_pointcloud_ui` (Release, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`): 44 tests, 43 PASS, 1 skipped
  (`NativeFixtureAndCompositedScreenshotRetainProjectedGeometry`, which needs
  the optional `--screenshot`/`--fixture` evidence), 0 failed, exit 0. The 14
  new `PointCloudAutosaveTest` cases all pass; no case hangs.
- ASan+UBSan+LeakSanitizer (the same 15 translation units and link closure
  rebuilt with `-O1 -g -fsanitize=address,undefined
  -fno-omit-frame-pointer`): 44 tests, 43 PASS, 1 skipped, 0 failed. No
  AddressSanitizer report and no UBSan `runtime error`. LeakSanitizer reports
  82286 bytes in 2283 allocations; all eleven stacks terminate inside
  `libfontconfig` and `libglib` and no plugin, Qt or test frame appears in any
  of them.
- `ctest --test-dir build_app -R qanylabeling --output-on-failure`: 51/51
  PASS, 0 failed (351 s). The `test_qanylabeling_loma_bridge` failure recorded
  by the previous cluster does not reproduce on the rebuilt tree.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 132 covered, 93
  adapted, 136 gap, 7 excluded (was 118 / 93 / 150 / 7). For
  `test_autosave.py`: 17 rows, 15 covered, 2 gap, 0 adapted.
  `tests/check_pointcloud_upstream_map.py --upstream <checkout at 52017c62>`
  exits 0.

## 2026-11-30: Point Cloud stage two, selection cluster

Scope: the 14 open rows of `tests/test_pointcloud/test_selection.py`, against
upstream `anylabeling/views/labeling/pointcloud/selection.py`
(`SelectionSnapshot.create`, `select_brush`, `select_polygon`,
`validate_polygon`). Production change: `include/PointCloudView.h` — the
polygon contour now uses the upstream `validate_polygon` reasons
(`pointCloudPolygonError`) and the upstream even-odd-plus-boundary containment
(`pointCloudPolygonContains`) instead of `QPolygonF::containsPoint`, whose
boundary behaviour is unspecified; `finishPolygon` reports the reason and
keeps an invalid contour active. Test change: `tests/test_pointcloud_ui.cpp`
(11 new `PointCloudSelectionTest` cases). No AICore C ABI or layout change.
Five translatable strings were added by the polygon validation; they wait for
the `lupdate` pass at the end of stage two, as the previous clusters did.

How the port expresses the upstream fixture: upstream builds a
`SelectionSnapshot` from explicit screen positions, depths and a visibility
mask. The plugin owns no such value type — `PointCloudView::select` derives
the projection from world points through the live camera and reads surface
owners from a real GL render. The fixture therefore inverts the perspective
top-view camera to place a point on a chosen pixel center at a chosen height,
asserts the measured pixel, and drives the real brush and polygon gestures.
No snapshot type, cache switch or test-only API was added.

What the port found:

- **A redundant cache guard was rejected by A/B.** The first attempt added
  `m_projectionValid = false` to `rebuildVisibleIndices`, on the assumption
  that a filter change could leave the projection cache keyed only by camera,
  size and point size. Removing that line again and rebuilding kept
  `VisibilityChangeInvalidatesTheProjection` green: `upload()` already
  invalidates the cache and `setVisibility` sets `m_upload`, so both the
  surface and the through path rebuild before querying. The added line was
  deleted; the case stays as coverage of the filter-change path.
- **Three upstream assertions depend on a fabricated owner buffer.**
  `test_surface_owners_with_mixed_depths_at_one_origin` names different
  owners in two columns of one footprint, and
  `test_packed_surface_index_preserves_ties_and_clipped_corners` leaves the
  dense pack unrendered. A real renderer writes one owner per footprint and
  renders every visible point, so the port asserts the reachable invariant
  (exact ties at one origin all select, a strictly farther point at the same
  origin stays occluded; the dense pack selects as a whole). The first row is
  `adapted`, the second `covered` with that difference recorded.
- **The orthographic fast path has a different owner.**
  `test_orthographic_fast_projection_preserves_pixel_boundaries` targets the
  orthographic branch of `project_points`; `PointCloudView` is always
  perspective and the orthographic views are `PointCloudCuboidView`. The port
  asserts the pixel-boundary invariant on the perspective main view (first
  and last pixel rows/columns kept, centers outside the viewport or behind
  the camera culled) and records the owner difference.

Three rows stay `gap` with a reason instead of a bare "not ported": the
plugin compares the projected float depth exactly and has no 24-bit
quantization bin to bound; the projection and tile cache is internal mutable
state, not a comparable snapshot value; and the brush radius is an integer
clamped by the UI, so an infinite or NaN radius cannot reach the query.

Evidence (this host, rebuilt binaries, 2026-11-30):

- `cmake --build build_app --target test_qanylabeling_pointcloud_ui -j8`:
  built, no `error:` line.
- `test_qanylabeling_pointcloud_ui --gtest_filter=PointCloudSelectionTest.*`
  (Release, `xvfb-run -a`, `QT_QPA_PLATFORM=xcb`): 11 tests, 11 PASS, 0
  failed.
- Full binary: 55 tests, 54 PASS, 1 skipped
  (`NativeFixtureAndCompositedScreenshotRetainProjectedGeometry`), 0 failed.
- ASan+UBSan+LeakSanitizer (the same 15 translation units and link closure
  rebuilt with `-O1 -g -fsanitize=address,undefined
  -fno-omit-frame-pointer`): 55 tests, 54 PASS, 1 skipped, 0 failed. No
  AddressSanitizer report and no UBSan `runtime error`. LeakSanitizer reports
  82286 bytes in 2283 allocations; all eleven stacks terminate inside
  `libfontconfig` and `libglib` and no plugin, Qt or test frame appears in any
  of them.
- `ctest --test-dir build_app -R qanylabeling`: first run 48/51, with
  `test_qanylabeling_plugin`, `test_qanylabeling_workspace_inputs` and
  `test_qanylabeling_review_status` segfaulting. Root cause was build-closure
  staleness, not a code defect: the plugin `.so` and `libCV_DB_LIB`,
  `libCV_IO_LIB`, `libCVPluginAPI` were newer than those test binaries.
  Rebuilding `QANYLABELING_PLUGIN test_qanylabeling_plugin
  test_qanylabeling_workspace_inputs` relinked the closure and the three
  cases passed; the full re-run is 51/51 PASS, 0 failed.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 142 covered, 94
  adapted, 125 gap, 7 excluded (was 132 / 93 / 136 / 7). For
  `test_selection.py`: 20 rows, 13 covered, 4 adapted, 3 gap.
  `tests/check_pointcloud_upstream_map.py --upstream <checkout at 52017c62>`
  exits 0.

## 2026-11-30: Point Cloud stage two, viewport cluster

Scope: the 11 open rows of `tests/test_pointcloud/test_viewport.py`, against
upstream `anylabeling/views/labeling/pointcloud/viewport.py` (`_mouse_press`,
`_mouse_move`, `_mouse_release`, `_mouse_double_click`, `_wheel`,
`finish_polygon`, `set_visible_mask`, `fit_all`, `set_view`, `reset_view`).
Production change: `include/PointCloudView.h`, three branch decisions. Test
change: `tests/test_pointcloud_ui.cpp` (8 new `PointCloudViewportTest` cases
and one `PointCloudViewportUnavailableTest` case). No AICore C ABI or layout
change. No new translatable string; the two messages the cases assert
(`A polygon needs at least three vertices.`, `The OpenGL viewport is not ready
for selection.`) already existed.

What the port found — three real defects, each confirmed by a controlled A/B:

- **A control-click drew a vertex instead of panning.** Upstream `_mouse_press`
  routes `polygon` + (right button or control-left) to the pan drag before the
  polygon branch. The plugin's polygon branch tested only the button, so
  control-left appended a fifth vertex and the contour no longer matched the
  camera. The branch now excludes `Qt::ControlModifier`, which lets the
  existing `m_panning` path handle the gesture.
- **An orbit left the fixed-view label stale.** Upstream `_mouse_move` emits
  `camera_view_changed("")` on every moving orbit, so the window stops
  claiming `top`/`front`/`side`. `navigateTo` orbited silently. It now emits
  the empty label when the delta is nonzero, matching upstream's `elif dx or
  dy` guard — a zero-delta move still emits nothing.
- **An explicit completion with nothing drawn reported an error.** Upstream
  `finish_polygon` returns early when `_snapshot is None`. The plugin ran the
  contour validation on an empty polygon, so pressing Enter with no contour
  drawn raised "A polygon needs at least three vertices." `finishPolygon` now
  returns early on an empty contour; the validation reasons still reach the
  user for a contour that is actually being drawn.

A/B evidence for the three fixes: with all three reverted in one build, the
suite reports exactly `PolygonSurvivesZoomAndControlPan`,
`FixedViewLabelSurvivesPanZoomAndClearsOnOrbit` and
`PolygonRequiresValidContourAndExplicitCompletion` as FAILED (6 passed, 3
failed); restoring them returns 9/9. No other case changed state, so none of
the three edits is a redundant guard.

Three rows are `adapted` rather than `covered`, because the plugin owns the
fact through a different surface:

- `test_filter_change_cancels_unfinished_selection`: the cancellation itself
  is ported and asserted (active before, inactive after, no commit on the
  following release). Upstream also emits a dedicated `selection_cancelled`
  signal; the plugin has no consumer for one — the window reads
  `selectionActive()` — so adding a signal would be an abstraction without a
  caller.
- `test_indexed_display_updates_preserve_other_points`: upstream exposes
  `set_colors(colors, indices)` and `set_visible_mask(mask, indices)` with
  `ValueError` on an out-of-range index. The plugin derives colour from the
  frame's per-point RGB and visibility from the semantic/instance filter, so
  per-point isolation is structural; the case asserts it through those
  owners, and an out-of-range index reads the neutral colour instead of
  touching a neighbour.
- `test_unsupported_qt_platform_does_not_construct_opengl_widget`: upstream
  falls back to a software renderer on `offscreen`/`minimal`. The plugin has
  no software path; an unready GL context reports the OpenGL error and keeps
  the cloud, which is the invariant the upstream case protects.

Two rows stay `gap` with a reason, both about upstream's split-buffer
renderer, which the plugin does not have:

- `test_scene_allocation_failure_clears_stale_errors_before_fallback`:
  `captureSurface()` renders the owner pass into a fresh framebuffer per
  invalidation and keeps no cached scene framebuffer, so there is no blit
  fallback, no `scene_cache_supported` latch and no stale-error state to
  clear.
- `test_color_and_filter_updates_only_upload_changed_attributes`: position
  and colour share one interleaved vertex buffer, so a colour change rebuilds
  it. Splitting the buffers is a performance change with no measured claim
  behind it; the correctness half (owners and neighbouring points survive a
  colour or filter write) is covered by the selection cluster and by
  `IndexedDisplayUpdatesPreserveOtherPoints`.

Evidence (this host, 2026-11-30):

- `cmake --build build_app --target test_qanylabeling_pointcloud_ui -j8`:
  builds clean, no `error:` line.
- `test_qanylabeling_pointcloud_ui` (Release, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`): 64 tests, 63 PASS, 1 skipped
  (`NativeFixtureAndCompositedScreenshotRetainProjectedGeometry`, the optional
  `--screenshot`/`--fixture` evidence), 0 failed. The 9 new cases pass on the
  first run; the three product fixes were then justified by the A/B above.
- ASan+UBSan+LeakSanitizer (the same translation units and link closure
  rebuilt with `-O1 -g -fsanitize=address,undefined
  -fno-omit-frame-pointer`): 64 tests, 63 PASS, 1 skipped, 0 failed. Zero UBSan
  `runtime error`. LeakSanitizer reports 82286 bytes in 2283 allocations —
  byte-for-byte the autosave and selection baseline — and filtering the eleven
  leak stacks for any frame outside `libsanitizer`, `libfontconfig` and
  `libglib` returns nothing.
- `ctest --test-dir build_app -R qanylabeling --output-on-failure`: 51/51
  PASS (225 s). The first run reported `test_qanylabeling_review_status`
  SEGFAULT and `test_qanylabeling_testdata` Failed. `testdata` passes on rerun
  (a network case). `review_status` was build-closure staleness again, this
  time from the concurrent session's `libs/CV_db/Shortcuts` work:
  `libCV_DB_LIB.so` (12:37:40) and `libCV_IO_LIB.so` (12:37:55) were newer than
  `libQANYLABELING_PLUGIN.so` (12:31:41) and `test_qanylabeling_plugin`
  (12:32:43). Relinking the plugin and the test binary cleared it; the same
  staleness then moved to `test_qanylabeling_workspace_inputs`, which the next
  relink cleared. No source outside this cluster was edited.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 148 covered, 97
  adapted, 116 gap, 7 excluded (was 142 / 94 / 125 / 7). For
  `test_viewport.py`: 17 rows, 7 covered, 8 adapted, 2 gap.
  `tests/check_pointcloud_upstream_map.py --upstream <checkout at 52017c62>`
  exits 0.

## 2026-11-30: Point Cloud stage two, dialog cluster

Scope: the 12 open rows of `tests/test_pointcloud/test_dialog.py`, against
upstream `anylabeling/views/labeling/widgets/pointcloud_dialog.py`
(`_leave_decision`, `can_close`, `close_after_approval`, `closeEvent`,
`save_work`, `save_as`, `_saved_classes`, `_class_name`, `_edit_class`,
`_remove_class`, `_bind_shortcuts`, `_navigate_shortcut`). Production change:
`include/PointCloudWindow.h` (two members) and `src/PointCloudWindow.cpp`
(one action pair plus one `showShortcuts()` rewrite). Test change:
`tests/test_pointcloud_ui.cpp` (6 new `PointCloudDialogTest` cases plus the
`canUndo` and `definedClassNames` observables). No AICore C ABI or layout
change. No new translatable string: `Previous frame` and `Next frame` were
already the shortcut dialog's hardcoded literals.

What the port found — one real defect, confirmed by a controlled A/B:

- **The shortcut dialog advertised frame keys that did nothing.**
  `showShortcuts()` listed `Previous frame  A / PgUp` and `Next frame
  D / PgDown` as string literals, while `navigateFrame(int)` had no caller
  anywhere in the file — dead code. Upstream `_bind_shortcuts` binds those four
  keys to `_navigate_shortcut`, which acts only while the focus is inside the
  viewport, the detection panel, the frame list or the camera view.
  `buildFramesPanel()` now creates the two actions through the existing
  `shortcutAction()` helper with the same focus guard over `m_workspace`,
  `m_fileList` and `m_tabs`, and `showShortcuts()` reads the bindings back from
  the actions instead of repeating literals. The dialog and the keyboard agree,
  and `navigateFrame` is the single owner of the step instead of a dead
  definition.

A/B evidence: with the two actions and the `showShortcuts()` change reverted in
one build, `PointCloudDialogTest.FailedReplacementKeepsDirtyFrameAndHistory`
fails on its `navigate` sub-case only (5 passed, 1 failed); restoring them
returns 6/6. The other five cases pass in both builds, so the edit is
load-bearing for exactly the navigation path and nothing else.

Five rows are `adapted` rather than `covered`, because the plugin owns the fact
through a different surface:

- `test_discard_then_failed_replacement_retains_both_dirty_states`: the
  navigate/list/open replacements that fail to load keep the dirty labels, the
  undo history and the class definitions, and the frame list stays on its row.
  The plugin has no config-dirty state and no reload/label-file/
  label-directory entry points, so those three upstream operations are not
  portable.
- `test_successful_discard_restores_config_baseline_and_clears_history`:
  Discard switches the frame, clears the dirty flag and the undo history.
  The class definitions are read-only after load, so the upstream config
  baseline restore is asserted as unchanged definition names rather than as a
  restored baseline.
- `test_discard_close_approval_does_not_destroy_or_mutate_pending_work`: the
  leave approval neither saves nor drops the pending work. The window hides and
  keeps its widgets; destruction belongs to the owner that sets
  `WA_DeleteOnClose` (rows 151/152 below).
- `test_dataset_config_is_loaded_and_unknown_ids_survive_definition_changes`:
  the dataset config names class 60000 and its points and instance survive a
  later config without that ID, the class list falling back to a derived name.
  The plugin has no class removal command and names an undefined ID
  `Class <id>` where upstream prints `Unknown`.
- `test_leaving_with_only_config_changes_does_not_rewrite_labels`: a frame
  whose labels are clean never reaches the label writer on leave or close and
  creates no label file. The config-only dirty state that triggers the upstream
  case does not exist in the plugin.

Five rows stay `gap` with a reason:

- `test_partial_save_keeps_only_config_dirty`: `saveWork()` writes labels and
  cuboids only; class definitions are read-only after load and there is no
  config-dirty state, so a partial save that leaves only the configuration
  dirty is unreachable.
- `test_failed_render_preparation_retains_previous_document`: `PointCloudView`
  has no fallible render-preparation step equivalent to upstream
  `viewport.validate_rendering`, so the injected failure has no counterpart.
- `test_unknown_name_defaults_and_missing_definition_deletion`: upstream
  `_edit_class`, `_remove_class` and `ClassDefinitionDialog` have no caller in
  the pinned revision (checked at 52017c62), and the plugin exposes no class
  editing UI, so the generated default names cannot be observed.
- `test_close_hides_workspace_and_reopen_preserves_session` and
  `test_approved_application_close_deletes_hidden_workspace`: the workspace
  lifetime belongs to `AnnotationWindow`, which creates the point-cloud window
  with `WA_DeleteOnClose`; that owner is being rewritten in a concurrent change
  and is out of scope here.

Evidence (this host, 2026-11-30):

- `cmake --build build_app -j8`: builds clean, no `error:` line (2064 targets
  after the tree-wide restore below).
- `test_qanylabeling_pointcloud_ui` (Release, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`): 70 tests, 69 PASS, 1 skipped
  (`NativeFixtureAndCompositedScreenshotRetainProjectedGeometry`, the optional
  `--screenshot`/`--fixture` evidence), 0 failed; the same counts reproduce
  after the tree-wide rebuild. The 6 new cases pass; the product fix was then
  justified by the A/B above.
- ASan+UBSan+LeakSanitizer (the same translation units and link closure
  rebuilt with `-O1 -g -fsanitize=address,undefined
  -fno-omit-frame-pointer`): 70 tests, 69 PASS, 1 skipped, 0 failed, and the
  same counts reproduce after the tree-wide rebuild. Zero UBSan
  `runtime error`, zero `AddressSanitizer` error reports. LeakSanitizer
  reports 82637 bytes in 2291 allocations — the autosave/selection/viewport
  baseline plus the new cases' fontconfig and glib allocations — and filtering
  the eleven leak stacks for any frame outside `libsanitizer`, `libfontconfig`
  and `libglib` returns nothing.
- `ctest --test-dir build_app -R qanylabeling --output-on-failure`:
  100% passed, 0 failed out of 51 (285 s), first run clean. No
  build-closure staleness this time because the tree was rebuilt whole.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 150 covered, 102
  adapted, 109 gap, 7 excluded (was 148 / 97 / 116 / 7). For
  `test_dialog.py`: 17 rows, 5 covered, 8 adapted, 4 gap.
  `tests/check_pointcloud_upstream_map.py --upstream <checkout at 52017c62>`
  exits 0.

Build-tree incident, recorded for the next session: the first full rebuild hit
`lto1: internal compiler error: resolution sub id ... not in object file` while
linking `pybind.cpython-311-x86_64-linux-gnu.so` (GCC 9, `-flto`). It
reproduced once more after every pybind object had been rebuilt from scratch,
so it is not object staleness. A tree-wide rebuild with `-k` then linked pybind
successfully with no source change anywhere, which pins it to GCC 9 LTO
nondeterminism in the archive member ordering rather than to a code defect.
Recovering from that ICE, `cmake --build build_app --target pybind
--clean-first` was used once and turned out to invoke the Makefile generator's
global `clean` target, deleting the whole build tree's outputs (no source file
was touched); the `-k` rebuild above restored all 2064 targets. Do not use
`--clean-first` on this tree expecting a per-target clean.

## 2026-11-30: Point Cloud stage two, task_dialog cluster

Scope: the 13 open rows of `tests/test_pointcloud/test_task_dialog.py`, against
upstream `anylabeling/views/labeling/pointcloud/task_dialog.py`
(`_change_task`, `add_class`, `_set_classes`, `_validated_classes`,
`_save_classes`, `_upload_classes`, `accept`, `_update_step`, `_back`). The
wizard itself already existed in the plugin from the concurrent window rewrite;
this round brought it under tests and fixed what the tests found. Production
changes: `src/PointCloudTaskDialog.cpp` (task-draft indexing, the Load-classes
button text, the task-switch error reset, the wizard's default-button chain,
the upstream fixed wizard size, the data-page and footer scrollbar-gutter
indent, the output-resolution semantics), `src/PointCloudWindow.cpp` (the task
color mode is pinned after the tab switch), `src/PointCloudCameraPanel.cpp` and
`include/PointCloudCameraPanel.h` (`scrollbarGutter()` introspection, the
embedded sources height of one row, the row-height fix and `adjustSize` gated
to the standalone dialog), `include/PointCloudTaskDialog.h` (the data-grid
member and `showEvent`). Test changes: `tests/test_pointcloud_ui.cpp` (13 new
`PointCloudTaskDialogTest` cases plus the row-observability helpers). No AICore
C ABI change.

What the port found — four real defects, each confirmed by the tests:

- **Switching the task type did nothing.** The toggle lambda compared
  `index == int(m_task)` with `m_task` a `bool` (`int(true)` is 1) while the
  draft array is indexed 0 = detection / 1 = segmentation: switching to
  segmentation returned early every time, and the leaving task's classes were
  stored in the wrong slot. The same off-by-one selected the segmentation
  button's text for the Load-classes confirmation. Upstream `_change_task`
  stores the current classes in the leaving task's draft and rebuilds the rows
  from the entering task's draft.
- **The task color mode was clobbered by its own tab switch.** `createTask()`
  set `m_taskColorModes` and switched the class tables *before*
  `setDetectionTask()`, whose `taskChanged()` stores the current color mode
  into the slot of the now-active task and reads it back — the previous task's
  mode landed in the new task's slot. Upstream `_load_finished` switches the
  tab first and pins the task's own mode afterwards; the port follows that
  order.
- **The wizard footer and the camera rows did not share their right edge.**
  Three layers contributed: the wizard had no fixed size, so adding cameras
  grew the page and forced the wizard's own scrollbar; the embedded sources
  height grew with the camera count (`min(3, entries)` rows) instead of
  upstream's one row; and the camera page's grid kept the geometry it computed
  before the dialog reached its final size. The port sizes the wizard once from
  the camera page's hint (upstream's formula, with the larger of size hint and
  minimum so the scroll-free height survives the plugin's preview minimum),
  indents the footer and the data page by the reserved scrollbar gutter plus
  the camera page's own style margins, shows one sources row when embedded, and
  re-activates the camera page layout in `showEvent`.
- **Enter activated more than Next.** Upstream clears `autoDefault` on every
  push button and makes only Next the default; the plugin left the row and
  page buttons in the default chain.

One production change landed without a test of its own: the output resolution
in `validateData()` follows upstream's `Path.resolve()` semantics, where an
output pointing at an existing file fails `is_dir()` instead of being climbed
over. It is exercised through
`PointCloudTaskDialogTest.InvalidDataAndCalibrationKeepCurrentStep`'s
output-file case and `CreateLoadsTaskWithoutSavingClasses`' custom-output case.

Two rows are `adapted` rather than `covered`:

- `test_cancel_or_failed_creation_preserves_previous_task`: the rejected-wizard
  and failed-load modes are driven and preserve the whole previous task;
  upstream's third failure (an interrupted load) fails the load through the
  same guarded branch the rejection exercises, and the synchronous plugin
  loader reaches that branch from the progress dialog's cancel path, so it is
  not driven as its own case.
- `test_camera_browse_buttons_align_with_wizard_footer` is counted covered in
  the map (the alignment is asserted directly for one to four cameras); the
  upstream case's scroll-bar precondition (`sources_scroll` with a maximum)
  does not apply, because the plugin's wizard keeps an adaptive-height policy
  over the once-fixed page rather than the upstream fixed dialog height.

Two test-side defects were fixed during the round: the cancel scenario clicked
the wizard's confirm button instead of leaving it to the shared driver's
reject, and the fresh-task label expectation carried the autosave fixture's
labels (`{2, 30, 40, 70}`) although the scenario's dataset has no label file
(`{2, 0, 0, 0}` — the brush sets point 0 only).

The new translatable string `This step is optional. You can create the task
now.` waits for the `lupdate` pass at the end of stage two, as the previous
clusters' strings do.

Evidence (this host, 2026-11-30):

- `cmake --build build_app --target test_qanylabeling_pointcloud_ui -j8`:
  builds clean, no `error:` line.
- A/B: with the two product files stashed (`git stash push -- src/
  PointCloudTaskDialog.cpp src/PointCloudWindow.cpp`), the 12 then-written
  cases run 5 passed / 7 failed; restoring them returns 12/12. The remaining
  alignment case was added after that A/B and fails on the unmodified wizard
  too (the footer/camera-page edge differed by the stale grid width), so the
  wizard sizing and gutter changes are load-bearing for it.
- `test_qanylabeling_pointcloud_ui` (Release, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`): 83 tests, 82 PASS, 1 skipped
  (`NativeFixtureAndCompositedScreenshotRetainProjectedGeometry`, the optional
  `--screenshot`/`--fixture` evidence), 0 failed.
- ASan+UBSan+LeakSanitizer (`build_asan`, the same translation units rebuilt
  with `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, leak
  detection on, `xvfb-run -a`, `QT_QPA_PLATFORM=xcb`): 83 tests, 82 PASS,
  1 skipped, 0 failed; zero UBSan runtime errors and zero AddressSanitizer
  reports. LeakSanitizer lists environment-level stacks only (glib
  `g_malloc`/`g_realloc`, libfontconfig `FcValueSave`/`FcLangSetCreate`) with
  no qAnyLabeling/ACloudViewer frame, matching the prior cluster baseline.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 162 covered, 103
  adapted, 96 gap, 7 excluded (was 150 / 102 / 109 / 7). For
  `test_task_dialog.py`: 15 rows, 12 covered, 3 adapted.
  `tests/check_pointcloud_upstream_map.py --upstream <checkout at 52017c62>`
  exits 0.


## 2026-11-30: Point Cloud stage two, controls cluster

Upstream `tests/test_controls.py` (10 gaps, all covered) exercises the
non-object-controls half of `controls.py`: `PointCloudListWidget`
(toggle_selection list semantics, the hover trash, tooltips, double-click) and
`ClassDefinitionDialog`, plus the upload icon's single-theme rendering. The
plugin already owned the object-controls half of `PointCloudListWidget` (lock,
visibility, remove for the segmentation rows) and the trash/tooltip paths;
this cluster completed the widget's other half and added the class dialog.

Product changes:

- `PointCloudListWidget::mousePressEvent` gained the upstream
  `toggle_selection` branch: a plain (NoModifier) click on a blank area or on
  the selected current row clears the selection and the current item in the
  press itself, with the release swallowed (`m_skipRelease`) so it does not
  start a rubber band. Before, a second click on the selected row kept it
  selected forever, which is exactly the upstream repeat-click contract. The
  object-controls lists are unaffected because they never construct with
  `toggle_selection` (the A/B below isolates the branch).
- `PointCloudClassDialog` is new (`PointCloudControls.h/.cpp`, the upstream
  `ClassDefinitionDialog`): inline validation in the upstream order (name,
  `#RRGGBB` regex, then the unique ID for a new definition), a 22px color
  preview button embedded inside the color input (parent widget + text
  margins), the locked ID spin box while editing, the ID wheel-guard event
  filter, and the upstream `pickColor` virtual as the QColorDialog injection
  point. The `PointCloudTaskClass` io struct is reused for
  `definition()`.
- Product defect fixed in passing: `pointCloudSvgIcon` requested
  `pointcloud-upload.svg` while the shipped resource is `upload.svg`, so every
  `pointCloudIcon("upload", ...)`/`pointCloudIcon("pointcloud-upload", ...)`
  consumer (upload actions, task-dialog load button) rendered an empty icon.
  The name now aliases to `upload.svg` next to the existing rotate-cw/new
  aliases.
- `pointcloud_theme_error` was added to the point cloud theme palette (the
  upstream `theme["error"]`) for the class-definition error label.
- `AnnotationChatStyles.inc`: one palette row; no existing key changed.

Tests: 12 new `PointCloudControlsTest` cases cover the ten gaps (the two
parametrized upstream cases map to two cases each: new/edit dialog geometry
and enter-saves/cancel-rejects). The upstream `patch.object(QColorDialog,
"getColor")` maps to a `pickColor` override in a test subclass. Full binary:
95 tests, 94 PASS, 1 skipped (the optional screenshot evidence), 0 failed.

Evidence (this host, 2026-11-30):

- `cmake --build build_app --target test_qanylabeling_pointcloud_ui -j8`:
  builds clean. The first link attempt failed with `cannot find -lQt5::Test`
  because the generate step ran before the re-configure settled; a fresh
  build after re-configure links fine (the `Qt5::Test` imported target has
  its RELEASE location from Qt5TestConfig).
- A/B: with the toggle-selection press branch removed (the rest of the build
  unchanged), `RepeatClickClearsSelectionAndCurrent` fails and
  `ModifierMultiselectionAndLastCtrlDeselection` still passes (it relies on
  the shared release hook, not the press branch). With the
  `pointcloud-upload` alias removed, `UploadIconUsesOneThemeColor` fails with
  `painted=false` (the empty-icon defect), reproducing the production bug.
  Both fixes restored return 12/12.
- `test_qanylabeling_pointcloud_ui` (Release, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`), re-verified after clang-format: 95 tests, 94 PASS,
  1 skipped, 0 failed.
- `ctest -R qanylabeling`: 51/51 passed.
- ASan+UBSan+LeakSanitizer (`build_asan`, leak detection on, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`): 95 tests, 94 PASS, 1 skipped, 0 failed; zero UBSan
  runtime errors and zero AddressSanitizer reports. LeakSanitizer lists
  environment-level stacks only (glib `g_malloc`/`g_realloc`, allocator
  interceptors) with no qAnyLabeling/ACloudViewer frame, matching the prior
  cluster baseline.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 172 covered, 103
  adapted, 86 gap, 7 excluded (was 162 / 103 / 96 / 7). For
  `test_controls.py`: 10 rows, all covered. The validator exits 0.


## 2026-11-30: Point Cloud stage two, workspace_controls cluster

Upstream `tests/test_workspace_controls.py` (10 gaps, all covered: two
parametrize cases expand to three) drives the window-level behaviors around
the class/instance/file lists: the operation target class, the loading
bracket, the polygon finish/cancel actions, the save-as flow, the frame-list
save semantics, the reviewed dots and the leave decision. The plugin already
owned the edit-shortcut scope and the A/D navigation; this cluster completed
the rest and fixed the real product defects underneath.

Product changes:

- `PointCloudWindow::applySelection` gained the upstream target rule: assign
  and create paint the selected class, while add, remove and split target the
  class of the selected instance (`key[0]`) and ignore the class list. The
  add confirm ("Transfer N points from their existing instances?") and the
  excluded-points status suffix follow the upstream wording. A/B: pointing
  the target back at the class list makes the first add case reach the
  operate rejection instead of the instance key.
- `PointCloudWindow::setLoading` implements upstream `_set_loading` (the six
  file/edit actions, the central widget and the toolbars, plus the navigation
  focus), and the `loadFrame` bracket uses it through an RAII guard instead
  of the scattered widget disables. The flag also drives the slot guards of
  undo, redo, save-as and create-task, so a triggered action stays inert
  during a load. A/B: without the flag a disabled-but-triggered save-as opens
  a real modal dialog.
- The polygon finish/cancel actions now track the viewport selection state
  (`PointCloudView::onSelectionStateChanged` at the polygon and brush stroke
  transitions, `updateSelectionActions` re-derives the states), and the
  instance panel's locate/merge actions are members driven by
  `updateInstanceActions` (upstream `_update_instance_actions`: the operation
  enablement per class lock and selected instance, the checked-operation
  fallback to assign, the two-selection merge rule).
- `PointCloudWindow::toggleReviewed` extracts the review-signature flip from
  the file-list context menu (upstream `_toggle_reviewed`).
- The selected instance rows tint their points toward the upstream highlight
  color (`PointCloudView::setSelectedLabels`, the 40/60 mix of
  `_display_colors`), driven by the instance selection.
- The class rows carry the shared locked/removable decoration (class 0 is
  never removable), matching the upstream row refresh.
- `confirmSaved` no longer cancels an active polygon: only the cuboid
  creation is cancelled before the autosave, so a deferred save asks instead
  of silently dropping the contour (upstream `_leave_decision`).
- The Qt Test component is resolved in the plugin's test directory (the
  shared `QT_COMPONENTS` list does not include it); a stale re-configure can
  silently drop the imported target, so the resolution lives next to the
  consumer.

Test changes:

- 13 new `PointCloudWorkspaceControlsTest` cases over the upstream
  controls_window fixture (eight points, the labels sidecar mixing classes,
  instances and unlabeled points): the instance target class (add, remove,
  split), the clear/undo pair, the polygon gestures, the file toolbar and
  save-as flow, the loading bracket, the merge/locate follow, the instance
  second click, the A/D navigation from both focus widgets, the frame-list
  save semantics, the checkboxes and reviewed dots, and the cancelled frame
  switch.

Validation:

- A/B: restoring the class-list target makes the add case reach the operate
  rejection dialog; emptying `setSelectedLabels` fails the second-click color
  test; both restored to green afterwards.
- Full binary: 108 tests, 107 PASS, 1 skipped, 0 failed after
  clang-format.
- `ctest -R qanylabeling`: 51/51 passed.
- ASan+UBSan+LeakSanitizer (`build_asan`, leak detection on, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`): 108 tests, 107 PASS, 1 skipped, 0 failed; zero UBSan
  runtime errors and zero AddressSanitizer reports. LeakSanitizer lists
  environment-level stacks only (glib `g_malloc`/`g_realloc`, fontconfig
  `FcLangSetCreate`, allocator interceptors) with no qAnyLabeling/PointCloud
  frame, matching the prior cluster baseline.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 182 covered, 103
  adapted, 76 gap, 7 excluded (was 172 / 103 / 86 / 7). For
  `test_workspace_controls.py`: 14 rows, 11 covered, 3 adapted. The
  validator exits 0.


## 2026-11-30: Point Cloud stage two, integration cluster

Upstream `tests/test_pointcloud/test_integration.py` (10 rows) pins the
workspace-level close chain that ties the image task, the point cloud task and
the auxiliary tool windows together. The plugin previously closed the
workspace without ever consulting the point cloud window, so an unsaved point
cloud task could be destroyed silently and a tool veto could not stop the exit.

Product changes:

- `AnnotationWindow::closeEvent` now runs the upstream ordered, vetoable chain
  (upstream `LabelingWidget.closeEvent`): image `confirmSave` -> point cloud
  `confirmSaved` (the leave decision) -> `UltralyticsTrainDialog`
  `prepareForApplicationClose` + close -> `VideoAnnotationDialog` close +
  `isVisible` veto -> point cloud `closeAfterApproval` -> accept. Any veto
  ignores the event and leaves every later window untouched.
- `PointCloudWindow` splits the leave decision into a query and an execute step
  (upstream `can_close` / `close_after_approval`): `confirmSaved` stays
  repeatable, while the new `closeAfterApproval` sets `m_closeApproved`, stops
  the autosave timer, arms `WA_DeleteOnClose` and closes once. `closeEvent`
  skips the leave decision when `m_closeApproved` is set, so the workspace
  chain never raises a second save prompt for a decision it already ran.
- `AnnotationWindow::openPointCloudAnnotation` restores a minimized workspace
  via `showNormal` instead of `show` (upstream `open_pointcloud`), keeping the
  lazy single-instance construct and the raise/activate follow.
- A real defect in `VideoAnnotationDialog::confirmSave`: the answer was folded
  as `question(...) == Discard || save()`, so a **Cancel** fell through to
  `save()`, which trivially succeeds with no video loaded and overrode the
  veto. Cancel now returns false outright, matching the
  `AnnotationWindow::confirmSave` owner pattern; this is what lets a dirty
  video window refuse the workspace close.

Test changes:

- 9 new `PointCloudIntegrationTest` cases load the real plugin through
  `QPluginLoader` and drive only its public UI surface: the enabled/lazy entry,
  reuse + minimize-restore, the QPointer clear-on-destroy reopen, the image
  cancel veto, the point cloud cancel veto, the ordered both-approve close, the
  video Cancel veto, and the failed/successful image save exits. The image
  fixture turns off the default-on `Save Automatically` so an edit stays dirty
  for the leave decision; the point cloud fixture drags a real cuboid and the
  video fixture adds a real label.

Validation:

- A/B: reversing the four product hunks (`git apply -R`) drops the suite to
  5 pass / 4 fail — exactly the minimize-restore, point-cloud-cancel,
  both-approve-order and video-veto cases; the image-only cases still pass on
  the baseline. Restoring the hunks returns 9/9, proving the product fix is
  load-bearing.
- `ctest -R qanylabeling` (`CLOUDVIEWER_TEST_RUN_HEAVY=1`, `xvfb-run -a`):
  52/52 passed.
- ASan+UBSan (`build_asan`, `xvfb-run -a`, `QT_QPA_PLATFORM=xcb`): 9/9
  passed, zero UBSan runtime errors and zero AddressSanitizer reports.
  LeakSanitizer lists environment-level stacks only (X11 `XGetVisualInfo`,
  fontconfig) plus AICore static model-catalog init (`dup_cstr` under
  `_GLOBAL__sub_I_model_catalog`), with no qAnyLabeling/PointCloud frame.
  Two build-infrastructure defects blocked this evidence and were fixed at
  their owners: (1) `NormsIndexesTableType`
  (`libs/CV_db/include/ecvAdvancedTypes.h`) now carries class-level
  `CV_DB_LIB_API` — its out-of-line key function `fromFile_MeOnly` emits the
  vtable/typeinfo inside CV_DB_LIB, and UBSan consumers in CV_IO_LIB reference
  that typeinfo across the .so boundary, so every real-plugin-loading test
  failed to link under UBSan before; (2) GCC 9.4 miscompiles the UBSan vptr
  instrumentation at -O2 in this plugin's lambda + member-function-pointer
  patterns (`AnnotationWindow::createActions` read a corrupted captured
  `this`, 0x1 or a `QAction*`; bisected: -O2 without sanitizers and -O2 with
  `-fno-sanitize=vptr` both correct).
  `plugins/core/Standard/qAnyLabeling/src/CMakeLists.txt` adds
  `-fno-sanitize=vptr` only for sanitized GNU < 10 builds; regular and Clang
  builds are untouched.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 190 covered, 104
  adapted, 66 gap, 8 excluded (was 182 / 103 / 76 / 7). For
  `test_integration.py`: 10 rows, 8 covered, 1 adapted (the video branch of the
  tool-veto loop; the training branch is owned by `test_training_dialog.cpp`),
  1 excluded (the dynamic-import constructor failure has no C++ boundary). The
  validator exits 0.


## 2026-12-01: Point Cloud stage two, ui_details cluster

Upstream `tests/test_pointcloud/test_ui_details.py` (8 gap rows) pins the
pixel-level UI contract around the sidebar lists, the orthographic overlays and
the window show sequence. Two rows were already correct in the plugin and only
lacked a ported test; the other six needed product work, and two of those
exposed latent defects no earlier test could see.

Product changes:

- `PointCloudWindow::buildListPanel` now adds the panel to the page layout
  (upstream `_build_class_list`: `layout.addWidget(panel, 1)`). Root cause of
  the header misalignment: the panel was an unmanaged child of the scroll page
  at (0,0) whose width stayed at its sizeHint (100 px) inside a 280 px page, so
  the row control columns — computed from `visualRect(index).right()`, which
  reaches ~170 px for a class row — fell outside the ~90 px viewport and could
  never sit under the header buttons. Latent at HEAD: no panel was stacked by
  the page layout and every panel was narrower than its rows.
- `PointCloudListWidget::setHeaderLayout` / `alignHeader` (upstream `set_header`
  / `_align_header`) bind the panel header row and absorb the panel-to-viewport
  distance into its right margin, recomputed on every viewport `Resize` so an
  appearing vertical scrollbar moves the header with the row columns.
  `bindListHeader` re-binds the shared class list on each task switch.
- The segmentation class header carries the upstream lock-all action next to
  the eye (`m_lockClasses`). The frame list rows carry the upstream padding and
  flush indicator (`QListWidget#FileList::item` padding-left 3px, `::indicator`
  margin-right 0), which puts the result checkbox center under the panel toggle
  button center.
- `PointCloudCuboidView::paintEvent` draws the rotation handle as the upstream
  unlinked `rotate-cw` glyph (`draw_rotation_handle`), white while hovered,
  instead of a circle joined to the box top by a line. The link line started at
  the top-center resize handle and painted over its white hover highlight.
- The orthographic overlays draw the measured extents only; the `#id` label
  belongs to the main 3D viewport (upstream `_paint_overlay`).
- Every point cloud file chooser passes `DontUseNativeDialog |
  DontUseCustomDirectoryIcons` (upstream `open_file` / `open_directory`): the
  window save-as, output-directory and dataset import/export choosers, and the
  task dialog browse / load-classes / save-classes choosers.
- `PointCloudWindow::show` settles `ensurePolished()` and `layout()->activate()`
  before mapping (upstream `show`). The upstream `grab()` is **not portable**:
  rendering a hidden `QOpenGLWidget` offscreen runs `initializeGL` against a
  throwaway context, and the real show re-runs `initializeGL` with stale
  `QOpenGLFunctions` / `QOpenGLShaderProgram` pointers — SIGSEGV immediately
  after `enableAttributeArray(0)` (gdb: two `initializeGL` calls, the first from
  `QOpenGLWidget::resizeEvent` during `grab()`). `grabFramebuffer()` fails the
  same way with `Framebuffer incomplete attachment`. The wrong path was
  deleted, not guarded; the row is recorded as adapted.
- Deleted as redundant: the explicit `QPalette::Window` +
  `setAutoFillBackground(true)` in the constructor. The pointcloud stylesheet
  already owns the window background — its `QMainWindow#pointcloudWorkspace`
  rule polishes `QPalette::Window` to the theme background before the Show
  event. Evidence: the row passes with the hunk removed, and repointing that
  QSS rule to `#123456` makes it fail with the probed palette color.

Test changes:

- 8 new cases: four `PointCloudWorkspaceTest` cases on the shared workspace
  fixture (row lock/eye keep the current row and schedule no autosave; header
  columns at 1050 and 1450 px in both tasks; the frame checkbox under the panel
  toggle; the chooser options) and four `PointCloudUiDetails` cases (handle
  hover/hit/signs/clear over all three axis pairs, the recorded overlay texts,
  the icon distinction, the show sequence). New helpers: a `drawText` recording
  paint engine/image, a delegate `initStyleOption` probe, a Show-event palette
  probe and a `QFileDialog` options driver.
- Fixture contract corrections found while porting: `loadPointCloudClassSection`
  rejects detection ID 0, so the scrollbar fixture splits detection (40..119)
  from segmentation (0 plus 40..119); Qt5 keeps `QListWidget::indexFromItem`
  protected, so the checkbox probe uses `model()->index(row, 0)`; Qt5 has no
  `QIcon::paint(QPainter*, QRectF)` overload, so the glyph paints into a
  `QRect`.

Validation:

- A/B baseline (the panel-layout, `alignHeader`, frame-list stylesheet,
  rotation-glyph, extents-text and chooser-options hunks reversed): 3 pass /
  5 fail — exactly the header columns, file checkbox, resize hover, subview
  titles and chooser cases. Restoring the hunks returns 8/8.
- The two rows that pass on that baseline were mutation-checked so their
  assertions are known to have teeth: making a row-control click also move the
  current row fails the lock/eye case; aliasing `draw-cuboid` to the top view
  glyph fails the icon case. Both mutations reverted.
- Full binary after clang-format: 116 tests, 115 PASS, 1 skipped (the optional
  native screenshot evidence), 0 failed.
- `ctest -R qanylabeling` (`CLOUDVIEWER_TEST_RUN_HEAVY=1`, `xvfb-run -a`):
  52/52 passed.
- ASan+UBSan+LeakSanitizer (`build_asan`, leak detection on, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`), re-run after clang-format: 116 tests, 115 PASS,
  1 skipped, 0 failed; zero UBSan runtime errors and zero AddressSanitizer
  reports. LeakSanitizer lists environment-level stacks only (glib
  `g_malloc`/`g_malloc0`/`g_realloc`, fontconfig
  `FcLangSetCreate`/`FcValueSave`) with no qAnyLabeling/PointCloud frame,
  matching the prior cluster baseline.
- `ctest -R qanylabeling` re-run after the same rebuild: 52/52 passed.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 196 covered, 106
  adapted, 58 gap, 8 excluded (was 190 / 104 / 66 / 8). For
  `test_ui_details.py`: 12 rows, 9 covered, 3 adapted, 0 gap. The two adapted
  rows are the GL show sequence (readiness asserted after show, not at the Show
  event) and the choosers (the plugin workspace has no `open_file` /
  `open_directory` dialog; its own choosers are driven). The validator exits 0.


## 2026-12-01: Point Cloud stage two, detection_panel cluster

Upstream `tests/test_pointcloud/test_detection_panel.py` (6 gap rows) pins the
detection page layout, the per-task state restore on a task switch, and the
lock/visibility row controls. Five rows were already correct in the plugin and
only lacked a ported test; the layout row exposed a latent widget defect.

Product changes:

- `headerAction` (`src/PointCloudWindow.cpp`) builds the `QAction` only, as
  upstream `_header_action` / `_visibility_action` do. It previously routed
  through `toolButton(parent, nullptr, ...)`, which creates a `QToolButton`
  parented to the scroll page with no layout and then keeps just the action.
  `buildListPanel` creates the real button next to the heading, so each of the
  four detection header actions left a second, unmanaged button at (0,0): the
  page reported six tool buttons where upstream has four, and the two extra
  ones were invisible only because they sat under the managed panels. The
  wrong creation path was deleted rather than filtered out of the assertion.
- `toolButton` lost its `if (layout)` guard: with `headerAction` no longer
  passing a null layout, all six remaining callers pass a real one, so the
  branch was dead code.

Test changes:

- New `PointCloudDetectionPanelTest` fixture mirrors the upstream `panel`
  fixture: a 100-point bin, three cuboids (1 and 2 of class 10, 3 of class 30),
  detection classes {10, 30} and segmentation classes {0, 10, 30}, shown at
  1280x800. Six cases cover the counted headings and header-button order, the
  segmentation/detection state restore, three-view visibility across a switch,
  the row lock scope, class/global lock undo granularity and the
  press/release control contract.
- Undo granularity is observed through the Undo action (disabled before, one
  edit enables it, one trigger restores every flag and disables it again).
  `PointCloudDocument` publishes `canUndo()` but no depth counter, and no
  test-only accessor was added for it; the two rows that depend on a step count
  are recorded as adapted.
- The center view toolbar is a `QFrame` named `pointcloudViewTools` (upstream
  `view_tool_scroll`), not a `QToolBar`.

Validation:

- Mutation A/B, five product mutations applied together: per-task color mode
  not restored, `setVisible(detection)` ignoring the remembered three-view
  state, `setCuboidsLocked` locking every box instead of its ids, the class
  lock applied per id, and the release hit taken from the press record. All 6
  cases fail, each at its own row's assertion (the color-mode mutation also
  kills the layout row's color-mode expectation). Restoring the hunks returns
  6/6, and the full binary reports 122 tests, 121 PASS, 1 skipped (the optional
  native screenshot evidence), 0 failed.
- A sixth mutation isolated undo granularity: the class lock applied three
  times, so the final flags stay correct while the history holds three steps.
  The case then fails at the post-undo `undoEnabled()` expectation, which is
  the assertion that carries the single-step claim. Reverted.
- `ctest -R qanylabeling` (`CLOUDVIEWER_TEST_RUN_HEAVY=1`, `xvfb-run -a`):
  52/52 passed. The first attempt failed only on
  `test_qanylabeling_wevisone_run_path`, whose real-model run hit the headroom
  guard (need ~3397 MiB, free 3095 MiB) while another process held the GPU;
  that row passes on its own once the external load drops, and the whole
  selection is green.
- ASan+UBSan+LeakSanitizer (`build_asan`, leak detection on, `xvfb-run -a`,
  `QT_QPA_PLATFORM=xcb`), rebuilt after clang-format: 122 tests, 121 PASS,
  1 skipped, 0 failed; zero UBSan runtime errors and zero AddressSanitizer
  reports. LeakSanitizer lists environment-level stacks only (glib
  `g_malloc`/`g_malloc0`/`g_realloc`, fontconfig `FcValueSave`), 46165 bytes in
  1565 allocations, with no qAnyLabeling/PointCloud frame — the same shape as
  the prior cluster baseline.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 199 covered, 109
  adapted, 52 gap, 8 excluded (was 196 / 106 / 58 / 8). For
  `test_detection_panel.py`: 11 rows, 4 covered, 7 adapted, 0 gap. The new
  adapted rows are the layout (the plugin detection page has no properties
  panel) and the two undo-depth rows; the other four adapted rows keep their
  earlier owners. The validator exits 0.


## Historical evidence locators

These exact paths supplement the abbreviated references above. They identify
historical local evidence and do not imply current release qualification.

- `build_app/Testing/ocr-storage-reference/acceptance-20261020.json`
- `build_app/Testing/ocr-storage-reference/layout-backend-attribution.json`
- `build_app/Testing/ocr-storage-reference/layout-decision-confidence.json`
- `build_app/Testing/ocr-storage-reference/packaging-reassessment-20261020/`
- `build_app/Testing/ocr-storage-reference/ppocr-window-build-182bxflk/`
- `build_app/Testing/ocr-storage-reference/vqa-export-reference-wemgqolp/`
- `core/AICore/tools/ocr_cdla_validation.json`
- `pointcloud/camera.py`
- `xanylabeling_data/vqa/components.json`


## 2026-12-01: Joint TODO continuation at upstream 52017c62

The comparison checkout is `X-AnyLabeling-GGML` at
`52017c623014d5c8f23bce90761d9f1df9a8a9e1` (v4.3.4). Earlier tables retain their
historical counts and decisions; the results below supersede their current-state
descriptions.

### First-principles ownership and changes

The smallest Point Cloud transaction is a frame plus its labels, class
definitions and undo baseline. A replacement must become readable and
renderable before any of those facts are discarded. Display colors derive
from geometry, labels, filters, palette and selection; changing labels must
not upload positions. Authentication for an external service belongs to its
Qt network transport and does not configure a local AICore task.

| Fact | Existing owner changed | Result |
|------|------------------------|--------|
| Camera and point rendering | `PointCloudView` | Accumulated animated camera commands, fixed world axes, full semantic/instance visibility keys, separate position/color/index buffers, exact floating-point colors and indexed label-color updates. No-op edits and saving keep position uploads unchanged. |
| Label edit generation | `PointCloudDocument` | Revision and changed indices advance for label edits, undo and redo; replacement resets them. Cuboid-only work does not invalidate point positions. |
| Workspace commit | `PointCloudWindow` | The visible renderer prepares the candidate before document/history replacement. Failure retains the original frame, labels, class draft and history. Hidden windows wait for their real drawable, avoiding the known Qt5 throwaway-context crash. |
| Class configuration | `PointCloudWindow` | Existing class maps supply dirty comparison, add/edit/remove, class-only autosave, atomic persistence, partial-save retry and discard restoration only after a successful replacement. Unknown class IDs remain identifiable. |
| Navigation and filters | `PointCloudWindow` | Pending navigation accumulates during progress-event processing; file selection and keyboard focus survive. Multi-instance focus is independent of eye state; keys include both semantic and instance IDs. |
| Image cuboid controls | `AnnotationCanvas` | Control nodes render for selected shapes; hovering an unselected cuboid no longer paints selected controls. |
| External authentication | `GroundingDinoApiClient` | Explicit settings, including an explicit empty token, override `GROUNDING_DINO_API_TOKEN`. All three annotation-window consumers use this owner. The strict boundary exception is limited to this credential in this transport file; task environment variables remain rejected. |
| Translation | Existing Japanese, Korean and Simplified Chinese catalogs | New Point Cloud and GroundingDINO UI messages are finished, placeholders match, and unrelated catalog contents are preserved. The renderer error uses an explicit context because `PointCloudView` has no `Q_OBJECT`. |

These changes extend existing owners. No inference task, shared library,
model catalog, downloader, renderer service or public AICore ABI was added.
The resource title and object separator use `QStringLiteral` Unicode escapes
so the middle dot does not turn into a Latin-1/UTF-8 mojibake sequence.

### Point Cloud mapping and executed evidence

The map validator, including `--fail-on-gap` against the pinned checkout,
passes: **368 rows = 247 covered + 114 adapted + 0 gap + 7 excluded**.
Every adapted row retains its precise difference. Examples include the
integer native brush radius, float32 world positions, standalone camera
configuration, direct owner-framebuffer rendering rather than the upstream
cached-scene blit, and undo depth observed through actions. A disposition
count is not proof of identical Python interfaces or performance.

The former exclusion for upstream
`test_edit_revisions_track_actual_changes_and_preserve_history` is now
covered. Executing that sequence exposed a real ordering difference: input
`[2, 0, 0, 1]` produced changed indices `[2, 0]` instead of `[0, 2]`.
`PointCloudDocument::apply` now publishes a sorted, unique index set while
retaining the edit's before/after pairing. The native test also exercises
duplicate direct assignment, immutable copied snapshots, cuboid-only history
and frame reset. The other seven exclusions keep their original rationale.

Evidence is under `build_app/Testing/parity-continuation/`:

| Gate | Result | Evidence |
|------|--------|----------|
| Full Point Cloud UI, real GL, three repetitions per Qt major | Qt5 5.15.2 and Qt6 6.5.3 each run 156 cases: 155 pass and one optional native-fixture skip per repetition | `qt5-ui-final-repeat.log`, `qt6-ui-final-repeat.log` |
| Native KITTI fixture and rendering-failure rollback after the final text/context changes | Both cases pass three times on both Qt majors; the fixture skip above is separately exercised with the actual upstream assets | `qt5-render-final.log`, `qt6-render-final.log`, `qt5-native-pointcloud.png`, `qt6-native-pointcloud.png` |
| Cuboid control/geometry tests | 9/9 on both majors, three repetitions | `qt5-cuboid.log`, `qt6-cuboid.log` |
| Executed upstream cuboid geometry comparison | 120 cases / 4440 sequential steps pass | `cuboid-upstream.log`, `cuboid-upstream.json` |
| Executed upstream camera projection/depth colors and camera pixels | Numeric coordinates agree within 1.14e-13 (gate 1e-9); depth colors match exactly. All camera-render cases match every pixel channel on both Qt majors. | `camera-upstream.json`, `qt5-camera-render-upstream.json`, `qt6-camera-render-upstream.json` |
| Dataset import tests, including malformed archives and cancellation | 4/4 on both majors; workspace cancellation additionally runs in the UI suite | `qt5-import-tests.log`, `qt6-import-tests.log` |
| Frame/model/I/O and label revision tests | 34/34 on both majors; the affected display-update subset passes 8/8 three times on both majors after the ordering fix | `qt5-document-tests.log`, `qt6-document-tests.log`, `qt5-revision-display.log`, `qt6-revision-display.log` |
| GroundingDINO protocol and credential resolution | 9/9 on both majors | `qt5-grounding-tests.log`, `qt6-grounding-tests.log` |
| Strict AICore plugin boundary | PASS; checker unit suite 6/6 | `aicore-boundaries.log` |
| Qt6 focused CTest, including the final revision-order fix | 5/5 | `qt6-ctest-final.log` |
| Qt5 aggregate plugin CTest | Pending until the OCR GPU matrix releases the device | Final result will replace this entry. |
| Final UI repetitions with the upstream KITTI fixture, after the shortcut-search lifetime fix | 156/156 cases pass three times on each Qt major | `qt5-shortcuts-ui-final.log`, `qt6-shortcuts-ui-final.log`, `qt5-shortcuts-final.png`, `qt6-shortcuts-final.png` |
| ASan/UBSan/LSan document and importer tests | 34/34 document and 4/4 importer cases pass, with leak detection enabled | `asan-document.log`, `asan-importer.log` |
| ASan/UBSan workspace UI | All 156 cases pass without invalid-access or UB reports. Overall process still exits 1: LSan reports 62,533 bytes / 1,566 allocations in glib/fontconfig. This is not a clean LSan pass. | `asan-ui-fixed.log`; pre-fix `asan-ui.log` additionally identifies the product-owned `ShortcutSearch` leak, removed by capturing its state by value in the existing Qt signal connection. |

The Qt6 gate compiles the actual owning Point Cloud, camera, canvas, importer
and network sources in a focused build, using no Qt5 application libraries.
It does **not** certify the full Qt6 application/VTK dependency closure,
Qt 5.12 or every Qt6 minor, or native Windows/macOS. The GL runs use a fresh
`xvfb-run -a` display and `QT_QPA_PLATFORM=xcb`.

### OCR and remaining acceptance boundaries

The Vulkan full gate runs serially against `build_ocr_vulkan_frozen`, a copy
of the complete runtime closure. A loader trace verifies that ACloudViewer,
AICore and ggml libraries resolve inside that directory. Its runtime files,
CMake cache and runner/probe sources remain frozen during the run. The
catalog preflight covers 45 model files and the plan contains 161 scenarios,
with the existing Paddle/ONNX and pinned X-AnyLabeling references. Log:
`build_app/Testing/parity-continuation/ocr-vulkan-full.log`; report:
`build_ocr_vulkan_frozen/Testing/aicore_validation-ocr-paddle-vulkan-full.json`.
The final verdict, row statuses, accuracy failures and execution-artifact
identity must all be inspected before assigning a pass.

CUDA retains the previously recorded operator forensic acceptance of 161/161
effective clean rows. Its serial26 report literally says FAIL for the
CMakeCache metadata change and is not relabeled PASS. CPU retains the
explicit operator cancellation decision; no complete CPU OCR pass is claimed.
No speedup is claimed from this continuation.

The earlier D-FINE reports were found under `/tmp/fp20_dfine/`, rather than
the `build_app/Testing/` paths. All three were inspected:
CPU, CUDA and Vulkan each have verdict PASS, one passing scenario, no
`failures` and no `accuracy_failures`. Byte-identical copies are retained at
`build_app/Testing/parity-continuation/aicore_validation-dfine-{cpu,cuda,vulkan}.json`.
This preserves the earlier evidence; it is not a new execution or a speedup
measurement.

The live GroundingDINO vendor gate still needs a securely configured token;
the operator explicitly deferred this acceptance on 2026-12-01. The local
protocol fixture is not a vendor-service pass. Florence-2-large-ft,
OpenVision and local GroundingDINO were added to the current implementation
scope by operator instruction on 2026-12-01, superseding the historical
backlog decision. Source and asset inspection is in progress; inference,
conversion, catalog/cache ownership, plugin consumption and CPU/CUDA/Vulkan
numeric acceptance remain required. The Point Cloud map and API tests do not certify
those ports. Existing staged work and concurrent unrelated VTK edits are
preserved.


### Native model-port bring-up — 2026-12-01

The three ports are active implementation scope. The Florence native session
owns DaViT, the BART encoder, per-request self/cross KV caches, deterministic
beam search, task prompts and structured decoding. Its new public
`vision_language_capi.h` borrows decoded images and returns independently
owned text, token IDs and typed boxes/quads/polygon components. Plugins do
not quantize region prompts or parse generated coordinate tokens.

The pinned official Florence source is `microsoft/Florence-2-large-ft` at
`4a12a2b54b7016a48a22037fbd62da90cd566f2a`. Source safetensors SHA-256:
`8b4e610c952eef90a836c56cda0f398a672a3a6ca7b4d96b0e09a86dee42e2c3`.
The streaming converter verifies processor/config/tokenizer/checkpoint
identities before conversion and retains all 918 tensors and 51,289 tokens.
Local F32 GGUF: 3,085,492,960 bytes,
`ebcd6a3e38751ed02795b8db5d4a20cd6bed36aee3676c33eb3b0ae2b83422c7`.
Local F16 GGUF: 1,544,632,864 bytes,
`58b760a996cc09770e137b533dee27842dcbfd176b686b679bc6f03191431e63`.
These are local converted artifacts, not claims of published release assets.

Initial F32 CPU evidence uses the actual upstream Florence demo image and
the unmodified pinned official PyTorch model/processor (transformers 4.41.2,
torch 2.6.0). Evidence root:
`build_app/Testing/parity-continuation/model-port-inspection/florence/`.

| Isolation / gate | Observed result | Evidence |
|------------------|-----------------|----------|
| Native image features vs official DaViT | Final maximum absolute error 9.04e-5; intermediate observations finite | `vision-cpu-comparison.json` |
| Native BART encoder with official image features | Final maximum absolute error 1.14e-4 | `encoder-cpu-comparison.json` |
| Native full-prefix decoder with official encoder output | Logit maximum absolute error 4.89e-6; top ten token IDs exact | `decoder-cpu-comparison.json` |
| Cached three-beam decoding with official encoder output | All 17 steps' raw argmax values and final token sequence exact; maximum absolute raw-logit error 1.72e-5 | `generation-cpu-comparison.json` |
| Native vision -> encoder -> cached decoding | Same exact official caption token sequence | `native-chain/report.json`, `reference-generation/report.json` |
| Image preprocessing | 1,769,472 float32 values exact | `processor-cpu-comparison.json` |
| Structured decoding | 360/360 cases exact across all 15 processor task types, including Unicode, malformed tokens, empty instances and multipart polygons | `processor-cpu-comparison.json`, `postprocess-reference.json`, `native-postprocess/report.json` |

The preprocessing comparison exposed an omitted-default bug: the pinned
processor JSON does not contain `rescale_factor`; CLIPImageProcessor supplies
1/255. The native owner now applies that same default. The existing VLX
fixed-point PIL/Torch resampler was moved into the common image owner for
these two actual consumers, with its separate floating-point-rounding
compile contract preserved. VLX regression evidence is still required.

OpenVision's first truncated download remains rejected. The recovered
`open_vision_fsc147.pth` is 1,250,122,522 bytes with SHA-256
`c1bab864b17db345b4c6e3aaabb5765bc2c0a90d0bc8defb5e664a74a50aa126`.
Restricted `torch.load(weights_only=True)` succeeds on CPU with only the
standard `argparse.Namespace` checkpoint-argument class allowlisted; the
model state has 1,146 entries. Local GroundingDINO SwinT quantized ONNX is
179,597,886 bytes, SHA-256
`e31ff941eab79c26b038d35e6cf3fb948242bfeabec8533f421c3edfa58c3430`.
Its activation quantization remains part of the source semantics.

Remaining acceptance includes public-ABI lifecycle and image-format tests,
real task/quantization coverage, catalog/cache and published asset closure,
plugin/batch consumption, and CPU/CUDA/Vulkan numerical gates for all three
ports. The initial Florence caption and processor results do not close these
requirements. The isolated OCR Vulkan full matrix continues without loading
its GPU backend in the standalone Florence CPU probe.

### Native model-port CPU continuation — 2026-12-01

- Florence-2: `task-matrix-cpu/comparison.json` records PASS for all 14 upstream task ids, with official / native F32 / native F16 outputs (42 rows). Tokens, raw text, text and typed regions are exact on the pinned upstream demo. Every native row repeats twice. This single-image matrix is bring-up evidence, not the multi-image release gate.
- Public ABI: `capi-cpu-f16-all-image-formats.json` passes padded RGB/BGR/RGBA/BGRA, GRAY versus RGB expansion, nine malformed requests, pre-cancellation, peer-context shutdown and result lifetime checks. `qt5-florence-run-path-repeat3.log` passes all three real GUI workflows, including stale task-result rejection. All paths are under `build_app/Testing/parity-continuation/model-port-inspection/florence/`.
- GroundingDINO: the unchanged upstream computational class plus pinned ONNX Runtime CPU produces the reference in `model-port-inspection/groundingdino-reference-cpu.{json,npz}`. The converter retains centered integer kernels and their scales because activation quantization belongs to this pinned model. This is an oracle/conversion milestone; no native detection or backend parity is claimed yet.

- Native Qt6 continuation: C API contracts and `test_qanylabeling_florence_run_path` pass three repetitions each, 2183.94 seconds total (`qt6-native-florence-repeat3-ready.log`). The native build uses Qt6 / VTK 9.4 with OpenCV disabled; Qt5 with OpenCV enabled passes its repeated real Run path after the shared VideoTab capture-boundary correction (`qt5-video-boundary-repeat3.log`).
- Grounded-detection bring-up: both full native CPU graphs execute. `grounding/native-countgd/` versus `grounding/reference-countgd/` records OpenVision encoder mean error below 1.3e-6 and subpixel selected-box differences on one no-exemplar image. GroundingDINO preserves the five upstream labels/targets but still has a material bus-box coordinate difference; the source mixes 330 integer kernels with five shared floating decoder kernels, now separately retained by the converter. Exemplar, full numeric, ABI/plugin and release gates remain open.

- Comparison correction: re-reading the original oracle JSON/NPZ resolves the alleged large GroundingDINO bus error as a reference-coordinate transcription error. `grounding/native-reftrace/selected-detection-comparison.json` records five matched targets, max coordinate error 1.356 px, min IoU 0.99519 and max score error 0.01473 on the initial image. This supersedes the material bus-box statement above. OpenVision exemplar token mean absolute error is 3.58e-7, but its selected-box comparison reaches 9.22 px / min IoU 0.9589 and remains under investigation.


### Native model continuation: detection and SAM2 evidence (2026-12-01)

The current implementation and open acceptance items are recorded in the incremental
[native detection engineering notes](ENGINEERING.md).
The CountGD query-rank defect is fixed with the existing sorted ggml operator.
The five bus-image exemplar boxes now agree exactly at the public integer output;
the raw selected-box maximum error is 0.071905 pixels. SAM2.1 F16 point, box and
center prompts meet the existing independent ONNX mask/score thresholds. Contour
conversion matches 37,104 upstream OpenCV contours, and the real OpenVision
point worker matches postprocessing of its native mask exactly. The SwinB
street-image threshold-membership discrepancy remains visible in the report;
backend, multi-image, published-asset and common-runner acceptance are incomplete.
The earlier initial decoder/query-order uncertainty is superseded by this evidence.

### Preprocessing and workflow continuation — 2026-12-01

- The second Florence-2 image exposed a preprocessing defect rather than a decoder defect: JPEG-decoded RGB bytes are identical, while the previous horizontal-first RGB resize differs from Pillow 13.0.0 on 329,567 normalized values. Native beam decoding from the same reference pixels matches all 96 reference beam prefixes and the final sequence. The shared resize owner now has an explicit Pillow 13 profile with dimension-dependent axis order; Florence-2 and CountGD select it. The existing VLX-Seek profiles retain their arithmetic. An independent Pillow check passes 314 bilinear/bicubic cases / 9,904,824 bytes exactly (`florence/pillow13-resize-comparison.json`); the existing VLX profile comparison remains 320 cases / 2,682,504 bytes exact. The superseded second-image matrix is retained; a fresh 14-task F32/F16 matrix is running in `florence/task-matrix-bus-pillow13-cpu`.
- On the independent street image, OpenVision now matches all 26 ordered upstream labels and detections; 25 integer boxes are exact and one x-coordinate differs by one pixel (`grounding/openvision-street-comparison.json`). This supplements the bus exemplar evidence; it does not close the three-backend gate or SwinB threshold discrepancy.
- The actual Grounding/OpenVision GUI Run workflow passes three repetitions on each Qt major, including the upstream rectangle default and explicit polygon selection (`grounding/qt{5,6}-grounding-defaults-run-path.log`). The installed CLI harness also completes GroundingDINO default detection (five rectangles) and OpenVision point prompting (one rectangle) through the native batch command (`grounding/batch-gd-default.json`, `grounding/batch-openvision-point-default.json`). These logs precede the composed-pipeline change and must be revalidated after it.
- A public typed detector-to-SAM pipeline now borrows the existing detector and SAM contexts, owns its masks independently, and centralizes composed timing/cancellation. Its first real repeated-call probe located stale SAM encoding time after an image-cache hit. The fix clears timing at the SAM cache owner; final real-asset, image-format, lifecycle and dual-Qt pipeline verification is in progress. No composed-pipeline pass is claimed yet.

### Composed pipeline verification and remaining numeric discrepancies — 2026-12-01

- The public detector-to-SAM2 pipeline now passes real CPU point and five-box exemplar inference. Repeated calls preserve labels, mask bytes and truthful stage timings. Padded RGB/BGR/RGBA/BGRA inputs, thirteen malformed-request paths, cancellation, context destruction and independent result lifetime pass. The SAM image-cache owner clears its previous timing before checking for a hit; cached decoding no longer counts the previous encoder call. Evidence: `grounding/capi-pipeline-point-cpu.json` and `grounding/capi-pipeline-exemplar-trailing-period-cpu.json` under `build_app/Testing/parity-continuation/model-port-inspection`.
- Against the unchanged upstream CountGD plus SAM2 ONNX path with exactly the same text (`person . bus . car`, without a trailing period) and visual exemplar, all five detector integer boxes are exact. The five F16 mask IoUs are 0.999846 / 0.999728 / 0.999906 / 0.999950 / 1.000000; maximum predicted-score error is 0.000341. Every mask meets the existing SAM F16 gates (IoU >=0.98 and score error <=0.005). Evidence: `grounding/pipeline-exemplar-comparison.json`. The earlier trailing-period run is retained as separate contract evidence, not compared against different conditioning text.
- The composed Grounding/OpenVision real GUI Run path passes three consecutive repetitions on Qt5 and Qt6 (`grounding/qt5-composed-run-path-repeat3.log`, `grounding/qt6-composed-capi-run-path-repeat3.log`). Qt6 also repeats the Florence/Grounding/SAM public contracts three times. Qt5 passes all four focused contract/common-image tests, including the Pillow 13 axis-order regression. The repository-wide strict plugin boundary check passes; public C API coverage is 1198/1221 (98%).
- The installed CLI harness verifies per-image prompt-file override of the global rectangle output to a point-prompted OpenVision polygon (one successful item), and rejects an unsupported rotation value before inference (one failed item, process exit 1). Evidence: `grounding/batch-composed-prompt-overrides.json` and `grounding/batch-composed-prompt-invalid.json`. Rotation is still an implementation gap; rejection is not rotation support.
- GroundingDINO street-image differences remain failures: SwinT has 66 native versus 64 reference detections (63 same-label matches), and SwinB has 54 on both sides with one unmatched target on each side. Equal counts do not establish acceptance. An activation-replay experiment isolates the first SwinT block: replaying all four unchanged source projection inputs makes dynamic quantization, integer products and complete biased linear outputs bit-exact. Without replay, a one-ULP activation-range difference already changes nine first-projection quantized values and propagates. This localizes the next investigation to the preceding floating-point path; no production replay, threshold adjustment or acceptance relaxation was added. Evidence: `grounding/swint-stage0-sourceinput-comparison.json`, `grounding/swint-stage0-native-quant-comparison.json`, and `grounding/{swint,swinb}-street-matched-detail.json`.
- Florence-2's corrected bus matrix has exact F32 region proposals and exact F32/F16 caption, detailed caption, object detection, dense-region caption and caption-to-phrase outputs so far. F16 region proposals still differ from the official F32 sequence and remain unaccepted. The full second-image matrix and frozen OCR Vulkan matrix are still running; neither has a final pass claim. Public model publication, common release-gate integration and GPU numerical acceptance remain open.

### GroundingSAM2 composition and crop continuation — 2026-12-01

- The public AICore composition catalog now owns OpenVision and GroundingSAM2 detector/segmenter identities and output defaults. GroundingSAM2 reuses the SwinT weights, defaults to polygon output, preserves detection labels/scores and appends annotations. Empty-text point/box prompts go directly to SAM2. The real Run path passes three repetitions on Qt5 and Qt6 before the crop addition (`grounding/gdsam2-qt5-cpu-only-run-path-repeat3.log`, `grounding/gdsam2-qt6-run-path-repeat3.log`).
- Against the unchanged upstream GroundingDINO-to-SAM2 pipeline on the bus image, all five labels agree, detector integer coordinates differ by at most one pixel, mask IoUs are at least 0.999812, and mask-score error is at most 0.000065. All five masks meet the existing SAM F16 gates (`grounding/pipeline-grounding-sam2-comparison.json`). This does not close the separate street-image detector membership failures.
- Box cropping now belongs to the public composed inference owner: truncate source box coordinates, apply 20% padding, clip to the image, translate positive/negative points and the box, and restore the owned mask to the original image dimensions. Text detection keeps the full image. The independent oracle executes the unchanged pinned upstream `GroundingSAM2.predict_shapes` method, including its actual crop and restoration code. An internal fractional box with positive/negative points has mask IoU 0.999892 / score error 0.000083; a boundary-crossing box has IoU 0.991525 / error 0.002033. Both meet the unchanged F16 gates and have zero foreground outside the crop (`grounding/pipeline-crop-{inner,edge}-comparison.json`).
- The cropped public ABI passes two identical forwards, padded RGB/BGR/RGBA/BGRA inputs, seventeen malformed-request paths, cancellation and independent result lifetime. The crop-enabled Run test passes three repetitions on both Qt majors; four additional focused contract/geometry tests and the strict plugin boundary check pass (`grounding/crop-qt5-run-path-repeat3.log`, `grounding/crop-qt5-contracts.log`, `grounding/crop-boundaries.log`, `grounding/crop-qt6-run-path-repeat3.log`). Qt6 runs without OpenCV or GPU backends and also repeats all four contract/geometry tests three times.
- The installed CLI harness accepts `TASK=grounding-sam2`, exposes `GROUNDING_CROP` in the native schema, and honors per-image `grounding_crop: true` over global false. It exports one restored rectangle and rejects a string-valued crop option before inference (`grounding/batch-crop-schema-ready.json`, `grounding/batch-crop.json`, `grounding/batch-crop-invalid.json`).
- The second Florence-2 CPU image matrix is complete: all fourteen F32 task outputs exactly match the official framework; F16 exactly matches ten tasks but fails region proposals, referring-expression segmentation, region-to-segmentation and open-vocabulary detection. These remain failures under the existing strict sequence/region comparison. The report's preprocessing description was corrected from bilinear to bicubic after completion; executed code and output artifacts were unchanged (`florence/task-matrix-bus-pillow13-cpu/comparison.json`).
- SwinT root-cause isolation now proves the first quantized convolution is bit-exact (5,760,000 values) on the independent street image. The immediately following floating-point normalization is the first observed divergence. Source reduction-order experiments reproduce this initial normalization exactly, but the complete block has additional fused-normalization differences; no experimental arithmetic is shipped (`grounding/swint-patch-conv-comparison.json`, `grounding/swint-patch-norm-reduction-comparison.json`).
- OCR Vulkan integrity note: an initial Qt5 GUI run enumerated GPU backends and created a 106 MiB CUDA compute context (PID 3202522) while scenario 115, `ppocrv3-japan-sroie-receipts-f32`, was running. That test was stopped; its log is retained (`grounding/gdsam2-qt5-run-path-repeat3.log`). Subsequent Qt5 verification loads an isolated CPU-only backend directory, confirmed in process maps; Qt6 disables GPU backends at build time. Scenario 115 and the final overlap audit require review and a clean rerun before any complete clean GPU claim. The frozen OCR runtime, models and runner sources remain untouched.

### Florence precision and detector arithmetic continuation — 2026-12-01

- Florence's source checkpoint stores every one of its 918 tensors in F16. Expanding the converted F16 file to F32 reproduces all 770,430,041 values of the F32 GGUF exactly; the previous four bus-task failures came from F16 matrix multiplication rounding activations, rather than weight conversion. The task loader now expands F16 storage to F32 once on the selected device, preserving the source framework's F32 activation path. This retains the smaller download/storage file but does not claim F16 resident memory (`florence/f16-storage-weight-equality.json`).
- The corrected CPU F16-storage/F32-compute matrix passes all 28 rows: two independent images, all fourteen upstream tasks, two forwards per row, three beams and a 1024-token limit. Token ids, raw text, parsed text and regions exactly match the official framework, including all four formerly failing bus tasks. Inputs, reference files and runtime have recorded digests (`florence/task-matrix-f16-source-f32-cpu/comparison.json`). Both Qt builds compile; the corrected Qt5 real Run workflow passes three repetitions (`florence/source-f32-qt5-run-repeat3.log`). The Qt6 public OD probe matches the same outputs, but its real Run workflow has a retained 600-second failure and an interrupted 642.79-second retry; Qt6 real Run acceptance remains open while the wait/inference discrepancy is investigated.
- GroundingDINO arithmetic isolation now reproduces all twelve SwinT blocks exactly: 27,379,200 observed values. The experiment preserves the fully optimized source graph before adding observations, because exposing intermediates before optimization changes fusion and arithmetic. Source-guided normalization, FMA dot products, softmax and erf-GELU each have independent replay evidence (`grounding/swint-blocks-source-gelu-comparison.json`, `swint-first-softmax-source-comparison.json`, `swint-stage1-gelu-source-comparison.json`). These are disposable CPU experiments, not a shipped cross-backend fix. The resulting street detector still has one unmatched target on each side despite equal counts of 64 (`grounding/swint-street-source-gelu-comparison.json`).
- The next detector isolation closes the text tower locally: embeddings, all twelve BERT blocks and projected text features are bit-exact after reproducing the source's fused residual normalization and attention arithmetic (`grounding/swint-text-source-text-comparison.json`). Independent source-input replay of all four projection group normalizations is also exact (`grounding/swint-projection-skipnorm-source-replay.json`). Full detector integration, SwinB verification, native GPU arithmetic and the shared validation-gate/catalog publication remain open. No thresholds or accuracy assertions were relaxed.

### Florence dual-Qt Run wait correction — 2026-12-01

- The retained Qt6 timeout came from the Run test busy-polling an empty event queue, consuming a CPU core while the worker's OpenMP team computed. A timer-driven event loop fixes the test owner without changing product scheduling, inference thread counts, assertions or the ten-minute deadline. The original complete Run workflow now passes three repetitions on Qt5 and Qt6 with the corrected F16-storage/F32-compute runtime (`florence/blocking-wait-qt{5,6}-run-repeat3.log`). Both targets rebuild. The earlier failed and interrupted runs remain retained as superseded evidence.
- GroundingDINO's integrated SwinT experiment now matches all four projection levels and the first vision-fusion output exactly. The first deformable encoder layer is the next observed divergence; complete detector membership still fails (`grounding/swint-source-fusion-stages-comparison.json`, `grounding/swint-street-source-fusion-comparison.json`). These arithmetic experiments remain outside production.

### GroundingDINO source arithmetic isolation — 2026-12-02

- The disposable SwinT CPU experiment now reproduces all six image/text encoder layers and all six decoder hidden states and reference points exactly. Source position-frequency constants, normalization reduction profiles, post-dot attention scaling, FMA accumulation blocks, logistic arithmetic and the later floating decoder projections account for the formerly observed amplification. The model converter preserves the three source frequency tensors; production arithmetic integration remains open (`grounding/swint-source-later-text-norm-stages-comparison.json`, `swint-source-packed-decoder-comparison.json`).
- The final classifier also consumes a dynamically quantized then dequantized text feature in the source graph. Reproducing that data path closes the street case completely: all 900 raw boxes and 7,200 active-token logits are bit-exact, and all 64 detections have identical classes, integer coordinates and scores, with no unmatched targets (`grounding/swint-street-source-classifier-raw-comparison.json`). This supersedes the earlier street failures for this disposable CPU experiment only; it does not establish production, SwinB, other-image or GPU acceptance.
- The portable rational logarithm matches the source single-thread kernel on all 79,788 proposal values. The four-thread source differs at three scalar packet boundaries by at most 5.96e-8; standalone one-/four-thread source replay reproduces this distinction (`grounding/swint-log-partition-replay.json`). These three unused proposal differences do not alter the street selection or final outputs. No output values, thresholds or assertions are replaced or relaxed.
- SwinB independently matches all four projection levels, the text tower and first fusion outputs. Its first manual bilinear sampler differs by at most 9.54e-7 per observed sample, with downstream dynamic quantization amplifying one token. Its complete detector gate remains open while that source sampling path is isolated (`grounding/swinb-optimized-detector-source-decoder-scale-comparison.json`, `swinb-deform-trace-reference.npz`). Remote GroundingDINO service acceptance remains operator-deferred.

### GroundingDINO production CPU closure — 2026-12-02

- Production `grounding/session.cpp` now preserves the source quantized graph's arithmetic and source position-frequency tensors. SwinB's manual bilinear interpolation accumulates TL + BL + TR + BR, while SwinT's GridSample accumulates TL + TR + BL + BR. The all-level deformable reduction, fused/unfused normalization profiles, post-dot attention scaling, floating decoder projections and classifier text-feature quantization retain their source semantics. Shared floating CountGD operations keep their existing branches.
- All four production public-ABI CPU cases pass two repeated forwards: SwinT street/bus has 64/5 detections and SwinB street/bus has 54/5. Each case matches 3,600 raw box values and 7,200 active-token logits bit-for-bit; ordered labels and integer boxes are exact, and maximum exported score error is 5.96e-8. Evidence: `build_app/Testing/parity-continuation/model-port-inspection/grounding/production-grounding-cpu-matrix.json`. This supersedes the historical CPU membership failures and disposable-only caveats above for these four cases. It does not certify GPU or release acceptance.
- The last SwinB bus failure was a source Log partition effect: the source's cost-based four-thread partitioning leaves three scalar packet boundaries in the complete 79,788-value proposal array. Two feed a selected bus proposal and amplify through dynamic quantization. Production now computes the complete array with source packet/head/tail semantics before masking invalid anchors. No recorded output, mismatch index or reference value is injected. Independent replay passes 45 length/thread cases, including one/two/four/eight/sixteen threads (`grounding/partitioned-log-general-replay.json`).
- Four durable source-math regression cases pass on Qt5 and Qt6, including whole-array Log hashes and in-place aliasing at multiple lengths/thread counts. Qt5 passes all five focused source-math/public-contract/common-image CTests; Qt6 repeats its four registered source-math/public-contract CTests three times. The real Grounding/OpenVision/GroundingSAM2/crop Run workflow passes three repetitions on both majors: Qt5 113.64/143.53/111.91 seconds, Qt6 120.22/137.92/106.13 seconds (`grounding/partitioned-log-qt5-run-repeat3.log`, `grounding/partitioned-log-qt6-gates.log`). These are acceptance timings under CPU contention, not performance comparisons.
- Real SwinT bus public-ABI checks pass padded image formats, GRAY equivalence, malformed requests, cancellation, peer contexts, shutdown and result lifetime (`grounding/partitioned-log-swint-bus-contracts.json`). The repository-wide strict plugin boundary check passes. All inference here uses an isolated CPU runtime closure; no additional GPU backend is loaded during the frozen OCR Vulkan run.
- SAM-HQ bring-up has verified the exact v2.0.0 encoder (322,919,695 bytes, SHA-256 `ffcdd1134e4078b30649a976a4ded694ffb13600bd390b8ac84f363e8d4591d8`) and decoder (21,744,220 bytes, SHA-256 `77a3697b68d5ce4ae9a76218cff7cbc73aab5f8b01ea570ef8eb6b4380f3e1ac`). The encoder contains 99 dynamic-quantization operations. The existing SAM reference runner now executes the pinned `SegmentAnythingONNX` class unchanged with CPU-only bounded sessions and retains encoder inputs, intermediate features, decoder outputs and affine-restored masks. Its first point reference completes; native SAM-HQ implementation and numerical acceptance remain open. The default SAM2 path reproduces all twelve prior saved arrays exactly (`grounding/sam2-reference-family-regression-comparison.json`).
- Still open: CountGD's complete source numerical audit, SAM-HQ native conversion/inference and composition, rotation output, published GGUF catalog/digests/common manifest consumers, all affected GPU numeric gates and final aggregate CTest. OCR Vulkan remains in progress at scenario 126/161; the scenario-115 overlap incident still requires a clean rerun and final audit. Remote vendor-service acceptance remains operator-deferred.

### SAM-HQ native bring-up and shared arithmetic — 2026-12-02

- SAM-HQ ViT-L is implemented as a variant of the existing SAM task, with a pinned offline ONNX-to-GGUF converter, source dynamic activation quantization, the shared prompt/two-way decoder, HQ feature branches, typed masks and context-owned encoder scheduling. It does not add an inference library or a production ONNX dependency. The encoder and decoder source SHA-256 values are `ffcdd1134e4078b30649a976a4ded694ffb13600bd390b8ac84f363e8d4591d8` and `77a3697b68d5ce4ae9a76218cff7cbc73aab5f8b01ea570ef8eb6b4380f3e1ac`. Encoder allocation failure now releases the incomplete graph before a retry; unsupported tracking and encode-size overrides are rejected.
- Native SAM-HQ inference is not yet numerically accepted. Boundary substitution isolated the first large score discrepancy to a transposed Fourier-position matrix in the converter: the source decoder on native features scored 0.601696, while the original native decoder scored 0.234531. Preserving the original flattened matrix fixes the native score to 0.601699, but mask IoU against the unchanged source is only 0.791176 and score error is 0.005104 (`grounding/samhq-native-v3-comparison.json`). These failing outputs remain retained. A separate first-block comparison proves exact preprocessing and patch embedding; Welford source normalization then makes the first normalization, window partition and QKV projection exact (`grounding/samhq-encoder-first-block-v3-comparison.json`). Attention/nonlinear arithmetic and final mask acceptance remain under investigation.
- Dynamic-quantization callbacks and Welford normalization have two real consumers and are shared at the AICore common owner. After this extraction, the production GroundingDINO CPU regression again passes all four SwinT/SwinB street/bus cases, both repeats, exact raw boxes/logits, exact ordered labels/integer boxes, and exported score error at most 5.960465e-8 (`grounding/production-grounding-common-math-cpu-matrix.json`). Further shared nonlinear changes require another regression.
- CountGD's scoped post-arithmetic report is retained at `grounding/countgd-post-arithmetic-comparison.json`: bus exemplar results keep all five ordered integer boxes; the street case keeps all 26 ordered detections with at most one pixel of integer-coordinate error. The final proposal-Log fix leaves CountGD raw outputs identical to the immediately preceding runtime. Older raw floating outputs have small differences, so full raw upstream and three-backend acceptance remain open.

### Shared source arithmetic regression and SAM-HQ oracle correction — 2026-12-02

- Source softmax/GELU and FMA/K-block matrix arithmetic now have two real consumers at the AICore common owner. GroundingDINO again passes all four production CPU SwinT/SwinB street/bus cases, two forwards each, with bit-exact raw boxes and active-token logits, exact ordered labels/integer boxes and maximum exported score error 5.960465e-8 (`grounding/production-grounding-shared-source-math-cpu-matrix.json`, `grounding/production-grounding-shared-matmul-cpu-matrix.json`). These reports supersede the extraction-only report for the selected CPU cases.
- Independent ONNX Runtime 1.28 goldens cover source LayerNorm reduction at four widths and MatMul broadcasting/K-block reduction at three shapes. All four ggml whitebox cases pass in the isolated Qt5 CPU closure; Qt6 passes its whitebox, source-math and three public-contract CTests (`grounding/shared-source-matmul-cpu-closure-ctest-qt5.log`, `grounding/shared-source-arithmetic-qt6-ctest.log`). This is numeric/contract evidence, not a performance comparison.
- CountGD's shared-arithmetic regression passes both CPU images with two forwards: bus has five exact ordered integer boxes; street has 26 ordered detections with at most one pixel of integer-coordinate error. Raw and typed outputs are bit-identical to the preceding CountGD runtime (`grounding/countgd-shared-matmul-comparison.json`). Unmatched raw-query errors against upstream remain separately visible in `grounding/countgd-post-arithmetic-source-raw-errors.json`; complete source numerical and backend acceptance remain open.
- The earlier SAM-HQ first-block exactness applies to a pruned ONNX diagnostic, not the original complete model. Adding intermediate graph outputs changes the first normalization optimization: the original complete graph performs a sequential channel mean followed by centered RMSNorm; the altered graph fuses LayerNorm. A frozen original optimized graph, observed with further optimization disabled, reproduces the original final image embedding exactly and exposes the first divergence (`grounding/samhq-encoder-optimization-comparison.json`, `grounding/samhq-frozen-pruned-stage-comparison.json`). Standalone replay of the original first normalization is bit-exact on all 4,194,304 values (`grounding/samhq-source-frozen-norm0-replay.json`). Production final masks still require validation; historical failing masks/scores remain retained.

### SAM-HQ complete encoder and CPU prompt matrix — 2026-12-02

- The source arithmetic fix preserves the complete original graph's first sequential channel mean followed by centered RMSNorm. All 24 native encoder blocks now match the unchanged full-model source exactly, covering 4,194,304 values per block (`grounding/samhq-encoder-v9-block-comparison.json`). The final neck embedding has a maximum absolute error of 0.001199; intermediate exactness alone is not mask acceptance.
- Independent conversion auditing checks all 602 GGUF tensors and 313,676,395 elements against the pinned source encoder/decoder, including anonymous folded constants and Fourier layout; every tensor shape and value agrees exactly (`grounding/samhq-conversion-audit.json`). The converted file is 1,254,754,656 bytes, SHA-256 `6c8d4dd52ded5098b4fa2821088dde7dc4bf377722667b4322a1a84e4eec93f3`.
- The production public C ABI passes five CPU prompt cases against the unchanged upstream `SegmentAnythingONNX`: street point, center and box, and bus point and box. All five restored masks agree pixel-for-pixel (IoU 1.0), the largest score error is 0.000005961, both forwards agree exactly, and borrowed RGB inputs include 17 padding bytes per row (`grounding/samhq-source-native-cpu-matrix-comparison.json`). This closes these CPU cases under the existing mask IoU >= 0.98 / score error <= 0.005 gate; it does not certify CUDA, Vulkan, mixed prompts, or GroundingSAM detector-to-mask composition.
- The final Qt5 grounding/SAM/VL/source-math contract selection and real Grounding/OpenVision Run each pass three repetitions (`grounding/shared-source-final-qt5-gates.log`). The first final Qt6 Run attempt skipped because its isolated data root was not exported; that skipped log is retained and a corrected run is in progress.
- GroundingSAM's original `groundingdino_fuse_attention.onnx` is a distinct floating-point detector. Its native variant, composed masks, published assets/common manifest consumers, rotation output, affected GPU gates and final aggregate CTest remain open. The older SAM-HQ failure reports above remain historical evidence.

- Additional SAM-HQ CPU prompt/lifecycle acceptance: a bus-image positive point, negative point and box supplied together produce a pixel-exact source mask (IoU 1.0), score error 0.000000298, stable repeated forwards and a valid owned result after context destruction (`grounding/samhq-mixed-prompt-lifecycle-comparison.json`).
- The corrected Qt6 real Run passes all three repetitions (56.36 / 56.58 / 56.15 seconds) with the isolated data root exported (`grounding/shared-source-final-qt6-run-data-ready.log`). The final public C API coverage/scanner CTests pass 2/2 and the strict qAnyLabeling public-boundary scan passes (`grounding/latest-public-boundary-ctest.log`, `grounding/latest-plugin-boundary-strict.log`).
- GroundingSAM's distinct floating detector now has a pinned native conversion and loader variant. Independent value/shape provenance auditing passes all 3,581 tensors / 240,437,065 elements (`grounding/fused-conversion-audit.json`); native final detection acceptance is still running. Anonymous exporter masks and broadcast scaffolding above rank four are excluded from runtime parameters; the model retains its learned weights and the first decoder's folded value projection.

### Frozen OCR Vulkan closure and rotation/SAM-HQ evidence — 2026-12-02

- Frozen OCR Vulkan full validation finishes with `verdict=PASS`, 161/161 passing scenarios, empty `failures` / `incomplete_reasons`, clean coverage and `execution_artifacts.unchanged=true` (`build_ocr_vulkan_frozen/Testing/aicore_validation-ocr-paddle-vulkan-full.json`). The earlier scenario-115 compute overlap is qualified by an independent serial rerun: `aicore_validation-ocr-paddle-vulkan-row115-clean.json` also passes both candidates with unchanged artifacts. Its 395 two-second telemetry samples contain only the two serialized ONNX reference children and no foreign compute contexts (`build_app/Testing/parity-continuation/ocr-vulkan-row115-compute-audit-summary.json`). These are full developer-profile numeric/stability results, not a controlled performance or release-profile A/B claim. CUDA retains the prior explicit operator acceptance; CPU remains operator-cancelled.
- SAM-HQ negative-only CPU prompting now accepts the source's valid label-zero prompt. Its restored mask is pixel-exact, score error is 0.000000417, both forwards are identical, and the result remains readable after context destruction (`grounding/samhq-negative-only-source-native-comparison.json`). Positive-only, mixed and box prompt evidence remains recorded above.
- The floating GroundingDINO source variant preserves all five ordered bus detections and all 52 ordered street detections with exact exported integer boxes; maximum score errors are 0.000825465 and 0.001792073. All-query floating errors remain reported separately; exact raw-query agreement is not claimed. The four quantized SwinT/SwinB CPU regressions still pass with bit-exact raw boxes/logits after adding this variant (`grounding/production-grounding-fused-variant-regression-cpu-matrix.json`).
- The original floating detector plus SAM-HQ composition passes all five bus boxes under the existing SAM mask IoU >= 0.98 / score error <= 0.005 gate. Every restored mask is pixel-exact (IoU 1.0), mask-score error is at most 0.000000775, ordered detector labels/boxes agree exactly, and both composed forwards are identical (`grounding/groundingsam-hq-source-native-cpu-comparison.json`). This closes these CPU mask cases; plugin catalog publication and affected GPU acceptance remain separate.
- Rotation output is implemented in the existing worker/UI/native batch options. The OCR owner's existing hull/calipers implementation moves to `CVCoreLib::PointProjectionTools::minimumAreaRectangle`; OCR and annotation now share one implementation. Independent OpenCV checks pass all 1,085 raw floating-corner cases exactly (`grounding/rectangle-geometry-opencv-comparison.json`). Existing OCR crop/DB goldens pass on Qt5 and Qt6. CLI 3.1.0 saves the cropped mixed-prompt rotation with all four integer corners and its direction exactly equal to the unchanged upstream source (`grounding/batch-rotation-source-comparison.json`). The first CLI invocation used the invalid registry identity `anylabeling`; it failed before inference and is retained separately. The corrected native registry identity is `anylabel`.
- Florence-2 CUDA and Vulkan caption smoke tests both match upstream tokens, raw text, processed text and regions exactly (`florence/gpu-smoke-v12/comparison.json`). The full 112-case GPU task matrix is running serially with immutable runtime identity and sampled compute-process checks; no final full-backend verdict is claimed yet (`florence/task-matrix-gpu-v12/comparison.json`). Published model assets, common manifest consumers and final aggregate acceptance remain open; vendor-service acceptance remains operator-deferred.

### Unified model gates and original GroundingSAM catalog — 2026-12-02

- The frozen Florence GPU v12 matrix completed 112 cases: CUDA passes all 56, while Vulkan fails eight bus cases (region proposals, referring-expression segmentation, region-to-segmentation and open-vocabulary detection, each in F32/F16 storage). The failures remain recorded in `florence/task-matrix-gpu-v12/comparison.json`. F32 accumulation alone allowed Vulkan to convert F32 operands to F16. The existing `GGML_HINT_STRICT_F32` at Florence's matrix-operation owner preserves the source operands. All eight failing cases now pass exact tokens, raw/decoded text and ordered regions with two repeated forwards and unchanged runtime files (`florence/vulkan-strict-f32-v13/comparison.json`). This replay is not substituted for the complete new-build matrix.
- Florence's existing native probe now validates pinned model/reference/image/request identities, compares the original framework's tokens/text/regions, and emits typed-output fingerprints plus real warmup-separated p50/p95 timings. The common manifest owns 56 local scenarios (two converted storage formats, two images, fourteen source tasks). The two-row common CPU smoke passes with unchanged execution artifacts (`florence/common-golden-cpu-v14.json`). Full common CPU and serialized CUDA/Vulkan matrices are running in independent frozen build closures; no final full verdict is claimed yet.
- Generated Florence truth remains an external build artifact, not a checked-in model-output fixture. `run_florence2_reference.py --pack-captures BUS_DIR CAR_DIR --upstream CHECKOUT --output BUNDLE` verifies the pinned source task map and capture identities. Repacking the 28 independent captures reproduces SHA-256 `d4a63870fe4292ec9941cda954fb1f09bfd1d99050ba47d54e2dbd3c41f3de0e` exactly. Supply the bundle through the common runner's existing `--reference florence2_golden=PATH` option. Six invalid digest/case/request combinations fail before inference; an independently altered token truth fails after real inference while preserving its mismatch metrics (`florence/reference-rejections-v14/comparison.json`, seven cases).
- The SAM owner catalog now includes the exact local SAM-HQ conversion with a null download URL; all 39 published SAM entries retain their URLs. The grounding owner adds the distinct floating detector and the original `grounding-sam` composition. The plugin reads these owners, defaults to source polygon output, omits source-absent detector scores, supports point/box/cropped rotation paths, and reports the local conversion destination when SAM-HQ is missing. Both Qt majors build the affected targets. Qt5's rebuilt SAM catalog contract passes; the earlier failure used the pre-rebuild test executable and is retained. Qt6 passes the four SAM/grounding/Florence public/catalog CTests; its unavailable optional SAM3 real-asset cases are not counted as inference evidence.
- The prior rotation-bearing Grounding/OpenVision/SAM2 real Run passes three repetitions on each Qt major (`grounding/rotation-qt5-run-repeat3.log`, `grounding/rotation-qt6-run-repeat3.log`). The new original GroundingSAM/SAM-HQ real Run is being repeated independently on both majors (`grounding/hq-real-run-qt{5,6}-repeat3.log`). Final repeat counts are not claimed while those runs remain active.
- The existing grounding native probe now accepts pinned source captures, reports ordered membership/labels, integer-box and exported-score errors, retains raw box/active-logit errors, and supports the common sampling protocol. Eight local common-manifest rows cover SwinT, SwinB, the distinct floating detector and CountGD on street/bus inputs. Source-QInt8 rows keep exact raw equality; floating all-query differences remain explicit. The full CPU common matrix is running (`grounding/common-full-cpu-v16.json`). GPU and release-profile acceptance, public asset publication and final aggregate CTest remain open. The vendor-service check remains operator-deferred.

### SAM-HQ common mask gate and dual-Qt Run closure — 2026-12-02

- Original GroundingSAM real Run passes all three repetitions on Qt5 (366.67 / 437.38 / 459.51 seconds) and Qt6 (366.31 / 377.53 / 345.34 seconds). The workflow first exercises a missing local HQ conversion, then floating-detector/HQ polygon inference, and finally cropped box-to-rotation inference while preserving the preceding object. Evidence: `grounding/hq-real-run-qt5-repeat3.log` and `grounding/hq-real-run-qt6-repeat3.log`. These timings include host contention and are not performance evidence.
- The existing grounding probe now authenticates the segmenter and external source masks, checks the complete prompt request before model loading, and reports ordered membership, box/score errors, minimum restored-mask IoU and maximum mask-score error. Eight new structured local manifest consumers cover seven SAM-HQ prompt cases and the original five-mask GroundingSAM composition. The existing IoU >= 0.98 / score error <= 0.005 gate is preserved. The reference runner can package pinned independent captures through `--pack-captures`; outputs remain external build artifacts. Common backend verdicts will be recorded after execution.
- The final Point Cloud inventory validator passes all 368 entries (247 covered / 114 adapted / 7 explicitly excluded); the repository-wide strict AICore plugin boundary check passes (`build_app/Testing/parity-continuation/pointcloud-map-final.log`, `grounding/common-model-boundary-strict.log`).

### Original GroundingSAM CLI and aggregate gate corrections — 2026-12-02

- The installed CLI-Anything `anylabel` task completes native `ANYLABEL_INFER`
  with `TASK=grounding-sam`, the distinct fused floating detector and the
  catalog-resolved SAM-HQ dependency. The CPU bus result is one 96-point bus
  polygon, with the upstream-absent detection score omitted. The manifest has
  `ok=1`, `failed=0`, `total=1` and `exit_code=0`. Evidence:
  `model-port-inspection/grounding/hq-native-cli-v18-comparison.json` and
  `hq-native-cli-out/bus.json` under the continuation directory.
- The external SAM-HQ reference rejects all seven corrupted-reference cases
  before inference: reference hash, segmenter hash, image hash, upstream pin,
  request, mask hash and mask shape. Evidence:
  `grounding/samhq-reference-rejections-v17/comparison.json` (7/7 PASS).
- Common-runner tests pass 176/176; public-C-header syntax checks pass; C API
  coverage is 1201/1224 (98%). The new common matrix contains 56 Florence rows
  and 16 detector/SAM-HQ rows. These are manifest consumers, not a completed
  three-backend verdict while the actual full runs remain active.
- Aggregate verification found two test-owner errors. CTest ignores a later
  `COMMAND` property, so the Qt6 virtual display prefix now belongs in the
  original test registration. The window recreation case now uses a cleared
  `QPointer` to prove destruction instead of comparing freed allocation
  addresses. Permission-dependent Qt6 tests run as an ordinary user. WeVisOne's
  Run probe uses the public runtime's existing `auto` selection by default;
  its explicit backend argument and all workflow assertions remain intact.
- The first common Florence CUDA run was interrupted after 35 complete rows
  and the first candidate of row 36. The host Qt5 CPU workflow's device
  enumeration opened a 106-MiB CUDA context, which the compute audit correctly
  rejected. No full PASS is claimed for that run. The new `v19` sequence runs
  both complete Florence GPU matrices and both complete grounding GPU matrices
  before starting the host Qt5 aggregate. The independent CPU matrices and the
  CPU-only Qt6 build do not share that GPU lease.
- The local publication review now includes the seven model artifacts and a
  portable independent-source reference archive (28 Florence cases, 16
  detector/SAM-HQ references, all consumed raw arrays/masks). Its SHA-256 is
  `909ead85e19cbf7f7593349d610a841f0bc387a2f94df1dd805cddc8eedede97`;
  all 47 archive members have been read back and checked. Artifacts and member
  hashes remain outside source code in `model-port-inspection/publication-review`.
  No remote publication, stable URL, release-profile or speed claim is implied.


### Complete SAM2 consumers and isolated aggregate repairs — 2026-12-02

- The common manifest now includes 79 native model-port scenarios: 56 Florence
  cases and 23 detector/segmenter cases. The seven additional SAM2 consumers
  cover street point/center/box, inner/edge crop, GroundingSAM2 detector-to-mask
  composition and OpenVision exemplar-to-mask composition. They reuse the
  existing public grounding probe, exact catalog filenames and independently
  captured upstream masks. The unchanged IoU >= 0.98 and score error <= 0.005
  gates pass for all seven CPU rows with both process candidates. Evidence:
  `model-port-inspection/grounding/common-sam2-full-cpu-v21.json` (PASS).
- The existing SAM reference packer now authenticates detector-reference bytes,
  source family, crop parameters and exemplar conditioning before packaging.
  All nine SAM2 corrupted-reference cases are rejected, and the common runner
  suite passes 176/176. Source-framework captures and masks remain external
  build assets, not native-output-derived fixtures.
- The previous v19 GPU and v14 Florence CPU runs were interrupted after finding
  that different report filenames under one parent share the runner's `probes/`
  directory. Their partial reports remain historical evidence. All full v22
  task/backend runs use distinct parent directories, frozen execution closures
  and unchanged numerical assertions. The complete grounding GPU stages now
  contain all 23 consumers. A combined 23-row CPU run follows the scoped CPU
  reports. Full backend verdicts remain pending until those runs finish.
- The ordinary-user Qt6 aggregate completed with 11 failures and one missing-
  asset skip out of 52 tests. It is retained as a failing aggregate, not a pass.
  The cold workspace timeout is the existing missing-WebP-plugin environment
  problem: the repository Docker recipes already declare the package, and
  installing it in this older validation container makes the original cold
  download/workspace case pass three times (8.85/10.74/6.91 seconds).
- The point-cloud UI timeout is a separate fixture-isolation error. Explicit
  organization/application QSettings use NativeFormat, while the fixture only
  redirected IniFormat; an ordinary user hits an unwritable profile and the
  real class-save warning. The existing fixtures now redirect NativeFormat and
  the process initializes temporary native paths before constructing windows.
  Product persistence and error handling are unchanged. Dual-Qt rebuilds and
  complete UI repetitions are being checked. Required real model/input assets
  are copied with byte-hash verification into the independent writable Qt6
  cache; its CMake asset root now resolves there. No host model cache is renamed
  or mutated by permission/negative tests.
- The portable source-truth archive v2 contains 28 Florence cases, 23 grounding
  references and all consumed arrays/masks: 69 members, 488597 compressed bytes,
  SHA-256 `73e3ba7359e93ebae8cd05ea036055c27fcf037c291776d8684357aabdfb4b53`.
  Readback verifies all 68 payload hashes and sizes against its bundle manifest.
  The seven GGUF publication artifacts remain separately prepared for review.
  This is local developer-profile evidence; remote publication, stable URLs,
  complete backend acceptance and release-profile evidence remain open. The
  remote GroundingDINO service regression stays operator-deferred.


### Aggregate repair follow-up and completed CPU segmenter gates — 2026-12-02

- The SAM-HQ CPU common-runner report is complete: 8/8 scenarios pass, with
  empty `failures`, empty per-attempt accuracy failures and unchanged execution
  artifacts (`grounding/common-samhq-full-cpu-v18.json`). It includes direct
  point/box/negative prompting and original floating GroundingSAM composition.
  Together with the separately completed SAM2 CPU 7/7 report, these close the
  two scoped segmenter gates; the full 23-row detector/segmenter report and
  complete three-backend matrix remain pending.
- Real upstream KITTI camera/projection and composited screenshot checks pass
  three repetitions on both Qt majors (`native-kitti-qt{5,6}-repeat3-v24.log`).
  The unmodified seven consumed upstream fixture files are SHA-256 recorded
  in `native-pointcloud-fixture-v24.json`.
- Qt5 repeat testing exposed the complementary settings isolation requirement:
  the camera panel uses default `IniFormat`, while explicit organization settings
  use `NativeFormat`. Existing UI fixtures now redirect both formats to their
  temporary directories. The default-value assertions are unchanged; complete
  UI repeat verification follows the final dual-format fix.
- The real generic Run test now restores the reviewed two-object sample after
  either warm-cache inference or a successful cold detector download. Its old
  conditional restoration let new rectangles leak into the relation-only
  sidecar assertion. The first corrected cold run progressed past that assertion
  and exposed missing private-cache relation text-student/tokenizer assets;
  both pinned local assets have now been copied and hash checked.
- CPU-only Qt6 WeVisOne reached a genuine runtime defect: the decoder queried
  `ggml_graph_plan/compute`, which the CPU registry does not export. The runtime
  now uses its existing `ggml_backend_graph_compute` path for both CPU host-pool
  and device graphs. This deletes the duplicate plan/workspace branch without
  changing graph math. Dual-Qt builds and the strict public boundary check pass;
  real detection/OCR/matting repetitions and the default CPU AICore gate are
  queued. This is not a new numerical or performance claim.

Evidence root for these follow-ups:
`build_app/Testing/parity-continuation/model-port-inspection/grounding/`.
The initial aggregate failures and superseded attempts remain retained.

### Completed settings and cold-cache Run repetitions — 2026-12-02

- With both QSettings formats isolated, the complete point-cloud UI CTest
  passes three repetitions on Qt5 (63.59/69.93/72.97 seconds) and Qt6
  (134.68/134.14/133.40 seconds). The optional real-data case is separately
  enabled and also passes three repetitions on both majors using unchanged
  upstream KITTI bytes. The final evidence is
  `grounding/qt{5,6}-settings-both-ui-repeat3-v25.log` and
  `grounding/native-kitti-qt{5,6}-repeat3-v25.log`.
- The corrected generic Qt6 Run path passes all three repetitions
  (44.43/35.24/35.57 seconds), including a real first detector download followed
  by cache reuse. The downloaded bytes match the original pinned asset hash;
  the private cache is restored afterward. Evidence:
  `grounding/qt6-generic-cold-repeat3-v25.log` and
  `grounding/qt6-final-v25-summary.json`.
- WeVisOne CPU detection/OCR/matting repetitions, full dual-Qt aggregates and
  complete CPU/CUDA/Vulkan native model matrices are still in progress.
  The remote vendor-service regression remains operator-deferred.


### Populated-cache workspace watchdog root cause — 2026-12-02

- The Qt6 aggregate `grounding/final-aggregate-qt6-v25-ctest.log` exposed a
  plugin-workspace crash at 30.60 seconds after the shared vision-model cache
  was populated. This is a failed attempt, not an aggregate pass.
- `grounding/qt6-plugin-crash-gdb-v26.log` locates the main thread inside the
  unconditional 30-second test timer's `std::exit(1)`, while LocalChatEngine
  is still executing the real image description through llama/ggml. Static
  teardown destroys CPU backend state before the active worker has joined.
- The existing workspace test already permits 240 seconds per image/crop
  description and has a CTest outer timeout. The conflicting process-exit
  timer is deleted at its test owner (11 lines removed); every real model,
  caption, persistence and workflow assertion is retained. Normal application
  teardown uses the existing engine post routine. No runtime arithmetic or
  validation threshold changes.
- The Qt5 probe rebuild and the changed source's clang-format check pass.
  Both Qt-major plugin/review three-repeat gates and the corrected aggregate
  remain queued; their reports will determine acceptance. Host runtime tests
  continue to wait for the exclusive GPU matrices.


### Region-description completion queue repair — 2026-12-02

- Removing the conflicting 30-second timer allowed the full Qt6 workspace
  path to expose a second defect: the region completion returned an image
  caption with empty editor/sidecar descriptions. The failed v26 aggregate
  remains at `grounding/final-aggregate-qt6-v26-ctest.log`; its earlier three
  single-test passes do not establish acceptance for this final change.
- The reply callback consumed `m_vlmDescribeTargets` but left the completed
  crop in `m_vlmDescribeQueue`. The next call resubmitted the same crop; after
  targets ran out, the extra reply took the image-level completion branch.
  The object-list/editor refresh was never reached. The owner now removes
  the corresponding crop when consuming its target (one production line).
- The whole-image portion of the existing workspace test now explicitly
  clears the preceding batch operation's object selection. Its image request
  therefore exercises the documented whole-image path, followed by the
  existing selected-crop, editor and sidecar assertions.
- Both Qt builds and real-image/crop repetitions plus configured aggregates
  remain required. The v28 Qt6 queue also builds the existing catalog/probe
  targets before the unchanged WeVisOne LIGHT CPU gate. The v25 CPU attempt
  stopped before inference because those binaries were missing; v27 was
  superseded before it started. No model math or numeric thresholds changed.


### Final crop-queue repetitions and explicit CPU gate scope — 2026-12-02

- The corrected Qt6 plugin/review probes pass three repetitions each in
  `grounding/qt6-plugin-review-repeat3-v28.log`; all original real image/crop
  persistence assertions remain active. The complete 52-row Qt6 aggregate
  is running from this corrected build. The superseded v26 aggregate was
  stopped after its located region-description failure; its partial log is
  retained, not treated as a full verdict.
- The current runner's actual default is a 500 MiB minimal per-task budget.
  WeVisOne exceeds that budget: the v28 unscoped report literally says PASS
  but contains zero inference rows and a `minimal_skipped_tasks` explanation.
  `grounding/wevisone-cpu-v28-empty-selection-receipt.json` explicitly marks
  that report as non-acceptance. The v29 gate selects the existing detection
  and matting Q8 scenario ids with `--full --scenarios` and requires exactly
  two passing results. No runner or production validation manifest was changed.


### Qt6 source-copy audit after PPOCR favorite failure — 2026-12-02

- The v28 aggregate passes the corrected plugin workspace path in 337.79
  seconds, including real crop description persistence. The prior v28
  three-repeat CTest transcript is preserved separately as
  `grounding/qt6-plugin-review-repeat3-v28-LastTest.log`; all three repetitions
  include nonempty generated crop captions.
- PPOCR document testing fails at the unchanged saved-favorite assertion.
  Three standalone runs of the same old Qt6 executable produce FAIL/PASS/PASS
  (`grounding/qt6-ppocr-unmodified-repeat*-v30.log`). The Qt6 copy lacks the
  existing main-worktree `PpocrDialog::refresh/selectRecord` selection-owner
  repair: obsolete deferred-delete widgets retain the selected favorite entry
  point. No new product workaround or relaxed assertion is needed.
- A scoped source hash audit finds 14 different/missing native-source, script
  and converter files (`grounding/qt6-source-closure-differences-v30.json`).
  Besides that PPOCR behavior, the compiled C++ differences are the WeVisOne
  formatting, a SAM catalog comment, the platform export header and an explicit
  assert include. The queued v31 verification waits for v28/v29 to finish,
  synchronizes these exact current files, rebuilds, repeats PPOCR/plugin/review
  three times, reruns all 52 configured Qt6 tests, and executes exactly the two
  existing WeVisOne Q8 CPU consumers. The frozen host numerical closures remain
  unchanged. A final aggregate pass is still pending.


### Florence GPU closure and Qt6 aggregate follow-up — 2026-12-02

- Both complete Florence GPU reports are **PASS, 56/56**: CUDA and Vulkan
  each execute both storage formats, both images and all fourteen upstream
  tasks. Every attempt has exact generated tokens, raw text, decoded text
  and ordered typed regions; failures and incomplete reasons are empty,
  execution artifacts are unchanged, and the serial queue records no foreign
  compute contexts. These remain developer-profile numerical/stability
  results, without controlled performance or publication acceptance.
- The Qt6 v28 aggregate is retained as **50/52 PASS**. The corrected full
  plugin workflow passes in 337.79 seconds. The two failures are distinct:
  the Qt6 source copy lacks the current PPOCR favorite-row owner fix, while
  WeVisOne receives SIGTERM during CPU matting at 350.04 seconds. The signal
  sender is not yet identified; container and cgroup OOM counters are zero.
  The earlier three CPU real-Run passes do not erase this aggregate failure.
- The owned Qt6 source copy is synchronized using the 14-path hash audit.
  The next gate repeats PPOCR/plugin/review and traces WeVisOne signal
  delivery before the complete aggregate. A following gate enables the
  repository's OpenCV/FFmpeg recipe and checks all 55 tests, including the
  three video consumers absent from the OpenCV-disabled configuration.
- WeVisOne's two Q8 CPU scenarios now explicitly select
  `wevisone-vlm-2b-q8_0.gguf` with its projector and F32 decoder. The offline
  list verifies exactly three models plus the pinned input archive and
  expands exactly the detection and matting commands. The earlier v29
  whole-task preflight was intentionally interrupted and remains recorded;
  it is not a failed inference or a passing numerical gate.

Evidence: `florence/common-v22/{cuda,vulkan}/common-full-*-v22.json`,
`remaining-gates-v22-summary.json`, `grounding/final-aggregate-qt6-v28-ctest.log`,
`grounding/qt6-source-closure-differences-v30.json`, and
`grounding/wevisone-cpu-preflight-v33.log`, relative to the model-port evidence
root stated in the latest-status table.

### Grounding division and host memory-pressure follow-up — 2026-12-02

The v22 Grounding CUDA queue was stopped after its first two completed
attempts failed source truth despite successful process exits. The street
case changes the object count; both cases change raw decoder output. The
retained failure evidence is `grounding/common-v22/cuda/probes/` and
`grounding/gpu-v22-interrupted-v34.json`. Florence's two completed GPU reports
remain intact.

The minimal private-session trace compares identical model/image/prompt inputs.
BERT, every Swin block, all input projections, and the first fusion outputs
are byte-identical; image position encoding is the first observed difference
(maximum 4.76837158203125e-7). CUDA's ordinary DIV kernel is compiled with
fast math. Assigning only ONNX graph DIV nodes to the existing source CPU
arithmetic backend restores **all 87 captured observations byte-for-byte**,
including raw final boxes and logits. The fix belongs to the Grounding graph
scheduler; other operators retain their existing backend choices. Evidence:
`grounding/cpu-cuda-stage-comparison-v34.json`,
`grounding/cpu-cuda-encoder-decoder-comparison-v34.json`,
`grounding/cpu-cuda-all-observations-v35.json` and
`grounding/grounding-div-contract-v35.log`. The two production contracts pass.
Fresh full backend reports belong to `grounding/common-v35/{cuda,vulkan}/`;
trace equality alone does not close those gates.

The Qt6 v31 PPOCR/plugin/review repetition stage passes. Its WeVisOne Run
receives SIGTERM again; signal tracing locates an external root sender. The
host `earlyoom` journal identifies the exact host test PIDs in both v28/v31
failures and 32--33 GiB RSS, with available RAM and free swap below 5 percent.
This userspace termination does not increment container/kernel OOM counters.
The journal is retained as `grounding/qt6-wevisone-earlyoom-v36.log`.
The existing host service and desktop processes remain untouched. The v36
queue prepares the existing OpenCV/FFmpeg build, then waits for the numerical
matrices before the large-memory repetitions and the full 55-row single-job
Qt6 aggregate. Final acceptance still requires completed reports.


### Complete Qt6 video build and serialized final queues — 2026-12-02

The OpenCV-enabled Qt6 v36 link failure is traced to a stale AUTOMOC output:
C++ compilation defines `HAS_OPENCV_FACE_CAPTURE`, but the existing
`moc_VideoFrameReader.cpp` still contains the no-OpenCV empty signal table.
Running the existing CMake `cmake_autogen` driver regenerates both signals;
no source workaround or replacement dependency is added. The v38 build passes
all 71 remaining actions and the configured inventory contains all 55
qAnyLabeling rows, including video UI, SAM3 frames and video dataset.

Evidence below is relative to
`build_app/Testing/parity-continuation/model-port-inspection/grounding/`:

- `qt6-opencv-build-v36.log` retains the original unresolved-signal failure;
  `qt6-video-automoc-refresh-v38.log` records regeneration;
  `qt6-opencv-build-v38.log` and `qt6-opencv-test-inventory-v38.log`
  establish the complete built closure and 55-row inventory.
- `qt6-opencv-acceptance-v38-summary.json` waits for the three numerical
  reports before the high-memory WeVisOne repetitions, video/plugin repeats,
  complete serial aggregate and explicit two-scenario CPU common gate.
- `qt5-watchdog-acceptance-v37-summary.json` retains the rejected
  Ninja-style subdirectory target on the host Make build. The corrected v39
  queue derives actual executable targets from the configured CTest inventory
  and requires Qt6 v38 PASS before starting host build/runtime acceptance.

The linked build and inventory are complete. The newly enabled video UI,
SAM3 frames and video dataset tests also pass 3/3 in the v40 smoke run
(`qt6-opencv-video-smoke-v40.log`). The pending complete runtime queues do
not yet establish a dual-Qt aggregate PASS.


### Complete Grounding CPU matrix closure — 2026-12-02

The combined full CPU report passes all 23 consumers with two successful
process attempts per row, empty per-row accuracy failures, empty global
failures/incomplete reasons and unchanged execution artifacts. Evidence is
`grounding/common-v22/cpu/common-full-cpu-v22.json` under the established
`model-port-inspection` root. The interrupted outer waiting wrapper is not
reported as a successful process: `report-reconciliation-v40.json` verifies
the independent child's complete report and retained final PASS log.

This covers four detector variants, direct SAM-HQ and SAM2 prompting/cropping,
and original GroundingSAM, GroundingSAM2 and OpenVision compositions. Raw
SwinT/SwinB boxes and active-token logits are exact; the floating detector and
CountGD retain their declared typed-output gates rather than claiming raw
query-order identity. CUDA/Vulkan grounding and the complete Florence CPU
report remain in progress.

The host Qt5 plugin plus all 43 configured native test executables also build
successfully (`grounding/qt5-all-targets-build-v40-summary.json`). Qt6's
OpenCV-enabled plugin and video executables resolve all libraries and load
only Qt6 (`grounding/qt6-opencv-linkage-v40.json`). These are build/linkage
results; the complete serialized runtime aggregates are still pending.


### Florence complete three-backend source-truth closure — 2026-12-02

Florence's full CPU report now passes 56/56 consumers. Combined with the
retained CUDA and Vulkan reports, each backend has 56 passing rows, two
successful process attempts per row, empty accuracy/global failures and
incomplete reasons, and unchanged execution artifacts. All source text,
generated tokens and structured regions match the independent reference.
Both F32 and F16-storage/F32-compute variants cover fourteen tasks on two
images. Evidence is `florence/common-v22/{cpu,cuda,vulkan}/common-full-*-v22.json`
and `florence/three-backend-closure-v40.json` under the established evidence root.

This closes the Florence developer-profile numerical and stability matrix.
It does not establish a performance improvement or a release-profile A/B.
Grounding CUDA/Vulkan, final complete dual-Qt runtime aggregates and public
model/catalog download closure remain open. The remote vendor service remains
operator-deferred.


### Task-owned publication consumers and refreshed final queues — 2026-12-02

Florence and Grounding public preset entries now expose a borrowed nullable
`download_url`. Their owning catalogs leave all six new preset URLs null
until the exact reviewed artifacts are published. The existing catalog dump
and qAnyLabeling model projection consume those fields directly; the existing
shared downloader, digest verification and task cache paths remain the owners
of preparation. SAM-HQ already has the corresponding nullable catalog field.
No placeholder publication URL or second plugin model table is introduced.

The affected Qt5 and Qt6 plugin/catalog/contract targets build successfully.
Qt6 public task contracts pass 2/2; the headers also compile as C11. Strict
plugin boundary and changed-code formatting checks pass. The Qt6 catalog
exports the existing 691 published rows with valid HTTPS URLs and digests,
and advertises zero unpublished model URLs. Evidence is retained under
`model-port-inspection/grounding/`: `catalog-url-build-qt5-v41.log`,
`catalog-url-build-qt6-v42.log`, `catalog-url-contracts-qt6-v43.log`,
`catalog-url-public-c11-v43.log`, `catalog-url-boundary-v43.log`,
`catalog-url-export-qt6-v43-summary.json` and
`qt6-catalog-url-source-copy-v43.json`. Final formatting-only catalog rebuilds
also pass on both Qt majors.

The idle v38/v39 acceptance waiters were superseded before inference began.
The current Qt6 v43 queue covers the current source/build closure and waits
for the numerical matrices, then runs the high-memory repetitions, full
55-row aggregate and explicit WeVisOne CPU scenarios. Host Qt5 v44 follows
Qt6 PASS. The frozen Grounding GPU v35 matrix remains independent of these
builds. Actual publication, immutable download URLs, common fixture/catalog
registration and real cold-download/warm-cache checks remain required.


### Download preparation owner and backend composition — 2026-12-02

The successful-download callback now resumes the existing `runDetection()`
preparation path for primary and dependency models alike. The direct-inference
bypass, dependency flag and all assignments to that flag are removed. This
ensures that primary-file readiness cannot bypass a missing SAM partner.
Both Qt plugin builds pass. The current Qt6 real cold-download/warm-cache Run
path passes three repetitions (95.21 seconds), with downloaded bytes matching
the original pinned SHA-256 and unchanged execution artifacts:
`grounding/qt6-download-resume-cold-v46-summary.json`. The separate final Qt5
queue includes an isolated cold-cache repetition without modifying the user's
shared model cache. Unpublished Grounding assets still require publication
before their own cold-download acceptance can execute.

The complete frozen v35 CUDA report retains eight passing detector consumers
and fifteen segmentation failures before inference. Their cause is a comparison
between canonical `cuda` and the SAM display name `CUDA0`. Composition exchanges
host images, typed boxes and host masks between independent task contexts;
there is no shared accelerator tensor requiring device identity. The unnecessary
same-backend restriction is deleted, and the probe records the actual segmenter
backend. The v46 CPU two-scenario SAM-HQ/SAM2 smoke passes; GPU smoke and complete
GPU matrix acceptance remain in progress, with unchanged accuracy thresholds.

All 77 changed AICore and qAnyLabeling code files match the independent Qt6
source copy (`grounding/qt6-final-source-audit-v46.json`). The current Qt6 v47
closure builds and registers all 55 tests, then waits for numerical PASS before
high-memory WeVisOne repetitions, repeated video/plugin tests, the full runtime
aggregate and the explicit CPU common gate. Host Qt5 v48 follows Qt6 PASS.
Both final queues snapshot runtime artifacts before execution and require
unchanged content afterward. Superseded idle waiters and failed reports remain
recorded separately; queued work is not reported as completed acceptance.


The v46 segmenter smoke now passes all two-scenario rows on CPU, CUDA and
Vulkan, with two successful process attempts per row. Actual recorded SAM
backends are CPU, CUDA0 and Vulkan0; 380 compute audit samples contain no
foreign compute context (`grounding/segmenter-three-backend-closure-v46.json`).
The complete 23-row GPU reruns are `grounding/common-v47/{cuda,vulkan}/`.

The final Qt6 v49 queue overlaps only ordinary CPU tests with the exclusive
GPU matrix. Its CMake cache has CUDA/Vulkan disabled and its container has no
GPU device mappings. It runs 54 regular registrations first, then waits for
numerical PASS before the deferred WeVisOne registration, repetitions and
explicit common CPU scenarios. Their checked disjoint union covers the exact
55-row inventory. Host Qt5 v50 follows Qt6 PASS and includes a real isolated
cold-download/warm-cache check. Idle v47/v48 waiters were superseded before
runtime testing; their interruption receipts remain retained.

### Filename-focus compatibility correction — 2026-12-02

The Qt6 v49 regular aggregate blocked in the existing point-cloud task-dialog
save-labels case. The visible chooser had the correct directory but no filename.
The independent v51 reproducer confirms that Qt preserves a focused filename
edit in `QFileDialog::selectFile()`; directory-loaded retries alone also fail.
Feature 28 now moves focus to the dialog before selecting the requested path.
Save, open and directory probes pass on both Qt majors, with one completion
callback each. The failed aggregate and screenshot remain retained; no timeout
or assertion is relaxed. Rebuild/three-repeat UI and complete runtime acceptance
now use the Qt6 v52 and host Qt5 v53 queues. The v47 frozen GPU numerical queue
is independent of these Qt artifacts and remains active.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/grounding/`:
`file-dialog-before-qt6-v51.log`, `file-dialog-focus-qt6-v51.log`,
`file-dialog-after-qt{5,6}-v51-summary.json`,
`qt6-pointcloud-modal-v49.png`, `qt6-pointcloud-blocked-v49-interruption.json`,
and the v52/v53 queue summaries. Final runtime PASS is still required.


The current v52 OpenCV-enabled Qt6 closure now passes `test_qt_compat` and
all seven focused registrations three consecutive times (323.15 seconds):
point-cloud UI, plugin, review status, PPOCR document, video UI, SAM3 frames,
and video dataset. Each point-cloud repetition passes 155 cases; its separate
KITTI capability case remains covered by the explicit v25 native-fixture
repetitions. The Qt5 plugin, all 43 test executables and QtCompat test rebuild
also complete successfully (`grounding/qt5-focus-build-v51-summary.json`).
The v52 regular 54-row aggregate is running; the deferred WeVisOne row,
explicit CPU model scenarios and final Qt5 aggregate remain pending.


The Qt6 v52 regular aggregate now passes all 54 selected registrations in
712.27 seconds, including the real GroundingSAM-HQ Run (286.22 seconds).
`grounding/qt6-regular-closure-v55.json` confirms that all 65 snapshotted runtime
artifacts remain unchanged. The complete 55-registration claim still waits for
the serialized WeVisOne registration, repetitions and explicit common CPU
scenarios after the GPU numerical queue; host Qt5 v53 remains queued.

### Complete CUDA numerical readback — 2026-12-02

The frozen v47 Grounding CUDA full matrix finishes all 23 rows, with two
successful process attempts per row and stable repeated inference. Its verdict
is FAIL: 21 rows pass, while `grounding-samhq-bus-negative` has mask IoU
0.9588487380189534 against the unchanged 0.98 floor, and
`grounding-sam2-street-point` has mask score error 0.00577583909034729 against
the unchanged 0.005 ceiling. Their CPU controls pass (negative-only IoU 1.0;
SAM2 score error 0.0034718215465545654). The report is
`grounding/common-v47/cuda/common-full-cuda-v47.json`; the queue receipt records
7509.077 seconds, unchanged runtime artifacts and no foreign compute contexts.
Vulkan continues independently. The private v58 boundary diagnostic captures
encoder features and replays them through the decoder to separate encoder
arithmetic from decoder precision before choosing a production fix. No
threshold or source reference is changed. Qt6 v52 and Qt5 v53 final acceptance
queues remain pending until the corrected numerical gate passes; the completed
Qt6 54-row regular aggregate remains focused evidence for its recorded build.

### Vulkan interruption correction — 2026-12-02

The v47 Vulkan run was interrupted after three complete detector rows and one
attempt of the fourth. An owned host CPU boundary diagnostic initialized a
102 MiB CUDA context while loading the CUDA-linked AICore, so the exclusive
GPU audit correctly terminated the matrix. This is an execution overlap, not
a Vulkan numerical verdict; no full Vulkan pass is claimed. The frozen files
remain unchanged. `grounding/vulkan-v47-interruption-v58.json` records the
cause and affected PID. Host CPU diagnostics now run before GPU diagnostics,
and a complete Vulkan rerun is required after the numerical correction.

### Attention precision diagnosis — 2026-12-02

Private v58 encoder-feature replay separates the two CUDA failures: replaying
CPU features makes SAM2 score error pass at 0.001348644, while SAM-HQ remains
below its mask IoU floor. F32 accumulation alone does not repair either path.
The isolated v59 manual F32 attention experiment passes the unchanged gates:
SAM-HQ negative-only mask IoU 0.999526995 / score error 0.000062078 and SAM2
street-point IoU 0.998051062 / score error 0.002891928. The subsequent optional
SAM-HQ accumulation experiment was interrupted by an unrelated Qt5 annotation
process initializing a CUDA context; only the owned diagnostic process group
was stopped. These are completed individual experiments, not a complete matrix
PASS. See `grounding/sam-boundary-v59-partial-readback.json` and its retained
compute audit. A scoped encoder/decoder experiment precedes any production
change and complete three-backend revalidation.

### Authorized model publication — 2026-12-02

The operator supplied the Asher-1 Hugging Face account and authorized creating
a model repository. `Asher-1/AnyLabeling-GGUF` has been created and the seven
exact-byte GGUF files, converter snapshots, source notices and portable truth
bundle are uploading. Publication remains unverified until the receipt records
the immutable commit and anonymously verified remote sizes and SHA-256 values.
Receipt: `publication-review/publication-v60-receipt.json`.

### SAM2 reuse audit and continuation hold — 2026-12-02

The user requested a full reuse audit before implementation/publication
continues. The baseline already implements SAM2/SAM2.1 in the shared SAM task.
All 31 corresponding catalog rows, download URLs and SHA-256 entries are
unchanged; the consumed large F16 model hashes to the original Hugging Face
asset. Grounding composition accepts an existing `aicore_sam3_ctx*` and calls
`aicore_sam3_segment_pvs_rgb()`. There is no new SAM2 engine, converter or task
library. SAM2 composition and source-reference validation are existing-task
consumption, not a model port. The new SAM-HQ weights require a distinct ViT-L
and HQ feature branch, implemented as a variant in that existing owner.

Acceptance is blocked by three current findings: the unconditional manual F32
attention call in the existing Hiera encoder; `-ffp-contract=off` applied to
the entire shared SAM translation unit; and the full SAM glob sending HQ to a
generic probe that requires a tracker, which HQ correctly does not provide.
The first two changes affect old callers beyond the explicit float-resize
adapter and lack complete regression/performance A/B. The latest frozen v63
smoke passes both CUDA rows, but the Vulkan SAM2 source case fails twice at
score error 0.007557004690170288 > 0.005. This is not proof that the original
SAM2 implementation was defective or that the attention change caused the
Vulkan failure; that causal comparison has not been performed.

The reviewed inference code remains intact. Upload is paused; the new model
repository has only `.gitattributes` visible and no committed model files.
The seven prepared assets contain no SAM2 model. The detailed
reuse audit (`build_app/Testing/parity-continuation/model-port-inspection/reuse-audit-v67/REUSE_AUDIT.md`, a historical local receipt unavailable in this checkout)
records the source/model comparison, numerical evidence, bounded adapter/HQ
justifications and required corrections.

### Scoped SAM reuse compatibility implementation — 2026-12-02

Primary-source research and local isolation experiments selected an explicit,
immutable SAM2 execution profile in the existing AICore SAM owner. Native is
the default; qAnyLabeling selects X-AnyLabeling's floating Pillow preprocessing
and source-sensitive F32 matrix operands/accumulation. The existing strict-F32
backend route is reused. No second SAM2 engine, converter, task library or
weight repository was introduced; the original 31 SAM2 URLs/digests remain.

R1's unconditional Hiera precision change is removed from the native path.
R2's shared `sam3.cpp` floating-point compilation override is removed; source
normalization lives in the existing `source_math.cpp` owner with retained ONNX
golden tests. R3's generic tracker probe excludes HQ and a mandatory dedicated
source-mask consumer covers its model. The video model list also excludes HQ,
whose tracker creation continues to reject the unsupported capability.

Qt5/Qt6 affected targets build; C11 public headers, strict plugin boundaries,
177 runner tests, both majors' four focused contracts and a two-forward Qt6
OpenVision worker pass. Frozen v69 Vulkan smoke passes both original gates in
two independent attempts: SAM2 street-point IoU 0.9983237827934355 / score error
0.0032931864261627197; HQ negative IoU 0.9992432739213275 / score error
0.000048220157623291016. Thresholds and independent goldens are unchanged.

Complete 23-scenario CPU/CUDA/Vulkan acceptance, native original/candidate LIGHT
comparison and final Qt5 model paths are still running; this entry is not a
complete acceptance claim. Publication remains paused pending final readback.
Research and reproducible evidence:
`build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/RESEARCH.md`
and its `v69/` receipts; full matrix outputs are under
`grounding/common-v69/` (CPU-only Qt6 container outputs under
`build_app/Testing/facet_contour_ab/gpu-native-linux/qt6-noble/sam-reuse-v69-results/`).


### SAM reuse final-source CPU and Qt readback — 2026-12-02

The frozen v69 source-profile CPU matrix passes all 23 scenarios, with two
independent process attempts, one warmup and two measured inferences per
attempt; its failure list is empty. SAM2's minimum mask IoU is
0.9913456405068982 and maximum mask score error is 0.002624034881591797;
SAM-HQ's minimum mask IoU is 1.0. The CPU execution closure's 24 file hashes
remain unchanged. Final Qt6 Grounding/HQ real Run registrations both pass
(347.19 seconds), with the target HQ model and two actual forwards confirmed
in the retained detail log and no missing-resource skips.

The native original/candidate comparison separately passes both declared LIGHT
SAM2 Q8 models on CPU/CUDA/Vulkan: all six mask hashes and numeric metrics are
identical. This is focused regression evidence, not a full 31-model runtime
or controlled performance claim. The final complete GPU matrices use the
captured four-thread source conditions; an independent eight-thread source
capture explains the retained interrupted thread-mismatch experiment without
changing production code, reference captures or thresholds. CUDA/Vulkan full
acceptance and the queued final Qt5 distinct-frame video still remain pending.

The official HQ-SAM 2 and alternative portable C++ runtimes were also checked.
HQ-SAM 2's distinct Hiera HQ checkpoint cannot substitute for the pinned ViT-L
HQ preset. The existing AICore owner and published SAM2 bytes remain the
selected integration boundary. Reviewable evidence and explicit limits:
`build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/v69/FINAL_ACCEPTANCE.md`
and `acceptance-summary.json`. Publication remains paused.


### Official model inventory and UI continuation — 2026-12-02

The active local upstream pin is X-AnyLabeling-GGML
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. Resolving its model registry
through every referenced auto-label config yields 204 model configurations
and 91 adapter types: 193 configs reference ONNX weights, one references a
TensorRT engine, seven use `.pt`/`.pth` files only, and three have no direct
weight-file path. Florence-2 is one of those three, but its
`microsoft/Florence-2-large-ft` Hugging Face ID is a local inference checkpoint
and remains a GGUF migration target; GroundingDINO API and Remote Server are the
two service-only entries. This count is distinct from the current 691 GGUF asset
rows across 29 AICore owners, because catalog rows include quantizations and
dependent files. `MODEL_MATRIX.md` now lists the exact per-type denominator
and counts; its older `served-by-equivalent` dispositions are explicitly
historical and do not close any current exact-checkpoint row.

No ONNX Runtime or TensorRT shared library is present in the frozen v69
`libAICore.so`; inference uses GGML. The OCR source converter and face model
path nevertheless preserve ONNX-derived graph programs and interpret them by
building GGML operations. This is not ONNX Runtime inference, but it leaves
model topology dispatch in production. Under the user's native migration
requirement, those interpreter paths remain open: converters may read ONNX,
while production sessions should construct fixed GGML graphs from the selected
model architecture and weights. Do not call the OCR or face rows fixed-graph
native migrations until the runtime interpreters are removed and parity gates
remain green.

The previous “equivalent catalog family” rows in `MODEL_MATRIX.md` are now
workflow compatibility notes only. They do not close exact upstream model
coverage. Every local upstream checkpoint must map to its architecture-specific
GGUF, catalog digest/cache row, public AICore consumer, source-truth tests on
CPU/CUDA/Vulkan, and a selectable UI entry. The two service-only entries are
tracked separately; Florence-2 remains in local migration scope. The baseline
model matrix and exact scope are recorded
in `MODEL_MATRIX.md`.

The panel's workbench position above the canvas matches upstream. Upstream
model selection adds provider groups, search, favorites, custom config loading,
and downloaded-file actions. The current C++ selector is a flat task-family
combo paired with quantization/backend controls. The UI continuation is to add
catalog-derived search/grouping and exact GGUF model selection without creating
a parallel model table or accepting ONNX/TensorRT model files. Florence,
GroundingDINO, OCR, SAM and WeVisOne task controls remain conditionally visible
for their owning model.

Remote GroundingDINO real-service verification remains deferred by the user's
explicit prior choice. The current process has no configured
`GROUNDING_DINO_API_TOKEN`; local protocol fixtures do not substitute for a
vendor-service pass.

### 2026-12-02: Catalog-derived model picker continuation

The upstream `main` ref currently resolves to the same `52017c623014d5c8f23bce90761d9f1df9a8a9e1` commit as the local GGML baseline; its resolved `models.yaml` still has 204 entries and 91 adapter types. No new source adapter denominator was found in this live recheck. qAnyLabeling now adds a searchable task/family/exact-GGUF dialog, persistent per-file favorites, and exact quantization selection, all projected from its existing AICore catalog-backed model records. The test exercises the Florence exact-file selection. Qt5 window execution and actual Qt6 compilation are pending; download-state controls and a GGUF-only custom-model workflow are still open. This changes model navigation only and does not claim new checkpoint ports.

Follow-up audit: the browser also projects the existing GroundingDINO API and
Remote Server pseudo-model records, so both official service entries remain
selectable through their current owners. The plugin-window test now checks both
service selections and task-specific GroundingDINO API controls. The existing
`ChatModelPopup` was reviewed for reuse: it owns provider-specific string IDs,
vision metadata and a provider/favorites two-section list, while annotation
selection requires task → family → exact filename and task-specific routing.
That row/popup contract cannot express the model hierarchy without replacing
the chat selection behavior, so the annotation browser keeps its Qt tree owner.
The Qt gates remain pending until the updated plugin test executes.

### Picker validation correction — 2026-12-02

The catalog picker now builds on Qt5 and Qt6. The updated Qt6 plugin-window
test passes its exact-file, service-route, task-control and catalog-shape
assertions. It verifies that local picker leaves are `.gguf`, the two service
rows remain pseudo-models, and a family/filename pair cannot resolve to two
different tasks. The Qt5 build passes; its heavyweight plugin-window test is
still running the cached-model integration path. The original chained
`QStringBuilder` form failed Qt5 compilation and crashed during Qt6 model-tree
construction; explicit string appends fix both. The task picker does not add
ONNX or TensorRT model loading, and downloaded-state/file-management controls
remain open under the shared AICore catalog/cache ownership.


### Final picker-test outcome — 2026-12-02

The Qt5 cached-VLM window test reached its 1200-second timeout during AI
Describe and returned no assertion verdict. With CLOUDVIEWER_DATA_ROOT set to
a fresh isolated empty directory, the Qt5 plugin-window test passed the
picker and catalog assertions in 1.78 seconds. The corresponding Qt6.4.2 test
passes in 1.47 seconds. Exact GGUF selection, task/family hierarchy, service
routes and task-specific controls are verified on both Qt majors; the
cached-model Qt5 inference path remains unverified by this window test.


### Final scoped Vulkan fix and dual-Qt workspace readback — 2026-12-02

OpenVision F32 now uses the existing strict-F32 matrix operand hint at its
GGML graph owner. This resolves both stable Vulkan 2 px bus failures to 0 px
without changing the original <=1 px gate. Every manifest consumer of this
checkpoint passes on CPU, CUDA and Vulkan (three scenarios each, two independent
process attempts each, unchanged execution artifacts). Shared SAM2 inference
and published SAM2 weights are reused. The scoped result does not replace the
frozen v69 23-row matrix with a fresh full-final-binary qualification.

The model-picker cache path now reuses task directories rather than the first
model's complete filename, and its existing test distinguishes valid-looking
and malformed cache-display fixtures for two same-task files. Qt5 5.15.2 and
Qt6 6.4.2 build and pass real-GL workspace checks. Three populated-cache
repetitions per major also pass stored image/region VLM description assertions;
the old Qt5 cached-window timeout does not reproduce under xvfb/xcb. These
workflow fixtures do not measure caption quality. Evidence and source hashes:
`build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v81-scoped-strict-f32/`
(`receipt.json`, `cached-workspace-receipt.json`, `runtime-contract-readback.json`).

The inventory extractor now pins the requested source commit 52017c623014d5c8f23bce90761d9f1df9a8a9e1
and its 31 existing tests pass. The new structural receipt enumerates all
204 configs / 91 adapters; manifest dependency declarations are not promoted
to proven executable consumers. The checkpoint bindings, custom GGUF import,
cache-file management, fresh full release acceptance and publication remain
open. Runtime linkage contains GGML and
no ONNX Runtime or TensorRT inference dependency. ONNX-derived GGML operations
remain GGML inference; the source serialization format alone does not justify
rewriting that existing owner. Vendor-service acceptance remains explicitly
operator-deferred with no process token and no live-service PASS claim.

## Exact RF-DETR source continuation — 2026-12-03 (v92–v94)

The existing RF-DETR GGML owner now accepts pinned X-AnyLabeling Nano, Small,
Medium, Base and Base-COCO exports through five local F32 catalog entries.
The offline converter verifies source/config/template digests, reconstructs
QKV tensors, omits training groups, and preserves the Base export's fixed
position grid and pruned backbone. Application inference uses the public
typed AICore API and native GGML; ONNX Runtime is limited to the truth probe.

Nano/Small/Medium pass nine CPU scenarios (18 process attempts), including
positive bus images, explicit negative synthetic images and exact ordered
300-result low-threshold comparisons. F32 convolution inputs correct the
source-profile drift caused by the stock F16 im2col operation; the legacy
model path retains its previous numerical choices. Qt5 and Qt6 each pass
the three RF-DETR registrations three times. The expanded five-checkpoint,
15-scenario CPU gate is running; Vulkan/CUDA wait behind the active full
Grounding and OCR gates. Evidence is under
`build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v91`,
`rfdetr-v93` and `rfdetr-v94`.

The current structural inventory binds 15 of 204 configurations across the
91 adapter types. These are dependency declarations, not 204 completed model
ports. Official RF-DETR Large has a 768-channel backbone and two projector
levels (80/20), unlike the existing same-name 384-channel single-level GGUF;
its SHA-pinned topology receipt remains separate from implemented ports.
Publication and live vendor-service acceptance retain their existing status.


## Exact RF-DETR detection and legacy compatibility checkpoint — 2026-12-03 (v97)

All six official Nano, Small, Medium, Base, Base-COCO and Large detection
exports now have local F32 conversions in the existing RF-DETR GGML task.
Large reuses that owner with its verified 768-channel backbone, P3/P5
projectors and 24-head/two-level/four-point cross-attention. There is no
application ONNX Runtime or TensorRT inference dependency. All 18 selected
CPU source-truth scenarios pass (36 successful process attempts), with
unchanged score/box/rank gates. The three RF-DETR CTest registrations pass
three repetitions on both real Qt5 and Qt6 runtimes. All 44 previously
published models retain bit-exact CPU typed boxes, scores and binary-mask
digests against the preceding frozen runtime, including repeated padded-BGR
inputs. This is scoped numerical/compatibility evidence, not a performance
or full-release claim.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v97/cpu-completion-receipt.json`,
`legacy-compatibility-receipt.json` and `gpu-receipt.json` in the same folder.
Vulkan/CUDA use the latest v97 frozen runtime and remain queued after the
full Grounding, D-FINE and OCR gates. Older RF subset GPU queues were
superseded before GPU execution; their completed CPU receipts remain intact.
The structural inventory now binds 16 of 204 configurations, across the
91 upstream adapters; these declarations do not establish 204 completed
ports. RF-DETR Seg-Preview is the next exact export under inspection.
Custom GGUF import/file-management retains the v88 dual-Qt acceptance.
Publication remains paused and real vendor-service verification remains
explicitly deferred by the operator.

## Exact D-FINE segmentation continuation — 2026-12-03 (v130–v131)

All five pinned upstream D-FINE-seg N/S/M/L/X exports now have local F32 GGUF
conversions in the existing D-FINE GGML owner. Source/configuration hashes,
asset digests, public catalog capabilities and 15 numeric manifest scenarios
are registered. There is no ONNX/TensorRT inference dependency in the application.
The public image/mask ABI retains caller-owned buffers and actual row strides.

The complete 23-row CPU matrix passes 46 independent process attempts:
eight detection scenarios plus three segmentation scenarios per model
(positive bus, original gate image, and bus at confidence 0.01). Segmentation
has exact ordered boxes, maximum score error 4.873e-6 and minimum mask IoU
0.99990485; count/classes and repeated padded-BGR detections/masks agree.
The score/box/mask gates remain 0.005 / 1.5 px / 0.99.

The initial N-model discrepancy was in the offline reference: ONNX Runtime
1.28's PadFusion replaced explicit zero padding before MaxPool with implicit
pool padding, changing negative boundary activations. An isolated negative-input
reproducer fails in 1.28 and matches ONNX zero-padding semantics in 1.32.
The segmentation probe requires ORT >=1.32 and records its version. The failed
old-reference metrics and minimal reproduction are retained under
`model-port-inspection/dfine-seg-v128-trace/reference-padding-reproduction.json`;
no GGML arithmetic was changed to emulate that reference defect.

Qt5 and native Qt6 pass the D-FINE public contract and real annotation workflow
three times each: polygon/rectangle selection, source IoU 0.7, mask fineness,
Replace/preserve behavior and detection-only control visibility. The existing
CLI-Anything path advertises `TASK=dfine-segment`; real polygon/mask and rectangle
exports pass, and unsupported rotation output fails explicitly. Shared mask
polygon conversion reuses the RF-DETR path. A catalog-name grouping fix also
makes the non-quantization-suffixed D-FINE variants individually selectable.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/dfine-seg-v130/`
contains `cpu-completion-receipt.json`, `dual-qt-cli-receipt.json`, the CPU
validation report, CLI receipts and Qt repeat logs. Vulkan/CUDA 23-row runs are
queued after the existing RF GPU matrix with an immutable runtime, probe,
manifest and runner. These queued rows are not PASS. Dataset-level accuracy,
publication and native Windows/macOS acceptance remain open.

The regenerated inventory has 22 exact source-checkpoint declarations out of 204
configurations / 91 adapters. Declarations do not establish completed
consumer/UI/backend/release acceptance: `complete_upstream_parity=false` and 204
missing qualified consumer bindings remain. Earlier detection-only descriptions
of unimplemented D-FINE segmentation are historical and superseded by this
checkpoint.

## RF-DETR change-scope audit and regression correction — 2026-12-03 (v134–v144)

The large RF-DETR change was an extension of the existing AICore task, not a
second engine. The preceding `968a267c0` change touched 20 task files
(968 insertions / 421 deletions). That scope contains necessary export adapters,
but the source-arithmetic condition was broader than its demonstrated need.

| Change | Required evidence / decision |
|--------|------------------------------|
| Exact official checkpoints | The six detection exports and Seg-Preview have different source weights/configurations from the previously published same-family GGUFs. The offline converter pins ONNX and YAML hashes and preserves fixed position grids, pruned blocks and source output semantics. Reusing the old filename/family alone would not establish exact migration. |
| Large topology | Its 768-channel backbone, P3/P5 projectors and 24-head/two-level/four-point cross-attention require extensions in the existing loader/projector/decoder. The old same-name 384-channel, single-level asset cannot substitute for this checkpoint. |
| Input/output adaptation | The source resize/normalization, global class/query TopK and Seg-Preview mask-logit resize belong to the existing image/postprocess/segmentation owners. No parallel public ABI, plugin model table or inference library was added. |
| Broad arithmetic routing | Binding fused source reductions to every `XAnyLabeling` model unnecessarily changed the six detection graphs. This was over-scoped. `Config::uses_fused_source_math()` now limits that path to the segmentation export; detection uses the established GGML operators. |
| Detection attention scaling | Tensor/graph comparison against the accepted frozen v97 runtime found an additional K scaling absent from that baseline. Restoring Q-only scaling recovers the strict CPU detection ranks. Mathematical equivalence does not imply identical rounded TopK results. |
| GPU F32 operands | Source F32 graphs now use the existing `GGML_HINT_STRICT_F32` on F32 matrix products. The default GPU F16 operand conversion caused materially different boxes on earlier Vulkan runs. This precision choice does not yet close all CUDA ordering failures. |

The narrowed implementation passes all 21 selected official-export CPU
scenarios (42 independent process attempts), with unchanged count, ordered-label,
score, box and mask gates. All 44 previously published GGUFs retain bit-exact
CPU typed boxes/scores and binary-mask digests against the earlier frozen
baseline. The relevant C ABI/plugin/real D-FINE annotation checks pass three
repetitions on Qt5 and native Qt6. These are numerical/compatibility results;
no speedup or complete RF-DETR GPU acceptance is claimed.

CUDA Base at confidence 0.01 still fails the strict 300-candidate ordering gate:
two pairs exchange ranks (four positions). Diagnostic same-class box matching
accounts for all 300 candidates, with maximum matched score error 1.038e-5 and
box error 0.166 px, but **does not replace the failed ordered comparison**.
CPU/CUDA trace differences are visible already at patch embedding and grow
through the backbone. Separate strict LayerNorm/Softmax experiments did not
resolve the rank failure and were not added to production. Full Vulkan/CUDA
matrices are executing from the v142 frozen closure.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v142/`
contains `cpu-completion-receipt.json`, `legacy-compatibility-receipt.json`,
`dual-qt-receipt.json` and `cuda-base-diagnosis/rank-diagnosis.json`.
The independent hint experiments and tensor comparisons are retained in
`rfdetr-v146-hints/` and `rfdetr-v147-trace/`. Application inference links no
ONNX Runtime or TensorRT library; those frameworks remain offline references.

## D-FINE complete backend checkpoint — 2026-12-03 (v140)

The fixed runtime now passes the complete 23-scenario matrix on CPU, CUDA
and Vulkan: eight detection scenarios and fifteen segmentation scenarios for
N/S/M/L/X, with 46 successful independent process attempts per backend.
All reports retain the original count/rank/score/box/mask limits, empty
failures and unchanged runtime/probe/manifest/runner artifacts. The resolved
devices are `cpu`, `CUDA0` and `Vulkan0`; minimum segmentation mask IoU is
0.99990485 / 0.99973126 / 0.99982735 respectively (limit 0.99).

Two owner-level fixes were necessary. Folded constant uploads and the
ReduceMax identity tensor now carry `ggml_set_input`, preventing the Vulkan
scheduler from leaving a view's base unallocated. The existing strict-F32
matrix-product hint prevents GPU operand downconversion from changing
low-confidence TopK/NMS membership. No backend skip, numeric-limit change or
application ONNX/TensorRT dependency was introduced.

The earlier v130 CUDA report resolved CPU in all 23 rows and is explicitly
invalid as CUDA evidence. v136 repaired allocation but still failed all five
low-threshold segmentation cases on each GPU; those failed records remain.
The probe now rejects a requested/resolved backend mismatch. The final receipt
is `build_app/Testing/parity-continuation/model-port-inspection/dfine-seg-v140/final-acceptance.json`.
Dataset accuracy, native Windows/macOS, publication and controlled performance
acceptance remain separate open gates.


### RF-DETR full GPU readback — 2026-12-03 (v142 frozen runtime)

The complete 21-scenario runs have finished: CPU 21/21 PASS, CUDA 17/21
PASS, Vulkan 20/21 PASS. The CUDA failures are Small, Base, Base-COCO and
Large at confidence 0.01; Vulkan fails Medium at that threshold. Actual
devices are CPU / CUDA0 / Vulkan0 and execution artifacts stayed unchanged.
Seg-Preview's three scenarios pass on every requested backend.

Offline same-class box assignment is retained strictly as diagnosis: all
300 CUDA detections can be paired within the existing score/box limits,
but their ordered results differ. Vulkan Medium pairs only 299/300 by
class, so the remaining failure also affects the TopK membership boundary.
No candidate reordering by source outputs, CPU fallback, assertion change
or acceptance through assignment was introduced. Full acceptance remains
FAIL. Receipt: `build_app/Testing/parity-continuation/model-port-inspection/rfdetr-v142/full-backend-readback.json`.

The common v144 Grounding CUDA/Vulkan queue has now started. Its selected
OCR CUDA leg passes the Japanese public-pipeline scenario, while six
standalone legacy probes skip: their embedded inline backend loader anchors
to `bin/aicore_tests` rather than the ggml library directory. The loader
anchor is being corrected at the shared owner; this report is not complete
OCR CUDA acceptance.


### SCRFD reuse and backend-loader continuation — 2026-12-03 (v154/v155)

- Reused the published SCRFD 10G BKPS F32/F16 GGUFs and the existing
  FaceDetect graph. Both carry the exact upstream detector source digest
  `6289de5b582242f5f187afe9d868ef25f627ae5acec740506a913d62a504079c`;
  no second inference implementation or model conversion was introduced.
- The existing context now accepts finite confidence/NMS-IoU updates before
  postprocessing and reports its actual backend through additive C ABI
  functions. Existing callers retain model defaults until they set them.
  The plugin copies the catalog IoU default and emits the source rectangle /
  five-point labels, reversed groups and integer pixel coordinates.
- Five focused CTest registrations pass three times on Qt5 5.15.2 and
  Qt6 6.4.2, including real SCRFD/D-FINE Run paths, the plugin, FaceDetect
  ABI and shared backend registry. The final Qt6 source snapshot includes
  the current workspace's SDK/export dependencies; an earlier incomplete
  copy failed compilation and is not claimed as a product Qt6 defect.
- The strict SCRFD source gate executes all eight F32/F16 CPU scenarios
  twice with padded BGR input, typed results and actual CPU identity.
  Default and empty cases pass (4/8). Low confidence returns 872 detections
  versus 870 upstream; low-IoU counts agree at 618 but the ordered boxes /
  landmarks diverge. All four low-threshold rows remain FAIL. Numeric gates
  and ordering were not relaxed, and no CPU convolution rewrite was added
  to disguise these failures.
- Standalone OCR probes embedded the inline loader in `bin/aicore_tests`,
  making that executable directory the wrong backend-module search root.
  The shared loader now anchors to the ggml runtime library on Unix/Windows.
  Both Qt builds pass; selected OCR CPU/CUDA/Vulkan and SCRFD GPU checks are
  serialized behind the active complete Grounding GPU run. The failed v144
  six-skip OCR CUDA report remains retained; the loader fix alone is not
  numerical CUDA acceptance.
- The aggregate SDK asset catalog includes tokenizer JSON companions.
  `test_catalog_dump_urls --json` preserves the validation model interface's
  GGUF-only contract; other assets remain in the public aggregate catalog /
  plain URL output and the manifest input dependencies. The model runner's
  path validation was not weakened. Its 183 tests and the inventory's 31
  tests pass.
- The refreshed inventory is still PARTIAL: 204 configs / 91 adapters, now 23
  source dependency declarations, with executable qualification still unverified
  by that structural checker. Publication and vendor-service acceptance retain
  their prior status.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
contains `scrfd-v154/cpu-and-ui-readback.json`, the strict
`scrfd-v154/cpu/validation-cpu.json`, `upstream-52017c-v155-inventory.json`
and the serialized `common-v154-followup/receipt.json`. Final dual-Qt logs
are recorded in `scrfd-v154/dual-qt-v155-receipt.json`.


### IDE restart recovery — 2026-12-03 (v156–v166)

Acceptance is still **incomplete**. The pinned inventory remains 204 configs /
91 adapters; v162 verifies 25 source dependency declarations after checking that
the old PPOCR classifier URL has byte-identical content. This is not 25
qualified ports: all executable consumer/release bindings remain explicit open
work.

The IDE restart interrupted the v144 Grounding runs and the incomplete v160
OCR closure. Their logs and prior receipt states are preserved in
`build_app/Testing/parity-continuation/model-port-inspection/restart-v165/interrupted-runs.json`;
stale RUNNING states do not establish a completed run. Detached continuation
processes now use the verified, physically copied v161 runtime (141 hashed
files), whose inference library is unchanged from v154. CPU runs cover the
complete 23 Grounding and 161 OCR scenarios. GPU work waits for those CPU
source gates, since OCR can invoke an independent GPU reference, then runs
Grounding Vulkan/CUDA, the selected OCR/SCRFD follow-up, and complete OCR
CUDA/Vulkan in sequence. These are pending gates, not PASS receipts.

The v161 OCR closure includes the previously missing bench/orientation
executables and offline helper scripts. Four representative closure smoke
scenarios pass both attempts with unchanged artifacts. Eight existing
quantization limits were made explicit in structured accuracy checks using
the unchanged values already enforced by their probe arguments; no numerical
limit was relaxed. The common runner's 183 tests, inventory's 31 tests and
strict plugin boundary check pass after the changes.

Two qAnyLabeling tests now consume `aicore_sample_catalog_*` instead of reading
the removed `input_assets` array directly from the validation JSON. Archive,
member, size and SHA-256 assertions are preserved. Complete Qt5/Qt6 builds and
the original 57-registration aggregate are in progress. The Qt6 source copy
was refreshed coherently and CMake regenerated the embedded sample catalog /
private archive dependency; OpenCV is restored to retain all three video/SAM
registrations. Missing targets are not removed from the acceptance selection.

SCRFD diagnosis isolates its low-threshold divergence to the embedded GGML
graph outputs: supplying captured heads to the pinned source postprocessor
reproduces the native typed detections. Temporary F32 convolution/sigmoid
experiments correct some counts but still fail ordered source comparison;
none was promoted to production and the four CPU failures remain open.
RF-DETR retains the scoped ten-file change (117 added / 120 deleted lines);
its five GPU low-threshold failures remain open, without another engine or
broader arithmetic rewrite. Publication and live vendor-service status remain
unchanged.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`upstream-52017c-v162-inventory.json`, `ocr-source-alias-v162/`,
`ocr-full-v161/closure-smoke/validation-cpu.json`, `restart-v165/`,
`dual-qt-aggregate-v163/` and `scrfd-v156-raw/corrected-fixture/raw-comparison.json`.


### YOLO source canvas and published-weight reuse — 2026-12-03 (v173–v179)

The exact source audit compares upstream release convolution tensors with the
already published F32 GGUF rather than creating another inference engine or
reconverting equivalent weights. YOLOv8s and YOLOv8n match all 63 learnable
convolutions and biases; YOLOv8m matches all 83. The remaining DFL convolution
is verified as the fixed `arange(16)` operation. This proves weight identity,
not end-to-end model or release qualification. Other scales remain under audit.

The first isolated failure was preprocessing ownership: upstream's pinned
YOLO adapter calls fixed-square `letterbox`, while the existing AICore path
reduces padding modulo stride. Keeping a shared pre-padded canvas makes the
five YOLOv8s source detections agree, but that diagnostic alone does not test
original-image preprocessing. The additive `aicore_yolo_options_set_letterbox_auto`
option selects the full canvas in qAnyLabeling. Its default preserves existing
AICore consumers, and classification retains its independent crop transform.

A physically copied native runtime now passes original-image F32 bus,
low-threshold and synthetic-empty source smoke cases. Bus outputs match 5/5;
low-threshold outputs match 26/26. Maximum center error is below 0.000074 pixels
and maximum score error is below 0.0000005. Both sides return zero detections
for the empty case, and all captured runtime files remain unchanged. This is
CPU F32 smoke evidence only. The nine-row F32/F16/Q8 source gate, default YOLO
regression and actual CUDA/Vulkan legs are separate acceptance requirements.
YOLOv8n's three-quantization source CPU gate is also running separately; no
result is inferred from bit-exact F32 weights.

Application inference remains the existing typed AICore/GGML path. ONNX Runtime
is confined to the offline pinned-source oracle; no application inference
backend or dependency was added. The manifest uses the same existing per-box
IoU, score, center and unmatched-result checks, plus repeated-output stability.
Six YOLOv8s source scenarios expand to nine rows and include low confidence and
empty input. New source dependencies do not qualify the separate tracking,
sliced detection or detector/SAM composition that happens to use those weights.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
contains `yolov8-v173-source/{tensor-identity-v174.json,canvas-comparison.json}`,
`yolov8-v173-source/v178-smoke/receipt.json`,
`yolov8n-v175-source/{tensor-inspection.json,cpu-v179/}` and
`yolov8m-v177-source/tensor-inspection.json`.

### Published YOLOv8 reuse and quantization readback — 2026-12-03 (v178–v184)

The five published YOLOv8 F32 models reuse the exact upstream learnable
weights and biases: 63 convolution groups each for n/s, 83 for m, and 103
each for l/x. Every fixed DFL convolution and every remaining GGUF weight is
accounted for. The missing l/x F32 files were acquired through the existing
native catalog service and verified against their catalog digests. This is
weight identity, not inference qualification.

YOLOv8s passes three original-image F32 CPU smoke scenarios. YOLOv8n's
nine-row CPU source gate passes seven rows over two process attempts each:
all F32/F16 rows and Q8 empty input pass; Q8 bus/low-threshold rows fail.
The Q8 bus center error is 6.13048 px against the unchanged 2.5 px limit.
An independent diagnostic evaluates the exact dequantized GGUF weights in
the pinned source graph: those weights alone already produce 5.79352 px
error and the low-threshold count mismatch. Native-versus-same-weight
comparison remains below 0.8 px, but does not replace independent source
truth. No arithmetic rewrite, threshold relaxation, result reassignment or
published-weight overwrite was made to hide this failure.

Four source checkpoints and 24 additional scenarios are now declared in the
shared sample catalog/common manifest. Together with s, five scales expand
to 45 full source rows per backend. The v183 inventory reports 32 checkpoint
dependency declarations across the unchanged 204 configs / 91 adapters;
none is automatically an accepted executable port. CPU/CUDA/Vulkan source
runs and the existing default YOLO regression still require terminal audited
receipts. ONNX files are offline truth fixtures only; native inference remains
in the existing monolithic AICore GGML owner.

Qt6 v172 passes 13 focused registrations three times with unchanged runtime
hashes. Qt5's cases also pass, but a shared runtime changed during that run, so
its artifact gate fails. The v176 physical-copy attempt additionally exposed
absolute RUNPATH entries that could still load shared build libraries. The v182
continuation preserves the original 61 CTest commands/properties, sets the
frozen runtime library search path, and audits actual resolved libraries before
21 focused registrations and the complete 57-registration aggregate, three times
per Qt major. Earlier invalid receipts are retained. These fresh gates remain
open.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolov8-v173-source/v178-smoke/`, `yolov8n-v175-source/cpu-v179/`,
`yolov8n-v175-source/quantization-diagnosis-v180.json`,
`yolov8{m,l,x}-v177-source/tensor-inspection.json`,
`upstream-52017c-v183-inventory.json`, `yolov8-v183-source/`, and
`dual-qt-aggregate-v163/*v182*`.


### Published catalog boundary and fresh fixture repair — 2026-12-03 (v185–v188)

The aggregate SDK catalog includes local conversion recipes with empty download
URLs. The validation exporter now omits those recipes at its existing published
asset boundary. Qt5 and Qt6 each export the same 691 pinned published GGUF rows;
their published metadata is unchanged. All 24 local recipes remain available
through the SDK. A published entry without a SHA-256 pin still fails, and the
common runner's 183 tests pass. The frozen inference libraries are unchanged.

The fresh five-scale YOLOv8 source gate selects exactly 15 weights and expands
to 45 rows per backend. CPU inference is running with two process attempts per
row; Q8 failures remain visible. Existing default regression and actual
CUDA/Vulkan runs are still required. Earlier attempts that failed catalog
preflight are retained and establish no inference acceptance.

Qt6's first v182 focused repetition skipped the generic Run path because its
container asset mirror omitted the RAM demo. The failure is retained. All 68
RAM dataset members were verified against the shared sample catalog and copied
to the mirror; the same frozen binaries and assertions are rerunning in v187.
Qt5's focused gate and the complete 57-registration aggregate remain open.
Grounding 23-row and OCR 161-row CPU runs continue; their GPU queue remains
serialized. YOLO11s source acquisition/reuse inspection has started, without
claiming a new executable port or introducing another inference engine.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`catalog-v185/receipt.json`, `yolov8-v186-source/receipt.json`,
`dual-qt-aggregate-v163/qt6-focused-v182-before-fixture-repair-v187.json`,
`dual-qt-aggregate-v163/qt6-fixtures-v187.json`, and `yolo11s-v188-source/`.


### YOLO11 exact-source conversion and runner repair — 2026-12-03 (v188–v191)

The existing YOLO graph/converter now consumes the pinned YOLO11s export:
87 learned convolution groups and all 175 F32 GGUF tensors are accounted for
and bit-exact. Three local recipes, two offline source assets and six source
scenarios expand to nine rows per backend. Catalog labels say acceptance
pending; download URLs remain empty. No second inference engine or production
ONNX dependency was added. The plugin reads the existing public catalog.

The first CPU gate passes eight of nine rows. Q8 low-threshold count is
28 versus 26 upstream. Exact dequantized weights in the official graph yield
27 boxes; the native F32 graph with those same weights also yields 27, with
maximum score error 5.365e-7 and center error 0.000145 px. This separates
weight quantization from native Q8 arithmetic without qualifying either
source mismatch or relaxing count checks. Failed original reports remain.

The runner's final identity check now reloads both the manifest and its native
sample catalog, fixing a false changed-manifest failure. Its 184 tests and
the inventory's 31 tests pass, including separate manifest/catalog mutations.
Fresh source closures use the repaired runner; the frozen inference libraries
and numeric thresholds are unchanged. Qt6's four owning catalog/plugin tests
pass 3x with zero skips and unchanged artifacts; 691 published rows retain
identical metadata. Qt5 waits for the shared pybind build before its owning
build and fresh YOLO11 CPU gate. Published URL assertions remain strict;
three local recipes require empty URLs and explicit pending labels instead.

YOLOv8's retained initial CPU report has 39/45 numeric passes and six Q8
failures. v191 repeats its complete source matrix with the runner repair.
The default matrix also lacks a structured numeric accuracy threshold; its
strict preflight was not weakened and default acceptance remains open.

The inventory has 35 source dependency declarations across 204 configs / 91
adapters, but 204 qualified consumers remain unverified by that structural
checker. Shared YOLO11 weights do not qualify BoT-SORT or SAHI workflows. Full
dual-Qt, Grounding 23-row, OCR 161-row and serialized CUDA/Vulkan gates remain
open. Publication stays held; vendor-service acceptance retains the operator's
explicit deferral.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-v188-source/durable-converter/`,
`yolo11s-v188-source/native-quantization-isolation.json`,
`yolo11s-v190-build/`, `yolo11s-v190-source/`, `yolov8-v191-source/`,
`yolov8-v186-source/receipt-before-runner-identity-fix-v191.json` and
`upstream-52017c-v190-inventory.json`.


The v192/v193 readback additionally runs the existing qAnyLabeling picker
against the updated native catalog: Qt6 passes three repetitions, zero skips,
with a frozen-runtime loader audit and unchanged artifact hashes; Qt5 is
queued. The runner identity regression now executes the complete `main`
path: unchanged input passes, independent manifest/catalog mutations fail,
and restoring the pre-fix predicate in an isolated process makes the same
test fail. The complete 184-test runner suite passes again. Evidence:
`yolo11s-v192-picker/qt6-receipt.json` and
`runner-identity-v193/{regression-proof.json,full-suite.log}` beneath the
continuation evidence root. These checks do not qualify inference accuracy.

### YOLO26 reuse and audited continuation — 2026-12-03 (v194–v198)

The pinned YOLO26s source reuses the existing published F32/F16/Q8 GGUFs and
the existing native graph. All 102 learned convolution groups are uniquely
identified; small BN-fusion rounding differences mean this is not bit-exact
weight identity. The existing source probe now executes the pinned end-to-end
postprocessor. One shared offline source asset and six manifest scenarios
cover nine rows per backend; no inference graph, converter, published model,
model catalog or digest-header change was needed for this family.

Fresh CPU source gates finish with unchanged execution artifacts: YOLOv8
39/45, YOLO11 8/9 and YOLO26 7/9. Every F32/F16 row passes. The retained Q8
failures still fail the original count/score/box limits. For YOLO26, exact
dequantized Q8 parameters in the official graph already produce maximum score
error 0.02786982 against the unchanged 0.02 bound and 16 low-threshold boxes
versus 15 upstream. Changing native arithmetic alone cannot eliminate those
parameter-quantization failures. The generic YOLO default regression still
fails strict preflight because it lacks a structured numeric threshold.

Qt5 and Qt6 each pass the four owning catalog/asset/plugin registrations 3x,
with zero skips, frozen-library loader audits and unchanged artifacts. Both
retain identical metadata for all 691 published export rows; the public native
sample API verifies/prepares the new pinned source fixture from a warm cache.
This does not establish cold-download acceptance. Both Qt majors also finish
the existing 21-registration focused gate 3x, zero skips and unchanged files.
The v190 owning catalog gates and v192 picker repetitions now pass on both Qt
majors, superseding their earlier queued status below.

The new Grounding CPU gate passes all 23 scenarios with an empty failure list
and unchanged execution artifacts. v198 removes an unrelated OCR/full-Qt wait
from the first serialized GPU stage: Grounding Vulkan then CUDA are running;
heavy OCR stages still wait for OCR CPU and the complete Qt aggregate. All
remaining GPU results require terminal reports. OCR CPU and the complete
57-registration dual-Qt aggregate remain open.

The inventory now records 38 source dependency declarations across the same 204
configs / 91 adapters; none is a substitute for a qualified workflow consumer.
Sharing YOLO26 weights does not qualify TrackTrack, SAHI or a TensorRT-engine
configuration. Runner 184/184, inventory 31/31, strict plugin boundaries and C
API coverage (1225/1248, target 95%) pass. Publication remains held, and
vendor-service acceptance remains explicitly deferred.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-v194-source/{registration-receipt,parameter-identification,quantization-diagnosis}.json`,
`yolo26s-v195-build/`, `yolo26s-v197-source/receipt.json`,
`yolo11s-v190-source/receipt.json`, `yolov8-v191-source/receipt.json`,
`dual-qt-aggregate-v163/qt{5,6}-focused-v182.json`,
`restart-v165/{cpu-receipt,queue-dependency-repair-v198}.json` and
`upstream-52017c-v196-inventory.json`.
The v196 unrelated-model preflight failure is retained separately; v197
selects exactly the three YOLO26s models before inference.

### Pose owner fix and OBB source reuse — 2026-12-03 (v199–v209)

The existing pose inverse transform stepped through `(x,y,visibility)` as
pairs, corrupting visibility and subsequent coordinates. The owner now uses
the loader-validated 2D/3D stride, transforms only x/y, and clips boxes/points
to the source image. Two focused regressions cover both strides. The public
ABI, graph, catalog, digests and published models are unchanged by this fix.
The existing source probe consumes typed pose/OBB results and the pinned
upstream preprocessing/postprocessing; ONNX remains an offline truth fixture.
Pose negative controls reject swapped joints, invalid visibility and a 100 px
shift of an occluded point. OBB controls reject wrong orientation, extents and
classes, while accepting the geometrically equivalent angle plus pi. A real
five-box detection capture confirms unchanged comparison behavior.

The pose CPU gate finishes 7/9 with unchanged artifacts. Every F32/F16 row and
Q8 empty input pass. F32 bus maximum joint error is 0.00013648 px and visibility
error 5.9605e-7. Q8 bus loses one of four detections and visibility error is
0.02004427 against 0.02; Q8 low-threshold score error is 0.02676199 and visibility
error 0.03142768. Exact dequantized Q8 parameters in the official graph already
lose the bus detection and exceed the low-threshold visibility bound. This
does not qualify native Q8 arithmetic or waive any source mismatch. v201's
ambiguous repeated metric leaf failure remains; v202 uses explicit summary
metric paths. A runner regression also rejects a missing summary and an
occluded-point error. The numeric limits are unchanged.

The OBB source export requires 1024 input. All 111 convolution groups match
the existing published 1024-input GGUF family uniquely, with small fusion
rounding differences; identification alone is not acceptance. Two shared
offline assets and eight scenarios expand to 12 rows per backend. CPU v208
finishes 6/12, unchanged execution artifacts: all four F32 scenarios and both
quantized empty inputs pass. Default/low-threshold F16 has two unmatched
source/native pairs, and Q8 has nine plus maximum score error 0.02239722
against 0.02. The additional high-confidence input changed from 0.75 (still
capped at 300 boxes) to 0.9 (38 upstream boxes); native F32/F16/Q8 return
38/36/44. This sampling repair leaves default/low inputs and all error limits
unchanged. v206's original 12-row report remains. Independent parameter
substitution reproduces F16/Q8 set differences in the official graph and
also leaves native-versus-same-weight differences. Both causes remain open.

v200 and v205 each pass five owning CTest registrations 3x on both Qt majors,
zero skips and unchanged frozen files (79 Qt5 / 47 Qt6). Loader audits require
the public tests to resolve the frozen shared AICore and account for the
geometry test's static AICore_test linkage. Earlier invalid loader receipts
are retained. Both majors preserve all 691 published export records and
verify/prepare the new assets via the public native API from a warm cache;
no cold-download claim is made. Runner 185/185, inventory 31/31 and strict
plugin boundaries pass. No RF-DETR edits were made for these checkpoints.

Inventory v209 records 42 checkpoint dependency declarations across 204 configs
and 91 adapters, with all 204 qualified workflow consumers still unverified by
the structural checker. Grounding CPU 23/23 passes; actual Vulkan and subsequent
CUDA, full OCR CPU/GPU, complete 57-registration dual-Qt and YOLO GPU gates
still require terminal reports. Publication remains held; vendor-service
acceptance retains the explicit user deferral.

Evidence root: `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-pose-v199-source/{parameter-identification,quantization-diagnosis}.json`,
`yolo26s-pose-v200-build/`, `yolo26s-pose-v202-source/`,
`yolo26s-pose-v203-controls/`, `yolo26s-obb-v204-source/`,
`yolo26s-obb-v205-build/`, `yolo26s-obb-v207-controls/`,
`yolo26s-obb-v208-source/` and `upstream-52017c-v209-inventory.json`.

### Segmentation source semantics and retained quantization failures — 2026-12-03 (v210–v226)

YOLO26s segmentation reuses the published F32/F16/Q8 GGUFs and the existing
AICore graph. All 118 learned Conv/ConvTranspose groups (236 tensors) are
uniquely identified against the pinned official source, with no unmatched
parameters. One shared offline truth asset and six structured scenarios expand
to nine rows per backend. ONNX is used only by the offline reference probe.

The existing mask owner now exposes an explicit probability-bilinear policy
and borrowed cropped canvas windows. qAnyLabeling applies the pinned source's
probability interpolation, crop, fragment filtering, first-contour selection,
closed polygon and inverse coordinate mapping. Its old nearest/largest path
was not equivalent. Other consumers retain the legacy nearest/logit behavior,
including the nonzero legacy setter contract. No parallel inference engine,
published model, model-catalog or digest-header change was introduced.

Qt5 and Qt6 each pass ten owning registrations three times with zero skips,
unchanged frozen artifacts (189/82 files), verified library resolution and
identical metadata for all 691 published exports. Real Run saves four closed
F32 bus/person polygons; their 28/25/16/20 vertices agree exactly with the
pinned source on both Qt majors. The public sample API verifies/prepares the
source fixture from a warm cache; this is not cold-download evidence.

CPU v222 completes 7/9 with unchanged execution artifacts. All F32/F16 and
all empty-input rows pass. F32 bus/low-threshold masks have IoU 1 and polygon
error 0. Q8 bus mask IoU is 0.99195854, but polygon error is 103.15857408 px
and one polygon has a different vertex count, failing the unchanged 5 px /
zero-unmatched bounds. Q8 low-threshold returns 14 versus 16 source boxes,
score error 0.05867527, minimum mask IoU 0.82777778 and six unmatched polygons.
The prior v219 empty-reference failure remains; v222 handles the upstream's
None mask only when no detection exists and rejects missing nonempty masks.
Seven retained-output controls accept unchanged/cyclic polygons and reject
open polygons, zero masks, swapped instances, shifted points and missing
vertices. Runner 186/186 passes with strict summary-metric regression checks.

Offline parameter substitution in the official graph reproduces Q8 bus's
103.15857408 px polygon error and vertex-count mismatch. Native versus that
same-weight graph still differs (bus polygon error 84.64456938 px; low input
14 versus 16 boxes). Quantization and native arithmetic remain separate open
causes; neither substitution agreement nor a passing mask IoU waives polygon,
count or score failures. F16's tiny low-confidence masks also differ from the
same-weight framework diagnostic despite passing absolute source limits.
These diagnostic graphs do not replace the original-source acceptance oracle.

Inventory v224 records 44 checkpoint dependency declarations across 204 configs
and 91 adapters; all 204 qualified workflow consumers remain unverified by that
structural checker. Grounding CPU passes 23/23; actual Vulkan is running, with
CUDA queued. Segmentation's Vulkan/CUDA rows follow the existing serial GPU
queue; full OCR and the complete 57-registration dual-Qt aggregate remain open.
Publication remains held, vendor-service acceptance retains the explicit user
deferral.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo26s-seg-v210-source/parameter-identification-complete.json`,
`yolo26s-seg-v218-build/`, `yolo26s-seg-v217-readback/ui-source-polygons.json`,
`yolo26s-seg-v222-source/cpu/validation.json`,
`yolo26s-seg-v223-controls/receipt.json`, `yolo26s-seg-v225-quantization/`,
`upstream-52017c-v224-inventory.json` and `continuation-v226/readback.json`.
Earlier failed build, fixture and acceptance receipts are retained.

### YOLOv8s segmentation source and real UI checkpoint — 2026-12-03 (v227–v245)

The pinned `yolov8s_seg-r20230620` source reuses the published F32/F16/Q8 GGUFs
and existing AICore inference graph. All 77 Conv/ConvTranspose groups, including
the fixed DFL projection, uniquely match all 153 tensors; maximum F32 parameter
difference is 3.8146973e-6. This is parameter identification with fusion rounding,
not bit-exact weight identity. One shared offline checkpoint and six structured
scenarios expand to nine rows per backend. No new inference engine, GGUF,
model-catalog or digest-header entry was introduced; ONNX stays offline-only.

The pinned non-end-to-end segmentation postprocessor returns canvas-space boxes;
the reference probe now uses the pinned inverse transform before comparing the
native source-image boxes, while retaining the original returned coordinates.
Its first unnormalized diagnostic remains failed. A second probe defect treated
matching empty masks and absent polygons as an unclosed polygon. Matching
absence is now accepted only when both polygons and both masks are empty;
nonempty closure, vertex count, instance, coordinate and mask gates stay strict.
All eleven retained-output controls pass, including one-sided pixel/shape loss
rejection. The original v229 CPU failure and v232 interrupted diagnostic remain.

The final owning runtime's CPU v244 source matrix completes 5/9 with unchanged
runtime, source and execution artifacts. Both positive F32 rows and all three
empty-input rows pass. Default F32 has 6/6 matched instances; low threshold has
21/21, including one matching empty mask. All F32 masks have IoU 1 and nonempty
polygon vertex error 0. Remaining original-limit failures are:

| Scenario / precision | Minimum mask IoU | Maximum polygon error (px) | Unmatched polygons |
|---|---:|---:|---:|
| Default / F16 | 0.99975403 | 9.54594155 | 0 |
| Default / Q8 | 0.98789280 | 19.24046030 | 3 |
| Low threshold / F16 | 0.99472296 | 9.54594155 | 1 |
| Low threshold / Q8 | 0.90705128 | 25.81378629 | 11 |

All detections still match in these four rows; polygon topology and geometry
remain failed against the unchanged 5 px / zero-unmatched requirements, and Q8
low threshold also fails mask IoU 0.98. Offline same-weight substitution already
reproduces F16's 9.54594155 px default polygon error, so native arithmetic alone
cannot remove this failure. Q8 substitution reproduces three default topology
mismatches, while native versus that same-weight framework retains another
polygon mismatch and 19.24046030 px error. Tiny low-confidence masks show further
framework/native differences. These diagnostics do not replace the original
source oracle, alter quantized weights or waive any gate.

Both Qt majors pass eleven owning registrations three times, zero skips, with
frozen loaders, unchanged artifacts (189 Qt5 / 82 Qt6 files) and identical 691-row
published metadata. The existing Run fixture covers both segmentation families.
YOLOv8s real Run saves one bus, four people and one tie, with closed vertex counts
27/23/22/20/15/14; both Qt-major sidecars have exact source vertices and maximum
score error 3.5762787e-7. Preserve appends all six instances. Public sample catalog
and warm-cache preparation pass on both majors; cold download is not claimed.
The v236 Qt5 build was correctly rejected when concurrent SDK example metadata
changed during compilation; v239 repeats against a stable current snapshot.
The 330 asset records themselves remain unchanged by that SDK edit.

Runner 186/186, inventory 31/31 and strict plugin boundaries pass. The manifest
regains HEAD's one-space indentation without changing parsed values, ordering or
any threshold. Inventory v243 still declares 45 checkpoint dependencies across
204 configs / 91 adapters; the structural checker does not qualify any of the
204 complete workflows. The other four YOLOv8 segmentation sources are being
audited separately in v241; source download/parameter identification alone is
not implementation or numerical acceptance. Grounding CPU 23/23 passes; actual
Vulkan, later CUDA, full OCR and the older 57-registration dual-Qt aggregate
still need terminal reports. The new segmentation GPU rows remain serialized
behind the existing queue. Publication stays held and vendor-service acceptance
retains the user's explicit deferral. No RF-DETR source was changed for this
checkpoint.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolov8s-seg-v227-source/`, `yolov8s-seg-v233-controls/`,
`yolov8s-seg-v237-quantization/`, `yolov8s-seg-v239-ui-build/`,
`yolov8s-seg-v240-readback/ui-source-polygons.json`,
`yolov8s-seg-v244-source/cpu/validation.json`,
`upstream-52017c-v243-inventory.json` and `continuation-v245/readback.json`.
All earlier failed and superseded receipts remain intact.

### Complete Grounding Vulkan source gate — 2026-12-03 (v255)

The frozen v161 runtime now completes the entire pinned Grounding Vulkan
matrix: **23/23 pass**, both process attempts return zero for every row,
no failures, missing assets or incomplete reasons. Runtime identity remains
unchanged across all 141 files; this readback also rechecks the runner's
consumed execution files and every output's golden-reference digest.
All native outputs report Vulkan, including the paired SAM-HQ/SAM2 backend.
Coverage includes Swin-T/Swin-B/fused detection, CountGD, SAM-HQ point/box/
mixed/negative prompts, SAM2 point/box/crop-edge cases and Grounding/OpenVision
compositions. Existing source-specific numerical and repeated-stability gates
remain unchanged. Minimum recorded segmentation IoU is 0.99137338.

CPU already passes 23/23 on this same frozen runtime. The serialized queue has
started the CUDA 23-scenario gate; it still needs a terminal report. This closes
the full Vulkan source-accuracy/stability item for the pinned matrix, not a
controlled performance or release claim. Vendor API acceptance retains the
user's explicit deferral. Full OCR, the older complete dual-Qt aggregate and
remaining upstream workflows remain open.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
`restart-v165/grounding/vulkan/validation-vulkan.json` and
`continuation-v255/grounding-vulkan-readback.json`.

### Four remaining YOLOv8 segmentation sizes — 2026-12-03 (v241–v257)

Nano, Medium, Large and X reuse their existing published F32/F16/Q8 GGUFs
and AICore graph. The four pinned official exports uniquely identify all
812 tensors in 408 Conv/ConvTranspose groups, including fixed DFL projections,
with no unmatched parameters. Maximum F32 parameter differences range from
4.7683716e-7 to 1.5258789e-5; this is identification with fusion rounding,
not bit-exact weight identity. Four shared offline reference assets bring
the shared sample catalog to 334 records. Twenty-four added structured
scenarios expand to 36 rows per backend, retaining the existing strict gates.
No new inference engine, GGUF, model-catalog or digest-header entry is added;
ONNX remains offline truth only.

Both Qt majors pass fifteen owning registrations three times, zero skips,
unchanged frozen artifacts (189 Qt5 / 82 Qt6 files), verified resolution of
nine native/plugin binaries and identical metadata for 691 published exports.
The loader audit rejects ONNX Runtime and TensorRT linkage. Eight public sample
warm-cache preparation checks pass; cold download is not claimed. The existing
real Run/Preserve fixture now covers all five YOLOv8 segmentation sizes and
YOLO26s. Independent source captures determine the new expected instance
counts: Nano 6 (bus, four people, skateboard), Medium 6 (bus, four people, tie),
Large/X 5 (bus, four people). All eight saved F32 UI outputs have exact source
polygon vertices; maximum score error is 4.7683716e-07.
Preserve appends every instance. Original v247 four-case failures remain:
the fixture main guard rejected its new fifth argument before inference.
The existing guard now accepts it only for segmentation mode. The dependent
v248/v250 gate rejections remain; v252/v253/v254 use the corrected snapshot.

The final v253 CPU matrix completes **22/36**, with unchanged runtime,
source closure and execution artifacts. All twelve F32 rows pass, including
the eight positive default/low cases, with minimum mask IoU 1
and maximum polygon error 0 px.
Remaining failures against the original limits are:

| Family / input / precision | Mask IoU | Polygon error (px) | Unmatched polygons |
|---|---:|---:|---:|
| Nano / default / F16 | 0.99944552 | 1.68750000 | 1 |
| Nano / default / Q8_0 | 0.97001304 | 13.60505995 | 4 |
| Nano / low / F16 | 0.98969072 | 12.85161712 | 1 |
| Nano / low / Q8_0 | 0.52486188 | 16.87500000 | 24 |
| Medium / default / Q8_0 | 0.82823638 | 14.41800632 | 4 |
| Medium / low / F16 | 0.98333333 | 3.77336471 | 2 |
| Medium / low / Q8_0 | 0.40983607 | 14.41800632 | 13 |
| Large / default / Q8_0 | 0.99592710 | 9.83973132 | 1 |
| Large / low / F16 | 0.99892589 | 1.68750000 | 1 |
| Large / low / Q8_0 | 0.91666667 | 9.83973132 | 4 |
| X / default / F16 | 0.99972936 | 5.33634355 | 0 |
| X / default / Q8_0 | 0.98837978 | 99.61968697 | 1 |
| X / low / F16 | 0.99938800 | 5.33634355 | 0 |
| X / low / Q8_0 | 0.95454545 | 99.61968697 | 3 |

The full row report retains detection counts, score/box errors and stability
alongside these mask/polygon metrics. Zero unmatched polygons and the original
2 px F32 / 5 px quantized limits remain mandatory; passing aggregate mask IoU
does not waive topology differences. Eight offline same-weight source-graph
substitutions separate weight effects from additional native arithmetic.
For Nano F16 default, substituted weights alone reproduce the unmatched
polygon; native versus that same-weight source has zero polygon error and
zero unmatched polygons. Low-threshold and Q8 retain additional arithmetic
differences. Diagnostic graphs do not replace the original-source oracle,
change published weights or qualify failed rows.

Runner 186/186, inventory 31/31 and strict plugin boundaries pass. Inventory
v249 records 50 source dependency declarations across 204 configs / 91
adapters, including Medium's ByteTrack config sharing the exact source asset.
That extra binding is not tracking acceptance; the structural checker still
qualifies zero complete workflows. The initial checks readback incorrectly
expected 49 declarations; its failed receipt remains, while the already
passing tests and independently checked five-declaration delta are preserved.
Prior asset records, scenarios, thresholds and concurrent SDK example metadata
are unchanged by this registration. No RF-DETR source changed here.

Grounding CPU and Vulkan each pass the complete 23-scenario source gate; v255
verifies the Vulkan outputs, golden identities and frozen runtime. Grounding
CUDA, full OCR and the older 57-registration dual-Qt aggregate still need
terminal reports. The new 36-row Vulkan/CUDA matrices stay behind the existing
serialized GPU queue. Publication remains held; vendor-service acceptance
retains the user's explicit deferral.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolov8-seg-v241-source-batch/`, `yolov8-seg-v246-registration/`,
`yolov8-seg-v252-build/`, `yolov8-seg-v253-source/cpu/validation.json`,
`yolov8-seg-v254-ui/ui-source-polygons.json`, `yolov8-seg-v256-quantization/`,
`upstream-52017c-v249-inventory.json`, `continuation-v255/` and
`continuation-v257/readback.json`.
All failed and superseded receipts remain intact.

### User-authorized storage cleanup — 2026-12-03 (v258)

Removed 229 groups of obsolete generated payloads: the completed,
inactive ASan build outputs, superseded frozen runtime binaries, completed
layer-capture/optimized-graph experiments and abandoned partial downloads.
Configuration, identity manifests, generators, failed/pass receipts and the
current source golden files remain. Historical receipts describe the original
runs; deleted payloads are now listed explicitly in the cleanup inventory and
must be rebuilt before replay. Exact SHA-256 comparison deduplicated
35 copied GGUFs into the existing canonical cache using atomic hard links;
model bytes and paths did not change. Observed free-space increase across the
two operations is 123.66 GiB. Concurrent builds may affect host free-space readings.

All 14 retained runtime identities (1739 files) pass after cleanup. The running
Grounding/OCR gates, queued YOLO gates, current Qt6 source/build, canonical
models/fixtures and concurrent SDK wheel build remain available. No tracked
source or staged content was deleted. This closes the storage cleanup item only;
the complete 204-config migration and remaining acceptance reports are still
required.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
`storage-cleanup-v258/summary.json`, `cleanup-receipt.json`, per-payload
inventories, `deduplication-receipt.json` and
`retained-runtime-verification.json`.


### Exact YOLO11s segmentation continuation — 2026-12-03 (v259–v272)

The existing source converter now imports the pinned official YOLO11s
segmentation export into the existing AICore GGML graph. All 100 learned
Conv/ConvTranspose groups and 201 tensors are accounted for, with exact
source F32 parameters and a verified fixed DFL projection. Three local
F32/F16/Q8 recipes, two offline-only sample assets and six structured scenarios
are registered. Original YOLO11s detection conversion remains byte-identical
for all three precisions; regenerated duplicates were removed after verification.
No application ONNX/TensorRT runtime or parallel inference implementation is added.

Qt5/Qt6 each pass sixteen owning registrations 3x without skips. Both frozen
loader audits cover nine binaries, reject ONNX Runtime/TensorRT linkage and
retain identical 691-row published metadata. Four public sample warm-cache
preparations pass. Both real saved F32 Run outputs contain five instances with
exact source polygon vertices (maximum score error 1.7881393e-7); Preserve
appends all five. Runtime identities remain unchanged (189 Qt5 / 82 Qt6 files).

Final CPU source accuracy/stability completes **5/9** with unchanged execution
artifacts and 63-file source closure. All F32 rows and all empty inputs pass;
positive default/low F32 masks have IoU 1 and polygon error 0 px. Four quantized
rows retain original failures:

| Input | Precision | Mask IoU | Polygon error (px) | Unmatched polygons |
|---|---|---:|---:|---:|
| bus | f16 | 0.99965695 | 11.81250000 | 0 |
| bus | q8_0 | 0.99001403 | 144.62377106 | 1 |
| low-threshold | f16 | 0.99813953 | 11.81250000 | 1 |
| low-threshold | q8_0 | 0.83850129 | 144.62377106 | 7 |

Offline source-graph substitution confirms that rounded/dequantized weights
alone already violate the original contour gates, with additional native
arithmetic differences. These diagnostics do not replace the original oracle
or qualify failed models; their generated graphs were removed after receipts.
Original 2 px F32 / 5 px quantized limits and zero unmatched polygons remain.

The first v261 Qt6 gate correctly exposed stale 233-total/30-segment test
counts after the three catalog additions. The existing assertions now require
236/33 and verify all six local detection/segmentation recipes. The overlapping
Qt5 build rejected the changed source identity. Both failures and the dependent
v262 rejection remain. The v265/v269 matrices then failed before inference:
unpublished local recipes need the existing local-only declaration and explicit
scenario selection, rather than the published-only model-filter preflight.
The v268 fix changes only that declaration, with an existing runner assertion;
v270 uses the verified v264 compiled owners and retains all numerical gates.

Runner 186/186, inventory 31/31 and strict plugin boundaries pass. Inventory
v263 records 52 checkpoint dependency bindings across 204 configs / 91 adapters;
YOLO11s segmentation BoT-SORT shares the exact source but tracking is not
accepted by this binding. The checker still qualifies zero complete workflows.
YOLO11 pose/OBB source audits retain nine unconsumed head groups each; neither
is claimed migrated by the unextended converter. GPU segmentation rows remain
behind the existing serialized queue; Grounding CUDA, full OCR, the older
57-registration aggregate and other migrations remain open. Publication stays
held, vendor-service acceptance keeps the user's explicit deferral. RF-DETR
inference sources are unchanged here.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-seg-v259-source/`, `yolo11s-seg-v260-registration/`,
`yolo11s-seg-v264-build/`, `yolo11s-seg-v266-ui/`,
`yolo11s-seg-v268-registration-fix/`, `yolo11s-seg-v270-source/`,
`yolo11s-seg-v271-quantization/`, `upstream-52017c-v263-inventory.json`,
`yolo11-tasks-v267-source-batch/` and `continuation-v272/readback.json`.

### Exact YOLO11s pose continuation — 2026-12-03 (v273–v282, v289)

The existing YOLO graph/converter now consumes all 96 source parameter groups
and 193 tensors of the pinned official YOLO11s pose export. Three local
F32/F16/Q8 recipes, two offline reference assets and six structured scenarios
reuse the task catalog, public typed pose API and shared sample workflow.
The source keypoint decode uses `2 * raw + anchor - 0.5`; existing YOLO26
models keep their original decode. The plugin now follows source visibility,
integer coordinates and the detection-box inclusion filter.

Qt5 and Qt6 each pass eighteen owning registrations three times, zero skips.
Both loader audits cover nine binaries, and all 691 published catalog rows
remain identical. Four public sample warm-cache checks pass. Four saved F32
UI outputs match the pinned source: YOLO11 has four people / 50 visible points,
YOLO26 four people / 49 points, with identical labels and grouping.
Maximum coordinate error is 0.0001220703125 px and score error 7.1525574e-7.
The frozen runtime and execution artifacts remain unchanged.

CPU source accuracy/stability completes **16/18**. All nine YOLO11 rows pass
across F32/F16/Q8 and default/low/empty inputs. Original YOLO26 Q8 default and
low-threshold rows still fail: default loses one reference detection and has
visibility error 0.020044267; low has score error 0.026761986 and visibility
error 0.031427681. Limits remain 0.02 for score/visibility and zero unmatched
detections. The old failed matrices and new failures are retained.

The first Qt6 run exposed a missing old YOLO26 F32 pose fixture; its pinned
canonical file is now explicitly staged. Controller failures before inference
(hard-coded closure size and unfiltered mixed published/local preflight) remain
recorded; v282 uses the verified owner snapshot and six exact model selectors.
GPU rows await the serialized queue. YOLO11 OBB is being verified separately. A
checkpoint binding does not qualify tracking, SAHI or an entire upstream
workflow. The complete 204-config migration and other regressions remain open,
publication stays held.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`yolo11s-pose-v273-registration/`, `yolo11s-pose-v274-build/`,
`yolo11s-pose-v276-build/`, `yolo11s-pose-v282-source/`,
`upstream-52017c-v278-inventory.json`, `gpu-queue-v279/` and
`continuation-v289/readback.json`.


### Grounding three-backend closure and YOLO continuation — 2026-12-04 (v283–v298)

The retained v161 runtime completes all 23 local Grounding pipeline scenarios
on CPU, Vulkan and CUDA: **23/23 on each backend**, with unchanged execution
artifacts. This includes the existing OpenVision/Grounding and SAM prompt
compositions; it does not qualify a separately unported source checkpoint.
Vendor GroundingDINO service acceptance remains explicitly deferred by the
user. No credential is requested or written by this continuation.

YOLO11s OBB reuses the existing graph and public typed result. All 96 learned
groups and 193 tensors are consumed; three local precisions and twelve source
rows are registered beside the existing YOLO26 OBB rows. Both Qt majors pass
twenty owning registrations 3x without skips; both loader audits cover nine
binaries and preserve the 691 published catalog rows. Four saved F32 outputs
match the pinned source's 300 rotated boxes, ordered corners and direction:
maximum coordinate error 0.00017910728 px, score error 1.01327896e-6 and
direction error 4.8599325e-7 rad. CPU completes **11/24**, with strict quantized
failures retained. The new source's high-threshold fixture returns no source
boxes and fails the positive-reference requirement; this is unresolved.
GPU validation remains in the serialized queue.

YOLO11s classification consumes all 40 learned groups / 80 tensors using the
existing classifier graph. Its first dual-Qt run fails model loading: the
source converter wrote feature-level metadata `nl=0`, while the existing
converter and loader require `nl=1`. v298 regenerates the three assets; the
original conversion and failed v294 gates remain preserved. A separate source
probe omission skipped the pinned constructor's class-dictionary normalization;
the probe now executes that exact constructor statement before comparing all
1000 probabilities and flags. Classification is not yet accepted.

The v293 inventory reports **56 declared checkpoint dependency matches**; these
are not 56 completed workflows. The 204-config complete migration, remaining
accuracy failures, full OCR and aggregate/UI regressions remain open.
Publication remains held.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`continuation-v297/grounding-readback.json`, `restart-v165/grounding/`,
`yolo11s-obb-v283-registration/ui-source-rotations.json`,
`yolo11s-obb-v286-build/`, `yolo11s-obb-v291-source/`,
`yolo11s-cls-v294-build/`, `yolo11s-cls-v298-diagnosis/`,
`upstream-52017c-v293-inventory.json` and `gpu-queue-v279/`.


### Source-head migration and reproducible fixture continuation — 2026-12-04 (v299–v313)

Cleanup v258 reclaimed **123.6578 GiB** from obsolete experiment groups and
byte-identical redundant model copies. The retained runtime dependency audit
passes; active jobs, source assets, model caches and failure receipts remain.
This is storage recovery, not model acceptance.

The corrected YOLO11s classifier passes 22 owning registrations 3x on both Qt
majors without skips. Actual saved outputs preserve manual geometry/metadata
and match all 1000 pinned-source flags. The selected local-only model preflight
now resolves published obligations at their existing catalog owner instead of
requiring unrelated downloadable rows. The runner's 186 tests pass. CPU v305
passes six rows (bus/zero at F32/F16/Q8); three Zidane rows fail because the
image was absent from the detection archive. The original failures remain.
The missing original image is now a separate shared asset, pinned to official
Ultralytics commit `6e43d1e1e5db72afbf686dee6745669bcb124b0a` with SHA-256
`16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb`.
Both owning builds and all nine source rows are rerun by v309/v310; no accuracy
check or skip policy was relaxed. Fixture registration alone is not acceptance.

YOLOv8s classification, YOLOv8n pose and YOLOv8s OBB reuse the existing GGML
graph, typed APIs and UI workers. Exact named source parameters replace the
newer topology checkpoint's weights before serialization; every learned group
is consumed (27 / 72 / 72 groups respectively). Nine local precision recipes,
six offline reference assets and twenty scenarios (thirty expanded rows) are
registered. The three initial F32 truth probes pass. Both Qt majors pass all
25 owning registrations 3x, zero skips, with unchanged execution artifacts;
nine loader binaries per Qt preserve all 691 published catalog rows.

Saved YOLOv8 F32 UI outputs match independent source truth on both Qt majors:
1000 exact classification flags with preserved manual data; three people and
46 visible keypoints with exact labels/groups (49 shapes); and 300 ordered
rotations comprising 297 ships and three harbors. Maximum pose coordinate
error is 0.0001068115234375 px. Maximum OBB corner, score and direction errors
are 0.0001688478504320301 px, 8.344650268554688e-7 and
3.254111744510624e-7 rad. Full CPU/Vulkan/CUDA acceptance remains pending.

The new YOLO11s OBB high-confidence positive fixture uses 0.8, where the
original source has detections; the old 0.9 empty-reference failure remains.
The complete corrected 24-row gate is rerunning. Existing strict quantized
count/score failures remain unresolved. GPU queue v304 waits for the running
v279 batch to finish and takes over idle controllers only; corrected OBB,
classifier and all three YOLOv8 head jobs precede the remaining OCR stages.

Inventory v303 reports **59 declared checkpoint dependency matches** across 204
configurations. These declarations are not completed upstream workflows. The
complete 204-config migration, remaining numeric failures, full OCR and
aggregate/UI gates remain open. Publication stays held. YOLO-World source
inspection v313 first checks existing assets; no new World engine or
completed-port claim has been introduced.

Evidence under `build_app/Testing/parity-continuation/model-port-inspection/`:
`storage-cleanup-v258/`, `yolo11s-cls-v299-build/`,
`continuation-v302/classifier-ui-source.json`, `yolo11s-cls-v305-source/`,
`classifier-fixture-v308/`, `yolo-source-fixture-v309-build/`,
`yolo11s-cls-v310-source/`, `yolov8-heads-v303-source/`,
`yolov8-heads-v306-build/`, `yolov8-heads-v311-source/`,
`yolov8-heads-v312-ui/ui-source-readback.json`,
`yolo11s-obb-v301-source/`, `upstream-52017c-v303-inventory.json`,
`gpu-queue-v304/` and `continuation-v314/`.

### Continuation v318-v327: World UI closure and remaining source gates (2026-12-04)

- World v2 source conversion now covers the four pinned s/m/l/x checkpoints
  through the existing GGML graph and public typed detection API. The task
  catalog owns twelve local GGUF recipes and eight offline source assets.
  No publication or complete upstream-workflow qualification is claimed.
- The World empty-prompt flow uses the checkpoint vocabulary. Explicit classes
  retain the existing text-encoder path. Qt5 and Qt6 each pass all thirty
  owning registrations three times without skips. Eight actual saved F32
  annotation sidecars match the pinned source labels and rectangle coordinates
  (maximum coordinate error 0.000125885009765625 px); published sample identities
  remain unchanged. Evidence: `yolow-v318-build/qt5-sequence.json`,
  `qt6-sequence.json`, and `saved-world-source-readback.json` beneath
  `build_app/Testing/parity-continuation/model-port-inspection/`.
- The frozen `yolow-v319-source/` controller runs 36 strict rows per backend;
  its complete CPU/CUDA/Vulkan acceptance is still open. Existing GPU jobs
  remain serialized and their failures remain retained.
- YOLOv8 classification/pose/OBB source CPU coverage is 25/30, with five Q8
  failures (`yolov8-heads-v311-source/`). YOLO11 classifier coverage remains
  8/9 (`yolo11s-cls-v310-source/`). Final-head F16 diagnostics do not establish
  a fix: the classifier improves on Zidane but regresses on bus, and World/OBB
  still fail (`yolo-v325-mixed-head/`, `yolo11s-cls-v326-mixed-recipe/`).
- The first five OpenImages source F32 models pass initial independent numeric
  comparison. The remaining OpenImages/P6 conversions, owning catalog/UI
  registration, quantized matrices, and GPU gates are still in progress under
  `yolov8-oiv7-v321-source/`. Acquisition alone is not migration.
- The v323 inventory records 63 declared checkpoint dependency matches and 204
  incomplete workflow coverage rows.


### Continuation v328-v345: source recipes and pending strict gates

- Cleanup v258 reclaimed 123.6578 GiB while preserving the retained runtime,
  model and failed-attempt identities. No frozen runtime or active computation
  is a cleanup candidate.
- The classifier converter now preserves the complete attention stage and its
  projection in F16 while retaining 29 Q8 tensors. All three initial CPU
  fixtures pass the unchanged probability gate (`yolo11s-cls-v327-stage-precision/`).
  The explicit `yolo11s-cls-source-attention-f16-q8_0.gguf` recipe replaces the
  active local failing Q8 recipe; old files, frozen consumers and failures are
  retained. Its full nine-row matrix remains pending under
  `yolo11s-cls-v335-source/`.
- All six OpenImages variants and P6 pose pass initial F32 source truth. The
  converter reuses existing operators for the older C2 topology. P6 returns
  four people and 48 visible keypoints; the corresponding UI produces 52
  shapes. Twenty-one GGUF recipes and fourteen offline checkpoint assets are
  registered (`yolov8-oiv7-v329-registration/`). Qt6 passes 37 registrations
  three times without skips (`yolov8-oiv7-v330-build/`); Qt5 and the strict
  63-row CPU/Vulkan/CUDA gates (`yolo-oiv7-v333-source/`) remain pending.
- All six YOLOv10 F32 conversions pass initial source truth using the existing
  end-to-end detection head and native convolution/attention operators
  (`yolov10-v334-conversion/`). Owning catalog, threshold controls, saved UI
  annotations and the complete 54-row/backend acceptance are pending in the
  v339-v341 sequence. Application inference remains GGML; ONNX is an offline
  conversion/reference input only.
- World v319 CPU acceptance is 30/36: six Q8 rows still fail unchanged matching
  or score checks; every F32/F16 and empty row passes. This supersedes the
  preceding pending-CPU observation without qualifying a complete workflow.
- GPU queue v279 preserves its failures. YOLO11 segmentation has only 3/9
  passing rows on both GPUs: positive F32 masks can differ by one pixel and
  their simplified polygons fail the original 2 px gate. An isolated
  attention-precision candidate passes the CPU fixture with exact masks and
  zero polygon distance (`yolo-f32-v343-diagnostic/`); its serialized GPU
  diagnostic and full regression are pending. No threshold is relaxed.
- Inventory v338 records 71 declared checkpoint dependency matches, zero fully
  qualified workflows and 204 open workflow rows. Declaration and an initial
  fixture pass do not complete migration.

### Continuation v346-v350: exact compute and selected source outputs

- Reproduction v345 retained the exact eighteen YOLOv10 GGUF payloads through
  verified hard links and recovered another 694,407,168 bytes. Combined with
  v258, cleanup recovered approximately 124.30 GiB; no active or retained
  runtime was removed.
- Both Qt majors now pass all 37 OIV7/P6 registrations three times without
  skips, nine loader checks, fourteen warm sample checks and unchanged
  published catalog identities. All fourteen saved source/UI comparisons pass
  (`yolov8-oiv7-v330-build/saved-oiv7-p6-source-readback.json`). The strict
  63-row/backend inference matrices remain open.
- Mixed-precision classifier acceptance v335 passes all nine CPU rows with
  unchanged probability/flag/stability gates. Vulkan and CUDA remain queued.
- The original F32 segmentation failure is reproduced on both GPUs. A copied
  graph requests F32 attention accumulation, strict F32 Vulkan operands, and
  F32 prototype transposed convolution. The unchanged positive bus fixture
  then passes CPU, Vulkan and CUDA with mask IoU 1 and polygon distance 0
  (`yolo-f32-v346-diagnostic/`). Attention alone fixes Vulkan but still fails
  CUDA; the CUDA transpose path also requires F32. These are isolated runtime
  results, not a landed production fix or a complete model matrix.
- YOLOv9 C/E exports contain two detection outputs; the pinned upstream
  adapter reads the first. Offline conversion therefore selects that output's
  exact raw heads and parameters rather than substituting the converted
  single-head checkpoint. C and E initially pass F32/F16/Q8 CPU comparisons
  (`yolov9-v349-conversion/` and `yolov9-v350-source-converter/converted-e/`).
  Grouped convolutions lower to existing slices/convolutions/concatenations;
  identity Resize is removed. GELAN conversion, owning catalog/UI integration,
  complete source matrices and all GPU rows remain open. Application runtime
  inference stays GGML/GGUF.
- The 204 upstream workflows are not fully qualified. Existing failed gates remain
  failures.

### Continuation v351-v360: owning integration and strict residual failures

- YOLOv10 v340 passes all 43 registered CTests three times on both Qt5 and
  Qt6, without skips. Its twelve saved annotation/source comparisons pass;
  six pinned checkpoints, eighteen GGUFs and 54 inference rows per backend
  remain under the separate v341 acceptance controller.
- All four exact YOLOv9/GELAN first-output exports pass their initial
  F32/F16/Q8 CPU comparisons (twelve checks). The existing converter, native
  YOLO graph, catalog, digest, manifest and UI owners now register four offline
  ONNX inputs, twelve GGUFs and 24 scenarios / 36 rows per backend
  (`yolov9-v352-registration/`). The 47-case dual-Qt gate v354 and full source
  acceptance v355 remain pending. No second inference runtime or application
  ONNX dependency is introduced.
- The isolated F32 compute correction v351 completes all nine segmentation
  rows on CPU, Vulkan and CUDA. Each backend passes five rows: F32 positives
  and every empty fixture. Four F16/Q8 positive rows still fail their original
  accuracy gates. Both GPU execution closures remain unchanged. The production
  graph now contains the F32 attention and transpose precision corrections;
  v354 verifies its consumers. This does not qualify the failing quantized
  recipes or a complete segmentation matrix.
- Quantization experiments v356-v358 trace mask dependencies through the
  shared features, mask coefficients, prototypes and detection-box crop.
  Protecting only mask weights still fails one polygon; including box weights
  passes the default, low-threshold and empty CPU fixtures with mask IoU 1 and
  polygon distance 0. The explicit mixed recipe retains nine Q8 tensors but
  stores 39,842,336 bytes; it is diagnostic-only, with GPU checks pending.
  Failed recipes and original numeric thresholds are preserved.
- Inventory v360 records 81 declared checkpoint dependency matches, zero fully
  qualified workflows and 204 open workflow rows. The 186 validation runner tests
  and 104 subtests pass. Declaration counts, initial fixtures and UI gates do not
  establish the complete 204-config migration.

### Continuation v363-v372: corrected metadata and isolated YOLO12 evidence

- The v354 dual-Qt gate failed its unchanged C API contract because twelve
  newly registered YOLOv9/GELAN catalog entries incorrectly enabled the
  end-to-end flag. The v363 correction sets those entries to classic NMS;
  assertions remain unchanged. The v364 47-case dual-Qt rerun and v365 complete
  36-row source matrices remain pending. Failed v354 artifacts are retained.
- The v358 crop-aware mixed segmentation experiment passes its initial bus
  fixture on CPU, Vulkan and CUDA, with mask IoU 1 and polygon distance 0.
  Its 39,842,336-byte model and mixed-input graph remain isolated diagnostics;
  this single input does not qualify the complete segmentation matrix.
- YOLO12 n/s/m/l/x exact source parameters lower to the existing native YOLO
  graph with area attention and channel scaling. Fourteen of fifteen initial
  CPU precision checks pass; ordinary s Q8 fails at 6.12027 px center error
  against the unchanged 2.5 px bound. Preserving the s detection branches in
  F16 passes the initial default and 0.10 confidence checks (0.64650 px,
  0.002675 score error). The explicit mixed recipe has 85 Q8, 35 F16 and 119
  F32 tensors, 11,160,096 bytes; its main-CLI conversion reproduces all 239
  tensor payloads. Complete low-threshold, empty, GPU and UI matrices are open.
- OpenImages/P6 v333 completes 57/63 CPU rows. Six OpenImages Q8 positive
  rows fail box matching or center bounds; all original metrics and failures
  are retained. Vulkan and CUDA remain under the existing serialized queue.
- Inventory v360 is a declaration scan with qualification consumers omitted. Its
  zero qualified count is not evidence that every previously implemented workflow
  is unverified. Binding all 204 workflows to complete, immutable acceptance
  evidence remains open.


### Continuation v368-v381: storage and strict source failures

- Verified identical reproduction payloads v368 now use hard links, recovering
  826,905,344 additional bytes. Together with v258 and v345, recorded cleanup
  has recovered approximately 125.07 GiB. Active runtimes, failed receipts and
  source inputs remain available; current free space is approximately 250 GiB.
- YOLO12 initial bus comparisons v370 pass all 30 Vulkan/CUDA checks. The
  smaller runtime candidate v371, containing only area attention and channel
  scaling over the production graph, passes all fifteen CPU checks. These
  are initial fixtures, not complete acceptance.
- The strict 0.01 confidence diagnostic v373 passes three of five selected Q8
  recipes. n misses a weak source target and exceeds the 2.5 px center bound;
  s adds one weak target. The source score of n's missed target is
  0.010007113218307495. An all-F16 n control also misses that target. No
  matching, confidence or numeric bound is relaxed. Head/attention experiments
  v376 do not resolve these failures. The v372 registration waiter is stopped
  before application while replacement recipes are evaluated; v374/v375 stay
  pending.
- YOLOv10 v341 completes 48/54 CPU source rows. Six Q8 positive rows fail;
  every failed artifact is retained and GPU execution remains serialized.
- YOLOv5 v378 acquires the exact official source exports. The existing native
  YOLO operator lowering and postprocessor are extended in an isolated v379
  candidate for anchor-grid decoding and objectness/class probabilities.
  s and n F32/F16 initial CPU comparisons pass; s Q8 fails target matching.
  Remaining variants, ownership registration and full backend/UI acceptance
  are pending. ONNX remains an offline conversion/reference input only.
- The 204 workflows, strict residual failures and aggregate acceptance are not
  complete.

### Continuation v813: current-source alignment audit — 2026-12-05

The audit baseline is branch `users/dahailu/v3.9.5`, HEAD
`af8eb6b3785d4cffadd003bb3ed973370c735b09`, and upstream
`52017c623014d5c8f23bce90761d9f1df9a8a9e1` (the local upstream HEAD).
This is an audit of that pinned 204-config scope, not a claim about future
upstream revisions. The working manifest includes other sessions' changes;
its audited SHA-256 is
`dff28f2678052bb786a25f9b206eccdadd9b132eee0642bc43778c8cc1861e09`.
The shared input catalog SHA-256 is
`d77548dfaa4422842c720b6938bbea2afcd719238d0d2fd970288b5822f9545a`.

Evidence is retained under
`build_app/Testing/parity-continuation/model-port-inspection/alignment-v813-audit/`:
`declarations.json` contains every config and asset-role match;
`evidence-snapshot.json` pins the inspected sources and snapshots 17 receipts.
Existing heavy jobs remain serial. This audit launches no additional model,
build or GUI workload, and changes no production inference code or thresholds.

An accepted configuration needs its exact checkpoint/defaults, GGUF, native
consumer, original-framework numeric proof, supported backend results and
actual workflow results bound to identifiable artifacts. Merely listing its
checkpoint among a scenario's dependencies does not establish that chain.

| Audited surface | Result and limit |
|---|---|
| Source scope | 204 configs, 91 adapter types |
| Complete checkpoint-dependency declarations | 156/204; not a workflow or model acceptance count |
| Unmatched declarations | 48 configs in 30 adapter types; classified below, not 48 missing engines |
| Retained v804 runtime, full 23 grounding scenarios | CUDA 22 PASS / 1 FAIL; Vulkan 22 PASS / 1 FAIL; CPU still running at snapshot |
| Latest complete 96-scene dual-Qt aggregate | Not available: v741 was interrupted, with no complete aggregate result |
| Point-cloud source test map | 368 rows: 247 covered, 114 adapted, 7 excluded, zero gap rows; static owner/list checker passes against the pinned upstream |
| Florence-2-large-ft | Existing native implementation and historical full developer-profile 56/56 source rows per CPU/CUDA/Vulkan; not an unstarted port |
| Original-export RMBG-2.0 | v773 scoped 24-row numerical matrix, repeated dual-Qt workflows and GL pass; v777 published cold-cache shared gate passes all six source scenarios per native backend |
| Custom GGUF/file management | Existing implementation and v88 scoped dual-Qt PASS; later v773 RMBG workflows also pass. The eight v88 source hashes have since changed, so that historical receipt alone does not qualify the current full surface |
| Published catalog equivalence | v732 mismatch was superseded by v733 PASS, 880 rows per Qt major; not an outstanding v732 defect |

**Confirmed remaining findings, in continuation order:**

1. **P1 — original-source grounding accuracy is failing.** Both finished GPU
   reports fail `grounding-swinb-bus` in both independent processes:
   `max_score_error=0.0012439489364624023` against `1e-7`,
   `raw_box_max_abs=0.010475873947143555` against zero, and
   `raw_logit_max_abs=0.11336421966552734` against zero. Matching labels,
   integer boxes, repeat outputs or two backends do not close these gates.
   The ORT four-thread versus native six-thread profile explanation remains
   a hypothesis until the queued counterfactual executes. Keep the original
   references and thresholds. Evidence: `grounding-v806-current-23/receipt.json`
   and its CUDA/Vulkan reports.
2. **P1 — tracker storage lifetime is not bounded by its history window.**
   `sam3.cpp` allocates frame features, spatial PE and pointers into the shared
   `tracker.ctx` and appends their buffers to `owned_buffers` (around lines
   12521–12624). Eviction erases bank entries without releasing those buffers;
   only `sam3_tracker_reset` frees them (around line 13166). Replacing an
   existing same-frame pointer also allocates before replacing it. The fixed
   4096-tensor metadata arena remains finite even when the bank length is
   capped. This is a source-level lifetime defect; the pending 160-frame
   baseline has not yet measured its runtime growth or failure boundary.
   The prepared per-slot candidate remains unapplied. SAM2 Tiny's existing
   20-frame, two-process, three-backend mask proof does not cover four model
   variants, arbitrary duration, corrections or repeated reset/replay.
3. **P1 — YOLOv6Face is not a complete model port.** The three original
   exports and source adapter are pinned, and native attention operators plus
   a five-point reference adapter are committed. Operator execution and real
   source capture are queued, not passed. The converter still requires square
   RGB inputs (`convert_yolo_source_gguf.py:1127`) and distance heads whose
   regression channels divide by four and classifier channels equal 80
   (`:1165`). The face exports instead have 14 regression/landmark channels,
   one class, and Small has a 192x320 canvas. Native head conversion, catalog,
   shared manifest consumers and model-level backend acceptance remain open.
4. **P2 — explicit YOLO input dimensions do not drive preprocessing.**
   `yolo_capi.h:125` promises an inference-size override and session creation
   uses it, but the public pose path calls letterbox with `meta.imgsz`, then
   rebuilds the graph to that resulting canvas (`capi.cpp:1134`). Other
   image paths follow the same pattern. This prevents the promised explicit
   rectangular canvas from being honored; it is broader than the face port.
5. **P2 — the pose UI has COCO-specific names and filtering.**
   `AnnotationWorker.cpp:2667` uses the first entries of the fixed COCO-17
   label list for every pose model, and filters invisible, zero or out-of-box
   points. The original face adapter emits all five literal config names,
   source-rounded coordinates and source group/order semantics. Merely
   returning five native keypoints would therefore still give incorrect saved
   face annotations. The reference-probe correction is not a production UI fix.
6. **P2 — actual source UI/workflow gaps remain.** MM-Grounding-DINO import is
   disabled in `AnnotationWindow.cpp:6752`, while upstream provides an active
   annotation-file import. Its current "AICore grounding text result contract"
   explanation assigns a file-format operation to the wrong owner: importing
   existing annotations does not require model inference. PDF preview in
   `PpocrDialog.cpp:1423` only reads existing cached page images; it does not
   render an uncached PDF. Formula editing at `:1843` uses a plain multiline
   dialog, whereas the pinned upstream editor has a rendered LaTeX preview.
   Rich-text editing already exists and must not be listed as absent.
   Complete window/gesture/screenshot and native Windows/macOS acceptance
   are not established by the Linux scoped cases or the point-cloud map.
7. **P2 — complete current-artifact regression is still missing.** The v741
   96-scene dual-Qt aggregate, v704 192-row CPU source aggregate and v718 GPU
   controller were interrupted. Later task-local passes remain valid within
   their scopes, but do not replace those complete aggregates. The current
   v804 focused contracts and 23-scenario grounding selection also do not
   qualify the newly committed, still unbuilt YOLO operators. Final release
   sampling and controlled performance evidence remain separate gates.
8. **P2 — status documents and receipts contain stale claims.** Earlier
   ENGINEERING prose says 205 point-cloud gaps and no rich-text editor;
   current sources contradict both. The retired v744 receipt still says
   `RUNNING_rmbg-qt6-quant`, but PID 1378851 is absent. Treat that receipt as
   interrupted/stale, not active or passing, and do not restart its retired
   dispatcher. Historical RMBG numeric failures and the v732 catalog mismatch
   have later scoped passing receipts; do not report them as current failures.

The declaration checker leaves `consumer=None` by design. It cannot supply a
qualified-workflow count, and that field must not be interpreted as proof that
all 204 existing workflows are broken or unimplemented. Conversely, 156
dependency matches are insufficient evidence that 156 workflows are complete.

**Exact unmatched declaration inventory:** 39 rows have no matched remote
asset role; three have partial roles; three have every remote role pinned but
no joint scenario; Florence uses a non-URL Hugging Face model ID; two are
service configurations. Existing source exports can be aliases or components
of existing native models, so compare weights and reuse their owners before
proposing another engine. Filenames below are relative to upstream
`anylabeling/configs/auto_labeling/`.

| Adapter type | Config filenames | Remaining binding/acceptance surface |
|---|---|---|
| `clrnet` | `clrnet_tusimple_r18.yaml` | Exact source checkpoint, native catalog/consumer and lane truth not bound |
| `edge_sam` | `edge_sam.yaml`, `edge_sam_with_chinese_clip.yaml` | Encoder/decoder and Chinese-CLIP auxiliary sources unbound |
| `efficientvit_sam` | `efficientvit_sam_l0_vit_h.yaml`, `efficientvit_sam_l1_vit_h.yaml` | Exact encoder/decoder sources unbound |
| `florence2` | `florence2_large_ft.yaml` | Existing native port has source proof; non-URL model ID needs explicit receipt binding |
| `geco` | `geco_sam_hq_vit_h.yaml` | Encoder, external data and decoder sources unbound |
| `grounding_dino_api` | `grounding_dino_api.yaml` | Service adapter exists; vendor live acceptance remains operator-deferred |
| `yolov8` | `hyper_yolos.yaml` | Exact Hyper-YOLOS source unbound |
| `yolov8_seg` | `hyper_yolos_seg.yaml` | Exact Hyper-YOLOS segmentation source unbound |
| `internimage_cls` | `internimage_l_22kto1k_384.yaml` | Exact classifier checkpoint/catalog/source gate unbound |
| `segment_anything` | `mobile_sam_vit_h.yaml`, `segment_anything_vit_b_quant.yaml`, `segment_anything_vit_b.yaml`, `segment_anything_vit_h_quant.yaml`, `segment_anything_vit_l_quant.yaml`, `segment_anything_vit_l.yaml` | Existing SAM engine reuse requires exact export/weight/default equivalence, including quantized exports |
| `remote_server` | `remote_server.yaml` | Existing service adapter; needs service-specific acceptance binding rather than a weight URL |
| `rtmdet_pose` | `rtmdet_m_coco_person_rtmo_m.yaml` | Exact two-stage detector/pose checkpoint pair unbound |
| `sam_hq` | `sam_hq_vit_b.yaml`, `sam_hq_vit_h_quant.yaml`, `sam_hq_vit_l.yaml` | Existing HQ path does not bind these full export pairs; L decoder only is pinned |
| `sam_med2d` | `sam_med2d_vit_b.yaml` | Exact medical encoder/decoder sources unbound |
| `segment_anything_2_video` | `sam2_hiera_base_video.yaml`, `sam2_hiera_large_video.yaml`, `sam2_hiera_small_video.yaml`, `sam2_hiera_tiny_video.yaml` | Existing SAM2 engine; four original-checkpoint video gates and shared bindings remain queued/open |
| `segment_anything_3` | `sam3_vit_h.yaml` | Existing SAM3 engine; exact encoder/decoder/language export plus external-data identity not bound |
| `upn` | `upn.yaml` | Exact original checkpoint/catalog/source gate unbound |
| `yolo11_obb_track` | `yolo11s_obb_botsort.yaml` | Exact car/bus OBB checkpoint and tracking workflow unbound |
| `yoloe` | `yoloe_11s.yaml`, `yoloe_v8l.yaml` | Existing YOLOE path; exact promptable/prompt-free/MobileCLIP source trio unbound |
| `yolov5_obb` | `yolov5m_obb_csl_dotav15.yaml`, `yolov5m_obb_csl_dotav20.yaml`, `yolov5n_obb_drone_vehicle.yaml`, `yolov5s_obb_csl_dotav10.yaml` | Exact CSL/angle head and dataset-specific source checkpoints unbound |
| `yolov5_ram` | `yolov5m_ram.yaml` | Both roles pinned; no joint composite scenario |
| `yolov5_sam` | `yolov5s_mobile_sam_vit_h.yaml` | Detector, encoder and decoder assets pinned; joint detector-to-mask scenario unbound |
| `yolov5_resnet` | `yolov5s_resnet50.yaml` | Detector pinned; exact ResNet classification stage and composite proof unbound |
| `yolov6_face` | `yolov6lite_l_face.yaml`, `yolov6lite_m_face.yaml`, `yolov6lite_s_face.yaml` | Native head/canvas/labels and three-backend original-source model acceptance incomplete |
| `yolow` | `yolov8l_worldv2_cc3m.yaml` | Exact CC3M detector source unbound |
| `yolov8_obb_track` | `yolov8n_obb_botsort.yaml` | Exact car/bus OBB checkpoint and tracking workflow unbound |
| `yolov8_sam2` | `yolov8s_sam2_hiera_base.yaml` | All three roles pinned; no joint detector/SAM2 scenario |
| `yolow_ram` | `yolov8s_worldv2_ram_plus.yaml` | Both roles pinned; no joint detector/RAM++ scenario |
| `yolo26` | `yolo26s_trt.yaml` | TensorRT source config still needs equivalent original weights/defaults and native GGML acceptance; do not add TensorRT inference |
| `yolox_dwpose` | `yolox_l_dwpose_ucoco.yaml` | Exact YOLOX/DWPose pair and full body/hand/face workflow unbound |

The inspected production AICore/qAnyLabeling C++/CMake and frozen native
libAICore direct ELF dependencies contain no ONNX Runtime or TensorRT inference
dependency. The training dialog's TensorRT string selects an export format;
offline ONNX conversion/reference tools are separate from product inference.
This is a scoped static/link inspection, not a newly built dependency closure.
GroundingDINO vendor live-token acceptance remains explicitly deferred by the
operator; it does not explain the local GPU numeric failure or suspend Vulkan.

Continue from the retained serialized matrix, then its queued attribution,
dual-Qt GL, four-variant video/lifetime and face operator/source gates. All
owned changes remain on the required branch, other sessions' staged work is
preserved, and command-local heavy concurrency stays serial with compute threads
<=6, build jobs 2 and CTest jobs 1.


### Continuation v814-v819: qualified owner fixes

This follow-up supersedes the corresponding source findings above only within
these measured scopes. The 204-config declaration count remains 156 matches
and 48 unmatched declarations; it is not a model or workflow completion count.

| Earlier finding | Current result | Evidence under model-port inspection |
|---|---|---|
| Tracker allocations survive history eviction | Per-slot context/buffer ownership and same-frame reuse; all 160 CUDA masks equal before/after, steady allocation span 224 MiB to zero | sam2-v814-slot-owner/lifetime-ab.json |
| Long tracker lifetime unmeasured | CPU/CUDA/Vulkan each pass 160 frames and reset/reuse; independent original-mask comparison covers the first 20 frames only, all minimum IoU above 0.9973 | sam2-v814-slot-owner/after-{cpu,cuda,vulkan}-160.json |
| Public YOLO input dimensions ignored | Existing inference paths now consume resolved width/height; rectangular fixed/auto-padding analytic gate passes both Qt majors | alignment-v816-gates/{qt5-contracts.xml,receipt.json} |
| New face-related YOLO operators unqualified | Seven CUDA operator cases pass; six pass on CPU and Vulkan, each with exactly one declared CUDA-only skip | alignment-v816-gates/operator-{cpu,cuda,vulkan}.xml |
| MM-Grounding-DINO file import disabled | Existing importer/writer handles selected category thresholds, cancel, rejected replacement, invalid data and successful replacement; real-GL workspace passes three times per Qt major | alignment-v819-ui-gates/receipt.json |
| MMGD output lacks original-format comparison | Six real UI exports match the unmodified pinned converter/reset/template annotation fields; native/upstream writer versions are reported separately | alignment-v819-ui-gates/qt5-workspace-{1,2,3}/original-comparison.json; Qt6 counterparts under qt6-noble/v819-qt6-workspace-{1,2,3}/ |

The initial v816 UI failure remains recorded: its build queue omitted
QANYLABELING_PLUGIN and loaded the old shared object. v819 explicitly builds
both actual plugin targets before repeating every UI case; no assertions or
product behavior were relaxed. Both Qt builds and all ten focused CTests pass.

The v806 grounding CPU run also finishes 22 PASS / 1 FAIL. v808 confirms that
four-thread source output matches the original reference and six-thread source
output matches the prior six-thread candidate, on every backend. The complete
23-scenario new-runtime rerun at the fixed original thread profile remains
required; the isolated attribution PASS is not stitched into v806.

YOLOv6Face original source capture is complete for three exports, two face
images and a zero-image negative, each twice. Native model conversion,
five-point UI/coordinate semantics, catalog and three-backend numeric gates
remain open. PDF rendering, formula preview, the remaining exact model/workflow
bindings, complete current-artifact aggregates and native platform acceptance
also remain open. Keep the command-local six-thread resource cap.


### Continuation v820-v821: original YOLOv6Face exports through the existing engine

- The Small, Medium and Large original exports now convert to the existing
  AICore YOLO pose engine. No production ONNX or TensorRT runtime is added.
  Preserve the original four strides, the Small 320x192 input canvas, five
  two-coordinate landmarks and original max_det=1000. Task metadata owns
  landmark names and the face annotation style; the public typed result
  exposes them to the existing qAnyLabeling worker and custom GGUF importer.
- Match the original float32 rescaling, round-to-even, clipping and output
  order. Preserve all five points, the original `nost_tip` label and source
  grouping order when saving annotations. Standard COCO pose behavior stays
  on its existing path.
- Final F32 acceptance passes 36/36 original-source comparisons across
  CPU/CUDA/Vulkan: three models, two images, a low-confidence case and a
  zero-output image, with one warmup and two measured forwards per row.
  Ordered boxes and landmarks match exactly; maximum score error is
  3.039836883544922e-06. Existing YOLOv8n COCO pose and YOLO11s detection pass
  six additional original-source rows across all three backends.
- Both Qt majors build the affected runtime/plugin/test targets and pass
  three focused CTests each. Eighteen real-GL custom-model imports and saved
  annotation comparisons pass (three models, two Qt majors, three repeats).
  The existing workspace gate also passes three repeats per Qt major.
  Native CUDA and CPU/Vulkan operator gates pass; the latter retains its
  declared CUDA-only operator skip. The strict qAnyLabeling ABI check passes.
- F16 and Q8_0 remain unqualified: the initial 81-row candidate sweep has
  50 passes and 31 failures, including integer geometry differences and
  Q8_0 score errors. Raw failed receipts are retained. The corrected source
  max_det and final acceptance above qualify only the three local F32 files.
- Evidence below the established model-port-inspection root:
  yolov6-face-v820-native/{gate-receipt.json,landing.json};
  yolov6-face-v821-source-limit/{qualification-summary.json,numeric-receipt.json,
  gate-receipt.json,existing-models.json}. The final numeric/UI receipts pin
  libAICore SHA-256 884eeba6cee1185bf2dcd7a900799242fe728990ab1d6a577d7b887ca0722817.
- These files are local-only. Stable publication URLs, task catalog/digests
  and common-manifest consumers remain pending; the 156 declaration matches
  and 48 unmatched upstream configurations are not changed by this scoped
  result. Full current-binary GroundingDINO 23-scenario acceptance, the SAM3
  shared-owner regression and the remaining workflow aggregates stay open.


### Continuation v817/v822: current-binary complete source selection started

- The frozen runtime and probes are rebuilt after v821 acceptance. All 1,796
  compiled-source identities match the copied execution sources; libAICore
  remains 884eeba6cee1185bf2dcd7a900799242fe728990ab1d6a577d7b887ca0722817.
- The common runner is executing the exact 23 retained original-source
  scenarios in Vulkan, CUDA, CPU order, serially. Match the original capture's
  four-thread profile; preserve every threshold, two process repeats, one
  warmup and two measured forwards. This includes the formerly failing
  Swin-B bus row. A RUNNING receipt is not final passing evidence.
- Evidence: grounding-v817-reference-profile-23/{prepared-build/build-contracts.json,
  freeze-source-consistency.json,receipt.json,vulkan.log,cuda.log,cpu.log}.
  Per-backend logs and reports exist only after that backend starts.
- The existing real-model bench_sam3_backend_acceptance is prepared for the
  next serial step in sam3-v822-slot-owner/run_gate.py. It has not run yet;
  its own guard requires the current 23-scenario queue to finish first.
- A separate static consumer audit finds COCO-17 skeleton edges incorrectly
  applied to five-point face results in qYOLO still/live previews. The
  existing helper regression and a three-file owner candidate are prepared
  under yolov6-face-v823-consumers; no display fix or acceptance is claimed.
  The qAnyLabeling source-compatible import/save gate remains scoped PASS.


### Continuation v824-v828: exact remaining sources and published face assets

- Acquired and SHA-256 pinned the original Hyper-YOLO detection and
  segmentation exports and YOLOv8L-WorldV2-CC3M export from the registered
  upstream configurations. Source protobuf inspection establishes distinct
  learned CC3M weights; ordinary World-L weights cannot substitute for them.
- Native candidates extend the existing YOLO converter, graph and operator
  gate. Hyper-YOLO retains the original distance exponent, threshold,
  hyperedge normalization and residual/BN/SiLU sequence. CC3M retains the
  original frozen guides, divisors, biases and classifier vocabulary. Neither
  candidate adds production ONNX inference or a second inference owner.
- These candidates have not been built or numerically qualified. The serial
  gates under hyper-v825-native and world-cc3m-v826-native follow the retained
  grounding/SAM3/qYOLO queue; they must retain every original-source failure.
- Published the three previously qualified YOLOv6Lite Face F32 files at
  Asher-1/YOLOv6Face-GGUF revision
  cf23001e6d98efd3c715dbb11631086a07f10b5e. All 18 reviewed repository files,
  including 9,606,016 model bytes, passed full anonymous SHA-256 readback.
  The model card includes source/conversion identities, GPL-3.0 provenance,
  scoped source/UI evidence and the unqualified F16/Q8_0 and platform limits.
- Evidence: yolov6-face-v827-publication/{publication.json,bundle-review.json}.
  Six candidate edits in existing catalog/digest/contract/GUI-test owners and
  twelve additive common-runner scenarios are prepared under
  yolov6-face-v828-catalog. Both Qt manifest views pass schema/input ownership
  checks; the proposed accuracy gates accept twelve prior CPU truth receipts.
  The demo fixture URL returns the exact pinned original bytes.
- This is declaration validation only: published-catalog builds, a previously
  absent shared cache, two independent processes per scenario on CPU/CUDA/
  Vulkan, and three catalog GUI repetitions per model and Qt major are queued
  after the existing model work. No additional heavy job is running. The
  queue checks predecessor identities, source hashes and the required branch.
- The current declaration audit remains 156/204 until the owning declarations
  actually land. Those counts never establish complete workflow acceptance. The
  complete current-binary aggregates, other unmatched models/compositions and
  PDF/formula work remain open.

### Continuation v829: bind the existing Florence-2 source snapshot

- The existing native Florence-2 implementation is reused. Bound the exact
  upstream `microsoft/Florence-2-large-ft` model id to revision
  `4a12a2b54b7016a48a22037fbd62da90cd566f2a`, its original checkpoint,
  configuration, generation settings, tokenizer, processor and model modules.
  All eight local SHA-256 values agree with the existing independent CPU
  captures; public pinned Hugging Face metadata verifies their source identity.
- Eight inputs now belong to the shared sample catalog, and all 56 existing
  Florence scenarios declare the entire snapshot alongside their original
  image fixture. Both native and Qt6 manifest views pass input ownership and
  numeric-contract parsing. The existing inventory checker rejects mutable
  revisions, missing or substituted files, invalid digests, ambiguous snapshots,
  unsafe paths and configuration files substituted for checkpoint weights.
- The lightweight inventory suite passes 33/33. Evidence is retained under
  `florence-v829-source-binding/`: `prepared.json`, `static-binding.json`,
  `public-source-verification.json`, `applied.json` and `unit-inventory.json`.
  No production ONNX runtime, inference owner or numeric threshold changes.
- This closes a source-declaration binding gap, not a new model/runtime gate.
  The fresh declaration audit is 157/204, with 47 unmatched declarations;
  every executable consumer remains unverified by declaration matching alone.
  Historical 56-row source results remain scoped to their recorded artifacts.
  Current-binary aggregates, other ports/compositions, PDF and formula workflows
  and the user-deferred vendor-service token acceptance remain open.


### Continuation v830-v831: reuse the published original SAM2 Small model

- Added the previously missing original SAM2 Small F32 file to the existing
  `Asher-1/sam3-gguf` repository at immutable revision
  `d5db0183b167e6e3df1588c5484c534b59de8ef9`. All ten added/updated files
  passed anonymous full-download SHA-256 verification. The model is
  184,212,864 bytes, SHA-256
  `fdec5a28dae221f4915de587039bc6a555897cbb5385e5f9d31fe114beb4d8a9`.
  Existing model/provenance bytes are unchanged. The publication command's
  initial post-commit assertion rejected the service's automatic single LFS
  rule; the separate readback receipt records and checks that exact delta.
- Extended the existing SAM catalog, digest, catalog contract, reference
  packer and public-ABI acceptance probe on `users/dahailu/v3.9.5`. Reuse
  the current AICore tracker and upstream converter; no second SAM engine
  or production ONNX inference is introduced. PVS seed proposal identity is
  associated with the registered tracker id, as in the existing VideoWorker;
  propagation results must preserve the actual source object identity.
- Sixteen tiny lossless-format and invalid-capture checks pass. The proposed
  common scenarios bind all four exact original checkpoints to twenty
  independent CPU camera masks, IoU >= 0.99, exact count/instance identity,
  unchanged borrowed pixels, reset/reseed equivalence and exact hashes across
  two process repeats. These new common scenarios, dual-Qt builds and native
  CPU/CUDA/Vulkan runs are pending in the existing serial queue. The sampler
  is diagnostic (zero warmups, one forward), never performance evidence.
- Evidence: `sam2-v830-small-publication/{publication.json,readback.json}` and
  `sam2-v831-common-video/{landing.json,pack-checks.json,serial-queue.json}`
  under the retained model-port inspection directory. No new compiled or
  model acceptance is claimed by these code/format results.
- Current v817 Vulkan regression has fourteen passing source scenarios and nine
  VRAM skips while another session retains GPU compute allocations. The latter
  remain unverified; CUDA and CPU continue serially with the frozen current
  runtime. Foreign sessions and desktop processes are retained, and the VRAM gate
  is unchanged. This does not close the complete 23-scene three-backend
  regression, the remaining 204 workflows, PDF/formula support, or the
  user-deferred vendor-service acceptance.

- v831 preparation follow-up: four common camera-source scenarios and four
  exact official checkpoint inputs are now appended in both source views.
  Each scenario also consumes the existing pinned `objects-detection-samples`
  archive, including `people-walking.mp4`; no parallel video asset is added.
  Twenty lossless RGB PNGs are shared by the four pinned source captures.
  Shared-parser/inventory checks pass at 161/204 dependency declarations
  (43 unmatched). See `sam2-v831-common-video/{preparation.json,static-binding.json}`.
  This is source/format evidence; current compiled and workflow gates remain
  pending. Shared-GPU occupancy is recorded for numeric runs; their elapsed
  times are diagnostic, with the common VRAM guard unchanged.


### Continuation v832-v833: complete the retained Grounding and SAM-HQ gates

- Prepared a serial Vulkan supplement for the nine v817 VRAM skips. It retains
  the frozen runtime, exact independent references, source identities, original
  sampling profile and unchanged 8192 MiB guard. The fourteen passing Vulkan
  rows and original skipped/failed receipts remain intact. CUDA and CPU finish
  before the supplement; no complete 23-scene backend verdict is claimed yet.
- The original standalone SAM-HQ configurations require B/L floating encoders
  and an H dynamic-quantized encoder. The isolated candidate generalizes the
  existing SAM graph, decoder and offline converter from validated source
  dimensions; it adds no inference engine, public ABI or production ONNX path.
  The legacy L encoder's 444 tensors and decoder's 158 tensors retain exact
  names, shapes, types and bytes. Eleven source-binding format/rejection checks
  and the sixteen-scenario common-runner declaration dry run pass.
- Original exports are downloading one at a time for offline conversion and
  independent original-adapter CPU masks. The serial v833 gate follows SAM2
  video acceptance: three new variants plus legacy L-quant regression, each
  with point, box, mixed and negative prompts, native CPU/CUDA/Vulkan and Qt6
  CPU, two processes per scenario. Builds use two jobs; compute threads stay
  at most six, including two source sessions with three threads each.
- The three candidate source files remain isolated and uncompiled. Source
  changes land on users/dahailu/v3.9.5 only after older source-pinned gates
  release them. Publication, catalog/GUI integration and numerical acceptance
  remain required. Dependency declarations remain 161/204, with 43 unmatched;
  declaration matching does not establish complete workflow acceptance.
- Evidence under the retained model-port inspection root:
  grounding-v832-vulkan-completion/run_gate.py and
  samhq-v833-source/{preparation.json,existing-encoder-mapping.json,
  existing-decoder-mapping.json,reference-binding.json,manifest-format.json,
  serial-queue.json}.


### Continuation v834: retain negative-only SAM prompts

- Fixed the existing qAnyLabeling Run/download dispatch and worker guards to
  recognize negative points. Explicit negative prompts also take precedence
  over selected detection boxes, as positive points and drawn boxes already do.
- Extended the existing worker probe with a negative-only mode and the existing
  real-plugin Run test with empty-prompt rejection, negative-only inference,
  manual-shape preservation and identical masks with/without a selected box.
  The new CTest uses the existing virtual-display prefix and xcb environment.
- These source changes are on users/dahailu/v3.9.5; the serial v834 gate follows
  the existing SAM-HQ queue. Two-job builds, three GUI processes on each Qt
  major and CPU/CUDA/Vulkan worker runs remain pending. The strict plugin
  boundary audit passes; source checks do not establish runtime acceptance.
- All original SAM-HQ B/L/H inputs are downloaded. Static mapping passes for
  the L floating encoder (345 tensors), H quantized encoder (588 tensors) and
  H floating decoder (158 tensors). The v833 candidate is still isolated;
  inference, publication and catalog/UI integration remain required.
- Retained evidence: sam-negative-v834-ui/{landing.json,preparation.json,
  queued-face-rebase.json,serial-queue.json}; samhq-v833-source/
  {source-downloads.json,vit-l-weight-mapping.json,vit-h-weight-mapping.json}.
  Declaration coverage remains 161/204, with 43 unmatched.

### Continuation v835: expose existing detector and RAM composition

- Ordinary detection hid the existing object-description worker. The shared
  detector controls now expose the same catalog-backed RAM selector and tag
  options as YOLO-World, including shared dependency preparation. The existing
  worker remains the inference owner and uses four compute threads for its
  RAM session; no second model catalog, downloader, or inference graph is added.
- The existing real-plugin Run test now accepts a YOLOv5 source-catalog mode
  with the original person/car filter and thresholds. It retains stale-result,
  per-object description, integer geometry, undo/redo, reload, language/filter
  options, and empty-result checks. The existing worker probe covers the same
  ordinary-detector composition without replacing the YOLO-World path.
- The existing YOLO source-reference probe can compare both original component
  checkpoints on every exactly matched half-open integer crop, with complete
  RAM vocabulary/selected-tag checks and a combined output fingerprint. Any
  crop, count, tag, stability, checkpoint pin, or required-metric error fails.
  Twenty tiny synthetic failure-path checks, Python syntax/HELP, and the strict
  plugin boundary audit pass; these checks do not execute a model.
- Original YOLOv5-RAM preprocessing was reproduced failing uint8 in-place
  division on two input sizes. Original YOLO-World-RAM correctly joins a list
  of labels; the earlier character-join suspicion was disproved. The proposed
  joint reference is explicitly component truth, not repaired original-wrapper
  acceptance. Both original source files remain unchanged.
- The six owned source files are retained on users/dahailu/v3.9.5. Exact
  three-way rebases preserve the waiting face-catalog and negative-point tests;
  their assertions and numerical gates are unchanged. Other staged bytes stay
  identical. Native CPU/CUDA/Vulkan model gates, dual-Qt builds and three real
  UI process repeats per Qt major remain pending in the serial queue.
- Evidence: yolo-ram-v835-source/{source-before.json,landing.json,
  original-preprocess-failure.json,world-original-return-contract.json,
  static-checks.json,candidate-identity.json,queue-before/}. Dependency
  declarations remain 161/204 with 43 unmatched until the joint scenarios are
  actually registered. No complete workflow, release, speed or cross-platform
  acceptance is claimed.

### Continuation v836: preserve negative-only camera prompts

- Fixed the existing SAM tracker C ABI empty-prompt predicate: a label-zero
  point is valid input, matching both the native PVS owner and the pinned
  upstream camera adapter. No graph, model, public ABI or plugin is added.
- Extended the existing camera capture packer and backend probe to preserve
  point coordinates and labels. Negative-only source cases can represent an
  empty mask; empty/empty IoU is exact equality, while existing box and
  positive-only non-empty checks remain in force. Mask IoU stays >= 0.99,
  with exact identity, input ownership and reset/reseed checks.
- Twenty-eight tiny transport/original-prompt checks and the strict plugin
  boundary audit pass. The additive SAM-HQ producer rebase retains all
  standalone-source binding checks; old queue metadata is preserved.
- The serial v836 gate follows detector/RAM validation. It will capture
  negative, positive and mixed original Tiny camera prompts on three frames,
  build and run contract checks on both Qt majors, then use the common runner
  on CPU/CUDA/Vulkan and Qt6 CPU with two process repeats and two measured
  forwards. These model gates remain unverified; no complete video UI,
  performance, release or complete 204-config claim is made.
- Evidence: sam-negative-v836-tracker/{source-before.json,landing.json,
  static-checks.json,run_gate.py,serial-queue.json}; later receipts must be
  reviewed before closing this item.

### Continuation v837: exact trained car/bus OBB source variants

- Added two pinned offline variants to the existing YOLO converter. These
  original trackers use custom two-class car/bus weights, not the generic
  fifteen-class OBB checkpoint. Every learned parameter and shared bias must
  match the official export by name, shape and value; the fixed DFL projection
  and complete convolution inventory remain mandatory. Existing GGML graph,
  C ABI and runtime owners are reused. Only F32 is proposed for qualification.
- The existing original-source probe accepts the unchanged tracking adapters
  for detector-component comparison and explicitly reports tracking acceptance
  as false. Twenty-seven tiny parameter rejection/preservation checks pass;
  185 existing conversion routes remain unchanged across pending variants.
- Both official release files and their SHA-256 values are retained. The
  original YOLO11 configuration has a broken filename URL; the actual official
  release attachment was resolved without inventing a replacement model.
- The queued isolated local manifest uses the common validator on native CPU, CUDA
  and Vulkan. It requires a positive original input for each model and preserves
  existing per-box geometry, score and repeatability thresholds. Conversion,
  numerical gates, published catalog entries, tracker ID/GMC and actual video/UI
  integration remain unverified. No complete model or tracking migration is
  claimed. Evidence: obb-track-v837-source/{source-downloads.json,
  trained-pins.json,static-checks.json,route-checks.json,landing.json,
  inputs.json,run_gate.py}.

### Continuation v838: recover interrupted serial gates honestly

- An existing SAM2 waiting process exited with SIGTERM (143), leaving a
  nonterminal receipt. Its successors incorrectly treated later failed
  wrappers as permission to start while Grounding was still active. Only
  this session's premature successor tree was stopped; unrelated sessions,
  desktop services and the frozen Grounding gate were preserved. Failed Qt5
  builds and partial original captures remain under interrupted-attempts.
  Overlapping samples are not controlled performance evidence.
- Replaced the remaining chained waiters with one queue owner that waits for
  all five retained earlier owners, verifies terminal completion records,
  checks process identities and remaining child groups, and halts on an
  unexplained process loss. Commands remain serial, model threads <= 6,
  build jobs 2 and CTest jobs 1. No machine-wide controls are used.
- Fixed the existing negative-point UI test's JSON filename value: materialize
  the filename with QFileInfo before QJsonValue construction. QStringBuilder
  plus an implicit QJsonValue conversion caused the Qt5 build failure. All
  existing assertions remain intact. This generic test construction issue is
  recorded here; dual-Qt compilation and real UI repeats remain pending.
- The detector/RAM declaration commit completed before its failed build. The
  retry verifies and reuses that exact ancestor commit rather than appending
  duplicate scenarios. A fresh inventory finds 163/204 dependency declarations
  and 41 unmatched; component declarations do not establish complete wrapper
  or model acceptance. Thirteen static recovery checks pass.
- Evidence: serial-recovery-v838/{repair.json,checks.json,anchors.json,
  run_queue.py,queue.json,interrupted-attempts/}; the exact stopped process
  identities are in obb-track-v837-source/serial-recovery-stop.json. The six
  retained gates restart only after all earlier owners finish. Complete migration
  and regression are unfinished.

### v838 continuation: Grounding CUDA and the consolidated queue

- The frozen new runtime passes all 23 Grounding CUDA accuracy scenarios,
  each with two process repeats against pinned independent source captures.
  The report SHA-256 is
  `25c171cae8ad44f44c4652fe1ec8b0dd2a3741cee9846ceaf97633cb15de3446`;
  serial-recovery-v838/grounding-cuda-23-review.json verifies backend identity
  and unchanged runtime bytes. This developer-profile result is not controlled
  performance or complete release evidence. CPU is running; Vulkan still has
  14 passing rows and nine VRAM-guard skips awaiting the exact supplement.
- The initial five-owner recovery plan above was further consolidated before
  any waiting successor started. One owner now waits only for Grounding's
  terminal receipt, then runs all 11 retained gates sequentially. The first
  gate includes the unchanged Vulkan supplement. Exact stopped, childless
  waiter identities are in serial-recovery-v838/replace-owned-waiters.json;
  anchors.json and run_queue.py describe the active plan. Compilation, model
  runs and CTest remain serial with at most six compute threads.
- Declaration coverage remains 163/204, with 41 unmatched configurations.

### v839: original OBB association validation remains open

- Extended the existing qYOLO tracker harness with OBB rows, original tracker
  configuration and exact RGB8 pixels; retained all six existing comparison
  routes and their numeric tolerances. No tracker algorithm or public ABI was
  added, copied or moved. The pinned original source's RGB/BGR grayscale
  difference remains visible to the new comparison.
- Removed only the detector probe's duplicate early empty-reference rejection.
  All 392 existing scenarios retain their explicit result-count checks and
  unchanged numeric bounds; the two custom car/bus models still require an
  aggregate real positive input for each model. Thirty-eight tiny transport,
  malformed-input, field-difference and AST-preservation checks pass.
- Actual tracker/OBB/GMC comparisons and native/Qt6 builds remain pending in the
  same serial queue, after the exact detector gate. Evidence is under
  tracker-v839-original/{checks.json,landing.json,run_gate.py}. Synthetic
  association checks cannot establish model, real-video or UI acceptance.
  Declaration coverage remains 163/204.


### 2026-12-06: frozen official baseline and installed Python tracking gap

- Fresh official API queries confirm default branch `main` at
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1`, committed
  `2026-11-26T16:30:25Z`; the latest release remains `v4.3.4`, published
  `2026-11-26T16:50:05Z`. This immutable commit is the current audit baseline.
  The candidate started at `adc238acb2496616df29e71bf1877dadf947d72c`
  and another session advanced HEAD to
  `4f32d609607455a028ae3c94d0b612d4d7d7d45f` during inspection.
  Staged and unstaged snapshots were preserved; a clean HEAD alone does not
  identify the modified candidate.
- The existing inventory tool rechecks all 204 configurations in 91 loader
  families: 166 have dependency declarations and 38 remain unmatched. Each
  row in `model-coverage-matrix.json` records its exact configuration/adapter
  digest, original assets/defaults, declared roles, scenario IDs and source
  Python owners. Component execution, complete workflow, official numerical
  alignment and installed-wheel acceptance are separate unverified fields.
  Existing SAM/SAM-HQ components do not close exact-checkpoint gaps.
- `workflow-coverage-matrix.json` inventories 1,158 named official behavior
  tests plus two workflows, from 133 hashed source files. It routes image,
  video, point-cloud, prompts, training, batching, import/export, persistence,
  recovery, settings and lifecycle to their existing owners. The point-cloud
  mapping checker accepts 368 existing mappings (247 covered, 114 adapted,
  seven excluded); this is structural mapping evidence, not a current Qt UI
  execution. Other candidate owner routing still requires test-level review.
  Host update/installer behavior requires an explicit applicability decision.
- An isolated installation of the previous formal wheel reproduces four
  missing SAM tracking entry points. The existing C ABI already owns encoded
  frame prompting, mask initialization, instance refinement and frame-position
  queries. Their C++ facade and pybind implementations now call that ABI and
  return owned `PromptSegmentationResult` values. The existing example gains
  point/box tracking initialization and the existing camera profile option.
  No second inference engine or model/download catalog is introduced.
- The baseline public-surface test fails as expected; retain its XML and log.
  The inventory suite passes 33 tests plus 18 subtests; the common validator
  passes 193 tests plus 5,591 subtests; eight image-format example checks and
  18 CI-helper contracts pass. These are scoped structural/unit results.
  A current formal wheel, its installed model checks, backend numerical gates
  and dual-Qt workflow execution are still required.
- Linux/Windows workflows run installed Python contracts but do not enable
  real-model acceptance by default. At the initial inventory, macOS performed installed import/backend smoke
  checks while its full Python-test step was commented out (see the dated
  continuation below). Current
  local HEAD has no remote workflow run; GitHub check lookup returns 422
  because that commit is not available remotely. No current remote CI pass
  or native Windows/macOS acceptance is inferred.
- Evidence root: `build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/`.
  `acceptance-state.json` hashes the frozen audit and failure evidence;
  `baseline.json`, `official-test-workflow-sources.json`, both coverage
  matrices, `cabi-facade-surface.json`, `baseline-missing-api.xml`, and
  `current-head-runs.json` retain provenance and claim limits. The lexical
  C ABI audit is a review aid: a missing direct facade call may be an option,
  deleter or legacy alias, not a missing Python feature.

#### Formal wheel follow-up: Linux CPU installed evidence

The official remote head was checked again with `git ls-remote`; both `main`
and `v4.3.4` still resolve to
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. The formal Linux CPU wheel is
`cloudviewer_cpu-3.9.5-cp311-cp311-manylinux_2_31_x86_64.whl`, SHA-256
`f525dd0a0fbb12a72c9d2d5c3e69571af958e32b6b454a7efe87be6f061731dc`;
it was built from candidate HEAD `4f32d609607455a028ae3c94d0b612d4d7d7d45f`
with matching pre/post workspace identity hashes. The installed AICore
library SHA-256 is
`1a6357aa9fb98a80e93ada37af12ec1e433d0c3f440728364f60bbfd0e77c284`.

The isolated-wheel suite reports 194 passed and one skipped native Q4 SAM3
recipe. A focused rerun of that exact parameterized case from the same installed
wheel passed (`1 passed in 134.01 s`, CPU, four threads); its report identifies
the installed package and `libAICore.so` digest. The original aggregate report
is preserved as INCOMPLETE, and the focused result is only a supplement, not a
full-suite rerun. The installed wheel also passes a CPU SAM2 Tiny Q8 tracker
exercise and the existing two-frame public Python example. The exact model digest, source-frame digest, operation outputs, peak
RSS, loader maps and package dependency check are retained under
`build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/cpu-r21-formal-wheel/installed-checks/`.
The focused Qt5 CTest subset passes 3/3 and the strict AICore/plugin boundary
check passes. This is package/import/model-smoke evidence, not official numeric
alignment or a full workflow pass. The audit remains INCOMPLETE: 38/204 model
configurations have no declaration match, 853/1,158 behavior rows still need
owner review, every upstream behavior execution remains unverified, and
CUDA/Vulkan inference, Qt6 execution, native macOS/Windows wheel tests and
current-head remote CI are not established. Prior QuerySplat TTO and SAM2
camera numerical issues remain open at their existing thresholds.


#### Wheel CI coverage continuation: macOS AICore contracts — 2026-12-06

The platform workflow inventory confirms Linux and Windows wheel test jobs
install CPU/CUDA artifacts and run Python tests; macOS runs the installed-wheel
smoke check. The macOS job previously left its Python suite commented out even
though the wheel enables AICore. `.github/workflows/macos.yml` now runs a
focused AICore Python contract selection after `test_wheel`: it reactivates
`cloudViewer_test.venv`, checks `AICore_ENABLED` from the installed package,
then runs `python/test/aicore -m "not aicore_model"`. This exercises bindings,
catalog and helper contracts without real-model downloads.

PyYAML parsed all three project wheel workflows and confirmed the macOS step
order. The same test selection passed against the isolated Linux CPU wheel
(459 passed, 96 skipped, 186 deselected, 14.99 s); this is local Linux package
evidence only, not native macOS execution or Actions schema validation.
GitHub's current-head checks lookup returned 422 and the workflow-run query
returned zero runs because candidate HEAD
`4f32d609607455a028ae3c94d0b612d4d7d7d45f` is not available remotely. Native
macOS/Windows wheel jobs and exact-head CI remain unverified. The source
inventory, workflow hashes and local test receipt are recorded in
`build_aicore_wheel_cpu/Testing/anylabeling-upstream-wheel-20261206/platform-ci-inventory.json`
and `platform-workflow-audit.log`.


### 2026-12-06: qAnyLabeling-only recheck against the current upstream

- A live GitHub ref query confirms `CVHub520/X-AnyLabeling` `main` and tag
  `v4.3.4` both resolve to `52017c623014d5c8f23bce90761d9f1df9a8a9e1`
  (commit time `2026-11-26T16:30:25Z`). The official releases page still marks
  `v4.3.4` Latest (published `2026-11-26T16:50:05Z`). This is the frozen
  source and release baseline for this recheck. Candidate HEAD is
  `4f32d609607455a028ae3c94d0b612d4d7d7d45f`; the report records SHA-256
  identities for the inspected qAny source, test, official source and loaded
  build-tree binaries.
- Scope for this continuation is qAnyLabeling upstream behavior only. Wheel
  packaging, Python bindings and wheel CI are owned by another workspace and
  were not changed or counted as qAny acceptance here. Existing shared-tree
  changes remain intact.
- The current Qt5 plugin and configuration probe build successfully. With
  `CLOUDVIEWER_TEST_RUN_HEAVY` unset, qAny CTest reports 36 passed, 109
  skipped, 0 failed out of 145. The plugin test was rebuilt from the current
  source and the focused MM-Grounding-DINO plugin/import and exporter tests
  pass 2/2. The full run is scoped native regression evidence; skipped model,
  network and other capability-gated rows are not acceptance passes.
- The older statement that MM-Grounding-DINO file import is disabled is
  superseded by current source and this run. `AnnotationWindow` registers the
  `AnnotationImportMmgd` action and handles class/category selection and
  replacement; `AnnotationImporter::importMmgd` owns parsing; the plugin test
  drives the real action/dialog path through cancellation, rejected
  replacement, malformed input and successful replacement. This is
  annotation-file import and does not require AICore model inference.
- Two PPOCR workflow gaps remain current. First, `PpocrDialog::renderPreviewPage`
  reads only the existing `files/__PDF_<base>/page_NNN.png` cache; a cache miss
  leaves the preview blank. `PpocrServiceClient` rejects remote parsing when
  no cached page images exist, as exercised by
  `test_ppocr_document.cpp:612-615`. Upstream `ensure_pdf_pages` loads the PDF
  with `QPdfDocument` and renders every uncached page at twice its point size.
  The current Qt5 prefix has no QtPdf module; host `pdftoppm` availability is
  not an application dependency and does not establish portable support.
  Second, formula labels open a multiline `QInputDialog`; there is no rendered
  preview or invalid-source save guard. Upstream routes them to
  `PPOCRLatexBlockEditor`, renders a debounced preview, blocks save on invalid
  LaTeX and renders formula cards; the official test file covers these states.
  On the frozen official checkout, the formula-editor and document-pipeline
  tests run here pass 14/14 (11 editor/rendering, three pipeline cases). This
  verifies the reference behavior only; it does not close the native gap.
  English and Chinese PPOCR docs now describe these observed limits accurately.
- The existing `build_app_qt6` cache is not a current-source Qt6 build: its
  recorded source path `/tmp/acv-parity-qt6-src` is absent. Its five cached
  qAny test binaries also cannot load Qt6 runtime libraries. The attempted
  build returns 2 and runtime CTest returns 8 (0/5); these failures are
  retained as environment/build-tree failures and are not parity results.
- No model numerical comparison or heavy model workflow was run in this
  continuation. Current official numeric alignment, all model-backed
  components, comprehensive interactive behavior coverage, a current Qt6
  build/run and the two PPOCR gaps remain open. The Qt5 pass must not be read
  as complete upstream alignment.
- Evidence: `build_app/Testing/qany-upstream-alignment-20261206/report.json`,
  with Qt5 build/CTest and MMGD/exporter receipts under `qt5/` and the Qt6
  stale-tree failure under `qt6/`.

#### Remaining qAnyLabeling alignment tasks

- Add PDF page rendering through a renderer available across the supported Qt
  platforms; validate cache reuse, page ordering and remote OCR on a PDF with
  no pre-generated images.
- Add the interactive LaTeX source/preview/validation flow and formula-card
  rendering; cover valid and invalid source, save gating, cancel and persisted
  block state.
- Restore a reproducible Qt6 source/build environment and rerun the current
  qAny Qt suite after the next Qt-facing change.
- Continue owner-level review of the upstream behavior inventory and run
  same-input, same-checkpoint numeric comparisons for model-backed workflows;
  the current 36 Qt5 passes do not close those rows.

#### qAny-only continuation: point-cloud map and gated-test classification — 2026-12-06

- The official repository checkout still resolves to frozen baseline
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1`; release `v4.3.4` remains the
  latest. The checkout has unrelated local launcher/example changes, which
  were preserved. This continuation is limited to qAnyLabeling; wheel,
  Python-binding and wheel-CI work is outside its scope.
- Re-ran
  `python3 plugins/core/Standard/qAnyLabeling/tests/check_pointcloud_upstream_map.py
  --upstream /home/ludahai/develop/code/github/dl/X-AnyLabeling-GGML
  --fail-on-gap`: all 368 mapped point-cloud behavior rows pass the structural
  checker (247 covered, 114 adapted to the ACloudViewer host, seven explicitly
  excluded). This checks that each row has an owner/status and that no gap is
  unclassified; it does not execute the corresponding UI interactions or
  demonstrate that adapted interactions reach the same user-visible result.
- The existing Qt5 run remains 36 passed, 109 skipped, zero failed out of 145.
  The skipped rows are now classified: 99 direct model run paths, one
  model-backed LOMA bridge, four model-backed batch/bridge cases, one
  network/sample-data case, one plugin visual/model gate, two real-GL
  point-cloud UI suites, and one real-document corpus fixture. The skips are
  capability-gate outcomes, not passing evidence. The two point-cloud UI
  suites and model-backed rows still need controlled execution.
- Re-ran the official reference-only PPOCR editor/document tests at the frozen
  commit: 14/14 pass (11 editor/rendering, three document pipeline). This
  confirms the reference expectations but does not close either native PPOCR
  gap: PDF cache-miss rendering/remote OCR and interactive LaTeX preview,
  validation and formula-card rendering.
- Current Qt6 evidence remains invalid for parity: the only cached tree points
  to a removed source path and its tests cannot load the Qt6 runtime. No Qt6
  result is inferred. No qAny implementation source changed in this evidence
  continuation; the two PPOCR workflow gaps and broader numerical/model
  workflow gates remain open.
- Reproducible evidence and candidate/source hashes are recorded in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-02/report.json`;
  raw point-cloud and official PPOCR logs plus the skip classification are in
  the same directory. The qAny-specific audit remains incomplete.

#### qAny-only continuation: SAM2 contour workflow and current evidence — 2026-12-06

- The live official `main` and `v4.3.4` tag still resolve to
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1` (commit time
  `2026-11-26T16:30:25Z`; release time `2026-11-26T16:50:05Z`). The official
  SAM2 post-process source is pinned by SHA-256 in the continuation report.
- The fixed-mask reproduction retained its initial failure: upstream accepts
  two external contours while the previous candidate kept only one. The
  corrected native helper now returns both polygons in upstream order with
  the same vertices and implicit closure. The exact ordered comparison passes;
  Qt5 mask tests and the isolated Qt6 helper each pass seven cases. Qt6 evidence
  covers the worker/helper only, not a full plugin or UI.
- The affected current Qt5 build and a fresh serial CTest rerun pass 2/2, including
  the real negative-point UI path; the rerun logs are in `continuation-03/`. With the current build-tree plugin
  (`libQANYLABELING_PLUGIN.so`, SHA-256
  `e1ffc208df529f39c23661d4b8d160ab32f241bcfd468053d4455366ca460c47`), the
  42,597,504-byte `sam2.1_hiera_tiny_q8_0.gguf` and `bus.jpg` inputs are
  recorded with SHA-256 in the report. The UI rejects empty prompts, accepts a
  negative point, preserves a manually drawn rectangle, and returns identical
  output on repeated runs. This proves that narrow interaction path; it does
  not prove same-checkpoint numerical truth for SAM2.
- The current Q8 output has IoU `0.359088` against the available official ONNX
  mask. The GGUF-to-ONNX checkpoint identity is unproven, so the result remains
  an unqualified diagnostic difference, not a numeric pass or an attribution
  to quantization. The matching-checkpoint comparison remains a required gate.
- The Qt5 canvas comparison still fails six attribute-overlay cases (39/45
  overall) against Qt 6.9.2 at the unchanged one-pixel-tolerant MAE and
  full-image MAE thresholds. The observed Arial 8-point metric delta is 13 px
  versus 12 px high and 73 px versus 72 px wide. No tolerance was changed.
- The upstream inventory remains 204 model configurations, 166 dependency
  declarations and 1,158 behavior-test identities. These are inventory counts,
  not current runtime coverage. The point-cloud map's 247 covered, 114
  host-adapted and seven excluded rows remain structural classifications;
  adapted user outcomes and most model-backed workflows still need execution.
  Native PPOCR PDF cache-miss rendering/remote OCR and formula preview,
  validation and formula-card behavior remain open. Current complete Qt6 UI,
  all-platform runtime and full official workflow acceptance are not proven.
- Evidence, candidate/source identities, failure artifacts, model/input hashes,
  command lines and criteria are in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-03/report.json`
  and `acceptance-matrix.json`; raw comparisons and test receipts are retained
  under `continuation-02/`. Overall status remains `PARTIAL_QANY_ONLY`.

#### Remaining qAnyLabeling alignment tasks

- Resolve or explicitly document the Qt5 attribute-overlay metric/rendering
  difference without relaxing the existing comparison threshold; rerun the
  Qt5/Qt6 compatibility gate.
- Qualify a SAM2 GGUF whose source checkpoint identity is established, then
  rerun the official same-input, same-options numeric comparison.
- Run the current full Qt6 qAny plugin/UI test surface from a reproducible
  source/build tree; the seven-case helper run is not a substitute.
- Complete the official model and workflow matrix, including adapted
  point-cloud interactions, batch/import/export/save/restore and error/lifecycle
  outcomes. Keep the 204/1,158 inventory counts separate from executed passes.
- Implement and test PDF cache-miss rendering/remote OCR and the interactive
  LaTeX preview/validation/formula-card workflow.


#### qAny-only continuation: corrected cross-size canvas parity — 2026-12-06

- Rechecked the frozen official baseline from the live remote: `main` and tag
  `v4.3.4` both resolve to `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
  GitHub still marks `v4.3.4` as the latest release. No wheel or Python-wheel
  work is included in this continuation.
- Corrected the added attribute-font comparison after discovering that the
  official `Canvas.render_visualization()` helper constructs a scratch canvas
  without copying `attr_font_size`. The new 6/10/16/36pt cases therefore render
  the upstream widget's normal paint path; the existing 45 default cases still
  use the original frozen export comparator. The earlier 5pt diagnostic remains
  archived but is excluded because the official schema range is 6–48pt; the
  host control currently exposes 5–36pt.
- The corrected 49-case Qt5-versus-Qt6.9.2 report is still **FAIL**: 40 pass,
  nine fail at the existing thresholds (one-pixel nearest MAE ≤ 1.0 and full
  image MAE ≤ 0.25). Six original default-8pt attribute overlays fail. Of the
  valid shared sizes, 10pt passes while 6pt, 16pt and 36pt fail. The observed
  font family and pixel sizes match; Qt5/Qt6.9.2 metric deltas vary by size:
  height differs by 1px at 6/8pt and 2px at 16/36pt, while the advance width is
  equal at every sampled size. No tolerance or production rendering code was
  changed to mask the failure.
- `probe_qanylabeling_render/fast` rebuilt successfully from the current
  shared source. Current probe SHA-256 is
  `b9f2c35624d92a2cc2bfbeeeab2f8af0c4feb6714012e6961762e68d5d69fad2`; the
  candidate `AnnotationCanvas.cpp` worktree SHA-256 remains
  `15115c5a4113bbbb948175dcb6a35af3c37c4c46cd1d750e26814dea8e27dc98`.
  The current Qt5 canvas CTest passes 1/1. The qAnyLabeling CTest selection
  completes with 36 passed, 109 capability-gated skips and zero failures; those
  skips are not acceptance passes.
- The machine-readable evidence is in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-06/`:
  `qany-current-source-parity-report.json`, `acceptance-matrix.json`, the
  corrected 49-case render report and retained JUnit XML. Build and comparator
  logs are under `/tmp/opencode/`.
- Current gaps remain: reproduce pixel parity or document the Qt rasterization
  boundary without relaxing thresholds; run valid-range parity and the full
  plugin/UI surface from a reproducible Qt6 source tree; execute the official
  model/workflow matrix and adapted point-cloud user outcomes; obtain a
  same-source-checkpoint SAM2 comparison; implement/verify PDF cache-miss OCR
  and interactive LaTeX preview, validation and formula-card flows. Overall
  status remains `PARTIAL_QANY_ONLY`.

#### qAny-only continuation: v4.3.4 contracts and attribute-font range — 2026-12-06

- Refreshed the public baseline again. Live `main` and tag `v4.3.4` still
  resolve to `52017c623014d5c8f23bce90761d9f1df9a8a9e1`; GitHub's latest
  release page still identifies v4.3.4. The release's settings schema sets
  the attribute overlay font range to 6–48 points and the default to 8.
- Fixed the host control to expose the same 6–48 range. The canvas setter
  applies the same bounds, and the visible value label now starts with the
  effective configured value. Focused canvas and widget tests cover the
  default, endpoints, clamping, slider bounds and initial label.
- Re-ran the corrected Qt5-versus-Qt6.9.2 canvas comparison across 50 cases:
  41 pass and nine remain above the existing one-pixel ink MAE ≤ 1.0 or full
  image MAE ≤ 0.25 gates. The newly added 48-point case passes (full-image MAE
  0.106692; ink-region MAE 0.074748). The nine failures are six default
  attribute overlays plus valid-range 6, 16 and 36 point cases. No threshold
  changed; this does not establish cross-major rendering parity.
- Verified two additional v4.3.4 behavior contracts against the exact
  upstream commit: tilted PPOCR quadrilaterals remain four-corner shapes unless
  their integer corners are strictly axis-aligned, and prepared training
  dataset splits accept paths/lists while invalid YAML reports an error. Their
  focused native contract tests pass; this is not same-model OCR accuracy or
  end-to-end training execution evidence.
- The current Qt5 focused set passes 5/5 (`canvas`, `plugin`, `wevisone`,
  `training_dataset`, `training_dialog`). The current-source Qt6 UI gate remains
  untested because `build_app_qt6` refers to the absent scratch source tree
  `/tmp/acv-parity-qt6-src` and does not contain the current qAny targets.
- Exact commands, source and binary SHA-256 identities, upstream source hashes,
  retained render failures and per-criterion results are recorded in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-07/`.
  Wheel work remains outside this continuation. Overall status is
  `PARTIAL_QANY_ONLY`.
- The current Qt5 candidate also passes the real Q8 English OCR plugin path on
  the pinned `ppocrv4_en.jpg` fixture. The end-to-end test verifies non-empty
  text regions, integer four-corner geometry, score threshold, metadata and
  prior-annotation handling, skip-detection transcription, selected/unselected
  and locked-shape preservation, autosave/reload, and undo/redo. Detector,
  recognizer, available layout-option model and input image digests are frozen
  with the candidate/plugin/test-binary identities in continuation-07. This
  proves a current real-model host workflow only; official Paddle same-checkpoint
  numeric parity, uncached PDF/remote OCR, and the interactive LaTeX flow remain
  open.


#### qAny-only continuation: uncached PPOCR PDF workflow — 2026-12-06

- The frozen official baseline remains X-AnyLabeling v4.3.4/main
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1`. This continuation supersedes
  the earlier PDF-cache-miss implementation gap for builds with QtPdf; it
  does not change the model inventory or establish complete upstream parity.
- `PpocrDocument::ensurePdfPages` now owns the optional local renderer used
  by both preview and remote parsing. It preserves official 144 DPI sizing,
  Python ties-to-even rounding, ordered `page_NNN.png` names, preview cache
  reuse and forced refresh for remote parsing. Complete pages are staged
  before cache replacement so a failed render preserves the previous cache.
  Without QtPdf, the host retains its existing cached-page remote workflow
  and explicitly reports the missing renderer for an uncached PDF. The
  official asynchronous API still submits the source PDF through its existing
  path. This cached-page fallback is a documented host adaptation.
- The current Qt5 actual plugin and document test rebuild successfully with
  at most six build workers. Six focused Qt5 CTests pass without skips or
  failures. Current-source Qt6.4.2 document/UI tests, built in an isolated
  harness with the optional PDF component and existing Qt6 common libraries,
  verify first import, immediate preview, two-page navigation, reopen,
  stale-cache refresh, ordered remote page requests and failed-refresh cache
  preservation. The HTTP service is a protocol fixture, not a model reference.
- Running the exact frozen official `ensure_pdf_pages` method under Qt6.9.2
  produces identical dimensions and zero differing pixels for both supplied
  fractional-size vector pages. The input SHA-256 is
  `ed6a626c50f7c024a37aae935d44d7d0a1715894bf4363ae3b50c7589bb9d7ce`.
  This is strict rendering evidence for that fixture, not an arbitrary PDF
  font/corpus or OCR numerical-accuracy claim.
- Actual plugin CMake configures with the expected optional component/link
  on both Qt majors. The PDF-enabled document code also passes a syntax
  check with the official Qt5.15.2 PDF headers. The selected Qt5 prefix lacks
  a PDF runtime; this syntax check does not replace runtime verification.
  Full current-source Qt6 plugin/application, native Windows/macOS, large-PDF
  UI responsiveness and actual remote Paddle service runs remain unverified.
- Source and native binary SHA-256 identities, exact commands, official
  method hashes, page artifacts, JUnit XML and scoped verdicts are frozen in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-08/`.
  The strict AICore plugin-boundary check passes. No inference operator,
  backend, model catalog or wheel behavior is changed by this PDF fix.
- The interactive LaTeX editor/validation/formula-card gap, the nine retained
  canvas render failures, and the complete official model/workflow and
  same-checkpoint numeric matrix remain open. Overall: `PARTIAL_QANY_ONLY`.


#### qAny-only continuation: validated formula editing and font provenance — 2026-12-06

- Re-fetched official repository/default-branch and latest-release metadata.
  `main` remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1` (committed
  2026-11-26 16:30:25 UTC); latest release remains v4.3.4 (published
  2026-11-26 16:50:05 UTC). The complete JSON responses and source digests
  are frozen in `continuation-09`; earlier inventory totals are not used as
  completion evidence.
- Replaced the modal formula input path in the existing PPOCR document editor
  with source/preview/validation/save/cancel behavior. Formula categories and
  ordinary text containing inline math share one asynchronous renderer and
  bounded preview cache. It uses the embedded MathText resource through an
  available Python runtime with Matplotlib/Pillow, without importing a Qt
  Python binding. Missing dependencies and invalid expressions produce an
  explicit error; a card retains its raw source fallback. Save remains disabled
  until the current source validates, and persistence retains its exact text
  and unknown document/block metadata.
- The first unattended regression reproduced the old modal route. A subsequent
  visible-region regression exposed clipped multiline previews: Qt layout had
  not propagated when the row size was read, and the replaced card's deferred
  asynchronous callback could later restore the old row height. The editor now
  reports its completed layout request; replacing a card detaches that card's
  size callback. The final workflow asserts both editor and saved-card visible
  regions after asynchronous work, cancellation, current-source validation,
  exact-source atomic save and rejection after a source switch. Failed reports
  are retained, rather than reclassified as passes.
- The host uses a vertical splitter for the source/preview areas (source bounds
  132–360 px), rather than the official bottom-edge resize handle. Users can
  reach the same validated edit/save outcome. Formula rendering is an optional
  application dependency, separate from AICore model inference. No task,
  backend, public ABI, catalog, wheel or Python binding changes are included.
- The frozen official formula-editor suite passes 11/11. The extracted official
  render inputs plus explicit multiline/CJK/invalid-input cases pass 42/42
  comparisons across light/dark themes: identical decoded RGBA pixels and
  dimensions, or matching exception class and line attribution, in the same
  Python/Matplotlib/font environment. This establishes that tested renderer
  range, not arbitrary TeX support or cross-version font pixel identity.
- Both current Qt5.15.2 and Qt6.4.2 actual qAnyLabeling plugin targets build.
  Four PPOCR CTests pass three consecutive runs on each major, with heavy
  capability checks enabled and no skips. The Qt6 optional-PDF document test
  also passes with the final formula sources. The Qt6 target is built from the
  current plugin source in an existing root mirror/common-library environment;
  a complete fresh application build, Qt5 PDF runtime and native Windows/macOS
  executions remain open. Builds were limited to six workers; tests ran serially
  as an unprivileged user where writable-directory behavior matters.
- Canvas diagnosis now controls the actual font configuration. The initial
  isolated Qt6 comparison passed 46/50 with the same Arial file, but its minimal
  fontconfig omitted the official environment's antialias/hinting/lcd-filter
  rules. Qt6.9.2 alone did not fix it. Applying those exact rules makes the
  existing C++ probe pass 50/50 under both system Qt6.4.2 and official Qt6.9.2,
  including all 6–48 pt attribute cases, against the frozen official source.
  Production canvas code and both numeric thresholds are unchanged. The nine
  Qt5-versus-Qt6.9.2 failures in continuation-07 remain a separate unresolved
  cross-major report; the controlled Qt6 passes do not erase them.
- Re-ran the official-config declaration inventory: 166/204 have manifest source
  matches after re-hashing the existing OCR classifier alias; 38 remain unmatched.
  This tool qualifies no inference consumers for any of the 204 rows, so these
  counts establish neither accepted workflows nor 204 missing implementations.
  Current point-cloud test-map validation has 368 rows: 247 covered, 114 adapted,
  seven excluded and zero declared gaps. This supersedes stale historical
  declared-gap counts only; execution and adapted user outcomes are distinct
  evidence levels.
- Strict qAnyLabeling/AICore boundaries and six scanner regressions pass. The
  scanner distinguishes escaped LaTeX/regex fragments from actual UNC paths;
  both raw and escaped UNC paths still fail the production-path check.
- Reproduction commands, upstream/candidate source hashes, actual plugin/test
  binary hashes, final JUnit reports, renderer comparison script, font provenance,
  diagnostic failures and a multiline editor screenshot are under
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-09/`.
  Full official model/prompt/composed-workflow numerical acceptance, actual
  remote Paddle service behavior, all adapted point-cloud outcomes and native
  platform acceptance remain open. Overall status stays `PARTIAL_QANY_ONLY`.

- Current point-cloud execution supplement: all seven Qt5 CTest entries pass.
  Their inner suites report 219 passes and one optional native-fixture skip;
  that original report is retained. A separate full UI run supplies the frozen
  official KITTI `000008` point cloud, cuboids, class definitions, image and
  calibration, then passes all 156 cases on each of three repetitions with no
  inner skips, including composited screenshot/projected-geometry checks.
  Inputs and actual test-binary digests accompany the logs and screenshot in
  continuation-09. This is current host-workflow evidence, not complete official
  point-cloud model or all adapted-outcome qualification.
- Applying the same explicit fontconfig hinting rules to the current Qt5
  rendering probe still reproduces the nine cross-major failures. Qt5 and Qt6
  report different glyph/line metrics despite the same Arial file and DPI.
  `render-qt5-official-hints/report.json` preserves this negative experiment;
  matching the font configuration alone does not close the Qt5 rendering gap.

### Current Qt canvas/workflow closure supplement — 2026-12-07

- Official main/release remain frozen at
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1` / v4.3.4. A fresh remote-ref
  check and official latest-release redirect confirm the earlier API snapshot;
  the later unauthenticated API rate-limit response is retained separately.
- The remaining Qt5 attribute-rendering failure was isolated to vertical font
  metrics, after controlling the exact Arial file, DPI and fontconfig rules.
  Qt5 FreeType rounds face metrics; Qt6 derives scalable-font line heights
  from OpenType design metrics. The shared `QtCompat.h` owner now supplies
  those heights on Qt5, with native bitmap/invalid-font fallback. Only the
  existing annotation-attribute painter consumes the helper. Both actual
  current plugin builds and both official canvas comparisons pass: 50/50 on
  Qt5.15.2 and Qt6.4.2, with unchanged thresholds and glyph widths.
- All 39 selected current CTests, including the shared Qt compatibility test,
  pass three consecutive executions on each Qt major. The separate complete
  point-cloud UI suite uses the frozen official KITTI fixture and passes
  156/156 three times on each major, with no inner skips. The earlier aggregate
  report's optional-fixture skip remains preserved; it is not counted as a
  pass in this supplement.
- These results close the tested Linux canvas/font and current host-workflow
  regression range. They do not qualify all model checkpoints, all adapted
  point-cloud outcomes, a complete fresh application, Qt5 PDF runtime or native
  Windows/macOS execution. The Qt6 build uses the current-source root mirror
  with its existing common-library environment. Actual source, plugin and
  probe identities, commands, final reports and prior failures remain under
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-09/`.
  Overall status stays `PARTIAL_QANY_ONLY`; wheel work is outside this scope.


### SAM2 official profile and numerical continuation — 2026-12-07

- The frozen official main/release remains
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1` / v4.3.4. In the existing
  `AnnotationWorker`, SAM2 now selects the public X-AnyLabeling profile,
  requests three masks and retains the highest predicted-IoU candidate,
  preserving the first candidate on a tie. SAM3 text-prompt multi-object
  behavior keeps its existing path.
- A public-C-ABI reproduction of the frozen bus negative-point example first
  isolated incorrect token-zero selection. Best-of-three still failed with
  F32 mask IoU 0.965116279, so selection alone was insufficient. A private,
  disposable stage trace proved the decoded/preprocessed pixels identical and
  reproduced all three public masks. Changing only Hiera MLP GELU from the
  approximation to official erf-GELU raised best-mask IoU to 0.997583763.
  The existing SAM2 owner now applies erf-GELU to the X-AnyLabeling profile;
  CAMERA already used it and NATIVE preserves its previous activation.
- Production F32 and F16 CPU negative-point comparisons pass the existing
  mask IoU >= 0.98 / score error <= 0.005 gate, with IoU 0.997583763 and
  0.997583374 respectively. The same Q8 example fails at IoU 0.777268094.
  That quantized result remains a failure; close scores or a passing UI
  workflow do not qualify its official numerical accuracy. Weight-join
  diagnostics and folded-position/token checks are retained, but the partial
  tensor join is not presented as complete independent checkpoint identity.
- The existing AICore validation gate passes all three selected tiny-F16
  official point, box and edge-crop scenarios on CPU, Vulkan and CUDA, with
  two independent process repetitions and repeated inference. Actual segmenter
  backends are CPU, Vulkan0 and CUDA0. Minimum mask IoUs across those scenarios
  are 0.999643423, 0.999049430 and 0.999584002 respectively; original score,
  output-count and ordered-label gates are unchanged. This is a three-scenario
  subset, not the full SAM2/composed-workflow/model matrix.
- Current Qt5 and Qt6 actual plugin/AICore targets rebuild. The SAM public
  contract and real Q8 negative-prompt UI path each pass three executions per
  Qt major. The UI checks empty-prompt rejection, preservation of a manual
  shape and independence from a selected manual rectangle. Initial Qt6 cache
  ownership failure is retained; rerunning as the same ordinary user with a
  writable cache passes. Initial CUDA loading failed against CUDA 11.1
  (`cudaLaunchKernelExC` missing); selecting the existing CUDA 11.8 runtime
  loads the backend and passes the official gate, without a production change.
- Exact commands, source/library/model/input/reference digests, raw masks,
  stage comparisons, successful reports and original failures are retained in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-09/`.
  Full official model/prompt/workflow qualification, Q8 negative-point
  accuracy, actual remote Paddle inference, all adapted point-cloud outcomes
  and native platform gates remain open. Overall: `PARTIAL_QANY_ONLY`.

- Negative-point backend supplement: the same F16 fixture also passes on
  CUDA0 (IoU 0.997583374) and Vulkan0 (0.995334620). Q8 remains below the
  unchanged gate on all three backends: CPU 0.777268094, CUDA0 0.777636917,
  Vulkan0 0.812376823. The report preserves per-backend masks, scores, model
  and loaded-library hashes in `sam2-current-negative-acceptance.json`;
  backend agreement does not replace official numerical accuracy.


### SAM2 automatic masks and shared crop acceptance — 2026-12-07

- Fresh official default-branch and latest-release checks still resolve to
  `main` / v4.3.4 at
  `52017c623014d5c8f23bce90761d9f1df9a8a9e1` (commit
  `2026-11-26T16:30:25Z`, release `2026-11-26T16:50:05Z`). The candidate is
  dirty HEAD `430a28f08883839e345ae8eaf8df645156b10dfc`; its current
  source and actual binary SHA-256 values are retained in the evidence below.
- The existing SAM3 task owns the additive sized AMG options and decoded-image
  C ABI. SAM2 AMG encodes once, visits every official grid point, filters all
  multimasks by predicted IoU and full-image-logit stability, then applies
  score-ordered NMS and the official small-region cleanup. Cancellation yields
  no partial result. Native decoding visits one point at a time to bound
  activation memory; the independent frozen official reference uses its
  default batch of 64. An explicit batch-1/batch-64 reference experiment yields
  identical ordered masks and scores for both tested grids.
- The official default 32x32 grid yields exactly 21 ordered masks on the fixed
  `bus.jpg` input on CPU, Vulkan0 and CUDA0. All three canonical validation
  reports pass mask IoU >= 0.98, score error <= 0.005, exact count, unchanged
  input and exact repeat fingerprints. The measured minimum IoU is
  0.999503968 and maximum score error is 0.000357091. The 4x4 grid and
  three existing point/box/edge-crop scenarios also pass on every backend.
  Each gate uses two independent processes, one warmup and two timed forwards,
  serially with four inference threads. Timings are observations, not a
  controlled performance claim. This is the tiny-F16 subset only.
- The existing public SAM2 crop owner now reproduces official integer
  truncation, 20 percent padding, image clipping, translated positive/negative
  points and boxes, borrowed row stride and full-image mask restoration.
  Grounding reuses it instead of maintaining another crop implementation.
  Four direct comparisons with the unmodified official `predict_shapes` body
  pass per backend, including same-sized crops at different offsets and the
  no-box path; minimum IoU is 0.998103759. Five invalid-input/ownership checks
  per backend and 13 synthetic AMG postprocessing cases also pass.
- qAnyLabeling exposes prompt-free segment-everything confirmation, cancel and
  close behavior through its existing worker. UI tests use the registered Q8
  model and verify default-grid completion, selected-output behavior, ordinary
  save/reopen and rejection of stale/cancelled output. As upstream does, AMG
  emits polygons for rectangle/rotation selectors and linestrips for contour,
  with `object1`, `object2`, ... labels. Exact raster masks are additional host
  metadata; a UI pass does not qualify Q8 official mask accuracy.
- Affected actual plugin/AICore targets build on Qt5.15.2 and Qt6.4.2. Seven
  focused CTests per major pass three serial executions without skips. The
  initial Qt6 boundary failure came from a stale scanner in the source mirror;
  synchronizing the existing current scanner and its tests passes three times.
  The original failure remains retained. Final formatting is AST/non-whitespace
  equivalent, both public-contract targets were rebuilt and rerun, and the
  current validation runner passes 199 tests and 5,634 subtests. Qt6 evidence
  uses the current-source mirror and existing common libraries, not a full
  fresh application or native Windows/macOS build.
- Re-running the official inventory still gives 204 configurations, 166 source
  declaration matches and 38 unmatched declarations. The per-model report keeps
  declarations, native components, workflows and official numbers distinct.
  The retained Q8 negative-point numerical failures remain failures. Complete
  checkpoint identity, all model variants and composed workflows remain open.
  Source-role attribution splits the unmatched group into 32 unbound official
  assets, three partially bound configurations, one configuration with every
  component bound but no joint scenario (`yolov8s_sam2_hiera_base`), and two
  services without local checkpoints (`remote_server`, `grounding_dino_api`).
  The latter require protocol and live-service workflow evidence, not invented
  GGUF entries. YOLOv8/SAM2 has existing component owners, but their individual
  passes do not qualify detector boxes, prompt ordering and composed output.
  These categories are evidence attribution only; none is promoted to accepted.
  The published SAM2 F32/F16/Q8 files have the same 471 tensor names/shapes;
  F16 differs from F32 only by storage rounding, while Q8 has 149 quantized
  tensors. All 149 Q8 tensors re-encode byte-exactly from the published F16
  source, compared with only 17 from F32; this resolves the local quantization
  source identity. This storage audit does not establish full official checkpoint
  identity or numerical accuracy.
- Read-only CI observation concerns committed HEAD only: one Ubuntu CUDA
  `VideoPlayback.SeekWhilePausedPaintsTargetFrame` failure remains unlocated;
  it neither diagnoses this change nor qualifies the dirty candidate. Full
  candidate remote CI and native Windows/macOS runs were not executed.
  During acceptance another workspace committed only `.gitignore` and root
  TODO tracking changes and staged existing source edits. The tested binary
  digests did not change. `concurrent-head-index-change.json` records both
  build and final HEAD plus exact source/index observations; this task made
  no staging, unstaging or commit operation.
- Reproduction commands, source/model/input/reference and binary identities,
  final and original reports are retained under
  `build_app/Testing/qany-upstream-alignment-20261207/continuation-12/`: `report.json`, `numeric-summary-final.json`, `crop-*.json`,
  `focused-tests-final.json`, `final-source-identity.json`,
  `model-qualification-final.json`, `official-amg-batch-comparison.json` and the
  raw logs/JUnit files. Exact unmatched roles and tensor storage findings are
  retained in `unmatched-declaration-attribution.json` and
  `sam2-published-weight-variants.json`; `q8-reencoding-audit.json` binds all
  published Q8 blocks to their published F16 values. The two AMG scenarios are explicit selections in the
  existing validation manifest, not silently added to its default tier.
  Overall status remains `PARTIAL_QANY_ONLY`; wheel work stays outside scope.

#### Remaining qAnyLabeling acceptance work at this checkpoint

- [ ] Close the 38 unmatched official source declarations by checking existing
  owners and exact weights before adding any engine or duplicate catalog.
- [ ] Complete current checkpoint/prompt/composed-workflow numerical and
  lifecycle coverage; keep the Q8 negative-point failure and original reports.
- [ ] Exercise every adapted point-cloud outcome and the remaining image/video,
  batch/import/export/save/recovery/error paths against the frozen official source.
- [ ] Verify the actual remote Paddle service and Qt5 PDF runtime where the
  required capabilities exist; mock or unavailable-capability tests do not close them.
- [ ] Complete fresh application, native Windows/macOS and dirty-candidate CI
  qualification. Concurrent root-TODO tracking changes belong to another
  workspace; this continuation leaves its Git operations intact and records
  open work here.


#### Current Q8 negative-point attribution — 2026-12-07

The current `libAICore` SHA-256
`303fd06efeeaa5429f55f7ca59efe7a0648f415cbd552be62bb48754cb6aee2f`
reproduces the retained Q8 negative-point failure on the same bus image and
frozen official reference: best-mask IoU is 0.777268094 on CPU and 0.777636917
on Vulkan0/CUDA0, below the unchanged >=0.98 gate. The F16 CUDA control passes
at 0.997583374. The selected proposal remains the third mask, so best-mask
selection does not explain this failure.

The storage audit accounts for all 471 published Q8 tensors: all 149 quantized
tensors re-encode byte-exactly from the published F16 source; the other 322
retain identical types, shapes and bytes. A diagnostic model preserving every
decoded Q8 value but storing all tensors in F32 improves IoU to 0.900858931 on
CPU and 0.901121305 on Vulkan0/CUDA0, still failing. With floating operators
held fixed, the decoded-F16 control passes at 0.996142719; replacing only the
encoder with decoded Q8 weights gives 0.937243580, and replacing only the
mask decoder gives 0.950613497. Thus quantized computation and the stored
weight approximation both contribute on this input, and both weight groups
independently retain an accuracy deficit. This is one-input root-cause
isolation, not a claim about every prompt or a released replacement model.
No catalog entry, model default or accuracy threshold was changed.

The exact source/model/input/binary identities, diagnostic construction and
reproduction commands, all mask buffers and unmodified failed gates are in
`build_app/Testing/qany-upstream-alignment-20261207/continuation-12/`:
`negative-attribution-summary.json`, `negative-attribution-execution.json`,
`sam2-weight-group-attribution.json`, `q8-reencoding-audit.json` and their
individual public-C-ABI reports. These failures remain open alongside the
passing tiny-F16 AMG/crop subset; full upstream alignment remains incomplete.


#### SAM2 Q8 negative-point repair candidate — 2026-12-07

- A fresh official Git ref and latest-release-page check still resolves main
  and v4.3.4 to `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
  `continuation-13/official-baseline.json` records the timestamp and the API
  rate-limit fallback to the official Git/release endpoints.
- The failure has two independent owners: SAM2 source-profile matmul must
  avoid additional activation quantization, and the Q8 conversion must retain
  sensitive high-resolution Hiera stages and prompt-decoder weights. The
  existing SAM3 quantizer now preserves those source floating tensors, keeps
  the final Hiera stage and tracking tensors quantized, and records policy
  `sam2-q8-high-resolution-float-v1`. The existing loader reads mixed floating
  types from each tensor descriptor instead of assuming a uniform file-wide
  weight type. XANYLABELING/CAMERA graphs cast quantized matmul operands to
  F32 and use the existing strict accumulation route. NATIVE is unchanged.
  No prompt-coordinate special case, output-mask repair, catalog fallback or
  relaxed accuracy threshold is involved.
- Public `aicore_sam3_quantize_gguf` converts the retained F16 source
  `fb48d7a8577a9ae92d476cf4e5129c701db736b1e66f4daa4c897ae4b71ce3be`
  into local candidate
  `41d254573dd87e7a36e6fdaa3589a40ab180a85622b52b965548d537d3840495`.
  All 414 retained tensors are byte-identical to that source; all 57 Q8
  tensors are byte-identical to their corresponding legacy Q8 blocks.
  Requantizing the lossy legacy Q8 source is rejected without writing a model.
  This is a mixed-precision model, not a fully Q8 weight inventory. Artifact
  byte counts and tensor types are recorded in `quantization.json`.
- With `bus.jpg` SHA-256
  `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63`,
  the official negative-only point (405, 540), the XANYLABELING profile and
  highest-score multimask selection, the candidate passes the unchanged mask
  IoU >= 0.98 and score-error <= 0.005 gates on actual CPU (0.986332208),
  CUDA0 (0.986651656) and Vulkan0 (0.986493005). Requested and actual backends
  are checked separately. The legacy published model with the corrected
  floating computation still fails on actual Vulkan0 at IoU 0.902303879;
  its lost weight information cannot be reconstructed by the runtime.
- Official negative-point and both AMG references were re-executed from the
  frozen source and pinned ONNX files. The negative mask/array hashes and
  scores are identical to the retained reference. AMG ordered masks/scores
  are identical; only the explicit candidate-model binding differs.
- Backend-attribution erratum: continuation-12 diagnostic commands requesting
  `vulkan:0` actually selected CUDA0, as their retained `actual_backend`
  fields show. Those particular diagnostic numbers qualify CUDA only.
  Canonical reports requesting `--backend vulkan` and the explicit actual
  Vulkan0 checks are separate evidence and are not reclassified. The original
  reports are preserved; this correction does not turn a failed gate into a pass.
- Current public contract/source-math CTests pass. Broader prompt/AMG regression
  is recorded separately below when complete. Exact commands, models, masks,
  fresh references, loaded-library digests and retained failures are in
  `build_app/Testing/qany-upstream-alignment-20261207/continuation-13/`.

This closes the demonstrated negative-point numerical failure for the local
regenerated tiny candidate only. The published catalog/cache still contains
legacy SHA-256
`601e539ae95ac79753f6f35f9f76783708ffaaa842aa89f35d11431e92ecb839`;
no URL, digest or cached file was replaced. Publishing and registering a
verified replacement, qualifying other SAM2 variants/video/tracking prompts,
and the remaining official workflow/model/platform gaps remain open. Overall
status remains `PARTIAL_QANY_ONLY`; wheel work remains outside this workspace.


The durable scenario `grounding-sam2-tiny-bus-negative-point-q8-source` in
`benchmarks/aicore/gates/validation_manifest.json` pins the legacy catalog model
and official reference hash. Its failure remains visible until an accurate
replacement is published; candidate testing uses an explicitly isolated
manifest/assets override, not a changed catalog digest. The official capture
is reproduced with `run_sam2_reference.py --family sam2 --variant tiny
--point 405,540,0`, then packed with the same script's `--pack-captures`;
`reference-execution.json` preserves both complete commands. The packed
`negative.json` and its mask belong under the supplied
`grounding_goldens/sam2-q8/` reference directory. Canonical reproduction:

```sh
python3 benchmarks/aicore/gates/validate_all.py --build build_app --tasks grounding \
  --scenarios grounding-sam2-tiny-bus-negative-point-q8-source \
  --backend vulkan --offline --repeats 2 --warmup-runs 1 --inference-runs 2 \
  --threads 4 --jobs 1 --reference grounding_goldens=<reference-directory> \
  --output <report.json>
```


#### Completed local Q8 repair validation — 2026-12-07

- The regenerated mixed-precision tiny model passes all 18 selected numerical
  rows: positive point, negative point, box and cropped prompt, plus AMG 4x4
  and official-default 32x32 grids, on CPU, CUDA and Vulkan. Every row uses
  two independent processes, one warmup and two timed forwards, four inference
  threads and one serial job. Count/label checks and exact repeated-output
  fingerprints pass; both default-grid repeats return the expected 21 masks.
  The official IoU and score gates are unchanged. This is a selected local
  model/prompt regression, not complete SAM2 or release qualification.
- The final build's durable negative scenario also passes separately on CPU
  (0.986332208), CUDA (0.986651656) and Vulkan (0.986493005).
  Fresh F16 negative-point controls pass on all three backends. Before/after
  NATIVE-profile controls retain identical masks and scores on all three.
  `final/quantization-error.json` separates official absolute error from the
  additional Q8-versus-F16 error; `final/backend-consistency.json` records
  backend agreement without using it as a truth oracle.
- Broad numerical reports load `libAICore.so` SHA-256
  `d9ebd12641fdf10d6f8dec1e3714eb73966bd9437bbce66fc756cec8c5f01742`.
  The final library SHA-256 is
  `8d3687d583a2782cc990c8b3847262d769e6e5c8f5ba3a7b147df08389282e55`.
  All inference object files and ggml runtime-library digests are unchanged
  between them; only `quantize.cpp.o` changes to remove obsolete policy
  metadata before a subsequent conversion. The final public quantizer
  reproduces the exact same candidate bytes. Separate metadata controls,
  lossy-source rejection and retained-tensor checks pass.
- The three SAM3/Grounding contract/source-math CTests pass without skips,
  as do the 199 validation-runner tests, plugin boundary check and public
  C-ABI reference audit. Build logs, JUnit, complete commands, actual loaded
  binaries, source snapshots and SHA-256 receipts are retained under
  `continuation-13/`; `report.json` is the combined scoped receipt.
- The candidate was imported through the existing model-browser GGUF dialog
  on Qt 5.15.2 and Qt 6.4.2. Both real-plugin UI regressions pass negative
  points, selected-box independence, output modes, crop coordinates and
  annotation save/reopen. Qt5 loads the exact final numerical library. The
  Qt6 consumer uses an isolated relink with the current SAM3 inference and
  quantizer objects; its original tree is untouched. Commands, source/header
  comparisons and actual loaded-library digests are in `ui-candidate/` and
  `qt6-candidate/`. Initial Qt6 fixture-cache preparation failures are retained
  separately; neither is an inference acceptance result.
- The original published Q8 remains unchanged and fails the newly registered
  canonical negative gate on actual Vulkan. This failure is retained in
  `final/legacy-negative-vulkan/report.json`. The new local artifact has not
  been published or substituted for a public catalog entry. The inventory
  was re-extracted against the frozen official source and current manifest:
  204 configurations, 166 declaration matches and 38 unmatched declarations.
  These counts do not imply complete inference/workflow coverage.

Reproduce the local candidate with the public `aicore_sam3_quantize_gguf`
entry point (source, output and `q8_0` arguments), using the exact F16 source
digest above. The retained executable harness is
`continuation-13/quantize-and-verify.py`; `candidate-gates-execution.json`
contains every canonical `validate_all.py` argument, including the explicit
candidate-assets override, frozen references and unchanged sampling. Final
commands are in `final/execution.json`. No source directory or plugin-private
weight table is used as the model owner. Other workspace commits changed HEAD
during this task; source and binary digests, rather than HEAD alone, identify
each tested candidate. This task did not stage, commit, merge, push or replace
the shared model cache.

Remaining delivery work for this repair: publish/register the verified
versioned artifact. Local GGUF import is verified; the default download path
still delivers the unchanged legacy Q8. The other SAM2 variants, video/tracking, composed workflows and the
remaining official workflow/platform/CI gaps stay open. No native
Windows/macOS/Metal or complete fresh-application result is claimed.

#### SAM2 Small score selection and variant qualification — 2026-12-07

The refreshed official main and v4.3.4 still resolve to
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`. Continuation-14 preserves the
Git reference receipt, current source/binary identities and fresh official
Small/Base+ negative-point captures separately from previous passing models.

Small exposed a second, independent failure: both the F16 source and the
regenerated mixed-Q8 candidate selected the wrong mask at IoU about 0.0078.
The official ONNX sigmoid rounds all three saturated scores to zero and
selects the first mask, whereas the native sigmoid retained differences near
1e-9 and selected the second mask. Evaluating the existing
`source_math::logistic` matches the independent ONNX single-operator output
bit-for-bit for all 24 sampled inputs. SAM2 XANYLABELING now applies that
existing operation before mask selection; NATIVE/CAMERA and tracking keep
their existing scoring path. No score cutoff, prompt special case or mask
post-correction was introduced.

On the current CPU library, the Small F16 and mixed-Q8 negative-point outputs
both pass the unchanged IoU >= 0.98 and score-error <= 0.005 gates at IoU
0.987288136 and zero score error. The published Small Q8 still fails at
0.9625, demonstrating that score selection and quantized weight error are
separate issues. The 14 selected Tiny/Small/Base+ CPU positive, negative,
box, crop and F16-control rows pass two independent processes, one warmup and
two forwards per process. These results are a scoped prompt regression, not
complete model or release qualification.

The permanent manifest now also contains Small and Base+ F16/Q8 negative
scenarios. They pin the published weights and fresh official reference
digests. Local mixed-Q8 testing uses explicit isolated candidate assets;
neither the catalog nor the shared cached model was replaced. The first
AMG preflight correctly rejected unrelated candidate bindings; its failed
report is retained, and the task-specific retry supplies only its Tiny model.
Further backend, AMG, Large and UI outcomes are recorded below when verified.

Evidence: `build_app/Testing/qany-upstream-alignment-20261207/continuation-14/`,
including `small/all-masks-before/report.json`, `logistic-comparison.json`,
`score-fix/results.json`, `grounding-cpu-gate/report.json`, the contract JUnit,
`upstream-inventory.json` and execution logs. The declaration audit remains
166/204 with 38 unmatched configurations; declarations do not establish
workflow or numerical acceptance. A concurrent workspace commit changed
HEAD without changing the recorded inference source or library digests;
`shared-head-transition.json` records that transition. This work performed no
Git staging/commit/push and excludes wheel delivery.

#### Current implementation evidence: theme, training resume and original SAM

The implementation checkpoint is retained under
`build_app/Testing/qany-upstream-alignment-20261207/implementation-current/`.
`archive-index.json` binds each copied receipt to its original path and
SHA-256. Failed attempts are retained alongside successful retries. The
reference remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`; the starting
host HEAD and pre-existing staged/unstaged work are recorded in
`host/baseline.json`, `host/baseline-status.txt` and `host/baseline.patch`.
These receipts establish scoped behavior only. Overall status remains
`PARTIAL_QANY_ONLY`.

- Theme selection now follows the upstream choice dialog, persisted setting,
  restart notification and startup application semantics. Cancel does not
  change the setting; accepting a different choice does not restyle the open
  workspace. The generated shared styles include the upstream theme dialog,
  popup and nested active-mode checkbox rules. The independent comparison
  extracts the frozen Python handler and Qt button geometry rather than
  accepting the C++ implementation as its own oracle. Config, Chat and plugin
  GUI probes each pass three times on Qt 5.15.2 and Qt 6.4.2. The retained
  comparisons also check all 98 shortcut mappings and 240 model declarations;
  those declaration checks are not inference acceptance. See
  `host/theme-comparison-qt5-v6.json`, `qt6/theme-comparison/current-v4.json`,
  `host/theme-qt5-current-v5/` and `qt6/theme-qt6-current-v5/`.
- The eight point-cloud GUI CTests pass three times on each Qt major using
  Xvfb, xcb and real GL. The Qt6 run uses the actual workspace UID 1001.
  Running its permission-denied save test as container root cannot exercise
  the intended filesystem failure; that failed attempt is retained instead
  of weakening the assertion. See `host/theme-pointcloud-qt5.xml` and
  `qt6/theme-pointcloud-qt6-uid1001.xml`. This is a test identity issue, not a
  Qt compatibility exception.
- Real training exposed destructive resume behavior: the output-directory
  confirmation deleted the checkpoint before the Python worker could resume.
  The existing configuration owner now preserves an existing output directory
  when `checkpoint.resume` is enabled. The frozen upstream has the same
  destructive branch; this intentional bug repair fulfills usable resume
  semantics rather than reproducing data loss. The existing worker still
  validates and owns checkpoint restoration. The new opt-in mode of the
  existing GUI test starts the real external Python worker, stops after an
  actual epoch checkpoint, checks that the checkpoint survives, resumes it
  and waits for a real TorchScript export. Three stop/resume/export cycles
  pass on each Qt major, with loaded plugin/runtime maps, worker logs and
  screenshots retained. The fixture uses CPU training, four epochs and
  64-pixel images; it establishes lifecycle behavior, not trained-model
  quality. The two normal training-dialog contracts pass on each major.
  See `host/training-stop-resume-qt5-baseline/`,
  `host/training-stop-resume-qt5-fixed-v1/` and
  `qt6/training-stop-resume-fixed-v1/`. All exposed training/export formats,
  remote services and GPU training remain open.
- Small and Large local SAM2 candidates pass the existing GGUF-import,
  negative-point, selected-box, output-mode, crop and save/reopen GUI path
  three times on both Qt majors. Candidate model digests and real loaded
  libraries are recorded in `host/qt5-small-current/`,
  `host/qt5-large-current/`, `host/qt6-small/` and
  `host/qt6-large-current/`. This does not qualify the unchanged published
  legacy Q8 weights or replace their catalog entries.

The original SAM decoder restores masks through the source's 683-row crop
and 684-row resize before the source-image affine transform. Restoring a
684-row crop directly fails MobileSAM's negative-point gate at IoU about
0.9258 even when its low-resolution ONNX logits are used. The isolated
restoration experiment and native corrected runs retain that causal
distinction. The four selected MobileSAM prompt scenarios pass two processes
each on Qt5 CPU, CUDA and Vulkan, and Qt6 CPU; mask IoU is 1 in all those
rows. The first CUDA attempt loaded a mismatched CUDA runtime and failed;
the successful retry records the explicit CUDA 11.8 library path. See
`host/mobile-sam-current/`, `host/mobile-cuda-current-runtime/`,
`host/sam-current-diagnostics/` and `qt6/mobile-sam-restore/`.

Original SAM B/L quantized ONNX exports also fold their relative-position
gathers into constants and store positional embeddings in NCHW. The existing
offline converter now recovers the lookup table only after checking every
repeated offset for exact equality, and restores the positional-embedding
layout. All 380/572 existing tensors are unchanged apart from that exact
layout transpose; all 24/48 recovered position tables reproduce the source
constants exactly. See `host/original-sam-folded-mapping-v2/`. Exact
conversion identity alone does not establish numerical inference acceptance.

The retained original SAM B/L floating variants pass the four selected CPU
prompt scenarios in the retained Qt6 run. Original H quantized negative
points and SAM-HQ H fail their pre-repair numerical gates. That matrix's
14/16 Vulkan rows pass; H point/negative rows fail, and the CPU control
reproduces both failures. Layer traces and isolated operators identify a
source normalization arithmetic mismatch without attributing it to a GPU
backend. The source trace verifies that exposing intermediates leaves all
five original encoder outputs bit-exact. Diagnostic input tensors whose
graph storage was reused are not valid preprocessing evidence. No failing
row, missing model, converter receipt or standalone operator match closes
the full variant/backend matrix. Subsequent corrections require fresh
model and runtime identities, final-mask gates and the affected contracts.

The subsequent isolated ViT-H candidate reproduces every one of the source
encoder's 32 block outputs bit-exactly. Its fused LayerNorm uses a double
mean, eight-lane FMA variance and fused affine transform. The arithmetic is
now extracted from the existing RMBG implementation into private
`source_math::affine_normalize`; it is not a second backend or inference
path. The extracted helper reproduces the original H normalization packet
and all 65,536 rows of the existing RMBG packet bit-exactly. Independent
ONNX Runtime 1.32.0 operator captures also pass the newly extended source
math regression; the older standalone Welford checks remain unchanged.
The initial synthetic capture accidentally used host ONNX Runtime 1.28.0;
its failed receipt is retained separately and is not the current source
oracle. See `host/samhq-h-vector-trace/` and
`host/affine-normalization-132/`. Final-mask and current-build backend
qualification remain separate gates.

The inventory still reports 204 configurations, 166 declaration matches and
38 unmatched declarations. Complete composed workflows, public replacement
asset delivery, full model/quantization/backend coverage, and installed
Linux/Windows/macOS acceptance remain unfinished. No performance improvement
is claimed: a foreign GPU compute process was present during this checkpoint.

#### Original SAM quantized decoder follow-up — 2026-12-07

The original SAM ViT-B quantized decoder's isolated source pair identifies two
additional causes beyond weight conversion: source attention accumulation
and fused LayerNorm reduction must precede its next dynamic quantizer in the
same order. The unchanged source projections and the nine resulting
normalization inputs/outputs were compared directly; with the source attention
reduction and affine normalization, all nine match bit-for-bit. The isolated
negative-point mask then matches the original logits to below 1e-5 and has
IoU 1. The production path applies these source operators only to the
original quantized SAM decoder. It leaves the existing shared NATIVE profile
and SAM2 decoder paths in place.

The original SAM mixed-prompt input exposed a separate source contract:
original SAM appends user points before the two box corners, while SAM2
places corners first. An isolated source ONNX comparison changes the
mixed-prompt score error from 0.00896 to zero and final-mask IoU from 0.9954
to 1 when original-SAM ordering is restored. Qt5 and Qt6 four-scenario
production checks are running; their receipts, including the failing
pre-ordering result, live under `implementation-current/`. No complete
model/backend matrix or release claim follows from the isolated comparison.

The host training worker and export dialog were exercised with the original
sample checkpoint. TorchScript, OpenVINO and MNN exports produced real
artifacts; ONNX initially lacked `onnxslim`, NCNN lacked `pnnx`, and CoreML
conversion failed in its converter. The real GUI stop/resume/TorchScript
scenario and an independent TorchScript/ONNX output comparison pass, but
remaining upstream export targets and applying a trained export through the
host model runtime remain open.

#### Original SAM decoder current-source matrix — 2026-12-07

The current `sam3.cpp` SHA-256 is
`30c4b32cb95c546daa271915dede7bc960c1bc4785adf1e70e22194c11c6463e`.
Both Qt5 and Qt6 rebuilt their AICore runtime from this source and passed the
same nine focused public-contract and plugin-boundary tests with no failures
or skips. In the full CPU matrix, the four original ViT-B quantized prompt
scenarios (point, box, mixed and negative point) each completed two candidate
runs on both Qt majors; all stayed at mask IoU 1 and score error 0 against the
source reference. The original ViT-B float point and box scenarios also
completed on both Qt majors. The 40-scenario CPU matrix is still running; no
claim is made here for the uncompleted scenarios, CUDA/Vulkan, other model
families, or cross-platform delivery.

#### Training ONNX and NCNN export retry — 2026-12-07

Using the original real-training checkpoint `last.pt` (SHA-256
`545e05aa7c113b0ab9eded4185811e012f3957004ae5872d4f1ed8478c2ad96b`), the
host's isolated training worker now successfully emits ONNX and NCNN artifacts
after installing the missing `onnxslim` and `pnnx` export dependencies in the
temporary export environment. The fresh ONNX artifact is 37,723,735 bytes
(SHA-256 `ac3d543df6ac47a6e5754511d269596764fd6fc5cdb3ac0dfdd91b20529e61d9`);
the NCNN artifact contains its metadata, parameter and weight files. This
closes the worker-export step for these two formats on this Linux host only.
The fresh ONNX artifact has not yet been numerically rechecked, NCNN has not
been executed through the host inference path, and other export formats and
platforms remain open.

#### Qt5 current-plugin focused regression — 2026-12-07

The current Qt5 `QANYLABELING_PLUGIN` target and 12 selected qAnyLabeling test
targets build successfully. The focused CTest selection then passed all 13
tests with no skips, including the loaded plugin, annotation canvas and shape
batch, video, remote server, training dialog, chat, configuration, workspace
inputs, and the point-cloud UI under Xvfb. The Qt6 plugin and matching test
selection remain to be built and run.


#### Current original SAM/SAM-HQ/MobileSAM CPU matrix — 2026-12-07

The final current-source CPU matrix completed on both Qt-major build identities.
Each ran all 40 source-reference scenarios twice across 11 SAM3 model variants,
covering original SAM B/L/H quantized and floating variants, SAM-HQ B/L/H
source-derived and quantized variants, and MobileSAM with point, box, mixed,
and negative prompts. Both `validate_all.py` reports are `PASS`: 40/40 rows
passed, with no report failures, incomplete reasons, skips, or missing assets.
An independent pass over every emitted scenario JSON also re-evaluated each
manifest `accuracy.checks` assertion; all 40 rows on each Qt major passed.
Reports and raw probes are retained at
`build_app/Testing/facet_contour_ab/gpu-native-linux/qt6-noble/sam-current-complete-final2/report.json`
and `/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/sam-current-complete-final2-qt5/cpu/report.json`.
Both reports name revision `cc047ab192a206ae038796f7ee4bb060972db53f`; the tested
`sam3.cpp` source SHA-256 is
`30c4b32cb95c546daa271915dede7bc960c1bc4785adf1e70e22194c11c6463e`.
This closes only the listed SAM-family CPU prompt matrix. CUDA/Vulkan, all
other upstream model families, composed workflows, and platform packaging are
still separate acceptance gates. The matching Qt6 plugin build and GUI test
selection are running; Qt5's corresponding current-plugin selection already
passed all 13 selected tests with no skips.


#### Qt6 current-plugin build and focused GUI regression — 2026-12-07

The current Qt6 `QANYLABELING_PLUGIN` target and the same 12 qAnyLabeling test
targets selected for Qt5 build successfully in `/work/florence-build`. The
matching CTest selection passed all 13 tests under Xvfb with a real XCB/GL
context, including the loaded plugin, canvas/gating, video, remote/workspace,
training/chat, and point-cloud UI. The JUnit report has 13 tests, zero failures
and zero skipped CTest rows; it is retained at
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/qany-focused-tests-qt6-unprivileged.xml`.
The test run uses uid 1001, matching the non-root host semantics used by the
Qt5 run. The first Qt6 attempt ran as root and exposed a test-harness condition:
its read-only-directory fault injection is ineffective for root, so
`FailedRenderingRetainsDocumentAndDisplay` auto-saved and then failed its dirty
state assertion. The same test passed under uid 1001, and then the complete
13-test CTest selection passed without product or assertion changes. This was a
runner-identity issue, not a Qt-major rendering or application regression.
Build, root diagnostic, unprivileged focused rerun, and CTest logs are retained
under `/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/`.


#### Fresh retried training ONNX numerical comparison — 2026-12-07

The retried ONNX artifact was compared to the exact trained checkpoint after
export. Using the original PyTorch checkpoint through Ultralytics and the
ONNX Runtime CPU provider on the same resized source training image and
identical tensor, the `[1, 6, 84]` detector output has max absolute error
`0.0001068115`, mean absolute error `0.0000051587`, and RMSE `0.0000123098`;
the explicit max-error gate is `0.001`. The fresh artifact passes and its SHA-256
is `ac3d543df6ac47a6e5754511d269596764fd6fc5cdb3ac0dfdd91b20529e61d9`; the
checkpoint SHA-256 is
`545e05aa7c113b0ab9eded4185811e012f3957004ae5872d4f1ed8478c2ad96b`. The
input tensor SHA-256 is `2d4c0eeccb5321ca22ff8163fa65ccae33a05dc174319f26c104a1241a159fd2`.
The numeric receipt is retained at
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/training-format-retry/onnx/fresh-numeric-check.json`.
This verifies the export artifact only; applying the model through the host's
annotation runtime, other formats, broader inputs, and platform acceptance stay
open.



#### SAM output modes and host CLI geometry — 2026-12-08

Original SAM, SAM-HQ, MobileSAM and SAM3 now use the existing output-mode
selector and worker geometry owner for polygon, rectangle and rotation output;
plain SAM2 retains its additional contour and crop controls. The default is
polygon in the GUI and `ANYLABEL_INFER`. SAM-HQ preserves the upstream contour
order, rectangle selection and inclusive bounds; SAM3 selects the largest raw
external contour before approximation. Automatic-mask generation retains its
source polygon/contour rule. These changes do not alter inference weights.

The installed `cli-anything-acloudviewer` harness discovered the `anylabel`
registry entry and queried the binary HELP schema before running the actual
host command. MobileSAM, SAM-HQ and SAM3 each completed polygon, rectangle and
rotation annotation. Nine native outputs match the unmodified frozen-source
postprocessing functions on the native masks, including ordered points and
rotation direction. The polygon cases omit the output-mode option to exercise
the default. Evidence is retained under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/cli-sam-output/`
and `cli-sam-output-postprocess.json` in the same parent directory. This is a
postprocessing and native-command result, not an independent inference
accuracy result or complete interactive-workflow qualification.

#### Formula editor component rendering — 2026-12-08

The existing formula editor now follows the source margins, font and colors,
button layout, preview states and resize grip. Source edits retain the existing
asynchronous renderer, cancellation, revision check and Save gating. The
renderer preserves the leading newline of MathText errors; trimming it changed
the visible error alignment.

With the same Qt 6.4.2, font and MathText dependencies, the unmodified source
widget and native widget have identical rectangles for all eight measured
controls. Initial light/dark renders and six pending/error/multiline state
images have zero differing RGBA pixels. Dragging the source area exercises the
132, 212 and 360 pixel heights and returns to 132. The three existing document,
rich-text and table CTest rows each passed three consecutive runs on Qt5 and
Qt6. Reports are `latex-final-visual-comparison.json`,
`latex-states-corrected-visual-comparison.json`, and
`latex-states-final-qt{5,6}-repeat3.xml` under the implementation evidence
directory above. These receipts certify this component under the stated
environment, not the complete workspace or platform-installed packages.

#### Pending auto-label object ownership — 2026-12-08

The workspace now keeps `AUTOLABEL_OBJECT` previews on the canvas, replaces
them during refinement and excludes all three auto-label sentinel labels from
saved annotations. Finish uses the existing label dialog and applies the
chosen label, flags, group, description, difficult/KIE context and review state
to the complete pending object. Clear removes pending marks and prompts.
Finish, cancel, undo/redo and reuse of label/group history use the existing
window/canvas document owner. F commits the object instead of starting another
inference. Locked annotations survive replacement.

The loaded-plugin contract passed three consecutive runs on each Qt major
after the save-filter correction: `sam-pending-save-qt5-contract.xml` and
`sam-pending-save-qt6-contract.xml`. The subsequent 40-test non-model selection
passed on both Qt majors (`sam-pending-current-qt{5,6}-contracts.xml`). The
corresponding source and binary hashes are recorded in
`sam-pending-current-identity.json`, with the affected source snapshot retained
in `sam-pending-current-source/`. Real SAM-HQ and SAM2 preview/commit workflows
are running. The further automatic-on-mark-change continuation has not yet
been built or accepted; the preceding receipts must not be attributed to it.

#### GPU source-matrix failures retained — 2026-12-08

The first serial CUDA/Vulkan attempt of the 40-scenario source SAM matrix is
not a passing gate. CUDA recorded 16 passing rows, 23 VRAM skips and one
unstable row; Vulkan recorded one passing row and 39 VRAM skips. On CUDA,
`sam3-original-vit-l-bus-negative` passed its first repeat but its second
returned no segmentation candidates. The saved output does not establish
allocation failure as the cause of this unstable result. Foreign compute
processes were recorded and left untouched. Reports and raw probes are
retained under `sam-current-gpu-accuracy/` in the implementation evidence
directory. An unchanged-artifact retry is running under
`sam-current-gpu-accuracy-retry/`; neither queued work nor the previous CPU
results close CUDA/Vulkan acceptance. No performance conclusion is claimed.

#### Automatic prompt preview lifecycle — 2026-12-08

The subsequent automatic-preview candidate passed the loaded-plugin and real
SAM2 negative-prompt tests three consecutive times on each Qt major. Three
rapid mark edits submit the first request and one latest request, without
queueing intermediate worker jobs. Clearing marks or hiding the window while
a request runs invalidates both the running result and the latest intent;
committed shapes and the saved sidecar remain unchanged. The 40-test non-model
selection also passed on both Qt majors. Receipts are
`sam-auto-current-qt{5,6}-prompt.xml` and
`sam-auto-current-qt{5,6}-contracts.xml` in the implementation evidence directory.
Source/binary hashes are retained in `sam-auto-current-identity.json`, and the
full tracked plugin source identity before the following training-resource
change is `sam-auto-current-full-source-identity.json`. The real SAM-HQ,
grounding and automatic-mask repeat gates are still running.

The SAM-HQ continuation subsequently passed three real loaded-plugin runs on
each Qt major. All six captured results also match the frozen source's
ordered geometry and postprocessing. `sam-auto-current-hq-summary.json` and
the corresponding `sam-auto-current-qt{5,6}-hq-{1,2,3}-postprocess.json`
receipts retain the individual verdicts. Grounding and automatic-mask gates
remain separate; these SAM-HQ results do not imply their acceptance.

#### CoreML export dependency diagnosis — 2026-12-08

The retained CoreML failure is reproducible with coremltools 9.0 and NumPy
2.4.6: its Torch frontend casts a one-dimensional array to a scalar, which
NumPy 2.4 rejects. The same unchanged worker and trained checkpoint export a
real `.mlpackage` with NumPy 2.3.5, PyTorch 2.6.0 and Ultralytics 8.4.135.
The before/after receipts are `training-format-matrix/coreml/execution.json`
and `training-format-retry/coreml-compatible/execution.json` in the evidence
directory. This matches the documented dependency constraint in the
[Ultralytics CoreML guide](https://docs.ultralytics.com/integrations/coreml/).

The existing worker dependency owner now checks declared version ranges as
well as module availability and declares `numpy<=2.3.5` for CoreML export.
Installation still follows the existing `auto_install_packages` option and
finishes before importing Ultralytics into the fresh export process. The
correction's refusal/automatic-repair workflows are under verification. Linux
artifact conversion does not establish CoreML runtime numerical accuracy;
that acceptance still requires macOS.

The real worker refusal and automatic-repair checks subsequently passed.
With installation disabled, incompatible NumPy is reported before conversion
and the environment remains unchanged. With installation enabled, the isolated
environment installs NumPy 2.3.5 and exports the same checkpoint successfully
in that process. The receipt is
`training-format-retry/coreml-repair/execution.json`. Both successful packages
have a 64x64 RGB input, a [1, 6, 84] float output, the expected two-class
metadata and identical weight-file digests (`coreml-artifact-inspection.json`).
The subsequent diagnostic-message correction quotes requirement arguments in
the manual installation command; its fresh-process refusal check is recorded
separately in `latest-coreml-dependency-check.json`. These are Linux conversion
and package-structure checks, not installed macOS runtime acceptance.

The version check also recognizes distribution providers for an available
module when the nominal distribution is absent. A real isolated environment
with `tensorflow-cpu==2.19.0` reproduces the initial false missing-dependency
report for `tensorflow>=2.0.0`; after the correction, the same module and
provider metadata satisfy the range without installing a second TensorFlow
distribution. Receipts are `tensorflow-provider-before.log` and
`tensorflow-provider-after.json`. This dependency check alone does not certify
SavedModel, TFLite, Edge TPU or TensorFlow.js conversion or execution.

#### SavedModel conversion and export-format identity — 2026-12-08

The real worker exports the trained two-class checkpoint to SavedModel with
TensorFlow CPU 2.19.0, onnx2tf 1.28.8 and Ultralytics 8.4.135. This exposed an
exit-time Abseil logging error: its handler closes the captured event stream.
The existing stream now flushes on close without closing the shared protocol
output. The subsequent real export exits without that exception. Both raw
logs are retained in `training-format-retry/saved-model-current/` and
`training-format-retry/saved-model-log-close/`.

In a separate process, SavedModel and its FP32 TFLite artifact each execute all
four retained input images. Their [1, 6, 84] output tensors match independent
PyTorch checkpoint evaluation under the existing 0.001 maximum absolute-error
limit; the largest observed error is 0.000339508056640625. Exact artifact/input
digests and per-input results are in
`saved-model-log-close/fresh-numeric-check.json` under the retry directory.
This does not qualify FP16/int8, other model heads or the TFLite export menu.

Ultralytics 8.4.135 redirects the former `tfjs` option to LiteRT. The worker now
checks actual format support before that conversion, so a TFLite artifact
cannot be reported as TensorFlow.js success. The same check accepts the actual
`tfjs` capability in an isolated Ultralytics 8.4.82 environment. The receipt is
`tfjs-format-capability.json`; it certifies capability detection only. Actual
TensorFlow.js conversion, numerical execution and GUI acceptance remain open.

The worker's 22 frozen-source contract cases pass against the candidate. The
temporary test copy changes only the expected missing/incompatible diagnostic
wording; its adaptation and hashes are recorded in
`training-worker-upstream-contracts/identity.json` with the JUnit result.

The actual legacy TFLite export workflow also passes with Ultralytics 8.4.82.
Its SavedModel and FP32 TFLite execute the same four images after restoring
normalized xywh with the declared input dimensions; the largest absolute
error is 0.000335693359375 (`training-format-retry/tflite-legacy/`). Separately,
the retained TorchScript, OpenVINO, MNN and NCNN exports each execute all four
inputs in their native CPU runtime and pass the same 0.001 raw-output gate
against their shared checkpoint. The largest error across those 16 cases is
0.0003814697265625. Exact artifacts, runtime versions and results are in
`training-export-native-numeric.json`. These are scoped FP32 numerical checks;
they do not establish other quantizations, heads, GUI formats or platform
installation acceptance.

#### TensorFlow.js worker and JavaScript execution — 2026-12-08

The real TensorFlow.js export exposed two additional worker integration
defects. The event stream lacked `isatty()`, which Decision Forests queries
while importing the converter. It now truthfully returns false. Also,
converter executables installed in the selected Training Python environment
were absent from the inherited application PATH. The worker now prepends
that interpreter's `sysconfig` scripts directory before executing an action.
This uses the existing worker/process owner and does not require activation
of a shell environment.

With Ultralytics 8.4.82, TensorFlow 2.19.0, TensorFlow.js 4.22.0, JAX/JAXlib
0.4.34, Decision Forests 1.12.0, YDF 0.11.0 and NumPy 1.26.4, the candidate
exports the actual graph and weight shards successfully. Previous XLA,
protobuf and stream failures remain in the evidence directory. A separate
Node process loads that artifact with TensorFlow.js 4.22.0 on its JavaScript
CPU backend and passes the existing 0.001 raw-output error limit against
independent checkpoint evaluation; the maximum observed error is
0.000347137451171875. Four retained training paths contain the same image,
so they do not demonstrate input diversity. Receipts are
`training-format-retry/tfjs-stream/execution.json` and
`fresh-js-numeric-check.json` in that directory. The first numeric attempt
incorrectly applied the TFLite coordinate-normalization rule to TFJS; its
failure is retained separately, and the corrected oracle follows the actual
exporter's pixel-coordinate contract. Browser, GUI and other task/head
acceptance remain separate.

The broader TFJS check also passes three distinct source fixtures and five
boundary inputs (black, white, one pixel, wide and tall). It records eight
different input digests and a maximum absolute error of 0.00040435791015625
in `fresh-js-diverse-numeric-check.json`. The same expanded inputs pass
SavedModel/FP32 TFLite and the four native export runtimes; their separate
receipts are `fresh-diverse-numeric-check.json` in the SavedModel/TFLite retry
directories and `training-export-native-diverse-numeric.json`.

The actual CoreML menu workflow subsequently passes three consecutive runs
on each Qt major: environment detection, two-epoch training, export through
the format dialog, a nonempty `.mlpackage` and process teardown. Source and
binary identity, screenshots and all six JUnit results are retained under
`coreml-gui-current-*` and `training-gui-qt{5,6}-coreml-current/`;
`coreml-gui-current-summary.json` indexes the receipts. These are the Linux
Qt5/Qt6 workflows, with numerical CoreML execution on macOS still open.


### Current automatic-mask and grounding GUI receipts

The current automatic-preview candidate passes the real SAM2 automatic-mask
workflow three consecutive times on both Qt5 and Qt6 under XCB/Xvfb. The Qt5
combined selection also passes the real GroundingDINO/SAM2 composition three
times. The initial Qt6 selection skipped grounding (exit 77) because its isolated
cache lacked the declared original model files; this receipt is retained and is
not a pass. After checking each original file against the existing task catalog
SHA-256 and populating that cache, the separate Qt6 grounding selection passes
three consecutive times. The recorded asset identities, loaded plugin identities,
commands and JUnit results are under the current implementation evidence root:
`sam-auto-current-qt{5,6}-sam2.{xml,log,json}`,
`grounding-qt6-current-assets.json` and
`grounding-qt6-current.{xml,log,json}`. These qualify the selected GUI workflows;
they do not establish complete model, backend or installation parity.

The current training worker also passes all 22 frozen upstream worker contracts
with only the expected dependency-diagnostic wording adapted in the external test
copy (`training-worker-current-contracts/tests.xml`). TensorFlow.js real training
and menu export pass three consecutive times on Qt5
(`training-gui-qt5-tfjs-current/repeat-{1,2,3}/tests.xml`), including nonempty graph
and referenced shard files, terminal completion and process exit. Qt6 is still
waiting for its isolated compatible exporter environment; no Qt6 TensorFlow.js
GUI verdict is asserted here.


#### Export working directory and current TFJS GUI receipts — 2026-12-08

The first real Qt6 TFJS run failed because the exporter downloaded its calibration
asset into the inherited application directory, which is read-only in the
installed-layout probe. `TrainingWorker` now starts export in its existing,
prepared writable worker directory and supplies an absolute worker script path.
This changes the process owner rather than introducing an application-directory
write or an exporter-specific temporary asset manager. The original permission
failure remains in `tfjs-gui-current-qt6-real.json` and its training UI log.

After the correction and preparation of the selected exporter environment,
actual two-epoch CPU training and TFJS menu export pass three consecutive times
on each Qt major. All six runs check a nonempty GraphModel, every referenced
weight shard and normal process exit. Receipts are
`training-gui-qt{5,6}-tfjs-ready/repeat-{1,2,3}/tests.xml`, indexed by
`tfjs-ready-tests.json`. The preceding fixed-directory Qt6 attempt reached
SavedModel and GraphDef export but failed on missing IPython; that failure is
retained in `training-export-cwd-qt6-real.json`. Its environment was repaired
before the passing runs. Qt6 uses a dedicated Python environment with its recorded
base-environment path and `/tmp/.local` IPython/ONNX Runtime packages; these
receipts do not claim a fully self-contained installation or a clean machine.
The worker and C++ source hashes are in `training-export-cwd-source-identity.json`.

#### Paddle export and native teardown diagnosis — 2026-12-08

The real worker converts the same trained checkpoint to Paddle 3.2.2 through
X2Paddle 1.6.0. In a separate Paddle-only process, eight different normal and
boundary inputs match independent PyTorch output under the existing 0.001
absolute-error limit; the largest observed error is 0.0004405975341796875.
Checkpoint, input, reference and output identities are in
`training-format-retry/paddle-current/fresh-paddle-only-numeric-check.json`.
The combined Torch/Paddle numeric process calculated the same passing tensors
but then reported heap corruption and failed to exit; its enclosing process
verdict is explicitly failed in `paddle-combined-runtime-failure.json`.

The initial real Qt6 Paddle menu workflow passed three times with normal process
exit. Qt5 produced the artifact and completion event but failed the existing
process-exit deadline. Neither pinning NumPy to 1.26.4 nor replacing CUDA Torch
with CPU Torch repaired the isolated clean-loader replay. Their unchanged
checkpoint receipts are `paddle-numpy126-replay-summary.json` and
`paddle-cputorch-replay-summary.json`; failed replays were terminated only after
the recorded timeout. A fresh GDB launch captures the abort in the native
exit-handler path (`paddle-cputorch-gdb/run.log`), without changing ptrace policy
or touching foreign processes. This cause remains under investigation; a
nonempty artifact or numeric tensor match alone does not close Paddle workflow
acceptance.


#### Current pending-label cache and local CUDA SAM receipts — 2026-12-08

The cached-label branch of pending-object completion now clears the inherited
last group ID, matching the frozen source's cache branch. Both Qt majors pass
the real loaded-plugin contract three consecutive times, including two pending
objects, cache description, disabled label reuse, enabled group reuse, null
saved group IDs, cancel, undo and redo. Receipts and candidate source identity
are `pending-cache-final-qt{5,6}-contract.{xml,json,log}` and
`pending-cache-final-source-identity.json` under the implementation evidence root.

The isolated original-SAM accuracy retry passes all 40 selected scenarios on
CUDA, each in two fresh processes, against the independent source oracle. The
existing mask-IoU and score-error limits remain unchanged; raw rows and command
identity are `sam-current-gpu-accuracy-retry/cuda/report.json` and its `run.log`.
The subsequent Vulkan retry is still running. This is the selected local
original-model manifest, not qualification of every published task catalog row,
quantization or GUI workflow. Earlier failed, skipped and unstable runs remain
retained and are not relabeled as passes.

#### Paddle native ownership evidence — 2026-12-08

Further reduction reproduces native teardown failure with only Paddle import
or a one-element tensor in clean, separate environments: no Qt, Torch or training
worker is needed. Fresh Paddle 3.2.2 imports fail to exit normally, while 3.2.1
and 3.1.1 each abort in three fresh minimal imports. Version, package and command
receipts are `paddle-clean-imports/results.json`,
`paddle321-clean-imports.json` and `paddle311-clean-imports.json`. These trials
do not justify a product version pin.

The diagnostic Valgrind replay records a real double free during native exit
handlers (`paddle-native-diagnostics/minimal-address-next-memcheck.log` and its
execution receipt), in addition to an earlier PIR allocation/deallocation
mismatch. Diagnostic exit-registration tracing forwards every callback and
finds eight duplicated glog string/global destructor registrations from
`libphi_core.so` and `libpaddle.so` against the same object and destructor.
The corresponding symbol and constructor disassembly is retained in that
folder. The exact double-freed allocation has not been uniquely bound to one
of those eight objects. An interposed replay happened to exit successfully;
changed heap layout is not an accepted fix. No product preload, skipped
native destructor or forced-success worker path was introduced. Paddle's
end-to-end acceptance remains open despite the separately passing tensor gate.

#### Official Remote Server detection workflow — 2026-12-08

The real official X-AnyLabeling Server at revision
`978a7af4a3831b3faceecd8a187149dd90dece35` (0.0.15) is exercised with its YOLO11s
CPU model on an isolated bridge-bound acceptance endpoint. Nine selected cases
cover three source images, confidence, class filters, IoU filtering, empty
output and a one-pixel input. Expected values come from direct independent
checkpoint inference with the same original bytes and decoder. The initial
reference used eight CPU reduction threads while the server uses two; selected
corner coordinates differed by up to 0.000244140625. The failure and controlled
thread-count experiments are retained. Matching the oracle's reduction threads
to the actual server removes this discrepancy without relaxing the existing
score limit (1e-5), corner-coordinate limit (1e-4), order or shape-count checks.

The actual service returns `replace: null` by default. The initial loaded-plugin
workflow exposed that a present null was treated as false, so Replace appended
instead of replacing. `AnnotationWindow` now applies the existing selected-mode
fallback to null and absent values, as the frozen upstream remote adapter does.
Explicit boolean values retain their own meaning. Both initial Qt-major
workflow failures are preserved in `remote-official-acceptance/workflow-tests.xml`.

After that owner fix, both Qt majors pass the independent nine-case live client
gate and the actual loaded-plugin workflow in three fresh runs each. The GUI
selection covers six representable cases and three successive operations per
case: Preserve, Replace and repeated Replace. Saved shapes retain independent
original coordinates and scores; empty output, Unicode paths and unknown
sidecar/shape fields are checked. Receipts are
`remote-official-acceptance/null-fallback-tests.xml`,
`qt{5,6}-null-fallback-execution.json` and the per-run raw logs/JUnit files in
that directory. Source identity is `remote-null-fallback-source-identity.json`.
The initial eight-thread oracle and later thread-matched oracle are both kept.
These qualify this server/model/client selection, not remote control layout,
all service tasks, video state, deployment or a clean installed environment.


#### Source shape-attribute defaults — 2026-12-08

The uploaded attribute template now initializes manual creations, changed-label
edits and pending-object completion through one existing-window owner. Nonempty
option lists select their first value; string and empty-list defaults retain
their source values. Unknown labels use the existing exact SequenceMatcher
implementation with strict-greater tie selection and original JSON member
order, obtained through the existing ordered JSON reader. Attribute labels
also join the visible label list in that source order. Same-label edits retain
existing attributes, and unrelated shape metadata is preserved. The resolved
label replaces the temporary dialog label in accepted-label history.

The regression test drives the real uploaded-file dialog, pending completion,
label popup, undo/redo, actual mouse-drawn rectangle and saved sidecar. It
intentionally places zebra before alpha and requests a zero-similarity unknown
label, which must warn and resolve to zebra. Both pre-fix loaded plugins fail
that assertion (`attribute-default-final-qt{5,6}-before.{json,log}`); both fixed
plugins pass three consecutive XCB/Xvfb runs
(`attribute-default-final-qt{5,6}-contract.{xml,json,log}`). The independent
source oracle executes the frozen `reset_attribute` and closest-label functions
in `attribute-default-source-oracle.json`. Frozen upstream initializes only
the first pending object before relabeling all pending objects; this observed
behavior is retained and checked explicitly. This gate does not qualify a
complete shape-attribute editor layout or every classifier workflow.

All 40 existing non-model qAnyLabeling CTest entries subsequently pass three
consecutive times on each Qt major, with current loaded-plugin identity under
`attribute-current-nonmodel-*`. The strict public AICore/plugin boundary check
and whitespace gate pass in `attribute-current-static-checks.json`. The later
metadata-lifecycle change requires its own current candidate verification.


#### Remote metadata identity and batch label editing — 2026-12-08

Remote metadata resolution now checks the original image/model generation and
prompt revision before starting prediction. Previously, a late model-list
response could capture the new input identity and launch work for an operation
that had already been superseded. The same owner checks prediction identity
before changing preview/error status. The real official service workflow now
switches images, switches model families and closes the window while model
metadata is pending. Each operation must discard the old request without
changing either seeded sidecar, then allow a fresh successful prediction.
Both Qt majors pass the live nine-case client gate and these loaded-plugin
workflows three times. Current receipts are
`remote-official-acceptance/metadata-identity-tests.xml`, the corresponding
`qt{5,6}-metadata-identity-execution.json` and raw per-run logs. Source hashes
and snapshots are `remote-metadata-identity-source-identity.json` and
`remote-metadata-identity-source/`. This is genuine service execution, with
no injected delay or mocked metadata reply.

The selected-shape label editor previously changed only the first selected
row. It now applies the accepted popup context to every selected shape in
object-list order, retaining unknown fields and geometry. Like the frozen
source, batch edits show a once-per-window warning with No as the default,
center the popup, set the warning state after Yes even when the popup is
canceled, and do not create an undo snapshot for the advertised irreversible
operation. Attribute defaults reset separately only for shapes whose label
changes; same-label shapes retain their attributes. Review state, flags,
group ID, description, difficult and KIE context apply to all selected shapes.

The loaded-plugin regression drives actual warning buttons and label popups:
No leaves both objects intact; Yes followed by popup Cancel also leaves them
intact; the next accepted popup changes both objects without another warning.
Before-plugin runs fail on both Qt majors; fixed plugins pass three XCB/Xvfb
runs each in `batch-label-button-qt{5,6}-{before,contract}.{json,log}` and the
contract JUnit files. Earlier `batch-label-final-*` failures are retained:
the initial test incorrectly called QMessageBox::done instead of clicking a
standard button, and therefore never exercised Yes. The corrected harness
uses the real buttons. The full current non-model suite and service rerun are
recorded separately; these focused passes do not establish complete parity.

#### Remote class controls and rendering — 2026-12-08

The remote Classes button now projects the selected service's class vocabulary
and active filter into the frozen source's searchable checkbox dialog. Search
trims whitespace and ignores case; Select/Deselect All changes only visible
rows; Cancel retains the prior filter. Empty and full selections both request
all classes, matching the source adapter. Resolving the same metadata before
another frame retains the user's filter instead of restoring model defaults.
Server-declared widgets control visibility, tooltips and the text placeholder.

The official CPU service, its original checkpoint oracle and the existing
nine-case protocol fixture are reused. Loaded-plugin coverage now includes
person-only and bus-only filters, Cancel, search and visible-only selection,
then preserve/replace, repeated prediction, Unicode paths, unknown sidecar
fields and stale image/model rejection. Both Qt majors passed three live-client
and plugin runs, followed by all 40 non-model CTest entries repeated three times.
Receipts under the implementation evidence root are
`remote-official-acceptance/classes-icon-current-tests.xml`,
`qt{5,6}-classes-icon-current-execution.json` and their raw logs/JUnit files;
`remote-classes-icon-current-source-identity.json` binds that candidate.

An external capture probe loads the actual plugin; the comparison process runs
the frozen ClassesFilterDialog and SearchBar definitions with their original
resources and style functions. Both use Qt 6.4.2, Fusion, the identical
Sans Serif 9 font and a real modal event loop. All control rectangles matched
before the icon fix, while the three light states differed at 88 search-icon
pixels because native WindowText was black instead of the source theme text.
The existing newIcon owner now reads the already generated source theme text
color. Light/dark default, search and toggled states then match with zero
RGBA pixel differences and identical geometry, font and runtime metadata.
Receipts are `remote-classes-visual/strict-comparison.{json,xml}` and the
source/native PNG and JSON pairs; prior renders are retained separately in
`remote-classes-visual-before-iconfix/`. The external probe adds no runtime
capture switch to production. This establishes this component on this runtime;
it does not qualify the complete remote panel, local class picker or installed
platform packages.

#### Training terminal-event ownership — 2026-12-08

TrainingWorker previously forwarded export_completed while Python was still
running, then suppressed a subsequent abnormal exit as an already reported
terminal result. It now retains the first success payload until the child
exits normally with code zero. A failed exit reports an error, duplicate
completion lines produce one completion, and cancellation after a flushed
completion line produces only stopped. Payloads and process state are cleared
before delivering success so a signal handler can safely start another action.

The existing training-dataset test executable also acts as an owned child
process fixture for this high-risk lifecycle path. It writes a completion
line, then returns zero, returns seven, repeats the line, or waits for Cancel.
Both old Qt-major implementations fail the causal assertions in
`training-terminal-before-qt{5,6}.{xml,log}`. Both corrected candidates pass;
the following complete gate includes the new regression:
`remote-official-acceptance/training-terminal-current-tests.xml` and
`qt{5,6}-training-terminal-current-nonmodel.xml` (40 entries, three runs each),
with source hashes in `remote-training-terminal-current-source-identity.json`.
These are process protocol checks, not simulated training accuracy evidence.

A further real child fixture reports environment_error and remains alive until
its deadline. The old timeout callback emits a second error on both Qt majors.
The timer still terminates the process tree, but now retains the first terminal
event. Both focused corrected runs pass in
`training-probe-deadline-qt{5,6}-current.xml`; before failures, commands and
source snapshots are retained under the corresponding `before` names.

#### Paddle dependency and numerical receipts — 2026-12-08

X2Paddle 1.6.0 imports six without declaring it in its installed dependency
metadata. The worker's existing Paddle dependency list now explicitly includes
six. A fresh owned environment retains the actual Paddle/X2Paddle packages
while excluding six: the old worker reports no missing packages, whereas the
corrected worker reports exactly six without importing either native runtime.
With installation disabled, actual export exits one with an actionable missing
package diagnostic and creates no artifact. With installation enabled, the
real installer installs six into that environment and actual Paddle export
completes with normal exit zero. Three fresh Paddle-only processes each compare
eight original/boundary tensor inputs with the independent trained-checkpoint
reference, all below the unchanged 0.001 maximum absolute-error limit
(observed maximum 0.000528336). Receipts are
`paddle-missing-six/{before.log,current-identity.json,current-execution.json,
current-tests.xml,numeric-execution.json,numeric-1.json,numeric-2.json,
numeric-3.json}`. This owned environment is not an installation-package test.

The real Qt6 training menu also completed three separate two-epoch CPU runs
and Paddle 3.0 exports after six was installed. Each exported artifact was
compared with its own trained checkpoint in separate PyTorch-reference and
Paddle-only processes: eight inputs per run, maximum error 0.000320435 against
the unchanged 0.001 gate, with all fresh processes exiting normally. The
receipts are `training-gui-qt6-paddle300-six-ready/` and
`paddle300-gui-numeric/{reference.json,numeric-1.json,numeric-2.json,
numeric-3.json,execution.json}`. These receipts precede terminal-owner changes;
the current GUI candidate requires a new real workflow run. The retained Qt5
Paddle 3.0 third-run native exit hang and earlier 3.2.2 native teardown failures
remain unresolved. No runtime pin, preload, skipped destructor or forced-success
exit was added to the product, and Paddle cross-platform acceptance remains
open.

#### Local SAM CUDA and Vulkan selection — 2026-12-08

The serial CUDA then Vulkan rerun completed the frozen 40-scenario local
selection on both backends, two fresh candidate processes per scenario. Both
reports have verdict PASS, 40 passed, no failures, unstable rows, skips,
missing assets or incomplete reasons. The 11 converted SAM/SAM-HQ/MobileSAM
model assets, source-pair prompt references and earlier CPU identities are
retained. Mask IoU >= 0.98 and mask-score error <= 0.005 remain unchanged.
Reports, commands and logs are
`sam-current-gpu-accuracy-retry/{cuda,vulkan}/{report.json,report.md,run.log}`
and the enclosing execution receipt. The frozen runtime snapshot is
`sam-current-complete-final2-qt5/runtime/`; subsequent UI edits do not mutate
that runtime. The earlier negative-prompt instability is retained as a failed
observation; these successful reruns alone do not locate its cause. This is
local source accuracy/stability evidence, not the published catalog's full
matrix, installed GUI parity, or a performance claim.

#### Current remote defaults and training terminal gates — 2026-12-08

The `remote-defaults-terminal-final` source snapshot applies service widget
values when the selected model or its metadata changes, including confidence,
IoU, preserve-existing, text and mask fineness. Re-fetching unchanged metadata
keeps the user edits. The actual official YOLO11s service workflow checks the
initial 0.25/0.7/false values after deliberately seeding different controls,
then checks edited thresholds and filters across frames. Both Qt majors passed
three live-client runs, three actual-plugin workflows, and all 40 non-model
CTest targets three times. Receipts are
`remote-official-acceptance/qt{5,6}-remote-defaults-terminal-final-*` and the
matching source identity. The same candidate's six actual-source class-dialog
states have equal metadata and zero differing RGBA pixels in
`remote-classes-visual-terminal-final/strict-comparison.{json,xml}`.

That candidate also completed three real two-epoch GUI training/export runs
for TensorFlow.js on each Qt major, and three for Paddle on Qt6. Qt5 Paddle
failed its first export deadline and remains unqualified;
`training-terminal-final-tests.json` retains the failed row. Each Qt6 Paddle
export was then independently evaluated against its own trained checkpoint on
eight inputs in a fresh Paddle-only process. All 24 comparisons passed with
maximum absolute error 0.0003204345703125 <= 0.001; identities, raw tensors,
original-framework references and normal-exit receipts are in
`paddle300-final-numeric/`. These receipts do not cover later source changes,
other model heads, installed packages or an arbitrary external Python setup.

#### Native Paddle export exit ownership — 2026-12-08

The Qt5 failure was reproduced outside the application with the same worker,
checkpoint and selected external interpreter under a parent debugger. Three
exports exited normally before the fourth reached `export_completed` and
aborted during native exit; the next diagnostic series again captured the
fault. `paddle-terminal-gdb/repeat-10.log` locates the abort in `_int_free` called
by `__run_exit_handlers`. Its freed pointer is the heap buffer of
`fLS::FLAGS_log_dir_buf`: two exit handlers contain the same object and buffer.
Both wheel DSOs, `libpaddle.so` and `libphi_core.so`, export that global symbol.
`paddle-terminal-gdb/{exit-handlers-10.json,double-free-attribution.json}`
records the exact allocation, handler records, symbols and library hashes.
The debugger was started as the child's parent after attach was denied by
Yama; no host ptrace setting was changed. Only owned diagnostic children were
terminated after recording the native failure.

The host inherits `GLOG_log_dir=/sandbox/logfiles/`. A controlled real-export
comparison retained the same worker, weights, Python and library selection:
three inherited-environment exports exited normally and the fourth timed out;
four with only this variable removed exited normally. See
`paddle-export-glog/execution.json` and its eight raw logs. Plain Paddle import
alone exited normally in all six inherited/unset checks, so import-only
success does not qualify the export path. This isolates a trigger for the
native wheel's duplicate logging ownership; it does not repair that wheel.
No environment stripping, runtime pin, preload, destructor bypass or forced
success was added to the product. The inherited environment's real GUI Paddle
acceptance remains open.

#### Remote model wire order and refresh selection — 2026-12-08

`RemoteServerClient` now retains the validated response's model ids in wire
order using the existing `AnnotationOrderedJson` view. The connection dialog
uses that order, captures its current selection before clearing the combo,
and retains a saved selection applied before the list arrives. Blocking
intermediate combo signals avoids showing a task from a transient first model;
the final task row is updated explicitly, including the empty/error path.
The existing remote target now also compiles the actual dialog, with a
regression using a deliberately non-alphabetic HTTP response. It checks the
first served default, refresh preservation and pre-fetch saved selection.

The `remote-model-order-current` snapshot rebuilt the plugin and affected
probes, then passed three official live-client checks, three actual plugin
service workflows and all 40 non-model CTest targets three times on each Qt
major. Raw logs and JUnit are in
`remote-official-acceptance/qt{5,6}-remote-model-order-current-*`; the source
snapshot includes both dialog owners and the target's CMake definition.
This verifies model identity/order and refresh semantics; it does not close
the missing inline model/task controls or the complete remote panel layout.

The preceding terminal-owner candidate's six real GUI TensorFlow.js exports
were evaluated against each run's own trained checkpoint, on eight distinct
inputs and three fresh JavaScript CPU processes per export. All 144 numerical
comparisons passed with absolute error <= 0.001. Original-framework tensors,
checkpoint and graph hashes, Node/TensorFlow.js identity and normal-exit
receipts are in `tfjs-current-gui-numeric/` and
`tfjs-current-gui-numeric-execution.json`. The scope is FP32 CPU graph output,
not browser/GPU behavior, another training head or installed-platform evidence.


### Qt5 Paddle GUI exports in an explicit clean logging environment

The inherited-environment native failure recorded above remains open. No
production environment variable filtering, wheel pin, preload, destructor skip,
or forced-success path was added. For a separately identified QA invocation,
`env -u GLOG_log_dir` ran the current Qt5 plugin through three two-epoch training
and Paddle export workflows; every child completed with a normal zero exit.
Receipts are `training-gui-qt5-paddle300-clean-glog/repeat-{1,2,3}/` and its
`execution.json` under the alignment implementation artifacts. This is evidence
for that explicit environment, not qualification of the inherited environment.

Each of those three newly trained `best.pt` checkpoints was then evaluated in
PyTorch independently of its own exported Paddle model. Three separate
Paddle-only inference processes compared eight original/boundary inputs each:
24 comparisons passed with maximum absolute FP32 error
`0.0003204345703125 <= 0.001`. `paddle300-qt5-clean-glog-numeric/` binds checkpoint,
input, expected tensor, export artifact, runtime, invocation, environment delta,
and normal-exit identities in `reference.json`, `numeric-{1,2,3}.json`, raw logs,
`execution.json`, and `summary.json`. This qualifies these CPU detection exports;
it does not qualify other formats, heads, devices, installations, or ambient
logging settings.

### Inline remote selectors and metadata ownership — 2026-12-08

The existing workspace now projects remote model/task selectors before an image
or prediction is required. The client preserves wire order and excludes the
source's document-capability models with the frozen Python truth semantics.
Selecting a model applies its declared defaults; selecting a task projects its
active widgets without resetting edited values. Per-frame metadata refresh
retains those values and class filters. The transport owns one cancellable
metadata reply, so leaving or closing the workspace cannot settle a later
request. Invalid prediction inputs settle both existing result consumers once.

The new actual-window contract failed against both preceding plugin binaries:
`remote-official-acceptance/qt{5,6}-remote-inline-before-*` records the missing
inline selectors. The first candidate exposed a real settings-entry regression
on both Qt majors; its failed configuration logs remain preserved. Restoring
the existing Run-to-settings path for an unselected model fixed that failure.
The `remote-remote-inline-settings-final-source/` snapshot then rebuilt both
plugins and passed all 41 non-model CTest targets three times per Qt major,
including configuration, client cancellation and the actual inline controls.
Three official CPU service/client runs and three actual single-image plugin
workflows also passed per Qt major. Raw commands, logs, JUnit and the source
identity are under `remote-official-acceptance/qt{5,6}-remote-inline-settings-final-*`.
These service runs qualify the declared YOLO detection selection, not remote
interactive segmentation, document pipelines or a complete service inventory.

`remote-inline-visual/` compares the actual plugin selectors with frozen source
styles/resources on the same Qt 6.4.2, Fusion and font identity. All ten captured
light/dark component states have zero differing RGBA pixels and identical item,
tooltip, font and size-hint metadata. The first capture's background discrepancy
was caused by placing the pointer on the isolated source control; its raw
images are retained in `remote-inline-visual-hover-mismatch/`. Moving the pointer
outside both windows removes the discrepancy without a product style change.
The comparison replays allocated component sizes; it does not establish the
complete model-panel geometry, ordering or narrow-window behavior. Full panel
layout and remaining source-supported prompt controls remain open.

#### Ordered remote prompts and bounded asynchronous edits — 2026-12-08

The canvas now owns one ordered transient prompt sequence. Local SAM options
project positive/negative points and the last positive box from that sequence;
the remote request projects every point and positive/negative rectangle in user
operation order, with the frozen source's integer coordinate conversion. The
nine declared source prompt buttons reuse the existing canvas/inference owners.
The E shortcut selects negative points. Deferred rectangle edits do not submit
requests; rapid automatic edits retain one in-flight request and one latest
intent. A superseded response leaves the canvas unchanged and settles the
status before processing the latest intent.

Receipts are under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/`:

- `remote-remote-marks-stale-status-final-source/` and its identity JSON freeze
  the candidate. Both Qt majors built all directly affected canvas consumers;
  all 42 non-model CTest targets passed three consecutive runs per major.
  Narrow controls, the official CPU remote client and actual plugin workflow
  also passed three runs per major. Raw execution/JUnit receipts remain in
  `remote-official-acceptance/*remote-marks-stale-status-final*`.
- `remote-marks-before-source/`, `remote-marks-before-identity.json` and the
  previous plugin binaries retain the missing-prompt baseline. The earlier
  `*remote-marks-current-controls.log` failures exposed the stale running status.
  `remote-marks-stale-status-interrupted-owned-processes.json` records an
  explicitly interrupted build after checking that an intended edit had not
  applied; that interruption is not a product test verdict.
- `remote-marks-upstream-truth.json` records execution of the unchanged frozen
  source `Canvas.update_auto_labeling_marks` function. Actual plugin request
  captures in `remote-marks-current-acceptance/` match that independent
  projection on both Qt majors, three runs each. Each run also verifies five
  bounded requests, clear-without-marks and the latest three-point request.
  These requests use an explicit recording service returning empty shapes;
  they establish transport/lifecycle behavior, not remote mask accuracy.
- The same candidate completed three real imported SAM2 Small negative-prompt
  workflows per Qt major. The original weights, input and binary identities
  and raw logs are recorded with those receipts. The first Qt5 attempt used
  an incorrect fixture root and failed before inference; it is retained in
  `remote-marks-acceptance-missing-qt5-fixture/`. The corrected run uses the
  existing shared fixture, without changing production asset paths.
- `remote-inline-visual/` repeats the ten strict light/dark model/task selector
  component comparisons on that candidate: RGBA pixels and item/font/size-hint/
  tooltip metadata match. The earlier candidate is retained separately in
  `remote-inline-visual-before-ordered-prompts/`. These are component captures
  at the same Qt/font and allocated size; complete panel geometry, popup
  behavior and native-platform rendering remain separate acceptance items.

No local inference runtime, public AICore ABI, model catalog or graph changed in
this work. The previous independent SAM numeric/backend evidence remains scoped
to its recorded runtime identity. Complete original-model coverage, remote
interactive-model accuracy, full panel rendering and three-platform installed
artifacts remain unaccepted.

#### Current horizontal controls, preview ownership and original remote SAM — 2026-12-08

The existing model panel now uses the source horizontal scroll owner, zero
content margins, six-pixel spacing and the source scrollbar-height calculation.
Prompt controls retain their source order, reachability at narrow widths,
light/dark styles and positive/negative selection colors. Remote labels are
projected with their declared controls. An asynchronous preview is now keyed by
the dispatched model, task and image, so changing the selection while a reply is
pending cannot attach that artifact to another selection or erase its preview.

The frozen candidate is recorded in
`remote-remote-scroll-preview-compile-fix-source-identity.json` beneath the
continuation evidence directory. Both Qt majors passed all 42 non-model CTest
entries with three consecutive executions, focused controls, and three official
YOLO-service client and loaded-plugin workflows. Strict plugin boundaries,
generated source styles and whitespace checks passed. The preview regression
failed against the old client before the ownership fix. Earlier compile errors
and their corrections remain in the preceding candidate logs. Current ordered
wire projections and real imported SAM2 negative-prompt workflows each passed
three times on both Qt majors in `remote-scroll-current-acceptance/`.
Ten selector component captures match the frozen source exactly in
`remote-inline-visual/`; this does not establish full-panel or popup parity.

The unmodified official remote service at revision
`978a7af4a3831b3faceecd8a187149dd90dece35` also ran SAM2.1 Tiny on CPU with the
original `facebook/sam2.1-hiera-tiny` checkpoint at revision
`de431c4043854a71d8101e17995dfe596bf101a5`, SHA-256
`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.
Only the fixture configuration selects the model, checkpoint, CPU and cache
size. The real loaded plugin completed point, positive/negative point, box and
box/negative-point previews and confirmation three times on each Qt major.
Existing annotations, unknown document/shape fields and Unicode paths survived.
All 24 saved outputs have exactly the coordinates, ordering and scores produced
by the frozen official contour function from independently inferred original
SAM masks. Raw logs, weights/input/runtime identities, original masks and actual
saved sidecars are retained in `remote-sam-acceptance/`.

The separate raw-mask accuracy check remains failed for 12 box-prompt rows:
minimum mask IoU is 0.9617272548466268 versus the unchanged 0.98 threshold;
score error is zero. The official service's external-contour conversion omits
mask holes, and independently applying that function reproduces every saved
polygon exactly. Source polygon parity and original binary-mask fidelity are
therefore separate evidence. This upstream representation loss is recorded,
not hidden by changing the accuracy threshold. Complete model, GUI, backend
and installed-platform acceptance remains open.

#### Remote model-reset ownership and published YOLO/SAM2 composition — 2026-12-08

Changing the remote model now clears the transient prompt sequence and editing
mode at the selection owner. A negative rectangle from the previous model cannot
leak into the next model's first point request. The old plugin fails this
regression in `remote-model-reset-before.log`; candidate source and identity are
retained in `remote-remote-model-reset-source/`. Both Qt majors passed three
focused control, official YOLO client and loaded-plugin workflows, plus all 42
non-model targets three times. `remote-model-reset-current-acceptance/` records
seven requests per run, exact agreement with the frozen source prompt projection
and real imported SAM2 negative-prompt workflows, three runs per major. The
unmodified official SAM2 service also completed the 24 saved-shape workflows in
`remote-sam-acceptance/`. Its separately recorded hole-loss accuracy failures
remain open; model-reset acceptance does not change that verdict.

The existing YOLO/SAM2 result owner now converts SAM's 0/255 mask bytes to the
public YOLO segmentation contract's 0/1 bytes, respecting row stride. No graph,
checkpoint, download URL or digest changed. The previous library fails the new
independent composition probe with a non-binary mask. The frozen source YOLOv8
wrapper, original SAM2 ONNX implementation and original post-processing functions
supply the reference, including detection order, prompt boxes, class filtering,
empty results and mask coordinates. The probe requires mask IoU of at least
0.98 in addition to the existing detection numeric bounds. Stable output or
backend agreement alone cannot satisfy this gate.

`yolo-sam2-joint/` beneath the continuation evidence directory records:

- `accepted-source/`, `accepted-source-identity.json`, `runtime/` and
  `runtime-identity.json`: the candidate before subsequent class-dialog changes.
- `published-selected-{cpu,cuda,vulkan}/report.json`: all six F16/Q8_0 bus,
  bus-only-filter and empty scenarios pass the full selected published-asset
  gate, with two process attempts, a warmup and two measured inferences per
  attempt. Preflight verifies both YOLO and both SAM2 published files. The
  initial unrestricted preflight failure is retained in `published-cpu/`:
  24 unrelated uncached YOLO F32 files were unavailable. The successful selected
  gate uses explicit model/scenario selection, not `--allow-incomplete`.
- `gui-tests.json`: both real loaded-plugin windows pass all three output modes,
  preservation and saved-document checks for both published quantizations,
  three repetitions per Qt major. The two registered composition CTest entries
  and all 42 non-model targets also pass three consecutive runs per major in
  `registered-qt-tests.json` and the accompanying raw JUnit/log files.
- `gui-original-truth/tests.json`: all 36 saved output-mode documents exactly
  match the original shape conversion's ordered points and labels from the same
  native masks. Original ONNX numeric mask checks run separately on the exact
  lossless Qt-decoded input. This separates geometry conversion from numeric
  mask acceptance; it does not infer either from the other.
- `worker-geometry-tests.json`: both Qt worker implementations match the original
  conversion for all three modes and both quantizations. These earlier worker
  rows use explicitly recorded local corrected SAM files; the later window and
  published gate receipts above use the unchanged published files.
- `runner-tests.xml`, `plugin-boundaries.log` and `whitespace.log`: the existing
  validation-runner suite, strict plugin boundary and whitespace checks pass.

GPU telemetry includes an unrelated user's compute context. These runs establish
numeric and repeatability evidence only; no controlled performance improvement
is claimed. The refreshed inventory declares 167 of 204 configurations matched
by source-asset roles, with 37 still unmatched or partial/service-only. That
structural declaration count is not runtime qualification. Full original-model,
quantization/backend, complete GUI and installed three-platform delivery
acceptance remains open.


### Local YOLO class selection and model-reset ownership — 2026-12-08

The next candidate replaces the local YOLO detection/segmentation free-text
class list with the existing source-matched searchable checkbox dialog. AICore
reads `yolo.class_names` from the exact selected GGUF header through a public
synchronous callback without creating a backend or loading tensors. The plugin
copies the borrowed UTF-8 names; neither a second class table nor a UI-held
inference context is introduced. Changing the selected family resets its class
selection at `refreshQuantizations`, matching the original model construction.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/local-classes-filter/`:

- `source-identity.json` and `source/` freeze this candidate independently of
  subsequent changes. Both Qt-major library/plugin/probe identities are saved.
- `tests.json` retains two reproduced pre-fix failures: the previous free-text
  dialog and a preceding candidate that retained a filter across model reload.
  The corrected real-model flows pass three repetitions per Qt major for both
  selected source YOLO models. Search trims whitespace, ignores case, and toggles
  only visible rows; cancellation and reopening retain committed values.
- `vocabulary-tests.json` compares actual 80- and 10-class GGUF vocabularies,
  including their order, against the frozen YAML configurations through Unicode
  paths. The hermetic public C-ABI contract also passes on both Qt majors.
- `visual-tests.json` records six exact component comparisons: light/dark themes
  and default/search/toggled states. All have zero differing RGBA pixels and
  identical geometry/font/style metadata against the unchanged source dialog
  on the same Qt runtime. This is component evidence, not whole-window or
  cross-platform visual acceptance.
- `numeric-tests.json` and `published-selected-{cpu,cuda,vulkan}/report.json`
  retain successful current-library original YOLO/SAM2 composition checks for
  all six selected published scenarios on each backend. These are numeric and
  repeatability checks; no controlled performance claim is made.
- `final-qt-tests.json` and raw JUnit/logs retain all 42 non-model tests and three
  registered composed-model workflows passing three consecutive runs per Qt
  major, followed by three real official-server client/plugin runs per major.
  No skipped case is counted as a pass. Strict plugin boundaries and whitespace
  checks also pass.

This receipt does not qualify DFine/RF-DETR class filtering, the complete model
picker, all original assets, or installed Windows/macOS delivery. Those remain
separate acceptance work; later candidates must retain their own identities.


### DFine and RF-DETR class selection — 2026-12-08

The next candidate extends the source-matched class dialog to DFine detection,
segmentation and oriented-box tasks and to RF-DETR detection/segmentation.
Public metadata-only queries share the existing AICore C-ABI helper. Original
checkpoint class IDs are retained, including RF-DETR's empty sparse slots; the
plugin omits empty rows from the selectable names. RF-DETR filters its typed
results after the original global top-k, preserving source order and scores.
All DFine executor tasks now expose their upstream-declared Replace toggle.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/detr-classes-filter/`:

- `tests.json` retains two actual pre-fix failures and the four selected
  real-model class workflows passing three runs on each Qt major. The selected
  files are `dfine_s_obj2coco.gguf`, `dfine_seg_n_coco.gguf`,
  `rfdetr-nano-xanylabeling-f32.gguf`, and
  `rfdetr-seg-preview-xanylabeling-f32.gguf`. Bus, person, absent airplane and
  cleared selections preserve the exact ordered matching shapes, scores and
  coordinates on a reused context. Source/model/input and binary identities
  accompany the sidecars. Earlier harness failures are retained separately.
- `vocabulary-tests.json` compares all four actual GGUF vocabularies against
  the frozen upstream YAMLs through Unicode paths. The DFine models have 80
  slots. Both RF-DETR models retain 91 original slots with 80 nonempty names;
  original empty IDs are 0, 12, 26, 29, 30, 45, 66, 68, 69, 71 and 83.
  `c-abi-tests.json` retains pure C11 compile/link/run checks on both builds.
- `visual-tests.json` and `visual/` retain 24 exact light/dark component
  comparisons across all four models and default/search/toggled states. RGBA
  pixels and geometry/font/style metadata match the unchanged frozen dialog
  on the same Qt runtime. This does not qualify the complete model picker or
  whole-window/cross-platform rendering.
- `published-selected-{cpu,cuda,vulkan}/report.json` each reports PASS for
  all 11 selected original-reference scenarios, with two process attempts per
  row and complete selected asset/input coverage. `reference-runtime-identity.json`
  verifies the pinned original-reference runtime. The actual current AICore
  library matches the frozen numeric runtime byte-for-byte. These selected
  gates do not qualify every other model or quantization and make no controlled
  performance claim.
- `final-qt-tests.json` retains the eight AICore contract tests, eight existing
  RT-DETRv2/DEIM detector workflows, DFine segmentation, 42 non-model plugin
  tests, three composed-model workflows and three actual official-server
  client/plugin runs per Qt major. CTest paths run three consecutive iterations;
  no skipped case counts as a pass. Strict plugin boundaries and whitespace
  checks pass.
- The initial expanded gate found a stale Qt6 mirror assertion from before the
  RF-DETR model publication and an unbuilt catalog test. The mirror was updated
  from the already-correct repository test and the missing target was built.
  A separate DFine model-transition assertion incorrectly expected preservation
  to reset. `source-preserve-evidence.json` executes unchanged upstream
  model-load/state handlers for both selections and both model types; the
  corrected assertion verifies the retained user selection and button text.
  Initial failures, source snapshots, commands and reruns remain available.

Complete DFine/RF-DETR model/quantization coverage, oriented-box inference,
the full picker and three-platform installed delivery remain unaccepted by
this receipt. The following automation candidate has separate source and
binary identities; these GUI/numeric receipts do not imply automation parity.

### Detector automation and source segmentation contours — 2026-12-08

`ANYLABEL_INFER` now exposes repeatable `FILTER_CLASSES` through its real HELP
schema and accepts per-image `filter_classes` arrays through `PROMPT_FILE`.
An absent field inherits the global selection, an empty array clears it, and
non-array or non-string values fail the affected input without changing the
next input's selection. CLI, MCP and GUI RPC consume the existing schema and
worker; no second inference or option implementation was added.

Independent CLI processes exposed a contour ownership error outside the
preceding reused-context checks. DFine/RF-DETR called the generic largest-contour
helper, whose hash-seeded start edge changes open-chain simplification. Equal
raw masks could therefore yield different polygon vertices between processes.
The caller now uses the existing `refinedMaskPolygon` owner of frozen upstream
`masks2segments` semantics, including closed approximation, contour selection,
and repeated origin. Generic contours used by other consumers were not changed.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/batch-classes-filter/`:

- `test-attempt-2/nondeterminism-evidence.json` and `source-red-proof.json`
  retain the actual earlier candidate, commands, binaries, five unchanged-mask
  pairs with different polygon vertices, and all five old polygons failing
  comparison with the unchanged source contour function. The corrected
  `tests/test_run_path.cpp` also requires explicit source contour closure in
  real DFine and RF-DETR segmentation workflows.
- `cli-tests.json` and `cli-commands.json` retain 25 real installed-harness
  requests over six CPU models: YOLOv8s detection/segmentation, DFine-S
  detection, DFine-N segmentation, RF-DETR Nano detection and Seg-Preview.
  Repeated selections, per-image overrides, clearing, absent classes,
  inheritance, four malformed fields and recovery pass. Matching ordered
  shapes and mask files are identical to each model's unfiltered baseline.
- `qt6-native-tests.json` retains the same 25 schema-derived requests on the
  actual Qt6 plugin through the existing native command host. The Qt6 tree has
  no application executable; this is plugin-command evidence, not installed
  Qt6 application delivery.
- `mcp-tests.json` retains real MCP stdio initialize/tool/schema calls and
  actual DFine detection/RF-DETR segmentation batches. `rpc-tests.json`
  exercises those models and strict malformed-input recovery through the
  installed RPC client and an isolated actual ACloudViewer process. Its scene
  remains unchanged. `rpc-binary-identity.json` identifies the reused host
  executable and newly built plugin; no whole-host rebuild or installation is
  implied. Only the owned acceptance process was stopped.
- `source-contour-tests.json` compares all 88 exported DFine/RF-DETR shapes
  from both Qt majors point-for-point against unchanged frozen source
  `masks2segments` on their actual masks. Each Qt contour implementation also
  passes 100 real padded-mask fixtures spanning five fineness values.
- `original-model-tests.json`, `original-model-observations.json` and
  `original-model-identity.json` independently execute the original pinned
  ONNX models and unchanged source preprocess/postprocess on the exact
  automation input. All 88 shapes retain ordered counts/classes, mask IoU
  1.0 and maximum score error 0.000000536442. The existing task gates are mask
  IoU >=0.99 and score error <=0.005; every observed polygon also matches the
  original source points exactly. Original outputs are retained as NPZ files.
  All 328 files of the pinned ONNX Runtime 1.32.0 identity were verified before
  execution. This receipt covers these two original segmentation models only.
- `contour-qt-tests.json` and raw JUnit/logs retain all 42 non-model tests and
  five actual detector GUI workflows passing three consecutive iterations on
  each Qt major under XCB/Xvfb. `contour-build-tests.json` identifies both
  successful target rebuilds. Strict plugin boundaries and whitespace checks
  pass in `static-tests.json`; source, patch and binary identities accompany
  the observations.

The AICore runtime is unchanged from the preceding selected CPU/CUDA/Vulkan
numeric receipt. This candidate makes no performance claim and does not
qualify all original models, other generic-contour consumers, service workflows,
the complete model picker or three-platform installed delivery.

### Contour fineness and oriented detector automation — 2026-12-08

`ANYLABEL_INFER` exposes `MASK_EPSILON` through its existing HELP schema and
per-image `mask_epsilon` through `PROMPT_FILE`. Both require numeric values in
[0.0001,0.01]; an absent per-image value inherits the global value. Invalid
per-image values fail only that item when continuation is requested. The native
`dfine-obb` task projects the existing public oriented-model query. Default
DFine/RF-DETR selection now matches the requested detection, segmentation or
oriented role instead of silently choosing the first catalog row.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/batch-fineness-oriented/`:

- `red-proof.json` retains the actual previous installed CLI rejecting the
  new fineness option and oriented task. `build-tests.json`, source/patch and
  binary identities identify successful plugin rebuilds on both Qt majors.
- `cli-tests.json` retains eight groups over 29 actual installed-harness
  requests: two segmentation models, two original RiO models, role-correct
  default selection, class filtering, threshold-empty output, five fineness
  choices, inheritance and eight strict per-image errors with recovery. Seven
  malformed global values fail before attempting model preparation.
- `fineness-observations.json` compares 90 segmentation shapes to unchanged
  frozen source `masks2segments` on their actual masks. Fineness changes the
  expected contour vertices without changing other result fields or masks.
  The earlier independent original-model receipt remains scoped to these two
  unchanged segmentation models and runtime identities.
- `qt6-native-tests.json` retains the same 29 schema-derived requests on the
  actual Qt6 plugin command host. Across 1,590 compared shapes, maximum score
  difference is 0.000000178814, oriented corner difference is zero and angle
  difference is below 0.000000000001 radians. The existing task gates apply.
  There is no Qt6 app executable in this tree; this is not installed delivery.
- Initial harness failures remain in the attempt logs: LIST_MODELS is nested
  under the CLI manifest; automatically temporary result manifests cannot be
  read after MCP returns; cross-Qt floating point scores require the existing
  numeric tolerance. `png-encoding-observations.json` retains all 90 identical
  decoded RGBA masks. `png-encoding-chunks.json` proves identical IHDR and IDAT
  data in the inspected pair; Qt5/Qt6 differ only in PNG pHYs metadata (3937
  versus 3780 pixels/metre). No image assertion or production gate was weakened.
- `qt-tests.json` retains the three existing native batch/schema tests and
  two actual oriented GUI workflows, each repeated three times on both Qt
  majors with XCB/Xvfb. `static-tests.json` passes strict plugin boundaries and
  whitespace checks.
- `published-selected-{cpu,cuda,vulkan}/report.json` each passes all ten
  selected canonical original-reference scenarios, with two process attempts
  per row. `source-rotation-tests.json` independently runs both pinned original
  ONNX models and unchanged source preprocessing/postprocessing on the exact
  automation input. Both Qt exports preserve ordered classes and corners;
  maximum score error is 0.00000435114, corner error 0.000357083 pixels and
  angle error 0.00000804052 radians, within unchanged task gates. Raw NPZ
  results, source/model/input identities and the verified ONNX Runtime 1.32.0
  file identity are retained. This does not qualify other RiO variants.
- `service-tests.json` retains six passing actual MCP stdio and isolated GUI
  JSON-RPC groups covering both segmentation models and oriented class
  filtering. Each service exercises per-image fineness, strict errors and
  recovery. RPC leaves the scene unchanged and records the reused host and
  new plugin identities; only the owned acceptance process was stopped.

GPU measurements were not isolated from foreign compute contexts. No timing
or controlled performance claim is made. These selected receipts do not
qualify complete catalog/default-parameter parity, all model quantizations,
the complete model picker or three-platform installed delivery.

### Model-owned automation confidence defaults — 2026-12-08

Omitted `CONFIDENCE` now reads the selected DFine, RF-DETR, YOLO or face model's
existing public catalog value. Grounding and YOLO/SAM2 pipeline defaults keep
their existing owners. Explicit values still override defaults; an uncatalogued
model retains the existing 0.5 fallback. HELP leaves this option's fixed default
empty and describes the selected model/pipeline behavior.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/batch-confidence-defaults/`:

- The prior candidate's real D-FINE-S CLI output has seven objects when the
  option is omitted, versus eight with the unchanged source YAML's 0.4. The
  retained initial harness assumption that every input must expose a count
  difference was incorrect: the selected YOLO and RiO inputs do not distinguish
  those thresholds. Both observations and the failed assumption are retained.
- `after-tests.json` passes seven actual installed CLI model groups, each with
  omitted, explicit frozen-source default and explicit 0.8 override requests.
  Ordered geometry, classes, scores and decoded masks match exactly within
  each Qt5 run; the higher threshold keeps the exact expected subset.
- `qt6-native-tests.json` passes the same 21 schema-derived requests on the
  actual Qt6 plugin host, retaining ordered geometry/masks and existing task
  numeric gates against the Qt5 results. The seven selected models span YOLO
  detection/segmentation, D-FINE detection/segmentation, RiO oriented detection,
  and RF-DETR detection/segmentation. This is not Qt6 app delivery.
- `service-tests.json` passes eight real MCP stdio and isolated GUI JSON-RPC
  groups over YOLO, D-FINE, RiO and RF-DETR. Omitted defaults and both explicit
  choices match the installed CLI outputs; the RPC scene remains unchanged.
  Host/plugin/runtime identities and raw request/response artifacts are kept.
- `contour-qt-tests.json` retains all 42 non-model plugin tests passing three
  consecutive iterations on both Qt majors with XCB/Xvfb. `build-tests.json`
  and `static-tests.json` retain both successful plugin builds, strict public
  plugin boundaries and whitespace checks. No AICore algorithm or runtime
  binary changed; no performance claim is made.

This selected receipt does not qualify all model defaults, every model or
quantization, complete GUI layout, live external API services or three-platform
installed delivery. Those acceptance requirements remain open.

### Model-owned automation NMS defaults — 2026-12-08

The native batch command now reads YOLO's public catalog IoU recommendation
and preserves DFine's GGUF-owned threshold through its existing public API.
The composition catalog retains the YOLO/SAM2 default; explicit values win.
No inference algorithm, AICore ABI or runtime binary changed.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/batch-iou-defaults/`:

- `before-tests.json` reproduces the wrong omitted 0.7 threshold on all five
  selected models with explicit confidence 0.01. Frozen source YAML uses
  0.45. YOLOv8s, YOLOv5m, DAMO-YOLO-T, YOLOX-S and YOLO-NAS-S respectively
  return 37/50/1538/28/963 boxes before, versus 26/26/547/19/396 at 0.45.
  The earlier default-confidence input did not expose different detections;
  that failed harness assumption and its observations remain retained.
- `after-tests.json` passes 15 actual installed-harness requests. Omitted IoU
  exactly matches each source-default request; explicit 0.7 exactly preserves
  that model's prior omitted output, including ordered shapes and scores.
- `qt6-native-tests.json` passes the same 15 schema-derived requests on the
  actual Qt6 plugin command host. `service-tests.json` passes five real MCP
  stdio groups and five isolated GUI JSON-RPC groups, each with all three
  choices. Outputs match the installed CLI and the RPC scene stays unchanged.
  The host executable is reused; these are not Qt6 app or installed-platform
  delivery receipts.
- `published-selected-{cpu,cuda,vulkan}/report.json` each passes all 28
  selected canonical original-reference scenarios, two fresh processes per
  row. Published model, original checkpoint, decoded input, source and runtime
  identities are retained. The unchanged inference runtime is frozen separately
  from the plugin build; GPU contexts were shared with foreign workloads and
  no controlled performance claim is made.
- `original-output-tests.json` independently binds both Qt majors' actual
  omitted outputs to those original-model probes for all five models. Every
  box/class matches within the existing task gates. YOLO-NAS low-score ties
  exchange rank; the retained initial ordered-reference assertion failed.
  The final comparison uses the owning probe's existing same-class IoU
  correspondence and preserves per-box score and coordinate limits. It does
  not alter production order or relax the canonical gate.
- `build-tests.json` records successful Qt5/Qt6 plugin builds;
  `static-tests.json` records strict public plugin boundaries and whitespace.
  Current binary/source identities, raw commands and all attempts are retained.

`contour-qt-tests.json` additionally records all 42 non-model plugin tests
passing three consecutive iterations under XCB/Xvfb on both Qt majors using
this IoU candidate. No test was skipped or weakened.

Full model/default, GUI, service and three-platform delivery acceptance remains
open; these selected receipts do not establish complete upstream parity.

### Reject unresolved local asset roles in inventory — 2026-12-08

`upstream_inventory.py` no longer labels a dependency set complete while its
source row still has unverified local asset roles. The existing inventory test
now reproduces a detector/recognizer binding with an unresolved dictionary and
requires a partial declaration. Checkpoint alias tests isolate their own role
instead of relying on that false completeness. No inference consumer is inferred.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/inventory-local-roles/`.
The red run demonstrates the previous false complete declaration; the corrected
suite passes 33 tests and 18 subtests. The full pinned 204-configuration receipt
now has 164 dependency declarations and 40 unmatched declarations, including
three PPOCRv6 rows whose bundled dictionaries require asset-binding evidence.
The source dictionaries already have separate numerical probe arguments and
hashes; those do not silently become manifest asset bindings. All 204 inference
consumers remain unqualified by this structural inventory. The actual joint
YOLO/SAM2 scenario remains declared; changing the lexicographically first
matching scenario is not new workflow evidence. Overall status stays PARTIAL.

### Model-owned output selector order and defaults — 2026-12-08

`AnnotationWindow::refreshQuantizations()` now owns the output selector's
contents and default alongside the selected model. Constructor-time lists that
gave SAM the wrong order are removed. Existing model capability and visibility
rules remain in that owner; switching through Remote Server restores SAM's
source default and order. The existing plugin test exercises these transitions.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/output-mode-order/`:

- The retained red attempt demonstrates the old SAM order. `source-tests.json`
  passes 22 native selections, 11 on each Qt major, against the unchanged
  pinned source metadata and selection handler. The earlier stale-binary red
  attempt did not reproduce the defect and remains recorded separately.
- `visual-light-tests.json` and `visual-dark-tests.json` each pass nine visible
  control comparisons against source-rendered controls using the same Qt6,
  font and palette. Decoded RGBA pixels match exactly. Hidden controls are
  checked structurally, not represented as visual comparisons. These receipts
  cover the output controls, not the complete annotation window.
- `workflow-tests.json` passes 42 real plugin workflow runs: seven workflows
  repeated three times on each Qt major. They include negative SAM prompts,
  SAM automatic masks, D-FINE segmentation, Grounding/SAM, Grounding/SAM-HQ,
  and joint YOLO/SAM2 F16 and Q8. Existing result/geometry assertions are
  unchanged. The initial parallel attempt's external SIGTERM is retained;
  the final resumed workflows run serially within each Qt tree.
- `contour-qt-tests.json` records all 42 non-model plugin tests passing three
  consecutive iterations on both Qt majors with XCB/Xvfb. Successful builds,
  source snapshots and binary identities are retained. The
  `completed-qt5-binary-identity.json` and `completed-qt6-binary-identity.json`
  receipts freeze the libraries used by the completed workflows before later
  catalog/search builds; later library hashes are not substituted for them.

These selected controls and workflows pass. Original model binding, complete
layout, every model/quantization/backend and installed-platform delivery remain
separate open requirements. No performance claim is made.

### Annotation model search matching — 2026-12-08

The model browser now reuses the existing SequenceMatcher-compatible helper
with the annotation source's `0.7` threshold, matching family and display name
separately. The old concatenated task/family/name substring search and trimmed
query are removed. Chat retains the helper's existing `0.4` default. No second
model catalog or similarity implementation was added.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/model-search-matching/`:

- `red.xml` and its log reproduce the prior real-plugin fuzzy-search failure.
  The existing plugin regression now covers a transposition, case folding,
  a below-threshold query and a whitespace query before continuing its model
  selection, favorite, cache, import and service assertions.
- `after-qt5-source-tests.json` and `after-qt6-source-tests.json` each pass
  all 16 queries over 562 actual native rows, including parent visibility.
  The independent comparison executes the pinned annotation dropdown's
  unchanged `filter_models()` against real PyQt6 widgets, using the native
  catalog's name/display pairs. Duplicate filenames are isolated in batches
  without renaming. This verifies matching semantics, not original preset
  bindings, provider groups or the complete popup layout.
- `qt5-tests.xml` and `qt6-tests.xml` retain native plugin and Chat tests
  passing three consecutive iterations per Qt major with XCB/Xvfb. Successful
  builds, strict public plugin boundaries, source snapshots and runtime hashes
  are retained. The extra Qt6 capture initially failed because its external
  observer executable was absent; `missing-observer-attempt/` preserves that
  failure. Recompiling the observer and resuming the remaining checks passed
  without changing the production candidate or rerunning passed checks.

The host still uses a task/family tree dialog; the reference uses a provider
popup with per-row hover actions. Complete browser/window layout, original
configuration bindings and installed-platform delivery remain open.

### PPOCRv6 dictionary identity and shared preparation — 2026-12-08

The existing inventory recognizes PPOCRv6's two packaged dictionary basenames
as immutable assets of revision `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
Custom, absolute and traversal paths remain unresolved. A complete dependency
declaration now requires the dictionary URL, digest and consumed manifest input;
an asset entry without a consumer does not establish a binding. All inference
consumer acceptance remains separate from this structural declaration.

The two files now belong to the existing shared sample-asset catalog. Source
pipeline rows use those cache paths instead of a developer checkout. The
existing OCR reference runner verifies each selected dictionary against its
owning conversion recipe before inference and records its identity in page
and dataset reports. This also verifies the existing dictionaries of the other
affected source presets; it does not replace embedded GGUF vocabularies.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/ocr-dictionary-binding/`:

- `verified-assets.json` binds downloaded bytes to the frozen Git contents.
  The tiny dictionary is 27,156 bytes with SHA-256
  `c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd`;
  the full dictionary is 74,947 bytes with SHA-256
  `b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d`.
- The inventory suite passes 35 tests and 24 subtests. Wrong pins, mutable
  revisions, unused inputs and unsupported local paths remain rejected. The
  full pinned inventory now has 167 dependency declarations and 37 unmatched
  declarations; all 204 inference consumers remain unqualified. The prior
  164/40 receipt remains historical evidence of the earlier declaration set.
- `cache-tests.json` passes shared cold download, offline warm reuse, corrupt
  offline rejection and repair. `native-qt5-tests.json` and
  `native-qt6-tests.json` each pass six actual public-ABI checks: metadata,
  cold preparation and offline warm preparation for both files. Cache files,
  proxy isolation, commands and exact loaded runtime hashes are retained.
- `rejection-tests.json` passes wrong/corrupt dictionary rejection before
  reference inference. `embedded-tests.json` verifies exact embedded identity
  and ordered tokens for eight supported GGUF recognizers; the retired tiny
  Q8 artifact is excluded explicitly, not counted as accepted.
- The validation-runner suite passes 234 tests and 5,741 subtests.
  `qt5-current-contracts.xml` and `qt6-current-contracts.xml` pass asset,
  inventory and runner CTests on both Qt majors. The initial Qt6 inventory
  attempt failed because PyYAML was absent; that receipt and the subsequent
  installation of the container's `python3-yaml` package are retained.

The selected CPU/CUDA/Vulkan source-pipeline numerical revalidation is still
running against a separately frozen runtime and is not accepted by this asset
receipt. Full OCR model/quantization coverage, original configuration workflows
and installed-platform delivery remain open. Foreign sample-catalog edits are
preserved; these checks qualify the two dictionary entries, not that entire
concurrently changing catalog. No performance claim is made.

### Four original training heads and real parameter updates — 2026-12-08

The existing opt-in real-training dialog probe now accepts a task argument and
selects the actual Classify, Segment, Pose or OBB control. Production training
and inference owners remain unchanged. The native dataset owner prepared eight
annotated images per task, with six training and two validation images, using
two classes and 17 three-component pose keypoints. The actual generated split
and file identities are retained; the two Qt splits are not assumed identical.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/training-heads/`:

- `qt5-gui-tests.json` and `qt6-gui-tests.json` each pass twelve real loaded-plugin
  runs: four tasks, three fresh trainings each, followed by the normal
  TorchScript export dialog and normal child-process termination. They retain
  the original `yolo11s-{cls,seg,pose,obb}.pt` identities, settings, checkpoints,
  exports, logs and UI captures. Native dataset checks and both Qt majors'
  focused training-dialog/dataset CTests pass, with three consecutive native
  iterations. These receipts refer to their recorded candidate binaries;
  later search UI rebuilds do not replace those identities.
- `qt5-training-update-tests.json` and `qt6-training-update-tests.json` verify
  changed shared named parameters for all 24 trained checkpoints at stored
  FP16 precision. New class-head shapes are excluded. The checks include
  changed backbone parameters, not only newly initialized class heads.
  `optimizer-update-tests.json` also passes all 48 retained epoch checkpoints:
  every first epoch has one EMA/optimizer update, every second epoch has two,
  and SGD momentum buffers are nonzero.
- `qt5-numeric-tests.json` and `qt6-numeric-tests.json` each pass 120 independent
  comparisons against unfused evaluation of the corresponding original
  PyTorch checkpoint, over eight normal/empty/edge/aspect-ratio images and
  all three repeats. Classification probabilities, boxes/scores, all mask
  coefficients and prototypes, keypoints and angles retain their exact
  expected shapes. Maximum absolute errors are 0.000499725341796875 and
  0.000759124755859375 respectively, below the unchanged 0.001 limit.
  `qt6-native-runtime-numeric-tests.json` passes the same 120 comparisons in
  the actual Qt6 training/export Python environment, with the same maximum.
- Python/native-library/source identities are in `qt5-python-identity.json`
  and `qt6-current-python-identity.json`; both use CPU Torch 2.6.0 and
  Ultralytics 8.4.135. Commands, input bytes and decoded tensors, original
  head source, checkpoint/export hashes and per-output errors are retained.
- `qt5-default-warmup-attempt/` preserves the earlier completed two-epoch
  runs whose shared parameters did not change: the sole warmup update had
  zero learning rate. `zero-optimizer-step-attempt/` preserves the subsequent
  zero-warmup, batch-two runs, which never reached the trainer's nominal
  accumulation threshold. Neither attempt qualifies as actual learning.
  The accepted toy fixture explicitly uses batch 64, SGD and zero warmup;
  it changes neither production defaults nor the reference trainer.
- Missing dataset-path, Python-environment and model-file attempts remain
  recorded separately. Qt6 uses a repaired isolated external Python runtime
  and recopied, hash-verified original weights. File-disappearance observations
  do not establish a cause; the later training and numerical receipts bind
  the files actually consumed, without attributing the earlier disappearance
  to the plugin or another process.

This closes the selected four-head CPU training/TorchScript workflow and
numerical export checks. It is not a training-quality benchmark, equality
between independently shuffled training runs, acceptance of other export
formats or devices, a complete training preset matrix, or installed-platform
delivery. The inherited Paddle logging-environment failure remains open in
its owning section. No performance claim is made.

### Annotation search empty state and filtered actions — 2026-12-08

The existing model browser now hides its empty tree and shows the source's
`No models found.` message when filtering has no results. Clearing the query
restores the rows and selection actions. Selecting, importing or removing a
model cannot act on a current row hidden by the filter. No second catalog,
fallback selection or new browser implementation was added.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/model-search-empty/`:

- `red-qt5.log` reproduces the prior loaded-plugin failure: the existing model,
  fuzzy search and cache checks pass while the empty-state check fails.
  The extended existing plugin regression checks message visibility, hidden
  tree, disabled selection/import and recovery after clearing the query.
- `qt5-current-tests.xml` and `qt6-current-tests.xml` pass native plugin and
  Chat checks three consecutive times per Qt major after the final rebuild.
  Build logs, source snapshots and before/current binary identities are
  retained separately from the earlier training candidate.
- `qt{5,6}-{light,dark}/source-tests.json` each pass text/alignment, recovery
  and exact RGBA comparison of the message control. The reference executes
  the frozen annotation dropdown's unchanged `filter_models()` and original
  theme stylesheet at the actual native control size, font and palette.
  Qt5 uses its matching PyQt5/native runtime; Qt6 uses its matching PyQt6
  runtime. The final control comparisons have zero differing pixels and
  introduce no font or geometry tolerance.
- `cross-qt-font-attempt/` preserves the failed comparison of Qt5 text with
  Qt6 rendering. It is superseded by matching-runtime evidence, not a relaxed
  threshold. `dark-theme-before-fix/` preserves the discovered dark-text
  mismatch: reading the newly constructed dialog palette preceded stylesheet
  polish. The fix reads the already initialized workspace palette. The
  source comparison also applies the original application theme stylesheet,
  preserving its transparent label background. A visual capture that overlapped
  owner rebuilding remains unqualified in `overlapped-visual-attempt/`; final
  captures run after both builds finish.

This qualifies the empty-state behavior and its control rendering. The complete
task/family tree still differs from the original provider popup and hover
actions; full picker layout, original configuration bindings and installed
platforms remain open. No performance claim is made.

### Chat model empty-state theme ownership — 2026-12-08

The existing Chat model popup now takes its empty-message theme from its
initialized parent panel. Reading the newly constructed popup's palette before
stylesheet polish selected light text tokens in a dark workspace. The existing
Chat regression now checks the actual dark text color and row recovery after
clearing an unmatched query.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/chat-model-empty/`:

- `red-qt5.log` reproduces the dark empty-message failure against the earlier
  loaded plugin. Source snapshots and binary identities distinguish that
  candidate from the corrected plugin.
- `qt5-current-tests.xml` and `qt6-current-tests.xml` pass the native plugin and
  Chat workflows three consecutive times per Qt major after both builds finish.
- `qt{5,6}/{light,dark}/source-tests.json` each pass text/alignment, exact RGBA
  and query-clear recovery. The reference executes the frozen Chat dropdown's
  unchanged filter handler and popup stylesheet at the native control's size,
  font and palette. Each displayed-region comparison has zero differing pixels
  using the matching Qt runtime; no font or geometry tolerance is added.
- `isolated-label-attempt/` retains the failed comparison of a transparent
  standalone native label with an opaque reference label. The accepted check
  captures the label's actual region within the popup and applies the original
  popup stylesheet on the reference side. A separate repeated-capture failure
  from an already populated evidence directory is preserved in
  `reused-evidence-directory-attempt/`; fresh directories pass.

This qualifies the selected Chat empty-message behavior and displayed region.
It does not establish complete model-browser geometry, original configuration
bindings, live external services or installed-platform delivery. No performance
claim is made.


### Current dual-Qt native PDF runtime acceptance — 2026-12-08

The earlier Qt5 syntax-only limitation is superseded for this selected Linux
runtime by actual Qt 5.15.2 PDF execution. QtPdf alone was built from the official
QtWebEngine 5.15.2 source archive, checked against its published SHA-256, and
staged into an isolated prefix. The existing `/opt/qt515` installation was not
modified. Qt6 uses the matching 6.4.2 distro component. Both current plugin
builds enable the existing `QANYLABELING_HAS_QTPDF` branch; no second renderer,
product-specific Qt installation or new PDF implementation was added.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/qt5-pdf-runtime/`:

- `plugin-build-tests.json` records successful current-plugin and document-test
  builds on both Qt majors. Before/current binary hashes, component source and
  installed-file hashes, build commands and raw logs are retained. All compiled
  plugin files in the Qt6 source copy match the root candidate; the recorded
  differences are three documentation files. The complete applications were
  not rebuilt or qualified as installed deliverables.
- `native-tests.json` and per-major native CTest XML pass loaded-plugin, Chat
  and document checks three consecutive times on each major under Xvfb/xcb,
  with capabilities enabled and no skips. The PDF-enabled document path checks
  uncached ordered remote submission, forced stale-cache refresh, preview,
  navigation/reopen, warm-cache reuse without its original PDF, and preservation
  of prior pages when a forced refresh has no readable source. The HTTP server
  in these checks is a protocol fixture, not real Paddle inference.
- `plugin-execution-tests.json` passes three actual dynamic-plugin GUI processes
  per Qt major. Each opens the existing PPOCR action, imports the PDF through
  its actual file/confirmation/settings dialogs, checks first/second page sizes
  and reopens the window. Screenshots and actual loaded-library maps are saved
  per process. Empty API settings are cancelled; no live service is inferred.
- `qt{5,6}/artifacts/remote-pipeline-upstream-comparison.json` both pass all five
  original-method comparisons. The vector PDF SHA-256 is
  `ed6a626c50f7c024a37aae935d44d7d0a1715894bf4363ae3b50c7589bb9d7ce`.
  Its pages are 20x26 and 28x30 pixels after the original two-times rounding.
  Each page has zero differing RGBA pixels against the frozen original
  `PPOCRDataManager.ensure_pdf_pages()` running with Qt 6.9.2. No pixel, font
  or geometry tolerance was added.
- Failed source-reference startups remain in
  `reference-missing-cursor-attempt/` and
  `reference-foreign-qt-plugin-attempt/`. Debug loading identifies an inherited
  ParaView plugin path loading another Qt private ABI. The accepted reference
  process explicitly selects its own PyQt6 plugin directory and isolated xcb
  dependency; product code and global environment were not changed. Earlier
  external observer compilation/modal-driving failures remain separately
  recorded and do not count as successful GUI receipts.

This closes the selected uncached/cache-refresh/navigation PDF workflow on
these two Linux Qt runtimes. Complex/large PDF responsiveness, actual Paddle
service output, optional-component packaging, fresh complete applications and
Linux/Windows/macOS installed delivery remain open. No performance claim is
made, and this fixture does not establish arbitrary-document pixel parity.


### Complete Chat popup capture for the selected model fixture — 2026-12-08

The existing popup owner now uses the frozen source's 32px search inset and
16px search label, 24px provider header/badge, vertically aligned row controls,
separator surface and bottom-positioned empty-result message. Its toolbar
icons share the already existing workspace rasterizer, moved into the existing
Chat style owner. Non-toolbar `vision` and `star-black` SVGs use the source's
direct icon fallback. No second model catalog or widget framework was added.

Evidence is under
`/tmp/opencode/genui-storage/6b127341-d496-48d3-adc3-1eafc44101f8/alignment-implementation/chat-model-popup/`:

- `baseline-qt5/light/source-tests.json` records 5,766 differing pixels for the
  original full-popup capture. `first-candidate/`, `second-candidate/` and their
  native/source images preserve the subsequent failed comparisons. Geometry,
  icon rendering, empty-message placement and inherited child backgrounds are
  corrected at their existing owners; pixel tolerances were not relaxed.
- `qualified-visual-tests.json` passes six real-plugin Chat workflows and 48
  complete-popup comparisons: two Qt runtimes, two themes, four states and
  three fresh native processes. Every compared RGBA image has zero differing
  pixels. Default, case/fuzzy-filtered, no-match and first-favorite-hover states
  use the same selected/favorite/vision `vision-test` fixture. The reference
  executes the unchanged frozen dropdown classes, theme and resource payload.
- `qt{5,6}-current-tests.xml` pass plugin, Chat, configuration, PPOCR document
  and point-cloud UI gates three consecutive times per major under Xvfb/xcb.
  These gates run after completed builds with PDF enabled. Before/current
  runtime hashes and source-copy identities distinguish each candidate.
- `static-tests.json` passes strict public AICore plugin boundaries and diff
  whitespace checks. The existing workspace icon method now delegates to its
  former implementation in the shared style file; its rendering behavior is
  preserved for the other consumers.
- Comparator setup attempts are retained. Restoring only palette colors made
  Qt5 placeholder text differ; preserving its native palette resolve mask
  restores the actual inheritance behavior. The PyQt6 6.4 observer also needed
  its diagnostic palette loop to use the recorded role count instead of
  converting a scoped enum with `int()`. Neither observer issue
  required a product workaround. `reference-enum-attempt-tests.json` retains the
  failed reference starts, and corrected references reuse the same native
  captures. The Qt6 binding omits resolve-mask setters; its effective copied
  palette produces exact images for these states.

This qualifies the complete visible popup for this selected single-model
fixture on these two Linux runtimes. Multiple-model/provider filtering, large
catalog scrolling, model asset bindings, external service inference, the
separate annotation browser and installed-platform delivery remain open.
No performance claim is made.


### Five-model Chat favorites and Custom provider — 2026-12-08

The existing popup filter now follows the frozen source's provider-row mapping:
favorite duplicates remain visible while any provider row matches. No-match
hides both favorite rows and their group. The first implementation missed the
child-row visibility state; the existing native assertion caught it, and its
failed receipts remain under `chat-model-popup-multi/first-filter-candidate/`.
Custom's header now uses the direct 16px source icon. The resource aliases the
existing `images/icon.png` (SHA-256
`bf05c467167c8728c8392568765465fc13389471e22d165252533bc310962b42`),
identical to the frozen original. The incorrect duplicate `custom.png` was
deleted instead of adding another bitmap.

Evidence is under the existing alignment implementation directory's
`chat-model-popup-multi/` and `chat-model-popup-custom/`:

- Each `qualified-visual-tests.json` passes 66 receipts: six actual dynamically
  loaded plugin Chat workflows and 60 complete popup RGBA comparisons. Across
  the two fixtures this is 12 real-plugin processes and 120 exact images:
  Qt 5.15.2/6.4.2, light/dark, default/provider-only match/favorite match/no
  match/hover and three fresh iterations. Each provider has five model IDs,
  including a Unicode ID, two favorites and mixed vision metadata.
- `chat-model-popup-custom/current-native-tests.json` and the matching JUnit
  files pass plugin, Chat, configuration, PPOCR document and point-cloud UI
  gates three consecutive times on both majors with PDF enabled. Builds
  completed before execution; source copies and loaded libraries have hashes.
- `static-tests.json` passes strict public AICore plugin boundaries and diff
  whitespace. `build-attempt-unsynced-qt6-tests.json` and
  `unsynced-qt6-visual-tests.json` retain the attempt which built an old isolated
  Qt6 source copy. That attempt is not candidate evidence. The corrected build
  explicitly synchronizes the changed owner files before building.
- `baseline-run1-qt6/` retains Custom's wrong icon/badge images. The first
  reference capture also had a deferred scrollbar layout request after
  filtering. Draining the pending reference layout events reduces the
  difference to the 484 icon pixels; the candidate then reaches zero without
  changing production layout or pixel tolerances.

This closes the stated five-model visible popup states on these Linux Qt
runtimes. Original insertion order is a separate reproduced failure under
`chat-model-popup-order/`, not covered by the sorted fixtures above. Large
catalogs, all provider workflows, real external service inference, model
assets and installed-platform delivery remain open. No performance claim is
made.


### Chat insertion order and pending edits: isolated candidate — 2026-12-08

The original provider refresh retains surviving model insertion order and
appends newly discovered IDs in server order. Iterating or rewriting through
`QJsonObject` sorted these IDs. The existing ordered-JSON owner now updates
values while preserving member order; Chat reads that order for both the
combo and popup. Removed IDs disappear, new IDs follow discovery order and
unknown object fields survive the semantic round trip. Malformed files are
preserved on a failed write.

Evidence is in `alignment-implementation/chat-model-popup-order/`:

- `baseline-run2-qt{5,6}/` reproduces the visible ordering failure with five
  deliberately nonalphabetical IDs, two favorites and mixed vision metadata.
  The corrected reference reads the original raw JSON, rather than a sorted
  metadata serialization. Earlier sorted-reference attempts remain retained.
- `qt6-final-qualified-visual-tests.json` passes three real loaded-plugin Chat
  workflows and 30 complete RGBA comparisons: Qt 6.4.2, light/dark, default,
  provider-only/favorite match, no-match and hover, three fresh processes.
  Every image has zero differing pixels against unchanged frozen widgets.
- `qt6-current-tests.xml` passes plugin, Chat, configuration, PPOCR document
  and point-cloud UI registrations three consecutive times, PDF enabled,
  real Xvfb/xcb GL, after the final isolated build.
- `first-bytearray-lifetime-attempt/` retains the candidate configuration
  failure. The minimal Qt6 diagnostic identifies a dangling lazy QByteArray
  concatenation under `QT_USE_QSTRINGBUILDER`; explicitly materializing the
  bytes fixes it. Qt5 also passes the isolated diagnostic with that macro.
  This is an expression-lifetime error, not a Qt-version shim.
- `qt6-refresh-draft-before-tests.xml` reproduces lost pending address/key
  edits when the candidate reloaded the whole provider form. The final callback
  updates only model choices, and the unchanged new regression passes.

The shared checkout underwent an external rebase and a separate Qt5 build.
Candidate files, source identities, root delta and failed attempts are retained
outside that transition. The current results qualify the isolated Qt6 candidate;
merging its final delta and rebuilding/verifying Qt5 remain pending. They do
not qualify all provider workflows, large catalogs, real external-service
inference, model assets, full backend matrices or installed-platform delivery.
No performance claim is made.


### Chat insertion order: merged Qt5/Qt6 qualification — 2026-12-08

The final delta above is now merged in the shared checkout.
`chat-model-popup-order/qt5-final-build-tests.json` records the successful
affected-target build. `qt5-current-native-tests.json` and its JUnit/log files
pass the same five native registrations three consecutive times with PDF
enabled and real xcb GL. `qt5-final-qualified-visual-tests.json` passes three
actual loaded-plugin workflows and 30 complete popup RGBA comparisons, each
with zero differing pixels against unchanged Qt5 reference widgets. Together
with the recorded Qt6 candidate receipts, both tested Linux Qt majors qualify
this selected fixture. Loaded plugin/library identities are recorded; the Qt5
plugin digest remains identical across native and visual execution.

The first two Qt5 visual runs each retain one reference process that failed
to connect to its newly launched Xvfb before creating a widget. Their failed
logs remain in `final-run1-qt5/` and `qualified-run1-qt5/`. The qualifying run
uses one persistent, readiness-checked Xvfb for all three fresh-process
iterations; no assertion or pixel threshold changed. This selected closure
does not establish all providers, large catalogs, actual service inference,
model coverage or installed-platform delivery.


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

### 2026-12-08: plugin-only tracking dependency and selected OBB workflows

The shared association implementation now lives in the existing standard
plugin support layer, `base/tracking_base`. The static target is excluded from
the default build unless consumed, has no installation/export rule, and keeps
its optional OpenCV dependency out of CVCoreLib. Both Linux Qt candidates were
rebuilt. CVCoreLib ELF dependencies, transitive loader resolution, generated
build links and installed CMake interface checks pass without an OpenCV or
tracking dependency. The core CMake files match the pre-tracking HEAD.

A real worker sequence exposed a dangling configuration reference in the
tracker. Its owning classes now retain the configuration by value. A minimal
factory regression fails before this correction and passes afterward; the
existing tracker suite also passes in a separate no-OpenCV build. The Qt5 and
Qt6 tracker, YOLO ABI and mask-coordinate selections each pass three times.

For `yolov8n-obb-botsort` and `yolo11s-obb-botsort`, all four sixteen-frame CPU
worker comparisons pass against the frozen original predictor, tracker and
shape constructors. They include empty frames, reset, replacement/preservation,
class filtering, cancellation, a missing model, recovery and task switching.
The original association component passes twelve comparisons after relocation.
The actual loaded plugin passes twelve GUI runs across both Qt majors, with
three repetitions per recipe; all twelve independently match the original
seven-operation prediction/tracking/shape sequence on identical decoded RGB.
Logs, failed pre-fix comparisons, pinned inputs and candidate identities are
retained in the adjacent `obb-track-original/` and `tracking-layer-fix/`
directories under the existing alignment evidence root. Corrected local F32
OBB files still require publication; GPU/full-family validation and installed
platform delivery remain open. The selected CPU automation qualification is
recorded below.


### 2026-12-08: selected OBB tracking native/CLI/RPC/MCP qualification

The existing real-plugin workflow probe now queries native HELP and model
listing for each original tracking recipe, then runs two fresh three-frame
batches. It compares ordered shapes, group IDs and empty replacement with the
GUI results and retains the native documents. Both recipes are registered in
CTest with the existing Xvfb wrapper. Qt5 and Qt6 each pass both cases three
times; four final native-batch comparisons also pass against the unchanged
original predictor/tracker/shape oracle on identical decoded RGB.

The actual `cli-anything-acloudviewer` command passes two independent
ordered eight-frame CPU batches per recipe, including empty frames and
per-image class filters. All four independently match the frozen original
workflow within the existing geometry/score/angle limits. The real MCP stdio
server and an isolated newly launched ACloudViewer JSON-RPC server each pass
both eight-frame workflows with exactly the same ordered shapes as CLI. The
native HELP schemas agree across all three transports; the real RPC host
continues to answer ping while its inference child is running. Candidate
binary digests, live mapped plugin inode checks, requests, responses and raw
logs are retained under `tracking-layer-fix/` in the existing alignment evidence
root. These are selected Linux CPU workflow results, not installed-platform
or complete-model-matrix qualification.

The refreshed pinned inventory contains 204 configurations and 91 registered
adapter types, with 169 declared checkpoint matches. A declaration is not a
qualified inference consumer: the inventory remains PARTIAL. In particular,
the frozen YOLO11 car/bus OBB URL still returns 404; the available official
`yolov11s_obb_car_bus.onnx` filename has a pinned identity and selected runtime
evidence, but must not be called a verified alias of unavailable bytes.


### 2026-12-08: dependency isolation is not wheel tracking acceptance

A follow-up audit corrects the scope of the earlier relocation. Association
has no OpenCV calls, but its plugin-local target is not exported through a
stateful AICore C ABI or wheel session. The YOLO tracking catalog describes
recipes only. Wheel reuse therefore remains incomplete. The adjacent
engineering section records operation-level dependencies, primary research
sources and the intended existing-owner promotion boundary.

A production-only missing qYOLO OpenCV macro and qAnyLabeling-only optional
GMC module selection were corrected. No-plugin CMake probes keep
features2d/calib3d/video/videoio off. Dependency comments, tracker ownership,
ReID availability and the already-exposed TrackTrack recovery rows were
corrected in the relevant headers, CMake and user/Python design documents.

The existing no-OpenCV fallback passes both original 72-frame state cases,
but fails both original 18-frame GMC cases at the unchanged 0.005 px gate
(maximum geometry error 0.2327123 px). IDs remain equal; that is insufficient
for geometry equivalence. Earlier successful original GMC evidence uses
OpenCV and must not be generalized to the fallback.

Existing ALIKED + LightGlue public APIs also completed a CPU feasibility
probe with no loaded OpenCV, 346 inlier matches and maximum known-translation
corner error 0.110104 px (declared experimental limit 1 px). This is neither
full GMC qualification nor original algorithm equivalence. The host PBR-on
AICore has a separate OpenCV dependency for Telea inpainting. Exact inputs,
model/library identities, commands, process maps and failed reports are under
`/tmp/opencode/tracking-audit-20261208/`. Overall parity remains PARTIAL.


The actual qYOLO VIDEO command additionally reproduced zero-frame success
because a local capture shadowed the member used by decoding. Normal BGR
frames also skipped RGB conversion. The decoder and buffers now have one
invocation owner, with unconditional BGR-to-RGB conversion and no duplicate
member state. The original failing CLI receipt is retained alongside the
video-versus-decoded-frame validation receipts in the same audit directory.
Both rebuilt Qt majors pass four sequential invocations of the same actual
registered command (VIDEO twice and FRAMES_DIR twice); all three frames have
nonempty tracks and exact ordered output equality. The real CLI harness also
matches VIDEO against its decoded PNG sequence exactly. This closes the
selected decoder regression, without qualifying a wheel tracking API.


### 2026-12-08: shared native tracking supersedes the earlier fallback failure

The preceding 0.2327123 px result describes the preserved pre-correction
candidate. The corrected native sparse-flow implementation passes both
original 18-frame GMC comparisons at the unchanged 0.005 px geometry limit;
both 72-frame state cases pass too. The same four comparisons pass through
the rebuilt Qt5 and Qt6 plugin adapters. Independent natural-image
translation/rotation comparisons also pass sparseOptFlow, ORB, SIFT and ECC
at 0.005 px. No original OpenCV compatibility algorithm path remains.

The engine now belongs to the monolithic AICore, with the typed stateful
`tracking_capi.h` ABI and installed-wheel `TrackingSession`. Both plugin
consumers delegate through the existing thin tracking adapter. All six
session kinds pass lifecycle/state isolation, cancellation/reset and owned
result checks; padded images and invalid dimension transitions are covered.
The dependency distinction and numeric qualifications are recorded in the
adjacent "Shared native tracking owner" engineering section. Current raw
receipts are under `/tmp/opencode/tracking-shared-20261208/`.

The installed CPU wheel passes 123 selected tracking/shared binding cases,
all four original state/GMC comparisons and an ELF/process-map dependency
audit without OpenCV. The frozen 72-frame numeric state fixture now runs in
the formal `validate_all.py` tracking selection; Qt5, Qt6 and the CPU wheel
build pass. The two original source-F32 OBB recipes additionally pass the
16-frame composed worker comparison on CPU/CUDA/Vulkan with actual-device
verification. Both Qt GUI workflows and GMC controls pass three repetitions.
These are the named selections recorded in the adjacent engineering section;
they do not establish the complete model/quantization/backend matrix.

The two corrected 18-frame GMC regression cases have maximum box-coordinate
error 0.00004554 px through each of Qt5, Qt6 and the installed CPU wheel.
The 0.005 px limit is unchanged. An additional 18 association comparisons
(six tracker kinds across those three consumers) pass a 72-frame synthetic
axis-aligned sequence against Ultralytics 8.4.135, including empty updates.
Those additional cases do not stand in for frozen-source model/GMC parity.
The evidence index is `tracking-shared-20261208/final-verification.json` under
the same `/tmp/opencode/` root.

This closes the implementation gaps in shared ownership and native original
GMC for the tested scenes. It does not close the full affected model/backend
matrix, native three-platform installation/upgrade acceptance or the overall
204-configuration parity scope. The overall inventory remains PARTIAL.


### 2026-12-09: tracker YAML validation and current dependency boundary

The shared AICore tracker config reader previously accepted malformed values
through `strtof`/`atoi` prefix parsing. It now requires complete numeric
consumption, finite floats and in-range integers; boolean values must be
recognized literals. Parsing is transactional, so malformed input leaves the
caller's config unchanged. qYOLO regression cases cover trailing text,
`nan`, integer overflow and invalid boolean text. The C ABI contract and qYOLO
tracker CTests pass on both Linux Qt builds:
`/tmp/opencode/tracking-followup/qt5-targets-final.xml` and
`/tmp/opencode/tracking-followup/qt6-targets-final.xml`.

The shared `tracking_base` CMake target links only AICore, and current source
scans find no OpenCV API use in AICore tracking, the plugin adapter, or the
wheel tracking facade. The configured OpenCV cache has `video=OFF` and
`videoio=ON`; video I/O remains for decoded media, while `features2d` and
`calib3d` are selected by independent consumers. `3rdparty/find_dependencies.cmake`
has no remaining changes; `opencv_build.cmake` removes only the obsolete
tracking module selections. This confirms the tracking boundary without
claiming that every host plugin or PBR-enabled AICore build is OpenCV-free.

The Qt5 non-model qAnyLabeling suite passed 38/38. The Qt6 run passed 37/38
under root; the sole permission-injection case then passed individually as
uid 1001, where the test can actually make the output directory unwritable.
This combination is focused regression evidence, not a full three-platform
plugin acceptance. The Paddle export worker's native `fLS::FLAGS_log_dir_buf`
teardown double-free remains unresolved, as recorded in the earlier entry.
Full model/quantization/backend composition, native Windows/macOS delivery and
the overall 204-configuration inventory remain open.
qAnyLabeling still uses OpenCV core/imgproc for upstream-compatible polygon
mask rasterization and videoio/imgcodecs for frame extraction and segment
export; qYOLO uses videoio/imgproc for decoding and channel conversion. These
are media and annotation operations, separate from tracker association/GMC.

### 2026-12-09 continuation: shared tracking hardware gate

The prior native-GMC failure at 0.2327123 px is superseded by the corrected
implementation: both original 18-frame GMC cases measure at most 0.00004554
px through Qt5, Qt6 and the installed CPU wheel against the unchanged 0.005 px
limit. The shared state API and tracker adapter remain OpenCV-free; OpenCV
still belongs to separate video and annotation paths described above.

Original-feature ReID validation now passes for all 39 registered encoder
variants on CPU, CUDA and Vulkan: 24 shared classifier-derived encoders and 15
native YOLO26 ReID encoders. Each backend passes its complete selected matrix
(CPU also includes one state-only row): 40/40 CPU, 39/39 CUDA and 39/39
Vulkan; minimum source-feature cosine is 0.9937866, 0.9945822 and 0.9946309,
respectively, above the unchanged 0.99 threshold. Exact repeat/context
recreation and actual requested backend are checked. This qualifies encoder
inference and selected state/GMC scenes, not all detector/ReID/quantization
combinations or GPU association.

On the tested Linux host, one AICore runtime enumerates CPU, CUDA and Vulkan;
both GPU backend labels resolve to the RTX 3060. The installed Linux wheel
contains both GGML GPU backends and passes 123/123 installed tracking/binding
API cases plus actual ReID session inference on CPU/CUDA/Vulkan without
loading OpenCV. Windows/macOS delivery, full detector/ReID/quantization
compositions and the 204-configuration inventory remain PARTIAL. Receipts are
under `/tmp/opencode/tracking-hardware-20261209/`.

### 2026-12-09 continuation: visualization-video dialog layout

The visualization-video options dialog now follows the frozen upstream
geometry: 520 px minimum width, 24 px content margins, 16 px section spacing,
three-column shape selection, two-column option selection and the matching
Cancel/OK row. The loaded-plugin test checks those bounds and control positions,
then exports two real MP4s to retain the existing skip-empty and frame-count
checks. Qt5 Release plugin and test targets build; the real plugin-load CTest
passes 1/1 under Xvfb/xcb (`/tmp/opencode/qanylabeling-video-dialog-parity/`).

The existing `build_app_qt6` cache points to the deleted temporary source
`/tmp/acv-parity-qt6-src`; it cannot rebuild this checkout's modified plugin.
This layout change therefore has Qt5 runtime evidence only. Qt6 and native
Windows/macOS UI delivery remain unverified, and the overall upstream inventory
remains PARTIAL.

### 2026-12-09: current-source Qt6 and export-dialog qualification

The Qt6 pending result in the preceding section is superseded for the named
selection. A fresh root-project Release build in the existing Ubuntu 24.04
container uses Qt 6.4.2 with VTK 9.4.2/PCL 1.15.1. Both it and the Qt5 5.15.2
build pass the same 43 selected CTests three times each, with no CTest skips:
40 non-model entries plus actual Hyper-YOLO detection/segmentation and frozen
CC3M YOLO-World plugin workflows. The Qt6 point-cloud UI uses an ordinary user,
real Xvfb/xcb GL and the framebuffer capture; it retains the failure assertions.

The source video-export handler and native dialog have identical captured
geometry and font descriptions for all 25 controls on each matching Qt runtime.
The earlier Qt5 pixel offsets came from forcing 96 DPI only in the reference;
at the native Xvfb DPI the controls match exactly. This qualifies this dialog's
layout and tested interaction, including two real MP4s and unchanged annotation
bytes. It does not qualify every dialog, font rasterizer, platform decoration
or model workflow. The existing source-style generator verifies all embedded
style pairs. No geometry or numerical tolerance was relaxed.

The current C ABI/catalog, stateful tracking, inventory and strict plugin
boundary selection passes on both builds; Qt5 also passes the F32 convolution
operator check. Adding the three local source recipes required updating the
existing catalog partition contract to 368 entries (122 detection, 34 segment).
The contract checks that CC3M is a fixed-vocabulary detection export, preserving
its 0.1/0.3 defaults without advertising text-input support.

The complete receipts and runtime/source identities are under
`/tmp/opencode/qany-full-closure-20261209/`; see the adjacent engineering
checkpoint for exact report names. The 204-configuration and three-platform
completion conditions remain in force; this selected Qt result cannot replace
their missing model, service and installation evidence.

The later actual-host qualification also builds `ACloudViewer` and its shared
host dependencies on both Qt majors. The 43-test selection then passes three
more times per major; `dual-qt-host-tests.xml` retains those 258 executions.
Both actual binaries expose the same 45-option `ANYLABEL_INFER` HELP schema.
Six saved CLI workflows (three original-model normal-image cases on each Qt
major) also pass independent source box/score or full polygon comparisons.
The candidate binary paths are explicit, because default CLI discovery found
an older installed application. Qt6's container result-copying launcher is
evidence infrastructure, not a production command or result-format change.
See `candidate-host-runtime-identities.json`,
`dual-qt-host-schema-comparison.json` and
`dual-qt-cli-original-comparison.json` under the same evidence directory.

The local host and all three currently registered remote development hosts
report Linux. Native Windows/macOS installation evidence is unavailable in
that discovered host set (`native-platform-availability.json`); Linux Qt6
qualification is not native three-platform delivery acceptance.

### 2026-12-09: original-model additions and complete inventory checkpoint

`MODEL_MATRIX.md` now lists every one of the 204 configurations with its
adapter, source-role declaration, task/integration owner and newly qualified
evidence. The frozen 91-adapter scope and two custom-only loaders are retained.
The declaration match rises from 167 to 172; 32 configurations remain unbound,
including the two real-service workflows. This is a declaration count, not a
functional acceptance count. `configuration-acceptance.json` records each
source/config hash, original role, default, manifest composition, asset
declaration, receipt and remaining gap. Every full-parity verdict remains open.

Three original source-F32 recipes now use the existing converter, catalog and
task runtime: Hyper-YOLO detection, Hyper-YOLO segmentation and frozen-vocabulary
CC3M YOLO-World. Each passes normal-image, low-threshold, empty and class-filter
comparisons against the pinned original ONNX on CPU, actual CUDA and actual
Vulkan, with two independent processes per scenario. Those 36 selected rows
retain all original numeric thresholds, including dense mask and polygon
checks for segmentation. The CC3M export keeps source defaults 0.1/0.3 and
does not advertise text prompting. Their exact model/digest entries have
empty download URLs: local conversion/import is qualified for these cases,
while publication and cold-download acceptance remain unfinished. No new
quantization is implied by these F32 results.

PPOCR v4 Chinese and Japanese configurations now bind the exact v0.2.2
classifier URL used by their source configurations. Its downloaded bytes are
identical to the existing classifier input. Both original pipelines pass on
CPU/CUDA/Vulkan (six selected rows), with original retained text/count and
quadrilateral gates. GPU comparisons run the original ONNX CUDA interpreter;
the probe now also checks and records the public context's resolved device,
rejecting a backend mismatch. All six rows were rerun with that assertion.
The first missing-reference command failure is retained separately. These
single-page comparisons do not establish full dataset or document-workflow
acceptance.

Reports and separate raw backend output trees are
`hyper/final/{cpu,cuda,vulkan}/validation.json`,
`ocr-final/{cpu,cuda,vulkan}/validation.json` under
`/tmp/opencode/qany-full-closure-20261209/`.
`source-conversion-identities.json` distinguishes the pinned external
serialization/topology converter from the repository wrapper and records
the exact recipes. Earlier shared-output-directory reports remain retained;
use the later backend-specific directories for raw probe outputs.

The current strict full selection still fails before inference on 12 accuracy
contracts: two depth parity rows, three face rows, generic RF-DETR, two RMBG
rows, three YOLO text encoders and generic YOLO lack independent structured
numeric acceptance. The final rerun `full-cpu-final.json` records the exact failures
with `execution_started=false`; no failed contract was excluded or weakened.
The earlier original-SAM/SAM-HQ failures and published legacy SAM2 Q8 replacement,
remaining source variants/compositions, real services and native three-platform
delivery also remain open. Overall status remains `PARTIAL_QANY_ONLY`.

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

A final shared-consumer check also removes original SAM/MobileSAM from the
qSAM3/qAnyLabeling video-memory selector, extending its existing SAM-HQ filter.
Both still-image families lack a video tracker. Actual widget probes compare
the complete supported video-family catalog on both Qt majors, three Xvfb/xcb
runs each, and pass; see `sam/video-probe-execution.json`. Affected plugin,
video and MobileSAM checks are repeated after both plugin rebuilds. This
qualification is separate from the preceding 264-execution receipt.

#### Final shared-consumer and current-candidate receipts

After the video selector fix, the four affected tests pass three repetitions
per Qt major (24 executions), and the actual shared-plugin video catalog probe
passes three Xvfb/xcb executions per major. Raw JUnit/logs and commands are in
`sam/qt{5,6}-video-final.*` and `sam/video-probe-final-execution.json` under the
December 9 evidence root. The earlier 264-execution selection predates this
filter change; this narrower subsequent selection covers its affected paths.

The 42 Hyper-YOLO/CC3M/PPOCR scenario/backend rows were rerun against the current
MobileSAM AICore candidate and all pass. Together with its 12 MobileSAM rows,
54 selected rows pass unchanged independent original-source numeric gates on
CPU/CUDA/Vulkan. `sam/requalified-execution.json`,
`sam/requalified/{hyper,ocr}/{cpu,cuda,vulkan}/validation.json` and
`sam/all-selected-numeric-tests.json` retain those current receipts. The full
204-row acceptance JSON points at the later results. These selected passes do
not discharge the 13 inventory-task or 54 unrestricted full-preflight accuracy
contract failures; native Windows/macOS installation, remaining original model
workflows and real services also remain unqualified.

### Historical audit continuation — 2026-12-09 (superseded count)

The pinned source audit was regenerated from revision
`52017c623014d5c8f23bce90761d9f1df9a8a9e1`: 204 configuration rows and 91
adapter identities are preserved with source/configuration SHA-256 values.
At that checkpoint, the binding audit reported 178 declared consumers and 26
unbound source-role sets. The 2026-12-10 current ledger supersedes that count
with 185 declared consumers and nineteen unbound sets. Full parity remains open until each role has a real model,
pre/post-processing contract, independent numeric reference, GUI workflow,
automation path and host-delivery evidence.

Current original-SAM validation selects five exact source encoder/decoder pairs,
with four independent prompt scenarios on CPU/CUDA/Vulkan and point comparisons
through the Qt5/Qt6 host CLI. Only completed passing receipts qualify their
specific rows and inputs; running and failed attempts remain unqualified. They do
not qualify untested adapters, detector/segmenter compositions, remote or
local services, native Windows/macOS installation, or the complete 204-row
matrix. The full validator continues to reject 54 unrestricted contracts and
13 source-bound contracts before inference; these failures are retained as
open audit findings.

The original-SAM normalization fix and the GNU/Clang no-contraction compile
property are documented in the engineering record. A controlled compiler
experiment demonstrated the source arithmetic drift under FMA contraction;
the Qt6 portability rebuild retained identical runtime binary identities.
The Qt5 whole-library rebuild changed the AICore identity despite identical
SAM objects. Mixed-identity receipts remain unqualified and are superseded only
by validation against the frozen post-rebuild runtime. The delayed chat fixture now has
deterministic response ownership, with three fresh repetitions passing on
each Qt major. These focused receipts
are separate from the earlier full-suite failures and do not alter their scope.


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

### Current 185-binding audit checkpoint — 2026-12-09

The audit still enumerates exactly 204 configurations, 91 adapters and two
custom-only loaders. Original CSL OBB and standalone SAM-HQ source scenarios
bring declared consumers to 185; the remaining nineteen configurations are
listed with exact source roles and owners in
`/tmp/opencode/qany-original-sam-20261209/remaining-configurations.json`.
`complete_upstream_parity` remains false. Bound assets and registered scenarios
are not completed functions or installation evidence.

The rebuilt native AICore candidate is
`f142465ad58ba48b17e6f9d04b6f295fa451d441f3577cf5d4bf917e7b33c8cb`;
the Qt6 candidate is
`437180968ac4ea14b074c9d33a9c643fac1dcc8896d87dffbc981ad904fbcaa9`.
Build source hashes and commands are retained in `csl/delivery-runtime.json`,
`csl-source-qt6.json` and both `build-csl-*-execution.json` receipts.
Seven focused contracts pass for each candidate. Four CSL CLI workflows pass
on each Qt major, and Qt6 CSL GUI workflows pass three repetitions. Their
saved geometry is compared independently to the original adapter; final
closure requires all expected receipts, including Qt5 GUI, to be present.

SAM-HQ ViT-H negative-only prompting is an explicit failed numeric finding
(IoU 0.8668122270742358, score error 0.014244705438613892). Other prompt passes
do not cover it. The earlier original-SAM CPU run with twenty passing numeric
rows is also not a passing whole gate: manifest mutation invalidated that
attempt. Frozen-manifest requalification and serial retries of GPU attempts
interrupted by free-VRAM admission are recorded independently. Missing,
running, resource-skipped and failed rows remain unqualified.

The completed CSL continuation now includes twelve passing CPU source
scenarios, all three GUI repetitions on both Qt majors and all 32 passing
saved-annotation comparisons. Empty outputs have exact zero-count contracts;
nonempty overlap, score, angle and vertex gates are unchanged. See
`csl/delivery/cpu/validation.json`, `csl-saved-original-comparison.json` and
`csl-qt{5,6}-execution.json`. The frozen CLI host closure retains an older
`libCVPluginAPI` than the live Qt5 GUI build; their identities are recorded
separately in `csl/host-closure-comparison.json`. These selected passes must
not be promoted to a single rebuilt installation or an installed-wheel pass.

Resource convergence subsequently terminated all 34 selected background
processes. Interrupted full numeric runs, encoder diagnostics and SAM-HQ GUI
repetitions are explicitly incomplete, with preserved logs and a nine-item
serial rerun queue in `resource-convergence/`. The latest original-SAM Vulkan
retry remains FAIL (five passes, fifteen VRAM skips). The SAM-HQ ViT-H loader
default deletion remains under numerical investigation; interrupted
diagnostics do not qualify it. New local heavy work is serialized through the
shared `paseo-heavy` entry with the desktop CPU/thread/job budgets. No complete
204-configuration, backend-matrix or three-platform delivery verdict follows
from this checkpoint.

### Serial candidate and entry audit continuation — 2026-12-09

The isolated SAM-HQ ViT-H diagnostic now passes all four standalone prompt
cases with mask IoU 1.0, using the original numeric limits. The width-derived
normalization default was removed; explicit GGUF metadata remains
responsible for fused normalization. The fresh native runtime identity is
`33704c9f091bf51a8881288be24f595b981051eeeacb0763ce4d546721b5e86b`;
the Qt6 identity is
`ad9b14d751b2d3e4186310d68707d43a9f431659204ee8e71dc15f98c7865aca`.
Both builds and seven focused contracts per Qt major pass. Formal numeric
and GUI qualification of these artifacts remains recorded independently in
`serial-20261209/`.

The ten-obligation resource rerun queue now names the guarded serial numeric
and GUI entry paths. Historical temporary heavy runners are archived and
their original entry paths return incomplete without spawning work. The
Qt6 GUI command applies per-exec affinity and thread limits before CTest.
`resource-convergence/entry-audit.json` and `review-checks.json` retain the
entry hashes, actual command arrays and retirement checks. The declared
coverage remains 185 of 204, with no change to the incomplete overall verdict.


### Foreground closure, original SAM-HQ CUDA and documentation — 2026-12-09

The previous response had left its SAM-HQ CPU runner active. Its owned
launcher and descendants were terminated with SIGTERM, its actual exit 143
was collected, and the preserved partial results remain interrupted /
INCOMPLETE. The guarded rerun queue retains that CPU obligation. No SIGSTOP,
daemon restart, session cap or container-wide restriction was used.
`resource-convergence/user-background-interruption.json` records the exact
processes and retained log hashes.

The replacement foreground CUDA gate finishes before this response and its
outer `paseo-heavy` exit is collected as 0. The unchanged current native
candidate passes **16/16 original SAM-HQ source scenarios** across ViT-B,
ViT-L, source-quantized ViT-L and source-quantized ViT-H: point, box, mixed
and negative-only prompts, two independent processes each
(**32/32 attempts**). The actual segmenter backend is `CUDA0` for every
probe. Across both attempts, minimum mask IoU is
`0.9997005091344714` and maximum mask-score error is
`1.1533498764038086e-05`; the original limits remain 0.98 and 0.005.
This qualifies the normalization default deletion on CUDA, with unchanged
source/runtime/frozen-manifest identities. The prior ViT-H negative-only
failure is retained. Fresh complete CPU/Vulkan runs, matching dual-Qt
workflow/visual/lifecycle tests, installed wheel, publication and native
three-platform delivery remain open. This resource-limited run establishes
no performance claim. Receipts are in
`serial-20261209/numeric/samhq/cuda/`, including the outer launcher receipt.

The current acceptance index still records **zero complete 204-configuration
acceptances**, 185 declared bindings, 187 verified source roles, seventeen
unbound presets, two custom loaders and thirteen workflow scopes. Six
configurations currently have at least one selected numeric receipt. The
four-SAM-HQ CUDA result described above is a subset of that count. The thirteen
full-release declaration failures per selected backend remain unchanged.
`resource-convergence/final-no-background-review.json` records zero live
owned runners and zero known heavy workspace candidates after completion;
queued commands are not running.

Documentation cleanup repairs missing model/example/image paths against the
frozen source tree, reusing packaged images only when their bytes match.
The README, quick-start and CLI notices identify host installation, upgrade
and automation; model-zoo tables explicitly remain upstream reference
inventories. All 31 Markdown files pass the relative-target check (174
local targets); 723 pinned upstream targets exist in the frozen Git tree.
The remote README was retrieved and matches its pinned source bytes; these
checks do not assert HTTP availability for every remote asset. Exact edits
and checks are in `documentation-link-repairs.json`,
`documentation-link-checks.json` and `documentation-verification-scope.json`.

### Frozen SAM-HQ Qt6 continuation and stuck-item review — 2026-12-10

The corrected SAM-HQ candidate now passes all four registered original-source
plugin workflows three times on Qt6 (12 test executions). The individual
JUnit files, suite exits and the collected outer `paseo-heavy` exit 0 are in
`/tmp/opencode/qany-original-sam-20261209/serial-20261209/gui/qt6/`.
The plugin, test executable and AICore retain their pre-launch identities.
These tests exercise negative prompts, bounded latest-preview submission,
manual-shape preservation, preview confirmation and output modes. They do not
establish complete screenshot/interaction parity, lifecycle coverage or
installation acceptance for the four configurations.

Native Qt5 `build_app/bin/libAICore.so` has changed since this candidate was
frozen. The rerun entry therefore uses the original four generated CTest
registrations with binary paths redirected to the frozen candidate, retaining
all test arguments, assertions, properties, timeouts and skip policy. Loader
inspection resolves AICore from that frozen directory. The exact registrations
and identities are recorded in `serial-20261209/qt5-gui-runtime.json`; the
actual native Qt5 execution receipt is recorded below.

The first frozen native attempt passed all twelve individual cases but its
actual outer launcher returned 125: the system `xvfb-run` terminated Xvfb
without waiting for it. That attempt remains INCOMPLETE, with its original
logs and launcher receipt retained. The existing foreground rerun entry now
adopts and waits for its own Xvfb descendants; unknown workers and cleanup
timeouts fail the entry. The corrected `gui/qt5/reaped/` attempt now passes all
four selected original-source workflows in each of three serial repetitions
(12/12 executions), with the real outer launcher exit 0. It waited for all 12
owned Xvfb children and retained the frozen runtime, plugin and test-binary
hashes. Its receipt is
`serial-20261209/gui/qt5/reaped/launcher-execution.json`; this fresh pass does
not change the first attempt's INCOMPLETE verdict.

The existing acceptance generator now consumes individual current-candidate
GUI receipts and requires three successful suites, matching runtime identity,
unchanged principal artifacts and the collected real outer launcher exit.
Eleven synthetic receipt regressions reject cancellation, missing launcher
completion, artifact changes, interrupted/partial suites, skips and failures.
Synthetic checks do not count as model or GUI evidence. Four additional
lifecycle contracts cover completed, living and unknown adopted descendants
and the Qt6 host boundary. Named workflow passes remain separate from full
visual, lifecycle, wheel, automation and platform acceptance.

A fresh read-only release-declaration preflight against the current workspace
catalog finds ten unmet independent numeric contracts per selected backend,
superseding the earlier thirteen-finding checkpoint for those current inputs.
This reduction includes concurrent owner changes and is not a new numeric
execution or proof of complete release acceptance. Exact inputs and findings
are in `/tmp/opencode/qany-stuck-20261210/accuracy-preflight.json`.

Training export remains unqualified in the default inherited environment.
The current selected interpreter contains Paddle 3.3.1 and lacks X2Paddle;
the installed Ultralytics 8.4.135 export recipe requires Paddle >=3.0.0 and
<3.3.0 on this x86-64 host. This environment is incompatible with that recipe
and differs from the earlier Paddle 3.0.0 export environment. The worker's
missing-package check now applies the exporter's bounded Paddle requirement,
so 3.3.1 is reported incompatible and the install prompt will request
`paddlepaddle>=3.0.0,<3.3.0`. The metadata gate passes; it did not install
packages or execute export. ELF inspection still finds exported
`FLAGS_log_dir` and its buffer in both `libpaddle.so` and `libphi_core.so`.
This confirms duplicate symbol ownership remains present, not that a new
export double-free was executed. Clearing logging variables in historical
controls is not default-environment acceptance. Current package metadata,
dependency-check and symbol evidence are retained under
`/tmp/opencode/qany-stuck-20261210/`.

The bounded Paddle rule now has a standalone regression test registered in
the qAnyLabeling CTest definitions. Direct execution covers a compatible 3.2.2
release and rejects 3.3.0, 3.3.1 and 2.6.1 while confirming the other Paddle
export dependencies remain present. The frozen upstream application checks
Paddle package presence only; this candidate deliberately adds the installed
Ultralytics exporter's version bound as an early compatibility check. This is
mocked package-metadata coverage;
the Qt5 `build_app` CTest list was regenerated and
`test_qanylabeling_training_worker_dependencies` passed. Qt6 CTest discovery
was not regenerated, and no real export was run.

### GroundingDINO response conversion and workspace scope — 2026-12-10

The frozen `grounding_dino_api.py` applies Python `int()` to each bbox
coordinate and `float()` to the score. The native client previously accepted
only JSON-number coordinates and preserved the score's JSON type, so numeric
strings from a valid service response did not produce the same annotation.
The parser now accepts Python-compatible integer strings and boolean
coordinates, converts numeric score strings and booleans to finite numbers,
and rejects coordinates outside the plugin's `int` range before conversion.
The existing GroundingDINO protocol test now covers numeric-string coordinates
and a string score. The focused Qt5 CTest rebuilt the test target and passed
1/1 registered tests (9/9 GoogleTest cases); it ran through the shared
`paseo-heavy` entry on CPUs 0–5, with build parallelism 4, CTest parallelism 1
and outer exit 0. The execution log, JUnit report and candidate identities are
recorded in `/tmp/opencode/qany-stuck-20261210/grounding-dino-response-conversion/receipt.json`.
This mock protocol test does not establish live GroundingDINO service behavior,
which remains open.

This qAnyLabeling workstream covers upstream plugin behavior, including model,
interaction, service and native-host automation alignment. Python wheel
bindings, installed-wheel builds/tests and wheel distribution belong to another
workspace and are excluded from this workstream's acceptance. The open-scope
ledger and resource review record this boundary; plugin parity remains
incomplete.

### Remote Server artifact Base64 validation — 2026-12-10

The frozen `remote_server.py` decodes returned artifact images with
`base64.b64decode(..., validate=True)`, which rejects whitespace and bytes
outside the Base64 alphabet. Qt's permissive decoder silently ignores such
bytes, so an otherwise valid PNG payload with an inserted invalid character
could previously be exported by the plugin when the upstream rejects it.
`RemoteServerClient::saveArtifacts` now validates the alphabet, length and
padding before decoding. The existing invalid-artifact case also supplies a
valid PNG with an inserted `!` and verifies that no output directory is
created.

The Qt5 Release `test_qanylabeling_remote` target rebuilt and its CTest entry
passed (1/1; 12 enabled GoogleTest cases). The `paseo-heavy` launcher used
CPUs 0–5, build parallelism 4, CTest parallelism 1 and exited 0. Source,
test, binary hashes and raw logs are recorded in
`/tmp/opencode/qany-stuck-20261210/remote-artifact-base64/receipt.json`.
Qt6 could not be rerun on this host because the retained Qt6 build tree points
to a deleted temporary source directory and its Qt6 runtime/development prefix
is absent; that attempt is `INCOMPLETE`, not a pass. The mock closes only the
artifact-decoding protocol edge. Real Remote Server, Paddle and Chat/VQA
service workflows remain unqualified, and the complete upstream parity
verdict remains open.

### Video sidecar basename binding — 2026-12-10

The upstream video classifier writes `os.path.basename(video_path)` into the
sidecar on every save. The native writer now applies the same rule at its
serialization boundary, so callers that pass a copied or stale `video` field
cannot associate the JSON with the wrong file. `test_video_sidecar` adds a
regression cases for stale names, missing parent directories and Python's
ties-to-even millisecond-to-frame conversion. The writer creates the sidecar
directory before its atomic write, and `videoFrameAt` matches Python `round()`
at half-frame boundaries. These close three format behavior edges only; full
upstream configuration, model, service, Qt6 and 204-row acceptance remain
incomplete.

### YOLOv5-MobileSAM original canvas height — 2026-12-10

The frozen upstream `yolov5s_mobile_sam_vit_h.yaml` uses `max_height=682`,
`max_width=1024`, and target size 1024; `__base__/sam.py` constructs the SAM
adapter with that exact input size. The standalone adapter's 684-row canvas
was incorrectly reused by the plugin composition. The original-SAM C API now
has a validated input-height option defaulting to 684, and qAnyLabeling sets
682 only for `yolov5-sam-mobile`. Affine preprocessing, prompt conversion and
restored masks share this value; SAM-HQ and other original-SAM callers retain
the default. The upstream source and config SHA-256 values are pinned in
`core/AICore/scripts/run_sam2_reference.py`. Four 682-row prompt cases are
registered in `benchmarks/aicore/gates/validation_manifest.json` with packed
reference hashes. Inventory matching correctly records them as partial for
the YOLOv5-MobileSAM configuration: they test the SAM canvas numerically but
do not bind and compare the original YOLO detector source role.

The reference runner captured four prompts from the actual YOLOv5-MobileSAM
adapter at 682 and four standalone MobileSAM regression prompts at 684 using
the frozen ONNX encoder/decoder on CPU. CPU, CUDA and Vulkan each pass all
eight rows, with two process attempts per row (48 attempts total), exact count
and ordering, minimum mask IoU 1.0, zero box error, and maximum mask-score
error `1.02e-6`; the existing IoU `>=0.98` and score `<=0.005` thresholds were
not changed. The actual YOLO detector + MobileSAM GUI workflow passes three
repetitions on Qt5 and three on Qt6, keeping the five expected labels and
polygon/default control behavior. Qt5 focused CTest and the current Qt6
candidate's six focused tests pass; their build/runtime identities are
retained. The first Qt6 GUI launcher failed before CTest because it assumed an
obsolete binary directory; that attempt remains INCOMPLETE, while the corrected
per-exec-taskset runner passes and records the actual target paths.

The four 682 cases also pass as checked-in manifest scenarios on CPU, CUDA and
Vulkan (12/12 rows, two inferences per row). All three backend reports carry
manifest SHA-256
`7cf394c7ecf28808ae084d8239749e829e68319cddb9d538dfe941f07abbfa8e`; the
serial runner confirms unchanged source and runtime identities. These cases
verify SAM prompt geometry, not the upstream YOLO detector or complete
YOLOv5-MobileSAM numerical composition.

This closes the selected 682/684 geometry and YOLOv5-MobileSAM GUI cases only.
It does not qualify other MobileSAM images or prompt patterns, SAM/SAM-HQ
variants, quantization, full model matrices, services, or the 204 upstream
configuration inventory. The current overall verdict remains incomplete.
Commands, exact artifacts, identities, failed-attempt logs, JUnit and numeric
reports are retained under `/tmp/opencode/qany-mobile-geometry-20261210/`.

### Selected model removal and worker context ownership — 2026-12-10

Model management now releases a matching worker-owned AICore context on the
worker thread before removing a custom reference or deleting a cached file.
Removing the active model clears its prompt revision, generation, automatic
marks and canvas tool, removes the selection, and disables model inference.
Main-model changes release the main task context and its dependent classifier,
landmark and segmenter contexts while retaining unrelated relation and object
tagging contexts. Removing either independent auxiliary model releases only
that auxiliary context. A failed file removal leaves the model selected so it
can be retried; a failed worker dispatch blocks deletion.

The plugin regression test covers preserving a custom file, removing its
selected reference, cancelling a cached-file deletion, deleting the selected
cached model, and checking that the inference action is disabled. The queued
Qt5/Qt6 gate builds the current plugin and this test, then runs it under Xvfb
before the selected OBB workflow. Qt6 uses the current read-only `/src` mount
through the build tree's expected source alias and verifies hashes for the
plugin, worker, header, test and CMake inputs before testing. This gate is
queued through `/home/ludahai/.local/bin/paseo-heavy`; implementation and
static checks are present, while runtime acceptance remains pending until the
queued Qt5 and Qt6 steps pass. This selected lifecycle case does not close the
other model roles, service workflows or the 204-configuration inventory.

### Remote Server unsaved-frame color format — 2026-12-10

When an image has no readable source path, upstream converts it to an 8-bit
RGB array before PNG encoding. The native client previously encoded the
`QImage` format directly, which could preserve an alpha channel and expose a
different payload to the service. The fallback now converts to RGB888 before
encoding. A protocol regression decodes the posted data URI from an
alpha-bearing in-memory image and verifies the RGB values and opaque result.
The Qt5/Qt6 checks are included in the queued serial service-test gate; until
those current-source runs pass, this edge remains implemented but
runtime-unverified. It does not qualify live Remote Server behavior or close
the remaining model and workflow scope.

### Selected Qt5/Qt6 model-removal, protocol and OBB gates — 2026-12-10

The current-source selected regression gate now passes on both Qt majors. Qt5
uses the `/opt/qt515` build and Qt6 uses Qt 6.4.2 in the Ubuntu 24.04
container. On both builds, the tracking C API contract, Remote Server protocol
test, FFmpeg RGB encode/cancel test, selected-model removal UI lifecycle and
three repeated YOLO11s OBB plugin workflows pass. The Qt5 OBB runs each retain
the expected workflow result; all three Qt6 runs also pass, with their input
fixture restored after every repetition. Xvfb exits with code zero and is
reaped on both paths, and tested binary/plugin identities remain unchanged
during the GUI runs.

The Qt6 runner verifies the current-source hashes before building. CMake writes
three generated files into the source tree, while the container's `/src` mount
is read-only; the runner therefore builds from a temporary `/tmp` source alias
with writable output directories and links all other source entries back to
the same checkout. Every Qt6 `docker exec` applies `taskset -c` using
`PASEO_HEAVY_CPUS`; the recorded slot is CPUs 0–5, worker threads are limited
to four, build parallelism is four, and CTest is serial. No source-tree or
container-wide mount/resource settings were changed.

Qt6 attempt 5 produced passing test records but returned incomplete because
its receipt stored the truthy Qt version string instead of a boolean for
`complete`. The attempt remains preserved as an incomplete runner result.
Attempt 6 corrected the receipt contract and reran the current Qt6 configure,
build and all selected tests; its launcher and inner receipt both report
`PASS` / `complete: true`. The records are under
`/tmp/opencode/qany-obb-20261210/reaped-gates-attempt-5/` for Qt5 and
`/tmp/opencode/qany-obb-20261210/reaped-gates-attempt-6/qt6/` for Qt6.

These gates close only the listed model-removal, protocol, FFmpeg and YOLO11s
OBB selected cases. They do not establish live Remote Server or other service
parity, full model/configuration coverage, cross-platform packaging, or the
204-configuration inventory. The overall upstream parity verdict remains
incomplete; wheel work remains outside this workspace's scope.

### YOLOv5-MobileSAM native batch composition rerun — 2026-12-10

The previously incomplete native batch-composition CTest now passes on the
current Qt5 source and build. The command schema exposes
`yolov5-sam-mobile`, resolves the detector from the YOLO catalog and the
segmenter from the SAM catalog, and exercises the existing annotation
replacement, five expected closed polygons and a subsequent point-prompt
refinement. Both staged GGUF files match their pinned catalog digests. The
focused target rebuild succeeded and CTest reports exactly one passing case.

The run preserves the original CTest environment and loader order, limits
CTest to one worker and inference to four threads, reaps adopted test
descendants, verifies unchanged plugin/test binary hashes, and restores the
test JSON after execution. The earlier run whose CTest body passed but whose
outer launcher returned 125 remains preserved as historical `INCOMPLETE`
evidence; the current serial rerun receipt is
`/tmp/opencode/qany-mobile-sam-20261210/batch/serialized-rerun/receipt.json`.
This closes the native MobileSAM batch-registration/workflow gate only and
does not change the still-incomplete 204-configuration parity verdict.

### Original SAM CPU full matrix serial rerun — 2026-12-11

The previously interrupted original-SAM CPU matrix has completed as a fresh
serial run. All 20 pinned bus-image point, box, mixed and negative-prompt
scenarios passed against the independent original ONNX-adapter goldens, with
two candidate executions per scenario. The report records minimum mask IoU
`0.9999913795`, maximum mask-score error `0.00000217557`, maximum box error
`0 px`, maximum detector score error `0`, zero count deltas and identical
ordered labels. The outer `paseo-heavy` process exited `0`; the candidate
runtime SHA-256 is
`33704c9f091bf51a8881288be24f595b981051eeeacb0763ce4d546721b5e86b`, and the
frozen validation-manifest SHA-256 is
`2aac6e62d82fc732d7336b2711cbf09865b24f458937b6160349d4265ec95614`.
The detailed report and execution receipt are under
`/tmp/opencode/qany-original-sam-20261209/serial-20261209/numeric/original/cpu/`.

This closes the original-SAM CPU numeric selection only. It does not qualify
CUDA/Vulkan, the remaining SAM variants, GUI integration or the complete
204-configuration parity scope.

### Recommended local VLM AI Describe Qt5/Qt6 workflow — 2026-12-11

The local AI Describe action now resolves its default from the recommended
vision row in the public AICore `llm` catalog, even when a different vision
row is already cached. This corrects the prior cached-row-first description
in `ENGINEERING.md`; the plugin still uses the shared model/projector cache and
verified download path. The plugin-window regression checks recommended-row
selection, persists a non-empty image-level caption, then runs the selected
region pass on a real crop and verifies the fresh caption replaced the
fixture value in both the editor and the sidecar.

The current-source Qt5 build and GUI workflow pass, and the same plugin and
test targets build and pass in the Qt6 6.4.2 container. Both executions load
the pinned SmolVLM 500M Q8_0 file
(`9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4`) with its
projector (`d1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150`).
Because the container does not mount the host model cache, the Qt6 gate staged
those two files under a unique temporary data root, passed that root only to
the GUI test process, verified both hashes inside the container, and removed
the temporary cache after collecting results. The gate ran through
`/home/ludahai/.local/bin/paseo-heavy` on CPUs 0–5, with worker threads capped
at four and sequential build/test steps; every `docker exec` applied the
inherited CPU set with `taskset`. Receipt and full logs are under
`/tmp/opencode/qany-vision-preference-20261211-attempt11/`.

The Qt5 GUI run also exercised the warm demo-data fill for 26 image inputs,
point cloud, video and compare modes. The Qt6 container did not have that
bundle cached, so the test reported the warm-fill subcase as skipped; Qt6
demo-data population remains unqualified by this run.

The test log also contains the expected legacy-shortcut migration rejection:
the fixture intentionally assigns `Ctrl+Alt+8` to both Save and Save As and
asserts that the whole invalid batch is rejected without partially changing
registered defaults. The VLM gate proves this selected UI/model/cache/data
flow only; it is not a semantic accuracy comparison for the VLM and does not
close the remaining model roles or any additional rows in the 204-configuration
upstream inventory. The overall parity verdict remains incomplete.

Review correction for this evidence: the whole-image test opened `batch/0.png`
but originally read the earlier `sample.json` sidecar, so its logged non-empty
caption did not prove that the active image description was persisted. The
current test reads `batch/0.json` and requires a fresh caption to match the
active description editor; this corrected assertion is pending the full Qt5
serial rerun. qAnyLabeling AICore call sites also now pass an explicit
four-thread budget through supported task options instead of using the former
eight-thread RAM/relation values or unrestricted defaults. Runtime acceptance
for this current change is pending; the 204-row parity verdict remains open.


### Qt5-only continuation and initial complete workflow gate — 2026-12-11

The current local acceptance scope is Qt5 `build_app` only. Qt6 acceptance is
owned by the user on another machine; wheel work remains outside this
workstream. The first complete registered qAnyLabeling selection executed all
176 CTest entries through one `paseo-heavy` slot, with serial tests and at most
four inference threads. CTest returned 8: 172 entries passed and four failed;
the FFmpeg entry additionally reported an internal GoogleTest skip because
FFmpeg was absent from PATH. Several relevant sources changed during the
build/run interval. The report is therefore `INCOMPLETE` and cannot qualify
the latest source or all 204 upstream configurations.

The four failures have concrete follow-ups: preserve the source's locked
annotations in the OCR replacement expectation; prepare the exact YOLOv8n
car/bus OBB checkpoint and verify its source-F32 conversion; project the now
published PULC model URLs/digests from the public attribute catalog in both
GUI and batch paths; and check the sample archive's actual attribute/reid/yolo
consumers instead of the obsolete empty task list. The OCR assertion still
compares the complete ordered shape array. Attribute cold downloads must match
the original-model digests. No accuracy, geometry or rendering tolerance has
been weakened.

Logs, JUnit, per-file source identities, source-drift timing and the collected
outer exit are under `/tmp/opencode/qany-qt5-full-20261211/`. A repaired-candidate
Qt5 rebuild, focused blocker checks, complete registered selection and existing
upstream comparison scripts are queued through `run_comparisons.py` in that
directory. These follow-up checks remain unqualified until their actual exit
and receipts are collected. The complete 204-configuration verdict remains
open.

### Qt5 repaired-candidate focused checks and entry retirement — 2026-12-11

The repaired Qt5 candidate rebuilt successfully with unchanged scoped sources.
Four of the five focused CTest entries passed: actual FFmpeg execution, OCR
locked-shape replacement, PULC attribute batch processing and the shared sample
archive consumer list. The PULC checks include real cold person/vehicle model
downloads and verify the cached files against the original-model digests.
The OBB entry still failed because the exact source model was unavailable in
the cache: conversion targeted a directory containing an older conversion
receipt and correctly refused to overwrite it. This five-entry attempt remains
`INCOMPLETE` (outer exit 1), with its receipt and JUnit under
`/tmp/opencode/qany-qt5-full-20261211/qt5-verified/`.

The earlier `run_comparisons.py` entry mentioned above, along with the other
executed temporary entries, is now a non-launching exit-125 stub. Exact
executed source is retained under `retired/` with hashes in
`history-retirement.json`. The current foreground entry is
`/tmp/opencode/qany-qt5-full-20261211/run_qt5_complete.py`; it uses a separate
OBB conversion directory and the native local-source asset transaction before
the focused and complete Qt5 selections. Queueing this retry is not a pass.
Qt6 remains assigned to the user on another machine; wheel work is excluded.

### Qt5 complete retry and environment diagnosis — 2026-12-11

The isolated original OBB conversion and native cache transaction succeeded.
All five focused blockers passed. The complete Qt5 selection then executed
176 entries: 175 passed, one rich-text entry failed, and none skipped,
including internal GoogleTest skip detection. Four independent CPU source
scenarios for the exact car/bus OBB F32 model passed `validate_all.py` without
missing assets or incomplete reasons. This complete attempt remains
`INCOMPLETE`, with collected outer exit 1, under
`/tmp/opencode/qany-qt5-full-20261211/qt5-complete/`.

The rich-text failure was reproduced without the plugin: the visual fixture's
restricted Fontconfig profile resolves the default font to Andale Mono and
changes Qt5 Markdown serialization. With normal host fonts, the unchanged
rich-text assertions passed three consecutive executions and the source
serialization/formatting comparison passed. The visual profile must remain
scoped to visual comparisons rather than the complete behavioral selection.

Direct Chat artifact generation initially selected GGML from `external/lib`,
which lacks the loadable backend modules found in `build_app/bin`. Matching
CTest's effective library order restored generation and all six Chat/VQA
source comparisons. Real point-cloud framebuffer comparisons still failed
before capture: verbose Mesa output identified Conda `libffi` shadowing the
system LLVM dependency (`LIBFFI_BASE_7.0`). A per-reference-process system
library selection and a fresh complete Qt5 run are pending; pixel requirements
and product code were not relaxed. Diagnostic results and collected outer
exit 1 are under `qt5-supplement-2/` in the same evidence directory.

The compiled candidate's exact 1,221-file scoped source snapshot is retained
under `frozen-candidate/`, with source-manifest SHA-256
`968ae9a4ac45e0c449976b1c3859c57ede3cd8957746af4a34e4cab88716bd0c`.
The embedded sample catalog was decoded and matched to that snapshot. Later
unbuilt workspace edits are preserved and excluded from this candidate's
acceptance; they are recorded in `later-unbuilt-workspace-sources.json`.
These focused results do not qualify the latest unbuilt workspace, all GUI
flows, all backends, real external services or all 204 configurations.

### Current Qt5 full registered gate — 2026-12-11

The latest Qt5 `build_app` candidate rebuilt from the qAnyLabeling source scope
and completed the complete registered selection: **176/176 passed, zero
failures and zero skips**. The five focused blocker checks also passed. The
exact YOLOv8n car/bus OBB F32 conversion passed four CPU source-reference
scenarios. All 36 recorded candidate steps passed, including the frozen
upstream configuration, cuboid, document, shape-batch and tagging comparisons;
three repeated point-cloud geometry renders with zero differing pixels;
Chat/VQA and PP-OCR workflow comparisons; and the YOLOv5s/MobileSAM ONNX
composition comparison. The Qt5 build options, test counts, logs, comparison
reports and artifact/source identities are retained under
`/tmp/opencode/qany-qt5-full-20261211/qt5-current/`.

The guarded runner's **overall receipt remains INCOMPLETE** (collected outer
`paseo-heavy` exit 1). Its strict source-identity check detected one shared-tree
change after the build in
`core/AICore/src/tasks/multi_view_recon/multi_view_recon_graph.cpp`: 18 added
progress-log lines and no deletions, owned by another workspace. No
qAnyLabeling source or test references that multi-view owner. The qAnyLabeling
plugin, AICore library and test binaries had identical hashes before and after
the gate. The evidence therefore supports a PASS for the tested Qt5 candidate
artifacts, but does not certify that unrelated post-build source edit as part
of the build. The source-drift adjudication records both conclusions without
converting the strict runner's INCOMPLETE receipt into a pass.

This closes the local Qt5 registered-test and selected comparison gate for
that rebuilt candidate. It does **not** close all original-model numeric and
quantization rows, every backend, external live services, the full 204-config
acceptance matrix or native host delivery. Qt6 acceptance remains assigned to
the user on another machine, and Python wheel work remains outside this
workspace. The separate `test_qyolo_tracker` test for the shared
`tracking_base` owner is outside qAnyLabeling's 176-test CTest selection. Its
one-slot run was interrupted before acquiring the shared heavy-task slot, so
that supplemental test remains queued and untested; it is not counted as a
pass. The qAnyLabeling original BoT-SORT workflow itself passed in the full
selection.

### Retired translation pointers and current source-role backlog — 2026-12-11

The Chinese, Japanese and Korean Qt catalogs contained two messages that no
longer exist in the plugin source; both pointed to the retired `TODO.md` and
described settings that the current source no longer exposes. Those six
unreferenced translations were removed. All three TS files parse as XML and
the repository-relative Markdown links resolve. Rebuilding
`QANYLABELING_PLUGIN` to regenerate its translation resources is queued with
the supplemental `test_qyolo_tracker` run and has not yet been executed.

The current 17 unbound original configuration roles, owners and blocker reasons
are now recorded in the final section of `MODEL_MATRIX.md`, tied to the frozen
204-row acceptance snapshot. The zero-of-204 fully accepted status is unchanged.
Retired `TODO.md`, `TODOS.md` and `TODOS2.md` names in dated history are
explicitly identified as provenance only; current work is tracked from this
audit's open-scope index and the model-matrix source-role section.

### Qt5 translation-resource and shared-tracker follow-up — 2026-12-11

The previously queued Qt5 follow-up has now rebuilt `QANYLABELING_PLUGIN` and
`test_qyolo_tracker` from `build_app`, then run the plugin test and shared
tracker test serially. Both CTest entries passed with zero failures and zero
skips, and the actual outer `paseo-heavy` command exited 0. The run was pinned
to CPUs 0–5, used build parallelism 4 and CTest parallelism 1, and rechecked
that the three edited translation sources did not change during execution.
This closes the supplemental build/test item only; the preceding complete
registered Qt5 selection still has its separately recorded strict
source-identity result, and original-model, service, full-204, Qt6 and native
delivery acceptance remain open. The first attempt is retained as
`INCOMPLETE` because the wrapper incorrectly treated normal `SystemExit(0)` as
an error and the outer launcher found an unreaped child; it is not counted as
a pass. The corrected entry and successful receipt are
`/tmp/opencode/qany-qt5-full-20261211/qt5-followup/run_plugin_tracking_gate.py`
and `/tmp/opencode/qany-qt5-full-20261211/qt5-followup/attempt-2/receipt.json`.

### OCR Skip Detection toggle interaction — 2026-12-11

At frozen upstream `52017c623014d5c8f23bce90761d9f1df9a8a9e1`,
`auto_labeling.py:987-1001` makes the checkable Skip Det state affect the
ordinary prediction action, `auto_labeling.py:1894-1910` updates its On/Off
caption and active color without running inference, and
`auto_labeling.ui:425-430` defines its initial Off/checkable state. The plugin
now follows that interaction: toggling is state-only; ordinary Run uses
existing rectangle, rotation and polygon annotations for OCR, and toggling off
restores normal detection. The focused v4 GUI test exercises a rectangle and
fractional polygon, unselected regions, a protected locked shape, persistence,
and undo/redo; v5/v6 and rotation GUI cases are not covered by this run.
Wave 1 subsequently aligned the explicit `shape.selected` filtering in all
three upstream adapters: only selected, visible, unlocked supported regions
reach region recognition; unselected and protected shapes remain untouched.
The updated real-model `test_qanylabeling_ocr_run_path` covers selected-only
recognition, unselected preservation, locked protection and toggle-off restore
(`/tmp/opencode/wave1/ctest-clean.xml`, 8/8 focused tests, outer exit 0).

The selected catalog preset gates the behavior by upstream model family:
PP-OCRv4, v5 and v6 use existing shapes, while the Japanese PP-OCRv3 preset
keeps normal detection even when the persistent toggle is on. Custom imports
retain their catalog preset identity and therefore follow the same allowlist.

The current Qt5 candidate rebuilt `QANYLABELING_PLUGIN` and
`test_qanylabeling_run_path` with build parallelism 4, then ran
`test_qanylabeling_ocr_run_path` with CTest parallelism 1 under the shared
`/home/ludahai/.local/bin/paseo-heavy` slot. Wait job
`21365c4a-b741-459a-98a7-16804ccfda5c` collected outer exit 0; the test passed
1/1 with zero failures or skips and exercised the real CPU OCR model. The
slot event log shows this run finished before the other workspace's queued
heavy task acquired the slot. Logs and JUnit evidence are under
`/tmp/opencode/qany-ocr-toggle-20261211/guarded-verified/`; the resource
convergence record retains the earlier unguarded attempt as INCOMPLETE and a
separate failed compile attempt as INCOMPLETE. This closes only this OCR
interaction slice; Japanese v3 and v5/v6 GUI behavior, rotation GUI geometry,
source screenshot comparison, remaining OCR accuracy/backend rows, and the
overall 204-config parity remain open.

The functional preset-family implementation passed the same focused Qt5 CPU
test before a formatting-only source adjustment; the final formatted source
and test target rebuilt successfully. A second test against those final
artifacts was queued behind other workspaces' shared heavy jobs and safely
interrupted before acquiring the slot (outer exit 143, no CTest child). That
last test is INCOMPLETE, not a pass; both run receipts and the resource
convergence record distinguish the earlier controlled pass from the canceled
post-format rerun.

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

The original-source prerequisite is satisfied for both requested families:
`/tmp/opencode/phase3a/acquisition.json` pins the four release files;
`inventory.json` records their full ONNX graphs and signatures; both reference
manifests contain seven independently executed frozen-source CPU cases.
Med2D's actual executed resize is OpenCV linear interpolation: the positional
third argument in the frozen Python call does not select nearest interpolation.
The native port preserves float64 normalization before F32, independent x/y
prompt scaling, 256-pixel positions, all twelve medical adapters, four decoder
mask candidates with source selection, and original-size restoration.
It neither aliases ordinary 1024-pixel SAM weights nor routes inference through
ONNX. Only the offline converter uses ONNX.

| Backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum decoder-logit absolute error | Maximum score absolute error |
|---|---|---|---|---|---|
| CPU F32 | 0.999967266775777 | 0.999999999998623 | 2.78279185295105e-06 | 0.000400543212890625 | 1.96695327758789e-06 |
| CUDA F32 | 0.999967266775777 | 0.999999999999524 | 2.19885259866714e-06 | 0.00037384033203125 | 4.17232513427734e-07 |

Mask IoU passes the >=0.99 gate in every CPU and CUDA case. Preprocessing is
exact; decoder logits and scores are compared directly in addition to final
masks. Temporary diagnostic exports live only in the receipt build under
`/tmp/opencode/phase3a/diagnostic/`, never in the public ABI. The production
`build_app/bin/libAICore.so` independently passes final-mask/score/cache/
cancellation/reload checks on both CPU and CUDA. Additive model enum value 5
preserves all previous enum values, public struct layouts and signatures.

The loaded Qt5 plugin follows existing `sam3-pvs` routing, exposes the model in
the single catalog-driven picker, maps `sam_med2d` custom YAML recipes, and
uses embedded prompts. Real point/box results match reference contour geometry
at polygon raster IoU 1.0. Focused gate: eight CTests, zero failures, zero skips,
outer exit 0, owned children reaped. See `ctest-qt5.xml`, `final-gates-v3.log`,
`cuda-gate-v2.log`, `cuda-production.log` and numeric receipts in
`/tmp/opencode/phase3a/`; exact source/GGUF pins are appended to MODEL_MATRIX.md.

This does not close Vulkan, quantization, Qt6/platform, installed-wheel,
complete visual/gesture parity or the full benchmark-owned model matrix.
The local F32 catalog URL remains empty until publication. No benchmark/CMake
source was modified; the external CTest overlay proves the new run path but
is not durable test registration. Earlier failed attempts remain retained,
including a stale CUDA runtime lacking `cudaLaunchKernelExC`; the successful
CUDA runs explicitly select `/usr/local/cuda-11.8/lib64` and assert the resolved
backend is CUDA rather than accepting CPU fallback. GPU audits show no foreign
compute processes before and none after successful comparison.

Next dispatch is Phase 3A.2 EdgeSAM: consume the pinned pair and existing
`references/edge_sam/manifest.json`, lower its own RepViT encoder and decoder
contract, implement the frozen stability-score selection/crop/resize, then
repeat the independent numeric, lifecycle and plugin gates. Do not relabel
Med2D or ordinary SAM weights as EdgeSAM.

### Phase 3A.2 plain EdgeSAM parity — 2026-12-11

The preceding EdgeSAM handoff is now implemented for `edge_sam-r20231213`,
using frozen upstream `52017c623014d5c8f23bce90761d9f1df9a8a9e1`. This covers
plain EdgeSAM only; Chinese-CLIP composition remains separate. Exact source
SHA-256 values are encoder
`8d35ad4c6618f8a0ee9bade08920e266759e3f33fe15cb2d2b3655359e3fad26`
and decoder
`bb4eb4f915ad63ef48a5903a1f0db3019bc7055c17076feffe857f5e17bc59b6`.
The 38,247,808-byte, 387-tensor F32 GGUF SHA-256 is
`d6109b200bd3cd35446d3e78050f6f6714e8a72f6d60a5da8ae1dabf736642bd`.
Converter source validation and tensor round trips pass; catalog URL stays NULL.

| Backend | Minimum mask IoU | Minimum embedding cosine | Maximum embedding absolute error | Maximum all-candidate logit absolute error | Maximum raw IoU-head absolute error | Maximum stability absolute error |
|---|---|---|---|---|---|---|
| CPU F32 | 1.0 | 0.9999999999976039 | 3.5762786865234375e-06 | 9.72747802734375e-05 | 5.960464477539062e-07 | 0.0 |
| CUDA F32 | 1.0 | 0.9999999999971668 | 4.0531158447265625e-06 | 9.822845458984375e-05 | 5.960464477539062e-07 | 0.0 |

These are direct comparisons against all seven independent frozen CPU ORT
fixtures, not backend-to-backend agreement. Encoder preprocessing is exact;
all candidate logits, raw IoU predictions, exact stability ratios and selected
masks are checked. The native RepViT-M1 encoder and prompt/two-way decoder
preserve the frozen resize/padding/prompt/crop/threshold contract. Selection
uses stability at thresholds +1/-1 rather than the raw IoU head. Enum 6 is
strictly additive and production remains a single `libAICore` with public C ABI.

Production CPU and explicit resolved CUDA0 both pass final-mask/score/cache/
content-reset/two-image-reset/cancellation/reload checks. Pre-request and
in-flight cancellation return no stale result. GPU audits are empty before/
after, with CUDA 11.8 libraries selected explicitly. The loaded Qt5 plugin's
real point/box polygon IoUs are 1.0; nine focused CTests pass with zero failures,
zero skips, outer exit 0 and owned descendants reaped. All heavy work was
serialized through `paseo-heavy`, builds -j4, tests -j1 and inference <=4 threads.

Evidence: `/tmp/opencode/phase3a2/report.json`, four numeric receipts,
`ctest-qt5.xml`, `final-gates.json`, `final-gates.log`, `source-checks.json` and
`preservation.json`. Original ONNX inventory/reference manifests remain under
`/tmp/opencode/phase3a/`. The staged patch is byte-identical. A prior audit found unchanged unrelated
benchmark/CMake sections; later concurrent benchmark/wheel/workflow/depth edits
are reported and retained without modification by this task.

Acceptance remains limited to local CPU/CUDA F32 and Qt5 prompt geometry.
Qt6 SDK/build trees remain unavailable; no cross-platform/Qt6, Vulkan/Metal,
quantized, installed-wheel, full visual/gesture or published-artifact acceptance
is asserted. External CTest registration is a local receipt, not durable
registration in the CMake/benchmark owners. Next work must preserve this plain
EdgeSAM boundary before independently qualifying any Chinese-CLIP composition.


### Phase 3A.3 EfficientViT-SAM L0/L1 execution receipt — 2026-12-11

Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
This receipt covers `efficientvit_sam_l0_vit_h-r20230920` and
`efficientvit_sam_l1_vit_h-r20230920` as separate original exports. Enum value 7
is additive in both SAM owners; values 0–6, public C struct layouts and function
signatures are unchanged. All production inference remains in one `libAICore`
ggml runtime; ONNX Runtime is used only for independent offline references.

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

Independent references use the frozen CLRNet methods and frozen Shape class
with CPU ORT (four threads), not native output as truth. The configuration SHA
is `cf027f719e799464550ff35f74774eb81c5503961b4f0493a3221839bb506e3d`.
`references/clrnet/manifest.json` pins source, configuration, demo road image,
Shape implementation and NPZ payloads. Fixtures capture raw output, softmax,
NMS inputs/indices, all spline samples, restored lane arrays and the actual
AutoLabelingResult shapes for 1280x720, 917x503, blank and padded-stride input.

A source-level detail overrides the requested word "cubic": frozen
`cv2.resize(image, self.input_size, cv2.INTER_CUBIC)` passes INTER_CUBIC as the
third positional **dst** argument. Its executed interpolation is default
INTER_LINEAR; an explicit byte comparison confirmed equality to LINEAR and
inequality to CUBIC. The port preserves executed frozen behavior: canonical
1280x720 resize, top-160 crop, 800x320 resize, BGR /255 NCHW. It implements
softmax >= 0.4, exact 72-offset/71-strip lane-distance NMS (50 px, maximum five),
not-a-knot spline sampling at 710..160 and original integer coordinate
restoration. Native typed lanes remain separate from bounding-box results.

Frozen shapes are **line**, not linestrip, label `lane1`, `lane2`, etc., sorted
by first canonical integer x; only the first and last restored lane points
are emitted. Frozen Shape has flags `{}`, score `None`, group_id `None`. The
plugin serializes group_id as null and omits the unset score. The first Qt5
attempt exposed a reference adapter missing the frozen default group_id;
replacing that adapter with the actual frozen Shape capture corrected the
reference. That failed attempt remains in `attempt-qt5-reference-default/`.
No production shape assertion or numerical tolerance was relaxed.

All four fixtures pass CPU and physical CUDA0 raw/score/count/full spline/
restored-point/end-point checks. Worst CPU raw error is 3.8146973e-6 and spline
error 0.000191460 px; worst CUDA0 raw error is 1.0251999e-5 and spline error
0.000556380 px. Restored integer points match exactly. Negative input returns
zero lanes; stride equivalence, repeat/reload determinism, no box leakage,
error clearing and valid_fields=23 pass. Detailed score errors and every point
are in `clrnet_numeric_receipt.json`, `cpu-final.json` and `cuda-full.json`.

The production AICore/plugin/contract/run-path targets build successfully.
Loaded Qt5 CLRNet RGBA sidecars (`plugin-sidecars/`), the eight-case C ABI
contract and loaded RTMDet regression each pass three consecutive CTest runs:
`ctest-qt5.xml` has 3 registrations, 0 failures, 0 skips. CUDA RTMDet numeric
regression also passes. The final heavy wrapper exits 0, selects CUDA 11.8
libraries explicitly, audits no GPU compute clients before/after, asserts
CUDA0, rejects GPU compute fallback and reaps its owned Xvfb/children. Explicit
host selector/shape boundaries are retained; they are not device fallback.

UPN config SHA is
`31c5d1b5b4781b67230b040800714687dc659185e6ea81c3f6419f717749e59e`.
Checkpoint/source/architecture inventories are complete in `upn_inventory.json`;
CPU reference execution is **blocked before construction** by missing external
`chatrex.upn` and `mmengine`, with exact ModuleNotFoundError traces. Frozen
UPNWrapper is also initialized with "cuda". A custom CUDA operator failure was
not observed or claimed: imports prevented reaching that code. A pure-PyTorch
CPU fallback needs the exact external chatrex revision, dependencies and an
audited deformable-attention CPU implementation; changing device alone is
insufficient. `references/upn/manifest.json` explicitly records requested
coarse/fine positive/negative/stride cases as unavailable, not passed.

Limits: the mandatory production Qt6 gate remains unverified (missing 6.4/6.10
trees; stale standalone cache source/prefix). No cross-platform, Vulkan/Metal,
quantized, wheel, published-asset, full existing family matrix or dedicated
custom-YAML execution result is implied. Historical DWPose tie limitations
remain unchanged. The final handoff separates these from passed Qt5 evidence.

### Phase 3D.1 — InternImage-L native classification status (2026-12-12)

The frozen `internimage_l_22kto1k_384-r20230520` source/config were read from revision `52017c623014d5c8f23bce90761d9f1df9a8a9e1`; config SHA-256 is `95cb2911508312d4c99280475a2f21bbdd3a13fea8bc48912aa09426a273dd8b`. Its acquired ONNX uses opset 16, the default domain, and decomposes DCNv3 into standard operations including 37 `GridSample` nodes. CPU ORT loads it, so the conditional Chinese-CLIP implementation pivot does not apply. Inventory and independent CPU fixtures are recorded at **unavailable receipt E011** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and **unavailable receipt E013** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

The native classifier/typed C ABI/plugin wiring is not accepted as complete. CPU numeric parity fails materially (maximum absolute logit error 13.7780323; cosine 0.999813864; maximum probability error 0.198199868). CUDA0 is physically selected, but execution fails at `CONV_2D` GPU support. No full numeric, plugin end-to-end, or zero-device-fallback pass is claimed. See **unavailable receipt E014** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) for machine-readable status and outstanding gates. The separately acquired Chinese-CLIP readiness inventory and CPU ORT fixtures are recorded at **unavailable receipt E009** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and **unavailable receipt E012** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)); this family remains unimplemented.


### Phase 3D.1 verification update — 2026-12-12

The completed rebuild of `AICore`, `QANYLABELING_PLUGIN`, `test_dfine_capi_contract` and `test_qanylabeling_run_path` exited 0 (`/tmp/opencode/phase3d1/build-acceptance-20261212.log`). The current production library passed all four frozen CPU ORT fixtures: worst max-absolute logit error `1.7166138e-5`, minimum cosine `0.9999999324`, worst softmax error `1.4305115e-6`; timing `valid_fields=23`, padded-stride equivalence, determinism, error clearing, reload and typed-result checks passed (**unavailable receipt E010** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json))).

The C ABI contract and loaded Qt5 run-path CTests passed serially, 2/2, zero failures and zero skips. Formatting, staged/unstaged `git diff --check` and Python compilation passed. `graph.cpp` now materializes convolution views, uses the contiguous depthwise initializer layout, gates strict `SUM_ROWS` to 256-wide rows and uses folded 3D axis handling; temporary `AICORE_DFINE_DEBUG_*` hooks are absent.

CUDA0 acceptance remains incomplete. The required preflight found external GPU compute clients before inference, so no new CUDA probe was launched; an earlier attempt ended in a generic ggml CUDA error inside `CONV_2D`, without a numerical result. We did not terminate external processes. CLRNet/RTMDet/RTMO regression reruns, loaded Qt5 `--internimage` sidecar inference, and owned Xvfb/child cleanup receipts are also not established. Production Qt6 6.4/6.10 remains unavailable. Chinese-CLIP inventory and independent ORT fixtures remain ready for Phase 3D.2. Machine-readable current evidence is in **unavailable receipt E014** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).


### Phase 3D.1 final CPU / CUDA0 / Qt5 receipt — 2026-12-12

This receipt supersedes the incomplete Phase 3D.1 entries above; their failed logs and receipts remain archived under `/tmp/opencode/phase3d1/before-fix/`. Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`. InternImage-L uses standard ONNX opset 16 with 37 `GridSample` nodes. The exact local source-F32 GGUF keeps its catalog URL NULL. All 854 original initializer payloads (835 F32 and 19 int64) match their source SHA-256; all 1000 class names and classification metadata match the frozen YAML.

Production `libAICore.so` SHA-256 `1b40aeb7a854224b987c91fc6844703b306aa0478deec98ba079c5e522265f84` passes all four independent CPU ORT fixtures on both CPU F32 and physical CUDA0 F32. CPU worst logit error is `1.71661377e-05`, minimum cosine `0.9999999324`, and worst probability error `1.430511475e-06`. CUDA0 values are `1.525878906e-05`, `0.9999999271`, and `1.25169754e-06` respectively. The unchanged gates are 0.001 / 0.999999 / 0.0001. Exact top-1/top-5 IDs and names, one-hot flags, zero generated shapes, replace=false, padded stride, determinism, error clearing, reload and timing valid_fields=23 pass. Every executable device graph node is pinned to and checked against CUDA0; device-compute CPU fallback is rejected.

All four production/plugin/test targets rebuild with -j4. CLRNet and RTMDet/RTMO each pass four fixtures on CPU and CUDA0. The final five CTests pass serially with zero failures and zero skips: the C ABI contract, general loaded-plugin run path, and real Qt5 InternImage, CLRNet and RTMDet/RTMO inference. InternImage sidecars contain exactly 1000 one-hot flags, preserve seeded manual shapes and metadata, and remain deterministic on repeat. All heavy steps run serially through paseo-heavy with at most four inference threads and CTest --parallel 1. CUDA explicitly selects `/usr/local/cuda-11.8/lib64`; before/after compute-process audits are empty. Owned Xvfb is terminated and waited for. Commands, exit codes, numeric receipts, sidecars, JUnit, source checks and preservation audit are linked from **unavailable receipt E014** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Qt6 6.4/6.10 production trees remain unavailable; cross-Qt-major acceptance is unverified. Chinese-CLIP assets, inventories and independent CPU ORT text/image/crop plus EdgeSAM composition fixtures are ready for Phase 3D.2; no native Chinese-CLIP completion is claimed. No benchmark, CMake, ggml patch, quantized-model, wheel, Vulkan/Metal or performance result is added by this receipt.

The old Conv_1022 intermediate diagnosis is invalid: reading unmarked intermediate storage after full graph execution observes gallocr scratch reuse. Final acceptance uses independent end-to-end frozen-source outputs. The plugin result contributes zero new shapes while its sidecar preserves existing shapes under replace=false.

Final source checks pass: `clang-format --dry-run --Werror`, staged and unstaged scoped `git diff --check`, and `py_compile`. The preservation audit checked 17449 tracked files and confirms the staged index is byte-identical; unrelated work is preserved. The final outer runner exits 0, and its observed owned descendants leave zero leaked processes (`owned_children_final.json`).

### Phase 3D.2 — EdgeSAM + Chinese-CLIP native acceptance (2026-12-12)

Frozen upstream remains `52017c623014d5c8f23bce90761d9f1df9a8a9e1`.
This receipt supersedes the Chinese-CLIP readiness-only entries above. The
four original assets retain their independent SHA-256 pins:

| Original asset | SHA-256 |
| --- | --- |
| Text ONNX | `565940ae5288431e6a70c80b823217901fc18db5ba1e0eecc7fd3ae8eed40c8c` |
| Text external data | `42cafb2217d7cba53b23f51ff4deacad4a322c120c4e32b5a4630dd5c83767a2` |
| Image ONNX | `dacc8b470ac8ec454f1e57bfa9df3f5f7da05907e58f5ecf8c1f33501eacdf87` |
| Image external data | `41ca7f726a18f3dcd678178c5fe4effbb6036fafd6743742112d9ee797ea54cf` |

The paired typed C ABI, tokenizer, embeddings and class cache live in the
existing D-FINE runtime. qAnyLabeling consumes the public C API, uses the
selected GPU device for both towers, preserves first-contour inclusive crop
semantics and attaches `cache_label` for rectangle/rotation. Polygon output
retains its original label. Imported recipes validate ViT-B-16, both native
roles and ordered class names; persisted recipes retain both paths. Five
new messages are translated in all three existing language catalogs.

Conversion is pinned to ORT 1.28.0 and onnxsim 0.4.36. The frozen reference
uses ORT's optimized graph: 25 text `SimplifiedLayerNormalization` nodes carry
epsilon 1e-5, unlike the unfused source's F16 epsilon. This difference caused
the initial raw-embedding gate failure and was isolated with independent GPU
arithmetic. Conversion serializes the portable optimized graph without
executing CPU inference, disables private NCHW/transBatchB fusions, decomposes
normalization/Gemm and preserves F16 activation-rounding casts. Original F16
weight values are promoted exactly to F32; all 350 non-scalar source weights
pass a payload audit (198 text, 152 image), including two deterministic text
gathers and 37 image transposes. No reference or tolerance was relaxed.

The native image/text GGUF SHA-256 values are respectively
`7e1d3bf0c3804e76910cfd54e1860eb0b1a140dadda144663112e25291154b9c` and
`d41fef580203df3138f7c33ee7a14a0d8450e1d8384676e77dc9bb9d49539330`.
Their catalog URLs remain NULL. This is exact source-weight storage plus
explicit source activation semantics, not provider-independent equivalence to
an unoptimized ONNX graph or a new quantization claim.

Both physical CUDA0 and Vulkan0 pass the unchanged strict gates against
the frozen manifest SHA-256
`a1ac3081bf898f86e4abbb16a440fdabd372c1beb346406eaa0e9216abf96315`:
raw <= 0.001, cosine >= 0.999999, normalized/probability <= 0.0001. The
six text prompts, two natural images and positive/negative EdgeSAM crops pass;
argmax class IDs match exactly. Stride, determinism, error clearing, class
cache clearing, reload and timing ABI/mask 23 checks also pass. Both native
towers reject device-compute CPU fallback. These new runs use GPU inference;
the independent CPU ORT outputs are historical frozen fixtures.

Three serial rounds of the four loaded Qt5 plugin modes pass (12/12, zero
failures/skips), including all six EdgeSAM+CLIP geometry/output scenarios,
actual add/remove-point actions, cached labels and sidecar preservation.
An initial negative-click fixture used a nonexistent action identifier;
direct mask comparison proved the production masks exact, and the fixture
now activates the existing shortcut ID and checks prompt polarity/position.
Geometry/reference assertions remain unchanged. C ABI contracts and four
CUDA fixtures each for InternImage, CLRNet and RTMDet/RTMO pass as well.
Failed attempts remain archived. Commands, library/source provenance,
JUnit, GPU audits and reaped Xvfb receipts are linked from
**unavailable receipt E015** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Qt6 is statically reviewed only under the revised task scope. This receipt
does not imply Metal execution, quantized/wheel delivery, complete visual
parity or the full family matrix. The four fixture-specific plugin modes
currently use a local CTest overlay; persistent registration remains pending
final integration. No complete-repository preservation claim is made from
the scoped baseline while other workspaces are concurrently active.

### Phase 3Q — cloud adapter static and local protocol receipt (2026-12-12)

Against frozen upstream `52017c623014d5c8f23bce90761d9f1df9a8a9e1`,
Grounding DINO API now matches the actual RGB-to-OpenCV PNG channel order,
first-poll wait and final-attempt timeout. Remote requests preserve source
file bytes even for unknown long extensions (JPEG MIME fallback), retain
image prompt whitespace and model-specific normalization, and strip trailing
video prompt periods across models. Cutout validation precedes output-folder
creation. Clean SSE completion handles an unterminated final line. The window
passes the original remote text to its existing client owner.

All four registered Qt5 local CTests pass in each of three serial rounds:
`test_qanylabeling_grounding_dino_api`, `test_qanylabeling_remote`,
`test_qanylabeling_remote_controls`, and `test_qanylabeling_remote_marks`.
There are twelve executions, zero failures and zero skips. These receipts
use local TCP protocol mocks, as authorized by the revised scope; they do
not establish real service availability or remote model inference parity.
Static anchors, command logs, JUnit and library provenance are linked from
**unavailable receipt E022** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). Qt6 is reviewed statically
only; no Qt6 runtime or full visual acceptance is implied.

### Original YOLOE MobileCLIP and SAM3 tokenizer differential receipts (2026-12-13)

The original MobileCLIP-B(LT) vocabulary names its boundary tokens
`<start_of_text>` / `<end_of_text>`. The existing shared GKD tokenizer now
resolves either vocabulary convention through lookup, rejects absent boundary
keys and clears initialization caches. Literal old-style boundary strings
are treated according to the loaded vocabulary. Independent original PyTorch
CUDA references and both native GPU backends pass all ten cases, including
empty input, Chinese, accented text, HTML, literal special-token strings and
truncation. All 77 token IDs match. Native string/token encoding, repeat and
reload are exact. CUDA0 and Vulkan0 each execute 485 GPU nodes with no CPU
nodes; maximum embedding errors are 1.1921e-7 and 2.5053e-7, respectively.
Receipt: **unavailable receipt E021** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). The four original
YOLOE detector and visual-prompt modes are not covered by this text receipt.

The SAM3 tokenizer now implements the frozen Python standard-regex behavior,
including Unicode word groups, double HTML5 entity decoding, whitespace
collapse, lowercase and overflow rejection. The existing PPOCR decoder/table
move to the core helper instead of maintaining another entity implementation.
C API wrappers contain tokenizer exceptions and support null text for box-only
input. All 26 independent frozen-source text cases pass in
[preserved phase3q-original-assets-01/tokenizer-comparison-01.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/846c8208d402198573a94284df4337bea3770f2eb86d871e94023a12d134aa51.json). This
text-only comparison does not establish the six-role SAM3 model comparison,
PPOCR editor regression, visual parity or installed-wheel acceptance.


### Original GeCo runtime, registration and HTML editor closure (2026-12-13)

The original GeCo/SAM-HQ migration passes its frozen independent CUDA-source
reference on native CUDA0 and Vulkan0. The GGUF SHA-256 is
`9007b74ba30c03e335cd5624cc1cdc87deb4fbd05b40b7f2d440200d90d628d5`;
reference manifest SHA-256 is
`d85e8e9ab40b7dadb2073e14b10adc58e78f86b72838afd079e2fb724ef44687`.
**unavailable receipt E016** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) reports maximum encoder feature
error 3.4333e-5, minimum cosine 0.9999999999980467, candidate box error
1.4902e-7, candidate score error 1.9074e-6 and final box error 8.7739e-5 pixels.
`geco_vulkan_11.json` reports 4.1485e-5, 0.9999999999882755, 4.1724e-7,
2.4084e-6 and 4.3107e-4 pixels, respectively. All three cases have exact
filtered counts, including the frozen decoder's nonzero blank-image output.
No learned or graph computation falls back to CPU.

The common typed counting ABI, clear/reload/cancel, stride, encoder cache and
timing checks pass. Build-tree Python bindings pass on both GPUs. Five real
loaded Qt5 plugin scenarios pass in three consecutive rounds with zero skips;
InternImage, CLRNet, RTMDet/RTMO and Chinese-CLIP CUDA regressions also pass.
The full receipt is **unavailable receipt E018** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Persistent registration is separately exercised through `validate_all.py`'s
`sam3-geco-original-gpu` scenario on both backends with two stability runs
each: **unavailable receipt E019** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). Its original
reference and local-only model are hash-pinned, GPU audits are empty and
adopted workers are joined. Earlier unsuccessful attempts are retained.
The desktop resource cap precludes controlled performance claims.

The shared HTML5 decoder/PPOCR table editor additionally passes all 5,284
differential fixtures and three editor/upstream-comparison rounds, zero
failures/skips and complete Xvfb cleanup, in
**unavailable receipt E017** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). This closes the
preceding tokenizer receipt's editor regression item. Neither receipt implies
SAM3 six-role parity, quantized-family acceptance, complete visual parity or
installed-wheel delivery. Qt6/Metal remain static-only scope.

### Continuation: static delivery gaps (2026-12-13)

The pinned Metal source and ordered patches contain no GRID_SAMPLE support;
InternImage's DCNv3 graph therefore remains unsupported on that backend.
Evidence: **unavailable receipt E007** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). Qt6 source review
is recorded in **unavailable receipt E023** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)); the three existing
mouse-position call sites now use the shared compatibility helper, while
their Qt5 regression is pending. No Qt6 build or Metal execution was run.

**unavailable receipt E030** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) records a separate delivery
gap: the D-FINE Python facade has no pose, lane, classification or paired
Chinese-CLIP methods, but its generic `detect` recipe matches six assets for
those stages. Native model acceptance does not close these missing wheel
surfaces. The ongoing GRID_SAMPLE rebuild and fresh GPU model regression
must also finish before any new runtime acceptance is recorded.

### GRID_SAMPLE rebuild and independent GPU truth (2026-12-13)

The AICore rebuild and both selected patch-manifest replays pass in
[preserved opencode/operator66.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/735da0d452f65c9a8035f9cc0caef3c692eac4a22d162b21fab2324f9cdf386d.json). The four-case independent
operator matrix subsequently passes on physical CUDA0 and Vulkan0 in
**unavailable receipt E004** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)): all eight maximum absolute
errors and RMS errors are zero against PyTorch 2.6.0+cu118, CUDA 11.8 and
cuDNN 90100. The comparison fixes bilinear/zeros/align_corners=False and
retains the original 5e-6 threshold. Inputs exercise ordinary boundaries,
multiple batches/channels, DCNv3 dimensions, singleton dimensions and
nonfinite/out-of-range coordinates.

Every row records zero CPU fallback, exact repetition, offset input/grid
views and rejection of unsupported noncontiguous inputs. Runtime and probe
hashes match before/after; GPU audits are empty and the foreground wrapper
returns success with no unjoined workers
([preserved opencode/operator59.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/44ad66746bf796bb1bf3555c73bcbd28833118ae58c4f81f1e0a05618a4c898c.json)). The preceding failed build
remains archived. This receipt establishes the rebuilt operator only;
three-family original-model regression and permanent GPU regression
registration are pending. The Metal implementation and wheel gaps in the
preceding audit retain their recorded scope.

### Metal GRID_SAMPLE source-gap follow-up (2026-12-13)

The missing operator identified in `/tmp/opencode/metal-grid-static-70/`
now has an implementation in `0068-acv-metal-grid-sample.patch`, registered
in the existing Metal manifest. It uses the current support-query,
pipeline, encoder and upscale-shader owners, accepts contiguous F32
NCHW/NHW2 tensors, and retains zero padding, bilinear interpolation,
`align_corners=false` and view buffer offsets. Safe math is scoped to the
new coordinate helper and kernel; the four weighted samples use explicit
FMA and nonfinite coordinates are guarded before integer conversion.

The complete 27-patch chain passes forward, idempotent, reverse and reapply
verification. The reverse tree equals the pinned archive and the second
forward tree equals the first, with source packaging and dispatch checks
recorded in **unavailable receipt E006** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). No macOS compilation
or Metal inference was performed; older compiler support for the scoped
pragmas and numerical device behavior are unverified. This receipt changes
the earlier source-gap status only and does not certify InternImage or any
other model on Metal. Permanent GPU test registration remains pending.

### Rebuilt runtime: three-family GPU regression (2026-12-13)

The rebuilt runtime now passes the original-reference InternImage, CLRNet
and RTMDet/RTMO scenarios on physical CUDA0 and Vulkan0. Each of the six
scenario/backend rows passes both independent probe invocations, including
the four fixtures, exact result checks, stride, repeat and lifecycle checks.
The frozen references and existing thresholds are unchanged. Evidence:
**unavailable receipt E002** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) and the two backend reports.

Maximum InternImage logit errors are 1.5259e-5 (CUDA) and 3.0518e-5 (Vulkan).
CLRNet restored integer points and endpoints are exact, with maximum spline
error 5.5638e-4 pixels on both backends. RTMDet/RTMO maximum box error is
3.9673e-4 pixels on both backends; maximum keypoint errors are 1.7166e-4 and
2.7084e-4 pixels, respectively. All models retain zero CPU graph fallback.

The runtime, probe, manifest and reference hashes are unchanged across the
run. GPU compute audits are empty and adopted workers exit successfully;
the foreground wrapper also returns zero
([preserved opencode/operator63.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/78ca99021543b40e61dd511f6ab657e48fb08fee045f94d5c87bd61d18a2cd7f.json)). This closes the preceding
three-family regression item for this build. Permanent operator registration,
installed-wheel acceptance and the remaining model families remain separate;
these resource-limited runs provide no performance claim.

### UPN proposal-order diagnostic (2026-12-13)

The earlier Phase 3C.0 inventory describes its historical state; the current
grounding session now contains the UPN graph. Its numerical acceptance remains
open. Analysis of the saved CUDA source trace and native trace 21, without
running a model or changing either trace, is recorded in
**unavailable receipt E029** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)).

Both traces select the same 900 candidates, but two pairs exchange ranks
(576/577 and 682/683). The source scores have no exact ties within the selected
range. Maximum score error is 1.7405e-4. Aligning the saved initial references
by candidate identity reduces maximum box error from 0.3672174 to 3.8147e-6.
This isolates a discrete amplification of upstream score differences; it does
not establish that the original gate is unattainable or permit reordering
native results to match the reference. Coarse/fine end-to-end CUDA and Vulkan
acceptance still require the native computation to pass the unchanged gates.

### SAM3 PCS host computation found by source audit (2026-12-13)

`sam3_precompute_geom_input()` computes learned box, pooled-feature and final
projections plus normalization on the host before uploading the geometry
graph input. The no-box path still executes the final learned projection.
Consequently, counting only that graph's GPU nodes cannot certify the full
PCS pipeline as GPU-only. The source audit and original ONNX topology are
[preserved opencode/sam3-geometry-audit-113.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/486a155727d52c56edb3a7d3dcb4da4e93159518529cbeae28c04a24699eb4a2.json) and
[preserved opencode/sam3-geometry-topology-114.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/944376407e4bf7de6cf892aa5f6c6a0366244599107014cec2de325f4832a3bb.json).

This is static evidence, with no new model execution or numerical pass.
The existing SAM3 geometry owner must absorb these learned operations;
original ROI sampling, label mapping and masked-token packing also need
independent verification before the end-to-end GPU cell can close.

### GPU GridSample contract test and UPN projection diagnostic (2026-12-13)

The registered `test_grid_sample` GPU contract now acquires CUDA and Vulkan by
their backend aliases while still asserting the physical `CUDA0` and `Vulkan0`
handles. Both backend cases pass, with zero skips, in
**unavailable receipt E005** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)); the test covers bilinear zero
padding, singleton inputs, batches, channels, strided storage, and non-finite
coordinates. This repairs the test's device-request spelling after the earlier
failed CTest attempt; it changes no production operator. Metal remains unrun.

A 20-case same-input UPN projection diagnostic is recorded in
**unavailable receipt E028** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). The five GGUF-loaded
projection weight/bias pairs match the pinned checkpoint byte-for-byte. CUDA
`addmm` or `mm` plus bias reproduces each corresponding native layout, while
source convolution differences remain in later levels (up to 1.4038e-3);
changing bias placement alone does not resolve them, and Vulkan is unchanged
by that placement. This rules out mapping errors for these five pairs only.
The diagnostic changes neither source references nor acceptance gates; UPN
coarse/fine end-to-end acceptance remains open.

### Strict F32 square root and division GPU regression (2026-12-13)

The ordered Vulkan patch `0069-acv-vulkan-strict-f32-sqrt-div.patch` implements
round-to-nearest-even binary32 square root and division for explicitly marked
`GGML_HINT_STRICT_F32` nodes. Unmarked operations retain their existing path.
Clean forward, reverse and repeated patch application, the AICore rebuild, and
the foreground wrapper all pass in [preserved opencode/operator96.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/0f82231c603b4121ebf4247e23b25d7b443f5b006cf7a39598281d3e3441b3d6.json).

**unavailable receipt E026** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) records CUDA0 and Vulkan0
checks for square root, division and broadcast division, with 8,192 values per
case. Every strict case matches the independent reference bit patterns (NaN
payloads are compared by classification); all six default-path outputs remain
byte-identical to the frozen pre-patch build. Physical device checks, exact
repetition, zero CPU compute nodes, stable runtime hashes and empty GPU compute
audits also pass. This is operator evidence only; fresh model regression and
installed-wheel acceptance remain separate.

### Post-arithmetic three-family GPU regression and first-C2f evidence (2026-12-13)

The unchanged original-reference InternImage-L, CLRNet and RTMDet/RTMO scenarios
pass on CUDA and Vulkan, with two independent probe invocations per scenario
and backend. The common gate receipt is
**unavailable receipt E003** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)); the authoritative foreground
receipt [preserved opencode/operator103.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/ac71cacfeae7b67f4bbdb207923dd845af596f9f95e6e1718d41cb3f11842e7d.json) records success, worker
cleanup and an empty final GPU compute-process audit. This closes the focused
three-family regression after the strict-F32 arithmetic change for the recorded
runtime hashes. It does not certify an installed wheel, the full model matrix,
visual workflows, Metal, or performance.

The same foreground run also completes the causal diagnostic summarized in
**unavailable receipt E001** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)). For each of YOLOE-v8l fused-text
and unfused-visual models, all 48 examined first-C2f parameter tensors match
checkpoint, GGUF and loaded host/device bytes on CUDA and Vulkan. Instrumented
and production graphs give identical final outputs, and artifact hashes remain
stable. CUDA input, cv1 and channel slices are exact; the first difference is
the first bottleneck 3x3 convolution, including a replay with identical inputs.
This establishes arithmetic drift at that boundary and closes the tested
first-C2f weight-mapping question. It neither excludes downstream defects nor
proves the fixed whole-model bound unattainable. YOLOE acceptance stays open;
references, ranking and numerical thresholds are unchanged.

### SAM3 geometry graph implementation awaiting GPU verification (2026-12-13)

The existing geometry owner now builds box, pooled-feature, position and final
projections, feature sampling and normalization as GGML graph operations. The
old host projection loops and weight readbacks are removed. Prompt preparation
retains only coordinates and sampling metadata. Positive labels use embedding
index 1, and the ROI follows the original `aligned=false` minimum extent of one
feature pixel.

The implementation delta and retained-boundary diagnostic preparation are in
`/tmp/opencode/sam3-geometry-123/implementation.patch` and
[preserved sam3-geometry-123/preparation.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/abff3777898685f901fbf98e2264754233b981f1b37181e108f866404bd5c00c.json). Compilation, original-F32
ONNX comparison on CUDA, native CUDA/Vulkan comparison and complete PCS
acceptance are still pending. The active wheel117 build uses its earlier
immutable source snapshot and cannot validate this later geometry change.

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

### YOLOE all-variant mapping evidence, numerical acceptance open (2026-12-13)

The first-C2f investigation is extended by the independent full audit in
**unavailable receipt E032** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)): all 2,708 source-derived F32
parameter tensors across YOLOE-11s/v8l normal and PF variants match their
GGUF bytes, topology metadata and layer endpoints. Twelve CUDA0/Vulkan0
loading plans verify the bytes of every parameter they actually allocate;
unused parameters are listed rather than claimed as device-tested. Derived
BN/exponential constants use the frozen exporter arithmetic contract.

The authoritative wrapper [preserved opencode/operator136.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/e2a8c4c6e3da85296d3653da4139af4c1c4147609ec5350aa8055a9e0a071be0.json) exits
successfully; artifact hashes remain stable and all recorded GPU compute
audits are empty. No model forward executes and no production source changes
are made by this audit. It excludes the examined mapping errors, but does not
prove the numerical bound unattainable or exclude later semantic defects.
YOLOE numerical, plugin and installed-wheel acceptance remain open with the
original references and thresholds unchanged.

### Translation duplicate removal, static evidence (2026-12-13)

The Chinese, Japanese and Korean resources each contained a second identical
`AnnotationWindow` / `Image Classifier` message. The duplicate without source
location is removed; the located message and every other translation payload
are preserved. **unavailable receipt E027** ([historical absence record](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/unavailable-receipts.json)) verifies
1,717 active messages per language, no duplicate keys, unfinished or empty
translations, matching placeholders and identical source-key sets. This is
static evidence only. Qt5 resource compilation, loaded-plugin behavior and
visual acceptance are not established by this check.

### Qt5 full-key translation verification (2026-12-13)

The focused runtime follow-up in
[preserved translation-qt5-156/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/d59f898a63368581ee101de47112860a1b49c1d75e075ff57746a845d82a9908.json) compiles all three resources and
queries every original context, source and disambiguation key: 1,717 per
language, 5,151 total. Direct `QTranslator` and installed
`QCoreApplication::translate` results match the original translations, with
the missing-key negative control also passing. Source hashes remain unchanged
and [preserved opencode/operator156.foreground.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/8525dd6eb2ae22659b22df300aa4ef0881dab6c196b4ce11f0c1614ace7a4a62.json) records clean success.

The failed literal-roundtrip receipt under `translation-qt5-153` is retained.
Its object-label disambiguation comment is omitted by QM-to-TS conversion,
while the original full-key runtime lookup succeeds in every language. No
source comment was removed to hide this difference. This verifies Qt5 resource
lookup only; loaded-plugin behavior, visuals and Qt6 execution remain separate.

### Installed D-FINE wheel functional validation (2026-12-13)

The WebP/BMP Python image-adapter fix is included in wheel161, SHA-256
`6329d9649f5d82b0f292211962b8dc0db7f66f27cc199afefec44c5bdc2513fc`.
Its 282 native members remain byte-identical to wheel141; the recorded Python
overlay is distinct from the complete frozen100 native source snapshot.
The isolated installation passes 27 focused functional cases on CUDA0 and
27 on Vulkan0, plus 10 image-adapter cases and 18 asset-contract cases, with
zero failures, errors or skips. All nine selected recipes report the requested
physical GPU stages and load native libraries exclusively from the installation.

Evidence: [preserved wheel-dfine-162/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/c983e7e201d54f2c16e581e35c0e1d0a74575b408308237ab59fd5f0ba9bfe9c.json), its backend JUnit and
identity files, and `outer-exit-audit.json`. The latter is checked against the
persistent heavy-wrapper event log: exit 0, clean GPU audits and child cleanup.
The failed157 receipt remains preserved. This closes only the selected wheel
functional scope; original numerical validation is recorded separately, and
full-matrix, visual and publication acceptance remain open.


### Installed-wheel original F32 numerical follow-up (2026-12-13)

Operator163 completes the separate numerical check of wheel161 after the
functional follow-up in operator162. The frozen InternImage-L, CLRNet,
RTMDet/RTMO and Chinese-CLIP probes all pass on physical CUDA0 and Vulkan0,
with two independent processes per family/backend: 16/16 passed, zero
failures, errors or skips. Existing original-framework references, probe
checks and numeric thresholds are unchanged. Each process exclusively loads
the installed wheel's native libraries; all 32 before/after GPU compute
audits are empty. Native artifacts, models and reference/probe inputs retain
their recorded hashes.

Evidence: [preserved wheel-dfine-numeric-163/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/8e5968779ef67902178dfa60eaf44f097edb8be659a4a7dacfdd99cdae211b14.json), `junit.xml`,
per-process `loader.json`, and the independently checked
`outer-exit-audit.json`. The persistent heavy-wrapper event records exit 0,
and the foreground receipt has no remaining children. This qualifies only
these four original F32 probe families in the installed wheel; full-matrix,
quantized, visual, publication and remaining-model acceptance stay open.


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


### Alignment output cleanup and evidence boundary (2026-12-13)

The requested cleanup completed with no deletion errors and reclaimed
66,195,177,472 allocated bytes (61.649 GiB). It removed 1,311 superseded
SAM3 raw tensor files and four obsolete wheel build/staging/dependency
directories. Model assets, frozen references, source, scripts, failure logs,
the final wheel and its installed environment were retained; concurrent
workstreams were excluded. The manifest, protected-path checks, completed
receipt and archived build configuration/logs are retained under
`/tmp/opencode/alignment-cleanup-20261213/`. Removed intermediate outputs
must be regenerated before replay; historical receipts do not certify the
present executability of scripts whose intermediate directories were
removed. This maintenance action does not close any parity or release gate.

### SAM3 raw-image preprocessing and neck evidence (2026-12-13)

Data diagnostic265 identified uint8 resize and float normalization drift in
the old SAM3 image owner. Reusing the shared OpenCV-compatible resize and
float32 reciprocal multiplication removes that drift. Candidate266 matches
all three resized and normalized frozen inputs; build267 succeeds.
Diagnostic268 then exercises the actual raw-image encoder entry using the
existing production-source diagnostic library. All three uploaded inputs
match the frozen bytes, and the encoder outputs equal diagnostic264's
preprocessed-input outputs. Two independent states per image repeat exactly;
each forward executes 3,306 CUDA0 nodes with zero CPU nodes. Artifact hashes,
empty GPU audits, complete child teardown and outer exit zero are recorded.
The finest neck output is exact for every image, as is the bus ViT output;
the other neck levels retain maxima of 1.9073486328125e-5 and
9.298324584960938e-6. CTest passes its 13 internal C API cases without skips.
Evidence: [preserved sam3-raw-production-268/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/a93cbc72ed505bf351fed54858b86a86b12c25ace90c76bddb09112f38f9f887.json),
`foreground.json` and `capi.xml`. This does not qualify public C API model
inference, positional encodings, text/geometry/mask decoding, Vulkan, plugin
execution or full-model acceptance. Frozen references and thresholds remain
unchanged; residual differences are reported rather than declared passes.

### SAM3 text LayerNorm boundary evidence (2026-12-13)

The single-variable source-clone experiment270 retains the original CUDA
reference and all thresholds. The existing ONNX F32 LayerNorm path makes
the first text LayerNorm bit-exact for all nine texts, moving the first
divergent boundary to QKV projection. Both candidate and baseline execute
twice on CUDA0 with exact tokens, repeatable output and clean GPU teardown.
The wrapper exits zero, but the report explicitly has `acceptance=false`
and `production_inference=false`. Subsequent projection differences remain
under investigation; no production text change or complete model pass is
claimed. Evidence: [preserved sam3-text-norm-270/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/faaa84571f9457574f8b6620b0707579b7e060506e063d3bedb13739ee942063.json),
`summary.json`, `source.json` and `foreground.json`.

### SAM3 text QKV first-divergence audit (2026-12-13)

The single-variable QKV GEMM layout experiment271, on top of the existing
LayerNorm candidate, moves the first observed discrepancy to attention
output after projection. First-layer LayerNorm and QKV are bit-exact in
all nine texts. Actual loaded QKV weight/bias bytes match the frozen source
initializers under the declared transpose/identity mapping, respectively.
All cases repeat exactly on physical CUDA0, with zero CPU nodes, clean GPU
teardown and outer exit zero. The report retains `acceptance=false` and
`production_inference=false`; no production text change or full-model pass
is claimed. Evidence: [preserved sam3-text-qkv-271/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/a17060a971016e8842f2d245d2e2ae9a73e9848e4f5e0f474e2a9c06532f7422.json),
`weight-audit.json`, `source.json` and `foreground.json`.

### SAM3 text output projection isolation (2026-12-13)

[preserved sam3-text-outproj-272/report.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/44954d721ed0836ee98af262621962d57080e6ef18b4941b011b458e376e6f2d.json) and `foreground.json` record
a CUDA0-only source-clone diagnostic, nine texts with two exact repeats,
empty before/after compute audits, no CPU model nodes, and wrapper exit 0.
Relative to experiment 271, only the attention output projection receives
the existing ONNX F32 GEMM layout hint. The first LayerNorm and QKV remain
exact; attention output maximum absolute error is 1.9073486328125e-6 and
final text feature maximum is 1.722574234008789e-5. The latter is not a
uniform improvement. No production inference, relaxed threshold, replacement
reference, or full-model pass is claimed.

### SAM3 text scale and masked-softmax isolation (2026-12-13)

The pinned optimized ONNX graph uses attention alpha 0.1249999925494194.
Experiment273 applies that F32 product and captures attention probability
and value-product boundaries separately. Experiment274 additionally uses
explicit F32 scaling and additive masking before the existing ONNX F32
softmax. All first-layer boundaries through the second LayerNorm are then
byte-exact for nine texts; the first remaining captured difference is MLP
FC1. Final features still differ (maximum 1.3083219528198242e-5).
Two forwards per text repeat exactly on physical CUDA0, with zero CPU model
nodes, empty compute audits, complete child teardown and wrapper exit zero.
References and thresholds are unchanged. These are source-clone diagnostics,
not production or complete-model acceptance. Evidence:
[preserved sam3-text-scale-273/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/f0172e5dfc7a9d051b7a707692b193a78bbbd3f31b407eb2bc8465947c17e772.json),
[preserved sam3-text-softmax-274/summary.json](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/objects/388db4b05e994ec104a652cbe38a8c65d73600d5cec7db07c422bf9b70663db8.json) and their foreground receipts.

### Evidence availability and acceptance stages (2026-12-14)

The current receipt availability audit found 30 present and 32 unavailable
unique JSON paths in its bounded scan of recent documentation. A missing
receipt cannot certify the current source, and its cause is not established
by absence alone. Historical text remains unchanged; unavailable citations
are excluded from current acceptance. Surviving receipts, producer scripts,
source snapshots and the audit are now preserved in the content-addressed
index at
`~/cloudViewer_data/validation/qanylabeling/20261214-nine-findings/index.json`
(120 saved artifacts, 32 unavailable entries). Saving the evidence does not
rerun or expand its original scope.

The static inventory now emits per-configuration qualification stages. The
185 complete declarations among 204 registrations establish source-binding
declarations only; production consumption, GPU numerical, plugin, wheel and
release fields remain `not_established`. Historical wheel163's 16 selected
F32 checks and the workflow's 176 selected Qt5 tests do not constitute a
current complete-candidate pass. In particular, the historical workflow's
strict foreground wrapper exited 1 after source identity drift, so its
overall result remains incomplete despite passing selected binary tests.

Independent workflow/protocol/training tickets no longer wait for the entire
original-model numerical ticket. Current unresolved numerical owners remain
SAM3 text/PCS, original YOLOE convolution, UPN projection/ranking sensitivity
and DWPose SimCC/crop sensitivity. No reference, threshold or ranking rule
is changed by these evidence and progress corrections.

### Preserved production PCS result and follow-up inputs (2026-12-14)

The [follow-up evidence index](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-01/index.json)
preserves 129 compact source, receipt and diagnostic-input snapshots without
changing the preceding archive. Prepared inputs are explicitly distinguished
from executed evidence; no missing historical result is reconstructed.

The [production PCS receipt](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-01/objects/78f7251666ccae969071a2a1cce5164468f795b67a8f4f9c6024168b49b23aca.json)
now exercises the public C API on six CUDA0 scenarios with exact repeats and
zero CPU model execution. Five scenarios meet the unchanged result checks;
the bus box-prompt scenario retains a maximum box error of
0.012599945068359375 px against the 0.01 px bound. Its score error is
4.45246696472168e-5 and its masks are exact. The receipt remains
`acceptance=false`: complete production execution is established, but full
numerical acceptance is not. The newly retained all-text-block and
UPN/DWPose/YOLOE parameter and identical-input scripts are queued diagnostic
inputs, not additional passing results.

### Verified operands and first differing operators (2026-12-14)

The [follow-up 03 evidence index](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/index.json)
preserves the completed causal diagnostics and labels queued scripts as
unexecuted inputs. The source snapshots do not certify their pending binaries.

- [YOLOE boundary capture](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/9b9e46bb4f878278a44ecd7d43deb9b5bf15d9ed0903e5dfb5412090fc4b5c0d.json)
  and [identical-input replay](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/5d2cc2ac294a8d84a44cca6eae42d96dec00274a374af6af83bb7ceea80388af.json)
  verify the loaded parameters. The first C2f cv1 and slices are exact; its
  first 3x3 convolution has raw maximum error 1.71661376953125e-5 with identical
  operands. The frozen cuDNN replay is exact. Arithmetic divergence is localized;
  complete normal/PF detection and prototype-mask gates are still open.
- [UPN projection isolation](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/afb0c9030f18484351fb6a23a657e9cc538028755e57dcfa4058751d3ac65094.json)
  verifies 725 mapped tensors and 20 uploaded parameters. Convolution differs
  at levels 1, 3 and 4; identical-input GroupNorm and the production affine
  result are exact. Separate observation modes control normalization retention
  and fusion eligibility. Full score and near-tied ranking failures remain open.
- [SAM3 geometry isolation](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/de8625c6e3876e3f28652d2073c63515ea71dd0594a87a09faa529c80f8907a6.json)
  verifies 70 uploaded parameters and reduces isolated box-prompt output error
  to 4.172325134277344e-6 with existing ONNX F32 operator paths. Production
  six-scenario and plugin verification remain pending; the previous failed
  0.01 px box gate is not reclassified.
- [DWPose retry precursor](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/53082c9bb1a12ddff4ad8e5fb676f07bb5ee4c0a67855c17b30de2b9df753f6a.json)
  did not reach comparisons because ORT could not fold dynamic batch Shape.
  The prepared GPU-only retry fixes batch=1 through session options. SimCC
  argmax and detector-driven affine-transition acceptance remain open.

The [workflow retry](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-03/objects/ec196dba066a1d5d798903f889e3ccf48a35abc7970b5723db7bf950f2551a81.json)
passes 43 of 45 selected cases. Both video-export failures used a binary named
ffmpeg that identified itself as FFprobe. A verified official encoder is
isolated to the next retry's PATH; that prepared retry is not a pass. Full
workflow/GL repeats, visual review and installed-wheel common-candidate
qualification remain open. No reference, tolerance, ranking or decoder rule
is changed by these diagnostics.

### Current UPN encoder boundary and Qt5 workspace qualification (2026-12-14)

The [follow-up 04 archive](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/index.json) preserves
completed results separately from prepared inputs and pending source changes.
It leaves the 32 unavailable historical receipts unavailable.

[UPN completed prefixes](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/objects/525d593230f00455bd2bb85b4cfcdbd606373181767c9bcff44c4527cbfd3a33.json)
verify all 725 actual GPU-loaded parameter payloads against the pinned original
checkpoint. The five projected feature levels, positions and encoder inputs
are byte-exact to the official CUDA source. The first encoder layer differs
by at most 2.3603439331054688e-5 with identical operands. The original full
source outputs remain byte-exact before and after observation. Truncated
prefixes do not establish full-graph kernel-selection equivalence. The prepared
first-attention operand/sampling crossover has not yet run and does not close
the coarse/fine raw-output or ranking gate.

[Qt5 workflow results](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/objects/95ba137f15c89ebe65e4129833a158a88bed701b5d7d74644e3fcb89a096694a.json)
pass 45 selected workflow/protocol tests in the first round, followed by two
seven-test GUI/GL repeat rounds (59 test executions, zero failures or skips).
[The foreground wrapper](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/objects/23a1a8513dc0e192874b5d3cd3e3619264d79450326b09923d5b780b355e9c02.json)
completed with exit zero and descendant cleanup. These bounded results do not
certify the complete current candidate. [Official/native captures](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-04/objects/1ed80be2fa5bb460141c6545b7309b99710dad9095915e8634b057f901e3eb71.json)
remain marked for visual review; screenshot capture is not visual acceptance.

Two owner-local follow-ups are pending their matching build and runtime checks:
the video workspace reads its owning palette instead of the host application
palette, and VQA preview fitting observes the preview control's resize so a
splitter move updates the image. Prepared tests do not constitute a pass. Qt6
remains a static compatibility review under the requested scope; GPU model
execution and acceptance use supported GPUs without CPU fallback.

### Completed sampling, palette and bounded training follow-up (2026-12-14)

The [follow-up 07 index](/home/ludahai/cloudViewer_data/validation/qanylabeling/20261214-nine-findings-followup-07/index.json)
preserves 282 compact artifacts, including failed precursor runs and their
original scopes. Three evidence/tracking findings are corrected; the four
model-numerical findings, complete workflow/visual/training qualification and
complete installed-wheel qualification remain open. The 32 unavailable
historical receipts remain unavailable.

Production UPN executes the source-order fused CUDA sampler with zero CPU
graph nodes. Its six retained coarse/fine bus/non-square/blank cases preserve
typed integer boxes and rounded scores, with padded input and repeat checks.
Raw logits still differ by up to 0.0030007362365722656. Completed isolated
Vulkan replay makes the first-encoder and boundary-coordinate sampler
outputs byte-exact by matching coordinate FMA and bilinear contraction order.
The corresponding ordered Vulkan/Metal patches are applied; complete
production CUDA/Vulkan verification is queued. Metal is static-only, and
isolated operator equality does not replace complete raw-output acceptance.

The workspace palette fix handles owned dialogs on Show and preserves the
host palette. Its matching Qt5 candidate passes chat, loaded-plugin and
document tests in three fresh rounds, nine executions with zero failures or
skips. Review of all 52 settled official/native captures still finds filename
counters, empty-cloud instructions, panel shades and compact model-control
differences. The official loaded-cloud capture lacks visible point geometry,
so the native geometry test alone cannot certify visual parity.

The preceding Qt5 training candidate completes two real CUDA epochs, dialog
TorchScript export and finite CUDA artifact inference on six fixture images.
It does not establish training quality, complete coverage or acceptance of
the later palette candidate. SAM3 kernel-identity diagnostic 453 has executed
and identifies the byte-exact source convolution paths; it is not a production
correction. Full SAM3, original YOLOE, historical DWPose and installed-wheel
acceptance remain open. No frozen reference or numerical rule is changed.
