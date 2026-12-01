# qAnyLabeling upstream parity audit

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
| 1 | OCR interaction | `skip_detection` selected-shape recognition | Public `aicore_ocr_recognize_regions`; update only descriptions, preserving geometry and metadata; explicit Run-button reset, autosave, reviewed state and undo/redo | Implemented for rectangles and polygons with at least three points; source normalization and CPU/CUDA/Vulkan worker/window checks below |
| 2 | OCR interaction | Direction classifier `cls` (`use_angle_cls`, 0/180 flip before recognition) | Public AICore optional classifier/options/typed orientations; task-owned recipes and local converted F32 weights | Implemented for run/recognize and enabled by default. Corrected 2026-11-28: nothing is left to publish — `ppocr-cls-{f32,f16,q8_0}.gguf` are published PP-OCR release assets of the AICore catalog with pinned digests and the shared automatic cache. The only open part is the original-source Paddle comparison, which needs a reference interpreter this host does not have (see the v4.3.3 → v4.3.4 section below). Corrected 2026-11-29: the reference interpreter exists on this host (`~/cloudViewer_data/reference/ocr_paddle/bin/python`, CPU and CUDA Paddle); the `--full` OCR matrix ran against it on CUDA and the classifier row passes (see the 2026-11-29 section below) |
| 3 | OCR geometry | Full source det/rec polygon and transcription equality on a shared corpus | Consume the merged upstream OCR implementation; retain source integer corners and exact rectangle classification in the annotation adapter | LANDED (2026-11-05): `test_qanylabeling_ppocr_corpus` drives the PaddleOCR TableRec val split — 100 real-document pages, 5373 cells — through a full PPOCR det adapter round trip (import keeps exact integer corners and transcriptions, export restores them); dataset-level inference accuracy stays with the AICore gate |
| 4a | OCR evidence | Current model/backend acceptance | Merged public OCR catalog: det-ch, rec-ch, rec-en and CDLA layout, F32/F16/Q8_0. Current common-runner results are 15/15 on each of CPU/CUDA/Vulkan, plus real-window checks on all three. Gate ownership moved fully into `validation_manifest.json` (structured OCR scenarios incl. the WER/CER/Hmean source-comparison rows) executed by `validate_all.py`; the retired OCR_RELEASE_GATES.md ledger is superseded (2026-11-05). **Tiny accuracy gates fixed (2026-11-05)**: the four open rows were traced to the tiny containers' residual quantized weights (each tiny Q8_0 container held exactly ONE weight tensor and the F16 detector's rounding shifted DB decision-boundary pixels on 3 of the 50 labelled pages). Fix: reconverted the tiny F16 containers with the detector graph and sigmoid path pinned F32 (policy `keep_f32`), published the new detector/recognizer F16 GGUFs (release 398339658, pins `45e2072c…`/`1cfbb886…` in `asset_digests.h`), and retired the tiny Q8_0 and tiny-detector-F16 variants (catalog `model_catalog.cpp` skips them; manifest rows removed; pipeline gained `--det-quant` for the mixed F32-detector + F16-recognizer rows). Fresh CPU tiny matrix: **13/13 PASS** (`aicore_validation_ocr_tiny_cpu.json`), incl. labelled-scenes-F16 with `hmean_delta=0.0, e2e_wer_delta=0.0`. Open: the GPU original-source comparison still needs the original-source Paddle GPU reference interpreter (`{reference:ocr_paddle_gpu}` in the manifest). Corrected 2026-11-29: that interpreter exists on this host (`~/cloudViewer_data/reference/ocr_paddle/bin/python`, Paddle 3.0.0 GPU) and the 36 `ocr_paddle_gpu` rows pass with it; the remaining open part was the `{reference:ocr_cuda}` venv, see the 2026-11-29 section. Corrected 2026-11-28: the token was written `{reference:ocr_cuda}`, and an unconfigured reference now makes the layout and det/rec probes exit 77, so the runner reports SKIP instead of a failed row. Corrected 2026-11-29: that exit-77 contract holds for the layout and det/rec probes, but the 113 ONNX original/stored-weight and source-pipeline rows that take `{reference:ocr_cuda}` as `--source-benchmark-root` still raise `ValueError` (rc=1 FAIL, not SKIP) when the reference is unconfigured; on this host the reference exists only as the Paddle interpreter (`ocr_paddle`), not as the dedicated onnxruntime-gpu venv, so the first `--full` CUDA run reported 113 environment failures against 48 passes (see the 2026-11-29 section) | Closed-row ledger below records the pre-migration history; the open rows above are the live gate list |
| 4 | Region/KIE | Optional layout, PP-OCR KIE annotation format and source v5/v6 recipes | Layout is off by default; preserve real classes/reading order. Entity/link format round trip is implemented; source registers no SER/RE auto model. All six active source OCR presets have local F32 recipes through public OCR | Local workflows implemented. Corrected 2026-11-28: no weight is unpublished — the CDLA and PPLCNet layout families, all six source presets and the direction classifier are published in the PP-OCR release and enumerated by the catalog (F32/F16/Q8_0, `test_catalog_remote_assets`), cached under `extract/ocr_models`. The dataset/quantization gates execute as the same manifest rows as 4a; the original-source Paddle graph rows need the reference interpreter. Corrected 2026-11-29: the Paddle reference interpreter exists and the `ocr_paddle` / `ocr_paddle_gpu` rows pass against it; the dedicated onnxruntime-gpu venv for the 113 `ocr_cuda` rows is recorded in the 2026-11-29 section |
| 6 | Visual parity | Screenshot-level layout comparison against the in-tree upstream references | Manual fixture pass per panel using `docs/images/*` baselines; controlled GL geometry comparison is separate | Partial (2026-11-05): `test_qanylabeling_canvas_gate` adds rendering-difference gates for display modes, the overlay grid and fill-only opacity through the loaded plugin; full-window theme/typography fixture pass remains open. Rechecked 2026-11-28: the rotation-arrow restyle, button captions and description text are visual-only surface with no behaviour change; the row stays open until screenshot baselines exist. 2026-11-28 (v4.3.4 pass): the group overlay and KIE linking are now single owners ported from the source (`paintGroups` from `_paint_groups`, `paintLinking` from the KIE block, shared by the live canvas and the exported image), with pixel tests and eight mutation proofs in `test_qanylabeling_canvas` |
| 13 | Baseline evolution | Upstream v4.2.1 → v4.3.1 (27 commits, `cd26942a..4601c0e0`) landed after row 12 | Feature/fix commits verified in UPSTREAM_PARITY_AUDIT.md (Fresh observation 2026-11-05, second pass): landed check-status panel controls, attribute font size, overlay grid, image jump step, fill-only opacity; Unlimited-OCR-2/WeVisOne-VL await catalog weights (corrected 2026-11-28: the WeVisOne-VL catalog weights were already published and its local path landed, see "Local WeVisOne-VL" below; Unlimited-OCR-2 has no upstream local path); upstream batch-panel and Python-window fixes have no plugin counterpart | Checked — no reopened rows |
| 14 | Baseline evolution | Upstream v4.3.1 → v4.3.3 (22 commits, `4601c0e0..ff0838a2`) plus the v4.3.1-range items that the second pass classified as visual-only or counterpart-less (sticky rotation `c0fa744d`, batch skip statuses `69f8d438`, relation management `f2d6f4cd`) | Feature/fix commits landed in the plugin in this pass; see "Upstream baseline evolution: v4.3.1 → v4.3.3" below | Checked (2026-11-27) — rows reopened by the correction note are closed; YOLO end-to-end export (`4fe748c5`) was already implemented, the legacy end2end loader default (`ff0838a2`) and the brush polygon mode / polygon hit prefilter (`6c4bc687`, `974ad8d7`, `85b53c5c`, `f25112a1`) are recorded in the v4.3.1 → v4.3.3 section. Unlimited-OCR-2/WeVisOne-VL remote surface and the headless remote VLM classification landed 2026-11-28 (see the 2026-11-28 section below); local weights for the two models stay open (corrected 2026-11-28: the WeVisOne-VL local path landed on the published 12-file catalog, see "Local WeVisOne-VL" below; Unlimited-OCR-2 is server-side only upstream, so remote parity is its complete desktop surface) |
| 7 | Point cloud | Remaining camera panels, shortcut/gesture and full-window rendering details | Cuboid geometry/sidecars/orthogonal editing, task classes, dataset transactions, multi-camera configuration and preview are implemented. GPU RGBA/depth ownership picking now covers occlusion, equal-depth ties, point footprints and continuous brush strokes. Selection projection now caches 16-pixel tiles and reuses them across brush events; 18,216 creation-ray queries match | Partial — background frame loading, bounded prefetch, selection tiles and focus animation are implemented; complete camera-panel and visual/interaction parity remain. Rechecked 2026-11-28: no camera-panel commit in the v4.3.1 → v4.3.3 range. 2026-11-28 (v4.3.4 pass): the camera-panel remainder landed against the unchanged upstream `camera.py` / `icons.py` — see "Camera panel parity" in the v4.3.3 → v4.3.4 section below. Remaining: the GL-framebuffer reference comparison (needs a GL-capable upstream reference environment). 2026-11-29: the per-test mapping of the upstream point-cloud suite is recorded in `tests/upstream_pointcloud_test_map.json` (368 upstream tests: 77 covered, 82 adapted, 205 gap, 4 excluded) with `check_pointcloud_upstream_map.py` as the checker; the 205-row gap list is the live backlog, not a parity claim |
| 9 | External services | Remaining `open_vision` and multi-model source pipelines | Remote Server transport already exists; ChatBot/VQA now share the asynchronous service client described below. Service inference stays remote; local inference stays in AICore | Partial; ChatBot/VQA workflow details and exact remaining model pipelines are still open. 2026-11-28: the remote `open_vision` surface (model/task selection, joint document inference, artifacts/previews) and the headless remote VLM classification (`ANYLABEL_INFER TASK classify-vlm`) landed; local weights for Unlimited-OCR-2/WeVisOne-VL remain unpublished (corrected 2026-11-28: wrong for WeVisOne-VL — its weights were already published in the AICore catalog and the local path landed; Unlimited-OCR-2 is server-side only upstream). Corrected 2026-11-28: `open_vision` is not a remote pipeline — upstream `open_vision.yaml` is a local model (`open_vision_fsc147.pth` with the SAM2.1 ONNX encoder/decoder and a BERT text encoder), so it is a confirmed-missing local family in MODEL_MATRIX.md, not a remote row |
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
[OCR_RELEASE_GATES.md](OCR_RELEASE_GATES.md) and the llama evidence index.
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
[OCR_RELEASE_GATES.md](OCR_RELEASE_GATES.md). Historical v7/v17/v19 experiments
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
identity. See [OCR_RELEASE_GATES.md](OCR_RELEASE_GATES.md). v3 metadata gaps and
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
[OCR_RELEASE_GATES.md](OCR_RELEASE_GATES.md); queued work is never PASS.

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

Honest boundaries (rewritten 2026-11-29; the 2026-11-28 relink
limitation is closed below):

- `open_vision` has no local AICore task: upstream runs a `.pth` model with
  SAM2.1, so it stays in the confirmed-missing families of MODEL_MATRIX.md.
- Screenshot baselines (gap #6) and the GL-framebuffer reference comparison
  (gap #7) remain open.
- The `grounding_dino`, `dfine`/`dfine_seg`, `florence2` and `open_vision`
  local families each need a first-party converter plus a task contract; see
  the 2026-11-29 section for the verified upstream form of each one and for
  the landing decision (`dfine` first; `grounding_dino_api` into Remote
  Server). None of the four has landed.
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
  counterpart: 77 covered, 82 adapted, 205 gap, 4 excluded.
  `tests/check_pointcloud_upstream_map.py` validates the mapping (every
  upstream id present exactly once, every referenced local test exists in
  the CTest set, every gap row names the reason) and was itself
  mutation-checked with eight mutants (dropped row, duplicated id, unknown
  local test, status without evidence, ...), all killed. The 205 gap rows
  are the live backlog, not a parity claim.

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
- `test_catalog_remote_assets` is 677/690; the 13 failures are all qMapAnything
  HuggingFace `Asher-1/map_anything_vggt` 404s, outside this pass and
  unrelated to the OCR change.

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

- `dfine` / `dfine_seg` land first; `grounding_dino` (local ONNX variants),
  `florence2_large_ft` and `open_vision` stay on the backlog with the
  verified forms above.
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

Backlog (2026-11-29) for `florence2_large_ft` and `open_vision`: both are
identified, low priority, and not started. Each waits for its own release
asset to be reachable and pinnable before a converter task is written; no
partial port is accepted in between.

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
  `QT_QPA_PLATFORM=xcb`): 116 tests, 115 PASS, 1 skipped, 0 failed; zero UBSan
  runtime errors and zero AddressSanitizer reports. LeakSanitizer lists
  environment-level stacks only (glib `g_malloc`/`g_malloc0`/`g_realloc`,
  fontconfig `FcLangSetCreate`/`FcValueSave`) with no qAnyLabeling/PointCloud
  frame, matching the prior cluster baseline.
- `tests/upstream_pointcloud_test_map.json`: 368 rows, 196 covered, 106
  adapted, 58 gap, 8 excluded (was 190 / 104 / 66 / 8). For
  `test_ui_details.py`: 12 rows, 9 covered, 3 adapted, 0 gap. The two adapted
  rows are the GL show sequence (readiness asserted after show, not at the Show
  event) and the choosers (the plugin workspace has no `open_file` /
  `open_directory` dialog; its own choosers are driven). The validator exits 0.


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
