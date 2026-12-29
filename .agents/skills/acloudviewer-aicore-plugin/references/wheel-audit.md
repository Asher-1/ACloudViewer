# Wheel option dispositions and open audit items

Read when adding or changing a task's Python options, when a native setter
appears absent from the wheel, or when judging sample-menu and plugin parity.
The normative contract stays in [python-wheel.md](python-wheel.md); this file
holds the per-family dispositions and the still-open audit items so the contract
does not carry a growing inventory.

## Native option audit disposition

A setter absent from the facade is not automatically missing: record its
semantic route or a concrete native-only reason, and keep installed-wheel tests
on the user-facing path.

| Native option family | Wheel disposition |
|---|---|
| D-FINE `class_filter` | Session `set_class_filter()` plus the detection call's class selection. |
| D-FINE pose pipelines and standalone pose | `DfineSession(pose_pipeline=True).detect_pose()` loads the catalog-owned detector/pose pair; `pose(image, person_box)` accepts source-pixel XYXY. Results own detections, keypoints and keypoint names. Both model roles are prepared before loading. |
| D-FINE lanes and classification | `detect_lanes()` owns restored source-image points and canonical spline samples separately; `classify()` returns class-ordered labels/probabilities and InternImage logits. Lane previews draw the restored endpoints. |
| D-FINE Chinese-CLIP | `text_model_path`, `set_classes()`, `encode_image()`, `encode_text()` and `tokens` expose the two towers and class cache. Embeddings own a `(1, 512)` array; text encoding needs no image and reports no image-stage timings. CLIP classification has no public logits. |
| InstantMesh `steps`, `seed`, `guidance`, `grid_res`, `grid_scale`, `texture_res`, `bake_texture` | Per-call `generate()` controls (one mesh run). `capture_dir` stays native-only for parity tensor capture. |
| MultiViewRecon `island_off` | Native-only DUMP-build diagnostic for an island-offset A/B; not a release inference control. |
| MultiViewRecon LoopMap memory schedule and resize modes | Bound on `MultiViewReconSession` as `loop_accelerate`/`loop_accelerate_backend`/`loop_memory_preset`/`loop_quantize_weights`/`loop_accelerate_*` overrides plus legacy `loop_memory_efficient`/`loop_chunk_tokens`/`loop_host_offload_above_patches`/`loop_retained_outputs` and `resize_mode`; the unified upstream schedule defaults to `auto` accelerate / `auto` memory preset (GPU: 65536 chunks, offload above 1,000,000 patches, W8A16; Metal unified memory: no host offload; CPU: off, explicit accelerate presets native) and `retained_outputs=-1` auto. `multi_view_recon_inference.py` exposes `--loop-accelerate`, `--loop-accelerate-backend auto\|triton\|pytorch`, `--loop-memory-mode auto\|off\|on\|offload\|low_vram`, `--loop-quantize-weights`, the `--loop-accelerate-*` overrides, legacy overrides and `--resize-mode ...\|crop_resize`; the C ABI `set_accelerate`/`set_accelerate_backend`/`set_memory_preset` setters are the owners those routes encode. |
| QuerySplat `tto_steps`, `tto_snapshot_steps`, `tto_snapshot_dir` | Bound on `QuerySplatSession`; no-argument `run_tto()` uses the configured count. Snapshots need an existing directory and are opt-in. `dump_dir` remains a parity tensor dump. |
| SAM3D strict SS attention, portable Gaussian attention, Philox blocks, MoGe cache disable | Bound via `Sam3DSession`, exposed by `sam3d_inference.py`; use non-default combinations in installed-wheel model tests. `noise_dir`, `conditions_out`, `pbr_frozen_input` stay upstream parity/replay fixtures. |
| VLX Seek `precision` / `models_dir`; WeVisOne `size`, precision fields / `models_dir` | Recipes resolve exact catalog files and pass those paths to the session; directory/precision setters are native path-resolution conveniences. Catalog recipes select published variants so asset identity and digest stay explicit. |
| YOLO `mask_upsample` | Covered by the richer `mask_policy` (nearest, bilinear logits, bilinear probabilities); add no overlapping flag. |
| YOLOE visual prompt classes | Bound via `YoloSession.visual_prompt_classes` and `yolo_inference.py --visual-prompt-classes`; equal IDs union the prompted boxes into one class mask. Empty preserves one class per box. GPU numerical and installed-wheel acceptance remain pending. |
| SAM `original_sam_input_height` | Bound on `SamSession`, exposed by `sam3_inference.py`. Preserve native default and range: it changes affine preprocessing and must reach the native model-family restriction, not be treated as diagnostic-only. |
| GeCo exemplar counting | `SamSession.count()` and `count_exemplars()` return owning final pixel boxes and normalized candidates; `clear_image()` releases cached features. The `sam3-count` recipe and `sam3_inference.py --count` select counting. GPU numerical and installed-wheel acceptance remain pending. |
| UPN coarse/fine proposals | `GroundingSession.propose(image, mode, score_threshold, iou_threshold)` forwards the native learned-prompt request. Zero IoU disables NMS; a zero score threshold remains zero. Owned results expose pixel detections, normalized raw boxes, empty token IDs and `(query_count, 1)` logits. Native coarse/fine recipes and `grounding_inference.py --mode` select the path. Current-candidate compilation, installed-wheel GPU execution and upstream numerical acceptance remain pending. |
| Native diagnostic controls | `profile_logging` (Depth), tap/stage/internal dumps (Gaussian, GKD, Lingbot, OpenPCDet, QuerySplat, VLX Seek, WeVisOne), log levels (GKD, MultiViewRecon, QuerySplat, VLX Seek, WeVisOne, YOLO), TRELLIS timing, YOLO op-retention/profiling — native probe/debug only. They capture tensors, timings or backend internals, not inference results; keep them out of the product session API unless a supported Python workflow needs them. |

## Open audit items

- The PP-OCR real-document table bundle has 100 verified selectable pages; the
  FriendsFaces video is selectable by YOLO and Gaussian. Phase 5A exposes
  FreeSplatter's face capture selection; real GPU and plugin comparisons remain
  acceptance work.
- All 13 multi-view ETH3D scenes are registered and selectable via `--scene`
  across multi-view architectures. Full scene numerical parity remains open;
  LingBot scenes/videos and Monstree still need full group/sequence comparisons.
- Oxford and University sky-mask bundles have verified catalog members and the
  LingBot example accepts them. AICore now owns external sky-mask resizing;
  full installed-wheel versus plugin numerical parity remains open. Non-Pi4 video consumers
  and replay need real plugin comparisons, distinct from the seven-clip Pi4
  selection and focused CPU/Vulkan mouse/replay checks — neither establishes
  full-clip upstream accuracy.

## Phase 1 alignment (2026-12-11)

- LingBot's native stream now owns external sky-mask resizing and nonzero
  normalization. The Qt worker, C++ facade and Python example forward uniform
  native mask dimensions; missing frames keep all pixels at that common size.
  Only a mixed-size batch requires caller-side dimension alignment. Focused
  source-extracted probes passed with Qt 5.15.2 and Qt 6.4.2, covering direct,
  up/down resize, padded rows, nonbinary bytes and missing masks. Installed-wheel
  versus plugin model parity and the full Qt compatibility gate remain open;
  Phase 1 does not build a new wheel.
- LightGlue fresh GUI and batch defaults select SIFT F32. The 2026-12-10
  original-reference receipts failed SIFT F16 on CPU/Vulkan at maximum score
  errors 0.0025309920 / 0.0025144219 (bound 0.001); F32 passed at
  0.0000185370 / 0.0000364184. ALIKED matcher F16 also failed that bound.
  Saved or explicit model choices remain available. This disposition uses
  historical numerical receipts and does not claim new backend qualification.
- The twelve missing ETH3D scenes now have sample catalog entries with three
  verified image views and scene metadata each (48 members). Their release
  archives total 9,099,824,720 bytes. Published archive sizes and SHA-256 values
  match the existing native pins; selected member payloads were fetched by
  HTTP range, decompressed, checked against ZIP CRC/size, and hashed locally.
  Full ZIP payloads were not downloaded or rehashed in this phase. Runtime
  preparation still verifies the full archive and every declared member before
  publishing the selected subset. This registration does not establish full
  scene coverage or plugin/wheel reconstruction parity.


## Phase 3 examples and visualization (2026-12-11)

- Python examples now expose the Phase 2 inference/export options while keeping
  recipe defaults and model-free `--help`; writes are opt-in through explicit
  export flags. `multi_view_recon_inference.py` selects the registered
  13 multi-view ETH3D scenes and can export the native `pi4_scene_v1` ZIP layout.
  The example viewer
  imports native scene ZIPs and adds task-local result adapters and OpenPCDet
  camera box projection. This phase's offline syntax and unit checks are the
  acceptance evidence; installed-wheel and model/GPU validation remain for
  Phase 4.

## Phase 5A native safety and interactive workflows (2026-12-12)

- Detector-only SCRFD packs reject embedding and verification with a clear
  missing-recognizer exception before alignment or graph execution. Optional
  face heads retain their existing presence checks.
- Gaussian SPLAT export and accumulator transforms use the 22-channel 2DGS
  quaternion offset and a `1e-4` third scale, matching PLY export. The C++ facade
  accepts both 22-channel 2DGS and 23-channel 3DGS.
- YOLO uses `ggml_prec_set_acc` for its existing F32 accumulation hints. The
  bundled ggml declares it as the replacement for `ggml_mul_mat_set_prec` and
  stores the same precision in the same MUL_MAT operation parameter.
- Interactive SAM retains its encoded image and session, with positive/negative
  points, box drags, Multimask, score filtering, AMG and Clear. Green/red points
  and cyan rectangles are stored in overlay panel pixels and cleared with the
  prompts. FreeSplatter video supports parallax gating, refine and fuse stages.
- Multi-view viewers expose First camera and Fit all. SAM3D supports repeated
  masks and scene assembly; LLM supports streaming multi-turn chat, reset and
  cancellation; Table HTML/CSV exports require explicit output paths and join
  the native result's per-table HTML/CSV blocks in table order.

Phase 5A establishes compile and offline workflow coverage. Installed-wheel
identity, Vulkan/CUDA model runs, real desktop interaction and C++ plugin parity
are separate Phase 5B checks; cached model availability limits their coverage.

## D-FINE typed wheel integration (2026-12-13)

The existing facade, binding and recipe runner now expose DWPose/RTMO pose,
CLRNet lanes, InternImage classification and Chinese-CLIP. Eight explicit-only
recipe templates expand to nine cases, including two standalone pose models.
Their eight model dependencies retain local-only catalog entries; this change
does not publish model download URLs. The generic detector selector excludes
pose-only, lane, classification and CLIP models.

The metadata check compared source recipes with the existing native model
catalog and verified four selected input identities, including the two added
upstream-pinned image assets. It did not compile the new recipe JSON or load a
model. Local evidence is `/tmp/opencode/wheel-dfine-73/metadata.json`.
The model-free runner tests passed 36 cases, and 13 focused overlay tests passed
using the existing installed wheel and source visualization adapter. Neither
result validates the new native binding. Rebuilding the facade, installing a
new wheel, executing the typed cases on CUDA/Vulkan, and checking plugin/wheel
numerical agreement remain required. The aggregate evidence and artifact
identities are recorded in `/tmp/opencode/wheel-dfine-73/report.json`.

The subsequent input-arity audit reproduced a CLIP text recipe failure when
`run_recipe()` received an explicit empty `input_paths` list. Fixed-input
recipes now use their registered input count, including zero, while variable
image groups still require files. The model-free regression covers implicit
and explicit empty text inputs, result JSON/NPZ export, and rejection of extra
files before preparation. All 39 runner tests passed; the reproducing failure
and corrected run are retained in `/tmp/opencode/wheel-dfine-75/report.json`.
This does not replace the pending native build or GPU acceptance.

The typed CLIP wheel test also exercises `normalized=False` for both image and
text embeddings. It checks the raw-to-unit-vector relation and owned storage
after later calls and session closure. Source formatting, parsing and diff
checks passed; the added assertions have not yet run against a newly built
installed wheel on either GPU backend. The static-only receipt is
`/tmp/opencode/wheel-dfine-77/report.json`.
