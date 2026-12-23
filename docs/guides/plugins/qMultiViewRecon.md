# qMultiViewRecon — Multi-View Reconstruction

<p align="center">
  <img src="https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qMultiViewRecon/images/courtyard_reconstruction.png" width="49%" alt="MultiViewRecon courtyard reconstruction">
  <img src="https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qMultiViewRecon/images/relief_reconstruction.png" width="49%" alt="MultiViewRecon relief reconstruction">
</p>

Universal feed-forward metric 3D reconstruction from multi-view image sets or
single-image monocular depth, powered by the in-tree ggml port
(`core/AICore/src/tasks/multi_view_recon/`, aligned with the upstream
[MultiViewRecon](https://github.com/Asher-1/MultiViewRecon) reference, whose
main branch `4d95fea5` pins `third_party/ggml` at v0.27.0 `a05c9922`). One
monolithic libAICore task serves **ten model architectures**, routed by the
GGUF `general.architecture` key; each variant page offers its published
quantizations (F16 and Q8_0 for every variant, plus Q5_K or Q6_K where the
family publishes one — 31 files mirroring the HF repo file list; Q8_0 marked
*recommended*).

| Variant (tab order) | Architecture key | Camera outputs | Notes |
|---|---|---|---|
| VGGT-Omega 1B 512 *(first tab, single-pass baseline)* | `vggt_omega` | pose_enc 9 (absT + quat + FoV) | single-pass VGGT-Omega 512 px checkpoint |
| VGGT-Omega 1B 416 (reproduce) | `vggt_omega` | pose_enc 9 | paper-reproduction 416 px checkpoint |
| VGGT-Omega 1B 256 (text) | `vggt_omega` | pose_enc 9 + text embedding | language-aligned head |
| MapAnything | `mapanything` | c2w 4x4 + mask + metric scale | metric scale & poses pick |
| Pi4 | `pi4` | c2w 4x4 + metric scale (pre-folded) + dense motion tracking | patch 16, 512 px; official Pi4 Space video workflow; sigmoid-probability confidence (CC-BY-NC) |
| Pi3X | `pi3x` | c2w 4x4 | balanced paper-pinned alternative |
| Pi3 | `pi3` | c2w 4x4 | camera-frame depth convention |
| VGGT-1B | `vggt` | pose_enc 9 + view0-frame points | original VGGT point head |
| DUSt3R | `dust3r` | none (pairwise view1 frame) | throughput / small devices |
| MoGe-2 | `moge2` | none (monocular metric camera frame) | single image; metric depth/points, binary mask, pixel intrinsics, exp(scale) metric factor; patch 14, 518 px (CC-BY-NC-SA 4.0) |
| MoGe-3 | `moge3` | none (monocular metric camera frame) | single image; as MoGe-2 plus L2-normalized normal map; patch 14, 518 px (CC-BY-NC-SA 4.0) |
| LoopMap | `loopmap` | pose_enc 9 + official c2w 4x4 + pixel intrinsics | multi-view 512 px (patch 16); adaptive recurrent refinement loop (K_stop via latent-token RMSE), no confidence/mask/normal head; strict/stretch/crop_resize preprocessing; FAIR Noncommercial Research License; official ETH3D 2-32-view protocol row leads VGGT-Omega on every reported metric (paper Tab. 34) |

Model-accuracy comparisons follow the E2E gate protocol boundary: on the
official TDX-style ETH3D multi-view headline protocol (2-32 views, 924-set
composition, paper Tab. 34) LoopMap reports every metric ahead of
VGGT-Omega; the legacy 130-set 2-view slice is parity/history only and must
not support a cross-model ranking. Compare models only on the same protocol,
shipped path and precision policy. The manifest scenarios
`multi_view_recon-vggt-omega-e2e-eth3d-multiview` and
`multi_view_recon-loopmap-vs-vggt-omega-eth3d-multiview` run this protocol for
VGGT-Omega and produce the local same-protocol LoopMap/VGGT-Omega A/B report
on the shipped headless path.

## Requirements

- Built with `-DAICore_ENABLED=ON -DPLUGIN_STANDARD_QMULTIVIEWRECON=ON`
- Model GGUFs auto-download through the shared downloader with pinned
  SHA-256 verification into the shared model cache
- Test scenes: 13 official ETH3D benchmark zips
  (224 MB – 1.6 GB) fetched once via **Use test data** and cached under
  `~/cloudViewer_data/extract/multi_view_recon_test_data/<scene>/`
- Pi4 examples: the seven official Pi4 Space clips in one zip
  (`pi4-examples` release) fetched once via **Official example → Load** or
  the **Use test data** row *Pi4 example videos (official)* (loads the
  selected example into the fields + preview; **Run** is the separate,
  explicit inference action) and cached under
  `~/cloudViewer_data/extract/multi_view_recon_test_data/pi4_examples/`
  (video input needs the shared OpenCV decoder, `video_base`)
- Pi4 **Video** mode previews the filled clip with the shared
  `VideoPlaybackWidget`: Play/Pause button, draggable seek slider, scrub
  thumbnails and playback speed; the image-list transport applies to *Images*
  mode only. A fill parks **paused on the first frame** — playback starts on
  the explicit Play click (the transport is owned by `video_base` for every
  video-file plugin). Once playing, the preview keeps playing/seeking through
  a run (the worker decodes its own frames).

## Workflow

1. **Plugins → MultiViewRecon Multi-View Reconstruction** and pick a model
   variant page (each with its checkpoint combo, custom-GGUF path, image
   size / resize mode and output toggles).
2. Add views (add files / import from DB / preview); all pages share the
   input block, the Run/Cancel row, the *Use test data* controls, the
   progress bar and the log. MoGe-2/MoGe-3 are monocular: the shared list
   holds the whole scene/image set (up to 64 views; 300 on Pi4) so any
   frame can be selected, and Run feeds only the selected image to the
   model; DUSt3R requires exactly two; the other families accept
   multi-view sets. The MoGe pages also expose
   *Resize output to original image size* (upstream `vggt-cli --out-size H W`;
   headless `OUT_SIZE H W` / `OUT_HEIGHT`+`OUT_WIDTH`, JSON-RPC `out_size`);
   unchecked keeps the patch-aligned preprocessing grid. The LoopMap page
   exposes the adaptive refinement-loop controls (*Max refinement passes*,
   *Stopping cutoff (latent RMSE)*, *Stopping patience*, *Decode all passes*
   (default on), *Extra decoded passes* (used when *Decode all passes* is
   unticked), *F32 accuracy profile*, *Accelerate*, *Accelerate backend*,
   *Memory preset*, *Quantize weights*, *Chunk tokens*, *Retained outputs*
   and *Sequence-parallel GPUs* (LoopMap sequence-parallel rank/device count,
   default 1; > 1 splits views across that many visible GPUs or reuses an
   explicit indexed device / CPU for protocol validation and requires a
   memory-efficient schedule), default max passes 32 matching the official
   AdaptiveStopping default (panel slider 1..64)
   and the upstream `strict`/`stretch`/`crop_resize`
   preprocessing modes; the same controls are available as `LOOP_MAX_STEPS`/
   `LOOP_CUTOFF`/`LOOP_PATIENCE`/`LOOP_DECODE_STEPS`/`LOOP_DECODE_ALL`
   (default 1/true)/`LOOP_F32_ACCURACY`/
   `NUM_GPUS` (`LOOP_NUM_GPUS` alias)/
   `ACCELERATE` (`auto|balanced|sparse|low_vram|off`, default `auto`; explicit
   presets also run natively on CPU)/
   `ACCELERATE_BACKEND` (`auto|triton|pytorch`, default `auto`: `auto` and
   `pytorch` resolve to the native ggml path, `triton` is accepted only on
   CUDA/Vulkan and rejected on CPU/Metal)/
   `MEMORY_MODE` also accepted as `MEMORY_PRESET`
   (`auto|off|on|offload|low_vram`, default `auto` = GPU 65536-token chunks,
   host offload above 1,000,000 patches and W8A16; Metal unified memory
   disables host offload; CPU resolves to off)/
   `QUANTIZE_WEIGHTS`/`ACCELERATE_BUDGET`/
   `ACCELERATE_DENSE_TOKEN_THRESHOLD`/`ACCELERATE_MIN_SAMPLED_KEYS`/
   `ACCELERATE_WARM_START_KMEANS`/`ACCELERATE_SEED` (legacy
   `MEMORY_EFFICIENT`/`HOST_OFFLOAD_ABOVE_PATCHES` overrides remain)/
   `CHUNK_TOKENS`/`RETAINED_OUTPUTS` (`auto|dense|camera|none`) in the
   headless command and the matching `loop_*` keys in JSON-RPC. The
   LoopMap demo's video input and keyframe SLAM are also exposed headless and
   through JSON-RPC: `VIDEO`/`video` (exclusive with `IMAGE`/`images`),
   `VIDEO_FPS`/`video_fps`, `VIDEO_EVERY`/`video_every`,
   `LOOP_DECODE_ALL`/`loop_decode_all` (default on),
   `LOOP_MODE slam`/`loop_mode: "slam"`,
   `LOOP_SLAM_FPS`/`loop_slam_fps`, `LOOP_SLAM_MAX_KEYFRAMES`/
   `loop_slam_max_keyframes`, `LOOP_SLAM_TOKEN_BUDGET`/
   `loop_slam_token_budget`, `LOOP_SLAM_KEYFRAME_HZ`/
   `loop_slam_keyframe_hz`, `LOOP_SLAM_MIN_KEYFRAME_HZ`/
   `loop_slam_min_keyframe_hz`, `LOOP_SLAM_STRIDE`/`loop_slam_stride`,
   `MAX_POINTS`/`max_points` (cap for `keyframes.ply`/`scene.glb`, default
   2,000,000) and `NO_SCENE`/`no_scene`; SLAM writes `trajectory.npz`
   (including `timestamp_source`; float64 poses/intrinsics like upstream),
   `trajectory_tum.txt`, `keyframes_K_stop.npz`/`keyframes_K<k>.npz` per
   decoded pass and (unless `NO_SCENE`) `keyframes.ply`, `scene.glb` and
   `summary.json` (upstream `demo_slam` file set) into `OUT_DIR` and reports
   a `loop_slam` object in RESULT_JSON. Headless SLAM defaults follow
   `demo_slam.py` (`LOOP_SLAM_FPS` 0 = unset: image sequences use frame
   indices, videos keep PTS/video fps/frame indices with a PTS-derived
   `stream_hz`; `LOOP_SLAM_MAX_KEYFRAMES` 0 = no limit; `load_seconds` =
   keyframe decode + preprocessing, `loop_seconds` = model loop +
   interpolation), while the GUI panel keeps Gradio's 20 Hz sequence rate and
   200-keyframe default. The LoopMap page also exposes the upstream Gradio viewer
   filters (*Mask sky* via the shared AICore SkySeg C API
   (`aicore/skyseg_capi.h`) with the native SkySeg GGUF in the shared model
   cache,
   *Filter black background*, *Filter white background*, *Filter edges*,
   plus the upstream *Frames* dropdown; *Mask sky* and *Filter edges* start
   checked as in the Gradio panel); the filters apply to the LoopMap
   Studio display, its GLB export (cameras/trajectory also follow *Show
   cameras* and every pass shares the K_stop center) and the COLMAP archive
   (NPZ/TUM/SLAM trajectory stay unfiltered; Frames only affects viewer/GLB
   points). Capped viewer subsets and COLMAP quotas use the upstream
   `np.random.default_rng(0)` PCG64 choice stream. The Studio also exposes
   *More passes* and *Continue the loop*: incremental continuations of <= 8
   passes reuse the cached GPU-resident AICore loop state
   (`run_images_state`/`loop_state_save`/`loop_state_load`/`resume_state`)
   and cached context, skip encode + already executed refinement passes, and
   retain the original path list/`loopImages` (processed RGB8 grid)/timeline
   so a missing or mismatched state cache (validated by model SHA-256, input
   digest, resolution and schedule metadata) rebuilds the state from the
   retained images or falls back to a full rerun without re-decoding disk
   inputs. New reconstructed passes are appended to the existing
   `loopPasses`/DB pass folder (old child nodes are kept, only new
   `MultiViewReconPass_K<k>` nodes are added), `K_stop` is relabelled to the
   highest merged pass step and LoopStudio playback
   position/toggles/filters are preserved. The LoopMap page adds an
   *Auto-save run folder* checkbox (default OFF) with a folder picker: when
   enabled every completed run (including Continue) writes
   `trajectory.npz`, `trajectory_tum.txt`, `keyframes_K_stop.npz`,
   `keyframes_K<k>.npz`, `keyframes.ply`, `scene.glb` and `summary.json`
   (the headless run-folder set) with atomic `.tmp` -> rename writes and
   Console warnings on failure; when OFF nothing is written automatically.
   Before Continue replaces an in-memory result that was not exported and is
   not covered by a valid auto-save folder, the Studio shows a non-blocking
   banner with *Export* (all formats for the current pass), *Continue
   overwrite* and *Cancel* (the first run never prompts). A new Run is never
   blocked on export: the console reminds that the in-memory result is
   replaced (the previous result stays in the DB tree disabled) and starts
   immediately, so replacing input data or switching models always works.
   The LoopMap video path is persisted with the other `loopmap/*` settings
   (LoopMap settings carry `loopmap/settingsVersion = 4` so the version-2
   demo default `maxSteps=8` migrates once to the official default 32 and a
   pre-version-4 saved *Decode all passes* off migrates to the default on
   while version-4 explicit values are kept). A single decoded K_stop
   pass (e.g. *Decode all passes* unticked) keeps the Studio
   display/camera/filter/export controls usable (the pass folder is built
   for every decoded LoopMap pass); Play/slider stay disabled and a hint
   asks to tick *Decode all passes* for iteration playback, matching the
   upstream viewer. Like the official project page,
   LoopMap Studio overlays the ground-truth camera trajectory (charcoal,
   from `scene_meta.json`/reference cameras, display-aligned with a robust
   Sim3 when the anchor is off) with the per-pass reconstructed trajectory
   (red `#d62839`): Play/Slider switches the current red path, point cloud
   and camera frusta while the GT path stays fixed, and the panel shows a
   color legend plus `hasGtTrajectory`/`visiblePassTrajectory` RPC state.
   The
   memory-efficient schedule is the upstream chunked encode/fusion/frame
   path (the sequence-parallel schedule `NUM_GPUS > 1` / `loop_num_gpus` is
   wired in-process with per-rank ggml backends and `ggml_backend_tensor_copy`
   exchanges; unindexed GPU requests allocate `family:0..P-1`, explicit
   indexed/CPU requests reuse one device for protocol validation, fewer views
   than ranks fall back to rank 0), uses the single-tile plain three-graph
   inventory when the geometry fits one chunk with no offload/sparse/SP, and
   stays one joint forward over all views by default (no shared driver
   sliding windows unless `MAX_FRAMES_PER_PASS` is set explicitly or
   responsive streaming is enabled). `crop_resize` applies the official
   MapAnything ETH3D benchmark preprocessing (Lanczos cover-resize + centered
   crop to the official 512x336 / 32:21 patch-ratio grid).
   `RAW_OUTPUT_DIR` exports every decoded pass as
   `pass<K>.{pose_enc,c2w,intrinsics,depth,points}.bin` beside the primary
   `K_stop` files. One line is logged live per refinement pass
   (`LoopMap chunk C pass K/max: latent_rmse↓=<signal> (unitless,
   cutoff=<cutoff>), pass_ms=<value> ms, elapsed_ms=<value> ms [K_stop]`;
   `latent_rmse↓=n/a` on pass 1), followed by each chunk's `K_stop`/executed/
   decoded/signals summary with pass/unit labels, the
   effective stopping rule, every transition signal, per-pass wall-clock
   ms and the `timing_ms` breakdown (`build_graphs`/`encode`/`refine_total`/
   `decode_total`/`inference_total`), and a total `Timing:` summary
   in the GUI log; `RESULT_JSON` carries the same `pass_ms`,
   `pass_timing_steps` and `timing_ms` fields under `loop`.
3. **Use test data** fills the multi-view input list from a cached ETH3D
   scene (capped at 64 views); on the monocular MoGe pages the whole scene
   is filled as the candidate list and the selected image is the one Run
   reconstructs. The scene combo follows the active page
   (entering Pi4 selects the official example-video row; leaving restores
   the last image scene), and an image-scene fill on the Pi4 page switches
   its **Input type** to *Images* so Run consumes the filled views.
4. With the WAI layout (`<scene>/images/` next to
   `<scene>/scene_meta.json`), **Anchor to the benchmark frame** (default)
   applies the robust Horn Sim3 that moves the prediction into the benchmark
   ground-truth frame and enables the 2 cm conf-priority voxel.
5. **Run** — images alone determine relative camera poses and scene shape;
   inputs without a `scene_meta.json` stay in the official model frame.
6. **Pi4 page (official Space contract)**: *Input type* Video / Images, a
   video path, *Take every Nth source frame* (1–60), *Maximum sampled frames*
   (1–150), *Enable dense motion tracking* + *Tracking query frame*, and
   *Official example → Load* (fills the clip, its published stride, tracking
   on, 150 frames). Frames follow the official `pi4.io.load_images` rule
   (first-frame aspect, longest side 512, sides multiple of 16) and run in
   one forward; the result adds per-frame clouds, track polylines and cameras
   to the DB tree, the **Pi4 Scene Studio** dock (play / speed / frame slider /
   point size / opacity / geometry confidence / motion visibility / track
   filters / camera stream) and **Export PLY** / **Export scene ZIP**
   (`pi4_scene_v1`).
7. **Official Space playback**: the merged static cloud stays the visible
   reconstruction; the *Frames* / *Tracks* folders ship **unchecked** (same
   birth contract as the raster folders: the folder alone carries the
   disabled state, its children stay enabled, and ticking it reveals the
   whole subtree). Playback keeps painting the dock preview, so the 3D
   subtree renders only on your explicit tick. The studio adds the official
   viewer controls:
   a **Render budget slider** (50K–2M seeded-sampled points), **Visible
   points** / **Frames loaded** counters, and a **Follow camera** toggle that
   smoothly flies the 3D view along the per-frame camera poses (official
   exp-smoothing, ~60 fps, decoupled from playback). An overlay on the render
   window mirrors the official layout: an **INPUT RGB** picture-in-picture
   with timecode and **Enter Camera** (snap into the current frame's camera,
   keeping the current focal distance), a bottom **thumbnail timeline**
   (play/pause, seek, speed, frame counter) and the counters at bottom-left.
   Any mouse press or wheel in the 3D view stops the follow, exactly like the
   official viewer; without camera poses Follow/Enter stay disabled.
   Playback **stops on the last frame** (official `tick`, no wrap); pressing
   Play again restarts from frame 0 (official `togglePlayback`). Follow/Enter
   drive the official viewer camera (45° vertical FOV,
   `THREE.PerspectiveCamera(45, ...)`) with the official two-distance
   smoothing: the eye-to-target distance lerps toward the captured follow
   distance with the same alpha as the position, and activating them first
   exits bubble-view mode so the captured viewport is the real one. The
   one-click **Hide Pi4 UI / Show Pi4 UI** toggle lives on the plugin
   dialog's **Pi4 page** (enabled once a studio exists): it hides/shows the
   dock and all overlay panels together while playback keeps running. The
   render window itself never carries a persistent button, so the bubble
   view stays unobstructed.

## Outputs

- **DB tree**: reconstructed point cloud (per variant official frame and
  unit — see the frame table in the plugin README) and the camera entities.
  After export the view zooms to the cloud so the whole reconstruction is
  visible at once. Per-view depth rasters default **off on pi4** (up to 150
  sampled frames would dump hundreds of hidden entities); tick *Add per-view
  depth rasters to DB* to opt back in. Mask rasters (`MultiViewReconMasks_*`)
  cover mapanything/MoGe; MoGe-3 also adds `MultiViewReconNormals_*` (RGB =
  `n*0.5+0.5`, black outside the mask). Pose-less MoGe results have no camera
  folder; intrinsics are written to the cloud metadata
  `MultiViewRecon/Intrinsics` (`[[fx,fy,cx,cy],...]`). When a raster folder is ticked,
  ImageVis occlusion culling keeps only the topmost fully covering opaque
  slice render-visible, so a stack of same-size depth maps costs one layer
  per frame instead of one reslice/overdraw pass per image.
- MoGe-2/MoGe-3 results are monocular metric camera-frame point clouds with
  a binary validity mask, pixel intrinsics and (MoGe-3) per-pixel normals;
  the same typed fields are exposed in the public C API (`result_intrinsics`,
  `result_normal`), CLI raw export and Python `MultiViewResult`.
- LoopMap results are posed multi-view point clouds with official c2w and
  pixel intrinsics but no confidence/mask/normal head; the adaptive stopping
  metadata (`loop_stop_step`, `loop_stopped`, `loop_executed_steps`,
  `loop_signals`, `loop_pass_steps`; `K_stop`/decoded passes) is exposed in
  the public C API (`result_stop_step`, `result_stopped`,
  `result_executed_steps`, `result_signals`, `result_loop_pass_count`,
  `result_loop_pass_step`, `result_select_loop_pass`), RESULT_JSON `loop`,
  Python `MultiViewResult` and the plugin console log.
- Placing the result in an external world (geodetic, site survey, benchmark
  GT) needs external correspondences, the same as COLMAP's `model_aligner`
  (≥ 3 known camera centers, Sim3) — the dialog reads the benchmark
  `scene_meta.json` or your own camera positions in the `model_aligner`
  text format.

## Automatic ground-truth evaluation

When the inputs are under `<scene>/images/` next to `<scene>/scene_meta.json`
(all 13 *Use test data* scenes) or `GT_META` is supplied, the GUI worker and
headless command automatically compare the finished reconstruction with GT
using the AICore `aicore_multi_view_recon_evaluate_against_gt` C ABI (CPU
only, after inference):

- Console table: Depth (AbsRel, RMSE, Log10, δ<1.25, δ<1.25², δ<1.25³,
  Inlier@1.03, Inlier@1.05), Pose (ATE-RMSE/Mean/Median, RPE-Trans/Rot,
  AUC@5/15/30), Intrinsics (focal_rel_err, principal_point_err), Cloud
  (Accuracy, Completeness, Chamfer, F-Score@τ, Normal Consistency), Mask
  IoU (moge2/moge3/mapanything predicted mask >= 0.5 vs GT valid depth),
  Normal Head (moge3 normal head vs GT depth-derived normals), Track-3D
  Chamfer (pi4 tracking tracks_3d vs GT cloud when tracking is enabled), Ray
  Directions (mapanything) and Notes. Every metric label carries its
  direction arrow (`↑` higher is better, `↓` lower is better; the Notes
  legend repeats it) and every row's meaning column starts with an explicit
  `[unit]` tag (`[unitless ratio]`, `[normalized scene units]`, `[degrees]`,
  `[pixels]`, `[fraction 0..1, unitless]`, `[percent 0..100]`,
  `[cosine 0..1, unitless]`), with a Notes `Units:` legend. Optional Mask /
  Normal Head / Tracking sections appear
  only when the architecture produces that output. LoopMap prints one
  compact line per decoded pass with direction arrows, a `[K_stop ✓]`
  marker and memory/chunk summary.
- `RESULT_JSON.accuracy_metrics` mirrors the metrics (groups `depth`, `pose`,
  `intrinsics`, `cloud`, `ray`, `mask`, `normal`, `tracking`, plus
  `loop_passes` for LoopMap); JSON-RPC `multiviewrecon.reconstruct` forwards
  the object.
- Python: `MultiViewResult.evaluate(gt_scene_dir, view_paths=[])`; the
  example accepts `--gt-scene-dir` (or auto-discovers `<scene>/images`).
- Model differences: dust3r (pair-wise, no pose) scores its common view-0
  frame with GT depth mapped by GT poses and radial relative depth; MoGe-2/MoGe-3
  skip pose (monocular) and report Mask IoU; MoGe-3 adds the Normal Head
  row; pi4 tracking adds Track-3D Chamfer; confidence is not scored because
  the WAI benchmark ships no confidence reference and model scales differ.
  `benchmarks/aicore/tasks/multi_view_recon/gt_table_checks.py` runs all ten
  architecture families on courtyard and checks the console table and JSON
  groups.
- No GT prints `No benchmark GT detected for current scene; accuracy
  evaluation skipped.` and is not an error.

## Notes

- Measured on the courtyard scene (38 views, CUDA, vggt-omega-1b-512-f16):
  anchored result 4,794,314 points, extent 25.81 × 23.48 × 18.66 m,
  nearest-neighbour distance to the upstream cloud median 1.15 cm / p95
  2.29 cm (2 cm voxel).
- Chunked runs express every chunk in chunk 0's frame.
- Pi4 tracking is gated against the pinned upstream `vggt-cli --tracking` on
  the same sampled frames (`plugins/.../tests/check_pi4_tracking_upstream.py`:
  kart.mp4, 8 frames 512², q8_0 — CUDA bound ratio 0.62 / tracks mean-abs
  1.25 px, CPU 0.19 / 0.38 px).
- Pi4 runs a GPU fast path on CUDA and Vulkan (device-side refiner index
  build, fused submconv and F16 activation islands; ACV ggml patches
  0038-0050 plus the ACV 0052 load-time F16 weight staging and the ACV
  0053 typed F16 refiner gathers, both bit-identical builder changes):
  measured 3-view 512x368 on RTX 4090, CUDA ~1.7x and Vulkan
  1.73x over the generic host path, with the `frames-pi4` upstream parity
  gate passing on CPU / CUDA / Vulkan. See *pi4 GPU fast path* in the
  plugin README for the numbers and gating rules.

Full details (per-family output frames, scene driver, accuracy notes):
[qMultiViewRecon plugin README](https://github.com/Asher-1/ACloudViewer/blob/main/plugins/core/Standard/qMultiViewRecon/README.md).
