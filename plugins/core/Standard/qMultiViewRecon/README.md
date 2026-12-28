# qMultiViewRecon — Multi-View Reconstruction

Universal feed-forward metric 3D reconstruction from multi-view image sets or
single-image monocular depth, powered by the in-tree ggml port
(`core/AICore/src/tasks/multi_view_recon/`, aligned with the upstream
[MultiViewRecon](https://github.com/Asher-1/MultiViewRecon) reference). One
monolithic libAICore task serves **ten model architectures**, routed by the
GGUF `general.architecture` key:

| Variant (tab order) | Architecture key | Camera outputs | Notes |
|---|---|---|---|
| VGGT-Omega 1B 512 *(first tab, single-pass baseline)* | `vggt_omega` | pose_enc 9 (absT + quat + FoV) | single-pass VGGT-Omega 512 px checkpoint |
| VGGT-Omega 1B 416 (reproduce) | `vggt_omega` | pose_enc 9 | paper-reproduction 416 px checkpoint |
| VGGT-Omega 1B 256 (text) | `vggt_omega` | pose_enc 9 + text embedding | language-aligned head |
| MapAnything | `mapanything` | c2w 4x4 + mask + metric scale | metric scale & poses pick |
| Pi4 | `pi4` | c2w 4x4 + metric scale (pre-folded) | patch 16, 512 px; sigmoid-probability confidence (CC-BY-NC) |
| Pi3X | `pi3x` | c2w 4x4 | balanced paper-pinned alternative |
| Pi3 | `pi3` | c2w 4x4 | camera-frame depth convention |
| VGGT-1B | `vggt` | pose_enc 9 + view0-frame points | original VGGT point head |
| DUSt3R | `dust3r` | none (pairwise view1 frame) | throughput / small devices |
| MoGe-2 | `moge2` | none (monocular metric camera frame) | single input image; metric depth/local points, binary mask, pixel intrinsics, exp(scale) metric factor; patch 14, 518 px (CC-BY-NC-SA 4.0) |
| MoGe-3 | `moge3` | none (monocular metric camera frame) | single input image; as MoGe-2 plus L2-normalized normal map; patch 14, 518 px (CC-BY-NC-SA 4.0) |
| LoopMap | `loopmap` | pose_enc 9 + official c2w 4x4 + pixel intrinsics | multi-view 512 px (patch 16); adaptive recurrent refinement loop (K_stop via latent-token RMSE), no confidence map (FAIR Noncommercial Research License); official ETH3D 2-32-view protocol row leads VGGT-Omega on every reported metric (paper Tab. 34) |

Each variant page offers its published quantizations (F16 and Q8_0 for
every variant, plus Q5_K or Q6_K where the family publishes one — 31 files
total; Q8_0 marked *recommended*) plus a custom-GGUF path. MoGe-2/MoGe-3
are monocular: the shared input list can hold the whole scene/image set
(up to 64 views) so any frame can be selected, and *Run* feeds only the
selected image to the model. LoopMap exposes its adaptive refinement-loop
controls (`Max refinement passes`, `Stopping cutoff (latent RMSE)`,
`Stopping patience`) and the upstream `strict`/`stretch`/`crop_resize`
preprocessing modes on its page. DUSt3R requires exactly 2 images; the other
families accept multi-view sets. The catalog
mirrors the HF repo file list exactly: no row points at an unpublished file.
Pi4 and VGGT-1B stop at Q8_0 by upstream decision: their Q6_K / Q5_K tiers
were measured and retired (Pi4's gates failed 0/3 — metric-scale and
tracking errors above bound — and the files never got smaller than Q8_0,
whose non-Linear parameters stay F32 in every tier; upstream
`benchmarks/charts/fleet/fleet_summary.md`). The pi4 checkpoint combo
carries this note as a tooltip.

Model-accuracy comparisons must use the protocol boundary of the E2E gates:
on the official TDX-style ETH3D multi-view headline protocol (2-32 views,
924-set composition, paper Tab. 34; upstream's 66-set PyTorch reproduction
and same-harness 2-16-view multi-view table agree) LoopMap reports every
metric ahead of VGGT-Omega, while the legacy 130-set 2-view slice is
parity/history only and its raw means are dominated by rare adaptive-loop
failures (one outlier pair adds 1.38 deg to the 1.73 deg rotation mean).
Compare models only on the same protocol, shipped path and precision policy;
see the E2E accuracy gates below.

## Build

```bash
-DPLUGIN_STANDARD_QMULTIVIEWRECON=ON   # requires AICore_ENABLED=ON
```

## Dialog layout (qYOLO contract)

- Global **Device / Threads** row rendered once above the model list.
- Left-hand **model list** (one item per variant, first = vggt-omega-512)
  driving a stacked widget: **one page per model variant**, each with its
  checkpoint combo, custom path, image size / resize mode and output
  toggles.
- All pages **share** the common components: the multi-view input block
  (add files / import from DB / preview; capped per architecture — 64 views
  including the monocular MoGe candidate lists, 300 on Pi4), the Run/Cancel
  row, the *Use test data* controls, the progress bar and the log.

## Use test data

The *Use test data* button downloads the official ETH3D benchmark scenes
(upstream-parity inputs) from the `multi_view_recon_test_data` release on
<https://github.com/Asher-1/cloudViewer_downloads/releases/tag/multi_view_recon_test_data>
into the shared cache root:

```
~/cloudViewer_data/download/<scene>.zip          (streamed SHA-256 verified)
~/cloudViewer_data/extract/multi_view_recon_test_data/<scene>/   (extracted)
```

The tag was renamed server-side (re-checked 2026-12-07: the tag page answers
`200`, the scene assets `302` onto the CDN). GitHub does not redirect a
renamed tag, so only the canonical `multi_view_recon_test_data` URLs serve the
scenes and no download mirror is published.

The first run downloads (scenes are 224 MB – 1.6 GB); later runs load the
cached scene instantly. After loading, the dialog fills the multi-view
input list (capped at 64 views) and `Run` starts the reconstruction. On the
monocular MoGe-2/MoGe-3 pages the whole scene is filled as the candidate
list too; select any frame and `Run` reconstructs that selected image.

The **Pi4** page has its own test-data row (*Official example* → `Load`):
the seven `examples/` clips of the official Space
(<https://huggingface.co/spaces/yyfz233/Pi4>, BMX Pump Track, Figure Skating,
Kart, Cycling, Modern Home, Waterfall Surfing, Rooftop Pursuit) are bundled
as one archive on the same release (`tag pi4-examples`, SHA-256 pinned in
`aicore/asset_digests.h`, per-member provenance in its `catalog.json`) and
cached through the shared repository like every other dataset:

```
~/cloudViewer_data/download/pi4_examples.zip
~/cloudViewer_data/extract/multi_view_recon_test_data/pi4_examples/<clip>.mp4
```

`Load` fills Video input, the clip's published stride, tracking on, query
frame 0 and the 150-frame limit; `Run` then downloads a missing archive once
(through `ensureDatasetReady`) and reconstructs. The dataset is complete only
when the catalog and all seven clips are extracted. The shared **Use test
data** row (scene combo → *Pi4 example videos (official)*) shows the Pi4 page
and loads the *Official example* selection into the fields + preview
(download once → fill); filling never runs the model — `Run` is the separate,
explicit inference action. `tests/test_multi_view_recon_dialog.cpp` covers
cached reuse, the miss / transport-failure / closed-window paths and the
retained-ZIP repair on the real dialog; `test_qmultiviewrecon_dialog
--sample-cache <absent-root>` is the explicit real cold download (not a
ctest).

The scene combo follows the active page: entering the Pi4 page selects
*Pi4 example videos (official)* (leaving restores the last image scene),
and filling an ETH3D image scene while the Pi4 page is active switches its
**Input type** to *Images* so `Run` consumes the filled views instead of
demanding a video file.

On the Pi4 page in **Video** mode, a filled existing video path switches the
preview column to the shared `VideoPlaybackWidget` (`video_base`): background
decode, shared Play/Pause button, draggable seek slider with scrub thumbnails
and playback speed. A fill (test data or a file pick) parks **paused on the
first frame** (`startVideoFilePaused`); playback starts only on the user's
explicit Play click, and seeking while paused paints the target frame. The
transport lives in `video_base`, so every video-file plugin gets the same
controls. The image-list preview and its transport stay for *Images* mode and
the other pages; `Run` pauses manual image-list playback while it owns that
preview. Once playing, the video preview is an independent input monitor with
its own decode clock (the worker decodes its own frames), so it keeps playing
and seeking through a run.

## Output frame

No reference file is needed. Images alone determine the relative camera
poses and the scene shape; they cannot determine where the world origin is
or which way it faces. A scale-free model cannot determine the scale
either (VGGT authors, facebookresearch/vggt#56: normalised training by
design). Every family therefore outputs the frame its official release
outputs, and AICore is bit-exact with the upstream MultiViewRecon
reference there:

| Family | Origin / orientation (official) | Unit |
|---|---|---|
| vggt, vggt-1b, vggt-omega | first camera = identity (VGGT paper, GT normalisation) | normalised (training GT scaled to mean point distance 1) |
| mapanything | view 0 (`model.py`: "poses in the frame of the reference view 0") | metric (`metric_scaling_factor`) |
| dust3r | view 1 | scale-free |
| pi3 | reference-free: poses in a learned frame, view 0 is NOT identity (official README; the first-view re-expression in `demo_gradio.py` is commented out) | scale-free |
| pi3x | as pi3 | approximate metric (official README) |
| pi4 | as pi3 (`visualization.py` re-expresses nothing) | metric (`metric_scale`, already folded into the points and pose translation) |
| moge2, moge3 | metric camera frame (monocular single view; camera at origin) | metric (`exp(scale head)`, already folded into the local points and depth) |
| loopmap | view 0 reference frame (official c2w relative to view 0) | relative (depth/points scale-free) |

Chunked runs express every chunk in chunk 0's frame. Measured on the
courtyard (38 views, CUDA, budget 64; mapanything / pi3x / vggt-1b ran as
19-view chunks), as the Sim3 scale needed to reach the metric GT frame:
vggt-omega-1b-512-f16 11.34, vggt-1b-q8_0 8.64 (normalised units),
mapanything-q8_0 0.915 and pi3x-q8_0 1.42 (metric models; 1.0 would be
exact). Between chunks the boundary Sim3 scale is 1.03 for mapanything but
2.37 for pi3x, so on this scene pi3x's "approximate metric" is per pass, not consistent
across passes. pi3x camera 0 on the sacre_coeur pair is a general rotation
(R00 = -0.64), as the reference-free design predicts.

Placing the result in an external world (geodetic, site survey, a
benchmark GT) needs external correspondences, the same as COLMAP's
`model_aligner` (>= 3 known camera centers, Sim3). The plugin reads two such
sources, both through `MultiViewReconReconstruction::anchor_to_reference`: the
WAI `scene_meta.json` of the benchmark scenes (below), and your own camera
positions in the `model_aligner` text format (see *Your own camera
positions*). The benchmark file comes first because the upstream
upstream reference e2e point clouds are expressed in it:

The upstream e2e point clouds
(`benchmarks/results/*/e2e_*/*.ply`, `scripts/e2e_full_scene.py` default
`--align gt`) are NOT in the model frame: they are moved by one robust Horn Sim3
from the predicted camera centers to the benchmark GT centers of
`scene_meta.json` (courtyard: scale 11.34, metres). Overlaying an upstream PLY
on a model-frame result therefore shows a rotated, ~11x smaller copy with
identical inference underneath.

When every input sits in one `<scene>/images/` directory next to
`<scene>/scene_meta.json` (the WAI layout of the test scenes) and *Anchor to
the benchmark frame* is checked (default), the dialog applies that same Sim3
(`MultiViewReconReconstruction::anchor_to_reference`, numpy-median robust Horn,
2 iterations; per chunk for streamed scenes, see *Scene driver*) to the
cloud and the cameras, which also enables the 2 cm
conf-priority voxel. Headless runs take the file explicitly (`GT_META`);
inputs without a `scene_meta.json` stay in the official model frame above
(with the 2 cm voxel only for the metric families). Measured
(courtyard, 38 views, vggt-omega-1b-512-f16, CUDA): Sim3 scale 11.3405
(numpy upstream `robust_sim3` on the same cameras: 11.340496), 4,794,314
points vs upstream `cpp_f16single_global_38f.ply` 4,818,539, extent
25.81 x 23.48 x 18.66 vs 25.79 x 23.48 x 18.68 m, nearest-neighbour distance to
the upstream cloud median 1.15 cm / p95 2.29 cm (2 cm voxel; upstream's own
cpp-vs-torch median is 1.54 cm). Without the anchor: extent 1.9 x 1.9 x
2.3, median distance 0.25 m.

All 13 *Use test data* zips ship full benchmark GT: `<scene>/scene_meta.json`
beside `<scene>/images/` (GT camera poses/intrinsics and covisibility index),
`<scene>/depth/*.exr` metric depth maps for the posed frames, and
`<scene>/covisibility/v0/pairwise_covisibility--NxN.npy` (checked against
every release zip's central directory; each zip is SHA-256 pinned in
`aicore/asset_digests.h`). The default *Use test data* scene is courtyard
(38 views, 38 GT depth maps), so the benchmark anchor and GT depth/pose
comparisons work on any machine that downloads the test data. The dialog
also logs whether the loaded test scene carries GT files (`Test scene GT:`
followed by the `scene_meta.json` and depth-map counts). Inputs without the
files are not an error: they keep the official model frame.

### Automatic ground-truth evaluation

Whenever the inputs sit under `<scene>/images/` beside `<scene>/scene_meta.json`
(all 13 *Use test data* scenes), or `GT_META` names a WAI scene/meta, the GUI
worker and the headless command automatically score the finished result
against GT (pure CPU, after inference) through the AICore C ABI
`aicore_multi_view_recon_evaluate_against_gt` / `..._input_against_gt`:

- **Console** (title `MultiViewRecon Evaluation — <scene> (<model>, <memory>,
  <resize>)`, 4 significant digits, fixed-pitch aligned rows, metric labels
  carry the direction arrow `↑` higher-is-better / `↓` lower-is-better and
  Notes repeats the legend and a `Units:` line): Depth AbsRel, RMSE, Log10,
  delta1/2/3, Inlier@1.03/1.05; Pose ATE-RMSE/Mean/Median, RPE-Trans/Rot,
  AUC@5/15/30 (c2w, ETH3D avg-dis normalization, Horn/Kabsch rigid
  alignment); Intrinsics focal_rel_err / principal_point_err; Cloud Accuracy,
  Completeness, Chamfer, F-Score@tau (0.05 norm), Normal Consistency; Mask
  IoU (moge2/moge3/mapanything predicted mask >= 0.5 vs GT valid depth);
  Normal Head (moge3 normal head vs GT depth-derived normals); Track-3D
  Chamfer (pi4 tracking `tracks_3d` vs GT cloud when tracking is enabled);
  Ray Directions (mapanything only); Notes (depth convention, scale factors,
  LoopMap K_stop/memory/chunks/inference ms). Every row's meaning column
  starts with an explicit `[unit]` tag (`[unitless ratio]`,
  `[normalized scene units]`, `[log10 ratio, unitless]`, `[fraction 0..1,
  unitless]`, `[degrees]`, `[percent 0..100]`, `[pixels]`, `[cosine 0..1,
  unitless]`); numeric value columns stay parseable. Optional Mask /
  Normal Head / Tracking sections appear only when the architecture produces
  that output.
  LoopMap also emits one compact evolution row per decoded pass (`LoopMap
  pass K/max (signal↓=...): AbsRel↓=... RMSE↓=... δ1↑=... ATE↓=...
  Cham↓=... FS↑=...`) with `[K_stop ✓] [memory=..., chunks=...]` on the
  stopping pass. Without GT the console prints exactly `No benchmark GT
  detected for current scene; accuracy evaluation skipped.` and never raises
  an error or dialog.
- **RESULT_JSON**: `accuracy_metrics` carries the same grouped object
  (`depth` / `pose` / `intrinsics` / `cloud` / `ray` / `mask` / `normal` /
  `tracking`, plus `loop_passes` for LoopMap and
  `matched_views`/`gt_frames`/scale factors). JSON-RPC
  `multiviewrecon.reconstruct` forwards it beside `loop`, and the child
  stdout (captured in the RPC `stdout` field) contains the console table.
- **Python**: `MultiViewResult.evaluate(gt_scene_dir, view_paths=[])` returns
  the same dict (`None` marks unavailable metrics).
- **Model differences**: mapanything depth is ray-distance converted to
  z-depth and its unit rays are scored against GT rays; dust3r skips pose
  (pair-wise, no global poses) and scores its common view-0 frame instead
  (GT depth mapped with GT poses, radial relative depth, common-frame
  pointmaps); MoGe-2/MoGe-3 are monocular and skip pose; every posed family
  is normalized to c2w before ATE/RPE; MoGe-2/MoGe-3 and MapAnything report
  Mask IoU; MoGe-3 adds the Normal Head consistency row; pi4 tracking adds
  Track-3D Chamfer when tracking is enabled; LoopMap per-pass rows require
  decoded passes (`LOOP_DECODE_STEPS` or the K_stop pass the runtime already
  retains). Confidence is not scored: the WAI benchmark ships no confidence
  reference and the model families use incompatible confidence scales
  (1+exp vs sigmoid probabilities), so confidence remains a scene-filter
  input only. `benchmarks/aicore/tasks/multi_view_recon/gt_table_checks.py`
  runs all ten architecture families on courtyard and checks the console
  table and `accuracy_metrics` groups.

### Your own camera positions

To put your own images in a real-world frame (GPS, a total-station survey,
UTM / national-grid coordinates, a lab frame), give the known camera
positions as the text file COLMAP's `model_aligner --ref_images_path` takes
(a file prepared for COLMAP geo-registration works unchanged):

```text
# image_name X Y Z            (lines starting with '#' are skipped)
DSC_0286.JPG 3.2501 -1.7002 1.5234
seq1/DSC_0287.JPG 3.9102 -1.6511 1.5310
```

- GUI: *Reference cameras* (file + `X Y Z` / `GPS lat lon alt`); it wins
  over a benchmark `scene_meta.json`. Headless: `REF_IMAGES_PATH` +
  `REF_IS_GPS 0|1` (required: COLMAP defaults `--ref_is_gps` to 1, so no
  value is assumed; exclusive with `GT_META`; relative paths resolve against
  `OUT_DIR` like `GT_META`). JSON-RPC: `ref_images_path`, `ref_is_gps`.
- `image_name` is matched against the input file path: the file name or a
  trailing part of it. Lines naming no input are ignored (as in COLMAP); a
  name matching two inputs, an input named twice, a malformed line or fewer
  than 3 matched inputs fail the run before the model loads. DB-imported
  images are staged under random names and are not matched.
- `GPS lat lon alt`: WGS84 degrees / metres, converted to local
  East-North-Up metres about the file's first line, exactly
  `model_aligner --ref_is_gps 1 --alignment_type enu`.
- Large cartesian coordinates (any axis of the first line >= 1e4) are
  stored relative to that value truncated to hundreds
  (`ecvGlobalShiftManager::BestShift`); the DB clouds carry it as their
  global shift and the headless PLY switches to double xyz, so nothing is
  lost to float (whose spacing at x = 500000 / y = 4100000 is 3.1 cm /
  25 cm).
- The Sim3 is refused when the centers are (nearly) collinear: their spread
  across the main axis must exceed the median fit residual, otherwise the
  rotation about a straight camera path is noise. Benchmark scenes have
  0.29-2.6 m of such spread.

Measured (meadow, 15 views, vggt-omega-1b-512-q8_0, CUDA; references taken
from the scene's GT centers):

| Reference file | Result |
|---|---|
| `X Y Z` = GT centers | PLY byte-identical to the `GT_META` run |
| `X Y Z` + (500000.12, 4100000.46, 250) | per-view clouds = `GT_META` + shift within 3.4e-5 m; double PLY |
| GPS lat/lon/alt of the same centers | per-view clouds = `GT_META` - first center within 2.9e-6 m |
| all three, GUI worker vs headless | byte-identical |
| COLMAP 4.3 `model_aligner` on the same model-frame cameras (`custom` and `--ref_is_gps 1 --alignment_type enu`) | camera centers within 1.29 cm median / 3.66 cm max of ours; residual to the references 5.37 cm (COLMAP) vs 5.28 cm (ours) |

The fused cloud's 2 cm voxel grid is anchored at the frame origin, so a
frame moved by a non-multiple of 2 cm (the ENU origin above) fuses slightly
different survivors (1,567,409 vs 1,566,693 points); the hundreds-truncated
offset keeps the grid aligned with your own frame.

## Model cache

Published GGUFs: <https://huggingface.co/Asher-1/multi_view_recon>
(31 checkpoints, SHA-256 pinned in `aicore/asset_digests.h`, catalog
exposed through `test_catalog_dump_urls --json`). Cached under
`~/cloudViewer_data/extract/multi_view_recon_models/`; the dialog downloads a
missing checkpoint through the shared `ecvModelDownloader` on first Run.

### Naming (qMultiViewRecon)

The plugin, the AICore task, the public C ABI and the published model
repository carry the `multi_view_recon` spelling throughout, and no pre-rename
compatibility path survives:

- **Cache directory**: `extract/multi_view_recon_models/` is the only model
  cache location (`aicore::multi_view_recon_model_cache_dir()`, shared by
  QuerySplat's encoder lookup).
- **Download URL**: every catalog row publishes only its canonical
  `Asher-1/multi_view_recon` URL (all 31 rows resolve at the pinned revision);
  the pinned SHA-256 still gates the finalized file.
- **Test-data group directory**: the 13 ETH3D scene bundles and the Pi4 archive
  land in `extract/multi_view_recon_test_data/`, which `ecvTestDataRepository`
  resolves directly. The release tag was renamed server-side and GitHub does
  not redirect a renamed tag, so only the canonical download URLs serve the
  scenes.
- **Stale DB entities**: previous runs are recognized by their
  `MultiViewRecon_*` / `MultiViewReconDepth_*` names and kept in the DB tree
  disabled (unchecked) when a new run starts; remove them manually to clear.

An installation that still holds the old directories must move them (or
re-download) once.

Verified on this tree (2026-12-07):

- Patch-chain replay: configure detects the changed signature (`ggml: patch
  inputs changed; refreshing fetched source tree`), and all six manifests —
  `manifest`, `cuda-manifest`, `vulkan-manifest`, `cuda-vulkan-manifest`,
  `metal-manifest` on the embedded `ggml/` root and `llama-root-manifest` on
  the llama root — replay forward from an extracted pristine `707616fe`
  archive with zero conflicts (re-verified 2026-12-15 after the reference
  alignment below retired the pre-v0.27.0 flash-attention twin).
- Catalog re-counted against the live repository: 31 rows over 12 variants
  (2-3 published quantizations each, including the MoGe-2/MoGe-3 and LoopMap
  additions at the pinned revision). The header previously described 8
  variants / 36 rows, which matched neither the array nor the upstream
  publication.

The headless keyword is `-MULTI_VIEW_RECONSTRUCT` and the JSON-RPC method is
`multiviewrecon.reconstruct`. The C ABI symbols are
`aicore_multi_view_recon_*`, and `aicore_multi_view_recon_abi_version()`
returns 6 (the GT evaluation API carries its own
`AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION` = 2).

## Outputs

- **Merged world-frame point cloud** (RGB colored, added to the DB tree,
  `MultiViewRecon_<model>_<device>`): composed per architecture from the typed
  inference results — world/common-frame points when the model publishes
  them, local points lifted by the c2w pose (pi3 family), depth unprojected
  through the pose_enc FoV intrinsics (vggt family), or the metric
  camera-frame local points filtered by the binary mask (moge2/moge3).
  MoGe-2/MoGe-3 also publish pixel intrinsics (and MoGe-3 per-pixel normals)
  through the typed result. LoopMap publishes pose_enc plus the official c2w
  and pixel intrinsics (world points are composed from the typed points); it
  has no confidence/mask/normal head. After the
  export the plugin frames the cloud with `zoomOnEntities` so the whole
  reconstruction is visible at once (`addToDB`'s generic auto-zoom is
  suppressed whenever the subtree carries IMAGE children such as the
  depth/conf rasters).
- **Raster folders**: `MultiViewReconDepth_*` (turbo depth), `MultiViewReconConf_*`
  (normalized confidence; posed/conf-head families only), `MultiViewReconMasks_*`
  (validity mask; mapanything/MoGe), `MultiViewReconNormals_*` (camera-frame
  RGB normal map, `n*0.5+0.5`, black outside the mask; MoGe-3 only) and
  `MultiViewReconCameras_*` (posed families). Pose-less MoGe results have no
  camera folder; their per-view pixel intrinsics are stored on the merged
  cloud as `MultiViewRecon/Intrinsics` JSON metadata (`[[fx,fy,cx,cy],...]`).
- **LoopMap adaptive refinement loop**: the LoopMap page exposes *Max
  refinement passes* (`loopmaxsteps`, default 32, GUI range 1..64, matching
  the official `AdaptiveStopping` default 32 in
  `loopmap/models/adaptive_stopping.py`; the C ABI, headless command and
  JSON-RPC use the same default), *Stopping cutoff (latent
  RMSE)* (default 0.2), *Stopping patience* (default 1), *Decode all
  passes* (`decodeAll`, default on: disables the extra decoded passes list
  and decodes/retains every executed pass `1..K_stop` on every surface: GUI,
  worker, headless command and JSON-RPC; adaptive stopping still ends the
  loop at `K_stop <= max_steps` and never refines past it), *Extra decoded passes*
  (`decodeSteps`, comma-separated steps in `[1, max_steps]`, used when
  *Decode all passes* is unticked; default empty), *F32 accuracy profile*
  (`f32Accuracy`, default on; on Metal the F32 profile keeps F32
  activations and stages the W8A16 trunk weights F16 — bit-identical,
  because the non-tensor mul_mm kernel rounds operands to half for
  simdgroup MMA anyway — while the remaining quantized weights stay F32
  matching the CPU/CUDA reference; the fast profile additionally casts
  flash-attention K/V to F16, runs the aggregator blocks as a native F16
  activation island (`acv_linear_f16`, F16 norm/rope/attention/gelu) and
  uses F16 im2col for the conv path; the Metal 0070 follow-up also adds
  bit-identical `k == s == 2/4` `conv_transpose_2d` fast kernels, a
  128-thread `mul_mm` F32 store and F32 fused-norm recompute), *Accelerate*
  (`accelerate`, upstream preset `auto|balanced|sparse|low_vram|off`, default
  `auto` = balanced on GPU, off on CPU; explicit presets also run natively on
  CPU), *Accelerate backend* (`accelerateBackend`, `auto|triton|pytorch`,
  default `auto`: `auto`/`pytorch` resolve to the native ggml path, `triton`
  is accepted only on CUDA/Vulkan and rejected on CPU/Metal), *Memory preset*
  (`memoryPreset`, upstream `memory_efficient` preset
  `auto|on|offload|low_vram|off`, default `auto` = GPU 65536-token chunks,
  host offload above 1,000,000 patches and W8A16, Metal unified memory
  disables host offload, CPU resolves to off), *Quantize weights*
  (`quantizeWeights`, `-1` auto / `0` off / `1` on W8A16 INT8 trunk),
  *Chunk tokens* (`chunkTokens`, default `0` = follow the resolved preset),
  *Retained outputs* (`retainedOutputs`, `auto` default = dense only on
  endpoint/decode passes, or `dense`/`camera`/`none`), *Sequence-parallel
  GPUs* (`numGpus`, default `1`, GUI range 1..16; upstream `--num-gpus`;
  > 1 splits the views across that many visible GPUs of the selected family
  or reuses an explicit indexed device / CPU for single-device protocol
  validation, requires a memory-efficient schedule), persisted under
  `loopmap/*`; the loop settings carry `loopmap/settingsVersion = 4` so the
  version-2 demo default `loopmap/maxSteps = 8` migrates once to the
  official default 32 and a pre-version-4 saved *Decode all passes* off
  migrates once to the default on, while version-4 explicit values are
  preserved; the
  headless command accepts `LOOP_MAX_STEPS`, `LOOP_CUTOFF`,
  `LOOP_PATIENCE`, `LOOP_DECODE_STEPS`, `LOOP_DECODE_ALL` (default 1),
  `LOOP_F32_ACCURACY`, `NUM_GPUS`
  (`LOOP_NUM_GPUS` alias), `ACCELERATE`
  (`auto|balanced|sparse|low_vram|off`, default `auto`), `ACCELERATE_BACKEND`
  (`auto|triton|pytorch`, default `auto`), `MEMORY_MODE` /
  `MEMORY_PRESET` (`auto|off|on|offload|low_vram`, default `auto`),
  `QUANTIZE_WEIGHTS`, `ACCELERATE_BUDGET`,
  `ACCELERATE_DENSE_TOKEN_THRESHOLD`, `ACCELERATE_MIN_SAMPLED_KEYS`,
  `ACCELERATE_WARM_START_KMEANS`, `ACCELERATE_SEED`, `MEMORY_EFFICIENT` and
  `HOST_OFFLOAD_ABOVE_PATCHES` (legacy overrides), `CHUNK_TOKENS` and
  `RETAINED_OUTPUTS` (`auto|dense|camera|none`), JSON-RPC accepts the matching
  `loop_*` keys (`loop_max_steps`/`loop_cutoff`/`loop_patience`/
  `loop_decode_steps`/`loop_decode_all` (default true)/
  `loop_f32_accuracy`/`loop_accelerate`/
  `loop_accelerate_backend`/`loop_memory_mode`/`loop_memory_preset`/
  `loop_quantize_weights`/
  `loop_accelerate_budget`/`loop_accelerate_dense_token_threshold`/
  `loop_accelerate_min_sampled_keys`/`loop_accelerate_warm_start_kmeans`/
  `loop_accelerate_seed`/`loop_memory_efficient`/`loop_chunk_tokens`/
  `loop_host_offload_above_patches`/`loop_retained_outputs`/`loop_num_gpus`),
  and the public
  C ABI exposes `aicore_multi_view_recon_options_set_max_steps`,
  `..._set_cutoff`, `..._set_patience`, `..._set_decode_steps`,
  `..._set_decode_all`, `..._set_f32_accuracy`, `..._set_accelerate`,
  `..._set_accelerate_backend`, `..._set_memory_preset`,
  `..._set_quantize_weights`, `..._set_accelerate_budget`,
  `..._set_accelerate_dense_token_threshold`,
  `..._set_accelerate_min_sampled_keys`,
  `..._set_accelerate_warm_start_kmeans`, `..._set_accelerate_seed`,
  `..._set_memory_mode` (`AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_*`),
  `..._set_memory_efficient`, `..._set_chunk_tokens`,
  `..._set_host_offload_above_patches`, `..._set_retained_outputs`,
  `..._set_num_gpus` plus the
  `result_stop_step` / `result_stopped` / `result_executed_steps` /
  `result_signals` / `result_loop_pass_count` / `result_loop_pass_step` /
  `result_select_loop_pass` accessors and the resolved-schedule / weight
  accounting accessors (`context_accelerate_preset`,
  `context_accelerate_backend`, `context_memory_preset`,
  `context_accelerated`, `context_quantize_weights`,
  `context_retained_outputs`, `context_chunk_tokens`,
  `context_host_offload_above_patches`, `context_num_gpus`,
  `result_weights_buffer_bytes`,
  `result_w8a16_resident_bytes`, `result_w8a16_f16_bytes`,
  `result_device_free_bytes`, `result_device_total_bytes`). The `K_stop` pass is the primary
  result; `RESULT_JSON` and `MultiViewResult` carry the loop metadata,
  transition signals and per-pass timings, the plugin console logs one live
  line per executed refinement pass (`LoopMap chunk C pass K/max:
  latent_rmse↓=<signal> (unitless, cutoff=<cutoff>), pass_ms=<value> ms,
  elapsed_ms=<value> ms [K_stop]`; `latent_rmse↓=n/a` on pass 1), then each
  chunk's `K_stop`/executed/decoded/signals with pass/unit labels and the
  effective stopping options, the
  transition signals and per-pass wall-clock ms, plus the
  upstream `timing_ms` breakdown (`build_graphs`, `encode`, `refine_total`,
  `decode_total`, `inference_total`), and the GUI log ends with a total
  `Timing:` summary (load/decode/reconstruct/postprocess/total). Live pass
  lines spell units explicitly (`latent_rmse↓=<value> (unitless,
  cutoff=<cutoff>), pass_ms=<value> ms, elapsed_ms=<value> ms`; the chunk
  summary reads `K_stop↓ <k> passes (...), executed=<n> passes,
  decoded=<n> pass(es)`).
  `RAW_OUTPUT_DIR` exports the primary `K_stop` files plus every decoded pass
  as `pass<K>.{pose_enc,c2w,intrinsics,depth,points}.bin` (`pass_steps` in
  `RESULT_JSON` lists the decoded steps). The upstream sequence-parallel
  schedule (P > 1) is wired in-process through `NUM_GPUS` /
  `loop_num_gpus` / `aicore_multi_view_recon_options_set_num_gpus`: each rank
  owns a contiguous view slice (earlier ranks take the remainder, upstream
  `split_views`), its own ggml backend lease, weights and graph inventory, and
  the ranks exchange K/V, register and camera tensors with
  `ggml_backend_tensor_copy` (ggml's cross-device copy with host fallback).
  Unindexed `auto`/`cuda`/`vulkan` require that many visible GPUs and allocate
  `family:0..P-1`; an explicit indexed device (e.g. `cuda:0`) or `cpu` reuses
  one device for protocol validation; fewer views than ranks fall back to
  rank 0 like `ParallelLoopMapper`; `MEMORY_MODE off` is rejected by the
  schedule resolver. LoopMap preprocessing defaults to `strict` (first-image
  long-side grid, patch-multiple sides, >1% aspect mismatch rejected);
  `stretch` resizes every view to that grid without the aspect check, and
  `crop_resize` applies the official MapAnything benchmark
  `crop_resize_if_necessary` protocol (Lanczos cover-resize when
  downscaling, bicubic when upscaling, then centered crop to the grid). The
  memory-efficient schedules chunk internally while retaining one joint
  attention over all views, so the plugin/headless driver keeps them in one
  forward by default (no overlapping sliding-window chunks) unless
  `MAX_FRAMES_PER_PASS` is set explicitly or responsive streaming is enabled.
  `RAW_OUTPUT_DIR` exports the raw model-frame tensors before the optional
  reference-frame anchor (which is a display/export alignment to benchmark
  GT camera centers), and bundle adjustment stays off by default, matching
  the official benchmark protocol.
- **LoopMap demo alignment (Gradio parity)**: the LoopMap page mirrors
  `loopmap-ggml` `demo/demo_gradio.py` and the upstream viewer:
  - *Mode* `Reconstruction` / `SLAM (keyframes)` (persisted with *Decode all
    passes*, the video path (`loopmap/video`, restored on the next session like
    a regular preference) and the video/SLAM settings under `loopmap/*`).
    *Decode all passes* defaults on (upstream demo default), disables the
    extra decoded passes list and decodes/retains every executed pass
    `1..K_stop` through the explicit
    `aicore_multi_view_recon_options_set_decode_all` /
    `aicore_multi_view_recon_ctx_set_decode_all` option (adaptive
    stopping still bounds the loop by `Max refinement passes`).
  - Optional *Video* input (video file ignores the shared image list):
    Reconstruction samples every `max(1, round(fps / video_fps))`-th source
    frame (`Video frames/s` 0.5-10, default 1; source fps falls back to 30),
    labeled `video_%06d.png`, without resizing (the model preprocessing still
    applies the LoopMap `strict` grid). SLAM scans the source timeline and
    decodes only the chosen keyframes.
  - *SLAM keyframes* group: *Sequence rate (Hz)* (default 20; video uses its
    original frame rate), *Max keyframes* (default 200, 0 = no limit), *Token
    budget* (default 1,147,968 keyframes x patches, 0 = no limit), *Max
    keyframe rate (Hz)* and *Min keyframe rate (Hz)* (0 = off; the minimum
    overrides the caps and may not exceed the sequence rate). The helper
    `MultiViewReconLoopSlam` ports upstream `loopmap.slam`:
    `inference_size_hw` (long side 512, patch 16, half-up rounding),
    `keyframe_stride` (`capped_stride` = `1 + (N-2)//(cap-1)`, token cap
    `budget // patches_per_frame`, max-rate `ceil(stream_hz/hz - 1e-9)`,
    min-rate `floor(stream_hz/hz + 1e-9)`), `keyframe_positions` (stride plus
    the last frame), and `interpolate_camera_to_world` /
    `interpolate_intrinsics` (slerp rotation, linear translation and
    intrinsics on the presentation time axis or frame indices; keyframe poses
    kept exactly, outside span held at the nearest pose). Timestamps follow
    the upstream sources: explicit `LOOP_SLAM_FPS` override, else video
    presentation times when the backend reports a monotonic timeline (stream
    rate from the video fps; without one, headless derives
    `(N-1)/(t_last-t_first)` like `demo_slam`, while the GUI worker uses the
    Gradio `stream_fps` fallback 20 Hz), else video fps, else frame index in
    headless / constant-rate `fps_override` in the GUI, else frame index;
    images use the sequence rate when positive, else frame indices
    (`demo_slam --fps` default in headless; the GUI sequence rate defaults
    to Gradio's 20 Hz).
  - Headless / JSON-RPC demo parity: the command adds `VIDEO` (video file
    exclusive with `IMAGE`), `VIDEO_FPS` (default 1.0) / `VIDEO_EVERY`
    (reconstruction sampling, upstream `loopmap-infer`), `LOOP_DECODE_ALL`
    (default 1: decode every executed pass `1..K_stop`, adaptive stop
    applies; set 0 to keep only K_stop plus `LOOP_DECODE_STEPS`), `LOOP_MODE`
    (`reconstruction|slam`), `LOOP_SLAM_FPS` (default 0 = unset, matching
    `demo_slam --fps`: image sequences use frame indices and a video keeps
    PTS / video fps / frame indices with a PTS-derived `stream_hz`; a
    positive value gives image sequences a constant rate and overrides a
    video timeline like `demo_slam --fps`),
    `LOOP_SLAM_MAX_KEYFRAMES` (default 0 = no limit, matching
    `demo_slam --max-keyframes`; the Gradio/GUI panel defaults 200),
    `LOOP_SLAM_TOKEN_BUDGET` (default 1,147,968, 0 = no limit),
    `LOOP_SLAM_KEYFRAME_HZ`, `LOOP_SLAM_MIN_KEYFRAME_HZ` (0 = off),
    `LOOP_SLAM_STRIDE` (explicit stride override), `MAX_POINTS` (default
    2,000,000; max points written to `keyframes.ply`/`scene.glb`, upstream
    `demo_slam --max-points`) and `NO_SCENE` (0/1; skip `keyframes.ply` and
    `scene.glb`, upstream `demo_slam --no-scene`). JSON-RPC accepts the
    matching `video`, `video_fps`, `video_every`, `loop_decode_all`
    (default true), `loop_mode`, `loop_slam_fps`, `loop_slam_max_keyframes`,
    `loop_slam_token_budget`, `loop_slam_keyframe_hz`,
    `loop_slam_min_keyframe_hz`, `loop_slam_stride`, `max_points`,
    `no_scene` keys. SLAM runs one forward over all keyframes, interpolates
    every decoded pass's cameras and intrinsics onto the full sequence
    timeline (anchored with the same Sim3 as the cloud), and writes into
    `OUT_DIR`: `trajectory.npz` (including `timestamp_source`; float64
    camera/intrinsics arrays like upstream), `trajectory_tum.txt`, one
    `keyframes_K_stop.npz` / `keyframes_K<step>.npz` per decoded pass
    (`images` f32 `(V,3,H,W)` = the exact preprocessed model input, `frames`,
    `keyframes`, `camera_to_world`, `intrinsics`, `depth`, `points`,
    `refinement_steps`),
    `keyframes.ply` (float xyz + u8 rgb, display selection capped at
    `MAX_POINTS`), `scene.glb` (keyframe points + hexagonal tube `camera_%03d`
    frusta and charcoal `trajectory` tube like upstream `wireframe_mesh`,
    omitted with `NO_SCENE`) and `summary.json` (upstream `demo_slam` schema:
    `source`, `timestamp_source`, `trajectory_step`, `num_frames`,
    `stream_hz`, `resolution_hw`, `patches_per_frame`, `stride`,
    `num_keyframes`, `keyframe_selection`, `max_steps`, `stopping_rule`,
    `stop_step`, `stopped`, `executed_steps`, `decoded_steps`, `signals`,
    `accelerate`, `memory_efficient`, `num_gpus`, `load_seconds`,
    `loop_seconds`; `keyframe_selection` keeps the raw option values
    (`token_budget` 0 when disabled, null `max_keyframes`/rate/stride when
    unset); `load_seconds` covers keyframe decode + preprocessing and
    `loop_seconds` the model loop + interpolation, with model load in the
    manifest's `model_load_ms`). The manifest adds a `loop_slam` object (with
    `max_points`, `no_scene`, `keyframes_npz`, `keyframes_ply`, `scene_glb`,
    `summary_json`), `trajectory_npz`/`trajectory_tum` and a `video` object.
    The shared `MultiViewReconLoopSlam` helpers own keyframe selection and
    timeline rules for the GUI worker and headless command alike.
  - DB export: every LoopMap run with decoded passes (including a single
    `K_stop` pass) adds `MultiViewReconPasses_<modelTag>`
    with one `MultiViewReconPass_K<step>_*` group per pass (display cloud +
    `ccCameraSensor` frusta); the merged cloud is unchecked while the
    **LoopMap Studio** dock shows the pass clouds. Keyframe SLAM also adds
    `MultiViewReconTrajectory_<modelTag>` (thin `ccPolyline` of the K_stop
    interpolated trajectory, resampled to <= 2000 segments).
  - **LoopMap Studio** dock: *Play* loops through the decoded passes (wrapping
    like the upstream viewer, 700 ms base interval with 0.5x/1x/2x speed); a
    single decoded K_stop pass (e.g. `Decode all passes` unticked or only one
    pass requested) keeps the display/camera/filter/export controls enabled
    and logs a hint to tick *Decode all passes* for iteration playback
    (Play/slider stay disabled just like the upstream viewer's `<2 passes`
    step group),
    pass slider, *Show cameras*, point size 0.5-10 (default 2), opacity,
    viewer display filters matching the Gradio viewer toggles: *Mask sky*
    (`mask_sky`), *Filter black* (`filter_black`), *Filter white*
    (`filter_white`), *Filter edges* (`filter_edges`) and *Frames* (All or one
    input frame, upstream Frames dropdown; *Mask sky* and *Filter edges*
    start checked like the Gradio panel, brightness filters unchecked),
    *More passes* (1..64, default 4) and *Continue the loop* (upstream
    continue_loop: appends the new pass(es) to the shown pass count plus
    More passes, keeping every already decoded pass and the page's *Decode
    all passes* setting). Incremental continuations of <= 8 passes reuse the
    cached GPU-resident `aicore_multi_view_recon_loop_state`
    (`run_images_state` -> `loop_state_save` / `loop_state_load` ->
    `resume_state`) and the cached context, skipping the encode and already
    executed refinement passes; the Worker also retains the original input
    path list, `loopImages` (processed RGB8 grid) and loop timeline so a
    missing state cache rebuilds the state from retained images
    (`run_images_state` to the old pass then `resume_state`) or falls back to
    a full rerun from those retained images without re-decoding video/images
    from disk. State metadata (model SHA-256, input digest, resolution,
    schedule/stopping config) is validated before loading; any mismatch
    rejects the cache. The merged pass list keeps old pass records and
    appends only new `MultiViewReconPass_K<k>` DB nodes, relabels `K_stop`
    to the highest merged pass step, and preserves the Studio's playback
    position/toggles/filters; LoopStudio `appendResult` performs the
    incremental merge,
    per-pass stats
    with explicit units (`K_stop`/`K<k>`, latent RMSE (unitless), pass time
    (ms), `K_stop: k / max passes`, displayed `pts` and camera count) and
    per-pass export of the selected pass: NumPy `.npz` (`images` f32
    `(V,3,H,W)`, `camera_to_world`, `intrinsics` pixel-center, `depth`,
    `points`, `refinement_steps`, `frames`, plus `keyframes` in SLAM),
    3D scene `.glb` (OpenCV to glTF centered points, upstream hexagonal-tube
    `camera_%03d` frusta (#d62839) and charcoal SLAM trajectory tube only
    while *Show cameras* is ticked; every pass shares the K_stop pass's scene
    center and camera scale), COLMAP `.zip` (`sparse/0/*.bin` with PINHOLE
    cameras, one rig/frame per view, max 100,000 fair-budgeted points each
    with one observation + reprojection error, and `images/frame_%06d.png`),
    TUM trajectory `.txt` (`timestamp tx ty tz qx qy qz qw`, 9 decimals; SLAM
    uses the interpolated timeline) and SLAM trajectory `.npz`
    (`camera_to_world`, `intrinsics`, `is_keyframe`, `keyframes`, `frames`,
    `timestamps`, `timestamp_source`, `stop_step`, `trajectory_step`,
    per-pass `camera_to_world_K<k>`). The filters follow the shared
    `MultiViewReconLoopFilter` helper: brightness thresholds
    `rgb_sum > 48` / `rgb_sum < 720` (u8 equivalent of upstream
    `3*16/255`/`3*240/255`), non-edge masks ported from upstream
    `loopmap/utils/edges.py` (3x3 depth range 3% + normal angle 5 deg), the
    SkySeg non-sky mask from the shared AICore SkySeg C API
    (`aicore/skyseg_capi.h`, `aicore_skyseg_*`, CPU, over the shared native
    `aicore::skyseg` engine also consumed by Lingbot-Map streaming;
    `lingbot-map-skyseg-f16.gguf` located through the shared catalog and
    fetched through `ecvModelDownloader` with the catalog URL/SHA when absent)
    and the viewer point cap `min(4,000,000, max(4,000,000 // passes,
    200000))` (upstream Gradio `--max-points` default 4,000,000); when a cap
    or COLMAP budget applies the subset is drawn with the same
    `np.random.default_rng(0)` PCG64 `choice(n, size, replace=False)` stream
    as upstream (GLB points grouped by 65,536-pixel chunks). The filters apply
    to the viewer display cloud, the `.glb` export and the COLMAP archive
    (sky/edge masks and brightness thresholds, upstream `render()` and
    `_export_colmap`); `.npz`, TUM and SLAM trajectory exports keep the full
    raw pass, and *Frames* only affects the viewer display cloud and `.glb`
    points (COLMAP always exports every frame). The
    helpers are covered by `test_qmultiviewrecon_helpers`, the AICore SkySeg
    C API by `test_skyseg_capi_contract`, and the DB export contract by
    `test_qmultiviewrecon_db_export`.
  - **Trajectory iteration overlay (official project-page parity)**: every
    LoopMap pass group carries a reconstructed trajectory polyline
    (`MultiViewReconPassTrajectory_K<step>_*`, red `#d62839`, width 3): the
    camera-center path in input order for Reconstruction or the interpolated
    full-sequence path for SLAM. The LoopMap Studio shows only the current
    pass trajectory, so Play/Slider animates the red path converging while
    the point cloud and camera frusta switch. When GT/reference cameras are
    available (`scene_meta.json`, or the model_aligner reference file), a
    charcoal (`40,40,40`) ground-truth trajectory
    (`MultiViewReconGtTrajectory_*`) is drawn statically above the red paths;
    the Worker exposes `MultiViewReconResult::gtTrajectoryPoints` in the
    result display frame (anchored results use the reference centers
    directly; with the anchor off, one display-only robust Horn Sim3 from
    the K_stop cameras to the GT centers pulls the GT path into the model
    frame, leaving metrics/exports untouched). The Studio legend reads
    `ground truth (charcoal) | reconstructed (red #d62839)`. RPC state adds
    `hasGtTrajectory`, `gtTrajectoryVisible`, `passTrajectoryCount` and
    `visiblePassTrajectory`; the DB export contract and the GUI E2E assert
    both path types, colors, vertex counts and pass switching (the E2E also
    exercises `filterBlack`, `filterWhite`, `filterEdges` and `maskSky`
    individually).
  - **LoopMap run-folder auto-save and overwrite guard (desktop parity)**:
    the LoopMap page adds an *Auto-save run folder* checkbox (default OFF;
    enabling opens `QFileDialog::getExistingDirectory` and shows the folder
    row). While OFF nothing is written automatically. While ON every
    completed run (first run and Continue) writes the memory-validated
    artifact set the headless `-MULTI_VIEW_RECONSTRUCT` SLAM path emits:
    `trajectory.npz`, `trajectory_tum.txt`, `keyframes_K_stop.npz`,
    `keyframes_K<k>.npz`, `keyframes.ply`, `scene.glb` and `summary.json`
    (reconstruction results synthesize the one-view-per-frame SLAM timeline
    so the same set exists) through `MultiViewReconLoopExport::exportRunFolder`
    using atomic `.tmp` -> rename replacement; failures are logged as Console
    warnings, never modal dialogs. Before *Continue the loop* replaces a
    result that was neither exported nor covered by an enabled auto-save
    with a valid folder, the Studio shows a non-blocking inline banner with
    *Export* (all available formats for the current pass into a chosen
    folder), *Continue without exporting* and *Cancel*; the first run with
    no in-memory result never prompts. A new *Run* is never blocked on
    exporting the previous result: the console reminds that the in-memory
    LoopMap result is replaced (the previous result stays in the DB tree
    disabled), then the run starts immediately — the user may have replaced
    the input data or switched models. Each run's result root folder is
    named uniquely (`MultiViewRecon_<model>_<device>[_NN]`); starting a new
    run keeps previous result groups in the DB tree but unchecks (disables)
    them instead of deleting them, so the user removes old exports manually.
  - GUI automation drivers (RPC/test): `MultiViewReconDialog` exposes
    `Q_INVOKABLE rpcRunLoopMap(config)` (configures the LoopMap page through
    its real widgets and clicks Run; config is a QVariantMap/JSON object with
    keys `model`, `images`, `video`, `mode`, `decodeAll` (default true),
    `decodeSteps`,
    `maxSteps`, `cutoff`, `patience`, `numGpus`, `videoFps`, `slamFps`,
    `maxKeyframes`,
    `tokenBudget`, `keyframeHz`, `minKeyframeHz`, `device`, `threads`,
    `anchorToReferenceFrame`, `addPointCloud`, `addDepth`, `addPerView`,
    `responsive`, `autoSave`, `autoSaveDir`) and `rpcReportState()` (logs
    `[MultiViewRecon][RPC] state: {...}` including `numGpus`, `autoSave`,
    `autoSaveDir`). `MultiViewReconLoopStudio` exposes
    `rpcSetPlaying`, `rpcSetPass`, `rpcSetShowCameras`, `rpcSetFrame`,
    `rpcContinueLoop` (cached-state continuation/append),
    `rpcSetAutoSave({enabled, dir})`, `rpcSetDisplay`,
    `rpcSetFilters` (`maskSky`/`filterBlack`/`filterWhite`/`filterEdges`),
    `rpcExportPass(format, path)`, `rpcExportCurrentAll(dir)`,
    `rpcConfirmOverwrite`, `rpcCancelOverwrite` and `rpcReportState()` (logs
    `[MultiViewRecon][LoopStudio] state: {...}` including `maskSky`,
    `filterBlack`, `filterWhite`, `filterEdges`, `frame`, `frameCount`,
    `frameControlEnabled`, `morePasses`, `continueEnabled`, `maskSkyApplied`,
    `skyBusy`,
    `skyStatus`, `filterEpoch`, `displayedPoints`, `playEnabled`,
    `filtersEnabled`, `exported`, `autoSaveEnabled`, `autoSaveDir`,
    `autoSaved`, `overwritePromptVisible`, `overwritePromptReason`,
    `loopStateSaved`, `loopStateReused`, `continueMode`, `loopMaxSteps`,
    `loopExecutedSteps`), driving the same controls
    and export path as the dock buttons. They are called through
    `cli-anything-acloudviewer --mode gui qt invoke ...` like the qLingbotMap
    hooks. `tests/check_loopmap_gui_e2e.py` drives a running GUI (image
    Reconstruction with viewer filters, Frames selection, show-cameras GLB,
    filtered COLMAP, auto-save run folder on first run and Continue,
    state-resume Continue with incremental pass/DB-node checks, video SLAM,
    video Reconstruction and a single-pass K_stop run) and verifies the DB
    tree, Studio playback, filtered GLB/COLMAP exports and every export
    format.
- **MoGe output size**: the MoGe-2/MoGe-3 page exposes *Resize output to original
  image size*; the headless command accepts `OUT_SIZE H W` (also
  `OUT_HEIGHT H` + `OUT_WIDTH W`), JSON-RPC accepts `out_size: [H, W]` (or
  `out_height`/`out_width`), and AICore exposes
  `aicore_multi_view_recon_options_set_out_size`. This is the upstream
  `vggt-cli --out-size H W` behavior: raw heads are bilinearly resampled and
  the focal/shift solve, depth/points/mask/normal/intrinsics all live at that
  grid. Omitted/0 keeps the patch-aligned preprocessing grid (the upstream
  C ABI default); the official MoGe models use the original image size.
- **Per-view depth rasters** (turbo colorized `ccImage`) when enabled. The
  toggle defaults on for the stacked-attention families and **off on pi4**:
  pi4 samples up to 150 frames, so per-view rasters would dump hundreds of
  hidden DB entities (and per-entity console noise); the official Pi4 Space
  output is the cloud + tracks. Tick the box to opt back in.
- A normalized confidence floor filters unstable points (sigmoid for the
  pi3 family's raw logits, conf−1 for the 1+exp families).
- Per-architecture official filter rule (shared GUI/headless
  `MultiViewReconReconstruction::filter_scene`): mapanything keeps
  `conf > torch.quantile(conf[view], p)` per view; pi3/pi3x keep
  `sigmoid(logit) > t`; pi4 keeps `conf >= t` on its published sigmoid
  probability (official `POINT_CONFIDENCE_THRESHOLD` 0.05); the 1+exp
  families (vggt-omega, vggt-1b, dust3r)
  keep `conf >= max(2, p20)` (upstream `e2e_full_scene.py`) and then the
  normalized `(c-1)/c >= min_conf` gate; moge2/moge3 publish no confidence
  (the binary mask already filters invalid pixels in `view_points`, so the
  filter keeps all remaining points, rule `none`). `vggt-1b` defaults to 0.5, i.e.
  exactly the `c >= 2` floor: its confidence range depends on the batch
  (torch VGGT-1B itself gives q50 = 1.02 on courtyard frames 8..15), so the
  old absolute `conf >= 5` (0.8) default emptied whole scenes.

## Pi4 dense motion tracking (official Space contract)

The Pi4 page mirrors the official Pi4 Space input contract
(<https://huggingface.co/spaces/yyfz233/Pi4>):

- **Input type** `Video` / `Images`. A video is decoded sequentially by the
  shared `video_base` decoder and every *N*-th source frame (1–60,
  `index % stride == 0` counted from 0) is sampled up to *Maximum sampled
  frames* (1–150); an image list takes the same stride / limit. Every frame
  is brought to the official `pi4.io.load_images` target (first-frame aspect,
  longest side 512, each side rounded to a multiple of 16, LANCZOS) and is
  fed to the model untouched.
- **Enable dense motion tracking** (default on) runs the Pi4 tracking head
  (motion decoder + iterative tracker + motion mask) for every pixel of the
  *tracking query frame* through all sampled frames. All sampled frames go
  through one forward (the tracker needs the complete frame set), so a
  tracking run is never chunked; lower the frame limit on small GPUs.
- **Official example** loads one of the seven Space clips with its published
  sampling preset (see *Use test data*).

Typed outputs (`aicore_multi_view_recon_options_set_tracking` and the
`aicore_multi_view_recon_result_get_*` accessors): `tracks` (query pixel → pixel
in every frame), `visibility`, `track_confidence`, `dynamic_mask`
probabilities and `tracks_3d` (world points at the tracks, NaN off-frame).
The DB tree receives a per-frame point-cloud group (progressive build /
highlight current frame), track polylines and the camera sensors; the **Pi4
Scene Studio** dock plays the result (speed, frame slider, point size,
opacity, geometry confidence, motion visibility, point budget, track count /
trail / confidence filters, camera stream) and exports the official bundle:
`pc_preview.ply` or the `pi4_scene_v1` ZIP (`scene.json` + `pc_preview.ply` +
`tracks.bin` + `frames/NNNNNN.jpg` + `points/NNNNNN.bin`, the
`pi4/io.py save_results` layout).

### Official Space playback (studio + render-window overlay)

Staging plays the official incremental per-frame build: the *Frames* /
*Tracks* folders ship **checked** (birth contract: the folder alone owns the
enabled state, children stay enabled), while the merged static cloud ships
**unchecked** so it cannot occlude the per-frame accumulation. Playback keeps
painting the dock preview via visibility, so the 3D subtree renders live. The
studio mirrors the official viewer controls:

- **Render budget slider** (raw point units, range adapts to the scene
  capacity and seeds min(2M, capacity), official seeded
  `samplePointBudget` semantics) plus **Visible points** / **Frames loaded**
  counters. Budget / confidence changes precompute the kept point indices
  and RGB once; playback ticks write the dynamic cloud buffers directly
  (no per-point binary search, no clear/re-add churn).
- **Follow camera** (Scene group, default off): a ~60 fps smoothing timer
  flies the active 3D view along `cameraToWorld` of the current frame with
  the official exponential blend (`posAlpha = 1-exp(-8dt)`,
  `rotAlpha = 1-exp(-11dt)`, quaternion slerp), decoupled from the playback
  clock. Mouse press / wheel in the 3D view stops the follow (official
  `stopFollowing`); scenes without camera poses disable Follow / Enter.
- **Render-window overlay** (`MultiViewReconSceneOverlay`, official layout):
  top-right **INPUT RGB** picture-in-picture of the current sampled frame
  with timecode and an **Enter Camera** button (captures the current
  camera-to-focal distance, snaps into the frame camera and enables Follow);
  a bottom **thumbnail timeline** (play/pause, clickable thumbnails, seek
  slider, speed combo, frame counter); bottom-left **VISIBLE POINTS** /
  **FRAMES LOADED** counters. The overlay is a view+controller of the studio
  — every action forwards to `setCurrent/setPlaying/setSpeed` and studio
  signals drive the refresh, so the studio stays the single playback owner.
  Panels are opaque native `QFrame`s raised over the `QVTKOpenGLNativeWidget`
  surface (see the qt-compat root-causes note on native-window stacking).
- **Window shortcuts** (official `app.js` keydown): `Space` play/pause,
  `←`/`→` pause + enter camera + clamped frame step, `Shift+F` fit along the
  current view, `R` re-orient onto the current frame view then fit. They
  are `QAction`s registered in the central `ecvKeySequences` registry
  (`plugin/cvcorp.cloudviewer.plugin.qMultiViewRecon/scene/*`), so they appear
  in the shortcut settings dialog and take part in its conflict
  arbitration; enabled only while a scene is staged, and a focused input
  widget (line/text edit, combo, spin box, button) keeps the key. The
  official viewer's fit key `F` belongs to the host frustum-selection
  command, so the plugin binds `Shift+F`: both commands keep a working key
  and the registry reports no conflict.
- **Camera-layer synthesis and sampling** (official `camera-layer.js`
  constructor): models that publish no focal (Pi4) still get frusta — the
  display focal is synthesized from the official glyph corners
  `(±aspect, ±1, 2.5)` (nominal focal `1.25 × imageHeight`), published
  focals pass through untouched; at most 72 cameras are drawn, sampled with
  the official `linspaceIndices` (`floor(i*(total-1)/(count-1))`,
  `count = min(total, 72)`), and the HSL gradient runs over the full frame
  count, not over the sampled subset.
- **Camera-layer dynamics** (official `camera-layer.js`): every view Paint
  recomputes each frustum's depth along the live view direction, scales it
  by `min(0.025, max(0, depth) * 0.008)` world units (constant on-screen
  size until the cap, via the sensor's intrinsic glyph half-height) and
  hides frusta nearer than the official live near clip
  (`max(1e-6, camera-to-pivot distance * 1e-5) * 10`). Visibility and
  property mutations end in `ecvRedrawScope` (the host DB-tree draw-gate
  owner), so a paused view shows toggles immediately.
- **Trail fade is per-vertex alpha** (official `dynamic-tracks.js`
  `vOpacity = 0.8 * (0.15 + 0.85 * clamp(1 - age/tail))`): the track
  polyline's associated vertex cloud carries RGBA colors, which the VTK
  line pipeline renders as direct colors with per-vertex alpha
  (`Cc2Vtk::PolylineToPolyData` emits 4-component unsigned char scalars;
  `ccPolyline` keeps its uniform color as the color-less fallback). The
  base palette color is no longer dimmed; **Full trajectories** renders
  every vertex at the full 0.8 opacity. Official defaults match
  `viewer/index.html`: track count 256, trail duration 1.50 s, track
  confidence 0.50, *Full trajectories* off.

The head is a stage-chunked port of upstream `build_graph_t1` (one shared
gallocr scratch, 8-frame chunks). Current backend split: Metal uses 32-frame /
384-patch chunks and keeps its dedicated stage arenas (its host-mapped main
outputs stay live while tracking runs); CUDA/Vulkan/CPU use 8-frame / 64-patch
chunks and reuse the main graph galloc arena for graph A, motion mask and the
tracker stages whenever each plan fits the resident main buffer (otherwise
they fall back to a separate `trk_alloc` with the same admission check). Gate:
`tests/check_pi4_tracking_upstream.py`
runs the real `MultiViewReconWorker` and the pinned `vggt-cli --tracking` on the
same sampled frames and requires every common raw output inside the
`frames-pi4-tracking` profile (kart.mp4, stride 2 → 8 frames 512², q8_0;
bound ratio = worst normalized margin, must be ≤ 1):

| Backend | pass | bound ratio | tracks mean-abs (within) | visibility | track_conf | dynamic_mask | tracks_3d |
|---|---|---|---|---|---|---|---|
| CUDA | yes | 0.62 | 1.25 px (97.7 %) | 0.0037 | 0.0025 | 0.0022 | 0.067 |
| CPU | yes | 0.19 | 0.38 px (99.6 %) | 0.0013 | 0.0010 | 0.0003 | 0.013 |

The depth / pose / dynamic-mask outputs of the same run stay inside the
plain `frames-pi4` bounds (CUDA 0.091 / 0.0056, CPU 0.014 / 0.0), i.e. the
tracking head does not move the geometry of the pass it rides on.

## Reconstruction gallery

| Courtyard (ETH3D benchmark, 38 views, VGGT-Omega 1B 512) | Relief scene (multi-view reconstruction) |
|:---:|:---:|
| ![Courtyard reconstruction](images/courtyard_reconstruction.png) | ![Relief reconstruction](images/relief_reconstruction.png) |
| *Metric-colored point cloud anchored to the benchmark GT frame (Sim3 scale 11.34, ~4.8 M points, extent 25.8 × 23.5 × 18.7 m). The 2 cm conf-priority voxel is applied.* | *Feed-forward metric reconstruction from unposed multi-view images — no COLMAP, no SfM. Camera poses and scene shape are inferred from the image set alone.* |

## Scene driver and device memory

GUI worker and `-MULTI_VIEW_RECONSTRUCT` run one Qt-free driver
(`MultiViewReconReconstruction::run`): up to `max frames per pass` views (64 by
default, 16 with the dialog's responsive toggle) go through one forward;
larger sets stream overlap-2 windows whose shared frames fit a dense
per-pixel Sim3 into chunk 0's frame.

Scene composition is not a bit-exact upstream contract (only the forward
is). Upstream `scripts/e2e_full_scene.py` defaults to `--align gt`, which
anchors each chunk independently to benchmark GT camera centers; its legacy
`--align chain` fits chunk i to chunk i-1's *unaligned* points and never
composes the transforms, so chunks >= 2 land in the wrong frame.

- With reference cameras (benchmark `scene_meta.json`, `GT_META`,
  `REF_IMAGES_PATH`) a streamed scene is anchored like `--align gt`: every
  chunk gets its own robust Horn Sim3 from all of its views' camera centers
  (shared ones included) and its views move by it, so the cross-chunk
  scale drift of the model (courtyard, vggt-omega, K = 19: 8.87 / 11.99 /
  12.19 per chunk) is absorbed instead of chained. Every chunk needs its
  own >= 3 non-collinear references; otherwise the chained scene is anchored
  as a whole and `per_chunk_refused` (RESULT_JSON) / the dialog log says
  which chunk failed. RESULT_JSON `gt_sim3.mode` / `reference_sim3.mode` is
  `per_chunk` or `scene`.
- Without references the driver fits each chunk to the already-aligned copy
  of its shared frames (same robust Horn Sim3, median + 3 MAD, 2
  iterations), i.e. the chain composed into chunk 0.
- The scene-wide confidence floor (1+exp families) is taken over every
  chunk's confidences, shared frames once per covering chunk, as upstream.
  Upstream thresholds on its torch reference confidences, which a ggml
  runtime does not have; the driver uses its own.

Measured against upstream `e2e_full_scene.py --chunk 19 --overlap 2 --align
gt` (courtyard, 38 views, vggt-omega-1b-512-f16, CUDA, chunks 0/17/19):

| | per-chunk scale | conf floor | points | NN to upstream cpp cloud median / p95 / max |
|---|---|---|---|---|
| upstream cpp | 8.8817 / 11.9902 / 12.1846 | 11.086 (torch) | 4,798,360 | - |
| upstream torch | 8.8567 / 11.9739 / 12.1675 | 11.086 | 4,752,923 | 0.0155 / 0.0351 / 0.123 m |
| driver, chained + one Sim3 (before) | - | 10.053 | 4,943,444 | 0.0813 / 0.3125 / 6.88 m |
| driver, per chunk | 8.8692 / 11.9903 / 12.1853 | 10.906 | 4,796,406 | 0.0112 / 0.0246 / 0.545 m |

The floor population alone accounts for 10.053 -> 10.904 (upstream's own cpp
confidences over the same rule; the driver gives 10.906); torch vs ggml
confidences for the rest. Single-pass results are byte-identical to the
previous driver. mapanything / vggt-1b runs halved to 19 views per pass
stay at ~1 m camera residual per chunk: those are the models' own poses on
this scene (mapanything `--images` vs upstream `vggt-cli --images`, 8 views:
pose relative median 4e-4, camera centers within 7 mm), not stitching.

Before the first compute AICore checks that the gallocr graph buffer was
allocated and that free device memory covers a per-node upper bound of the
CUDA op-scratch pool (F16/Q8_1 GEMM operand conversions, flash-attention
F16 Q/K/V and split-K partials) plus 512 MiB fixed. A refused geometry
returns `-3` from `aicore_multi_view_recon_run_images` instead of aborting
inside the cuBLAS pool; the driver then halves the pass and re-plans the
whole scene (nothing has run or been emitted yet). `frames_per_pass` /
`memory_downshifts` in the RESULT_JSON and the dialog log record it.

`tests/check_gui_headless_parity.py` closes the loop: same images, model,
device and budget through the real `MultiViewReconWorker` and the headless
command; a row passes only with byte-identical PLYs, equal effective pass
size, finite Sim3 per streamed chunk and `kept/input >= 1%`.

## Optional bundle-adjustment post-processing

The shared dialog toggle **"Bundle-adjust the result (optional, slower)"** and
the headless `BA 1` argument run one extra stage after the scene is assembled
(`MultiViewReconBundleAdjust`, driven from the same Qt-free
`MultiViewReconReconstruction::run`, so GUI and headless cannot drift apart).
It is **off by default** and needs `BUILD_RECONSTRUCTION=ON`; without the
library the toggle is greyed out and `BA 1` fails with the reason.

It does not own an optimizer: the problem goes to the repository's COLMAP
adjuster (`colmap::CreateDefaultBundleAdjuster`, Caspar-first with a Ceres
fallback; Caspar only when `RECONSTRUCTION_CASPAR_ENABLED` + CUDA). Two
adapter details the stage has to honour:

* The Caspar adapter has **no `FixGauge`**: it rejects a constant tvec and only
  honours a **constant pose**, so the stage pins one camera pose for that
  attempt (its `kFixedPose` / `kFixedPoint` factor pools). The remaining global
  scale is exactly what the Sim3 back-alignment absorbs.
* `AddImageWithTrivialFrame(image, cam_from_world)` seeds the **frame** only,
  while the fork keeps a second legacy per-image pose track. The Caspar adapter
  forward-syncs `image.Qvec()/Tvec()` back into the frame before solving, so the
  stage mirrors the pose into both tracks — otherwise a stale legacy buffer
  silently overwrites every pose and the solve diverges.

Each backend is judged on its own: a Caspar refusal, or a Caspar solution the
guards below reject, rebuilds the problem from the model's own solution and
retries on Ceres.

1. **Intrinsics.** Views whose model publishes a pinhole K (the vggt-family
   `pose_enc` FoV pair or LoopMap's pixel intrinsics) keep it. Every other
   family gets a robust least-squares `fx` / `fy` fitted on its own
   camera-frame points with the principal point at the dense-grid centre; a
   view whose camera frame is not pinhole-consistent (median reprojection
   residual > 2 px) refuses the whole stage rather than pull every pose with
   a wrong focal.
2. **Tracks.** A grid of pixels is sampled per view (top confidences only,
   architecture-agnostic percentile; confidence-less families such as
   LoopMap keep all finite samples) and projected into every other view; a
   pair is linked when the target's own depth agrees with the projected depth
   within `depthRtol`. Union-find turns the links into tracks. pi4 reuses its
   tracking head when the run produced one. **DUSt3R publishes no pose, so
   the stage fails closed.** A photometric cross-check is deliberately absent:
   `MultiViewReconBundleAdjust::View` carries geometry, confidence, poses and
   intrinsics but no imagery, so the stage stays Qt-free and image-free and
   the correspondence test is depth-only.
3. **Solve.** The tracks become a `colmap::Reconstruction` (Pinhole cameras,
   trivial rigs / frames, `FixGauge(TWO_CAMS_FROM_WORLD)`). Poses and points
   are refined; the focal is **not** refined by default — a feed-forward
   model's intrinsics are already self-consistent and focal / depth are
   strongly coupled (bas-relief ambiguity).
4. **Frame contract.** BA is free to drift in its own gauge, so the refined
   track points are mapped back onto their pre-BA positions with one robust
   Horn Sim3 and every dense output (cloud, per-frame points, pi4
   `tracks3d`) is re-lifted through the refined cameras with the *unchanged*
   depth. The output frame and unit — and therefore the reference anchor, the
   2 cm conf-priority voxel and the "Output frame" table above — are
   unchanged. After a refined run the per-chunk reference anchor fits the
   whole scene instead of re-basing every chunk from stale chunk-frame
   centres.

Every candidate solution runs the same fail-closed guards: non-finite /
non-positive cameras, a Sim3 scale outside `[0.5, 2]`, or a final reprojection
error that is not below the initial one. A rejected preferred backend retries
on Ceres; when no backend survives, the model's own solution is kept and the
reason is logged and recorded.

RESULT_JSON gains a `ba` object (`ok`, `backend`, `gauge`, `views`,
`posed_views`, `fitted_intrinsics`, `grid_stride`, `samples`, `tracks`,
`observations`, `iterations`, `initial_reprojection_rmse_px`,
`final_reprojection_rmse_px`, `max_focal_change_pct`, `align_scale`,
`elapsed_ms`, `message`). `iterations` comes from the adjuster summary, which
the Caspar adapter never fills — it is 0 on that backend, so compare backends
with `elapsed_ms` and the RMSE pair instead.

`tests/test_multi_view_recon_ba.cpp` (ctest `test_qmultiviewrecon_ba`) pins
the contract hermetically — a ray-cast synthetic pinhole scene, no model, no
images, no GPU.

**Run-to-run repeatability.** Everything the stage itself owns — the sampling
grid, the union-find tracks, the point ids handed to the solver and the
intrinsics (`refineFocalLength` is off, so `K` is the published / fitted value
the solver never touches) — is bit-identical across runs on **any** backend.
The refined poses are the solver's output, and there the two backends differ:
Ceres reproduces bit-exactly (`IsBitExactOnTheCpuBackend`), while Caspar reduces
on the GPU and its stream-k partitioning follows the **achieved** occupancy, so
the same input can land 1e-7 apart on an idle device and ~1.5e-3 apart when
another process shares the GPU. That jitter is far below the accuracy the stage
reports, but it means a Caspar run is not a bit-reproducible artifact — pin the
CPU backend when a downstream step needs identical bytes.

### Measured (ETH3D, 12 frames, vggt-omega-1b-512-q8_0, CUDA)

BA off vs on. The exported cloud is already in the GT-anchored metric frame, so
the point-cloud distances need no alignment; GT is built from `depth/*.exr` +
`scene_meta.json` for exactly the frames the run consumed.

| scene | reprojection RMSE | GT camera-centre residual | cloud accuracy (pred->GT) | chamfer |
|---|---|---|---|---|
| courtyard | 0.871 -> 0.464 px (-46.7 %) | 0.021768 -> 0.021150 m (-2.9 %) | 11.33 -> 11.40 cm (+0.6 %) | 11.42 -> 11.50 cm |
| meadow | 2.293 -> 1.518 px (-33.8 %) | 0.058654 -> **0.061523 m (+4.9 %)** | 8.38 -> **11.01 cm (+31 %)** | 22.08 -> 23.11 cm |

**Read this before enabling the toggle.** The stage's contract is the
reprojection error, which it can verify; the GT metrics are proxies it cannot
see at run time. On these two scenes bundle adjustment buys a large
reprojection win and a small camera-centre win on courtyard, but the dense
cloud's agreement with GT is flat on courtyard and clearly worse on meadow.
The depth maps are unchanged and only the poses move, so the re-lift inherits
whatever pose error the adjustment introduces; reprojection consistency is not
the same thing as metric accuracy. This is exactly why the toggle is **off by
default** and why the guards never claim more than "the reprojection error went
down".

Same-machine backend A/B on courtyard (25130 tracks / 134349 observations):

| backend | samples | p50 | p95 |
|---|---|---|---|
| Caspar (GPU) | 4 | 139 ms | 148 ms |
| Ceres (CPU) | 3 | 389 ms | 428 ms |

Both reach the same final RMSE; Caspar is ~2.8x faster on a problem this size.

## Upstream parity contract

The reference is the `vggt-cli` CLI from the upstream
[MultiViewRecon](https://github.com/Asher-1/MultiViewRecon) repository. As of
upstream main `4d95fea5` (2026-12-15), its `third_party/ggml` submodule is
pinned to **v0.27.0** (`a05c9922613c6a2230dbb1d0de679519ecafb4f0`, "ggml :
bump version to 0.27.0 (#1659)") and built with the four-patch upstream
stack `0001-ggml-generic` / `0002-ggml-cuda` / `0003-ggml-vulkan` /
`0004-ggml-cpu` (the pinned ggml working-tree diff sha256 is
`80075fbd38...`). The parity rows pin that upstream revision, ggml revision
and diff sha256, and fail when a reference build is older than any of its
sources. AICore's embedded llama.cpp ggml is also 0.27.0, so the former
CUDA flash-attention twin is retired: the tree's own 0.27.0 flash-attention
kernel is the reference, and `parity_*`
nodes keep the pristine dispatch via `ggml_cuda_parity_pristine_node` (patch
`0010-acv-cuda-operators`). Two gates, both run through
`core/AICore/scripts/compare_multi_view_recon_parity.py`:

| Profile | Shared input | Expectation | Measured (vggt-omega-1b-512 q8_0, CUDA, 2 views; 2026-12-07 calibration on the earlier pinned reference, superseded by the v0.27.0 measurement below) |
|---|---|---|---|
| `--profile frames` | identical f32 CHW tensor (`aicore_multi_view_recon_run_frames` ↔ upstream `vggt-cli --bin`) | pose / depth / depth_conf and all 73 stage tensors **bit-identical** | 76/76 exact |
| `--profile images` | identical **lossless** image files (`aicore_image_view` ↔ upstream `vggt-cli --images`) | pose ≤ 2e-3, depth ≤ 3e-2, conf ≤ 1.0, c2w center ≤ 5e-4, axes ≤ 0.02° | 1.95e-3 / 2.28e-2 / 0.844 / 2.4e-4 / 0.0102° |

The `frames` gate holds because the CUDA backend keeps pristine kernel
selection for every node named `parity_*` (`ggml_cuda_parity_pristine_node`,
patches `0010-acv-cuda-operators` and the CUDA strict/precision patches),
opting this task out of the F32-direct F16 GEMM, TF32 MMF and
conv_transpose fast-path overrides other tasks rely on, and because
`AICore_CUDA_FAST_MATH` defaults to ON like upstream. The Vulkan backend
applies the same name gate to the three downstream overrides a
manifest-prefix bisect attributes the Vulkan gap to (RMBG F32-K/V
flash-attention routing, SAM3 2x2/stride-2 conv_transpose fast path, lingbot
F32-weight conv_transpose scalar routing), ports the v0.27.0
occupancy-aware matmul tile selector (`0020-acv-vulkan-operators`), and the
parity probe mirrors upstream `vggt-cli`'s default runtime profile on both GPU
backends (`GGML_CUDA_DISABLE_TF32=1` exact-F32 cuBLAS, mapped through
`ggml_cuda_parity_pristine_node` / `GGML_CUDA_DISABLE_TF32` in
`0010-acv-cuda-operators`, and `GGML_VK_DISABLE_COOPMAT2=1`, unless the shell
already sets that variable). (The SAM 3D task, whose upstream is built
without fast math, keeps its own numerics inside the same library through the
per-translation-unit kernel twins of its ggml patch, so neither contract
forces the other's compiler flag.)

Measured verdict against current upstream main (2026-12-15, upstream
`4d95fea5`, ggml v0.27.0 `a05c9922`, four-patch stack `0001`-`0004`,
`ggml_diff_sha256 80075fbd38...`): the default
`multi_view_recon-upstream-frames-light` row (vggt-omega-1b-512-q8_0, 3 views,
sacre_coeur pair, 32 threads) is **PASS** with `max_diff 0.0`,
`bound_ratio 0.0` and `raw_files_compared 3` on CPU, CUDA and Vulkan — every
one of pose / depth / depth_conf at `max_abs 0` against the same-backend
reference, with the probe's upstream-mirrored GPU profile
(`GGML_CUDA_DISABLE_TF32=1`, `GGML_VK_DISABLE_COOPMAT2=1`).

MoGe-2/MoGe-3 are covered by the same `frames` (atol 0) gate: MoGe-2 and
MoGe-3 f16 and q8_0 were measured at `max_diff 0.0` (`bound_ratio 0.0`) on
CPU, CUDA and Vulkan against upstream main `4d95fea5` (2026-12-16,
sacre_coeur pair, 518x364 result grid; `raw_files_compared 5` for MoGe-2 and
6 for MoGe-3 including `normal.bin`). The candidate exports MoGe intrinsics in
the public C API pixel contract and the parity runner converts the reference
normalized 3x3 with the same float32 formula, avoiding a lossy
pixel-to-normalized round trip. CPU/CUDA parity uses the ordered ggml patches
`0006-acv-cpu-moge-numerics` (node-scoped AVX2 GELU_ERF, k==s==2 F32
conv_transpose tinyBLAS GEMM with plan scratch and the bit-exact AVX2 4x3
SGEMM microkernel) and `0026-acv-cuda-moge-numerics` (node-scoped F16 GEMM
FP32 accumulation and the F16 k==s==2 conv_transpose phase GEMM); Vulkan uses
the existing pristine routing with the encoder projection kept on the F32
`conv1x1` path and the resampler conv_transpose node (`parity_moge_convT`, a
`parity_`-prefixed MoGe-only name) on the generic shader.

LoopMap's frames parity gate is pinned to its upstream reference, the
[loopmap-ggml](https://github.com/Asher-1/loopmap-ggml) `loopmap-cli`
(revision `07309b37`, `cpp_ggml` at ggml v1.2.0 `4b326040` plus the
`loopmap-ggml-{cpu,cuda,vulkan,alloc}` patches, ggml working-tree diff
sha256 `4b9c2fdd...`). The E2E accuracy gates
(`benchmarks/aicore/tasks/multi_view_recon/loopmap_e2e_accuracy.py`,
manifest rows `multi_view_recon-loopmap-e2e-recon-alignment` and
`multi_view_recon-loopmap-e2e-eth3d-multiview`) resolve the `loopmap_ggml`
checkout supplied through the reference root and record its resolved
revision in the report instead of pinning the older frames-parity
revision. They score the shipped headless command against the official
recon_alignment 13-scene x 6-view depth/cloud metrics with
`RESIZE_MODE crop_resize`, and against the official TDX-style ETH3D
multi-view protocol (2-32 views over 66 scene x view-count pairs; the
script's `eth3d-multiview` default composes the paper's 924-set protocol
with 14 sets per pair and the manifest row runs the 66-set local
reproduction with 1 set per pair) using the dataset's already-cropped
512x336 frames (the identity-preprocessing fast path; the `crop_resize`
path feeds the original scene images through AICore's official protocol).
Sets are averaged inside each view count and then averaged with equal
weight across view counts; the legacy 2-view `eth3d-130` protocol stays
available for parity/history only, is no longer the default gate, and must
not support a cross-model ranking or superlative claim. The same
`eth3d-multiview` protocol row evaluates VGGT-Omega through
`multi_view_recon-vggt-omega-e2e-eth3d-multiview` (K_stop checks omitted for
this single-pass architecture), and
`multi_view_recon-loopmap-vs-vggt-omega-eth3d-multiview`
(`benchmarks/aicore/tasks/multi_view_recon/eth3d_multiview_compare.py`) runs
both q8_0 arms serially through the same shipped headless path, prepared
frames, memory mode and CLI option set on the identical 66-set sampler,
requires identical scene/frame/set identities and writes one same-protocol
A/B report. The report records the per-arm effective precision policy
(LoopMap official F32-accuracy profile vs VGGT-Omega production graph
default) and keeps upstream PyTorch rows as context only.
ETH3D WAI scenes resolve from the `loopmap_ggml` checkout when present
and are otherwise auto-filled from the shared ACloudViewer
`multi_view_recon_test_data` cache (extracted as full WAI scenes when
only the pinned zip is cached). The historical manifest rows pin
`MEMORY_MODE offload` for bit-reproducible evidence; the shipped default is
`auto`, which resolves to the balanced chunked schedule with W8A16 on GPU and
to `off` on CPU. `multi_view_recon-loopmap-e2e-eth3d-multiview-auto` covers
that shipped default path and `multi_view_recon-loopmap-e2e-eth3d-multiview-fast`
covers the fast-profile kernels (resident Q8_0 W8A16, owner-marked fusions,
warp-chunked softmax, F32-VKQ ME flash attention, Vulkan NORM+MUL+ADD fusion
and row-width norm launch variants) on the same 66-set protocol. The manifest row
`multi_view_recon-upstream-frames-loopmap` runs the same candidate probe and
feeds `loopmap-cli --bin` the same f32 frames with its default F32-accuracy
profile; the probe mirrors that profile
(`GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` + `GGML_CUDA_DISABLE_TF32=1` on CUDA,
the five `GGML_VK_DISABLE_*` shader-family knobs on Vulkan) only for LoopMap
rows. The runner requires the adaptive stopping metadata (`stop_step`,
`stopped`, `executed_steps`, decoded pass set, signal count) to match and
normalizes the reference K_stop outputs to the candidate contract (pixel
`[S,4]` intrinsics, float32 `signals.bin`) before the comparator. Measured
on the sacre_coeur 3-view fixture (512x368, f16 and q8_0): **CPU rows are
bit-exact** (`frames`, atol 0, `max_diff 0.0` on pose/depth/points/
intrinsics/signals/c2w); Vulkan rows are near bit-exact (pose/intrinsics/
signals equal, depth mean <= 3e-7); CUDA rows carry the ggml v0.27.0 vs
v1.2.0 operator-path difference and take the calibrated `frames-loopmap`
profile (worst measured: pose max 2.5e-3, depth mean 3.5e-3, points mean
2.1e-3, intrinsics max 1.34 px, signals max 8.9e-3; ceilings keep ~4-6x
headroom, `bound_ratio 0.27` on the worst row).

Release matrix: the `frames` gate (or `frames-pi4` for the pi4 rows: its refiner
is numerically chaotic, so the upstream backends disagree with each other by more
than AICore disagrees with its own-backend reference; the gate is a mean-|diff| /
in-tolerance bound, reported as `bound_ratio <= 1`) is defined for every
published GGUF (25 rows at the 10/17 measurement below: 36) on the selected
backend. **The invocation this paragraph used to name —
`validate_all.py --full --tasks multi_view_recon --reference
multi_view_recon_ggml=<checkout>` — no longer reaches a verdict on this tree;
see "Running the task through `validate_all`" below for the measured reason and
for the invocation that does.**
Historical measurement (RTX 4090, driver 580.95.05, 2026-11-28/29, on the
earlier pinned reference; superseded by the v0.27.0 measurement above): CPU,
CUDA and Vulkan each 36/36 with max |diff| 0 on every typed output (CUDA /
Vulkan re-measured on revision 601806861b). Metal is not measured (no macOS
host) and bit-parity is **not** claimed: statically, part C only adds the
batch index to the downstream `metal_merged/0001` conv_transpose_2d kernel,
whose IC-parallel tree reduction sums in a different order than the
then-pinned reference (`kernels/conv.metal`: IC sequential per (kh, kw)
thread, then serial across threads), and the Metal backend itself differed
between the older and newer ggml kernel lineages. Latest full pass with
the pi4 rows (RTX 4090, 2026-11-29, one working tree for all three
backends, 50 rows per backend): CPU / CUDA / Vulkan each 50/50 PASS; the
pi4 `frames-pi4` bound ratio is 0.20 / 0.22 (CPU), 0.70 / 0.76 (CUDA) and
0.49 / 0.44 (Vulkan) for f16 / q8_0. Outside the pi4 rows the pass is
bit-exact except for the documented `GGML_DRIFT_ROWS` (every K-quant row on
CPU, pi3x and vggt-1b on CPU, pi3x on CUDA, the mapanything and pi3x
ULP-level residues), whose largest max |diff| / bound ratio is 6.73 / 0.64
(mapanything-q5_K, CPU).

### LoopMap unified schedule update (loopmap-ggml b466e4a)

Upstream behavior inventory ported in this tree:

- Unified presets: `accelerate=auto|balanced|sparse|low_vram|off` (GPU
  auto -> `balanced`: dense threshold 53248, sparse budget 0.01, minimum
  sampled keys 2560, warm-start k-means on, seed 31; `sparse` -> threshold 0 /
  min keys 2; `low_vram` -> threshold 32768 / min keys 1536) and
  `memory_efficient=auto|on|offload|low_vram|off` (GPU auto -> chunk 65536,
  host offload above 1,000,000 patches, W8A16; `low_vram` -> chunk 16384,
  offload above 250,000; CPU single-process auto -> `off`).
- W8A16 trunk weight quantization (`quantize_weights=-1` auto / 0 / 1) for
  `bb.blocks.*`, `agg.frame.*`, `agg.inter.*` linears; retained outputs auto
  (`-1`: dense only on endpoint/decode passes, none otherwise); single-tile
  plain three-graph inventory when the geometry fits one frame/query chunk
  without offload, sparse or sequence-parallel (under the exact-F32 CUDA
  profile it additionally requires the global score tensor to stay within a
  10 GiB budget, otherwise the chunked inventory is used); two-stage stopping signal
  (per-frame patch mean, then frame mean); accelerated sparse global attention
  (host ASAP3R-style engine); loop-state file v2 (`LMAPST02`) with schedule
  fields and per-rank sparse sessions (v1 remains readable); weight/device
  accounting (`weights_buffer_bytes`, `w8a16_resident_bytes`,
  `w8a16_f16_bytes`, `device_free_bytes`, `device_total_bytes`).
- The `auto` resolution matches `loopmap-ggml` `b466e4a`: on a discrete GPU
  `accelerate=auto` resolves to `balanced` (dense threshold 53248, sparse
  budget 0.01, min sampled keys 2560, warm-start k-means on, seed 31) and
  `memory_efficient=auto` resolves to `balanced-auto` (chunk 65536, host
  offload above 1,000,000 patches, W8A16 on); on single-process CPU
  `accelerate=auto`, `memory_efficient=auto` and `quantize_weights=auto`
  resolve to off. The GUI exposes the complete preset sets
  (`accelerate=auto|balanced|sparse|low_vram|off`,
  `memory_efficient=auto|on|offload|low_vram|off`, quantize Auto/Off/On)
  with all three defaulting to Auto; the headless tokens, JSON-RPC keys, C
  ABI and Python example use the same defaults (asserted by the dialog and
  C-API load contract tests).

| Behavior | C ABI | Headless / JSON-RPC | Python | GUI | Docs / tests |
|---|---|---|---|---|---|
| Preset defaults | `set_accelerate` / `set_memory_preset` default `auto`; resolved snapshot accessors | `ACCELERATE` / `MEMORY_MODE` (`MEMORY_PRESET`) default `auto`; matching `loop_*` RPC keys | `MultiViewReconSession(loop_accelerate, loop_memory_preset)` default `auto`; example flags | Accelerate / Memory preset combos default Auto | plugin guide, CLI quick reference, JSON-RPC doc, dialog test |
| Accelerate backend | `set_accelerate_backend`; `context_accelerate_backend`; `info_json` field | `ACCELERATE_BACKEND`; report `loop_accelerate_backend` / `loop_accelerate_backend_resolved` | `MultiViewReconSession(..., loop_accelerate_backend)`; `MultiViewResult.loop_accelerate_backend`; example `--loop-accelerate-backend` | Accelerate backend combo (Auto/Triton/PyTorch) | README / guide / CLI docs / contract + load + dialog + example tests |
| CPU explicit accelerate / Metal unified-memory auto | resolver `loopmap_backend_profile` | same shared resolver | same | same | unit resolver test + C-API load contract |
| W8A16 | `set_quantize_weights`; `context_quantize_weights`, `result_w8a16_*` | `QUANTIZE_WEIGHTS`, report + result stats | `loop_quantize_weights`; example `--loop-quantize-weights`; `MultiViewResult.loop_*` | Quantize weights combo (Auto/Off/On) | README / guide / tests |
| Explicit overrides | `set_accelerate_*`, `set_chunk_tokens`, `set_host_offload_above_patches`, `set_retained_outputs` | matching tokens + RPC keys | facade params + example flags | chunk spin (0 = Auto), retained combo (`auto` default) | docs + dialog test |
| Sequence-parallel `NUM_GPUS` | `set_num_gpus`; `context_num_gpus`; `info_json` fields `num_gpus`/`sequence_devices` | `NUM_GPUS` (`LOOP_NUM_GPUS` alias); report/summary `num_gpus` + `loop_num_gpus` | `loop_num_gpus`; `MultiViewResult.loop_num_gpus`; example `--loop-num-gpus` | Sequence-parallel GPUs spin (`mapLoopNumGpus*`) + worker | resolver SP + C-API contract tests; multi-GPU validation pending real multi-GPU host |
| Single-tile, sparse, two-stage, retained auto, state v2 | internal to `multi_view_recon_loopmap.cpp`; state saved by loop-state API | automatic on the shipped headless path | automatic through the facade | automatic | 66-set ETH3D gate, frames parity smoke, state save/load/resume test |

Measured same-host A/B (RTX 4090, LoopMap q8_0, 2 courtyard views,
512x336 strict, fast profile `LOOP_F32_ACCURACY=0`, adaptive 5 passes, same
binary, 3 runs): default `auto` schedule (single-tile plain + balanced)
median `inference_ms` 272.5 vs legacy `MEMORY_MODE offload ACCELERATE off
QUANTIZE_WEIGHTS 0` 328.0 (**1.20x faster**); forcing the chunked inventory
with `LOOPMAP_NO_SINGLE_TILE=1` on the default schedule gives 305.1 ms
(single-tile plain saves 1.12x). The 66-set `eth3d-multiview` E2E gate passes
on CUDA with the W8A16 default and auto-retained schedule (pose AUC@1
84.87, AUC@5 92.48, ATE 0.00528, ray 0.184, depth AbsRel 0.01225, depth
inlier 0.913, pointmap AbsRel 0.01688, pointmap inlier 0.929, K_stop mean
6.77). The production `auto` default also passes the same 66-set gate on
CUDA (pose AUC@1 84.87, AUC@5 92.42, AUC@30 97.93, ATE 0.00523, ray 0.184,
depth AbsRel 0.01222, depth inlier 0.914, pointmap AbsRel 0.01681, pointmap
inlier 0.930, K_stop mean 6.74).

Upstream fast-path follow-up (`loopmap-ggml` b466e4a, ggml patches
0028/0029/0032/0033):

- Patch ownership: `ggml_mul_mat_ext` (0028) is the API-only extension; CUDA
  W8A16 dequant / raw-F16 / prefer_f32 additions are 0029; CUDA LoopMap fusion
  plus the warp-chunked softmax and the F32-VKQ flash-attention variant are
  0032; Vulkan W8A16 plus the non-strict NORM+MUL+ADD fusion and the
  row-width matched norm launch variants are 0033. Follow-up changes were
  folded into the existing 0032/0033 patch files instead of adding more
  files; the ordered patch list is replayed by `apply_ggml_patches.py` (new
  work is a new ordered patch entry, never an in-place edit of the extracted
  build tree).
- Owner isolation: the LoopMap graph builder marks every `lin()` MUL_MAT
  output `loopmap.mm`, every `ln()` NORM `loopmap.norm`, and every
  flash-attention node `loopmap.attn`. Every CUDA fusion matcher, the cuBLAS
  compute-type override and the QKV alloc dependency require `loopmap.mm`
  plus a `bb.`/`agg.`/`cam.`/`fusion.` weight name; the Vulkan
  NORM+MUL+ADD fusion requires `loopmap.norm`; the F32-VKQ flash selector
  requires `loopmap.attn`. Weight prefixes alone are not unique: VLX-Seek
  (`bb.*`), DA3 (`cam.*`) and the shared VGGT/Pi4/MoGe graph
  (`bb.*`/`agg.*`/`cam.*`) use the same weight names.
- CUDA (0029/0032): exact W8A16 resident dequant to F16
  (`fp16(q * scale_f32)`) through the cuBLAS GEMM; the LoopMap post-GEMM
  chain fusions (bias + LayerScale + residual + NORM), QKV bias + per-head
  norm + rope writing F16 K/V, and bias + GELU with F16 output; a
  bit-identical warp-chunked softmax for 256 < ncols <= 1024
  (`LOOPMAP_NO_FAST_SOFTMAX` A/B control); and the long-sequence F32-VKQ
  flash-attention variant (`use_f32acc` template, F32 VKQ accumulator and
  combine shared memory, selected by `GGML_PREC_F32` on `loopmap.attn` for
  64x64, GQA=1, Q->ne[1] > 1, mask-less shapes on Ampere+;
  `LOOPMAP_NO_CUDA_ME_FA_F32ACC` control). The fused kernels match the pinned
  ggml 0.27 NORM/MUL/ADD rounding and launch shape, so the fast-profile fused
  graph is bit-identical to the unfused graph (same PLY SHA-256 and same
  feature-off frames parity hash; measured arms below). Raw-F16 GEMM
  output stays opt-in via
  `LOOPMAP_CUDA_F16_RAW=1` because ggml 0.27 already writes F32 directly on
  Ampere+. `ggml_backend_cuda_f16_prefers_f32_output` is an exported query
  with no caller in this tree (no existing cuBLAS path reads it).
- Vulkan (0033): `dequant_q8_0_scale.comp`/pipeline consume the F32 per-row
  scale and route src[2]-scaled Q8_0 matmuls through the F16 dequant GEMM
  with the staged-F16 B-kernel selection (bit-identical to the staged
  reference); the owner-marked non-strict NORM+MUL+ADD fusion
  (`norm_f32_mul_add`, four bindings, precise three-step rounding,
  `LOOPMAP_NO_VK_NORM_FUSION` control); and row-width matched F32 norm
  launch-size variants (BLOCK_SIZE 64/128/256 for both plain and fused norm;
  with BLOCK_SIZE >= ne00 each active thread reduces one element so the
  shared-memory tree pairs the same values with trailing zero threads -
  bit-identical, fewer barriers and no reduction-order change).
- W8A16 resident accounting is real on both CUDA and Vulkan:
  `w8a16_resident_bytes=965,246,976` vs `w8a16_f16_bytes=1,811,939,328`
  (weights buffer 1.857 GB vs 2.915 GB on loopmap-q8_0).

| Upstream optimization | Status | Evidence / notes |
|---|---|---|
| CUDA conv2d-transpose k==s / GEMM | Already covered (no new patch) | Local ggml 0.27 + 0010 (`conv2d_transpose_ks_kernel` direct gather) and 0011/0026 (`conv2d_transpose_gemm_path` phase GEMM / `ggml_cuda_conv_2d_transpose_p0_fast` 2x2 stride-2) implement the equivalent paths (upstream A/B records them bit-exact and the frames parity hash is unchanged); upstream patch 0004's F16-kernel gate only serves its opt-in F16 staging probe (shipped LoopMap stages conv weights F32). |
| CUDA warp-chunked softmax | Ported, bit-identical, default on | 0032 `soft_max_f32_warp32`; same 32-chunk `warp_reduce_sum` butterfly order as the generic kernel; `LOOPMAP_NO_FAST_SOFTMAX=1` A/B arm yields identical hashes/PLY. |
| CUDA long-sequence F32-VKQ flash attention | Ported, default on for `loopmap.attn` + `GGML_PREC_F32` | 0032 `use_f32acc`, F32 VKQ accumulator and combine buffer; `LOOPMAP_NO_CUDA_ME_FA_F32ACC=1` off arm changes the forced-ME PLY hash, proving selection; the 66-set gate passes. |
| Vulkan non-strict NORM+MUL+ADD fusion | Ported, owner-marked, bit-identical, default on | 0033 `norm_f32_mul_add`, `loopmap.norm` marker; `LOOPMAP_NO_VK_NORM_FUSION=1` same PLY hash (`f94e34580c07...`) and Vulkan frames hash `d3d468e90dc0c1bc`. |
| Vulkan norm launch-size variants | Adopted (64/128/256 plain + fused) | Reduction pairing unchanged (`BLOCK_SIZE >= ne00`; extra threads are zero identity); `LOOPMAP_NO_VK_NORM_LAUNCH=1` is the same-binary A/B control and yields identical hashes; Vulkan frames parity hash `d3d468e90dc0c1bc` unchanged. |
| Sequence-parallel P>1 | Wired in-process (out of scope for upstream multi-process fan-out) | Per-rank view split + independent ggml backends/weights; exchanges via `ggml_backend_tensor_copy`; device mapping mirrors upstream `rank_devices_for` (auto -> family:0..P-1, explicit indexed/CPU reuse); S<P falls back to rank 0; requires `memory_efficient != off`. Real multi-GPU platform performance/numerics still need on-device validation. |

66-set `eth3d-multiview` accuracy gates (`loopmap-q8_0.gguf`, CUDA, prepared
512x336 official frames, seed 777, view counts 2/4/8/16/24/32, 1 set per
pair = 66 sets, equal weight per view count; shipped ACloudViewer headless
`-MULTI_VIEW_RECONSTRUCT` path):

| metric | upstream 66-set ref | shipped default auto (`f32=1`) | delta (rel) | fast auto (`f32=0`) | delta (rel) | gate |
|---|---:|---:|---:|---:|---:|---:|
| pose_auc_1 | 82.617 | 84.9834 | +2.3664 (+2.86%) | 84.7323 | +2.1153 (+2.56%) | >= 78.0 |
| pose_auc_5 | 92.141 | 92.4554 | +0.3144 (+0.34%) | 92.4190 | +0.2780 (+0.30%) | >= 90.0 |
| pose_auc_30 | 98.246 | 97.9335 | -0.3125 (-0.32%) | 97.9314 | -0.3146 (-0.32%) | >= 97.0 |
| pose_ate_rmse | 0.003510 | 0.005206 | +0.001696 (+48.31%) | 0.005262 | +0.001752 (+49.92%) | <= 0.006 |
| ray_dirs_err_deg | 0.182200 | 0.183209 | +0.001009 (+0.55%) | 0.184474 | +0.002274 (+1.25%) | <= 0.30 |
| depth_abs_rel | 0.011780 | 0.012227 | +0.000447 (+3.79%) | 0.012229 | +0.000449 (+3.81%) | <= 0.016 |
| depth_inlier_thres_103 | 0.923000 | 0.913651 | -0.009349 (-1.01%) | 0.913400 | -0.009600 (-1.04%) | >= 0.90 |
| pointmaps_abs_rel | 0.014400 | 0.016792 | +0.002392 (+16.61%) | 0.016858 | +0.002458 (+17.07%) | <= 0.020 |
| pointmaps_inlier_thres_103 | 0.938700 | 0.929866 | -0.008834 (-0.94%) | 0.929938 | -0.008762 (-0.93%) | >= 0.92 |
| k_stop_min / mean | - | 4 / 6.712 | - | 4 / 6.788 | - | >=1 / <=32 |

Both rows pass every accuracy check (`multi_view_recon-loopmap-e2e-eth3d-multiview-auto`
and `-fast`). The remaining delta against the upstream 66-set PyTorch row is
inside the calibrated gates and follows the documented ggml v0.27.0 vs
upstream reference operator/schedule difference; the upstream 924-set merged
cpp context row (different set composition) is pose_auc_1 82.2168, pose_auc_5
94.1409, pose_auc_30 98.7915, pose_ate_rmse 0.0043, ray_dirs_err_deg 0.2377,
depth_abs_rel 0.0123, depth_inlier_thres_103 0.9300, pointmaps_abs_rel
0.0158, pointmaps_inlier_thres_103 0.9390. No upstream default combination
produces a gate failure; fast vs shipped-default deltas are <= 0.26 points
on the AUC metrics and <= 0.0013 absolute on ray/ATE/AbsRel/inlier metrics.

Controlled same-host latency A/B (RTX 4090, same final binaries, LoopMap
q8_0, two prepared courtyard 512x336 frames, `RESIZE_MODE strict`, fixed 5
refinement passes (`LOOP_MAX_STEPS=5`, `LOOP_CUTOFF=0`), 1 warmup + 7 repeats
per arm; `e2e_ms` is the fresh-process result E2E (preprocess + graph build +
inference + decode/postprocess), `inference_total` and `refine_total` are the
loop timing breakdown, p50/p95 in ms; PLY SHA-256 identifies bit-identical
arms):

| arm | device | profile / env | e2e p50/p95 | inference p50/p95 | refine-only p50/p95 | PLY sha256 |
|---|---|---|---:|---:|---:|---|
| cuda_fast_auto | cuda | auto, f32=0, resident W8A16 | 2398.6 / 2413.0 | 251.1 / 258.4 | 131.5 / 132.9 | `dc71a090c32e...` |
| cuda_fast_no_fusion | cuda | + `LOOPMAP_NO_CUDA_LOOPMAP_FUSION=1` | 2433.7 / 2489.8 | 309.8 / 313.5 | 183.1 / 189.5 | `dc71a090c32e...` |
| cuda_fast_no_softmax | cuda | + `LOOPMAP_NO_FAST_SOFTMAX=1` | 2417.1 / 2435.0 | 259.5 / 263.9 | 133.4 / 136.1 | `dc71a090c32e...` |
| cuda_fast_no_fusion_no_softmax | cuda | both off arms | 2446.2 / 2496.8 | 318.6 / 328.3 | 185.7 / 193.6 | `dc71a090c32e...` |
| cuda_fast_legacy_offload | cuda | offload, accelerate off, quantize off, both off arms | 2276.0 / 2284.8 | 341.2 / 356.8 | 208.0 / 210.3 | `1c8889985e23...` |
| cuda_default_f32_auto | cuda | shipped default auto, f32=1 | 2560.1 / 2599.1 | 439.2 / 452.7 | 343.1 / 354.1 | `37476bc51731...` |
| cuda_default_f32_offload_legacy | cuda | offload, accelerate off, quantize off, f32=1 | 724.9 / 737.1 | 496.4 / 507.1 | 385.5 / 389.9 | `f4a70e8952e9...` |
| vk_fast_auto | vulkan | auto, f32=0, resident W8A16 | 2567.7 / 2586.7 | 339.3 / 344.1 | 239.1 / 242.6 | `f94e34580c07...` |
| vk_fast_no_norm_fusion | vulkan | + `LOOPMAP_NO_VK_NORM_FUSION=1` | 2580.5 / 2703.8 | 354.3 / 360.4 | 253.7 / 260.2 | `f94e34580c07...` |
| vk_fast_legacy_offload | vulkan | offload, accelerate off, quantize off | 4020.8 / 4068.2 | 406.3 / 409.5 | 302.1 / 304.8 | `b4f779792bf5...` |
| vk_default_f32_auto | vulkan | shipped default auto, f32=1 | 2992.6 / 3051.7 | 350.8 / 356.6 | 253.7 / 259.7 | `3ea0755ff8d5...` |

Steady-state kernels win everywhere: CUDA fast auto is 1.23x
`inference_total` / 1.39x `refine_total` faster than its no-fusion arm (same
PLY hash; softmax off arm is +1.4% refine, also bit-identical), 1.36x / 1.58x
faster than legacy offload; Vulkan fast auto is 1.04x / 1.06x faster than
`LOOPMAP_NO_VK_NORM_FUSION=1` (same PLY) and 1.20x / 1.26x faster than legacy
offload; shipped-default CUDA f32 `auto` is 1.13x `inference_total` / 1.12x
`refine_total` faster than legacy offload.

**Known limitation (graph scheduling, not a ggml patch regression):** one-shot
fresh-process E2E is dominated by one-time graph construction
(`build_graphs_ms` is inside `e2e_ms`). On CUDA the shipped `auto`
single-tile plain inventory builds 2124.8 ms of graphs vs 1906.5 ms for fast
legacy offload (and 2107.9 ms vs 206.5 ms in the f32 profile), so CUDA `auto`
one-shot E2E is slightly higher than legacy offload in the fast profile
(2399 vs 2276 ms) and much higher in the f32 profile (2560 vs 725 ms) even
though its per-pass refine latency is lower. On Vulkan `auto` is faster in
both steady state and E2E (2568 vs 4021 ms fast). Long-lived/streaming callers
amortize graph construction and see the steady-state wins above; one-shot
headless processes pay the single-tile graph build cost. No upstream default
combination causes an accuracy or steady-state speed gate failure.

### LoopMap multi-hardware schedule alignment (loopmap-ggml 2523b8a)

Upstream `2523b8a` (merge `upstream/main` `7b8a2a7`, commit `440e846 Sync
upstream 7b8a2a7 and align C++ multi-hardware schedules`) changes the C++
schedule resolver and leaves the ggml submodule commit (`4b32640`) unchanged,
so no new ggml patch or kernel is required. Aligned behavior:

- **CPU explicit accelerate presets**: `accelerate=balanced|sparse|low_vram`
  is accepted on CPU (upstream 7b8a2a7 runs explicit presets through its
  portable PyTorch path; the native ggml accelerated path is the C++
  equivalent). `accelerate=auto` still resolves to `off` on CPU, CPU
  single-process `memory_efficient=auto` still resolves to `off`, and
  explicit accelerate with memory off emits the unchunked sentinel
  (`chunk_tokens=0`, expanded to `max(8192, N)` at runtime; dense geometry
  uses the single-tile plain three-graph inventory, sampled geometry uses the
  host sparse engine). `quantize_weights` stays gated on the accelerator
  class, so explicit CPU acceleration does not enable W8A16.
- **`accelerate_backend` selector**: `auto|triton|pytorch` (upstream
  `AcceleratedInference.backend`). The native ggml runtime has one
  accelerated implementation, so `auto` and `pytorch` resolve to `native` on
  every backend; `triton` is accepted only on the CUDA/Vulkan GPU class and
  rejected at resolve/load time on CPU and Metal. A rejected schedule fails
  the load (the C ABI context owns `last_error` and is not ready; the
  headless command reports `Model load failed: invalid LoopMap schedule
  options: ...`). When acceleration is inactive the resolved selector is
  `off` (an active `triton` request on an inactive CPU schedule does not
  fail).
- **Metal unified memory**: Metal (Apple Silicon, the native counterpart of
  upstream MPS) keeps the balanced-auto/low_vram auto chunk sizes (65,536 /
  16,384) and W8A16, but disables host offload
  (`host_offload_above_patches=-1`) for both automatic pairings; explicit
  memory presets keep their explicit thresholds.
- **Backend profile helpers**: CUDA/Vulkan (accelerator, triton-capable),
  Metal (accelerator, unified memory), CPU. The shared AICore runtime
  (`auto_backend_ids()`) already owns the upstream auto order CUDA -> Metal ->
  Vulkan -> CPU within the platform (Apple: Metal; Linux: CUDA -> Vulkan when
  built; otherwise Vulkan), so common device selection is unchanged.
- **Not ported (Python/PyTorch/Triton-only)**: MLX backend, `pytorch_ops.py`,
  `_device.py` ROCm/XPU Triton gating, W8A16 FP16 bias cache, MPS inverse
  fix, validation refactors and the SM100 Triton k-means fix are Python
  implementation details; the C++ ggml path owns native kernels for every
  supported backend.

Cross-surface disposition:

| Upstream item | C ABI | facade / pybind | example CLI | plugin GUI + worker | headless command | JSON-RPC | docs + tests |
|---|---|---|---|---|---|---|---|
| CPU explicit `accelerate` presets | shared resolver (`loopmap_backend_profile`) | `MultiViewReconSession(loop_accelerate=...)` | `--loop-accelerate` | Accelerate combo + worker setter | `ACCELERATE` | `loop_accelerate` | resolver unit test + load contract |
| `accelerate_backend=auto\|triton\|pytorch` | `set_accelerate_backend`; `context_accelerate_backend`; `info_json` field | `loop_accelerate_backend` parameter; `MultiViewResult.loop_accelerate_backend` | `--loop-accelerate-backend` | Accelerate backend combo (`mapLoopAccelerateBackend*`) + worker | `ACCELERATE_BACKEND`; report `loop_accelerate_backend` / `loop_accelerate_backend_resolved` | `loop_accelerate_backend` | resolver + contract + load + dialog + example tests |
| Metal unified-memory memory auto | shared resolver | same | same | same | same | same | resolver unit test (offload -1, chunk 65536 / 16384) |
| `NUM_GPUS` sequence-parallel | `set_num_gpus`; `context_num_gpus`; `info_json` `num_gpus`/`sequence_devices` | `loop_num_gpus` | `--loop-num-gpus` | Sequence-parallel GPUs spin (`mapLoopNumGpus*`) + worker | `NUM_GPUS` (`LOOP_NUM_GPUS` alias); report/summary `num_gpus` + `loop_num_gpus` | `loop_num_gpus` | resolver SP + contract tests; local `DEVICE cuda:0 NUM_GPUS 2` protocol run; multi-GPU host validation pending |

### Cross-task impact audit (patches 0028/0029/0032/0033)

Static audit covered every other AICore task that shares ggml, including
VGGT-Omega, Pi4, MoGe, DA3, FreeSplatter, SAM3/SAM3D, Trellis, YOLO, RMBG, GKD,
OCR, RAM, RelateAnything, LingbotMap, LightGlue, AnyLabeling, InstantMesh,
VLX-Seek, WeVisOne and QuerySplat: none sets the LoopMap owner markers
(`loopmap.mm`/`loopmap.norm`/`loopmap.attn`), so none enters a fusion, F32-VKQ
or W8A16 branch; the generic softmax/norm paths are covered by the hash
checks below.

- **0028 (`ggml_mul_mat_ext`)**: standard `ggml_mul_mat`/`ggml_mul_mat_cast`
  leave `src[2]` NULL and are untouched; CPU `mul_mat` (including the tiled
  path) never reads `src[2]`, Metal `mul_mat` never reads `src[2]`, and
  Vulkan reads it only when it is a non-null contiguous F32 tensor with
  `nelements == src0->ne[1]`. The sole caller in this tree is
  `multi_view_recon_loopmap.cpp` (`lin()`), and resident W8A16 is gated on
  `f16_gemm()` (CUDA/Vulkan), so CPU/Metal never consume a non-null scale.
- **0029 (`ggml-cuda` W8A16/raw-F16/prefer_f32)**: the W8A16 dequant branch
  requires `src0->type == Q8_0 && dst->src[2] != NULL`; the `dst->type ==
  F16` compute-type override only affects F16-dst MUL_MATs (SAM3 and the
  shared multi-view graph's `ggml_mul_mat_cast(..., F16)` already use F16
  src0, so compute type is already F16); `GGML_PREC_F32` is not downgraded by
  `GGML_CUDA_CUBLAS_COMPUTE_TYPE` (only LoopMap and the parity runner set
  that knob; nodes already requesting PREC_F32 were F32).
  `ggml_backend_cuda_f16_prefers_f32_output` is exported by
  `libggml-cuda.so` and referenced by no AICore/plugin/ggml binary
  (`nm -D` audit), so no existing cuBLAS path triggers it.
- **0032 (`ggml-cuda` LoopMap fusion/softmax/F32-VKQ)**: every fusion matcher,
  the cuBLAS compute-type override and the QKV alloc dependency require the
  graph-builder `loopmap.mm` marker plus a `bb.`/`agg.`/`cam.`/`fusion.`
  weight name; the F32-VKQ flash selector requires `loopmap.attn`; the
  warp-chunked softmax is generic but reproduces the generic 32-chunk
  reduction order bit-for-bit (proved by the feature-off hash equality
  below).
- **0033 (`ggml-vulkan` W8A16/norm fusion/launch-size)**: W8A16 requires a
  non-null `src[2]` F32 scale; NORM+MUL+ADD fusion requires the `loopmap.norm`
  marker; the row-width matched norm launch-size variants keep the same
  reduction tree pairing (`BLOCK_SIZE >= ne00`, trailing threads are zero
  identity) and default/no-launch hashes are identical.

`test_multi_view_recon_upstream_frames` output hashes (3 views, sacre_coeur
fixture, 512-long-side grid, default graph defaults; CUDA default ==
`LOOPMAP_NO_CUDA_LOOPMAP_FUSION=1` + `LOOPMAP_NO_FAST_SOFTMAX=1`; Vulkan
default == `LOOPMAP_NO_VK_NORM_FUSION=1` + `LOOPMAP_NO_VK_NORM_LAUNCH=1`):

| model | CPU | CUDA (default = off) | Vulkan (default = no_launch/no_fusion) |
|---|---|---|---|
| loopmap-q8_0 | `7f8b55eab3d621e4` | `636eb162e9028786` | `d3d468e90dc0c1bc` |
| vggt-1b-f16 | `44727938e656571d` | `81231843ce4eec38` | `e60d580eefb99e06` |
| pi4-f16 | `dffe941cfd00dfea` | `3e5212d5bd07bde1` | `c48b41201397e259` |
| moge2-f16 | `59d59ca541783d75` | `f45cb67695eacb1a` | `f31368ec58f95d0a` |
| vggt-omega-1b-512-q8_0 | `3b5f16a57e5709eb` | `2f152db96a527a64` | `20d5807ef155da27` |

Forced memory-efficient F32-VKQ A/B (cuda, `MEMORY_MODE on CHUNK_TOKENS
1024 LOOP_MAX_STEPS 1 LOOP_CUTOFF 0 LOOP_F32_ACCURACY 0`, two prepared
frames): default PLY `cf8eef731398...` vs `LOOPMAP_NO_CUDA_ME_FA_F32ACC=1`
`e37185f760c5...` (selection proven); the bit-identical fusion/softmax arms
share the PLY hashes in the latency table above.

Focused cross-task probes (CUDA and Vulkan):

| task / model | probe | CUDA | Vulkan |
|---|---|---|---|
| DA3 `depth-anything-base-q8_0` | `test_depth_capi_backend_parity 224` | PASS: depth rel MAE 0.002172, conf 0.003120, pose 0.000728, intrinsics 0.002557 (`01ac02341af2626e`) | PASS: 0.002091 / 0.001952 / 0.000633 / 0.002384 (`323d6c8bcbc6c9ad`) |
| VGGT-Omega `vggt-omega-1b-512-q8_0` | `test_multi_view_recon_capi_load` + frames probe | PASS (`710360fdde1afebd` capi_load, frames hash `2f152db96a527a64`) | PASS (`565f943dd303f0fb`, frames hash `20d5807ef155da27`) |
| FreeSplatter `freesplatter-scene-q8_0` | `test_gaussian_capi_load` (2 images) | PASS finite outputs, hash `875d280eba7bd06f` = feature-off | PASS finite outputs, hash `4f0c88b6a109f342` = feature-off |
| SAM3 `sam2.1_hiera_tiny_q8_0` | `bench_sam3_backend_acceptance` | PASS parity gates: mask IoU 0.999127, box err 0, score err 5.9e-5 | PASS: IoU 0.999564, box err 0, score err 1.05e-4 |
| YOLO `yolo26n-q8_0` | `test_yolo_capi_parity` | PASS (cuda vs cpu) | PASS (vulkan vs cpu) |

`test_multi_view_recon_capi_load` passes its new default-resolution assertions
on CUDA (`balanced`, `balanced-auto`, chunk 65536, offload 1,000,000, W8A16
on) and CPU (`off`, `plain`, quantize off); the LoopMap dialog test, C-API
contract (12), metrics (8) and helper (55) suites pass;
`check_plugin_aicore_boundaries.py --root . --strict` and
`check_benchmark_boundaries.py --root .` pass. FreeSplatter's upstream
checkpoint reference files (`freesplatter_reference/`) are absent from the
local cache, so the reference-comparison row stays skipped (exit 77) rather
than claimed; the numeric probe above verifies finite outputs and
feature-off bit-identity.

### Running the task through `validate_all` (2026-12-07)

Three properties of `validate_all.py` kept this task from ever producing a verdict.
All three are now handled, and none of the fixes relaxes anything:

1. **No default-tier candidate.** `minimal_tier_narrow` keeps only scenarios that
   are neither `for_each_model` nor `local_only`, and every row here was
   `for_each_model`, so the task collapsed to zero scenarios — under an explicit
   `--tasks` scope that surfaces as `selected validation scope expanded to zero
   scenarios`. The new bundle row `multi_view_recon-upstream-frames-light` pins
   the task's own light checkpoint and carries the same structured upstream
   contract (`bound_ratio <= 1.0`, `raw_files_compared >= 3`), so the default
   tier has one runnable accuracy-bearing candidate.
2. **Catalog over-prefetch.** For a *selected* task the model-cache preflight
   narrows only through that task's declared `light_globs`; the bundle row's
   `light_globs` is what keeps a default-tier run from verifying the whole family
   (measured: 25 models before, 1 after).
3. **A literal cache path.** A manifest argument written as
   `{assets}/multi_view_recon_models/<file>` bypassed the prefetch destination
   and the probe died with `failed to open GGUF`. `resolve_token` gained
   `{model_asset:REL}`, which resolves one catalog relative path exactly like
   the prefetch destination; all five such arguments (this bundle row plus
   QuerySplat's four `--encoder` rows) use it now. `{assets}` stays literal on
   purpose: it also addresses input fixtures, which are not catalog rows.

The invocation that reaches a verdict:

```bash
python3 benchmarks/aicore/gates/validate_all.py --build build_app --backend cuda \
  --tasks multi_view_recon --model-budget-mib 2048 \
  --reference multi_view_recon_ggml=<pinned MultiViewRecon checkout (https://github.com/Asher-1/MultiViewRecon)>
```

`--model-budget-mib` gives the task headroom for its largest families (the
pinned light checkpoint is 1255 MiB; the smallest published checkpoint is
`moge2-q8_0` at 412 MB). Without `--reference` the upstream row exits 77 and is
reported as skipped — a gate failure, never a silent pass. LoopMap rows use
the second reference token, e.g.
`--reference loopmap_ggml=<loopmap-ggml checkout>`; without it those rows also
exit 77.

**Earlier measured verdict (2026-12-07; superseded by the v0.27.0 verdict
above).** Against a freshly built pristine reference of that time (all seven
identity gates green) the invocation above reported `verdict: PASS` with
`max_diff 0.0`, `bound_ratio 0.0`, `raw_files_compared 3` — pose / depth /
depth_conf bit-identical to `vggt-cli --bin` on the same CUDA device.

One reference-build trap worth recording: the pristine checkout must be configured
with `-DMAP_GGML_CUDA=ON`, not only `-DGGML_CUDA=ON`. `GGML_CUDA` builds
`libggml-cuda.so`, but the upstream `src/backend.cpp` compiles its CUDA wiring
only under `MAP_USE_CUDA`, so without `MAP_GGML_CUDA` `vggt-cli` silently resolves
`CPU` and the gate refuses the row with `reference resolved backend 'CPU',
requested 'CUDA0'`. That refusal is the gate working as designed — a parity row
must compare against the reference's own backend, not a fallback.

**What still cannot pass, and why.** `--full --tasks multi_view_recon` — the
release-scope claim — is refused by `release_manifest_accuracy_contract_failures`
because the task's own probe row `multi_view_recon` declares
`accuracy.reference = "probe_invariant"`: a structural-invariant row cannot
establish accuracy acceptance, and the preflight checks *every* in-tier scenario
of a selected task. That is the preflight working as designed — the row's own
`accuracy_gate` already says its upstream truth is the `frames` row — so it was
**not** relaxed and no numeric threshold was invented for it. The release matrix
is therefore driven per row (candidate probe -> `vggt-cli` -> comparator, exactly
as the re-measurement below does), not through one `--full` `validate_all`
verdict. Both properties are pre-existing: the baseline `43b3bb652f` declares the
same `probe_invariant` probe row and the same three `for_each_model` scenarios,
and the `--tasks`-implies-strict rule (`32d433e08a`) plus the preflight itself
(`8e8e5896e9`) predate this work.

### Re-measured on this tree (2026-12-06): the pi4 rows

Historical measurement (2026-12-06, on the earlier pinned reference):
driven end to end against that reference with the fixture every
comparator bound was calibrated on — `lightglue_test_images/sacre_coeur{1,2}.jpg`,
3 views, 32 threads, RTX 4090 (driver 580.95.05):

| Row | Backend | Result | bound_ratio | Notes |
|---|---|---|---|---|
| `multi_view_recon-upstream-frames` (vggt-omega-1b-512-q8_0) | CUDA | **PASS** | 0.0 | `max_diff 0.0` — pose / depth / depth_conf bit-identical |
| `frames-pi4` (pi4-q8_0) | CPU | **PASS** | 0.222 | `pose.bin` / `scale.bin` max abs 0.0 |
| `frames-pi4` (pi4-q8_0) | CUDA | **PASS** | 0.597 | `conf.bin` within 1.0, `scale.bin` \|d\| 0.034 |
| `frames-pi4` (pi4-f16) | CUDA | **PASS** | 0.550 | `conf.bin` within 1.0, `scale.bin` \|d\| 0.011 |
| `frames-pi4-tracking` (pi4-q8_0) | CPU | **PASS** | 0.661 | 11 outputs, `pose.bin` / `scale.bin` max abs 0.0 |
| `frames-pi4-tracking` (pi4-q8_0) | CUDA | **PASS** | 0.518 | 11 outputs; `tracks_3d` scales with the scene magnitude — see below |
| `frames-pi4-tracking` (pi4-q8_0) | Vulkan | **PASS** | 0.321 | 11 outputs, same fixture |

All six rows above were re-driven end to end on this tree (candidate probe ->
`vggt-cli` -> `compare_multi_view_recon_parity.py`, same fixture, 32 threads,
RTX 4090) and reproduce: `frames` `bound_ratio 0.0` with `max_abs 0.0` on
pose / depth / depth_conf, `frames-pi4` 0.222 / 0.597 / 0.550, and
`frames-pi4-tracking` 0.518 on CUDA / 0.321 on Vulkan (`raw_files_compared 11`
each). The CPU tracking row measures 0.661 (`tracks_3d mean_abs 0.0793140 /
0.12`); it was written down as 0.668 earlier and that figure does not reproduce
here, though both values are inside the bound and the row passes either way.

**Fixed here: the CUDA/Vulkan tier was silently off.** `aicore::runtime::canonical_device_id`
normalizes the backend lease identity to a lowercase family id (`cuda`,
`vulkan`, `cpu`), but 17 gates in `multi_view_recon_graph.cpp` still compared
it with `be.name.rfind("CUDA", 0)` / `rfind("Vulkan", 0)`. They matched
nothing, so on CUDA the pi4 F16 activation islands (upstream lev8 `dec16` /
lev9 `ph16` / `enc16` and the lev22 load-time F16 weight staging), the device
refiner index build, the fused pool / submconv kernels and the quantized
dequant staging all fell back to their CPU-shaped paths. The symptom was
quantization-specific — `frames-pi4` f16 stayed at 0.716 because F16 staging is
a no-op on F16 weights, while q8_0 ran 1.014 against a reference that stages
371 island weights as F16. Every gate now goes through
`ggml_common::to_lower(be.name)`, matching the 20 sites that were already
correct. `frames` stayed bit-exact (`max_diff 0.0`) and the CPU rows are
unchanged (0.222 / 0.668).

**The tracking bounds are scene-scale relative, not absolute.** `tracks_3d` is
a metric world-space tensor, so candidate-vs-reference disagreement is a
RELATIVE quantity: 0.65 % of the reference magnitude on the kart calibration row
and 0.77 % on the sacre_coeur pair feed. The profile's ceilings were calibrated
on the **kart video at 8 frames** (stride 2, centre-cropped square 288 → 512²,
q8_0; median `|reference|` 1.7886553), while the manifest scenario
`multi_view_recon-upstream-frames-tracking` runs the same profile on the
**sacre_coeur pair at `--views 3`**, whose median `|reference|` is 4.57x larger —
so the same relative accuracy read 1.382 against an absolute 0.12.
`raw_metric_scale` now scales the `tracks_3d` mean-abs ceiling and the
within-tolerance `atol` by `median|reference|` over that calibration magnitude:
the kart row keeps its bounds byte-for-byte (scale 1.0) and both fixtures pass.
The one-sided-NaN ceiling ran after the file loop and so read the last file's
stats; it is applied per file now.

The authoritative tracking gate — `tests/check_pi4_tracking_upstream.py`, which
drives the real `MultiViewReconWorker` and the pinned `vggt-cli --tracking` on the
**calibrated** kart fixture (stride 2 → 8 frames 512², query frame 0, 32 threads)
— passes on both backends on this tree:

| Backend | pass | bound ratio | tracks mean-abs (within) | visibility | track_conf | dynamic_mask | tracks_3d |
|---|---|---|---|---|---|---|---|
| CUDA | **yes** | **0.390** | 0.78 px (99.09 %) | 0.0024 | 0.0018 | 0.0008 | 0.0276 |
| CPU | **yes** | **0.191** | 0.38 px (99.64 %) | 0.0013 | 0.0010 | 0.0003 | 0.0135 |

Both are at or better than the 0.62 / 0.19 recorded above, and `failures` is empty
on each. `pose.bin` is bit-exact (`max_abs 0.0`) on CPU.

The island scope is correct in any case: `a_ph16` is set only while graph A is
built, so the t0/t1/mmask tracking graphs keep their F32 streams, and every other
tracking output of the sacre_coeur row is well inside its bound (`conf` within
0.9995, `tracks` within 0.9993, `visibility` within 0.99996, `dynamic_mask`
within 1.0, `scale` \|d\| 0.003). Current Metal-only exception: the tracker T0
and DEC graph scopes also set `a_ph16` while `be.is_metal()` is true (RAII-scoped
in `build_trk_stages`); CUDA/Vulkan/CPU leave `a_ph16` false for every tracking
graph, so their F32 tracking streams are unchanged.

One deliberate alignment came out of chasing this row: `is_island_weight` no
longer stages `enc.projection.*`. The pinned reference stages **371** island
weights (529 MB); the previous list staged **373**. Removing the surplus makes the
counts match exactly and, as the ACV 0052 comment claims, leaves every output
bit-identical — the sacre_coeur tracking row stayed at `tracks_3d mean_abs
0.165842229` to the last digit across the change.

### The `images` gate now has a driver (2026-12-06)

Until this tree the `--profile images` row was thresholds without a program:
`compare_multi_view_recon_parity.py` carried the bounds and
`run_multi_view_recon_upstream_parity.py` only spoke `--bin`, so nothing in the
repository could execute the second gate the table above advertises. Both halves
exist now:

* `tests/test_multi_view_recon_upstream_images.cpp` — decodes with the public
  path helper, then feeds borrowed `aicore_image_view` values (RGB8, tight
  stride) to `aicore_multi_view_recon_run_images`, the typed hot path production
  uses rather than the compatibility path helper, and exports the same
  vggt-cli-named tensors plus a `geometry.json` carrying `input`,
  `image_size` and `resize_mode`.
* `run_multi_view_recon_upstream_parity.py --input-mode images` — hands the
  reference the candidate's own **effective patch-floored** image size (the
  reference CLI defaults to `--image-size 512`, AICore to the checkpoint's
  nominal resolution, so a default on either side would compare two different
  contracts) and runs `vggt-cli --images`. The upstream CLI parser pushes
  exactly one value per `--images` occurrence, so the usage string's
  `a.jpg [b.jpg ...]` is not a variadic flag. Only the calibrated
  (`vggt-omega-1b-512-q8_0`, `cuda`) row is accepted; anything else fails
  closed, exactly like `GGML_DRIFT_ROWS`.

Measured on this tree (vggt-omega-1b-512-q8_0, CUDA, 32 threads, both sides
`--image-size 512 --resize-mode balanced`):

| Fixture | Shape | pose | depth | depth_conf | Result |
|---|---|---|---|---|---|
| 512x512 lossless PNG pair (1:1 resample) | 512x512 | 0 | 0 | 0 | **bit-identical** |
| ETH3D courtyard, native 6205x4135 (9.94x downscale) | 624x416 | 4.854e-3 | 9.651e-2 | 2.613 | 2.4x / 3.2x / 2.6x over the profile |

Read the first row as the rename evidence: with the resamplers taken out of the
equation the images path is **bit-identical** to the reference, so decode,
normalize, graph and post-processing all agree. The second row is not a head
defect — it is the documented resampler disagreement (stb_image_resize2 vs the
separable Catmull-Rom, ~1e-4 of the samples off by one 8-bit LSB) amplified by a
9.94x downscale, and the profile's ceilings were calibrated on a fixture with a
much smaller ratio. The bounds are deliberately **not** widened: a fixture whose
resample ratio exceeds the calibration's must fail this profile. Two further
facts worth recording: `518x518` (the profile's calibration note) is unreachable
with this checkpoint, whose patch size is 16 floors `--image-size 518` to 512 on
both sides; and upstream's own `src/image_io.hpp` reserves the same
ground — "use `--bin` for parity runs and `--images` only for smoke tests".

The first row reproduced against a freshly built **pristine** reference
(2026-12-07, the then-pinned reference, `tree_diff_sha256` empty, reference
backend `CUDA0`): `profile images`, `bound_ratio 0.0`,
`max_diff 0.0`, `failures` empty, `raw_files_compared 3` — every one of
pose / depth / depth_conf at `max_abs 0`.

### pi4: latency and accuracy against the reference default path

Upstream `vggt-cli` defaults are not a pure F32 path: for non-F32 weights it
enables F16 activation islands (`dec16`, `enc16` on CUDA, `ph16`, `attn16` on
Vulkan), TF32 cuBLAS on CUDA and fp16 / coopmat on Vulkan. AICore pi4 is the
generic host path (F32 activations everywhere), so the comparison is against
both the upstream default and its `--f32-accuracy` switch (TF32 off, precise
F32 attention, Vulkan fp16 off; the F16 islands stay on). 3 views 512x368,
RTX 4090, 32 threads, 3 timed iterations after 1 warm-up, f16 / q8_0:

| Backend | AICore | upstream default | upstream `--f32-accuracy` |
|---|---|---|---|
| CPU | 18.2 / 19.3 s | 19.1 / 19.3 s | - |
| CUDA | 1.30 / 1.25 s | 0.22 / 0.23 s | 240 / 240 ms |
| Vulkan | 0.97 / 0.97 s | 0.31 / 0.31 s | 1.49 / 1.49 s |

The CUDA gap is the refiner, not the backbone: inside `Pi4Impl::run` AICore
CUDA f16 spends 676 ms of 969 ms in stage 3 (upstream 119), 102 ms in stage 1
(upstream 53) and 69 ms in stage 2 (upstream 44); the probe's reported 1.30 s
additionally contains graph build and weight upload. Upstream's refiner runs
its own fused CUDA kernels with a device-side index build (ggml patches
against the then-pinned reference tree); the shared ggml here had neither at
that measurement, so the
refiner is a generic graph with host-built indices (44 ms host + 34 ms
upload per run). The F16 islands were not ported at that measurement
either (both gaps are closed by the fast-path port below). Both were
properties of the shared ggml, not of the task graph, and were therefore
not part of this change.

### pi4 GPU fast path (ACV 0038-0050)

The latency table above predates the GPU fast-path port. The upstream
refiner kernels and F16 activation islands now live in the shared ggml as
ordered ACV patches (`3rdparty/llama/llama-patches/`), and `Pi4Impl`
consumes them through runtime-fact gating (backend name + device
properties + `supports_op`; no environment knobs):

- CUDA (0038-0040): device-side refiner index build (bins / pool chain /
  fill), fused gather+GEMM submconv (tensor-core tier Co<=128 on Ampere+,
  scalar fused tier Co<=64), sentinel-padded activation copies (the
  f32->f16 conversion IS the copy), fused sparse pool, and the dec16/ph16
  AND enc16 F16 islands (the encoder island runs its whole residual
  stream in a 1/4 domain — the outlier probe measured a global max of
  129739 — with the highway folding 1/s into the attention-proj and
  mlp-fc2 weights+biases; no ggml patch needed) with F16 norm/GN and
  F16-source im2col. The device index
  path requires H,W multiples of 16 (pi4's patch size); odd grids keep
  the host index path.
- Vulkan (0041-0050): the same F16 islands, refiner device ops on
  reachable-dim grids (odd grids supported natively), coopmat2 fused
  submconv (Co<=64, missing neighbors decode to zero in-shader), fused
  bins/chain sync (one submit each), and the registry proc whitelist
  (0050) — without it the builder's proc resolution returns nullptr and
  silently stays on the host index path.
- `f32_accuracy` keeps F32 activations on both backends. CPU is untouched:
  its output hashes stayed bit-identical through every stage, and the
  CPU/CUDA hashes stayed bit-identical through the Vulkan port.
- Load-time F16 staging (builder-level change ACV 0052, no ggml patch,
  CUDA pi4 only): the encoder/decoder island weights are retyped F16 at
  first use and their F16 bytes are materialized ONCE at the end of init
  by a device cast graph over the old F32 bytes (the removed in-graph ops
  verbatim — bit-identical by construction; all three backend output
  hashes unchanged). Excluded on purpose: the phead conv weights (the
  tracking graphs reuse them on F32 streams), patch_embed /
  prefix_tokens / register_tokens / gate MLPs (F32 consumers), and the
  rope tables. The main graph drops 445 cast/scale nodes (7436 -> 6991)
  and the weight buffer frees ~533 MB (2.00 -> ~1.47 GB) at a one-time
  ~21 ms load cost; the backbone stage gains ~3-4 ms per iteration.
- Typed F16 refiner gathers (ACV 0053, ggml patch + one builder call,
  CUDA pi4 only): the deep-level (Co >= 256) submconv im2col gathers use
  `ggml_get_rows_typed` with an F16 result instead of the default F32 one,
  deleting the lossless F16->F32->F16 round trip (an output-sized convert
  pass plus half the gather write traffic; the round trip was exact, so
  values are bit-identical and all three backend output hashes are
  unchanged). ggml_get_rows itself delegates to the typed form with the
  historical default, so every other graph and backend path is untouched.

Measured after the port (same host RTX 4090, 3 views 512x368, 32 threads,
quiet window, 5 timed iterations + 1 warm-up, interleaved A/B against the
pre-port host-path build; `frames-pi4` bound ratios from
`validate_all.py --tasks multi_view_recon --models 'pi4-*' --scenarios
multi_view_recon-upstream-frames`, all three backends PASS):

| Backend | before | after | speedup | bound ratio q8_0 / f16 |
|---|---|---|---|---|
| CUDA | 431.9 ms | ~253 ms | ~1.7x | 0.465 / 0.478 |
| Vulkan | 752.1 ms | 434.5 ms | 1.73x | 0.400 / 0.421 |
| CPU | unchanged | unchanged | - | 0.222 / 0.198 |

The CUDA row includes the enc16 encoder island (backbone stage
87 -> 64 ms, -26%), the ACV 0052 load-time F16 staging (backbone
64 -> 62 ms) and the ACV 0053 typed F16 refiner gathers (quiet-window
stage decomposition: refiner 164.0 -> 129.5 ms, -21%; the round trip
they delete was exact, so all three backend output hashes are
unchanged); the parity ratios IMPROVE
on both pi4 quantizations
because the island config now matches the upstream default. The Vulkan
refiner phase (index build + upload + graph B) drops from
~590 ms to ~218 ms (~2.7x): upload 87 -> 1.5 ms, index 81 -> 0.8 ms.
Every multi_view_recon model outside the pi4 architecture is bit-identical
(library-swap hash audit across the whole patch range: depth / rmbg /
lightglue / rfdetr / non-pi4 multi_view_recon rows, cuda / vulkan / cpu).
The remaining CUDA gap against the upstream default is the refiner
phase (129.5 ms here vs the upstream ~113 ms stage) and smaller
constants; the upstream-parity gate is re-run once the upstream
checkout is pinned again after its parallel bf16 work. The
full per-stage A/B logs live in a local working-tree diagnostic
file and are not a release artifact.

Against the torch F32 reference (same input, `spy_torch_pi4.py`; pose16
median / max |diff|, local_points mean |diff|, metric scale with its
relative error against torch 35.3334) AICore is on or above upstream on every
row, and the F32 path is the more accurate one on CUDA:

| Run | pose16 med / max | local_points mean | scale (rel. err) |
|---|---|---|---|
| torch bf16 | - | - | 35.1649 (4.8e-3) |
| AICore cpu-f16 / q8_0 | 0.0000 / 0.009 ; 0.0010 / 0.214 | 0.034 ; 0.111 | 35.3407 (2e-4) ; 35.2591 (2.1e-3) |
| upstream cpu-f16 / q8_0 | 0.0000 / 0.009 ; 0.0010 / 0.214 | 0.035 ; 0.110 | 35.3407 ; 35.2591 |
| AICore cuda-f16 / q8_0 | 0.0001 / 0.052 ; 0.0004 / 0.303 | 0.058 ; 0.107 | 35.3617 (8e-4) ; 35.1848 (4.2e-3) |
| upstream cuda-f16 / q8_0 | 0.0004 / 0.429 ; 0.0007 / 0.309 | 0.073 ; 0.138 | 35.3408 (2e-4) ; 35.1071 (6.4e-3) |
| AICore vulkan-f16 / q8_0 | 0.0002 / 0.061 ; 0.0009 / 0.439 | 0.077 ; 0.097 | 35.3892 (1.6e-3) ; 35.2330 (2.8e-3) |
| upstream vulkan-f16 / q8_0 | 0.0002 / 0.061 ; 0.0009 / 0.439 | 0.074 ; 0.103 | 35.3892 ; 35.2330 |

Pose16 and scale agree with upstream to the printed digit on CPU and Vulkan
and local_points within 0.007; the CUDA rows differ because upstream's F16
islands are on. Metric scale recovery is within 0.16% (f16) / 0.42% (q8_0) of
torch, against upstream's own torch gate (`cmp_gate_matrix.py`: 1% / 3%).
The remaining maxima (pose16 0.3-0.44 on q8_0, local_points up to ~20 on ~1%
of the pixels) are a property of the frame pair, not of the port: the scene
spans 30-110 m, the iterative refiner amplifies quantization noise there,
and upstream's q8_0 rows show the same maxima against torch on CUDA and
Vulkan.

### Effect on the other published models

Two parts of the alignment touch every architecture. Baseline is the tree
before the change (`build_app_qt6`), candidate the tree with it, same host,
2 views, 23 non-pi4 GGUFs (f16 and quantized tiers of dust3r / mapanything /
pi3 / pi3x / vggt-1b / vggt-omega):

- **CPU quant staging** (upstream 0259dbe): the 144 backbone tensors of a
  quantized GGUF are staged as F32 on the CPU backend (`cpu_dequant_prefixes`),
  so ggml-cpu no longer quantizes the activations under them. Every CPU f16
  row is bit-identical to the baseline; every CPU quantized row changes.
  Interleaved A/B, 3 rounds, median, 32 threads: mapanything-q5_K 7.64 ->
  10.18 s (1.33x), dust3r-q6_K 3.15 -> 3.22 s, vggt-omega-1b-512-q6_K 6.07 ->
  6.26 s; the q8_0 rows get faster (pi3 11.56 -> 10.94 s, mapanything 12.40 ->
  11.71 s, vggt-omega-1b-512 8.35 -> 7.89 s, 0.94-0.95x). The K-quant cost is
  the F32 GEMM replacing the int8 dot on those tensors; it is the price of
  the upstream-identical numerics and is not paid on CUDA / Vulkan.
- **Vulkan LayerNorm `precise`** (ggml patch `0037`, see the manifest note):
  all 23 Vulkan rows change (LayerNorm outputs shift by 1 ulp, which the
  refiner / decoder of each family then amplifies: pose max |diff| 5e-4
  to 6e-2, point-map relative 7e-3 to 0.18) and land on the upstream values
  (dust3r, pi3 q5_K / q8_0, vggt-1b and every vggt-omega tier bit-identical to
  the reference; mapanything within 1.6e-5, pi3-f16 5.4e-7, pi3x 1.2e-6). Latency
  ratio 0.99-1.02 on all 23 rows. Every other AICore task that calls
  `ggml_norm` (depth, deeplsd, rfdetr, reid, lightglue, gaussian, loma,
  querysplat, vlx_seek, wevisone, rmbg) changes its output hash as well:
  176 Vulkan gate rows over 24 tasks, identical pass / fail / skip set on both
  sides, accuracy metrics stay inside their gates and move in both
  directions (depth-backend-parity relative MAE on base-f16: depth 0.00097 ->
  0.00095, intrinsics 0.00015 -> 0.00033, pose 6.5e-5 -> 6.1e-5; giant-q8_0
  depth 0.00489 -> 0.00476), and an interleaved A/B with 20-30 iterations (aliked / sift
  lightglue, rfdetr base / medium / seg-xlarge) stays within +-4%. Tasks
  without a `ggml_norm` node (facedetect, sam3, yolo, anycalib, ...) keep
  their hashes.

The gate runs S = 3 views. At larger S (`--views 16`, 10 models) CUDA and
Vulkan are bit-exact too. Historically, when the upstream reference pinned a
different ggml kernel lineage, CUDA pi3x diverged from S = 7 on (S <= 6
exact; S = 8 max_diff 3.40e-3, S = 16 4.37e-4: metric scale 0.3055448 vs
0.3055266, inherited by every depth / point / translation). Stage dumps put
the first difference at `mtdec.blocks.0_sdpa` with bit-identical q / roped k
inputs: the metric branch's single-query cross attention
(`flash_attn_ext_f16<64,64,8,1>`, KV = 967*S), launched stream-k with grid
`min(blocks_per_sm * nsm, ntiles)`. The earlier kernel compiled to 127
registers / 20608 B shared (4 blocks/SM), the later swizzled kernel to
130 / 18560 B (3 blocks/SM), so the KV split and the fixup summation order
differed (nsys, S = 7: grid 424 vs 384). That was a property of the kernel
binary, so that tree vendored the reference's flash-attention sources
verbatim under namespace `ggml_cuda_parity` (the retired CUDA twin).
Upstream MultiViewRecon main now pins ggml v0.27.0 (`a05c9922`) — the same
embedded llama.cpp ggml generation AICore builds — so the twin is retired:
the tree's own 0.27.0 flash-attention kernel is the reference, `parity_*` FA
nodes keep the pristine dispatch (`ggml_cuda_parity_pristine_node` in
`0010-acv-cuda-operators`), and the CUDA upstream-frames row stays at atol 0.
If the reference and candidate ggml versions diverge again, reintroduce a
versioned twin for the reference's ggml and re-vendor its flash-attention
sources; `run_multi_view_recon_upstream_parity.py` fails on a drifted
reference until then (`docs/guides/ggml_upgrade_pipeline.md`).

The `images` residual is entirely pre-model: AICore decodes with Qt and
resamples with its own separable Catmull-Rom, upstream uses stb_image +
stb_image_resize2; the two agree except for ~1e-4 of the samples that round
to a different 8-bit LSB. JPEG inputs are outside the gate — stb's built-in
JPEG decoder and libjpeg differ by up to ±3 LSB on a few percent of pixels
(measured: conf 2.97 on the `DSC_028x` set, which is JPEG despite its `.png`
extension).

Stage dumps need both `-DMULTI_VIEW_RECON_ENABLE_DUMP=ON` and a non-empty
`stage_dump_dir`; production builds compile them out.

## Notes

- Inference cost grows quadratically with the view count (full inter-frame
  attention); see "Scene driver and device memory" for how large sets are
  split.
- License notes per family live in the catalog rows (`quant_note` /
  `license_note`): the MultiViewRecon/Pi3 lines are Apache-2.0, the MoGe-2 /
  MoGe-3 weights are CC-BY-NC-SA 4.0 and the VGGT, Pi4 and DUSt3R lineages
  carry upstream non-commercial terms — verify before commercial use.
