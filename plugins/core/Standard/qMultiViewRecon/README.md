# qMultiViewRecon — Multi-View Reconstruction

Universal feed-forward metric 3D reconstruction from multi-view image sets or
single-image monocular depth, powered by the in-tree ggml port
(`core/AICore/src/tasks/multi_view_recon/`, aligned with the upstream
[MultiViewRecon](https://github.com/Asher-1/MultiViewRecon) reference). One
monolithic libAICore task serves **nine model architectures**, routed by the
GGUF `general.architecture` key:

| Variant (tab order) | Architecture key | Camera outputs | Notes |
|---|---|---|---|
| VGGT-Omega 1B 512 *(first tab, accuracy pick)* | `vggt_omega` | pose_enc 9 (absT + quat + FoV) | best pointmap/depth/pose accuracy |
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

Each variant page offers its published quantizations (F16 and Q8_0 for
every variant, plus Q5_K or Q6_K where the family publishes one — 29 files
total; Q8_0 marked *recommended*) plus a custom-GGUF path. MoGe-2/MoGe-3
are monocular: the shared input list can hold the whole scene/image set
(up to 64 views) so any frame can be selected, and *Run* feeds only the
selected image to the model. DUSt3R requires exactly 2 images; the other
families accept multi-view sets. The catalog
mirrors the HF repo file list exactly: no row points at an unpublished file.
Pi4 and VGGT-1B stop at Q8_0 by upstream decision: their Q6_K / Q5_K tiers
were measured and retired (Pi4's gates failed 0/3 — metric-scale and
tracking errors above bound — and the files never got smaller than Q8_0,
whose non-Linear parameters stay F32 in every tier; upstream
`benchmarks/charts/fleet/fleet_summary.md`). The pi4 checkpoint combo
carries this note as a tooltip.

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

All 13 *Use test data* zips ship `<scene>/scene_meta.json` beside
`<scene>/images/` (checked against every release zip's central directory;
each zip is SHA-256 pinned in `aicore/asset_digests.h`), so the benchmark
anchor works on any machine that downloads them. Inputs without the file are
not an error: they keep the official model frame.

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
(29 checkpoints, SHA-256 pinned in `aicore/asset_digests.h`, catalog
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
  `Asher-1/multi_view_recon` URL (all 29 rows resolve at the pinned revision);
  the pinned SHA-256 still gates the finalized file.
- **Test-data group directory**: the 13 ETH3D scene bundles and the Pi4 archive
  land in `extract/multi_view_recon_test_data/`, which `ecvTestDataRepository`
  resolves directly. The release tag was renamed server-side and GitHub does
  not redirect a renamed tag, so only the canonical download URLs serve the
  scenes.
- **Stale DB entities**: results staged by the pre-rename plugin are no longer
  recognized by stale-result cleanup; only `MultiViewRecon_*` /
  `MultiViewReconDepth_*` names are.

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
- Catalog re-counted against the live repository: 29 rows over 11 variants
  (2-3 published quantizations each, including the MoGe-2/MoGe-3 additions at
  the pinned revision). The header previously described 8 variants / 36 rows,
  which matched neither the array nor the upstream publication.

The headless keyword is `-MULTI_VIEW_RECONSTRUCT` and the JSON-RPC method is
`multiviewrecon.reconstruct`. The C ABI symbols are
`aicore_multi_view_recon_*`, and `aicore_multi_view_recon_abi_version()`
returns 3.

## Outputs

- **Merged world-frame point cloud** (RGB colored, added to the DB tree,
  `MultiViewRecon_<model>_<device>`): composed per architecture from the typed
  inference results — world/common-frame points when the model publishes
  them, local points lifted by the c2w pose (pi3 family), depth unprojected
  through the pose_enc FoV intrinsics (vggt family), or the metric
  camera-frame local points filtered by the binary mask (moge2/moge3).
  MoGe-2/MoGe-3 also publish pixel intrinsics (and MoGe-3 per-pixel normals)
  through the typed result. After the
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

Staging keeps the merged static cloud as the visible reconstruction; the
*Frames* / *Tracks* folders ship **unchecked** (same birth contract as the
raster folders: the folder alone carries the disabled state, children stay
enabled, ticking it reveals the subtree). Playback keeps painting the dock
preview via visibility, so the 3D subtree renders only on the user's
explicit tick. The studio mirrors the official viewer controls:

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
  every vertex at the full 0.8 opacity.

The head is a stage-chunked port of upstream `build_graph_t1` (one shared
gallocr scratch, 8-frame chunks). Gate: `tests/check_pi4_tracking_upstream.py`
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
   `pose_enc` FoV pair) keep it. Every other family gets a robust
   least-squares `fx` / `fy` fitted on its own camera-frame points with the
   principal point at the dense-grid centre; a view whose camera frame is not
   pinhole-consistent (median reprojection residual > 2 px) refuses the whole
   stage rather than pull every pose with a wrong focal.
2. **Tracks.** A grid of pixels is sampled per view (top confidences only,
   architecture-agnostic percentile) and projected into every other view; a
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
reported as skipped — a gate failure, never a silent pass.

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
within 1.0, `scale` \|d\| 0.003).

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
