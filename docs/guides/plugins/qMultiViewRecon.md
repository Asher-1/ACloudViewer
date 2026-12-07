# qMultiViewRecon — Multi-View Reconstruction

<p align="center">
  <img src="https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qMultiViewRecon/images/courtyard_reconstruction.png" width="49%" alt="MultiViewRecon courtyard reconstruction">
  <img src="https://raw.githubusercontent.com/Asher-1/ACloudViewer/main/plugins/core/Standard/qMultiViewRecon/images/relief_reconstruction.png" width="49%" alt="MultiViewRecon relief reconstruction">
</p>

Universal feed-forward metric 3D reconstruction from multi-view image sets,
powered by the in-tree ggml port (`core/AICore/src/tasks/multi_view_recon/`,
upstream map-anything-ggml `cpp_ggml`). One monolithic libAICore task serves
**seven model architectures**, routed by the GGUF `general.architecture` key;
each variant page offers its published quantizations (F16 and Q8_0 for
every variant, plus Q5_K or Q6_K where the family publishes one — 25 files
mirroring the HF repo file list; Q8_0 marked *recommended*).

| Variant (tab order) | Architecture key | Camera outputs | Notes |
|---|---|---|---|
| VGGT-Omega 1B 512 *(first tab, accuracy pick)* | `vggt_omega` | pose_enc 9 (absT + quat + FoV) | best pointmap/depth/pose accuracy |
| VGGT-Omega 1B 416 (reproduce) | `vggt_omega` | pose_enc 9 | paper-reproduction 416 px checkpoint |
| VGGT-Omega 1B 256 (text) | `vggt_omega` | pose_enc 9 + text embedding | language-aligned head |
| MapAnything | `mapanything` | c2w 4x4 + mask + metric scale | metric scale & poses pick |
| Pi4 | `pi4` | c2w 4x4 + metric scale (pre-folded) + dense motion tracking | patch 16, 512 px; official Pi4 Space video workflow; sigmoid-probability confidence (CC-BY-NC) |
| Pi3X | `pi3x` | c2w 4x4 | balanced paper-pinned alternative |
| Pi3 | `pi3` | c2w 4x4 | camera-frame depth convention |
| VGGT-1B | `vggt` | pose_enc 9 + view0-frame points | original VGGT point head |
| DUSt3R | `dust3r` | none (pairwise view1 frame) | throughput / small devices |

## Requirements

- Built with `-DAICore_ENABLED=ON -DPLUGIN_STANDARD_QMULTIVIEWRECON=ON`
- Model GGUFs auto-download through the shared downloader with pinned
  SHA-256 verification into the shared model cache
- Test scenes: 13 official ETH3D benchmark zips
  (224 MB – 1.6 GB) fetched once via **Use test data** and cached under
  `~/cloudViewer_data/extract/multi_view_recon_test_data/<scene>/`
  (a cache filled under the pre-rename `map_anything_test_data` group
  directory keeps resolving, so the rename never re-downloads a scene)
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
2. Add 2–16 views (add files / import from DB / preview); all pages share
   the multi-view input block, the Run/Cancel row, the *Use test data*
   controls, the progress bar and the log.
3. **Use test data** fills the multi-view input list from a cached ETH3D
   scene (capped at 64 views). The scene combo follows the active page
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
  depth rasters to DB* to opt back in. When a raster folder is ticked,
  ImageVis occlusion culling keeps only the topmost fully covering opaque
  slice render-visible, so a stack of same-size depth maps costs one layer
  per frame instead of one reslice/overdraw pass per image.
- Placing the result in an external world (geodetic, site survey, benchmark
  GT) needs external correspondences, the same as COLMAP's `model_aligner`
  (≥ 3 known camera centers, Sim3) — the dialog reads the benchmark
  `scene_meta.json` or your own camera positions in the `model_aligner`
  text format.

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
