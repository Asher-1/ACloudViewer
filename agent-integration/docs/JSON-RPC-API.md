# ACloudViewer JSON-RPC API Reference

The `qJSonRPCPlugin` exposes a JSON-RPC 2.0 API over WebSocket on port 6001
(`ACV_RPC_PORT` overrides it).

## Connection

```
ws://127.0.0.1:6001
```

The server listens on loopback only and refuses handshakes carrying an
`Origin` header (browsers); see the plugin README. Methods that run a child
process (`aicore.batch`, `process.*`, `colmap.*`, `yolo.track`,
`sam3d.generate`, `multiviewrecon.reconstruct`) answer when the child ends,
bounded by `timeout_ms` in (0, 86400000]; meanwhile the server keeps serving
other requests, including concurrent children. Malformed JSON is answered
with `-32700` and a request without `method`/`jsonrpc` with `-32600`, both
with `"id": null` when no id could be read; batch arrays are not supported.

RPC operations are **transient with respect to user preferences**: every
request and every deferred child-process completion runs under an
`ecvRpcSettingsGuard` that snapshots all application `QSettings` domains
(including the `PythonRuntime` / `PythonRuntime.Settings` / `PythonRuntime.Editor`
domains), suppresses `ecvSettingManager` / browse-directory writes, and
restores any preference keys changed by the triggered code. ACloudViewer
child processes spawned by RPC (`process.run_cli`, `aicore.batch`,
`multiviewrecon.reconstruct`, ...) inherit `ACLOUDVIEWER_RPC_CHILD=1` and
redirect every `QSettings` domain to a throwaway INI directory, so they
cannot write the user's preferences either. An RPC request that closes the
main window keeps a shutdown guard alive through plugin stop and window/dialog
destruction, so shutdown-time writes are rolled back as well. RPC-configured dialogs
(`MultiViewRecon` LoopMap, `LingbotMap`, LoopStudio auto-save) restore the
persisted panel state when the task finishes; the LoopStudio auto-save
injection suppresses only the two `loopmap/autoSave*` keys so unrelated user
edits still persist normally. RPC is therefore safe to use for tests and
automation without overwriting saved GUI preferences; it is not a way to
change persistent settings (use the GUI or an explicit settings reset action
instead).

## Protocol

All requests must follow JSON-RPC 2.0:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "method_name",
  "params": { ... }
}
```

Responses:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": { ... }
}
```

Or on error:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "error": {
    "code": -32602,
    "message": "Missing parameter",
    "data": { "param": "filename", "hint": "Provide the absolute path to the file" }
  }
}
```

The `data` field provides structured diagnostic context (entity IDs, parameter
names, hints) to help callers understand and recover from errors.

## Methods

### ping

Health check.

**Params:** none
**Returns:** `"pong"`

---

### open

Load a file into the scene.

**Params:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `filename` | string | yes | Absolute path to file |
| `silent` | bool | no | Suppress load dialogs |
| `filter` | string | no | File filter name |
| `transformation` | array[16] | no | 4x4 column-major transform |

**Returns:** Entity info JSON with id, name, type, point_count, children, etc.

---

### export

Export entity to file.

**Params:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `entity_id` | int | yes | Entity unique ID |
| `filename` | string | yes | Output file path |
| `filter` | string | no | File filter name |

---

### scene.list

List all entities in the database tree.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `recursive` | bool | true | Include children recursively |

**Returns:** Array of entity objects.

---

### scene.info

Get detailed information about an entity.

**Params:** `{entity_id: int}`

**Returns:** Entity object with bbox, point_count, has_normals, has_colors,
scalar_field_count, children, etc.

---

### scene.remove

Remove an entity from the database tree.

**Params:** `{entity_id: int}`

---

### scene.setVisible

Toggle entity visibility.

**Params:** `{entity_id: int, visible: bool}`

---

### scene.select

Select one or more entities.

**Params:** `{entity_ids: array[int]}`

---

### clear

Remove all entities from the scene.

**Params:** none

---

### entity.rename

Rename an entity.

**Params:** `{entity_id: int, name: string}`

---

### entity.setColor

Set entity temporary display color.

**Params:** `{entity_id: int, r: int, g: int, b: int}` (0-255 per channel)

---

### cloud.computeNormals

Estimate normals for a point cloud.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Point cloud entity ID |
| `radius` | double | 0.0 | Search radius (0 = auto) |

**Returns:** `{entity_id, has_normals, point_count}`

---

### cloud.subsample

Subsample a point cloud.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Point cloud entity ID |
| `method` | string | "spatial" | "spatial" or "random" |
| `step` | double | 0.05 | Spatial step size |
| `count` | int | 10000 | Target count (random mode) |

**Returns:** New entity info JSON (subsampled cloud is added to DB).

---

### cloud.crop

Crop a point cloud by axis-aligned bounding box.

**Params:** `{entity_id: int, min_x, min_y, min_z, max_x, max_y, max_z: double}`

**Returns:** New entity info JSON (cropped cloud is added to DB).

---

### cloud.getScalarFields

List all scalar fields on a point cloud.

**Params:** `{entity_id: int}`

**Returns:** Array of `{index, name, min, max, mean}`.

---

### cloud.paintUniform

Paint all points in a cloud with a uniform color.

**Params:** `{entity_id: int, r: int, g: int, b: int}` (0-255 per channel)

---

### cloud.paintByHeight

Colorize a point cloud by height gradient.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Cloud entity ID |
| `axis` | string | `"Z"` | Height axis (`"X"`, `"Y"`, or `"Z"`) |

---

### cloud.paintByScalarField

Colorize a point cloud by a scalar field.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Cloud entity ID |
| `field_name` | string | — | SF name (alternative to `field_index`) |
| `field_index` | int | — | SF index (0-based, alternative to `field_name`) |

---

### mesh.simplify

Simplify a triangle mesh (reduce triangle count).

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Mesh entity ID |
| `method` | string | `"quadric"` | `"quadric"` (Quadric Edge Collapse) or `"vertex_clustering"` |
| `target_triangles` | int | `10000` | Target triangle count (used by `quadric`) |
| `voxel_size` | float | `0.05` | Voxel size (used by `vertex_clustering`) |

---

### mesh.smooth

Smooth a triangle mesh.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Mesh entity ID |
| `method` | string | `"laplacian"` | `"laplacian"`, `"taubin"`, or `"simple"` |
| `iterations` | int | `5` | Number of smoothing iterations |
| `lambda` | float | `0.5` | Smoothing factor (Laplacian) |
| `mu` | float | `-0.53` | Shrinkage correction factor (Taubin only) |

---

### mesh.subdivide

Subdivide a triangle mesh.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Mesh entity ID |
| `method` | string | `"midpoint"` | `"midpoint"` or `"loop"` |
| `iterations` | int | `1` | Number of subdivision iterations |

---

### mesh.samplePoints

Sample points from a mesh surface.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Mesh entity ID |
| `method` | string | `"uniform"` | `"uniform"` or `"poisson_disk"` |
| `count` | int | `100000` | Number of points to sample |

**Returns:** New point cloud entity info.

---

### view.setOrientation

Set camera view orientation.

**Params:** `{orientation: "top"|"bottom"|"front"|"back"|"left"|"right"|"iso1"|"iso2"}`

---

### view.zoomFit

Zoom to fit all entities or a specific entity.

**Params:** `{entity_id?: int}`

---

### view.refresh

Force a display redraw.

---

### view.setPerspective

Toggle perspective projection mode.

**Params:** `{mode: "object"|"viewer"}`

---

### view.setPointSize

Adjust point display size.

**Params:** `{action: "increase"|"decrease"}`

---

### view.screenshot

Capture the active viewport to an image file.

**Params:** `{filename: string}`

**Returns:** `{filename, width, height}`

---

### view.getCamera

Get current camera parameters.

**Returns:** `{view_matrix[16], fov_deg, perspective, object_centered, near_clipping, far_clipping}`

---

### transform.apply

Apply a 4x4 transformation matrix to an entity.

**Params:** `{entity_id: int, matrix: array[16]}`

Matrix is in column-major order (OpenGL convention).

---

### file.convert

Load a file in one format and save it in another.

**Params:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `input` | string | yes | Input file path |
| `output` | string | yes | Output file path (extension determines format) |
| `input_filter` | string | no | Force input file filter name |
| `output_filter` | string | no | Force output file filter name |

**Returns:** `{input, output, status}`

**Example:**

```json
{
  "jsonrpc": "2.0", "id": 1,
  "method": "file.convert",
  "params": {"input": "/data/cloud.ply", "output": "/data/cloud.pcd"}
}
```

---

### colmap.reconstruct

Launch COLMAP automatic reconstructor as a subprocess. Performs feature extraction,
matching, sparse reconstruction, dense reconstruction, and meshing.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `image_path` | string | required | Path to input images directory |
| `workspace_path` | string | required | Path to workspace directory |
| `quality` | string | `"HIGH"` | `LOW`, `MEDIUM`, `HIGH`, or `EXTREME` |
| `data_type` | string | `"INDIVIDUAL"` | `INDIVIDUAL`, `VIDEO`, or `INTERNET` |
| `mesher` | string | `"POISSON"` | `POISSON` or `DELAUNAY` |
| `camera_model` | string | `""` | Camera model: `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `OPENCV_FISHEYE`, `FULL_OPENCV`, `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE`, `THIN_PRISM_FISHEYE` (empty = auto-detect) |
| `single_camera` | bool | `false` | All images share the same camera intrinsics |
| `use_gpu` | bool | `true` | Enable GPU acceleration |
| `colmap_binary` | string | `"colmap"` | Path to COLMAP binary |
| `timeout_ms` | int | `7200000` | Timeout in milliseconds (2 hours default) |

**Returns:** `{workspace, image_path, quality, status, ?fused_ply}`

**Example:**

```json
{
  "jsonrpc": "2.0", "id": 1,
  "method": "colmap.reconstruct",
  "params": {
    "image_path": "/data/images/",
    "workspace_path": "/data/workspace/",
    "quality": "HIGH",
    "use_gpu": true
  }
}
```

---

### cloud.setActiveSf

Set the active scalar field on a point cloud.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Point cloud entity ID |
| `field_index` | int | -1 | Scalar field index (use -1 with `field_name`) |
| `field_name` | string | `""` | Scalar field name (ignored if `field_index >= 0`) |

**Returns:** `{entity_id, active_sf_index, active_sf_name}`

---

### cloud.removeSf

Remove a specific scalar field from a point cloud.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Point cloud entity ID |
| `field_index` | int | -1 | Scalar field index to remove |
| `field_name` | string | `""` | Scalar field name (if index = -1) |

**Returns:** `{entity_id, removed_index, remaining_count}`

---

### cloud.removeAllSfs

Remove all scalar fields from a point cloud.

**Params:** `{entity_id: int}`

**Returns:** `{entity_id, removed_count}`

---

### cloud.renameSf

Rename a scalar field.

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Point cloud entity ID |
| `new_name` | string | required | New scalar field name |
| `field_index` | int | -1 | Scalar field index to rename |
| `field_name` | string | `""` | Current scalar field name (if index = -1) |

**Returns:** `{entity_id, field_index, old_name, new_name}`

---

### cloud.filterSf

Filter (keep) points where the active scalar field is within a value range.

**Params:**
| Name | Type | Description |
|------|------|-------------|
| `entity_id` | int | Point cloud entity ID |
| `min` | double | Minimum SF value (inclusive) |
| `max` | double | Maximum SF value (inclusive) |

**Returns:** New entity info (filtered cloud added to DB).

---

### cloud.coordToSF

Create a scalar field from point coordinate components (X, Y, or Z).

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `entity_id` | int | required | Point cloud entity ID |
| `dimension` | string | `"z"` | `"x"`, `"y"`, or `"z"` |

**Returns:** `{entity_id, dimension, sf_count}`

---

### cloud.removeRgb

Remove RGB color data from a point cloud.

**Params:** `{entity_id: int}`

**Returns:** `{entity_id}`

---

### cloud.removeNormals

Remove normals from a point cloud.

**Params:** `{entity_id: int}`

**Returns:** `{entity_id}`

---

### cloud.invertNormals

Flip the direction of all normals on a point cloud.

**Params:** `{entity_id: int}`

**Returns:** `{entity_id, point_count}`

---

### cloud.merge

Group multiple point clouds together.

**Params:** `{entity_ids: array[int]}`

**Returns:** `{merged_count, group_id, group_name}`

---

### mesh.extractVertices

Extract mesh vertices as a new point cloud entity.

**Params:** `{entity_id: int}`

**Returns:** New point cloud entity info.

---

### mesh.flipTriangles

Flip the winding order of all triangles in a mesh (reverses face normals).

**Params:** `{entity_id: int}`

**Returns:** `{entity_id, triangle_count}`

---

### mesh.volume

Compute the enclosed volume of a closed mesh.

**Params:** `{entity_id: int}`

**Returns:** `{entity_id, volume}`

---

### mesh.merge

Group multiple meshes together.

**Params:** `{entity_ids: array[int]}`

**Returns:** `{merged_count, group_id, group_name}`

---

**Notes:**
- Creates/updates an "Illuminance (PCV)" scalar field on the target entity
- Uses VTK off-screen rendering with parallel projection for depth sampling
- Automatically sets the SF as current display and applies a color scale
- Available only when `qJSonRPCPlugin` is built with `HAS_PCV_PLUGIN` defined

---

### colmap.run

Execute any COLMAP subcommand as a subprocess. Supports all 44+ COLMAP
subcommands (e.g. `feature_extractor`, `exhaustive_matcher`, `mapper`,
`image_undistorter`, `patch_match_stereo`, `stereo_fusion`,
`poisson_mesher`, `model_converter`, `bundle_adjuster`, etc.).

**Params:**
| Name | Type | Default | Description |
|------|------|---------|-------------|
| `command` | string | required | COLMAP subcommand name |
| `args` | array[string] | `[]` | Positional arguments |
| `kwargs` | object | `{}` | Named arguments (`--key value` pairs) |
| `colmap_binary` | string | `"colmap"` | Path to COLMAP binary |
| `timeout_ms` | int | `600000` | Timeout in ms (10 min default) |

**Returns:** `{command, exit_code, stdout, stderr}`

**Example:**

```json
{
  "jsonrpc": "2.0", "id": 1,
  "method": "colmap.run",
  "params": {
    "command": "feature_extractor",
    "kwargs": {
      "database_path": "/data/db.db",
      "image_path": "/data/images/"
    }
  }
}
```

---

### cloud.density

Compute local density for a point cloud.

**Params:** `{entity_id, radius}`

### cloud.curvature

Compute surface curvature (Gaussian, mean, or normal-change).

**Params:** `{entity_id, type, radius}`

### cloud.roughness

Compute surface roughness (distance to local best-fit plane).

**Params:** `{entity_id, radius}`

### cloud.geometricFeature

Compute geometric features (linearity, planarity, sphericity, etc.).

**Params:** `{entity_id, type, kernel_size}`

### cloud.approxDensity

Compute approximate density (number of neighbors, surface, volume).

**Params:** `{entity_id, density_type}`

### cloud.colorBanding

Apply color banding along a coordinate axis.

**Params:** `{entity_id, axis, frequency}`

### cloud.sorFilter

Statistical outlier removal.

**Params:** `{entity_id, knn, sigma}`

### cloud.extractConnectedComponents

Extract connected components from a point cloud.

**Params:** `{entity_id, min_points, octree_level}`

### cloud.bestFitPlane

Compute best-fit plane and optionally make it horizontal.

**Params:** `{entity_id, make_horiz}`

### cloud.delaunay

Delaunay 2.5D triangulation (creates a mesh from a cloud).

**Params:** `{entity_id}`

### cloud.sfArithmetic

Scalar field unary arithmetic (SQRT, ABS, LOG, EXP, etc.).

**Params:** `{entity_id, sf_index, operation}`

### cloud.sfOperation

Binary scalar field operation with a constant value.

**Params:** `{entity_id, sf_index, operation, value}`

### cloud.sfGradient

Compute scalar field gradient magnitude.

**Params:** `{entity_id, ?sf_index, ?radius}`

### cloud.sfConvertToRGB

Convert the active scalar field to RGB colors.

**Params:** `{entity_id, sf_index}`

### cloud.octreeNormals

Compute normals using octree-based local surface estimation.

**Params:** `{entity_id, radius}`

### cloud.orientNormalsMST

Orient normals consistently using Minimum Spanning Tree.

**Params:** `{entity_id, knn}`

### cloud.clearNormals

Remove all normal data from a point cloud.

**Params:** `{entity_id}`

### cloud.normalsToSFs

Export normal components (Nx, Ny, Nz) to scalar fields.

**Params:** `{entity_id}`

### cloud.normalsToDip

Convert normals to dip/dip-direction scalar fields.

**Params:** `{entity_id}`

### aicore.batch

Run one whitelisted AICore plugin batch command in an isolated headless child.
The child uses the same native command as `cli-anything-acloudviewer ai run`;
models, preprocessing, inference, and export remain owned by AICore/the plugin.

**Params:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| `command` | string | yes | Stable native command such as `OCR_RECOGNIZE` |
| `options` | object | yes | Uppercase command options; scalar arrays repeat a key |
| `result_json` | string | no | Manifest path; a temporary path is created when omitted |
| `timeout_ms` | int | no | Child timeout, maximum 86,400,000 ms |

`HELP: true` is encoded as the valueless native `HELP` token. The returned
object contains `command`, `exit_code`, `result_json`, `manifest`, `stdout`,
and `stderr`. The manifest/schema identifier is
`acloudviewer.aicore.batch/1`. Arbitrary commands are rejected; use the
headless CLI/MCP `run_plugin_command` passthrough for ordinary plugins.

Example:

```json
{
  "jsonrpc": "2.0",
  "id": 40,
  "method": "aicore.batch",
  "params": {
    "command": "OCR_RECOGNIZE",
    "options": {"HELP": true}
  }
}
```

### process.run_cli

Run any CLI processing command via the binary subprocess.

**Params:** `{input_path, output_path, args[], ?timeout_ms}`

### process.csf

Cloth Simulation Filter for ground/non-ground classification.

**Params:** `{input_path, output_path, ?scene, ?cloth_resolution, ?max_iterations, ?class_threshold, ?export_ground, ?export_offground}`

### process.m3c2

M3C2 multiscale cloud-to-cloud distance computation.

**Params:** `{cloud1_path, cloud2_path, params_file, output_path}`

### process.ransac

RANSAC shape detection (planes, spheres, cylinders, etc.).

**Params:** `{input_path, output_path, ?epsilon, ?bitmap_epsilon, ?support_points, ?max_normal_dev, ?probability, ?primitives[]}`

### sam3d.generate

Batch SAM 3D Objects image-to-3D via a headless `-SILENT -SAM3D_GENERATE`
child process (same offscreen pattern as `yolo.track` / `process.run_cli`).
One child process loads the model set once and runs the full AICore sam3d
pipeline over N input images, exporting one Gaussian PLY per image plus a
RESULT_JSON manifest (also embedded in the RPC response).

**Params:** `{images[], ?masks[], output_dir, ?device: auto|cpu|cuda|vulkan, ?dtype: f16|q8_0|q4_k, ?steps, ?seed, ?mesh: 0|1, ?rmbg: 0|1, ?moge_cache: 0|1, ?threads, ?models_dir, ?result_json, ?timeout_ms}`

- `images[]`: absolute input image paths; the object mask is either embedded
  as the alpha channel or supplied as an ordered `masks[]` companion
  (GRAY8/alpha mask, `mask > 0` keeps the pixel).
- `dtype` selects the quantized model set (`q4_k` default; see the qSAM3D
  plugin README for VRAM figures).
- `moge_cache` default 0: the MoGe point-map cache is disabled for
  bit-for-bit parity with the acceptance probe / upstream reference; set 1
  to reuse cached point maps for repeat runs (tiny numeric drift).
- `timeout_ms` default 3600000 (sam3d is a multi-minute diffusion pipeline).

**Returns:** `{exit_code, stdout, stderr, result_json, elapsed_ms, items[], ok_count, failed_count, backend}` where each item is
`{image, mask, ply, gaussians, mesh_vertices, mesh_triangles, e2e_ms, status}`.

**Example:**

```json
{"jsonrpc": "2.0", "id": 1, "method": "sam3d.generate",
 "params": {"images": ["/data/sacre_coeur1.jpg"],
            "output_dir": "/tmp/sam3d_out", "dtype": "q4_k", "steps": 25,
            "seed": 42, "device": "cuda"}}
```

### multiviewrecon.reconstruct

Multi-view or monocular metric 3D reconstruction (MultiViewRecon family:
VGGT-Omega / VGGT / Pi3 / Pi3X / Pi4 / MapAnything / DUSt3R / MoGe-2 / MoGe-3 /
LoopMap; upstream reference <https://github.com/Asher-1/MultiViewRecon> plus
loopmap-ggml) via a headless
`-SILENT -MULTI_VIEW_RECONSTRUCT` child process (same offscreen pattern
as `sam3d.generate`). One child process loads the model once and runs the
AICore multi_view_recon pipeline over the required input images (exactly 1 for
the monocular MoGe-2/MoGe-3 models, exactly 2 for pair-wise DUSt3R, >= 2 for
the other multi-view families), exporting the merged world-frame colored
point cloud (binary PLY) plus a RESULT_JSON manifest
(also embedded in the RPC response). When the scene carries benchmark GT
(`<scene>/images/` beside `<scene>/scene_meta.json`, or `gt_meta`), the child
also evaluates the result against GT and prints the aligned evaluation table
on stdout (captured in the response `stdout`); the structured values are in
RESULT_JSON and the response under `accuracy_metrics` (`depth`, `pose`,
`intrinsics`, `cloud`, `ray`, `mask`, `normal`, `tracking`, plus
`loop_passes` for LoopMap; JSON values are unitless ratios/fractions or
normalized scene units as printed in the console table's `[unit]` tags and
`Units:` legend). Without GT the
child prints `No benchmark GT detected for current scene; accuracy evaluation
skipped.`. Batch inference on GPU-less machines:
pass `?device=cpu`. Chunking is the shared GUI/headless driver: up to
`max_frames_per_pass` views run as one forward; larger sets stream
overlap-2 windows aligned by a dense Sim3. When the device cannot hold a
pass (AICore `run_images` returns -3 before running), the driver halves the
pass size and re-plans; `frames_per_pass` and `memory_downshifts` in the
manifest record what actually ran.

**Params:** `{images[>=1] | video, output_dir, ?model: path|catalog filename (default vggt-omega-1b-512-q8_0), ?device: auto|cpu|cuda|vulkan, ?image_size, ?resize_mode: balanced|max_size|max_size_nocrop|square|strict|stretch|crop_resize (LoopMap defaults to strict; crop_resize is the official ETH3D benchmark preprocessing), ?out_size: [height, width] or "H W" | "HxW" (MoGe-2/MoGe-3 head-output resize; default patch-aligned input grid; official model uses the original image size), ?out_height, ?out_width, ?video: video file instead of images[] (mutually exclusive; LoopMap demo), ?video_fps: VIDEO Reconstruction target frames/s (default 1.0), ?video_every: VIDEO Reconstruction every N-th frame (exclusive with video_fps; upstream loopmap-infer --video-every), ?loop_max_steps (LoopMap, default 32; official AdaptiveStopping default, panel 1..64), ?loop_cutoff (LoopMap latent-token RMSE cutoff, default 0.2), ?loop_patience (default 1), ?loop_decode_steps: [k, ...] or "k,k" (extra decoded passes besides K_stop when loop_decode_all is false), ?loop_decode_all: bool (default true, upstream 'Decode all passes': every executed pass 1..K_stop, adaptive stopping still ends the loop at K_stop <= loop_max_steps; takes precedence over loop_decode_steps; set false to keep only K_stop plus loop_decode_steps; in SLAM mode one keyframes_K_stop.npz / keyframes_K<k>.npz per decoded pass is written), ?loop_mode: reconstruction|slam (LoopMap keyframe SLAM; default reconstruction), ?loop_slam_fps: image sequence rate Hz / VIDEO override (default unset/0 matching demo_slam --fps: image sequences use frame indices and videos keep the PTS/video-fps/frame-index timeline with stream_hz = video fps or the PTS-derived rate; a positive value sets the image rate and overrides VIDEO timestamps), ?loop_slam_max_keyframes (default 0 = no limit, matching upstream demo_slam --max-keyframes; the Gradio GUI panel defaults 200), ?loop_slam_token_budget (default 1147968; 0 = no limit), ?loop_slam_keyframe_hz (nominal maximum keyframes/s, default 0 = off), ?loop_slam_min_keyframe_hz (nominal minimum keyframes/s, default 0 = off; may override the caps), ?loop_slam_stride (explicit stride overriding the budget/rate rules; default 0 = auto), ?max_points (LoopMap SLAM: cap for keyframes.ply/scene.glb points, default 2000000; 0 = empty), ?no_scene (LoopMap SLAM: skip keyframes.ply/scene.glb), ?loop_f32_accuracy (default 1 exact F32 profile; 0 fast F16), ?loop_accelerate: auto|balanced|sparse|low_vram|off (default auto = balanced on GPU, off on CPU; explicit presets also run natively on CPU), ?loop_accelerate_backend: auto|triton|pytorch (default auto; auto/pytorch resolve to the native ggml path, triton only CUDA/Vulkan), ?loop_memory_mode: auto|off|on|offload|low_vram (LoopMap unified memory_efficient preset, default auto = GPU 65536-token chunks, offload above 1,000,000 patches, W8A16; CPU off), ?loop_memory_preset (alias of loop_memory_mode), ?loop_quantize_weights: bool (W8A16 INT8 trunk; unset follows the memory preset), ?loop_accelerate_budget, ?loop_accelerate_dense_token_threshold, ?loop_accelerate_min_sampled_keys, ?loop_accelerate_warm_start_kmeans, ?loop_accelerate_seed, ?loop_memory_efficient (legacy override), ?loop_chunk_tokens (override; unset follows the preset), ?loop_host_offload_above_patches (legacy threshold override), ?loop_retained_outputs: auto|dense|camera|none (default auto), ?loop_num_gpus (LoopMap sequence-parallel rank/device count, default 1; > 1 splits views across that many visible GPUs of the selected family or reuses an explicit indexed device/cpu for protocol validation; requires loop_memory_mode != off), ?min_conf, ?max_frames_per_pass, ?threads, ?cloud_ply, ?per_view, ?raw_output_dir, ?stage_dump_dir, ?gt_meta, ?ref_images_path: COLMAP model_aligner text "<image_name> X Y Z" per line, ?ref_is_gps: 0|1 (required with ref_images_path), ?result_json, ?timeout_ms}`

- `images[]`: absolute input image paths (the child decodes them through
  Qt and feeds borrowed `aicore_image_view`s). `video`: absolute video file
  path to start a LoopMap run from a video instead of `images[]` (mutually
  exclusive).
  Reconstruction schedules it at `video_fps` (default 1, upstream
  `round(source_fps / max(video_fps, 1e-3))`; source fps defaults to 30) or
  `video_every`; `loop_mode: "slam"` keeps every source frame in the
  sequence (upstream `demo_slam`/`demo_gradio`).
- `loop_mode` / `loop_slam_fps` / `loop_slam_max_keyframes` /
  `loop_slam_token_budget` / `loop_slam_keyframe_hz` /
  `loop_slam_min_keyframe_hz` / `loop_slam_stride` mirror upstream
  `loopmap.slam.keyframe_stride` and the Gradio SLAM panel: LoopMap runs on
  uniformly strided keyframes (last frame included) and every other frame's
  camera (slerp rotation, linear translation and intrinsics) is interpolated
  on the sequence timeline. Headless video timelines follow upstream
  `demo_slam`: explicit `loop_slam_fps` (like `demo_slam --fps`), then
  presentation times (`video_pts`), then the video fps (`video_fps`), else
  frame indices; when a video reports presentation times but no frame rate,
  `stream_hz` is derived from the PTS span `(N-1)/(t_last-t_first)`. Image
  sequences use the explicit rate (`image_fps`), else frame indices; both
  use `loop_slam_max_keyframes` 0 as no limit (the GUI follows Gradio's
  `stream_fps` 20 Hz fallback and 200-keyframe default). `loop_slam_stride > 0`
  overrides the budget/rate rules (`demo_slam --stride`). The child writes
  `trajectory.npz`, `trajectory_tum.txt`, `keyframes_K_stop.npz`,
  `keyframes_K<k>.npz` for each decoded pass, and (unless `no_scene`)
  `keyframes.ply`, `scene.glb` and `summary.json` into `output_dir` (the
  manifest reports `trajectory_npz`, `trajectory_tum`, a `loop_slam` object
  with `stride`, `num_frames`, `stream_hz`, `resolution_hw`,
  `patches_per_frame`, `keyframes`, `num_keyframes`, `timestamp_source`,
  `trajectory_step`, `stop_step`, `keyframe_selection`, `max_points`,
  `no_scene`, `keyframes_npz`, and (unless `no_scene`) `keyframes_ply`,
  `scene_glb` and `summary_json`), and a `video` object with `path`, `mode`,
  `source_fps`,
  `sampled_views`/`every`/`fps` or `keyframes`). `keyframes_K*.npz` uses the
  upstream `demo_slam` member layout (`images`, `frames`, `keyframes`,
  `camera_to_world`, `intrinsics`, `depth`, `points`,
  `refinement_steps`); `trajectory.npz` stores float64 poses/intrinsics and
  `summary.json` follows the upstream `demo_slam` summary schema
  (`load_seconds` = keyframe decode + preprocessing, `loop_seconds` = model
  loop + interpolation; model load is the manifest's `model_load_ms`). `max_points` caps `keyframes.ply`/`scene.glb` display
  points; `no_scene` skips those two files.
- `out_size` / `out_height` + `out_width`: MoGe-2/MoGe-3 only. Resamples the
  raw MoGe heads to `height x width` (upstream `vggt-cli --out-size H W`);
  the focal/shift solve, dense outputs and intrinsics use that grid. The
  official MoGe models resize to the original image size; omit it to keep
  the patch-aligned preprocessing grid (matching the upstream C ABI
  default). `out_height` and `out_width` must be given together as a
  positive pair (or both 0); partial pairs and values conflicting with
  `out_size` are rejected with `-32602`. Other architectures ignore these
  keys. The response manifest reports the effective `height` / `width` and
  requested `out_height` / `out_width`.
- `resize_mode` / `min_conf` default to the catalog entry of the model
  (`square` + normalized 0.5 for `vggt-1b`; `strict` for LoopMap; unknown
  modes fail the load). LoopMap also accepts `stretch` (upstream
  `load_images`: long-side grid from the first image, patch-multiple sides;
  `strict` additionally rejects >1% aspect mismatches) and `crop_resize`
  (official MapAnything `crop_resize_if_necessary`: Lanczos cover-resize when
  downscaling, then centered crop to the grid).
- `loop_max_steps` / `loop_cutoff` / `loop_patience` / `loop_decode_steps` /
  `loop_f32_accuracy` configure LoopMap's adaptive refinement loop (upstream
  demo panel defaults 8 / 0.2 / 1 — Gradio slider 1..64; the upstream C ABI
  AdaptiveStopping default is 32 — and exact F32 accuracy; cutoff 0 runs
  the fixed max-step budget; the `K_stop` pass is the primary result,
  `loop_decode_steps` decodes extra passes and `raw_output_dir` exports them
  as `pass<K>.{pose_enc,c2w,intrinsics,depth,points}.bin`).
  `loop_accelerate` selects the unified accelerate preset
  (`auto|balanced|sparse|low_vram|off`; default `auto` = balanced on GPU, off
  on CPU; explicit presets also run natively on CPU), `loop_accelerate_backend`
  selects `auto|triton|pytorch` (default `auto`; `auto`/`pytorch` resolve to
  the native ggml path, `triton` only on CUDA/Vulkan) and `loop_memory_mode`
  (alias `loop_memory_preset`) selects the
  unified memory_efficient preset (`auto|off|on|offload|low_vram`; default
  `auto`: GPU 65536-token chunks, host offload above 1,000,000 patches and
  W8A16, Metal unified memory disables host offload, CPU off) and stays one
  joint forward over all views (the upstream
  chunked schedule keeps global attention internally; the shared driver only
  applies its sliding windows when `max_frames_per_pass` is set explicitly
  below the dataset size). `loop_quantize_weights` overrides W8A16
  (unset follows the memory preset), `loop_accelerate_budget`/
  `loop_accelerate_dense_token_threshold`/`loop_accelerate_min_sampled_keys`/
  `loop_accelerate_warm_start_kmeans`/`loop_accelerate_seed` override the
  resolved accelerated fields, `loop_memory_efficient` and
  `loop_host_offload_above_patches` remain legacy overrides, and
  `loop_chunk_tokens` (unset = follow the preset) and
  `loop_retained_outputs` (auto|dense|camera|none; default auto) and
  `loop_num_gpus` (LoopMap sequence-parallel rank/device count, default 1;
  > 1 splits the views across that many visible GPUs of the selected family
  (`auto`/`cuda`/`vulkan` allocate `family:0..P-1`) or reuses an explicit
  indexed device (e.g. `device: "cuda:0"`) / `cpu` for single-device protocol
  validation; fewer views than ranks fall back to rank 0; requires
  `loop_memory_mode != "off"`) tune the
  chunked schedule. Other
  architectures ignore these keys. The response `loop` object reports
  `{stop_step, stopped, executed_steps, passes, signals, pass_steps,
  pass_timing_steps, pass_ms, timing_ms}` where `pass_ms` is the per-pass
  wall-clock time in execution order and `timing_ms` carries the upstream
  `build_graphs`/`encode`/`refine_total`/`decode_total`/`inference_total`
  breakdown; the manifest also reports the resolved `loop_accelerate_preset`,
  `loop_accelerate_backend`, `loop_accelerate_backend_resolved`,
  `loop_memory_preset`, `loop_accelerated`, `loop_quantize_weights`,
  `loop_retained_outputs`, `loop_chunk_tokens`, `loop_num_gpus`,
  `loop_host_offload_above_patches`, and the staged weight account
  `loop_weights_buffer_bytes`/`loop_w8a16_resident_bytes`/
  `loop_w8a16_f16_bytes`/`loop_device_free_bytes`/`loop_device_total_bytes`.
- `model` may be a GGUF path or a published catalog filename
  (https://huggingface.co/Asher-1/multi_view_recon); missing checkpoints
  must be pre-downloaded through the qMultiViewRecon dialog (headless runs
  never trigger downloads).
- `min_conf`: per-architecture official rule (percentile per view for
  mapanything, sigmoid for the pi3 family raw logits, floor max(2, p20) +
  normalized (c-1)/c for the 1+exp families, binary mask filtering or the
  confidence-less none rule for MoGe-2/MoGe-3 and LoopMap).

**Returns:** `{exit_code, stdout, stderr, result_json, elapsed_ms, architecture, points, views, e2e_ms, ply, frames_per_pass, loop?, loop_decode_all?, loop_mode?, loop_slam?, video?, trajectory_npz?, trajectory_tum?, accuracy_metrics?}`. `accuracy_metrics` is present when GT was discovered/configured and contains `{architecture, protocol, matched_views, gt_frames, gt_scale_factor, pred_scale_factor, depth, pose, intrinsics, cloud, ray, mask, normal, tracking, loop_passes?}` (unavailable metric values are `null`).

**Example:**

```json
{"jsonrpc": "2.0", "id": 1, "method": "multiviewrecon.reconstruct",
 "params": {"images": ["/data/sacre_coeur1.jpg", "/data/sacre_coeur2.jpg"],
            "output_dir": "/tmp/multi_view_recon_out", "device": "cuda"}}
```

Monocular MoGe-2/MoGe-3 with original-image output size (one image):

```json
{"jsonrpc": "2.0", "id": 2, "method": "multiviewrecon.reconstruct",
 "params": {"images": ["/data/photo.jpg"],
            "output_dir": "/tmp/moge_out",
            "model": "moge3-q8_0.gguf", "device": "cuda",
            "out_size": [731, 1024]}}
```

LoopMap with explicit adaptive-stopping controls (the catalog `strict`
preprocessing, max steps 32 and `loop_decode_all` on are the defaults;
setting `loop_decode_all` false makes `loop_decode_steps` select the extra
passes):

```json
{"jsonrpc": "2.0", "id": 3, "method": "multiviewrecon.reconstruct",
 "params": {"images": ["/data/a.jpg", "/data/b.jpg"],
            "output_dir": "/tmp/loopmap_out",
            "model": "loopmap-q8_0.gguf", "device": "cuda",
            "loop_max_steps": 16, "loop_cutoff": 0.2,
            "loop_patience": 1, "loop_decode_all": false,
            "loop_decode_steps": [4, 8],
            "loop_f32_accuracy": 1}}
```

LoopMap video SLAM (upstream `demo_slam` semantics; writes
`trajectory.npz` and `trajectory_tum.txt`):

```json
{"jsonrpc": "2.0", "id": 4, "method": "multiviewrecon.reconstruct",
 "params": {"video": "/data/walk.mp4",
            "output_dir": "/tmp/loopmap_slam_out",
            "model": "loopmap-q8_0.gguf", "device": "cuda",
            "loop_mode": "slam", "loop_slam_fps": 20,
            "loop_slam_token_budget": 1147968,
            "loop_slam_max_keyframes": 200, "loop_slam_keyframe_hz": 2,
            "loop_decode_all": true}}
```

### LoopMap Studio GUI RPC (`qt invoke`)

The running GUI's LoopMap controls are driven through
`cli-anything-acloudviewer --json --mode gui qt invoke --class-contains ...`:

- `MultiViewReconDialog::rpcRunLoopMap(config)` accepts the LoopMap panel
  config including `autoSave` (bool, default false) and `autoSaveDir` (folder
  path). With auto-save enabled the completed run (and every Continue) writes
  the headless run-folder artifact set (`trajectory.npz`,
  `trajectory_tum.txt`, `keyframes_K_stop.npz`, `keyframes_K<k>.npz`,
  `keyframes.ply`, `scene.glb`, `summary.json`) into the folder using atomic
  `.tmp` -> rename writes; with auto-save off nothing is written
  automatically. `rpcReportState()` includes `autoSave` and `autoSaveDir`.
- `MultiViewReconLoopStudio::rpcContinueLoop(morePasses)` runs the upstream
  Continue the loop path: incremental continuations of <= 8 passes reuse the
  cached GPU-resident AICore `LoopMapState`
  (`run_images_state`/`loop_state_save`/`loop_state_load`/`resume_state`) and
  cached context, skipping encode + executed refinement passes; a missing or
  mismatched state cache (validated by model SHA-256, input digest,
  resolution and schedule metadata) rebuilds the state from retained
  `loopImages` or falls back to a full rerun from retained images without
  re-decoding disk inputs. New passes are appended to the existing DB pass
  folder (old `MultiViewReconPass_K<k>` nodes stay, only new nodes are added),
  `K_stop` is relabelled to the highest merged pass step and Studio playback
  state is preserved.
- `MultiViewReconLoopStudio::rpcSetAutoSave({enabled, dir})` (or a JSON
  object / folder path string) toggles the Dialog *Auto-save run folder*
  controls at runtime, updates the current settings, and saves the current
  result when enabled with a valid folder. `rpcExportCurrentAll(dir)` writes
  every available format for the selected pass into `dir`.
- `rpcConfirmOverwrite()` / `rpcCancelOverwrite()` resolve the non-blocking
  overwrite banner shown before Continue when an in-memory result has
  neither been exported nor covered by an enabled auto-save with a valid
  folder (first run never prompts; a new Run never blocks on export — it logs
  a reminder and starts immediately, keeping the previous result in the DB
  tree disabled).
  `rpcReportState()` adds `exported`,
  `autoSaveEnabled`, `autoSaveDir`, `autoSaved`, `overwritePromptVisible`,
  `overwritePromptReason`, `loopStateSaved`, `loopStateReused`,
  `continueMode`, `loopMaxSteps` and `loopExecutedSteps`.

### methods.list

List all available RPC methods with descriptions. The method list is
dynamically generated from the internal method registry.

**Returns:** Array of `{method, description}`.

## Error Codes

| Code | Meaning |
|------|---------|
| -32600 | Invalid Request |
| -32601 | Method not found |
| -32602 | Invalid params |
| -32603 | Application not ready |
| 1 | File load failed |
| 2 | Entity not found |
| 3 | Export failed |
| 4 | Not a point cloud |
| 5 | Processing failed |
| 6 | No active window |
| 7 | Screenshot save failed |
| 8 | Not a mesh |
| 9 | Scalar field not found |
| 10 | COLMAP subprocess failed |

All error responses include a `data` field with structured context:

```json
{
  "error": {
    "code": 2,
    "message": "Entity not found",
    "data": { "entity_id": 42, "hint": "Use scene.list to verify entity IDs" }
  }
}
```

## Method Registry

The plugin uses a dynamic method registry (`registerMethods()`) that
associates each method name with a description and handler function. The
`methods.list` RPC call returns the full registry, enabling runtime
discovery of all available methods by agents and tools.

## Logging

All RPC requests and responses are logged to both the terminal and the GUI
console:

- **Request log**: Method name, parameter names with type tags, and values
- **Response log**: Status (OK / ERROR), elapsed time in milliseconds,
  result summary or error details with structured data
