# CLI Quick Reference

Fast lookup for all `cli-anything-acloudviewer` commands.

Command groups in `cli-anything-acloudviewer --help` are labeled **`[GUI]`** or **`[Headless]`** so you can see which backend each group expects.

## Global Options

```bash
cli-anything-acloudviewer [OPTIONS] COMMAND [ARGS...]

Options:
  --json              # Output JSON format
  --mode MODE         # auto|headless|gui (default: auto)
  -v, --verbose       # Increase verbosity
  -vv                 # Debug level logging
  --help              # Show help message
```

## Core Commands

### Info & Formats

```bash
cli-anything-acloudviewer info              # Show binary info, version, device
cli-anything-acloudviewer formats           # List all supported formats
cli-anything-acloudviewer version           # Show CLI version
```

### File Conversion

```bash
# Single file
cli-anything-acloudviewer convert input.ply output.pcd

# Batch directory
cli-anything-acloudviewer batch-convert ./scans/ ./out/ --format .ply

# Filter by extension
cli-anything-acloudviewer batch-convert ./scans/ ./out/ -f .ply --filter-ext .las .laz
```

### AICore Batch Inference

```bash
# Stable task registry; no model is loaded
cli-anything-acloudviewer --json ai list

# Query options from the installed plugin (the binary is the source of truth)
cli-anything-acloudviewer --json --mode headless ai schema sam3

# Repeat --image and --option for batch inputs and list-valued options
cli-anything-acloudviewer --json --mode headless ai run sam3 \
  --image frame-1.jpg --image frame-2.jpg --out-dir ./sam3-out \
  --option MODE=pcs --option TEXT=person --option DEVICE=cpu

# Ordinary/third-party plugin passthrough; --arg preserves legacy argv order
cli-anything-acloudviewer --mode headless plugin run ANIMATION \
  --arg=-FPS --arg=24 --arg=-TOTAL_FRAMES --arg=10
```

`ai run` accepts common shortcuts (`--image`, `--input-dir`, `--input-list`,
`--out-dir`, `--model`, `--device`, `--threads`, `--download`) and arbitrary
typed `KEY=VALUE` pairs through repeated `--option`. A shortcut is valid only
when `ai schema TASK` lists the same uppercase key (for example `yolo-track`
takes `--option VIDEO=...`, not `--image`); native parsers reject unknown
keys. JSON literals preserve booleans, numbers, and arrays. The current-source 25
registered tasks cover RMBG, DeepLSD, RF-DETR, YOLO prediction/tracking, DA3,
FaceDetect, GKD, OCR, SAM3, LightGlue, FreeSplatter, TRELLIS, LingbotMap,
AnyLabeling, LLM/VLM generation, MultiViewRecon, SAM3D, and OpenPCDet, plus
QuerySplat, VLX-Seek, WeVisOne-VL perception, RAM/RAM++ tagging, and
RelateAnything scene relations.

`llm` maps to the separate `LLM_GENERATE` command in qAnyLabeling, not an
`ANYLABEL_INFER TASK`. Query `ai schema llm` to check that the chosen binary
ships it. Text-only requests need `PROMPT` and `OUT_DIR` but no `IMAGE`;
`SYSTEM`, `MAX_TOKENS` and `TEMPERATURE` are optional. Image requests process
one image at a time with one context and use the public catalog's recommended
projector when `MMPROJ` is unset. A text-only model rejects images; explicit
empty image directories/lists do not silently turn into text requests.
The batch manifest exports text, finish reason, token counts and valid task
timings. Catalog assets are SHA-256/size checked; `DOWNLOAD` remains opt-in.

### Generic UI Drivers & Plugin Replay Automation (GUI)

```bash
# Discover every triggerable QAction (plugins, menus, toolbars), then open one
cli-anything-acloudviewer --json ui list-actions
cli-anything-acloudviewer ui trigger-action "LingBot-Map Reconstruction"

# Qt reflection on any Q_INVOKABLE/slot (parameters take JSON scalars)
cli-anything-acloudviewer --json qt invoke --method rpcStartReplay \
  --class-contains LingbotMapDialog

# View probes (agent tests)
cli-anything-acloudviewer --json view list
cli-anything-acloudviewer --json view pick-entity 400 300
cli-anything-acloudviewer --json view pick-point 400 300
cli-anything-acloudviewer --json view select-region 100 100 500 500

# qLingbotMap regression loop (dialog must be open first; every command
# drives the SAME signal chains the dialog buttons emit)
cli-anything-acloudviewer lingbotmap run-test-scene "Loop"   # select scene + real Run click
cli-anything-acloudviewer lingbotmap replay start            # start / pause / stop / seek --frame N
cli-anything-acloudviewer lingbotmap display --show-cameras --stride 3 --cam-size 260
cli-anything-acloudviewer --json view screenshot replay.png
```

`lingbotmap display` is an ABSOLUTE five-value commit (the same values a
manual slider release sends); pass all five for a deterministic state.
`replay seek` is refused while playing (official viewer semantics).

---

## Processing Commands

All processing commands follow this pattern:
```bash
cli-anything-acloudviewer process <operation> input.ply [input2.ply] -o output.ply [OPTIONS]
```

Headless **`process`** exposes 55+ subcommands: core geometry and analysis operations, plus plugin-backed commands (`pcv`, `csf`, `ransac`, `m3c2`, `canupo`, `facets`, `hough-normals`, `poisson-recon`, `cork-boolean`, `voxfall`, `3dmasc`, `treeiso`, `compass-*`, `sra`, etc.). See [Plugin Processing Commands](#plugin-processing-commands) below.

### Basic Operations

| Command | Description | Key Options |
|---------|-------------|-------------|
| `subsample` | Downsample point cloud | `--method` SPATIAL\|RANDOM\|OCTREE, `--voxel-size` (float) |
| `normals` | Compute normals (k-NN) | `--radius` (float, 0=auto) |
| `crop` | Axis-aligned bbox crop (headless) | `--min-x` … `--max-z` (six values; see below) |
| `sor` | Statistical outlier removal | `--knn` (int), `--sigma` (float) |

**Crop**: Use **`process crop`** in headless mode with **`--min-x/--min-y/--min-z` and `--max-x/--max-y/--max-z`** (six separate bounds). In GUI mode, **`cloud crop <entity_id>`** takes the same min/max semantics (not the old erroneous `min_x:max_x:min_y:max_y` ordering).

### Distance Computation

| Command | Description | Key Options |
|---------|-------------|-------------|
| `c2c-dist` | Cloud-to-cloud distance | `--max-distance` (float) |
| `c2m-dist` | Cloud-to-mesh distance | `--max-distance` (float) |
| `closest-point-set` | Find closest points | Second cloud as reference |

### Geometric Features

| Command | Description | Key Options |
|---------|-------------|-------------|
| `density` | Local point density | `--radius` (float) |
| `approx-density` | Approximate density | `--type` (optional) |
| `curvature` | Surface curvature | `--type` MEAN\|GAUSS, `--radius` (float) |
| `roughness` | Surface roughness | `--radius` (float) |

**See also**: `process feature` in Advanced Processing section for multi-scale geometric features.

### Advanced Processing

| Command | Description | Key Options |
|---------|-------------|-------------|
| `extract-cc` | Extract connected components | `--min-points` (int), `--octree-level` (int) |
| `feature` | Compute geometric features | `--type` SURFACE_VARIATION\|PLANARITY\|..., `--kernel-size` (float) |
| `approx-density` | Approximate density | `--type` (optional) |
| `moment` | Compute 1st order moment | `--kernel-size` (float) |
| `best-fit-plane` | Fit plane to points | `--make-horiz`, `--keep-loaded` |
| `rasterize` | Convert to 2.5D grid | `--grid-step` (float), `--proj` MIN\|MAX\|AVG |
| `stat-test` | Statistical outlier test | `--distribution` GAUSS\|WEIBULL, `--p-value` (float) |
| `cross-section` | Extract cross-section | `--polyline` (file, optional) |

### Mesh Operations (Headless)

| Command | Description | Key Options |
|---------|-------------|-------------|
| `delaunay` | Delaunay triangulation | `--max-edge-length` (float, 0=auto) |
| `sample-mesh` | Sample points from mesh | `--points` (int, point count) |
| `mesh-volume` | Compute mesh volume | (optional `--output-file` for result) |
| `extract-vertices` | Mesh → point cloud vertices | `-o` |
| `flip-triangles` | Reverse triangle winding | `-o` |
| `merge-meshes` | Combine multiple meshes | 2+ inputs, `-o` |

**Note**: mesh-simplify, mesh-smooth, mesh-subdivide require GUI mode (see `mesh` group below).

### Color Operations

| Command | Description | Key Options |
|---------|-------------|-------------|
| `color-banding` | Rainbow bands by axis | `--axis` X\|Y\|Z, `--frequency` (float) |
| `remove-rgb` | Remove all colors | `-o` |

**GUI mode only**: `cloud paint-uniform`, `cloud paint-by-height`, `cloud paint-by-scalar-field` (require entity_id)

### Registration

| Command | Description | Key Options |
|---------|-------------|-------------|
| `icp` | ICP registration | source, target inputs |
| `match-centers` | Translate to align centers | source, target inputs |

### Utility

| Command | Description | Key Options |
|---------|-------------|-------------|
| `merge-clouds` | Merge multiple clouds | 2+ inputs, `-o` |
| `match-centers` | Align bounding box centers | 2+ inputs, `-o` |
| `closest-point-set` | Find closest points | 2+ inputs, `-o` |
| `drop-global-shift` | Remove coordinate offset | `-o` |
| `remove-scan-grids` | Clean scan artifacts | `-o` |
| `remove-rgb` | Remove colors | `-o` |

### Plugin Processing Commands

These invoke ACloudViewer C++ plugins via the headless binary (`-SILENT` and native flags such as `-PCV`, `-FACETS`, `-HOUGH_NORMALS`, `-POISSON_RECON`).

```bash
# PCV (ambient occlusion)
cli-anything-acloudviewer process pcv input.ply -o output.ply --n-rays 256 --resolution 1024

# CSF ground filtering
cli-anything-acloudviewer process csf input.ply -o output.ply --scenes RELIEF --cloth-resolution 2.0
cli-anything-acloudviewer process csf input.ply -o output.ply --scenes SLOPE --proc-slope --export-ground

# RANSAC shape detection
cli-anything-acloudviewer process ransac input.ply -o output.ply --epsilon 0.005 --support-points 500
cli-anything-acloudviewer process ransac input.ply -o output.ply --primitives PLANE --primitives SPHERE --primitives CYLINDER

# M3C2 cloud comparison
cli-anything-acloudviewer process m3c2 cloud1.ply cloud2.ply -o dist.ply --params-file m3c2_params.txt
cli-anything-acloudviewer process m3c2 cloud1.ply cloud2.ply -o dist.ply --params-file m3c2_params.txt --core-points core.ply

# CANUPO classification
cli-anything-acloudviewer process canupo input.ply -o classified.ply --classifier model.prm
cli-anything-acloudviewer process canupo input.ply -o classified.ply --classifier model.prm --use-confidence 0.5

# Facet extraction
cli-anything-acloudviewer process facets input.ply -o output.ply --algo KD_TREE --error-max 0.2 --classify

# Hough-based normals
cli-anything-acloudviewer process hough-normals input.ply -o output.ply --k 100 --t 1000

# Poisson reconstruction
cli-anything-acloudviewer process poisson-recon input.ply -o output.ply --depth 8 --boundary NEUMANN

# Cork mesh boolean (union, intersect, diff, sym_diff)
cli-anything-acloudviewer process cork-boolean mesh1.ply mesh2.ply -o result.ply --operation UNION
cli-anything-acloudviewer process cork-boolean mesh1.ply mesh2.ply -o diff.ply --operation DIFF --swap

# VoxFall rockfall / change detection
cli-anything-acloudviewer process voxfall ref_mesh.ply comp_mesh.ply -o changes.ply --voxel-size 0.05 --azimuth 45 --loss-gain

# Compass — Export measurements
cli-anything-acloudviewer process compass-export project.bin -o compass_data --format csv
cli-anything-acloudviewer process compass-export project.bin -o compass_data.xml --format xml

# Compass — Import foliations / lineations from scalar fields
cli-anything-acloudviewer process compass-import-fol input.ply --dip-sf Dip --dipdir-sf DipDir --plane-size 2.0
cli-anything-acloudviewer process compass-import-lin input.ply --trend-sf Trend --plunge-sf Plunge --length 2.0

# Compass — Refit planes & P21 intensity
cli-anything-acloudviewer process compass-refit project.bin
cli-anything-acloudviewer process compass-p21 input.ply --radius 10.0 --subsample 25 -o p21_output.ply

# SRA — Surface of revolution radial distance
cli-anything-acloudviewer process sra input.ply -o output.ply --profile profile.txt --axis Z

# TreeIso — Individual tree isolation
cli-anything-acloudviewer process treeiso input.ply -o output.ply

# FBX settings
cli-anything-acloudviewer process fbx-settings

# Bundler / SfM import
cli-anything-acloudviewer process bundler-import reconstruction.out --image-dir ./images/
```

### PCL Processing Commands

These require the qPCL plugin (`PLUGIN_STANDARD_QPCL=ON`).

```bash
# PCL statistical outlier removal
cli-anything-acloudviewer process pcl-sor input.ply -o filtered.ply --mean-k 50 --std-dev 1.0

# PCL normal estimation
cli-anything-acloudviewer process pcl-normal-estimation input.ply -o normals.ply --radius 0.1

# MLS surface smoothing
cli-anything-acloudviewer process pcl-mls input.ply -o smoothed.ply --search-radius 0.05

# Euclidean cluster extraction
cli-anything-acloudviewer process pcl-euclidean-cluster input.ply -o clusters.ply --tolerance 0.02 --min-size 100

# SAC segmentation (fit planes, spheres, etc.)
cli-anything-acloudviewer process pcl-sac-segmentation input.ply -o segmented.ply --model PLANE --threshold 0.01

# Region growing segmentation
cli-anything-acloudviewer process pcl-region-growing input.ply -o regions.ply --min-cluster 50 --num-neighbors 30

# Marching cubes reconstruction
cli-anything-acloudviewer process pcl-marching-cubes input.ply -o mesh.ply

# Greedy projection triangulation
cli-anything-acloudviewer process pcl-greedy-triangulation input.ply -o mesh.ply --search-radius 0.1

# PCL Poisson reconstruction
cli-anything-acloudviewer process pcl-poisson-recon input.ply -o mesh.ply --depth 8

# Convex hull
cli-anything-acloudviewer process pcl-convex-hull input.ply -o hull.ply

# Difference of normals (DoN) segmentation
cli-anything-acloudviewer process pcl-don-segmentation input.ply -o segments.ply --small-scale 0.5 --large-scale 2.0

# Min-cut segmentation
cli-anything-acloudviewer process pcl-mincut-segmentation input.ply -o segments.ply

# Fast global registration
cli-anything-acloudviewer process pcl-fast-global-registration source.ply target.ply -o aligned.ply

# SIFT keypoint extraction
cli-anything-acloudviewer process pcl-extract-sift input.ply -o keypoints.ply

# Projection filter (project onto model)
cli-anything-acloudviewer process pcl-projection-filter input.ply -o projected.ply --model PLANE

# General filters (passthrough, voxel grid)
cli-anything-acloudviewer process pcl-general-filters input.ply -o filtered.ply --filter PASS --field z --min 0 --max 10
cli-anything-acloudviewer process pcl-general-filters input.ply -o voxel.ply --filter VOXEL --leaf-size 0.05

# Template alignment
cli-anything-acloudviewer process pcl-template-alignment source.ply target.ply -o aligned.ply

# Correspondence matching
cli-anything-acloudviewer process pcl-correspondence-matching source.ply target.ply -o matched.ply
```

---

## Scalar Field Commands

Pattern: `cli-anything-acloudviewer sf <operation> input.ply [OPTIONS]`

### Creation & Conversion

| Command | Description | Key Options |
|---------|-------------|-------------|
| `coord-to-sf` | Coordinate → SF | `-o`, `--dimension` X\|Y\|Z |
| `convert-to-rgb` | Active SF → RGB | `-o` (uses active SF) |

### Arithmetic

| Command | Description | Key Options |
|---------|-------------|-------------|
| `arithmetic` | Unary operations | `-o`, `--sf-index`, `--operation` SQRT\|ABS\|INV\|EXP\|LOG\|LOG10 |
| `operation` | Binary op with constant | `-o`, `--sf-index`, `--operation` ADD\|SUB\|MULTIPLY\|DIVIDE, `--value` (float) |

### Analysis

| Command | Description | Key Options |
|---------|-------------|-------------|
| `gradient` | Compute SF gradient | `-o`, `--euclidean` (flag, uses active SF) |
| `filter` | Filter by SF range | `-o`, `--min`, `--max` (uses active SF) |

### Visualization

| Command | Description | Key Options |
|---------|-------------|-------------|
| `color-scale` | Apply color scale file | `-o`, `--scale-file` (XML path, uses active SF) |

### Management

| Command | Description | Key Options |
|---------|-------------|-------------|
| `set-active` | Set active SF | `-o`, `--sf-index` (int or name) |
| `rename` | Rename SF | `-o`, `--old` (index/name), `--new` (name) |
| `remove` | Remove SF | `-o`, `--sf-index` (int or name) |
| `remove-all` | Remove all SFs | `-o` |

---

## Normal Commands

Pattern: `cli-anything-acloudviewer normals <operation> input.ply [OPTIONS]`

| Command | Description | Key Options |
|---------|-------------|-------------|
| `octree` | Compute with octree | `-o`, `--radius` AUTO\|float, `--model` LS\|TRI\|QUADRIC |
| `orient-mst` | Orient consistently (MST) | `-o`, `--knn` (int, default 6) |
| `invert` | Flip directions | `-o` |
| `clear` | Remove all normals | `-o` |
| `to-dip` | Convert to dip/direction | `-o` (geology, creates Dip & Dip direction SFs) |
| `to-sfs` | Export as Nx, Ny, Nz SFs | `-o` (3 scalar fields for X/Y/Z components) |

**Note**: `process normals` also available for standard k-NN method.

---

## Reconstruction Commands

### Automatic (One Command)

```bash
cli-anything-acloudviewer reconstruct auto images/ -w workspace/ [OPTIONS]

Options:
  --quality low|medium|high|extreme
  --camera-model SIMPLE_RADIAL|PINHOLE|OPENCV|OPENCV_FISHEYE|...
  --no-dense                    # Skip dense reconstruction
  --use-gpu                     # Enable GPU acceleration
```

### Fine-Grained Pipeline Steps

```bash
cli-anything-acloudviewer reconstruct extract-features images/ --database db.db
cli-anything-acloudviewer reconstruct match db.db --method sequential
cli-anything-acloudviewer reconstruct sparse db.db images/ -o sparse/
cli-anything-acloudviewer reconstruct bundle-adjust sparse/ -o sparse_ba/
cli-anything-acloudviewer reconstruct undistort images/ --input-path sparse/ -o undistorted/
cli-anything-acloudviewer reconstruct dense-stereo undistorted/
cli-anything-acloudviewer reconstruct fuse undistorted/ -o fused.ply      # colored dense cloud
cli-anything-acloudviewer reconstruct poisson fused.ply -o meshed-poisson.ply
cli-anything-acloudviewer reconstruct delaunay-mesh undistorted/ -o meshed-delaunay.ply
cli-anything-acloudviewer reconstruct texture-mesh undistorted/ -o textured/ [--mesh-path mesh.ply]
cli-anything-acloudviewer reconstruct triangulate sparse/ -o sparse_tri/   # known poses -> points
cli-anything-acloudviewer reconstruct filter-points sparse/ -o sparse_filtered/
cli-anything-acloudviewer reconstruct register-images --database db.db sparse/ -o sparse_reg/
cli-anything-acloudviewer reconstruct advancing-front undistorted/ -o meshed-af.ply
cli-anything-acloudviewer reconstruct convert-model sparse/ -o model.ply --output-type PLY
cli-anything-acloudviewer reconstruct analyze-model sparse/
cli-anything-acloudviewer reconstruct crop-model sparse/ -o cropped/ --boundary "min-x,y,z max-x,y,z"
cli-anything-acloudviewer reconstruct transform-model sparse/ -o transformed/ --transform t.txt
cli-anything-acloudviewer reconstruct color-extract --image-path images/ sparse/ -o sparse_colored/
cli-anything-acloudviewer reconstruct create-database new.db
cli-anything-acloudviewer reconstruct hierarchical-sparse --database db.db --image-path images/ -o sparse/
```

### Feed-Forward Multi-View Reconstruction (qMultiViewRecon, no GUI)

Headless MultiViewRecon-family reconstruction (VGGT-Omega / VGGT / Pi3 / Pi3X /
MapAnything / Pi4 / DUSt3R / MoGe-2 / MoGe-3 / LoopMap; upstream reference
<https://github.com/Asher-1/MultiViewRecon> plus loopmap-ggml) — one child process, one model
load, exactly 1 image for the monocular MoGe-2/MoGe-3 models, exactly 2 for
pair-wise DUSt3R, and >= 2 for the other multi-view families (single forward
up to `MAX_FRAMES_PER_PASS`, default 64; larger sets stream
Sim3-aligned overlap-2 chunks through the same driver as the GUI, and a pass
the device cannot hold is halved automatically — `frames_per_pass` in the
RESULT_JSON records what ran), merged world-frame colored PLY + RESULT_JSON. `RAW_OUTPUT_DIR` exports the
unfiltered inference tensors and camera-to-world matrices for upstream parity;
`GT_META` supplies benchmark camera centers so metric-frame alignment and the
2 cm voxel stage use valid units (the frame of the upstream reference
e2e PLYs; the GUI applies it automatically for `<scene>/images` inputs next
to `<scene>/scene_meta.json`, headless only when `GT_META` is given).
Independent of anchoring, GT accuracy evaluation runs automatically when the
input images sit under `<scene>/images/` beside `<scene>/scene_meta.json` (or
`GT_META` points to a WAI scene): the command prints the aligned evaluation
table (LoopMap per-decoded-pass evolution rows included), adds
`accuracy_metrics` to RESULT_JSON (groups `depth`, `pose`, `intrinsics`,
`cloud`, `ray`, `mask`, `normal`, `tracking`, plus `loop_passes` for
LoopMap), and prints `No benchmark GT detected for
current scene; accuracy evaluation skipped.` when no GT is present.
`REF_IMAGES_PATH` + `REF_IS_GPS` place your own images in a real-world frame
from known camera positions, in the COLMAP `model_aligner --ref_images_path`
text format (`<image_name> X Y Z` per line, >= 3 images not on one line;
`REF_IS_GPS 1` reads WGS84 lat/lon/alt into local ENU metres about the first
line, `0` keeps cartesian X Y Z; large coordinates make the PLY xyz double). Batch-friendly on GPU-less machines via
`DEVICE CPU`. Other AI plugin commands are indexed in
[COMMAND-MAPPING.md](COMMAND-MAPPING.md).

```bash
ACloudViewer -SILENT -NO_TIMESTAMP -MULTI_VIEW_RECONSTRUCT \
    IMAGE img1.jpg [IMAGE img2.jpg] \        # MoGe needs 1, DUSt3R 2, others >= 2
    OUT_DIR /tmp/map_out \                   # output directory
    MODEL vggt-omega-1b-512-q8_0.gguf \      # path OR published catalog name
    DEVICE cuda \                            # auto|cpu|cuda|vulkan
    IMAGE_SIZE 512 RESIZE_MODE balanced \    # balanced|max_size|square|strict|stretch|crop_resize (default: catalog)
    OUT_SIZE 731 1024 \                      # MoGe-2/MoGe-3 only: head output H W
    LOOP_MAX_STEPS 32 \                      # LoopMap only: max refinement passes (official default 32)
    LOOP_CUTOFF 0.2 LOOP_PATIENCE 1 \        # LoopMap only: adaptive stopping rule
    LOOP_DECODE_STEPS 4,8 \                  # LoopMap only: extra decoded passes
    LOOP_F32_ACCURACY 1 \                    # LoopMap only: 1 exact F32, 0 fast F16
    NUM_GPUS 1 \                             # LoopMap only: sequence-parallel ranks/GPUs (upstream --num-gpus; >1 needs that many visible GPUs or an explicit indexed device/CPU)
    ACCELERATE auto \                        # LoopMap: auto|balanced|sparse|low_vram|off
    ACCELERATE_BACKEND auto \                # LoopMap: auto|triton|pytorch (native ggml; triton CUDA/Vulkan only)
    MEMORY_MODE auto \                       # LoopMap: auto|off|on|offload|low_vram (default auto = GPU chunks + W8A16)
    QUANTIZE_WEIGHTS 1 \                     # optional W8A16 override (unset follows the memory preset)
    RETAINED_OUTPUTS auto \                  # auto|dense|camera|none (auto = dense on endpoint/decode passes)
    # CHUNK_TOKENS / HOST_OFFLOAD_ABOVE_PATCHES are optional overrides; legacy MEMORY_EFFICIENT remains accepted
    MAX_FRAMES_PER_PASS 64 \                 # views per forward (>= 2)
    BA 1 \                                  # optional COLMAP bundle adjustment
    MIN_CONF 0.5 \                           # default: catalog entry
    RAW_OUTPUT_DIR raw \                     # pose/depth/conf/c2w parity data
    STAGE_DUMP_DIR stages \                  # debug build: intermediate tensors
    GT_META /data/courtyard/scene_meta.json \ # optional metric benchmark anchor
    CLOUD_PLY cloud.ply RESULT_JSON result.json
```

For your own images replace `GT_META` with, e.g.,
`REF_IMAGES_PATH /data/site/cameras.txt REF_IS_GPS 1` (the two options are
exclusive).

MoGe-2/MoGe-3 are monocular (exactly one `IMAGE`). `OUT_SIZE H W` resamples
the MoGe heads to that grid (upstream `vggt-cli --out-size H W`); the official
model uses the original image dimensions, while omitting it keeps the
patch-aligned preprocessing grid (the upstream C ABI default). The same
option is available as `OUT_HEIGHT H` + `OUT_WIDTH W` (both positive, or
both 0); `RAW_OUTPUT_DIR` then
contains `depth.bin` / `local_points.bin` / `mask.bin` / `intrinsics.bin` /
`scale.bin` (+ `normal.bin` for MoGe-3) sized to that output grid. Through
`cli-anything-acloudviewer`:

```bash
cli-anything-acloudviewer --json --mode headless ai run multi-view-recon \
  --image photo.jpg --out-dir ./moge-out --model moge3-q8_0.gguf \
  --option OUT_SIZE=731 --option OUT_SIZE=1024 \
  --option RAW_OUTPUT_DIR=raw
```

Headless runs do NOT trigger model downloads — pre-fetch through the GUI or
place the GGUF in `~/cloudViewer_data/extract/multi_view_recon_models/`.

LoopMap runs the upstream adaptive refinement loop (encode once, repeat the
refinement passes until the latent-token RMSE stays below `LOOP_CUTOFF` for
`LOOP_PATIENCE` consecutive transitions, at most `LOOP_MAX_STEPS`
(default 32, the official `AdaptiveStopping` default; panel slider 1..64); the
`K_stop` pass is the primary result and `LOOP_DECODE_STEPS` keeps extra
decoded passes, exported as
`pass<K>.{pose_enc,c2w,intrinsics,depth,points}.bin` under
`RAW_OUTPUT_DIR`). `LOOP_F32_ACCURACY` (default 1) selects the upstream exact
F32 profile; `ACCELERATE` selects the unified accelerate preset
(`auto|balanced|sparse|low_vram|off`, default `auto` = balanced on GPU, off on
CPU; explicit presets also run natively on CPU); `ACCELERATE_BACKEND` selects
`auto|triton|pytorch` (default `auto`; `auto`/`pytorch` resolve to the native
ggml path, `triton` only on CUDA/Vulkan); `MEMORY_MODE` (also accepted as
`MEMORY_PRESET`) selects the unified memory_efficient preset
(`auto|off|on|offload|low_vram`, default `auto`: GPU 65536-token chunks, host
offload above 1,000,000 patches and W8A16, Metal unified memory disables host
offload, CPU off); `QUANTIZE_WEIGHTS` overrides W8A16 (`-1` auto / `0` / `1`), and
`ACCELERATE_BUDGET`/`ACCELERATE_DENSE_TOKEN_THRESHOLD`/
`ACCELERATE_MIN_SAMPLED_KEYS`/`ACCELERATE_WARM_START_KMEANS`/
`ACCELERATE_SEED` override the resolved accelerated fields.
`MEMORY_EFFICIENT` and `HOST_OFFLOAD_ABOVE_PATCHES` remain legacy overrides.
`CHUNK_TOKENS` (unset = follow the preset) and `RETAINED_OUTPUTS`
(auto|dense|camera|none, default auto) tune the chunked schedule; the
memory-efficient schedules stay one joint forward over all
views by default (no shared-driver sliding windows unless
`MAX_FRAMES_PER_PASS` is set explicitly). `NUM_GPUS` (alias `LOOP_NUM_GPUS`) wires the upstream sequence-parallel schedule: > 1 splits the views across that many visible GPUs of the selected family (`auto`/`cuda`/`vulkan` allocate `family:0..P-1`), or reuses one device when an explicit indexed device (e.g. `DEVICE cuda:0`) or `cpu` is requested for protocol validation; fewer views than ranks fall back to rank 0 and `MEMORY_MODE off` is rejected. The catalog default preprocessing is
`resize_mode=strict` (first-image long-side grid, patch-multiple sides, >1%
aspect mismatch rejected); `stretch` resizes every view to that grid without
the aspect check, and `crop_resize` applies the official MapAnything ETH3D
benchmark preprocessing (Lanczos cover-resize + centered crop). `RESULT_JSON`
records the `loop` object `{stop_step, stopped,
executed_steps, passes, signals, pass_steps, pass_timing_steps, pass_ms,
timing_ms}` and the loop option values:

```bash
cli-anything-acloudviewer --json --mode headless ai run multi-view-recon \
  --image a.jpg --image b.jpg --out-dir ./loopmap-out \
  --model loopmap-q8_0.gguf \
  --option LOOP_MAX_STEPS=16 --option LOOP_CUTOFF=0.2 \
  --option LOOP_PATIENCE=1 --option RAW_OUTPUT_DIR=raw
```

LoopMap video input and keyframe SLAM follow upstream `demo_gradio.py` /
`demo_slam.py` / `loopmap-infer`: `VIDEO` gives a video file instead of
`IMAGE` entries; Reconstruction samples it with `VIDEO_FPS` (default 1.0
frames/s, `round(source_fps / VIDEO_FPS)`) or `VIDEO_EVERY` (every N-th
frame, exclusive with `VIDEO_FPS`), and `LOOP_DECODE_ALL` (default 1) keeps
every executed pass `1..K_stop` (adaptive stop applies; `LOOP_MAX_STEPS` is
the upper bound; `LOOP_DECODE_ALL 0` keeps only K_stop plus
`LOOP_DECODE_STEPS`). `LOOP_MODE slam` runs LoopMap on uniformly strided
keyframes of the sequence (video frames or the `IMAGE` list) and interpolates
every other frame's camera: `LOOP_SLAM_FPS` (image sequence rate and VIDEO
override, default 0 = unset like `demo_slam --fps`: image sequences use frame
indices and a video keeps PTS / video fps / frame indices with `stream_hz`
from the video fps or the PTS span; a positive value sets a constant image
rate and overrides the video timeline),
`LOOP_SLAM_MAX_KEYFRAMES` (default 0 = no limit like `demo_slam`; the Gradio GUI panel defaults 200),
`LOOP_SLAM_TOKEN_BUDGET` (default 1147968 keyframes x patches, 0 = no limit),
`LOOP_SLAM_KEYFRAME_HZ` / `LOOP_SLAM_MIN_KEYFRAME_HZ` (0 = off; the minimum
may override the caps) and `LOOP_SLAM_STRIDE` (explicit stride overriding the
rules), `MAX_POINTS` (cap for `keyframes.ply` / `scene.glb`, default
2,000,000) and `NO_SCENE` (skip those two files). SLAM writes
`trajectory.npz` (all frames' `camera_to_world`, `intrinsics`,
`is_keyframe`, `keyframes`, `frames`, `timestamps`, `timestamp_source`,
`stop_step`, `trajectory_step`, per-pass `camera_to_world_K<k>`; float64
poses/intrinsics like upstream),
`trajectory_tum.txt`, `keyframes_K_stop.npz` and `keyframes_K<k>.npz` per
decoded pass, plus (unless `NO_SCENE 1`) `keyframes.ply`, `scene.glb` and
`summary.json` into `OUT_DIR` (upstream `demo_slam` file set and schemas);
RESULT_JSON adds a `loop_slam` object (including `keyframes_npz` and the
artifact paths) plus `trajectory_npz` / `trajectory_tum` and a `video`
object. The matching JSON-RPC keys are `video`, `video_fps`,
`video_every`, `loop_decode_all` (default true), `loop_mode`, `loop_slam_fps`,
`loop_slam_max_keyframes`, `loop_slam_token_budget`,
`loop_slam_keyframe_hz`, `loop_slam_min_keyframe_hz`,
`loop_slam_stride`, `max_points` and `no_scene`.

```bash
cli-anything-acloudviewer --json --mode headless ai run multi-view-recon \
  --out-dir ./slam-out --model loopmap-q8_0.gguf \
  --option VIDEO=/data/walk.mp4 --option LOOP_MODE=slam \
  --option LOOP_SLAM_MAX_KEYFRAMES=40 --option LOOP_SLAM_TOKEN_BUDGET=1147968 \
  --option LOOP_DECODE_ALL=1
```

`BA 1` adds an optional bundle-adjustment post-processing stage (off by
default; needs `BUILD_RECONSTRUCTION=ON`, otherwise the command fails with the
reason). It refines the predicted camera poses with the repository's COLMAP
adjuster (Caspar-first, Ceres fallback) over tracks built from the dense
points, then re-lifts the cloud through the refined cameras — the output frame
and unit are unchanged. DUSt3R publishes no pose, so the stage refuses it. The
RESULT_JSON `ba` object records the verdict, backend, track / observation
counts, initial and final reprojection RMSE and the elapsed time.

### Step-by-Step (Advanced)

| Command | Description | Key Options |
|---------|-------------|-------------|
| `extract-features` | SIFT feature extraction | `--database`, `--image-path` |
| `match` | Match features | `--method` exhaustive\|sequential\|spatial |
| `sparse` | Sparse SfM | `--database`, `--image-path`, `-o` |
| `undistort` | Undistort images | `--image-path`, `-i`, `-o` |
| `dense-stereo` | Compute depth maps | workspace_path |
| `fuse` | Fuse depth maps | workspace_path, `-o` |
| `poisson` | Poisson surface reconstruction | input.ply, `-o` |
| `delaunay-mesh` | Delaunay meshing | input.ply, `-o` |
| `texture-mesh` | Apply textures | workspace, `--mesh`, `-o` |
| `analyze-model` | Model statistics | model_path |
| `convert-model` | Export Colmap model | model_path, `-o`, `--output-type` PLY\|TXT\|BIN |

---

## SIBR Commands

```bash
# Prepare Colmap dataset for SIBR
cli-anything-acloudviewer sibr prepare-colmap workspace/ -o output/

# Prepare bundle file
cli-anything-acloudviewer sibr prepare-bundle scene.out -o output/

# Launch SIBR viewer (if implemented)
cli-anything-acloudviewer sibr viewer gaussian --model-path ./output/ --path ./dataset/
```

---

## Session Commands

```bash
cli-anything-acloudviewer session status              # Show current session state
cli-anything-acloudviewer session save output.ccx     # Save session (GUI mode)
```

---

## Scene Commands (GUI Mode)

```bash
cli-anything-acloudviewer scene list                  # List all entities
cli-anything-acloudviewer scene info <entity-id>      # Get entity details
cli-anything-acloudviewer scene remove <entity-id>    # Remove entity
cli-anything-acloudviewer scene show <entity-id>      # Show entity
cli-anything-acloudviewer scene hide <entity-id>      # Hide entity
cli-anything-acloudviewer scene select <entity-id>    # Select entity
cli-anything-acloudviewer scene clear                 # Remove all entities
```

---

## Entity Commands (GUI Mode)

```bash
cli-anything-acloudviewer entity rename <entity-id> "New Name"
cli-anything-acloudviewer entity set-color <entity-id> --r 255 --g 0 --b 0
```

---

## View Commands (GUI Mode)

```bash
cli-anything-acloudviewer view screenshot output.png
cli-anything-acloudviewer view orient front|back|top|bottom|left|right
cli-anything-acloudviewer view zoom                                   # Zoom to fit
cli-anything-acloudviewer view zoom --entity <entity-id>              # Zoom to entity
cli-anything-acloudviewer view pointsize increase|decrease
cli-anything-acloudviewer view camera                                 # Get camera params
cli-anything-acloudviewer view perspective object|viewer               # Set perspective mode
cli-anything-acloudviewer view refresh                                 # Force redraw
```

---

## Examples by Use Case

### Batch Processing Pipeline

```bash
# 1. Batch convert LAS to PLY
cli-anything-acloudviewer batch-convert ./scans/ ./ply/ -f .ply --filter-ext .las

# 2. Process each file: subsample → normals → roughness
for f in ./ply/*.ply; do
  base=$(basename "$f" .ply)
  cli-anything-acloudviewer process subsample "$f" -o "./down/${base}.ply" --voxel-size 0.05
  cli-anything-acloudviewer process normals "./down/${base}.ply" -o "./norm/${base}.ply"
  cli-anything-acloudviewer process roughness "./norm/${base}.ply" -o "./rough/${base}.ply"
done
```

### Registration Workflow

```bash
# 1. Subsample both clouds
cli-anything-acloudviewer process subsample source.ply -o source_down.ply --voxel-size 0.05
cli-anything-acloudviewer process subsample target.ply -o target_down.ply --voxel-size 0.05

# 2. Compute normals
cli-anything-acloudviewer process normals source_down.ply -o source_norm.ply --radius 0.1
cli-anything-acloudviewer process normals target_down.ply -o target_norm.ply --radius 0.1

# 3. Coarse alignment
cli-anything-acloudviewer process match-centers source_norm.ply target_norm.ply -o coarse.ply

# 4. ICP refinement
cli-anything-acloudviewer process icp coarse.ply target_norm.ply -o aligned.ply --iterations 100

# 5. Validate
cli-anything-acloudviewer process c2c-dist aligned.ply target_norm.ply -o validation.ply
```

### Mesh Reconstruction & Processing

```bash
# 1. From point cloud to mesh (headless)
cli-anything-acloudviewer process normals cloud.ply -o cloud_normals.ply --radius 0.05
cli-anything-acloudviewer process delaunay cloud_normals.ply -o mesh.ply --max-edge-length 0.0

# 2. Sample points from mesh (headless)
cli-anything-acloudviewer process sample-mesh mesh.ply -o sampled.ply --points 100000

# 3. Extract vertices (headless)
cli-anything-acloudviewer process extract-vertices mesh.ply -o vertices.ply

# 4. Compute volume (headless)
cli-anything-acloudviewer process mesh-volume mesh.ply

# 5. Convert format (headless)
cli-anything-acloudviewer convert mesh.ply mesh.obj

# Advanced mesh operations (GUI mode - requires entity_id):
# First: cli-anything-acloudviewer open mesh.ply (get entity_id from scene list)
# Then:
cli-anything-acloudviewer mesh simplify <entity_id> --method quadric --target-triangles 50000
cli-anything-acloudviewer mesh smooth <entity_id> --method laplacian --iterations 5
cli-anything-acloudviewer mesh subdivide <entity_id> --method loop --iterations 1
```

### Scalar Field Analysis Pipeline

```bash
# 1. Create height scalar field
cli-anything-acloudviewer sf coord-to-sf input.ply -o height.ply --dimension Z

# 2. Compute density
cli-anything-acloudviewer process density height.ply -o density.ply --radius 0.05

# 3. Scale density by 2.0
cli-anything-acloudviewer sf operation density.ply -o scaled.ply \
  --sf-index 0 --operation MULTIPLY --value 2.0

# 4. Compute sqrt of density
cli-anything-acloudviewer sf arithmetic density.ply -o sqrt_dens.ply \
  --sf-index 0 --operation SQRT

# 5. Set active SF and compute gradient
cli-anything-acloudviewer sf set-active density.ply -o density_active.ply --sf-index 0
cli-anything-acloudviewer sf gradient density_active.ply -o gradient.ply --euclidean

# 6. Convert gradient SF to RGB colors
cli-anything-acloudviewer sf convert-to-rgb gradient.ply -o colored.ply

# 7. Filter by value (uses active SF)
cli-anything-acloudviewer sf filter density_active.ply -o filtered.ply --min 0.5 --max 2.0
```

### 3D Reconstruction (Automatic)

```bash
# High quality with GPU
cli-anything-acloudviewer reconstruct auto ./images/ -w ./workspace/ \
  --quality high --use-gpu

# Medium quality with specific camera
cli-anything-acloudviewer reconstruct auto ./images/ -w ./workspace/ \
  --quality medium --camera-model OPENCV

# Sparse only (fast)
cli-anything-acloudviewer reconstruct auto ./images/ -w ./workspace/ \
  --quality low --no-dense
```

### 3D Reconstruction (Step-by-Step)

```bash
# 1. Extract features
cli-anything-acloudviewer reconstruct extract-features ./images/ -d db.db

# 2. Match features
cli-anything-acloudviewer reconstruct match db.db --method exhaustive

# 3. Sparse reconstruction
cli-anything-acloudviewer reconstruct sparse -d db.db --image-path ./images/ -o ./sparse/

# 3b. Reproducible sparse reconstruction (incremental or --method hierarchical).
#     --mapper-option KEY=VALUE is repeatable and forwarded verbatim as --KEY VALUE;
#     duplicate keys, malformed pairs, or --random-seed together with
#     Mapper.random_seed are rejected before COLMAP runs, and COLMAP itself
#     rejects unknown option names (non-zero exit).
cli-anything-acloudviewer reconstruct sparse -d db.db --image-path ./images/ -o ./sparse/ \
  --random-seed 17 --mapper-option Mapper.min_num_matches=32 \
  --mapper-option Mapper.num_threads=1

# 4. Undistort images
cli-anything-acloudviewer reconstruct undistort --image-path ./images/ -i ./sparse/0 -o ./dense/

# 5. Dense stereo
cli-anything-acloudviewer reconstruct dense-stereo ./dense/

# 6. Fuse depth maps
cli-anything-acloudviewer reconstruct fuse ./dense/ -o ./dense/fused.ply

# 7. Poisson meshing
cli-anything-acloudviewer reconstruct poisson ./dense/fused.ply -o mesh.ply

# 8. Texture mapping
cli-anything-acloudviewer reconstruct texture-mesh ./dense/ -o ./textured/ --mesh mesh.ply
```

---

## Common Option Patterns

### Input/Output

```bash
-o, --output PATH          # Output file or directory
-i, --input PATH           # Input file (some commands)
-w, --workspace PATH       # Workspace directory (reconstruction)
-d, --database PATH        # Database file (Colmap)
```

### Processing Parameters

```bash
--voxel-size FLOAT         # Voxel size for subsampling
--radius FLOAT             # Neighborhood radius
--knn INTEGER              # K nearest neighbors
--sigma FLOAT              # Standard deviation multiplier threshold
--min-points INTEGER       # Minimum points per component
--target-count INTEGER     # Target triangle count
--iterations INTEGER       # Number of iterations
```

### Filters

```bash
--filter-ext EXT [EXT...]  # Filter by extensions (batch-convert)
--max-distance FLOAT       # Max distance threshold
--min FLOAT --max FLOAT    # Value range filter
```

### Axes & Dimensions

```bash
--axis X|Y|Z               # Coordinate axis
--dimension X|Y|Z          # Dimension selector
--type MEAN|GAUSS          # Computation type
```

### Colors

```bash
--r INTEGER --g INTEGER --b INTEGER    # RGB values (0-255)
--scale-type RAINBOW|GRAY|BWR|HSV     # Color scale type
```

---

## Output Modes

### JSON Mode (for scripts)

```bash
cli-anything-acloudviewer --json info
cli-anything-acloudviewer --json --mode headless process subsample input.ply -o out.ply
```

JSON output structure:
```json
{
  "status": "success",
  "result": { ... },
  "errors": []
}
```

### Text Mode (for humans)

```bash
cli-anything-acloudviewer info
cli-anything-acloudviewer formats
```

Human-readable formatted output.

---

## Modes

### Auto Mode (default)

- Tries GUI connection first (port 6001)
- Falls back to headless if GUI unavailable
- Best for interactive development

```bash
cli-anything-acloudviewer process subsample input.ply -o out.ply
```

### Headless Mode (recommended for CI/scripting)

- No GUI connection attempt
- Runs binary with `-SILENT` flag
- Faster startup, no port scanning

```bash
cli-anything-acloudviewer --mode headless process subsample input.ply -o out.ply
```

### GUI Mode (interactive)

- Requires running ACloudViewer with JSON-RPC enabled
- Real-time scene updates
- Supports view/scene/entity commands

```bash
# Start ACloudViewer, enable JSON-RPC plugin, then:
cli-anything-acloudviewer --mode gui scene list
cli-anything-acloudviewer --mode gui view screenshot capture.png
```

---

## Environment Variables

```bash
# Override binary path
export ACV_BINARY=/path/to/ACloudViewer

# Set default mode
export ACV_CLI_MODE=headless

# WebSocket URL (GUI mode)
export ACV_RPC_URL=ws://127.0.0.1:6001

# Log level
export ACV_LOG_LEVEL=DEBUG
```

---

## Tips & Tricks

### Performance

1. **Use headless mode for batch processing:**
   ```bash
   cli-anything-acloudviewer --mode headless batch-convert ...
   ```

2. **Subsample large clouds first:**
   ```bash
   cli-anything-acloudviewer process subsample huge.ply -o small.ply --voxel-size 0.1
   cli-anything-acloudviewer process normals small.ply -o result.ply
   ```

3. **Use CUDA builds for GPU acceleration** (10-100× faster)

### Debugging

1. **Enable verbose output:**
   ```bash
   cli-anything-acloudviewer -vv process subsample ...
   ```

2. **Check binary info:**
   ```bash
   cli-anything-acloudviewer info
   ```

3. **Validate formats:**
   ```bash
   cli-anything-acloudviewer formats | grep .las
   ```

### Scripting

1. **Use JSON output:**
   ```bash
   result=$(cli-anything-acloudviewer --json info)
   version=$(echo "$result" | jq -r '.version')
   ```

2. **Check exit codes:**
   ```bash
   if cli-anything-acloudviewer --mode headless convert in.ply out.pcd; then
     echo "Success"
   else
     echo "Failed with code $?"
   fi
   ```

3. **Parse JSON in Python:**
   ```python
   import subprocess, json
   result = subprocess.run(
       ["cli-anything-acloudviewer", "--json", "info"],
       capture_output=True, text=True
   )
   info = json.loads(result.stdout)
   print(info["device_api"])
   ```

---

## Spirula Studio (3DGS training; `BUILD_SPIRULA`)

The standalone `spirula` executable ships next to ACloudViewer
(`bin/ACloudViewer/spirula`) and is called directly — no GUI required:

```bash
# Train a 3DGS model from an image dataset (COLMAP or built-in SfM)
spirula train ./dataset/ --output ./runs/garage

# Extract a mesh from the trained model
spirula mesh ./runs/garage --output ./mesh.ply

# Pick a GPU explicitly / list devices
spirula --device 1 train ./dataset/
spirula --device auto --version

# Every subcommand has its own help
spirula train --help
```

In a **running GUI session**, the same operations are available over JSON-RPC
(WebSocket 6001): `spirula.version`, `spirula.devices`, `spirula.launch`,
`spirula.cli` (whitelisted subcommands — detached by default, synchronous with
`timeout_ms`), and `spirula.import` (lands a trained `splat.ply` / `mesh.ply` /
run directory into the scene tree). See [COMMAND-MAPPING.md](COMMAND-MAPPING.md).

## See Also

- **Full documentation**: [agent-integration/README.md](../README.md)
- **Troubleshooting**: [docs/TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **JSON-RPC API**: [docs/JSON-RPC-API.md](JSON-RPC-API.md)
- **Testing guide**: [docs/TESTING.md](TESTING.md)
- **Examples**: `agent-integration/examples/`

---

## Quick Cheat Sheet

```bash
# Get help
cli-anything-acloudviewer --help
cli-anything-acloudviewer process --help
cli-anything-acloudviewer sf --help

# Common operations
cli-anything-acloudviewer convert input.ply output.pcd
cli-anything-acloudviewer process subsample input.ply -o out.ply --voxel-size 0.05
cli-anything-acloudviewer process crop input.ply -o cropped.ply --min-x -1 --min-y -1 --min-z -1 --max-x 1 --max-y 1 --max-z 1
cli-anything-acloudviewer process normals input.ply -o out.ply --radius 0.1
cli-anything-acloudviewer process icp source.ply target.ply -o aligned.ply --iterations 100
cli-anything-acloudviewer sf coord-to-sf input.ply -o height.ply --dimension Z
cli-anything-acloudviewer normals orient-mst input.ply -o oriented.ply --knn 6
cli-anything-acloudviewer process density input.ply -o density.ply --radius 0.05

# Batch operations
cli-anything-acloudviewer batch-convert ./scans/ ./out/ -f .ply

# 3D reconstruction
cli-anything-acloudviewer reconstruct auto ./images/ -w ./workspace/ --quality high

# Info
cli-anything-acloudviewer info
cli-anything-acloudviewer formats
```
