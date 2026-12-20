# AICore Python examples and tools

These examples follow Open3D's module-oriented Python examples: an installed
package, explicit data preparation, small executable scripts and reusable Python
functions. No plugin, GUI process, new dependency or model weight is required
just to import them or display `--help`. Dependencies, including `cloudViewer`,
are imported at module scope. Models are downloaded only by explicit
preparation/execution, using the native AICore catalog and cache service.

```bash
# Run one task with its default model and matching cached sample.
python examples/Python/aicore/gaussian_inference.py

# Run the default recipes sequentially and display their results.
python examples/Python/aicore/batch_task.py

# Inspect every native task, model, composition, method and default option.
python examples/Python/aicore/batch_task.py list --tasks all > catalog.json

# Prepare a composed low-weight batch once; use the same selection later without network.
python examples/Python/aicore/batch_task.py prepare --tasks aliked,lightglue \
  --models default \
  --data-root ./ai-cache --output-dir ./prepared
python examples/Python/aicore/batch_task.py run --tasks aliked,lightglue \
  --models default \
  --data-root ./ai-cache --output-dir ./results --device cpu \
  --session-options '{"threads":4}'

# Any task/model: exact recipe IDs and its options come from catalog.json.
python examples/Python/aicore/task.py aliked/aliked-n16rot-f16.gguf \
  --input photo.jpg --device cpu --output-dir ./local-results \
  --session-options '{"threads":4}'

# Small-weight recipes across task families; failures return a nonzero exit status.
python examples/Python/aicore/batch_task.py run --tasks all --models default \
  --keep-going --device vulkan --data-root ./ai-cache --output-dir ./all-results \
  --session-options '{"threads":4}'
```

`list` prints all model/recipe metadata for the selected tasks; `--models`
controls preparation/execution. Start with a small selection: the complete
model zoo can require hundreds of GB. Missing pins or published assets are
errors, not an invitation to accept local unverified weights.
`--models default` is the curated low-weight profile: it prefers a quantized
variant and a small model family when the native catalog provides one. Known
high-memory diagnostics remain explicit selections. Every task now has a
single-task no-argument default, including VLX Seek's paired 10B vision/LLM
models and InstantMesh full generation (estimated at 10,240 MiB for Q8). The
batch `default` profile omits VLX Seek's 11.1 GB Q8 composition; choose its
exact recipe explicitly when you intend to fetch and run it. InstantMesh's
smallest complete pipeline still requires substantial memory. Documented
precision failures are replaced by qualified small alternatives where available;
the remaining default recipes still need independent numerical qualification.
Shared preparation retains partial downloads for resumption.
The Phase 6A source catalog supersedes the earlier low-weight default profile:
defaults now follow the corresponding GUI plugin's recommended model and demo.
This includes full SAM 3 F16, YOLOv8 nano F16 detection, Tag2Text F16, the
500M SmolVLM Q8 composition, and TRELLIS Standard 512 with PBR. These selections
are source alignment, not a new numerical qualification of those weights.
The WeVisOne mask-decoder recipe is also explicit-only: an installed-wheel CPU
run reached about 30.5 GiB process RSS. This is host-memory evidence, not a
Vulkan VRAM measurement; inspect the exact recipe before opting into it.
Weight size does not predict every runtime
allocation, which also depends on input shape, task options and backend. Use
`--models all` when the full registered model matrix is intended.

Optional native controls are available on the task scripts and in Python help:

| Task | Example controls |
|---|---|
| Depth | `--multi-view`, `--force-joint-multiview`, `--no-fused-graph`, `--keep-graph-buffers`; multi-view returns depth, raw world-to-camera poses, inverse camera matrices and intrinsics for the shared reconstruction viewer/exporter |
| MultiViewRecon | `--tracking`/`--no-tracking`, `--query-frame` (Pi4), `--out-size H W` and `--out-height`/`--out-width` (MoGe-2/MoGe-3 head resize), `--loop-max-steps`, `--loop-cutoff`, `--loop-patience`, `--loop-decode-steps`, `--loop-f32-accuracy` (LoopMap adaptive refinement loop and pass selection), `--loop-accelerate {auto,balanced,sparse,low_vram,off}`, `--loop-accelerate-backend {auto,triton,pytorch}`, `--loop-memory-mode {auto,off,on,offload,low_vram}` (default `auto`, upstream GPU resolution: `accelerate=balanced`, chunk 65536, host offload above 1,000,000 patches, W8A16; CPU resolves to `off`; legacy `--loop-memory-efficient` still accepted), `--loop-quantize-weights` / `--no-loop-quantize-weights` (default follows the memory preset), `--loop-accelerate-{budget,dense-token-threshold,min-sampled-keys,warm-start-kmeans,seed}`, `--loop-chunk-tokens`, `--loop-host-offload-above-patches`, `--loop-retained-outputs` (LoopMap memory-efficient schedule knobs), `--resize-mode ...|crop_resize`, `--video`, `--example`, `--scene` |
| OpenPCDet | `--score-threshold`, `--nms-threshold`, `--max-boxes`; omitted score/NMS thresholds preserve native per-model settings; a zero box limit preserves the model limit |
| YOLO | `--top-k`, `--input-size WIDTH HEIGHT`; zero values preserve native defaults, and the selected architecture must support the requested canvas |
| SAM | `--assoc-iou-threshold`, `--hotstart-delay`, `--max-keep-alive`, `--recondition-every`, `--fill-hole-area`; score/NMS thresholds also initialize tracking. `--original-sam-input-height` accepts 1..1024 for original SAM: default 684, or 682 for the YOLOv5-MobileSAM affine canvas; a nondefault value on another architecture is rejected |
| SAM3D | `--scene-attributes`, `--pbr`, `--pbr-texture-size`, `--pbr-steps`, `--strict-ss-attention`, `--gs-portable-attention`, `--philox-blocks`, `--disable-moge-cache`; PBR requires a capable native build, the supported CUDA backend, mesh decoding and explicit `--output-dir`. Owned GLB bytes are exported alongside array metadata |
| InstantMesh | `--grid-scale` controls the reconstruction domain |
| LightGlue | `--min-score`, `--matcher-type` (auto/SIFT/ALIKED as 0/1/2) |
| QuerySplat | `--steps` configures optional TTO (`0` disables it), `--tto-snapshot-dir` plus `--tto-snapshot-steps` explicitly saves selected checkpoints; `--image-size HEIGHT WIDTH`, `--background R G B` in [0,1], `--opacity-threshold` controls explicit Gaussian PLY export |
| TRELLIS | `--shape-dec-placement` (auto/cpu/gpu), mutually exclusive `--sdpa-exact` and `--sdpa-flash`; flash is an explicit precision tradeoff |

For example, run ordered Depth views through the same native multi-view owner:

```bash
python -m cloudViewer.examples.aicore.depth_inference --multi-view \
  --input view1.jpg --input view2.jpg --force-joint-multiview
python -m cloudViewer.examples.aicore.yolo_inference --top-k 10 \
  --input-size 320 320
```

These optional controls retain automatic device selection and default to no
disk output. The Depth `infer_multi(images)` result uses `valid_sizes` in
`(width, height)` order and camera intrinsics in `(fx, fy, cx, cy)` order.

TRELLIS texture previews use the result's per-vertex PBR base RGB as mesh
colors when no separate vertex colors are supplied. Metallic, roughness and
alpha remain in the saved arrays; this preview uses the existing mesh viewer.
Geometry windows start with an oblique view. Rotate the scene to inspect thin
surfaces and other viewpoints.

LiDAR previews preserve the input intensity, color points from blue (low) through
green to red (high), and show a labeled color scale beside the 3D window. The
scale uses finite values from points with valid coordinates before display
sampling; invalid intensity is black. RGB reconstructions keep their native
colors when no intensity field is supplied. Result summaries, text predictions
and timings print to the terminal, never to a summary image. Only explicit
preview export writes the color legend and geometry to disk.

The DeepLSD default uses wireframe F16 while the published Q8 weights fail
the dense-field accuracy gate. LoMa defaults to its F32 B128 matcher, F32 DaD
detector and F32 DeDoDe-B descriptor. The published F16/Q8 descriptors fail
their independent ONNX gates; the Q8 B128 matcher also fails the real-image
composition gate with an F32 descriptor. Those variants remain explicit
selections, and successful inference alone does not qualify their accuracy.

ALIKED defaults to its 1.37 MB F16 model, and ALIKED-LightGlue uses that same
extractor dependency. The fixed 256-pixel original-checkpoint numerical gate
passes on CPU and Vulkan. Q8 remains available explicitly but fails that gate;
its smaller weight file alone does not qualify its accuracy or runtime memory.

Before Phase 6A, YOLO detection defaulted to YOLO26 nano F32. Its original-checkpoint gate passes
on CPU and Vulkan; nano Q8 fails the unchanged score-error gate on both, and
F16 fails on Vulkan with the default accumulation policy. Those precisions
remain explicit selections. Other YOLO heads and the full default task selection
are not implied to have passed independent numerical acceptance.

Historical default audit (2026-12-10, before Phase 6A): the float selections above are temporary numerical
mitigations, not repaired quantization paths or dataset-level task-quality
claims. Corrected DeepLSD Q8 candidates passed the unchanged CPU and Vulkan
gates, but their reports mark them `release_qualified: false`; publication,
catalog digest replacement and a fresh-cache run remain open. ALIKED Q8 stopped
at the original/native feature-count mismatch (463 versus 470), before matched
feature errors were measured, so that result does not establish unusable Q8
matching quality. That audit recorded a SIFT F16/F32 default mismatch. The
current LightGlue dialog explicitly selects SIFT F32 on first use, and Phase
6A keeps SIFT F32 in the Python recipe; the published F16 accuracy finding
does not justify changing it back to F16.
The audit and preserved source-report digests are under
`/tmp/opencode/aicore-default-audit-20261210/audit.json`.

Native ReID nano F32/F16/Q8 passes the original ONNX cosine gate on CPU and
Vulkan for the public RGB, 224-pixel embedding path, including enlarged,
non-square and border-clipped boxes. Crops use the upstream padding and float
bilinear resize. This does not qualify upstream tracker BGR adapters or the
optional 448-pixel profile. Pass multiple boxes to one reusable `ReidSession`
to process detections without reloading the model.

`task.py` can run **every registered task** with its original input fixtures or
your own ordered `--input` group. `--session-options` overrides public session
constructor keywords; `--call-options` overrides public method keywords.
Examples include YOLO classes/confidence and task heads, OCR layout/rotation,
SAM prompts, Florence2 task tokens, language-model messages/sampling, grounding
queries, point-cloud dimensions, generation steps/seeds and QuerySplat TTO.
Inspect the recipe's `session`, `method`, `models`, `options`, `call` and
`inputs`, then `help(cv.aicore.<Session>.<method>)` for its exact contract.
Local files replace the full fixture input group; their order and formats must
match that method. Model dependencies still use verified native preparation;
unused test data is not downloaded. Point-scene recipes need the declared
binary/calibration scene layout, not arbitrary image files. Explicit overrides
do not modify native defaults or qualify as fixed numerical acceptance.

`run_examples()` and the task/model-zoo batch commands accept the same
`session_options` and `call_options` overrides as `run_recipe()`. For example,
`cv.aicore.run_examples(tasks="all", models="default",
session_options={"threads": 4})` bounds each primary and auxiliary session to
four inference threads. Batch recipes run sequentially. Task-specific keywords
must be compatible with every selected session/method; unsupported keywords
produce an item error under the selected error policy. Preparation does not
accept inference options.

## Choosing an interface

The naming and data conventions follow the local Open3D Python bindings:
PascalCase classes, snake_case methods, named constructor/method arguments,
NumPy inputs and typed results. AICore adds explicit preparation and stateful
inference sessions. Import and catalog enumeration have no download side
effects; constructing a session loads existing local weights only.

Open3D's `data.DownloadDataset` performs preparation during construction.
AICore instead makes preparation explicit with `prepare_model()`,
`prepare_sample()` or `prepare_examples()` so session creation has predictable
local-file behavior. `run_examples()` combines preparation and inference;
export requires `output_dir`. Its dictionaries are batch receipts; direct
session methods return typed results. These inference-specific operations are
extensions to the Open3D-style bindings, rather than upstream Open3D APIs.

`RfdetrSession.detect(image)` uses the native defaults `threshold=0.5` and
`top_k=300`. A segmentation model creates a full-resolution mask for each
accepted detection. Set `top_k=0` explicitly only when unlimited detections
are needed; lowering the threshold can substantially increase output memory.

| Need | Interface | Lifetime and output |
| --- | --- | --- |
| Inspect support without network/model allocation | `tasks()`, `model_catalog()`, `sample_catalog()`, `example_catalog()` | Copied metadata from the installed native catalog |
| Cache one asset | `prepare_model(id)`, `prepare_sample(id)` | Verified local path(s); existing native lock, resume and integrity policy |
| Prepare a whole declared composition | `prepare_examples(tasks=..., models=...)` | Deduplicated dependencies and input fixtures; JSON receipts |
| One command for a selected task or matrix | `run_examples(tasks=..., models=...)` | Sequential registered recipes and fresh sessions; optional export |
| One recipe with your own files/options | `run_recipe(id, input_paths=..., session_options=..., call_options=...)` | One receipt; `on_result` consumes typed results in memory; `output_dir` exports JSON and lossless NPZ |
| Repeated images, video or interactive prompts | `with <Task>Session(...) as session:` | Reuse loaded weights; call typed methods and keep results in memory |
| Inspect saved predictions | `visualize_results.py report.json` | No inference or downloads; blocking image/3D windows |
| Export previews without a display | `visualize_results.py report.json --output-dir previews` | PNG panels and bounded PLY geometry through wheel I/O; no inference, downloads or viewer windows |

The batch APIs orchestrate registered compositions. They do not create a
Cartesian product of unrelated models. A model pattern can select more than
one consuming recipe, including shared dependencies. Python selectors take a
single name or a sequence of names; the command-line tools accept comma lists.
`models="default"` selects declared examples; `models="all"` selects the full
registered recipe matrix and fails on catalog entries without a consumer.
An explicitly selected task without a default recipe raises `ValueError`;
select an exact recipe or model ID for that task. This prevents an empty batch
from appearing successful. `tasks="all", models="default"` uses the documented
curated profile and its exclusions.

Installed wheels also expose the scripts as Python modules, so the repository
checkout and current working directory are not required:

```bash
python -m cloudViewer.examples.aicore.batch_task list --tasks rmbg
python -m cloudViewer.examples.aicore.rmbg_inference --device cpu
python -m cloudViewer.examples.aicore.yolo_inference --device vulkan --visualize
python -m cloudViewer.examples.aicore.visualize_results ./results/run-123/report.json
python -m cloudViewer.examples.aicore.visualize_results ./results/run-123/report.json --output-dir ./previews
```

Preview output uses numeric report/item directories to avoid collisions between
recipes. PNG panels retain the existing overlay coordinates and matching
canvases. PLY previews contain meshes, bounded point samples, camera frames or
LiDAR wireframes; they are geometry exports, not rendered screenshots. Gaussian
centers remain a point preview. The original JSON/NPZ prediction arrays are
unchanged and retain full results, including textures and other task fields.
File creation/write failures raise an error instead of reporting success.

### Interactive scene settings and reconstruction replay

Every result window has Result and Settings pages. Settings embeds the existing
`visualization/vis-gui.py` editor: arcball/fly/model navigation, skybox and HDR
environment, background, axes, lighting profiles, sun direction/color/intensity,
material presets and shaders. Mesh results, including TRELLIS, also offer
surface, surface with wireframe, wireframe, vertices, flat and smooth shading.
Keyboard shortcuts are configurable in Settings; F1 opens help and F10 switches
pages while the viewport has focus. Text edits and dialogs retain their keys.

Mesh previews retain source materials by default. Material settings provides
`Use model material`, `Show textures`, lit/unlit/normals/depth views and explicit
color, metallic and roughness overrides. Turning `Use model material` back on
restores each mesh's own material maps and scalar values. Surface, wire and
flat/smooth mode changes preserve UVs, textures and material assignments.
InstantMesh RGBA atlases keep their UV orientation and alpha; TRELLIS per-vertex
RGB/metallic/roughness/alpha is baked with the existing tensor mesh UV baker into
a 1024-square in-memory preview atlas. The original result stays intact, and
viewing does not write a GLB or texture file. The shared `vis-gui.py` file viewer
uses `read_triangle_model`/`add_model`, matching Open3D's OBJ/glTF/GLB material
loading path, including normal and combined occlusion/roughness/metallic maps.

`lingbot_inference.py` reconstructs the ordered input sequence in one persistent
session and opens one viewer. Play accumulates clouds and cameras, loops at the
end, and supports frame stepping, timeline dragging, speed and FPS controls.
Stop / restore returns to the complete reconstruction. Current frame only,
camera stride/axes/path, confidence filtering and point colors are independent
scene controls. Camera matrices use the same OpenCV convention as the plugin.

`multi_view_recon_inference.py --recipe multi_view_recon/pi4-q8_0.gguf` enables
Pi4 tracking by default; `--no-tracking` disables it and `--query-frame` chooses
the query image. Pi4 uses `max_size_nocrop` resizing by default and the plugin's
shared geometry-confidence filter. Its viewer supports progressive build,
smooth camera following, dynamic/static visibility, point trajectories, track
count/confidence and trail duration. MoGe-2/MoGe-3 are monocular (one image);
`--out-size H W` (or `--out-height` plus `--out-width`) resamples the raw heads
like upstream `vggt-cli --out-size H W`, while omitting it keeps the
patch-aligned preprocessing grid. `--gt-scene-dir DIR` (or auto-discovery for
`<scene>/images` beside `<scene>/scene_meta.json`) calls
`MultiViewResult.evaluate(gt_scene_dir, view_paths)` and prints
`{"accuracy_metrics": ...}` with depth/pose/intrinsics/cloud/ray/mask/
normal/tracking groups.
LoopMap's recipe default sample is a multi-view ETH3D courtyard set (8 views)
rather than a 2-view pair, so the adaptive refinement loop runs on the
protocol that exercises it; `--scene <eth3d>` auto-fills the registered
multi-view scene members the same way. Other reconstruction models retain
their own output channels; absent pose or tracking heads are not synthesized.
Render point budget and opacity controls change the display without changing
predictions; explicit exports retain the full valid reconstruction.

Export result explicitly saves raw JSON/NPZ, full reconstruction PLYs and
camera/pose metadata, displayed image panels and `viewer.json` settings into a
fresh directory. Save image captures the selected image or rendered 3D viewport.
Neither action runs by default. Reopen an exported reconstruction without model
loading or inference:

```bash
python examples/Python/aicore/visualize_results.py /path/to/reconstruction
```

Choose a `.zip` name in Export result to package the same complete scene in a
ZIP instead of retaining the export directory. The viewer also opens these ZIP
bundles directly and removes its temporary extraction after the window closes.

The saved scene, mesh mode, shortcuts, point size, camera, frame and replay
filters are restored; playback starts paused. Trajectory fading uses RGB blending
in the ImGui renderer, whereas the Qt studio uses per-vertex alpha; screenshots
from the two renderers are not expected to be pixel-identical.

Use `python -c 'import cloudViewer as cv; print(cv.__file__); print(cv._build_config)'`
to identify the installed candidate. `AICore_ENABLED` must be true. A CUDA
CloudViewer wheel does not imply a ggml CUDA backend; query
`cv.aicore.is_device_available("cuda")` before selecting it. `device="auto"`
allows native fallback, while an explicitly unavailable backend raises an
error. Current local acceptance explicitly selects a supported GPU backend;
CPU fallback is not an acceptance substitute.

On Linux systems where the NVIDIA Vulkan driver crashes during process
teardown, an inference can write its result files and still exit with signal
11. Treat that nonzero exit as a failed run; do not hide it because outputs
exist. The local driver 550.144.03 reproduced this in ggml's Vulkan path. See the upstream
[ggml Vulkan cleanup report](https://github.com/ggml-org/llama.cpp/issues/10528).
Retain the failure and validate the Vulkan cleanup fix on the affected driver;
do not switch acceptance to CPU.

Builds including the ordered `0058-acv-vulkan-exit-cleanup.patch` release idle
ggml Vulkan devices before the driver's exit handlers, including device-owned
staging/context reference cycles. Validate the installed candidate with
`test_rmbg.py::test_example_process_exit` (see
[wheel test instructions](../../../python/test/aicore/README.md)); it checks
three sequential example processes, saved outputs and successful exits.
An output file alone is not sufficient evidence of a successful example run.

### Direct sessions and array contracts

```python
import cloudViewer as cv
import numpy as np

ai = cv.aicore
recipe = next(r for r in ai.example_catalog()
              if r["task"] == "rmbg" and r["default"])
model_path = ai.prepare_model(recipe["models"]["model_path"])
rgb = np.asarray(cv.io.read_image("photo.jpg"))
with ai.RmbgSession(model_path=model_path, device="cpu", threads=4) as session:
    result = session.infer(rgb)
    # Further infer() calls reuse the same model/session.
    alpha = result.alpha
# Typed results and their copied NumPy arrays remain valid after close().
print(alpha.shape)
```

The common image adapter represents nonempty `uint8` arrays with shape `(H,W)`,
`(H,W,1)`, `(H,W,3)` or `(H,W,4)`; each task keeps its native format contract.
`AlikedSession.extract()`, `LomaDetectorSession.detect()`,
`SamSession.segment()/track()` and `TrellisSession.generate()` require
`(H,W,3)` RGB. Repeat grayscale channels and strip RGBA alpha for those calls;
the SAM and LightGlue persistent tools do so explicitly. TRELLIS's decoded
image entry cannot preserve the source alpha channel. For the adapter,
three/four channels mean RGB/RGBA. Convert
OpenCV BGR input explicitly. Positive padded row strides are borrowed during
the synchronous call; unsupported column/channel strides are made contiguous
while retaining the Python owner. The binding releases the GIL for inference.
Do not modify or resize an input buffer until the synchronous call returns.
This does not imply simultaneous execution on one backend: native session and
device locks still apply. Reusing a session avoids repeated model loading.

ALIKED's extraction controls also work through the existing CLI. For example,
prepare the registered F16 model explicitly and process a local image without
upsampling:

```bash
python examples/Python/aicore/aliked_inference.py --recipe aliked/aliked-n16rot-f16.gguf \
  --device cpu --input image.png --threads 2 \
  --maximum-keypoints 512 --resize-long-edge 0 --detection-threshold 0.2 \
  --output-dir aliked-output
```

The default recipe selects the numerically qualified F16 model. Model preparation
is explicit when running the example; importing it does not download assets.
The session's positive `maximum_keypoints` caps output count. Its
`resize_long_edge=0` preserves input resolution; positive values resize the
long edge, including upsampling (the default is 1024). Results retain
original-image pixel coordinates. Lower resolution reduces the selected
workload; a small weight file alone does not prove low runtime memory usage.

Not every method consumes image views. `AnyCalibSession.run()` requires a
C-contiguous `float32` tensor `(3,322,322)` preprocessed for that model.
`OpenPCDetSession.detect()` takes C-contiguous `float32` points `(N,D)` with
the checkpoint's feature layout; `detect_scene()` additionally takes camera
images `(C,H,W,channels)`, per-camera `(C,4,4)` transforms/intrinsics and a
`(4,4)` LiDAR augmentation. Feature matchers accept the feature structures and
coordinate conventions shown in their method signatures. Use `help()` and
the corresponding task example rather than guessing shapes or normalization.

Feature and correspondence arrays follow Open3D's typed numerical-data
convention. `FeatureResult.keypoints` is a `float32` array `(N,4)` and
`descriptors` is `float32` `(N,D)`. Keypoint columns 0/1 are x/y pixels;
ALIKED/SIFT use scale/orientation in columns 2/3, while LoMa retains its
detector score/zero there. `MatchResult.indices` is `int32` `(M,2)` and
`scores` is `float32` `(M,)`. Each property returns an independent contiguous
copy, including empty arrays with their declared dimensions. Editing a returned
array does not modify native features or later matches. Saved batches retain
these arrays losslessly in NPZ.

Local Open3D's registration `Feature.data` is `float64` with layout `(D,N)`.
AICore retains the matchers' native `float32` `(N,D)` layout, avoiding an
unnecessary transpose and precision conversion. The two APIs share naming and
named-argument conventions; their feature layouts and ownership are explicit
contracts rather than an assumption that all Open3D arrays have one layout.

`run_recipe(input_paths=...)` validates fixed input counts before preparing
assets, so a single-image recipe cannot silently discard an extra file.
Image-group sessions accept variable-length groups; text-only language-model
calls can use `input_paths=[]`. Native methods still enforce model-specific
input constraints.

`close()` is idempotent; methods needing a closed session raise an error.
The context manager closes on both normal return and exceptions. Tracking,
streaming and cached image prompts belong to that session. In particular,
QuerySplat `render()` and `run_tto()` require a preceding successful `infer()`;
positive-weight LPIPS TTO also requires its metric model at construction.
`QuerySplatSession(..., tto_lr=0.005, tto_lpips_weight=0.05)` exposes the
native AdamW learning rate and loss weight. Both must be finite; the rate
must be positive and the weight nonnegative. `tto_lpips_weight=0` skips
LPIPS and does not require its weights. These are keyword-only Python
arguments and are also accepted through recipe `session_options`.
`querysplat_reconstruction.py` exposes `--tto-lr` and `--tto-lpips-weight`;
the defaults preserve the registered numerical gate configuration.
The registered QuerySplat TTO recipe is estimated at 24,600 MiB and is
excluded from `models="default"`; select its exact recipe explicitly only on
a device with enough memory. The Q8 QuerySplat forward recipe remains in the
low-weight profile. VLX Seek's direct script keeps its smallest complete Q8
recipe as its no-argument choice, while the all-task batch profile excludes
that paired 10B vision and LLM composition.
`render(view)`
returns flat RGB planes, reshaped as `(3,result.height,result.width)` for
display. Do not reinterpret them as interleaved `(H,W,3)` bytes.

### Stateful operations beyond the batch recipes

Batch recipes demonstrate the registered inference operation. Use a direct
session for methods that depend on an earlier frame, prompts or reconstruction:

| Session methods | Call order and state |
| --- | --- |
| `DfineSession.set_class_filter(ids)`, `set_iou_threshold(value)` | Affect subsequent `detect()` calls; `[]` and `0` restore all classes and the model's IoU default. `detect_oriented()` instead sets these values from its own arguments on each call |
| `SamSession.track(image)`, `add_instance(positive_points=...)`, `track(next_image, propagate=True)` | Track a frame before adding a pixel-coordinate prompted instance, then propagate on subsequent frames. `reset_tracker()` starts an unrelated sequence without reloading weights; tracking support depends on the checkpoint |
| `LingbotSession.infer(images)`, `reset()` | Retain streaming reconstruction state between calls; reset before processing an unrelated sequence |
| `RelationSession.encode_text(texts)` | Requires the local text-student and tokenizer assets at construction; returns owned embeddings independently of image inference |
| `QuerySplatSession.infer(images)`, `run_tto(steps)`, `render(view)`, `export_ply(path)` | Infer first; refinement updates the session's current reconstruction. Render/export use that current state while earlier returned result arrays stay unchanged |

The recipe metadata lists constructor assets and the primary inference call;
it is not a list of every session method. Inspect `help(cv.aicore.SamSession)`
or the installed API reference for all public methods and their model-specific
requirements. Signature and lifecycle tests do not establish that every
checkpoint supports every operation; explicit unsupported capabilities raise
native errors.

### Batch receipts and failures

`prepare_examples()` and `run_examples()` return a list; `run_recipe()` returns
one dictionary. Each item identifies `task`, `model`, `recipe` and `status`.
Completed stages populate verified `model_paths`, ordered `input_paths`,
absolute `outputs` paths and millisecond `timings` (`prepare_ms`, `load_ms`,
`inference_ms`, `total_ms`). Export time is included in total time, not native
inference time. Failed items carry an `error` string and may omit later-stage
fields. These orchestration timings differ from typed native stage timings.

Each invocation preserves previous output by creating a new `run-*` directory.
`report.json` is rewritten after each completed recipe, with per-item
`result.json` and optional `arrays.npz`. Array references in JSON identify NPZ
keys, shape and dtype. Load arrays with `np.load(path, allow_pickle=False)`.
The caller owns cleanup of output and cache directories.

Invalid selectors fail before preparation. With `on_error="raise"`, an item
failure raises `ExampleRunError` and exposes partial receipts as
`exception.results`. With `on_error="continue"`, inspect **every** returned
status. The CLI equivalent `--keep-going` continues but exits nonzero after
any failure. Preparation on a connected machine followed by execution using
the same cache avoids repeated transfers; there is no Python bypass for
unverified, corrupt or missing native assets.

For complete Python parameter descriptions, use
`help(ai.prepare_examples)`, `help(ai.run_examples)` and `help(ai.run_recipe)`.
The [AICore tutorial](../../../docs/source/tutorial/aicore.rst) links these
entry points from the documentation site.

For repeated local processing with persistent sessions:

| Script | Functionality and output |
| --- | --- |
| `rmbg_background_removal.py` | One RMBG session for many images, original RGB plus predicted alpha as RGBA PNG |
| `lightglue_feature_matching.py` | One ALIKED detector and LightGlue matcher for a sequence, adjacent matches/keypoints/scores as NPZ |
| `sam3_prompt_segmentation.py` | SAM text/point/box segmentation or text-initialized frame tracking, masks/boxes/scores as NPZ |
| `querysplat_reconstruction.py` | Ordered multiview prediction, optional LPIPS/TTO refinement, Gaussian PLY and per-view float renders |

The QuerySplat tool writes `refinement.npz` losses as a numeric `(steps, 3)`
matrix with columns `l1`, `ssim`, `lpips`; load it with
`numpy.load(path, allow_pickle=False)`. The reported losses precede each
optimizer update, while exported Gaussians and renders use the final update.

For an explicit CPU-only, single-view Q8 refinement, give the tool one local
image and keep the registered learning rate and LPIPS weight:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m cloudViewer.examples.aicore.querysplat_reconstruction view.png \
  --encoder multi_view_recon_models/vggt-omega-1b-512-q8_0.gguf \
  --decoder querysplat_models/querysplat-paper-q8_0.gguf \
  --lpips querysplat_models/lpips-vgg-f32.gguf \
  --steps 2 --device cpu --threads 4 --output-dir ./single-view-tto
```

This deliberately changes the input group to one view; it is not the registered
four-view example or evidence for low-memory Vulkan refinement. It can take
tens of minutes and substantial host RAM. Omit `--visualize` for headless
execution; inspect the saved float renders and refined Gaussian PLY afterward.
The scoped public API test and unchanged numerical comparator are documented
in [the AICore test guide](../../../python/test/aicore/README.md).

Each accepts explicit native model IDs from `batch_task.py list`; its `--help`
describes arguments. Select compatible detector/matcher models and a SAM model
supporting the requested prompt/tracking mode. Unsupported model capabilities
remain native errors. Output directories must be new to preserve existing data.

## Result visualization

Every `<task>_inference.py`, `task.py`, `batch_task.py run` and the four
persistent-session tools accept `--visualize`. Close each image or 3D window to
continue to the next result. Inference and exported arrays are identical when
the option is omitted; preparation and catalog listing open no windows.

```bash
python examples/Python/aicore/yolo_inference.py --visualize
python examples/Python/aicore/depth_inference.py --visualize
python examples/Python/aicore/batch_task.py run --tasks aliked,lightglue \
  --models default --output-dir ./matching --visualize

# Inspect an existing batch without downloading or rerunning any model.
python examples/Python/aicore/visualize_results.py ./results/run-*/report.json \
  --max-points 200000
```

| Result | Display |
| --- | --- |
| Detection, oriented boxes, OCR, tables, faces, prompts and pose | Original image with pixel-coordinate boxes, polygons, labels, masks and keypoints |
| ALIKED/LoMa features and feature matching | Keypoints or adjacent image correspondences; matching exports retain both coordinate arrays and their image sizes |
| Depth, confidence, sky, semantic labels, matte and calibration | Separate color maps, categorical labels, foreground composition and vector maps |
| Classification, attributes, tags, language and relations | Terminal text summary and top class probabilities; relation overlays when available |
| Generated meshes | Native mesh viewer, vertex colors and available UV textures |
| Multiview reconstruction | World point cloud and camera coordinate frames |
| Gaussian predictions | Sampled center point preview; QuerySplat's actual rendered views are displayed separately |
| OpenPCDet | Intensity-colored LiDAR points, numeric color legend and oriented 3D detection wireframes |

`visualize_results.py` reuses the wheel's `geometry.Image`, `ccPointCloud`,
`ccMesh`, `LineSet` and `visualization.gui`; existing Pillow draws
the image annotations. No plugin process or additional dependency is needed.
`image_visualization.py` owns image panels, while `geometry_visualization.py`
owns geometry adaptation. Display sampling bounds the point buffer only and
does not modify saved predictions. These windows require a working graphics
context; batch execution with `--no-visualize` remains suitable for headless
environments. Text arrays and embeddings are terminal diagnostics, not accuracy
metrics; Gaussian center previews do not implement Gaussian splatting.

Detection and oriented-box `labels` contain one name per output instance, in
the same order as `detections` or `boxes`; they are not indexed by `class_id`.
The image overlay also handles nested detection results such as Grounding,
both as live Python objects and as saved JSON/NPZ reports.

Dense face 3D landmarks use the same finite, sampled point-cloud preview in
their native coordinates; no world calibration is inferred. Depth-only results
are image panels unless the task also returns 3D points and camera geometry.

Typed results from an existing session can use the same display functions:

```python
from cloudViewer.examples.aicore.visualize_results import show_result

# rgb is the caller's RGB uint8 image and result is a public typed result.
show_result(result, images=[rgb], title="Detection result")
```

```python
import cloudViewer as cv

# All tasks: discover capabilities and run a recipe without copying a model table.
for task in cv.aicore.tasks():
    recipes = [r for r in cv.aicore.example_catalog() if r["task"] == task]
    print(task, [(r["id"], r["session"], r["method"]) for r in recipes])

row = cv.aicore.run_recipe(
    "aliked/aliked-n16rot-f16.gguf", input_paths=["photo.jpg"],
    device="cpu", session_options={"threads": 4}, output_dir="local-results")

# Batch output is JSON plus owned lossless arrays; loading never executes pickle.
import numpy as np
for path in row["outputs"]:
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as arrays:
            print({name: arrays[name].shape for name in arrays.files})
```

`run_examples()` and `run_recipe()` preserve each run under a fresh `run-*`
directory with `report.json`, per-recipe result JSON and optional `arrays.npz`.
Errors carry partial results through `ExampleRunError.results`; batch
`--keep-going` continues but still returns nonzero if any item failed.
An explicit `session_options={"threads": 4}` also applies to auxiliary
detector, descriptor and OCR sessions in the selected recipe.
This is functional demonstration, not release accuracy certification. Use
[`python/test/aicore`](../../../python/test/aicore/README.md) for independently
visible pytest cases and the existing numerical acceptance gate.

Registered task demonstrations (snapshot of the tested wheel; `list` is authoritative):

| Task | Explicit operations shown in the linked task file |
| --- | --- |
| [`aliked`](./aliked_inference.py) | `AlikedSession.extract()` |
| [`anycalib`](./anycalib_inference.py) | `AnyCalibSession.run()` |
| [`attribute`](./attribute_inference.py) | `AttributeSession.infer()` |
| [`deeplsd`](./deeplsd_inference.py) | `DeepLsdSession.extract()` |
| [`depth`](./depth_inference.py) | `DepthSession.infer()` |
| [`dfine`](./dfine_inference.py) | `DfineSession.detect()` (boxes/masks), `DfineSession.detect_oriented()` (RiO rotated boxes in pixels, angles in radians) |
| [`facedetect`](./facedetect_inference.py) | `FaceSession.analyze()`, `FaceSession.detect()`, `FaceSession.landmarks()` |
| [`florence2`](./florence2_inference.py) | `VisionLanguageSession.infer()` |
| [`gaussian`](./gaussian_inference.py) | `GaussianSession.infer()`, `GaussianResult.export_ply()` |
| [`gkd`](./gkd_inference.py) | `GkdSession.detect()` |
| [`grounding`](./grounding_inference.py) | `GroundingSession.infer()` |
| UPN learned-prompt proposals (same grounding example) | `GroundingSession.propose()`; select `--model grounding_models/upn-large-source-f32.gguf --mode coarse` or `--mode fine`. Optional `--score-threshold` and `--iou-threshold` preserve explicit zero values. Zero IoU disables NMS. Current-candidate wheel and GPU acceptance remain pending. |
| [`instantmesh`](./instantmesh_inference.py) | `InstantMeshSession.generate()` |
| [`lightglue`](./lightglue_inference.py) | `LightGlueSession.match()` |
| [`lingbot`](./lingbot_inference.py) | `LingbotSession.infer()` |
| [`llm`](./llm_inference.py) | `LlmSession.generate()` |
| [`loma`](./loma_inference.py) | `LomaDetectorSession.detect()`, `LomaDescriptorSession.describe()`, `LomaMatcherSession.match()`; composed recipes retain compatible detector/descriptor dependencies |
| [`multi_view_recon`](./multi_view_recon_inference.py) | `MultiViewReconSession.infer()`, `MultiViewResult.evaluate(gt_scene_dir)` |
| [`ocr`](./ocr_inference.py) | `OcrSession.infer()` |
| [`openpcdet`](./openpcdet_inference.py) | `OpenPCDetSession.detect()`, `OpenPCDetSession.detect_scene()` |
| [`querysplat`](./querysplat_inference.py) | `QuerySplatSession.infer()`, `render()`, optional `run_tto()`, `export_ply()` |
| [`reid`](./reid_inference.py) | `ReidSession.embed()` |
| [`relation`](./relation_inference.py) | `RelationSession.infer()` |
| [`rfdetr`](./rfdetr_inference.py) | `RfdetrSession.detect()` |
| [`rmbg`](./rmbg_inference.py) | `RmbgSession.infer()` |
| [`sam3`](./sam3_inference.py) | `SamSession.segment()`, tracker initialization/propagation/refinement/reset |
| [`sam3d`](./sam3d_inference.py) | `Sam3DSession.generate()` |
| [`table`](./table_inference.py) | `TableSession.infer()` |
| [`tagging`](./tagging_inference.py) | `TaggingSession.infer()` |
| [`trellis`](./trellis_inference.py) | `TrellisSession.generate()` |
| [`vlx_seek`](./vlx_seek_inference.py) | `VlxSeekSession.infer()` |
| [`wevisone`](./wevisone_inference.py) | `WeVisOneSession.infer()` |
| [`yolo`](./yolo_inference.py) | `ReidSession.embed()`, `YoloSession.classify()`, `YoloSession.depth()`, `YoloSession.detect()`, `YoloSession.detect_oriented()`, `YoloSession.pose()`, `YoloSession.segment()`, `YoloSession.semantic()` |

## Task commands

Every `<task>_inference.py` is a direct API walkthrough: model preparation,
explicit session construction, named method arguments, result export and
optional visualization appear in that file. Shared `_common.py` handles only
CLI options, verified sample I/O and existing output/viewer adapters. It never
constructs a model session or dispatches inference. `batch_task.py` is the
single matrix tool; `task.py` runs one exact native recipe with JSON overrides.

With no `--recipe`, a direct example runs the first native default for its task.
It does not run all defaults. Use `--list` to inspect model roles and select
another recipe explicitly. The smallest complete pipeline for some tasks still
requires substantial memory; inspect the catalog before selecting those tasks.
Repeated `--input` values reuse the loaded session for independent images;
matching/reconstruction treat them as an ordered group, and SAM tracking treats
them as consecutive frames. OpenPCDet scene fusion expects points plus scene
metadata. No input override means explicitly preparing the registered fixtures.

```bash
python examples/Python/aicore/yolo_inference.py --list
python examples/Python/aicore/batch_task.py prepare --tasks yolo --models default
python examples/Python/aicore/aliked_inference.py \
  --input photo.jpg --device cpu --output-dir ./local-features \
  --maximum-keypoints 2048 --detection-threshold 0.25
python examples/Python/aicore/lightglue_inference.py \
  --input first.jpg --input second.jpg --device vulkan --save-preview
python examples/Python/aicore/sam3_inference.py \
  --recipe sam3-visual/sam2.1_hiera_tiny_q8_0.gguf --track \
  --input first.jpg --input second.jpg --points '[[100,100]]' \
  --refine-points '[[110,110]]' --device vulkan --threads 4 --save-preview
python examples/Python/aicore/dfine_inference.py \
  --recipe dfine-obb/rio_detr_n_dota_1_ss-source-f32.gguf \
  --input harbor.png --device cpu --output-dir ./rotated-results \
  --threshold 0.25 --top-k 100 --class-ids '[6]' --iou-threshold 0.4
python examples/Python/aicore/batch_task.py run --tasks dfine \
  --models 'rio_detr_*.gguf' --keep-going --device vulkan \
  --session-options '{"threads":4}' --output-dir ./rio-matrix
```

YOLO source-export recipes use the fixed model export canvas
(`letterbox_auto=False`), matching their upstream adapters. Source segmentation
uses `mask_policy=2` to resize probabilities before thresholding. Direct
`YoloSession` callers can select these same options; the existing automatic
rectangle and nearest-mask defaults remain available for other models.

YOLO also exposes the native session option
`attention_accumulation="upstream"|"f32"`. The default is `"upstream"`;
`"f32"` requests F32 accumulation for the two PSA matrix products without
changing weight or activation storage. The read-only
`session.attention_accumulation` property reports the loaded native request
and raises `RuntimeError` after close. Pass
`--attention-accumulation f32 --threads 4` to a direct YOLO example.
For `task.py` or `batch_task.py`, use the corresponding JSON session options. On the pinned YOLO26 nano F16 bus-image comparison,
this option passes the existing Vulkan score-error gate; Q8 still fails on
CPU and Vulkan. This selected result does not qualify every YOLO head,
backend or input dataset, and does not qualify the other default model choices.

Use `--help` for named task parameters and `--list` for registered recipe IDs.
Read each task file for the explicit pybind calls; method support depends on the
chosen model head. A recipe from another task is rejected before preparation.
For SAM2 tracking, `--initial-mask mask.png` can replace the initial point/box
prompt. The grayscale uint8 mask seeds an instance; the first saved mask is
that input mask and the next frame runs propagation. `refine_instance()` updates
tracker state, while `segment_tracked_frame()` still needs explicit points or
a box to produce a prediction for the current frame.
All task commands work from arbitrary working directories with the package
installed. Imports stay at the top of each module. Every task supports running
without arguments: the native catalog prepares its small available default
and task-specific sample, then the existing viewers display the input and result.
`--threads` defaults to 4 (maximum 6). `--no-visualize` runs without windows;
`--output-dir` exports results, and `--save-preview` explicitly exports PNG/PLY
previews. No prediction files or temporary result directories are created by
default. Saved arrays own their memory after session close.
The receipt's `elapsed_ms` is elapsed time since asset preparation began; it is
not an isolated kernel benchmark. Native stage timings remain in result.json.


### Three-dimensional and non-image inputs

FreeSplatter is registered as **gaussian** (the Python session is
`GaussianSession`). It consumes images but returns 3D Gaussian parameters,
not an image-classification result. The example first displays the input views,
then bounded center points and camera-space depth maps. `estimate_poses()` uses
the native pose estimator; depth is measured along each recovered camera's Z
axis. The default uses the smallest Q8 model, Object-2DGS, and the official
four-view GSO castle with transparent pixels composited white. Scene recipes
use the official FreeSplatter ScanNet++ view pair and remain available through
`--recipe gaussian/freesplatter-scene-q8_0.gguf`.
Explicit export also writes the full Gaussian PLY. Center
points are a geometry preview, not a Gaussian rasterizer.

The Gaussian preview decodes SH colors and filters opacity even with an older
wheel that lacks camera recovery. Point, depth and PLY export filtering share
`--opacity-threshold` (default `0.05`, matching qFreeSplatter); the preview keeps
up to 500,000 points. Depth and camera visualization require a wheel exposing
`GaussianResult.estimate_poses()`. Input decoding uses public `cv.io.read_image`
so an older private `_read_image` signature cannot break direct examples.

Native Gaussian file loading also composites alpha on white before resizing,
so the plugin and Python example consume the same object backgrounds. The local
four-view Object-2DGS Q8 comparison produced bit-identical plugin/Python fields
on CPU and CUDA. This checks the two callers, not independent model accuracy. F32
matrix products request the shared strict-F32 path to avoid implicit GPU
operand conversion to F16. The scene F32 output has been checked against the
pinned upstream transformer on CPU, CUDA and Vulkan; this does not qualify every
model, quantization, input size or the complete Gaussian rasterizer.
CUDA uses chunked F32 attention for F32 and quantized models because its flash
attention kernel otherwise stages K/V as F16. The depth preview projects visible
centers into each recovered camera and keeps the nearest depth per pixel; it is
a sparse point-depth preview, not alpha-composited Gaussian rendering. Camera
markers are excluded from this view so they do not dominate its framing.

The Linux wheel uses the existing CUDA runtime bundler when
`AICore_BUNDLE_CUDA_RUNTIME=ON`. Its runtime must match the build toolkit;
finding an older system library with the same SONAME is insufficient. Check
`cv.aicore.is_device_available("cuda")` on the installed wheel, not only the
build configuration flags.

Remaining acceptance: the full Gaussian model/precision matrix still needs
independent upstream references, and the complete Qt 5/Qt 6 application flows
remain unqualified. Scene F16/Q8 runs and successful recipe execution do not
replace those numeric gates. VLX-Seek real-model execution is explicitly
excluded from this acceptance scope at the user's request.

Default inputs follow the task: GKD uses its official cat keypoint image,
RMBG uses the same foreground subject, tagging uses an official RAM demo,
person/vehicle attributes and ReID use object crops, oriented detection uses
the harbor image, and single-object 3D generation uses the transparent
Image2Mesh sample. OCR, face, matching, LiDAR and language tasks retain their
own document, face, view-pair, point-scene and vision/text fixtures. Sample
URLs, SHA-256 values and recipe mappings remain in the shared native catalog.

```bash
# FreeSplatter: smallest registered Q8 model and four matching object views.
python examples/Python/aicore/gaussian_inference.py --device vulkan \
  --threads 4 --save-preview --output-dir ./freesplatter
# Point-cloud input, no image decoder: float32 KITTI XYZ + intensity.
python examples/Python/aicore/openpcdet_inference.py --device vulkan \
  --threads 4 --save-preview --output-dir ./lidar
# Text-only, no image input or visual projector.
python examples/Python/aicore/llm_inference.py \
  --recipe llm-text/qwen2.5-0.5b-instruct-q8_0.gguf \
  --messages '[["user","Say hello in one short sentence."]]' \
  --max-tokens 32 --device cpu --threads 4 --output-dir ./text
# Multi-view geometry, or interactive FreeSplatter center preview.
python examples/Python/aicore/multi_view_recon_inference.py --device vulkan --save-preview
python examples/Python/aicore/gaussian_inference.py --device vulkan --visualize
# One selected matrix including image, point and text tasks.
python examples/Python/aicore/batch_task.py run --tasks gaussian,openpcdet,llm \
  --models default --device auto --session-options '{"threads":4}' \
  --output-dir ./mixed-results
```

For local LiDAR, pass `--input cloud.bin --point-dimension 4`; columns and
normalization must match the chosen model. Camera/LiDAR fusion recipes instead
need `--input cloud.bin --input scene.json` with the registered calibrated
float32 NHWC camera arrays and transforms. AnyCalib accepts its reference NPZ
or a 322x322 RGB image, converted explicitly to contiguous float32 CHW `[0,1]`.
These are distinct contracts; image readers cannot substitute for them.
QuerySplat defaults to inference only (`--steps 0`). Its optional TTO path is
shown in code but is not implied to fit a small-memory machine or to have
passed numerical acceptance. Generation steps, prompts, quantization and
image counts can change runtime memory even with the same model file.

## Interactive result inspection

The examples reuse the wheel's `visualization.gui` (ImGui) and Filament scene.
The view selector keeps source images, overlays, scalar maps and 3D results in
one window. Images support wheel zoom and drag-to-pan; 3D scenes support orbit,
fly and reset. No separate GUI package is needed.

LiDAR boxes use the native recipe's KITTI or nuScenes class names, class colors
and confidence labels. The sidebar filters classes and confidence, controls
point size and box/label visibility, and lists detections. Selecting a detection
shows its center, dimensions and heading; double-clicking focuses the camera.
The intensity color bar uses the same range as the displayed points. Camera
images in fusion examples remain source images: metric 3D boxes are not drawn
as pixel coordinates without calibrated projection.

Image detections support confidence and class filters, box/mask/label toggles,
and a detection list with double-click zoom. Dense OCR/layout output defaults
to boxes with selectable text details to keep the document readable; all text
labels can be enabled. Unicode labels use the system font choices from the
existing non-English visualization example when those fonts are installed.
Feature matching opens the paired match view. QuerySplat exposes prediction and
TTO geometry separately when refinement is present, with their own scalar-map
legends. A missing TTO result is not represented as a completed refinement.

Scalar maps display their range; depth is marked in metres only when the result
reports metric depth. TRELLIS coarse meshes may have no predicted colors;
textured results retain their base RGB or texture. Text, probabilities,
embeddings and timings are printed to the terminal, not rendered as summary
images. All result and preview writes remain explicit opt-in operations.

### Visualization audit and remaining acceptance

The compact viewer layout follows the repository's GUI examples and Open3D-ML:
mouse controls and data selection use the native collapsible sidebar,
interaction hints stay in the footer, and class filters, detection selection
and object details share the sidebar. Display properties include background
color and point size; image-only controls follow the active view. Source images, depth maps and reconstruction views remain selectable
without opening separate windows. View changes preserve native widget ownership
through `StackedWidget` rather than replacing and destroying live controls.

All Python session constructors and example commands default to `device="auto"`.
The native AICore runtime owns discovery and selection: CUDA-enabled builds try
CUDA, Vulkan, then CPU; release builds without ggml CUDA try Vulkan then CPU on
Linux/Windows, and Metal then CPU on macOS. `BUILD_CUDA_MODULE` does not enable
ggml CUDA. Explicit unavailable devices fail instead of silently changing the
request. Inspect `cv.aicore.devices()` and `cv.aicore.auto_device_order()` on the
installed wheel; device availability alone does not certify every model's
numerical accuracy or optional CUDA-only mesh stages.

Headless wheels (`BUILD_GUI=OFF`) support `--no-visualize` and explicit exports.
Interactive use requires a GUI-enabled wheel; GUI bindings are loaded only when
a window is opened.

The 2026-12-08 audit covered the 32 registered task display paths. Real saved
results were replayed for 28 task families, with separate mesh checks for
InstantMesh and new default-step CUDA runs for SAM3D and TRELLIS. VLX-Seek
real-weight execution was excluded by request. These are presentation checks;
they do not establish the accuracy of every model/precision or every backend.

The GUI checks exercised real LiDAR labels/filtering, YOLO image filters,
semantic masks, OCR selection/zoom, Gaussian source/depth/point views and the
three single-object geometry families. Default OpenPCDet and Gaussian runs
were also checked in an empty working directory for unwanted output files.
The smaller/default profile is not a promise that every task finishes quickly
on CPU; SAM3D and TRELLIS use complete generation steps, not an empty one-step
approximation. An initial single-step SAM3D diagnostic produced no occupied
cells; the complete 25-step run produced nonempty geometry.

Outstanding acceptance remains explicit:

- Run the complete independent upstream model/precision matrix and the native
  validation gate on all affected backends; do not treat replay or interface
  tests as accuracy evidence.
- Exercise every recipe variant, including textured/cascade generation,
  fusion camera projection, full SAM3D mesh decoding and real QuerySplat TTO.
- Complete Qt 5/Qt 6 application workflows. The available Qt 6 tree references
  deleted source/SDK paths; a syntax check is not a full application gate.
- Validate non-English fonts on Windows and macOS. Hosts without a suitable
  font retain the packaged Latin font and terminal text.


### Follow-up wheel and native viewer audit (2026-12-08)

The follow-up fixed missing Pillow installation metadata and bundles the
existing Roboto font/license in headless AICore wheels for PNG exports. Instance
mask and pose overlays now follow the same score/class filters as their boxes.
Resetting an image view synchronizes the zoom field, and rebuilding a filtered
selection clears stale details. Compact views keep the focus action visible,
avoid empty OCR class sections and use larger image labels. Image and 3D
labels have contrasting backplates so dense scene colors do not hide text.

The native `SceneWidget` label projection previously subtracted the viewport
origin from absolute screen coordinates. Views with a toolbar or sidebar could
therefore show class labels displaced from their 3D boxes. The owning renderer
now adds the viewport origin. The focused Linux GUI regression projects a known
world point into two offset viewports and checks the rendered text position;
it requires a GUI wheel, `DISPLAY` and `CLOUDVIEWER_TEST_RUN_HEAVY=1`.

The full-catalog interface run passed 2,591 cases and skipped 3,915 asset/inference
cases; this is not full numerical acceptance. A separate fresh environment
checked installed example sources, all inference entry-point help commands,
native automatic selection, no-output inference and explicit PNG export. These
checks do not replace the outstanding upstream, platform and application
acceptance listed above. Dense 3D labels can still overlap in some camera views;
class filtering, detection selection and focus controls remain available.


The audit also caught a locally assembled GUI/CUDA wheel containing a headless
CPU fallback module: hiding CUDA caused import to fail despite `BUILD_GUI=True`.
Both compiled variants must retain the same GUI features. The installed-wheel
binding tests now hide CUDA in a subprocess and verify that import and GUI
capabilities match the wheel metadata. Keep the canonical CPU/CUDA build passes
on the same feature configuration; the presence of a CPU module alone does not
prove it is a compatible fallback.


Audit interruption: the checkout changed during final packaging, including the
`map_anything` to `multi_view_recon` migration and unresolved merge conflicts.
The counts above describe the earlier installed snapshot. The GUI-capable CPU
fallback rebuild was stopped to avoid a mixed-revision wheel. Rebuild and
revalidate the resolved checkout before treating the final wheel, native label
contrast change or the full current task catalog as accepted.


### Resumed acceptance (2026-12-08)

After the merge conflicts were resolved, the viewer moved mouse controls and
data selection into the native sidebar used by Open3D-ML. The scene uses a white
background by default with a background color editor. Each 3D label includes
the detection index shown in the list; selecting a detection thickens its box.
The native renderer places overlapping labels in nearby free screen-space
slots with leader lines to their original world anchors. Labels outside the
view frustum are omitted; when the viewport cannot fit more text, the complete
filtered detection list remains available.

CPU, Vulkan and CUDA full-matrix preflight was repeated with VLX-Seek excluded.
All three stopped before inference on the same 55 scenario definitions across
17 tasks that lack a qualifying independent numeric reference or threshold.
The raw reports are local build evidence, not passing numerical acceptance.
Do not bypass these failures by calling backend parity upstream truth or by
weakening the strict gate.

Wheel packaging now imports the staged CPU fallback with CUDA hidden before
creating the wheel and checks its GUI support against the package metadata.
A mixed GUI/headless pair fails packaging instead of reaching users.

The resumed review also corrected six shared sample entries that still named
`map_anything` after the task migrated to `multi_view_recon`. The existing native
catalog contract exposed the mismatch; the wheel catalog test now rejects
sample owners absent from the public task list. Building the complete fast
test prerequisites exposed a missing ggml link on the PNG contract target,
which compiles the shared GGUF-reading utilities. After both corrections, the
Vulkan/CPU fast selection passed 98 tests and the CUDA build passed 128 tests,
each with 5 explicit model/reference skips. The PNG checks also passed
separately with Qt6.

Gaussian F16 validation exposed extra activation rounding in linear layers
and attention, beyond the model's weight rounding. The owning graph now keeps
F32 activations for F16/F32 weights, including bounded F32 attention on CUDA.
The focused scene F32 and F16 comparisons pass the existing cosine and row-error
gates on CPU, Vulkan and CUDA. An independent PyTorch reference using the
checkpoint's 145 rounded F16 linear matrices also agrees on all three backends.
This evidence covers that scene checkpoint, not every Gaussian architecture or
quantization. The separate six-model F16/F32 Vulkan recipe run passed 12 checks;
those checks establish executable inference, not independent numerical parity.

The result viewer was checked at 1280x800 and 800x600, including filtering,
selection, focus and repeated image/3D transitions. Each navigation row now owns
its Re-center button, so image zoom controls fit the sidebar. The no-argument
Gaussian example displayed its input, point cloud and depth views without
creating output files. Offset and overlapping-label rendering passed repeated
native Qt5 and Qt6 checks; these do not constitute complete Qt application
workflow acceptance.

The final CUDA/GUI wheel was reinstalled into the original
`venv-cuda-r28` acceptance environment. Normal import and import with both CUDA
and Vulkan hidden passed; the latter loaded the GUI-capable CPU module and
reported CPU automatic selection. Four real offset/overlap label-window tests
and four runtime contracts passed after reinstall. An additional crowded-anchor
probe displayed all 24 labels without overlap; with 64 requested labels it
displayed the 54 that fit the viewport and suppressed the remainder. The viewer's
filtered detection list retains access to the complete result.

The installed CUDA six-model float sweep remains failed evidence: two runs each
hit a device-weight allocation failure while a separate OCR process consumed
shared GPU memory. An isolated object-F32 retry passed, but an isolated scene-F32
retry still failed allocation. These runs do not establish a complete CUDA
matrix or a performance result. Gaussian Q8 accuracy, full independent numeric
references, full Qt application workflows, and native Windows/macOS acceptance
remain open. The packaged snapshot excludes concurrent YOLO changes made after
packaging; validate and repackage those separately.

Local resumed-acceptance reports and screenshots are under
`/tmp/opencode/aicore-resume-20261208/`; these disposable paths are evidence
locations for this run, not runtime dependencies.

The 2026-12-09 follow-up supersedes the CUDA allocation failure above: the
installed CUDA wheel completed the isolated six-model Gaussian F16/F32 sweep
(12 checks). This is executable-inference evidence, not full numerical or
performance acceptance. A newly packaged Vulkan/CPU GUI wheel was installed in
a fresh acceptance environment and passed 116 binding checks, 7 tracking checks
and 9 YOLO checks. Its CPU extension exposes the GUI bindings, and its automatic
device order is Vulkan then CPU. The wheel SHA-256 is
`ed0202e7fb1c2db813724cd384fea1bdbe565ee9917d71589d948d009ae3b809`;
the packaged and installed AICore runtime SHA-256 is
`f24d61f556f99fd73897590265cb2abcd23db481e9b398b2fedecead710b1dfe`.
This identifies the tested snapshot; later concurrent source changes require
their own packaging and verification.

Complete consistency acceptance remains open. The full manifest accuracy audit
still rejects scenarios that have only backend parity or output invariants;
VLX-Seek remains excluded at the user's request. Gaussian Q8 comparisons against
the pinned original PyTorch graph verify all 199 stored weight tensors. Scene
and object-2dgs pass the existing CPU thresholds, while object fails on CPU,
CUDA and Vulkan. A temporary CPU diagnostic replacing Flash Attention with
bounded F32 attention reduced the object maximum row error from 0.03419 to
0.01032, still above 0.01; that diagnostic is not a shipped graph fix. The
Gaussian metric selectors now explicitly address the stdout JSON record,
avoiding ambiguous duplicate metrics from the saved report.
The repeated CPU matrix also detected a concurrent sample-catalog change, so
its overall receipt remains invalid even where individual numerical rows pass.

Four Qt5 MultiViewRecon suites and its parity-runner contract passed. The
rebuilt plugin's dialog was opened and closed through the application RPC,
but a complete import/inference/scene/export/replay/graceful-shutdown workflow
has not passed. Matching Qt6 application and native Windows/macOS acceptance
also remain unverified. Follow-up reports, JUnit results, artifact identities
and diagnostics are under `/tmp/opencode/final-consistency/`.

The multi-view reconstruction example uses the native ImGui/Filament result
window with a frame selector, previous/next actions, an input thumbnail, and
separate Scene/Camera tabs. Its display selector includes input images,
camera-Z depth (ray distance for MapAnything), confidence, masks and each
available world/local XYZ pointmap component. Scalar panels include matching
color legends. Scene controls provide per-view or combined point clouds,
RGB/view/depth/confidence colors, a confidence percentile filter, camera
frusta, camera axes and an ordered camera path. The Camera tab shows the
selected camera position, calibration when published, the camera-to-world
matrix, and a look-through action. DUSt3R has no pose head; its shared-frame
pointmaps are displayed without inventing camera poses. Models without a
calibration head use an illustrative frustum only and export empty intrinsics.

Run `python examples/Python/aicore/multi_view_recon_inference.py` for the cached
small default with automatic device selection. Add `--output-dir <directory>`
to export complete dense arrays, per-view and combined PLY clouds, and
`cameras.json` with raw poses, camera-to-world/world-to-camera matrices,
`fx, fy, cx, cy` calibration when available, and coordinate conventions.
`--save-preview` additionally saves PNG panels and display-sized PLY previews.
The window's **Export reconstruction...** action writes these results only
after choosing an export destination. Default viewing creates no result files;
summary text remains in the terminal. The updated wheel must be reinstalled
for encoded-pose models: camera decoding belongs to `MultiViewReconSession`.

Multi-view visualization acceptance for this update: real DUSt3R no-argument
startup and VGGT-Omega inference on CPU/CUDA/Vulkan passed; native frame/map
switching, camera navigation, 800x600 layout, and explicit dense export were
exercised. Pi3/MapAnything/VGGT/DUSt3R coordinate and padding cases are covered
by synthetic tests. These functional checks do not establish full-family
upstream numerical accuracy. The strict selected-model gate currently stops
before execution because the existing `multi_view_recon` structural scenario
has no independent numerical threshold; its CPU/CUDA/Vulkan reports and the
visualization evidence are under `/tmp/opencode/multiview-20261208/`.

The final installed CUDA wheel includes both updated CPU and CUDA Python
extensions. Camera decoding and native GUI/export were rechecked after
installation, including CPU fallback with CUDA devices hidden. Wheel identity
and focused test reports are retained alongside the visualization evidence.

### Shared settings and sequence replay acceptance (2026-12-08)

Pi4 and Lingbot sequence inference, owned camera/track arrays and finite valid
geometry were exercised on CPU, Vulkan and CUDA, including the official Pi4
BMX clip. A real TRELLIS fine Q8 mesh was used to exercise all six display
modes. The standalone scene editor and embedded settings, timeline controls,
camera following, complete exports and saved scene reopening were checked in
native ImGui windows. Single/coincident point rendering and transparent point
materials were repaired in their existing Filament owners and checked in both
wheel variants. Thin and wide LineSet buffers now preserve uniform colors,
including camera frusta and mesh wireframes on a white background. Native
StackedWidget/TabControl mouse routing now follows the displayed page, and the
replay timeline captures pointer drags. The regression reproduces hidden-page
interception in the previous wheel. Evidence is under `/tmp/opencode/replay-20261208/`.

These checks establish the tested functionality, not independent upstream
numerical accuracy or pixel equivalence with the Qt renderer. The strict
Pi4/Lingbot CPU, Vulkan and CUDA gates stop at the existing manifest accuracy
contract: six scenarios lack structured numerical thresholds. Full upstream
model/precision, native Windows/macOS and complete Qt application workflow
acceptance remain open; no gate was weakened to bypass those requirements.


### Stateful tracking without OpenCV

`cloudViewer.aicore.TrackingSession` uses the same model-free native tracker
as qYOLO and qAnyLabeling. Choose `bytetrack`, `botsort`, `ocsort`,
`deepocsort`, `fasttrack` or `tracktrack`; original flat tracker YAMLs can
also be loaded with `TrackingConfig.from_yaml(path)`.

```python
import numpy as np
import cloudViewer as cv

config = cv.aicore.TrackingConfig("botsort")
with cv.aicore.TrackingSession(config) as tracker:
    detections = np.array([[40, 40, 20, 20, -10, .95, 3, 0]], dtype=float)
    result = tracker.update(detections, source_id=123, generation=1)
    boxes = result.boxes
    tracker.update(np.empty((0, 8)))  # Advance an empty frame.
    tracker.reset()                  # Start a new sequence, IDs included.
```

Input rows are `(cx, cy, w, h, angle, score, class_id, idx)` in original
pixels; `angle=-10` selects axis-aligned boxes. Returned owned float64 rows
append `track_id`, preserving int32 identities exactly. Optional `image`
accepts borrowed uint8 gray/RGB/RGBA arrays, including padded rows. Native
`sparseOptFlow`, `orb`, `sift` and `ecc` GMC need no OpenCV. Optional
`embeddings` are finite `(N,D)` object-appearance features; `recoveries` are
`(M,8)` loose-NMS boxes for TrackTrack. Image/embedding dimensions stay fixed
until reset. `cancel()` suppresses results and requires reset before reuse;
`close()` waits for active calls. Results remain valid after closing.

Association/GMC execute on CPU; the caller's detector/ReID sessions select
their own supported inference backend. This API loads no model and does not
add catalog/download ownership. Video decoding remains the caller's choice.
An independently enabled SAM3D PBR build may still need OpenCV for inpainting.

The same AICore build can include CPU, CUDA and Vulkan inference backends;
choose the detector/ReID device per session. `ReidSession.device` reports the
actual encoder backend and raises after closure. Association/GMC remain CPU
operations when appearance embeddings come from either GPU backend.

### Gaussian and Qt application follow-up (2026-12-09)

The Gaussian reference now evaluates the pinned original transformer in F64,
matching the existing qFreeSplatter `hf_dump.py` oracle. It still verifies all
199 GGUF tensors against the original checkpoint at the stored weight
precision; the cosine floor of 0.9999 and maximum normalized row error of 0.01
are unchanged. CPU/CUDA/Vulkan attention retains F32 operands in bounded query
chunks, with contiguous head batches for Vulkan. The GPU 2DGS graph additionally
uses short F32 dot products with balanced partial sums; CUDA normalization uses
the existing strict F32 reduction hint. These reductions are selected by the
published 2DGS output layout, not a model filename or quantization exception.

The actual Qt5 application completed a Pi4 Q8 CPU workflow using four sampled
frames of the pinned BMX video: inference, depth/camera insertion, progressive
point-cloud replay, frame stepping, PLY and `pi4_scene_v1` ZIP export, and normal
application exit. The exported archive passed CRC verification and contains
four finite camera-to-world poses. This supersedes the earlier uncompleted
Qt5 Pi4 workflow only; it does not establish acceptance of every plugin or the
complete Qt6 application. The Pi4 model dialog exceeds the tested desktop
height, and qAnyLabeling cannot load without its Qt5 PDF dependency.

Full independent numerical coverage and native Windows/macOS acceptance remain
open. Current numerical receipts and the Qt5 workflow receipt are retained under
`/tmp/opencode/aicore-align-20261209/`. These paths identify disposable local
evidence, not runtime dependencies. Previously tested wheel identities above
remain scoped to their packaged snapshots; this Gaussian follow-up needs a
newly packaged and installed wheel before claiming installed-wheel acceptance.

The final native runtime then passed the stored-precision Gaussian Q8 graph
parity gate on CPU,
CUDA and Vulkan: three models per backend, two fresh processes per model, with
199 source weights checked at stored GGUF precision. The worst observed cosine
was 0.999940 and the worst normalized row error was 0.008766, within the
existing 0.9999 / 0.01 limits. These comparisons use the quantized candidate
weights in the reference graph; original-checkpoint Q8 accuracy remains open. The
release-manifest audit still reports 52 non-VLX scenarios without independent
numeric contracts; native Windows/macOS, full Qt application acceptance and
the newly rebuilt installed-wheel snapshot remain open.

The current Qt5 qAnyLabeling target was subsequently rebuilt with the existing
optional-QtPdf configuration. Its ELF dependencies no longer include QtPdf;
the actual application registered its action, opened and closed the annotation
workspace, and exited normally. This supersedes the obsolete-plugin loading
failure above. The receipt is `gui/current-plugin-receipt.json` under the same
local evidence directory; it covers plugin loading and workspace lifetime only.

The follow-up Linux CPU/Vulkan GUI wheel includes the Gaussian changes and the
current YOLO catalog snapshot. Installation checks confirm GUI/rendering bindings
in the CPU extension, automatic `Vulkan -> CPU` selection, and no bundled CUDA
artifacts. All 333 selected binding, catalog, example and visualization contracts
passed. The catalog check exposed three newly added source models without example
consumers; extending the existing detection and segmentation selectors fixed the
omission. All three cached local models then passed real installed-wheel CPU and
Vulkan inference. Their publication and independent upstream acceptance remain
separate from this functional check.

The exact installed runtime also passed the Gaussian Q8 stored-precision graph
parity gate on CPU
and Vulkan: three models per backend and two fresh processes per model. This
rerun consumed the original PyTorch F64 golden tensors from the preceding native
gate, verifying model, input, source, checkpoint, receipt and tensor hashes before
inference. It retained the original comparator, 199 checked source weights and
0.9999 / 0.01 thresholds. Installed-runtime receipts are
`wheel/numeric-final/{cpu,vulkan}/report.json`; the packaged and installed library
identities are recorded in `wheel/installed-identity.json`. These results
supersede the outstanding installed-wheel follow-up above for this snapshot.

Heavy meshes exposed lost native mouse clicks: polling button state at draw
time can miss a press and release that both arrive between slow frames. The
window now feeds ImGui's existing mouse event queue and schedules drawing until
queued transitions are consumed, including the second layout pass. The renderer
also reports when Filament defers frame submission so the window can retry an
unsubmitted frame. Scene caching reuses the existing Open3D-ML approach, and the shared scene editor
explicitly invalidates the cache after changing lighting or materials.

Actual strict `--full` selections were attempted on CPU, CUDA and Vulkan,
excluding VLX-Seek as requested. All three stopped before inference at the
accuracy-contract phase: 52 scenarios still lack independent numerical
contracts. The receipts are `strict-full/{cpu,cuda,vulkan}/report.json` under
the same local evidence directory. They are failed preflights, not executed
full matrices. Completing those references and matrices, native Windows/macOS
acceptance, and the complete Qt5/Qt6 application workflows remain required.

The material-preview follow-up is recorded under
`/tmp/opencode/aicore-materials-20261209/`. The installed Linux wheel passed the
337 selected contracts, a final 53-case visualization rerun and five native GUI
regressions. Real OBJ, glTF and GLB assets passed texture toggling, original
material restoration and small-window checks; RGBA and spatial PBR diagnostic
meshes also passed settings export/restoration without modifying source arrays.
Pixel comparisons confirm that restoring source materials restores the rendered
scene. This wheel updates the Python examples while retaining all 209 native
library files byte-for-byte from the preceding accepted CPU/Vulkan GUI wheel;
concurrent native edits are outside this packaged snapshot. PBR baking uses
diagnostic inputs here, not a fresh TRELLIS inference or an upstream numerical
gate, and does not close the remaining platform or full-application acceptance.

### Selecting task families in the direct examples

Every direct `*_inference.py` accepts `--list-modes`, `--mode`, `--model`
and `--recipe`. These filter the compiled native example catalog before any
model preparation. `--model` accepts an asset ID, filename, family prefix or
glob. An exact `--recipe` must agree with the selected mode/model. With no
selection, the native default remains authoritative; a narrowed family without
a default prefers its smallest published precision. This preference does not
qualify that precision's numerical accuracy.

```bash
# Inspect modes and models without downloading or loading weights.
python -m cloudViewer.examples.aicore.yolo_inference --list-modes
python -m cloudViewer.examples.aicore.yolo_inference --task pose --list
python -m cloudViewer.examples.aicore.wevisone_inference --list-modes
python -m cloudViewer.examples.aicore.multi_view_recon_inference --list-modes

# One YOLO entry for all native task heads and published model families.
python -m cloudViewer.examples.aicore.yolo_inference --task seg
python -m cloudViewer.examples.aicore.yolo_inference --task cls
python -m cloudViewer.examples.aicore.yolo_inference --task obb
python -m cloudViewer.examples.aicore.yolo_inference --task world \
  --classes '["person", "bus", "car"]'
python -m cloudViewer.examples.aicore.yolo_inference --task yoloe-text
python -m cloudViewer.examples.aicore.yolo_inference --model yolov10n-source

# WeVisOne modes select their matching native input/query/proposal fixtures.
python -m cloudViewer.examples.aicore.wevisone_inference --task point
python -m cloudViewer.examples.aicore.wevisone_inference --task ocr
python -m cloudViewer.examples.aicore.wevisone_inference --task segmentation
python -m cloudViewer.examples.aicore.wevisone_inference --task visual_prompt

# Multi-view architectures share the scene/maps/camera/replay viewer.
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4
python -m cloudViewer.examples.aicore.multi_view_recon_inference --model pi3x
python -m cloudViewer.examples.aicore.gaussian_inference --mode scene
```

YOLO's `--task` aliases `--mode`: `detect`, `seg`, `pose`, `cls`, `obb`,
`depth`, `semantic`, `reid`, `world`, `yoloe-text` and `yoloe-prompt-free`
are supported selections. The catalog also lists converted source families,
face, document and multilingual compositions. Visual prompts remain available
through `--visual-prompts`; they require a compatible checkpoint containing
SAVPE weights, as enforced by the native runtime. Classification has a native
sidebar ranking; dense heads expose their maps and legends, and embeddings
remain numeric terminal output.

WeVisOne supports `detection`, `referring`, `point`, `count_box`, `count_point`,
`ocr`, `ocr_grounding`, `segmentation`, `matting`, `visual_prompt` and
`freeform`. The direct example loads the pixel decoder by default only for
segmentation/matting; `--decode-masks` and `--no-decode-masks` override that
choice. `ReferringResult.masks` owns every decoded instance plane after session
closure; `matte` retains the first plane for compatibility. The viewer overlays
all instances without duplicating the first and offers each mask as a channel.

Result windows now share the File / Settings / Help menu owner with
`visualization/vis-gui.py`. File exports are explicit actions; image-only
results show image settings, while 3D results reuse scene, lighting, skybox and
material controls. The shared native window system sets the packaged
CloudViewer icon and Linux X11 application class for all GUI windows.
Multi-view architecture selection preserves each model's existing output
channels and Pi4/Lingbot replay controls. No selection forces CUDA: omitted
`--device` uses the native `auto` policy.

### Family viewer verification (2026-12-09)

The isolated Linux CPU/Vulkan GUI wheel was installed in the clean Python 3.11
quickstart environment. All 11 YOLO selections and all 11 WeVisOne tasks ran
on both CPU and Vulkan with explicit functional exports. Multi-view smoke
inference covered Dust3r, Pi4 and VGGT-Omega-512 at image size 128; the other
architectures have catalog/selector coverage, not fresh inference evidence.
Actual native windows passed File/Settings/Help mouse activation, 800x600
layout, and X11 WM_CLASS/icon-pixel checks for detection, classification,
instance masks, mesh and Pi4 replay. A real six-person segmentation retained
all six independent masks on CPU and Vulkan after closing the session.
CPU single-object segmentation and matting remain pixel-exact against the
pre-allocation-change results. Missing model confidence is not displayed as
a fabricated score in the result sidebar.

Evidence is under `/tmp/opencode/aicore-family-ui-20261209/`; these temporary
receipts do not replace upstream accuracy or platform acceptance. The native
WeVisOne gate still fails its strict preflight because the detection/matting
Q8 scenarios lack numeric accuracy thresholds. Full precision/backend truth,
native Windows/macOS and complete Qt application workflows remain open.
The real GNOME Dock and Wayland compositor were not visually inspected; X11
window metadata and the packaged icon were verified directly.

### Numerical reference and option follow-up (2026-12-10)

The release files `rmbg_f16.gguf` and `rmbg_f32.gguf` contain BiRefNet-Swin-L
weights; the separately named BRIA source conversions have different
checkpoints and preprocessing. The new BiRefNet reference pins the framework
revision and weights, compares original-resolution alpha, and preserves the
existing error limits. Its input uses Pillow antialiased bilinear resizing;
its output quantizes sigmoid alpha to uint8 before Pillow's default bicubic
resize. Native selection uses model metadata. The BRIA path and its explicit
normalized-linear option retain their own semantics. Native backend and
installed-wheel reruns remain required for these changes.

The initial repaired CPU F16 comparison passed: maximum alpha error 1,
mean alpha error 0.0000457247 and mask IoU 1.0, with identical repeated
outputs and unchanged borrowed input. The published Q8 artifact failed the
unchanged maximum-error limit (105 versus 8), although its mean error
0.0304344 and IoU 0.999721 passed. It remains excluded from selectable
models; F16 remains the default. These are focused CPU results, not complete
backend or release acceptance. Raw receipts, source/model/library hashes and
the Q8 failure images are preserved under
`/tmp/opencode/aicore-coverage-20261210/continuation/birefnet-fix2/`.

SAM's direct example now preserves explicitly supplied zero score/NMS
thresholds instead of replacing them with default values. The default values
remain 0.5 and 0.1. Constructor and per-call forwarding are both covered by
the example regression.

The SAM2 32-by-32 automatic-mask reference is retained in
`core/AICore/tests/data/references/sam2_amg/grid-32.json` with its source,
checkpoint, input and adapter identities. The validation manifest consumes
this repository-owned reference instead of a temporary report path.

The shared Depth reference comparator now rejects NaN/Inf in either tensor
and invalid tolerances before calculating error. Its model-free regression is
in `test_linalg`; rebuilding and running it is required before using new
Depth white-box results as accuracy evidence.

The subsequent native BiRefNet gate passed all four F16/F32, optimized/strict
rows on each of CPU, CUDA and Vulkan. CUDA optimized convolution now preserves
F32 inputs and weights; only the explicitly selected fast profiles request
F16 convolution. This reduced the observed maximum alpha error from 20 to 6
against the unchanged limit of 8. Receipts are in
`/tmp/opencode/aicore-coverage-20261210/continuation/owner-fix/`.
BRIA F32 Vulkan passed strict math; its optimized path still requires
correction. The separate dynamic-U8 export initially failed on all three
requested backends. Matching the pinned ONNX graph's centered RMS, standard
Welford LayerNorm and residual SkipLayerNorm arithmetic corrected that failure
without changing the numeric limits. CPU, CUDA and Vulkan requested-device
regressions now pass with maximum RGBA error 1, mean alpha error 0.00369799,
mask IoU 1.0 and identical repeated outputs. This source-quantized graph retains
its existing CPU routing for source-specific operations, so these receipts do
not establish GPU kernel parity. The endpoint receipts and isolated tensor
comparisons are under
`/tmp/opencode/aicore-coverage-20261210/continuation/norm-fix/` and its sibling
`u8-taps/`. These native receipts do not certify the
rebuilt wheel, other tasks, or native platform workflows.

BRIA F32 Vulkan optimized subsequently passed the unchanged original-ONNX
gate with maximum RGBA error 1, mean alpha error 0.00183699 and mask IoU
0.99999467. Isolating dispatch showed that the legacy cooperative matmul
whitelist exceeded the error bound. Optimized now uses scalar Vulkan matmul
while retaining direct convolution and flash attention; explicit fast profiles
retain normal dispatch. The production rerun is in
`/tmp/opencode/aicore-coverage-20261210/continuation/vulkan-fix/`.
These resource-limited functional runs do not establish performance changes.

### Shared RMBG Q8 correction follow-up (2026-12-10)

The earlier catalog label `RMBG-2.0` was incorrect for the existing
BiRefNet-Swin-L files; correcting that label does not establish equivalence
with BRIA RMBG-2.0. The separately converted BRIA models remain selectable.
The shared default uses the corrected BiRefNet Q8 to preserve the compact
model preference after the original Q8 failed the alpha-error gate.

The F16 mitigation recorded above is superseded by the corrected shared Q8
default `rmbg_q8_corrected.gguf`. Its Q8 primary matrices retain compact Q4
residuals; the native loader reconstructs them before backend upload. The
original failing Q8 file is unchanged. Model weights, input/output transforms,
upstream oracle and alpha-error thresholds remain separately pinned. The
corrected model is 368,469,600 bytes versus F16's 441,451,648 bytes. This does
not imply lower runtime memory or latency. The new artifact was published in
`trellis2-ggml` on 2026-12-10 without replacing existing assets; see the qRMBG
model card for its exact digest and publication evidence.

The installed wheel passed a fresh-data-root default run with no model,
input or device override, followed by a cache-reuse run with unchanged model,
sample and archive hashes and modification times. Both runs used
`--no-visualize` and wrote no prediction files. The downloaded model passed
the independent Vulkan checkpoint gate with maximum alpha error 1 (limit 8).
The receipt is
`/tmp/opencode/rmbg-q8-repair-20261210/published-completion.json`; this focused
check does not establish GUI or native Windows/macOS acceptance.

### Reconstruction display channels and camera capabilities

All AICore result windows enable the standard scene editor's skymap and world
axes by default. Saved `viewer.json` settings still take precedence when
reopening an export. These defaults are local to the AICore examples; the
general visualization examples and renderer defaults are unchanged.

Reconstruction windows list their available display channels directly under
Data: input images, depth maps, confidence, valid masks and scalar XYZ point
maps. Selecting another frame preserves the selected channel. The Camera tab
remains available while viewing depth or another image channel and shows output
resolution, unpadded content size, coordinate convention and any returned c2w,
w2c and intrinsic K matrices. Explicit exports retain the selected channel.

DUSt3R predicts both point maps in the first view's reference frame at arbitrary
scale. Its depth is the Z component in that same frame, including view 2; it
does not predict camera poses or intrinsics. The viewer labels this convention,
omits duplicate local/world maps, disables unavailable camera actions and
keeps camera arrays empty on export. Use a model with a pose head, such as VGGT
or Pi3, when camera visualization is required. The smallest-model default is
unchanged. Source regressions cover absent/present camera matrices and DUSt3R
map semantics; installed-wheel GUI and export/reopen acceptance must execute
through the shared desktop heavy-task queue before being claimed complete.


### Plugin sample choices and Pi4 video replay

Pi4 recipes use the plugin's verified `pi4-examples-test-data` bundle rather
than the generic two-view ScanNet fixture. `--list` includes its default Figure Skating
video, and `--list-examples` prepares the small shared bundle and prints the
seven official clip keys and their sampling presets. Both entry styles work:

```bash
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4 --list
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4 --list-examples
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4 --example modern_home
python examples/Python/aicore/multi_view_recon_inference.py --mode pi4 --video input.mp4 --stride 10 --max-frames 8
# A smaller diagnostic run; this does not exercise the full 150-frame preset.
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4 --max-frames 4 --image-size 128 --threads 4
```

Official videos retain the catalog stride, zero-based source indices, source
FPS and timestamps, with at most 150 sampled frames. Pi4 images and videos use
the plugin's shared-size, multiple-of-16 Lanczos preprocessing (512 maximum
side unless overridden). AICore wheels declare the headless OpenCV decoder
dependency; non-AICore wheels do not acquire it. Pi4 still defaults to Q8 and
native automatic device selection. The full default clip is substantially
heavier than the diagnostic four-frame command.

Replay and camera controls are available above both sidebar pages even when
Data is collapsed; scroll the sidebar when the window is short. Camera views
are enabled when poses exist; selecting
a rendered camera enters its view. Frame stepping and timeline dragging enter
the selected camera, dragging pauses and resumes playback, and Pi4 stops at
the last frame. Pose and intrinsic matrices show only fields actually predicted
by the model; Pi4's frustum glyph is illustrative when no intrinsics exist.

Every direct task example supports `--list-samples` without downloading models
and repeated `--sample ASSET_ID:RELATIVE_MEMBER` for verified input selection.
An archive ID without a member selects its ordered images; a member glob such
as `--sample ASSET_ID:'images/*.jpg'` selects a subset. Select a video member
explicitly when an asset contains multiple members. SAM, YOLO, tagging, relation, LingBot and
multi-view examples accept video input, with `--stride` and `--max-frames` to
control sampling; the video default is at most 150 sampled frames.
Explicit `--max-frames 0` selects all sampled frames, like the LingBot plugin's
`all` setting; decoded frames are held in memory.
The LingBot example also accepts `--video-fps` (default 10, matching the plugin)
and `--sky-sample ASSET_ID` for registered keep masks, matched to image stems
or six-digit indices after video FPS sampling. For LingBot video input,
`--max-frames` limits FPS-sampled frames before `--stride` is applied.
The plugin's Oxford and University mask bundles are available as
`lingbot-oxford_sky_masks` and `lingbot-university_sky_masks` respectively.
AICore now owns external sky-mask resizing for the Python example and Qt
plugin. Full installed-wheel versus plugin numerical parity remains open.
For OpenPCDet, `--frame kitti_000008` or `--frame nuscenes_n015` selects
the corresponding plugin frame for a compatible model. Scene models also
load that frame's camera images and calibration; PointRCNN uses its sampled
point cloud. List the available frame members with `--list-samples`.
The shared catalog lists the plugin's Image2Mesh, FriendsFaces, SAM3,
object-detection, GKD and PP-OCR images, including all 100 PP-OCR table pages.
Their per-member SHA-256 pins are derived after verifying the published archive
digest. The FriendsFaces video is selectable by YOLO; FreeSplatter's face-video
capture and selection workflow is not yet exposed by the Gaussian example.
Selecting another input does not change a model's prompt or calibration needs;
use the task's existing options for those. Plugin dataset availability, default
recipe choice and numerical validation fixtures are distinct coverage surfaces.
The verified catalog also provides all 38 ETH3D courtyard images through
`querysplat-fixture-courtyard`, the LingBot `courthouse`, `loop`, `oxford` and
`university` image sequences, and the `lingbot-drive-frames` and
`lingbot-lingbo-world-frames` videos. Use `--list-samples` for their exact
identifiers and select one with `--sample`. All 13 multi-view ETH3D scenes are
registered and selectable with `--scene`; registration does not establish full
plugin/wheel numerical parity.

The official Pi4 BMX clip contains 148 frames under the plugin's default
sampling. A full CPU Qt-worker versus installed-wheel comparison was
interrupted before the native worker finished; it has no numerical verdict.
The full-clip native GUI versus wheel replay comparison also remains open.
The existing short-sequence CPU/Vulkan interaction checks do not establish
either full-clip parity or independent upstream accuracy.


### Pi4 long-run diagnosis (2026-12-11)

Current local acceptance uses explicit supported GPU backends only, as required
by the user on 2026-12-11. Earlier CPU receipts below are historical; CPU reruns
are withdrawn. GPU errors remain failed/incomplete and must not trigger CPU
fallback during acceptance. The Linux release-style wheel uses Vulkan; its
`cloudviewer_cpu` package name describes the core extension, not the AICore
inference device.

The interrupted full-clip comparison explicitly selected CPU on both sides;
it did not exercise the plugin's automatic backend selection. Its native Qt
worker remained in the backbone, with four active CPU threads and no swap,
before cancellation. This is incomplete evidence, not a deadlock diagnosis or
a wheel inference failure. The wheel forward had not started. Compare the
same explicit backend, sampled frames, resolution, tracking and query frame
before attributing a duration difference to the Python binding. `auto` may
resolve differently when an application supports CUDA and a release wheel
supports Vulkan without CUDA.

A same-backend check with the published Pi4 Q8 model, official BMX clip,
stride 10, four frames at 512 x 288, tracking enabled and query frame 0 passed
on both CPU and Vulkan. Decoded input pixels matched exactly. Pose, depth,
tracks, visibility, track confidence, dynamic mask and 3D tracks matched
exactly between the Qt worker and installed wheel on each backend.
These are focused native/wheel checks, not independent upstream accuracy.

The initial full 148-frame Vulkan attempt failed the native worker's memory
admission before any inference: tracker stage T0 required approximately
1876 MiB beyond resident allocations with 232 MiB free on this 12 GiB desktop
GPU. The tracker shared its own arena, but the sequential backbone, point head
and motion mask retained separate arenas. They now share the largest fixed
phase allocation. Tracker features are staged by eight-frame chunk and
cross-view tokens by 64-patch chunk; attention still spans all frames, without
changing resolution, sampling, query rotation or model arithmetic. Dynamic
point-reconstruction scratch is released before the motion mask consumes the
shared arena. Preserve the earlier failure and interrupted CPU run as history;
reducing the frame count is a separate diagnostic configuration.

For a reproducible short interactive check, use an installed GUI-enabled wheel
in an isolated environment and run:

```bash
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4 --model pi4-q8_0.gguf --example figure_skating --device vulkan --threads 4 --stride 10 --max-frames 4
```

For the matching native plugin run, choose Pi4 Q8, the official Figure Skating video,
Vulkan, four threads, stride 10, four maximum sampled frames, tracking enabled
and query frame 0; retain the plugin's 512 maximum side. In the wheel viewer,
check camera frusta, click a camera, use Previous/Next, play and scrub the
timeline, then select a depth display channel. A successful short run does not
close full-clip numerical or native Qt rendered-image/replay comparison.
The shared Pi4 runtime now logs backbone, tracker iteration/block, point
reconstruction and motion-mask stages so a long forward has an identifiable
last active stage. No visualization renderer defaults or inference math were
changed for these diagnostics.

The same Vulkan numerical comparison also passed with 16 sampled frames at
512 x 288: all seven checked output arrays matched exactly. An installed-wheel
GUI check with four real 512-pixel frames passed camera selection/follow,
frustum visibility, timeline pause/scrub/resume, depth selection, explicit
export metadata and normal process exit. The initial mouse probe missed a
checkbox by clicking blank space in its layout row; clicking the visible
square passed without changing the shared GUI implementation. These checks
retain the full-clip limitations above.

The repaired native Qt worker completed all 148 official BMX frames at
512 x 288 on Vulkan, with tracking query 0 and stride 10; all 148 decoded
inputs also matched the wheel decoder. A 16-frame comparison against the
pre-change wheel remained exact for all seven typed output arrays. These
checks validate execution and numerical preservation, not a controlled
performance comparison or independent upstream accuracy. Installation and
full-sequence wheel/GUI acceptance have separate receipts.

The 2026-12-11 installed-wheel Vulkan check completed the same 148-frame clip
at 512 x 288: decoded inputs and all seven typed arrays matched the native Qt
worker exactly. Real-pointer interaction on the complete cached GPU result
passed camera convergence, rendered-camera selection, frustum scaling,
previous/next, timeline pause/scrub/resume, end-of-clip replay and depth display.
The unmodified installed module also completed the full clip, returned exit
code zero after a normal native-window close, and created no default output
files. On this desktop, run the command above through `paseo-heavy --` and
replace `--max-frames 4` with `--max-frames 150` for this complete preset.
These checks used explicit Vulkan and native NVIDIA OpenGL, with no CPU
inference or fallback. An earlier intermittent GNOME not-responding/focus
failure remains unlocated; a passing rerun does not establish its cause.
Native Qt versus wheel rendered appearance/replay and independent upstream
accuracy still require their own acceptance. Documentation added after the
wheel was frozen does not change its runtime source or binary identity.


## Phase 3 examples and offline visualization

The task examples expose optional inference outputs through explicit flags.
Zero-argument runs keep their existing recipe defaults and do not create output
files or directories. `--help` only parses arguments and does not prepare models.

`visualize_results.py` can open either a saved result ZIP or a native
`pi4_scene_v1` scene ZIP. Multi-view Pi4 runs can export the interoperable scene
format with `--export-pi4-zip PATH`; ETH3D inputs can be listed with
`--list-scenes` and selected with `--scene NAME` across all multi-view
architectures. Only `--export-pi4-zip` and `--example` require `--mode pi4`. The viewer
shows point/frame/timestamp status and `H` toggles its sidebar and footer.

OpenPCDet camera panels project LiDAR boxes using the plugin's augmentation and
projection matrices, clipping edges behind the camera. The task-owned image and
geometry adapters also display Phase 2 depth Gaussian, SAM3D, Gaussian cloud,
grounding, mesh observation, verification and table results without changing
shared visualization classes.

Run focused offline coverage with `python -m pytest python/test/aicore/test_visualization.py
python/test/aicore/test_examples.py`. These tests exercise ZIP schema and reload,
box projection safety, result adapters, and example help/listing without model
inference.

## Phase 5A interactive workflows

SAM's `--interactive` keeps one encoded image and its session alive while the
result window accepts positive/negative points and box drags. Use Prompt mode
or hold Shift in Pan & Zoom mode; Clear prompts, Multimask, Score threshold and
Run AMG update the existing image panels. Multi-view results also provide First
camera and Fit all controls.

The overlay includes green positive points, red negative points and cyan box
outlines, including in saved previews. Clear prompts removes these markers.

Gaussian video runs accept `--min-parallax` in degrees and optional `--refine`
and `--fuse` stages. A rejected pair retains the last accepted keyframe.
`--sample friends-faces --video` selects the catalog's video member. SAM3D
accepts repeated `--mask` arguments; multiple masks enable scene attributes and
scene assembly automatically. `--assemble-scene` also enables assembly explicitly,
and `--no-normalize` preserves scene scale. LLM `--interactive` streams a
conversation with `/reset`, `/quit` and cancellation through Ctrl+C. Table HTML
and CSV are written only with `--export-html PATH` or `--export-csv PATH`;
multiple tables are exported in their native result order.

Phase 5A repairs detector-only face embedding/verification error handling and
22-channel 2DGS SPLAT/accumulator indexing in the native runtime. Its verification
scope is compilation and offline mocked workflow tests. The focused tests above
must use the current source helper and compatible bindings; an older installed
wheel is not evidence for source-only changes. Phase 5B still owns rebuilding and
installing the wheel, GPU real-model validation, non-Pi4 video checks and native
C++ GUI versus wheel end-to-end parity. No CPU inference acceptance is implied
by compiling the `build_aicore_wheel_cpu` tree.

Detector-only SCRFD packs support detection and safely reject embedding and
verification when recognizer weights are absent. Both 22-channel 2DGS and
23-channel 3DGS use matching SPLAT export and accumulator layouts. YOLO's F32
accumulation hints use the bundled ggml replacement `ggml_prec_set_acc` without
changing their numerical meaning.

Local Phase 5A evidence is recorded in the build tree's
[verification receipt](../../../build_aicore_wheel_cpu/Testing/phase5a/report.json),
[offline test report](../../../build_aicore_wheel_cpu/Testing/phase5a/offline-final.xml)
and [final build log](../../../build_aicore_wheel_cpu/Testing/phase5a/build-final.log).
These generated local receipts separate completed offline checks from the
unverified Phase 5B acceptance items.

## Phase 6A plugin-aligned defaults

The catalog owns default model compositions, sample members, prompts and
video members. Bare `--sample ASSET` selects the recipe's member within that
asset; `--sample ASSET:MEMBER` and explicit input paths remain overrides.
`--video` (with an optional local path) and `--track` choose the registered
video member. SAM uses `sam_test_data/images/cand1.jpg` and the text prompt
`watermelon`; its video is `sam_test_data/videos/test_video_market_4.mp4`.
SAM visual-only architectures are separate, explicit recipes with a relative
box, and remain included in `--models all`.

```bash
# Full SAM 3 F16, fruit stall, watermelon prompt.
python -m cloudViewer.examples.aicore.sam3_inference --device vulkan --threads 4
python -m cloudViewer.examples.aicore.sam3_inference --sample sam3-samples --video --track --device vulkan --threads 4
# Figure Skating with the official Pi4 preset.
python -m cloudViewer.examples.aicore.multi_view_recon_inference --mode pi4 --example figure_skating --device vulkan --threads 4
```

Other video defaults are `people-walking.mp4` for YOLO, `traffic.mp4` for
RFDETR, `friends_faces/query/friends_demo.mp4` for face detection, RMBG and
FreeSplatter, `ram_datasets/demo/ram_demo1_to_4.avi` for tagging, and
`relate_datasets/demo_videos/r3c_adoption_54729571599.webm` for relations.
Older BMX and Friends receipts above describe their original runs; they are
not acceptance evidence for the newly selected defaults.

Depth and FreeSplatter scene recipes use Monstree; non-Pi4 reconstruction uses
four courtyard images; LingBot uses eight Courthouse frames. The image-to-mesh
GUI's explicit selections take precedence over filename sorting: InstantMesh
uses `cartoon_panda.png`, TRELLIS uses `T.png`, and SAM3D uses
`sam3d_images/image.png`. That SAM3D image is RGB, not an alpha-mask fixture;
its native generation accepts RGB, while the GUI's optional cached RMBG
preprocessing still requires separate workflow parity verification.

The horse relation boxes select the rider and horse by visual inspection;
they are not published ground truth boxes or a numeric acceptance result.
Some qAnyLabeling modes have no bundled official demo entry; their pinned
source-model fixtures remain explicit recipes. Source catalog validation and
mocked offline tests do not replace the Phase 6B workflow checks and Phase 6C
rebuilt-wheel, GPU and Qt acceptance gates.

## Phase 6B workflow exports and interchange

An explicit `--output-dir` also writes the task's plugin-facing exports:
OCR writes `*_ocr.txt`, tagging writes `ram-results.{json,csv,txt}`, relations
write `relate-results.{json,csv,txt}`, and OpenPCDet writes
`*_detections.csv`. Table CSV includes a UTF-8 BOM; its HTML and CSV can also
be requested independently with `--export-html` and `--export-csv`.
Depth's single-image `--export-glb` and `--export-colmap` use the native
exporters. RFDETR and RMBG accept `--video [PATH]`; source frame indices,
timestamps and FPS accompany the sequence results.

Depth also accepts `--multi-view --export-colmap DIR`. It writes the existing
multi-view depth and camera result through the native COLMAP writer, retaining
the ordered input image names without repeating inference. GLB and Gaussian
reconstruction require single-image mode; combining either with `--multi-view`
reports an argument error before loading a model.

Relations can obtain objects from `--detector yolo` or `--detector rfdetr`,
with an explicit registered `--detector-model`. Supplied boxes, labels and
masks remain an alternative input. Detector selection and actual session
device are recorded in the JSON export.

```bash
python -m cloudViewer.examples.aicore.relation_inference --detector yolo --detector-model yolo_models/yolov8n-f16.gguf --device vulkan --threads 4 --output-dir relation-results --no-visualize
python -m cloudViewer.examples.aicore.sam3_inference --video --track --text apple --stride 1 --max-frames 18 --device vulkan --threads 4 --output-dir sam-tracking --no-visualize
python -m cloudViewer.examples.aicore.visualize_results sam-tracking/run-*/0/tracking/manifest.json
```

SAM tracking exports `tracking/manifest.json` and lossless per-instance PNG
masks in the `acloudviewer_sam3_tracking_v1` format shared by qSAM3 and
qAnyLabeling, inside the run and result directories printed by the example.
Archive export requires one video with stride 1. The manifest
retains source identity, dimensions, frame indices and instance IDs; after
moving the source video, pass `--source-video PATH` when reloading. The
explicit `apple` prompt above targets the first market-video frame; the
default single-image prompt remains `watermelon`. Interactive SAM adds Text,
Points, Box, Exemplar and AMG modes, positive/negative prompts, score and NMS
controls, and multimask selection. Pan & Zoom changes the view without
adding a prompt unless Shift is held.

FreeSplatter writes `*_3dgs.ply` and `*_cameras.json`; QuerySplat writes
`*_3dgs.ply`, `*_sibr_cameras.json` and its native camera JSON/NPZ. These
Gaussian exports target qSIBR's PLY and camera readers. LingBot exports a
point-cloud PLY and camera JSON: its output contains no Gaussian attributes.
Pi4 continues to use `pi4_scene_v1` ZIP for scene interchange and retains
frame playback, First camera, Fit all and sidebar visibility controls.

Offline format tests, native-reader round trips, GPU inference, interactive
GUI behavior and numeric accuracy are separate acceptance checks. A successful
round trip establishes data preservation for its inputs; it does not establish
rendering parity or agreement with an upstream framework.

## D-FINE pose, lanes, classification and Chinese-CLIP

The D-FINE family exposes these additional explicit recipe templates. The
standalone pose template expands once for each of DWPose and RTMO, giving nine
recipes across the eight templates below. They are excluded from automatic
default batches and require the corresponding local, pinned GGUF assets in
the native `dfine_models` directory. Model URLs remain unpublished.

| Recipe prefix | Session method | Result |
| --- | --- | --- |
| `dfine-pose-dwpose/` | `detect_pose()` | YOLOX plus DWPose detections, keypoints and names |
| `dfine-pose-rtmo/` | `detect_pose()` | RTMDet plus RTMO detections, keypoints and names |
| `dfine-pose-stage/` | `pose(image, person_box)` | Standalone DWPose or RTMO for a source-pixel XYXY box |
| `dfine-lane/` | `detect_lanes()` | CLRNet restored points and canonical spline samples |
| `dfine-classify/` | `classify()` | InternImage class-ordered labels, probabilities and logits |
| `dfine-clip/` | `set_classes()` then `classify()` | Ordered Chinese-CLIP labels and probabilities |
| `dfine-clip-image/` | `encode_image()` | Owned image embedding with shape `(1, 512)` |
| `dfine-clip-text/` | `encode_text()` | Owned text embedding with shape `(1, 512)`; no image input |

```bash
python examples/Python/aicore/dfine_inference.py --list
python examples/Python/aicore/dfine_inference.py \
  --recipe dfine-pose-rtmo/rtmdet_m_coco_person-source-f32.gguf \
  --device vulkan --threads 4
python examples/Python/aicore/dfine_inference.py \
  --recipe dfine-lane/clrnet_tusimple_r18-source-f32.gguf \
  --device vulkan --threads 4
python examples/Python/aicore/dfine_inference.py \
  --recipe dfine-clip-text/chinese_clip_vit_b16_image-source-f32.gguf \
  --text 'a photograph of a cat' --device cuda --threads 4
```

Pose pipelines prepare both model roles and then use the native detector-to-pose
catalog mapping. Direct session calls enable this with `pose_pipeline=True`.
Standalone pose accepts `--person-box '[x1,y1,x2,y2]'`. Coordinates in pose
results and lane `points` refer to the source image. Lane `spline_points` are
the canonical 1280 by 720 samples, so the preview draws the first and last
restored `points` to match the upstream line output.

Chinese-CLIP sessions take both `model_path` and `text_model_path`. Use
`--labels '["cat","dog","car"]'` with its classification recipe to replace the
ordered class cache, or call `set_classes()` directly. Replacing the cache
does not mutate earlier results; clearing it requires new labels before the
next classification. CLIP exposes probabilities rather than logits.
Embedding normalization defaults to enabled; `--no-normalized` selects raw
embeddings. Text calls update `session.tokens` and carry no image-stage timing
bits. All returned arrays remain valid after another call or `close()`.

These source additions require a rebuilt and installed wheel. The metadata,
mock-runner and overlay checks are recorded in
`/tmp/opencode/wheel-dfine-73/report.json`; they do not establish GPU numerical
acceptance or agreement with the Qt plugin.
