# AICore Python examples and tools

These examples follow Open3D's module-oriented Python examples: an installed
package, explicit data preparation, small executable scripts and reusable Python
functions. No plugin, GUI process, new dependency or model weight is required
just to import them or display `--help`. Models are downloaded only by explicit
preparation/execution, using the native AICore catalog and cache service.

```bash
# Inspect every native task, model, composition, method and default option.
python examples/Python/aicore/model_zoo.py list --tasks all > catalog.json

# Prepare a composed low-weight batch once; use the same selection later without network.
python examples/Python/aicore/model_zoo.py prepare --tasks aliked,lightglue \
  --models default \
  --data-root ./ai-cache --output-dir ./prepared
python examples/Python/aicore/model_zoo.py run --tasks aliked,lightglue \
  --models default \
  --data-root ./ai-cache --output-dir ./results --device cpu \
  --session-options '{"threads":4}'

# Any task/model: exact recipe IDs and its options come from catalog.json.
python examples/Python/aicore/task.py aliked/aliked-n16rot-f16.gguf \
  --input photo.jpg --device cpu --output-dir ./local-results \
  --session-options '{"threads":4}'

# Small-weight recipes across task families; failures return a nonzero exit status.
python examples/Python/aicore/model_zoo.py run --tasks all --models default \
  --keep-going --device vulkan --data-root ./ai-cache --output-dir ./all-results \
  --session-options '{"threads":4}'
```

`list` prints all model/recipe metadata for the selected tasks; `--models`
controls preparation/execution. Start with a small selection: the complete
model zoo can require hundreds of GB. Missing pins or published assets are
errors, not an invitation to accept local unverified weights.
`--models default` is the curated low-weight profile: it prefers a quantized
variant and a small model family when the native catalog provides one. Known
high-memory diagnostics, VLX Seek's paired 10B vision/LLM models, and
InstantMesh full generation (estimated at 10,240 MiB for Q8) are excluded from
that profile and remain selectable by exact recipe/model ID. Documented
precision failures are replaced by qualified small alternatives where available;
the remaining default recipes still need independent numerical qualification.
The WeVisOne mask-decoder recipe is also explicit-only: an installed-wheel CPU
run reached about 30.5 GiB process RSS. This is host-memory evidence, not a
Vulkan VRAM measurement; inspect the exact recipe before opting into it.
Weight size does not predict every runtime
allocation, which also depends on input shape, task options and backend. Use
`--models all` when the full registered model matrix is intended.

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

YOLO detection defaults to YOLO26 nano F32. Its original-checkpoint gate passes
on CPU and Vulkan; nano Q8 fails the unchanged score-error gate on both, and
F16 fails on Vulkan with the default accumulation policy. Those precisions
remain explicit selections. Other YOLO heads and the full default task selection
are not implied to have passed independent numerical acceptance.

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
local-file behavior. `run_examples()` combines preparation, inference and
export for a one-call workflow. Its dictionaries are batch receipts; direct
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
| One command for a selected task or matrix | `run_examples(tasks=..., models=...)` | Sequential registered recipes, fresh sessions and output directories |
| One recipe with your own files/options | `run_recipe(id, input_paths=..., session_options=..., call_options=...)` | One receipt, typed results exported as JSON and lossless NPZ |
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
python -m cloudViewer.examples.aicore.model_zoo list --tasks rmbg
python -m cloudViewer.examples.aicore.rmbg_inference --models default --device cpu
python -m cloudViewer.examples.aicore.yolo_inference --models default --device vulkan --visualize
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

Use `python -c 'import cloudViewer as cv; print(cv.__file__); print(cv._build_config)'`
to identify the installed candidate. `AICore_ENABLED` must be true. A CUDA
CloudViewer wheel does not imply a ggml CUDA backend; query
`cv.aicore.is_device_available("cuda")` before selecting it. `device="auto"`
allows native fallback, while an explicitly unavailable backend raises an
error. CPU and Vulkan are separate acceptance scopes.

On Linux systems where the NVIDIA Vulkan driver crashes during process
teardown, an inference can write its result files and still exit with signal
11. Treat that nonzero exit as a failed run; do not hide it because outputs
exist. The local driver 550.144.03 reproduced this in ggml's Vulkan path, while
the same wheel and models exited cleanly with `--device cpu`. See the upstream
[ggml Vulkan cleanup report](https://github.com/ggml-org/llama.cpp/issues/10528).
Use CPU for clean example runs on affected drivers and validate Vulkan on a
driver without that teardown failure.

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
python examples/Python/aicore/aliked_inference.py aliked/aliked-n16rot-f16.gguf \
  --device cpu --input image.png \
  --session-options '{"threads":2,"maximum_keypoints":512,"resize_long_edge":0,"detection_threshold":0.2}' \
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
low-weight profile. VLX Seek recipes are also excluded from the default
profile because each composed run loads its paired 10B vision and LLM weights;
select them explicitly on a device with sufficient memory.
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
  --encoder map_anything_models/vggt-omega-1b-512-q8_0.gguf \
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

Each accepts explicit native model IDs from `model_zoo.py list`; its `--help`
describes arguments. Select compatible detector/matcher models and a SAM model
supporting the requested prompt/tracking mode. Unsupported model capabilities
remain native errors. Output directories must be new to preserve existing data.

## Result visualization

Every `<task>_inference.py`, `task.py`, `model_zoo.py run` and the four
persistent-session tools accept `--visualize`. Close each image or 3D window to
continue to the next result. Inference and exported arrays are identical when
the option is omitted; preparation and catalog listing open no windows.

```bash
python examples/Python/aicore/yolo_inference.py --models default --visualize
python examples/Python/aicore/depth_inference.py --models default --visualize
python examples/Python/aicore/model_zoo.py run --tasks aliked,lightglue \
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
| Classification, attributes, tags, language and relations | Text summary, top class probabilities and numeric array previews |
| Generated meshes | Native mesh viewer, vertex colors and available UV textures |
| Multiview reconstruction | World point cloud and camera coordinate frames |
| Gaussian predictions | Sampled center point preview; QuerySplat's actual rendered views are displayed separately |
| OpenPCDet | Input LiDAR points with oriented 3D detection wireframes |

`visualize_results.py` reuses the wheel's `geometry.Image`, `ccPointCloud`,
`ccMesh`, `LineSet` and `visualization.draw_geometries`; existing Pillow draws
the image annotations. No plugin process or additional dependency is needed.
`image_visualization.py` owns image panels, while `geometry_visualization.py`
owns geometry adaptation. Display sampling bounds the point buffer only and
does not modify saved predictions. These windows require a working graphics
context; batch execution without `--visualize` remains suitable for headless
environments. Text arrays and embeddings are visual diagnostics, not accuracy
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

| Task | Recipe operations available through `model_zoo.py` and `task.py` |
| --- | --- |
| [`aliked`](./aliked_inference.py) | `AlikedSession.extract()` |
| [`anycalib`](./anycalib_inference.py) | `AnyCalibSession.run()` |
| [`attribute`](./attribute_inference.py) | `AttributeSession.infer()` |
| [`deeplsd`](./deeplsd_inference.py) | `DeepLsdSession.extract()` |
| [`depth`](./depth_inference.py) | `DepthSession.infer()` |
| [`dfine`](./dfine_inference.py) | `DfineSession.detect()` (boxes/masks), `DfineSession.detect_oriented()` (RiO rotated boxes in pixels, angles in radians) |
| [`facedetect`](./facedetect_inference.py) | `FaceSession.analyze()`, `FaceSession.detect()`, `FaceSession.landmarks()` |
| [`florence2`](./florence2_inference.py) | `VisionLanguageSession.infer()` |
| [`gaussian`](./gaussian_inference.py) | `GaussianSession.infer()` |
| [`gkd`](./gkd_inference.py) | `GkdSession.detect()` |
| [`grounding`](./grounding_inference.py) | `GroundingSession.infer()` |
| [`instantmesh`](./instantmesh_inference.py) | `InstantMeshSession.generate()` |
| [`lightglue`](./lightglue_inference.py) | `LightGlueSession.match()` |
| [`lingbot`](./lingbot_inference.py) | `LingbotSession.infer()` |
| [`llm`](./llm_inference.py) | `LlmSession.generate()` |
| [`loma`](./loma_inference.py) | `LomaDetectorSession.detect()`, `LomaDescriptorSession.describe()`, `LomaMatcherSession.match()`; composed recipes retain compatible detector/descriptor dependencies |
| [`multi_view_recon`](./multi_view_recon_inference.py) | `MultiViewReconSession.infer()` |
| [`ocr`](./ocr_inference.py) | `OcrSession.infer()` |
| [`openpcdet`](./openpcdet_inference.py) | `OpenPCDetSession.detect()`, `OpenPCDetSession.detect_scene()` |
| [`querysplat`](./querysplat_inference.py) | `QuerySplatSession.infer()` |
| [`reid`](./reid_inference.py) | `ReidSession.embed()` |
| [`relation`](./relation_inference.py) | `RelationSession.infer()` |
| [`rfdetr`](./rfdetr_inference.py) | `RfdetrSession.detect()` |
| [`rmbg`](./rmbg_inference.py) | `RmbgSession.infer()` |
| [`sam3`](./sam3_inference.py) | `SamSession.segment()` |
| [`sam3d`](./sam3d_inference.py) | `Sam3DSession.generate()` |
| [`table`](./table_inference.py) | `TableSession.infer()` |
| [`tagging`](./tagging_inference.py) | `TaggingSession.infer()` |
| [`trellis`](./trellis_inference.py) | `TrellisSession.generate()` |
| [`vlx_seek`](./vlx_seek_inference.py) | `VlxSeekSession.infer()` |
| [`wevisone`](./wevisone_inference.py) | `WeVisOneSession.infer()` |
| [`yolo`](./yolo_inference.py) | `ReidSession.embed()`, `YoloSession.classify()`, `YoloSession.depth()`, `YoloSession.detect()`, `YoloSession.detect_oriented()`, `YoloSession.pose()`, `YoloSession.segment()`, `YoloSession.semantic()` |

## Task commands

Every native task has its own `<task>_inference.py` tool. Model IDs, default
recipes, input groups and composed dependencies are read from the installed
native catalog. The shared `task.py` command implementation handles selection
and output; descriptive filenames identify task-specific demonstrations.

```bash
python examples/Python/aicore/yolo_inference.py --list
python examples/Python/aicore/yolo_inference.py --models all --prepare --data-root ./ai-cache
python examples/Python/aicore/aliked_inference.py aliked/aliked-n16rot-f16.gguf \
  --input photo.jpg --device cpu --output-dir ./local-features
python examples/Python/aicore/lightglue_inference.py --models all --keep-going \
  --device vulkan --data-root ./ai-cache --output-dir ./matching-results
python examples/Python/aicore/dfine_inference.py --list
python examples/Python/aicore/dfine_inference.py \
  dfine-obb/rio_detr_n_dota_1_ss-source-f32.gguf \
  --input harbor.png --device cpu --output-dir ./rotated-results \
  --call-options '{"threshold":0.25,"top_k":100,"class_ids":[6],"iou_threshold":0.4}'
python examples/Python/aicore/dfine_inference.py --models 'rio_detr_*.gguf' \
  --keep-going --device vulkan --data-root ./ai-cache --output-dir ./rio-matrix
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
`--session-options '{"threads":4,"attention_accumulation":"f32"}'` to an
explicit YOLO recipe. On the pinned YOLO26 nano F16 bus-image comparison,
this option passes the existing Vulkan score-error gate; Q8 still fails on
CPU and Vulkan. This selected result does not qualify every YOLO head,
backend or input dataset, and does not change the F32 default model.

Use `--list` for the task's exact methods, options and recipe IDs. An exact
recipe supports ordered local inputs and JSON option overrides; batch mode
uses registered fixtures and defaults. A recipe from another task is rejected
before asset preparation. All task commands work from an arbitrary working
directory and display `--help` without importing the installed package.
