# AICore Python examples and tools

These examples follow Open3D's module-oriented Python examples: an installed
package, explicit data preparation, small executable scripts and reusable Python
functions. No plugin, GUI process, new dependency or model weight is required
just to import them or display `--help`. Models are downloaded only by explicit
preparation/execution, using the native AICore catalog and cache service.

```bash
# Inspect every native task, model, composition, method and default option.
python examples/Python/aicore/model_zoo.py list --tasks all > catalog.json

# Prepare a composed batch once; use the same selection later without network.
python examples/Python/aicore/model_zoo.py prepare --tasks aliked,lightglue \
  --models aliked/aliked-n16rot-f16.gguf,lightglue/aliked-lightglue-f16.gguf \
  --data-root ./ai-cache --output-dir ./prepared
python examples/Python/aicore/model_zoo.py run --tasks aliked,lightglue \
  --models aliked/aliked-n16rot-f16.gguf,lightglue/aliked-lightglue-f16.gguf \
  --data-root ./ai-cache --output-dir ./results --device cpu

# Any task/model: exact recipe IDs and its options come from catalog.json.
python examples/Python/aicore/task.py aliked/aliked-n16rot-f16.gguf \
  --input photo.jpg --device cpu --output-dir ./local-results \
  --session-options '{"threads":4}'

# Full registered model matrix. Failures are retained and exit status is nonzero.
python examples/Python/aicore/model_zoo.py run --tasks all --models all \
  --keep-going --device vulkan --data-root ./ai-cache --output-dir ./all-results
```

`list` prints all model/recipe metadata for the selected tasks; `--models`
controls preparation/execution. Start with a small selection: the complete
model zoo can require hundreds of GB. Missing pins or published assets are
errors, not an invitation to accept local unverified weights.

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

For repeated local processing with persistent sessions:

| Script | Functionality and output |
| --- | --- |
| `rmbg_background_removal.py` | One RMBG session for many images, original RGB plus predicted alpha as RGBA PNG |
| `lightglue_feature_matching.py` | One ALIKED detector and LightGlue matcher for a sequence, adjacent matches/keypoints/scores as NPZ |
| `sam3_prompt_segmentation.py` | SAM text/point/box segmentation or text-initialized frame tracking, masks/boxes/scores as NPZ |
| `querysplat_reconstruction.py` | Ordered multiview prediction, optional LPIPS/TTO refinement, Gaussian PLY and per-view float renders |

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
| [`loma`](./loma_inference.py) | `LomaMatcherSession.match()` |
| [`map_anything`](./map_anything_inference.py) | `MapAnythingSession.infer()` |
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

Use `--list` for the task's exact methods, options and recipe IDs. An exact
recipe supports ordered local inputs and JSON option overrides; batch mode
uses registered fixtures and defaults. A recipe from another task is rejected
before asset preparation. All task commands work from an arbitrary working
directory and display `--help` without importing the installed package.
