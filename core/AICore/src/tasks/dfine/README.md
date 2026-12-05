# AICore D-FINE: contract, assets and evidence

This directory owns the AICore `dfine` task: a first-party ggml port of the
X-AnyLabeling D-FINE object-detection service (X-AnyLabeling-GGML `52017c62`,
v4.3.4). The public C ABI is `core/AICore/include/aicore/dfine_capi.h`.

## Native YOLOX continuation — 2026-12-04

YOLOX-S reuses this task's native graph executor and public detection API.
The offline converter retains all 168 learned float initializers; its GGUF
contains 174 tensors including static shape constants. The adapter uses raw
RGB values, top-left padding with 114, stride-grid decoding and inclusive
pixel NMS before class filtering, matching the pinned upstream service.
Segment outputs are materialized before host transfer when they are strided.

The isolated F32 candidate passes nine CPU source scenarios with two process
attempts each: normal and low thresholds, black and gray negatives, a second
source image, two class filters and two NMS thresholds. The formal conversion
retains all 174 candidate tensors bitwise. Main-tree CPU, CUDA/Vulkan and
repeated dual-Qt acceptance remain pending. Failed layout and empty-metric
attempts remain under `yolox-v646-native` and `yolox-v647-output-layout`; the
successful candidate is recorded in `yolox-v648-empty-metric` beneath the
existing model-port inspection evidence root. The model has no publication
URL until its backend and workflow acceptance completes.

## Exact-checkpoint continuation — 2026-12-03

The catalog now includes the source S, M, L and X `obj2coco` exports. The
existing native GGML engine handles their different encoder/decoder depths;
no ONNX Runtime or TensorRT runtime was added. M/L/X remain local F32 entries
with no download URL until publication is approved. Source URLs, byte counts,
SHA-256 values and pinned upstream configuration hashes are recorded in
`core/AICore/tools/dfine_sources.json`. Conversion checks preserve every source
initializer and graph node and reject a mismatched configuration before writing.

All eight CPU scenarios pass against their own upstream ONNX export: one
original fixture and one positive bus fixture for each checkpoint, two process
attempts per scenario. The positive cases return S=8, M=5, L=8 and X=5
detections; count/labels match, maximum score error is below 2.2e-6 and maximum
box error is below 0.000184 px. The bus fixture exposed the previous OpenCV
resize mismatch; preprocessing now uses the shared PIL-compatible bilinear
antialias implementation required by the upstream adapter. Existing thresholds
remain unchanged. This evidence makes no performance claim.

Frozen CPU evidence:
`build_app/Testing/parity-continuation/model-port-inspection/dfine-v86/cpu/validation-cpu.json`.
CUDA/Vulkan eight-scenario runs are queued after the complete Grounding GPU
regression. D-FINE segmentation is a separate upstream adapter and remains
unimplemented; these detection results do not qualify its five configurations.
The historical delivery records below describe earlier checkpoints.

Status as of 2026-11-29: the GGUF container converter and the public header
exist. The ggml engine, catalog/digest entries, validation-manifest rows, the
probe and the CMake closure are **not** implemented, so no detection result,
accuracy, backend or performance claim is made for this task yet.

## Upstream contract (the parity truth)

`anylabeling/services/auto_labeling/dfine.py` and
`anylabeling/configs/auto_labeling/dfine_s_obj2coco.yaml` define:

- `input_shape` 640x640, `conf_threshold` 0.40, 80 COCO classes.
- Preprocess: `ratio = min(640/w, 640/h)`, bilinear resize to
  `int(w*ratio) x int(h*ratio)`, centred paste on a black 640x640 canvas, pixels
  scaled by 1/255 without mean/std. `orig_target_sizes` is the padded canvas
  size `[[640, 640]]`, not the image size.
- Postprocess: score threshold only. The `dfine` detection service has
  **no NMS** (NMS belongs to the separate `dfine_seg` service); the 300 graph
  outputs arrive sorted by descending score. Each canvas box is mapped back
  with `(box - pad) / ratio` and clipped to the image.

The task must reproduce these semantics exactly; the audit task description
that mentioned NMS and an `orig_target_sizes`-driven inverse mapping does not
match the upstream code and is superseded by this section.

## Data flow and ownership

```text
caller-owned decoded image
  -> borrowed aicore_image_view (stride-aware, RGB/RGBA/GRAY/BGR/BGRA)
  -> dfine preprocess (resize, centred pad, 1/255) owned by the task context
  -> ggml graph + session/cache owned by the task context
  -> threshold + pad/ratio inverse mapping owned by the task context
  -> borrowed aicore_dfine_detection records in original-image pixels
```

The context owns the model, graph, cache, backend lease (through the common
`BackendLease`), stage timing and error state. Results stay owned by the
context until the next detect call. Nothing Qt, STL, OpenCV or ggml crosses the
ABI, and task behaviour is configured through options only (no private
environment variables, no absolute paths).

## Model container

`core/AICore/tools/convert_dfine_onnx_gguf.py` converts the pinned ONNX export
(`dfine_sources.json`: CVHub520/X-AnyLabeling release v3.0.0,
`dfine_s_obj2coco.onnx`, 41,729,003 bytes, SHA-256
`b0667e9eb7b7d9676410fdbae6fcd229940c56b0f7a188805610934c7f8fa8c8`) into a
GGUF container; the runtime lowers that representation and never parses ONNX.

Stored beside the weights: the ONNX topology (`dfine.graph.nodes`, 883 nodes),
the graph inputs/outputs and operator table, the class names from the upstream
yaml, and the lowering contract derived from the graph rather than typed per
model: 640 input, 80 classes, 300 queries, `reg_max` 33, 1 encoder and 3 decoder
layers, self-attention 8 heads, cross-attention 8 heads x 3 levels x 4 points,
8,400 anchors, the `reg_scale` and anchor tensors, and the preprocess and
postprocess contract above. Tensor names are kept verbatim under the `dfine.`
prefix (`/` and `:` become `_`); the converter refuses a graph whose sanitised
names collide.

Converter evidence on the pinned asset (2026-11-29): the GGUF round-trips with
439 tensors bit-equal to the ONNX initializers, 883 nodes with zero op/name/
input/output mismatches and 80 class names. Three guards were each shown to
refuse and write no output: a different asset (digest), a crafted tensor-name
collision, and a class list that disagrees with the score head.

## Public C ABI

`aicore_dfine_options_new/free/set_device/set_threads/set_class_filter`,
`aicore_dfine_load_opts`, `aicore_dfine_free`, `aicore_dfine_is_ready`,
`aicore_dfine_last_error`, `aicore_dfine_free_buffer`,
`aicore_dfine_detect_image`, `aicore_dfine_detection_count/at`,
`aicore_dfine_last_pipeline_timings`, the `aicore_dfine_context_*`
introspection, `aicore_dfine_warmup_backend`, `aicore_dfine_shutdown`,
`aicore_dfine_model_cache_dir` and the `aicore_dfine_model_*` catalog.

- `aicore_dfine_load_opts` follows the rfdetr convention: the returned context
  is valid even when the model failed to load (`is_ready` 0, `last_error` set);
  NULL only when the context cannot be allocated.
- `aicore_dfine_detect_image` is the only frame entry point and takes a borrowed
  `aicore_image_view`. `threshold <= 0` selects the model's configured
  threshold; `top_k = 0` keeps every detection above it. Detection records are
  xyxy in original-image pixels.
- Path and JSON frame entry points and segmentation accessors are not exposed:
  no consumer needs them. They are compatibility boundaries, not the contract.
- `aicore_dfine_shutdown` delegates to `aicore_runtime_shutdown()` and never
  destroys live contexts.

Task-restricted device support is owned by `aicore_model_device_info_query`
(`aicore/backend_capi.h`); a D-FINE `aicore_model_kind` entry is added together
with the engine, not before a graph can run.

## Options, errors and timing boundaries

| Concern | Owner / contract |
|---|---|
| Device and threads | options; resolved device is reported by `aicore_dfine_context_device` |
| Class filter | options, applied after thresholding |
| Errors | `aicore_dfine_last_error`; detect returns non-zero on invalid context, empty image or backend failure |
| Timing | `aicore_pipeline_timings` with `valid_fields` for the stages that ran: preprocess, inference, postprocess |

## Lowering scope

Operator table of the pinned graph (count): Add 149, Mul 113, Conv 91, MatMul
66, Reshape 52, Unsqueeze 47, Relu 47, Sigmoid 46, Transpose 43, Concat 42,
Gather 28, Sub 19, Slice 19, Squeeze 16, Div 15, LayerNormalization 12, Split
11, Softmax 11, Shape 11, GridSample 9, Clip 9, Tile 4, Gemm 4, TopK 3,
ReduceSum 3, GatherElements 3, Resize 2, ReduceMean 1, ReduceMax 1, Pad 1,
MaxPool 1, Log 1, Flatten 1, Erf 1, Cast 1.

Structures the engine must reproduce: the HGNetv2 stem and four stages, the
hybrid encoder (one 400-token, 256-wide transformer layer, 8 heads of 32,
feed-forward 1024), the query selection
(TopK k=300 over 8,400 anchors with GatherElements), and three decoder layers
with deformable cross-attention (GridSample per level), gated feed-forward, and
the fine-grained distribution head (`reg_max` 33 bins with the non-uniform
symmetric integral weights stored in the graph, and the `reg_scale` = 4 TopK of
the localization quality estimation). The integral weighting is not `0..32`: the
exported vector is `-4, -2, ..., 0, ..., 2, 4` and is used as stored.

## Numeric gate (passed 2026-11-30)

Accuracy truth is the ONNX Runtime run of the pinned upstream export
(`b0667e9e...`, CVHub520/X-AnyLabeling v3.0.0) on the pinned 465x640 gate
image (`84ab4b47...`, D-FINE-GGUF release asset; ratio=1 makes the PIL and
engine preprocesses bit-identical). Through the public C ABI
(`core/AICore/tests/dfine/probe_dfine_gate.py`, ctypes), per backend, three
measured runs after one warmup:

| backend | detections | count/label match | max score delta | max box delta | steady |
|---------|-----------|-------------------|-----------------|---------------|--------|
| cpu     | 2 | 1/1 | 7.5e-06 | 1.1e-4 px | 1 |
| cuda    | 2 | 1/1 | 7.7e-04 | 0.120 px  | 1 |
| vulkan  | 2 | 1/1 | 1.4e-03 | 0.122 px  | 1 |

Manifest checks (`validation_manifest.json`, scenario
`dfine-s-obj2coco-f32`): `count_match == 1`, `label_match == 1`,
`max_score_delta <= 0.005`, `max_box_delta_px <= 1.5`, `steady == 1`;
stability fingerprints across candidates (`stability_only`). The scenario
row passed on cpu, cuda and vulkan
(`build_app/Testing/aicore_validation-dfine-{cpu,cuda,vulkan}.json`,
verdict PASS each). Controlled A/B: D-FINE is new on this branch, no prior
dfine build exists as `--baseline-build`; recorded as "no comparable
baseline", and the per-backend steady timings above are the first baseline
for future A/B. Backend parity does not replace the ONNX Runtime
comparison: every listed backend passes the same gate.

## Delivery record (2026-11-30)

1. ggml engine under `src/tasks/dfine/` (three device segments joined by
   ONNX-semantics host selectors), CMake closure and
   `AICORE_MODEL_DFINE = 18`.
2. Catalog (`model_catalog.cpp`, one F32 row),
   `asset_digests.h` entry `e73c565b...`, `test_catalog_dump_urls` row,
   `validation_manifest.json` task/scenario/input-asset rows, the
   asset-free contract test `test_dfine_capi_contract` (5 cases, exercises
   all 29 `aicore_dfine_*` declarations) and the cross-catalog default test.
3. Plugin consumer (qAnyLabeling, task `dfine-detect`) through the public
   ABI only: RelateDetectors catalog row, AnnotationWorker load/detect/free
   paths (main context + relate detector), AnnotationWindow model list /
   cache dir / free-buffer branches, `AnyLabelingBatchCommand.h`
   `dfine-detect` whitelist.

## Exact D-FINE segmentation continuation — 2026-12-03 (v130–v131)

All five pinned upstream D-FINE-seg N/S/M/L/X exports now have local F32 GGUF
conversions in the existing D-FINE GGML owner. Source/configuration hashes,
asset digests, public catalog capabilities and 15 numeric manifest scenarios
are registered. There is no ONNX/TensorRT inference dependency in the application.
The public image/mask ABI retains caller-owned buffers and actual row strides.

The complete 23-row CPU matrix passes 46 independent process attempts:
eight detection scenarios plus three segmentation scenarios per model
(positive bus, original gate image, and bus at confidence 0.01). Segmentation
has exact ordered boxes, maximum score error 4.873e-6 and minimum mask IoU
0.99990485; count/classes and repeated padded-BGR detections/masks agree.
The score/box/mask gates remain 0.005 / 1.5 px / 0.99.

The initial N-model discrepancy was in the offline reference: ONNX Runtime
1.28's PadFusion replaced explicit zero padding before MaxPool with implicit
pool padding, changing negative boundary activations. An isolated negative-input
reproducer fails in 1.28 and matches ONNX zero-padding semantics in 1.32.
The segmentation probe requires ORT >=1.32 and records its version. The failed
old-reference metrics and minimal reproduction are retained under
`model-port-inspection/dfine-seg-v128-trace/reference-padding-reproduction.json`;
no GGML arithmetic was changed to emulate that reference defect.

Qt5 and native Qt6 pass the D-FINE public contract and real annotation workflow
three times each: polygon/rectangle selection, source IoU 0.7, mask fineness,
Replace/preserve behavior and detection-only control visibility. The existing
CLI-Anything path advertises `TASK=dfine-segment`; real polygon/mask and rectangle
exports pass, and unsupported rotation output fails explicitly. Shared mask
polygon conversion reuses the RF-DETR path. A catalog-name grouping fix also
makes the non-quantization-suffixed D-FINE variants individually selectable.

Evidence: `build_app/Testing/parity-continuation/model-port-inspection/dfine-seg-v130/`
contains `cpu-completion-receipt.json`, `dual-qt-cli-receipt.json`, the CPU
validation report, CLI receipts and Qt repeat logs. Vulkan/CUDA 23-row runs are
queued after the existing RF GPU matrix with an immutable runtime, probe,
manifest and runner. These queued rows are not PASS. Dataset-level accuracy,
publication and native Windows/macOS acceptance remain open.

The regenerated inventory has 22 exact source-checkpoint declarations out of
204 configurations / 91 adapters. Declarations do not establish completed
consumer/UI/backend/release acceptance: `complete_upstream_parity=false` and
204 missing qualified consumer bindings remain. The two root TODO documents
must therefore remain. Earlier detection-only descriptions of unimplemented
D-FINE segmentation are historical and superseded by this checkpoint.

## D-FINE complete backend checkpoint — 2026-12-03 (v140)

The fixed runtime now passes the complete 23-scenario matrix on CPU, CUDA
and Vulkan: eight detection scenarios and fifteen segmentation scenarios for
N/S/M/L/X, with 46 successful independent process attempts per backend.
All reports retain the original count/rank/score/box/mask limits, empty
failures and unchanged runtime/probe/manifest/runner artifacts. The resolved
devices are `cpu`, `CUDA0` and `Vulkan0`; minimum segmentation mask IoU is
0.99990485 / 0.99973126 / 0.99982735 respectively (limit 0.99).

Two owner-level fixes were necessary. Folded constant uploads and the
ReduceMax identity tensor now carry `ggml_set_input`, preventing the Vulkan
scheduler from leaving a view's base unallocated. The existing strict-F32
matrix-product hint prevents GPU operand downconversion from changing
low-confidence TopK/NMS membership. No backend skip, numeric-limit change or
application ONNX/TensorRT dependency was introduced.

The earlier v130 CUDA report resolved CPU in all 23 rows and is explicitly
invalid as CUDA evidence. v136 repaired allocation but still failed all five
low-threshold segmentation cases on each GPU; those failed records remain.
The probe now rejects a requested/resolved backend mismatch. The final receipt
is `build_app/Testing/parity-continuation/model-port-inspection/dfine-seg-v140/final-acceptance.json`.
Dataset accuracy, native Windows/macOS, publication and controlled performance
acceptance remain separate open gates.

## YOLO-NAS source integration checkpoint — v672

YOLO-NAS S/M/L reuse this task's public borrowed-image C API and native GGML
graph executor. The offline converter pins the original X-AnyLabeling export
and retains all 743 learned tensors bitwise. Runtime preprocessing preserves
BGR channel order, the source's 636-pixel resize extent and centered 114 padding.
Postprocessing retains float NMS before class filtering and source integer xywh
restoration. Learned transpose convolutions use the existing GGML operator;
Sigmoid materializes a transposed row before evaluating it.

The isolated CPU proof passes 27 scenarios with two independent processes each.
Product binaries, both Qt workflow gates and CUDA/Vulkan qualification remain
pending. The three catalog rows are local F32 conversions with no download URL;
the YOLO-NAS weight license requires permission for redistribution. Evidence:
`build_app/Testing/parity-continuation/model-port-inspection/yolonas-v668-cpu-matrix/receipt.json`
and `yolonas-v672-integration/landing-receipt.json` in the same evidence root.
