AICore inference in Python
==========================

An AICore-enabled CloudViewer wheel exposes ``cloudViewer.aicore``. Its
sessions use the same PascalCase class names, snake_case methods, named
arguments, NumPy inputs and typed results as the surrounding Open3D-derived
bindings. Models, sample fixtures and composed inference recipes come from
the native AICore catalog. The wheel does not contain model weights.

Discover and run
----------------

Importing and enumerating catalogs do not download assets. Execution and
explicit preparation use the existing verified native cache:

.. code-block:: python

    import cloudViewer as cv

    print(cv.aicore.tasks())
    print(cv.aicore.model_catalog("rmbg"))
    rows = cv.aicore.run_examples(
        tasks="rmbg", models="default", device="cpu",
        data_root="ai-cache", output_dir="results",
        session_options={"threads": 4})

Use ``prepare_examples()`` with the same selection to cache dependencies and
test inputs without constructing a session. Use ``run_recipe()`` for one exact
recipe with ordered local files and public constructor/method overrides. Use
task sessions directly to reuse loaded models across many inputs. Inspect
``example_catalog()`` for supported compositions; ``models="all"`` means that
declared matrix, rather than all possible model combinations.

Prepare once, run from the cache
--------------------------------

Preparation and execution accept the same task/model selection. Dependencies
shared by several recipes are prepared once per invocation. Keep the same
``data_root`` when moving from preparation to execution:

.. code-block:: python

    ai = cv.aicore
    ai.prepare_examples(
        tasks="rmbg", models="default", data_root="ai-cache",
        output_dir="prepared")
    rows = ai.run_examples(
        tasks="rmbg", models="default", device="cpu",
        data_root="ai-cache", output_dir="results",
        session_options={"threads": 4}, on_error="continue")
    for row in rows:
        if row["status"] == "ok":
            print(row["recipe"], row["outputs"], row["timings"])
        else:
            print(row["recipe"], row["error"])

A verified complete cache can be reused without transfers. Missing or corrupt
assets still require successful preparation; there is no unchecked offline
bypass. Supplying ``output_dir`` creates a fresh ``run-*`` directory containing
``report.json``. Successful exported inference items also write ``result.json`` and,
when arrays are present, ``arrays.npz``. Load NPZ files with
``numpy.load(path, allow_pickle=False)``. Without ``output_dir``, results and
receipts stay in memory; ``on_result(recipe, result, input_paths)`` can display
each result before it is released.

The default ``on_error="raise"`` stops at the first item failure and raises
``ai.ExampleRunError``; its ``results`` attribute contains partial receipts.
``on_error="continue"`` retains failed items and executes the remaining
recipes. Inspect every returned status before treating the batch as complete.
Invalid selectors and unavailable explicitly requested devices fail before
execution. ``models="all"`` requests all registered recipes in the selection;
it can require substantial download, memory and inference time.
``models="default"`` uses the native low-weight profile, preferring quantized
weights and smaller model families where available. QuerySplat's registered
TTO example is estimated at 24,600 MiB, and VLX Seek recipes load paired 10B
vision/LLM models. TTO remains explicit-only. Every task has a no-argument
default, so VLX Seek and InstantMesh full Q8 generation (estimated at 10,240 MiB)
are included; their smallest complete pipelines still need ample memory.
Weight size does not predict
every runtime allocation, which also depends on input shape and task options.
The WeVisOne mask-decoder recipe is explicit-only after an installed-wheel CPU
run reached about 30.5 GiB process RSS; that observation measures host memory,
not Vulkan VRAM.

On Linux systems where the NVIDIA Vulkan driver crashes during process
teardown, inference may save its outputs and then exit with signal 11. Treat
that nonzero exit as a failed run; do not infer success from saved files. The
local driver 550.144.03 reproduced the ggml Vulkan cleanup failure, while the
same installed wheel and models exited cleanly with ``device="cpu"``. Use CPU
for examples on affected drivers and validate Vulkan on a driver without that
teardown failure; see `ggml issue #10528
<https://github.com/ggml-org/llama.cpp/issues/10528>`_.

Builds including ``0058-acv-vulkan-exit-cleanup.patch`` release idle ggml
Vulkan devices and their internal reference cycles before driver exit handlers.
The installed-wheel ``test_rmbg.py::test_example_process_exit`` regression
runs three sequential examples and checks both saved outputs and process exits.
Run it on the installed candidate before qualifying Vulkan on an affected host.

DeepLSD currently defaults to wireframe F16 because the published Q8 weights
fail the dense-field accuracy gate. LoMa uses the F32 B128 matcher, DaD
detector and DeDoDe-B descriptor. Its published F16/Q8 descriptors fail the
independent ONNX gates, and Q8 B128 matching also fails the real-image
composition gate with an F32 descriptor. These remain explicitly selectable.
Successful inference does not establish numerical acceptance.

YOLO detection uses the small YOLO26 nano F32 model by default. Its original
checkpoint gate passes on CPU and Vulkan; Q8 fails the unchanged score-error
gate on both, and F16 fails on Vulkan with the default accumulation policy.
These precisions remain explicit choices. Other default recipes still require
independent numerical qualification; the default profile is not a release
acceptance verdict.

For an explicitly selected YOLO model, pass
``session_options={"attention_accumulation": "f32"}`` to a recipe or
``attention_accumulation="f32"`` to ``YoloSession``. This requests F32
accumulation in the two PSA matrix products; tensor storage stays unchanged.
The default is ``"upstream"``. The read-only ``attention_accumulation``
property reports the loaded request and raises ``RuntimeError`` after close.
The pinned nano F16 bus-image Vulkan comparison passes with this explicit
option; Q8 remains outside the numeric gate on both CPU and Vulkan.

Reuse a session with local images
---------------------------------

Batch execution creates a session for each recipe. For a sequence of local
images, load one session and reuse it. Only explicit ``prepare_model()`` below
may download weights; constructing the session itself loads a local file:

.. code-block:: python

    import numpy as np

    recipe = next(row for row in ai.example_catalog()
                  if row["task"] == "rmbg" and row["default"])
    model_path = ai.prepare_model(
        recipe["models"]["model_path"], data_root="ai-cache")
    with ai.RmbgSession(model_path=model_path,
                        device="cpu", threads=4) as session:
        for path in ("photo1.jpg", "photo2.jpg"):
            rgb = np.asarray(cv.io.read_image(path))
            result = session.infer(rgb)
            print(path, result.alpha.shape)
    # The result and its owned arrays remain valid after session closure.

ReID accepts several original-image boxes in one call and reuses its loaded
encoder across images:

.. code-block:: python

    model_path = ai.prepare_model("yolo_models/reid-yolo26n-q8_0.gguf")
    rgb = np.asarray(cv.io.read_image("photo.jpg"))
    height, width = rgb.shape[:2]
    boxes = [[0, 0, width, height],
             [width / 4, height / 4, 3 * width / 4, 3 * height / 4]]
    with ai.ReidSession(model_path=model_path, device="cpu", threads=2) as session:
        embeddings = session.embed(rgb, boxes).embeddings
    print(embeddings.shape, embeddings.dtype)  # (2, 512), float32

Each row is an owned embedding for one ``[x1, y1, x2, y2]`` box. Native nano
F32/F16/Q8 passes the original ONNX cosine gate for RGB input at 224 pixels,
including non-square and border-clipped crops. This scope does not qualify
tracker BGR adapters or the optional 448-pixel input profile.

The image adapter represents nonempty ``uint8`` RGB/RGBA or grayscale arrays;
each task retains its native format contract. ``AlikedSession.extract()``,
``LomaDetectorSession.detect()``, ``SamSession.segment()/track()`` and
``TrellisSession.generate()`` require RGB ``(H,W,3)``. Convert grayscale by
repeating its channel and strip RGBA alpha before those calls. TRELLIS's
decoded-image API receives opaque RGB; it cannot preserve source-file alpha.
Convert OpenCV BGR inputs explicitly. Tensor, point-cloud and feature methods
have their own shape, dtype and normalization contracts in the API reference.
Positive padded image row strides are borrowed without copying. Negative or
incompatible column/channel strides are copied into contiguous storage; the
binding retains the Python owner throughout the synchronous call. Inference
releases the GIL, so do not modify or resize an input buffer until the call
returns. Results own their storage and do not retain borrowed input pixels.

Use ``run_recipe(id, input_paths=[...], session_options={...},
call_options={...})`` when local files should use the existing recipe's input
adapter and output export. File order and formats must match that recipe.
Fixed-input recipes reject extra or missing local files before preparing assets;
image-group sessions accept variable-length groups. Text-only language-model
calls can use ``input_paths=[]``.

``FeatureResult.keypoints`` is a copied ``float32`` array ``(N,4)`` and
``descriptors`` is ``float32`` ``(N,D)``. The first two keypoint columns are
original-image x/y pixels; ALIKED/SIFT use scale/orientation for columns 2/3,
while LoMa retains detector score/zero. ``MatchResult.indices`` is ``int32``
``(M,2)`` and ``scores`` is ``float32`` ``(M,)``. Arrays retain their declared
dimensions when empty and own their storage independently of the result and
session. Editing an array does not mutate the native result. Batch export
preserves these arrays in the lossless NPZ output.

Open3D's registration ``Feature.data`` uses ``float64`` with shape ``(D,N)``.
AICore's ``float32`` ``(N,D)`` descriptors follow its native matchers and avoid
an otherwise unnecessary transpose and precision conversion. The naming and
named-argument conventions follow Open3D; array layouts, explicit preparation
and stateful inference follow the task's actual data and lifetime contracts.

ALIKED exposes its native extraction controls as constructor arguments. For
small inputs, explicitly avoid the default 1024-pixel upsampling:

.. code-block:: python

   with cv.aicore.AlikedSession(
           model_path, device="cpu", threads=2, maximum_keypoints=512,
           resize_long_edge=0, detection_threshold=0.2) as session:
       features = session.extract(rgb_uint8)

``resize_long_edge=0`` retains the input resolution. Positive values resize
the long edge, including upsampling; the default is 1024. Keypoints remain
in original-image pixel coordinates. ``maximum_keypoints`` must be positive
and ``detection_threshold`` must be finite in [0, 1]. The same controls can
be passed through ``run_recipe(..., session_options={...})``. Smaller
resolution and keypoint limits bound the chosen workload; model file size
alone does not establish runtime memory usage.

The default ALIKED recipe and the ALIKED detector used by LightGlue select
the existing F16 asset. On the pinned 256-pixel original-model fixture, F16
meets the keypoint and descriptor accuracy gates on CPU and Vulkan; Q8 does
not. Q8 remains explicitly selectable and participates in the strict
``aliked-original`` validation scenario. Successful inference alone does not
qualify a model numerically.

Both LightGlue matcher recipes select the existing F32 assets. On the pinned
256-pixel real-image fixture, they pass the original full-depth matcher's
precision, recall and score gates on CPU and Vulkan. F16 and Q8 remain
explicitly selectable, but fail the score gate; ALIKED Q8 also loses matches.
The native Vulkan loader already widens F16 and Q8 matcher weights to F32,
so a smaller download does not imply a smaller runtime weight allocation.
Vulkan matching uses the existing graph-local strict F32 operator path.
These results do not certify other resolutions, the complete model matrix
or performance.

Tracking and reconstruction state belong to each session. Use
``SamSession.reset_tracker()`` or ``LingbotSession.reset()`` before an unrelated
sequence. QuerySplat requires ``infer()`` before ``render()``, ``run_tto()`` or
``export_ply()``; TTO with a positive LPIPS weight also requires its metric
weights at construction. Earlier returned results remain independent of
later session updates. All sessions support idempotent ``close()`` and the
``with`` statement.

For explicit single-view CPU refinement, the persistent
``querysplat_reconstruction.py`` tool accepts one local image together with Q8
encoder/decoder IDs, the LPIPS model, ``--steps 2 --device cpu --threads 4``.
Its saved Gaussian PLY and float renders reflect the final optimizer update;
earlier returned predictions retain their original data. This slow host-memory
scope does not qualify the registered four-view or Vulkan TTO workload. The
example README includes the full invocation, and the Python test guide explains
the separate Gaussian Pearson and per-view PSNR checks.

SAM tracking prompts use the same loaded ``SamSession`` and typed
``PromptSegmentationResult`` as image segmentation. After ``track(frame)``,
``add_instance(points, box=...)`` returns an instance ID;
``segment_tracked_frame(positive_points=..., box=...)`` obtains the display
mask without advancing the tracker. ``add_instance_from_mask(mask)`` accepts a
binary ``uint8`` 0/255 array with the original frame dimensions, including
padded rows. ``refine_instance(id, positive_points, negative_points=...)``
updates an existing instance. Read-only ``tracker_frame_index`` reports the
native propagation position; adding or refining prompts may return it to the
conditioning frame. These operations retain the task's native model/profile
limitations; exposing them does not establish official numerical parity.

For example, initialize tracking from a predicted binary mask and refine its
point prompt. ``frame`` is a local ``uint8`` RGB array; the model is prepared
explicitly before creating the session:

.. code-block:: python

    model = cv.aicore.prepare_model("sam3_models/sam2.1_hiera_tiny_q8_0.gguf")
    height, width = frame.shape[:2]
    points = [[width / 2, height / 2]]
    with cv.aicore.SamSession(model, device="cpu", threads=4) as session:
        session.track(frame)
        prediction = session.segment_tracked_frame(positive_points=points)
        if prediction.masks:
            instance_id = session.add_instance_from_mask(prediction.masks[0].alpha)
            session.refine_instance(instance_id, positive_points=points)
            tracked = session.track(next_frame, propagate=True)
        session.reset_tracker()

Mask arrays returned before ``reset_tracker()`` or ``close()`` remain valid.
Calls requiring tracker state raise ``RuntimeError`` before the first tracked
frame or after closing; a non-``uint8`` mask raises ``TypeError``.

Installed command-line examples
-------------------------------

.. code-block:: bash

    python -m cloudViewer.examples.aicore.batch_task list --tasks all
    python -m cloudViewer.examples.aicore.rmbg_inference --device cpu
    python -m cloudViewer.examples.aicore.yolo_inference --device vulkan --visualize

Every task has a named example module, including ``rmbg_inference.py``,
``lightglue_feature_matching.py`` and ``querysplat_reconstruction.py``.
Each ``<task>_inference.py`` shows explicit model preparation, session
construction and typed inference calls with named task arguments. The shared
``batch_task.py`` provides the registered model matrix; ``task.py`` runs an
exact recipe with optional JSON overrides. Repeat ``--input`` for independent
images or the ordered view group required by the task. ``--save-preview``
writes PNG/PLY previews without opening windows.
No arguments are required: the native catalog selects a small model and a
matching task-specific sample. Inputs and predictions display by default;
``--no-visualize`` disables windows, and ``--output-dir`` explicitly requests
result files. The batch tool defaults to listing its catalog without loading
all models.
An explicitly unavailable backend is an error; ``device="auto"`` permits
native fallback. The CUDA algorithms in a CloudViewer wheel and AICore's ggml
CUDA backend are independently configured.

Visualize predictions
---------------------

Task examples and ``batch_task run`` display results by default when no export
directory is requested. ``--visualize`` also enables display while exporting.
To inspect existing output without rerunning a model:

.. code-block:: bash

    python -m cloudViewer.examples.aicore.visualize_results results/run-123/report.json --max-points 200000

For a display-free export of the same saved results:

.. code-block:: bash

    python -m cloudViewer.examples.aicore.visualize_results results/run-123/report.json --output-dir previews

This writes PNG image panels and bounded PLY geometry previews using wheel I/O,
without opening windows or rerunning inference. Numeric report/item directories
keep outputs separate. Geometry previews include sampled Gaussian centers,
meshes, cameras and LiDAR wireframes; they are not rendered screenshots. The
original JSON/NPZ files retain full prediction arrays and textures. Write
failures raise an error.

TRELLIS texture results supply base RGB through their per-vertex PBR arrays.
When separate vertex colors are absent, the mesh preview uses that base RGB;
metallic, roughness and alpha remain available in the original saved arrays.
Geometry windows start with an oblique view and show mesh back faces so thin
surfaces are visible; use the existing mouse controls to inspect other views.

The tools reuse CloudViewer's image and 3D geometry viewers for image overlays,
depth maps, point clouds, meshes, cameras and 3D detections. Close each window
to continue. Gaussian centers are a sampled point preview; QuerySplat's
rendered images display the actual splatting result. Text and embedding
previews are diagnostics. A working graphics context is required; use
``--no-visualize`` for headless batches. Visualization does not change saved
predictions or establish numerical accuracy.

Dense face 3D landmarks display as sampled points in their native coordinates.
Depth-only outputs remain image panels; the tools do not invent camera
calibration to turn them into world points.

Contracts and detailed examples
-------------------------------

The :doc:`AICore API reference <../python_api/cloudViewer.aicore>` lists
the installed build's session classes, result types and functions. It is
generated by the same API documentation builder as the other Python modules.

The `AICore examples guide <https://github.com/Asher-1/ACloudViewer/blob/main/examples/Python/aicore/README.md>`_
documents mode selection, each task's methods, image/point/tensor input
contracts, session lifetime, QuerySplat rendering/TTO, output schemas,
error recovery, persistent-session tools and visualization limits.
``help(cv.aicore.run_examples)`` and ``help(cv.aicore.run_recipe)`` describe
Python parameters, return values and exceptions.

Successful examples establish functional execution. Numerical accuracy,
stability and release performance require the separate native acceptance
gate described in the `Python tests guide <https://github.com/Asher-1/ACloudViewer/blob/main/python/test/aicore/README.md>`_.
Skipped models, missing references or structure-only probes do not qualify
as a complete numerical matrix pass.


Three-dimensional and non-image examples
----------------------------------------

FreeSplatter is the ``gaussian`` task, exposed by ``GaussianSession``. Its
example shows ordered image inputs, owned Gaussian arrays, Gaussian PLY export
and a 3D center preview. OpenPCDet consumes float32 LiDAR arrays; the text-only
LLM recipe does not use an image or projector. These have distinct input
contracts, demonstrated directly in their task files.

.. code-block:: bash

    python -m cloudViewer.examples.aicore.gaussian_inference --device vulkan --threads 4 --save-preview --output-dir freesplatter
    python -m cloudViewer.examples.aicore.openpcdet_inference --device vulkan --threads 4 --save-preview --output-dir lidar
    python -m cloudViewer.examples.aicore.llm_inference --recipe llm-text/qwen2.5-0.5b-instruct-q8_0.gguf --messages '[["user","Say hello."]]' --max-tokens 32 --threads 4

A Gaussian center preview uses the existing point-cloud viewer; it is not a
Gaussian splat renderer. QuerySplat additionally shows its native rendered
views. Optional test-time optimization is explicit (``--steps``), defaults off,
and requires separate memory and numerical acceptance.
