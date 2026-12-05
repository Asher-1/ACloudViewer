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
bypass. Each invocation creates a fresh ``run-*`` output directory containing
``report.json``. Successful inference items also write ``result.json`` and,
when arrays are present, ``arrays.npz``. Load NPZ files with
``numpy.load(path, allow_pickle=False)``.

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
vision/LLM models; both are excluded from this profile. InstantMesh full Q8
generation is estimated at 10,240 MiB and is also excluded. Select these exact
recipes only when the device has enough memory. Weight size does not predict
every runtime allocation, which also depends on input shape and task options.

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

The image adapter represents nonempty ``uint8`` RGB/RGBA or grayscale arrays;
each task retains its native format contract. ``AlikedSession.extract()``,
``LomaDetectorSession.detect()``, ``SamSession.segment()/track()`` and
``TrellisSession.generate()`` require RGB ``(H,W,3)``. Convert grayscale by
repeating its channel and strip RGBA alpha before those calls. TRELLIS's
decoded-image API receives opaque RGB; it cannot preserve source-file alpha.
Convert OpenCV BGR inputs explicitly. Tensor, point-cloud and feature methods
have their own shape, dtype and normalization contracts in the API reference.
Use ``run_recipe(id, input_paths=[...], session_options={...},
call_options={...})`` when local files should use the existing recipe's input
adapter and output export. File order and formats must match that recipe.

Tracking and reconstruction state belong to each session. Use
``SamSession.reset_tracker()`` or ``LingbotSession.reset()`` before an unrelated
sequence. QuerySplat requires ``infer()`` before ``render()``, ``run_tto()`` or
``export_ply()``; TTO with a positive LPIPS weight also requires its metric
weights at construction. Earlier returned results remain independent of
later session updates. All sessions support idempotent ``close()`` and the
``with`` statement.

Installed command-line examples
-------------------------------

.. code-block:: bash

    python -m cloudViewer.examples.aicore.model_zoo list --tasks all
    python -m cloudViewer.examples.aicore.rmbg_inference --models default --device cpu
    python -m cloudViewer.examples.aicore.yolo_inference --models default --device vulkan --visualize

Every task has a named example module, including ``rmbg_inference.py``,
``lightglue_feature_matching.py`` and ``querysplat_reconstruction.py``.
The shared tools also
support preparation, exact recipe selection, local inputs, per-session and
per-call JSON options, batch error collection and saved-result visualization.
An explicitly unavailable backend is an error; ``device="auto"`` permits
native fallback. The CUDA algorithms in a CloudViewer wheel and AICore's ggml
CUDA backend are independently configured.

Visualize predictions
---------------------

Add ``--visualize`` to a task example or ``model_zoo run`` to display results
after inference. To inspect existing output without rerunning a model:

.. code-block:: bash

    python -m cloudViewer.examples.aicore.visualize_results results/run-123/report.json --max-points 200000

The tools reuse CloudViewer's image and 3D geometry viewers for image overlays,
depth maps, point clouds, meshes, cameras and 3D detections. Close each window
to continue. Gaussian centers are a sampled point preview; QuerySplat's
rendered images display the actual splatting result. Text and embedding
previews are diagnostics. A working graphics context is required; omit
``--visualize`` for headless batches. Visualization does not change saved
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
