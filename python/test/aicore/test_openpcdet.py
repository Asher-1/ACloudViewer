# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""openpcdet public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    call = dict(recipe.get("call", {}))
    call.pop("point_dimension", None)
    if recipe["method"] == "detect_scene":
        call.update({
            name: None for name in ("images", "lidar_to_image",
                                    "camera_to_lidar", "camera_intrinsics",
                                    "image_augmentation", "lidar_augmentation")
        })
    check_recipe_signature(ai, recipe, call=call)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.parametrize("options", [
    dict(score_threshold=-0.1),
    dict(score_threshold=float("inf")),
    dict(nms_threshold=1.1),
    dict(nms_threshold=float("inf")),
    dict(max_boxes=-1)
])
def test_invalid_detection_controls(ai, options):
    with pytest.raises(ValueError):
        ai.OpenPCDetSession("absent.gguf", **options)


@pytest.mark.aicore_model
def test_detection_limits(ai, data_root, model_execution, request):
    import numpy as np
    from cloudViewer._aicore_examples import _prepare_recipe
    recipe = next(r for r in ai.example_catalog()
                  if r["id"].startswith("openpcdet/") and r["default"])
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    points = np.fromfile(paths[0], dtype="<f4").reshape(-1, 4)
    options = dict(device=request.config.getoption("--aicore-device"),
                   threads=request.config.getoption("--aicore-threads"))
    with ai.OpenPCDetSession(**models, **options,
                             score_threshold=0.3) as session:
        baseline = np.asarray(session.detect(points).boxes)
    assert len(baseline) > 1
    with ai.OpenPCDetSession(**models,
                             **options,
                             score_threshold=0.3,
                             max_boxes=1,
                             nms_threshold=0.01) as session:
        limited = np.asarray(session.detect(points).boxes)
    assert len(limited) == 1
    np.testing.assert_allclose(limited[0],
                               baseline[baseline[:, -1].argmax()],
                               rtol=1e-5,
                               atol=1e-5)
    with ai.OpenPCDetSession(**models, **options, score_threshold=1) as session:
        assert len(session.detect(points).boxes) == 0
