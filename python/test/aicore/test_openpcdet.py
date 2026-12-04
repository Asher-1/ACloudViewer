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
