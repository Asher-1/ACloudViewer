# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""yolo public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)
    if recipe["id"].startswith(
        ("yolo-source/", "yolo-source-seg/", "yolo-source-pose/",
         "yolo-source-obb/", "doclayout-source/")):
        assert recipe["options"]["letterbox_auto"] is False
    if recipe["id"].startswith("yolo-source-seg/"):
        assert recipe["options"]["mask_policy"] == 2


@pytest.mark.parametrize("policy", [-1, 3, 2147483647])
def test_invalid_mask_policy_fails_before_model_loading(ai, tmp_path, policy):
    model = tmp_path / "unloaded.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="invalid YOLO mask policy"):
        ai.YoloSession(str(model), device="cpu", mask_policy=policy)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)
