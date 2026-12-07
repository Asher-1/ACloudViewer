# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""yolo public recipe signatures and installed-wheel inference."""

import numpy as np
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


@pytest.mark.parametrize("policy", ["", "F32", "float32", "automatic"])
def test_invalid_attention_accumulation(ai, tmp_path, policy):
    model = tmp_path / "unloaded.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="attention_accumulation must be"):
        ai.YoloSession(str(model), device="cpu", attention_accumulation=policy)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    if recipe["session"] == "YoloSession":
        import cloudViewer as cv
        image = np.asarray(cv.io.read_image(row["input_paths"][0]))
        for policy in ("upstream", "f32"):
            options = dict(recipe.get("options", {}))
            if policy == "f32":
                options["attention_accumulation"] = policy
            with ai.YoloSession(**row["model_paths"],
                                **options,
                                device=request.config.getoption(
                                    "--aicore-device"),
                                threads=request.config.getoption(
                                    "--aicore-threads")) as session:
                assert session.attention_accumulation == policy
                with pytest.raises(AttributeError):
                    session.attention_accumulation = policy
                result = getattr(session,
                                 recipe["method"])(image,
                                                   **recipe.get("call", {}))
                assert result is not None
            with pytest.raises(RuntimeError, match="closed"):
                _ = session.attention_accumulation
