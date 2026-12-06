# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""facedetect public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    paths = dict(recipe["models"])
    call = dict(recipe.get("call", {}))
    if "landmark_model" in paths:
        check(ai.FaceSession.__init__, {
            "model_path": paths.pop("landmark_model"),
            "device": "cpu"
        })
        call["landmark_model"] = None
    check_recipe_signature(ai, recipe, paths=paths, call=call)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)
