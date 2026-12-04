# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""table public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    paths = dict(recipe["models"])
    check(
        ai.OcrSession.__init__, {
            "detector_path": paths.pop("detector"),
            "recognizer_path": paths.pop("recognizer"),
            "device": "cpu"
        })
    call = dict(recipe.get("call", {}), ocr=None)
    check_recipe_signature(ai, recipe, paths=paths, call=call)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)
