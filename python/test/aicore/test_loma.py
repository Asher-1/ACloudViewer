# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""loma public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    paths = dict(recipe["models"])
    for role in ("detector", "descriptor"):
        check(
            getattr(ai, "Loma" + role.title() + "Session").__init__, {
                "model_path": paths.pop(role),
                "device": "cpu"
            })
    check(ai.LomaDetectorSession.detect, {"image": None})
    check(ai.LomaDescriptorSession.describe, {"image": None, "features": None})
    check_recipe_signature(ai, recipe, paths=paths, positional=2)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)
