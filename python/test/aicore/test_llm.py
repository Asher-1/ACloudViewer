# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""llm public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    call = dict(recipe.get("call", {}), images=[])
    check_recipe_signature(ai, recipe, call=call, positional=0)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)
