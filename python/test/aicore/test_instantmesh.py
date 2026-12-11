# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""instantmesh public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)
    check(ai.InstantMeshSession.generate, {"grid_scale": 1.8}, 1)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai,
                           recipe,
                           data_root,
                           model_execution,
                           request,
                           tmp_path,
                           call_options=dict(grid_scale=1.8,
                                             steps=2,
                                             grid_resolution=32))
