# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""trellis public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai,
                           recipe,
                           data_root,
                           model_execution,
                           request,
                           tmp_path,
                           session_options=dict(shape_dec_placement="cpu",
                                                sdpa_exact=True),
                           call_options=dict(steps=2, texture_steps=2))


@pytest.mark.parametrize("options", [
    dict(shape_dec_placement="invalid"),
    dict(sdpa_exact=True, sdpa_flash=True)
])
def test_invalid_execution_controls(ai, options):
    with pytest.raises(ValueError):
        ai.TrellisSession({}, **options)
