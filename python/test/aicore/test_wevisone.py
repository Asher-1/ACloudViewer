# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""wevisone public recipe signatures and installed-wheel inference."""

from pathlib import Path

import cloudViewer as cv
import numpy as np
import pytest
from .signatures import check, check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


def test_constructor_exposes_optional_exact_log_library(ai):
    check(
        ai.WeVisOneSession.__init__, {
            "vlm_path": "vlm.gguf",
            "projector_path": "projector.gguf",
            "mkl_log_lib": "/opt/libtorch/lib/libtorch_cpu.so",
        })


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.aicore_model
def test_segmentation_retains_all_instance_masks(ai, data_root, model_execution,
                                                 request):
    catalog = ai.example_catalog()
    recipe = next(
        r for r in catalog
        if r["id"] == "wevisone-segmentation/wevisone-vlm-2b-q4_K_M.gguf")
    sample = next(r for r in catalog if r["id"] ==
                  "wevisone-count_box/wevisone-vlm-2b-q4_K_M.gguf")["inputs"][0]
    path = next(p for p in ai.prepare_sample(sample["asset"], data_root)
                if Path(p).as_posix().endswith(sample["path"]))
    image = np.ascontiguousarray(np.asarray(cv.io.read_image(path))[:, :, :3])
    models = {
        key: ai.prepare_model(value, data_root)
        for key, value in recipe["models"].items()
    }
    with ai.WeVisOneSession(**models,
                            device=request.config.getoption("--aicore-device"),
                            threads=request.config.getoption(
                                "--aicore-threads"),
                            maximum_tokens=512,
                            decode_masks=True) as session:
        result = session.infer([image], task="segmentation", query="people")[0]
    # Read after session closure: each OBJ must have an owned, distinct plane.
    masks = result.masks
    assert len(masks) == result.matte_count >= 2
    assert len(masks) == sum(item.has_object for item in result.items)
    for mask in masks:
        assert mask.dtype == np.float32 and mask.shape == image.shape[:2]
        assert np.isfinite(mask).all() and (mask >= 0).all() and (mask
                                                                  <= 1).all()
    assert any(not np.array_equal(masks[0], mask) for mask in masks[1:])
    np.testing.assert_array_equal(result.matte, masks[0])
    masks[0][:] = -1
    assert (result.masks[0] >= 0).all()
