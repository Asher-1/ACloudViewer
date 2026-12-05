# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""lingbot public recipe signatures and installed-wheel inference."""

import numpy as np
import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    import cloudViewer as cv
    image = np.asarray(cv.io.read_image(row["input_paths"][0]))
    with ai.LingbotSession(**row["model_paths"],
                           **recipe.get("options", {}),
                           device=request.config.getoption("--aicore-device"),
                           threads=request.config.getoption(
                               "--aicore-threads")) as session:
        session.reset()
        first, = session.infer([image])
        snapshots = {
            name: np.asarray(getattr(first, name)).copy()
            for name in ("depth", "confidence", "w2c", "intrinsics")
        }
        session.reset()
        restarted, = session.infer([image])
        for name, expected in snapshots.items():
            np.testing.assert_allclose(getattr(restarted, name),
                                       expected,
                                       rtol=1e-5,
                                       atol=1e-6)
    for name, expected in snapshots.items():
        np.testing.assert_array_equal(getattr(first, name), expected)
    with pytest.raises(RuntimeError, match="closed"):
        session.reset()
