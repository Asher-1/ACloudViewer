# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""aliked public recipe signatures and installed-wheel inference."""

import pytest
import numpy as np
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)

    # Results own their storage after session teardown; strided input is copied.
    image = np.random.default_rng(0).integers(0,
                                              256, (64, 128, 3),
                                              dtype=np.uint8)
    with ai.AlikedSession(row["model_paths"]["model_path"],
                          device=request.config.getoption("--aicore-device"),
                          threads=4) as session:
        strided = session.extract(image[:, ::2, :])
        tight = session.extract(np.ascontiguousarray(image[:, ::2, :]))
        np.testing.assert_array_equal(strided.descriptors, tight.descriptors)
        np.testing.assert_array_equal(strided.keypoints, tight.keypoints)
        with pytest.raises((ValueError, TypeError)):
            session.extract(image.astype(np.float32))
        with pytest.raises((ValueError, TypeError)):
            session.extract(image[:, :, :2])
    session.close()
    assert np.isfinite(strided.descriptors).all()
    with pytest.raises(RuntimeError):
        session.extract(image)
