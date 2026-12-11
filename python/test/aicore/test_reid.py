# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""reid public recipe signatures and installed-wheel inference."""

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
    image = np.ascontiguousarray(
        np.asarray(cv.io.read_image(row["input_paths"][0]))[:, :, :3])
    height, width = image.shape[:2]
    boxes = [[0, 0, width, height]]
    with ai.ReidSession(**row["model_paths"],
                        **recipe.get("options", {}),
                        device=request.config.getoption("--aicore-device"),
                        threads=request.config.getoption(
                            "--aicore-threads")) as session:
        actual = session.device.lower()
        requested = request.config.getoption("--aicore-device").split(":")[0]
        if requested in ("cpu", "cuda", "vulkan", "metal"):
            assert requested in actual
        empty = session.embed(image, []).embeddings
        assert empty.dtype == np.float32 and empty.shape == (0, 0)
        assert empty.flags.c_contiguous
        with pytest.raises(TypeError):
            session.embed(image.astype(np.float32), boxes)
        with pytest.raises(TypeError):
            session.embed(image, [[0, 0, width]])
        result = session.embed(image, boxes)
        embeddings = result.embeddings
        assert embeddings.dtype == np.float32
        assert embeddings.shape[0] == 1 and embeddings.shape[1] > 0
        assert embeddings.flags.c_contiguous and np.isfinite(embeddings).all()
        assert session.embed(image, []).embeddings.shape == (0, 0)
        np.testing.assert_array_equal(
            session.embed(image, boxes).embeddings, embeddings)
        # Upstream save_one_box adds pad=10 to each dimension in total.
        # This interior 210x210 box expands to [188:412, 128:352], so
        # embedding its 224x224 crop must reproduce the boxed result.
        # Supply margins explicitly; catalog samples may be smaller than it.
        padded = np.pad(image, ((224, 224), (224, 224), (0, 0)), mode="reflect")
        crop = np.ascontiguousarray(padded[128:352, 188:412])
        np.testing.assert_array_equal(
            session.embed(padded, [[195.5, 135.5, 405.5, 345.5]]).embeddings,
            session.embed(crop, [[0, 0, 224, 224]]).embeddings)
    del result
    assert np.isfinite(embeddings).all() and empty.shape == (0, 0)
    with pytest.raises(RuntimeError, match="closed"):
        session.embed(image, boxes)
    with pytest.raises(RuntimeError, match="closed"):
        _ = session.device
