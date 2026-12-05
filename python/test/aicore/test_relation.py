# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""relation public recipe signatures and installed-wheel inference."""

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
    with ai.RelationSession(**row["model_paths"],
                            **recipe.get("options", {}),
                            device=request.config.getoption("--aicore-device"),
                            threads=request.config.getoption(
                                "--aicore-threads")) as session:
        result = session.encode_text(["on", "beside"])
        embeddings = result.embeddings
        assert embeddings.ndim == 2 and embeddings.shape[0] == 2
        assert embeddings.shape[1] > 0 and np.isfinite(embeddings).all()
        assert np.all(np.linalg.norm(embeddings, axis=1) > 0)
        assert not np.array_equal(embeddings[0], embeddings[1])
        snapshot = embeddings.copy()
        np.testing.assert_allclose(session.encode_text(["on"]).embeddings[0],
                                   embeddings[0],
                                   rtol=1e-4,
                                   atol=1e-5)
    np.testing.assert_array_equal(embeddings, snapshot)
    with pytest.raises(RuntimeError, match="closed"):
        session.encode_text(["on"])
