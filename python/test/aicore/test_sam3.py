# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""sam3 public recipe signatures and installed-wheel inference."""

from pathlib import Path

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
    with ai.SamSession(**row["model_paths"],
                       **recipe.get("options", {}),
                       device=request.config.getoption("--aicore-device"),
                       threads=request.config.getoption(
                           "--aicore-threads")) as session:
        session.reset_tracker()
        with pytest.raises(RuntimeError, match="track a frame"):
            session.add_instance([[width / 2, height / 2]])
        # SAM-HQ is a still-image model; rejection is part of its contract.
        if "sam-hq" in Path(row["model_paths"]["model_path"]).name:
            with pytest.raises(RuntimeError, match="tracker creation failed"):
                session.track(image)
        else:
            session.track(image)
            instance = session.add_instance(
                [[width / 2, height / 2]],
                box=[width * 0.2, height * 0.2, width * 0.8, height * 0.8])
            assert instance >= 0
            propagated = session.track(image, propagate=True)
            assert instance in propagated.instance_ids
            assert len(propagated.masks) == len(propagated.instance_ids)
            assert np.isfinite(propagated.scores).all()
            session.reset_tracker()
            restarted = session.track(image, propagate=True)
            assert instance not in restarted.instance_ids
    with pytest.raises(RuntimeError, match="closed"):
        session.reset_tracker()
