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


def test_tracker_public_surface(ai):
    for name in ("segment_tracked_frame", "add_instance_from_mask",
                 "refine_instance", "tracker_frame_index"):
        assert hasattr(ai.SamSession, name), name


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    import cloudViewer as cv
    image = np.ascontiguousarray(
        np.asarray(cv.io.read_image(row["input_paths"][0]))[:, :, :3])
    height, width = image.shape[:2]
    display = None
    with ai.SamSession(**row["model_paths"],
                       **recipe.get("options", {}),
                       device=request.config.getoption("--aicore-device"),
                       threads=request.config.getoption(
                           "--aicore-threads")) as session:
        session.reset_tracker()
        assert session.tracker_frame_index == -1
        with pytest.raises(RuntimeError, match="track a frame"):
            session.add_instance([[width / 2, height / 2]])
        with pytest.raises(RuntimeError, match="track a frame"):
            session.segment_tracked_frame(positive_points=[[0, 0]])
        with pytest.raises(RuntimeError, match="track a frame"):
            session.add_instance_from_mask(np.zeros((height, width), np.uint8))
        with pytest.raises(RuntimeError, match="track a frame"):
            session.refine_instance(0, [[0, 0]])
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
            position = session.tracker_frame_index
            display = session.segment_tracked_frame(
                positive_points=[[width / 2, height / 2]])
            assert len(display.masks) == 1
            assert session.tracker_frame_index == position
            retained_mask = display.masks[0].alpha
            assert retained_mask.shape == (height, width)
            padded = np.zeros((height, width + 8), dtype=np.uint8)
            padded[:, :width] = retained_mask
            mask_instance = session.add_instance_from_mask(padded[:, :width])
            assert mask_instance != instance
            padded[:] = 0
            with pytest.raises(ValueError, match="grayscale"):
                session.add_instance_from_mask(image)
            with pytest.raises(TypeError, match="dtype uint8"):
                session.add_instance_from_mask(retained_mask.astype(np.float32))
            with pytest.raises(RuntimeError, match="refine_instance failed"):
                session.refine_instance(-1, [[width / 2, height / 2]])
            session.refine_instance(instance, [[width / 2, height / 2]])
            propagated = session.track(image, propagate=True)
            assert instance in propagated.instance_ids
            assert mask_instance in propagated.instance_ids
            assert len(propagated.masks) == len(propagated.instance_ids)
            assert np.isfinite(propagated.scores).all()
            session.reset_tracker()
            restarted = session.track(image, propagate=True)
            assert instance not in restarted.instance_ids
            np.testing.assert_array_equal(display.masks[0].alpha, retained_mask)
    with pytest.raises(RuntimeError, match="closed"):
        session.reset_tracker()
    with pytest.raises(RuntimeError, match="closed"):
        session.segment_tracked_frame(positive_points=[[0, 0]])
    with pytest.raises(RuntimeError, match="closed"):
        session.add_instance_from_mask(np.zeros((height, width), np.uint8))
    with pytest.raises(RuntimeError, match="closed"):
        session.refine_instance(0, [[0, 0]])
    with pytest.raises(RuntimeError, match="closed"):
        _ = session.tracker_frame_index
    if display is not None:
        np.testing.assert_array_equal(display.masks[0].alpha, retained_mask)
