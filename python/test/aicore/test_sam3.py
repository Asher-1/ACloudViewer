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
    if recipe["method"] == "count":
        _check_counting_lifecycle(ai, row, recipe, image, request)
        return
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


@pytest.mark.parametrize("options", [
    dict(assoc_iou_threshold=float("nan")),
    dict(score_threshold=2),
    dict(nms_threshold=-1),
    dict(hotstart_delay=-1),
    dict(max_keep_alive=-1),
    dict(recondition_every=-1),
    dict(fill_hole_area=-1),
    dict(original_sam_input_height=0),
    dict(original_sam_input_height=1025)
])
def test_invalid_tracker_controls(ai, options):
    with pytest.raises(ValueError):
        ai.SamSession("absent.gguf", **options)


@pytest.mark.aicore_model
def test_original_sam_input_height(ai, data_root, model_execution, request):
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _prepare_recipe

    recipe = next(r for r in ai.example_catalog()
                  if r["id"] == "sam3-visual/sam-mobile-source-f32.gguf")
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    image = np.asarray(cv.io.read_image(paths[0]))[:, :, :3]
    h, w = image.shape[:2]
    with ai.SamSession(**models,
                       device=request.config.getoption("--aicore-device"),
                       threads=request.config.getoption("--aicore-threads"),
                       original_sam_input_height=682) as session:
        result = session.segment(image,
                                 boxes=[[w * .2, h * .2, w * .8, h * .8]])
    assert len(result.masks) == 1
    assert result.masks[0].alpha.shape == (h, w)
    assert np.isfinite(result.iou).all()

    sam2 = next(r for r in ai.example_catalog()
                if r["id"] == "sam3-visual/sam2.1_hiera_tiny_q8_0.gguf")
    path = ai.prepare_model(sam2["models"]["model_path"], data_root)
    with pytest.raises(RuntimeError, match="requires an original SAM model"):
        ai.SamSession(path,
                      device="cpu",
                      threads=1,
                      original_sam_input_height=682)


@pytest.mark.aicore_model
def test_tracker_controls_lifecycle(ai, data_root, model_execution, request):
    import numpy as np
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _prepare_recipe
    recipe = next(
        r for r in ai.example_catalog() if r["task"] == "sam3" and r["default"])
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    image = np.asarray(cv.io.read_image(paths[0]))[:, :, :3]
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    mask[h // 3:2 * h // 3, w // 3:2 * w // 3] = 255
    with ai.SamSession(**models,
                       device=request.config.getoption("--aicore-device"),
                       threads=request.config.getoption("--aicore-threads"),
                       score_threshold=0.6,
                       nms_threshold=0.2,
                       assoc_iou_threshold=0.3,
                       hotstart_delay=0,
                       max_keep_alive=4,
                       recondition_every=1,
                       fill_hole_area=0) as session:
        session.track(image, propagate=False)
        identity = session.add_instance_from_mask(mask)
        result = session.track(image, propagate=True)
        assert identity in result.instance_ids
        assert result.masks and result.masks[0].alpha.shape == mask.shape
        retained = result.masks[0].alpha.copy()
        session.reset_tracker()
        assert session.tracker_frame_index == 0
        restarted = session.track(image, propagate=False)
        assert not restarted.instance_ids
    np.testing.assert_array_equal(result.masks[0].alpha, retained)


def _check_counting_lifecycle(ai, row, recipe, image, request):
    """Counting results own their buffers across cache resets and close."""
    boxes = recipe['call']['boxes']
    h, w = image.shape[:2]
    padded = np.zeros((h, w + 11, 3), np.uint8)
    padded[:, :w] = image
    with ai.SamSession(**row['model_paths'],
                       device=request.config.getoption('--aicore-device'),
                       threads=request.config.getoption(
                           '--aicore-threads')) as session:
        result = session.count(padded[:, :w], boxes)
        retained = np.asarray(result.boxes).copy()
        candidates = np.asarray(result.candidate_boxes).copy()
        scores = np.asarray(result.candidate_scores).copy()
        assert retained.shape[1:] == (4,) and len(retained) > 0
        assert candidates.shape == (len(scores), 4)
        assert np.isfinite(scores).all()
        assert result.timings.valid_fields == 23
        padded[:] = 0
        cached = session.count_exemplars(boxes)
        np.testing.assert_array_equal(cached.boxes, retained)
        session.clear_image()
        assert not session.has_encoded_image
        with pytest.raises(RuntimeError, match='encoded GeCo image'):
            session.count_exemplars(boxes)
        reloaded = session.count(image, boxes)
        np.testing.assert_array_equal(reloaded.boxes, retained)
    np.testing.assert_array_equal(result.boxes, retained)
    np.testing.assert_array_equal(result.candidate_boxes, candidates)
    np.testing.assert_array_equal(result.candidate_scores, scores)
    with pytest.raises(RuntimeError, match='closed'):
        session.count_exemplars(boxes)
    with pytest.raises(RuntimeError, match='closed'):
        session.clear_image()
