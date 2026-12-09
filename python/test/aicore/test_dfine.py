# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""DFINE axis-aligned, mask and RiO rotated-box recipes."""

import json
from pathlib import Path

import numpy as np
import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)
    if Path(recipe["models"]["model_path"]).name.startswith("rio_detr_"):
        assert recipe["method"] == "detect_oriented"
        assert recipe["inputs"][0]["asset"] == "xanylabeling-obb-harbor-image"


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    import cloudViewer as cv
    image = np.asarray(cv.io.read_image(row["input_paths"][0]))
    with ai.DfineSession(**row["model_paths"],
                         device=request.config.getoption("--aicore-device"),
                         threads=request.config.getoption(
                             "--aicore-threads")) as session:
        baseline = session.detect(image, threshold=0.001, top_k=10)
        selected = baseline.detections[0].class_id if baseline.detections else 0
        session.set_class_filter([selected])
        session.set_iou_threshold(0.4)
        filtered = session.detect(image, threshold=0.001, top_k=10)
        assert all(box.class_id == selected for box in filtered.detections)
        with pytest.raises(RuntimeError):
            session.set_class_filter([2**31 - 1])
        for value in (float("nan"), float("inf"), 1.1):
            with pytest.raises(RuntimeError):
                session.set_iou_threshold(value)
        session.set_class_filter([])
        session.set_iou_threshold(0)
        restored = session.detect(image, threshold=0.001, top_k=10)
        assert [box.class_id for box in restored.detections
               ] == [box.class_id for box in baseline.detections]
    with pytest.raises(RuntimeError, match="closed"):
        session.set_class_filter([])
    with pytest.raises(RuntimeError, match="closed"):
        session.set_iou_threshold(0)
    if recipe["method"] != "detect_oriented":
        return

    def read_boxes(run):
        outputs = [p for p in run["outputs"] if Path(p).suffix == ".json"]
        assert len(outputs) == 1
        payload = json.loads(Path(outputs[0]).read_text())
        boxes = payload["boxes"]
        assert boxes and len(boxes) == len(payload["labels"])
        for box in boxes:
            values = [box[k] for k in ("cx", "cy", "w", "h", "angle", "score")]
            assert np.isfinite(values).all()
            assert box["w"] > 0 and box["h"] > 0
            assert abs(box["angle"]) <= 2 * np.pi
            assert 0 <= box["score"] <= 1
            assert box["class_id"] >= 0
        return boxes

    boxes = read_boxes(row)
    selected_class = boxes[0]["class_id"]
    filtered = ai.run_recipe(
        recipe["id"],
        device=request.config.getoption("--aicore-device"),
        data_root=data_root,
        output_dir=tmp_path / "class-filter",
        session_options=dict(
            threads=request.config.getoption("--aicore-threads")),
        call_options=dict(threshold=0.001,
                          top_k=3,
                          class_ids=[selected_class],
                          iou_threshold=0.4))
    filtered_boxes = read_boxes(filtered)
    assert len(filtered_boxes) <= 3
    assert all(box["class_id"] == selected_class for box in filtered_boxes)
