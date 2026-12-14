# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""D-FINE detection, pose, lane, classification and CLIP recipe contracts."""

import json
from pathlib import Path

import numpy as np
import pytest
from cloudViewer._aicore_examples import _read_image
from .signatures import check, check_recipe_signature
from .inference import check_recipe_inference


def session_paths(models):
    if "bundle" not in models:
        return models
    bundle = models["bundle"]
    assert set(bundle) == {"detector", "pose"}
    assert len({str(Path(path).parent) for path in bundle.values()}) == 1
    return {"model_path": bundle["detector"]}


def test_recipe_signature(ai, recipe):
    paths = session_paths(recipe["models"])
    call = dict(recipe.get("call", {}))
    if "labels" in call:
        check(ai.DfineSession.set_classes, {"labels": call.pop("labels")})
    check_recipe_signature(
        ai,
        recipe,
        paths=paths,
        call=call,
        positional=0 if recipe["method"] == "encode_text" else 1)
    if Path(paths["model_path"]).name.startswith("rio_detr_"):
        assert recipe["method"] == "detect_oriented"
        assert recipe["inputs"][0]["asset"] == "xanylabeling-obb-harbor-image"
    if "bundle" in recipe["models"]:
        assert recipe["options"]["pose_pipeline"] is True
        assert recipe["method"] == "detect_pose"


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    if recipe["method"] not in ("detect", "detect_oriented"):
        return
    image = _read_image(row["input_paths"][0])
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


@pytest.mark.aicore_model
def test_typed_modes_and_owned_results(ai, recipe, data_root, model_execution,
                                       request, tmp_path):
    if recipe["method"] in ("detect", "detect_oriented"):
        return
    prepared = ai.prepare_examples(tasks="dfine",
                                   models=recipe["id"],
                                   data_root=data_root)
    assert len(prepared) == 1 and prepared[0]["status"] == "ok"
    row = prepared[0]
    images = [_read_image(path) for path in row["input_paths"]]
    call = dict(recipe.get("call", {}))
    labels = call.pop("labels", None)
    options = dict(recipe.get("options", {}),
                   threads=request.config.getoption("--aicore-threads"))
    method = recipe["method"]
    with ai.DfineSession(**session_paths(row["model_paths"]),
                         device=request.config.getoption("--aicore-device"),
                         **options) as session:
        assert session.device.lower() != "cpu"
        assert session.stage_backend(0).upper().startswith(
            ("CUDA", "VULKAN", "METAL", "MTL"))
        if "bundle" in row["model_paths"] or "text_model_path" in row[
                "model_paths"]:
            assert session.stage_backend(1).upper().startswith(
                ("CUDA", "VULKAN", "METAL", "MTL"))
        with pytest.raises(ValueError):
            session.stage_backend(2)
        if labels is not None:
            session.set_classes(labels)
        positional = [] if method == "encode_text" else [images[0]]
        result = getattr(session, method)(*positional, **call)
        if method in ("pose", "detect_pose"):
            values = [[[point.x, point.y, point.visibility]
                       for point in person]
                      for person in result.keypoints]
            assert values and np.isfinite(values).all()
            assert len(values) == len(result.detections) == len(
                result.keypoint_labels)
            assert all(
                len(points) == len(names) and all(names)
                for points, names in zip(values, result.keypoint_labels))
            if method == "pose":
                with pytest.raises(RuntimeError):
                    session.pose(images[0], [0, 0, 0, 0])
        elif method == "detect_lanes":
            assert result.lanes
            values = [np.array(lane.points) for lane in result.lanes]
            assert all(points.ndim == 2 and points.shape[1] == 2 and
                       len(points) >= 2 and np.isfinite(points).all()
                       for points in values)
            assert all(
                np.isfinite(lane.spline_points).all() for lane in result.lanes)
        elif method == "classify":
            values = np.array(result.probabilities)
            assert len(values) == len(
                result.labels) and np.isfinite(values).all()
            assert np.all(values >= 0) and np.isclose(
                values.sum(), 1, atol=1e-5)
            if labels is not None:
                assert result.labels == labels and not result.logits
                with pytest.raises(ValueError):
                    session.set_classes(["bad\0label"])
                session.set_classes(list(reversed(labels)))
                assert session.classify(images[0]).labels == list(
                    reversed(labels))
                assert result.labels == labels
                session.set_classes([])
                with pytest.raises(RuntimeError):
                    session.classify(images[0])
                session.set_classes(labels)
            else:
                assert len(result.logits) == len(values)
                assert np.isfinite(result.logits).all()
        else:
            values = result.embeddings.copy()
            assert values.shape == (1, 512) and np.isfinite(values).all()
            assert result.embeddings.flags.owndata
            assert np.isclose(np.linalg.norm(values), 1, atol=1e-5)
            raw_call = dict(call, normalized=False)
            raw_result = getattr(session, method)(*positional, **raw_call)
            raw_values = raw_result.embeddings.copy()
            raw_norm = np.linalg.norm(raw_values)
            assert raw_result.embeddings.flags.owndata
            assert np.isfinite(raw_values).all() and raw_norm > 0
            assert not np.isclose(raw_norm, 1, atol=1e-5)
            np.testing.assert_allclose(raw_values / raw_norm,
                                       values,
                                       rtol=1e-5,
                                       atol=1e-6)
            if method == "encode_text":
                tokens = list(session.tokens)
                assert len(tokens) == 52
                session.encode_text("")
                assert len(session.tokens) == 52 and len(tokens) == 52
                assert result.timings.valid_fields == 0
                with pytest.raises(ValueError):
                    session.encode_text("bad\0text")
        # A later inference must not overwrite any returned result storage.
        getattr(session, method)(*positional, **call)
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        getattr(session, method)(*positional, **call)
    if method in ("pose", "detect_pose"):
        np.testing.assert_array_equal(values,
                                      [[[point.x, point.y, point.visibility]
                                        for point in person]
                                       for person in result.keypoints])
    elif method == "detect_lanes":
        for expected, lane in zip(values, result.lanes):
            np.testing.assert_array_equal(expected, lane.points)
    elif method == "classify":
        np.testing.assert_array_equal(values, result.probabilities)
    else:
        np.testing.assert_array_equal(values, result.embeddings)
        np.testing.assert_array_equal(raw_values, raw_result.embeddings)
