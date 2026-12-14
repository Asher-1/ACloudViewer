# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""yolo public recipe signatures and installed-wheel inference."""

import numpy as np
import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)
    if recipe["id"].startswith(
        ("yolo-source/", "yolo-source-seg/", "yolo-source-pose/",
         "yolo-source-obb/", "yolo-source-csl-obb/", "doclayout-source/")):
        assert recipe["options"]["letterbox_auto"] is False
    if recipe["id"].startswith("yolo-source-csl-obb/"):
        assert recipe["method"] == "detect_oriented"
        assert recipe["options"]["confidence"] == 0.25
        assert recipe["options"]["iou"] == 0.2
    if recipe["id"].startswith("yolo-source-carbus-obb/"):
        assert recipe["options"] == {
            "letterbox_auto": False,
            "confidence": 0.1,
            "iou": 0.5
        }
    if recipe["id"].startswith("yolo-source-seg/"):
        assert recipe["options"]["mask_policy"] == 2


@pytest.mark.parametrize("policy", [-1, 4, 2147483647])
def test_invalid_mask_policy_fails_before_model_loading(ai, tmp_path, policy):
    model = tmp_path / "unloaded.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="invalid YOLO mask policy"):
        ai.YoloSession(str(model), device="cpu", mask_policy=policy)


@pytest.mark.parametrize("policy", [0, 1, 2, 3])
def test_valid_mask_policy_reaches_model_loading(ai, tmp_path, policy):
    model = tmp_path / "unloaded.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(RuntimeError):
        ai.YoloSession(str(model), device="cpu", mask_policy=policy)


@pytest.mark.parametrize("policy", ["", "F32", "float32", "automatic"])
def test_invalid_attention_accumulation(ai, tmp_path, policy):
    model = tmp_path / "unloaded.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="attention_accumulation must be"):
        ai.YoloSession(str(model), device="cpu", attention_accumulation=policy)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    if recipe["session"] == "YoloSession":
        import cloudViewer as cv
        image = np.asarray(cv.io.read_image(row["input_paths"][0]))
        for policy in ("upstream", "f32"):
            options = dict(recipe.get("options", {}))
            if policy == "f32":
                options["attention_accumulation"] = policy
            with ai.YoloSession(**row["model_paths"],
                                **options,
                                device=request.config.getoption(
                                    "--aicore-device"),
                                threads=request.config.getoption(
                                    "--aicore-threads")) as session:
                assert session.attention_accumulation == policy
                with pytest.raises(AttributeError):
                    session.attention_accumulation = policy
                result = getattr(session,
                                 recipe["method"])(image,
                                                   **recipe.get("call", {}))
                assert result is not None
            with pytest.raises(RuntimeError, match="closed"):
                _ = session.attention_accumulation


@pytest.mark.parametrize("size", [(0, 320), (-1, 320), (320, -1)])
def test_invalid_input_size(ai, size):
    with pytest.raises(ValueError, match="input_size"):
        ai.YoloSession("absent.gguf", input_size=size)


@pytest.mark.parametrize("boxes, classes", [
    ([[0, 0, 10, 10], [10, 10, 20, 20]], [0]),
    ([[0, 0, 10, 10], [10, 10, 20, 20]], [0, 2]),
    ([[0, 0, 10, 10]], [-1]),
    ([[0, 0, 0, 0], [10, 10, 20, 20]], [0, 0]),
])
def test_invalid_visual_prompt_classes(ai, tmp_path, request, boxes, classes):
    model = tmp_path / "unloaded.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="visual_prompt_classes"):
        ai.YoloSession(str(model),
                       device=request.config.getoption("--aicore-device"),
                       visual_prompts=boxes,
                       visual_prompt_classes=classes)


@pytest.mark.aicore_model
def test_canvas_and_top_k(ai, data_root, model_execution, request):
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _prepare_recipe
    recipe = next(r for r in ai.example_catalog()
                  if r["id"].startswith("yolo-detect/") and r["default"])
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    image = np.asarray(cv.io.read_image(paths[0]))
    options = dict(device=request.config.getoption("--aicore-device"),
                   threads=request.config.getoption("--aicore-threads"),
                   input_size=(320, 320),
                   letterbox_auto=False)
    with ai.YoloSession(**models, **options) as session:
        baseline = np.array([[d.x1, d.y1, d.x2, d.y2, d.score, d.class_id]
                             for d in session.detect(image).detections])
    with ai.YoloSession(**models, **options, top_k=1) as session:
        limited = np.array([[d.x1, d.y1, d.x2, d.y2, d.score, d.class_id]
                            for d in session.detect(image).detections])
    assert len(baseline) > 1 and len(limited) == 1
    np.testing.assert_allclose(limited[0],
                               baseline[baseline[:, 4].argmax()],
                               rtol=1e-5,
                               atol=1e-5)
    assert np.all(limited[:, [0, 2]] <= image.shape[1])
    assert np.all(limited[:, [1, 3]] <= image.shape[0])


def test_top_k_overflow(ai):
    with pytest.raises(ValueError, match="top_k"):
        ai.YoloSession("absent.gguf", top_k=2**31)
