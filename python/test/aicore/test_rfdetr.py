# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""rfdetr public recipe signatures and installed-wheel inference."""

import ast

import numpy as np
import pytest
from .signatures import check, check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)
    signature = ai.RfdetrSession.detect.__doc__.splitlines()[0]
    args = ast.parse('def ' + signature + ':\n    pass\n').body[0].args
    defaults = {
        parameter.arg: ast.literal_eval(value) for parameter, value in zip(
            args.args[-len(args.defaults):], args.defaults)
    }
    assert defaults == {'threshold': 0.5, 'top_k': 300}


def test_constructor_exposes_class_filter(ai):
    check(ai.RfdetrSession.__init__, {
        "model_path": "model.gguf",
        "device": "cpu",
        "class_ids": [],
    })


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    import cloudViewer as cv
    image = np.asarray(cv.io.read_image(row["input_paths"][0]))[:, :, :3]
    height, width = image.shape[:2]
    padded = np.zeros((height, width + 7, 3), dtype=np.uint8)
    padded[:, :width] = image
    borrowed = padded[:, :width]
    borrowed.flags.writeable = False
    with ai.RfdetrSession(**row["model_paths"],
                          **recipe.get("options", {}),
                          device=request.config.getoption("--aicore-device"),
                          threads=request.config.getoption(
                              "--aicore-threads")) as session:
        with pytest.raises(TypeError):
            session.detect(image.astype(np.float32))
        with pytest.raises(ValueError):
            session.detect(image[:, :, :2])
        with pytest.raises(TypeError):
            session.detect(image, top_k=-1)
        result = session.detect(borrowed)
        explicit = session.detect(borrowed, threshold=.5, top_k=300)
        assert isinstance(result, ai.SegmentationResult)
        assert len(result.detections) <= 300
        assert len(result.detections) == len(explicit.detections)
        assert list(result.labels) == list(explicit.labels)
        for actual, expected in zip(result.detections, explicit.detections):
            np.testing.assert_allclose(
                [actual.x1, actual.y1, actual.x2, actual.y2, actual.score], [
                    expected.x1, expected.y1, expected.x2, expected.y2,
                    expected.score
                ],
                rtol=1e-6,
                atol=1e-6)
        assert len(session.detect(borrowed, top_k=1).detections) <= 1
        assert len(result.labels) == len(result.detections)
        assert len(result.masks) in (0, len(result.detections))
        for detection in result.detections:
            assert np.isfinite([
                detection.x1, detection.y1, detection.x2, detection.y2,
                detection.score
            ]).all()
        masks = [mask.alpha for mask in result.masks]
        for mask in masks:
            assert mask.dtype == np.uint8 and mask.shape == (height, width)
            assert mask.flags.c_contiguous and mask.flags.owndata
        retained = [mask.copy() for mask in masks]
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.detect(borrowed)
    del result, padded, borrowed
    for mask, expected in zip(masks, retained):
        np.testing.assert_array_equal(mask, expected)
