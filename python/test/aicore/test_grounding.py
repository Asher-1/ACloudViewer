# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""grounding public recipe signatures and installed-wheel inference."""

import pytest
import numpy as np
from cloudViewer._aicore_examples import _read_image
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    if recipe['method'] != 'propose':
        return
    image = _read_image(row['input_paths'][0])
    padded = np.zeros((image.shape[0], image.shape[1] + 11, image.shape[2]),
                      dtype=np.uint8)
    padded[:, :image.shape[1]] = image
    strided = padded[:, :image.shape[1]]
    assert not strided.flags.c_contiguous
    with ai.GroundingSession(**row['model_paths'],
                             device=request.config.getoption('--aicore-device'),
                             threads=request.config.getoption(
                                 '--aicore-threads')) as session:
        assert session.device.lower() != 'cpu'
        assert session.family == 'upn-large'
        options = dict(recipe['call'], score_threshold=0, iou_threshold=0)
        result = session.propose(image, **options)
        assert result.query_count == 900 and not result.token_ids
        boxes, logits = result.raw_boxes, result.token_logits
        assert boxes.shape == (900, 4) and logits.shape == (900, 1)
        assert boxes.dtype == logits.dtype == np.float32
        assert boxes.flags.owndata and logits.flags.owndata
        assert np.isfinite(boxes).all() and np.isfinite(logits).all()
        assert np.all((boxes >= 0) & (boxes <= 1))
        assert len(result.detections.detections) == 900
        assert result.detections.labels == ['OBJECT'] * 900
        for box in result.detections.detections:
            assert all(
                float(value).is_integer()
                for value in (box.x1, box.y1, box.x2, box.y2))
        repeated = session.propose(strided, **options)
        np.testing.assert_array_equal(boxes, repeated.raw_boxes)
        np.testing.assert_array_equal(logits, repeated.token_logits)
        for name in ('score_threshold', 'iou_threshold'):
            for value in (-.1, 1.1, float('nan'), float('inf')):
                with pytest.raises(RuntimeError):
                    session.propose(image, **dict(options, **{name: value}))
        with pytest.raises(ValueError, match='coarse or fine'):
            session.propose(image, mode='invalid')
        saved_boxes, saved_logits = boxes.copy(), logits.copy()
        del result, repeated
    session.close()
    with pytest.raises(RuntimeError, match='closed'):
        session.propose(image)
    np.testing.assert_array_equal(boxes, saved_boxes)
    np.testing.assert_array_equal(logits, saved_logits)
