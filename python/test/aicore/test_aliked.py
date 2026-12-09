# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""aliked public recipe signatures and installed-wheel inference."""

import pytest
import numpy as np
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.parametrize("options", [{
    "maximum_keypoints": 0
}, {
    "maximum_keypoints": -1
}, {
    "resize_long_edge": -1
}, {
    "detection_threshold": -0.1
}, {
    "detection_threshold": 1.1
}, {
    "detection_threshold": float("nan")
}, {
    "detection_threshold": float("inf")
}])
def test_invalid_extraction_options(ai, tmp_path, monkeypatch, options):
    cache = tmp_path / "cache"
    monkeypatch.setenv("CLOUDVIEWER_DATA_ROOT", str(cache))
    with pytest.raises(ValueError, match="maximum_keypoints must be positive"):
        ai.AlikedSession(str(tmp_path / "absent.gguf"), **options)
    assert not cache.exists()


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)

    # Results own their storage after session teardown; strided input is copied.
    image = np.random.default_rng(0).integers(0,
                                              256, (64, 128, 3),
                                              dtype=np.uint8)
    readonly = image.view()
    readonly.flags.writeable = False
    with ai.AlikedSession(row["model_paths"]["model_path"],
                          device=request.config.getoption("--aicore-device"),
                          threads=request.config.getoption("--aicore-threads"),
                          maximum_keypoints=64,
                          resize_long_edge=128) as session:
        for pixels in (image[:, ::2, :], image[:, :64, :],
                       image[::-1, ::2, ::-1], readonly):
            original = pixels.copy()
            strided = session.extract(pixels)
            tight = session.extract(np.array(pixels, order="C", copy=True))
            np.testing.assert_array_equal(strided.descriptors,
                                          tight.descriptors)
            np.testing.assert_array_equal(strided.keypoints, tight.keypoints)
            np.testing.assert_array_equal(pixels, original)
            assert strided.keypoints.shape[0] <= 64
            assert (strided.width, strided.height) == (pixels.shape[1],
                                                       pixels.shape[0])
        with pytest.raises((ValueError, TypeError)):
            session.extract(image.astype(np.float32))
        with pytest.raises((ValueError, TypeError)):
            session.extract(image[:, :, :2])
    session.close()
    assert np.isfinite(strided.descriptors).all()
    with pytest.raises(RuntimeError):
        session.extract(image)
    with ai.AlikedSession(row["model_paths"]["model_path"],
                          device=request.config.getoption("--aicore-device"),
                          threads=request.config.getoption("--aicore-threads"),
                          maximum_keypoints=64,
                          resize_long_edge=0) as session:
        unscaled = session.extract(readonly)
    np.testing.assert_array_equal(unscaled.keypoints, strided.keypoints)
    np.testing.assert_array_equal(unscaled.descriptors, strided.descriptors)
