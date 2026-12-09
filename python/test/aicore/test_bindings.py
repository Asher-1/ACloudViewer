# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Shared runtime, lifetime and owned array contracts."""

import ast
import inspect
import os
import subprocess
import sys
import numpy as np
import pytest


def test_cpu_fallback_matches_wheel_features():
    result = subprocess.run([
        sys.executable, "-c", "import cloudViewer as cv; "
        "assert cv.__DEVICE_API__ == 'cpu'; "
        "assert cv._build_config['BUILD_GUI'] == "
        "hasattr(cv.visualization, 'gui')"
    ],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
                            capture_output=True,
                            text=True,
                            timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_session_lifetime_surface(session_type):
    for name in ("close", "__enter__", "__exit__"):
        assert callable(getattr(session_type, name)), (session_type, name)


def test_session_help(session_type):
    assert inspect.getdoc(session_type), session_type.__name__
    methods = {"__init__": session_type.__init__}
    methods.update((name, value)
                   for name, value in inspect.getmembers(session_type)
                   if not name.startswith("_") and callable(value))
    for name, method in methods.items():
        signature, separator, description = (inspect.getdoc(method) or
                                             "").partition("\n\n")
        assert signature and separator and description.strip(), (
            session_type.__name__, name, "signature-only or missing help")
    assert "device: str = 'auto'" in inspect.getdoc(session_type.__init__), (
        session_type.__name__, "sessions must defer device selection to AICore")


def test_missing_local_model_fails_without_download(session_type, tmp_path,
                                                    monkeypatch):
    monkeypatch.setenv("CLOUDVIEWER_DATA_ROOT", str(tmp_path / "absent-cache"))
    line = session_type.__init__.__doc__.splitlines()[0].replace(
        "IntVector[]", "[]")
    args = ast.parse("def " + line + ":\n    pass\n").body[0].args
    required = [
        arg.arg for arg in args.args[:-len(args.defaults)] if arg.arg != "self"
    ]
    options = {
        name: {} if name == "paths" else str(tmp_path / "absent-model")
        for name in required
    }
    with pytest.raises((RuntimeError, ValueError)):
        session_type(device="cpu", **options)
    assert not (tmp_path / "absent-cache").exists()


@pytest.mark.parametrize("count", [0, 2])
def test_feature_arrays_own_their_storage(ai, count):
    keypoints = np.ones((count, 4), dtype=np.float32)
    descriptors = np.arange(count * 8, dtype=np.float32).reshape(count, 8)
    features = ai.FeatureResult(keypoints, descriptors, 640, 480)
    keypoints[:] = 0
    descriptors[:] = 0
    assert features.width == 640 and features.height == 480
    points = features.keypoints
    assert isinstance(points, np.ndarray) and points.dtype == np.float32
    assert points.shape == (count, 4) and points.flags.c_contiguous
    np.testing.assert_array_equal(points, np.ones((count, 4)))
    points[:] = 3
    np.testing.assert_array_equal(features.keypoints, np.ones((count, 4)))
    owned = features.descriptors
    assert owned.dtype == np.float32 and owned.shape == (count, 8)
    assert owned.flags.c_contiguous
    del features
    np.testing.assert_array_equal(owned, np.arange(count * 8).reshape(count, 8))


@pytest.mark.parametrize("keypoints,descriptors,width,height", [
    (np.zeros((2, 3), np.float32), np.zeros((2, 8), np.float32), 640, 480),
    (np.zeros((2, 4), np.float32), np.zeros((1, 8), np.float32), 640, 480),
    (np.zeros((2, 4), np.float32), np.zeros((2, 0), np.float32), 640, 480),
    (np.zeros((2, 4), np.float64), np.zeros((2, 8), np.float32), 640, 480),
    (np.full((2, 4), np.nan, np.float32), np.zeros(
        (2, 8), np.float32), 640, 480),
    (np.zeros((2, 4), np.float32), np.full(
        (2, 8), np.inf, np.float32), 640, 480),
    (np.zeros((2, 4), np.float32), np.zeros((2, 8), np.float32), 0, 480),
])
def test_feature_array_validation(ai, keypoints, descriptors, width, height):
    with pytest.raises((ValueError, TypeError)):
        ai.FeatureResult(keypoints, descriptors, width, height)


def test_public_devices(ai):
    rows = ai.devices()
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)) and "cpu" in ids and "auto" in ids
    assert "blas" not in ids
    assert all(
        row["label"] and ai.is_device_available(row["id"]) for row in rows)
    assert sum(row["is_default"] for row in rows) == 1
    assert next(row["id"] for row in rows if row["is_default"]) == "auto"
    assert ai.is_device_available("auto")
    assert ai.auto_device_order().endswith("CPU")
    assert not ai.is_device_available("cuda:9999")
