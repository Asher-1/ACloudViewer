# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import pytest
import sys
import os

# Add test directory to path
sys.path.insert(0, os.path.dirname(__file__))


def pytest_addoption(parser):
    group = parser.getgroup("aicore")
    group.addoption("--aicore-tasks", default="all")
    group.addoption("--aicore-models", default="default")
    group.addoption("--aicore-device", default="cpu")
    group.addoption("--aicore-threads",
                    type=int,
                    default=4,
                    help="Model session and numeric probe threads (default: 4).")
    group.addoption("--aicore-data-root", default=None)
    group.addoption("--aicore-run-models",
                    action="store_true",
                    help="Prepare assets and execute every selected recipe.")
    group.addoption(
        "--aicore-require-assets",
        action="store_true",
        help="Fail every selected model without pinned remote metadata.")
    group.addoption("--aicore-native-build", default=None)
    group.addoption(
        "--aicore-scenarios",
        default="",
        help="Exact native numeric scenario IDs; does not filter Python recipes.")
    group.addoption(
        "--aicore-native-timeout",
        type=int,
        default=3600,
        help="Seconds per native scenario attempt, including its reference.")
    group.addoption("--aicore-baseline-build", default=None)
    group.addoption("--aicore-reference", action="append", default=[])
    group.addoption("--aicore-report",
                    default=None,
                    help="Write exact selected pytest case outcomes as JSON.")
    group.addoption(
        "--aicore-acceptance",
        action="store_true",
        help=
        "Require model execution and the existing release/full gate; no skips.")


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config._aicore_results = []
    if config.getoption("--aicore-threads") < 1:
        raise pytest.UsageError("--aicore-threads must be positive")
    if config.getoption("--aicore-native-timeout") < 1:
        raise pytest.UsageError("--aicore-native-timeout must be positive")
    if config.getoption("--aicore-acceptance"):
        if not config.getoption(
                "--aicore-native-build") or not config.getoption(
                    "--aicore-baseline-build"):
            raise pytest.UsageError(
                "AICore acceptance requires --aicore-native-build and "
                "--aicore-baseline-build; see aicore/README.md")
    config.addinivalue_line(
        "markers",
        "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line(
        "markers",
        "gpu: marks tests that require GPU (deselect with '-m \"not gpu\"')")
    config.addinivalue_line(
        "markers",
        "ml_ops: marks tests as ml_ops tests (deselect with '-m \"not ml_ops\"')"
    )
    config.addinivalue_line(
        "markers", "aicore_model: real model and sample preparation/inference")
    config.addinivalue_line(
        "markers", "aicore_numeric: existing native numerical acceptance gate")


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on test names."""
    for item in items:
        # Add markers based on test module path
        if "ml_ops" in str(item.fspath):
            item.add_marker(pytest.mark.ml_ops)
        if "cuda" in item.name.lower() or "gpu" in item.name.lower():
            item.add_marker(pytest.mark.gpu)
