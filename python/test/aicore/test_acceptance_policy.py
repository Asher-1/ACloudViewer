# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Acceptance cannot be obtained by deselecting expensive or failing tests."""

from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize("timeout", [0, -1])
def test_native_timeout_rejects_nonpositive_values(tmp_path, timeout):
    result = subprocess.run([
        sys.executable, "-m", "pytest",
        str(Path(__file__).with_name("test_catalog.py")), "--collect-only",
        "-q", "--aicore-native-timeout=" + str(timeout)
    ],
                            capture_output=True,
                            text=True)
    assert result.returncode == 4
    assert "--aicore-native-timeout must be positive" in result.stderr


def test_flat_suite_registers_aicore_options_before_collection():
    test_root = Path(__file__).parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "pytest",
         str(test_root), "--help"],
        capture_output=True,
        text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--aicore-acceptance" in result.stdout


def test_acceptance_rejects_missing_baseline(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "pytest",
        str(Path(__file__).with_name("test_catalog.py")), "--collect-only",
        "-q", "--aicore-acceptance"
    ],
                            capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert "requires --aicore-native-build" in result.stdout + result.stderr


def test_acceptance_rejects_deselected_model_and_numeric_cases(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "pytest",
        str(Path(__file__).with_name("test_catalog.py")), "--collect-only",
        "-q", "--aicore-acceptance", "--aicore-native-build=" + str(tmp_path),
        "--aicore-baseline-build=" + str(tmp_path)
    ],
                            capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert "do not deselect them" in result.stdout + result.stderr


def test_acceptance_collection_alone_is_not_a_pass(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "pytest",
        str(Path(__file__).parent), "--collect-only", "-q",
        "--aicore-acceptance", "--aicore-tasks=aliked",
        "--aicore-models=aliked-n16rot-f16.gguf", "--aicore-native-build=" +
        str(tmp_path), "--aicore-baseline-build=" + str(tmp_path)
    ],
                            capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert "tests collected" in result.stdout


def test_flat_collection_preserves_task_selection_and_shared_tests(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "pytest",
        str(Path(__file__).parent), "--collect-only", "-q",
        "--aicore-tasks=aliked", "--aicore-models=aliked-n16rot-f16.gguf"
    ],
                            cwd=tmp_path,
                            capture_output=True,
                            text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_aliked.py::test_recipe_inference[" in result.stdout
    assert "test_catalog.py::" in result.stdout
    assert "test_visualization.py::" in result.stdout
    assert "test_depth.py::" not in result.stdout
    assert "test_yolo.py::" not in result.stdout
