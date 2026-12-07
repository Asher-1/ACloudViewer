# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""rmbg public recipe signatures and installed-wheel inference."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from .signatures import check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    check_recipe_signature(ai, recipe)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.aicore_model
def test_example_process_exit(recipe, data_root, model_execution, request,
                              tmp_path):
    # In-process inference assertions cannot observe driver exit-handler
    # crashes after pytest has reported success. Use the installed CLI entry.
    env = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    command = [
        sys.executable, "-I", "-m",
        "cloudViewer.examples.aicore.rmbg_inference", "--models", recipe["id"],
        "--device",
        request.config.getoption("--aicore-device"), "--session-options",
        json.dumps({"threads": request.config.getoption("--aicore-threads")}),
        "--output-dir",
        str(tmp_path / "results")
    ]
    if data_root:
        command.extend(["--data-root", data_root])
    for attempt in range(3):
        result = subprocess.run(command,
                                cwd=tmp_path,
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=300)
        assert result.returncode == 0, (attempt, result.returncode,
                                        result.stdout, result.stderr)
    reports = list((tmp_path / "results").glob("run-*/report.json"))
    assert len(reports) == 3
    for report in reports:
        rows = json.loads(report.read_text(encoding="utf-8"))
        assert len(rows) == 1 and rows[0]["status"] == "ok"
        assert rows[0]["recipe"] == recipe["id"]
        assert all(Path(path).is_file() for path in rows[0]["outputs"])
