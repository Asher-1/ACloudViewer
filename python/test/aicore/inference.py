# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""One real installed-wheel case per selected native recipe, never a Cartesian product."""

from pathlib import Path
import json
import numpy as np
import pytest


def check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path):
    rows = ai.run_examples(tasks=recipe["task"],
                           models=recipe["id"],
                           device=request.config.getoption("--aicore-device"),
                           data_root=data_root,
                           output_dir=tmp_path)
    assert len(rows) == 1 and rows[0]["recipe"] == recipe["id"]
    row = rows[0]
    assert row["status"] == "ok" and row["outputs"]
    assert row["model_paths"] and row["input_paths"]
    for key in ("prepare_ms", "load_ms", "inference_ms", "total_ms"):
        assert np.isfinite(row["timings"][key]) and row["timings"][key] >= 0
    for output in row["outputs"]:
        path = Path(output)
        assert path.is_file()
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                assert arrays.files
                for name in arrays.files:
                    assert np.isfinite(arrays[name]).all(), name
        else:
            assert json.loads(path.read_text(encoding="utf-8")) is not None
    reports = list(tmp_path.glob("run-*/report.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text()) == rows
    return row
