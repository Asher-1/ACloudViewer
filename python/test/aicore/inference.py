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


def check_recipe_inference(ai,
                           recipe,
                           data_root,
                           model_execution,
                           request,
                           tmp_path,
                           *,
                           session_options=None,
                           call_options=None):
    rows = ai.run_examples(tasks=recipe["task"],
                           models=recipe["id"],
                           device=request.config.getoption("--aicore-device"),
                           data_root=data_root,
                           output_dir=tmp_path,
                           session_options={
                               "threads":
                                   request.config.getoption("--aicore-threads"),
                               **(session_options or {})
                           },
                           call_options=call_options)
    assert len(rows) == 1 and rows[0]["recipe"] == recipe["id"]
    row = rows[0]
    assert row["status"] == "ok" and row["outputs"]
    assert row["model_paths"]
    if recipe["inputs"]:
        assert row["input_paths"]
    else:
        assert not row["input_paths"]
    for key in ("prepare_ms", "load_ms", "inference_ms", "total_ms"):
        assert np.isfinite(row["timings"][key]) and row["timings"][key] >= 0
    metadata = json.loads(
        next(
            Path(path)
            for path in row["outputs"]
            if Path(path).suffix == ".json").read_text(encoding="utf-8"))
    if recipe["method"] == "match":
        with np.load(next(
                path for path in row["outputs"] if Path(path).suffix == ".npz"),
                     allow_pickle=False) as arrays:
            pairs = arrays[metadata["indices"]["npz_key"]]
            scores = arrays[metadata["scores"]["npz_key"]]
            assert pairs.dtype == np.int32 and pairs.shape == (len(scores), 2)
            assert scores.dtype == np.float32 and scores.ndim == 1
            for key in ("keypoints0", "keypoints1"):
                points = arrays[metadata[key]["npz_key"]]
                assert points.dtype == np.float32 and points.shape[1:] == (4,)
    for output in row["outputs"]:
        path = Path(output)
        assert path.is_file()
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                assert arrays.files
                for name in arrays.files:
                    values = arrays[name]
                    if (recipe["task"] == "relation" and
                            name == metadata["pair_logits"]["npz_key"]):
                        # The native relation owner pads unused pair slots
                        # with -inf. Valid rows must still be finite; NaN and
                        # +inf are invalid even in padding.
                        valid = np.asarray(metadata["valid"], dtype=bool)
                        assert values.shape == (len(valid), 1)
                        assert np.isfinite(values[valid]).all(), name
                        padding = values[~valid]
                        assert (np.isfinite(padding) |
                                np.isneginf(padding)).all(), name
                    else:
                        assert np.isfinite(values).all(), name
        elif path.suffix == ".json":
            assert json.loads(path.read_text(encoding="utf-8")) is not None
        else:
            assert path.stat().st_size > 0
    reports = list(tmp_path.glob("run-*/report.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text()) == rows
    return row
