# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""querysplat public recipe signatures and installed-wheel inference."""

import numpy as np
import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    call = dict(recipe.get("call", {}))
    call.pop("tto_steps", None)
    check(ai.QuerySplatSession.run_tto, {}, 1)
    check(ai.QuerySplatSession.render, {}, 1)
    check_recipe_signature(ai, recipe, call=call)


@pytest.mark.parametrize("name,value", [
    ("tto_lr", 0),
    ("tto_lr", -1),
    ("tto_lr", float("nan")),
    ("tto_lr", float("inf")),
    ("tto_lpips_weight", -1),
    ("tto_lpips_weight", float("nan")),
    ("tto_lpips_weight", float("inf")),
])
def test_invalid_tto_parameters_fail_before_model_loading(
        ai, tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        ai.QuerySplatSession(str(tmp_path / "encoder.gguf"),
                             str(tmp_path / "decoder.gguf"),
                             device="cpu",
                             threads=4,
                             **{name: value})


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    row = check_recipe_inference(ai, recipe, data_root, model_execution,
                                 request, tmp_path)
    import cloudViewer as cv
    image = np.ascontiguousarray(
        np.asarray(cv.io.read_image(row["input_paths"][0]))[:, :, :3])
    target = tmp_path / "session-gaussians.ply"
    with ai.QuerySplatSession(
            **row["model_paths"],
            **recipe.get("options", {}),
            device=request.config.getoption("--aicore-device"),
            threads=request.config.getoption("--aicore-threads")) as session:
        with pytest.raises(RuntimeError):
            session.export_ply(str(target))
        assert not target.exists()
        result = session.infer([image])
        gaussians = result.gaussians.copy()
        session.export_ply(str(target))
    # Exported PLY uses the public export's opacity threshold of 0.05.
    with target.open("rb") as stream:
        header = []
        while True:
            line = stream.readline()
            assert line, "truncated PLY header"
            header.append(line.decode("ascii").strip())
            if line == b"end_header\n":
                break
        assert header[:2] == ["ply", "format binary_little_endian 1.0"]
        count = int(
            next(line for line in header
                 if line.startswith("element vertex ")).split()[-1])
        properties = [line for line in header if line.startswith("property ")]
        assert all(line.startswith("property float ") for line in properties)
        values = np.fromfile(stream, dtype="<f4")
    retained = gaussians[gaussians[:, 3] >= 0.05]
    assert count == len(retained) and count > 0
    assert values.size == count * len(properties)
    values = values.reshape(count, len(properties))
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(values[:, :3], retained[:, :3])
    np.testing.assert_array_equal(result.gaussians, gaussians)
    with pytest.raises(RuntimeError, match="closed"):
        session.export_ply(str(target))
