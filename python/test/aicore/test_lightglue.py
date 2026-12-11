# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""lightglue public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check_recipe_signature, check
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    paths = dict(recipe["models"])
    if "detector" in paths:
        check(ai.AlikedSession.__init__, {
            "model_path": paths.pop("detector"),
            "device": "cpu"
        })
    check_recipe_signature(ai, recipe, paths=paths, positional=2)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.parametrize(
    "options",
    [dict(min_score=-0.1),
     dict(min_score=float("nan")),
     dict(matcher_type=3)])
def test_invalid_matcher_controls(ai, options):
    with pytest.raises(ValueError):
        ai.LightGlueSession("absent.gguf", **options)


@pytest.mark.aicore_model
def test_match_score_filter(ai, data_root, model_execution, request):
    import numpy as np
    from cloudViewer._aicore_examples import _prepare_recipe, _read_image
    recipe = next(r for r in ai.example_catalog()
                  if r["id"].startswith("lightglue/") and r["default"])
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    options = dict(device=request.config.getoption("--aicore-device"),
                   threads=request.config.getoption("--aicore-threads"))
    with ai.AlikedSession(models.pop("detector"),
                          **options,
                          maximum_keypoints=128,
                          resize_long_edge=256) as detector:
        features = [detector.extract(_read_image(path)) for path in paths]
    with ai.LightGlueSession(**models, **options, min_score=0,
                             matcher_type=2) as matcher:
        baseline = matcher.match(*features)
    with ai.LightGlueSession(**models, **options, min_score=0.9,
                             matcher_type=2) as matcher:
        filtered = matcher.match(*features)
    assert len(baseline.indices) > 0
    assert len(filtered.indices) < len(baseline.indices)
    assert np.all(filtered.scores >= 0.9)
    expected = {
        tuple(pair)
        for pair, score in zip(baseline.indices, baseline.scores)
        if score >= 0.9
    }
    assert {tuple(pair) for pair in filtered.indices} == expected
