# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""sam3d public recipe signatures and installed-wheel inference."""

import pytest
from .signatures import check, check_recipe_signature
from .inference import check_recipe_inference


def test_recipe_signature(ai, recipe):
    paths = dict(recipe["models"])
    paths.pop("bundle")
    paths["models_dir"] = "verified-bundle"
    check(
        ai.Sam3DSession.__init__, {
            "strict_ss_attention": True,
            "gs_portable_attention": True,
            "philox_blocks": 1,
            "disable_moge_cache": True,
        }, 1)
    check_recipe_signature(ai, recipe, paths=paths)


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.parametrize(
    "options",
    [dict(pbr_texture_size=-1), dict(pbr_steps=-1)])
def test_invalid_pbr_controls(ai, options):
    with pytest.raises(ValueError, match="PBR"):
        ai.Sam3DSession("absent", **options)


@pytest.mark.aicore_model
def test_scene_attributes_and_pbr_capability(ai, data_root, model_execution,
                                             request, tmp_path):
    from pathlib import Path
    import numpy as np
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _prepare_recipe
    recipe = next(r for r in ai.example_catalog()
                  if r["task"] == "sam3d" and r["default"])
    models, paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    image = np.ascontiguousarray(np.asarray(cv.io.read_image(paths[0])))
    directories = {str(Path(p).parent) for p in models.pop("bundle").values()}
    assert len(directories) == 1
    models["models_dir"] = directories.pop()
    options = dict(models,
                   **recipe.get("options", {}),
                   device=request.config.getoption("--aicore-device"),
                   threads=request.config.getoption("--aicore-threads"),
                   scene_attributes=True,
                   ss_steps=25,
                   slat_steps=12,
                   seed=42,
                   strict_ss_attention=True,
                   gs_portable_attention=True,
                   philox_blocks=1,
                   disable_moge_cache=True)
    with ai.Sam3DSession(**options) as session:
        caps = session.capabilities
        assert caps & 1
        result = session.generate(image, decode_mesh=False)
        assert len(result.pose) == 10
        assert len(result.centers) > 0
        for key, columns in (("sh0", 3), ("log_scale", 3), ("opacity_logit", 1),
                             ("rotation", 4)):
            value = np.asarray(getattr(result, key))
            assert value.size == len(
                result.centers) * columns and np.isfinite(value).all()
        assert result.pbr_glb == b""
        pose = result.pose.copy()
        repeated = session.generate(image, decode_mesh=False)
        assert repeated.centers.shape == result.centers.shape
        assert np.isfinite(repeated.centers).all()
    with pytest.raises(RuntimeError, match="closed"):
        _ = session.capabilities
    np.testing.assert_array_equal(result.pose, pose)
    with ai.Sam3DSession(**options, pbr=True, pbr_texture_size=512,
                         pbr_steps=1) as session:
        # Even enabled builds require an explicit PLY path for native PBR assembly.
        with pytest.raises(RuntimeError, match="PBR|pbr"):
            session.generate(image)
        if not caps & 4:
            target = tmp_path / "gaussians.ply"
            with pytest.raises(RuntimeError, match="PBR|pbr"):
                session.generate(image, output_ply=str(target))
            assert not target.exists()
