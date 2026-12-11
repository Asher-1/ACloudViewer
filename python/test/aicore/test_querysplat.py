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
    check(ai.QuerySplatSession.run_tto, {}, 0)
    check(ai.QuerySplatSession.render, {}, 1)
    check(
        ai.QuerySplatSession.__init__, {
            "tto_steps": 2,
            "tto_snapshot_steps": [0, 2],
            "tto_snapshot_dir": "/tmp/querysplat-snapshots",
        }, 2)
    check_recipe_signature(ai, recipe, call=call)


@pytest.mark.parametrize("name,value", [
    ("tto_lr", 0),
    ("tto_lr", -1),
    ("tto_lr", float("nan")),
    ("tto_lr", float("inf")),
    ("tto_lpips_weight", -1),
    ("tto_lpips_weight", float("nan")),
    ("tto_lpips_weight", float("inf")),
    ("tto_steps", -1),
])
def test_invalid_tto_parameters_fail_before_model_loading(
        ai, tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        ai.QuerySplatSession(str(tmp_path / "encoder.gguf"),
                             str(tmp_path / "decoder.gguf"),
                             device="cpu",
                             threads=4,
                             **{name: value})


def test_tto_snapshots_require_an_existing_directory(ai, tmp_path):
    with pytest.raises(ValueError, match="snapshot"):
        ai.QuerySplatSession("absent-encoder.gguf",
                             "absent-decoder.gguf",
                             tto_snapshot_steps=[0])
    with pytest.raises(ValueError, match="snapshot"):
        ai.QuerySplatSession("absent-encoder.gguf",
                             "absent-decoder.gguf",
                             tto_snapshot_steps=[0],
                             tto_snapshot_dir=str(tmp_path / "missing"))


@pytest.mark.aicore_model
def test_recipe_inference(ai, recipe, data_root, model_execution, request,
                          tmp_path):
    check_recipe_inference(ai, recipe, data_root, model_execution, request,
                           tmp_path)


@pytest.mark.aicore_model
def test_single_view_render(ai, recipe, data_root, model_execution, request,
                            tmp_path):
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _prepare_recipe
    model_paths, input_paths = _prepare_recipe(ai, recipe, data_root, {}, {})
    image = np.ascontiguousarray(
        np.asarray(cv.io.read_image(input_paths[0]))[:, :, :3])
    target = tmp_path / "session-gaussians.ply"
    steps = recipe.get("call", {}).get("tto_steps", 0)
    snapshot_dir = tmp_path / "querysplat-tto-snapshots"
    snapshot_steps = (0, steps) if steps else ()
    if steps:
        snapshot_dir.mkdir()
    with ai.QuerySplatSession(
            **model_paths,
            **recipe.get("options", {}),
            device=request.config.getoption("--aicore-device"),
            threads=request.config.getoption("--aicore-threads"),
            image_size=(224, 224),
            background=(0.15, 0.3, 0.45),
            opacity_threshold=0.3,
            tto_steps=steps,
            tto_snapshot_steps=snapshot_steps,
            tto_snapshot_dir=str(snapshot_dir) if steps else "") as session:
        with pytest.raises(ValueError, match="view"):
            session.render(0)
        with pytest.raises(ValueError, match="steps"):
            session.run_tto(-1)
        with pytest.raises(RuntimeError, match="no result"):
            session.run_tto(1)
        with pytest.raises(RuntimeError):
            session.export_ply(str(target))
        assert not target.exists()
        result = session.infer([image])
        assert (result.height, result.width) == (224, 224)
        gaussians = result.gaussians.copy()
        export_gaussians = gaussians
        rendered = session.render(0)
        assert rendered.dtype == np.float32
        assert rendered.shape == (3 * result.height * result.width,)
        assert rendered.flags.c_contiguous and rendered.flags.owndata
        assert np.isfinite(rendered).all()
        expected_render = rendered.copy()
        rendered.fill(-1)
        fresh_render = session.render(0)
        np.testing.assert_array_equal(fresh_render, expected_render)
        assert not np.shares_memory(rendered, fresh_render)
        for view in (-1, result.views):
            with pytest.raises(ValueError, match="view"):
                session.render(view)
        if steps:
            import json
            import time
            started = time.perf_counter()
            refined = session.run_tto()
            elapsed = time.perf_counter() - started
            assert isinstance(refined, ai.QuerySplatTtoResult)
            assert len(refined.losses) == steps
            losses = refined.losses
            loss_values = np.array(
                [[row.l1, row.ssim, row.lpips] for row in losses])
            assert np.isfinite(loss_values).all()
            # Match the native probe's default loss, without changing its gate.
            weight = recipe.get("options", {}).get("tto_lpips_weight", 0.05)
            composite = (loss_values[:, 0] + 0.1 * (1 - loss_values[:, 1]) +
                         weight * loss_values[:, 2])
            if steps > 1:
                assert composite[-1] < composite[0]
            for step in snapshot_steps:
                snapshot = snapshot_dir / f"gaussians_tto_step{step:04d}.ply"
                assert snapshot.is_file() and snapshot.stat().st_size > 0
            export_gaussians = refined.gaussians
            assert export_gaussians.dtype == np.float32
            assert export_gaussians.shape == (refined.gaussian_count, 14)
            assert export_gaussians.shape == gaussians.shape
            assert refined.gaussian_stride == 14
            assert export_gaussians.flags.c_contiguous
            assert export_gaussians.flags.owndata
            assert np.isfinite(export_gaussians).all()
            detached = refined.gaussians
            detached.fill(-1)
            np.testing.assert_array_equal(refined.gaussians, export_gaussians)
            np.testing.assert_array_equal(result.gaussians, gaussians)
            refined_render = session.render(0)
            assert refined_render.dtype == np.float32
            assert refined_render.shape == fresh_render.shape
            assert refined_render.flags.c_contiguous
            assert refined_render.flags.owndata
            assert np.isfinite(refined_render).all()
            # Raw public outputs can be checked by compare_upstream_bins.py.
            export_gaussians.astype("<f4", copy=False).tofile(
                tmp_path / "tto-gaussians.bin")
            refined_render.astype("<f4", copy=False).tofile(tmp_path /
                                                            "tto-renders.bin")
            (tmp_path / "tto.json").write_text(
                json.dumps(dict(recipe=recipe["id"],
                                views=result.views,
                                height=result.height,
                                width=result.width,
                                measured_runs=1,
                                warmup_runs=0,
                                steps=steps,
                                elapsed_seconds=elapsed,
                                losses=loss_values.tolist()),
                           indent=2) + "\n",
                encoding="utf-8")
            del refined
        else:
            with pytest.raises(ValueError, match="disabled"):
                session.run_tto()
        session.export_ply(str(target))
    # Exported PLY uses the public export's configured opacity threshold of 0.3.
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
    retained = export_gaussians[export_gaussians[:, 3] >= 0.3]
    assert count == len(retained) and count > 0
    assert values.size == count * len(properties)
    values = values.reshape(count, len(properties))
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(values[:, :3], retained[:, :3])
    np.testing.assert_array_equal(result.gaussians, gaussians)
    np.testing.assert_array_equal(fresh_render, expected_render)
    assert np.all(rendered == -1)
    if steps:
        np.testing.assert_array_equal(
            [[row.l1, row.ssim, row.lpips] for row in losses], loss_values)
        assert np.isfinite(export_gaussians).all()
        assert np.isfinite(refined_render).all()
    with pytest.raises(RuntimeError, match="closed"):
        session.export_ply(str(target))
    with pytest.raises(RuntimeError, match="closed"):
        session.render(0)
    with pytest.raises(RuntimeError, match="closed"):
        session.run_tto(1)


@pytest.mark.parametrize("options", [
    dict(image_size=(0, 224)),
    dict(background=(0, float("nan"), 0)),
    dict(background=(0, 0, 2)),
    dict(opacity_threshold=-0.1)
])
def test_invalid_render_controls(ai, options):
    with pytest.raises(ValueError):
        ai.QuerySplatSession("absent-encoder.gguf", "absent-decoder.gguf",
                             **options)
