# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""The wheel and data adapter must use the same native cache service."""

from pathlib import Path
import hashlib
import pytest


def test_published_model_metadata(model, request):
    if not (request.config.getoption("--aicore-require-assets") or
            request.config.getoption("--aicore-acceptance")):
        pytest.skip(
            "Remote asset qualification requires --aicore-require-assets")
    # Zero means unknown length in the native request contract; SHA-256 is
    # mandatory regardless of whether the server's exact size is catalogued.
    assert model["downloadable"], model


@pytest.mark.aicore_model
def test_prepare_model(ai, model, data_root, model_execution):
    path = Path(ai.prepare_model(model["id"], data_root))
    assert path.is_file() and path.stat().st_size > 0
    if model["size_bytes"]:
        assert path.stat().st_size == model["size_bytes"]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == model["sha256"]
    before = (path.stat().st_size, path.stat().st_mtime_ns)
    assert Path(ai.prepare_model(model["id"], data_root)) == path
    assert (path.stat().st_size, path.stat().st_mtime_ns) == before


@pytest.mark.aicore_model
def test_prepare_sample(ai, sample, data_root, model_execution):
    import cloudViewer as cv
    paths = [Path(p) for p in ai.prepare_sample(sample["id"], data_root)]
    assert paths and all(p.is_file() for p in paths)
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    assert cv.data.prepare_aicore_sample(sample["id"],
                                         data_root) == [str(p) for p in paths]
    assert [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths] == before


def test_data_catalog_projection(ai):
    import cloudViewer as cv
    assert cv.data.aicore_samples() == ai.sample_catalog()
    fields = ("task", "id", "relative_path", "url", "sha256", "size_bytes")
    assert [{
        name: getattr(row, name) for name in fields
    } for row in cv.data.aicore_model_catalog()] == [{
        name: row[name] for name in fields
    } for row in ai.model_catalog()]


@pytest.mark.parametrize("namespace,name", [("aicore", "prepare_model"),
                                            ("aicore", "prepare_sample"),
                                            ("aicore", "prepare_task_models"),
                                            ("data", "prepare_aicore_sample"),
                                            ("data", "prepare_aicore_models")])
def test_unknown_asset_does_not_create_cache(namespace, name, tmp_path):
    import cloudViewer as cv
    root = tmp_path / "absent"
    with pytest.raises((RuntimeError, ValueError)):
        getattr(getattr(cv, namespace), name)("unknown-test-identity",
                                              str(root))
    assert not root.exists()
