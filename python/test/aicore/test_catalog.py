# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Every installed model, recipe and sample remains individually visible."""

from pathlib import PurePosixPath
import re


def test_model_identity(ai, model):
    assert model["task"] in ai.tasks()
    assert model["id"] and model["relative_path"]
    path = PurePosixPath(model["relative_path"])
    assert not path.is_absolute() and ".." not in path.parts
    assert model["size_bytes"] >= 0
    assert not model["sha256"] or re.fullmatch("[0-9a-f]{64}", model["sha256"])
    assert model["downloadable"] == bool(model["url"] and model["sha256"])
    assert model in ai.model_catalog(model["task"])


def test_sample_identity(ai, catalog_sample):
    sample = catalog_sample
    assert sample["id"] and sample["relative_paths"]
    # Shared UI archives intentionally have no inference task association.
    assert isinstance(sample["tasks"], list)
    assert len(sample["tasks"]) == len(set(sample["tasks"]))
    for value in sample["relative_paths"]:
        path = PurePosixPath(value)
        assert not path.is_absolute() and ".." not in path.parts
    for task in sample["tasks"]:
        assert task in ai.tasks()
        assert sample in ai.sample_catalog(task)


def test_catalogs_are_copies(ai):
    for name in ("model_catalog", "sample_catalog", "example_catalog"):
        read = getattr(ai, name)
        first, expected = read(), read()
        assert first and first == expected
        first[0]["id"] = "changed-only-in-python"
        assert read() == expected


def test_unique_catalog_identities(ai):
    for name in ("example_catalog", "sample_catalog"):
        rows = getattr(ai, name)()
        assert len(rows) == len({row["id"] for row in rows})
    rows = ai.model_catalog()
    assert len(rows) == len({(row["task"], row["id"]) for row in rows})


def test_every_model_has_a_native_consumer(ai):
    from cloudViewer._aicore_examples import _selection
    _, missing = _selection(ai, "all", "all")
    assert not missing, "Uncovered task/model identities: " + str(missing)


def test_vlx_default_is_explicit_only_in_batch_profile(ai):
    from cloudViewer._aicore_examples import _selection

    recipes = [row for row in ai.example_catalog() if row["task"] == "vlx_seek"]
    default = next(row for row in recipes if row["default"])
    assert default["primary_model"].endswith("vlx-vision-10b-q8_0.gguf")
    assert not default["batch_default"]

    selected, missing = _selection(ai, "all", "default")
    assert not any(row["task"] == "vlx_seek" for row in selected)
    assert missing == []

    explicit, missing = _selection(ai, "vlx_seek", default["id"])
    assert [row["id"] for row in explicit] == [default["id"]]
    assert missing == []
