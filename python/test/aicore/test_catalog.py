# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Every installed model, recipe and sample remains individually visible."""

from pathlib import PurePosixPath
import re


def test_sam_text_visual_and_count_recipes_partition_the_model_catalog(ai):
    recipes = [r for r in ai.example_catalog() if r['task'] == 'sam3']
    models = [m['id'] for m in ai.model_catalog('sam3')]
    assert sorted(r['primary_model'] for r in recipes) == sorted(models)
    for recipe in recipes:
        kind = recipe['id'].split('/')[0]
        assert kind in ('sam3', 'sam3-visual', 'sam3-count')
        assert recipe['session'] == 'SamSession'
        if kind == 'sam3-count':
            assert recipe['primary_model'].startswith('sam3_models/geco-')
            assert recipe['method'] == 'count'
            assert recipe['inputs'] == [
                dict(asset='anylabeling-test-data',
                     path='anylabeling_test_data_v2/image_modes/'
                     '26_counting_pigeons.jpg')
            ]
            assert recipe.get('video_inputs', []) == []
            assert recipe['call'] == dict(
                boxes=[[17, 242, 65, 333], [177, 372, 222, 465],
                       [432, 171, 483, 257]])
        else:
            assert recipe['method'] == 'segment'
            assert recipe['inputs'] == [
                dict(asset='sam3-samples',
                     path='sam_test_data/images/cand1.jpg')
            ]
            assert recipe['video_inputs'] == [
                dict(asset='sam3-samples',
                     path='sam_test_data/videos/test_video_market_4.mp4')
            ]
            assert recipe['call'] == ({
                'relative_box': [0.2, 0.2, 0.8, 0.8]
            } if kind == 'sam3-visual' else {
                'text': 'watermelon'
            })
        assert recipe['default'] == (
            recipe['primary_model'] == 'sam3_models/sam3-f16.gguf')


def test_original_yoloe_recipes_supply_blt_text_inputs(ai):
    recipes = [
        r for r in ai.example_catalog() if r['id'].startswith('yoloe-source-')
    ]
    expected = {
        'yolo_models/yoloe-' + variant + '-seg' + suffix + '-source-f32.gguf'
        for variant in ('11s', 'v8l')
        for suffix in ('', '-pf')
    }
    assert {r['primary_model'] for r in recipes} == expected
    assert len(recipes) == len(expected)
    for recipe in recipes:
        assert recipe['session'] == 'YoloSession'
        assert recipe['method'] == 'segment'
        assert not recipe['default']
        # These source exports (including PF) still have a world_segment head;
        # the normal-checkpoint provenance is not a stored vocabulary tensor.
        models = dict(
            model_path=recipe['primary_model'],
            text_model_path='yolo_models/mobileclip-blt-source-f32.gguf')
        options = dict(classes=['person', 'party hat'],
                       letterbox_auto=False,
                       mask_policy=3)
        assert recipe['models'] == models
        assert recipe['options'] == options
        assert recipe['call'] == {}
        assert recipe['inputs'] == [
            dict(asset='objects-detection-samples',
                 path='objects_detection_data/images/party_hats.jpg')
        ]
        assert recipe['video_inputs'] == [
            dict(asset='objects-detection-samples',
                 path='objects_detection_data/videos/people-walking.mp4')
        ]


def test_default_compositions_follow_plugin_selections(ai):
    defaults = [r for r in ai.example_catalog() if r['default']]
    expected = {
        'gaussian': 'freesplatter_models/freesplatter-scene-q8_0.gguf',
        'trellis': 'trellis_models/tex_slat_flow_512_q8.gguf',
        'lightglue': 'lightglue_models/sift-lightglue-f32.gguf',
    }
    for task, model in expected.items():
        assert [r['primary_model'] for r in defaults if r['task'] == task
               ] == [model]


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
