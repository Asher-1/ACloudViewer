# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Validate result coordinates, archive contracts and native viewer adapters."""

import json
from pathlib import Path
import numpy as np
import pytest
from .test_examples import EXAMPLES, load_example


@pytest.fixture
def visual(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return load_example("visualize_results")


def test_overlay_uses_original_pixels_without_mutating_results(visual):
    from image_visualization import overlay_image
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:50, 10:60] = 255
    result = dict(detections=[dict(x1=10, y1=20, x2=60, y2=50)],
                  masks=[dict(alpha=mask)],
                  keypoints=[[40, 35, 1, 0]])
    panel = overlay_image(result, image)
    assert tuple(panel[20, 10]) == (0, 255, 0)
    assert panel[30, 30].any()
    assert tuple(panel[35, 40]) == (255, 255, 0)
    assert not image.any() and mask[30, 30] == 255


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_detection_labels_follow_instances(visual, typed, nested):
    from types import SimpleNamespace
    from image_visualization import overlay_image
    image = np.zeros((80, 150, 3), dtype=np.uint8)
    boxes = [
        dict(x1=10, y1=10, x2=50, y2=35, score=.9, class_id=79),
        dict(x1=80, y1=40, x2=130, y2=65, score=.8, class_id=0)
    ]
    labels = ["bus", "person"]
    expected = overlay_image(
        dict(detections=[
            dict(box, label=label) for box, label in zip(boxes, labels)
        ]), image)
    result = dict(detections=boxes, labels=labels)
    if typed:
        result = SimpleNamespace(
            detections=[SimpleNamespace(**b) for b in boxes], labels=labels)
    if nested:
        result = SimpleNamespace(detections=result) if typed else dict(
            detections=result)
    np.testing.assert_array_equal(overlay_image(result, image), expected)
    assert not np.array_equal(expected,
                              overlay_image(dict(detections=boxes), image))


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("component", ["masks", "keypoints"])
def test_instance_filters_cover_masks_and_pose(visual, typed, component):
    from types import SimpleNamespace
    from image_visualization import overlay_image
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    boxes = [dict(x1=2, y1=2, x2=18, y2=18, score=.2, class_id=0)]
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[5:15, 5:15] = 255
    values = dict(
        detections=boxes,
        labels=['person'],
        **{component: [mask] if component == 'masks' else [[[10, 10, 1]]]})
    if typed:
        values['detections'] = [SimpleNamespace(**box) for box in boxes]
        values = SimpleNamespace(**values)
    assert overlay_image(values, image).any()
    for options in (dict(threshold=.9), dict(hidden_labels=['person'])):
        np.testing.assert_array_equal(overlay_image(values, image, **options),
                                      image)


def test_rotated_box_and_ocr_polygon_have_pixel_coordinates(visual):
    from image_visualization import overlay_image
    panel = overlay_image(
        dict(boxes=[dict(cx=30, cy=30, w=20, h=10, angle=0)],
             regions=[dict(quad=[[50, 50], [70, 50], [70, 60], [50, 60]])]),
        np.zeros((80, 100, 3), dtype=np.uint8))
    assert tuple(panel[25, 20]) == (0, 255, 0)
    assert tuple(panel[50, 50]) == (0, 255, 0)


def test_matching_scales_export_canvas_and_keeps_input_keypoints(visual):
    from image_visualization import image_panels
    keypoints = np.array([[5, 5, 1, 0]], dtype=np.float32)
    panels = dict(
        image_panels(
            dict(keypoints0=keypoints,
                 keypoints1=keypoints,
                 image_sizes=[[10, 10], [10, 10]],
                 indices=[[0, 0]]), [np.zeros(
                     (20, 20, 3), dtype=np.uint8)] * 2))
    assert tuple(panels["matches"][10, 10]) == (0, 255, 0)
    assert tuple(panels["matches"][10, 30]) == (0, 255, 0)
    assert keypoints[0, 0] == 5


def test_multiview_maps_empty_outputs_and_nonfinite_pixels(visual):
    from image_visualization import color_image, image_panels
    assert not color_image(np.full((3, 4), np.nan)).any()
    gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(color_image(gray[:, :, None]),
                                  color_image(gray))
    panels = dict(
        image_panels(
            dict(depth=np.ones((2, 4, 5)),
                 renders=[np.zeros((4, 5, 3))],
                 alpha=np.empty((0, 0)))))
    assert panels.keys() == {"depth-0", "depth-1", "render-0"}


@pytest.mark.parametrize("nested", [False, True])
def test_flat_querysplat_render_uses_declared_chw_layout(visual, nested):
    from image_visualization import image_panels
    from types import SimpleNamespace
    planes = np.arange(24, dtype=np.float32).reshape(3, 2, 4) / 32
    prediction = SimpleNamespace(height=2, width=4)
    result = (dict(
        prediction=prediction) if nested else dict(height=2, width=4))
    result["renders"] = [planes.ravel()]
    panel = dict(image_panels(result))["render-0"]
    expected = (planes.transpose(1, 2, 0) * 255).astype(np.uint8)
    np.testing.assert_array_equal(panel, expected)
    np.testing.assert_array_equal(result["renders"][0], planes.ravel())


def test_flat_querysplat_render_rejects_missing_dimensions(visual):
    from image_visualization import image_panels
    with pytest.raises(ValueError, match="prediction height and width"):
        list(image_panels(dict(renders=[np.zeros(24)])))


def test_empty_matches_face_landmarks_and_calibration_maps(visual):
    from image_visualization import image_panels, overlay_image
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    panels = dict(
        image_panels(dict(keypoints0=[], keypoints1=[], indices=[]),
                     [image, image]))
    assert panels["matches"].shape == (40, 80, 3)
    panel = overlay_image(dict(faces=[dict(landmarks=[10, 20] * 5)]), image)
    assert tuple(panel[20, 10]) == (255, 255, 0)
    panels = dict(
        image_panels(dict(rays=np.ones((16, 3)), tangent=np.zeros((16, 2)))))
    assert panels["rays"].shape == (4, 4, 3)
    assert panels["tangent-0"].shape == (4, 4, 3)


def test_native_mesh_point_sampling_and_cameras(visual):
    points = np.arange(300, dtype=np.float32).reshape(100, 3)
    points[0] = np.nan
    geometries = visual.result_geometries(dict(points=points,
                                               cam2world=np.eye(4)[None]),
                                          max_points=7)
    cloud = geometries[0]
    assert 0 < len(np.asarray(cloud.get_points())) <= 7
    assert np.isfinite(np.asarray(cloud.get_points())).all()
    assert len(geometries) == 2
    mesh, = visual.result_geometries(
        dict(vertices=np.eye(3), triangles=[[0, 1, 2]]))
    assert len(np.asarray(mesh.triangles())) == 1


@pytest.mark.parametrize("typed", [False, True])
def test_dense_face_3d_points_reuse_bounded_point_preview(visual, typed):
    from types import SimpleNamespace
    points = np.arange(60, dtype=np.float32).reshape(20, 3)
    points[0] = np.nan
    saved = points.copy()
    faces = [dict(dense_points_3d=points), dict(dense_points_3d=[])]
    result = dict(faces=faces)
    if typed:
        result = SimpleNamespace(
            faces=[SimpleNamespace(**face) for face in faces])
    cloud, = visual.result_geometries(result, max_points=7)
    displayed = np.asarray(cloud.get_points())
    assert 0 < len(displayed) <= 7
    assert np.isfinite(displayed).all()
    assert all(
        any(np.array_equal(p, original)
            for original in points[1:])
        for p in displayed)
    np.testing.assert_array_equal(points, saved)


def test_native_lidar_boxes_are_wireframes(visual):
    wire, = visual.result_geometries(dict(boxes=[[1, 2, 3, 4, 6, 8, 0, 0.9]]))
    assert wire.has_lines()
    assert np.allclose(wire.get_center(), [1, 2, 3])


def test_lidar_names_and_per_line_colors_reach_filament(visual):
    from image_visualization import class_color
    annotations = []
    wire, = visual.result_geometries(dict(boxes=[[1, 2, 3, 4, 6, 8, 0, .9]],
                                          labels=[2],
                                          class_names={'2': 'Pedestrian'}),
                                     box_annotations=annotations)
    assert annotations[0]['label'] == 'Pedestrian'
    assert annotations[0]['score'] == .9
    np.testing.assert_allclose(np.asarray(wire.colors),
                               np.tile(class_color(2), (12, 1)))


def test_querysplat_uses_its_opacity_and_sh_layout(visual):
    values = np.zeros((2, 14), dtype=np.float32)
    values[:, :3] = [[1, 2, 3], [4, 5, 6]]
    values[:, 3] = [.9, .01]
    values[:, 11:14] = [1, 0, -1]
    cloud, = visual.result_geometries(dict(gaussians=values))
    np.testing.assert_allclose(np.asarray(cloud.get_points()), [[1, 2, 3]])
    np.testing.assert_allclose(np.asarray(cloud.get_colors()),
                               [[.78209479, .5, .21790521]],
                               atol=1 / 255)


def test_prompt_masks_and_semantic_classes_can_be_hidden(visual):
    from image_visualization import overlay_image
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    mask = np.ones((80, 100), dtype=np.uint8) * 255
    sam = dict(masks=[dict(alpha=mask)],
               boxes=[[10, 10, 70, 60]],
               scores=[.6],
               instance_ids=[42])
    records = []
    assert overlay_image(sam, image, records=records).any()
    assert records[0]['label'] == 'Instance 42'
    assert records[0]['score'] == .6
    assert not overlay_image(sam, image, threshold=.7).any()
    assert not overlay_image(sam, image, hidden_labels={'Instance 42'}).any()
    semantic = dict(classes=np.ones((80, 100), dtype=np.int32),
                    labels=['background', 'road'])
    assert overlay_image(semantic, image).any()
    assert not overlay_image(semantic, image, hidden_labels={'road'}).any()


def test_relation_arrows_and_gkd_prompt_labels(visual):
    from image_visualization import overlay_image
    image = np.zeros((80, 140, 3), dtype=np.uint8)
    relation = dict(
        input_boxes=[[10, 10, 30, 30], [90, 10, 110, 30]],
        relations=[dict(subject=0, object=1, predicate=0, score=.8)],
        predicates=['beside'])
    panel = overlay_image(relation, image, show_labels=False)
    np.testing.assert_array_equal(panel[20, 60], [0, 255, 255])
    assert not overlay_image(
        relation, image, show_boxes=False, show_labels=False).any()
    records = []
    overlay_image(
        dict(keypoints=[dict(pixel=[40, 40], prompt='top', score=.7)]),
        image,
        records=records)
    assert records[0]['label'] == 'top' and records[0]['score'] == .7


def test_embedding_vectors_only_print_and_frame_lists_keep_input_pairing(
        visual, monkeypatch):
    from image_visualization import image_panels
    assert not list(
        image_panels(dict(embedding=np.ones((2, 4)), probabilities=np.ones(4))))
    calls = []
    from types import SimpleNamespace
    monkeypatch.setattr(
        visual, 'ResultWindow', lambda *a, **kw: calls.append(
            (a, kw)) or SimpleNamespace(run=lambda: None))
    images = [
        np.zeros((80, 100, 3), np.uint8),
        np.full((80, 100, 3), 255, np.uint8)
    ]
    visual.show_result([dict(text='first'), dict(text='second')], images)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1][0][2][0][1], images[1])


def test_saved_results_reject_array_metadata_mismatch(visual, tmp_path):
    metadata = tmp_path / "result.json"
    archive = tmp_path / "arrays.npz"
    metadata.write_text(
        json.dumps(
            dict(depth=dict(npz_key="depth", shape=[2, 3], dtype="float32"))))
    np.savez(archive, depth=np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="metadata does not match"):
        visual.show_results(
            [dict(status="ok", outputs=[str(metadata),
                                        str(archive)])])


def test_saved_results_display_once_without_inference(visual, tmp_path,
                                                      monkeypatch):
    metadata = tmp_path / "result.json"
    metadata.write_text(json.dumps(dict(text="existing answer")))
    calls = []
    monkeypatch.setattr(visual, "show_result", lambda *args: calls.append(args))
    visual.show_results([
        dict(status="error", outputs=[]),
        dict(status="ok", recipe="selected", outputs=[str(metadata)])
    ])
    assert len(calls) == 1 and calls[0][0] == dict(text="existing answer")


def test_viewer_dispatch_uses_wheel_image_and_geometry_windows(
        visual, monkeypatch, capsys):
    import cloudViewer as cv
    calls = []
    from types import SimpleNamespace
    monkeypatch.setattr(
        visual, "ResultWindow", lambda *args, **kwargs: calls.append(args) or
        SimpleNamespace(run=lambda: None))
    visual.show_result(dict(points=np.eye(3), text="answer"), title="selected")
    assert calls[0][0] == "selected"
    assert len(calls) == 1
    assert isinstance(calls[0][1][0], cv.geometry.ccPointCloud)
    assert "text: answer" in capsys.readouterr().out


def test_text_only_result_prints_without_a_window(visual, monkeypatch, capsys):
    monkeypatch.setattr(visual, "ResultWindow",
                        lambda *a, **kw: pytest.fail("Unexpected image window"))
    visual.show_result(dict(text="prediction", timings={"total_ms": 12}))
    output = capsys.readouterr().out
    assert "text: prediction" in output and "total_ms: 12" in output


def test_reconstruction_groups_keep_prediction_and_refinement_separate(
        visual, monkeypatch):
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(
        visual, 'ResultWindow', lambda *args, **kwargs: calls.append(
            (args, kwargs)) or SimpleNamespace(run=lambda: None))
    visual.show_result(
        dict(prediction=dict(points=np.eye(3), depth=np.ones((2, 3))),
             tto=dict(points=2 * np.eye(3), depth=np.ones((2, 3)) * 2)))
    args, options = calls[0]
    assert list(options['geometry_groups']['prediction']) == [0]
    assert list(options['geometry_groups']['tto']) == [1]
    assert {name for name, _ in args[4]} == {'prediction: depth', 'tto: depth'}


@pytest.mark.parametrize("max_points", [3, 10])
def test_intensity_colors_and_legend_survive_point_sampling(visual, max_points):
    points = np.column_stack((np.arange(6), np.zeros((6, 2))))
    points[0] = np.nan
    values = np.array([1000, 0, 0.25, 0.5, 1, np.nan])
    before = values.copy()
    legends = []
    cloud, = visual.result_geometries(dict(points=points, intensity=values),
                                      max_points=max_points,
                                      legends=legends)
    indices = np.asarray(cloud.get_points())[:, 0].astype(int)
    expected = np.array([[0, 0, 1], [0.25, 0.5, 0.75], [0.5, 1, 0.5], [1, 0, 0],
                         [0, 0, 0]])
    np.testing.assert_allclose(np.asarray(cloud.get_colors()),
                               np.round(expected[indices - 1] * 255) / 255,
                               atol=1 / 255)
    scalar = cloud.get_sf_by_index(cloud.get_sf_index_by_name("intensity"))
    np.testing.assert_allclose(
        [scalar.get_value(i) for i in range(len(indices))], values[indices])
    assert legends[0][0] == "intensity"
    np.testing.assert_array_equal(legends[0][1][28, 20], [0, 0, 255])
    np.testing.assert_array_equal(legends[0][1][28, 267], [255, 0, 0])
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("values", [[2, 2, 2], [np.nan, np.inf, -np.inf]])
def test_constant_or_invalid_intensity_remains_finite(visual, values):
    cloud, = visual.result_geometries(dict(points=np.eye(3), intensity=values))
    assert np.isfinite(np.asarray(cloud.get_colors())).all()
    assert cloud.get_sf_index_by_name("intensity") >= 0


@pytest.mark.parametrize("saved", [False, True])
def test_lidar_intensity_reaches_live_and_saved_preview(visual, monkeypatch,
                                                        tmp_path, saved):
    from types import SimpleNamespace
    points = np.arange(24, dtype=np.float32).reshape(6, 4)
    source = tmp_path / "points.bin"
    points.tofile(source)
    recipe = dict(id="lidar",
                  task="openpcdet",
                  method="detect",
                  call={"point_dimension": 4})
    seen = []
    monkeypatch.setattr(visual, "show_result",
                        lambda result, *a, **kw: seen.append(result))
    if saved:
        metadata = tmp_path / "result.json"
        metadata.write_text(json.dumps(dict(boxes=[])))
        monkeypatch.setattr(visual.cv.aicore, "example_catalog",
                            lambda: [recipe])
        visual.show_results([
            dict(status="ok",
                 outputs=[str(metadata)],
                 task="openpcdet",
                 recipe="lidar",
                 input_paths=[str(source)])
        ])
    else:
        visual.show_recipe(recipe, SimpleNamespace(boxes=[], labels=[]),
                           [str(source)])
    np.testing.assert_array_equal(seen[0]["points"], points[:, :3])
    np.testing.assert_array_equal(seen[0]["intensity"], points[:, 3])


def test_gaussian_preview_uses_camera_depth_and_predicted_color(
        visual, monkeypatch):
    from types import SimpleNamespace
    values = np.zeros((1, 1, 4, 16), dtype=np.float32)
    # Two foreground points share a pixel; one is behind the camera.
    values[0, 0, :, :3] = [[4, 2, 3], [8, 2, 3], [0, 2, 3], [2, 2, 3]]
    values[0, 0, 0, 3:6] = [1, 0, -1]
    values[0, 0, :3, 15] = 1
    camera = np.array([[0, 0, 1, 1], [0, 1, 0, 2], [-1, 0, 0, 3], [0, 0, 0, 1]],
                      dtype=np.float32)
    result = SimpleNamespace(values=values,
                             timings={},
                             estimate_poses=lambda **kw: (camera[None], 320.0))
    seen = []
    panels = []
    views = []
    monkeypatch.setattr(
        visual, "result_geometries",
        lambda result, *args, **kw: seen.append(result) or [object()])
    monkeypatch.setattr(visual, "image_panels",
                        lambda result, images: panels.append(images) or [])
    monkeypatch.setattr(
        visual, "ResultWindow", lambda *args, **kwargs: views.append(args[-1])
        or SimpleNamespace(run=lambda: None))
    visual.show_result(result)
    preview = seen[0]
    assert preview["depth"][0, 0, 2] == 3
    assert np.isfinite(preview["depth"]).sum() == 1
    assert "cam2world" not in preview
    np.testing.assert_array_equal(preview["values"], values)
    assert panels == [()]
    np.testing.assert_array_equal(views[0]["front"], -camera[:3, 2])
    np.testing.assert_array_equal(views[0]["up"], -camera[:3, 1])


@pytest.mark.parametrize("threshold, count", [(0.01, 2), (0.05, 1)])
def test_gaussian_points_keep_color_and_opacity_without_pose_api(
        visual, threshold, count):
    from types import SimpleNamespace
    values = np.zeros((1, 1, 2, 16), dtype=np.float32)
    values[0, 0, :, :3] = [[1, 2, 3], [4, 5, 6]]
    values[0, 0, :, 3:6] = [1, 0, -1]
    values[0, 0, :, 15] = [0.1, 0.02]
    result = SimpleNamespace(values=values)
    cloud = visual.result_geometries(result, opacity_threshold=threshold)[0]
    assert len(cloud.get_points()) == count
    np.testing.assert_allclose(np.asarray(cloud.get_colors())[0],
                               [0.78209479, 0.5, 0.21790521],
                               atol=1 / 255)


def test_headless_preview_roundtrips_saved_results(visual, tmp_path):
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _save_result
    from PIL import Image
    image = tmp_path / "input.png"
    Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8)).save(image)
    points = np.eye(3)
    base_colors = np.eye(3)
    outputs = _save_result(
        dict(points=points,
             keypoints=[[15, 20, 1, 0]],
             vertices=points,
             pbr=np.column_stack((base_colors, np.zeros((3, 3)))),
             triangles=[[0, 1, 2]],
             boxes=[[1, 2, 3, 4, 6, 8, 0, 0.9]]), tmp_path / "result")
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            [dict(status="ok", outputs=outputs, input_paths=[str(image)])]))
    before = {path: Path(path).read_bytes() for path in outputs}
    destination = tmp_path / "preview"
    assert visual.main([str(report), "--output-dir", str(destination)]) is None
    directory = destination / "0" / "0"
    assert not list(directory.glob("summary*.png"))
    # LiDAR boxes use metres and cannot be overlaid onto uncalibrated pixels.
    assert not (directory / 'overlay.png').exists()
    panel = np.asarray(cv.io.read_image(str(directory / "input-0.png")))
    assert panel.shape == (40, 60, 3)
    assert not panel.any()
    mesh = cv.io.read_triangle_mesh(str(directory / "geometry-0.ply"))
    assert len(np.asarray(mesh.triangles())) == 1
    np.testing.assert_allclose(np.asarray(mesh.get_vertex_colors()),
                               base_colors)
    cloud = cv.io.read_point_cloud(str(directory / "geometry-1.ply"))
    np.testing.assert_allclose(np.asarray(cloud.get_points()), points)
    wire = cv.io.read_line_set(str(directory / "geometry-2.ply"))
    assert wire.has_lines()
    assert before == {path: Path(path).read_bytes() for path in outputs}


def test_headless_preview_reports_write_failure(visual, tmp_path):
    destination = tmp_path / "existing-file"
    destination.write_text("retain")
    with pytest.raises(OSError):
        visual.show_result(dict(text="answer"), output_dir=destination)
    assert destination.read_text() == "retain"
