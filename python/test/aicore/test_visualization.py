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
    assert {"depth-0", "depth-1", "render-0", "summary"} <= panels.keys()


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
        visual, monkeypatch):
    import cloudViewer as cv
    calls = []
    monkeypatch.setattr(cv.visualization, "draw_geometries",
                        lambda objects, **kw: calls.append((objects, kw)))
    visual.show_result(dict(points=np.eye(3), text="answer"), title="selected")
    assert calls[0][1]["window_name"] == "selected"
    assert calls[-1][1]["window_name"] == "selected: summary"
    assert isinstance(calls[-1][0][0], cv.geometry.Image)


def test_headless_preview_roundtrips_saved_results(visual, tmp_path):
    import cloudViewer as cv
    from cloudViewer._aicore_examples import _save_result
    from PIL import Image
    image = tmp_path / "input.png"
    Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8)).save(image)
    points = np.eye(3)
    outputs = _save_result(
        dict(points=points,
             keypoints=[[15, 20, 1, 0]],
             vertices=points,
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
    panel = np.asarray(cv.io.read_image(str(directory / "overlay.png")))
    assert panel.shape == (40, 60, 3)
    assert tuple(panel[20, 15]) == (255, 255, 0)
    mesh = cv.io.read_triangle_mesh(str(directory / "geometry-0.ply"))
    assert len(np.asarray(mesh.triangles())) == 1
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
