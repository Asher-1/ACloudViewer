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


def test_tracking_wrapper_retains_masks_and_class_and_identity(visual):
    from image_visualization import image_panels, overlay_image
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    mask = np.ones((64, 96), dtype=np.uint8) * 255
    prediction = dict(
        detections=[dict(x1=20, y1=25, x2=40, y2=45, score=.9, class_id=7)],
        labels=['truck'],
        masks=[dict(alpha=mask)])
    result = dict(prediction=prediction,
                  tracks=np.array([[30, 35, 20, 20, -10, .9, 7, 0, 42]]))
    records = []
    overlay_image(result, image, records=records)
    assert [r['label'] for r in records] == ['truck']
    hidden = []
    overlay_image(result, image, records=hidden, hidden_labels={'truck'})
    assert not hidden
    assert 'mask-0' in dict(image_panels(result, [image]))
    assert np.asarray(result['tracks']).shape == (1, 9)


def test_lane_overlay_uses_source_endpoints_and_keeps_filters(visual):
    from image_visualization import overlay_image
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    result = dict(lanes=[
        dict(points=[[10, 60], [80, 10], [50, 20]],
             spline_points=[[1, 2], [3, 4]],
             score=.8)
    ])
    records = []
    panel = overlay_image(result, image, records=records, show_labels=False)
    assert panel[40, 30].any()
    assert not panel[10, 80].any() and not panel[60, 50].any()
    assert records[0]['label'] == 'lane1' and records[0]['score'] == .8
    np.testing.assert_array_equal(records[0]['points'], [[10, 60], [50, 20]])
    assert not overlay_image(result, image, threshold=.9).any()
    assert not overlay_image(result, image, hidden_labels=['lane1']).any()
    assert not overlay_image(result, image, show_boxes=False,
                             show_labels=False).any()
    assert result['lanes'][0]['points'][1] == [80, 10] and not image.any()


def test_video_frame_seek_updates_empty_overlay_and_classification(visual):
    from types import SimpleNamespace
    window = object.__new__(visual.ResultWindow)
    first = np.zeros((64, 96, 3), np.uint8)
    second = np.full_like(first, 30)
    window.sequence = dict(sequence_results=[
        dict(probabilities=[.9, .1], labels=['cat', 'dog']),
        dict(probabilities=[.2, .8], labels=['cat', 'dog'])
    ],
                           input_images=[first, second],
                           timestamps=[0, .25])
    window.multi_view = None
    window.frame_control = SimpleNamespace(selected_index=0)
    window.multi_frame = 0
    window.active_panel = 1
    window.panels = [('Input 1', first), ('overlay', first)]
    window.views = SimpleNamespace(clear_items=lambda: None,
                                   add_item=lambda name: None,
                                   selected_index=1)
    window.view_list = None
    window.frame_time = SimpleNamespace(text='')
    window.classification_rows = [
        (SimpleNamespace(text=''), SimpleNamespace(value=0)) for _ in range(2)
    ]
    window.replay_fps = 4
    window.playback_speed = 1
    window.play_button = SimpleNamespace(text='Pause')
    layouts = []
    window.window = SimpleNamespace(
        set_needs_layout=lambda: layouts.append(True))
    window.select_view = lambda *a: None
    window.refresh_image_overlay = lambda: None
    window.update_timeline = lambda: None
    window.select_frame('', 1)
    assert window.multi_frame == 1
    assert window.panels[1][0] == 'overlay'
    np.testing.assert_array_equal(window.panels[1][1], second)
    assert window.frame_time.text == 'Frame 2 / 2 | 0.25 s'
    assert window.image_source[0] is window.sequence['sequence_results'][1]
    assert window.classification_rows[0][0].text == 'dog  0.800'
    window.set_replay_fps(1)
    assert window.replay_fps == 1
    assert window.frame_time.text == 'Frame 2 / 2 | 0.25 s'
    assert layouts == [True]
    window.stop_playback()
    assert not window.playing and window.replay_stopped
    assert window.multi_frame == 0 and window.play_button.text == 'Play'
    assert window.frame_time.text == 'Frame 1 / 2 | 0.00 s'
    window.sequence.pop('timestamps')
    window.multi_frame = 1
    window.set_replay_fps(0)
    assert window.replay_fps == 1e-3
    assert window.frame_time.text == 'Frame 2 / 2 | 1000.00 s'
    window.select_frame('', 0)
    np.testing.assert_array_equal(window.panels[1][1], first)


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


def test_pi4_zip_roundtrip_and_visualizer_reopens_archive(
        visual, tmp_path, monkeypatch):
    from geometry_visualization import export_pi4_scene_zip, load_pi4_scene_zip
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    points = np.arange(60, dtype=np.float32).reshape(1, 4, 5, 3)
    data = dict(cam2world=np.eye(4, dtype=np.float32)[None],
                world_points=points,
                rgb=np.full_like(points, 127, dtype=np.uint8),
                input_images=[image],
                confidence=np.ones((1, 4, 5)),
                tracks_3d=points,
                tracks=np.stack(np.meshgrid(np.arange(5), np.arange(4)),
                                axis=-1)[None],
                visibility=np.ones((1, 4, 5)),
                track_confidence=np.ones((1, 4, 5)),
                timestamps=[1.25],
                source_frame_indices=[7])
    path = tmp_path / 'scene.zip'
    export_pi4_scene_zip(data, path)
    import zipfile
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        scene = json.loads(archive.read('scene.json'))
    assert scene['format'] == 'pi4_scene_v1'
    assert 'frames/000000.jpg' in names
    assert 'points/000000.bin' in names and 'pc_preview.ply' in names
    assert scene['viewer']['chunk_frames'] == 8
    restored = load_pi4_scene_zip(path)
    assert restored['world_points'].shape == points.shape
    np.testing.assert_array_equal(restored['world_points'], points)
    assert scene['tracks']['query_count'] == 20
    np.testing.assert_array_equal(restored['pi4_tracks']['query_rgb'],
                                  data['rgb'].reshape(20, 3))
    np.testing.assert_array_equal(restored['tracks_3d'],
                                  points.reshape(1, 20, 3))
    np.testing.assert_array_equal(restored['source_frame_indices'], [7])
    assert restored['input_images'][0].shape == image.shape
    opened = []
    monkeypatch.setattr(visual, 'show_result',
                        lambda *args, **kwargs: opened.append(args))
    assert visual.main([str(path)]) is None
    assert len(opened) == 1 and opened[0][0]['architecture'] == 'pi4'


def test_pi4_archive_motion_controls_preserve_sparse_queries(visual):
    from types import SimpleNamespace as NS

    class Control:
        DOUBLE, INT = 0, 1

        def __init__(self, *args):
            pass

        def __getattr__(self, name):
            return lambda *args: None

    gui = NS(**{
        name: Control
        for name in ('Vert', 'Combobox', 'Label', 'VGrid', 'Slider')
    })
    indices = np.array([3, 8, 16])
    world = np.full((3, 4, 5, 3), np.nan)
    world.reshape(3, 20, 3)[:, indices] = np.arange(27).reshape(3, 3, 3)
    xy = np.broadcast_to(
        np.stack(np.meshgrid(np.arange(5), np.arange(4)), axis=-1),
        (3, 4, 5, 2)).copy()
    visibility = np.ones((3, 4, 5))
    visibility[2, 3, 1] = 0

    def controls(data):
        window = object.__new__(visual.ResultWindow)
        window.gui, window.multi_view = gui, data
        window.checkbox = lambda *args: NS(checked=args[2])
        window.setup_motion_controls(Control())
        return window

    dense = controls(dict(tracks_3d=world, tracks=xy, visibility=visibility))
    sparse_world = world.reshape(3, 20, 3)[:, indices].copy()
    sparse_xy = xy.reshape(3, 20, 2)[:, indices].copy()
    valid = dense.track_valid[:, indices].copy()
    valid[1, 0] = False  # Native motion filtering can reject a visible query.
    query_uv = sparse_xy[0].copy()
    archived = controls(
        dict(tracks_3d=sparse_world,
             tracks=sparse_xy,
             visibility=visibility.reshape(3, 20)[:, indices],
             dynamic_mask=np.zeros((3, 4, 5)),
             pi4_tracks=dict(query_uv=query_uv, valid=valid)))
    np.testing.assert_array_equal(archived.track_valid, valid)
    np.testing.assert_array_equal(indices[archived.track_indices],
                                  dense.track_indices)
    for i, dense_index in enumerate(indices):
        np.testing.assert_allclose(archived.track_colors[i],
                                   dense.track_colors[dense_index])
    np.testing.assert_array_equal(sparse_world,
                                  world.reshape(3, 20, 3)[:, indices])
    np.testing.assert_array_equal(query_uv, sparse_xy[0])
    assert not archived.track_valid[1, 0]
    assert not archived.track_valid[2, 2]


def test_openpcdet_camera_projection_clips_behind_camera(visual):
    from image_visualization import image_panels, project_box_edges
    # OpenPCDet box layout is [x, y, z, dx, dy, dz, heading].
    matrix = np.eye(4, dtype=np.float32)
    box = [0, 0, 5, 2, 2, 2, 0]
    edges = project_box_edges(box, matrix, np.eye(3), np.eye(4), (100, 80))
    assert len(edges) > 0
    behind = project_box_edges([0, 0, -5, 2, 2, 2, 0], matrix, np.eye(3),
                               np.eye(4), (100, 80))
    assert behind == []
    result = dict(lidar_to_image=[matrix],
                  image_augmentation=[np.eye(3)],
                  lidar_augmentation=np.eye(4),
                  boxes=[box],
                  labels=[0],
                  class_names={0: 'car'})
    panel = dict(image_panels(result, [np.zeros((80, 100, 3), np.uint8)]))
    assert panel['camera-0-boxes'].shape == (80, 100, 3)


def test_phase2_result_visualization_adapters(visual):
    from image_visualization import image_panels, overlay_image, result_summary
    from geometry_visualization import result_geometries
    image = np.zeros((8, 9, 3), dtype=np.uint8)
    rgba = np.zeros((4, 5, 4), dtype=np.uint8)
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    panels = dict(image_panels(dict(rmbg_rgba=rgba, views_rgb=rgb)))
    assert panels['rmbg_rgba'].shape == rgba.shape
    assert panels['views_rgb'].shape == rgb.shape
    grounding = dict(detections=[dict(x1=1, y1=1, x2=6, y2=6, label='object')],
                     labels=['object'],
                     masks=[np.ones((8, 9), np.uint8)])
    assert overlay_image(grounding, image).any()
    verify = dict(distance=.2,
                  threshold=.5,
                  verified=True,
                  anti_spoof_passed=True)
    assert dict(image_panels(verify,
                             [image, image]))['verify'].shape == (48, 18, 3)
    for result in (dict(means=np.ones((3, 3)),
                        harmonics=np.zeros((3, 3, 9)),
                        opacities=[1, 0, 1]),
                   dict(positions=np.ones((3, 3)),
                        sh0=np.zeros((3, 3)),
                        opacities=[1, 0, 1]),
                   dict(positions=np.ones((3, 3)),
                        colors=np.ones((3, 3)),
                        opacities=[1, 0, 1])):
        clouds = result_geometries(result)
        assert len(clouds) == 1
        assert len(np.asarray(clouds[0].get_points())) == 2
    for result in (verify, dict(means=np.ones((3, 3))),
                   dict(positions=np.ones((3, 3))), dict(tables=[]),
                   dict(detections=[], masks=[], mask_scores=[]),
                   dict(opacities=[], positions=np.empty((0, 3)))):
        assert result_summary(result)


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


@pytest.mark.parametrize('triangle_uvs', [False, True])
def test_textured_mesh_preserves_uv_alpha_and_avoids_squared_rgb(
        visual, triangle_uvs):
    import cloudViewer as cv
    if not cv._build_config['BUILD_GUI']:
        pytest.skip('Material preview requires the GUI rendering module')
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    uv = np.array([[0, 0], [1, 0], [0, 1]])
    texture = np.full((8, 8, 4), [180, 80, 40, 255], dtype=np.uint8)
    texture[0, 0, 3] = 60
    materials = {}
    mesh, = visual.result_geometries(dict(vertices=vertices,
                                          triangles=[[0, 1, 2]],
                                          normals=np.tile([0, 0, -1.], (3, 1)),
                                          colors=np.full((3, 3), .5),
                                          uv=uv[None] if triangle_uvs else uv,
                                          texture=texture),
                                     mesh_materials=materials)
    np.testing.assert_array_equal(mesh.triangle_uvs, uv)
    np.testing.assert_array_equal(materials[0].albedo_img, texture)
    np.testing.assert_array_equal(mesh.get_vertex_colors(), np.ones((3, 3)))
    # ccMesh stores normals in its existing compressed direction table.
    np.testing.assert_allclose(mesh.get_vertex_normals(), [[0, 0, -1]] * 3,
                               atol=.002)
    assert materials[0].shader == 'defaultLitTransparency'
    assert materials[0].has_alpha
    exported, = visual.result_geometries(
        dict(vertices=vertices,
             triangles=[[0, 1, 2]],
             colors=np.full((3, 3), .5),
             uv=uv,
             texture=texture))
    # PLY previews cannot carry material maps, so keep their source RGB.
    np.testing.assert_allclose(exported.get_vertex_colors(), .5, atol=1 / 255)


def test_trellis_preview_bakes_spatial_pbr_without_changing_source(visual):
    import cloudViewer as cv
    if not cv._build_config['BUILD_GUI']:
        pytest.skip('Material preview requires the GUI rendering module')
    source = dict(vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                  triangles=[[0, 1, 2]],
                  pbr=np.array([[.8, .4, .2, 0, .2, .5], [.8, .4, .2, 1, .8, 1],
                                [.8, .4, .2, 0, .2, .5]]))
    saved = source['pbr'].copy()
    materials = {}
    mesh, = visual.result_geometries(source, mesh_materials=materials)
    rgba = np.asarray(materials[0].albedo_img)
    arm = np.asarray(materials[0].ao_rough_metal_img)
    occupied = rgba[..., 3] > 0
    assert np.ptp(arm[..., 2][occupied]) > 200
    assert arm[..., 1][occupied].max() > 180
    np.testing.assert_allclose(rgba[..., :3][occupied],
                               np.tile([204, 102, 51], (occupied.sum(), 1)))
    assert materials[0].base_metallic == 1
    assert materials[0].base_roughness == 1
    assert materials[0].shader == 'defaultLitTransparency'
    assert mesh.has_triangle_uvs()
    np.testing.assert_array_equal(source['pbr'], saved)


def test_shared_material_editor_keeps_maps_and_restores_original(visual):
    import cloudViewer as cv
    if not cv._build_config['BUILD_GUI']:
        pytest.skip('Material preview requires the GUI rendering module')
    from cloudViewer.visualization import rendering
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'shared_material_editor',
        EXAMPLES.parent / 'visualization' / 'vis-gui.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    editor = object.__new__(module.AppWindow)
    editor.settings = module.Settings()
    source = rendering.MaterialRecord()
    source.base_metallic = .85
    source.base_roughness = .27
    source.has_alpha = True
    source.normal_img = cv.geometry.Image(np.full((4, 4, 3), 128, np.uint8))
    source.ao_rough_metal_img = cv.geometry.Image(
        np.full((4, 4, 3), 90, np.uint8))
    original = editor.material_for_source(source)
    assert original.base_metallic == source.base_metallic
    np.testing.assert_array_equal(original.normal_img, source.normal_img)
    editor.settings.use_original_material = False
    editor.settings.material.base_metallic = .1
    overridden = editor.material_for_source(source)
    assert overridden.base_metallic == pytest.approx(.1)
    np.testing.assert_array_equal(overridden.ao_rough_metal_img,
                                  source.ao_rough_metal_img)
    editor.settings.show_textures = False
    assert editor.material_for_source(source).normal_img is None
    editor.settings.use_original_material = True
    editor.settings.show_textures = True
    editor.settings.set_material(module.Settings.UNLIT)
    restored = editor.material_for_source(source)
    assert restored.shader == 'defaultUnlitTransparency'
    assert restored.base_roughness == source.base_roughness
    np.testing.assert_array_equal(restored.normal_img, source.normal_img)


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


def test_wevisone_all_instance_mattes_are_filtered_once(visual):
    from image_visualization import image_panels, overlay_image
    image = np.zeros((100, 100, 3), np.uint8)
    masks = np.zeros((2, 100, 100), np.float32)
    masks[0, 30:50, 10:30] = 1
    masks[1, 30:50, 70:90] = 1
    result = dict(masks=masks,
                  matte=masks[0],
                  items=[
                      dict(box=[10, 30, 30, 50], label='left', has_object=True),
                      dict(box=[70, 30, 90, 50], label='right', has_object=True)
                  ])
    options = dict(show_boxes=False, show_labels=False)
    both = overlay_image(result, image, **options)
    first = overlay_image(dict(result, masks=masks[:1]), image, **options)
    np.testing.assert_array_equal(both[40, 20], first[40, 20])
    hidden = overlay_image(result, image, hidden_labels=['left'], **options)
    assert not hidden[40, 20].any() and hidden[40, 80].any()
    panels = dict(image_panels(result))
    assert set(panels) == {'mask-0', 'mask-1'}
    assert not np.array_equal(panels['mask-0'], panels['mask-1'])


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


@pytest.mark.parametrize('architecture',
                         ['pi3', 'mapanything', 'dust3r', 'vggt'])
def test_multiview_coordinate_semantics_and_padding(visual, architecture):
    from geometry_visualization import multi_view_data, multi_view_geometries, sample_point_budget
    # The same independent fixtures guard the C++ studio sampler.
    np.testing.assert_array_equal(sample_point_budget(10, 3), [2, 3, 9])
    np.testing.assert_array_equal(sample_point_budget(
        1000, 10), [58, 95, 119, 381, 523, 531, 564, 725, 811, 885])
    depth = np.full((2, 4, 6), 2.0)
    local = np.zeros((2, 4, 6, 3))
    local[..., 2] = 2
    camera = np.tile(np.eye(4), (2, 1, 1))
    camera[1, 0, 3] = 10
    result = dict(architecture=architecture,
                  views=2,
                  height=4,
                  width=6,
                  depth=depth,
                  confidence=np.ones_like(depth),
                  valid_sizes=[(4, 2), (6, 4)],
                  cam2world=camera,
                  intrinsics=np.tile([2, 2, 3, 2], (2, 1)),
                  local_points=local,
                  points=np.empty((0,)),
                  mask=[])
    if architecture == 'mapanything':
        # Local values are unit rays; use the independently published world map.
        result['local_points'] = local / 2
        result['points'] = local + [3, 4, 5]
    elif architecture == 'dust3r':
        result['cam2world'] = []
        result['intrinsics'] = []
    elif architecture == 'vggt':
        result['local_points'] = []
    image = np.full((4, 6, 3), [50, 100, 150], dtype=np.uint8)
    data = multi_view_data(result, [image, image])
    assert data['display_valid'].sum() == 32
    if architecture == 'pi3':
        np.testing.assert_allclose(data['world_points'][1, 2, 3], [10, 0, 2])
    elif architecture == 'mapanything':
        np.testing.assert_allclose(data['world_points'][1, 2, 3], [3, 4, 7])
        assert data['depth_kind'] == 'Ray distance'
    elif architecture == 'dust3r':
        np.testing.assert_allclose(data['world_points'][1, 2, 3], [0, 0, 2])
    else:
        np.testing.assert_allclose(data['world_points'][1, 2, 3], [10, 0, 2])
    geometries, layers = multi_view_geometries(data, max_points=12)
    clouds = [
        g for g, layer in zip(geometries, layers) if layer['kind'] == 'cloud'
    ]
    assert sum(len(c.get_points()) for c in clouds) <= 12
    np.testing.assert_allclose(clouds[0].get_colors()[0],
                               [50 / 255, 100 / 255, 150 / 255])
    assert sum(l['kind'] == 'camera' for l in layers) == (0 if architecture
                                                          == 'dust3r' else 2)
    _, one_point_layers = multi_view_geometries(data, max_points=1)
    assert sum(
        l['count'] for l in one_point_layers if l['kind'] == 'cloud') == 1
    # Preparing previews must not corrupt raw output tensors or padded pixels.
    np.testing.assert_array_equal(depth, 2)


def test_multiview_export_keeps_raw_maps_and_camera_convention(
        visual, tmp_path):
    from geometry_visualization import multi_view_data, export_multi_view
    from cloudViewer._aicore_examples import _save_result
    depth = np.ones((1, 2, 2))
    result = dict(architecture='pi3',
                  views=1,
                  width=2,
                  height=2,
                  depth=depth,
                  confidence=depth,
                  local_points=np.ones((1, 2, 2, 3)),
                  cam2world=np.eye(4)[None],
                  w2c=np.eye(4)[None],
                  pose=np.eye(4)[None],
                  intrinsics=[],
                  valid_sizes=[(2, 2)])
    data = multi_view_data(result, [np.zeros((2, 2, 3), dtype=np.uint8)])
    directory = tmp_path / 'export'
    _save_result(data, directory)
    export_multi_view(data, directory)
    cameras = json.loads((directory / 'cameras.json').read_text())
    assert cameras['intrinsics'] == []
    assert cameras['coordinate_system'] == 'OpenCV: X right, Y down, Z forward'
    np.testing.assert_array_equal(cameras['cam2world'], np.eye(4)[None])
    assert (directory / 'view-000.ply').stat().st_size > 0
    assert (directory / 'combined.ply').stat().st_size > 0
    arrays = np.load(directory / 'arrays.npz')
    assert any(np.array_equal(a, depth) for a in arrays.values())


def test_stream_frames_share_world_coordinates_and_keep_sky_masks(visual):
    from geometry_visualization import multi_view_data
    frames = []
    for x in (0, 10):
        camera = np.eye(4)[None]
        camera[0, 0, 3] = x
        frames.append(
            dict(architecture='lingbot',
                 views=1,
                 width=2,
                 height=2,
                 depth=np.ones((1, 2, 2)),
                 confidence=np.ones((1, 2, 2)),
                 local_points=np.ones((1, 2, 2, 3)),
                 cam2world=camera,
                 w2c=np.linalg.inv(camera),
                 intrinsics=[],
                 valid_sizes=[(2, 2)],
                 mask=np.array([[[1, 0], [1, 1]]])))
    data = multi_view_data(frames)
    assert data['views'] == 2
    np.testing.assert_allclose(data['world_points'][:, 0, 0],
                               [[1, 1, 1], [11, 1, 1]])
    assert data['display_valid'].sum() == 6
    assert not data['display_valid'][:, 0, 1].any()
    # These frames contain no timing source; replay FPS remains user-defined.
    assert 'timestamps' not in data


def test_dust3r_maps_preserve_reference_frame_without_inventing_cameras(visual):
    from geometry_visualization import multi_view_data
    from image_visualization import image_panels
    local = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3) + 1
    data = multi_view_data(
        dict(architecture='dust3r',
             depth=local[..., 2],
             local_points=local,
             cam2world=[],
             w2c=[],
             intrinsics=[]))
    assert not np.asarray(data['cam2world']).size
    assert not np.asarray(data['w2c']).size
    assert not np.asarray(data['intrinsics']).size
    np.testing.assert_array_equal(data['world_points'], local)
    assert data['depth_kind'] == 'Reference camera Z (view 1)'
    assert 'arbitrary scale' in data['coordinate_system']
    names = [name for name, _ in image_panels(data)]
    for index in range(2):
        assert f'depth-{index}' in names
        assert f'display_valid-{index}' in names
        assert all(f'Reference {axis}-{index}' in names for axis in 'XYZ')
    assert not any(name.startswith(('World ', 'Local ')) for name in names)


@pytest.mark.parametrize('calibrated', [False, True])
def test_camera_details_show_only_available_matrices(visual, calibrated):
    from types import SimpleNamespace
    window = object.__new__(visual.ResultWindow)
    window.multi_frame = 1
    window.replay_fps = 10
    window.panels = []
    cameras = np.tile(np.eye(4), (2, 1, 1))
    cameras[1, :3, 3] = [1, 2, 3]
    window.multi_view = dict(
        depth=np.ones((2, 8, 10)),
        depth_kind='Camera Z',
        coordinate_system='OpenCV: X right, Y down, Z forward',
        valid_sizes=[(10, 6), (10, 6)],
        cam2world=cameras if calibrated else [],
        w2c=np.linalg.inv(cameras) if calibrated else [],
        intrinsics=[[20, 24, 5, 4]] * 2 if calibrated else [])
    for name in ('camera_info', 'pose_info', 'extrinsic_info', 'intrinsic_info',
                 'frame_time'):
        setattr(window, name, SimpleNamespace(text=''))
    window.window = SimpleNamespace(set_needs_layout=lambda: None)
    window.update_frame_details()
    assert 'View 2 | Camera Z' in window.camera_info.text
    assert 'Output pixels: 10 x 8' in window.camera_info.text
    assert 'Unpadded content: 10 x 6' in window.camera_info.text
    if calibrated:
        np.testing.assert_allclose(
            np.fromstring(window.pose_info.text, sep=' ').reshape(4, 4),
            cameras[1])
        np.testing.assert_allclose(
            np.fromstring(window.extrinsic_info.text, sep=' ').reshape(4, 4),
            np.linalg.inv(cameras[1]))
        np.testing.assert_allclose(
            np.fromstring(window.intrinsic_info.text, sep=' ').reshape(3, 3),
            [[20, 0, 5], [0, 24, 4], [0, 0, 1]])
    else:
        assert 'Camera pose: not provided' in window.camera_info.text
        assert 'Intrinsics: not provided' in window.camera_info.text
        for name in ('pose_info', 'extrinsic_info', 'intrinsic_info'):
            assert getattr(window, name).text == 'Not provided by this result.'
        window.focus_camera()


@pytest.mark.parametrize('compressed', [False, True])
def test_export_reopens_motion_arrays_and_settings_without_inference(
        visual, tmp_path, monkeypatch, compressed):
    import shutil
    from cloudViewer._aicore_examples import _save_result
    tracks = np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3)
    directory = tmp_path / 'reconstruction'
    _save_result(dict(tracks_3d=tracks, query_frame=1), directory)
    settings = dict(frame=1,
                    fps=24,
                    shortcuts=dict(Fit='F5'),
                    replay=dict(current_only=True, cloud_color='Confidence'))
    (directory / 'viewer.json').write_text(json.dumps(settings))
    source = shutil.make_archive(str(tmp_path / 'scene'), 'zip', tmp_path,
                                 directory.name) if compressed else directory
    seen = []
    monkeypatch.setattr(visual, 'show_result',
                        lambda result, *args, **kw: seen.append((result, kw)))
    visual.main([str(source)])
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0][0]['tracks_3d'], tracks)
    assert seen[0][1]['viewer_state'] == settings


@pytest.mark.parametrize('full,frame,limit', [(True, 3, 3), (False, 4, 3),
                                              (False, 4, 0), (False, 0, 3)])
def test_motion_trails_preserve_occlusions_order_and_fading(
        visual, full, frame, limit):
    from types import SimpleNamespace
    import cloudViewer as cv
    if not cv._build_config['BUILD_GUI']:
        pytest.skip('Track materials require the GUI rendering module')
    tracks = np.arange(45, dtype=np.float32).reshape(5, 3, 3)
    saved = tracks.copy()
    valid = np.ones((5, 3), dtype=bool)
    valid[1, 2] = False
    confidence = np.ones((5, 3))
    confidence[2, 0] = np.nan
    confidence[3, 1] = .1
    geometries, removed = {}, []
    scene = SimpleNamespace(remove_geometry=removed.append,
                            add_geometry=lambda name, geometry, material:
                            geometries.update({name: geometry}))
    window = object.__new__(visual.ResultWindow)
    window.scene = SimpleNamespace(scene=scene)
    window.track_names = ['previous-trails', 'previous-heads']
    window.show_tracks = SimpleNamespace(checked=True)
    window.full_tracks = SimpleNamespace(checked=full)
    window.track_indices = np.array([2, 0, 1])
    window.track_limit = limit
    window.track_valid = valid
    window.track_confidence = .5
    window.track_colors = {0: [1, 0, 0], 1: [0, 1, 0], 2: [0, 0, 1]}
    window.multi_frame = frame
    window.replay_fps = 10
    window.trail_seconds = 2
    window.multi_view = dict(tracks_3d=tracks[:, None],
                             track_confidence=confidence,
                             timestamps=[0, .4, 1.2, 2.7, 3])
    background = SimpleNamespace(red=.2, green=.4, blue=.6)
    window.standard_settings = SimpleNamespace(settings=SimpleNamespace(
        bg_color=background))
    window.refresh_tracks()
    assert removed == ['previous-trails', 'previous-heads']
    np.testing.assert_array_equal(tracks, saved)
    if not limit:
        assert not geometries and not window.track_names
        return
    if not frame:
        assert window.track_names == ['track-heads']
        np.testing.assert_array_equal(geometries['track-heads'].get_points(),
                                      tracks[0, [2, 0, 1]])
        return
    if full:
        pairs = [(2, 2), (2, 3), (0, 0), (0, 3), (1, 0), (1, 1)]
        colors = [[0, 0, 1]] * 2 + [[1, 0, 0]] * 2 + [[0, 1, 0]] * 2
        heads = [2, 0]
    else:
        pairs = [(2, 2), (2, 3), (0, 3)]
        colors = [[.0255, .051, .949], [0, 0, 1], [1, 0, 0]]
        heads = [2, 0, 1]
    wire = geometries['track-trails']
    expected = np.array([[tracks[f, q], tracks[f + 1, q]] for q, f in pairs])
    np.testing.assert_array_equal(wire.points, expected.reshape(-1, 3))
    np.testing.assert_array_equal(wire.lines,
                                  np.arange(len(pairs) * 2).reshape(-1, 2))
    np.testing.assert_allclose(wire.colors, colors, atol=1e-7)
    np.testing.assert_array_equal(geometries['track-heads'].get_points(),
                                  tracks[frame, heads])
    if not full:
        background.red, background.green, background.blue = .8, .1, .3
        window.refresh_tracks()
        np.testing.assert_allclose(geometries['track-trails'].colors[0],
                                   [.102, .01275, .91075],
                                   atol=1e-7)


@pytest.fixture
def prompt_window(visual):
    from types import SimpleNamespace as NS
    window = object.__new__(visual.ResultWindow)
    image = np.zeros((100, 200, 3), np.uint8)
    calls = []

    def segment(*args):
        calls.append(('segment',
                      tuple(
                          list(value) if isinstance(value, list) else value
                          for value in args)))
        return dict(masks=[dict(alpha=np.full((100, 200), 255, np.uint8))])

    def amg():
        calls.append(('amg',))
        return dict(masks=[
            dict(alpha=np.zeros((100, 200), np.uint8)),
            dict(alpha=np.ones((100, 200), np.uint8) * 255)
        ])

    window.interactive_prompt = dict(image=image, segment=segment, amg=amg)
    window.panels = [('Input 1', image), ('overlay', image)]
    window.active_panel = 1
    window.zoom = 1
    window.pan = [.5, .5]
    window.picture = NS(frame=NS(x=10, y=20, width=400, height=300))
    window.prompt_positive, window.prompt_negative, window.prompt_boxes = [], [], []
    window.prompt_negative_boxes = []
    window.prompt_summary = NS(text='')
    window.prompt_multimask = NS(checked=True)
    window.prompt_score = NS(double_value=.7)
    window.prompt_mode = True
    window.views = NS(clear_items=lambda: None, add_item=lambda name: None)
    window.view_list = NS(set_items=lambda items: None)
    window.update_image = lambda: calls.append(('refresh',))
    window.gui = NS(MouseEvent=NS(Type=NS(
        BUTTON_DOWN='down', BUTTON_UP='up', DRAG='drag', WHEEL='wheel')),
                    MouseButton=NS(LEFT='left', RIGHT='right'),
                    KeyModifier=NS(SHIFT='shift'),
                    Widget=NS(EventCallbackResult=NS(HANDLED='handled')))
    return window, calls


def test_prompt_mapping_inverts_letterbox_zoom_and_pan(prompt_window):
    window, _ = prompt_window
    assert window.prompt_pixel(210, 170) == [100, 50]
    assert window.prompt_pixel(210, 30) is None
    window.zoom, window.pan = 2, [.25, .75]
    assert window.prompt_pixel(210, 170) == [75, 63]
    assert window.prompt_pixel(10, 70) == [25, 38]
    window.picture.frame.width = 0
    assert window.prompt_pixel(10, 70) is None


def test_prompt_events_clear_amg_and_live_panel_replacement(prompt_window):
    from types import SimpleNamespace as NS
    window, calls = prompt_window

    def event(kind, x, y, right=False, shift=False):
        return NS(type=kind,
                  x=x,
                  y=y,
                  is_button_down=lambda button: (button == 'right') == right,
                  is_modifier_down=lambda modifier: shift)

    def gesture(start, end, **options):
        window.image_mouse(event('down', *start, **options))
        window.image_mouse(event('drag', *end, **options))
        window.image_mouse(event('up', *end, **options))

    gesture((210, 170), (211, 170))
    gesture((110, 120), (110, 120), right=True)
    # Shift temporarily enables prompts in navigation mode; exactly four pixels drags a box.
    window.prompt_mode = False
    gesture((210, 170), (214, 170), shift=True)
    assert window.prompt_positive == [[100, 50]]
    assert window.prompt_negative == [[50, 25]]
    assert window.prompt_boxes == [[100, 50, 102, 50]]
    assert calls[-2][1][-2:] == (True, .7)
    assert [name for name, _ in window.panels
           ] == ['Input 1', 'mask-0', 'overlay']
    assert window.panels[0][1] is window.interactive_prompt['image']
    assert window.panels[window.active_panel][0] == 'overlay'
    window.run_amg()
    assert calls[-2] == ('amg',)
    assert [name for name, _ in window.panels
           ] == ['Input 1', 'mask-0', 'mask-1', 'overlay']
    window.clear_prompts()
    assert calls[-2][1][:3] == ([], [], [])
    assert window.prompt_summary.text == '+pts 0 / -pts 0 / boxes +0 / -0'
    assert len([call for call in calls if call[0] == 'refresh']) == 5


def test_prompt_markers_are_panel_pixels_and_clear_without_mutating_input(
        prompt_window):
    window, _ = prompt_window
    window.prompt_positive = [[20, 20]]
    window.prompt_negative = [[50, 20]]
    window.prompt_boxes = [[80, 40, 120, 70]]
    window.refresh_prompt_result({})
    overlay = dict(window.panels)['overlay']
    assert tuple(overlay[20, 20]) == (0, 255, 0)
    assert tuple(overlay[20, 50]) == (255, 0, 0)
    assert tuple(overlay[40, 90]) == (0, 255, 255)
    assert tuple(overlay[41, 90]) == (0, 255, 255)
    assert not window.interactive_prompt['image'].any()
    window.interactive_prompt['segment'] = lambda *args: {}
    window.clear_prompts()
    assert not dict(window.panels)['overlay'].any()


def test_multiview_first_camera_and_fit_controls(visual):
    from types import SimpleNamespace as NS

    class Control:
        DOUBLE, INT = 0, 1

        def __init__(self, *args):
            self.children = []
            self.text = args[0] if args else ''

        def __getattr__(self, name):
            return lambda *args: None

        def add_child(self, child):
            self.children.append(child)

        def set_on_clicked(self, callback):
            self.click = callback

    window = object.__new__(visual.ResultWindow)
    window.gui = NS(
        **{
            name: Control
            for name in ('Button', 'Label', 'Vert', 'Slider', 'NumberEdit',
                         'Combobox', 'ListView', 'WidgetProxy', 'TabControl',
                         'CollapsableVert', 'ImageWidget')
        })
    for name in ('views', 'dataset_section', 'geometry_controls',
                 'geometry_page', 'panel_legend', 'scene', 'replay_controls'):
        setattr(window, name, Control())
    window.multi_view = dict(architecture='lingbot',
                             depth=np.ones((2, 2, 3)),
                             cam2world=np.repeat(np.eye(4)[None], 2, axis=0),
                             display_valid=np.ones((2, 2, 3), bool),
                             max_points=12)
    window.geometries, window.panels, window.replay_fps = [object()], [], 30
    window.checkbox = lambda *args: NS(checked=False)
    window.setup_replay = window.setup_motion_controls = window.update_frame_details = lambda *args: None
    calls = []
    window.select_frame = lambda text, index: calls.append(('frame', index))
    window.focus_camera = lambda: calls.append(('focus',))
    window.reset_view = lambda: calls.append(('fit',))
    window.setup_multi_view()
    window.first_camera_button.click()
    window.fit_all_button.click()
    assert calls == [('frame', 0), ('focus',), ('fit',)]
    assert window.first_camera_button.enabled


@pytest.fixture(params=['array', 'native'])
def sam_archive(visual, tmp_path, request):
    import cv2
    from types import SimpleNamespace
    from image_visualization import export_sam3_archive, video_sha256
    video = tmp_path / 'source.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5,
                             (32, 24))
    assert writer.isOpened()
    for value in (30, 60, 90):
        writer.write(np.full((24, 32, 3), value, np.uint8))
    writer.release()
    mask = np.zeros((24, 32), np.uint8)
    mask[5:10, 8:20] = 255
    results = [
        dict(alpha=mask, instance_id=7),
        dict(masks=[mask],
             instance_ids=[7],
             scores=[.8],
             boxes=[[8, 5, 20, 10]])
    ]
    if request.param == 'native':
        results[1] = SimpleNamespace(
            **dict(results[1], masks=[SimpleNamespace(alpha=mask)]))
    directory = tmp_path / 'tracking'
    metadata = dict(source_frame_indices=[0, 1], source_fps=5)
    export_sam3_archive(directory, results, video, metadata, 'sam3-f16.gguf',
                        'Vulkan0', video_sha256(video))
    return directory, video, mask


def test_sam_archive_preserves_partial_frames_and_unscored_mask_seed(
        sam_archive):
    from image_visualization import load_sam3_archive
    directory, video, mask = sam_archive
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['total_frames'] == 3
    assert not manifest['complete'] and not manifest['full_video']
    assert 'score' not in manifest['frames'][0]['instances'][0]
    loaded = load_sam3_archive(directory)
    assert loaded['source_frame_indices'].tolist() == [0, 1]
    assert loaded['timestamps'].tolist() == [0, .2]
    for row in loaded['sequence_results']:
        np.testing.assert_array_equal(row['masks'][0], mask)
        assert row['instance_ids'] == [7]
    assert loaded['sequence_results'][0]['scores'] == []
    assert loaded['sequence_results'][1]['scores'] == [.8]


@pytest.mark.parametrize('corruption', ['path', 'fps', 'range', 'box', 'hash'])
def test_sam_archive_rejects_invalid_native_input(sam_archive, corruption):
    from image_visualization import load_sam3_archive
    directory, _, _ = sam_archive
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_text())
    if corruption == 'path':
        manifest['frames'][0]['instances'][0]['mask'] = '../outside.png'
    elif corruption == 'fps':
        manifest['fps'] = 0
    elif corruption == 'range':
        manifest['frames'][1]['frame'] = 2
    elif corruption == 'box':
        manifest['frames'][0]['instances'][0]['bbox'] = [1, 2]
    else:
        manifest['source_sha256'] = '0' * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_sam3_archive(directory)


def test_text_click_switches_to_visual_prompt_without_text_points_mix(
        prompt_window):
    from types import SimpleNamespace as NS
    window, calls = prompt_window
    configured = []
    window.interactive_prompt['configure'] = lambda *args: configured.append(
        args)
    window.prompt_kind = 'Text'
    window.prompt_text = NS(text_value='watermelon')
    window.prompt_nms = NS(double_value=.7)
    window.prompt_mode_control = NS(selected_index=1)
    for kind in ('down', 'up'):
        window.image_mouse(
            NS(type=kind,
               x=210,
               y=170,
               is_button_down=lambda button: button == 'left',
               is_modifier_down=lambda modifier: False))
    assert window.prompt_kind == 'Points / Box'
    assert window.prompt_mode_control.selected_index == 0
    assert window.prompt_positive == [[100, 50]]
    assert configured[-1][:2] == ('Points / Box', 'watermelon')
    assert [call for call in calls if call[0] == 'segment'
           ][-1][1][0] == [[100, 50]]
    window.prompt_negative_boxes = [[10, 10, 20, 20]]
    window.change_prompt_mode('Text', 1)
    assert not window.prompt_positive and not window.prompt_boxes
    assert not window.prompt_negative_boxes


def test_sibr_camera_export_keeps_native_c2w_rotation_and_position(
        visual, tmp_path):
    from geometry_visualization import export_sibr_cameras
    camera = np.array(
        [[[0, -1, 0, 4], [1, 0, 0, 5], [0, 0, 1, 6], [0, 0, 0, 1]]], np.float32)
    path = tmp_path / 'cameras.json'
    export_sibr_cameras(path, camera, [[100, 110, 16, 12]], 32, 24,
                        ['folder/input.png'])
    row, = json.loads(path.read_text())
    assert row['img_name'] == 'input.png'
    assert row['position'] == [4, 5, 6]
    assert row['rotation'] == [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    assert (row['fx'], row['fy'], row['width'], row['height']) == (100, 110, 32,
                                                                   24)
