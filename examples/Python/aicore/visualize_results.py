# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""View saved AICore batch reports or display typed results with CloudViewer."""

import argparse
import copy
import colorsys
import importlib.util
import contextlib
import shutil
import tempfile
import time
import json
import zipfile
from pathlib import Path
import textwrap

import cloudViewer as cv
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    from geometry_visualization import result_geometries, mesh_material, multi_view_data, multi_view_geometries, mulberry32, export_pi4_scene_zip, load_pi4_scene_zip
    from image_visualization import color_image, field, image_panels, label_font, overlay_image, result_summary, scalar_legend, load_sam3_archive
else:
    from .geometry_visualization import result_geometries, mesh_material, multi_view_data, multi_view_geometries, mulberry32, export_pi4_scene_zip, load_pi4_scene_zip
    from .image_visualization import color_image, field, image_panels, label_font, overlay_image, result_summary, scalar_legend, load_sam3_archive


def show_recipe(recipe, result, input_paths, **options):
    """Display an in-memory batch result without creating export files."""
    images = list(field(result, 'input_images', ())) or [
        np.asarray(cv.io.read_image(path))
        for path in input_paths
        if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp",
                                         ".bmp")
    ]
    if recipe["task"] == "openpcdet":
        dimension = int(recipe.get("call", {}).get("point_dimension", 4))
        points = np.fromfile(input_paths[0], dtype="<f4").reshape(-1, dimension)
        result = dict(boxes=field(result, "boxes"),
                      labels=field(result, "labels"),
                      timings=field(result, "timings"),
                      class_names=recipe.get("class_names", {}),
                      points=points[:, :3],
                      intensity=points[:, 3],
                      lidar_to_image=field(result, 'lidar_to_image'),
                      image_augmentation=field(result, 'image_augmentation'),
                      lidar_augmentation=field(result, 'lidar_augmentation'))
        if recipe['method'] == 'detect_scene':
            scene = Path(input_paths[1])
            metadata = json.loads(scene.read_text(encoding='utf-8'))
            shape = tuple(metadata[k]
                          for k in ('num_cameras', 'image_height',
                                    'image_width', 'image_channels'))
            data = np.fromfile(scene.parent / 'images.bin',
                               dtype='<f4').reshape(shape)
            images = list(
                np.ascontiguousarray(np.clip(data * 255, 0, 255),
                                     dtype=np.uint8))
    elif recipe['task'] == 'relation' and images and recipe['method'] == 'infer':
        h, w = images[0].shape[:2]
        values = result if isinstance(result, dict) else {
            name: getattr(result, name)
            for name in dir(result)
            if not name.startswith('_') and not callable(getattr(result, name))
        }
        result = dict(values)
        result.setdefault(
            'input_boxes',
            [[x0 * w, y0 * h, x1 * w, y1 * h]
             for x0, y0, x1, y1 in recipe['call'].get('relative_boxes', [])])
    elif recipe['task'] == 'anycalib' and input_paths:
        with np.load(input_paths[0], allow_pickle=False) as reference:
            chw = reference['image'][0]
            images = [
                np.ascontiguousarray(np.clip(
                    chw.transpose(1, 2, 0) * 255, 0, 255),
                                     dtype=np.uint8)
            ]
    elif recipe['task'] == 'multi_view_recon':
        result = multi_view_data(
            result, images,
            recipe.get('options', {}).get('resize_mode', 'balanced'))
    elif recipe['task'] == 'lingbot' and field(result, 'frames') is not None:
        data = multi_view_data(result['frames'], images)
        data.update({
            key: result[key]
            for key in ('timestamps', 'source_frame_indices', 'source_fps')
        })
        result = data
    show_result(result, images, recipe["id"], **options)


class ResultWindow:
    """Use the wheel's ImGui/Filament scene, labels and native widgets."""

    def __init__(self,
                 title,
                 geometries,
                 panels,
                 annotations,
                 legends,
                 view_options,
                 *,
                 image_result=None,
                 geometry_groups=None,
                 multi_view=None,
                 mesh_materials=None,
                 source_result=None,
                 sequence=None,
                 interactive_prompt=None):
        if not cv._build_config['BUILD_GUI']:
            raise RuntimeError('Interactive display requires a BUILD_GUI=ON '
                               'wheel. Use --no-visualize or --output-dir '
                               'with a headless wheel.')
        # Headless wheels can infer and export without importing GUI bindings.
        from cloudViewer.visualization import gui, rendering
        self.gui = gui
        self.interactive_prompt = interactive_prompt
        self.source_result = source_result
        self.sequence = sequence
        self.multi_view = multi_view
        self.geometries = geometries
        self.mesh_materials = dict(mesh_materials or {})
        self.panels = panels
        self.annotations = annotations
        self.geometry_groups = geometry_groups or {}
        self.active_group = next(iter(self.geometry_groups), None)
        self.labels = []
        self.threshold = 0.25
        self.enabled_classes = {a['label'] for a in annotations}
        self.visible_annotations = []
        self.zoom = 1.0
        self.pan = [0.5, 0.5]
        self.app = gui.Application.instance
        self.app.initialize()
        if image_result is not None:
            text = result_summary(image_result[0])
            characters = sorted({ord(char) for char in text if ord(char) > 127})
            if characters:
                font = gui.FontDescription()
                font.add_typeface_for_code_points(
                    label_font(text, 16).path, characters)
                self.app.set_font(gui.Application.DEFAULT_FONT_ID, font)
        self.window = self.app.create_window(title, 1280, 800)
        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.CloudViewerScene(self.window.renderer)
        self.scene.enable_scene_caching(True)
        self.scene.scene.set_background([1, 1, 1, 1])
        self.picture = gui.ImageWidget()
        em = self.window.theme.font_size
        self.footer = gui.Horiz(em, gui.Margins(em, 2, em, 2))
        self.sidebar = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
        self.sidebar_stack = gui.StackedWidget()
        self.sidebar_stack.add_child(self.sidebar)
        self.sidebar_frame = gui.Vert(4)
        pages = gui.Horiz(4, gui.Margins(em, 4, em, 0))
        for name, page in [('Result', 0), ('Settings', 1)]:
            button = gui.Button(name)
            button.set_on_clicked(lambda i=page: self.select_sidebar(i))
            pages.add_child(button)
        self.sidebar_frame.add_child(pages)
        self.sidebar_content = gui.ScrollableVert(4)
        if multi_view is not None or sequence is not None:
            self.replay_controls = gui.Vert(4, gui.Margins(em, 0, em, 0))
            self.sidebar_content.add_child(self.replay_controls)
        self.sidebar_content.add_child(self.sidebar_stack)
        self.sidebar_frame.add_child(self.sidebar_content)
        self.window.add_child(self.scene)
        self.window.add_child(self.picture)
        self.window.add_child(self.sidebar_frame)
        self.window.add_child(self.footer)
        self.box_indices = {a['geometry'] for a in annotations}
        self.point_material = rendering.MaterialRecord()
        self.point_material.shader = 'defaultUnlit'
        self.point_material.point_size = 3
        for index, geometry in enumerate(geometries):
            material = self.point_material
            if isinstance(geometry, cv.geometry.LineSet):
                material = rendering.MaterialRecord()
                material.shader = 'unlitLine'
                material.line_width = 2.5
            elif isinstance(geometry, cv.geometry.ccMesh):
                material = self.mesh_materials.setdefault(
                    index, mesh_material(geometry))
            self.scene.scene.add_geometry(str(index), geometry, material)
        self.mesh_indices = [
            i for i, g in enumerate(geometries)
            if isinstance(g, cv.geometry.ccMesh) and multi_view is None
        ]
        self.mesh_mode = "Surface"
        self.mesh_extras = {}
        self.bounds = self.scene.scene.bounding_box if geometries else None
        self.view_options = view_options
        mouse_section = gui.CollapsableVert('Mouse Controls', 4)
        self.sidebar.add_child(mouse_section)
        self.dataset_section = gui.CollapsableVert('Data', 6)
        self.sidebar.add_child(self.dataset_section)
        self.views = gui.Combobox()
        if geometries:
            self.views.add_item('3D result')
        for name, _ in panels:
            self.views.add_item(name)
        self.views.set_on_selection_changed(self.select_view)
        if multi_view is None:
            self.dataset_section.add_child(self.views)
        self.navigation = gui.StackedWidget()
        mouse_section.add_child(self.navigation)
        mouse = gui.Horiz(4)
        self.camera_buttons = []
        for name, mode in [('Orbit', gui.SceneWidget.ROTATE_CAMERA),
                           ('Fly', gui.SceneWidget.FLY)]:
            button = gui.Button(name)
            button.horizontal_padding_em = 0.5
            button.vertical_padding_em = 0
            button.set_on_clicked(
                lambda m=mode: self.scene.set_view_controls(m))
            mouse.add_child(button)
            self.camera_buttons.append(button)
        self.mouse_controls = mouse
        self.navigation.add_child(mouse)
        self.mouse_hint = gui.Label('')
        self.zoom_control = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.zoom_control.set_limits(1, 8)
        self.zoom_control.set_preferred_width(5 * em)
        self.zoom_control.double_value = 1
        self.zoom_control.set_on_value_changed(self.set_zoom)
        self.image_navigation = gui.Horiz(6)
        self.image_navigation.add_child(gui.Label('Zoom'))
        self.image_navigation.add_child(self.zoom_control)
        self.navigation.add_child(self.image_navigation)
        for controls in (mouse, self.image_navigation):
            reset = gui.Button('Re-center')
            reset.horizontal_padding_em = 0.5
            reset.vertical_padding_em = 0
            reset.set_on_clicked(self.reset_view)
            controls.add_child(reset)
        self.picture.set_on_mouse(self.image_mouse)
        self.status = gui.Label('')
        self.footer.add_child(self.status)
        self.footer.add_stretch()
        mouse_section.add_child(self.mouse_hint)
        mouse_section.add_child(gui.Label('Wheel: zoom'))
        if interactive_prompt is not None:
            self.setup_interactive_prompt()
        self.panel_legend = gui.WidgetProxy()
        if multi_view is None:
            self.dataset_section.add_child(self.panel_legend)
        self.scalar_legends = dict(legends)
        self.geometry_controls = gui.CollapsableVert('Properties', 6)
        self.geometry_controls.set_is_open(not annotations)
        self.geometry_page = gui.Vert(8)
        self.geometry_section = gui.StackedWidget()
        empty = gui.Vert()
        empty.add_fixed(1)
        self.geometry_section.add_child(empty)
        self.geometry_section.add_child(self.geometry_page)
        if self.geometry_groups:
            group = gui.Combobox()
            for name in self.geometry_groups:
                group.add_item(name)
            group.set_on_selection_changed(self.select_geometry_group)
            self.geometry_controls.add_child(gui.Label('Reconstruction'))
            self.geometry_controls.add_child(group)
        self.show_points = self.checkbox(
            self.geometry_controls,
            'Point clouds' if multi_view is not None else 'Geometry', True,
            self.refresh)
        self.show_boxes = self.checkbox(
            self.geometry_controls if annotations else None, 'Bounding boxes',
            True, self.refresh)
        self.show_labels = self.checkbox(
            self.geometry_controls if annotations else None, 'Class and score',
            True, self.refresh)
        size = gui.Slider(gui.Slider.DOUBLE)
        size.set_limits(1, 10)
        size.double_value = 3
        size.set_on_value_changed(self.set_point_size)
        self.point_size_control = size
        grid = gui.VGrid(2, 6)
        grid.add_child(gui.Label('Point size'))
        grid.add_child(size)
        self.geometry_controls.add_child(grid)
        for name, panel in legends:
            if name != 'intensity':
                continue
            self.geometry_page.add_child(
                gui.ImageWidget(cv.geometry.Image(panel)))
        if annotations:
            objects = gui.Vert(6)
            objects.add_child(gui.Label('Detections'))
            self.score_control = gui.Slider(gui.Slider.DOUBLE)
            self.score_control.set_limits(0, 1)
            self.score_control.double_value = self.threshold
            self.score_control.set_on_value_changed(self.set_threshold)
            grid = gui.VGrid(2, 6)
            grid.add_child(gui.Label('Min. score'))
            grid.add_child(self.score_control)
            objects.add_child(grid)
            classes = gui.CollapsableVert('Classes', 4)
            objects.add_child(classes)
            for name in sorted(self.enabled_classes):
                group = gui.Horiz(6)
                color = next(
                    a['color'] for a in annotations if a['label'] == name)
                swatch = gui.Label('--')
                swatch.text_color = gui.Color(*color)
                group.add_child(swatch)
                self.checkbox(
                    group,
                    name,
                    True,
                    lambda checked, n=name: self.set_class(n, checked))
                classes.add_child(group)
            self.detections = gui.ListView()
            self.detections.set_max_visible_items(6)
            self.detections.set_on_selection_changed(self.select_detection)
            objects.add_child(self.detections)
            self.detail = gui.Label(
                'Select a detection for its position and size.')
            focus = gui.Button('Focus selected detection')
            focus.set_on_clicked(self.focus_detection)
            objects.add_child(focus)
            objects.add_child(self.detail)
            self.geometry_page.add_child(objects)
        if multi_view is None:
            self.geometry_page.add_child(self.geometry_controls)
        self.window.set_on_layout(self.layout)
        self.image_controls = gui.Vert(6)
        self.image_section = gui.StackedWidget()
        empty = gui.Vert()
        empty.add_fixed(1)
        self.image_section.add_child(empty)
        self.image_section.add_child(self.image_controls)
        self.image_source = image_result
        self.hidden_image_classes = set()
        self.image_threshold = 0.0
        self.image_records = []
        if image_result is not None:
            result, pixels = image_result
            overlay_image(result, pixels, records=self.image_records)
            display = gui.CollapsableVert('Overlay', 4)
            self.image_boxes = self.checkbox(display, 'Boxes / polygons', True,
                                             self.refresh_image_overlay)
            self.image_labels = self.checkbox(display, 'Labels / scores', True,
                                              self.refresh_image_overlay)
            # Dense OCR/layout text belongs in the selection details by default.
            self.image_labels.checked = len(self.image_records) <= 25
            self.image_masks = self.checkbox(display, 'Masks', True,
                                             self.refresh_image_overlay)
            threshold = gui.Slider(gui.Slider.DOUBLE)
            threshold.set_limits(0, 1)
            threshold.double_value = 0
            threshold.set_on_value_changed(self.set_image_threshold)
            grid = gui.VGrid(2, 6)
            grid.add_child(gui.Label('Min. score'))
            grid.add_child(threshold)
            if sequence is not None or any(
                    r['score'] is not None for r in self.image_records):
                self.image_controls.add_child(grid)
            classes_control = gui.CollapsableVert('Classes', 4)
            class_names = {r['label'] for r in self.image_records}
            if sequence is not None:
                for item in sequence['sequence_results']:
                    class_names.update(
                        str(name) for name in field(
                            field(item, 'prediction', item), 'labels', ()))
            if len(class_names) <= 25:
                for name in sorted(class_names):
                    self.checkbox(classes_control,
                                  name,
                                  True,
                                  lambda checked, n=name: self.set_image_class(
                                      n, checked))
            if self.image_records or sequence is not None:
                self.image_detections = gui.ListView()
                self.image_detections.set_max_visible_items(6)
                self.image_detections.set_on_selection_changed(
                    self.select_image_detection)
                if len(class_names) <= 25:
                    self.image_controls.add_child(classes_control)
                self.image_controls.add_child(gui.Label('Detections'))
                self.image_controls.add_child(self.image_detections)
                self.image_detail = gui.Label('Select a detection for details.')
                self.image_controls.add_child(self.image_detail)
            classes = field(result, 'classes')
            names = field(result, 'labels', ())
            if classes is not None:
                for index in np.unique(classes):
                    if not np.isfinite(index):
                        continue
                    index = int(index)
                    name = str(
                        names[index]) if 0 <= index < len(names) else str(index)
                    row = gui.Horiz(6)
                    label = gui.Label('--')
                    rgb = color_image(np.array([[index]]),
                                      categorical=True)[0, 0] / 255
                    label.text_color = gui.Color(*rgb)
                    row.add_child(label)
                    self.checkbox(row,
                                  name,
                                  True,
                                  lambda checked, n=name: self.set_image_class(
                                      n, checked))
                    classes_control.add_child(row)
                if not self.image_records or len(self.image_records) > 25:
                    self.image_controls.add_child(classes_control)
            self.image_controls.add_child(display)
            self.refresh_image_overlay()
        self.view_list = None
        if multi_view is not None:
            self.setup_multi_view()
        elif sequence is not None:
            self.setup_replay(len(sequence['sequence_results']),
                              sequence.get('timestamps', ()))
        if multi_view is None and not annotations and not self.image_records and self.views.number_of_items > 1:
            self.dataset_section.add_child(gui.Label('Inputs and results'))
            self.view_list = gui.ListView()
            self.view_list.set_max_visible_items(8)
            self.view_list.set_items((['3D result'] if geometries else []) +
                                     [name for name, _ in panels])
            self.view_list.set_on_selection_changed(self.select_list_view)
            self.dataset_section.add_child(self.view_list)
        if geometries:
            self.sidebar.add_child(self.geometry_section)
        self.classification_rows = []
        probabilities = np.asarray(field(source_result, 'probabilities', ()))
        if probabilities.size:
            classification = gui.CollapsableVert('Classification', 4)
            names = field(source_result, 'labels', ())
            for index in np.argsort(probabilities)[-10:][::-1]:
                name = str(names[index]) if index < len(names) else str(index)
                label = gui.Label(f'{name}  {probabilities[index]:.3f}')
                classification.add_child(label)
                bar = gui.ProgressBar()
                bar.value = float(probabilities[index])
                classification.add_child(bar)
                self.classification_rows.append((label, bar))
            self.sidebar.add_child(classification)
        if sequence is not None or self.image_records or (
                image_result is not None and
                field(image_result[0], 'classes') is not None):
            self.sidebar.add_child(self.image_section)
        self.setup_settings()
        self.select_sidebar(0)
        self.selected = None
        self.active_panel = -1 if geometries else 0
        self.reset_view()
        initial = next(
            (i + bool(geometries)
             for i, (name, _) in enumerate(panels)
             if name == 'overlay' or (name == 'matches' and not geometries)),
            int(bool(geometries and panels)))
        if multi_view is not None:
            initial = 0
        self.views.selected_index = initial
        self.select_view('', initial)
        self.refresh()

    def setup_settings(self):
        """Reuse the repository's Open3D-style scene and material editor."""
        path = Path(
            __file__).resolve().parents[1] / 'visualization' / 'vis-gui.py'
        spec = importlib.util.spec_from_file_location('cloudviewer_example_gui',
                                                      path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.standard_settings = module.AppWindow(
            0,
            0,
            window=self.window,
            scene=self.scene,
            on_material=self.apply_mesh_material)
        editor = self.standard_settings
        editor.settings.show_skybox = True
        editor.settings.show_axes = True
        editor._apply_settings()
        file_items = [
            ('Export result...', editor.MENU_EXPORT_RESULT,
             self.export_reconstruction),
            ('Export Current Image...', editor.MENU_EXPORT,
             self.export_screenshot),
        ]
        if self.multi_view is not None and self.multi_view.get(
                'cam2world') is not None and self.multi_view.get(
                    'points') is not None:
            file_items.append(
                ('Export Pi4 Scene ZIP...', 1902, self.export_pi4_scene))
        file_items.append(('Close', editor.MENU_QUIT, self.window.close))
        editor.setup_menu(file_items=file_items,
                          on_settings=self.toggle_settings,
                          on_help=self.show_help)
        editor._settings_panel.visible = bool(self.geometries)
        self.settings_section = self.gui.Vert(6)
        if not self.geometries:
            self.settings_section.add_child(self.gui.Label('Image settings'))
            fit = self.gui.Button('Fit image to viewport')
            fit.set_on_clicked(self.reset_view)
            self.settings_section.add_child(fit)
            self.settings_section.add_child(
                self.gui.Label(
                    'Result: channels, classes, labels and confidence'))
        self.settings_section.add_child(self.standard_settings._settings_panel)
        shortcuts = self.gui.CollapsableVert('Keyboard shortcuts', 4)
        shortcuts.set_is_open(False)
        self.shortcut_keys = dict(Fit='F',
                                  Reset='R',
                                  Camera='C',
                                  Settings='F10',
                                  Help='F1',
                                  Play='SPACE',
                                  Previous='LEFT',
                                  Next='RIGHT')
        grid = self.gui.VGrid(2, 4)
        choices = [
            'F', 'R', 'C', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9',
            'F10', 'F11', 'F12', 'SPACE', 'LEFT', 'RIGHT'
        ]
        self.shortcut_controls = {}
        for action, key in self.shortcut_keys.items():
            if action in ('Play', 'Previous', 'Next',
                          'Camera') and self.multi_view is None:
                continue
            control = self.gui.Combobox()
            for name in choices:
                control.add_item(name)
            control.selected_text = key
            control.set_on_selection_changed(
                lambda name, index, a=action: self.set_shortcut(a, name))
            self.shortcut_controls[action] = control
            grid.add_child(self.gui.Label(action))
            grid.add_child(control)
        shortcuts.add_child(grid)
        self.settings_section.add_child(shortcuts)
        settings_page = self.gui.Vert(6, self.gui.Margins(8, 8, 8, 8))
        settings_page.add_child(self.settings_section)
        self.sidebar_stack.add_child(settings_page)
        self.scene.set_on_key(self.key_event)
        self.picture.set_on_key(self.key_event)
        if self.mesh_indices:
            display = self.gui.Combobox()
            for name in ('Surface', 'Surface + wire', 'Wireframe', 'Vertices',
                         'Flat shading', 'Smooth shading'):
                display.add_item(name)
            display.set_on_selection_changed(self.set_mesh_mode)
            self.mesh_display = display
            self.geometry_controls.add_child(self.gui.Label('Mesh display'))
            self.geometry_controls.add_child(display)
        exports = self.gui.Vert(4)
        self.dataset_section.add_child(exports)
        for text, callback in [('Export result...', self.export_reconstruction),
                               ('Save image...', self.export_screenshot)]:
            button = self.gui.Button(text)
            button.set_on_clicked(callback)
            exports.add_child(button)

    def apply_mesh_material(self, editor):
        self.set_point_size(editor.settings.material.point_size)
        for i in self.mesh_indices:
            current = editor.material_for_source(self.mesh_materials[i])
            self.scene.scene.modify_geometry_material(str(i), current)
        self.scene.force_redraw()

    def set_mesh_mode(self, text, index):
        from cloudViewer.visualization import rendering
        self.mesh_mode = text
        self.mesh_display.selected_text = text
        for i in self.mesh_indices:
            if i not in self.mesh_extras:
                mesh = self.geometries[i]
                wire = cv.geometry.LineSet.create_from_triangle_mesh(mesh)
                wire.paint_uniform_color([.1, .12, .16])
                vertices = cv.geometry.ccPointCloud()
                vertices.set_points(
                    cv.utility.Vector3dVector(mesh.get_vertices()))
                colors = np.asarray(mesh.get_vertex_colors())
                if colors.size:
                    vertices.set_colors(cv.utility.Vector3dVector(colors))
                names = []
                for suffix, geometry in [('wire', wire),
                                         ('vertices', vertices)]:
                    name = f'mesh-{i}-{suffix}'
                    material = rendering.MaterialRecord()
                    material.shader = 'unlitLine' if suffix == 'wire' else 'defaultUnlit'
                    material.line_width = 1.5
                    material.point_size = 3
                    self.scene.scene.add_geometry(name, geometry, material)
                    names.append(name)
                self.mesh_extras[i] = names
            if text in ('Surface', 'Surface + wire', 'Flat shading',
                        'Smooth shading'):
                mesh = copy.deepcopy(self.geometries[i])
                if text == 'Flat shading':
                    triangles = np.asarray(mesh.get_triangles())
                    vertices = np.asarray(
                        mesh.get_vertices())[triangles].reshape(-1, 3)
                    flat = cv.geometry.ccMesh(
                        cv.utility.Vector3dVector(vertices),
                        cv.utility.Vector3iVector(
                            np.arange(len(vertices)).reshape(-1, 3)))
                    colors = np.asarray(mesh.get_vertex_colors())
                    if colors.size:
                        flat.set_vertex_colors(
                            cv.utility.Vector3dVector(colors[triangles].reshape(
                                -1, 3)))
                    flat.triangle_uvs = mesh.triangle_uvs
                    flat.textures = mesh.textures
                    flat.triangle_material_ids = mesh.triangle_material_ids
                    mesh = flat
                if text in ('Flat shading', 'Smooth shading'):
                    mesh.compute_vertex_normals()
                self.scene.scene.remove_geometry(str(i))
                self.scene.scene.add_geometry(
                    str(i), mesh,
                    self.standard_settings.material_for_source(
                        self.mesh_materials[i]))
        self.apply_mesh_material(self.standard_settings)
        self.refresh()

    def set_shortcut(self, action, name):
        previous = self.shortcut_keys[action]
        for other, key in self.shortcut_keys.items():
            if other != action and key == name:
                self.shortcut_keys[other] = previous
                if other in self.shortcut_controls:
                    self.shortcut_controls[other].selected_text = previous
                break
        self.shortcut_keys[action] = name

    def key_event(self, event):
        gui = self.gui
        if event.type != gui.KeyEvent.Type.DOWN or event.is_repeat:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.key == gui.KeyName.H:
            self.toggle_chrome()
            return gui.Widget.EventCallbackResult.HANDLED
        # Widget-local handlers leave text edits, sliders and dialogs in charge
        # of their own keys, unlike a global window shortcut interceptor.
        callbacks = dict(Fit=self.reset_view,
                         Reset=self.reset_view,
                         Settings=self.toggle_settings,
                         Help=self.show_help)
        if self.multi_view is not None or getattr(self, 'sequence',
                                                  None) is not None:
            callbacks.update(Play=lambda: self.set_playing(not self.playing),
                             Previous=lambda: self.step_frame(-1),
                             Next=lambda: self.step_frame(1))
        if self.multi_view is not None:
            callbacks['Camera'] = self.focus_camera
        for action, callback in callbacks.items():
            if event.key == getattr(gui.KeyName, self.shortcut_keys[action]):
                callback()
                return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED

    def toggle_settings(self):
        self.select_sidebar(1 - self.sidebar_stack.selected_index)

    def toggle_chrome(self):
        self.chrome_visible = not getattr(self, 'chrome_visible', True)
        self.sidebar_frame.visible = self.chrome_visible
        self.footer.visible = self.chrome_visible
        self.window.set_needs_layout()

    def select_sidebar(self, index):
        self.sidebar_stack.selected_index = index
        self.app.menubar.set_checked(self.standard_settings.MENU_SHOW_SETTINGS,
                                     index == 1)
        self.window.set_needs_layout()

    def show_help(self):
        gui = self.gui
        dialog = gui.Dialog('Viewer help')
        body = gui.Vert(8, gui.Margins(16, 16, 16, 16))
        body.add_child(gui.Label('Drag: orbit | Ctrl-drag: pan | Wheel: zoom'))
        for action in self.shortcut_controls:
            body.add_child(gui.Label(f'{self.shortcut_keys[action]}: {action}'))
        body.add_child(
            gui.Label('Keys apply while the image or 3D viewport has focus.'))
        close = gui.Button('Close')
        close.set_on_clicked(self.window.close_dialog)
        body.add_child(close)
        dialog.add_child(body)
        self.window.show_dialog(dialog)

    def export_screenshot(self):
        dialog = self.gui.FileDialog(self.gui.FileDialog.SAVE,
                                     'Save viewport image', self.window.theme)
        dialog.add_filter('.png', 'PNG image')
        dialog.set_on_cancel(self.window.close_dialog)
        dialog.set_on_done(self.save_screenshot)
        self.window.show_dialog(dialog)

    def save_screenshot(self, path):
        self.window.close_dialog()
        path = str(Path(path).with_suffix('.png'))
        if self.active_panel >= 0:
            image = cv.geometry.Image(self.panels[self.active_panel][1])
            if not cv.io.write_image(path, image):
                raise RuntimeError('Cannot save viewport image')
        else:
            self.scene.scene.scene.render_to_image(
                lambda image: cv.io.write_image(path, image))

    def setup_replay(self, count, timestamps):
        gui = self.gui
        self.multi_frame = 0
        self.playing = False
        self.replay_stopped = True
        self.next_frame_time = 0.0
        self.playback_speed = 1.0
        timestamps = np.asarray(timestamps)
        self.replay_fps = float(
            1 / np.median(np.diff(timestamps))) if len(timestamps) > 1 else 10.0
        self.frame_control = gui.Combobox()
        for i in range(count):
            self.frame_control.add_item(f'View {i + 1}')
        self.frame_control.set_on_selection_changed(
            lambda text, index: self.scrub_frame(index))
        self.replay_controls.add_child(gui.Label('Frame'))
        self.replay_controls.add_child(self.frame_control)
        row = gui.Horiz(6)
        for label, step in [('Previous', -1), ('Next', 1)]:
            button = gui.Button(label)
            button.set_on_clicked(lambda s=step: self.step_frame(s))
            row.add_child(button)
        self.replay_controls.add_child(row)
        self.timeline = gui.ImageWidget()
        self.timeline.set_on_mouse(self.timeline_mouse)
        self.scrubbing = False
        self.resume_after_scrub = False
        self.update_timeline()
        self.replay_controls.add_child(self.timeline)
        row = gui.Horiz(6)
        self.play_button = gui.Button('Play')
        self.play_button.enabled = count > 1
        self.play_button.set_on_clicked(
            lambda: self.set_playing(not self.playing))
        row.add_child(self.play_button)
        stop = gui.Button('Stop / restore')
        stop.set_on_clicked(self.stop_playback)
        row.add_child(stop)
        speed = gui.Combobox()
        for value in ('.5x', '1x', '2x'):
            speed.add_item(value)
        speed.selected_index = 1
        speed.set_on_selection_changed(self.set_speed)
        self.speed_control = speed
        self.replay_controls.add_child(row)
        speed_row = gui.Horiz(6)
        speed_row.add_child(gui.Label('Speed'))
        speed_row.add_child(speed)
        self.replay_controls.add_child(speed_row)
        self.frame_time = gui.Label('')
        self.replay_controls.add_child(self.frame_time)
        self.window.set_on_tick_event(self.playback_tick)

    def replay_count(self):
        return len(self.sequence['sequence_results']) if getattr(
            self, 'sequence', None) is not None else len(
                self.multi_view['depth'])

    def setup_multi_view(self):
        gui = self.gui
        self.views.visible = False
        self.follow_goal = None
        self.follow_time = time.monotonic()
        self.motion_scope = 'current'
        self.cloud_opacity = 1.0
        self.incremental = self.multi_view['architecture'] in ('pi4', 'lingbot')
        self.multi_channel = '3D scene'
        self.setup_replay(len(self.multi_view['depth']),
                          self.multi_view.get('timestamps', ()))
        self.scene.set_on_mouse(self.scene_mouse)
        self.channel_control = gui.ListView()
        self.channel_control.set_max_visible_items(6)
        self.multi_channels = ['3D scene'] if self.geometries else []
        if any(name.startswith('Input ') for name, _ in self.panels):
            self.multi_channels.append('Input')
        self.multi_channels.extend(
            name.rsplit('-', 1)[0]
            for name, _ in self.panels
            if name.endswith('-0'))
        labels = dict(depth='Depth map',
                      confidence='Confidence',
                      display_confidence='Geometry confidence',
                      display_valid='Geometry valid mask',
                      visibility='Track visibility',
                      track_confidence='Track confidence',
                      dynamic_mask='Dynamic mask',
                      mask='Valid mask',
                      sky='Sky mask')
        self.channel_control.set_items([
            labels.get(
                name, name + ' point map' if name.startswith(
                    ('World ', 'Reference ', 'Local ', 'Ray ')) else name)
            for name in self.multi_channels
        ])
        self.channel_control.selected_index = 0
        self.multi_channel = self.multi_channels[0]
        self.channel_control.set_on_selection_changed(
            lambda text, double_click: self.select_channel(
                text, self.channel_control.selected_index))
        self.dataset_section.add_child(gui.Label('Display channels'))
        channels = gui.Vert(6)
        channels.add_child(self.channel_control)
        self.input_preview = gui.ImageWidget()
        if 'Input' in self.multi_channels:
            channels.add_child(self.input_preview)
        self.dataset_section.add_child(channels)
        self.dataset_section.add_child(self.panel_legend)
        self.camera_visibility = self.checkbox(
            self.replay_controls, 'Camera views',
            bool(np.asarray(self.multi_view.get('cam2world', ())).size),
            self.refresh)
        self.camera_focus_button = gui.Button('Look through camera')
        self.camera_focus_button.set_on_clicked(self.focus_camera)
        self.replay_controls.add_child(self.camera_focus_button)
        self.first_camera_button = gui.Button('First camera')
        self.first_camera_button.set_on_clicked(self.first_camera)
        self.replay_controls.add_child(self.first_camera_button)
        self.fit_all_button = gui.Button('Fit all')
        self.fit_all_button.set_on_clicked(self.reset_view)
        self.replay_controls.add_child(self.fit_all_button)
        self.all_frames = self.checkbox(self.geometry_controls, 'All views',
                                        True, self.refresh)
        self.progressive = self.checkbox(self.geometry_controls,
                                         'Progressive build', self.incremental,
                                         self.refresh)
        self.highlight_current = self.checkbox(self.geometry_controls,
                                               'Highlight current',
                                               self.incremental, self.refresh)
        self.follow_camera = self.checkbox(self.geometry_controls,
                                           'Follow camera', False,
                                           self.set_follow_camera)
        self.follow_camera.enabled = bool(
            np.asarray(self.multi_view.get('cam2world', ())).size)
        self.current_only = self.checkbox(self.geometry_controls,
                                          'Current frame only (4D)', False,
                                          self.refresh)
        fps = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        fps.set_limits(1, 120)
        fps.double_value = self.replay_fps
        fps.set_on_value_changed(self.set_replay_fps)
        self.fps_control = fps
        self.geometry_controls.add_child(gui.Label('Replay frames / second'))
        self.geometry_controls.add_child(fps)
        color = gui.Combobox()
        for name in ('RGB', 'View', 'Depth', 'Confidence'):
            if name != 'Confidence' or np.asarray(
                    self.multi_view.get('confidence', ())).size:
                color.add_item(name)
        self.cloud_color = 'RGB'
        color.set_on_selection_changed(self.set_cloud_color)
        self.cloud_color_control = color
        self.geometry_controls.add_child(gui.Label('Point color'))
        self.geometry_controls.add_child(color)
        self.confidence_control = gui.Slider(gui.Slider.DOUBLE)
        pi4 = self.multi_view['architecture'] == 'pi4'
        self.confidence_control.set_limits(0, 1 if pi4 else 95)
        self.confidence_control.double_value = .05 if pi4 else 20
        self.confidence_control.set_on_value_changed(self.rebuild_multi_clouds)
        self.geometry_controls.add_child(
            gui.Label('Geometry confidence'
                      if pi4 else 'Discard lowest confidence (%)'))
        self.geometry_controls.add_child(self.confidence_control)
        capacity = max(1, int(self.multi_view['display_valid'].sum()))
        self.point_budget = gui.Slider(gui.Slider.INT)
        self.point_budget.set_limits(1, max(2, capacity))
        self.point_budget.int_value = min(capacity,
                                          self.multi_view['max_points'])
        self.point_budget.set_on_value_changed(self.set_point_budget)
        self.geometry_controls.add_child(gui.Label('Render point budget'))
        self.geometry_controls.add_child(self.point_budget)
        self.opacity_control = gui.Slider(gui.Slider.DOUBLE)
        self.opacity_control.set_limits(0, 1)
        self.opacity_control.double_value = self.cloud_opacity
        self.opacity_control.set_on_value_changed(self.set_cloud_opacity)
        self.geometry_controls.add_child(gui.Label('Point opacity'))
        self.geometry_controls.add_child(self.opacity_control)
        self.cloud_legend = gui.WidgetProxy()
        empty = gui.Vert()
        empty.add_fixed(1)
        self.cloud_legend.set_widget(empty)
        self.geometry_controls.add_child(self.cloud_legend)
        camera = gui.Vert(6)
        self.camera_capabilities = gui.Label(
            'DUSt3R point maps share the view 1 frame.\n'
            'This model has no pose or intrinsics head.\n'
            'Use a pose model (e.g. VGGT or Pi3)\n'
            'to predict cameras.' if self.multi_view['architecture'] ==
            'dust3r' else 'Camera fields below come from this model result.')
        camera.add_child(self.camera_capabilities)
        self.camera_stride = gui.NumberEdit(gui.NumberEdit.INT)
        self.camera_stride.set_limits(1, max(1, len(self.multi_view['depth'])))
        self.camera_stride.int_value = max(
            1, (len(self.multi_view['depth']) + 71) // 72)
        self.camera_stride.set_on_value_changed(self.refresh)
        camera.add_child(gui.Label('Camera stride'))
        camera.add_child(self.camera_stride)
        self.axes_visibility = self.checkbox(camera, 'Camera axes', False,
                                             self.refresh)
        self.trajectory_visibility = self.checkbox(camera, 'Camera path',
                                                   self.follow_camera.enabled,
                                                   self.refresh)
        for control in (self.camera_stride, self.camera_visibility,
                        self.camera_focus_button, self.first_camera_button,
                        self.axes_visibility, self.trajectory_visibility):
            control.enabled = self.follow_camera.enabled
        camera.add_child(gui.Label('Selected camera'))
        self.camera_info = gui.Label('')
        camera.add_child(self.camera_info)
        matrices = gui.CollapsableVert('Pose matrix (camera to world)', 4)
        matrices.set_is_open(False)
        self.pose_info = gui.Label('')
        matrices.add_child(self.pose_info)
        camera.add_child(matrices)
        matrices = gui.CollapsableVert('Extrinsic matrix (world to camera)', 4)
        matrices.set_is_open(False)
        self.extrinsic_info = gui.Label('')
        matrices.add_child(self.extrinsic_info)
        camera.add_child(matrices)
        matrices = gui.CollapsableVert('Intrinsic matrix K (output pixels)', 4)
        matrices.set_is_open(False)
        self.intrinsic_info = gui.Label('')
        matrices.add_child(self.intrinsic_info)
        camera.add_child(matrices)
        tabs = gui.TabControl()
        self.reconstruction_tabs = tabs
        tabs.add_tab('Scene', self.geometry_controls)
        tabs.add_tab('Camera', camera)
        self.setup_motion_controls(tabs)
        self.geometry_page.add_child(tabs)
        self.update_frame_details()

    def setup_motion_controls(self, tabs):
        gui = self.gui
        self.track_names = []
        self.track_limit = 256
        self.trail_seconds = .8
        self.track_confidence = .5
        self.track_indices = np.empty(0, dtype=int)
        self.track_valid = None
        tracks = np.asarray(self.multi_view.get('tracks_3d', ()))
        motion = np.asarray(self.multi_view.get('dynamic_mask', ()))
        has_tracks = tracks.size > 0
        page = gui.Vert(6)
        scope = gui.Combobox()
        for name in ('current', 'current-only', 'all', 'hidden'):
            scope.add_item(name)
        scope.enabled = bool(motion.size)
        scope.set_on_selection_changed(self.set_motion_scope)
        self.motion_scope_control = scope
        page.add_child(gui.Label('Motion visibility'))
        page.add_child(scope)
        self.show_tracks = self.checkbox(page, 'Point trajectories', has_tracks,
                                         self.refresh)
        self.show_tracks.enabled = has_tracks
        self.full_tracks = self.checkbox(page, 'Full trajectories', False,
                                         self.refresh)
        self.full_tracks.enabled = has_tracks
        if has_tracks:
            n = len(tracks)
            archived = self.multi_view.get('pi4_tracks')
            xy = np.asarray(self.multi_view['tracks'])
            visibility = np.asarray(self.multi_view['visibility'])
            valid = np.isfinite(tracks).all(axis=-1) & np.isfinite(xy).all(
                axis=-1)
            valid &= np.isfinite(visibility) & (visibility >= .5)
            q = min(n - 1, max(0, int(self.multi_view.get('query_frame', 0))))
            eligible = np.isfinite(tracks[q]).all(axis=-1)
            if archived is not None:
                # ZIP queries are sparse; the packed display points are not
                # an image-space mask. Preserve the archive's validity bits.
                valid &= np.asarray(archived['valid'], dtype=bool)
            elif motion.size:
                _, h, w, _ = tracks.shape
                from PIL import ImageFilter
                eroded = []
                for plane in motion:
                    native = (np.isfinite(plane) &
                              (plane >= .5)).astype(np.uint8) * 255
                    padded = np.pad(native, 2)
                    mask = np.asarray(
                        Image.fromarray(padded).filter(
                            ImageFilter.MinFilter(5)))
                    eroded.append(mask[2:-2, 2:-2] != 0)
                eroded = np.asarray(eroded)
                eligible &= eroded[q]
                inside = ((xy[..., 0] >= 0) & (xy[..., 0] <= w - 1) &
                          (xy[..., 1] >= 0) & (xy[..., 1] <= h - 1))
                safe_xy = np.where(np.isfinite(xy), xy, 0)
                x = np.clip(
                    np.floor(safe_xy[..., 0] + .5).astype(int), 0, w - 1)
                y = np.clip(
                    np.floor(safe_xy[..., 1] + .5).astype(int), 0, h - 1)
                valid &= inside & eroded[np.arange(n)[:, None, None], y, x]
            indices = np.flatnonzero(eligible)
            chosen = np.floor(
                np.linspace(0, max(0,
                                   len(indices) - 1),
                            min(1024, len(indices)))).astype(int)
            self.track_indices = indices[chosen]
            if archived is not None:
                uv = np.asarray(archived['query_uv'])[self.track_indices]
            else:
                w = tracks.shape[2]
                uv = np.column_stack(
                    (self.track_indices % w, self.track_indices // w))
            normalized = np.divide(uv - uv.min(axis=0),
                                   np.ptp(uv, axis=0),
                                   out=np.full(uv.shape, .5),
                                   where=np.ptp(uv, axis=0)
                                   > 0) if len(uv) else uv
            colors = np.array([
                colorsys.hls_to_rgb(.72 * (.7 * u + .3 * v), .53 + .08 * v, .82)
                for u, v in normalized
            ]).reshape(-1, 3)
            colors = np.where(colors <= .0031308, colors * 12.92,
                              1.055 * np.maximum(colors, 0)**(1 / 2.4) - .055)
            self.track_colors = dict(
                zip(self.track_indices,
                    np.rint(colors * 255) / 255))
            # Match the studio's seeded Mulberry32 query permutation. Keeping
            # one order makes count changes retain the existing trajectories.
            order = list(range(len(self.track_indices)))
            random = mulberry32(20261111)
            for i in range(len(order) - 1, 0, -1):
                j = int(next(random) * (i + 1))
                order[i], order[j] = order[j], order[i]
            self.track_indices = self.track_indices[order]
            self.track_valid = valid.reshape(n, -1)
        grid = gui.VGrid(2, 6)
        self.track_controls = []
        for name, lower, upper, value, callback in [
            ('Track count', 0, min(1024, len(self.track_indices)),
             self.track_limit, self.set_track_limit),
            ('Trail seconds', .05, 10, self.trail_seconds,
             self.set_trail_seconds),
            ('Track confidence', 0, 1, self.track_confidence,
             self.set_track_confidence)
        ]:
            control = gui.Slider(gui.Slider.INT if name ==
                                 'Track count' else gui.Slider.DOUBLE)
            control.set_limits(lower, max(lower + .001, upper))
            control.double_value = min(value, upper)
            control.enabled = has_tracks
            control.set_on_value_changed(callback)
            self.track_controls.append(control)
            grid.add_child(gui.Label(name))
            grid.add_child(control)
        page.add_child(grid)
        if not has_tracks:
            page.add_child(
                gui.Label('This result has no motion tracking head.'))
        tabs.add_tab('Motion', page)

    def set_motion_scope(self, text, index):
        self.motion_scope = text
        self.refresh()

    def set_track_limit(self, value):
        self.track_limit = int(value)
        self.refresh()

    def set_trail_seconds(self, value):
        self.trail_seconds = float(value)
        self.refresh()

    def set_track_confidence(self, value):
        self.track_confidence = float(value)
        self.refresh()

    def refresh_tracks(self):
        from cloudViewer.visualization import rendering
        for name in self.track_names:
            self.scene.scene.remove_geometry(name)
        self.track_names.clear()
        if not self.show_tracks.checked or self.track_valid is None:
            return
        tracks = np.asarray(self.multi_view['tracks_3d'])
        n = len(tracks)
        tracks = tracks.reshape(n, -1, 3)
        confidence = np.asarray(self.multi_view['track_confidence']).reshape(
            n, -1)
        timestamps = np.asarray(
            self.multi_view.get('timestamps',
                                np.arange(n) / self.replay_fps))
        upper = n - 1 if self.full_tracks.checked else self.multi_frame
        lower = 0 if self.full_tracks.checked else int(
            np.searchsorted(timestamps, timestamps[self.multi_frame] -
                            self.trail_seconds))
        # Fixed query subset and query-major order; never bridge occlusions.
        indices = self.track_indices[:self.track_limit]
        confidence = confidence[lower:upper + 1, indices].T
        valid = self.track_valid[lower:upper + 1, indices].T & np.isfinite(
            confidence) & (confidence >= self.track_confidence)
        query, frame = np.nonzero(valid[:, :-1] & valid[:, 1:])
        frame += lower
        palette = np.asarray([self.track_colors[q] for q in indices
                             ]).reshape(-1, 3)
        head_valid = valid[:, self.multi_frame - lower]
        heads = tracks[self.multi_frame, indices[head_valid]]
        head_colors = palette[head_valid]
        if len(query):
            points = np.stack(
                (tracks[frame, indices[query]], tracks[frame + 1,
                                                       indices[query]]),
                axis=1).reshape(-1, 3)
            lines = np.arange(len(points)).reshape(-1, 2)
            age = np.maximum(
                0, timestamps[self.multi_frame] - timestamps[frame + 1])
            fade = np.ones(len(query)) if self.full_tracks.checked else (
                .15 + .85 * np.maximum(0, 1 - age / self.trail_seconds))
            background = self.standard_settings.settings.bg_color
            background = np.array(
                [background.red, background.green, background.blue])
            colors = palette[query] * fade[:, None] + background * (
                1 - fade[:, None])
            wire = cv.geometry.LineSet()
            wire.points = cv.utility.Vector3dVector(points)
            wire.lines = cv.utility.Vector2iVector(lines)
            wire.colors = cv.utility.Vector3dVector(colors)
            material = rendering.MaterialRecord()
            material.shader = 'unlitLine'
            material.line_width = 2
            self.scene.scene.add_geometry('track-trails', wire, material)
            self.track_names.append('track-trails')
        if len(heads):
            cloud = cv.geometry.ccPointCloud()
            cloud.set_points(cv.utility.Vector3dVector(heads))
            cloud.set_colors(cv.utility.Vector3dVector(head_colors))
            material = rendering.MaterialRecord()
            material.shader = 'defaultUnlit'
            material.point_size = 5
            self.scene.scene.add_geometry('track-heads', cloud, material)
            self.track_names.append('track-heads')

    def set_speed(self, text, index):
        self.playback_speed = (.5, 1, 2)[index]
        self.next_frame_time = time.monotonic() + self.frame_interval()

    def set_replay_fps(self, value):
        self.replay_fps = max(1e-3, float(value))
        self.next_frame_time = time.monotonic() + self.frame_interval()
        self.update_frame_details()

    def frame_interval(self):
        timestamps = np.asarray(
            (self.sequence if getattr(self, 'sequence', None) is not None else
             self.multi_view).get('timestamps', ()))
        scale = 1.0
        if len(timestamps) > 1:
            index = min(self.multi_frame, len(timestamps) - 2)
            scale = float((timestamps[index + 1] - timestamps[index]) /
                          np.median(np.diff(timestamps)))
        return scale / (self.replay_fps * self.playback_speed)

    def set_playing(self, playing):
        if playing and self.multi_frame == self.replay_count() - 1:
            self.select_frame('', 0)
        self.playing = bool(playing)
        if playing:
            self.replay_stopped = False
        self.play_button.text = 'Pause' if playing else 'Play'
        self.next_frame_time = time.monotonic() + self.frame_interval()
        if self.multi_view is not None:
            self.refresh()

    def stop_playback(self):
        self.set_playing(False)
        self.replay_stopped = True
        self.select_frame('', 0)

    def step_frame(self, direction):
        self.set_playing(False)
        self.replay_stopped = False
        if self.multi_view is not None and self.follow_camera.enabled:
            self.focus_camera()
        self.select_frame('', self.multi_frame + direction)

    def scrub_frame(self, value):
        self.set_playing(False)
        self.replay_stopped = False
        self.select_frame('', int(value))

    def timeline_mouse(self, event):
        gui = self.gui
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            self.resume_after_scrub = self.playing
            self.scrubbing = True
            if self.multi_view is not None and self.follow_camera.enabled:
                self.focus_camera()
        if self.scrubbing:
            fraction = (event.x - self.timeline.frame.x) / max(
                1, self.timeline.frame.width)
            self.scrub_frame(
                round(np.clip(fraction, 0, 1) * (self.replay_count() - 1)))
            if event.type == gui.MouseEvent.Type.BUTTON_UP:
                self.scrubbing = False
                if self.resume_after_scrub:
                    self.set_playing(True)
            return gui.Widget.EventCallbackResult.CONSUMED
        return gui.Widget.EventCallbackResult.IGNORED

    def update_timeline(self):
        bar = np.full((14, 320, 3), [60, 65, 72], dtype=np.uint8)
        position = round(self.multi_frame / max(1,
                                                self.replay_count() - 1) * 316)
        bar[:, :position + 2] = [63, 148, 218]
        bar[:, position:position + 4] = [235, 239, 244]
        self.timeline.update_image(cv.geometry.Image(bar))

    def playback_tick(self):
        camera_changed = False
        if self.multi_view is not None:
            camera_changed = self.follow_tick()
            camera_changed = self.update_camera_glyphs() or camera_changed
        if self.playing and time.monotonic() >= self.next_frame_time:
            next_frame = self.multi_frame + 1
            count = self.replay_count()
            if next_frame >= count:
                if self.multi_view is not None and self.multi_view[
                        'architecture'] == 'lingbot':
                    next_frame = 0
                else:
                    self.set_playing(False)
                    return True
            self.select_frame('', next_frame)
            if next_frame == count - 1 and (self.multi_view is None or
                                            self.multi_view['architecture']
                                            != 'lingbot'):
                self.set_playing(False)
            else:
                self.next_frame_time += self.frame_interval()
                self.next_frame_time = max(self.next_frame_time,
                                           time.monotonic() + .001)
            return True
        return camera_changed

    def scene_mouse(self, event):
        if event.type in (self.gui.MouseEvent.Type.BUTTON_DOWN,
                          self.gui.MouseEvent.Type.WHEEL):
            self.follow_camera.checked = False
            self.follow_goal = None
            if event.type == self.gui.MouseEvent.Type.BUTTON_DOWN and event.is_button_down(
                    self.gui.MouseButton.LEFT
            ) and self.camera_visibility.checked:
                cameras = np.asarray(self.multi_view.get('cam2world', ()))
                camera = self.scene.scene.camera
                positions = np.column_stack((cameras[:, :3,
                                                     3], np.ones(len(cameras))))
                clip = positions @ (np.asarray(camera.get_projection_matrix())
                                    @ np.asarray(camera.get_view_matrix())).T
                visible = np.zeros(len(cameras), dtype=bool)
                for index, layer in enumerate(self.multi_view['layers']):
                    if layer['kind'] == 'camera':
                        visible[layer[
                            'view']] = self.scene.scene.geometry_is_visible(
                                str(index))
                visible &= (clip[:, 3] > 0) & (np.abs(clip[:, :3])
                                               <= clip[:, 3:4]).all(axis=1)
                if visible.any():
                    ndc = clip[visible, :2] / clip[visible, 3:4]
                    rect = self.scene.frame
                    xy = np.column_stack(
                        (rect.x + (ndc[:, 0] + 1) * rect.width / 2,
                         rect.y + (1 - ndc[:, 1]) * rect.height / 2))
                    distances = np.linalg.norm(xy - [event.x, event.y], axis=1)
                    if distances.min() <= self.window.theme.font_size:
                        self.set_playing(False)
                        self.select_frame(
                            '',
                            np.flatnonzero(visible)[distances.argmin()])
                        self.focus_camera()
                        return self.gui.Widget.EventCallbackResult.CONSUMED
            self.refresh()
        return self.gui.Widget.EventCallbackResult.IGNORED

    def set_follow_camera(self, checked):
        self.follow_camera.checked = checked and self.follow_camera.enabled
        if checked:
            self.focus_camera()
        else:
            self.follow_goal = None
        self.refresh()

    def export_reconstruction(self):
        dialog = self.gui.FileDialog(self.gui.FileDialog.SAVE,
                                     'Export result (folder name or .zip)',
                                     self.window.theme)
        dialog.add_filter('', 'Reconstruction folder')
        dialog.add_filter('.zip', 'Reconstruction ZIP')
        dialog.set_on_cancel(self.window.close_dialog)
        dialog.set_on_done(self.save_reconstruction)
        self.window.show_dialog(dialog)

    def export_pi4_scene(self):
        dialog = self.gui.FileDialog(self.gui.FileDialog.SAVE,
                                     'Export Pi4 Scene ZIP', self.window.theme)
        dialog.add_filter('.zip', 'Pi4 Scene ZIP')
        dialog.set_on_cancel(self.window.close_dialog)
        dialog.set_on_done(self.save_pi4_scene)
        self.window.show_dialog(dialog)

    def save_pi4_scene(self, filename):
        self.window.close_dialog()
        export_pi4_scene_zip(self.multi_view, filename)

    def save_reconstruction(self, filename):
        from cloudViewer._aicore_examples import _save_result
        if __package__ in (None, ''):
            from geometry_visualization import export_multi_view
        else:
            from .geometry_visualization import export_multi_view
        self.window.close_dialog()
        path = Path(filename)
        directory = Path(
            tempfile.mkdtemp(prefix=path.stem + '-',
                             dir=path.parent)) / 'reconstruction'
        result = self.multi_view if self.multi_view is not None else (
            self.sequence if getattr(self, 'sequence',
                                     None) is not None else self.source_result)
        _save_result(result, directory)
        if self.multi_view is not None:
            export_multi_view(self.multi_view, directory)
        else:
            show_result(result,
                        title='Export',
                        output_dir=directory / 'preview')
        state = self.standard_settings.settings
        settings = {
            name: getattr(state, name)
            for name in ('show_skybox', 'show_axes', 'use_ibl', 'use_sun',
                         'ibl_intensity', 'sun_intensity', 'sun_dir')
        }
        settings['shortcuts'] = self.shortcut_keys
        settings['mesh_mode'] = self.mesh_mode
        settings['use_original_material'] = state.use_original_material
        settings['show_textures'] = state.show_textures
        settings['point_size'] = self.point_material.point_size
        for name in ('bg_color', 'sun_color'):
            color = getattr(state, name)
            settings[name] = [color.red, color.green, color.blue, color.alpha]
        settings['ibl'] = self.standard_settings._ibl_map.selected_text
        settings['material'] = {
            name: getattr(state.material, name)
            for name in ('shader', 'base_color', 'base_metallic',
                         'base_roughness', 'base_reflectance', 'base_clearcoat',
                         'base_clearcoat_roughness', 'base_anisotropy')
        }
        settings['camera_model'] = np.asarray(
            self.scene.scene.camera.get_model_matrix()).tolist()
        settings['fov'] = self.scene.scene.camera.get_field_of_view()
        settings['near'] = self.scene.scene.camera.get_near()
        settings['far'] = self.scene.scene.camera.get_far()
        if self.multi_view is not None or getattr(self, 'sequence',
                                                  None) is not None:
            settings['frame'] = self.multi_frame
            settings['fps'] = self.replay_fps
            settings['playback_speed'] = self.playback_speed
        if getattr(self, 'sequence', None) is not None:
            settings['panel'] = self.panels[self.active_panel][0]
        if self.multi_view is not None:
            settings['channel'] = self.multi_channel
            settings['replay'] = {
                name: getattr(self, name).checked
                for name in ('all_frames', 'progressive', 'highlight_current',
                             'current_only', 'camera_visibility',
                             'axes_visibility', 'trajectory_visibility',
                             'show_tracks', 'full_tracks')
            }
            settings['replay'].update(
                speed=self.playback_speed,
                stopped=self.replay_stopped,
                camera_stride=self.camera_stride.int_value,
                cloud_color=self.cloud_color,
                point_budget=self.point_budget.int_value,
                opacity=self.cloud_opacity,
                confidence=self.confidence_control.double_value,
                motion_scope=self.motion_scope,
                track_limit=self.track_limit,
                trail_seconds=self.trail_seconds,
                track_confidence=self.track_confidence)
        settings['view_matrix'] = np.asarray(
            self.scene.scene.camera.get_view_matrix()).tolist()
        settings['projection_matrix'] = np.asarray(
            self.scene.scene.camera.get_projection_matrix()).tolist()
        (directory / 'viewer.json').write_text(json.dumps(
            settings,
            indent=2,
            default=lambda value: np.asarray(value).tolist()),
                                               encoding='utf-8')
        for name, panel in self.panels:
            if not cv.io.write_image(str(directory / (name + '.png')),
                                     cv.geometry.Image(panel)):
                raise RuntimeError('Cannot export image panel: ' + name)
        destination = directory
        if path.suffix.lower() == '.zip':
            destination = Path(
                shutil.make_archive(str(directory.parent / 'reconstruction'),
                                    'zip', directory.parent, directory.name))
            shutil.rmtree(directory)
        print('Reconstruction exported to ' + str(destination), flush=True)
        self.status.text = 'Export complete (path in terminal)'

    def restore_settings(self, saved):
        state = self.standard_settings.settings
        for name in ('show_skybox', 'show_axes', 'use_ibl', 'use_sun',
                     'ibl_intensity', 'sun_intensity', 'sun_dir',
                     'use_original_material', 'show_textures'):
            if name in saved:
                setattr(state, name, saved[name])
        for name in ('bg_color', 'sun_color'):
            if name in saved:
                setattr(state, name, self.gui.Color(*saved[name]))
        if saved.get('ibl'):
            self.standard_settings._on_new_ibl(saved['ibl'], 0)
            self.standard_settings._ibl_map.selected_text = saved['ibl']
        material = saved.get('material', {})
        if material:
            state.set_material(material['shader'])
            for name, value in material.items():
                setattr(state.material, name, value)
        self.standard_settings._apply_settings()
        self.set_point_size(saved.get('point_size', 3))
        for action, key in saved.get('shortcuts', {}).items():
            if action in self.shortcut_keys:
                self.set_shortcut(action, key)
                if action in self.shortcut_controls:
                    self.shortcut_controls[action].selected_text = key
        if self.mesh_indices:
            self.mesh_display.selected_text = saved.get('mesh_mode', 'Surface')
            self.set_mesh_mode(self.mesh_display.selected_text, 0)
        if getattr(self, 'sequence', None) is not None:
            self.replay_fps = saved.get('fps', self.replay_fps)
            self.playback_speed = saved.get('playback_speed', 1)
            self.speed_control.selected_index = (.5, 1,
                                                 2).index(self.playback_speed)
            self.select_frame('', saved.get('frame', 0))
            panel = next((i for i, (name, _) in enumerate(self.panels)
                          if name == saved.get('panel')), 0)
            self.views.selected_index = panel
            self.select_view('', panel)
        if self.multi_view is not None:
            self.set_replay_fps(saved.get('fps', 10))
            self.fps_control.double_value = self.replay_fps
            replay = saved.get('replay', {})
            for name in ('all_frames', 'progressive', 'highlight_current',
                         'current_only', 'camera_visibility', 'axes_visibility',
                         'trajectory_visibility', 'show_tracks', 'full_tracks'):
                if name in replay:
                    getattr(self, name).checked = replay[name]
            self.replay_stopped = replay.get('stopped', True)
            self.playback_speed = replay.get('speed', 1)
            self.speed_control.selected_index = (.5, 1,
                                                 2).index(self.playback_speed)
            self.camera_stride.int_value = replay.get('camera_stride', 1)
            self.cloud_color = replay.get('cloud_color', 'RGB')
            self.cloud_color_control.selected_text = self.cloud_color
            self.multi_view['max_points'] = replay.get(
                'point_budget', self.multi_view['max_points'])
            self.point_budget.int_value = self.multi_view['max_points']
            self.cloud_opacity = replay.get('opacity', 1)
            self.opacity_control.double_value = self.cloud_opacity
            self.confidence_control.double_value = replay.get(
                'confidence',
                .05 if self.multi_view['architecture'] == 'pi4' else 20)
            self.motion_scope = replay.get('motion_scope', 'current')
            self.motion_scope_control.selected_text = self.motion_scope
            for name, control in zip(
                ('track_limit', 'trail_seconds', 'track_confidence'),
                    self.track_controls):
                value = replay.get(name, getattr(self, name))
                setattr(self, name, value)
                control.double_value = value
            self.rebuild_multi_clouds(self.confidence_control.double_value)
            channel = saved.get('channel', self.multi_channel)
            if channel in self.multi_channels:
                self.channel_control.selected_index = self.multi_channels.index(
                    channel)
            self.select_frame('', saved.get('frame', 0))
        if 'camera_model' in saved:
            model = np.asarray(saved['camera_model'])
            self.scene.look_at(model[:3, 3] - model[:3, 2], model[:3, 3],
                               model[:3, 1])
            camera = self.scene.scene.camera
            rect = self.window.content_rect
            camera.set_projection(
                saved['fov'],
                max(
                    1, rect.width -
                    min(23 * self.window.theme.font_size, rect.width * .36)) /
                max(1, rect.height - 2 * self.window.theme.font_size),
                saved['near'], saved['far'], camera.FovType.Vertical)

    def select_frame(self, text, index):
        if getattr(self, 'sequence', None) is not None:
            self.multi_frame = max(0, min(int(index), self.replay_count() - 1))
            self.frame_control.selected_index = self.multi_frame
            result = self.sequence['sequence_results'][self.multi_frame]
            pixels = self.sequence['input_images'][self.multi_frame]
            selected = self.panels[
                self.active_panel][0] if self.active_panel >= 0 else 'overlay'
            self.source_result = result
            self.image_source = (result, pixels)
            self.image_records = []
            overlay_image(result, pixels, records=self.image_records)
            self.panels = [('Input 1', pixels), *image_panels(result, [pixels])]
            if not any(name == 'overlay' for name, _ in self.panels):
                self.panels.insert(1, ('overlay', pixels))
            self.scalar_legends = {}
            source = field(result, 'prediction', result)
            for name, _ in self.panels:
                base, _, index = name.partition('-')
                value = field(source, base)
                if base not in ('depth', 'confidence', 'distance', 'angle',
                                'alpha', 'matte', 'mask') or value is None:
                    continue
                value = np.asarray(value)
                if index.isdigit() and value.ndim == 3:
                    value = value[int(index)]
                if value.size and np.isfinite(value).any():
                    self.scalar_legends[name] = scalar_legend(value, name)
            self.views.clear_items()
            for name, _ in self.panels:
                self.views.add_item(name)
            view = next((i for i, (name, _) in enumerate(self.panels)
                         if name == selected), 0)
            if self.view_list is not None:
                self.view_list.set_items([name for name, _ in self.panels])
            self.views.selected_index = view
            self.select_view('', view)
            self.refresh_image_overlay()
            probabilities = np.asarray(field(result, 'probabilities', ()))
            names = field(result, 'labels', ())
            for (label, bar), i in zip(self.classification_rows,
                                       np.argsort(probabilities)[-10:][::-1]):
                label.text = f'{names[i] if i < len(names) else i}  {probabilities[i]:.3f}'
                bar.value = float(probabilities[i])
            self.update_timeline()
            timestamps = self.sequence.get('timestamps', ())
            stamp = float(timestamps[self.multi_frame]) if len(
                timestamps) else self.multi_frame / self.replay_fps
            self.frame_time.text = f'Frame {self.multi_frame + 1} / {self.replay_count()} | {stamp:.2f} s'
            return
        self.multi_frame = max(
            0, min(int(index),
                   len(self.multi_view['depth']) - 1))
        index = self.multi_frame
        self.update_timeline()
        self.frame_control.selected_index = index
        self.update_frame_details()
        self.select_channel(self.multi_channel,
                            self.channel_control.selected_index)
        self.refresh()
        if self.follow_camera.checked:
            self.focus_camera()

    def select_channel(self, text, index):
        self.multi_channel = self.multi_channels[index]
        self.channel_control.selected_index = index
        if self.multi_channel == '3D scene':
            view = 0
        else:
            name = (f'Input {self.multi_frame + 1}' if self.multi_channel
                    == 'Input' else f'{self.multi_channel}-{self.multi_frame}')
            view = int(bool(self.geometries)) + next(
                i for i, (key, _) in enumerate(self.panels) if key == name)
        self.views.selected_index = view
        self.select_view('', view)

    def update_frame_details(self):
        i = self.multi_frame
        if getattr(self, 'sequence', None) is not None:
            timestamps = self.sequence.get('timestamps', ())
            stamp = float(
                timestamps[i]) if len(timestamps) else i / self.replay_fps
            self.frame_time.text = (
                f'Frame {i + 1} / {self.replay_count()} | {stamp:.2f} s')
            self.window.set_needs_layout()
            return
        pixels = next(
            (p for name, p in self.panels if name == f'Input {i + 1}'), None)
        # Keep the sidebar thumbnail compact at both desktop and laptop sizes.
        if pixels is not None:
            preview = Image.fromarray(pixels)
            preview.thumbnail((112, 112))
            self.input_preview.update_image(
                cv.geometry.Image(np.asarray(preview)))
        cameras = np.asarray(self.multi_view.get('cam2world', ()))
        extrinsics = np.asarray(self.multi_view.get('w2c', ()))
        intrinsics = np.asarray(self.multi_view.get('intrinsics', ()))
        h, w = self.multi_view['depth'].shape[1:]
        lines = [
            f"View {i + 1} | {self.multi_view['depth_kind']}",
            f'Output pixels: {w} x {h}',
            self.multi_view['coordinate_system'].replace('; ', ';\n')
        ]
        sizes = self.multi_view.get('valid_sizes', ())
        if len(sizes):
            vw, vh = sizes[i]
            lines.append(f'Unpadded content: {vw} x {vh}')
        if cameras.size:
            lines.append('XYZ: ' +
                         ', '.join(f'{v:.3g}' for v in cameras[i, :3, 3]))
            self.pose_info.text = '\n'.join(
                '  '.join(f'{v: .4g}' for v in row) for row in cameras[i])
        else:
            lines.append('Camera pose: not provided')
            self.pose_info.text = 'Not provided by this result.'
        self.extrinsic_info.text = '\n'.join(
            '  '.join(f'{v: .4g}' for v in row) for row in extrinsics[i]
        ) if extrinsics.size else 'Not provided by this result.'
        if intrinsics.size:
            fx, fy, cx, cy = intrinsics[i]
            lines.extend([
                f'fx / fy: {fx:.2f} / {fy:.2f}', f'cx / cy: {cx:.2f} / {cy:.2f}'
            ])
            matrix = ((fx, 0, cx), (0, fy, cy), (0, 0, 1))
            self.intrinsic_info.text = '\n'.join(
                '  '.join(f'{v: .4g}' for v in row) for row in matrix)
        else:
            lines.append('Intrinsics: not provided')
            self.intrinsic_info.text = 'Not provided by this result.'
            if cameras.size:
                lines.append('Frustum FOV is illustrative, not calibration.')
        self.camera_info.text = '\n'.join(lines)
        timestamps = np.asarray(self.multi_view.get('timestamps', ()))
        seconds = float(
            timestamps[i]) if timestamps.size else i / self.replay_fps
        source = np.asarray(self.multi_view.get('source_frame_indices', ()))
        label = f' | source {int(source[i]) + 1}' if source.size else ''
        self.frame_time.text = f'Frame {i + 1} / {len(self.multi_view["depth"])}{label} | {seconds:.2f} s'
        self.window.set_needs_layout()

    def multi_layer_visible(self, layer):
        kind, frame = layer['kind'], layer['view']
        current = self.multi_frame
        progressive = self.progressive.checked and (
            self.multi_view['architecture'] == 'pi4' or not self.replay_stopped)
        if kind in ('cloud', 'dynamic', 'dynamic_native'):
            if self.current_only.checked or not self.all_frames.checked:
                if frame != current:
                    return False
            elif progressive and frame > current:
                return False
            if kind == 'cloud':
                return self.motion_scope != 'current-only'
            if self.motion_scope == 'hidden':
                return False
            if kind == 'dynamic_native':
                return self.motion_scope == 'current-only' and frame == current
            return self.motion_scope != 'current-only' and (
                self.motion_scope == 'all' or frame == current)
        if kind == 'camera':
            return self.camera_visibility.checked and frame % max(
                1, self.camera_stride.int_value) == 0 and (
                    not progressive or frame <= current) and not (
                        self.follow_camera.checked and frame == current) and (
                            not self.current_only.checked or frame == current)
        if kind == 'axes':
            return self.axes_visibility.checked and (
                not progressive or
                frame <= current) and (not self.current_only.checked or
                                       frame == current)
        if kind == 'trajectory':
            return self.trajectory_visibility.checked and not self.current_only.checked and (
                not progressive or frame <= current)
        return False

    def set_cloud_color(self, text, index):
        self.cloud_color = text
        self.rebuild_multi_clouds(self.confidence_control.double_value)

    def set_point_budget(self, value):
        self.multi_view['max_points'] = max(1, int(value))
        self.point_budget.int_value = self.multi_view['max_points']
        self.rebuild_multi_clouds(self.confidence_control.double_value)

    def set_cloud_opacity(self, value):
        self.cloud_opacity = float(value)
        self.opacity_control.double_value = self.cloud_opacity
        self.refresh()

    def rebuild_multi_clouds(self, percentile):
        from cloudViewer.visualization import rendering
        if self.multi_view['architecture'] == 'pi4':
            self.multi_view['geometry_threshold'] = percentile
        geometries, layers = multi_view_geometries(
            self.multi_view, self.multi_view['max_points'], percentile,
            self.cloud_color)
        for i in range(len(self.geometries)):
            self.scene.scene.remove_geometry(str(i))
        self.geometries = geometries
        self.mesh_indices = []
        self.multi_view['layers'] = layers
        for i, geometry in enumerate(geometries):
            material = self.point_material
            if isinstance(geometry, cv.geometry.LineSet):
                material = rendering.MaterialRecord()
                material.shader = 'unlitLine'
                material.line_width = 2.5
            elif isinstance(geometry, cv.geometry.ccMesh):
                material = rendering.MaterialRecord()
                material.shader = 'defaultLit'
            self.scene.scene.add_geometry(str(i), geometry, material)
        widget = self.gui.Vert()
        widget.add_fixed(1)
        values = self.multi_view.get(self.cloud_color.lower())
        if values is not None and self.cloud_color in ('Depth', 'Confidence'):
            values = np.where(self.multi_view['display_valid'], values, np.nan)
            if np.isfinite(values).any():
                widget.add_child(
                    self.gui.ImageWidget(
                        cv.geometry.Image(
                            scalar_legend(values, self.cloud_color))))
        self.cloud_legend.set_widget(widget)
        self.refresh()
        self.window.set_needs_layout()

    def focus_camera(self):
        cameras = np.asarray(self.multi_view.get('cam2world', ()))
        if not cameras.size:
            return
        camera = cameras[self.multi_frame]
        self.select_channel('', 0)
        self.channel_control.selected_index = 0
        intrinsics = np.asarray(self.multi_view.get('intrinsics', ()))
        fov = np.rad2deg(2 * np.arctan(
            self.multi_view['height'] /
            (2 * intrinsics[self.multi_frame, 1]))) if intrinsics.size else 45
        self.scene.scene.camera.set_projection(
            float(fov),
            self.scene.frame.width / max(1, self.scene.frame.height), .001,
            10000, self.scene.scene.camera.FovType.Vertical)
        goal = camera.astype(np.float64)
        goal[:3, 1:3] *= -1
        self.follow_goal = goal
        self.follow_current = np.asarray(
            self.scene.scene.camera.get_model_matrix(), dtype=np.float64)
        self.follow_time = time.monotonic()
        self.follow_camera.checked = True
        self.refresh()

    def follow_tick(self):
        if self.follow_goal is None or not self.follow_camera.checked:
            return False
        # Keep the smoother in double precision, as the native studio does;
        # the renderer's float matrix loses small remaining rotations.
        current = self.follow_current
        dt = min(.1, max(.001, time.monotonic() - self.follow_time))
        self.follow_time = time.monotonic()
        goal = self.follow_goal
        eye = current[:3, 3] + (goal[:3, 3] -
                                current[:3, 3]) * (1 - np.exp(-8 * dt))
        # Fractional relative rotation follows the same 11/s exponential
        # angular decay as the C++ studio, including rotations near pi.
        rotation = goal[:3, :3] @ current[:3, :3].T
        axis = np.array([
            rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1]
        ])
        angle = np.arctan2(
            np.linalg.norm(axis) / 2, (np.trace(rotation) - 1) / 2)
        if angle > 1e-7:
            if np.linalg.norm(axis) < 1e-6 and angle > np.pi / 2:
                _, vectors = np.linalg.eigh((rotation + rotation.T) / 2)
                axis = vectors[:, -1]
            axis /= np.linalg.norm(axis)
            turn = cv.geometry.get_rotation_matrix_from_axis_angle(
                axis * angle * (1 - np.exp(-11 * dt)))
            current[:3, :3] = turn @ current[:3, :3]
        current[:3, 3] = eye
        if np.linalg.norm(eye - goal[:3, 3]) < 1e-6 and angle < 1e-6:
            current = goal
            self.follow_goal = None
        self.follow_current = current
        self.scene.look_at(current[:3, 3] - current[:3, 2], current[:3, 3],
                           current[:3, 1])
        self.scene.force_redraw()
        return True

    def update_camera_glyphs(self):
        """Match Pi4 CameraLayer's live depth scale and near-camera clipping."""
        if self.multi_view['architecture'] != 'pi4':
            return False
        model = np.asarray(self.scene.scene.camera.get_model_matrix())
        eye, direction = model[:3, 3], -model[:3, 2]
        pivot = np.asarray(self.scene.center_of_rotation)
        near = max(1e-6, np.linalg.norm(eye - pivot) * 1e-5) * 10
        changed = False
        for index, layer in enumerate(self.multi_view['layers']):
            if layer['kind'] != 'camera':
                continue
            name = str(index)
            position = self.multi_view['cam2world'][layer['view'], :3, 3]
            depth = float((position - eye) @ direction)
            visible = depth > near and self.multi_layer_visible(layer)
            if self.scene.scene.geometry_is_visible(name) != visible:
                self.scene.scene.show_geometry(name, visible)
                changed = True
            if depth > near:
                scale = min(.025, depth * .008) / layer['half_height']
                transform = np.eye(4)
                transform[:3, :3] *= scale
                transform[:3, 3] = position * (1 - scale)
                if not np.allclose(
                        self.scene.scene.get_geometry_transform(name),
                        transform,
                        rtol=0,
                        atol=1e-6):
                    self.scene.scene.set_geometry_transform(name, transform)
                    changed = True
        if changed:
            self.scene.force_redraw()
        return changed

    def checkbox(self, parent, text, checked, callback):
        control = self.gui.Checkbox(text)
        control.checked = checked
        control.set_on_checked(callback)
        if parent is not None:
            parent.add_child(control)
        return control

    def layout(self, context):
        gui = self.gui
        rect = self.window.content_rect
        em = self.window.theme.font_size
        width = min(23 * em, max(17 * em, int(rect.width * 0.36)),
                    max(0, rect.width - 10 * em))
        visible_chrome = getattr(self, 'chrome_visible', True)
        width = width if visible_chrome else 0
        bottom = 2 * em if visible_chrome else 0
        self.footer.frame = gui.Rect(rect.x,
                                     rect.get_bottom() - bottom, rect.width,
                                     bottom)
        self.scene.frame = gui.Rect(rect.x, rect.y, rect.width - width,
                                    rect.height - bottom)
        self.picture.frame = self.scene.frame
        self.sidebar_frame.frame = gui.Rect(rect.get_right() - width, rect.y,
                                            width, rect.height - bottom)

    def select_view(self, text, index):
        gui = self.gui
        self.active_panel = index - bool(self.geometries)
        if self.view_list is not None:
            self.view_list.selected_index = index
        in_3d = self.active_panel < 0
        is_overlay = not in_3d and self.panels[
            self.active_panel][0] == 'overlay'
        self.scene.visible = in_3d
        self.picture.visible = not in_3d
        self.navigation.selected_index = 0 if in_3d else 1
        self.mouse_hint.text = 'Drag: orbit / pan' if in_3d else 'Drag: pan'
        # Keep controls owned by their stack when hidden. WidgetProxy replaces
        # and destroys its previous child, invalidating Python widget handles.
        self.geometry_section.selected_index = int(in_3d or
                                                   self.multi_view is not None)
        self.image_section.selected_index = int(is_overlay and
                                                self.image_source is not None)
        empty = gui.Vert()
        empty.add_fixed(1)
        self.panel_legend.set_widget(empty)
        if in_3d:
            self.refresh()
        else:
            self.zoom = 1
            self.pan = [0.5, 0.5]
            self.zoom_control.double_value = 1
            self.update_image()
            legend = self.scalar_legends.get(self.panels[self.active_panel][0])
            if legend is not None:
                self.panel_legend.set_widget(
                    gui.ImageWidget(cv.geometry.Image(legend)))
        self.window.set_needs_layout()

    def select_list_view(self, text, double_click):
        index = self.view_list.selected_index
        if index >= 0:
            self.views.selected_index = index
            self.select_view(text, index)

    def update_image(self):
        if self.active_panel < 0:
            return
        name, pixels = self.panels[self.active_panel]
        height, width = pixels.shape[:2]
        crop_w, crop_h = max(1, round(width / self.zoom)), max(
            1, round(height / self.zoom))
        x = round((width - crop_w) * self.pan[0])
        y = round((height - crop_h) * self.pan[1])
        self.picture.update_image(
            cv.geometry.Image(
                np.ascontiguousarray(pixels[y:y + crop_h, x:x + crop_w])))
        self.status.text = f'{name}: {width} x {height}   Zoom {self.zoom:.1f}x'

    def set_zoom(self, value):
        self.zoom = value
        self.update_image()

    def set_image_threshold(self, value):
        self.image_threshold = value
        self.refresh_image_overlay()

    def set_image_class(self, name, checked):
        if checked:
            self.hidden_image_classes.discard(name)
        else:
            self.hidden_image_classes.add(name)
        self.refresh_image_overlay()

    def refresh_image_overlay(self, checked=None):
        result, pixels = self.image_source
        for index, (name, _) in enumerate(self.panels):
            if name == 'overlay':
                panel = overlay_image(result,
                                      pixels,
                                      threshold=self.image_threshold,
                                      hidden_labels=self.hidden_image_classes,
                                      show_boxes=self.image_boxes.checked,
                                      show_labels=self.image_labels.checked,
                                      show_masks=self.image_masks.checked)
                self.panels[index] = (name, self.mark_prompt_overlay(panel))
        if self.image_records:
            self.visible_image_records = [
                r for r in self.image_records
                if r['label'] not in self.hidden_image_classes and
                (r['score'] is None or r['score'] >= self.image_threshold)
            ]
            self.image_detections.set_items([
                r['label'] +
                (f"  {r['score']:.3f}" if r['score'] is not None else '')
                for r in self.visible_image_records
            ])
            self.image_detail.text = 'Select a detection for details.'
            self.window.set_needs_layout()
        if hasattr(self, 'active_panel'):
            self.update_image()

    def select_image_detection(self, text, double_click):
        index = self.image_detections.selected_index
        if not 0 <= index < len(self.visible_image_records):
            return
        record = self.visible_image_records[index]
        self.image_detail.text = '\n'.join(textwrap.wrap(
            record['label'], 38)) + (f"\nConfidence: {record['score']:.3f}"
                                     if record['score'] is not None else '')
        self.window.set_needs_layout()
        if not double_click:
            return
        points = record['points'].reshape(-1, 2)
        h, w = self.image_source[1].shape[:2]
        self.zoom = 3
        self.zoom_control.double_value = self.zoom
        center = points.mean(axis=0) / [w, h]
        self.pan = np.clip((center - .5 / self.zoom) / (1 - 1 / self.zoom), 0,
                           1)
        self.update_image()

    def first_camera(self):
        self.select_frame('', 0)
        self.focus_camera()

    def setup_interactive_prompt(self):
        gui = self.gui
        controller = self.interactive_prompt
        self.prompt_positive = list(controller.get('positive_points', []))
        self.prompt_negative = list(controller.get('negative_points', []))
        self.prompt_boxes = list(controller.get('boxes', []))
        self.prompt_negative_boxes = list(controller.get('negative_boxes', []))
        self.panels = [
            (name,
             self.mark_prompt_overlay(panel) if name == 'overlay' else panel)
            for name, panel in self.panels
        ]
        self.prompt_mode = True
        section = gui.CollapsableVert('Interactive Prompt', 6)
        mode = gui.Combobox()
        modes = ('Points / Box', 'Text', 'Exemplar',
                 'Pan & Zoom') if 'configure' in controller else ('Prompt',
                                                                  'Pan & Zoom')
        for name in modes:
            mode.add_item(name)
        self.prompt_kind = 'Text' if controller.get('text') else modes[0]
        self.prompt_mode_control = mode
        mode.selected_index = modes.index(self.prompt_kind)
        mode.set_on_selection_changed(self.change_prompt_mode)
        section.add_child(gui.Label('Mode'))
        section.add_child(mode)
        if 'configure' in controller:
            self.prompt_text = gui.TextEdit()
            self.prompt_text.text_value = controller.get('text', '')
            section.add_child(gui.Label('Text / exemplar concept'))
            section.add_child(self.prompt_text)
            apply = gui.Button('Apply prompt')
            apply.set_on_clicked(self.run_prompt)
            section.add_child(apply)
            section.add_child(gui.Label('NMS threshold'))
            self.prompt_nms = gui.Slider(gui.Slider.DOUBLE)
            self.prompt_nms.set_limits(0, 1)
            self.prompt_nms.double_value = controller.get('nms_threshold', .7)
            self.prompt_nms.set_on_value_changed(
                lambda value: self.run_prompt())
            section.add_child(self.prompt_nms)
        self.prompt_multimask = gui.Checkbox('Multimask')
        self.prompt_multimask.checked = controller.get('multimask', False)
        self.prompt_multimask.set_on_checked(lambda value: self.run_prompt())
        section.add_child(self.prompt_multimask)
        section.add_child(gui.Label('Score threshold'))
        self.prompt_score = gui.Slider(gui.Slider.DOUBLE)
        self.prompt_score.set_limits(0, 1)
        self.prompt_score.double_value = controller.get('score_threshold', .5)
        self.prompt_score.set_on_value_changed(lambda value: self.run_prompt())
        section.add_child(self.prompt_score)
        for title, callback in (('Run AMG', self.run_amg),
                                ('Clear prompts', self.clear_prompts)):
            button = gui.Button(title)
            button.set_on_clicked(callback)
            section.add_child(button)
        self.prompt_summary = gui.Label('')
        section.add_child(self.prompt_summary)
        self.update_prompt_summary()
        self.sidebar.add_child(section)

    def update_prompt_summary(self):
        self.prompt_summary.text = (
            f'+pts {len(self.prompt_positive)} / '
            f'-pts {len(self.prompt_negative)} / '
            f'boxes +{len(self.prompt_boxes)} / -{len(self.prompt_negative_boxes)}'
        )

    def mark_prompt_overlay(self, pixels):
        """Keep prompt feedback in panel pixels, including saved previews."""
        if getattr(self, 'interactive_prompt', None) is None:
            return pixels
        from PIL import Image, ImageDraw
        marked = Image.fromarray(pixels.copy())
        draw = ImageDraw.Draw(marked)
        for points, color in ((self.prompt_positive, '#00ff00'),
                              (self.prompt_negative, '#ff0000')):
            for x, y in points:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        for boxes, color in ((self.prompt_boxes, '#00ffff'),
                             (self.prompt_negative_boxes, '#ff0000')):
            for box in boxes:
                draw.rectangle(box, outline=color, width=2)
        return np.asarray(marked)

    def prompt_pixel(self, x, y):
        """Invert the centered ASPECT image and the current integer crop."""
        pixels = self.panels[self.active_panel][1]
        height, width = pixels.shape[:2]
        cw, ch = max(1,
                     round(width / self.zoom)), max(1,
                                                    round(height / self.zoom))
        frame = self.picture.frame
        if frame.width <= 0 or frame.height <= 0:
            return None
        scale = min(frame.width / cw, frame.height / ch)
        left = frame.x + (frame.width - cw * scale) / 2
        top = frame.y + (frame.height - ch * scale) / 2
        if not (left <= x < left + cw * scale and top <= y < top + ch * scale):
            return None
        return [
            float((x - left) / scale + round((width - cw) * self.pan[0])),
            float((y - top) / scale + round((height - ch) * self.pan[1]))
        ]

    def refresh_prompt_result(self, result):
        pixels = self.interactive_prompt['image']
        selected = self.panels[self.active_panel][0]
        self.source_result = result
        self.image_source = (result, pixels)
        self.panels = [(name, panel)
                       for name, panel in self.panels
                       if name != 'overlay' and not name.startswith('mask-')]
        self.panels.extend((name, panel)
                           for name, panel in image_panels(result, [pixels])
                           if name != 'overlay' and name.startswith('mask-'))
        self.panels.append(
            ('overlay', self.mark_prompt_overlay(overlay_image(result,
                                                               pixels))))
        self.views.clear_items()
        for name, _ in self.panels:
            self.views.add_item(name)
        if self.view_list is not None:
            self.view_list.set_items([name for name, _ in self.panels])
        self.active_panel = next(
            (i for i, (name, _) in enumerate(self.panels) if name == selected),
            len(self.panels) - 1)
        self.views.selected_index = self.active_panel
        if self.view_list is not None:
            self.view_list.selected_index = self.active_panel
        self.update_image()

    def change_prompt_mode(self, text, index):
        self.prompt_kind = text
        self.prompt_mode = text != 'Pan & Zoom'
        if text in ('Text', 'Exemplar'):
            self.prompt_positive.clear()
            self.prompt_negative.clear()
        if text != 'Exemplar':
            self.prompt_negative_boxes.clear()
        if text == 'Text':
            self.prompt_boxes.clear()
        if self.prompt_mode:
            self.run_prompt()

    def run_prompt(self):
        configure = self.interactive_prompt.get('configure')
        if configure is not None:
            configure(self.prompt_kind, self.prompt_text.text_value,
                      self.prompt_nms.double_value, self.prompt_negative_boxes)
        self.update_prompt_summary()
        result = self.interactive_prompt['segment'](
            self.prompt_positive, self.prompt_negative, self.prompt_boxes,
            self.prompt_multimask.checked, self.prompt_score.double_value)
        self.refresh_prompt_result(result)

    def clear_prompts(self):
        self.prompt_positive.clear()
        self.prompt_negative.clear()
        self.prompt_boxes.clear()
        self.prompt_negative_boxes.clear()
        self.run_prompt()

    def run_amg(self):
        self.refresh_prompt_result(self.interactive_prompt['amg']())

    def image_mouse(self, event):
        gui = self.gui
        if getattr(self, 'interactive_prompt',
                   None) is not None and self.active_panel >= 0:
            kind = gui.MouseEvent.Type
            if event.type == kind.BUTTON_DOWN and (
                    self.prompt_mode or
                    event.is_modifier_down(gui.KeyModifier.SHIFT)) and (
                        event.is_button_down(gui.MouseButton.LEFT) or
                        event.is_button_down(gui.MouseButton.RIGHT)):
                pixel = self.prompt_pixel(event.x, event.y)
                if pixel is not None:
                    self.prompt_drag = (event.x, event.y, pixel,
                                        event.is_button_down(
                                            gui.MouseButton.RIGHT))
                return gui.Widget.EventCallbackResult.HANDLED
            if hasattr(self, 'prompt_drag'):
                if event.type == kind.BUTTON_UP:
                    x, y, start, negative = self.prompt_drag
                    del self.prompt_drag
                    end = self.prompt_pixel(event.x, event.y)
                    if end is not None:
                        if getattr(self, 'prompt_kind', '') == 'Text':
                            self.change_prompt_mode('Points / Box', 0)
                            self.prompt_mode_control.selected_index = 0
                        exemplar = getattr(self, 'prompt_kind',
                                           '') == 'Exemplar'
                        if (not negative or exemplar) and np.hypot(
                                event.x - x, event.y - y) >= 4:
                            if not exemplar and 'configure' in self.interactive_prompt:
                                self.prompt_boxes.clear()
                            target = self.prompt_negative_boxes if negative else self.prompt_boxes
                            target.append([
                                min(start[0], end[0]),
                                min(start[1], end[1]),
                                max(start[0], end[0]),
                                max(start[1], end[1])
                            ])
                        elif not exemplar:
                            (self.prompt_negative if negative else
                             self.prompt_positive).append(start)
                        self.run_prompt()
                    return gui.Widget.EventCallbackResult.HANDLED
                if event.type == kind.DRAG:
                    return gui.Widget.EventCallbackResult.HANDLED
        if event.type == gui.MouseEvent.Type.WHEEL:
            self.zoom = float(np.clip(self.zoom * (1.2**event.wheel_dy), 1, 8))
            self.zoom_control.double_value = self.zoom
            self.update_image()
        elif event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            self.drag = (event.x, event.y)
        elif event.type == gui.MouseEvent.Type.DRAG and hasattr(self, 'drag'):
            self.pan = [
                float(np.clip(p - (v - old) / max(1, span), 0, 1))
                for p, v, old, span in zip(self.pan, (
                    event.x, event.y), self.drag, (self.picture.frame.width,
                                                   self.picture.frame.height))
            ]
            self.drag = (event.x, event.y)
            self.update_image()
        return gui.Widget.EventCallbackResult.HANDLED

    def reset_view(self):
        if hasattr(self, 'follow_camera'):
            self.follow_camera.checked = False
            self.follow_goal = None
        if self.bounds is not None:
            bounds = self.bounds
            if self.annotations:
                visible = [
                    a for a in self.annotations
                    if a['score'] >= self.threshold and
                    a['label'] in self.enabled_classes
                ]
                visible = visible or self.annotations
                centers = np.array([a['center'] for a in visible])
                sizes = np.array([a['size'] for a in visible])
                bounds = cv.geometry.ccBBox((centers - sizes).min(axis=0),
                                            (centers + sizes).max(axis=0))
            self.scene.setup_camera(60, bounds, bounds.get_center())
            center = bounds.get_center()
            front = np.asarray(self.view_options['front'], dtype=float)
            front /= np.linalg.norm(front)
            up = np.asarray(self.view_options['up'], dtype=float)
            right = np.cross(up, front)
            right /= np.linalg.norm(right)
            up = np.cross(front, right)
            corners = (np.indices(
                (2, 2, 2)).reshape(3, -1).T - 0.5) * bounds.get_extent()
            rect = self.window.content_rect
            aspect = (rect.width - min(
                23 * self.window.theme.font_size, rect.width * 0.36)) / max(
                    1, rect.height - 2 * self.window.theme.font_size)
            half_height = np.tan(np.deg2rad(30))
            distance = max(
                1,
                float(
                    np.max(corners @ front + np.maximum(
                        np.abs(corners @ right) / (half_height * aspect),
                        np.abs(corners @ up) / half_height))) * 1.1)
            self.scene.look_at(center, center + front * distance, up)
        self.zoom = 1
        self.zoom_control.double_value = 1
        self.pan = [0.5, 0.5]
        self.update_image()

    def set_point_size(self, value):
        self.point_material.point_size = value
        self.point_size_control.double_value = value
        if hasattr(self, 'standard_settings'):
            self.standard_settings.settings.material.point_size = value
            self.standard_settings._point_size.double_value = value
        for i in range(len(self.geometries)):
            if isinstance(self.geometries[i], cv.geometry.ccPointCloud):
                self.scene.scene.modify_geometry_material(
                    str(i), self.point_material)
        if self.multi_view is not None:
            self.refresh()

    def select_geometry_group(self, name, index):
        self.active_group = name
        self.refresh()

    def set_threshold(self, value):
        self.threshold = value
        self.refresh()

    def set_class(self, name, checked):
        if checked:
            self.enabled_classes.add(name)
        else:
            self.enabled_classes.discard(name)
        self.refresh()

    def refresh(self, checked=None):
        if getattr(self, 'selected', None) is not None:
            self.highlight_detection(self.selected, False)
        for label in self.labels:
            self.scene.remove_3d_label(label)
        self.labels.clear()
        for i in range(len(self.geometries)):
            if i not in self.box_indices:
                enabled = not self.geometry_groups or i in self.geometry_groups[
                    self.active_group]
                if self.multi_view is not None:
                    layer = self.multi_view['layers'][i]
                    enabled = self.multi_layer_visible(layer)
                    if layer['kind'] in ('cloud', 'dynamic', 'dynamic_native'):
                        from cloudViewer.visualization import rendering
                        material = rendering.MaterialRecord()
                        material.shader = 'defaultUnlitTransparency' if self.cloud_opacity < 1 else 'defaultUnlit'
                        material.base_color = [1, 1, 1, self.cloud_opacity]
                        highlight = self.highlight_current.checked and layer[
                            'view'] == self.multi_frame
                        material.point_size = self.point_material.point_size * (
                            1.6 if highlight else 1)
                        self.scene.scene.modify_geometry_material(
                            str(i), material)
                    elif layer['kind'] == 'camera' and self.multi_view[
                            'architecture'] == 'pi4':
                        from cloudViewer.visualization import rendering
                        material = rendering.MaterialRecord()
                        material.shader = 'unlitLine'
                        material.line_width = 2.5
                        fraction = layer['view'] / max(
                            1,
                            len(self.multi_view['cam2world']) - 1)
                        color = np.asarray(
                            colorsys.hls_to_rgb(.76 - .3 * fraction, .58, .65))
                        emphasis = .85 if layer[
                            'view'] == self.multi_frame else .4
                        material.base_color = [
                            *np.minimum(1, color * emphasis / .65), 1
                        ]
                        self.scene.scene.modify_geometry_material(
                            str(i), material)
                self.scene.scene.show_geometry(
                    str(i), enabled and
                    (self.show_points.checked or
                     (self.multi_view is not None and
                      self.multi_view['layers'][i]['kind'] not in
                      ('cloud', 'dynamic', 'dynamic_native'))))
        for i in self.mesh_indices:
            visible = self.show_points.checked and self.active_panel < 0
            if self.geometry_groups:
                visible &= i in self.geometry_groups[self.active_group]
            self.scene.scene.show_geometry(
                str(i), visible and
                self.mesh_mode not in ('Wireframe', 'Vertices'))
            for name in self.mesh_extras.get(i, ()):
                self.scene.scene.show_geometry(
                    name, visible and
                    ((name.endswith('wire') and
                      self.mesh_mode in ('Surface + wire', 'Wireframe')) or
                     (name.endswith('vertices') and
                      self.mesh_mode == 'Vertices')))
        self.visible_annotations = []
        if self.multi_view is not None:
            self.update_camera_glyphs()
            self.refresh_tracks()
        for a in self.annotations:
            visible = a['label'] in self.enabled_classes and a[
                'score'] >= self.threshold
            self.scene.scene.show_geometry(str(a['geometry']), visible and
                                           self.show_boxes.checked)
            if visible:
                self.visible_annotations.append(a)
                if self.show_labels.checked:
                    label = self.scene.add_3d_label(
                        a['position'],
                        f"#{a['index']} {a['label']} {a['score']:.2f}")
                    label.color = self.gui.Color(*a['color'])
                    self.labels.append(label)
        if self.annotations:
            self.detections.set_items([
                f"#{a['index']}  {a['label']}  {a['score']:.3f}"
                for a in self.visible_annotations
            ])
            self.status.text = f'{len(self.visible_annotations)} / {len(self.annotations)} detections  |  score >= {self.threshold:.2f}'
            self.selected = None
            self.detail.text = 'Select a detection for its position and size.'
        elif getattr(self, 'active_panel', -1) < 0:
            self.status.text = (self.active_group or
                                f'{len(self.geometries)} geometries')
            if self.multi_view is not None:
                count = sum(
                    layer.get('count', 0)
                    for layer in self.multi_view['layers']
                    if self.show_points.checked and
                    self.multi_layer_visible(layer))
                frames = len(self.multi_view.get('cam2world', ()))
            timestamps = np.asarray(self.multi_view.get('timestamps', ()))
            stamp = (float(timestamps[min(self.multi_frame,
                                          len(timestamps) - 1)])
                     if timestamps.size else float('nan'))
            self.status.text = (
                f'{count:,} visible points | {frames} frames loaded | '
                f'{stamp:.3f} s | {self.multi_view["architecture"]}')
        self.scene.force_redraw()

    def select_detection(self, text, double_click):
        index = self.detections.selected_index
        if not 0 <= index < len(self.visible_annotations):
            return
        if self.selected is not None:
            self.highlight_detection(self.selected, False)
        self.selected = self.visible_annotations[index]
        a = self.selected
        self.highlight_detection(a, True)
        xyz = ', '.join(f'{v:.2f}' for v in a['center'])
        size = ', '.join(f'{v:.2f}' for v in a['size'])
        self.detail.text = f"{a['label']}  {a['score']:.3f}\nXYZ: {xyz}\nSize: {size}\nHeading: {a['heading']:.2f} rad"
        self.window.set_needs_layout()
        if double_click:
            self.focus_detection()

    def highlight_detection(self, annotation, selected):
        from cloudViewer.visualization import rendering
        material = rendering.MaterialRecord()
        material.shader = 'unlitLine'
        material.line_width = 5 if selected else 2.5
        self.scene.scene.modify_geometry_material(str(annotation['geometry']),
                                                  material)

    def focus_detection(self):
        if self.selected is not None:
            a = self.selected
            center = np.asarray(a['center'])
            self.scene.center_of_rotation = center
            self.scene.look_at(
                center, center + np.array([1, -1, 0.7]) * max(a['size']) * 2,
                [0, 0, 1])

    def run(self):
        self.app.run()


def show_result(result,
                images=(),
                title="AICore",
                max_points=200000,
                *,
                output_dir=None,
                viewer_state=None,
                opacity_threshold=0.05):
    """Open wheel viewers, or save PNG panels and bounded PLY previews."""
    directory = Path(output_dir) if output_dir is not None else None
    sequence = result if field(result, 'sequence_results') is not None else None
    if sequence is not None:
        if directory is not None:
            for index, item in enumerate(sequence['sequence_results']):
                show_result(item, [sequence['input_images'][index]],
                            title,
                            max_points,
                            output_dir=directory / str(index))
            return
        images = [sequence['input_images'][0]]
        result = sequence['sequence_results'][0]
    if isinstance(result, (list, tuple)) and result and field(
            result[0], 'architecture') == 'lingbot':
        result = multi_view_data(result, images)
    if isinstance(result, (list, tuple)):
        for index, item in enumerate(result):
            show_result(item,
                        images[index:index + 1],
                        f'{title} / {index + 1}',
                        max_points,
                        output_dir=directory /
                        str(index) if directory else None,
                        opacity_threshold=opacity_threshold)
        return
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    print(f"{title}\n{result_summary(result)}", flush=True)
    if not len(images) and np.asarray(field(result, 'rgb', ())).size:
        images = list(field(result, 'rgb'))
    panels = []
    for index, pixels in enumerate(images):
        image = cv.geometry.Image(np.ascontiguousarray(pixels))
        if directory is None:
            panels.append((f"Input {index + 1}", np.asarray(image)))
        elif not cv.io.write_image(str(directory / f"input-{index}.png"),
                                   image):
            raise RuntimeError("Cannot save input image preview")
    panel_images = images
    view_options = dict(front=[0.3, -1, 0.8], up=[0, 0, 1])
    if hasattr(result, "estimate_poses"):
        # Gaussian predictions have depth maps, not an image overlay.
        panel_images = ()
        cameras, focal = result.estimate_poses(
            opacity_threshold=opacity_threshold)
        # Reconstruction cameras use image coordinates: Y down, Z forward.
        view_options = dict(front=-cameras[0, :3, 2], up=-cameras[0, :3, 1])
        values = result.values
        # Gaussian centers need not project to their source pixel. Project all
        # visible centers and keep the nearest positive camera-space depth.
        height, width = values.shape[1:3]
        centers = values[..., :3][values[..., 15] > opacity_threshold]
        centers = centers[np.isfinite(centers).all(axis=1)]
        depth = np.full((len(cameras), height, width), np.inf)
        for plane, camera in zip(depth, cameras):
            points = (centers - camera[:3, 3]) @ camera[:3, :3]
            points = points[points[:, 2] > 0]
            pixels = points[:, :2] * (focal / points[:, 2:3])
            pixels += [width / 2, height / 2]
            inside = ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
            pixels = pixels[inside].astype(np.int64)
            np.minimum.at(plane, (pixels[:, 1], pixels[:, 0]), points[inside,
                                                                      2])
        result = dict(values=values,
                      focal=focal,
                      depth=np.where(np.isfinite(depth), depth, np.nan),
                      timings=result.timings)
    if field(result, 'architecture') in ('vggt_omega', 'vggt', 'pi3', 'pi3x',
                                         'pi4', 'mapanything', 'dust3r',
                                         'lingbot', 'depth') and field(
                                             result, 'world_points') is None:
        result = multi_view_data(result, images)
    multi_view = result if field(result, 'world_points') is not None else None
    legends = []
    annotations = []
    mesh_materials = {} if directory is None else None
    if multi_view is not None:
        geometries, multi_view['layers'] = multi_view_geometries(
            multi_view, max_points)
        multi_view['max_points'] = max_points
        panel_images = ()
        cameras = np.asarray(multi_view.get('cam2world', ()))
        if cameras.size:
            view_options = dict(front=-cameras[0, :3, 2], up=-cameras[0, :3, 1])
    elif sequence is not None:
        geometries = []
    else:
        geometries = result_geometries(result,
                                       images,
                                       max_points,
                                       legends=legends,
                                       box_annotations=annotations,
                                       mesh_materials=mesh_materials,
                                       opacity_threshold=opacity_threshold)
    if annotations:
        # LiDAR boxes are in metres, not image pixels. Camera views remain raw
        # until a calibrated projection is explicitly provided.
        panel_images = ()
    geometry_groups = {}
    panel_sources = [('', result, panel_images)]
    for name in ("prediction", "tto"):
        child = field(result, name)
        if child is not None:
            start = len(geometries)
            child_materials = {} if mesh_materials is not None else None
            geometries.extend(
                result_geometries(child,
                                  images,
                                  max_points,
                                  legends=legends,
                                  mesh_materials=child_materials,
                                  opacity_threshold=opacity_threshold))
            if child_materials is not None:
                mesh_materials.update({
                    start + i: m for i, m in child_materials.items()
                })
            geometry_groups[name] = range(start, len(geometries))
            panel_sources.append((name + ': ', child, ()))
    if directory is not None:
        for index, geometry in enumerate(geometries):
            if isinstance(geometry, cv.geometry.ccMesh):
                write = cv.io.write_triangle_mesh
            elif isinstance(geometry, cv.geometry.ccPointCloud):
                write = cv.io.write_point_cloud
            else:
                write = cv.io.write_line_set
            path = directory / f"geometry-{index}.ply"
            if not write(str(path), geometry):
                raise RuntimeError(f"Cannot save geometry preview: {path}")
    for prefix, source, source_images in panel_sources:
        for key, panel in image_panels(source, source_images):
            name = prefix + key
            image = cv.geometry.Image(np.ascontiguousarray(panel))
            if directory is None:
                panels.append((name, panel))
            else:
                path = directory / f"{name.replace(': ', '-')}.png"
                if not cv.io.write_image(str(path), image):
                    raise RuntimeError(f"Cannot save image panel: {path}")
            base, _, index = key.partition('-')
            value = field(source, base)
            if base == 'mask' and index.isdigit():
                masks = field(source, 'masks', ())
                if int(index) < len(masks):
                    value = field(masks[int(index)], 'alpha', masks[int(index)])
            if multi_view is not None and index.isdigit():
                i = int(index)
                if base.startswith(('World ', 'Reference ', 'Local ', 'Ray ')):
                    key = 'world_points' if base.startswith(
                        ('World ', 'Reference ')) else 'local_points'
                    value = np.asarray(multi_view[key])[i, ...,
                                                        'XYZ'.index(base[-1])]
                elif value is not None and np.asarray(value).ndim == 3:
                    value = np.asarray(value)[i]
                if value is not None:
                    value = np.where(multi_view['display_valid'][i], value,
                                     np.nan)
                if value is not None and np.isfinite(value).any():
                    label = multi_view['depth_kind'] if base == 'depth' else base
                    legends.append((name, scalar_legend(value, label)))
                continue
            if base in ('depth', 'confidence', 'distance', 'angle', 'alpha',
                        'matte', 'mask') and value is not None:
                value = np.asarray(value)
                if index.isdigit() and value.ndim == 3:
                    value = value[int(index)]
                if np.isfinite(value).any():
                    units = ' (m)' if base == 'depth' and field(
                        source, 'metric', False) else ''
                    legends.append((name, scalar_legend(value, name + units)))
    if sequence is not None and not any(name == 'overlay'
                                        for name, _ in panels):
        panels.insert(1, ('overlay', images[0]))
    if directory is not None:
        for name, panel in legends:
            path = directory / f"{name.replace(': ', '-')}-legend.png"
            if not cv.io.write_image(str(path), cv.geometry.Image(panel)):
                raise RuntimeError(f"Cannot save color legend: {path}")
    if directory is None and (geometries or panels):
        viewer = ResultWindow(
            title,
            geometries,
            panels,
            annotations,
            legends,
            view_options,
            geometry_groups=geometry_groups,
            multi_view=multi_view,
            mesh_materials=mesh_materials,
            source_result=result,
            sequence=sequence,
            image_result=(result,
                          panel_images[0]) if len(panel_images) else None)
        if sequence is not None:
            viewer.select_frame('', 0)
        if viewer_state:
            viewer.restore_settings(viewer_state)
        viewer.run()


def show_results(rows, max_points=200000, *, output_dir=None):
    """Read each successful saved result once; never download or rerun a model."""
    for index, row in enumerate(rows):
        if row["status"] != "ok":
            continue
        metadata = next(
            (Path(p) for p in row["outputs"] if Path(p).name == "result.json"),
            None)
        if metadata is None:
            raise ValueError("The result has no result.json output")
        archive = next(
            (Path(p) for p in row["outputs"] if Path(p).suffix == ".npz"), None)
        arrays = np.load(archive, allow_pickle=False) if archive else None
        try:

            def decode(value):
                if isinstance(value, dict) and "npz_key" in value:
                    if arrays is None:
                        raise ValueError("Missing result array archive")
                    array = arrays[value["npz_key"]]
                    if list(array.shape) != value["shape"] or str(
                            array.dtype) != value["dtype"]:
                        raise ValueError(
                            "Result array metadata does not match its archive")
                    return array
                if isinstance(value, dict):
                    return {key: decode(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [decode(item) for item in value]
                return value

            result = decode(json.loads(metadata.read_text(encoding="utf-8")))
            recipe = next((r for r in cv.aicore.example_catalog()
                           if r['id'] == row.get('recipe')), None)
            destination = Path(output_dir) / str(
                index) if output_dir is not None else None
            settings_path = metadata.parent / 'viewer.json'
            settings = json.loads(settings_path.read_text(
                encoding='utf-8')) if settings_path.is_file() else None
            viewer_options = {'viewer_state': settings} if settings else {}
            if recipe is not None and row.get('input_paths'):
                show_recipe(recipe,
                            result,
                            row['input_paths'],
                            max_points=max_points,
                            **viewer_options,
                            output_dir=destination)
                continue
            images = []
            for path in row.get("input_paths", ()):
                if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg",
                                                 ".bmp", ".tif", ".tiff",
                                                 ".webp"):
                    with Image.open(path) as image:
                        images.append(np.asarray(image.convert("RGB")))
            if output_dir is None:
                show_result(result, images, row.get("recipe", "AICore"),
                            max_points, **viewer_options)
            else:
                show_result(result,
                            images,
                            row.get("recipe", "AICore"),
                            max_points,
                            output_dir=Path(output_dir) / str(index))
        finally:
            if arrays is not None:
                arrays.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reports",
        nargs="+",
        help="Saved report.json, result.json or exported reconstruction folders"
    )
    parser.add_argument("--max-points",
                        type=int,
                        default=200000,
                        help="Point display limit; saved results are unchanged")
    parser.add_argument('--source-video',
                        help='Local source for a relocated SAM archive')
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Save PNG panels and PLY previews without opening windows")
    args = parser.parse_args(argv)
    if args.max_points <= 0:
        parser.error("--max-points must be positive")
    with contextlib.ExitStack() as stack:
        for index, path in enumerate(args.reports):
            path = Path(path)
            manifest = path / 'manifest.json' if path.is_dir() else path
            if manifest.name == 'manifest.json' and manifest.is_file():
                data = load_sam3_archive(manifest, args.source_video)
                show_result(data,
                            data['input_images'],
                            path.stem,
                            max_points=args.max_points,
                            output_dir=args.output_dir /
                            str(index) if args.output_dir is not None else None)
                continue
            if path.suffix.lower() == '.zip':
                with zipfile.ZipFile(path) as archive:
                    try:
                        pi4_scene = json.loads(archive.read('scene.json'))
                    except (KeyError, json.JSONDecodeError):
                        pi4_scene = None
                if pi4_scene and pi4_scene.get('format') == 'pi4_scene_v1':
                    data = load_pi4_scene_zip(path)
                    show_result(
                        data,
                        data['input_images'],
                        path.stem,
                        max_points=args.max_points,
                        output_dir=args.output_dir /
                        str(index) if args.output_dir is not None else None)
                    continue
                directory = Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(prefix='aicore-view-')))
                with zipfile.ZipFile(path) as archive:
                    archive.extractall(directory)
                path = directory / 'reconstruction'
            if path.is_dir():
                path = path / 'result.json'
            if path.name == 'result.json':
                rows = dict(
                    status='ok',
                    outputs=[str(path),
                             str(path.with_name('arrays.npz'))])
            else:
                rows = json.loads(path.read_text(encoding="utf-8"))
            show_results(rows if isinstance(rows, list) else [rows],
                         args.max_points,
                         output_dir=args.output_dir /
                         str(index) if args.output_dir is not None else None)


if __name__ == "__main__":
    main()
