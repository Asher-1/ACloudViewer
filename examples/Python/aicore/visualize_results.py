# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""View saved AICore batch reports or display typed results with CloudViewer."""

import argparse
import json
from pathlib import Path
import textwrap

import cloudViewer as cv
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    from geometry_visualization import result_geometries
    from image_visualization import color_image, field, image_panels, label_font, overlay_image, result_summary, scalar_legend
else:
    from .geometry_visualization import result_geometries
    from .image_visualization import color_image, field, image_panels, label_font, overlay_image, result_summary, scalar_legend


def show_recipe(recipe, result, input_paths, **options):
    """Display an in-memory batch result without creating export files."""
    images = [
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
                      intensity=points[:, 3])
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
                 geometry_groups=None):
        if not cv._build_config['BUILD_GUI']:
            raise RuntimeError('Interactive display requires a BUILD_GUI=ON '
                               'wheel. Use --no-visualize or --output-dir '
                               'with a headless wheel.')
        # Headless wheels can infer and export without importing GUI bindings.
        from cloudViewer.visualization import gui, rendering
        self.gui = gui
        self.geometries = geometries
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
        self.scene.scene.set_background([1, 1, 1, 1])
        self.scene.scene.show_skybox(False)
        self.picture = gui.ImageWidget()
        em = self.window.theme.font_size
        self.footer = gui.Horiz(em, gui.Margins(em, 2, em, 2))
        self.sidebar = gui.ScrollableVert(0.5 * em, gui.Margins(em, em, em, em))
        self.window.add_child(self.scene)
        self.window.add_child(self.picture)
        self.window.add_child(self.sidebar)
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
                material = rendering.MaterialRecord()
                material.shader = 'defaultLit'
                if geometry.textures:
                    material.albedo_img = geometry.textures[0]
            self.scene.scene.add_geometry(str(index), geometry, material)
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
        self.dataset_section.add_child(self.views)
        self.navigation = gui.StackedWidget()
        mouse_row = gui.Horiz(4)
        mouse_row.add_child(self.navigation)
        mouse_section.add_child(mouse_row)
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
        reset = gui.Button('Re-center')
        reset.horizontal_padding_em = 0.5
        reset.vertical_padding_em = 0
        reset.set_on_clicked(self.reset_view)
        self.mouse_controls = mouse
        self.navigation.add_child(mouse)
        mouse_row.add_child(reset)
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
        self.picture.set_on_mouse(self.image_mouse)
        self.status = gui.Label('')
        self.footer.add_child(self.status)
        self.footer.add_stretch()
        self.footer.add_child(self.mouse_hint)
        self.panel_legend = gui.WidgetProxy()
        self.dataset_section.add_child(self.panel_legend)
        self.scalar_legends = dict(legends)
        self.geometry_controls = gui.CollapsableVert('Properties', 6)
        self.geometry_controls.set_is_open(not annotations)
        background = gui.ColorEdit()
        background.color_value = gui.Color(1, 1, 1)
        background.set_on_value_changed(
            lambda color: self.scene.scene.set_background(
                [color.red, color.green, color.blue, color.alpha]))
        grid = gui.VGrid(2, 6)
        grid.add_child(gui.Label('Background'))
        grid.add_child(background)
        self.geometry_controls.add_child(grid)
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
        self.show_points = self.checkbox(self.geometry_controls, 'Geometry',
                                         True, self.refresh)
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
            self.image_controls.add_child(grid)
            classes_control = gui.CollapsableVert('Classes', 4)
            if len(self.image_records) <= 25:
                for name in sorted({r['label'] for r in self.image_records}):
                    self.checkbox(classes_control,
                                  name,
                                  True,
                                  lambda checked, n=name: self.set_image_class(
                                      n, checked))
            if self.image_records:
                self.image_detections = gui.ListView()
                self.image_detections.set_max_visible_items(6)
                self.image_detections.set_on_selection_changed(
                    self.select_image_detection)
                if len(self.image_records) <= 25:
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
        if not annotations and not self.image_records and self.views.number_of_items > 1:
            self.dataset_section.add_child(gui.Label('Inputs and results'))
            self.view_list = gui.ListView()
            self.view_list.set_max_visible_items(8)
            self.view_list.set_items((['3D result'] if geometries else []) +
                                     [name for name, _ in panels])
            self.view_list.set_on_selection_changed(self.select_list_view)
            self.dataset_section.add_child(self.view_list)
        if geometries:
            self.sidebar.add_child(self.geometry_section)
        if self.image_records or (image_result is not None and field(
                image_result[0], 'classes') is not None):
            self.sidebar.add_child(self.image_section)
        self.selected = None
        self.active_panel = -1 if geometries else 0
        self.reset_view()
        initial = next(
            (i + bool(geometries)
             for i, (name, _) in enumerate(panels)
             if name == 'overlay' or (name == 'matches' and not geometries)),
            int(bool(geometries and panels)))
        self.views.selected_index = initial
        self.select_view('', initial)
        self.refresh()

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
        width = min(23 * em, int(rect.width * 0.36))
        bottom = 2 * em
        self.footer.frame = gui.Rect(rect.x,
                                     rect.get_bottom() - bottom, rect.width,
                                     bottom)
        self.scene.frame = gui.Rect(rect.x, rect.y, rect.width - width,
                                    rect.height - bottom)
        self.picture.frame = self.scene.frame
        self.sidebar.frame = gui.Rect(rect.get_right() - width, rect.y, width,
                                      rect.height - bottom)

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
        self.mouse_hint.text = ('Drag: orbit / pan    Wheel: zoom'
                                if in_3d else 'Drag: pan    Wheel: zoom')
        # Keep controls owned by their stack when hidden. WidgetProxy replaces
        # and destroys its previous child, invalidating Python widget handles.
        self.geometry_section.selected_index = int(in_3d)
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
                self.panels[index] = (name, panel)
        if self.image_records:
            self.visible_image_records = [
                r for r in self.image_records
                if r['label'] not in self.hidden_image_classes and
                r['score'] >= self.image_threshold
            ]
            self.image_detections.set_items([
                f"{r['label']}  {r['score']:.3f}"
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
            record['label'], 38)) + (f"\nConfidence: {record['score']:.3f}")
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

    def image_mouse(self, event):
        gui = self.gui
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
        for i in range(len(self.geometries)):
            if isinstance(self.geometries[i], cv.geometry.ccPointCloud):
                self.scene.scene.modify_geometry_material(
                    str(i), self.point_material)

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
                self.scene.scene.show_geometry(
                    str(i), self.show_points.checked and enabled)
        self.visible_annotations = []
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
                opacity_threshold=0.05):
    """Open wheel viewers, or save PNG panels and bounded PLY previews."""
    directory = Path(output_dir) if output_dir is not None else None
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
    legends = []
    annotations = []
    geometries = result_geometries(result,
                                   images,
                                   max_points,
                                   legends=legends,
                                   box_annotations=annotations,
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
            geometries.extend(
                result_geometries(child,
                                  images,
                                  max_points,
                                  legends=legends,
                                  opacity_threshold=opacity_threshold))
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
            if base in ('depth', 'confidence', 'distance', 'angle', 'alpha',
                        'matte') and value is not None:
                value = np.asarray(value)
                if index.isdigit() and value.ndim == 3:
                    value = value[int(index)]
                if np.isfinite(value).any():
                    units = ' (m)' if base == 'depth' and field(
                        source, 'metric', False) else ''
                    legends.append((name, scalar_legend(value, name + units)))
    if directory is not None:
        for name, panel in legends:
            path = directory / f"{name.replace(': ', '-')}-legend.png"
            if not cv.io.write_image(str(path), cv.geometry.Image(panel)):
                raise RuntimeError(f"Cannot save color legend: {path}")
    if directory is None and (geometries or panels):
        ResultWindow(
            title,
            geometries,
            panels,
            annotations,
            legends,
            view_options,
            geometry_groups=geometry_groups,
            image_result=(result,
                          panel_images[0]) if panel_images else None).run()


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
            if recipe is not None and row.get('input_paths'):
                show_recipe(recipe,
                            result,
                            row['input_paths'],
                            max_points=max_points,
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
                            max_points)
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
    parser.add_argument("reports",
                        nargs="+",
                        help="Existing run-*/report.json files")
    parser.add_argument("--max-points",
                        type=int,
                        default=200000,
                        help="Point display limit; saved results are unchanged")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Save PNG panels and PLY previews without opening windows")
    args = parser.parse_args(argv)
    if args.max_points <= 0:
        parser.error("--max-points must be positive")
    for index, path in enumerate(args.reports):
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        show_results(rows if isinstance(rows, list) else [rows],
                     args.max_points,
                     output_dir=args.output_dir /
                     str(index) if args.output_dir is not None else None)


if __name__ == "__main__":
    main()
