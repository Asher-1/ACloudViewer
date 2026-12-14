# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import platform
import os
import subprocess
import sys
from multiprocessing import Process
import pytest


def draw_box_offscreen(geometry_kind="box"):
    import cloudViewer as cv3d
    from cloudViewer.visualization import rendering
    render = rendering.OffscreenRenderer(640, 480)
    if geometry_kind.startswith("line-"):
        mesh = cv3d.geometry.ccMesh.create_torus()
        cube_red = cv3d.geometry.LineSet.create_from_triangle_mesh(mesh)
        if geometry_kind == "line-colors":
            cube_red.colors = cv3d.utility.Vector3dVector(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] * (len(cube_red.lines) // 2))
    elif geometry_kind == "box":
        cube_red = cv3d.geometry.ccMesh.create_box(1, 2, 4)
        cube_red.compute_vertex_normals()
    else:
        cube_red = cv3d.geometry.ccPointCloud()
        cube_red.set_points(
            cv3d.utility.Vector3dVector(
                [[0, 0, 0]] * (2 if geometry_kind == "coincident" else 1)))
    if geometry_kind != "line-colors":
        cube_red.paint_uniform_color((1.0, 0.0, 0.0))
    default_mat = rendering.MaterialRecord()
    default_mat.shader = "defaultUnlit"
    default_mat.point_size = 8
    if geometry_kind.startswith("line-"):
        default_mat.shader = ("defaultUnlit"
                              if geometry_kind == "line-thin" else "unlitLine")
        default_mat.line_width = 4
    render.scene.add_geometry("box", cube_red, default_mat)
    # Singleton geometry has no extent from which to infer clipping planes.
    render.setup_camera(60.0, [0, 0, 0], [0, 10, 0], [0, 0, 1], 0.1, 100)
    image = render.render_to_image()
    import numpy as np
    pixels = np.asarray(image)
    red = ((pixels[:, :, 0] > 150) & (pixels[:, :, 1] < 70) &
           (pixels[:, :, 2] < 70))
    assert red.sum() >= 8, "Geometry color must remain visible on white"
    if geometry_kind.startswith("line-"):
        assert red.sum() > 100, "LineSet color must remain visible on white"
        if geometry_kind == "line-colors":
            green = ((pixels[:, :, 1].astype(int) - pixels[:, :, 0] > 60) &
                     (pixels[:, :, 1].astype(int) - pixels[:, :, 2] > 60))
            assert green.sum() > 100, "Per-line colors must remain distinct"
        return
    depth = np.asarray(render.render_to_depth_image())
    assert (np.isfinite(depth) &
            (depth < 1)).any(), "Geometry must contribute depth"
    default_mat.shader = "defaultUnlitTransparency"
    default_mat.base_color = [1, 1, 1, 0.5]
    render.scene.modify_geometry_material("box", default_mat)
    _ = render.render_to_image()
    default_mat.shader = "defaultUnlit"
    render.scene.modify_geometry_material("box", default_mat)
    _ = render.render_to_image()
    if geometry_kind == "box":
        cube_red.paint_uniform_color((0.5, 0.25, 0.125))
        render.scene.remove_geometry("box")
        render.scene.add_geometry("box", cube_red, default_mat)
        default_mat.base_color = [1, 1, 1, 1]
        default_mat.shader = "defaultUnlit"
        render.scene.modify_geometry_material("box", default_mat)
        opaque = np.asarray(render.render_to_image()).copy()
        default_mat.shader = "defaultUnlitTransparency"
        render.scene.modify_geometry_material("box", default_mat)
        transparent = np.asarray(render.render_to_image())
        # Full alpha must preserve the default vertex-color interpretation.
        np.testing.assert_allclose(opaque, transparent, atol=2)


@pytest.mark.skipif(
    not (platform.system() == "Linux" and platform.machine() == "x86_64") or
    os.getenv("OPEN3D_CPU_RENDERING", '') != 'true',
    reason="Offscreen CPU rendering is only supported on x86_64 Linux")
@pytest.mark.parametrize(
    "geometry_kind",
    ["box", "point", "coincident", "line-uniform", "line-colors", "line-thin"])
def test_draw_cpu(geometry_kind):
    """Test CPU rendering in a separate process."""
    proc = Process(target=draw_box_offscreen, args=(geometry_kind,))
    proc.start()
    proc.join(timeout=5)  # Wait for process to complete
    if proc.exitcode is None:
        proc.kill()  # Kill on failure
        assert False, __name__ + " did not complete."
    assert proc.exitcode == 0


@pytest.mark.skipif(
    platform.system() != "Linux" or not os.getenv("DISPLAY") or
    os.getenv("CLOUDVIEWER_TEST_RUN_HEAVY") != "1",
    reason="Native GUI placement needs an opted-in Linux display")
@pytest.mark.parametrize("origin", [(20, 30), (40, 50)])
@pytest.mark.parametrize("label_count", [1, 6])
def test_3d_label_in_offset_viewport(origin, label_count):
    import cloudViewer as cv
    if not cv._build_config["BUILD_GUI"]:
        pytest.skip("Native GUI is disabled")
    # A separate process owns the GUI singleton and its renderer lifetime.
    script = """
import sys
import time
import numpy as np
import cloudViewer as cv
from PIL import ImageGrab
from cloudViewer.visualization import gui, rendering

x, y, label_count = map(int, sys.argv[1:])
app = gui.Application.instance
app.initialize()
window = app.create_window('Label placement regression', 640, 480)
scene = gui.SceneWidget()
scene.scene = rendering.CloudViewerScene(window.renderer)
scene.scene.set_background([0, 0, 0, 1])
window.add_child(scene)
scene.setup_camera(60, cv.geometry.ccBBox([-1, -1, -1], [1, 1, 1]), [0, 0, 0])
colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
          (1, 1, 0), (1, 0, 1), (0, 1, 1)]
for index in range(label_count):
    label = scene.add_3d_label([0, 0, 0], f'Detection {index:03d}')
    label.color = gui.Color(*colors[index])
window.set_on_layout(lambda context: setattr(scene, 'frame', gui.Rect(x, y, 400, 300)))
started = time.monotonic()
captures = []
def tick():
    if time.monotonic() - started > 1 and not captures:
        frame = window.os_frame
        captures.append(np.asarray(ImageGrab.grab(bbox=(frame.x, frame.y, frame.get_right(), frame.get_bottom()))))
        app.post_to_main_thread(window, window.close)
    return True
window.set_on_tick_event(tick)
app.run()
pixels = captures[0]
yy, xx = np.where((pixels[:, :, 0] > 150) & (pixels[:, :, 1] < 70) & (pixels[:, :, 2] < 70))
position = [int(xx.min()), int(yy.min())] if len(xx) else [-1, -1]
rectangles = []
for color in colors[:label_count]:
    target = np.asarray(color) * 255
    mask = np.max(np.abs(pixels[:, :, :3].astype(float) - target), axis=2) < 30
    # Measure the glyph block, excluding thin leader lines of the same color.
    rows = np.flatnonzero(mask.sum(axis=1) >= 8)
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    text_rows = max(runs, key=len)
    assert len(text_rows) >= 5, (color, rows)
    mask[:text_rows[0]] = False
    mask[text_rows[-1] + 1:] = False
    yy, xx = np.where(mask)
    assert len(xx) >= 80, (color, len(xx))
    rectangles.append((int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())))
assert abs(position[0] - (x + 200)) < 5, position
if label_count == 1:
    assert abs(position[1] - (y + 150)) < 20, position
else:
    for index, a in enumerate(rectangles):
        assert x <= a[0] < a[2] <= x + 400, a
        assert y <= a[1] < a[3] <= y + 300, a
        for b in rectangles[index + 1:]:
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1], (a, b)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *map(str, origin),
         str(label_count)],
        capture_output=True,
        text=True,
        timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    platform.system() != "Linux" or not os.getenv("DISPLAY") or
    os.getenv("CLOUDVIEWER_TEST_RUN_HEAVY") != "1",
    reason="Native mouse routing needs an opted-in Linux display")
def test_hidden_gui_pages_do_not_intercept_mouse():
    import ctypes.util
    if not ctypes.util.find_library("Xtst"):
        pytest.skip("XTest is unavailable")
    script = r"""
import ctypes
import threading
import time
import numpy as np
import cloudViewer as cv
from cloudViewer.visualization import gui

app = gui.Application.instance
app.initialize()
window = app.create_window('Mouse routing regression', 640, 480)
stack = gui.StackedWidget()
tabs = gui.TabControl()
received = [[], [], []]
images = []
for index in range(3):
    image = gui.ImageWidget(cv.geometry.Image(np.zeros((80, 120, 3), np.uint8)))
    def mouse(event, index=index):
        received[index].append(event.type)
        return gui.Widget.EventCallbackResult.CONSUMED
    image.set_on_mouse(mouse)
    images.append(image)
    if index < 2:
        tabs.add_tab(str(index), image)
stack.add_child(tabs)
stack.add_child(images[2])
clicked = []
button = gui.Button('Queued click')
button.set_on_clicked(lambda: clicked.append(True))
stack.add_child(button)
window.add_child(stack)
window.set_on_layout(lambda context: setattr(stack, 'frame', window.content_rect))
errors = []
def worker():
    try:
        x = ctypes.CDLL('libX11.so.6')
        xt = ctypes.CDLL('libXtst.so.6')
        x.XOpenDisplay.restype = ctypes.c_void_p
        x.XFlush.argtypes = [ctypes.c_void_p]
        xt.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
        xt.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        display = x.XOpenDisplay(None)
        assert display
        time.sleep(2)
        for page, target in [(0, 0), (1, 2)]:
            app.post_to_main_thread(window, lambda page=page: setattr(stack, 'selected_index', page))
            time.sleep(.5)
            rect = images[target].frame
            origin = window.os_frame
            px, py = origin.x + rect.x + rect.width // 2, origin.y + rect.y + rect.height // 2
            xt.XTestFakeMotionEvent(display, 0, px, py, 0)
            x.XFlush(display)
            time.sleep(.4)
            xt.XTestFakeButtonEvent(display, 1, 1, 0)
            x.XFlush(display)
            time.sleep(.4)
            xt.XTestFakeMotionEvent(display, 0, px + 15, py + 15, 0)
            x.XFlush(display)
            time.sleep(.4)
            xt.XTestFakeButtonEvent(display, 1, 0, 0)
            x.XFlush(display)
            time.sleep(.4)
            assert gui.MouseEvent.Type.BUTTON_DOWN in received[target], received
            assert gui.MouseEvent.Type.DRAG in received[target], received
            assert gui.MouseEvent.Type.BUTTON_UP in received[target], received
        assert not received[1], received
        app.post_to_main_thread(window, lambda: setattr(stack, 'selected_index', 2))
        time.sleep(.5)
        origin = window.os_frame
        xt.XTestFakeMotionEvent(display, 0, origin.x + 320, origin.y + 240, 0)
        x.XFlush(display)
        time.sleep(.4)
        # Both transitions arrive while the main thread is busy, reproducing
        # a click between slow rendered frames without a large model fixture.
        paused = threading.Event()
        def pause():
            paused.set()
            time.sleep(.5)
        app.post_to_main_thread(window, pause)
        assert paused.wait(5)
        xt.XTestFakeButtonEvent(display, 1, 1, 0)
        x.XFlush(display)
        time.sleep(.05)
        xt.XTestFakeButtonEvent(display, 1, 0, 0)
        x.XFlush(display)
        deadline = time.monotonic() + 5
        while not clicked and time.monotonic() < deadline:
            time.sleep(.05)
        assert clicked == [True], clicked
    except BaseException as error:
        errors.append(error)
    finally:
        app.post_to_main_thread(window, window.close)
threading.Thread(target=worker).start()
app.run()
assert not errors, errors
"""
    result = subprocess.run([sys.executable, "-c", script],
                            capture_output=True,
                            text=True,
                            timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(platform.system() != "Linux" or not os.getenv("DISPLAY") or
                    os.getenv("CLOUDVIEWER_TEST_RUN_HEAVY") != "1",
                    reason="GUI lifecycle needs an opted-in Linux display")
@pytest.mark.parametrize("close_mode", ["direct", "posted"])
def test_gui_repeated_run_and_multiwindow_exit(close_mode):
    # Keep callbacks and Python widget owners alive through interpreter exit,
    # as interactive scripts do. Closing one window must leave the other usable;
    # closing the last must return from run() and allow another run().
    script = r"""
import sys
import time
import cloudViewer as cv
from cloudViewer.visualization import gui, rendering

app = gui.Application.instance
app.initialize()
retained = []
for iteration in range(3):
    windows = [app.create_window(f'Lifecycle {iteration}/{i}', 320, 240)
               for i in range(2)]
    closed = []
    last_close = [time.monotonic()]
    for index, window in enumerate(windows):
        scene = gui.SceneWidget()
        scene.scene = rendering.CloudViewerScene(window.renderer)
        mesh = cv.geometry.ccMesh.create_box()
        mesh.compute_vertex_normals()
        material = rendering.MaterialRecord()
        material.shader = 'defaultLit'
        scene.scene.add_geometry('mesh', mesh, material)
        scene.setup_camera(60, scene.scene.bounding_box, [0, 0, 0])
        window.add_child(scene)
        window.set_on_layout(lambda context, window=window, scene=scene:
                             setattr(scene, 'frame', window.content_rect))
        def tick(index=index, window=window):
            if (len(closed) == index and
                    time.monotonic() - last_close[0] > .3):
                closed.append(index)
                last_close[0] = time.monotonic()
                if sys.argv[1] == 'direct':
                    window.close()
                else:
                    app.post_to_main_thread(window, window.close)
            return True
        window.set_on_tick_event(tick)
        retained.append((window, scene))
    app.run()
    assert closed == [0, 1], closed
print('Repeated GUI runs and last-window shutdown completed', flush=True)
"""
    result = subprocess.run([sys.executable, "-c", script, close_mode],
                            capture_output=True,
                            text=True,
                            timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(platform.system() != "Linux" or not os.getenv("DISPLAY") or
                    os.getenv("CLOUDVIEWER_TEST_RUN_HEAVY") != "1",
                    reason="GUI lifecycle needs an opted-in Linux display")
@pytest.mark.parametrize("exit_stage",
                         ["before_run", "during_run", "after_run"])
def test_gui_exception_exit(exit_stage):
    # An uncaught Python exception must not turn into a native shutdown crash.
    script = r"""
import sys
import time
from cloudViewer.visualization import gui, rendering

stage = sys.argv[1]
app = gui.Application.instance
app.initialize()
window = app.create_window('Exception exit', 320, 240)
scene = gui.SceneWidget()
scene.scene = rendering.CloudViewerScene(window.renderer)
window.add_child(scene)
window.set_on_layout(lambda context: setattr(scene, 'frame', window.content_rect))
started = time.monotonic()
def tick():
    if time.monotonic() - started > .3:
        if stage == 'during_run':
            raise RuntimeError('expected GUI exception: ' + stage)
        window.close()
    return True
window.set_on_tick_event(tick)
if stage == 'before_run':
    raise RuntimeError('expected GUI exception: ' + stage)
app.run()
raise RuntimeError('expected GUI exception: ' + stage)
"""
    result = subprocess.run([sys.executable, "-c", script, exit_stage],
                            capture_output=True,
                            text=True,
                            timeout=30)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "RuntimeError: expected GUI exception: " + exit_stage in result.stderr
