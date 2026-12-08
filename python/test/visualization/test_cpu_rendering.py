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


def draw_box_offscreen():
    import cloudViewer as cv3d
    import cloudViewer.visualization as rendering
    render = rendering.OffscreenRenderer(640, 480)
    cube_red = cv3d.geometry.ccMesh.create_box(1, 2, 4)
    cube_red.compute_vertex_normals()
    cube_red.paint_uniform_color((1.0, 0.0, 0.0))
    default_mat = rendering.MaterialRecord()
    render.scene.add_geometry("box", cube_red, default_mat)
    render.setup_camera(60.0, [0, 0, 0], [0, 10, 0], [0, 0, 1])
    _ = render.render_to_image()


@pytest.mark.skipif(
    not (platform.system() == "Linux" and platform.machine() == "x86_64") or
    os.getenv("OPEN3D_CPU_RENDERING", '') != 'true',
    reason="Offscreen CPU rendering is only supported on x86_64 Linux")
def test_draw_cpu():
    """Test CPU rendering in a separate process."""
    proc = Process(target=draw_box_offscreen)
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
    label = scene.add_3d_label([0, 0, 0], f'Origin {index}')
    label.color = gui.Color(*colors[index])
window.set_on_layout(lambda context: setattr(scene, 'frame', gui.Rect(x, y, 400, 300)))
started = time.monotonic()
position = []
rectangles = []
def tick():
    if time.monotonic() - started > 1 and not position:
        frame = window.os_frame
        pixels = np.asarray(ImageGrab.grab(bbox=(frame.x, frame.y, frame.get_right(), frame.get_bottom())))
        yy, xx = np.where((pixels[:, :, 0] > 150) & (pixels[:, :, 1] < 70) & (pixels[:, :, 2] < 70))
        position.extend([int(xx.min()), int(yy.min())] if len(xx) else [-1, -1])
        for color in colors[:label_count]:
            target = np.asarray(color) * 255
            mask = np.max(np.abs(pixels[:, :, :3].astype(float) - target), axis=2) < 30
            mask[mask.sum(axis=1) < 8] = False
            yy, xx = np.where(mask)
            assert len(xx) >= 80, (color, len(xx))
            rectangles.append((int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())))
        app.post_to_main_thread(window, window.close)
    return True
window.set_on_tick_event(tick)
app.run()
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
