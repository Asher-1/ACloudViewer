#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""End-to-end GUI check for the LoopMap demo alignment (qMultiViewRecon).

Drives a RUNNING ACloudViewer GUI through the supported agent toolchain
(cli-anything-acloudviewer --mode gui -> JSON-RPC qt.invokeMethod) and checks
the real GUI path end to end:

  1. LoopMap image Reconstruction with Decode-all: LoopMap Studio dock appears
     with one pass per refinement step, auto-play is active, Play/Pause,
     pass slider, show-cameras and display sliders work, and NPZ / GLB /
     COLMAP / TUM exports are valid (SLAM trajectory export is refused in
     reconstruction mode).
  2. LoopMap video SLAM with Max keyframes 4: the 8-frame clip is reduced to
     4 keyframes (stride 3), every frame's camera is interpolated, the DB
     exports MultiViewReconTrajectory_* and the SLAM exports (trajectory NPZ,
     TUM, K_stop NPZ) validate.
  3. LoopMap video Reconstruction with Video frames/s 0.5 and the explicit
     decode passes list ("1"): 8 frames at 2 fps sample to 2 views and both
     passes are retained.

Exit codes: 0 all scenarios pass, 1 a check failed, 77 prerequisites missing
(RPC unreachable, CLI harness/model/images/ffmpeg/numpy/log unavailable).
"""

import argparse
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
DIALOG_MARKER = "[MultiViewRecon][RPC] state:"
STUDIO_MARKER = "[MultiViewRecon][LoopStudio] state:"
ACTION_TEXT = "MultiViewRecon Multi-View Reconstruction"


class Skip(Exception):
    pass


class Failure(Exception):
    pass


def check(condition, message):
    if not condition:
        raise Failure(message)


def find_cli(explicit):
    candidates = [
        explicit,
        os.environ.get("CLI_ANYTHING_ACLOUDVIEWER"),
        shutil.which("cli-anything-acloudviewer"),
        os.path.expanduser("~/.local/bin/cli-anything-acloudviewer"),
    ]
    for candidate in candidates:
        if candidate and pathlib.Path(candidate).is_file():
            return str(candidate)
    raise Skip("cli-anything-acloudviewer not found")


def find_log(explicit):
    if explicit:
        path = pathlib.Path(explicit)
        if path.is_file():
            return path
        raise Skip(f"console log not found: {explicit}")
    candidates = sorted(
        (REPO_ROOT / "build_app/bin/logs").glob("ACloudViewer.*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise Skip("cannot locate the GUI console log; pass --log-file")
    return candidates[0]


class Gui:
    def __init__(self, cli, rpc_url, log_file, timeout):
        self.cli = cli
        self.rpc_url = rpc_url
        self.log_file = pathlib.Path(log_file)
        self.timeout = timeout

    def cli_json(self, args, timeout=60):
        cmd = [self.cli, "--json", "--mode", "gui", "--rpc-url", self.rpc_url]
        result = subprocess.run(cmd + args,
                                capture_output=True,
                                text=True,
                                timeout=timeout)
        if result.returncode != 0:
            raise Failure(f"CLI {' '.join(args)} failed (rc="
                          f"{result.returncode}): "
                          f"{result.stderr[-600:] or result.stdout[-600:]}")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise Failure(f"invalid JSON from {' '.join(args)}: {error}")

    def invoke(self, cls, method, args=()):
        cmd = ["qt", "invoke", "--method", method, "--class-contains", cls]
        for arg in args:
            cmd += ["--arg", arg if isinstance(arg, str) else json.dumps(arg)]
        return self.cli_json(cmd)

    def log_text(self):
        return self.log_file.read_text(encoding="utf-8", errors="replace")

    def marker_count(self, marker):
        return self.log_text().count(marker)

    def last_marker(self, marker):
        text = self.log_text()
        index = text.rfind(marker)
        if index < 0:
            return None
        line = text[index + len(marker):].splitlines()[0]
        return json.loads(line)

    def call_state(self, cls, method, args, marker):
        before = self.marker_count(marker)
        self.invoke(cls, method, args)
        deadline = time.time() + 8.0
        while time.time() < deadline:
            if self.marker_count(marker) > before:
                return self.last_marker(marker)
            time.sleep(0.25)
        raise Failure(f"{method} did not emit {marker}")

    def dialog_state(self):
        return self.call_state("MultiViewReconDialog", "rpcReportState", [],
                               DIALOG_MARKER)

    def studio_state(self, method="rpcReportState", args=()):
        return self.call_state("MultiViewReconLoopStudio", method, args,
                               STUDIO_MARKER)

    def start_loopmap(self, config, offset):
        """Starts a LoopMap run through the real dialog; confirms the
        non-blocking overwrite banner when an unexported previous result is
        still in memory (the first run never prompts)."""
        self.invoke("MultiViewReconDialog", "rpcRunLoopMap", [config])
        time.sleep(0.3)
        try:
            studio = self.studio_state()
            if studio.get("overwritePromptVisible"):
                self.studio_state("rpcConfirmOverwrite")
        except Failure:
            pass
        return self.wait_task(offset)

    def scene_list(self):
        return self.cli_json(["scene", "list"])

    def accept_modals(self):
        try:
            self.cli_json([
                "qt", "invoke", "--method", "accept", "--class-contains",
                "QMessageBox", "--all"
            ])
        except Exception:
            pass

    def log_offset(self):
        return len(self.log_text())

    def run_since(self, offset):
        return self.log_text()[offset:]

    def wait_task(self, offset):
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            time.sleep(1.2)
            state = self.dialog_state()
            if state.get("running"):
                continue
            slice_text = self.run_since(offset)
            errors = [
                line for line in slice_text.splitlines()
                if "[Error]" in line and DIALOG_MARKER not in line and
                STUDIO_MARKER not in line
            ]
            if errors:
                self.accept_modals()
                raise Failure("reconstruction error: " + errors[-1].strip())
            return state
        self.accept_modals()
        raise Failure(f"reconstruction timed out after {self.timeout}s")


def walk(items):
    for item in items:
        yield item
        yield from walk(item.get("children", []))


def find_items(items, prefix):
    return [item for item in walk(items) if item.get("name", "").startswith(prefix)]


def root_group(scene):
    roots = [
        item for item in scene
        if item.get("type") == "GROUP" and
        item.get("name", "").startswith("MultiViewRecon_")
    ]
    check(len(roots) >= 1,
          f"expected at least one MultiViewRecon root group, got "
          f"{[r.get('name') for r in roots]}")
    names = [r.get("name") for r in roots]
    check(len(set(names)) == len(names),
          f"repeated runs must use distinct root folder names: {names}")
    active = [r for r in roots if r.get("visible") is not False]
    check(len(active) == 1,
          f"expected exactly one enabled MultiViewRecon root group, got "
          f"{[r.get('name') for r in active]} of {names}")
    check(roots[-1] is active[0],
          f"the newest run must be the active root folder: {names}")
    check(all(r.get("visible") is False for r in roots[:-1]),
          f"previous runs must stay disabled in the DB tree, not removed: "
          f"{[(r.get('name'), r.get('visible')) for r in roots]}")
    return roots[-1]


def find_child(parent, prefix):
    for child in parent.get("children", []):
        if child.get("name", "").startswith(prefix):
            return child
    return None


def check_pass_folder(root, expected_passes, keyframes):
    passes = find_child(root, "MultiViewReconPasses_")
    check(passes is not None, "MultiViewReconPasses_* group missing")
    check(len(passes.get("children", [])) == expected_passes,
          f"expected {expected_passes} pass groups, got "
          f"{len(passes.get('children', []))}")
    for group in passes["children"]:
        cloud = find_child(group, "MultiViewReconPassCloud_")
        cameras = find_child(group, "MultiViewReconPassCameras_")
        check(cloud is not None and cloud.get("point_count", 0) > 0,
              f"{group.get('name')}: pass cloud missing/empty")
        check(cameras is not None and
              len(cameras.get("children", [])) == keyframes,
              f"{group.get('name')}: expected {keyframes} pass cameras, got "
              f"{len((cameras or {}).get('children', []))}")
        trajectory = find_child(group, "MultiViewReconPassTrajectory_")
        check(trajectory is not None and
              trajectory.get("type") == "POLYLINE",
              f"{group.get('name')}: pass trajectory polyline missing")
        vertices = (trajectory.get("children") or [{}])[0]
        check(vertices.get("point_count", 0) >= 2,
              f"{group.get('name')}: pass trajectory has too few vertices")


def check_npz(path, views, height, width, step, expected_frames,
              expect_keyframes=None):
    import numpy as np
    check(path.is_file() and path.stat().st_size > 0, f"missing {path}")
    with np.load(path) as data:
        check(set(["images", "camera_to_world", "intrinsics", "depth",
                   "points", "refinement_steps", "frames"]).issubset(
                       set(data.files)), f"{path.name}: members "
                   f"{data.files}")
        check(data["images"].shape == (views, 3, height, width),
              f"{path.name}: images shape {data['images'].shape}")
        check(data["points"].shape == (views, height, width, 3),
              f"{path.name}: points shape {data['points'].shape}")
        check(data["depth"].shape == (views, height, width),
              f"{path.name}: depth shape {data['depth'].shape}")
        check(data["camera_to_world"].shape == (views, 4, 4),
              f"{path.name}: camera_to_world shape")
        check(data["intrinsics"].shape == (views, 3, 3),
              f"{path.name}: intrinsics shape")
        check(int(data["refinement_steps"]) == step,
              f"{path.name}: refinement_steps {data['refinement_steps']}")
        check(list(data["frames"]) == expected_frames,
              f"{path.name}: frames {list(data['frames'])}")
        check(np.isfinite(data["points"]).all(), f"{path.name}: points finite")
        if expect_keyframes is not None:
            check("keyframes" in data.files,
                  f"{path.name}: keyframes member missing")
            check(list(data["keyframes"]) == expect_keyframes,
                  f"{path.name}: keyframes {list(data['keyframes'])}")


def check_glb(path, views, slam=False):
    check(path.is_file() and path.stat().st_size > 0, f"missing {path}")
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    check(magic == b"glTF" and version == 2 and total == len(data),
          f"{path.name}: bad GLB header")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    check(json_type == 0x4E4F534A, f"{path.name}: JSON chunk missing")
    doc = json.loads(data[20:20 + json_len])
    names = [mesh.get("name") for mesh in doc.get("meshes", [])]
    check("points" in names, f"{path.name}: points mesh missing")
    for view in range(views):
        check(f"camera_{view:03d}" in names,
              f"{path.name}: camera_{view:03d} missing")
    check(("trajectory" in names) == slam,
          f"{path.name}: trajectory mesh expectation mismatch")


def glb_points_count(path):
    data = pathlib.Path(path).read_bytes()
    json_len, _ = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + json_len])
    for mesh in doc.get("meshes", []):
        if mesh.get("name") == "points":
            accessor = doc["accessors"][
                mesh["primitives"][0]["attributes"]["POSITION"]]
            return accessor["count"]
    return 0


def glb_mesh_names(path):
    data = pathlib.Path(path).read_bytes()
    json_len, _ = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + json_len])
    return [mesh.get("name") for mesh in doc.get("meshes", [])]


def colmap_points_count(path):
    with zipfile.ZipFile(path) as archive:
        return struct.unpack(
            "<Q", archive.read("sparse/0/points3D.bin")[:8])[0]


def check_colmap(path, views):
    check(path.is_file() and path.stat().st_size > 0, f"missing {path}")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for member in ["sparse/0/cameras.bin", "sparse/0/images.bin",
                       "sparse/0/rigs.bin", "sparse/0/frames.bin",
                       "sparse/0/points3D.bin"]:
            check(member in names, f"{path.name}: {member} missing")
        cameras = struct.unpack("<Q",
                                archive.read("sparse/0/cameras.bin")[:8])[0]
        points = struct.unpack("<Q",
                               archive.read("sparse/0/points3D.bin")[:8])[0]
        png = archive.read("images/frame_000001.png")
        check(cameras == views and points > 0 and png[:4] == b"\x89PNG",
              f"{path.name}: cameras={cameras} points={points}")
        check(len([n for n in names if n.startswith("images/")]) == views,
              f"{path.name}: PNG count mismatch")


def check_tum(path, rows, timestamps=None):
    check(path.is_file() and path.stat().st_size > 0, f"missing {path}")
    lines = path.read_text().splitlines()
    check(lines and lines[0] == "# timestamp tx ty tz qx qy qz qw",
          f"{path.name}: missing header")
    check(len(lines) == rows + 1,
          f"{path.name}: expected {rows} rows, got {len(lines) - 1}")
    times = []
    for line in lines[1:]:
        values = line.split()
        check(len(values) == 8, f"{path.name}: malformed row {line}")
        times.append(float(values[0]))
    check(all(times[i + 1] > times[i] for i in range(len(times) - 1)),
          f"{path.name}: timestamps not strictly increasing")
    if timestamps is not None:
        check(all(abs(a - b) < 1e-6 for a, b in zip(times, timestamps)),
              f"{path.name}: timestamps {times} != {timestamps}")


def check_trajectory_npz(path, keyframes, source_frames, stop_step):
    import numpy as np
    check(path.is_file() and path.stat().st_size > 0, f"missing {path}")
    with np.load(path) as data:
        check(data["camera_to_world"].shape == (source_frames, 4, 4),
              "trajectory camera_to_world shape")
        check(data["intrinsics"].shape == (source_frames, 3, 3),
              "trajectory intrinsics shape")
        check(list(data["keyframes"]) == keyframes,
              f"trajectory keyframes {list(data['keyframes'])}")
        mask = [bool(v) for v in data["is_keyframe"]]
        expected = [i in set(keyframes) for i in range(source_frames)]
        check(mask == expected, f"trajectory is_keyframe {mask}")
        check(data["timestamps"].shape == (source_frames,),
              "trajectory timestamps shape")
        check(np.all(np.diff(data["timestamps"]) > 0),
              "trajectory timestamps not increasing")
        check(int(data["stop_step"]) == stop_step and
              int(data["trajectory_step"]) == stop_step,
              "trajectory step metadata")
        check(f"camera_to_world_K{stop_step - 1}" in data.files,
              f"trajectory per-pass K{stop_step - 1} missing")
        check(np.isfinite(data["camera_to_world"]).all(),
              "trajectory poses not finite")


def ensure_video(images_dir, out_dir):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise Skip("ffmpeg not available to build the SLAM clip")
    images = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.is_file()
    )[:8]
    if len(images) < 4:
        raise Skip(f"need at least 4 images in {images_dir}")
    media = out_dir / "media"
    seq = media / "seq"
    seq.mkdir(parents=True, exist_ok=True)
    for stale in seq.iterdir():
        stale.unlink()
    ext = ".jpg" if images[0].read_bytes()[:2] == b"\xff\xd8" else ".png"
    for index, image in enumerate(images):
        shutil.copyfile(image, seq / f"frame_{index:03d}{ext}")
    video = media / "loop8.mp4"
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-framerate", "2",
        "-i", str(seq / f"frame_%03d{ext}"), "-vf", "scale=1280:-2", "-c:v",
        "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt",
        "yuv420p", "-r", "2", str(video)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if result.returncode != 0 or not video.is_file():
        raise Skip(f"ffmpeg could not encode the clip: "
                   f"{result.stderr[-300:]}")
    return video


def scenario_reconstruction(gui, args, out_dir):
    images = sorted(args.images_dir.iterdir())
    source = [
        str(p) for p in images
        if p.name in ("DSC_0286.png", "DSC_0287.png", "DSC_0288.png")
    ]
    if len(source) != 3:
        raise Skip(f"courtyard DSC_0286..0288 missing in {args.images_dir}")
    offset = gui.log_offset()
    run_dir = out_dir / "run_folder"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "variant": "loopmap",
        "model": args.model,
        "device": "auto",
        "images": source,
        "mode": "reconstruction",
        "video": "",
        "decodeAll": True,
        "maxSteps": 3,
        "cutoff": 0.0,
        "patience": 1,
        "autoSave": True,
        "autoSaveDir": str(run_dir),
    }
    state = gui.start_loopmap(config, offset)
    check(state.get("variant") == "loopmap" and not state.get("running"),
          f"dialog state after run: {state}")
    check("runs 1 forward(s) over 3 frames" in gui.run_since(offset) or
          "over 3 frames" in gui.run_since(offset),
          "3 views were not passed to the model")
    scene = gui.scene_list()
    root = root_group(scene)
    check_pass_folder(root, expected_passes=3, keyframes=3)
    merged = find_child(root, "MultiViewRecon_")
    check(merged is not None and merged.get("visible") is False,
          "merged cloud must be unchecked while the studio plays the passes")
    check(find_child(root, "MultiViewReconTrajectory_") is None,
          "reconstruction mode must not add a SLAM trajectory")
    studio = gui.studio_state()
    check(studio.get("passCount") == 3 and studio.get("passFolder") is True
          and studio.get("loopSlam") is False,
          f"studio state: {studio}")
    check(studio.get("playing") is True,
          "LoopMap Studio must auto-play after the result lands")
    check(studio.get("playEnabled") is True and
          studio.get("filtersEnabled") is True and
          studio.get("camerasControlEnabled") is True,
          f"multi-pass studio controls must be enabled: {studio}")
    gt_trajectory = find_child(root, "MultiViewReconGtTrajectory_")
    check(gt_trajectory is not None and
          gt_trajectory.get("type") == "POLYLINE" and
          gt_trajectory.get("visible") is True,
          f"ground-truth trajectory polyline missing/hidden: {gt_trajectory}")
    gt_vertices = (gt_trajectory.get("children") or [{}])[0]
    check(gt_vertices.get("point_count") == 3,
          f"GT trajectory vertices {gt_vertices.get('point_count')}")
    check(studio.get("hasGtTrajectory") is True and
          studio.get("gtTrajectoryVisible") is True and
          studio.get("passTrajectoryCount") == 3 and
          studio.get("visiblePassTrajectory") == studio.get("currentIndex"),
          f"trajectory overlay state: {studio}")
    check(studio.get("autoSaveEnabled") is True and
          studio.get("autoSaved") is True and
          studio.get("loopStateSaved") is True,
          f"auto-save/state-cache state after first run: {studio}")
    run_files = ["trajectory.npz", "trajectory_tum.txt",
                 "keyframes_K_stop.npz", "keyframes_K1.npz",
                 "keyframes_K2.npz", "keyframes.ply", "scene.glb",
                 "summary.json"]
    for name in run_files:
        path = run_dir / name
        check(path.is_file() and path.stat().st_size > 0,
              f"auto-save artifact missing: {name}")
    frame_labels = ["DSC_0286.png", "DSC_0287.png", "DSC_0288.png"]
    check_npz(run_dir / "keyframes_K_stop.npz", 3, 336, 512, 3,
              frame_labels)
    check_trajectory_npz(run_dir / "trajectory.npz", [0, 1, 2], 3, 3)
    check_tum(run_dir / "trajectory_tum.txt", 3)
    check_glb(run_dir / "scene.glb", 3, slam=True)
    summary = json.loads((run_dir / "summary.json").read_text())
    check(summary.get("stop_step") == 3 and
          summary.get("max_steps") == 3 and
          summary.get("num_frames") == 3 and
          summary.get("resolution_hw") == [336, 512] and
          summary.get("decoded_steps") == [1, 2, 3],
          f"initial summary.json: {summary}")

    studio = gui.studio_state("rpcSetPlaying", [False])
    check(studio.get("playing") is False, "Pause did not stop playback")
    index = studio.get("currentIndex")
    time.sleep(1.2)
    check(gui.studio_state().get("currentIndex") == index,
          "paused playback advanced")

    studio = gui.studio_state("rpcSetPass", [0])
    check(studio.get("currentIndex") == 0 and
          studio.get("currentStep") == 1 and
          studio.get("visibleCloudIndex") == 0 and
          studio.get("isStop") is False, f"pass 0 state: {studio}")
    studio = gui.studio_state("rpcSetPass", [2])
    check(studio.get("currentIndex") == 2 and
          studio.get("currentStep") == 3 and
          studio.get("visibleCloudIndex") == 2 and
          studio.get("visiblePassTrajectory") == 2 and
          studio.get("isStop") is True, f"pass 2 state: {studio}")
    studio = gui.studio_state("rpcSetShowCameras", [False])
    check(studio.get("visibleCameraSensors") == 0,
          f"show-cameras off state: {studio}")
    studio = gui.studio_state("rpcSetShowCameras", [True])
    check(studio.get("visibleCameraSensors") == 3,
          f"show-cameras on state: {studio}")
    studio = gui.studio_state("rpcSetDisplay", [4.0, 0.5])
    check(abs(studio.get("pointSize", 0) - 4.0) < 1e-6 and
          abs(studio.get("opacity", 0) - 0.5) < 1e-6,
          f"display state: {studio}")

    # Viewer display filters (Gradio parity): the upstream defaults enable
    # Mask sky and Filter edges; brightness filters start off.
    sky_model = pathlib.Path(os.environ.get(
        "CLOUDVIEWER_DATA_ROOT",
        os.path.expanduser("~/cloudViewer_data"))) / "extract" / \
        "lingbot_models" / "lingbot-map-skyseg-f16.gguf"
    total_pixels = 3 * 336 * 512
    check(studio.get("maskSky") is True and
          studio.get("filterEdges") is True and
          studio.get("filterBlack") is False and
          studio.get("filterWhite") is False,
          f"upstream default viewer filters: {studio}")
    deadline = time.time() + 180
    while time.time() < deadline and studio.get("skyBusy"):
        time.sleep(1.0)
        studio = gui.studio_state()
    if sky_model.is_file():
        check(studio.get("maskSkyApplied") is True,
              f"default mask sky not applied: {studio}")
        check("SkySeg masks ready" in gui.log_text(),
              "SkySeg completion log missing")
    else:
        check("Sky filtering unavailable" in gui.log_text() or
              studio.get("maskSkyApplied") is True,
              f"sky model unavailable: {studio}")
    default_points = studio.get("displayedPoints", 0)
    check(0 < default_points < total_pixels,
          f"default viewer filter points: {studio}")
    studio = gui.studio_state("rpcSetFilters", [{
        "maskSky": False, "filterBlack": False,
        "filterWhite": False, "filterEdges": False}])
    check(studio.get("displayedPoints") == total_pixels,
          f"filters off must show all dense points: {studio}")
    for filter_key in ("filterBlack", "filterWhite", "filterEdges"):
        studio = gui.studio_state("rpcSetFilters", [{filter_key: True}])
        check(studio.get(filter_key) is True and
              0 < studio.get("displayedPoints", 0) < total_pixels,
              f"{filter_key} filter state: {studio}")
        studio = gui.studio_state("rpcSetFilters", [{filter_key: False}])
        check(studio.get(filter_key) is False and
              studio.get("displayedPoints") == total_pixels,
              f"{filter_key} filter restore: {studio}")
    studio = gui.studio_state("rpcSetFilters", [{"filterEdges": True}])
    check(studio.get("filterEdges") is True and
          studio.get("displayedPoints", 0) > 0,
          f"edge filter state: {studio}")
    edge_points = studio["displayedPoints"]
    check(edge_points < total_pixels,
          f"edge filter kept all {total_pixels} pixels")
    filtered_glb = out_dir / "exports" / "glb" / "scene_filtered.glb"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["glb", str(filtered_glb)])
    time.sleep(0.3)
    check(filtered_glb.is_file() and
          glb_points_count(filtered_glb) == edge_points,
          f"filtered GLB points {glb_points_count(filtered_glb)} != "
          f"{edge_points}")
    studio = gui.studio_state(
        "rpcSetFilters", [{"filterEdges": True, "maskSky": True}])
    deadline = time.time() + 180
    while time.time() < deadline and studio.get("skyBusy"):
        time.sleep(1.0)
        studio = gui.studio_state()
    if sky_model.is_file():
        check(studio.get("maskSkyApplied") is True,
              f"mask sky not applied: {studio}")
        check(0 < studio.get("displayedPoints", 0) <= edge_points,
              f"mask sky state: {studio}")
    studio = gui.studio_state("rpcSetFilters", [{
        "maskSky": False, "filterBlack": False,
        "filterWhite": False, "filterEdges": False}])
    check(studio.get("displayedPoints") == total_pixels and
          not studio.get("filterEdges") and not studio.get("maskSky"),
          f"filters did not restore the full cloud: {studio}")

    # Frames dropdown (Gradio parity): one view for the viewer / GLB points;
    # show-cameras gates the GLB frusta; COLMAP filters apply but ignore
    # frames.
    check(studio.get("frameCount") == 3 and studio.get("frame") == -1 and
          studio.get("frameControlEnabled") is True,
          f"frames dropdown initial state: {studio}")
    per_frame = 336 * 512
    studio = gui.studio_state("rpcSetFrame", ["1: DSC_0287.png"])
    check(studio.get("frame") == 1 and
          studio.get("displayedPoints") == per_frame,
          f"frame 1 selection: {studio}")
    frame_glb = out_dir / "exports" / "glb" / "scene_frame1.glb"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["glb", str(frame_glb)])
    time.sleep(0.3)
    check(frame_glb.is_file() and
          glb_points_count(frame_glb) == per_frame,
          f"frame GLB points {glb_points_count(frame_glb)} != {per_frame}")
    check_glb(frame_glb, 3, slam=False)
    gui.studio_state("rpcSetShowCameras", [False])
    nocam_glb = out_dir / "exports" / "glb" / "scene_frame1_nocam.glb"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["glb", str(nocam_glb)])
    time.sleep(0.3)
    check(nocam_glb.is_file() and
          glb_points_count(nocam_glb) == per_frame and
          glb_mesh_names(nocam_glb) == ["points"],
          f"show-cameras off GLB meshes: {glb_mesh_names(nocam_glb)}")
    gui.studio_state("rpcSetShowCameras", [True])
    gui.studio_state("rpcSetFilters", [{"filterEdges": True}])
    gui.studio_state("rpcSetFrame", [1])
    colmap_frame = out_dir / "exports" / "colmap" / "colmap_edges_frame1.zip"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["colmap", str(colmap_frame)])
    time.sleep(0.4)
    studio = gui.studio_state("rpcSetFrame", ["All"])
    check(studio.get("frame") == -1 and
          studio.get("displayedPoints") == edge_points,
          f"frame reset to All: {studio}")
    colmap_all = out_dir / "exports" / "colmap" / "colmap_edges.zip"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["colmap", str(colmap_all)])
    time.sleep(0.4)
    check(colmap_all.is_file() and colmap_frame.is_file() and
          colmap_points_count(colmap_all) > 0 and
          colmap_points_count(colmap_all) == colmap_points_count(colmap_frame),
          f"filtered COLMAP points: all={colmap_points_count(colmap_all)} "
          f"frame={colmap_points_count(colmap_frame)}")
    check_colmap(colmap_all, 3)
    studio = gui.studio_state("rpcSetFilters", [{"filterEdges": False}])
    check(studio.get("frame") == -1 and
          studio.get("displayedPoints") == total_pixels,
          f"frame/filter reset: {studio}")

    gui.studio_state("rpcSetPass", [0])
    gui.studio_state("rpcSetPlaying", [True])
    time.sleep(1.4)
    studio = gui.studio_state()
    check(studio.get("playing") is True and studio.get("currentIndex") in (1, 2)
          and studio.get("visibleCloudIndex") == studio.get("currentIndex") and
          studio.get("visiblePassTrajectory") == studio.get("currentIndex"),
          f"looping playback state: {studio}")
    gui.studio_state("rpcSetPlaying", [False])
    gui.studio_state("rpcSetPass", [2])
    studio = gui.studio_state("rpcSetPlaying", [True])
    check(studio.get("playing") is True and studio.get("currentIndex") == 0,
          f"Play from the last pass must wrap to pass 0: {studio}")
    gui.studio_state("rpcSetPlaying", [False])
    gui.studio_state("rpcSetPass", [2])

    exports = out_dir / "exports"
    npz_path = exports / "npz" / "K_stop.npz"
    glb_path = exports / "glb" / "scene_K_stop.glb"
    colmap_path = exports / "colmap" / "colmap_K_stop.zip"
    tum_path = exports / "tum" / "trajectory_tum_K_stop.txt"
    traj_path = exports / "traj" / "trajectory.npz"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["npz", str(npz_path)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["glb", str(glb_path)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["colmap", str(colmap_path)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["tum", str(tum_path)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["trajectory_npz", str(traj_path)])
    time.sleep(0.5)
    check_npz(npz_path, 3, 336, 512, 3,
              ["DSC_0286.png", "DSC_0287.png", "DSC_0288.png"])
    check_glb(glb_path, 3, slam=False)
    check_colmap(colmap_path, 3)
    check_tum(tum_path, 3)
    check(not traj_path.exists(),
          "SLAM trajectory export must be refused in reconstruction mode")
    check("SLAM trajectory requires keyframe-SLAM mode" in gui.log_text(),
          "missing refusal message for reconstruction trajectory export")
    shot = subprocess.run([
        gui.cli, "--json", "--mode", "gui", "--rpc-url", gui.rpc_url, "view",
        "screenshot", str(out_dir / "scene_recon.png")
    ], capture_output=True, text=True, timeout=60)
    check(shot.returncode == 0 and
          (out_dir / "scene_recon.png").stat().st_size > 1024,
          "reconstruction screenshot missing")

    # Continue the loop (upstream More passes / Continue the loop): a true
    # state-resume continuation appends the new pass and keeps old DB nodes.
    scene = gui.scene_list()
    root = root_group(scene)
    passes_before = find_child(root, "MultiViewReconPasses_")
    old_pass_names = [c.get("name") for c in passes_before.get("children", [])]
    studio_before = gui.studio_state()
    offset_continue = gui.log_offset()
    gui.studio_state("rpcContinueLoop", [1])
    gui.wait_task(offset_continue)
    continue_text = gui.run_since(offset_continue)
    check("Continue the loop: pass 3 -> 4 (1 more pass(es))" in continue_text,
          "continue-the-loop log missing")
    check("LoopMap continue mode: resume_state" in continue_text and
          "resumed GPU loop state at pass 3 -> 4" in continue_text,
          f"Continue did not resume the cached loop state: {continue_text[-800:]}")
    scene = gui.scene_list()
    root = root_group(scene)
    check_pass_folder(root, expected_passes=4, keyframes=3)
    passes_after = find_child(root, "MultiViewReconPasses_")
    new_pass_names = [c.get("name") for c in passes_after.get("children", [])]
    check(new_pass_names[:3] == old_pass_names and
          len(new_pass_names) == 4 and
          new_pass_names[3].startswith("MultiViewReconPass_K4_"),
          f"Continue must append only the new DB pass node: {new_pass_names}")
    studio = gui.studio_state()
    check(studio.get("passCount") == 4 and
          studio.get("currentIndex") == studio_before.get("currentIndex") and
          studio.get("autoSaved") is True and
          studio.get("loopStateReused") is True and
          studio.get("continueMode") == "resume_state",
          f"continued studio state: {studio}")
    check_npz(run_dir / "keyframes_K_stop.npz", 3, 336, 512, 4,
              frame_labels)
    check_npz(run_dir / "keyframes_K3.npz", 3, 336, 512, 3,
              frame_labels)
    check_trajectory_npz(run_dir / "trajectory.npz", [0, 1, 2], 3, 4)
    check_tum(run_dir / "trajectory_tum.txt", 3)
    check_glb(run_dir / "scene.glb", 3, slam=True)
    summary = json.loads((run_dir / "summary.json").read_text())
    check(summary.get("stop_step") == 4 and
          summary.get("max_steps") == 4 and
          summary.get("decoded_steps") == [1, 2, 3, 4],
          f"continued summary.json: {summary}")
    studio = gui.studio_state("rpcSetPlaying", [False])
    studio = gui.studio_state("rpcSetPass", [3])
    check(studio.get("passCount") == 4 and
          studio.get("currentStep") == 4 and
          studio.get("isStop") is True and
          studio.get("morePasses") == 1 and
          studio.get("continueEnabled") is True,
          f"continued studio state: {studio}")
    return {"views": 3, "passes": 4, "exports": 5,
            "auto_save_dir": str(run_dir)}


def scenario_slam_video(gui, args, out_dir, video):
    offset = gui.log_offset()
    config = {
        "variant": "loopmap",
        "model": args.model,
        "device": "auto",
        "images": [],
        "video": str(video),
        "mode": "slam",
        "decodeAll": True,
        "maxSteps": 2,
        "cutoff": 0.0,
        "patience": 1,
        "autoSave": False,
        "maxKeyframes": 4,
        "tokenBudget": 1147968,
        "slamFps": 20,
        "keyframeHz": 0,
        "minKeyframeHz": 0,
    }
    gui.start_loopmap(config, offset)
    slice_text = gui.run_since(offset)
    check("SLAM keyframes: 8 frames" in slice_text and
          "stride 3, 4 keyframes" in slice_text,
          "unexpected SLAM keyframe selection log")
    check("the other 4 frames' cameras are interpolated" in slice_text,
          "interpolation summary missing")
    check("timestamp source: video_pts" in slice_text,
          "video presentation timestamp source missing")
    scene = gui.scene_list()
    root = root_group(scene)
    check_pass_folder(root, expected_passes=2, keyframes=4)
    trajectory = find_child(root, "MultiViewReconTrajectory_")
    check(trajectory is not None and trajectory.get("type") == "POLYLINE",
          "MultiViewReconTrajectory_* polyline missing")
    vertices = (trajectory.get("children") or [{}])[0]
    check(vertices.get("point_count") == 8,
          f"trajectory vertices {vertices.get('point_count')}")
    studio = gui.studio_state()
    check(studio.get("loopSlam") is True and
          studio.get("sourceFrames") == 8 and
          studio.get("keyframes") == 4 and
          studio.get("timestamps") == 8 and
          studio.get("passCount") == 2 and
          studio.get("passTrajectoryCount") == 2 and
          studio.get("visiblePassTrajectory") ==
          studio.get("currentIndex") and
          studio.get("hasGtTrajectory") is False,
          f"SLAM studio state: {studio}")
    gui.studio_state("rpcSetPlaying", [False])
    gui.studio_state("rpcSetPass", [1])
    studio = gui.studio_state()
    check(studio.get("visiblePassTrajectory") == 1,
          f"SLAM pass trajectory switch: {studio}")
    exports = out_dir / "exports_slam"
    traj_npz = exports / "trajectory.npz"
    tum_path = exports / "trajectory_tum_K_stop.txt"
    npz_path = exports / "K_stop_slam.npz"
    glb_path = exports / "scene_K_stop_slam.glb"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["trajectory_npz", str(traj_npz)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["tum", str(tum_path)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["npz", str(npz_path)])
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["glb", str(glb_path)])
    check_trajectory_npz(traj_npz, [0, 3, 6, 7], 8, 2)
    check_tum(tum_path, 8,
              timestamps=[float(i) * 0.5 for i in range(8)])
    check_npz(npz_path, 4, 336, 512, 2,
              ["000000", "000003", "000006", "000007"],
              expect_keyframes=[0, 3, 6, 7])
    check_glb(glb_path, 4, slam=True)
    gui.studio_state("rpcSetShowCameras", [False])
    nocam_glb = exports / "scene_K_stop_slam_nocam.glb"
    gui.invoke("MultiViewReconLoopStudio", "rpcExportPass",
               ["glb", str(nocam_glb)])
    time.sleep(0.3)
    check(nocam_glb.is_file() and
          glb_mesh_names(nocam_glb) == ["points"],
          f"SLAM show-cameras off GLB meshes: {glb_mesh_names(nocam_glb)}")
    gui.studio_state("rpcSetShowCameras", [True])
    return {"source_frames": 8, "keyframes": [0, 3, 6, 7], "passes": 2}


def scenario_video_reconstruction(gui, args, out_dir, video):
    offset = gui.log_offset()
    config = {
        "variant": "loopmap",
        "model": args.model,
        "device": "auto",
        "images": [],
        "video": str(video),
        "mode": "reconstruction",
        "videoFps": 0.5,
        "decodeAll": False,
        "decodeSteps": "1",
        "maxSteps": 2,
        "cutoff": 0.0,
        "patience": 1,
        "autoSave": False,
    }
    gui.start_loopmap(config, offset)
    slice_text = gui.run_since(offset)
    check("Sampling loop8.mp4 at 0.5 frames/s" in slice_text,
          "video fps sampling log missing")
    check("over 2 frames" in slice_text,
          "8 frames at 2 fps sampled at 0.5 fps must yield 2 views")
    scene = gui.scene_list()
    root = root_group(scene)
    check_pass_folder(root, expected_passes=2, keyframes=2)
    studio = gui.studio_state()
    check(studio.get("passCount") == 2 and studio.get("loopSlam") is False
          and studio.get("passTrajectoryCount") == 2 and
          studio.get("visiblePassTrajectory") ==
          studio.get("currentIndex") and
          studio.get("hasGtTrajectory") is False,
          f"video reconstruction studio state: {studio}")
    return {"views": 2, "passes": 2}


def scenario_single_pass(gui, args, out_dir, video):
    """Single decoded K_stop pass (upstream default decode_all=False):
    Play stays disabled like the upstream viewer, but the pass entities and
    display/camera/filter controls remain usable and a resume hint is logged."""
    offset = gui.log_offset()
    config = {
        "variant": "loopmap",
        "model": args.model,
        "device": "auto",
        "images": [],
        "video": str(video),
        "mode": "reconstruction",
        "videoFps": 0.5,
        "decodeAll": False,
        "maxSteps": 1,
        "cutoff": 0.0,
        "patience": 1,
        "autoSave": False,
    }
    gui.start_loopmap(config, offset)
    scene = gui.scene_list()
    root = root_group(scene)
    check_pass_folder(root, expected_passes=1, keyframes=2)
    merged = find_child(root, "MultiViewRecon_")
    check(merged is not None and merged.get("visible") is False,
          "single-pass merged cloud must be unchecked while the studio shows "
          "the pass cloud")
    studio = gui.studio_state()
    check(studio.get("passCount") == 1 and
          studio.get("loopSlam") is False and
          studio.get("passTrajectoryCount") == 1 and
          studio.get("visiblePassTrajectory") ==
          studio.get("currentIndex") and
          studio.get("hasGtTrajectory") is False,
          f"single-pass studio state: {studio}")
    check(studio.get("playEnabled") is False,
          "Play must stay disabled with a single decoded pass")
    check(studio.get("filtersEnabled") is True and
          studio.get("camerasControlEnabled") is True,
          f"single-pass display/filter controls must stay enabled: {studio}")
    check(studio.get("visibleCameraSensors", 0) > 0,
          f"single-pass cameras must be visible: {studio}")
    studio = gui.studio_state("rpcSetFilters", [{
        "maskSky": False, "filterBlack": False,
        "filterWhite": False, "filterEdges": False}])
    preview_points = studio.get("displayedPoints", 0)
    check(preview_points > 0, f"single-pass displayed points: {studio}")
    studio = gui.studio_state("rpcSetFilters", [{"filterEdges": True}])
    check(0 < studio.get("displayedPoints", 0) <= preview_points,
          f"single-pass edge filter: {studio}")
    studio = gui.studio_state("rpcSetFilters", [{"filterEdges": False}])
    check(studio.get("displayedPoints") == preview_points,
          f"single-pass filter restore: {studio}")
    check("Decode all passes" in gui.run_since(offset),
          "single-pass iteration playback hint missing from the log")
    return {"views": 2, "passes": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpc-url",
                        default=os.environ.get("ACV_RPC_URL",
                                               "ws://127.0.0.1:6001"))
    parser.add_argument("--cli", default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--out",
                        default=str(REPO_ROOT /
                                    "build_app/Testing/loopmap_gui_e2e"))
    parser.add_argument("--model", default="loopmap-q8_0.gguf")
    parser.add_argument(
        "--images-dir",
        default=os.path.expanduser(
            "~/cloudViewer_data/extract/multi_view_recon_test_data/"
            "courtyard/images"))
    parser.add_argument("--video", default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    args.images_dir = pathlib.Path(args.images_dir).expanduser()
    out_dir = pathlib.Path(args.out).resolve()
    try:
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise Skip("numpy is required to validate the NPZ exports")
        cli = find_cli(args.cli)
        log_file = find_log(args.log_file)
        if not args.images_dir.is_dir():
            raise Skip(f"images directory not found: {args.images_dir}")
        gui = Gui(cli, args.rpc_url, log_file, args.timeout)
        try:
            gui.scene_list()
        except Exception as error:
            raise Skip(f"GUI RPC unreachable at {args.rpc_url}: {error}")
        model_cache = pathlib.Path(
            os.path.expanduser(
                "~/cloudViewer_data/extract/multi_view_recon_models")) / \
            args.model
        if not model_cache.is_file() and not pathlib.Path(args.model).is_file():
            raise Skip(f"model not cached: {model_cache}")
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.video:
            video = pathlib.Path(args.video).expanduser()
            if not video.is_file():
                raise Skip(f"video not found: {video}")
        else:
            video = ensure_video(args.images_dir, out_dir)
        gui.cli_json(["ui", "trigger-action", ACTION_TEXT])
        gui.dialog_state()
        result = {
            "reconstruction": scenario_reconstruction(gui, args, out_dir),
            "slam_video": scenario_slam_video(gui, args, out_dir, video),
            "video_reconstruction": scenario_video_reconstruction(
                gui, args, out_dir, video),
            "single_pass": scenario_single_pass(gui, args, out_dir, video),
        }
        print(json.dumps({
            "status": "pass",
            "rpc_url": args.rpc_url,
            "log_file": str(log_file),
            "out": str(out_dir),
            "scenarios": result,
        }, indent=2))
        return 0
    except Skip as skip:
        print(json.dumps({"status": "skip", "reason": str(skip)}))
        return 77
    except Failure as failure:
        print(json.dumps({"status": "fail", "reason": str(failure)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
