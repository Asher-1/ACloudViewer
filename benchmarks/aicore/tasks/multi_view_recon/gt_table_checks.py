#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Real-model ground-truth table checks for all multi_view_recon architectures.

Runs the shipped ACloudViewer headless command (-MULTI_VIEW_RECONSTRUCT) on
the courtyard WAI scene for one representative q8_0 model of every published
architecture (vggt_omega, vggt, mapanything, pi3, pi3x, pi4, dust3r, moge2,
moge3, loopmap) and validates:

  * the aligned console evaluation table (title, matched views, sections and
    architecture-specific skipped/n-a lines, optional Mask/Normal Head
    sections, LoopMap per-pass evolution rows with [K_stop check] marker);
  * the RESULT_JSON accuracy_metrics groups against the architecture's
    expected metric applicability (pose / intrinsics / ray / mask / normal /
    loop_passes);
  * finite, sane numeric values in every applicable metric group and that the
    console prints the 4-significant-digit table values;
  * optionally, when the GUI worker harness is built, pi4 tracking enabled
    through the worker settings prints the Tracking (pi4) table and
    RESULT_JSON accuracy_metrics.tracking.chamfer.

Usage:
  python3 benchmarks/aicore/tasks/multi_view_recon/gt_table_checks.py \
      --build build_app --device cuda --out /tmp/gt_tables.json \
      [--models vggt-1b-q8_0.gguf pi4-q8_0.gguf ...]

Exit codes: 0 all checked rows pass, 1 a row failed, 77 missing prerequisites
(scene, model files, or binary).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

SKIP = 77

# (architecture in RESULT_JSON, default q8_0 model file, views on courtyard)
DEFAULT_MODELS = (
    ("vggt_omega", "vggt-omega-1b-512-q8_0.gguf", 3),
    ("vggt", "vggt-1b-q8_0.gguf", 3),
    ("mapanything", "mapanything-q8_0.gguf", 3),
    ("pi3", "pi3-q8_0.gguf", 3),
    ("pi3x", "pi3x-q8_0.gguf", 3),
    ("pi4", "pi4-q8_0.gguf", 3),
    ("dust3r", "dust3r-q8_0.gguf", 2),
    ("moge2", "moge2-q8_0.gguf", 1),
    ("moge3", "moge3-q8_0.gguf", 1),
    ("loopmap", "loopmap-q8_0.gguf", 3),
)

ARCH_KEYS = {
    "vggt-omega-1b-512-q8_0.gguf": "vggt_omega",
    "vggt-omega-1b-416-reproduce-q8_0.gguf": "vggt_omega",
    "vggt-omega-1b-256-text-q8_0.gguf": "vggt_omega",
    "vggt-1b-q8_0.gguf": "vggt",
    "mapanything-q8_0.gguf": "mapanything",
    "pi3-q8_0.gguf": "pi3",
    "pi3x-q8_0.gguf": "pi3x",
    "pi4-q8_0.gguf": "pi4",
    "dust3r-q8_0.gguf": "dust3r",
    "moge2-q8_0.gguf": "moge2",
    "moge3-q8_0.gguf": "moge3",
    "loopmap-q8_0.gguf": "loopmap",
}

# Per-architecture metric applicability.
EXPECT = {
    "vggt_omega":
        dict(pose=True,
             intrinsics=True,
             ray=False,
             mask=False,
             normal=False,
             loop=False,
             resize=None),
    "vggt":
        dict(pose=True,
             intrinsics=True,
             ray=False,
             mask=False,
             normal=False,
             loop=False,
             resize=None),
    "mapanything":
        dict(pose=True,
             intrinsics=True,
             ray=True,
             mask=True,
             normal=False,
             loop=False,
             resize=None),
    "pi3":
        dict(pose=True,
             intrinsics=False,
             ray=False,
             mask=False,
             normal=False,
             loop=False,
             resize=None),
    "pi3x":
        dict(pose=True,
             intrinsics=False,
             ray=False,
             mask=False,
             normal=False,
             loop=False,
             resize=None),
    "pi4":
        dict(pose=True,
             intrinsics=False,
             ray=False,
             mask=False,
             normal=False,
             loop=False,
             resize=None),
    "dust3r":
        dict(pose=False,
             intrinsics=False,
             ray=False,
             mask=False,
             normal=False,
             loop=False,
             resize=None,
             pose_skip="skipped: pair-wise architecture has no global poses",
             cloud_title="Cloud (view-0 common frame, tau=0.05)",
             depth_note="pair-wise radial distance in view-0 common frame"),
    "moge2":
        dict(pose=False,
             intrinsics=True,
             ray=False,
             mask=True,
             normal=False,
             loop=False,
             resize=None,
             pose_skip="skipped: monocular / single-view input"),
    "moge3":
        dict(pose=False,
             intrinsics=True,
             ray=False,
             mask=True,
             normal=True,
             loop=False,
             resize=None,
             pose_skip="skipped: monocular / single-view input"),
    "loopmap":
        dict(pose=True,
             intrinsics=True,
             ray=False,
             mask=False,
             normal=False,
             loop=True,
             resize="crop_resize",
             memory_mode="offload"),
}

POS = "positive"
NEG = "negative"


def fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def skip(message: str) -> int:
    print(f"SKIP: {message}", file=sys.stderr)
    return SKIP


def app_data_root() -> Path:
    root = os.environ.get("CLOUDVIEWER_DATA_ROOT", "").strip()
    return (Path(root).expanduser() if root else Path.home() /
            "cloudViewer_data")


def resolve_scene(scene_arg: str | None) -> Path | None:
    candidates = []
    if scene_arg:
        candidates.append(Path(scene_arg).expanduser())
    else:
        root = app_data_root()
        candidates.append(root / "extract/multi_view_recon_test_data/courtyard")
    for candidate in candidates:
        if (candidate / "scene_meta.json").is_file() and (candidate /
                                                          "images").is_dir():
            return candidate
    if not scene_arg:
        root = app_data_root()
        archive_candidates = (
            root / "download/multi_view_recon_test_data/courtyard.zip",
            root / "download/courtyard.zip",
        )
        archive = next((path for path in archive_candidates if path.is_file()),
                       None)
        if archive is not None:
            target = root / "extract/multi_view_recon_test_data"
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zf:
                unsafe = [
                    name for name in zf.namelist()
                    if Path(name).is_absolute() or ".." in Path(name).parts
                ]
                if unsafe:
                    raise RuntimeError(
                        f"unsafe member in courtyard archive: {unsafe[0]}")
                zf.extractall(target)
            scene = target / "courtyard"
            if (scene / "scene_meta.json").is_file():
                return scene
    return None


def resolve_models_dir(models_arg: str | None) -> Path:
    if models_arg:
        return Path(models_arg).expanduser()
    return app_data_root() / "extract/multi_view_recon_models"


def sig4(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if value == 0.0:
        return "0"
    return f"{value:.4g}"


def metric_value(am: dict, group: str, name: str):
    section = am.get(group)
    if not isinstance(section, dict):
        return None
    value = section.get(name)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def expect_metric(am: dict,
                  group: str,
                  name: str,
                  required: bool,
                  failures: list[str],
                  bounds=None):
    value = metric_value(am, group, name)
    if required:
        if value is None:
            failures.append(
                f"accuracy_metrics.{group}.{name} must be a finite number "
                f"(got {am.get(group, {}).get(name)!r})")
            return None
        if bounds is not None:
            lo, hi = bounds
            if value < lo or (hi is not None and value > hi):
                failures.append(
                    f"accuracy_metrics.{group}.{name}={value} outside "
                    f"[{lo}, {hi}]")
        return value
    if value is not None:
        failures.append(
            f"accuracy_metrics.{group}.{name} must be null for this "
            f"architecture (got {value})")
    return None


def check_table(stdout: str, model_name: str, arch: str, views: int,
                gt_frames: int, exp: dict, am: dict,
                failures: list[str]) -> None:
    lines = stdout.splitlines()
    title = next(
        (line for line in lines if "MultiViewRecon Evaluation" in line), None)
    if title is None:
        failures.append("console table title is missing")
        return
    if "MultiViewRecon Evaluation \u2014 courtyard (" not in title:
        failures.append(f"unexpected table title: {title!r}")
    if model_name not in title:
        failures.append(f"table title does not name model {model_name!r}")
    if f"Arch {arch} | GT scene_meta.json" not in stdout:
        failures.append(f"table scene line missing Arch {arch} / GT meta")
    if f"Views {views}/{gt_frames} matched" not in stdout:
        failures.append(
            f"table matched views line missing Views {views}/{gt_frames}")
    if "Depth (scale-normalized by GT average distance)" not in stdout:
        failures.append("Depth section is missing")
    cloud_title = exp.get("cloud_title", "Cloud (camera-frame, tau=0.05)")
    if cloud_title not in stdout:
        failures.append(f"missing cloud section {cloud_title!r}")
    for row in ("AbsRel \u2193", "RMSE \u2193", "Chamfer \u2193",
                "F-Score@\u03c4 \u2191", "Normal Consistency \u2191"):
        if row not in stdout:
            failures.append(f"table row {row!r} is missing")

    if exp["pose"]:
        for row in ("ATE-RMSE \u2193", "AUC@5 (%) \u2191"):
            if row not in stdout:
                failures.append(f"pose row {row!r} is missing")
    else:
        pose_skip = exp.get("pose_skip",
                            "skipped: monocular / single-view input")
        if pose_skip not in stdout:
            failures.append(f"pose skip line {pose_skip!r} is missing")
        if "ATE-RMSE \u2193" in stdout:
            failures.append("pose rows must be skipped for this architecture")

    if exp["intrinsics"]:
        if "focal_rel_err \u2193" not in stdout:
            failures.append("intrinsics rows are missing")
        if "n/a (no predicted pixel intrinsics" in stdout:
            failures.append("unexpected intrinsics n/a line")
    else:
        if "n/a (no predicted pixel intrinsics for this model)" not in stdout:
            failures.append("intrinsics n/a line is missing")
        if "focal_rel_err \u2193" in stdout:
            failures.append("intrinsics rows must be absent")

    if exp["ray"]:
        if "Ray Directions" not in stdout or "Ray mean (deg) \u2193" not in stdout:
            failures.append("mapanything ray section is missing")
        if "ray-distance converted to z-depth" not in stdout:
            failures.append("mapanything depth convention note is missing")
    elif "Ray Directions" in stdout:
        failures.append("ray section must be absent for this architecture")

    if exp["mask"]:
        if "\u2500\u2500 Mask \u2500" not in stdout or "Mask IoU \u2191" not in stdout:
            failures.append("Mask section is missing")
    elif "\u2500\u2500 Mask \u2500" in stdout:
        failures.append("Mask section must be absent for this architecture")

    if exp["normal"]:
        if ("\u2500\u2500 Normal Head \u2500" not in stdout or
                "Normal Head \u2191" not in stdout):
            failures.append("Normal Head section is missing")
    elif "\u2500\u2500 Normal Head \u2500" in stdout:
        failures.append("Normal Head section must be absent")

    if "\u2500\u2500 Tracking (pi4) \u2500" in stdout:
        failures.append("Tracking section must be absent without tracking")

    if "depth_note" in exp and exp["depth_note"] not in stdout:
        failures.append(f"depth note {exp['depth_note']!r} is missing")

    if exp["loop"]:
        pass_lines = [
            line for line in lines if line.startswith("LoopMap pass ")
        ]
        if not pass_lines:
            failures.append("LoopMap pass evolution rows are missing")
        if not any("[K_stop \u2713]" in line for line in pass_lines):
            failures.append("LoopMap K_stop pass marker is missing")
        if "K_stop\u2193=" not in stdout:
            failures.append("LoopMap notes line is missing")
    else:
        if any(line.startswith("LoopMap pass ") for line in lines):
            failures.append("unexpected LoopMap pass rows")

    # Console values use 4 significant digits and match the JSON values.
    for group, name, label in (
        ("depth", "abs_rel", "AbsRel \u2193"),
        ("cloud", "chamfer", "Chamfer \u2193"),
        ("cloud", "fscore", "F-Score@\u03c4 \u2191"),
    ):
        value = metric_value(am, group, name)
        if value is None:
            continue
        pattern = re.escape(label) + r"\s+(\S+)"
        match = re.search(pattern, stdout)
        if match is None:
            failures.append(f"console row {label!r} not found")
        elif match.group(1) != sig4(value):
            failures.append(f"console {label} value {match.group(1)!r} != "
                            f"JSON 4-sig {sig4(value)!r}")


def check_metrics(am: dict, arch: str, views: int, gt_frames: int, exp: dict,
                  failures: list[str]) -> dict:
    if not isinstance(am, dict):
        failures.append("RESULT_JSON missing accuracy_metrics")
        return {}
    if am.get("architecture") != arch:
        failures.append(
            f"accuracy_metrics.architecture={am.get('architecture')!r}"
            f" != {arch!r}")
    if am.get("matched_views") != views:
        failures.append(f"accuracy_metrics.matched_views="
                        f"{am.get('matched_views')!r} != {views}")
    if am.get("gt_frames") != gt_frames:
        failures.append(f"accuracy_metrics.gt_frames="
                        f"{am.get('gt_frames')!r} != {gt_frames}")
    if not isinstance(am.get("protocol"), str) or not am["protocol"]:
        failures.append("accuracy_metrics.protocol is missing")
    for key in ("gt_scale_factor", "pred_scale_factor"):
        value = am.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(
                float(value)) or float(value) <= 0.0:
            failures.append(f"accuracy_metrics.{key} is invalid: {value!r}")

    summary = {}
    for name, bounds in (("abs_rel", (0.0, 1.0)), ("rmse", (0.0, None)),
                         ("log10", (0.0, None)), ("delta1", (0.0, 1.0)),
                         ("delta2", (0.0, 1.0)), ("delta3", (0.0, 1.0)),
                         ("inlier_1_03", (0.0, 1.0)), ("inlier_1_05", (0.0,
                                                                       1.0))):
        if bounds[1] is None:
            bounds = (bounds[0], float("inf"))
        summary[f"depth.{name}"] = expect_metric(am, "depth", name, True,
                                                 failures, bounds)
    for name in ("accuracy", "completeness", "chamfer", "normal_consistency"):
        summary[f"cloud.{name}"] = expect_metric(am, "cloud", name, True,
                                                 failures, (0.0, float("inf")))
    summary["cloud.fscore"] = expect_metric(am, "cloud", "fscore", True,
                                            failures, (0.0, 1.0))

    for name in ("ate_rmse", "ate_mean", "ate_median", "rpe_trans", "rpe_rot",
                 "auc_5", "auc_15", "auc_30"):
        expect_metric(am, "pose", name, exp["pose"], failures, (0.0, 1000.0))
    for name in ("focal_rel_err", "principal_point_err"):
        expect_metric(am, "intrinsics", name, exp["intrinsics"], failures,
                      (0.0, 1000.0))
    for name in ("mean_err_deg", "max_err_deg", "p90_err_deg"):
        expect_metric(am, "ray", name, exp["ray"], failures, (0.0, 180.0))
    summary["mask.iou"] = expect_metric(am, "mask", "iou", exp["mask"],
                                        failures, (0.0, 1.0))
    summary["normal.head_consistency"] = expect_metric(am, "normal",
                                                       "head_consistency",
                                                       exp["normal"], failures,
                                                       (0.0, 1.0))
    summary["tracking.chamfer"] = expect_metric(am, "tracking", "chamfer",
                                                False, failures, (0.0, None))

    passes = am.get("loop_passes")
    if exp["loop"]:
        if not isinstance(passes, list) or not passes:
            failures.append("accuracy_metrics.loop_passes is missing")
        else:
            last = passes[-1]
            if not isinstance(last, dict) or not last.get("is_kstop"):
                failures.append("last loop_passes entry is not K_stop")
            for item in passes:
                if not isinstance(item, dict) or "step" not in item:
                    failures.append("loop_passes entry missing step")
                    break
                if metric_value(item, "depth", "abs_rel") is None:
                    failures.append(
                        f"loop_passes step {item.get('step')} missing "
                        f"depth.abs_rel")
    elif passes is not None:
        failures.append("loop_passes must be absent for non-LoopMap models")
    return summary


def check_model(binary: Path, model_path: Path, arch: str, views: int,
                scene: Path, frames: list[dict], device: str,
                resize_override: str | None, out_dir: Path,
                timeout: int) -> tuple[dict, list[str]]:
    exp = EXPECT[arch]
    images = [scene / frame["image"] for frame in frames[:views]]
    row_dir = out_dir / model_path.stem
    row_dir.mkdir(parents=True, exist_ok=True)
    result_json = row_dir / "result.json"
    cmd = [str(binary), "-SILENT", "-NO_TIMESTAMP", "-MULTI_VIEW_RECONSTRUCT"]
    for image in images:
        cmd += ["IMAGE", str(image)]
    cmd += [
        "OUT_DIR",
        str(row_dir),
        "MODEL",
        str(model_path),
        "DEVICE",
        device,
        "CLOUD_PLY",
        str(row_dir / "cloud.ply"),
        "RESULT_JSON",
        str(result_json),
    ]
    resize = resize_override or exp.get("resize")
    if resize:
        cmd += ["RESIZE_MODE", resize]
    if exp.get("memory_mode"):
        cmd += ["MEMORY_MODE", exp["memory_mode"]]
    failures: list[str] = []
    try:
        proc = subprocess.run(cmd,
                              capture_output=True,
                              text=True,
                              encoding="utf-8",
                              errors="replace",
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "model": model_path.name,
            "architecture": arch
        }, [f"command failed: {exc}"]
    (row_dir / "stdout.txt").write_text(proc.stdout)
    (row_dir / "stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        failures.append(f"headless command exited {proc.returncode}: "
                        f"{proc.stderr.strip()[-400:]}")
        return {"model": model_path.name, "architecture": arch}, failures
    try:
        result = json.loads(result_json.read_text())
    except (OSError, ValueError) as exc:
        failures.append(f"cannot parse RESULT_JSON: {exc}")
        return {"model": model_path.name, "architecture": arch}, failures
    if result.get("architecture") != arch:
        failures.append(
            f"RESULT_JSON architecture={result.get('architecture')!r} != {arch!r}"
        )
    am = result.get("accuracy_metrics")
    summary = check_metrics(am if isinstance(am, dict) else {}, arch, views,
                            len(frames), exp, failures)
    check_table(proc.stdout, model_path.stem, arch, views, len(frames), exp,
                am if isinstance(am, dict) else {}, failures)
    return {
        "model": model_path.name,
        "architecture": arch,
        "views": views,
        "metrics": summary,
        "failures": failures,
    }, failures


def check_pi4_tracking(harness: Path, model_path: Path, scene: Path,
                       frames: list[dict], device: str, out_dir: Path,
                       timeout: int) -> tuple[dict, list[str]]:
    images = [scene / frame["image"] for frame in frames[:3]]
    cmd = [str(harness),
           str(model_path), device, "0", "-", "--tracking", "0"
          ] + [str(image) for image in images]
    try:
        proc = subprocess.run(cmd,
                              capture_output=True,
                              text=True,
                              encoding="utf-8",
                              errors="replace",
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"tracking": "pi4"}, [f"worker harness failed: {exc}"]
    failures: list[str] = []
    if proc.returncode != 0:
        failures.append(f"worker harness exited {proc.returncode}: "
                        f"{proc.stderr.strip()[-400:]}")
        return {"tracking": "pi4"}, failures
    if "\u2500\u2500 Tracking (pi4) \u2500" not in proc.stderr:
        failures.append("worker table missing Tracking (pi4) section")
    match = re.search(r"Track-3D Chamfer \u2193\s+(\S+)", proc.stderr)
    if match is None or match.group(1) == "n/a":
        failures.append("worker table missing Track-3D Chamfer value")
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        am = payload["result"]["accuracy_metrics"]
        value = metric_value(am, "tracking", "chamfer")
        if value is None:
            failures.append(
                "worker RESULT_JSON missing accuracy_metrics.tracking.chamfer")
        elif match is not None and match.group(1) != sig4(value):
            failures.append(f"worker Track-3D Chamfer {match.group(1)!r} != "
                            f"JSON 4-sig {sig4(value)!r}")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        failures.append(f"cannot parse worker output: {exc}")
    return {"tracking": "pi4", "failures": failures}, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build",
                        default="build_app",
                        help="Build tree containing bin/ACloudViewer")
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--scene-root", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models",
                        nargs="*",
                        default=None,
                        help="Model filenames or architecture names; "
                        "defaults to one q8_0 per architecture")
    parser.add_argument("--resize-mode",
                        default=None,
                        help="Override RESIZE_MODE for every model")
    parser.add_argument("--out", default=None, help="Optional JSON report path")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--skip-pi4-tracking", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build = Path(args.build).expanduser().resolve()
    binary = build / "bin/ACloudViewer"
    if not binary.is_file():
        return skip(f"ACloudViewer binary missing: {binary}")
    scene = resolve_scene(args.scene_root)
    if scene is None:
        return skip("courtyard WAI GT scene is not available")
    meta = json.loads((scene / "scene_meta.json").read_text())
    frames = meta.get("frames") or []
    if not frames:
        return skip("courtyard scene_meta.json has no frames")
    models_dir = resolve_models_dir(args.models_dir)
    if not models_dir.is_dir():
        return skip(f"model directory missing: {models_dir}")

    catalog = {
        filename: (arch, views) for arch, filename, views in DEFAULT_MODELS
    }
    requested = []
    if args.models:
        for token in args.models:
            if token in catalog:
                requested.append(token)
                continue
            arch_match = [
                filename for filename, (arch, _) in catalog.items()
                if arch == token
            ]
            if arch_match:
                requested.append(arch_match[0])
                continue
            if token in ARCH_KEYS:
                arch = ARCH_KEYS[token]
                filename = next(
                    name for name, (cand, _) in catalog.items() if cand == arch)
                requested.append(filename)
                continue
            return fail(f"unknown model/architecture token: {token}")
    else:
        requested = [filename for _, filename, _ in DEFAULT_MODELS]

    out_dir = (Path(args.out).parent
               if args.out else Path("/tmp/multi_view_recon_gt_tables"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    failures: list[str] = []
    attempted = 0
    missing = 0
    for filename in requested:
        arch, views = catalog[filename]
        model_path = models_dir / filename
        if not model_path.is_file():
            missing += 1
            print(f"SKIP {filename}: model not found")
            continue
        attempted += 1
        print(f"CHECK {arch}: {filename} ({views} view(s))")
        row, row_failures = check_model(binary, model_path, arch, views, scene,
                                        frames, args.device, args.resize_mode,
                                        out_dir, args.timeout)
        rows.append(row)
        if row_failures:
            failures.extend(f"{arch}: {message}" for message in row_failures)
            print(f"  FAIL ({len(row_failures)} issue(s))")
            for message in row_failures:
                print(f"    - {message}")
        else:
            metrics = row.get("metrics", {})
            print("  PASS abs_rel={} chamfer={} fscore={} mask={} normal={}".
                  format(
                      sig4(metrics.get("depth.abs_rel", float("nan"))),
                      sig4(metrics.get("cloud.chamfer", float("nan"))),
                      sig4(metrics.get("cloud.fscore", float("nan"))),
                      sig4(metrics.get("mask.iou", float("nan")))
                      if metrics.get("mask.iou") is not None else "n/a",
                      sig4(metrics.get("normal.head_consistency", float("nan")))
                      if metrics.get("normal.head_consistency") is not None else
                      "n/a"))

    harness = build / "bin/plugin_test/multi_view_recon_worker_parity_harness"
    pi4_model = models_dir / "pi4-q8_0.gguf"
    if (not args.skip_pi4_tracking and "pi4-q8_0.gguf" in requested and
            harness.is_file() and pi4_model.is_file()):
        print("CHECK pi4 tracking through the GUI worker harness")
        row, row_failures = check_pi4_tracking(harness, pi4_model, scene,
                                               frames, args.device, out_dir,
                                               args.timeout)
        rows.append(row)
        if row_failures:
            failures.extend(
                f"pi4-tracking: {message}" for message in row_failures)
            print(f"  FAIL ({len(row_failures)} issue(s))")
            for message in row_failures:
                print(f"    - {message}")
        else:
            print("  PASS Tracking (pi4) table and tracking.chamfer")

    if args.out:
        report = {
            "scene": str(scene),
            "device": args.device,
            "rows": rows,
            "failures": failures,
            "passed": not failures,
            "missing_models": missing,
        }
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")

    if attempted == 0:
        return skip("none of the requested models are cached")
    if failures:
        print(f"FAIL: {len(failures)} issue(s)", file=sys.stderr)
        return 1
    print(f"PASS: {attempted} architecture table check(s) passed" +
          (f", {missing} model(s) missing" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
