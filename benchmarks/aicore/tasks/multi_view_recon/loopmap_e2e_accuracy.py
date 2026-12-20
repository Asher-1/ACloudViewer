#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""End-to-end multi-view reconstruction accuracy gates.

Runs the shipped ACloudViewer headless reconstruction command on the official
upstream protocols and scores its raw outputs against ground truth. The
eth3d-multiview protocol is architecture-generic for posed models (LoopMap and
VGGT-Omega); the other protocols remain LoopMap-specific:

  eth3d-multiview  TDX-style official ETH3D multi-view protocol (default):
                   2-32 views over 66 (scene, view count) pairs, 14 sets per
                   pair = 924 sets (seed 777, 512x336, official MapAnything
                   random-walk covisibility sampling), aggregated per view
                   count then averaged with equal weight across view counts:
                   pointmap/depth AbsRel and inliers, ray-direction error,
                   pose ATE and AUC@1/5/30. This matches the LoopMap paper
                   Tab. 34 protocol composition; 2-view means are the least
                   favourable slice for the adaptive refinement loop.
  recon-alignment  loopmap-ggml recon_alignment_loopmap.py protocol:
                   13 ETH3D WAI scenes x 6 top-covisibility views at 512x336,
                   official MapAnything crop_resize GT, recon_lib depth and
                   camera-frame cloud metrics (AbsRel/RMSE/d1/chamfer/fscore).
  eth3d-130        legacy MapAnything ETH3D 130-set two-view slice (kept for
                   historical comparison; not the default gate).

The plugin is fed either the official pre-cropped 512x336 dataset frames
(prepared) or the original scene images with RESIZE_MODE crop_resize, plus
the selected memory schedule (default MEMORY_MODE auto, the shipped preset:
GPU resolves accelerate=balanced + balanced-auto chunk 65536 + W8A16, CPU
resolves all off) and precision
option (LOOP_F32_ACCURACY=1; LoopMap honors the F32-accuracy profile, while
VGGT-Omega keeps its production graph default), so the run exercises the
AICore runtime and the shared scene driver. For VGGT-Omega the K_stop checks
are not applicable and are omitted from the metrics and checks.

The ETH3D WAI scenes are resolved from --eth3d-data, then the pinned
loopmap-ggml reference checkout, and finally auto-filled from the shared
ACloudViewer test-data cache (the pinned multi_view_recon_test_data scene
archives, extracted as full WAI scenes when only the zip is cached).

Exit codes: 0 pass, 1 accuracy/check failure, 77 missing reference checkout,
ETH3D data, or Python prerequisites (skipped by validate_all).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

SKIP = 77

ETH3D_SCENES = ("courtyard", "delivery_area", "electro", "facade", "kicker",
                "meadow", "office", "pipes", "playground", "relief", "relief_2",
                "terrace", "terrains")
ETH3D_SAMPLE_ASSETS = {
    "courtyard": "querysplat-fixture-courtyard",
    **{
        name: f"multi-view-recon-eth3d-{name}" for name in ETH3D_SCENES if name != "courtyard"
    },
}
DEFAULT_VIEW_COUNTS = (2, 4, 8, 16, 24, 32)
DEFAULT_SETS_PER_PAIR = 14
UNIFIED_METRICS = ("pose_auc_1", "pose_auc_5", "pose_auc_30", "pose_ate_rmse",
                   "ray_dirs_err_deg", "depth_abs_rel",
                   "depth_inlier_thres_103", "pointmaps_abs_rel",
                   "pointmaps_inlier_thres_103")
# Absolute E2E bounds for the official 66-set local composition. LoopMap rows
# keep the original thresholds (upstream 66-set torch reference in
# loopmap-ggml fleet/pytorch_official_check.md); VGGT-Omega bounds are
# calibrated against its upstream 66-set torch row (pose_auc_1 43.21,
# pose_auc_5 79.00, pose_auc_30 95.73, pose_ate_rmse 0.00819, ray 0.6800,
# depth_abs_rel 0.0168, depth_inlier 0.8644, pointmaps_abs_rel 0.0253,
# pointmaps_inlier 0.8958) with the same degradation headroom. K_stop limits
# apply only to LoopMap.
ETH3D_MULTIVIEW_LIMITS = {
    "loopmap": (
        ("pose_auc_1", ">=", 78.0),
        ("pose_auc_5", ">=", 90.0),
        ("pose_auc_30", ">=", 97.0),
        ("pose_ate_rmse", "<=", 0.006),
        ("ray_dirs_err_deg", "<=", 0.30),
        ("depth_abs_rel", "<=", 0.016),
        ("depth_inlier_thres_103", ">=", 0.90),
        ("pointmaps_abs_rel", "<=", 0.020),
        ("pointmaps_inlier_thres_103", ">=", 0.92),
        ("k_stop_min", ">=", 1.0),
        ("k_stop_mean", "<=", 32.0),
    ),
    "vggt_omega": (
        ("pose_auc_1", ">=", 35.0),
        ("pose_auc_5", ">=", 72.0),
        ("pose_auc_30", ">=", 93.0),
        ("pose_ate_rmse", "<=", 0.012),
        ("ray_dirs_err_deg", "<=", 0.85),
        ("depth_abs_rel", "<=", 0.022),
        ("depth_inlier_thres_103", ">=", 0.80),
        ("pointmaps_abs_rel", "<=", 0.032),
        ("pointmaps_inlier_thres_103", ">=", 0.84),
    ),
}


def fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def skip(message: str) -> int:
    print(f"SKIP: {message}", file=sys.stderr)
    return SKIP


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True)
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def model_tier(model: Path) -> str:
    name = model.name.lower()
    for tier in ("f16", "q8_0", "f32", "q4_k"):
        if f"-{tier}." in name:
            return tier
    return "f16"


def backend_name(device: str) -> str:
    value = device.strip().lower()
    if value.startswith("cuda"):
        return "cuda"
    if value.startswith("vulkan"):
        return "vulkan"
    if value.startswith("metal"):
        return "metal"
    return "cpu"


def find_binary(args: argparse.Namespace) -> Path | None:
    candidates: list[Path] = []
    if args.aclouviewer:
        candidates.append(args.aclouviewer)
    if args.build:
        build = args.build
        candidates.extend([
            build / "bin" / "ACloudViewer",
            build / "bin" / "Release" / "ACloudViewer.exe",
            build / "bin" / "Release" / "ACloudViewer",
        ])
    if not args.build:
        repo = Path(__file__).resolve().parents[4]
        candidates.append(repo / "build_app" / "bin" / "ACloudViewer")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def first(value):
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def accuracy_metric(accuracy_metrics, group, name, context):
    """Read one finite plugin accuracy_metrics value or fail clearly."""
    if not isinstance(accuracy_metrics, dict):
        raise RuntimeError(f"{context}: RESULT_JSON missing accuracy_metrics")
    section = accuracy_metrics.get(group)
    if not isinstance(section, dict):
        raise RuntimeError(
            f"{context}: accuracy_metrics missing group {group!r}")
    value = section.get(name)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise RuntimeError(
            f"{context}: accuracy_metrics.{group}.{name} is not a finite "
            f"number: {value!r}")
    return float(value)


def relative_delta(value, reference):
    return abs(float(value) - float(reference)) / max(abs(float(reference)),
                                                      1e-9)


def metric_arrow(metric: str, op: str) -> str:
    """Direction arrow for console metric display: higher/lower is better."""
    if op in (">=", ">"):
        return "\u2191"
    if op in ("<=", "<"):
        return "\u2193"
    leaf = metric.rsplit("/", 1)[-1].lower()
    if any(token in leaf for token in ("err", "ate", "rmse", "chamfer", "rel")):
        return "\u2193"
    return "\u2191"


def _app_data_root() -> Path:
    root = os.environ.get("CLOUDVIEWER_DATA_ROOT", "").strip()
    return (Path(root).expanduser() if root else Path.home() /
            "cloudViewer_data")


def _eth3d_scene_complete(scene_root: Path) -> bool:
    meta_path = scene_root / "scene_meta.json"
    images = scene_root / "images"
    depth = scene_root / "depth"
    covisibility = scene_root / "covisibility"
    if not (meta_path.is_file() and images.is_dir() and depth.is_dir() and
            covisibility.is_dir()):
        return False
    try:
        frames = json.loads(meta_path.read_text()).get("frames") or []
    except (OSError, ValueError):
        return False
    if not frames:
        return False
    return (any(path.is_file() for path in images.iterdir()) and
            any(path.suffix.lower() == ".exr" for path in depth.iterdir()) and
            any(path.suffix == ".npy" for path in covisibility.rglob("*.npy")))


def _extract_eth3d_scene_zip(archive: Path, target_root: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        unsafe = [
            name for name in zf.namelist()
            if Path(name).is_absolute() or ".." in Path(name).parts
        ]
        if unsafe:
            raise RuntimeError(
                f"unsafe member in ETH3D archive {archive}: {unsafe[0]}")
        zf.extractall(target_root)


def auto_fill_eth3d_scene(scene: str, target_root: Path,
                          app_root: Path) -> bool:
    """Ensure one complete ETH3D WAI scene is present under target_root.

    Reuses the shared `multi_view_recon_test_data` scene archives (the same
    pinned assets the qMultiViewRecon plugin downloads). When only the zip is
    cached, the full WAI scene (images + depth + covisibility + scene_meta) is
    extracted here, so the multi-view protocol does not need the external
    reference checkout data tree.
    """
    scene_root = target_root / scene
    if _eth3d_scene_complete(scene_root):
        return True
    archive_candidates = (
        app_root / "download/multi_view_recon_test_data" / f"{scene}.zip",
        app_root / "download" / f"{scene}.zip",
    )
    archive = next((path for path in archive_candidates if path.is_file()),
                   None)
    if archive is None:
        try:
            import cloudViewer as cv
        except ImportError:
            return False
        asset = ETH3D_SAMPLE_ASSETS.get(scene)
        if not asset:
            return False
        try:
            cv.aicore.prepare_sample(asset, str(app_root))
        except Exception:  # noqa: BLE001
            return False
        archive = next((path for path in archive_candidates if path.is_file()),
                       None)
        if archive is None:
            return False
    target_root.mkdir(parents=True, exist_ok=True)
    _extract_eth3d_scene_zip(archive, target_root)
    return _eth3d_scene_complete(scene_root)


def resolve_eth3d_data(args, reference: Path, cpp: Path) -> tuple[Path, Path]:
    """Resolve the ETH3D WAI benchmark root and metadata directory.

    Explicit --eth3d-data wins; otherwise the pinned reference checkout's
    data tree is preferred when present, and finally the shared ACloudViewer
    test-data cache is auto-filled scene by scene.
    """
    explicit = getattr(args, "eth3d_data", None)
    if explicit:
        data_root = Path(explicit).expanduser().resolve()
    else:
        ref_root = cpp / "data/map-anything-benchmarking"
        ref_data = ref_root / "eth3d"
        ref_meta = ref_root / "metadata"
        if ((ref_data / "courtyard/scene_meta.json").is_file() and
            (ref_meta / "test/eth3d_scene_list_test.npy").is_file()):
            return ref_data, ref_meta
        app_root = _app_data_root()
        data_root = app_root / "extract/multi_view_recon_test_data"
        missing = [
            scene for scene in ETH3D_SCENES
            if not auto_fill_eth3d_scene(scene, data_root, app_root)
        ]
        if missing:
            raise FileNotFoundError(
                "ETH3D WAI benchmark scenes are unavailable (missing: "
                f"{', '.join(missing)}); pass --eth3d-data or prepare the "
                "multi_view_recon_test_data assets")
    if not data_root.is_dir():
        raise FileNotFoundError(f"ETH3D data root missing: {data_root}")
    explicit_meta = getattr(args, "eth3d_metadata", None)
    if explicit_meta:
        meta_dir = Path(explicit_meta).expanduser().resolve()
        if (meta_dir / "test/eth3d_scene_list_test.npy").is_file():
            return data_root, meta_dir
    scratch_text = getattr(args, "eth3d_meta_scratch", "")
    scratch = (Path(scratch_text) if scratch_text else Path(
        tempfile.mkdtemp(prefix="loopmap_eth3d_meta_")))
    meta_dir = scratch / "metadata"
    (meta_dir / "test").mkdir(parents=True, exist_ok=True)
    scenes = [
        scene for scene in ETH3D_SCENES
        if (data_root / scene / "scene_meta.json").is_file()
    ]
    if not scenes:
        raise FileNotFoundError(
            f"no ETH3D WAI scenes with scene_meta.json under {data_root}")
    np.save(meta_dir / "test/eth3d_scene_list_test.npy",
            np.array(scenes, dtype=object))
    return data_root, meta_dir


def invert_se3(T):
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def rigid_ate(gt_centers, est_centers):
    """Rigid (Horn/Kabsch) ATE mean and RMSE of two 3xN center arrays."""
    G = np.asarray(gt_centers, dtype=np.float64)
    P = np.asarray(est_centers, dtype=np.float64)
    gm = G.mean(0)
    pm = P.mean(0)
    cov = (P - pm).T @ (G - gm)
    U, _, Vh = np.linalg.svd(cov.T)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vh) < 0:
        S[2, 2] = -1
    R = U @ S @ Vh
    t = gm - R @ pm
    errors = np.linalg.norm(P @ R.T + t - G, axis=1)
    return float(errors.mean()), float(np.sqrt(np.mean(errors**2)))


def format_contract(pose_enc, depth, h, w):
    """MapAnything prediction contract: pose_enc (B,S,9) + z-depth -> views."""
    import torch
    from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera
    from mapanything_min.geometry import (
        convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap,
        convert_z_depth_to_depth_along_ray, depthmap_to_camera_frame,
        get_rays_in_camera_frame)
    from mapanything_min.metrics import mat_to_quat

    extrinsics, intrinsics = encoding_to_camera(pose_enc, (h, w))
    out = []
    for v in range(pose_enc.shape[1]):
        world_from_camera = closed_form_inverse_se3(extrinsics[:, v])
        k = intrinsics[:, v]
        depth_z = depth[:, v]
        pts3d_cam, _ = depthmap_to_camera_frame(depth_z, k)
        depth_along_ray = convert_z_depth_to_depth_along_ray(depth_z,
                                                             k).unsqueeze(-1)
        _, ray_dirs = get_rays_in_camera_frame(k,
                                               h,
                                               w,
                                               normalize_to_unit_sphere=True)
        cam_trans = world_from_camera[..., :3, 3]
        cam_quats = mat_to_quat(world_from_camera[..., :3, :3])
        pts3d = (convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
            ray_dirs, depth_along_ray, cam_trans, cam_quats))
        out.append({
            "pts3d": pts3d,
            "pts3d_cam": pts3d_cam,
            "ray_directions": ray_dirs,
            "depth_along_ray": depth_along_ray,
            "cam_trans": cam_trans,
            "cam_quats": cam_quats,
            "conf": torch.ones_like(depth_z),
        })
    return out


def dense_n_view_metrics(batch, preds, n_views):
    """Official mapanything dense-n-view metrics over n_views."""
    import torch
    from mapanything_min.benchmark_metrics import (
        get_all_info_for_metric_computation)
    from mapanything_min.metrics import (
        calculate_auc_np, evaluate_ate,
        l2_distance_of_unit_ray_directions_to_angular_error, m_rel_ae,
        se3_to_relative_pose_error, thresh_inliers)

    gt_info, pr_info, valid_masks = get_all_info_for_metric_computation(
        batch, preds)
    vals = {
        k: [] for k in ("pointmaps_abs_rel", "pointmaps_inlier_thres_103",
                       "z_depth_abs_rel", "z_depth_inlier_thres_103",
                       "ray_dirs_err_deg")
    }
    gt_poses, pr_poses = [], []
    for v in range(n_views):
        vm = valid_masks[v][0].numpy()
        vals["pointmaps_abs_rel"].append(
            m_rel_ae(gt_info["pts3d"][v][0].numpy(),
                     pr_info["pts3d"][v][0].numpy(), vm))
        vals["pointmaps_inlier_thres_103"].append(
            thresh_inliers(gt=gt_info["pts3d"][v][0].numpy(),
                           pred=pr_info["pts3d"][v][0].numpy(),
                           mask=vm,
                           thresh=1.03))
        vals["z_depth_abs_rel"].append(
            m_rel_ae(gt_info["z_depths"][v][0].numpy(),
                     pr_info["z_depths"][v][0].numpy(), vm))
        vals["z_depth_inlier_thres_103"].append(
            thresh_inliers(gt=gt_info["z_depths"][v][0].numpy(),
                           pred=pr_info["z_depths"][v][0].numpy(),
                           mask=vm,
                           thresh=1.03))
        l2 = torch.norm(gt_info["ray_directions"][v][0] -
                        pr_info["ray_directions"][v][0],
                        dim=-1)
        vals["ray_dirs_err_deg"].append(
            float(
                l2_distance_of_unit_ray_directions_to_angular_error(l2).mean()))
        gt_poses.append(gt_info["poses"][v][0])
        pr_poses.append(pr_info["poses"][v][0])
    ate = float(evaluate_ate(gt_traj=gt_poses, est_traj=pr_poses))
    rr, tt = se3_to_relative_pose_error(torch.stack(pr_poses),
                                        torch.stack(gt_poses), n_views)
    rr_np = rr.cpu().numpy()
    tt_np = tt.cpu().numpy()
    out = {k: float(np.mean(v)) for k, v in vals.items()}
    out["depth_abs_rel"] = out["z_depth_abs_rel"]
    out["depth_inlier_thres_103"] = out["z_depth_inlier_thres_103"]
    out["pose_ate_rmse"] = ate
    out["pose_auc_1"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=1)[0] * 100)
    out["pose_auc_5"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=5)[0] * 100)
    out["pose_auc_30"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=30)[0] * 100)
    return out


def resolve_eth3d_image(batch_view, data_root: Path) -> Path:
    label = first(batch_view["label"])
    instance = first(batch_view["instance"])
    candidate = data_root / label / instance
    if candidate.is_file():
        return candidate
    for suffix in (".png", ".jpg", ".jpeg"):
        alt = candidate.with_suffix(suffix)
        if alt.is_file():
            return alt
    meta = json.loads((data_root / label / "scene_meta.json").read_text())
    stem = Path(instance).name
    for frame in meta["frames"]:
        if frame.get("frame_name") == stem:
            return data_root / label / frame["image"]
    raise FileNotFoundError(f"cannot resolve original image {label}/{instance}")


def run_plugin(binary: Path,
               model: Path,
               images: list[str],
               work: Path,
               device: str,
               memory_mode: str,
               f32_accuracy: bool,
               resize_mode: str = "crop_resize",
               quantize_weights: int = -1):
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "raw"
    raw.mkdir(exist_ok=True)
    cmd = [
        str(binary),
        "-SILENT",
        "-NO_TIMESTAMP",
        "-MULTI_VIEW_RECONSTRUCT",
    ]
    for image in images:
        cmd += ["IMAGE", str(image)]
    cmd += [
        "OUT_DIR",
        str(work),
        "MODEL",
        str(model),
        "DEVICE",
        device,
        "RESIZE_MODE",
        resize_mode,
        "MEMORY_MODE",
        memory_mode,
        "LOOP_F32_ACCURACY",
        "1" if f32_accuracy else "0",
        "RAW_OUTPUT_DIR",
        str(raw),
        "CLOUD_PLY",
        str(work / "cloud.ply"),
        "RESULT_JSON",
        str(work / "result.json"),
    ]
    if quantize_weights >= 0:
        cmd += ["QUANTIZE_WEIGHTS", "1" if quantize_weights else "0"]
    proc = subprocess.run(cmd,
                          capture_output=True,
                          text=True,
                          timeout=3600,
                          check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ACloudViewer failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    res = json.loads((work / "result.json").read_text(encoding="utf-8"))
    if res.get("resize_mode") != resize_mode:
        raise RuntimeError(
            f"result resize_mode {res.get('resize_mode')!r} != {resize_mode!r}")
    if (res.get("architecture") == "loopmap" or
            isinstance(res.get("loop"), dict)) and \
            res.get("loop_memory_mode") != memory_mode:
        raise RuntimeError(
            f"result loop_memory_mode {res.get('loop_memory_mode')!r} != "
            f"{memory_mode!r}")
    return res, raw


def load_imports(reference: Path):
    cpp = reference / "cpp_ggml"
    for rel in ("scripts/vendor/mapanything_min/__init__.py",
                "scripts/recon_lib.py"):
        if not (cpp / rel).is_file():
            raise FileNotFoundError(f"missing upstream reference module {rel}")
    sys.path.insert(0, str(cpp / "scripts"))
    sys.path.insert(0, str(cpp / "scripts" / "vendor"))
    sys.path.insert(0, str(reference))
    try:
        import torch  # noqa: F401
        from mapanything_min import benchmark_metrics  # noqa: F401
        from mapanything_min import cropping  # noqa: F401
        from mapanything_min import metrics as map_metrics  # noqa: F401
        from loopmap.utils import camera as loop_camera  # noqa: F401
        import recon_lib  # noqa: F401
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(f"missing Python dependency: {exc}") from exc
    return cpp


def recon_alignment(args, binary: Path, reference: Path, cpp: Path,
                    report: dict) -> tuple[dict, list[dict]]:
    from mapanything_min.cropping import crop_resize_if_necessary
    from recon_lib import (cloud_metrics, depth_metrics, load_wai_scene,
                           load_wai_view, top_covisibility_window,
                           unproject_depth)

    data_root, meta_dir = resolve_eth3d_data(args, reference, cpp)
    scene_meta = meta_dir / "test/eth3d_scene_list_test.npy"
    if not scene_meta.is_file():
        raise FileNotFoundError(f"ETH3D scene list missing: {scene_meta}")
    scenes = [str(x) for x in np.load(scene_meta, allow_pickle=True)]
    all_scenes = list(scenes)
    if args.scenes != "all":
        wanted = [
            item.strip() for item in args.scenes.split(",") if item.strip()
        ]
        unknown = sorted(set(wanted) - set(scenes))
        if unknown:
            raise ValueError(f"unknown scenes: {', '.join(unknown)}")
        scenes = wanted
    full_reference_scope = set(scenes) == set(all_scenes)
    rw, rh = 512, 336
    per_scene = []
    metric_keys = ("AbsRel", "RMSE", "d1", "chamfer", "fscore", "accuracy",
                   "completeness")
    scene_key_map = {
        "AbsRel": "scene_absrel",
        "RMSE": "scene_rmse",
        "d1": "scene_d1",
        "chamfer": "scene_chamfer",
        "fscore": "scene_fscore",
        "accuracy": "scene_accuracy",
        "completeness": "scene_completeness",
    }
    plugin_keys = {
        "AbsRel": ("depth", "abs_rel"),
        "RMSE": ("depth", "rmse"),
        "d1": ("depth", "delta1"),
        "chamfer": ("cloud", "chamfer"),
        "fscore": ("cloud", "fscore"),
        "accuracy": ("cloud", "accuracy"),
        "completeness": ("cloud", "completeness"),
    }
    agg_rows = {key: [] for key in metric_keys}
    plugin_agg_rows = {key: [] for key in metric_keys}
    plugin_ate_rows = []
    reference_ate_rows = []
    plugin_max_delta = {key: 0.0 for key in metric_keys}
    plugin_max_ate_delta = 0.0
    k_stops = []
    with tempfile.TemporaryDirectory(prefix="loopmap_recon_align_") as tmp:
        tmp_root = Path(tmp)
        for scene in scenes:
            scene_root = data_root / scene
            meta, cov = load_wai_scene(scene_root)
            frames = meta["frames"]
            window = top_covisibility_window(cov, args.views)
            image_paths, gt_depths, gt_ks, gt_poses = [], [], [], []
            for idx in window:
                frame = frames[idx]
                img, depth, intrinsics, pose = load_wai_view(scene_root, frame)
                image_path = scene_root / frame["image"]
                if not image_path.is_file():
                    raise FileNotFoundError(f"missing scene image {image_path}")
                image_paths.append(str(image_path))
                img_p, depth_p, k_p = crop_resize_if_necessary(
                    image=img,
                    resolution=(rw, rh),
                    depthmap=depth,
                    intrinsics=intrinsics,
                    additional_quantities=None)
                if img_p.size != (rw, rh):
                    raise RuntimeError(
                        f"{scene}: official crop GT size {img_p.size} != "
                        f"{(rw, rh)}")
                gt_depths.append(np.asarray(depth_p, dtype=np.float32))
                gt_ks.append(np.asarray(k_p, dtype=np.float32))
                gt_poses.append(np.asarray(pose, dtype=np.float64))
            res, raw = run_plugin(binary, args.model, image_paths,
                                  tmp_root / scene,
                                  args.device, args.memory_mode,
                                  bool(args.f32_accuracy), "crop_resize",
                                  args.quantize_weights)
            h, w = int(res["height"]), int(res["width"])
            if (w, h) != (rw, rh):
                raise RuntimeError(
                    f"{scene}: plugin grid {w}x{h} != official {rw}x{rh}")
            depth = np.fromfile(raw / "depth.bin",
                                dtype=np.float32).reshape(len(window), h, w)
            row = {}
            s = depth.shape[0]
            valids = [gt_depths[i] > 1e-3 for i in range(s)]
            gt_pts = [unproject_depth(gt_depths[i], gt_ks[i]) for i in range(s)]

            def avg_dis(pts_list):
                return float(
                    np.mean([
                        np.linalg.norm(p.reshape(-1, 3)[v.reshape(-1)],
                                       axis=1).mean()
                        for p, v in zip(pts_list, valids)
                    ]))

            gt_factor = avg_dis(gt_pts)
            pts = [unproject_depth(depth[i], gt_ks[i]) for i in range(s)]
            factor = avg_dis(pts)
            aligned = depth * (gt_factor / factor)
            rows = []
            for i in range(s):
                dm = depth_metrics(gt_depths[i] / gt_factor,
                                   aligned[i] / gt_factor, valids[i])
                cm = cloud_metrics(gt_pts[i] / gt_factor,
                                   unproject_depth(depth[i], gt_ks[i]) / factor,
                                   valids[i])
                rows.append({**dm, **cm})
            for key in metric_keys:
                value = float(np.nanmean([r[key] for r in rows]))
                row[scene_key_map[key]] = value
                agg_rows[key].append(value)

            # Plugin accuracy_metrics (RESULT_JSON) must agree with the
            # recon_lib reference protocol within 5% on every scene.
            accuracy = res.get("accuracy_metrics")
            if not isinstance(accuracy, dict):
                raise RuntimeError(
                    f"{scene}: RESULT_JSON missing accuracy_metrics for a WAI "
                    f"GT scene")
            if int(accuracy.get("matched_views", 0)) != len(window):
                raise RuntimeError(
                    f"{scene}: accuracy_metrics matched_views "
                    f"{accuracy.get('matched_views')!r} != {len(window)}")
            for key, (group, name) in plugin_keys.items():
                plugin_value = accuracy_metric(accuracy, group, name, scene)
                row[f"plugin_{key}"] = plugin_value
                plugin_agg_rows[key].append(plugin_value)
                plugin_max_delta[key] = max(
                    plugin_max_delta[key],
                    relative_delta(plugin_value, row[scene_key_map[key]]))

            # Independent pose ATE reference (ETH3D avg-dis normalization +
            # Horn rigid alignment) from the raw c2w / world-point exports.
            c2w_path = raw / "camera_to_world.bin"
            if not c2w_path.is_file():
                raise RuntimeError(f"{scene}: missing {c2w_path.name}")
            pred_c2w = np.fromfile(c2w_path, dtype=np.float32).reshape(
                s, 4, 4).astype(np.float64)
            raw_points = np.fromfile(raw / "points.bin",
                                     dtype=np.float32).reshape(s, h, w, 3)
            gt_inv0 = invert_se3(gt_poses[0])
            pred_inv0 = invert_se3(pred_c2w[0])
            sum_gt = 0.0
            sum_pred = 0.0
            count = 0
            gt_rel, pred_rel = [], []
            for i in range(s):
                grel = gt_inv0 @ gt_poses[i]
                prel = pred_inv0 @ pred_c2w[i]
                gt_rel.append(grel)
                pred_rel.append(prel)
                valid = gt_depths[i] > 1e-3
                gcam = unproject_depth(gt_depths[i],
                                       gt_ks[i]).astype(np.float64)
                gw = gcam @ grel[:3, :3].T + grel[:3, 3]
                sum_gt += float(np.linalg.norm(gw[valid], axis=1).sum())
                pw = raw_points[i].astype(np.float64)
                pw0 = pw @ pred_inv0[:3, :3].T + pred_inv0[:3, 3]
                finite = np.isfinite(pw0).all(axis=-1)
                sum_pred += float(
                    np.linalg.norm(pw0[valid & finite], axis=1).sum())
                count += int(valid.sum())
            if count == 0:
                raise RuntimeError(f"{scene}: no valid GT pixels for ATE")
            gt_norm = max(sum_gt / (count + 1e-8), 1e-8)
            pred_norm = max(sum_pred / (count + 1e-8), 1e-8)
            gt_centers = [rel[:3, 3] / gt_norm for rel in gt_rel]
            pred_centers = [rel[:3, 3] / pred_norm for rel in pred_rel]
            _, ref_ate_rmse = rigid_ate(gt_centers, pred_centers)
            plugin_ate_rmse = accuracy_metric(accuracy, "pose", "ate_rmse",
                                              scene)
            row["ref_ATE"] = ref_ate_rmse
            row["plugin_ATE"] = plugin_ate_rmse
            plugin_ate_rows.append(plugin_ate_rmse)
            reference_ate_rows.append(ref_ate_rmse)
            plugin_max_ate_delta = max(
                plugin_max_ate_delta,
                relative_delta(plugin_ate_rmse, ref_ate_rmse))
            k_stop = int(res.get("loop", {}).get("stop_step") or 0)
            k_stops.append(k_stop)
            row["scene"] = scene
            row["scene_k_stop"] = k_stop
            per_scene.append(row)
            print(
                f"  {scene}: AbsRel\u2193={row['scene_absrel']:.6f} "
                f"chamfer\u2193={row['scene_chamfer']:.6f} "
                f"fscore\u2191={row['scene_fscore']:.6f} K_stop\u2193={k_stop}",
                flush=True)
            if (raw.parent / "cloud.ply").exists():
                (raw.parent / "cloud.ply").unlink()
    metrics = {key: float(np.mean(agg_rows[key])) for key in metric_keys}
    metrics["k_stop_mean"] = float(np.mean(k_stops)) if k_stops else 0.0
    checks = []
    limits = [
        ("AbsRel", "<=", 0.012),
        ("RMSE", "<=", 0.055),
        ("d1", ">=", 0.995),
        ("chamfer", "<=", 0.100),
        ("fscore", ">=", 0.900),
        ("k_stop_mean", "<=", 8.0),
    ]
    for name, op, limit in limits:
        value = metrics[name]
        passed = value <= limit if op == "<=" else value >= limit
        checks.append({
            "metric": name,
            "op": op,
            "limit": limit,
            "value": value,
            "passed": passed
        })
    plugin_metrics = {
        key: float(np.mean(plugin_agg_rows[key])) for key in metric_keys
    }
    plugin_metrics["ate_rmse"] = (float(np.mean(plugin_ate_rows))
                                  if plugin_ate_rows else float("nan"))
    report["accuracy_metrics"] = {
        **plugin_metrics,
        "reference_ate_rmse": (float(np.mean(reference_ate_rows))
                               if reference_ate_rows else float("nan")),
        "max_relative_delta": {
            **plugin_max_delta,
            "ate_rmse": plugin_max_ate_delta,
        },
    }
    for key in metric_keys:
        delta = max(plugin_max_delta[key],
                    relative_delta(plugin_metrics[key], metrics[key]))
        checks.append({
            "metric": f"accuracy_metrics_{key}",
            "op": "<=",
            "limit": 0.05,
            "value": float(delta),
            "passed": float(delta) <= 0.05,
        })
    checks.append({
        "metric": "accuracy_metrics_ATE",
        "op": "<=",
        "limit": 0.05,
        "value": float(plugin_max_ate_delta),
        "passed": plugin_max_ate_delta <= 0.05,
    })
    ref_path = cpp / "benchmarks/results/recon_alignment.json"
    ref_arm_key = f"cpp-{model_tier(args.model)}-{backend_name(args.device)}"
    report["reference_metrics"] = {
        "path": str(ref_path),
        "arm": ref_arm_key,
        "available": False
    }
    if full_reference_scope and ref_path.is_file():
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        arm = ref_data.get("aggregate", {}).get(ref_arm_key)
        if isinstance(arm, dict):
            report["reference_metrics"].update({
                "available": True,
                "sha256": sha256_file(ref_path),
                "aggregate": {
                    f"ref_{k}": arm.get(k)
                    for k in ("AbsRel", "RMSE", "d1", "chamfer", "fscore")
                },
            })
            for name, tolerance in (("AbsRel", 0.10), ("RMSE", 0.10),
                                    ("chamfer", 0.10), ("fscore",
                                                        0.10), ("d1", 0.005)):
                ref_value = arm.get(name)
                if not isinstance(ref_value, (int, float)):
                    continue
                if name in ("fscore", "d1"):
                    delta = abs(metrics[name] - ref_value)
                    limit = tolerance
                else:
                    delta = abs(metrics[name] - ref_value) / max(
                        abs(ref_value), 1e-9)
                    limit = tolerance
                checks.append({
                    "metric": f"reference_{name}",
                    "op": "<=",
                    "limit": limit,
                    "value": float(delta),
                    "passed": float(delta) <= limit,
                })
    report["per_scene"] = per_scene
    report["metrics"] = metrics
    return metrics, checks


def eth3d_130(args, binary: Path, reference: Path, cpp: Path,
              report: dict) -> tuple[dict, list[dict]]:
    import torch
    from mapanything_min.easy_dataset import ResizedDataset
    from mapanything_min.eth3d import ETH3DWAI
    from recon_lib import depth_metrics as recon_depth_metrics
    from recon_lib import unproject_depth as recon_unproject_depth

    data_root, meta_dir = resolve_eth3d_data(args, reference, cpp)
    if not (data_root / "courtyard/scene_meta.json").is_file() or \
            not (meta_dir / "test/eth3d_scene_list_test.npy").is_file():
        raise FileNotFoundError(
            f"ETH3D benchmark assets missing under {data_root}/{meta_dir}")
    torch.manual_seed(777)
    np.random.seed(777)
    base = ETH3DWAI(resolution=(512, 336),
                    principal_point_centered=False,
                    seed=777,
                    transform="imgnorm",
                    data_norm_type="identity",
                    ROOT=str(data_root),
                    dataset_metadata_dir=str(meta_dir),
                    variable_num_views=False,
                    num_views=2,
                    covisibility_thres=0.025)
    ds = ResizedDataset(130, base)
    ds.set_epoch(0)
    loader = torch.utils.data.DataLoader(ds,
                                         batch_size=1,
                                         shuffle=False,
                                         num_workers=0)

    rows = []
    metric_keys = ("pointmaps_abs_rel", "pointmaps_inlier_thres_103",
                   "z_depth_abs_rel", "z_depth_inlier_thres_103",
                   "ray_dirs_err_deg", "pose_ate_rmse", "pose_auc_5")
    plugin_deltas = {"z_depth_abs_rel": [], "pose_ate_rmse": []}
    k_stops = []
    with tempfile.TemporaryDirectory(prefix="loopmap_eth3d130_") as tmp:
        tmp_root = Path(tmp)
        for index, batch in enumerate(loader):
            if args.max_sets > 0 and index >= args.max_sets:
                break
            views = list(batch)
            if len(views) != 2:
                raise RuntimeError(
                    f"set {index}: expected 2 views, got {len(views)}")
            work = tmp_root / f"set_{index:03d}"
            work.mkdir(parents=True, exist_ok=True)
            if args.preprocess_mode == "crop_resize":
                paths = [
                    str(resolve_eth3d_image(view, data_root)) for view in views
                ]
                resize_mode = "crop_resize"
            else:
                paths = []
                for v_index, view in enumerate(views):
                    image = view["img"][0].permute(1, 2, 0).numpy()
                    image = (image * 255.0).round().clip(0,
                                                         255).astype(np.uint8)
                    path = work / f"v{v_index}.png"
                    from PIL import Image
                    Image.fromarray(image).save(path)
                    paths.append(str(path))
                resize_mode = "strict"
            res, raw = run_plugin(binary, args.model, paths, work,
                                  args.device, args.memory_mode,
                                  bool(args.f32_accuracy), resize_mode,
                                  args.quantize_weights)
            h, w = int(res["height"]), int(res["width"])
            if (w, h) != (512, 336):
                raise RuntimeError(
                    f"set {index}: plugin grid {w}x{h} != 512x336")
            depth = np.fromfile(raw / "depth.bin",
                                dtype=np.float32).reshape(2, h, w)
            pose = np.fromfile(raw / "pose.bin", dtype=np.float32).reshape(2, 9)
            preds = format_contract(
                torch.from_numpy(pose)[None],
                torch.from_numpy(depth)[None], h, w)
            row = dense_n_view_metrics(batch, preds, 2)
            accuracy = res.get("accuracy_metrics")
            if args.preprocess_mode == "crop_resize":
                if not isinstance(accuracy, dict):
                    raise RuntimeError(
                        f"set {index}: RESULT_JSON missing accuracy_metrics")
                plugin_depth = accuracy_metric(accuracy, "depth", "abs_rel",
                                               f"set {index}")
                plugin_ate = accuracy_metric(accuracy, "pose", "ate_rmse",
                                             f"set {index}")
                row["plugin_z_depth_abs_rel"] = plugin_depth
                row["plugin_pose_ate_rmse"] = plugin_ate
                # Recon-alignment camera-frame depth protocol reference
                # (recon_lib) over the same cropped GT frames.
                gt_frames = [
                    v["depthmap"][0, ..., 0].cpu().numpy().astype(np.float32)
                    for v in views
                ]
                gt_ks = [
                    v["camera_intrinsics"][0].cpu().numpy().astype(np.float32)
                    for v in views
                ]
                valids = [d > 1e-3 for d in gt_frames]

                def avg_dis(pts_list):
                    return float(
                        np.mean([
                            np.linalg.norm(p.reshape(-1, 3)[m.reshape(-1)],
                                           axis=1).mean()
                            for p, m in zip(pts_list, valids)
                        ]))

                gt_f = avg_dis([
                    recon_unproject_depth(gt_frames[i], gt_ks[i])
                    for i in range(2)
                ])
                pr_f = avg_dis([
                    recon_unproject_depth(depth[i], gt_ks[i]) for i in range(2)
                ])
                aligned = depth * (gt_f / pr_f)
                ref_depth = float(
                    np.mean([
                        recon_depth_metrics(gt_frames[i] / gt_f,
                                            aligned[i] / gt_f,
                                            valids[i])["AbsRel"]
                        for i in range(2)
                    ]))
                row["ref_z_depth_abs_rel"] = ref_depth
                plugin_deltas["z_depth_abs_rel"].append(
                    relative_delta(plugin_depth, ref_depth))
                plugin_deltas["pose_ate_rmse"].append(
                    relative_delta(plugin_ate, row["pose_ate_rmse"]))
            elif accuracy is not None:
                raise RuntimeError(
                    f"set {index}: unexpected accuracy_metrics for a prepared "
                    f"frame without GT discovery")
            k_stop = int(res.get("loop", {}).get("stop_step") or 0)
            k_stops.append(k_stop)
            rows.append(row)
            if (index + 1) % 10 == 0 or index + 1 == args.max_sets:
                depth_mean = np.mean([r["z_depth_abs_rel"] for r in rows])
                auc_mean = np.mean([r["pose_auc_5"] for r in rows])
                print(
                    f"  {len(rows)}/{args.max_sets} "
                    f"depth\u2193={depth_mean:.6f} "
                    f"auc5\u2191={auc_mean:.4f}",
                    flush=True)
        diag = [{
            "set": index,
            "k_stop": k_stops[index],
            "depth": rows[index]["z_depth_abs_rel"],
            "auc5": rows[index]["pose_auc_5"],
            "ate": rows[index]["pose_ate_rmse"],
        } for index in range(len(rows))]
    metrics = {
        key: float(np.mean([row[key] for row in rows])) for key in metric_keys
    }
    metrics["k_stop_mean"] = float(np.mean(k_stops))
    checks = []
    limits = [
        ("pointmaps_abs_rel", "<=", 0.038),
        ("pointmaps_inlier_thres_103", ">=", 0.800),
        ("z_depth_abs_rel", "<=", 0.030),
        ("z_depth_inlier_thres_103", ">=", 0.770),
        ("ray_dirs_err_deg", "<=", 0.700),
        ("pose_ate_rmse", "<=", 0.014),
        ("pose_auc_5", ">=", 85.0),
        ("k_stop_mean", "<=", 8.0),
    ]
    for name, op, limit in limits:
        value = metrics[name]
        passed = value <= limit if op == "<=" else value >= limit
        checks.append({
            "metric": name,
            "op": op,
            "limit": limit,
            "value": value,
            "passed": passed
        })
    if args.preprocess_mode == "crop_resize":
        plugin_z = float(np.mean([r["plugin_z_depth_abs_rel"] for r in rows]))
        ref_z = float(np.mean([r["ref_z_depth_abs_rel"] for r in rows]))
        plugin_ate = float(np.mean([r["plugin_pose_ate_rmse"] for r in rows]))
        max_z = max(max(plugin_deltas["z_depth_abs_rel"]),
                    relative_delta(plugin_z, ref_z))
        max_ate = max(max(plugin_deltas["pose_ate_rmse"]),
                      relative_delta(plugin_ate, metrics["pose_ate_rmse"]))
        report["accuracy_metrics"] = {
            "z_depth_abs_rel": plugin_z,
            "reference_recon_z_depth_abs_rel": ref_z,
            "official_z_depth_abs_rel": metrics["z_depth_abs_rel"],
            "pose_ate_rmse": plugin_ate,
            "max_relative_delta": {
                "z_depth_abs_rel": float(max_z),
                "pose_ate_rmse": float(max_ate),
            },
        }
        for check_name, delta in (("accuracy_metrics_z_depth_abs_rel", max_z),
                                  ("accuracy_metrics_pose_ate_rmse", max_ate)):
            checks.append({
                "metric": check_name,
                "op": "<=",
                "limit": 0.05,
                "value": float(delta),
                "passed": float(delta) <= 0.05,
            })
    ref_path = (cpp / "benchmarks/results" /
                f"bench_official_eth3d_{backend_name(args.device)}_"
                f"{model_tier(args.model)}.json")
    report["reference_metrics"] = {"path": str(ref_path), "available": False}
    if ref_path.is_file():
        data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref = data.get("cpp") if isinstance(data, dict) else None
        if isinstance(ref, dict):
            report["reference_metrics"].update({
                "available": True,
                "sha256": sha256_file(ref_path),
                "cpp": {
                    f"ref_{k}": v for k, v in ref.items()
                },
            })
            for name in metric_keys:
                ref_value = ref.get(name)
                if not isinstance(ref_value, (int, float)):
                    continue
                if name in ("pointmaps_inlier_thres_103",
                            "z_depth_inlier_thres_103", "pose_auc_5"):
                    delta = ref_value - metrics[name]
                    limit = 2.0 if name == "pose_auc_5" else 0.03
                else:
                    delta = (metrics[name] - ref_value) / max(
                        abs(ref_value), 1e-9)
                    limit = 0.10
                checks.append({
                    "metric": f"reference_{name}",
                    "op": "<=",
                    "limit": limit,
                    "value": float(delta),
                    "passed": float(delta) <= limit,
                })
    report["per_set"] = diag
    report["metrics"] = metrics
    return metrics, checks


def eth3d_multiview(args, binary: Path, reference: Path, cpp: Path,
                    report: dict) -> tuple[dict, list[dict]]:
    """TDX-style official ETH3D multi-view protocol (2-32 views).

    Mirrors loopmap-ggml `bench_tdx_eth3d.py`: the view-count rule keeps
    every count at which at least a third of the scenes have enough frames,
    so the ETH3D counts are 2, 4, 8, 16, 24, 32 -> 66 (scene, count) pairs;
    14 sets per pair reproduce the paper's 924-set composition. Metrics are
    averaged inside each view count and then averaged with equal weight
    across view counts.
    """
    import torch
    from mapanything_min.easy_dataset import ResizedDataset
    from mapanything_min.eth3d import ETH3DWAI
    from recon_lib import depth_metrics as recon_depth_metrics
    from recon_lib import unproject_depth as recon_unproject_depth

    data_root, meta_dir = resolve_eth3d_data(args, reference, cpp)
    scene_meta = meta_dir / "test/eth3d_scene_list_test.npy"
    if not scene_meta.is_file():
        raise FileNotFoundError(f"ETH3D scene list missing: {scene_meta}")
    all_scenes = [
        str(scene)
        for scene in np.load(scene_meta, allow_pickle=True)
        if (data_root / str(scene) / "scene_meta.json").is_file()
    ]
    if not all_scenes:
        raise FileNotFoundError(f"no ETH3D scenes under {data_root}")
    counts = {
        scene:
            len(
                json.loads((data_root / scene /
                            "scene_meta.json").read_text())["frames"])
        for scene in all_scenes
    }
    view_counts = [
        int(value)
        for value in str(args.view_counts).split(",")
        if value.strip()
    ]
    if not view_counts or any(count < 2 for count in view_counts):
        raise ValueError("view counts must be integers >= 2")
    if args.sets_per_pair < 1:
        raise ValueError("sets_per_pair must be >= 1")
    torch.manual_seed(777)
    np.random.seed(777)

    rows_by_view: dict[int, list[dict]] = {}
    per_view: dict[int, dict] = {}
    architectures: set[str] = set()
    plugin_deltas = {"depth_abs_rel": [], "pose_ate_rmse": []}
    with tempfile.TemporaryDirectory(prefix="loopmap_eth3d_multi_") as tmp:
        tmp_root = Path(tmp)
        for nv in view_counts:
            scenes = [scene for scene in all_scenes if counts[scene] >= nv]
            if len(scenes) * 3 < len(all_scenes):
                print(
                    f"  {nv} views: only {len(scenes)}/{len(all_scenes)} "
                    f"scenes qualify; skipping",
                    flush=True)
                continue
            base = ETH3DWAI(resolution=(512, 336),
                            principal_point_centered=False,
                            seed=777,
                            transform="imgnorm",
                            data_norm_type="identity",
                            ROOT=str(data_root),
                            dataset_metadata_dir=str(meta_dir),
                            variable_num_views=False,
                            num_views=nv,
                            covisibility_thres=0.025)
            base.scenes = list(scenes)
            base.num_of_scenes = len(base.scenes)
            ds = ResizedDataset(args.sets_per_pair * len(scenes), base)
            ds.set_epoch(0)
            loader = torch.utils.data.DataLoader(ds,
                                                 batch_size=1,
                                                 shuffle=False,
                                                 num_workers=0)
            total = (len(loader) if args.max_sets <= 0 else min(
                len(loader), args.max_sets))
            print(
                f"  {nv} views: {len(scenes)} scenes x "
                f"{args.sets_per_pair} sets = {len(loader)} sets "
                f"(running {total})",
                flush=True)
            view_rows: list[dict] = []
            for index, batch in enumerate(loader):
                if index >= total:
                    break
                views = list(batch)
                if len(views) != nv:
                    raise RuntimeError(
                        f"set {nv}v/{index}: expected {nv} views, got "
                        f"{len(views)}")
                work = tmp_root / f"set_{nv}v_{index:04d}"
                work.mkdir(parents=True, exist_ok=True)
                if args.preprocess_mode == "crop_resize":
                    paths = [
                        str(resolve_eth3d_image(view, data_root))
                        for view in views
                    ]
                    resize_mode = "crop_resize"
                else:
                    paths = []
                    for v_index, view in enumerate(views):
                        image = view["img"][0].permute(1, 2, 0).numpy()
                        image = (image * 255.0).round().clip(0, 255).astype(
                            np.uint8)
                        path = work / f"v{v_index}.png"
                        from PIL import Image
                        Image.fromarray(image).save(path)
                        paths.append(str(path))
                    resize_mode = "strict"
                res, raw = run_plugin(binary, args.model, paths, work,
                                      args.device, args.memory_mode,
                                      bool(args.f32_accuracy), resize_mode,
                                      args.quantize_weights)
                architecture = res.get("architecture")
                if not isinstance(architecture, str) or not architecture:
                    raise RuntimeError(
                        f"set {nv}v/{index}: RESULT_JSON missing architecture")
                architectures.add(architecture)
                h, w = int(res["height"]), int(res["width"])
                if (w, h) != (512, 336):
                    raise RuntimeError(
                        f"set {nv}v/{index}: plugin grid {w}x{h} != 512x336")
                depth = np.fromfile(raw / "depth.bin",
                                    dtype=np.float32).reshape(nv, h, w)
                pose = np.fromfile(raw / "pose.bin",
                                   dtype=np.float32).reshape(nv, 9)
                preds = format_contract(
                    torch.from_numpy(pose)[None],
                    torch.from_numpy(depth)[None], h, w)
                result = dense_n_view_metrics(batch, preds, nv)
                row = {key: float(result[key]) for key in UNIFIED_METRICS}
                accuracy = res.get("accuracy_metrics")
                if args.preprocess_mode == "crop_resize":
                    if not isinstance(accuracy, dict):
                        raise RuntimeError(
                            f"set {nv}v/{index}: RESULT_JSON missing "
                            "accuracy_metrics")
                    plugin_depth = accuracy_metric(accuracy, "depth", "abs_rel",
                                                   f"set {nv}v/{index}")
                    plugin_ate = accuracy_metric(accuracy, "pose", "ate_rmse",
                                                 f"set {nv}v/{index}")
                    row["plugin_depth_abs_rel"] = plugin_depth
                    row["plugin_pose_ate_rmse"] = plugin_ate
                    gt_frames = [
                        v["depthmap"][0, ...,
                                      0].cpu().numpy().astype(np.float32)
                        for v in views
                    ]
                    gt_ks = [
                        v["camera_intrinsics"][0].cpu().numpy().astype(
                            np.float32) for v in views
                    ]
                    valids = [d > 1e-3 for d in gt_frames]

                    def avg_dis(pts_list):
                        return float(
                            np.mean([
                                np.linalg.norm(p.reshape(-1, 3)[m.reshape(-1)],
                                               axis=1).mean()
                                for p, m in zip(pts_list, valids)
                            ]))

                    gt_f = avg_dis([
                        recon_unproject_depth(gt_frames[i], gt_ks[i])
                        for i in range(nv)
                    ])
                    pr_f = avg_dis([
                        recon_unproject_depth(depth[i], gt_ks[i])
                        for i in range(nv)
                    ])
                    aligned = depth * (gt_f / pr_f)
                    ref_depth = float(
                        np.mean([
                            recon_depth_metrics(gt_frames[i] / gt_f,
                                                aligned[i] / gt_f,
                                                valids[i])["AbsRel"]
                            for i in range(nv)
                        ]))
                    row["ref_depth_abs_rel"] = ref_depth
                    plugin_deltas["depth_abs_rel"].append(
                        relative_delta(plugin_depth, ref_depth))
                    plugin_deltas["pose_ate_rmse"].append(
                        relative_delta(plugin_ate, row["pose_ate_rmse"]))
                elif accuracy is not None:
                    raise RuntimeError(
                        f"set {nv}v/{index}: unexpected accuracy_metrics for "
                        "a prepared frame without GT discovery")
                row["view_count"] = nv
                row["set"] = index
                row["scene"] = str(first(views[0]["label"]))
                row["frames"] = [str(first(view["instance"])) for view in views]
                if architecture == "loopmap":
                    row["k_stop"] = int(
                        res.get("loop", {}).get("stop_step") or 0)
                view_rows.append(row)
                if (len(view_rows) % 10 == 0 or len(view_rows) == total):
                    depth_mean = np.mean(
                        [r["depth_abs_rel"] for r in view_rows])
                    auc_mean = np.mean([r["pose_auc_5"] for r in view_rows])
                    print(
                        f"    {len(view_rows)}/{total} "
                        f"depth\u2193={depth_mean:.6f} "
                        f"auc5\u2191={auc_mean:.4f}",
                        flush=True)
            if view_rows:
                rows_by_view[nv] = view_rows
                summary = {
                    key: float(np.mean([row[key] for row in view_rows]))
                    for key in UNIFIED_METRICS
                }
                if all("k_stop" in row for row in view_rows):
                    summary["k_stop_mean"] = float(
                        np.mean([row["k_stop"] for row in view_rows]))
                summary["sets"] = len(view_rows)
                summary["scenes"] = len(scenes)
                per_view[nv] = summary

    used_views = sorted(per_view)
    if not used_views:
        raise RuntimeError("no ETH3D multiview sets were scored")
    if len(architectures) != 1:
        raise RuntimeError(
            "eth3d-multiview requires one architecture per run; got " +
            ", ".join(sorted(architectures)))
    model_architecture = next(iter(architectures))
    limits = ETH3D_MULTIVIEW_LIMITS.get(model_architecture)
    if limits is None:
        raise RuntimeError(
            f"unsupported architecture {model_architecture!r} for the "
            "eth3d-multiview gate profile")
    metrics = {
        key: float(np.mean([per_view[nv][key] for nv in used_views]))
        for key in UNIFIED_METRICS
    }
    all_rows = [row for nv in used_views for row in rows_by_view[nv]]
    if model_architecture == "loopmap":
        metrics["k_stop_mean"] = float(
            np.mean([row["k_stop"] for row in all_rows]))
        metrics["k_stop_min"] = float(min(row["k_stop"] for row in all_rows))
    checks = []
    for name, op, limit in limits:
        value = metrics[name]
        passed = value <= limit if op == "<=" else value >= limit
        checks.append({
            "metric": name,
            "op": op,
            "limit": limit,
            "value": value,
            "passed": passed
        })
    if args.preprocess_mode == "crop_resize":
        plugin_z = float(np.mean([r["plugin_depth_abs_rel"] for r in all_rows]))
        ref_z = float(np.mean([r["ref_depth_abs_rel"] for r in all_rows]))
        plugin_ate = float(
            np.mean([r["plugin_pose_ate_rmse"] for r in all_rows]))
        max_z = max(max(plugin_deltas["depth_abs_rel"]),
                    relative_delta(plugin_z, ref_z))
        max_ate = max(max(plugin_deltas["pose_ate_rmse"]),
                      relative_delta(plugin_ate, metrics["pose_ate_rmse"]))
        # Plugin ATE is evaluated after the GT-frame Sim3 anchor, while the
        # official metric scores the raw model frame; report that delta for
        # diagnostics without gating it. Depth AbsRel is scale-normalized and
        # must agree with the recon_lib reference within 5%.
        # Diagnostic leaf names are prefixed so validate_all's suffix metric
        # resolution stays unambiguous with the top-level official metrics.
        report["plugin_accuracy_metrics"] = {
            "plugin_depth_abs_rel": plugin_z,
            "reference_recon_depth_abs_rel": ref_z,
            "official_depth_abs_rel": metrics["depth_abs_rel"],
            "plugin_pose_ate_rmse": plugin_ate,
            "official_pose_ate_rmse": metrics["pose_ate_rmse"],
            "max_relative_delta": {
                "depth_abs_rel_delta": float(max_z),
                "pose_ate_rmse_delta": float(max_ate),
            },
        }
        checks.append({
            "metric": "accuracy_metrics_depth_abs_rel",
            "op": "<=",
            "limit": 0.05,
            "value": float(max_z),
            "passed": float(max_z) <= 0.05,
        })
    report["architecture"] = model_architecture
    report["k_stop_applicable"] = model_architecture == "loopmap"
    if model_architecture == "loopmap":
        precision = ("f32_accuracy=1 (LoopMap official F32-accuracy profile)"
                     if args.f32_accuracy else
                     "f32_accuracy=0 (LoopMap fast profile)")
    else:
        precision = ("production graph default (the LoopMap-only "
                     "f32_accuracy flag is ignored)")
    report["precision_policy"] = {
        "f32_accuracy_flag": bool(args.f32_accuracy),
        "effective": precision,
    }
    report["cases"] = len(all_rows)
    per_view_report = {}
    for nv in used_views:
        entry = {
            "sets": per_view[nv]["sets"],
            "scenes": per_view[nv]["scenes"],
        }
        if "k_stop_mean" in per_view[nv]:
            entry["view_k_stop_mean"] = per_view[nv]["k_stop_mean"]
        entry.update(
            {f"view_{key}": per_view[nv][key] for key in UNIFIED_METRICS})
        per_view_report[str(nv)] = entry
    report["per_view"] = per_view_report
    per_set_report = []
    for row in all_rows:
        entry = {
            "view_count": row["view_count"],
            "set": row["set"],
            "scene": row["scene"],
            "frames": row["frames"],
        }
        if "k_stop" in row:
            entry["set_k_stop"] = row["k_stop"]
        entry.update({f"set_{key}": row[key] for key in UNIFIED_METRICS})
        per_set_report.append(entry)
    report["per_set"] = per_set_report
    report["metrics"] = metrics
    return metrics, checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",
                        type=Path,
                        help="ACloudViewer build tree (bin/ACloudViewer)")
    parser.add_argument("--aclouviewer",
                        type=Path,
                        help="Explicit ACloudViewer binary path")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="LoopMap or VGGT-Omega GGUF model (eth3d-multiview "
        "supports both)")
    parser.add_argument("--reference",
                        type=Path,
                        required=True,
                        help="loopmap-ggml upstream checkout (vendored "
                        "mapanything_min + recon_lib; ETH3D data is used "
                        "when present, otherwise auto-filled from the "
                        "ACloudViewer test-data cache)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--protocol",
                        choices=("eth3d-multiview", "recon-alignment",
                                 "eth3d-130"),
                        default="eth3d-multiview")
    parser.add_argument("--memory-mode",
                        choices=("auto", "off", "on", "offload", "low_vram"),
                        default="auto",
                        help="LoopMap memory schedule (default auto: GPU "
                        "balanced-auto chunk 65536 + W8A16; CPU off)")
    parser.add_argument("--preprocess-mode",
                        choices=("crop_resize", "prepared"),
                        default="prepared",
                        help="ETH3D input pipeline: prepared feeds the "
                        "dataset's official pre-cropped 512x336 frames; "
                        "crop_resize feeds the original scene images "
                        "through AICore's official Lanczos cover-resize + "
                        "crop (also exercises plugin GT evaluation)")
    parser.add_argument("--f32-accuracy", type=int, choices=(0, 1), default=1)
    parser.add_argument("--quantize-weights",
                        type=int,
                        choices=(-1, 0, 1),
                        default=-1,
                        help="LoopMap W8A16 override (-1 auto, 0 off, 1 on)")
    parser.add_argument("--views",
                        type=int,
                        default=6,
                        help="recon-alignment views per scene")
    parser.add_argument("--scenes",
                        default="all",
                        help="recon-alignment scenes: comma list or all")
    parser.add_argument("--view-counts",
                        default=",".join(str(v) for v in DEFAULT_VIEW_COUNTS),
                        help="eth3d-multiview comma-separated view counts "
                        "(default 2,4,8,16,24,32)")
    parser.add_argument("--sets-per-pair",
                        type=int,
                        default=DEFAULT_SETS_PER_PAIR,
                        help="eth3d-multiview sets per (scene, view-count) "
                        "pair (default 14 = official 924-set composition; "
                        "1 = 66-set local reproduction)")
    parser.add_argument("--max-sets",
                        type=int,
                        default=0,
                        help="max sets per view count / protocol "
                        "(0 = all; smoke runs)")
    parser.add_argument("--eth3d-data",
                        type=Path,
                        help="explicit ETH3D WAI scenes root "
                        "(<root>/<scene>/scene_meta.json)")
    parser.add_argument("--eth3d-metadata",
                        type=Path,
                        help="explicit MapAnything metadata dir "
                        "(test/eth3d_scene_list_test.npy)")
    parser.add_argument("--expect-revision",
                        default="",
                        help="optional pinned upstream git revision")
    parser.add_argument("--out",
                        type=Path,
                        help="Write the full JSON report here (validate_all)")
    args = parser.parse_args(argv)
    if args.sets_per_pair < 1:
        parser.error("--sets-per-pair must be >= 1")

    binary = find_binary(args)
    if binary is None:
        return fail("ACloudViewer binary not found (use --build or "
                    "--aclouviewer)")
    if not args.model.is_file():
        return fail(f"model not found: {args.model}")
    reference = args.reference.expanduser().resolve()
    if not (reference / "cpp_ggml/scripts/vendor/mapanything_min").is_dir():
        return skip(f"loopmap-ggml reference checkout not configured or "
                    f"incomplete: {reference}")
    revision = git_head(reference)
    if args.expect_revision and revision != args.expect_revision:
        return fail(f"reference revision {revision!r} != pinned "
                    f"{args.expect_revision!r}")
    try:
        cpp = load_imports(reference)
    except (FileNotFoundError, ImportError) as exc:
        return skip(str(exc))

    report: dict = {
        "schema":
            "acloudviewer.aicore.loopmap_e2e/1",
        "protocol":
            args.protocol,
        "model": {
            "path": str(args.model),
            "sha256": sha256_file(args.model),
            "tier": model_tier(args.model)
        },
        "plugin": {
            "binary": str(binary)
        },
        "options": {
            "device": args.device,
            "memory_mode": args.memory_mode,
            "resize_mode": ("crop_resize" if args.protocol == "recon-alignment"
                            else args.preprocess_mode),
            "f32_accuracy": bool(args.f32_accuracy),
            "view_counts": args.view_counts,
            "sets_per_pair": args.sets_per_pair
        },
        "reference": {
            "root": str(reference),
            "revision": revision
        },
        "cases": (args.max_sets or 130 if args.protocol == "eth3d-130" else
                  (args.sets_per_pair
                   if args.protocol == "eth3d-multiview" else args.scenes)),
    }
    try:
        with tempfile.TemporaryDirectory(
                prefix="loopmap_eth3d_meta_") as meta_tmp:
            args.eth3d_meta_scratch = meta_tmp
            if args.protocol == "recon-alignment":
                metrics, checks = recon_alignment(args, binary, reference, cpp,
                                                  report)
            elif args.protocol == "eth3d-130":
                metrics, checks = eth3d_130(args, binary, reference, cpp,
                                            report)
            else:
                metrics, checks = eth3d_multiview(args, binary, reference, cpp,
                                                  report)
    except FileNotFoundError as exc:
        return skip(str(exc))
    except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        return fail(str(exc))
    report["checks"] = checks
    report["passed"] = all(c["passed"] for c in checks)
    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        arrow = metric_arrow(check["metric"], check["op"])
        print(
            f"{status}: {check['metric']}{arrow} {check['value']:.8g} "
            f"{check['op']} {check['limit']}",
            flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n",
                            encoding="utf-8")
    else:
        print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
