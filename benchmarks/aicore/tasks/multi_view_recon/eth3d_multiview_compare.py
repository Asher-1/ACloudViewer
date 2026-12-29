#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Same-protocol cross-model ETH3D multi-view A/B report.

Runs the shipped ACloudViewer headless reconstruction command serially for
LoopMap and VGGT-Omega on the identical TDX-style ETH3D multi-view protocol
composition (2-32 views over 66 scene x view-count pairs, seed 777, 512x336,
official MapAnything random-walk covisibility sampling, per-view-count equal
weight aggregation), then writes a single comparison report.

Both arms run through the same binary, backend/device, q8_0 tier, prepared
512x336 frames, memory mode and CLI option set. The per-arm effective
precision policy is recorded explicitly: LoopMap uses its official
F32-accuracy profile (f32_accuracy=1); VGGT-Omega keeps its production graph
default because the LoopMap-only f32_accuracy flag is ignored. The upstream
PyTorch 66-set rows are recorded as context only, never mixed into the local
same-implementation ranking.

Exit codes: 0 pass, 1 accuracy/check failure, 77 missing reference checkout,
ETH3D data, or Python prerequisites.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loopmap_e2e_accuracy as e2e  # noqa: E402

SKIP = e2e.SKIP
UNIFIED_METRICS = e2e.UNIFIED_METRICS
HIGHER_IS_BETTER = frozenset({
    "pose_auc_1",
    "pose_auc_5",
    "pose_auc_30",
    "depth_inlier_thres_103",
    "pointmaps_inlier_thres_103",
})
UPSTREAM_PYTORCH_66_SET_CONTEXT = {
    "provenance":
        "loopmap-ggml benchmarks/results/fleet/pytorch_official_check.md: "
        "TDX-style ETH3D 2-32 views, 66 sets, upstream PyTorch; context "
        "only, not the local ACloudViewer measurement",
    "loopmap": {
        "pose_auc_1": 82.62,
        "pose_auc_5": 92.14,
        "pose_auc_30": 98.25,
        "pose_ate_rmse": 0.00351,
        "ray_dirs_err_deg": 0.1822,
        "depth_abs_rel": 0.0118,
        "depth_inlier_thres_103": 0.9230,
        "pointmaps_abs_rel": 0.0144,
        "pointmaps_inlier_thres_103": 0.9387,
    },
    "vggt_omega": {
        "pose_auc_1": 43.21,
        "pose_auc_5": 79.00,
        "pose_auc_30": 95.73,
        "pose_ate_rmse": 0.00819,
        "ray_dirs_err_deg": 0.6800,
        "depth_abs_rel": 0.0168,
        "depth_inlier_thres_103": 0.8644,
        "pointmaps_abs_rel": 0.0253,
        "pointmaps_inlier_thres_103": 0.8958,
    },
}


def fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def skip(message: str) -> int:
    print(f"SKIP: {message}", file=sys.stderr)
    return SKIP


def metric_direction(metric: str) -> str:
    return "higher" if metric in HIGHER_IS_BETTER else "lower"


def finite_number(value, context: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RuntimeError(
            f"{context}: expected a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(
            f"{context}: expected a finite number, got {value!r}")
    return result


def build_arm_command(args: argparse.Namespace, model: Path,
                      report_path: Path) -> list[str]:
    script = Path(__file__).with_name("loopmap_e2e_accuracy.py")
    cmd = [
        sys.executable,
        str(script),
        "--model",
        str(model),
        "--reference",
        str(args.reference),
        "--device",
        args.device,
        "--protocol",
        "eth3d-multiview",
        "--preprocess-mode",
        args.preprocess_mode,
        "--memory-mode",
        args.memory_mode,
        "--f32-accuracy",
        str(args.f32_accuracy),
        "--view-counts",
        args.view_counts,
        "--sets-per-pair",
        str(args.sets_per_pair),
        "--max-sets",
        str(args.max_sets),
        "--out",
        str(report_path),
    ]
    if args.build is not None:
        cmd += ["--build", str(args.build)]
    if args.aclouviewer is not None:
        cmd += ["--aclouviewer", str(args.aclouviewer)]
    if args.eth3d_data is not None:
        cmd += ["--eth3d-data", str(args.eth3d_data)]
    if args.eth3d_metadata is not None:
        cmd += ["--eth3d-metadata", str(args.eth3d_metadata)]
    if args.expect_revision:
        cmd += ["--expect-revision", args.expect_revision]
    return cmd


def run_arm(arm: str, model: Path, args: argparse.Namespace,
            report_path: Path) -> tuple[int, dict | None]:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        report_path.unlink()
    cmd = build_arm_command(args, model, report_path)
    print(f"[{arm}] running {model.name} on eth3d-multiview", flush=True)
    collected: list[str] = []
    with subprocess.Popen(cmd,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,
                          text=True,
                          bufsize=1) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[{arm}] {line}", end="", flush=True)
            collected.append(line)
        returncode = proc.wait()
    if returncode == SKIP:
        return SKIP, None
    if returncode not in (0, 1) or not report_path.is_file():
        detail = "".join(collected).strip()[-2000:]
        raise RuntimeError(f"{arm} arm failed rc={returncode}: {detail}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return returncode, report


def set_keys(report: dict) -> list[tuple[int, int, str, tuple[str, ...]]]:
    keys = []
    for row in report.get("per_set", []):
        frames = tuple(str(frame) for frame in row.get("frames", []))
        keys.append((int(row["view_count"]), int(row["set"]), str(row["scene"]),
                     frames))
    return keys


def compare_reports(loopmap_report: dict, vggt_report: dict,
                    min_sets: int) -> dict:
    expected_arch = {
        "loopmap": loopmap_report,
        "vggt_omega": vggt_report,
    }
    for arm, report in expected_arch.items():
        if report.get("protocol") != "eth3d-multiview":
            raise RuntimeError(
                f"{arm} report protocol {report.get('protocol')!r} != "
                "'eth3d-multiview'")
        if report.get("architecture") != arm:
            raise RuntimeError(
                f"{arm} report architecture {report.get('architecture')!r} != "
                f"{arm!r}")

    for key in ("device", "memory_mode", "resize_mode", "f32_accuracy",
                "view_counts", "sets_per_pair"):
        left = loopmap_report.get("options", {}).get(key)
        right = vggt_report.get("options", {}).get(key)
        if left != right:
            raise RuntimeError(
                f"arms differ on option {key!r}: loopmap={left!r} "
                f"vggt_omega={right!r}")
    binary_left = loopmap_report.get("plugin", {}).get("binary")
    binary_right = vggt_report.get("plugin", {}).get("binary")
    if binary_left != binary_right:
        raise RuntimeError(
            "arms used different binaries: "
            f"loopmap={binary_left!r} vggt_omega={binary_right!r}")
    revision_left = loopmap_report.get("reference", {}).get("revision")
    revision_right = vggt_report.get("reference", {}).get("revision")
    if revision_left != revision_right:
        raise RuntimeError(
            "arms used different reference revisions: "
            f"loopmap={revision_left!r} vggt_omega={revision_right!r}")

    loop_keys = set_keys(loopmap_report)
    vggt_keys = set_keys(vggt_report)
    if any(not key[3] for key in loop_keys + vggt_keys):
        raise RuntimeError("arm reports missing per-set frame identities")
    mismatches = abs(len(loop_keys) - len(vggt_keys)) + sum(
        1 for left, right in zip(loop_keys, vggt_keys) if left != right)
    same_scene_sets = bool(loop_keys) and mismatches == 0
    matched_sets = len(loop_keys) if same_scene_sets else 0

    comparison_metrics = {}
    flat_metrics = {}
    leads = {"loopmap": 0, "vggt_omega": 0, "tie": 0}
    for name in UNIFIED_METRICS:
        left = finite_number(
            loopmap_report.get("metrics", {}).get(name),
            f"loopmap report metrics.{name}")
        right = finite_number(
            vggt_report.get("metrics", {}).get(name),
            f"vggt_omega report metrics.{name}")
        direction = metric_direction(name)
        delta = left - right
        improvement = delta if direction == "higher" else -delta
        tolerance = 1e-12 * max(1.0, abs(left), abs(right))
        if improvement > tolerance:
            leader = "loopmap"
        elif improvement < -tolerance:
            leader = "vggt_omega"
        else:
            leader = "tie"
        leads[leader] += 1
        comparison_metrics[name] = {
            "direction": direction,
            "loopmap": left,
            "vggt_omega": right,
            "delta": delta,
            "improvement": improvement,
            "leader": leader,
        }
        flat_metrics[f"loopmap_{name}"] = left
        flat_metrics[f"vggt_omega_{name}"] = right

    loopmap_metrics = loopmap_report.get("metrics", {})
    for key in ("k_stop_mean", "k_stop_min"):
        if isinstance(loopmap_metrics.get(key), (int, float)) and \
                math.isfinite(float(loopmap_metrics[key])):
            flat_metrics[f"loopmap_{key}"] = float(loopmap_metrics[key])

    per_view = {}
    loop_pv = loopmap_report.get("per_view", {})
    vggt_pv = vggt_report.get("per_view", {})
    for nv in sorted(set(loop_pv) & set(vggt_pv), key=int):
        entry = {
            "sets": loop_pv[nv].get("sets"),
            "scenes": loop_pv[nv].get("scenes"),
            "metrics": {},
            "leaders": {
                "loopmap": 0,
                "vggt_omega": 0,
                "tie": 0
            },
        }
        if "view_k_stop_mean" in loop_pv[nv]:
            entry["view_k_stop_mean"] = loop_pv[nv]["view_k_stop_mean"]
        for name in UNIFIED_METRICS:
            left = finite_number(loop_pv[nv].get(f"view_{name}"),
                                 f"loopmap per_view[{nv}].{name}")
            right = finite_number(vggt_pv[nv].get(f"view_{name}"),
                                  f"vggt_omega per_view[{nv}].{name}")
            direction = metric_direction(name)
            improvement = left - right if direction == "higher" else right - left
            tolerance = 1e-12 * max(1.0, abs(left), abs(right))
            if improvement > tolerance:
                leader = "loopmap"
            elif improvement < -tolerance:
                leader = "vggt_omega"
            else:
                leader = "tie"
            entry["leaders"][leader] += 1
            entry["metrics"][name] = {
                "loopmap": left,
                "vggt_omega": right,
                "leader": leader,
            }
        per_view[nv] = entry

    arms_passed = bool(loopmap_report.get("passed")) and bool(
        vggt_report.get("passed"))
    loop_leads_all = leads["loopmap"] == len(UNIFIED_METRICS)
    # matched_sets / same_scene_sets / scene_set_mismatches live once under
    # "comparison"; duplicating them in flat "metrics" makes validate_all's
    # generic leaf resolver see two candidates for the same metric name.
    flat_metrics.update({
        "metrics_compared": float(len(UNIFIED_METRICS)),
        "arms_passed": 1.0 if arms_passed else 0.0,
        "loopmap_metric_leads": float(leads["loopmap"]),
        "vggt_omega_metric_leads": float(leads["vggt_omega"]),
        "metric_ties": float(leads["tie"]),
        "loopmap_leads_all_metrics": 1.0 if loop_leads_all else 0.0,
    })
    checks = [{
        "metric": "same_scene_sets",
        "op": "==",
        "limit": 1.0,
        "value": 1.0 if same_scene_sets else 0.0,
        "passed": same_scene_sets,
    }, {
        "metric": "arms_passed",
        "op": "==",
        "limit": 1.0,
        "value": flat_metrics["arms_passed"],
        "passed": arms_passed,
    }, {
        "metric": "metrics_compared",
        "op": ">=",
        "limit": float(len(UNIFIED_METRICS)),
        "value": flat_metrics["metrics_compared"],
        "passed": len(comparison_metrics) >= len(UNIFIED_METRICS),
    }, {
        "metric": "loopmap_leads_all_metrics",
        "op": "==",
        "limit": 1.0,
        "value": flat_metrics["loopmap_leads_all_metrics"],
        "passed": loop_leads_all,
    }]
    if min_sets > 0:
        checks.append({
            "metric": "matched_sets",
            "op": ">=",
            "limit": float(min_sets),
            "value": float(matched_sets),
            "passed": matched_sets >= min_sets,
        })

    def arm_summary(report: dict) -> dict:
        return {
            "protocol": report.get("protocol"),
            "architecture": report.get("architecture"),
            "k_stop_applicable": report.get("k_stop_applicable"),
            "model": report.get("model"),
            "plugin": report.get("plugin"),
            "options": report.get("options"),
            "precision_policy": report.get("precision_policy"),
            "reference": report.get("reference"),
            "cases": report.get("cases"),
            "metrics": report.get("metrics"),
            "per_view": report.get("per_view"),
            "per_set": report.get("per_set"),
            "checks": report.get("checks"),
            "passed": report.get("passed"),
        }

    return {
        "schema": "acloudviewer.aicore.multi_view_recon_eth3d_ab/1",
        "protocol": "eth3d-multiview",
        "protocol_description":
            "TDX-style ETH3D multi-view 2-32 views over 66 scene x view-count "
            "pairs, seed 777, 512x336 prepared official frames, per-view-count "
            "equal weight aggregation",
        "precision_policy": {
            "shared": "same ACloudViewer binary, backend/device, q8_0 tier, "
                      "prepared 512x336 frames, memory mode and CLI option set",
            "loopmap": loopmap_report.get("precision_policy"),
            "vggt_omega": vggt_report.get("precision_policy"),
        },
        "comparison": {
            "matched_sets": matched_sets,
            "scene_set_mismatches": mismatches,
            "same_scene_sets": same_scene_sets,
            "metrics": comparison_metrics,
            "per_view": per_view,
            "leaders": {
                "loopmap": leads["loopmap"],
                "vggt_omega": leads["vggt_omega"],
                "ties": leads["tie"],
            },
        },
        "arms": {
            "loopmap": arm_summary(loopmap_report),
            "vggt_omega": arm_summary(vggt_report),
        },
        "upstream_context": UPSTREAM_PYTORCH_66_SET_CONTEXT,
        "metrics": flat_metrics,
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }


def print_comparison(report: dict) -> None:
    comparison = report["comparison"]
    print(
        f"matched_sets={comparison['matched_sets']} "
        f"same_scene_sets={comparison['same_scene_sets']}",
        flush=True)
    metric_width = 26
    print(
        f"{'metric':<{metric_width}} {'loopmap':>12} {'vggt_omega':>12}  "
        "leader",
        flush=True)
    for name in UNIFIED_METRICS:
        item = comparison["metrics"][name]
        op = ">=" if item["direction"] == "higher" else "<="
        arrow = e2e.metric_arrow(name, op)
        label = f"{name}{arrow}"
        print(
            f"{label:<{metric_width}} {item['loopmap']:>12.6g} "
            f"{item['vggt_omega']:>12.6g}  {item['leader']}",
            flush=True)
    leads = comparison["leaders"]
    print(
        f"leaders: loopmap={leads['loopmap']} "
        f"vggt_omega={leads['vggt_omega']} ties={leads['ties']}",
        flush=True)
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        arrow = e2e.metric_arrow(check["metric"], check["op"])
        print(
            f"{status}: {check['metric']}{arrow} {check['value']:.8g} "
            f"{check['op']} {check['limit']}",
            flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",
                        type=Path,
                        help="ACloudViewer build tree (bin/ACloudViewer)")
    parser.add_argument("--aclouviewer",
                        type=Path,
                        help="Explicit ACloudViewer binary path")
    parser.add_argument("--loopmap-model",
                        type=Path,
                        required=True,
                        help="LoopMap GGUF model")
    parser.add_argument("--vggt-model",
                        type=Path,
                        required=True,
                        help="VGGT-Omega GGUF model")
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="loopmap-ggml upstream checkout (vendored mapanything_min + "
        "recon_lib; ETH3D data is used when present, otherwise auto-filled "
        "from the ACloudViewer test-data cache)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preprocess-mode",
                        choices=("crop_resize", "prepared"),
                        default="prepared")
    parser.add_argument("--memory-mode",
                        choices=("off", "on", "offload"),
                        default="offload")
    parser.add_argument("--f32-accuracy", type=int, choices=(0, 1), default=1)
    parser.add_argument("--view-counts",
                        default=",".join(
                            str(v) for v in e2e.DEFAULT_VIEW_COUNTS))
    parser.add_argument("--sets-per-pair",
                        type=int,
                        default=1,
                        help="sets per (scene, view-count) pair "
                        "(default 1 = 66-set local composition)")
    parser.add_argument("--max-sets",
                        type=int,
                        default=0,
                        help="max sets per view count (0 = all; smoke runs)")
    parser.add_argument("--min-sets",
                        type=int,
                        default=0,
                        help="require at least this many matched sets "
                        "(manifest row uses 66)")
    parser.add_argument("--eth3d-data",
                        type=Path,
                        help="explicit ETH3D WAI scenes root")
    parser.add_argument("--eth3d-metadata",
                        type=Path,
                        help="explicit MapAnything metadata dir")
    parser.add_argument("--expect-revision",
                        default="",
                        help="optional pinned upstream git revision")
    parser.add_argument("--out",
                        type=Path,
                        help="Write the comparison report JSON here")
    args = parser.parse_args(argv)
    if args.sets_per_pair < 1:
        parser.error("--sets-per-pair must be >= 1")
    if args.min_sets < 0:
        parser.error("--min-sets must be >= 0")

    for label, model in (("LoopMap", args.loopmap_model), ("VGGT-Omega",
                                                           args.vggt_model)):
        if not model.is_file():
            return fail(f"{label} model not found: {model}")
    reference = args.reference.expanduser().resolve()
    if not (reference / "cpp_ggml/scripts/vendor/mapanything_min").is_dir():
        return skip(f"loopmap-ggml reference checkout not configured or "
                    f"incomplete: {reference}")
    args.reference = reference
    revision = e2e.git_head(reference)
    if args.expect_revision and revision != args.expect_revision:
        return fail(f"reference revision {revision!r} != pinned "
                    f"{args.expect_revision!r}")
    if e2e.find_binary(args) is None:
        return fail("ACloudViewer binary not found (use --build or "
                    "--aclouviewer)")

    try:
        with tempfile.TemporaryDirectory(prefix="mv_eth3d_ab_") as tmp:
            tmp_root = Path(tmp)
            loop_rc, loop_report = run_arm("loopmap", args.loopmap_model, args,
                                           tmp_root / "loopmap.json")
            if loop_rc == SKIP:
                return skip("LoopMap arm prerequisites unavailable")
            vggt_rc, vggt_report = run_arm("vggt_omega", args.vggt_model, args,
                                           tmp_root / "vggt_omega.json")
            if vggt_rc == SKIP:
                return skip("VGGT-Omega arm prerequisites unavailable")
            report = compare_reports(loop_report, vggt_report, args.min_sets)
    except FileNotFoundError as exc:
        return skip(str(exc))
    except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        return fail(str(exc))

    repo_root = Path(__file__).resolve().parents[4]
    binary = report["arms"]["loopmap"].get("plugin", {}).get("binary", "")
    binary_path = Path(binary) if binary else None
    report["provenance"] = {
        "script":
            str(Path(__file__).resolve()),
        "source_revision":
            e2e.git_head(repo_root),
        "reference_revision":
            revision,
        "device":
            args.device,
        "backend":
            e2e.backend_name(args.device),
        "plugin_binary":
            binary,
        "plugin_binary_sha256":
            (e2e.sha256_file(binary_path)
             if binary_path is not None and binary_path.is_file() else ""),
    }
    print_comparison(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n",
                            encoding="utf-8")
    else:
        print(json.dumps(report, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
