# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Direction-aware comparison of compatible benchmark receipts."""
import math
from collections import Counter


def direction(metric):
    metric = metric.rsplit("/", 1)[-1]
    if metric in {"cv_pct", "iqr_ms"}:
        return 0
    if metric in {"tokens_per_second", "tok_per_s", "scenes_per_s"}:
        return 1
    if metric in {
            "ms", "s", "mib", "mb", "mae", "rmse", "error", "diff", "cer",
            "wer", "excess"
    } or metric.endswith(("_ms", "_s", "_mib", "_mb", "_mae", "_rmse", "_error",
                          "_diff", "_cer", "_wer", "_excess")):
        return -1
    if metric in {
            "items_per_second", "fps", "ips", "iou", "cosine", "psnr", "ssim",
            "teds", "f1", "accuracy", "score"
    } or metric.endswith(
        ("_fps", "_ips", "_iou", "_cosine", "_psnr", "_teds", "_f1",
         "_accuracy", "_score", "_ssim", "_agreement", "_jaccard", "_match")):
        return 1
    return 0


def mann_whitney_u_pvalue(xs, ys):
    """Two-sided normal approximation with average ranks and tie correction."""
    n, m = len(xs), len(ys)
    if min(n, m) < 2 or not all(math.isfinite(x) for x in (*xs, *ys)):
        return None
    pooled = sorted([(x, True) for x in xs] + [(y, False) for y in ys])
    if pooled[0][0] == pooled[-1][0]:
        return 1.0
    rank_sum = 0.0
    tie_sum = 0
    i = 0
    while i < n + m:
        j = i + 1
        while j < n + m and pooled[j][0] == pooled[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(first for _, first in pooled[i:j])
        tie_sum += (j - i)**3 - (j - i)
        i = j
    u = rank_sum - n * (n + 1) / 2
    variance = n * m / 12 * (n + m + 1 - tie_sum / ((n + m) * (n + m - 1)))
    z = max(0.0, abs(u - n * m / 2) - 0.5) / math.sqrt(variance)
    return math.erfc(z / math.sqrt(2))


def compare(baseline, candidate, threshold=5, noise_floor=0.1, alpha=None):
    """Return the truthful verdict; the CLI alone controls incomplete exits."""
    if alpha is not None and (not math.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("alpha must be finite and in (0, 1)")
    if not math.isfinite(threshold) or not math.isfinite(noise_floor) or min(
            threshold, noise_floor) < 0:
        raise ValueError("Comparison tolerances must be finite and nonnegative")
    result = dict(schema="cloudviewer.benchmark.v1",
                  rows=[],
                  failures=[],
                  incomplete_reasons=[],
                  protocol=candidate.get("protocol"),
                  verdict="PASS")
    for name, receipt in (("baseline", baseline), ("candidate", candidate)):
        if receipt.get("schema") != result["schema"]:
            result["failures"].append(name + " schema mismatch")
        if receipt.get("verdict") != "PASS":
            key = "incomplete_reasons" if receipt.get(
                "verdict") == "INCOMPLETE" else "failures"
            result[key].append(name + " verdict: " +
                               str(receipt.get("verdict")))
    for key in ("host", "platform", "build_type", "compiler", "cpu_model",
                "cpu_affinity", "gpu_info"):
        if key == "gpu_info" and candidate.get("protocol",
                                               {}).get("backend") == "cpu":
            continue
        a = baseline.get("metadata", {}).get(key)
        b = candidate.get("metadata", {}).get(key)
        if a is not None and b is not None and a != b:
            result["failures"].append("Host protocol mismatch: " + key)
    if baseline.get("protocol") != candidate.get("protocol"):
        result["failures"].append("Protocol mismatch")

    def index(data):
        rows = {}
        for row in data.get("rows", []):
            key = (row["lane"], row["id"])
            if key in rows:
                result["failures"].append("Duplicate row: " + str(key))
            if row.get("status") == "FAIL":
                result["failures"].append("Failed source row: " + str(key))
            if row.get("status") not in ("PASS", "FAIL"):
                result["incomplete_reasons"].append(
                    f"Non-PASS source row: {key} ({row.get('status')})")
            rows[key] = row
        return rows

    before, after = index(baseline), index(candidate)
    result["noisy_metrics"] = sorted({
        f"{row['lane']}/{row['id']}" for receipt in (baseline, candidate)
        for row in receipt.get("rows", [])
        if row.get("stability", {}).get("noisy")
    })
    for key in before.keys() ^ after.keys():
        result["incomplete_reasons"].append("Missing row: " + str(key))
    speedups = []
    for key in before.keys() & after.keys():
        a, b = before[key], after[key]
        am, bm = a.get("metrics", {}), b.get("metrics", {})
        primary = next(
            (metric for name in ("real_time_ms", "inference_ms", "total_ms",
                                 "p50_ms", "mean_ms", "e2e_ms")
             for metric in sorted(am.keys() & bm.keys())
             if metric.rsplit("/", 1)[-1] == name), None)
        for metric in am.keys() | bm.keys():
            if metric not in am or metric not in bm:
                result["incomplete_reasons"].append("Missing metric: " +
                                                    str(key) + "/" + metric)
                continue
            x, y = am[metric], bm[metric]
            sign = direction(metric)
            if not all(
                    isinstance(v, (int, float)) and math.isfinite(v)
                    for v in (x, y)):
                result["failures"].append("Non-finite metric: " + metric)
                continue
            regression = (x - y) * sign
            failed = sign and regression > max(
                abs(x) * threshold / 100, noise_floor)
            row = dict(id=key[1] + "/" + metric,
                       lane=key[0],
                       metric=metric,
                       measurement_id=key[1],
                       direction=sign,
                       delta_pct=(y - x) / abs(x) * 100 if x != 0 else None,
                       speedup=(x / y if sign < 0 else y /
                                x) if sign and x > 0 and y > 0 else None,
                       before=x,
                       after=y,
                       status="FAIL" if failed else "PASS",
                       improvement=(y - x) * sign)
            if (metric == primary and len(a.get("samples_ms", [])) >= 2 and
                    len(b.get("samples_ms", [])) >= 2):
                p_value = mann_whitney_u_pvalue(a["samples_ms"],
                                                b["samples_ms"])
                row["p_value"] = p_value
                if alpha is not None and p_value is not None:
                    failed = failed and p_value <= alpha
                    row["status"] = "FAIL" if failed else "PASS"
            result["rows"].append(row)
            if failed:
                result["failures"].append("Regression: " + row["id"])
            if metric == primary and x > 0 and y > 0:
                speedups.append(x / y)
    if not result["rows"]:
        result["incomplete_reasons"].append("No comparable metric rows")
    result["regressed_measurements"] = sorted({
        f"{r['lane']}/{r['measurement_id']}" for r in result["rows"]
        if r["status"] == "FAIL"
    })
    result["geomean_speedup"] = math.exp(
        sum(map(math.log, speedups)) / len(speedups)) if speedups else None
    result["lane_summary"] = dict(Counter(r["lane"] for r in result["rows"]))
    result["highlights"] = sorted(result["rows"],
                                  key=lambda r: r["improvement"],
                                  reverse=True)[:10]
    result["verdict"] = "FAIL" if result[
        "failures"] else "INCOMPLETE" if result["incomplete_reasons"] else "PASS"
    return result


def markdown(data):
    lines = [
        "# ACloudViewer benchmark scorecard", "",
        "Verdict: **" + data["verdict"] + "**", ""
    ]
    comparison = "geomean_speedup" in data
    if data.get("regressed_measurements"):
        lines += [
            "Unique regressed measurements: " +
            str(len(data["regressed_measurements"])), ""
        ]
    lines += ([
        "| Lane | Measurement | Status | Before | After | Delta % | Speedup |",
        "| --- | --- | --- | --- | --- | --- | --- |"
    ] if comparison else [
        "| Lane | Measurement | Status | Metrics / delta |",
        "| --- | --- | --- | --- |"
    ])
    for row in data.get("rows", []):
        prefix = f"| {row['lane']} | {row['id'].replace('|', '/')} | {row.get('status', '')} |"
        if comparison:
            values = [
                row.get(key)
                for key in ("before", "after", "delta_pct", "speedup")
            ]
            detail = " | ".join(
                "—" if value is None else f"{value:.6g}" for value in values)
        else:
            detail = ", ".join(
                f"{k}={v:.6g}" for k, v in row.get("metrics", {}).items())
        lines.append(prefix + " " + detail + " |")
    for key in ("failures", "incomplete_reasons"):
        lines.extend(["", "## " + key.replace("_", " ")])
        lines.extend("- " + str(item) for item in data.get(key, []))
    if "geomean_speedup" in data:
        lines += ["", "Geomean speedup: " + str(data["geomean_speedup"])]
    if data.get("lane_summary"):
        lines += ["", "## Lane summary"]
        lines.extend(f"- {lane}: {count} compared metrics"
                     for lane, count in data["lane_summary"].items())
    speedups = sorted(
        (row for row in data.get("rows", [])
         if row.get("speedup") is not None and row["speedup"] > 1),
        key=lambda row: row["speedup"],
        reverse=True)[:10]
    if speedups:
        lines += ["", "## Top speedups"]
        lines.extend(f"- {row['lane']}/{row['id']}: {row['speedup']:.6g}x"
                     for row in speedups)
    if data.get("highlights"):
        lines += ["", "## Metric-point highlights"]
        lines.extend(f"- {row['lane']}/{row['id']}: {row['improvement']:.6g}"
                     for row in data["highlights"]
                     if row["improvement"] > 0)
    if data.get("noisy_metrics"):
        lines += ["", "## Noisy metrics"]
        lines.extend("- " + name for name in data["noisy_metrics"])
    return "\n".join(lines) + "\n"
