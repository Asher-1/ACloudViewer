# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Multi-snapshot scorecards using the shared comparison policy."""
from pathlib import Path
import json

from compare import compare, direction
from schema import atomic_write_text, finite_json

SCHEMA = "cloudviewer.benchmark.leaderboard.v1"


def build_leaderboard(baseline,
                      candidates,
                      labels=None,
                      threshold=5,
                      noise_floor=0.1):
    """Label candidates in order; the baseline's label defaults to 'baseline'."""
    if not candidates:
        raise ValueError("At least one candidate is required")
    labels = list(labels) if labels is not None else [
        f"candidate-{i + 1}" for i in range(len(candidates))
    ]
    if (len(labels) != len(candidates) or any(
            not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Provide one unique, nonempty label per candidate")

    def identity(data, label):
        metadata = data.get("metadata", {})
        return dict(label=label,
                    revision=metadata.get("revision"),
                    patch_manifest_sha256=metadata.get("patch_manifest_sha256"),
                    verdict=data.get("verdict", "INCOMPLETE"))

    board = dict(schema=SCHEMA,
                 baseline=identity(baseline, baseline.get("label", "baseline")),
                 candidates=[],
                 matrix=[],
                 failures=[],
                 incomplete_reasons=[])
    matrix = {}
    # Keep baseline-only measurements visible even when every candidate omits them.
    for row in baseline.get("rows", []):
        for metric, value in row.get("metrics", {}).items():
            matrix[(row["lane"], row["id"],
                    metric)] = dict(lane=row["lane"],
                                    id=row["id"],
                                    metric=metric,
                                    direction=direction(metric),
                                    baseline=value,
                                    candidates={},
                                    best=None)
    for candidate, label in zip(candidates, labels):
        comparison = compare(baseline, candidate, threshold, noise_floor)
        summary = identity(candidate, label)
        summary.update(
            verdict=comparison["verdict"],
            geomean_speedup=comparison["geomean_speedup"],
            regressions=sum(
                row["status"] == "FAIL" for row in comparison["rows"]),
            improvements=sum(
                row["improvement"] > 0 for row in comparison["rows"]),
            missing_metrics=list(comparison["incomplete_reasons"]),
            comparison=comparison)
        board["candidates"].append(summary)
        for key in ("failures", "incomplete_reasons"):
            board[key].extend(
                label + ": " + str(reason) for reason in comparison[key])
        for source_row in candidate.get("rows", []):
            for metric, value in source_row.get("metrics", {}).items():
                key = (source_row["lane"], source_row["id"], metric)
                entry = matrix.setdefault(
                    key,
                    dict(lane=key[0],
                         id=key[1],
                         metric=metric,
                         direction=direction(metric),
                         baseline=None,
                         candidates={},
                         best=None))
                entry["candidates"][label] = dict(after=value,
                                                  delta_pct=None,
                                                  speedup=None,
                                                  status="INCOMPLETE")
        for row in comparison["rows"]:
            key = (row["lane"], row["measurement_id"], row["metric"])
            entry = matrix[key]
            entry["direction"] = row["direction"]
            entry["candidates"][label] = {
                field: row[field]
                for field in ("after", "delta_pct", "speedup", "status")
            }
            # A globally failed/incomplete snapshot is never a winning candidate.
            eligible = comparison["verdict"] == "PASS" and row["direction"] != 0
            best = entry["best"]
            if eligible and (best is None or row["direction"] * row["after"]
                             > row["direction"] *
                             entry["candidates"][best]["after"]):
                entry["best"] = label
    board["matrix"] = [matrix[key] for key in sorted(matrix)]
    precedence = {"PASS": 0, "INCOMPLETE": 1, "FAIL": 2}
    verdicts = [board["baseline"]["verdict"]
               ] + [c["verdict"] for c in board["candidates"]]
    board["verdict"] = max(verdicts, key=lambda value: precedence.get(value, 2))
    if board["verdict"] not in precedence:
        board["verdict"] = "FAIL"
    return board


def leaderboard_markdown(board):

    def text(value):
        return str(value).replace("|", "/").replace("\n", " ")

    def number(value):
        return "—" if value is None else f"{value:.6g}"

    lines = [
        "# ACloudViewer benchmark leaderboard", "",
        "Verdict: **" + board["verdict"] + "**", "",
        "Baseline: " + text(board["baseline"]["label"]), "", "## Summary", "",
        "| Candidate | Revision | Verdict | Geomean speedup | Regressions | Improvements | Missing |",
        "| --- | --- | --- | --- | --- | --- | --- |"
    ]
    for candidate in board["candidates"]:
        lines.append("| " + " | ".join([
            text(candidate["label"]),
            text(candidate["revision"]), candidate["verdict"],
            number(candidate["geomean_speedup"]),
            str(candidate["regressions"]),
            str(candidate["improvements"]),
            str(len(candidate["missing_metrics"]))
        ]) + " |")
    labels = [candidate["label"] for candidate in board["candidates"]]
    lines += [
        "", "## Per-metric matrix", "", "| Lane | Measurement | Baseline | " +
        " | ".join(map(text, labels)) + " | Best |",
        "| --- | --- | --- | " + " | ".join("---" for _ in labels) + " | --- |"
    ]
    for row in board["matrix"]:
        values = []
        for label in labels:
            value = row["candidates"].get(label)
            values.append(
                "MISSING" if value is None else
                f"{number(value['after'])}; {number(value['delta_pct'])}%; {number(value['speedup'])}x; {value['status']}"
            )
        lines.append("| " + " | ".join([
            text(row["lane"]),
            text(row["id"] + "/" + row["metric"]),
            number(row["baseline"]), *values,
            text(row["best"] or "—")
        ]) + " |")
    for key in ("failures", "incomplete_reasons"):
        lines += ["", "## " + key.replace("_", " ").title(), ""]
        lines.extend("- " + text(reason) for reason in board[key])
    return "\n".join(lines) + "\n"


def write_leaderboard(board, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        output,
        json.dumps(finite_json(board), indent=2, allow_nan=False) + "\n")
    atomic_write_text(output.with_suffix(".md"), leaderboard_markdown(board))
