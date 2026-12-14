#!/usr/bin/env python3
"""Run the AICore `table` task against labelled table ground truth.

Each GT image is one table (PubTabNet-style ``val.txt`` lines with a ``gt``
HTML field, e.g. the PaddleX ``table_rec_dataset_examples`` package). Every
selected backend x SLANet quantization row runs ``bench_table`` (OCR det/rec
+ table structure + cell assignment) over the whole list and is scored with
``table_teds.py`` (PubTabNet TEDS, identical to the upstream APTED
implementation):

    teds              mean TEDS (structure + cell text) against the GT
    teds_s            mean TEDS-S (structure only)
    structure_exact   fraction of tables whose structure tree is identical
                      to the GT (TEDS-S == 1)

Composed mode (``--layout-quant``): the GT lines are full pages from
``make_table_layout_pages.py`` carrying the pasted ``table_box``. The page
runs layout -> table regions -> structure -> det/rec cell text; the scored
table is the predicted one with the highest IoU against ``table_box`` (none
with IoU >= 0.5 scores 0 and counts as a missed detection). The extra metric

    table_recall      fraction of pages whose GT table was found

may not fall below the official composed chain on the same pages
(``run_paddle_table_baseline.py --layout-reference``: the upstream layout
labels some synthetic-border tables "figure", so its recall is < 1), and
the TEDS gate compares against that composed Paddle row.

The official reference is the PaddleX pipeline with the same upstream
models (``run_paddle_table_baseline.py``): either its predictions are
scored here (``--paddle-predictions``), or its pinned means are supplied
(``--paddle-teds``/``--paddle-teds-s``). A row passes when

    teds   >= paddle_teds   - teds_tolerance
    teds_s >= paddle_teds_s - teds_s_tolerance

One JSON summary line per row is printed (``validate_all.py`` generic
parser); the full report with per-image scores goes to ``--output``.
The exit code is non-zero when any row fails its gate.

Composed-page rows (``--layout-quant``) score the nominal draw by default.
``--jitter-ensemble`` instead re-runs the whole page at integer shifts
(-1,-1), (0,0), (+1,+1) and reports per-page means (a table missed at an
offset scores 0 there). The composed chain is knife-edge sensitive: a
sub-pixel layout-region delta crosses the int-truncation crop boundary and
flips the SLANet structure decode (measured: 0.3 px -> 13x3 -> 13x4 columns,
-0.22 TEDS on one pinned page), so a single draw measures which pages happen
to sit on a decode boundary. The ensemble measures placement robustness
instead; measured on the pinned 100-page set it costs f32 -0.009 TEDS and
q8_0 -0.008 (f32 0.5432 -> 0.5344, q8_0 0.5413 -> 0.5329), i.e. the gap
between quantizations shrinks to ~0.0015 while the absolute level sits well
below a pinned single-draw Paddle reference - compare it only against a
Paddle baseline drawn under the same protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from runtime_environment import binary_runtime_directories, prepend_runtime_paths
from digest_utils import sha256_file

SCRIPT_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("table_teds",
                                              SCRIPT_DIR / "table_teds.py")
assert SPEC and SPEC.loader
TEDS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TEDS)

QUANTS = ("f32", "f16", "q8_0")

# Composed-page placement ensemble. The diagonal integer shifts land the
# layout box on both the x and the y int-truncation boundary of the crop,
# which is where the structure decode flips.
JITTER_OFFSETS = ((-1, -1), (0, 0), (1, 1))


def load_ground_truth(
        path: Path) -> tuple[dict[str, str], dict[str, list[float]]]:
    """filename (relative to the image root) -> GT HTML (file order), plus
    the pasted table box of composed pages (empty for cropped tables)."""
    rows: dict[str, str] = {}
    boxes: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "gt" not in record:
            raise ValueError(f"{path}: line without a 'gt' HTML field")
        rows[record["filename"]] = record["gt"]
        if "table_box" in record:
            boxes[record["filename"]] = record["table_box"]
    return rows, boxes


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] -
                                                             b[1]) - inter
    return inter / union if union > 0 else 0.0


def runtime_environment(bench: Path, extra_dirs: list[Path]) -> dict[str, str]:
    environment = os.environ.copy()
    directories = [*binary_runtime_directories(bench), *extra_dirs]
    prepend_runtime_paths(environment, directories)
    return environment


def score(predictions: dict[str, str], truth: dict[str, str]) -> dict:
    per_image = {}
    for name, gt in truth.items():
        html = predictions.get(name, "")
        per_image[name] = {
            "teds": TEDS.teds(html, gt),
            "teds_s": TEDS.teds(html, gt, structure_only=True)
        }
    teds = [row["teds"] for row in per_image.values()]
    teds_s = [row["teds_s"] for row in per_image.values()]
    return {
        "images": len(per_image),
        "teds": statistics.fmean(teds),
        "teds_s": statistics.fmean(teds_s),
        "structure_exact": sum(v == 1.0 for v in teds_s) / len(teds_s),
        "per_image": per_image
    }


def _run_bench_images(args, backend: str, quant: str, environment: dict[str,
                                                                        str],
                      images: dict[str, str], boxes: dict[str, list[float]],
                      raw_path: Path) -> tuple[dict[str, str], int, dict]:
    """Run bench_table over an explicit {name: image_path} list.

    Returns ({name: predicted html}, pages whose best region IoU >= 0.5,
    bench summary). With `boxes`, the scored table is the predicted region
    with the highest IoU against the (already offset) table_box; a miss
    scores an empty prediction.
    """
    table_model = args.models_dir / f"slanet-plus-table-{quant}.gguf"
    det_model = args.models_dir / f"ppocr-det-ch-{args.ocr_quant}.gguf"
    rec_model = args.models_dir / f"ppocr-rec-ch-{args.ocr_quant}.gguf"
    models = [table_model, det_model, rec_model]
    if args.layout_quant:
        models.append(args.models_dir /
                      f"pplcnet-layout-{args.layout_quant}.gguf")
    for model in models:
        if not model.is_file():
            raise FileNotFoundError(model)
    list_path = raw_path.with_name(raw_path.stem + "_list.txt")
    list_path.write_text("".join(path + "\n" for path in images.values()),
                         encoding="utf-8")
    command = [
        str(args.bench),
        "--table",
        str(table_model),
        "--det",
        str(det_model),
        "--rec",
        str(rec_model),
        "--device",
        backend,
        "--threads",
        str(args.threads),
        "--warmups",
        str(args.warmups),
        # Official table pipeline text detection: max 960 long side.
        "--det-limit-type",
        "1",
        "--det-max-side",
        "960",
        "--list",
        str(list_path)
    ]
    if args.layout_quant:
        command += ["--layout", str(models[3]), "--layout-regions"]
    if args.bench_region_fallback_mask:
        command += [
            "--region-fallback-mask",
            str(args.bench_region_fallback_mask)
        ]
    if args.bench_cell_join_mode:
        command += ["--cell-join-mode", str(args.bench_cell_join_mode)]
    completed = subprocess.run(command,
                               text=True,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE,
                               env=environment,
                               check=False)
    raw_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"bench_table failed ({completed.returncode}): "
                           f"{' '.join(command)}\n{completed.stderr[-4000:]}")
    path_to_name = {path: name for name, path in images.items()}
    predictions: dict[str, str] = {}
    summary: dict = {}
    found = 0
    for line in completed.stdout.splitlines():
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if record.get("summary"):
            summary = record
            continue
        name = path_to_name.get(record["image"])
        if name is None:  # bench echoes the path verbatim; tolerate a
            name = path_to_name.get(str(Path(
                record["image"]).resolve()))  # normalized form
        if name is None:
            raise RuntimeError(f"bench_table reported unknown image "
                               f"{record['image']!r}")
        tables = record["tables"]
        if name in boxes:
            # Composed page: the predicted table covering the pasted GT box.
            best = max(tables,
                       key=lambda t: box_iou(t["box"], boxes[name]),
                       default=None)
            hit = best is not None and box_iou(best["box"], boxes[name]) >= 0.5
            found += hit
            predictions[name] = best["html"] if hit else ""
        else:
            predictions[name] = tables[0]["html"] if tables else ""
    if len(predictions) != len(images):
        raise RuntimeError(f"bench_table returned {len(predictions)} of "
                           f"{len(images)} images")
    return predictions, found, summary


def run_bench(args, backend: str, quant: str, truth: dict[str, str],
              boxes: dict[str, list[float]],
              environment: dict[str, str]) -> tuple[dict[str, str], dict]:
    images = {name: str(args.image_root / name) for name in truth}
    predictions, found, summary = _run_bench_images(
        args, backend, quant, environment, images, boxes,
        args.output / f"aicore_{backend}_{quant}.jsonl")
    if boxes:
        summary["table_recall"] = found / len(truth)
    return predictions, summary


def _shifted_page(src: Path, dst: Path, dy: int, dx: int) -> str:
    """Materialize the page cropped by (dy, dx) at the top-left corner.

    cv2, like the compositor, keeps the pipeline dependency-free; the 1 px
    crop is what moves the int-truncation boundary relative to the content.
    """
    import cv2
    if dst.is_file():
        return str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    page = cv2.imread(str(src))
    if page is None:
        raise RuntimeError(f"cannot read composed page {src}")
    height, width = page.shape[:2]
    shifted = page[max(dy, 0):height + min(dy, 0),
                   max(dx, 0):width + min(dx, 0)]
    if not cv2.imwrite(str(dst), shifted):
        raise RuntimeError(f"cannot write jittered page {dst}")
    return str(dst)


def composed_ensemble(args,
                      backend: str,
                      quant: str,
                      environment: dict[str, str],
                      truth: dict[str, str],
                      boxes: dict[str, list[float]],
                      offsets=JITTER_OFFSETS) -> tuple[dict, int, dict, dict]:
    """Run the composed chain once per integer placement offset.

    Returns ({offset: {name: html}}, nominal found count, nominal summary,
    {offset: summary}). Only the non-zero offsets need new page files; the
    nominal draw reads the pages the compositor wrote.
    """
    per_offset: dict[tuple[int, int], dict[str, str]] = {}
    summaries: dict[tuple[int, int], dict] = {}
    nominal_found = 0
    for offset in offsets:
        dy, dx = offset
        images: dict[str, str] = {}
        offset_boxes: dict[str, list[float]] = {}
        # shifted = page[max(dy,0):H+min(dy,0), max(dx,0):W+min(dx,0)], so
        # original content moves by (-max(dx,0), -max(dy,0)); the (-1,-1)
        # crop only drops the bottom/right edge and keeps coordinates.
        shift_x, shift_y = max(dx, 0), max(dy, 0)
        for name in truth:
            src = args.image_root / name
            if offset == (0, 0):
                images[name] = str(src)
                offset_boxes[name] = list(boxes[name])
            else:
                dst = args.output / "jitter" / (
                    Path(name).stem + f"_j{dy}_{dx}" + Path(name).suffix)
                images[name] = _shifted_page(src, dst, dy, dx)
                # box layout is [x0, y0, x1, y1]
                offset_boxes[name] = [
                    boxes[name][0] - shift_x, boxes[name][1] - shift_y,
                    boxes[name][2] - shift_x, boxes[name][3] - shift_y
                ]
        raw = args.output / (f"aicore_{backend}_{quant}.jsonl" if offset == (
            0, 0) else f"aicore_{backend}_{quant}_j{dy}_{dx}.jsonl")
        predictions, found, summary = _run_bench_images(args, backend, quant,
                                                        environment, images,
                                                        offset_boxes, raw)
        per_offset[offset] = predictions
        summaries[offset] = summary
        if offset == (0, 0):
            nominal_found = found
    return per_offset, nominal_found, summaries[(0, 0)], summaries


def score_ensemble(per_offset: dict, truth: dict[str, str]) -> dict:
    """Per-page mean TEDS over the placement offsets (miss scores 0)."""
    offsets = sorted(per_offset)
    per_image = {}
    for name, gt in truth.items():
        draws = [TEDS.teds(per_offset[o].get(name, ""), gt) for o in offsets]
        draws_s = [
            TEDS.teds(per_offset[o].get(name, ""), gt, structure_only=True)
            for o in offsets
        ]
        per_image[name] = {
            "teds": statistics.fmean(draws),
            "teds_s": statistics.fmean(draws_s),
            "per_offset_teds": draws
        }
    teds = [row["teds"] for row in per_image.values()]
    teds_s = [row["teds_s"] for row in per_image.values()]
    return {
        "images": len(per_image),
        "teds": statistics.fmean(teds),
        "teds_s": statistics.fmean(teds_s),
        "structure_exact": sum(v == 1.0 for v in teds_s) / len(teds_s),
        "jitter_offsets": [list(o) for o in offsets],
        "per_image": per_image
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground-truth",
                        type=Path,
                        required=True,
                        help="PubTabNet-style val.txt with a 'gt' HTML field")
    parser.add_argument("--ground-truth-sha256", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument(
        "--models-dir",
        type=Path,
        required=True,
        help="ocr_models cache (det/rec + slanet-plus-table GGUFs)")
    parser.add_argument("--runtime-lib-dir",
                        type=Path,
                        action="append",
                        default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backends",
                        nargs="+",
                        default=("cuda", "vulkan"),
                        choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--quants", nargs="+", default=QUANTS, choices=QUANTS)
    parser.add_argument("--ocr-quant", default="f32", choices=QUANTS)
    parser.add_argument("--compose-pages",
                        action="store_true",
                        help="compose one document page per cropped GT table "
                        "(make_table_layout_pages.py) under --output")
    parser.add_argument("--pages-sha256",
                        default="",
                        help="pin the composed pages.txt")
    parser.add_argument("--layout-quant",
                        choices=QUANTS,
                        help="composed pages: run pplcnet-layout-<quant> and "
                        "score the table found over each table_box")
    parser.add_argument(
        "--jitter-ensemble",
        action="store_true",
        help="composed pages: also draw the chain at (-1,-1) and "
        "+(+1,+1) px page shifts and report per-page means; "
        "compare only against an ensemble Paddle baseline")
    parser.add_argument(
        "--bench-region-fallback-mask",
        type=int,
        default=0,
        help="pass --region-fallback-mask <mask> to bench_table: "
        "bit i = layout class id i accepted as a table crop "
        "when the page has no \"table\" region (CDLA labels "
        "some synthetic-border tables figure; Figure bit = 4)")
    parser.add_argument("--bench-cell-join-mode",
                        type=int,
                        default=0,
                        help="pass --cell-join-mode <mode> to bench_table: "
                        "1 = stacked-line-aware cell text join (0 keeps "
                        "the upstream space join)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--paddle-predictions",
                        type=Path,
                        help="run_paddle_table_baseline.py output to score")
    parser.add_argument("--paddle-teds", type=float)
    parser.add_argument("--paddle-teds-s", type=float)
    parser.add_argument("--paddle-table-recall",
                        type=float,
                        help="composed pages: pinned Paddle table_recall")
    parser.add_argument("--teds-tolerance", type=float, default=0.005)
    parser.add_argument("--teds-s-tolerance", type=float, default=0.002)
    args = parser.parse_args()

    digest = sha256_file(args.ground_truth)
    if digest.lower() != args.ground_truth_sha256.lower():
        parser.error(f"ground-truth SHA-256 mismatch: expected "
                     f"{args.ground_truth_sha256}, got {digest}")
    args.output.mkdir(parents=True, exist_ok=True)
    ground_truth = args.ground_truth
    pages_digest = ""
    if args.compose_pages:
        # Deterministic page composition from the pinned cropped GT; the
        # composed pages.txt (GT HTML + pasted boxes) is pinned separately.
        if not args.layout_quant:
            parser.error("--compose-pages needs --layout-quant")
        spec = importlib.util.spec_from_file_location(
            "make_table_layout_pages",
            SCRIPT_DIR / "make_table_layout_pages.py")
        assert spec and spec.loader
        composer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(composer)
        composer.compose_pages(args.ground_truth, args.image_root, args.output)
        ground_truth = args.output / "pages.txt"
        args.image_root = args.output
        pages_digest = sha256_file(ground_truth)
        if args.pages_sha256 and pages_digest != args.pages_sha256.lower():
            parser.error(f"composed pages SHA-256 mismatch: expected "
                         f"{args.pages_sha256}, got {pages_digest}")
    truth, boxes = load_ground_truth(ground_truth)
    if not truth:
        parser.error("ground truth contains no tables")
    if bool(args.layout_quant) != bool(boxes):
        parser.error(
            "--layout-quant needs composed pages with table_box "
            "(--compose-pages or make_table_layout_pages.py) and vice versa")

    paddle: dict = {}
    if args.paddle_predictions:
        predictions = {}
        found = 0
        for line in args.paddle_predictions.read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                name = record["image"]
                if name in boxes:
                    # Composed pages: the same table selection as AICore.
                    best = max(record.get("tables", []),
                               key=lambda t: box_iou(t["box"], boxes[name]),
                               default=None)
                    hit = best is not None and box_iou(best["box"],
                                                       boxes[name]) >= 0.5
                    found += hit
                    predictions[name] = best["html"] if hit else ""
                else:
                    predictions[name] = record["html"]
        paddle = score(predictions, truth)
        if boxes:
            paddle["table_recall"] = found / len(truth)
        paddle["source"] = str(args.paddle_predictions)
        paddle["sha256"] = sha256_file(args.paddle_predictions)
    elif args.paddle_teds is not None and args.paddle_teds_s is not None:
        paddle = {
            "teds": args.paddle_teds,
            "teds_s": args.paddle_teds_s,
            "source": "pinned"
        }
        if args.paddle_table_recall is not None:
            paddle["table_recall"] = args.paddle_table_recall
    else:
        parser.error(
            "supply --paddle-predictions or --paddle-teds/--paddle-teds-s")

    environment = runtime_environment(args.bench, args.runtime_lib_dir)
    report = {
        "ground_truth": str(args.ground_truth),
        "ground_truth_sha256": digest,
        "dataset_revision": args.dataset_revision,
        "ocr_quant": args.ocr_quant,
        "layout_quant": args.layout_quant or "",
        "pages_sha256": pages_digest,
        "paddle": {
            k: v for k, v in paddle.items() if k != "per_image"
        },
        "tolerances": {
            "teds": args.teds_tolerance,
            "teds_s": args.teds_s_tolerance
        },
        "rows": []
    }
    failed = False
    for backend in args.backends:
        for quant in args.quants:
            if boxes and args.jitter_ensemble:
                per_offset, found, summary, _ = composed_ensemble(
                    args, backend, quant, environment, truth, boxes)
                row = score_ensemble(per_offset, truth)
                summary["table_recall"] = found / len(truth)
            else:
                predictions, summary = run_bench(args, backend, quant, truth,
                                                 boxes, environment)
                row = score(predictions, truth)
            row.update({
                "task": "table",
                "backend": backend,
                "quant": quant,
                "device": summary.get("device", ""),
                "table_p50_ms": summary.get("table_p50_ms", 0.0),
                "table_p95_ms": summary.get("table_p95_ms", 0.0),
                "total_p50_ms": summary.get("total_p50_ms", 0.0),
                "total_p95_ms": summary.get("total_p95_ms", 0.0)
            })
            if boxes:
                row["layout_quant"] = args.layout_quant
                row["table_recall"] = summary["table_recall"]
            row["delta_teds"] = row["teds"] - paddle["teds"]
            row["delta_teds_s"] = row["teds_s"] - paddle["teds_s"]
            failures = []
            if row["delta_teds"] < -args.teds_tolerance:
                failures.append("TEDS below Paddle tolerance")
            if row["delta_teds_s"] < -args.teds_s_tolerance:
                failures.append("TEDS-S below Paddle tolerance")
            if boxes and row["table_recall"] < paddle.get("table_recall", 1.0):
                failures.append("layout found fewer GT tables than Paddle")
            row["passes_paddle_gate"] = 0 if failures else 1
            row["gate_failures"] = failures
            failed = failed or bool(failures)
            report["rows"].append(row)
            print(json.dumps({
                k: v for k, v in row.items() if k != "per_image"
            },
                             ensure_ascii=False),
                  flush=True)
    report_path = args.output / "table_gt_matrix.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) +
                           "\n",
                           encoding="utf-8")
    print(
        json.dumps({
            "report": str(report_path),
            "rows": len(report["rows"]),
            "paddle_teds": paddle["teds"],
            "paddle_teds_s": paddle["teds_s"],
            "all_pass": 0 if failed else 1
        }))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
