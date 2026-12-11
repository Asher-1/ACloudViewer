#!/usr/bin/env python3
"""End-to-end field-by-field tracker parity: official ultralytics runtime vs
the qYOLO C++ tracker, on the SAME real detector output.

Pipeline:
  1. Deterministic synthetic frames (moving boxes on a noise field).
  2. Official YOLO detector (yolo26n.pt, predict mode) -> real per-frame
     detections (xywh center rows, row-order idx), identical bytes on both
     sides.
  3. Track those detections twice: through the official trackers
     (ultralytics 8.4.x TRACKER_MAP, installed package) and through the C++
     qYOLO tracker via track_parity_harness.
  4. Field-by-field diff: id/cls/idx must match EXACTLY (rows aligned by
     track id per frame); x1/y1/w/h within TOL_COORD px; score within
     TOL_SCORE.

Usage: python3 track_parity_check.py [--harness <bin>] [--frames N]
Not a ctest — needs the ultralytics package and a detector checkpoint.
"""
import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np

TOL_COORD = 5e-3  # px; float32 storage + Kalman float64 vs float32 rounding
TOL_SCORE = 5e-4

TYPES = ("bytetrack", "botsort", "ocsort", "deepocsort", "fasttrack",
         "tracktrack")

REPOSITORY_ROOT = Path(__file__).resolve().parents[5]


def build_configurations():
    selected = os.environ.get("AICORE_BUILD_CONFIG", "").strip()
    configs = ["Release", "RelWithDebInfo", "Debug", "MinSizeRel"]
    if selected:
        configs.insert(0, selected)
    return tuple(dict.fromkeys(configs))


def resolve_build_binary(name, build_root=None):
    """Resolve a CMake single- or multi-config helper executable."""
    requested = Path(name)
    if requested.is_file():
        return requested
    root = Path(build_root or os.environ.get("CLOUDVIEWER_BUILD_DIR", "build_app"))
    binary_name = requested.name
    candidates = []
    for config in build_configurations():
        candidates.extend((
            root / "bin" / config / binary_name,
            root / "bin" / "aicore_tests" / config / binary_name,
            root / "bin" / "plugin_test" / config / binary_name,
        ))
    candidates.extend((
        root / "bin" / binary_name,
        root / "bin" / "aicore_tests" / binary_name,
        root / "bin" / "plugin_test" / binary_name,
        requested,
    ))
    expanded = []
    for candidate in candidates:
        expanded.append(candidate)
        if os.name == "nt" and candidate.suffix.lower() != ".exe":
            expanded.append(candidate.with_name(candidate.name + ".exe"))
    return next((candidate for candidate in expanded if candidate.is_file()),
                expanded[0])


def make_frames(n, w=640, h=480):
    """Deterministic frames: real-object sprites (crops taken from bus.jpg,
    detected once) pasted at moving positions over a seeded noise field.
    Real patches keep the detector confident; the motion script exercises
    Lost/Refind/occlusion/flicker paths."""
    import cv2
    from PIL import Image
    ultralytics_root = Path(os.environ.get(
        "ULTRALYTICS_GGML_ROOT",
        str(REPOSITORY_ROOT.parent / "dl" / "ultralytics-ggml")))
    bus = ultralytics_root / "ultralytics" / "assets" / "bus.jpg"
    if not bus.is_file():
        raise FileNotFoundError(
            f"missing bus.jpg; set ULTRALYTICS_GGML_ROOT (looked in {bus})")
    src = np.asarray(Image.open(bus).convert("RGB"))

    from ultralytics import YOLO
    det_model = YOLO("yolo26n.pt")
    r = det_model.predict(src, conf=0.4, verbose=False, device="cpu")[0]
    d = r.boxes.cpu().numpy()
    order = np.argsort(-d.conf)[:2]
    sprites = []
    for i in order:
        x1, y1, x2, y2 = [int(v) for v in d.xyxy[i]]
        sprite = src[y1:y2, x1:x2]
        # Normalise sprite size so the paste always fits the canvas.
        scale = 110.0 / max(sprite.shape[:2])
        if scale < 1.0:
            sprite = cv2.resize(sprite, (max(1, int(sprite.shape[1] * scale)),
                                         max(1, int(sprite.shape[0] * scale))))
        sprites.append((int(d.cls[i]), sprite))
    assert len(sprites) == 2, "expected 2 detected sprites on bus.jpg"

    rng = np.random.default_rng(42)
    frames = []
    for f in range(n):
        img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        # sprite A: horizontal drive, gap at f%7==5 (Lost/Refind)
        if f % 7 != 5:
            sa = sprites[0][1]
            x = min(int(30 + f * 8.0), w - sa.shape[1] - 1)
            img[40:40 + sa.shape[0], x:x + sa.shape[1]] = sa
        # sprite B: vertical drive with occlusion window f=13..18
        if f < 12 or f > 18:
            sb = sprites[1][1]
            y = min(int(80 + f * 5.0), h - sb.shape[0] - 1)
            img[y:y + sb.shape[0], 420:420 + sb.shape[1]] = sb
        frames.append(np.ascontiguousarray(img))
    return frames


def detect_rows(model, frames):
    """Official detector rows: (cx, cy, w, h, conf, cls, idx) per frame."""
    out = []
    for img in frames:
        r = model.predict(img, conf=0.25, iou=0.7, verbose=False,
                          device="cpu")[0]
        det = r.boxes.cpu().numpy()
        xywh = det.xywh if not hasattr(det, "xywhr") else det.xywhr
        rows = [(float(xywh[i, 0]), float(xywh[i, 1]), float(xywh[i, 2]),
                 float(xywh[i, 3]), float(det.conf[i]), int(det.cls[i]), i)
                for i in range(len(xywh))]
        out.append(rows)
    return out


def official_track(type_name, rows_per_frame):
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import IterableSimpleNamespace, YAML
    import ultralytics
    yaml = (Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers" /
            f"{type_name}.yaml")
    cfg = IterableSimpleNamespace(**YAML.load(yaml))
    # The official runtime starts each tracker in a fresh process; the id
    # counter is class-global and TRACKTRACK (not a BYTETracker subclass)
    # never resets it in its ctor — normalise to a fresh process here.
    from ultralytics.trackers.basetrack import BaseTrack
    BaseTrack._count = 0
    tracker = TRACKER_MAP[type_name](args=cfg)

    # DetSet exposes exactly the attribute/boolean-index surface the official
    # trackers use (xywh/conf/cls + results[mask]); rows keep the row-order
    # idx in the last column so the rebuild preserves full-set indices.
    class DetSet:
        def __init__(self, rows):
            a = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
            self.xywh, self.conf = a[:, :4], a[:, 4]
            self.cls, self.idx = a[:, 5].astype(int), a[:, 6].astype(int)
            self._rows = [tuple(r) for r in a]
        def __len__(self): return len(self._rows)
        def __getitem__(self, m):
            return DetSet([self._rows[i] for i in np.flatnonzero(m)])

    cfg = IterableSimpleNamespace(**YAML.load(yaml))
    out = []
    for f, rows in enumerate(rows_per_frame):
        det = DetSet(rows)
        res = tracker.update(det, None)
        res = np.asarray(res).reshape(-1, 8)
        if len(res):
            # Official rows are [x1,y1,x2,y2,...]; normalise to tlwh so both
            # sides speak the same field order.
            res = res.copy()
            res[:, 2] -= res[:, 0]
            res[:, 3] -= res[:, 1]
        out.append(res)
    return out


def cpp_track(harness, type_name, rows_per_frame):
    lines = [f"TRACK {type_name}"]
    for f, rows in enumerate(rows_per_frame):
        lines.append(f"F {f} {len(rows)} " + " ".join(
            f"{r[0]:.6f} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f} {r[5]} {r[6]}"
            for r in rows))
    proc = subprocess.run([harness], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"harness failed: {proc.stderr[-300:]}")
    out = {}
    for line in proc.stdout.splitlines():
        if not line.startswith("F"):
            continue
        head, _, rest = line.partition(" ")
        rows = []
        for tok in rest.split("] ["):
            tok = tok.strip("[] ")
            if tok:
                v = tok.split(",")
                rows.append([float(v[0]), float(v[1]), float(v[2]),
                             float(v[3]), int(v[4]), float(v[5]), int(v[6]),
                             int(v[7])])
        out[int(head[1:])] = rows
    return out


def diff_frames(official, cpp):
    """Field-by-field comparison; rows aligned by track id per frame."""
    problems = []
    for f, (off, cpp_rows) in enumerate(zip(official, cpp)):
        off_by_id = {int(r[4]): r for r in off}
        cpp_by_id = {int(r[4]): r for r in cpp_rows}
        if set(off_by_id) != set(cpp_by_id):
            problems.append(f"F{f}: id sets differ "
                            f"{sorted(off_by_id)} vs {sorted(cpp_by_id)}")
            continue
        for tid in sorted(off_by_id):
            o, c = off_by_id[tid], cpp_by_id[tid]
            if int(o[6]) != int(c[6]) or int(o[7]) != int(c[7]):
                problems.append(f"F{f} id{tid}: cls/idx {o[6]},{o[7]} vs "
                                f"{c[6]},{c[7]}")
            for i, name in enumerate(("x1", "y1", "w", "h")):
                if abs(o[i] - c[i]) > TOL_COORD:
                    problems.append(f"F{f} id{tid}: {name} {o[i]:.4f} vs "
                                    f"{c[i]:.4f}")
            if abs(o[5] - c[5]) > TOL_SCORE:
                problems.append(f"F{f} id{tid}: score {o[5]:.5f} vs {c[5]:.5f}")
    return problems


def original_obb_frames(sequence):
    """Read pinned detector rows; keep RGB pixels on disk until each update."""
    data = json.loads(sequence.read_text())
    if data.get("schema") != 1 or data.get("task") != "obb":
        raise ValueError("expected an OBB sequence with schema 1")
    frames = data.get("frames", [])
    if not frames:
        raise ValueError("empty tracker sequence")
    previous = -1
    for frame in frames:
        index = frame["id"]
        if not isinstance(index, int) or index <= previous:
            raise ValueError("frame identities must be increasing integers")
        previous = index
        # Match the official detector's float32 arrays before either tracker.
        rows = np.asarray(frame["detections"], dtype=np.float32)
        if rows.size == 0:
            rows = rows.reshape(0, 7)
        if (rows.ndim != 2 or rows.shape[1] != 7 or
                not np.isfinite(rows).all() or (rows[:, 2:4] <= 0).any() or
            (rows[:, 4] < 0).any() or (rows[:, 4] > 1).any() or
            (rows[:, 5] < 0).any() or
            (rows[:, 5] != rows[:, 5].astype(int)).any() or
            (np.abs(rows[:, 6]) > 3.1515927).any()):
            raise ValueError(f"invalid OBB detection rows in frame {index}")
        frame["detections"] = rows
        if "rgb" in frame:
            path = (sequence.parent / frame["rgb"]).resolve()
            width, height = frame["width"], frame["height"]
            if (not isinstance(width, int) or not isinstance(height, int) or
                    min(width, height) < 1 or max(width, height) > 16384 or
                    width * height * 3 > 256 * 1024 * 1024 or
                    path.stat().st_size != width * height * 3):
                raise ValueError("invalid tightly packed RGB8 frame")
            frame["rgb"] = path
    return frames


def cpp_obb_track(harness, config, frames):
    """Use the existing tracker owner with exact OBB rows and optional pixels."""
    lines = ["TRACK_CONFIG " + json.dumps(str(config), ensure_ascii=False)]
    expected = set()
    for frame in frames:
        rows = frame["detections"]
        # The pinned YOLO.predict_shapes does not advance on empty detections.
        if not len(rows):
            continue
        expected.add(frame["id"])
        head = f'OBB {frame["id"]} {len(rows)}'
        if "rgb" in frame:
            head = (f'OBB_RGB {frame["id"]} {len(rows)} '
                    f'{frame["width"]} {frame["height"]} ' +
                    json.dumps(str(frame["rgb"]), ensure_ascii=False))
        values = []
        for index, row in enumerate(rows):
            values.extend(
                format(float(row[i]), ".9g") for i in (0, 1, 2, 3, 6, 4))
            values.extend((str(int(row[5])), str(index)))
        lines.append(head + " " + " ".join(values))
    result = subprocess.run([str(harness)],
                            input="\n".join(lines) + "\n",
                            capture_output=True,
                            text=True,
                            timeout=300)
    if result.returncode:
        raise RuntimeError(
            f"OBB tracker harness failed: {result.stderr[-2000:]}")
    output = {frame["id"]: [] for frame in frames}
    seen = set()
    for line in result.stdout.splitlines():
        if not line.startswith("F"):
            continue
        head, _, rest = line.partition(" ")
        index = int(head[1:])
        if index not in expected or index in seen:
            raise ValueError("unexpected or duplicate tracker frame")
        seen.add(index)
        for token in rest.split("] ["):
            token = token.strip("[] ")
            if not token:
                continue
            row = [float(value) for value in token.split(",")]
            if (len(row) != 9 or not np.isfinite(row).all() or row[5] <= 0 or
                    any(row[i] != int(row[i]) for i in (5, 7, 8)) or
                    min(row[7:]) < 0):
                raise ValueError("invalid OBB tracker output")
            output[index].append(row)
    if seen != expected:
        raise ValueError("missing tracker frames")
    return [output[frame["id"]] for frame in frames], result.stdout


def diff_obb_frames(official, candidate):
    """O(N): align by unique IDs; every coordinate and discrete field matters."""
    if len(official) != len(candidate):
        return ["frame count differs"]
    problems = []
    for index, (expected, actual) in enumerate(zip(official, candidate)):
        expected_ids = {row[5]: row for row in expected}
        actual_ids = {row[5]: row for row in actual}
        if (len(expected_ids) != len(expected) or
                len(actual_ids) != len(actual) or
                expected_ids.keys() != actual_ids.keys()):
            problems.append(f"F{index}: track identities differ")
            continue
        for identity, row in expected_ids.items():
            other = actual_ids[identity]
            if row[7:] != other[7:]:
                problems.append(
                    f"F{index} id{identity}: class or row index differs")
            if any(abs(row[i] - other[i]) > TOL_COORD for i in range(4)):
                problems.append(f"F{index} id{identity}: geometry differs")
            if abs(row[4] - other[4]) > 1e-5:
                problems.append(f"F{index} id{identity}: angle differs")
            if abs(row[6] - other[6]) > TOL_SCORE:
                problems.append(f"F{index} id{identity}: confidence differs")
    return problems


def check_original_obb(args):
    """Compare with the pinned X-AnyLabeling tracker, including its RGB GMC path.

    This certifies tracker association on supplied detector rows only. Model
    accuracy, the no-track shape fallback and real video/UI are separate gates.
    """
    import cv2
    import yaml

    sys.path.insert(0, str(REPOSITORY_ROOT / "core/AICore/tests/yolo"))
    from test_yolo_official_reference import digest, source_identity

    source = args.xanylabeling_source.resolve()
    provenance = source_identity(source, args.source_revision, "anylabeling")
    config = source / "anylabeling/configs/auto_labeling" / args.source_config
    pinned = subprocess.check_output([
        "git", "-C",
        str(source), "show",
        f"{args.source_revision}:{config.relative_to(source).as_posix()}"
    ])
    if config.read_bytes() != pinned:
        raise ValueError("modified original tracker configuration")
    model_config = yaml.safe_load(pinned)
    if model_config["type"] not in ("yolo11_obb_track", "yolov8_obb_track"):
        raise ValueError("expected an original OBB tracker configuration")
    settings = model_config["tracker"]
    if settings["tracker_type"] != "botsort" or settings["with_reid"]:
        raise ValueError("expected the original motion-only BoT-SORT contract")
    directory = source / "anylabeling/services/auto_labeling/trackers"
    files = {}
    for path in directory.rglob("*.py"):
        original = subprocess.check_output([
            "git", "-C",
            str(source), "show",
            f"{args.source_revision}:{path.relative_to(source).as_posix()}"
        ])
        if path.read_bytes() != original:
            raise ValueError(f"modified original tracker: {path}")
        files[str(path.relative_to(source))] = digest(path)
    # Load the unchanged relative-import package without importing the Qt UI
    # or its unrelated tracker registry. No tracker method is replaced.
    package = "_xanylabeling_pinned_tracker"
    module = types.ModuleType(package)
    module.__path__ = [str(directory)]
    for name in list(sys.modules):
        if name == package or name.startswith(package + "."):
            del sys.modules[name]
    sys.modules[package] = module
    original_type = importlib.import_module(package + ".bot_sort").BOTSORT
    cv2.setNumThreads(args.threads)
    frames = original_obb_frames(args.sequence)
    for frame in frames:
        if "rgb" in frame and digest(frame["rgb"]) != frame["pixel_sha256"]:
            raise ValueError("RGB8 pixel pin mismatch")
    flat = args.json_out.with_suffix(".tracker.yaml")
    flat.parent.mkdir(parents=True, exist_ok=True)
    flat.write_text(yaml.safe_dump(settings))
    harness_pin = digest(args.harness)
    references, candidates, hashes = [], [], []
    for _ in range(2):
        cv2.setRNGSeed(0)
        tracker = original_type(types.SimpleNamespace(**settings),
                                frame_rate=30)
        reference = []
        for frame in frames:
            rows = frame["detections"]
            if not len(rows):
                reference.append([])
                continue
            image = None
            if "rgb" in frame:
                image = np.frombuffer(frame["rgb"].read_bytes(), dtype=np.uint8)
                image = image.reshape(frame["height"], frame["width"], 3)
            # Preserve the original RGB bytes even though its GMC calls
            # BGR2GRAY. A color-order mismatch must fail rather than be hidden.
            tracked = tracker.update(rows[:, 4], rows[:, [0, 1, 2, 3, 6]],
                                     rows[:, 5], image)
            tracked = np.asarray(tracked).reshape(-1, 9)
            if not np.isfinite(tracked).all():
                raise ValueError("non-finite original tracker result")
            reference.append(tracked.tolist())
        candidate, stdout = cpp_obb_track(args.harness, flat, frames)
        references.append(reference)
        candidates.append(candidate)
        hashes.append(hashlib.sha256(stdout.encode()).hexdigest())
    problems = diff_obb_frames(references[0], candidates[0])
    problems.extend(diff_obb_frames(references[1], candidates[1]))
    rows = sum(len(frame) for frame in references[0])
    stable = references[0] == references[1] and candidates[0] == candidates[1]
    inputs_unchanged = (digest(args.harness) == harness_pin and
                        flat.read_text() == yaml.safe_dump(settings) and all(
                            digest(frame["rgb"]) == frame["pixel_sha256"]
                            for frame in frames
                            if "rgb" in frame))
    provenance.update(config_sha256=digest(config),
                      tracker_files=files,
                      tracker_config=settings)
    report = dict(
        reference_id=f"X-AnyLabeling@{args.source_revision}:{digest(config)}",
        source_provenance=provenance,
        harness_sha256=harness_pin,
        sequence_sha256=digest(args.sequence),
        frames=len(frames),
        reference_rows=rows,
        coordinate_tolerance_px=TOL_COORD,
        confidence_tolerance=TOL_SCORE,
        angle_tolerance_rad=1e-5,
        empty_frames_skip_update=True,
        original_rgb_gmc_preserved=True,
        gmc_frames=sum("rgb" in frame and len(frame["detections"]) > 0
                       for frame in frames),
        token_hash=hashes[0],
        stable=stable,
        inputs_unchanged=inputs_unchanged,
        problems=problems,
        official=references[0],
        candidate=candidates[0],
        model_acceptance=False,
        video_ui_acceptance=False,
        scope="Association on identical supplied OBB detector rows only",
        passed=rows > 0 and stable and inputs_unchanged and not problems)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=None)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--detector", default="yolo26n.pt")
    ap.add_argument("--xanylabeling-source", type=Path)
    ap.add_argument("--source-revision")
    ap.add_argument("--source-config")
    ap.add_argument("--sequence", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.harness is None:
        args.harness = str(resolve_build_binary("track_parity_harness"))
    if args.xanylabeling_source:
        if (not args.source_revision or not args.source_config or
                Path(args.source_config).name != args.source_config or
                not args.sequence or not args.json_out or
                not 1 <= args.threads <= 6):
            ap.error("original OBB tracking requires revision, config, sequence, "
                     "output and 1-6 threads")
        return check_original_obb(args)

    from ultralytics import YOLO
    model = YOLO(args.detector)
    frames = make_frames(args.frames)
    rows = detect_rows(model, frames)
    print(f"detector rows: {[len(r) for r in rows]}")

    failed = 0
    for t in TYPES:
        official = official_track(t, rows)
        cpp = cpp_track(args.harness, t, rows)
        problems = diff_frames(official, [cpp.get(f, [])
                                          for f in range(len(official))])
        n_rows = sum(len(o) for o in official)
        if problems:
            failed += 1
            print(f"{t:11s} FAIL ({len(problems)} field diffs over "
                  f"{n_rows} rows); first: {problems[0]}")
        else:
            print(f"{t:11s} PASS ({n_rows} rows, field-by-field identical "
                  f"within tol)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    raise SystemExit(main())
