#!/usr/bin/env python3
"""Plugin-path pi4 tracking parity against the upstream reference CLI.

The AICore row (validation_manifest ``multi_view_recon-upstream-frames-tracking``)
proves the tracking head on one shared f32 tensor.  This check closes the
plugin half of the chain: the REAL MultiViewReconWorker (the dialog thread)
with the pi4 page options - Images input, the official pi4.io.load_images
LANCZOS resize to the 512 target, tracking on, query frame 0, scene
studio arrays - runs on the backend, the frames exactly as fed are written
back as the f32 (S,3,H,W) ``frames.bin`` the reference consumes, and
``vggt-cli --bin --tracking`` runs on those very bytes.  Every common typed
output (pose / depth / tracks / visibility / track_conf / dynamic_mask /
tracks_3d) must stay inside the ``frames-pi4-tracking`` comparator profile.

The reference tracker builds a square refinement grid and aborts on
non-square frames, so the sampled video frames are centre-cropped to the
shorter-side square BEFORE the plugin sees them (the only deviation from
the dialog's video path; the plugin then applies the official 288 -> 512
LANCZOS rule to that square like it does to any image).  Not a ctest:
needs a GGUF, a video, a GPU/CPU backend and the reference checkout.

  python3 check_pi4_tracking_upstream.py --harness <multi_view_recon_worker_parity_harness>
      --model pi4-q8_0.gguf --video kart.mp4 --backend cuda
      --reference <upstream reference checkout> --out <dir>
      [--stride 2] [--frames 8] [--query 0] [--threads N]

Exit: 0 pass, 1 fail, 2 usage, 77 missing prerequisite.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
AICORE_SCRIPTS = SCRIPT_DIR.parents[4] / "core" / "AICore" / "scripts"
sys.path.insert(0, str(AICORE_SCRIPTS))

import run_multi_view_recon_upstream_parity as upstream  # noqa: E402

PROFILE = "frames-pi4-tracking"
RAW_OUTPUTS = ("pose.bin", "depth.bin", "tracks.bin", "visibility.bin",
               "track_conf.bin", "dynamic_mask.bin", "tracks_3d.bin")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--backend", required=True, choices=sorted(
        upstream.UPSTREAM_BACKEND_NAMES))
    parser.add_argument("--reference", type=Path, required=True,
                        help="pinned upstream MultiViewRecon reference checkout "
                             "(https://github.com/Asher-1/MultiViewRecon)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--frames", type=int, default=8,
                        help="sampled frames (>= 2; one joint forward)")
    parser.add_argument("--query", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    return args


def square_frames(video: Path, stride: int, count: int, out: Path) -> list[Path]:
    """Official load_images sampling (cv2 sequential read, index % stride)
    + the centre square crop the reference tracker needs."""
    import cv2  # the official pi4.io.load_images video decoder

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video}")
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    index = 0
    try:
        while len(paths) < count:
            ok, bgr = capture.read()
            if not ok:
                break
            keep = index % stride == 0
            index += 1
            if not keep:
                continue
            side = min(bgr.shape[0], bgr.shape[1])
            top = (bgr.shape[0] - side) // 2
            left = (bgr.shape[1] - side) // 2
            path = out / f"{len(paths):06d}.png"
            cv2.imwrite(str(path), bgr[top:top + side, left:left + side])
            paths.append(path)
    finally:
        capture.release()
    if len(paths) < 2:
        raise ValueError(f"{video}: fewer than 2 frames sampled")
    return paths


def frames_bin(frame_dir: Path, out: Path) -> tuple[Path, int, int, int]:
    """The fed frames as the f32 (S,3,H,W) RGB/255 tensor of
    test_multi_view_recon_upstream_frames (identity resample)."""
    from PIL import Image

    members = sorted(frame_dir.glob("*.png"))
    if not members:
        raise ValueError(f"no fed frames under {frame_dir}")
    planes = []
    width = height = 0
    for member in members:
        with Image.open(member) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        height, width = rgb.shape[:2]
        planes.append(np.transpose(rgb, (2, 0, 1)).reshape(-1) / np.float32(255))
    tensor = np.concatenate(planes)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "frames.bin"
    tensor.astype("<f4").tofile(path)
    return path, len(members), height, width


def build_root(harness: Path) -> Path:
    """The CMake build directory owning the harness (foreign libggml guard
    of the reference environment)."""
    for parent in harness.resolve().parents:
        if (parent / "CMakeCache.txt").is_file():
            return parent
    return harness.resolve().parent


def main() -> int:
    args = parse_args()
    harness = args.harness.resolve()
    cli = upstream.upstream_cli(args.reference.expanduser().resolve(),
                                args.backend)
    for path, what in ((harness, "plugin worker harness"), (args.model, "model"),
                       (args.video, "video"), (cli, "reference vggt-cli")):
        if not path.is_file():
            return upstream.skip(f"missing {what}: {path}")
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. the real worker on the Images path with tracking + scene arrays
    try:
        squares = square_frames(args.video, args.stride, args.frames,
                                out / "square")
    except (OSError, ValueError) as exc:
        return upstream.fail(f"cannot sample {args.video}: {exc}")
    raw_dir, frame_dir = out / "candidate", out / "fed"
    code, text = upstream.run(
        [str(harness), str(args.model), args.backend, "0", "-",
         "--tracking", str(args.query), "--raw-dir", str(raw_dir),
         "--frames-dir", str(frame_dir), "--scene-zip", str(out / "scene.zip")]
        + [str(path) for path in squares],
        None, out / "harness.log", args.timeout)
    summary = upstream.last_json(text)
    if code != 0 or summary is None:
        return upstream.fail(f"plugin harness exit {code}")
    scene = summary.get("scene") or {}
    views = int(summary["views"])
    dense_w, dense_h = int(summary["result"]["width"]), int(summary["result"]["height"])

    # 2. the exact fed frames as the reference tensor
    frames, fed, fed_h, fed_w = frames_bin(frame_dir, out)
    if (fed, fed_h, fed_w) != (views, dense_w, dense_h):
        return upstream.fail(f"fed frames {fed}x{fed_w}x{fed_h} != result "
                             f"{views}x{dense_w}x{dense_h}")

    # 3. upstream vggt-cli --bin --tracking on the same bytes
    try:
        identity = upstream.reference_identity(args.reference)
    except (OSError, subprocess.CalledProcessError) as exc:
        return upstream.fail(f"cannot read reference identity: {exc}")
    stale = upstream.newer_source(args.reference, cli)
    if stale is not None:
        return upstream.fail(f"reference build {cli} is older than {stale}")
    build = build_root(harness)
    ref_env = upstream.reference_env(build, args.reference)
    foreign = upstream.foreign_ggml(cli, ref_env, args.reference)
    if foreign:
        return upstream.fail("reference vggt-cli would bind a foreign libggml: "
                             + ", ".join(foreign))
    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    (out / "ref").mkdir()
    code, text = upstream.run(
        [str(cli), "--model", str(args.model), "--bin", str(frames),
         "--H", str(dense_h), "--W", str(dense_w), "--S", str(views),
         "--threads", str(threads), "--out-prefix", str(out / "ref" / "up"),
         "--tracking", "--query-frame", str(args.query)],
        ref_env, out / "reference.log", args.timeout)
    if code != 0:
        return upstream.fail(f"reference vggt-cli exit {code}")
    meta = json.loads((out / "ref" / "up.meta.json").read_text(encoding="utf-8"))
    if meta.get("backend") != upstream.UPSTREAM_BACKEND_NAMES[args.backend]:
        return upstream.fail(f"reference resolved backend {meta.get('backend')!r}")
    if [meta.get(k) for k in ("S", "H", "W")] != [views, dense_h, dense_w]:
        geometry = [meta.get(k) for k in ("S", "H", "W")]
        return upstream.fail(f"reference geometry {geometry} != candidate "
                             f"{[views, dense_h, dense_w]}")

    # 4. comparator
    report_path = out / "parity.json"
    code, _ = upstream.run(
        [sys.executable, str(upstream.COMPARATOR), "--profile", PROFILE,
         "--candidate-raw", str(raw_dir), "--reference-raw", str(out / "ref"),
         "--report", str(report_path)],
        None, out / "compare.log", args.timeout)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    compared = report.get("raw_files", [])
    missing = sorted(set(RAW_OUTPUTS) - set(compared))
    result = {
        "pass": code == 0 and report["pass"] and not missing,
        "profile": PROFILE,
        "video": str(args.video), "stride": args.stride, "views": views,
        "height": dense_h, "width": dense_w, "query_frame": args.query,
        "threads": threads,
        "scene": scene,
        "reference": dict(identity, backend=meta["backend"]),
        "bound_ratio": upstream.bound_ratio(report, report["thresholds"]),
        "raw_files_compared": len(compared),
        "missing_outputs": missing,
        "failures": report["failures"],
        "per_file": {name: {"max_abs": stats["max_abs"], "mean_abs": stats["mean_abs"],
                            "within_fraction": stats.get("within_fraction")}
                     for name, stats in report["raw"].items()},
    }
    (out / "plugin_tracking_parity.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
