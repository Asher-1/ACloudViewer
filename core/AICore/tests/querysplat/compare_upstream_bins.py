#!/usr/bin/env python3
"""Compare raw QuerySplat f32 dumps against the upstream cpp_ggml bins.

The dumps come from test_querysplat_capi --dump-gaussians/--dump-renders
(little-endian f32, upstream layouts: gaussians N x 14 in
pos3|opacity|scale3|rot4|color order, renders S x 3 x H x W planes
concatenated). The upstream reference bins are the outputs of the pinned
querysplat-ggml working copy's eval run (cpp_ggml cli, f32 tier).

Two gates share this comparator:

  - parity (default when --reference-root/--reference-binary are configured):
    the candidate is compared against the pinned upstream outputs.
  - selfcheck (when no reference is configured): the candidate's own dumps are
    gated on the structural invariants the native probe already asserts, plus
    repeat stability across two runs. No external checkout is required, but
    absolute accuracy against the upstream framework is not measured.

Usage:
  compare_upstream_bins.py --ours-gaussians P --ref-gaussians P \
      --ours-renders P --ref-renders P --json OUT

Verdict thresholds (the registered integration-parity gates):
  - gaussians Pearson correlation >= 0.9995 (f32 tier; float-association
    noise between CPU/CUDA GEMM orders absorbs well below this),
  - per-render-view PSNR >= 20 dB (the renders re-project the predicted
    gaussians; small camera/gaussian deltas compound in screen space).

Selfcheck thresholds (mirroring test_querysplat_capi.cpp):
  - gaussian positions finite, opacity within [0, 1], scales > 0,
  - gaussian count == 524288 and render view count == --views,
  - render values finite,
  - two probe runs produce byte-identical dumps.
"""

import argparse
import json
import hashlib
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np

# This is the independent source revision ported by the native task. A new
# reference revision requires an explicit audit rather than accepting HEAD.
REFERENCE_REVISION = "6b6f5b42763bb2e7195fcbb9db8e09f1825c83f8"
# The pinned reference's own CMake applies its two CUDA patches to ggml.
# Accept exactly that diff, including on CPU, rather than any dirty submodule.
# Complete object IDs keep clone history and core.abbrev out of its identity.
REFERENCE_GGML_DIFF = "2c2f5bce062c8596aa5e36c974f31861fad9a569d1db17f6f1032370cbde17f2"
# The original TTO linear VJP transposes block-quantized storage directly.
# Permit only this reviewed correction, tracked beside this comparator. It
# dequantizes before transposing; inputs, losses and numeric gates stay fixed.
REFERENCE_TTO_VJP_DIFF = "9ec253768bdabec04afa015a39fa67ee57dbe76bd561a476fd8c459bb79ae5ac"
# The registered scene's gaussian count, asserted by the native probe itself
# (test_querysplat_capi.cpp). The self-contained gate reuses that invariant
# rather than inventing a second one.
REGISTERED_GAUSSIAN_COUNT = 524288
# Render buffers are S x 3 x 512 x 512 for the registered courtyard scene.
RENDER_PLANE = 512 * 512


def validate_tto_sampling(log, runs, warmup):
    """Reject a probe that sampled forward inference but refined only once."""
    rows = []
    for line in log.splitlines():
        if line.startswith('{"querysplat_tto_sampling":'):
            rows.append(json.loads(line)["querysplat_tto_sampling"])
    if len(rows) != 1:
        raise ValueError("QuerySplat requires one native TTO sampling receipt")
    row = rows[0]
    if (not isinstance(row, dict) or
            type(row.get("measured_runs")) is not int or
            type(row.get("warmup_runs")) is not int or runs < 1 or warmup < 0 or
            row["measured_runs"] != runs or row["warmup_runs"] != warmup):
        raise ValueError(
            "QuerySplat native TTO sampling does not match request")
    timings = [row.get(key) for key in ("median_ms", "p95_ms")]
    if (any(
            type(value) not in (int,
                                float) or not math.isfinite(value) or value <= 0
            for value in timings) or timings[0] > timings[1]):
        raise ValueError("QuerySplat requires finite positive TTO median/p95")
    return row


def compare(ours_gaussians, ref_gaussians, ours_renders, ref_renders):
    report: dict = {"schema": "querysplat.parity/1"}
    ok = True
    failures = []

    ours = np.fromfile(ours_gaussians, dtype="<f4")
    ref = np.fromfile(ref_gaussians, dtype="<f4")
    if ours.size == 0 or ours.size != ref.size:
        print(f"gaussians size mismatch: ours {ours.size} vs ref {ref.size}",
              file=sys.stderr)
        raise ValueError("invalid parity buffer")
    if ours.size % 14 != 0:
        print(f"gaussians buffer not a multiple of 14: {ours.size}",
              file=sys.stderr)
        raise ValueError("invalid parity buffer")
    n = ours.size // 14
    ours = ours.reshape(n, 14)
    ref = ref.reshape(n, 14)
    ours_finite = np.isfinite(ours)
    ref_finite = np.isfinite(ref)
    if not ours_finite.all() or not ref_finite.all():
        report["gaussians"] = {
            "count": int(n),
            "ours_non_finite_values": int((~ours_finite).sum()),
            "reference_non_finite_values": int((~ref_finite).sum()),
            "threshold_pearson": 0.9995,
        }
        failures.append("non_finite_gaussian_values")
        ok = False
    else:

        fields = [
            "pos_x", "pos_y", "pos_z", "opacity", "scale_x", "scale_y",
            "scale_z", "rot_0", "rot_1", "rot_2", "rot_3", "col_r", "col_g",
            "col_b"
        ]
        per_field = {}
        for j, name in enumerate(fields):
            a = ours[:, j].astype(np.float64)
            b = ref[:, j].astype(np.float64)
            va, vb = a.var(), b.var()
            corr = (float(np.corrcoef(a, b)[0, 1]) if va > 0 and vb > 0 else
                    1.0 if np.array_equal(a, b) else 0.0)
            per_field[name] = {
                "pearson": corr,
                "max_abs_diff": float(np.abs(a - b).max()),
                "mean_abs_diff": float(np.abs(a - b).mean()),
            }
        flat_a, flat_b = ours.ravel().astype(np.float64), ref.ravel().astype(
            np.float64)
        flat_corr = (float(np.corrcoef(flat_a, flat_b)[0, 1])
                     if flat_a.var() > 0 and flat_b.var() > 0 else
                     1.0 if np.array_equal(flat_a, flat_b) else 0.0)
        report["gaussians"] = {
            "count": int(n),
            "pearson": flat_corr,
            "per_field": per_field,
            "threshold_pearson": 0.9995,
        }
        if not np.isfinite(flat_corr) or flat_corr < 0.9995:
            ok = False
            failures.append("gaussian_pearson_below_threshold")

    if ours_renders and ref_renders:
        o = np.fromfile(ours_renders, dtype="<f4")
        r = np.fromfile(ref_renders, dtype="<f4")
        if o.size == 0 or o.size != r.size or o.size % 3 != 0:
            print(f"renders size mismatch: ours {o.size} vs ref {r.size}",
                  file=sys.stderr)
            raise ValueError("invalid parity buffer")
        total = o.size // 3  # S x H x W (3 channels folded in)
        # infer the view count from the reference layout (S x 3 x H x W):
        # the H x W plane factor is shared
        views = round(total / (512 * 512))
        if total != views * 512 * 512:
            print(f"renders not a multiple of 3x512x512: {total}",
                  file=sys.stderr)
            raise ValueError("invalid parity buffer")
        o = o.reshape(views, 3, 512, 512).astype(np.float64)
        r = r.reshape(views, 3, 512, 512).astype(np.float64)
        o_finite, r_finite = np.isfinite(o), np.isfinite(r)
        if not o_finite.all() or not r_finite.all():
            report["renders"] = {
                "views": views,
                "ours_non_finite_values": int((~o_finite).sum()),
                "reference_non_finite_values": int((~r_finite).sum()),
                "threshold_psnr_db": 20.0,
            }
            failures.append("non_finite_render_values")
            ok = False
        else:
            per_view = []
            failed_view_threshold = False
            for v in range(views):
                mse = float(((o[v] - r[v])**2).mean())
                psnr = (10.0 * np.log10(1.0 / mse) if mse > 0 else 99.0)
                per_view.append({"view": v, "psnr_db": round(psnr, 3)})
                if not np.isfinite(psnr) or psnr < 20.0:
                    ok = False
                    failed_view_threshold = True
            render_corr = (float(np.corrcoef(o.ravel(), r.ravel())[0, 1])
                           if o.var() > 0 and r.var() > 0 else
                           1.0 if np.array_equal(o, r) else 0.0)
            report["renders"] = {
                "views": views,
                "pearson": render_corr,
                "per_view_psnr_db": per_view,
                "threshold_psnr_db": 20.0,
            }
            if not np.isfinite(render_corr):
                ok = False
            if failed_view_threshold:
                failures.append("render_psnr_below_threshold")

    report["verdict"] = "PASS" if ok else "FAIL"
    if failures:
        report["failures"] = failures
    gaussian_metrics = report.get("gaussians", {})
    if "pearson" in gaussian_metrics:
        report["gaussian_pearson"] = gaussian_metrics["pearson"]
    render_metrics = report.get("renders", {})
    if "per_view_psnr_db" in render_metrics:
        report["render_min_psnr_db"] = min(
            row["psnr_db"] for row in render_metrics["per_view_psnr_db"])
    return report


def self_check(ours_gaussians, ours_renders, views):
    """Gate the candidate dumps without an upstream reference checkout.

    Mirrors exactly the structural invariants the native probe already
    asserts (test_querysplat_capi.cpp): finite positions, opacity within
    [0, 1], positive scales and the registered gaussian count, plus the
    render buffer's finite values and view count. Nothing here measures
    absolute accuracy against the upstream framework -- configure
    --reference-root/--reference-binary for that stronger gate.
    """
    report: dict = {"schema": "querysplat.selfcheck/1"}
    failures = []

    g = np.fromfile(ours_gaussians, dtype="<f4")
    if g.size == 0 or g.size % 14 != 0:
        print(f"gaussians buffer not a multiple of 14: {g.size}",
              file=sys.stderr)
        raise ValueError("invalid selfcheck gaussian buffer")
    n = g.size // 14
    g = g.reshape(n, 14)
    positions, opacity, scales = g[:, 0:3], g[:, 3], g[:, 4:7]
    if not np.isfinite(positions).all():
        failures.append("non_finite_gaussian_positions")
    if not ((opacity >= 0.0) & (opacity <= 1.0)).all():
        failures.append("opacity_out_of_range")
    if not (scales > 0.0).all():
        failures.append("scale_not_positive")
    if n != REGISTERED_GAUSSIAN_COUNT:
        failures.append("gaussian_count_mismatch")
    report["gaussians"] = {
        "count": int(n),
        "expected_count": REGISTERED_GAUSSIAN_COUNT,
        "opacity_range": [0.0, 1.0],
        "scale_exclusive_min": 0.0,
    }

    r = np.fromfile(ours_renders, dtype="<f4")
    if r.size == 0 or r.size % 3 != 0:
        print(f"renders buffer not a multiple of 3: {r.size}", file=sys.stderr)
        raise ValueError("invalid selfcheck render buffer")
    total = r.size // 3
    inferred = round(total / RENDER_PLANE)
    if total != inferred * RENDER_PLANE:
        print(f"renders not a multiple of 3x512x512: {total}", file=sys.stderr)
        raise ValueError("invalid selfcheck render buffer")
    r = r.reshape(inferred, 3, 512, 512)
    if not np.isfinite(r).all():
        failures.append("non_finite_render_values")
    if inferred != views:
        failures.append("render_view_count_mismatch")
    report["renders"] = {"views": inferred, "expected_views": views}

    report["verdict"] = "PASS" if not failures else "FAIL"
    if failures:
        report["failures"] = failures
    return report


def _candidate_command(args, dump_gaussians, dump_renders):
    """Build the native probe invocation that writes one dump pair."""
    threads = getattr(args, "threads", 0)
    candidate = [
        args.probe, args.decoder, args.encoder, *args.images, args.backend,
        str(args.runs), str(args.warmup), "--views",
        str(args.views)
    ]
    if threads:
        candidate += ["--threads", str(threads)]
    if args.tto_steps:
        candidate += [
            "--tto-steps",
            str(args.tto_steps), "--tto-lpips-model", args.lpips_model,
            "--tto-lr", "0.005", "--tto-lpips-weight", "0.05",
            "--dump-tto-gaussians",
            str(dump_gaussians), "--dump-tto-renders",
            str(dump_renders)
        ]
    else:
        candidate += [
            "--dump-gaussians",
            str(dump_gaussians), "--dump-renders",
            str(dump_renders)
        ]
    return candidate


def _output_digest(*paths):
    """Fingerprint the accepted dumps so repeat stability is observable."""
    hasher = hashlib.sha256()
    for path in paths:
        with Path(path).open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                hasher.update(block)
    return hasher.hexdigest()


def run_self_check(args):
    """Gate the native probe's own dumps; no upstream checkout required.

    Two probe runs establish repeat stability, which a single run cannot.
    This gate covers structural invariants and determinism only; absolute
    accuracy against the upstream framework needs --reference-root and
    --reference-binary.
    """
    if not args.encoder or not args.decoder or not args.images:
        raise ValueError(
            "The registered gate requires models and four pinned images")
    threads = getattr(args, "threads", 0)
    report_path = Path(args.json).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(
        tempfile.mkdtemp(prefix=report_path.stem + "-", dir=report_path.parent))
    digests = []
    dumps = []
    sampling = None
    for attempt in range(2):
        ours_g = work / f"ours-gaussians-{attempt}.bin"
        ours_r = work / f"ours-renders-{attempt}.bin"
        candidate = _candidate_command(args, ours_g, ours_r)
        candidate_log = work / f"candidate-{attempt}.log"
        with candidate_log.open("w", encoding="utf-8") as log:
            completed = subprocess.run(candidate,
                                       text=True,
                                       stdout=log,
                                       stderr=subprocess.STDOUT,
                                       check=False)
        candidate_stdout = candidate_log.read_text(encoding="utf-8")
        print(candidate_stdout, end="", flush=True)
        if completed.returncode:
            raise RuntimeError("QuerySplat native probe failed: " +
                               str(completed.returncode))
        if args.tto_steps:
            sampling = validate_tto_sampling(candidate_stdout, args.runs,
                                             args.warmup)
        digests.append(_output_digest(ours_g, ours_r))
        dumps.append((ours_g, ours_r))

    report = self_check(dumps[0][0], dumps[0][1], args.views)
    stable = digests[0] == digests[1]
    report["determinism"] = {
        "runs": 2,
        "output_sha256": digests,
        "stable": stable,
    }
    if not stable:
        report["verdict"] = "FAIL"
        report.setdefault("failures", []).append("nondeterministic_output")
    report["gate"] = "selfcheck"
    # An explicit numeric marker so the manifest can select this gate without
    # inferring it from a missing parity metric, which would hide a broken
    # parity run behind a passing structural gate.
    report["selfcheck_gate"] = True
    report["tto_steps"] = args.tto_steps
    report["threads"] = threads
    if args.tto_steps:
        report["tto_lr"] = 0.005
        report["tto_lpips_weight"] = 0.05
        report["candidate_tto_sampling"] = sampling
    report["output_sha256"] = digests[0]
    return report


def run_probe(args):
    """Run the registered native probe and a pinned independent executable."""
    threads = getattr(args, "threads", 0)
    if threads < 0:
        raise ValueError("Thread count must be nonnegative")
    if args.tto_steps < 0 or not 1 <= args.views <= 4:
        raise ValueError("Invalid QuerySplat step or view count")
    if args.tto_steps and (not args.lpips_model or
                           not Path(args.lpips_model).is_file()):
        raise ValueError("TTO truth requires explicit LPIPS metric weights")
    # Without a pinned upstream checkout the parity gate has nothing to compare
    # against; fall back to the self-contained structural gate instead of
    # reporting INCOMPLETE.
    if not args.reference_root or not args.reference_binary:
        return run_self_check(args)
    source = Path(args.reference_root).resolve()
    binary = Path(args.reference_binary).resolve()
    if not (source / ".git").exists() or not binary.is_file():
        raise ValueError(
            "QuerySplat reference checkout or executable is unavailable")
    build = binary.parent.parent if binary.parent.name == "bin" else None
    cache = build / "CMakeCache.txt" if build else None
    if not cache or not cache.is_file():
        raise ValueError(
            "QuerySplat reference binary must come from a CMake build")
    configured_source = next(
        (line.partition("=")[2]
         for line in cache.read_text().splitlines()
         if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL=")), "")
    if Path(configured_source).resolve() != (source / "cpp_ggml").resolve():
        raise ValueError(
            "QuerySplat reference binary was built from another source tree")
    required_decode_defines = set()
    for path in (getattr(args, "images", None) or [])[:args.views]:
        with Path(path).open("rb") as image:
            magic = image.read(12)
        if magic.startswith(b"\xff\xd8\xff"):
            required_decode_defines.add("QS_USE_LIBJPEG")
        elif magic[:4] == b"RIFF" and magic[8:12] == b"WEBP":
            required_decode_defines.add("QS_USE_LIBWEBP")
    decode_defines = set()
    if required_decode_defines:
        for entry in json.loads((build / "compile_commands.json").read_text()):
            if Path(entry["file"]).resolve(
            ) == source / "cpp_ggml/src/image_io.cpp":
                tokens = entry.get("arguments") or shlex.split(entry["command"])
                decode_defines.update(token[2:].split("=", 1)[0]
                                      for token in tokens
                                      if token.startswith(("-D", "/D")))
        if not required_decode_defines.issubset(decode_defines):
            raise ValueError(
                "QuerySplat truth requires upstream JPEG/WebP decoding: " +
                ", ".join(sorted(required_decode_defines)))
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([
        "git", "-C",
        str(source), "status", "--porcelain", "--untracked-files=all",
        "--ignore-submodules=all"
    ],
                                    text=True).strip()
    submodules = subprocess.check_output(
        ["git", "-C",
         str(source), "submodule", "status", "--recursive"],
        text=True)
    if revision != REFERENCE_REVISION or any(
            line and line[0] != " " for line in submodules.splitlines()):
        raise ValueError(
            "QuerySplat truth requires the pinned source and submodules")
    source_diff = ""
    if dirty:
        difference = subprocess.check_output([
            "git", "-C",
            str(source), "diff", "HEAD", "--binary", "--full-index",
            "--ignore-submodules=all"
        ])
        source_diff = hashlib.sha256(difference).hexdigest()
        if (any(line.startswith("??") for line in dirty.splitlines()) or
                source_diff != REFERENCE_TTO_VJP_DIFF):
            raise ValueError("QuerySplat reference has unpinned source changes")
    ggml = source / "cpp_ggml/third_party/map-anything-ggml/cpp_ggml/third_party/ggml"
    ggml_diff = ""
    for line in submodules.splitlines():
        submodule = source / line.split()[1]
        difference = subprocess.check_output([
            "git", "-C",
            str(submodule), "diff", "HEAD", "--binary", "--full-index",
            "--ignore-submodules=all"
        ])
        status = subprocess.check_output([
            "git", "-C",
            str(submodule), "status", "--porcelain", "--untracked-files=all",
            "--ignore-submodules=all"
        ],
                                         text=True)
        if any(line.startswith("??") for line in status.splitlines()):
            raise ValueError(
                "QuerySplat reference submodule contains untracked files")
        if submodule == ggml:
            ggml_diff = hashlib.sha256(difference).hexdigest()
            if ggml_diff != REFERENCE_GGML_DIFF:
                raise ValueError(
                    "QuerySplat reference ggml patch identity differs")
        elif difference:
            raise ValueError(
                "QuerySplat reference submodule has unpinned changes")
    if not ggml_diff:
        raise ValueError("QuerySplat reference ggml submodule is uninitialized")
    # Cover tracked source/headers and pinned CMake inputs in all submodules.
    # An ignored in-tree build may contain newer generated CMake/source files.
    source_files = subprocess.check_output([
        "git", "-C",
        str(source), "ls-files", "--recurse-submodules", "-z", "--", "cpp_ggml"
    ]).decode().split("\0")
    built = binary.stat().st_mtime_ns
    for name in filter(None, source_files):
        path = source / name
        if path.is_file() and (
                path.suffix
                in (".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hxx", ".inl",
                    ".inc", ".cuh", ".cu", ".cmake", ".patch") or path.name
                == "CMakeLists.txt") and path.stat().st_mtime_ns > built:
            raise ValueError(
                "QuerySplat reference binary is older than source: " +
                str(path))
    if not args.encoder or not args.decoder or not args.images:
        raise ValueError(
            "The registered gate requires models and four pinned images")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from runtime_environment import reference_runtime_environment

    report_path = Path(args.json).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Fresh outputs prevent stale successful dumps from satisfying a failed run.
    work = Path(
        tempfile.mkdtemp(prefix=report_path.stem + "-", dir=report_path.parent))
    ours_g, ours_r = work / "ours-gaussians.bin", work / "ours-renders.bin"
    candidate = [
        args.probe, args.decoder, args.encoder, *args.images, args.backend,
        str(args.runs),
        str(args.warmup), "--views",
        str(args.views)
    ]
    if threads:
        candidate += ["--threads", str(threads)]
    if args.tto_steps:
        candidate += [
            "--tto-steps",
            str(args.tto_steps), "--tto-lpips-model", args.lpips_model,
            "--tto-lr", "0.005", "--tto-lpips-weight", "0.05",
            "--dump-tto-gaussians",
            str(ours_g), "--dump-tto-renders",
            str(ours_r)
        ]
    else:
        candidate += [
            "--dump-gaussians",
            str(ours_g), "--dump-renders",
            str(ours_r)
        ]
    candidate_log = work / "candidate.log"
    with candidate_log.open("w", encoding="utf-8") as log:
        completed = subprocess.run(candidate,
                                   text=True,
                                   stdout=log,
                                   stderr=subprocess.STDOUT,
                                   check=False)
    candidate_stdout = candidate_log.read_text(encoding="utf-8")
    print(candidate_stdout, end="", flush=True)
    if completed.returncode:
        raise RuntimeError("QuerySplat native probe failed: " +
                           str(completed.returncode))
    tto_sampling = (validate_tto_sampling(
        candidate_stdout, args.runs, args.warmup) if args.tto_steps else None)
    prefix = work / "reference"
    command = [
        str(binary), "--encoder", args.encoder, "--decoder", args.decoder,
        "--images", ",".join(args.images[:args.views]), "--device",
        args.backend, "--out-prefix",
        str(prefix), "--render"
    ]
    if threads:
        command += ["--threads", str(threads)]
    if args.tto_steps:
        # The pinned upstream CLI resolves this one metric model relative to
        # its working directory. Keep that requirement inside the fresh probe
        # directory instead of mutating the reference checkout or model cache.
        metric = work / "models" / "gguf" / "lpips-vgg-f32.gguf"
        metric.parent.mkdir(parents=True)
        shutil.copyfile(args.lpips_model, metric)
        # Keep the defaults explicit on both implementations. They currently
        # agree, but the parity gate must not silently drift with either API.
        command += [
            "--use_tto", "--tto_n_steps",
            str(args.tto_steps), "--tto_lr", "0.005", "--tto_lpips_weight",
            "0.05"
        ]
    reference_log = work / "reference.log"
    with reference_log.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command,
                                   text=True,
                                   stdout=log,
                                   stderr=subprocess.STDOUT,
                                   check=False,
                                   cwd=work,
                                   env=reference_runtime_environment(
                                       os.environ))
    if completed.returncode:
        print(reference_log.read_text(encoding="utf-8")[-8000:],
              file=sys.stderr)
        raise RuntimeError("QuerySplat independent reference failed: " +
                           str(completed.returncode))
    report = compare(ours_g,
                     str(prefix) + "_gaussians.bin", ours_r,
                     str(prefix) + "_render_images.bin")
    if report["renders"]["views"] != args.views:
        raise ValueError(
            "The registered scene requires every selected render view")
    report["tto_steps"] = args.tto_steps
    report["threads"] = threads
    if args.tto_steps:
        report["tto_lr"] = 0.005
        report["tto_lpips_weight"] = 0.05
        report["candidate_tto_sampling"] = tto_sampling
    # Fingerprint the outputs being accepted, including the refined TTO result.
    # A constant reference executable digest cannot establish repeat stability.
    output_hasher = hashlib.sha256()
    for path in (ours_g, ours_r):
        with path.open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                output_hasher.update(block)
    report["output_sha256"] = output_hasher.hexdigest()
    with binary.open("rb") as executable:
        hasher = hashlib.sha256()
        for block in iter(lambda: executable.read(1024 * 1024), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
    report["reference"] = {
        "source_revision": revision,
        "binary_sha256": digest,
        "source": str(source),
        "binary": str(binary),
        "submodules": submodules.splitlines(),
        "image_decode_defines": sorted(required_decode_defines),
        "source_diff_sha256": source_diff,
        "tto_linear_vjp_correction": bool(source_diff),
        "ggml_diff_sha256": ggml_diff
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ours-gaussians", "ref-gaussians", "ours-renders",
                 "ref-renders"):
        parser.add_argument("--" + name)
    parser.add_argument("--json", required=True)
    parser.add_argument("--probe")
    parser.add_argument("--reference-root", default="")
    parser.add_argument("--reference-binary", default="")
    parser.add_argument("--encoder")
    parser.add_argument("--decoder")
    parser.add_argument("--images", nargs=4)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--views", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--tto-steps", type=int, default=0)
    parser.add_argument("--lpips-model")
    args = parser.parse_args()
    try:
        if args.probe:
            report = run_probe(args)
        else:
            paths = (args.ours_gaussians, args.ref_gaussians, args.ours_renders,
                     args.ref_renders)
            if not all(paths):
                raise ValueError("all four parity buffers are required")
            report = compare(*paths)
            if report["renders"]["views"] != args.views:
                raise ValueError(
                    "The registered scene requires every selected render view")
    except (OSError, ValueError, RuntimeError,
            subprocess.SubprocessError) as error:
        print("FAIL: QuerySplat upstream comparison: " + str(error),
              file=sys.stderr)
        report = {
            "schema": "querysplat.parity/1",
            "verdict": "FAIL",
            "failures": [str(error)],
        }
    report.update(backend=args.backend,
                  views=args.views,
                  tto_steps=args.tto_steps,
                  threads=args.threads)
    output = Path(args.json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(
        json.dumps({
            key: report[key] for key in ("gaussians", "verdict") if key in report
        }))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
