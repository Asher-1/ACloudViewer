#!/usr/bin/env python3
"""Compare ALIKED with the pinned original checkpoint on identical pixels.

The AICore asset service owns all reference downloads and integrity metadata.
This adapter executes the unmodified original forward and the existing native
parity probe. It does not install packages, download assets or relax gates.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time
import types
from unittest.mock import patch

import numpy as np

from digest_utils import sha256_file
from runtime_environment import find_binary, resolve_aicore_library


def read_capture(path):
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != b"AKOUT01\0":
        raise ValueError("invalid ALIKED capture header")
    count, dimension, width, height = struct.unpack_from("<IIII", data, 8)
    if (not 1 <= count <= 1024 or dimension != 128 or
        (width, height) != (256, 256) or
            len(data) != 24 + 4 * count * (2 + dimension)):
        raise ValueError("invalid ALIKED capture dimensions or length")
    points = np.frombuffer(data, "<f4", count * 2, 24).reshape(count, 2)
    descriptors = np.frombuffer(data, "<f4", count * dimension,
                                24 + 8 * count).reshape(count, dimension)
    if not np.isfinite(points).all() or not np.isfinite(descriptors).all():
        raise ValueError("non-finite ALIKED output")
    return points, descriptors


def compare_features(actual, expected):
    for points, descriptors in (actual, expected):
        if (points.ndim != 2 or points.shape[1:] != (2,) or
                not 1 <= len(points) <= 1024 or
                descriptors.shape != (len(points), 128) or
                not np.isfinite(points).all() or
                not np.isfinite(descriptors).all()):
            raise ValueError("invalid original/native ALIKED features")
    points, descriptors = actual
    reference_points, reference_descriptors = expected
    if (points.shape != reference_points.shape or
            descriptors.shape != reference_descriptors.shape):
        raise ValueError("original/native feature count or dimension mismatch: "
                         f"{reference_points.shape}/{points.shape}")
    # Keep the existing native probe's one-to-one nearest-point assignment.
    # O(N squared) is bounded by 1024 points; upstream emits scan order.
    distances = np.linalg.norm(points[:, None].astype(np.float64) -
                               reference_points[None],
                               axis=2)
    pairs = []
    for row in distances:
        best = int(np.argmin(row))
        pairs.append(best)
        distances[:, best] = np.inf
    errors = np.linalg.norm(points.astype(np.float64) - reference_points[pairs],
                            axis=1)
    actual_desc = descriptors.astype(np.float64)
    expected_desc = reference_descriptors[pairs].astype(np.float64)
    norms = (np.linalg.norm(actual_desc, axis=1) *
             np.linalg.norm(expected_desc, axis=1))
    if not (norms > 0).all():
        raise ValueError("zero ALIKED descriptor norm")
    cosines = (actual_desc * expected_desc).sum(axis=1) / norms
    return dict(kpt_median_px=float(np.median(errors)),
                kpt_p95_px=float(np.quantile(errors, 0.95)),
                kpt_max_px=float(errors.max()),
                descriptor_cosine_median=float(np.median(cosines)),
                descriptor_cosine_min=float(cosines.min()))


def original_features(source_root, pixels, threads):
    catalog = Path(__file__).resolve().parents[1] / "data/sample_assets.json"
    entries = [
        row for row in json.loads(catalog.read_text())["assets"]
        if row["id"].startswith("aliked-source-")
    ]
    if len(entries) != 5:
        raise ValueError("incomplete pinned original ALIKED source catalog")
    identities = {}
    for row in entries:
        path = source_root / Path(row["relative_path"]).name
        if (path.stat().st_size != row["size_bytes"] or
                sha256_file(path) != row["sha256"]):
            raise ValueError("pinned ALIKED source mismatch: " + row["id"])
        identities[str(path)] = row["sha256"]
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    package = types.ModuleType("aicore_original_aliked")
    package.__path__ = [str(source_root)]
    sys.modules[package.__name__] = package
    name = package.__name__ + ".aliked"
    spec = importlib.util.spec_from_file_location(name,
                                                  source_root / "aliked.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    checkpoint = torch.load(source_root / "aliked-n16rot.pth",
                            map_location="cpu",
                            weights_only=True)
    # Only redirect constructor checkpoint transport to the verified local
    # file. All original layer construction and forward code execute intact.
    with patch.object(torch.hub,
                      "load_state_dict_from_url",
                      return_value=checkpoint) as transport:
        model = module.ALIKED(model_name="aliked-n16rot",
                              max_num_keypoints=1024,
                              detection_threshold=0.2).eval()
        if transport.call_count != 1:
            raise ValueError("unexpected original checkpoint loading path")
    with torch.inference_mode():
        result = model({
            "image":
                torch.from_numpy(pixels.copy()).permute(2, 0, 1)[None].float() /
                255
        })
    return (
        result["keypoints"][0].numpy().copy(),
        result["descriptors"][0].numpy().copy()), identities, torch.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "model", "source-root", "image", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--inference-runs", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.warmup_runs < 0 or args.inference_runs < 1:
        parser.error("positive threads/runs and nonnegative warmups required")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status="FAIL",
                  samples=[],
                  failures=[],
                  backend=args.backend,
                  scope="Pinned original ALIKED forward, identical 256x256 "
                  "center crop, 1024-point cap. Separate from backend parity "
                  "and release performance acceptance.")

    def save():
        args.report.with_suffix(".detail.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n")
        args.report.write_text(
            json.dumps(
                {
                    key: value
                    for key, value in report.items()
                    if key not in ("samples", "identities", "reference_inputs")
                },
                indent=2,
                allow_nan=False) + "\n")

    save()
    try:
        from PIL import Image

        with Image.open(args.image) as source:
            image = source.convert("RGB")
        width, height = image.size
        side = min(width, height)
        image = image.crop(((width - side) // 2, (height - side) // 2,
                            (width + side) // 2, (height + side) // 2)).resize(
                                (256, 256), Image.Resampling.LANCZOS)
        pixels = np.array(image)
        fixture = args.report.with_suffix(".input.png")
        image.save(fixture)
        probe = find_binary(args.build, "test_aliked_capi_parity")
        report["identities"] = {
            str(path): sha256_file(path)
            for path in (probe, resolve_aicore_library(args.build), args.model,
                         args.image, fixture, Path(__file__))
        }
        start = time.perf_counter()
        expected, identities, version = original_features(
            args.source_root, pixels, args.threads)
        report.update(reference_seconds=time.perf_counter() - start,
                      reference_runtime=version,
                      reference_inputs=identities,
                      reference_count=len(expected[0]))
        env = dict(os.environ,
                   AICORE_TEST_DEVICE=args.backend,
                   AICORE_TEST_THREADS=str(args.threads),
                   AICORE_ALIKED_BENCH_RUNS="1",
                   OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1",
                   OMP_MAX_ACTIVE_LEVELS="1")
        for key in ("AICORE_ALIKED_BENCH_ONLY", "AICORE_ALIKED_SKIP_WARMUP",
                    "AICORE_DUMP_AKOUT_CPU", "AICORE_DUMP_AKOUT_GPU"):
            env.pop(key, None)
        timings, hashes = [], []
        for index in range(args.warmup_runs + args.inference_runs):
            capture = args.report.with_suffix(f".native-{index}.bin")
            capture.unlink(missing_ok=True)
            env["AICORE_DUMP_AKOUT_CPU" if args.backend ==
                "cpu" else "AICORE_DUMP_AKOUT_GPU"] = str(capture)
            command = [str(probe), str(args.model), str(fixture), "1024", "256"]
            result = subprocess.run(command,
                                    env=env,
                                    capture_output=True,
                                    text=True)
            args.report.with_suffix(f".native-{index}.log").write_text(
                result.stdout + result.stderr)
            if result.returncode != 0:
                raise ValueError(
                    f"native ALIKED probe exited {result.returncode}")
            actual = read_capture(capture)
            report["native_count"] = len(actual[0])
            metrics = compare_features(actual, expected)
            report.update(metrics)
            if (metrics["kpt_median_px"] > 0.005 or
                    metrics["descriptor_cosine_median"] < 0.9996):
                raise ValueError("original ALIKED numerical gate failed: " +
                                 str(metrics))
            if index >= args.warmup_runs:
                line = next(
                    json.loads(line)
                    for line in result.stdout.splitlines()
                    if line.startswith('{"suite":"aicore-validation"'))
                timings.append(line["inference_p50_ms"])
                hashes.append(sha256_file(capture))
                report["samples"].append(
                    dict(metrics, e2e_ms=timings[-1], output_hash=hashes[-1]))
        stable = int(len(set(hashes)) == 1)
        if not stable:
            raise ValueError("unstable original ALIKED comparison outputs")
        report.update(e2e_ms=statistics.median(timings),
                      stable=stable,
                      output_hash=hashes[0])
        for path, digest in {**report["identities"], **identities}.items():
            if sha256_file(path) != digest:
                raise ValueError("ALIKED verification input changed: " + path)
        report["status"] = "PASS"
    except Exception as error:
        report["failures"].append(str(error))
        raise
    finally:
        save()
    print(f"ALIKED independent features: {report['status']}; "
          f"report={args.report}")


if __name__ == "__main__":
    main()
