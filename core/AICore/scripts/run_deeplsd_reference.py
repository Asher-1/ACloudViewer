#!/usr/bin/env python3
"""Compare native DeepLSD fields with the pinned original PyTorch model.

The common asset service supplies source code, checkpoints and the image.
This task adapter performs no downloads. It executes the upstream backbone
and forward methods unchanged, excluding optional line-refinement imports.
The native probe retains its RGB/gray and invalid-stride contract checks.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
from types import SimpleNamespace

import numpy as np

from digest_utils import sha256_file
from runtime_environment import find_binary, resolve_aicore_library


def read_capture(path):
    data = path.read_bytes()
    if len(data) < 20 or data[:8] != b"DLSDREF1":
        raise ValueError("invalid DeepLSD native capture header")
    version, width, height = struct.unpack_from("<III", data, 8)
    count = width * height
    if (version != 1 or not 8 <= width <= 4096 or not 8 <= height <= 4096 or
            len(data) != 20 + 9 * count):
        raise ValueError("invalid DeepLSD native capture dimensions/length")
    gray = np.frombuffer(data, np.uint8, count, 20).reshape(height, width)
    fields = np.frombuffer(data, "<f4", 2 * count,
                           20 + count).reshape(2, height, width)
    if (not np.isfinite(fields).all() or np.any(fields[0] < 0) or
            np.any(fields[1] < 0) or np.any(fields[1] > 1)):
        raise ValueError("non-finite or out-of-range DeepLSD native fields")
    return gray, fields


def compare_fields(candidate, reference):
    if (candidate.shape != reference.shape or candidate.ndim != 3 or
            candidate.shape[0] != 2 or not candidate.size or
            not np.isfinite(candidate).all() or
            not np.isfinite(reference).all() or np.any(candidate[1] < 0) or
            np.any(candidate[1] > 1) or np.any(reference[1] < 0) or
            np.any(reference[1] > 1)):
        raise ValueError("DeepLSD fields have mismatched shapes or values")
    actual, expected = candidate.astype(np.float64), reference.astype(
        np.float64)
    difference = actual - expected
    normalized_distance_relative_l2 = float(
        np.linalg.norm(difference[0]) / max(np.linalg.norm(expected[0]),
                                            np.finfo(np.float64).eps))
    # The public fields are the upstream df_norm and line_level / pi.
    distance_pixel_mae = float(
        np.abs(5 * np.exp(-actual[0]) - 5 * np.exp(-expected[0])).mean())
    # Upstream DeepLSD.loss uses the smaller error modulo pi: line
    # orientations at zero and pi describe the same direction.
    angle_difference = np.abs(difference[1])
    angle_radian_mae = float(
        np.minimum(angle_difference, 1 - angle_difference).mean() * math.pi)
    metrics = dict(
        normalized_distance_relative_l2=normalized_distance_relative_l2,
        distance_pixel_mae=distance_pixel_mae,
        angle_radian_mae=angle_radian_mae)
    metrics["accuracy_pass"] = int(normalized_distance_relative_l2 <= 0.01 and
                                   distance_pixel_mae <= 0.05 and
                                   angle_radian_mae <= 0.01)
    return metrics


def upstream_fields(source_root, model_name, gray, threads):
    catalog_path = Path(
        __file__).resolve().parents[1] / "data/sample_assets.json"
    catalog = {
        row["id"]: row for row in json.loads(catalog_path.read_text())["assets"]
    }
    family = next((name for name in ("wireframe", "md")
                   if model_name.startswith("deeplsd_" + name + "-")), None)
    if family is None:
        raise ValueError("unregistered DeepLSD checkpoint family")
    identities = {}

    def asset(asset_id):
        row = catalog[asset_id]
        path = source_root / Path(row["relative_path"]).name
        if (path.stat().st_size != row["size_bytes"] or
                sha256_file(path) != row["sha256"]):
            raise ValueError("pinned DeepLSD source mismatch: " + asset_id)
        identities[asset_id] = dict(path=str(path), sha256=row["sha256"])
        return path

    backbone = asset("deeplsd-source-backbone")
    source = asset("deeplsd-source-model")
    asset("deeplsd-source-license")
    checkpoint = asset("deeplsd-source-" + family)
    import torch

    namespace = dict(torch=torch,
                     nn=torch.nn,
                     F=torch.nn.functional,
                     np=np,
                     BaseModel=torch.nn.Module)
    # Compile the original AST rather than reimplementing the VGGUNet or
    # network forward. Optional LSD/training packages are not used in this
    # dense-field configuration and must not become runtime dependencies.
    tree = ast.parse(backbone.read_text())
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "VGGUNet")
    exec(
        compile(ast.Module(body=[owner], type_ignores=[]), str(backbone),
                "exec"), namespace)
    tree = ast.parse(source.read_text())
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "DeepLSD")
    owner.body = [
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_init",
                                                               "_forward",
                                                               "denormalize_df")
    ]
    exec(
        compile(ast.Module(body=[owner], type_ignores=[]), str(source), "exec"),
        namespace)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model = namespace["DeepLSD"]()
    model.conf = SimpleNamespace(tiny=False,
                                 sharpen=True,
                                 multiscale=False,
                                 detect_lines=False,
                                 line_neighborhood=5)
    model._init(model.conf)
    # Official training checkpoints also serialize their OmegaConf config.
    # Load only after the complete published file has passed its pinned SHA.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        image = torch.from_numpy(gray.copy()).float()[None, None] / 255
        output = model._forward(dict(image=image))
        fields = np.stack((output["df_norm"][0].numpy(),
                           output["line_level"][0].numpy() / np.pi))
    if not np.isfinite(fields).all():
        raise ValueError("non-finite independent DeepLSD reference")
    for identity in identities.values():
        if sha256_file(Path(identity["path"])) != identity["sha256"]:
            raise ValueError(
                "DeepLSD reference source changed during inference")
    return fields, identities, torch.__version__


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
    report = dict(
        status="FAIL",
        samples=[],
        backend=args.backend,
        threads=args.threads,
        warmup_runs=args.warmup_runs,
        inference_runs=args.inference_runs,
        scope=
        "Dense distance/angle fields; line-segment accuracy and release A/B remain separate"
    )

    def save():
        args.report.with_suffix(".detail.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n")
        args.report.write_text(
            json.dumps(
                {
                    key: value
                    for key, value in report.items()
                    if key != "samples"
                },
                indent=2,
                allow_nan=False) + "\n")

    save()
    try:
        probe = find_binary(args.build, "test_deeplsd_capi_load")
        capture = args.report.with_suffix(".native.bin")
        env = dict(os.environ,
                   AICORE_TEST_DEEPLSD_GGUF=str(args.model),
                   AICORE_TEST_DEEPLSD_IMAGE=str(args.image),
                   AICORE_TEST_DEEPLSD_DUMP=str(capture),
                   AICORE_TEST_DEVICE=args.backend,
                   AICORE_TEST_THREADS=str(args.threads),
                   OMP_NUM_THREADS="1",
                   OMP_MAX_ACTIVE_LEVELS="1",
                   OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        catalog = Path(
            __file__).resolve().parents[1] / "data/sample_assets.json"
        report["identities"] = {
            str(path): sha256_file(path)
            for path in (probe, resolve_aicore_library(args.build), args.model,
                         args.image, Path(__file__), catalog)
        }
        gray = candidate = None
        for index in range(args.warmup_runs + args.inference_runs):
            capture.unlink(missing_ok=True)
            result = subprocess.run([str(probe)],
                                    env=env,
                                    capture_output=True,
                                    text=True)
            args.report.with_suffix(f".native-{index}.log").write_text(
                result.stdout + result.stderr)
            if result.returncode != 0:
                raise ValueError(
                    f"native DeepLSD probe exited {result.returncode}")
            timing = next(
                json.loads(line)
                for line in result.stdout.splitlines()
                if line.startswith('{"suite":"aicore-validation"'))
            gray, candidate = read_capture(capture)
            if index >= args.warmup_runs:
                report["samples"].append(timing)
                save()
        reference, sources, version = upstream_fields(args.source_root,
                                                      args.model.name, gray,
                                                      args.threads)
        reference_path = args.report.with_suffix(".reference.npz")
        np.savez(reference_path, gray=gray, fields=reference)
        report.update(compare_fields(candidate, reference))
        report.update(source_models=sources,
                      torch_version=version,
                      source_environment={
                          name: importlib.metadata.version(name)
                          for name in ("torch", "numpy", "omegaconf")
                      },
                      reference_sha256=sha256_file(reference_path))
        report["input_gray_sha256"] = hashlib.sha256(gray.tobytes()).hexdigest()
        for path, digest in report["identities"].items():
            if sha256_file(path) != digest:
                raise ValueError(
                    "candidate or input changed during validation: " + path)
        report["stable"] = int(
            len({row["output_hash"] for row in report["samples"]}) == 1)
        report["output_hash"] = hashlib.sha256(candidate.tobytes()).hexdigest()
        report["e2e_ms"] = statistics.median(
            row["e2e_ms"] for row in report["samples"])
        if report["accuracy_pass"] and report["stable"]:
            report["status"] = "PASS"
        save()
    except Exception as error:
        report["error"] = repr(error)
        save()
        raise
    print(
        f"DeepLSD independent fields: {report['status']}; report={args.report}")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
