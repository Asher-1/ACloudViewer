#!/usr/bin/env python3
"""Connect existing LoMa ONNX exporters and C ABI gates to validate_all.py.

The common asset service supplies the pinned source models and input images.
This adapter owns neither downloads nor an inference implementation. It keeps
the generated reference and native reports beside the scenario report.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from digest_utils import sha256_file
from runtime_environment import find_binary

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--image2", type=Path)
    parser.add_argument("--descriptor-model", type=Path)
    parser.add_argument("--matcher-model", type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--inference-runs", type=int, default=2)
    args = parser.parse_args()
    if args.threads <= 0 or args.warmup_runs < 0 or args.inference_runs <= 0:
        parser.error(
            "require positive threads/inference runs and nonnegative warmups")
    pipeline = args.descriptor_model is not None or args.matcher_model is not None
    if pipeline and not all(
        (args.descriptor_model, args.matcher_model, args.image2)):
        parser.error("a pipeline needs descriptor, matcher and second image")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    # A failed source preflight must not leave a previous PASS at this path.
    args.report.write_text(
        json.dumps(dict(status="FAIL",
                        failures=["LoMa reference validation did not complete"
                                 ]),
                   indent=2) + "\n")
    sources = json.loads((TOOLS / "loma_sources.json").read_text())["models"]
    source_identities = {}

    def source(model):
        stem = model.name.rsplit(".", 2)[0]
        key = "detector_B" if stem == "loma_detector" else stem.removeprefix(
            "loma_")
        entry = sources[key]
        path = args.source_root / entry["file"]
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise ValueError(f"pinned LoMa source digest mismatch: {path}")
        source_identities[key] = dict(path=str(path), sha256=digest)
        return path

    fixture = args.report.with_suffix(".reference.bin")
    env = os.environ.copy()
    env["AICORE_TEST_DEVICE"] = args.backend
    env["AICORE_TEST_THREADS"] = str(args.threads)
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    if pipeline:
        exporter = TOOLS / "export_loma_b128_e2e_reference.py"
        probe = "test_loma_b128_e2e_reference_gate"
        dimension = 128 if "_B128." in args.matcher_model.name else 256
        command = [
            "--detector-model",
            source(args.model), "--descriptor-model",
            source(args.descriptor_model), "--matcher-model",
            source(args.matcher_model), "--image0", args.image, "--image1",
            args.image2, "--descriptor-dim",
            str(dimension)
        ]
        env.update(AICORE_TEST_LOMA_DETECTOR_GGUF=str(args.model),
                   AICORE_TEST_LOMA_DESCRIPTOR_GGUF=str(args.descriptor_model),
                   AICORE_TEST_LOMA_B128_GGUF=str(args.matcher_model),
                   AICORE_TEST_LOMA_B128_REFERENCE=str(fixture))
    elif args.model.name.startswith("loma_detector."):
        exporter = TOOLS / "export_loma_detector_reference.py"
        probe = "test_loma_detector_reference_gate"
        command = [
            "--model",
            source(args.model), "--image", args.image, "--width", "784",
            "--height", "784", "--max-keypoints", "128"
        ]
        env.update(AICORE_TEST_LOMA_DETECTOR_GGUF=str(args.model),
                   AICORE_TEST_LOMA_DETECTOR_REFERENCE=str(fixture))
    elif args.model.name.startswith("loma_descriptor_"):
        exporter = TOOLS / "export_loma_descriptor_reference.py"
        probe = "test_loma_descriptor_reference_gate"
        command = [
            "--detector-model",
            source(Path("loma_detector.f32.gguf")), "--descriptor-model",
            source(args.model), "--image", args.image
        ]
        env.update(AICORE_TEST_LOMA_DESCRIPTOR_GGUF=str(args.model),
                   AICORE_TEST_LOMA_DESCRIPTOR_REFERENCE=str(fixture))
    elif args.model.name.startswith("loma_matcher_"):
        exporter = TOOLS / "export_loma_matcher_reference.py"
        probe = "test_loma_matcher_reference_gate"
        variant = args.model.name.rsplit(".", 2)[0].removeprefix("loma_")
        command = [source(args.model), fixture, "--variant", variant]
        env.update(AICORE_TEST_LOMA_GGUF=str(args.model),
                   AICORE_TEST_LOMA_REFERENCE=str(fixture))
    else:
        parser.error(f"unrecognized LoMa model: {args.model.name}")
    if probe != "test_loma_matcher_reference_gate":
        command += ["--output", fixture]
    command = [
        sys.executable,
        str(exporter), *map(str, command), "--threads",
        str(args.threads)
    ]
    with args.report.with_suffix(".reference.log").open("w") as log:
        reference = subprocess.run(command,
                                   env=env,
                                   stdout=log,
                                   stderr=subprocess.STDOUT)
    report = dict(
        candidate_models={
            str(path): sha256_file(path)
            for path in (args.model, args.descriptor_model, args.matcher_model)
            if path is not None
        },
        source_models=source_identities,
        source_command=command,
        exporter_sha256=sha256_file(exporter),
        source_environment={
            name: importlib.metadata.version(name)
            for name in ("numpy", "onnxruntime", "Pillow")
        },
        inputs={
            str(path): sha256_file(path)
            for path in (args.image, args.image2)
            if path is not None
        },
        backend=args.backend,
        threads=args.threads,
        warmup_runs=args.warmup_runs,
        inference_runs=args.inference_runs,
        samples=[],
        sampling=
        "sequential context recreation; native pipeline wall time excludes model loading"
    )

    def save():
        args.report.with_suffix(".detail.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n")
        args.report.write_text(
            json.dumps({
                k: v for k, v in report.items() if k != "samples"
            },
                       indent=2,
                       allow_nan=False) + "\n")

    if reference.returncode:
        report.update(status="FAIL", reference_exit_code=reference.returncode)
        save()
        return reference.returncode
    report["reference_sha256"] = sha256_file(fixture)
    binary = find_binary(args.build, probe)
    report["probe_sha256"] = sha256_file(binary)
    measured = []
    for index in range(args.warmup_runs + args.inference_runs):
        run = subprocess.run([str(binary)],
                             env=env,
                             text=True,
                             capture_output=True)
        args.report.with_suffix(f".native-{index}.log").write_text(run.stdout +
                                                                   run.stderr)
        rows = [
            json.loads(line)
            for line in run.stdout.splitlines()
            if line.startswith("{")
        ]
        accuracy = next(
            (r for r in rows if r.get("suite") != "aicore-validation"), {})
        timing = next(
            (r for r in rows if r.get("suite") == "aicore-validation"), {})
        report["samples"].append(
            dict(exit_code=run.returncode, accuracy=accuracy, timing=timing))
        if run.returncode or not accuracy or not timing.get("output_hash"):
            report.update(status="FAIL", native_exit_code=run.returncode)
            save()
            return run.returncode or 1
        if index >= args.warmup_runs:
            measured.append((accuracy, timing))
    report["stable"] = int(len({r[1]["output_hash"] for r in measured}) == 1)
    metrics = {}
    for key in measured[0][0]:
        values = [r[0][key] for r in measured]
        if isinstance(values[0], (int, float)):
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"non-finite native accuracy metric: {key}")
            metrics[key] = min(values) if key in (
                "precision", "recall", "point_recall0",
                "point_recall1") else max(values)
    report.update(metrics)
    report["output_hash"] = hashlib.sha256("".join(
        r[1]["output_hash"] for r in measured).encode()).hexdigest()
    report["e2e_ms"] = statistics.median(r[1]["e2e_ms"] for r in measured)
    report["status"] = "PASS" if report["stable"] else "FAIL"
    save()
    # Keep raw samples in a sidecar; publish one unambiguous summary to the
    # common runner instead of several leaves with the same metric name.
    print(
        f"LoMa independent reference: {report['status']}; report={args.report}")
    return 0 if report["stable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
