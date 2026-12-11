#!/usr/bin/env python3
"""Generate authenticated scheduler fixtures from the pinned upstream source."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

UPSTREAM_REVISION = "32b14574edc9caba95f03672bfa1eeddd13c3af7"
GENERATOR = "cpp_ggml/convert/parity_scheduler.py"
GENERATOR_SHA256 = "59eb41b92f8477c8380772d872870ee6a326bfae0a8fbc7bc75cd4eb9e199d3e"
DIFFUSERS_VERSION = "0.39.0"
STEPS = 75
LATENT_ELEMENTS = 4 * 80 * 120
FILES = {
    "timesteps.bin": STEPS,
    "sigmas.bin": STEPS + 1,
    "alphas_cumprod.bin": 1000,
    "x0.bin": LATENT_ELEMENTS,
    "noise_init.bin": LATENT_ELEMENTS,
    "x_init.bin": LATENT_ELEMENTS,
    "x_scaled0.bin": LATENT_ELEMENTS,
    "eps.bin": STEPS * LATENT_ELEMENTS,
    "anc_noise.bin": STEPS * LATENT_ELEMENTS,
    "x_final.bin": LATENT_ELEMENTS,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.upstream_source.resolve()
    generator = source / GENERATOR
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        raise SystemExit("pinned upstream revision mismatch: " + revision)
    if sha256(generator) != GENERATOR_SHA256:
        raise SystemExit("pinned upstream scheduler generator changed")
    diffusers_version = importlib.metadata.version("diffusers")
    if diffusers_version != DIFFUSERS_VERSION:
        raise SystemExit("requires diffusers==" + DIFFUSERS_VERSION +
                         "; found " + diffusers_version)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="instantmesh-scheduler-") as temp:
        generated = Path(temp) / "scheduler"
        subprocess.run([
            sys.executable,
            str(generator),
            "--out",
            str(Path(temp)),
            "--steps",
            str(STEPS),
        ],
                       check=True,
                       cwd=source)
        if not generated.is_dir():
            raise SystemExit("upstream generator did not create scheduler fixtures")

        import numpy as np

        file_digests = {}
        file_sizes = {}
        for name, count in FILES.items():
            path = generated / name
            if not path.is_file() or path.stat().st_size != count * 4:
                raise SystemExit("invalid upstream fixture size: " + name)
            values = np.fromfile(path, dtype=np.float32)
            if values.size != count or not np.isfinite(values).all():
                raise SystemExit("invalid upstream fixture values: " + name)
            file_digests[name] = sha256(path)
            file_sizes[name] = path.stat().st_size

        for name in FILES:
            shutil.copyfile(generated / name, output / name)
        receipt = {
            "schema": "aicore.instantmesh.scheduler-reference.v1",
            "upstream_revision": UPSTREAM_REVISION,
            "generator": GENERATOR,
            "generator_sha256": GENERATOR_SHA256,
            "diffusers_version": diffusers_version,
            "numpy_version": np.__version__,
            "torch_version": importlib.metadata.version("torch"),
            "seed": 42,
            "steps": STEPS,
            "latent_elements": LATENT_ELEMENTS,
            "command": ["python", GENERATOR, "--steps", str(STEPS)],
            "files_sha256": file_digests,
            "files_bytes": file_sizes,
        }
        receipt_path = output / "provenance.json"
        temporary_receipt = output / ".provenance.json.tmp"
        temporary_receipt.write_text(json.dumps(receipt, indent=2) + "\n",
                                     encoding="utf-8")
        os.replace(temporary_receipt, receipt_path)
    print(json.dumps({"output": str(output), "files": len(FILES),
                      "provenance": str(output / "provenance.json")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
