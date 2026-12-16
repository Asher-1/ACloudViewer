"""Regression checks for training export dependencies and device selection."""

import importlib.util
from pathlib import Path
import sys

worker_path = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("qanylabeling_training_worker",
                                              worker_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load training worker from {worker_path}")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def check_paddle(paddle_version: str, expected_missing: bool) -> None:
    versions = {
        "paddlepaddle": paddle_version,
        "x2paddle": "1.6.0",
        "six": "1.16.0",
    }
    installed_modules = {"paddle", "x2paddle", "six"}
    original_package_version = worker.package_version
    original_find_spec = worker.importlib.util.find_spec
    original_packages_distributions = worker.importlib.metadata.packages_distributions
    try:
        worker.package_version = lambda name: versions.get(name)
        worker.importlib.util.find_spec = lambda name: (object(
        ) if name in installed_modules else None)
        worker.importlib.metadata.packages_distributions = lambda: {
            "paddle": ["paddlepaddle"]
        }
        missing = worker.missing_export_packages("paddle")
    finally:
        worker.package_version = original_package_version
        worker.importlib.util.find_spec = original_find_spec
        worker.importlib.metadata.packages_distributions = (
            original_packages_distributions)

    paddle_requirement = "paddlepaddle>=3.0.0,<3.3.0"
    if (paddle_requirement in missing) != expected_missing:
        raise AssertionError(
            f"Paddle {paddle_version}: expected missing={expected_missing}, got {missing}"
        )
    if "x2paddle" in missing or "six" in missing:
        raise AssertionError(
            f"Paddle {paddle_version}: unexpected missing packages {missing}")


check_paddle("3.2.2", expected_missing=False)
check_paddle("3.3.0", expected_missing=True)
check_paddle("3.3.1", expected_missing=True)
check_paddle("2.6.1", expected_missing=True)
print("training worker Paddle export dependency gate: PASS")

for device in (0, "cuda:1", "mps", "cpu"):
    actual = worker.get_export_kwargs("torchscript", device=device)
    if actual != {"format": "torchscript", "device": device}:
        raise AssertionError(
            f"Export device {device!r} was not preserved: {actual}")
if worker.get_export_kwargs("torchscript") != {"format": "torchscript"}:
    raise AssertionError(
        "An unspecified export device must keep the exporter default")
print("training worker export device selection: PASS")
