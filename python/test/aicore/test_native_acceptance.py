# ----------------------------------------------------------------------------
# -                        CloudViewer: www.cloudViewer.org                  -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2024 www.cloudViewer.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Pytest entry to the existing numeric gate; no second matrix or weaker oracle."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import pytest


def _check_runtime_identity(installed, build):
    names = {"libAICore.so", "libAICore.dylib", "AICore.dll"}
    runtimes = [p for p in installed.iterdir() if p.name in names]
    assert len(runtimes) == 1, "Cannot identify the installed AICore runtime"
    # An identical AICore with different ggml kernels is a different candidate.
    libraries = [
        p for p in installed.iterdir() if p.is_file() and (p in runtimes or (
            p.name.lower().startswith(("libggml", "ggml")) and
            (".so" in p.name or p.suffix.lower() in (".dylib", ".dll"))))
    ]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    expected = {p.name: digest(p) for p in libraries}

    def matches(candidate, expected_digest):
        if not candidate.is_file():
            return False
        if digest(candidate) == expected_digest:
            return True
        # The existing Linux packager sets $ORIGIN on libraries in cloudViewer/lib.
        # Replay that exact operation on a disposable copy, preserving all code
        # and data bytes in the comparison. Never normalize the installed file.
        if sys.platform != "linux":
            return False
        with candidate.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                return False
        patcher = shutil.which("patchelf")
        assert patcher, "Runtime identity needs the wheel packager's patchelf on PATH"
        with tempfile.TemporaryDirectory(
                prefix="aicore-runtime-identity-") as root:
            copy = Path(root) / candidate.name
            shutil.copyfile(candidate, copy)
            subprocess.run([patcher, "--set-rpath", "$ORIGIN",
                            str(copy)],
                           check=True,
                           capture_output=True)
            return digest(copy) == expected_digest

    for runtime in (Path(build) / "bin").rglob(runtimes[0].name):
        if all(
                matches(runtime.parent / name, value)
                for name, value in expected.items()):
            return
    pytest.fail(
        "Numeric gate build must contain the exact installed wheel's AICore and ggml libraries"
    )


def test_runtime_identity_rejects_changed_backend(tmp_path):
    installed = tmp_path / "installed"
    candidate = tmp_path / "build/bin"
    installed.mkdir()
    candidate.mkdir(parents=True)
    for folder in (installed, candidate):
        (folder / "libAICore.so").write_bytes(b"same-runtime")
        (folder / "libggml-vulkan.so").write_bytes(b"same-backend")
    _check_runtime_identity(installed, tmp_path / "build")
    (candidate / "libggml-vulkan.so").write_bytes(b"changed-kernels")
    with pytest.raises(pytest.fail.Exception, match="AICore and ggml"):
        _check_runtime_identity(installed, tmp_path / "build")


@pytest.mark.skipif(sys.platform != "linux",
                    reason="Linux ELF packaging contract")
def test_runtime_identity_preserves_kernels_after_packaging(tmp_path):
    compiler, patcher = shutil.which("cc"), shutil.which("patchelf")
    if not compiler or not patcher:
        pytest.skip(
            "ELF regression fixture needs the build compiler and patchelf")
    installed = tmp_path / "installed"
    candidate = tmp_path / "build/bin"
    installed.mkdir()
    candidate.mkdir(parents=True)
    source = tmp_path / "kernel.c"
    source.write_text("int kernel_value(void) { return 1; }\n")
    kernel = candidate / "libggml-cpu.so"
    subprocess.run(
        [compiler, "-shared", "-fPIC",
         str(source), "-o",
         str(kernel)],
        check=True,
        capture_output=True)
    shutil.copyfile(kernel, candidate / "libAICore.so")
    for library in candidate.iterdir():
        copy = installed / library.name
        shutil.copyfile(library, copy)
        subprocess.run([patcher, "--set-rpath", "$ORIGIN",
                        str(copy)],
                       check=True,
                       capture_output=True)
    original = kernel.read_bytes()
    _check_runtime_identity(installed, tmp_path / "build")
    assert kernel.read_bytes() == original
    source.write_text("int kernel_value(void) { return 2; }\n")
    subprocess.run(
        [compiler, "-shared", "-fPIC",
         str(source), "-o",
         str(kernel)],
        check=True,
        capture_output=True)
    with pytest.raises(pytest.fail.Exception, match="AICore and ggml"):
        _check_runtime_identity(installed, tmp_path / "build")


@pytest.mark.aicore_numeric
def test_native_numeric_acceptance(request, tmp_path):
    config = request.config
    build = config.getoption("--aicore-native-build")
    if not build:
        pytest.skip("Numeric gate requires --aicore-native-build")
    import cloudViewer as cv
    installed = Path(cv.__file__).resolve().parent / "lib"
    _check_runtime_identity(installed, build)
    repo = Path(__file__).resolve().parents[3]
    report = tmp_path / "native-acceptance.json"
    release = config.getoption("--aicore-acceptance")
    command = [
        sys.executable,
        str(repo / "core/AICore/scripts/validate_all.py"), "--build",
        str(Path(build).resolve()), "--backend",
        config.getoption("--aicore-device"), "--full", "--profile",
        "release" if release else "developer", "--output",
        str(report), "--threads",
        str(config.getoption("--aicore-threads")), "--jobs", "1",
        "--download-jobs", "1"
    ]
    for option in ("tasks", "models"):
        value = config.getoption("--aicore-" + option)
        if value != "all":
            if option == "models" and value == "default":
                pytest.fail(
                    "The numeric gate needs 'all' or explicit native model patterns, not 'default'"
                )
            command += ["--" + option, value]
    baseline = config.getoption("--aicore-baseline-build")
    if baseline:
        command += ["--baseline-build", str(Path(baseline).resolve())]
    for value in config.getoption("--aicore-reference"):
        command += ["--reference", value]
    environment = os.environ.copy()
    root = config.getoption("--aicore-data-root")
    if root:
        environment["CLOUDVIEWER_DATA_ROOT"] = str(Path(root).resolve())
    log = tmp_path / "native-acceptance.log"
    with log.open("w") as stream:
        completed = subprocess.run(command,
                                   env=environment,
                                   stdout=stream,
                                   stderr=subprocess.STDOUT,
                                   check=False)
    assert completed.returncode == 0, f"Native gate failed: {log}\n{log.read_text()[-6000:]}"
    payload = json.loads(report.read_text())
    assert payload["verdict"] == "PASS", payload
    assert payload["results"], "No selected numeric scenarios executed"
    assert not payload["failures"], payload["failures"]
