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
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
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
def test_runtime_identity_preserves_kernels_after_packaging(tmp_path, ai):
    patcher = shutil.which("patchelf")
    if not patcher:
        pytest.skip("ELF packaging regression needs the packager's patchelf")
    import cloudViewer as cv
    libraries = Path(cv.__file__).resolve().parent / "lib"
    installed = tmp_path / "installed"
    candidate = tmp_path / "build/bin"
    installed.mkdir()
    candidate.mkdir(parents=True)
    kernel_name = next(libraries.glob("libggml-cpu*.so")).name
    for name in ("libAICore.so", kernel_name):
        library = candidate / name
        shutil.copyfile(libraries / name, library)
        # Reuse real wheel ELFs; give the build copy a build-only search path.
        subprocess.run(
            [patcher, "--set-rpath", "/build-only/aicore/lib",
             str(library)],
            check=True,
            capture_output=True)
    for library in candidate.iterdir():
        copy = installed / library.name
        shutil.copyfile(library, copy)
        subprocess.run([patcher, "--set-rpath", "$ORIGIN",
                        str(copy)],
                       check=True,
                       capture_output=True)
    kernel = candidate / kernel_name
    original = kernel.read_bytes()
    _check_runtime_identity(installed, tmp_path / "build")
    assert kernel.read_bytes() == original
    # Corrupt an executable PT_LOAD byte, rather than metadata or the ELF
    # signature. Never load this disposable copy into the test process.
    assert original[:6] == b"\x7fELF\x02\x01", "Expected ELF64 little-endian"
    offset = struct.unpack_from("<Q", original, 32)[0]
    entry_size, count = struct.unpack_from("<HH", original, 54)
    for index in range(count):
        kind, flags, start, _, _, size = struct.unpack_from(
            "<IIQQQQ", original, offset + index * entry_size)
        if kind == 1 and flags & 1 and size:
            changed = bytearray(original)
            changed[start] ^= 1
            kernel.write_bytes(changed)
            break
    else:
        pytest.fail("No executable segment in the installed ggml CPU backend")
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
        str(repo / "benchmarks/aicore/gates/validate_all.py"), "--build",
        str(Path(build).resolve()), "--backend",
        config.getoption("--aicore-device"), "--full", "--profile",
        "release" if release else "developer", "--output",
        str(report), "--threads",
        str(config.getoption("--aicore-threads")), "--jobs", "1",
        "--download-jobs", "1", "--timeout",
        str(config.getoption("--aicore-native-timeout"))
    ]
    for option in ("tasks", "models"):
        value = config.getoption("--aicore-" + option)
        if option == "models" and value == "default":
            import cloudViewer as cv
            tasks = config.getoption("--aicore-tasks")
            selected_tasks = (None if tasks == "all" else set(tasks.split(",")))
            recipes = [
                row for row in cv.aicore.example_catalog()
                if row.get("batch_default", row["default"]) and
                (selected_tasks is None or row["task"] in selected_tasks)
            ]
            value = ",".join(sorted({row["primary_model"] for row in recipes}))
            if not value:
                pytest.fail("The selected low-memory profile has no models")
            command += ["--models", value]
        elif value != "all":
            command += ["--" + option, value]
    scenarios = config.getoption("--aicore-scenarios")
    if scenarios:
        command += ["--scenarios", scenarios]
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


@pytest.mark.parametrize("timeout", [3600, 172800])
@pytest.mark.parametrize("scenarios", ["", "querysplat"])
def test_native_gate_forwards_timeout_and_scenario_scope(
        monkeypatch, tmp_path, timeout, scenarios):
    options = {
        "--aicore-native-build": str(tmp_path / "build"),
        "--aicore-native-timeout": timeout,
        "--aicore-acceptance": False,
        "--aicore-device": "cpu",
        "--aicore-threads": 4,
        "--aicore-tasks": "querysplat",
        "--aicore-models": "all",
        "--aicore-scenarios": scenarios,
        "--aicore-baseline-build": None,
        "--aicore-reference": [],
        "--aicore-data-root": None,
    }
    monkeypatch.setattr(sys.modules[__name__], "_check_runtime_identity",
                        lambda installed, build: None)
    monkeypatch.setitem(sys.modules, "cloudViewer",
                        SimpleNamespace(__file__=str(tmp_path / "__init__.py")))

    def execute(command, **kwargs):
        assert command[command.index("--timeout") + 1] == str(timeout)
        assert command[command.index("--threads") + 1] == "4"
        assert command[command.index("--jobs") + 1] == "1"
        if scenarios:
            assert command[command.index("--scenarios") + 1] == scenarios
        else:
            assert "--scenarios" not in command
        Path(command[command.index("--output") + 1]).write_text(
            json.dumps(dict(verdict="PASS", results=[{}], failures=[])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", execute)
    request = SimpleNamespace(config=SimpleNamespace(
        getoption=options.__getitem__))
    test_native_numeric_acceptance(request, tmp_path)
