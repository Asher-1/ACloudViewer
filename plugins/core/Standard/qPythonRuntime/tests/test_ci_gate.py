"""Run the shared CI gate against real, isolated CTest registrations."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[5]
NAMES = ("test_qpythonruntime_binding_types", "test_qpythonruntime_plugin_loading",
         "test_qpythonruntime_binding_contracts")


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_minimal_python_install_keeps_runtime_without_test_payload(platform, tmp_path):
    source, dest = tmp_path / "source with spaces", tmp_path / "installed"
    source.mkdir()
    prefix = source / "python"
    stdlib = "Lib" if platform == "windows" else "lib/python3.13"
    dynload = "DLLs" if platform == "windows" else stdlib + "/lib-dynload"
    site = stdlib + "/site-packages"
    keep = [
        stdlib + "/json/__init__.py", stdlib + "/ctypes/__init__.py",
        stdlib + "/unittest/__init__.py", dynload + "/_ssl.so",
        dynload + "/_ctypes.so", site + "/numpy/__init__.py",
        site + "/numpy/testing/__init__.py",
        site + "/numpy/_core/_multiarray_umath.so",
        site + "/numpy/_core/_multiarray_tests.so",
        site + "/numpy-2.0.dist-info/METADATA", site + "/numpy.libs/blas.dll",
        site + "/setuptools/__init__.py",
        site + "/setuptools-75.0.dist-info/METADATA",
        site + "/_distutils_hack/__init__.py",
        site + "/distutils-precedence.pth",
        site + "/pip/_internal/operations/build/__init__.py",
        site + "/pip/_vendor/test/runtime.py",
        site + "/pip-26.0.dist-info/entry_points.txt",
    ]
    omit = [
        stdlib + "/test/support/data.dat", stdlib + "/idlelib/idle_test/data.dat",
        dynload + "/_testcapi.pyd", dynload + "/_ctypes_test.so",
        dynload + "/_xxtestfuzz.so", site + "/numpy/_core/tests/sample.bin",
        site + "/numpy/random/tests/data/sample.csv",
        site + "/numpy/benchmarks/sample.bin",
        site + "/pytest/__init__.py", site + "/_pytest/__init__.py",
        site + "/pytest-7.4.4.dist-info/METADATA",
    ]
    for name in (*keep, *omit):
        path = prefix / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    (prefix / site / "setuptools" / "__init__.py").write_text(
        "import _distutils_hack\nVERSION = _distutils_hack.VERSION\n",
        encoding="utf-8",
    )
    (prefix / site / "_distutils_hack" / "__init__.py").write_text(
        'VERSION = "fixture"\n', encoding="utf-8")
    (prefix / site / "distutils-precedence.pth").write_text(
        "import _distutils_hack\n", encoding="utf-8")
    (source / "requirements-release.txt").write_text("numpy\npip\nsetuptools\n")
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\nproject(python_copy NONE)\n"
        f'include("{ROOT.as_posix()}/cmake/CMakeInclude.cmake")\n'
        f'include("{ROOT.as_posix()}/plugins/core/Standard/qPythonRuntime/cmake/Helpers.cmake")\n'
        f'set(PYTHON_BASE_PREFIX "{prefix.as_posix()}")\n'
        f'set(PYTHON_VERSION_DIR "{prefix.as_posix()}/{stdlib}")\n'
        f'set(PYTHON_SITELIB "{prefix.as_posix()}/{site}")\n'
        f'set(PYTHON_LIB_NAME "{stdlib.split("/")[0]}")\n'
        'set(PYTHON_NAME "python3.13")\n'
        f'set(PYTHON_EXECUTABLE "{Path(sys.executable).as_posix()}")\n'
        f'copy_{"win" if platform == "windows" else "linux"}_python_env_minimal("{dest.as_posix()}")\n')
    build = source / "build"
    for args in (["cmake", "-S", str(source), "-B", str(build)],
                 ["cmake", "--install", str(build)]):
        result = subprocess.run(args, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    special_contents = {
        site + "/setuptools/__init__.py": (
            b"import _distutils_hack\nVERSION = _distutils_hack.VERSION\n"),
        site + "/_distutils_hack/__init__.py": b'VERSION = "fixture"\n',
        site + "/distutils-precedence.pth": b"import _distutils_hack\n",
    }
    for name in keep:
        assert (dest / name).read_bytes() == special_contents.get(name, b"fixture"), name
    for name in omit:
        assert not (dest / name).exists(), name
        assert (prefix / name).exists(), name

    installed_site = dest / stdlib / "site-packages"
    result = subprocess.run(
        [sys.executable, "-S", "-c",
         "import site, sys; site.addsitedir(sys.argv[1]); "
         "sys.path.insert(0, sys.argv[1]); import setuptools; "
         "assert setuptools.VERSION == 'fixture'",
         str(installed_site)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (installed_site / "pytest").exists()
    assert not (installed_site / "_pytest").exists()
    assert not list(installed_site.glob("pytest-*.dist-info"))


def configure_gate(scenario, tmp_path):
    assert shutil.which("cmake") and shutil.which("ctest")
    source = tmp_path / "source with spaces"
    build = source / "build"
    source.mkdir()
    marker = tmp_path / "executed"
    marker.mkdir()
    owner = source / "owner"
    owner.mkdir()
    cmake = ("cmake_minimum_required(VERSION 3.24)\n"
             "project(gate LANGUAGES CXX)\nenable_testing()\n"
             "option(BUILD_UNIT_TESTS \"Tests enabled\" ON)\n"
             "option(PLUGIN_PYTHON \"Plugin enabled\" ON)\n"
             "option(BUILD_PYTHON_MODULE \"Python modules enabled\" ON)\n"
             "set(CLOUDVIEWER_TEST_CONTRACT_FIXTURE TRUE)\n"
             "add_custom_target(check-test-system)\n"
             f'include("{ROOT.as_posix()}/tests/Testing.cmake")\n'
             "if(PLUGIN_PYTHON AND BUILD_PYTHON_MODULE AND BUILD_UNIT_TESTS)\n"
             "  add_subdirectory(owner)\nendif()\n"
             f'add_subdirectory("{ROOT.as_posix()}/tests" root-tests)\n')
    registrations = []
    for number, name in enumerate(NAMES):
        if scenario == "missing" and number == 1:
            continue
        script = owner / (name + ".py")
        script.write_text(
            "from pathlib import Path\n"
            + f"Path({str(marker / name)!r}).touch()\n"
            + f"raise SystemExit({1 if scenario == 'failure' and number == 1 else 0})\n",
            encoding="utf-8",
        )
        labels = "model" if number == 2 else "unit"
        registrations.append(
            f'cloudviewer_add_test(NAME {name} COMMAND "{Path(sys.executable).as_posix()}" '
            f'"{script.as_posix()}" LABELS {labels})\n')
    (owner / "CMakeLists.txt").write_text("".join(registrations), encoding="utf-8")
    (source / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
    options = ["-DPLUGIN_PYTHON=OFF"] if scenario == "plugin_off" else []
    if scenario == "tests_off":
        options += ["-DBUILD_UNIT_TESTS=OFF"]
    if scenario == "module_off":
        options += ["-DBUILD_PYTHON_MODULE=OFF"]
    subprocess.run(["cmake", "-S", str(source), "-B", str(build), *options], check=True,
                   capture_output=True, text=True)
    return source, build, marker


@pytest.mark.parametrize("scenario", ["pass", "failure", "missing", "plugin_off", "tests_off", "module_off"])
@pytest.mark.parametrize("profile", ["all", "ci"])
def test_ci_gate_executes_registered_plugin_tests(scenario, profile, tmp_path):
    _, build, marker = configure_gate(scenario, tmp_path)
    result = subprocess.run(
        ["cmake", f"-DBUILD_DIR={build}", f"-DPROFILE={profile}", "-DJOBS=1",
         "-P", str(ROOT / "tests/Run.cmake")],
        capture_output=True, text=True,
    )
    # An empty/disabled fixture must not become a false-green CI gate. Missing
    # one registration is not an error: the configured catalog owns selection.
    if scenario in ("failure", "plugin_off", "tests_off", "module_off"):
        assert result.returncode != 0, result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
    executed = {path.name for path in marker.iterdir()}
    if scenario in ("pass", "failure", "missing"):
        expected = set(NAMES[:2] if profile == "ci" else NAMES)
        if scenario == "missing":
            expected.remove(NAMES[1])
        assert executed == expected, result.stdout + result.stderr
    else:
        assert not executed, executed


def test_registered_wrapper_inherits_the_shared_binding_contract(tmp_path):
    source = tmp_path / "wrapper policy with spaces"
    source.mkdir()
    plugin = ROOT / "plugins/core/Standard/qPythonRuntime"
    (source / "entry.cpp").write_text("int entry() { return 0; }\n", encoding="utf-8")
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(wrapper_policy LANGUAGES CXX)\n"
        f'include("{(plugin / "cmake/Helpers.cmake").as_posix()}")\n'
        f'include("{(plugin / "wrapper/pycc/plugins/CMakeLists.txt").as_posix()}")\n'
        "add_library(sample MODULE entry.cpp)\n"
        "AddPluginWrapper(NAME sample WRAPPED wrapped)\n"
        "get_target_property(options sample COMPILE_OPTIONS)\n"
        "get_target_property(ipo sample INTERPROCEDURAL_OPTIMIZATION)\n"
        'file(WRITE "${CMAKE_BINARY_DIR}/contract.txt" "${options}\\n${ipo}\\n")\n',
        encoding="utf-8",
    )
    build = source / "build"
    subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True,
                   capture_output=True, text=True)
    contract = (build / "contract.txt").read_text(encoding="utf-8")
    assert "BindingTypes.h" in contract, "Every registered wrapper must see the same converters"
    assert contract.splitlines()[-1] == "ON", contract


@pytest.mark.skipif(sys.platform != "win32", reason="The real app workflow gate requires native Windows PowerShell")
@pytest.mark.parametrize("scenario", ["pass", "failure", "missing", "plugin_off", "tests_off", "module_off"])
def test_windows_app_gate_runs_even_when_build_tests_are_ignored(scenario, tmp_path):
    source, _, marker = configure_gate(scenario, tmp_path)
    powershell = shutil.which("pwsh") or shutil.which("powershell")
    assert powershell, "Windows CI requires PowerShell"
    workflow = (ROOT / ".github/workflows/windows.yml").read_text(encoding="utf-8")
    steps = workflow.split("      - name: ")
    gate = next((step for step in steps if step.startswith("Run qPythonRuntime native tests\n")), "")
    # Execute the maintained workflow's script, not a test copy of its helper invocation.
    body = gate.partition("        run: |\n")[2]
    script = "\n".join(line[10:] for line in body.splitlines() if line.startswith("          "))
    script = script.replace("${{ matrix.CONFIG }}", "Release")
    result = subprocess.run(
        [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
        cwd=ROOT, env=dict(os.environ, SRC_DIR=str(source), IGNORE_TEST="ON"),
        capture_output=True, text=True,
    )
    assert (result.returncode != 0) == (scenario in ("failure", "missing")), result.stdout + result.stderr
    executed = {path.name for path in marker.iterdir()}
    expected = set(NAMES[:2]) if scenario in ("pass", "failure") else set()
    assert executed == expected, result.stdout + result.stderr
