#!/usr/bin/env bash
# Unit tests for the pure contract layer of util/ci_utils.sh — the bash
# counterpart of util/tests/test_ci_utils.ps1. Covered: strict-mode
# preservation when sourced by a non-interactive script (the contract whose
# violation once let a failed wheel build continue), the
# CLOUDVIEWER_CMAKE_BIN guard, the AICore USE_* option switches and
# the python_release_deps_required gate. Build helpers are exercised only up
# to configure with mocked dependencies/CMake; no toolchains or builds run.
#
# Run locally or on CI (needs only bash):
#   bash util/tests/test_ci_utils.sh

set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LIB="$REPO_ROOT/util/ci_utils.sh"

if [[ ! -f "$LIB" ]]; then
    echo "FAIL: util/ci_utils.sh not found at $LIB" >&2
    exit 1
fi

PASS=0
FAIL=0

# Every case runs in a subshell: ci_utils.sh mutates the environment
# (CONDA_PREFIX, NPROC, AICore_*, PATH) as a sourcing side effect.
assert_ok() { # assert_ok <description> <command...>
    local desc="$1"; shift
    if "$@" >/dev/null 2>&1; then
        PASS=$((PASS + 1)); echo "PASS: $desc"
    else
        FAIL=$((FAIL + 1)); echo "FAIL: $desc"
    fi
}

assert_ko() { # assert_ko <description> <command...>  (command must FAIL)
    local desc="$1"; shift
    if "$@" >/dev/null 2>&1; then
        FAIL=$((FAIL + 1)); echo "FAIL: $desc"
    else
        PASS=$((PASS + 1)); echo "PASS: $desc"
    fi
}

# --- 1. Direct execution: strict-mode branch, no side effects, exit 0 ---
assert_ok "direct execution exits 0 (strict mode branch)" \
    bash "$LIB"

# --- 2. Sourcing must preserve a non-interactive caller's strict mode ---
# The incident contract (see ci_utils.sh header): the old unconditional
# `set +e +u +o pipefail` here silently disabled `set -euo pipefail`
# declared by docker/build_cloudviewer_whl.sh, letting a failed wheel build
# continue and ship broken wheels. `false` must therefore abort the caller.
assert_ko "sourcing preserves caller set -euo pipefail (false aborts)" \
    bash -c "set -euo pipefail; source '$LIB'; false; echo UNREACHABLE"
assert_ko "sourcing preserves caller set -u (unset var aborts)" \
    bash -c "set -euo pipefail; source '$LIB'; echo \"\$NO_SUCH_VAR\""

# --- 3. CLOUDVIEWER_CMAKE_BIN guard ---
assert_ko "CLOUDVIEWER_CMAKE_BIN pointing at a missing binary aborts direct execution" \
    env CLOUDVIEWER_CMAKE_BIN="$LIB/no-such-cmake" bash "$LIB"

_scratch="$(mktemp -d)"
touch "$_scratch/cmake"; chmod +x "$_scratch/cmake"
# CI sets the variable through the environment (GITHUB_ENV), so the case
# exports it instead of relying on assignment-prefix persistence for `source`.
assert_ok "CLOUDVIEWER_CMAKE_BIN valid binary prepends its dir to PATH" \
    bash -c "export CLOUDVIEWER_CMAKE_BIN='$_scratch/cmake'; source '$LIB' && [[ \":\$PATH:\" == *\":$_scratch:\"* ]]"
rm -rf "$_scratch"

# --- 4. _ci_env_on_off truthy table ---
assert_ok "_ci_env_on_off accepts ON/on/1/true/TRUE/yes/YES and rejects the rest" \
    bash -c "source '$LIB' &&
        [[ \"\$(_ci_env_on_off ON)\" == ON && \"\$(_ci_env_on_off on)\" == ON &&
            \"\$(_ci_env_on_off 1)\" == ON && \"\$(_ci_env_on_off true)\" == ON &&
            \"\$(_ci_env_on_off TRUE)\" == ON && \"\$(_ci_env_on_off yes)\" == ON &&
            \"\$(_ci_env_on_off YES)\" == ON &&
            \"\$(_ci_env_on_off OFF)\" == OFF && \"\$(_ci_env_on_off off)\" == OFF &&
            \"\$(_ci_env_on_off garbage)\" == OFF && \"\$(_ci_env_on_off '')\" == OFF ]]"

# --- 5. AICore USE_* option switches ---
# Resolution order everywhere: environment override > option token > default.
# Option tokens are pipe-separated by the callers (same convention as
# install_python_dependencies). Every case runs in a subshell because the
# applied value is exported and would otherwise feed the next case.

# Vulkan: without_vulkan -> OFF, with_vulkan -> ON, otherwise the platform
# default (ON on Linux, OFF on macOS — asserted for Linux here).
assert_ok "_ci_apply_aicore_option: token_on / token_off / default" \
    bash -c "source '$LIB';
        ( _ci_apply_aicore_option AICore_USE_VULKAN 'with_conda|without_vulkan' ON with_vulkan without_vulkan; [[ \$AICore_USE_VULKAN == OFF ]] );
        ( _ci_apply_aicore_option AICore_USE_VULKAN 'with_conda|with_vulkan' ON with_vulkan without_vulkan; [[ \$AICore_USE_VULKAN == ON ]] );
        ( _ci_apply_aicore_option AICore_USE_VULKAN 'with_conda' ON with_vulkan without_vulkan; [[ \$AICore_USE_VULKAN == ON ]] )"
assert_ok "_ci_apply_aicore_option: environment overrides the token" \
    bash -c "source '$LIB';
        ( AICore_USE_VULKAN=OFF; _ci_apply_aicore_option AICore_USE_VULKAN 'with_conda|with_vulkan' ON with_vulkan without_vulkan; [[ \$AICore_USE_VULKAN == OFF ]] );
        ( AICore_USE_CUDA=ON; _ci_apply_aicore_option AICore_USE_CUDA 'with_conda' OFF with_aicore_cuda ''; [[ \$AICore_USE_CUDA == ON ]] )"
assert_ok "_ci_apply_aicore_option: on-only and off-only tokens with their defaults" \
    bash -c "source '$LIB';
        ( _ci_apply_aicore_option AICore_USE_CUDA 'with_conda|with_aicore_cuda' OFF with_aicore_cuda ''; [[ \$AICore_USE_CUDA == ON ]] );
        ( _ci_apply_aicore_option AICore_BUNDLE_CUDA_RUNTIME 'bundle_cuda_runtime' OFF bundle_cuda_runtime ''; [[ \$AICore_BUNDLE_CUDA_RUNTIME == ON ]] );
        ( _ci_apply_aicore_option AICore_CPU_ALL_VARIANTS 'no_cpu_all_variants' ON '' no_cpu_all_variants; [[ \$AICore_CPU_ALL_VARIANTS == OFF ]] );
        ( _ci_apply_aicore_option AICore_CPU_ALL_VARIANTS 'with_conda' ON '' no_cpu_all_variants; [[ \$AICore_CPU_ALL_VARIANTS == ON ]] )"
assert_ok "_ci_apply_aicore_options: applies all four switches" \
    bash -c "source '$LIB'; _ci_apply_aicore_options 'with_conda|with_aicore_cuda|no_cpu_all_variants' &&
        [[ \$AICore_USE_VULKAN == ON && \$AICore_USE_CUDA == ON && \$AICore_BUNDLE_CUDA_RUNTIME == OFF && \$AICore_CPU_ALL_VARIANTS == OFF ]]"

# --- 6. python_release_deps_required gate ---
# Defaults: PLUGIN_PYTHON=ON, BUILD_PYTHON_MODULE=ON, COPY_ENV=OFF,
# COPY_MINIMAL_ENV=ON -> required.
assert_ok "python_release_deps_required: defaults require the release deps" \
    bash -c "source '$LIB' && unset PLUGIN_PYTHON BUILD_PYTHON_MODULE \
        PLUGIN_PYTHON_COPY_ENV PLUGIN_PYTHON_COPY_MINIMAL_ENV \
        && python_release_deps_required"
assert_ko "python_release_deps_required: PLUGIN_PYTHON=OFF skips" \
    bash -c "source '$LIB' && PLUGIN_PYTHON=OFF python_release_deps_required"
assert_ko "python_release_deps_required: BUILD_PYTHON_MODULE=OFF skips" \
    bash -c "source '$LIB' && BUILD_PYTHON_MODULE=OFF python_release_deps_required"
assert_ko "python_release_deps_required: copied env skips" \
    bash -c "source '$LIB' && PLUGIN_PYTHON_COPY_ENV=ON python_release_deps_required"
assert_ko "python_release_deps_required: non-minimal copied env skips" \
    bash -c "source '$LIB' && PLUGIN_PYTHON_COPY_MINIMAL_ENV=OFF python_release_deps_required"

# --- 7. C++ execution delegates to the root entry without target-name lists ---
assert_ok "run_cpp_unit_tests: default path resolves from the source root" \
    bash -c "source '$LIB'; cmake() { [[ \"\$*\" == *\"-DBUILD_DIR=$REPO_ROOT/build\"* &&
        \"\$*\" == *\"-P $REPO_ROOT/tests/Run.cmake\"* ]]; };
        cd /tmp && run_cpp_unit_tests"
assert_ok "run_cpp_unit_tests: explicit build path and caller filter survive" \
    bash -c "source '$LIB'; unset LOW_MEM_USAGE;
        cmake() { [[ \"\$*\" == *'-DBUILD_DIR=/tmp/cv-test-build'* &&
            \"\$GTEST_FILTER\" == 'Example.*' ]]; };
        GTEST_FILTER='Example.*' run_cpp_unit_tests /tmp/cv-test-build"
assert_ko "run_cpp_unit_tests: root gate failure propagates" \
    bash -c "source '$LIB'; cmake() { return 9; }; run_cpp_unit_tests /tmp/cv-test-build"

# --- 8. Native app benchmarks default ON like Open3D; wheels stay OFF ---
# Stop the mocked CMake at configure: exercise the real option assembly without
# builds, downloads, filesystem changes or wheel packaging side effects.
benchmark_configure() {
    bash -c '
        source "$1"
        unset CI_BUILD_BENCHMARKS CLOUDVIEWER_ML_ROOT
        if [[ "$4" != unset ]]; then export CI_BUILD_BENCHMARKS="$4"; fi
        expected="$3"
        BUILD_CUDA_MODULE=OFF
        BUILD_PYTORCH_OPS=OFF
        install_python_release_deps() { :; }
        install_python_test_deps() { :; }
        _ci_load_vulkan_build_env() { :; }
        mkdir() { :; }
        pushd() { :; }
        cmake() {
            [[ "$1" == --version ]] && return 0
            local arg count=0 actual=
            for arg in "$@"; do
                if [[ "$arg" == -DBUILD_BENCHMARKS=* ]]; then
                    count=$((count + 1)); actual="$arg"
                fi
            done
            [[ "$count" == 1 && "$actual" == "-DBUILD_BENCHMARKS=$expected" ]] && exit 0
            exit 1
        }
        "$2"
        exit 99 # The helper must have reached configure.
    ' benchmark-fixture "$LIB" "$1" "$2" "$3"
}
assert_ok "app benchmarks default ON" benchmark_configure build_gui_app ON unset
assert_ok "app benchmarks empty override stays ON" benchmark_configure build_gui_app ON ''
assert_ok "app benchmarks explicit ON reaches configure" benchmark_configure build_gui_app ON ON
assert_ok "app benchmarks explicit OFF reaches configure" benchmark_configure build_gui_app OFF OFF
assert_ok "mac wheel benchmarks stay OFF despite app opt-in" benchmark_configure build_mac_wheel OFF ON
assert_ok "pip wheel benchmarks stay OFF despite app opt-in" benchmark_configure build_pip_package OFF ON

# --- Summary ---
echo ""
echo "test_ci_utils.sh: $PASS passed, $FAIL failed"
if [[ "$FAIL" -ne 0 ]]; then
    exit 1
fi
exit 0
