#!/usr/bin/env bash
# Strict-mode handling:
# - Executed directly: enable strict mode.
# - Sourced by an INTERACTIVE shell (VS Code terminal): relax strict mode so a
#   failed command cannot close the terminal.
# - Sourced by a NON-interactive script (docker/build_*.sh, CI run blocks):
#   leave the caller's shell options untouched. The old unconditional
#   `set +e +u +o pipefail` here silently disabled the strict mode declared by
#   sourcing scripts (e.g. `set -euo pipefail` in docker/build_cloudviewer_whl.sh),
#   which let a failed wheel build continue and ship broken wheels.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    _CI_UTILS_SOURCED=1
    case $- in
        *i*)
            set +e # Don't exit on error in an interactive terminal
            set +u # Don't exit on unset variables in an interactive terminal
            set +o pipefail # Don't exit on pipe failures in an interactive terminal
            ;;
        *)
            : # Sourced by a script: preserve the caller's shell options
            ;;
    esac
else
    # Script is being executed - enable strict mode
    _CI_UTILS_SOURCED=0
    set -euo pipefail
fi

# Keep the verified CI executable ahead of login-shell/Homebrew PATH changes.
# Local builds without setup-cmake retain their existing tool selection.
if [[ -n "${CLOUDVIEWER_CMAKE_BIN:-}" ]]; then
    if [[ ! -x "$CLOUDVIEWER_CMAKE_BIN" ]]; then
        echo "Fixed CMake executable is unavailable: $CLOUDVIEWER_CMAKE_BIN" >&2
        return 1 2>/dev/null || exit 1
    fi
    export PATH="$(dirname "$CLOUDVIEWER_CMAKE_BIN"):$PATH"
    hash -r
fi

# The following environment variables are required:
SUDO=${SUDO:=sudo}
UBUNTU_VERSION=${UBUNTU_VERSION:="$(lsb_release -cs 2>/dev/null || true)"} # Empty in macOS

DEVELOPER_BUILD="${DEVELOPER_BUILD:-ON}"
if [[ "$DEVELOPER_BUILD" != "OFF" ]]; then # Validate input coming from GHA input field
    DEVELOPER_BUILD="ON"
fi
BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS:-OFF}
# Respect an explicit NPROC (used to cap parallelism / avoid OOM on CI, e.g.
# the CUDA build pins NPROC=2 on 4-core runners). Only compute a default when
# the caller did not already provide one — otherwise the +2 oversubscription
# below would double with build_gui_app.sh and push a 4-core runner to -j8.
if [[ -z "${NPROC:-}" ]]; then
    NPROC=$(getconf _NPROCESSORS_ONLN) # POSIX: MacOS + Linux
    if [[ "$(uname)" == "Darwin" ]]; then
        # macOS CI runners have limited RAM (~7 GB); cap at 4 to avoid OOM
        NPROC=$((NPROC > 4 ? 4 : NPROC))
    else
        NPROC=$((NPROC + 2))
    fi
fi
_ci_utils_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${_ci_utils_dir}/vulkan/acloudviewer_vulkan_env_common.sh"

if [ -z "${BUILD_CUDA_MODULE:+x}" ]; then
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        BUILD_CUDA_MODULE=ON
    else
        BUILD_CUDA_MODULE=OFF
    fi
fi
BUILD_TENSORFLOW_OPS=${BUILD_TENSORFLOW_OPS:-OFF}
BUILD_PYTORCH_OPS=${BUILD_PYTORCH_OPS:-ON}
LOW_MEM_USAGE=${LOW_MEM_USAGE:-OFF}

# Warning: CONDA_PREFIX variable should be set before
# CONDA_PREFIX=${CONDA_PREFIX:="/root/miniconda3/envs/cloudViewer"}
if [ -z "${CONDA_PREFIX:-}" ] ; then
	echo "Conda env is not activated."
    CONDA_PREFIX=/root/miniconda3/envs/cloudViewer
else
    echo "Conda env: $CONDA_PREFIX is activated."
fi

# Dependency versions:
# CUDA: see docker/docker_build.sh
# ML
TENSORFLOW_VER="2.19.0"
TORCH_VER="2.7.1"
TORCH_REPO_URL="https://download.pytorch.org/whl/torch/"
# Python
PIP_VER="24.3.1"
PROTOBUF_VER="4.25.3"  # Changed from 4.24.0 due to tensorboard 2.19.0 incompatibility

DISTRIB_ID=""
DISTRIB_RELEASE=""
if [[ "$OSTYPE" == "darwin"* ]]; then
    BUILD_RIEGL=OFF
    CONDA_LIB_DIR="$CONDA_PREFIX/lib"
    CLOUDVIEWER_INSTALL_DIR=~/cloudViewer_install

    # Keep App and wheel on the documented macOS 13+ baseline. Current conda
    # libglib needs 12.1; wheel tags cannot express minor versions after 10.x.
    PROCESSOR_ARCH=$(uname -m)
    export MACOSX_DEPLOYMENT_TARGET=13.0
    echo "Processor Architecture: $PROCESSOR_ARCH"
    echo "MACOSX_DEPLOYMENT_TARGET: $MACOSX_DEPLOYMENT_TARGET"
elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    BUILD_RIEGL=ON
    CONDA_LIB_DIR="$CONDA_PREFIX/lib"
    CLOUDVIEWER_INSTALL_DIR=/root/install

    eval $(
        source /etc/lsb-release;
        echo DISTRIB_ID="$DISTRIB_ID";
        echo DISTRIB_RELEASE="$DISTRIB_RELEASE"
    )
else # do not support windows
    echo "Do not support windows system with this script!"
    if [[ "${_CI_UTILS_SOURCED:-0}" -eq 1 ]]; then
        # Script is sourced, use return instead of exit
        return 1 2>/dev/null || exit 1
    else
        # Script is executed, exit normally
        exit 1
    fi
fi

CLOUDVIEWER_SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. >/dev/null 2>&1 && pwd)"

# Functions, in dependency order: every helper precedes its first caller.

# Resolve AICore_USE_* from environment or build option tokens.
_ci_env_on_off() {
    local val="$1"
    case "${val}" in
        ON|on|1|true|TRUE|yes|YES) echo ON ;;
        *) echo OFF ;;
    esac
}

_ci_default_aicore_use_vulkan() {
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # Vulkan is unsupported on macOS (MoltenVK translation limitations).
        echo OFF
    else
        echo ON
    fi
}

# Resolve one AICore_* ON/OFF switch and export it. Priority: the environment
# variable, then the option token that turns the switch on/off (empty = no such
# token), then the default. Echoes the resulting value and where it came from.
# Usage: _ci_apply_aicore_option <VAR> <options> <default ON|OFF> <token_on> <token_off>
_ci_apply_aicore_option() {
    local var="$1" options="$2" default="$3" token_on="$4" token_off="$5"
    local from_env="${!var:-}"
    local value="$default" source="default"
    if [[ -n "$from_env" ]]; then
        value="$(_ci_env_on_off "$from_env")"
        source="from environment: ${from_env}"
    elif [[ -n "$token_on" && "$token_on" =~ ^($options)$ ]]; then
        value=ON
        source="$token_on"
    elif [[ -n "$token_off" && "$token_off" =~ ^($options)$ ]]; then
        value=OFF
        source="$token_off"
    fi
    printf -v "$var" '%s' "$value"
    export "$var"
    echo "${var} is ${value} (${source})"
}

# Apply the AICore_* switches shared by every build entry point. Option tokens
# are pipe-separated by the callers.
_ci_apply_aicore_options() {
    local options="$1"
    _ci_apply_aicore_option AICore_USE_VULKAN "$options" "$(_ci_default_aicore_use_vulkan)" with_vulkan without_vulkan
    _ci_apply_aicore_option AICore_USE_CUDA "$options" OFF with_aicore_cuda ""
    _ci_apply_aicore_option AICore_BUNDLE_CUDA_RUNTIME "$options" OFF bundle_cuda_runtime ""
    if [[ "${AICore_BUNDLE_CUDA_RUNTIME}" == "ON" && "${AICore_USE_CUDA:-OFF}" != "ON" ]]; then
        echo "WARNING: bundle_cuda_runtime requires AICore_USE_CUDA=ON (add with_aicore_cuda)" >&2
    fi
    _ci_apply_aicore_option AICore_CPU_ALL_VARIANTS "$options" ON "" no_cpu_all_variants
}

_ci_load_vulkan_build_env() {
    if [[ "${AICore_USE_VULKAN:-OFF}" != "ON" ]]; then
        echo "Skipping Vulkan build env (AICore_USE_VULKAN=${AICore_USE_VULKAN:-OFF})"
        return 0
    fi
    if source_acloudviewer_vulkan_env; then
        echo "Loaded Vulkan build env from ${ACLOUDVIEWER_VULKAN_ENV:-$(acloudviewer_vulkan_env_script_path)}"
    fi
}

# Prints the CUDA toolkit version as nvcc reports it (e.g. 117, 121, 135),
# or nothing when nvcc is not installed.
cuda_toolkit_version() {
    nvcc --version 2>/dev/null | grep "release " | cut -c33-37 | sed 's|[^0-9]||g'
}

# PyTorch publishes a fixed, version-dependent set of CUDA builds (2.7.1:
# cu118/cu126/cu128; cu13x only from 2.9 on) and torch.utils.cpp_extension
# refuses to build ops when the toolkit CUDA major differs from the one torch
# was built with, so "+cu${CUDA_VER}" of the single pinned TORCH_VER fails on
# newer toolkits (CUDA 13.5: "No matching distribution found for
# torch==2.7.1+cu135"). Read the index pip resolves against and take the
# lowest torch version >= TORCH_VER that publishes a +cuNNN sharing the
# toolkit's CUDA major and not above its version; if none is that old, the
# lowest same-major one (cpp_extension only warns on a minor mismatch).
# Sets TORCH_RESOLVED_VERSION / TORCH_RESOLVED_TAG; an unreachable index
# falls back to the pinned version and the raw toolkit tag.
resolve_torch_cuda_build() {
    local torch_ver="$1" cuda_ver="$2"
    TORCH_RESOLVED_VERSION="${torch_ver}"
    TORCH_RESOLVED_TAG="cu${cuda_ver}"
    [[ "${cuda_ver}" =~ ^[0-9]+$ ]] || return 0
    local tk_num=$((10#${cuda_ver})) tk_major=$((10#${cuda_ver} / 10))
    local index_html entries entry ver tag tag_num best_ver="" best_tag="" alt_tag=""
    index_html=$(curl -fsSL --retry 3 --max-time 60 "${TORCH_REPO_URL}" 2>/dev/null) || return 0
    entries=$(echo "${index_html}" | grep -oE 'torch-[0-9]+\.[0-9]+\.[0-9]+(%2B|\+)cu[0-9]+' | sed -E 's/^torch-//; s/%2B/+/') || true
    # Ascending: the first same-major match is the lowest version and tag,
    # and the last tag of the best version not above the toolkit is its
    # highest one.
    while read -r entry; do
        ver="${entry%%+*}"
        tag="${entry##*+}"
        tag_num=$((10#${tag#cu}))
        [[ "$(printf '%s\n%s\n' "${ver}" "${torch_ver}" | sort -V | head -n 1)" == "${torch_ver}" ]] || continue
        [[ $((tag_num / 10)) -eq "${tk_major}" ]] || continue
        if [[ -z "${alt_tag}" ]]; then
            best_ver="${ver}"
            alt_tag="${tag}"
        elif [[ "${ver}" != "${best_ver}" ]]; then
            break
        fi
        [[ "${tag_num}" -le "${tk_num}" ]] || continue
        best_tag="${tag}"
    done < <(echo "${entries}" | sort -uV)
    if [[ -n "${best_ver}" ]]; then
        TORCH_RESOLVED_VERSION="${best_ver}"
        TORCH_RESOLVED_TAG="${best_tag:-${alt_tag}}"
    fi
}

install_python_release_deps() {
    local req_file="${CLOUDVIEWER_SOURCE_ROOT}/plugins/core/Standard/qPythonRuntime/requirements-release.txt"
    echo "Installing Python release deps for qPythonRuntime..."
    python -m pip install -r "${req_file}"
}

python_release_deps_required() {
    [[ "${PLUGIN_PYTHON:-ON}" != "OFF" ]] || return 1
    [[ "${BUILD_PYTHON_MODULE:-ON}" != "OFF" ]] || return 1
    [[ "${PLUGIN_PYTHON_COPY_ENV:-OFF}" == "ON" ]] && return 1
    [[ "${PLUGIN_PYTHON_COPY_MINIMAL_ENV:-ON}" != "OFF" ]] || return 1
    return 0
}

install_python_test_deps() {
    # The unified C++ catalog also contains Python contracts, independently of
    # BUILD_PYTORCH_OPS. Keep an existing CUDA installation unchanged.
    python -m pip install -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_test.txt" "$@" || return
    if ! python -c 'import torch' >/dev/null 2>&1; then
        local torch_package="torch==${TORCH_VER}"
        if [[ "$OSTYPE" == "linux-gnu"* ]]; then
            torch_package+="+cpu"
        fi
        python -m pip install "$torch_package" -f "$TORCH_REPO_URL" "$@" || return
    fi
}

install_python_dependencies() {
    echo "Installing Python dependencies"
    options="$(echo "$@" | tr ' ' '|')"
    if [[ "speedup" =~ ^($options)$ ]]; then
        SPEED_CMD=" --default-timeout=10000000 -i https://pypi.tuna.tsinghua.edu.cn/simple/ --extra-index-url https://pypi.org/simple --extra-index-url http://mirrors.aliyun.com/pypi/simple/ --trusted-host pypi.tuna.tsinghua.edu.cn --trusted-host mirrors.aliyun.com"
        echo "Speed up downloading with cmd: " $SPEED_CMD
    else
        SPEED_CMD=""
    fi

    python -m pip install -U pip=="$PIP_VER" $SPEED_CMD
    python -m pip install -U -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt" $SPEED_CMD
    if [[ "with-cuda" =~ ^($options)$ ]]; then
        TF_ARCH_NAME=tensorflow
        TF_ARCH_DISABLE_NAME=tensorflow-cpu
        CUDA_VER=$(cuda_toolkit_version) # e.g.: 117, 118, 121, ...
        resolve_torch_cuda_build "${TORCH_VER}" "${CUDA_VER}"
        if [[ "${TORCH_RESOLVED_VERSION}" != "${TORCH_VER}" ]]; then
            echo "PyTorch ${TORCH_VER} has no CUDA ${CUDA_VER} build; using torch ${TORCH_RESOLVED_VERSION}."
        fi
        TORCH_GLNX="torch==${TORCH_RESOLVED_VERSION}+${TORCH_RESOLVED_TAG}"
    else
        # tensorflow-cpu wheels for macOS arm64 are not available
        if [[ "$OSTYPE" == "darwin"* ]]; then
            TF_ARCH_NAME=tensorflow
            TF_ARCH_DISABLE_NAME=tensorflow
        else
            TF_ARCH_NAME=tensorflow-cpu
            TF_ARCH_DISABLE_NAME=tensorflow
        fi
        TORCH_GLNX="torch==${TORCH_VER}+cpu"
    fi

    python -m pip install -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements.txt" $SPEED_CMD
    if [[ "with-jupyter" =~ ^($options)$ ]]; then
        python -m pip install -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_jupyter_build.txt" $SPEED_CMD
    fi

    echo
    if [ "$BUILD_TENSORFLOW_OPS" == "ON" ]; then
        # TF happily installs both CPU and GPU versions at the same time, so remove the other
        python -m pip uninstall --yes "$TF_ARCH_DISABLE_NAME"
        python -m pip install -U "$TF_ARCH_NAME"=="$TENSORFLOW_VER"  $SPEED_CMD # ML/requirements-tensorflow.txt
    fi
    if [ "$BUILD_PYTORCH_OPS" == "ON" ]; then # ML/requirements-torch.txt
        if [[ "$OSTYPE" == "linux-gnu"* ]]; then
            echo "Installing PyTorch: ${TORCH_GLNX}"
            # Install with retry mechanism for network issues
            MAX_RETRIES=3
            RETRY_DELAY=30
            for ((i=1; i<=MAX_RETRIES; i++)); do
                echo "PyTorch installation attempt $i of $MAX_RETRIES..."
                if python -m pip install -U "${TORCH_GLNX}" -f "$TORCH_REPO_URL" $SPEED_CMD; then
                    echo "PyTorch installation succeeded on attempt $i"
                    break
                else
                    if [ $i -lt $MAX_RETRIES ]; then
                        echo "WARNING: PyTorch installation failed on attempt $i, retrying in ${RETRY_DELAY}s..."
                        sleep $RETRY_DELAY
                        # Clear pip cache before retry to avoid corrupted downloads
                        python -m pip cache purge 2>/dev/null || true
                    else
                        echo "ERROR: Failed to install PyTorch (${TORCH_GLNX}) after $MAX_RETRIES attempts"
                        echo "This is likely a network issue. Please check connectivity and retry."
                        exit 1
                    fi
                fi
            done
            # Verify PyTorch installation matches expected variant (CPU vs CUDA)
            if [[ "${TORCH_GLNX}" == *"+cu"* ]]; then
                echo "Verifying CUDA PyTorch installation..."
                TORCH_CUDA_VER=$(python -c "import torch; print(torch.version.cuda or 'None')" 2>/dev/null || echo "error")
                if [ "$TORCH_CUDA_VER" == "None" ] || [ "$TORCH_CUDA_VER" == "error" ]; then
                    echo "ERROR: Expected CUDA PyTorch but got CPU version or installation failed"
                    echo "Installed torch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'unknown')"
                    echo "This will cause 'undefined symbol' errors when loading cloudViewer_torch_ops.so"
                    exit 1
                fi
                echo "CUDA PyTorch verified: torch $(python -c 'import torch; print(torch.__version__)') with CUDA $TORCH_CUDA_VER"
            fi
            if ! python -m pip install tensorboard $SPEED_CMD; then
                echo "WARNING: tensorboard installation failed, continuing..."
            fi
        elif [[ "$OSTYPE" == "darwin"* ]]; then
            python -m pip install -U torch=="$TORCH_VER" -f "$TORCH_REPO_URL" tensorboard $SPEED_CMD
        else
            echo "unknown OS $OSTYPE"
            exit 1
        fi
    fi
    if [[ "with-unit-test" =~ ^($options)$ ]]; then
        install_python_test_deps -U $SPEED_CMD || return
    fi
    if [ "$BUILD_TENSORFLOW_OPS" == "ON" ] || [ "$BUILD_PYTORCH_OPS" == "ON" ]; then
        python -m pip install -U -c "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt" yapf $SPEED_CMD
        # Fix Protobuf compatibility issue
        # https://stackoverflow.com/a/72493690/1255535
        # https://github.com/protocolbuffers/protobuf/issues/10051
        python -m pip install -U protobuf=="$PROTOBUF_VER" $SPEED_CMD
    fi
    if [[ "purge-cache" =~ ^($options)$ ]]; then
        echo "Purge pip cache"
        python -m pip cache purge 2>/dev/null || true
    fi
}

# Normalize the selected Xcode path without changing toolchains, then print
# the common ccache key inputs. Different image versions need not ship the
# same compiler bytes: keep full digests so a miss can be attributed honestly.
print_ccache_key_inputs() {
    local compiler developer_dir digest metadata tool
    local -a stat_fmt tools sha256
    if [[ "$(uname -s)" == Darwin ]]; then
        developer_dir="${DEVELOPER_DIR:-$(xcode-select -p)}"
        if [[ -d "$developer_dir/Contents/Developer" ]]; then
            developer_dir="$developer_dir/Contents/Developer"
        fi
        developer_dir="$(cd "$developer_dir" && pwd -P)" || return 1
        export DEVELOPER_DIR="$developer_dir"
        stat_fmt=(-L -f 'mtime=%m size=%z')
        sha256=(shasum -a 256)
        tools=(cc c++)
    else
        stat_fmt=(-L -c 'mtime=%Y size=%s')
        sha256=(sha256sum)
        tools=(cc c++)
    fi
    echo "ccache key inputs: $(ccache --version | head -1)"
    echo "  config: $(ccache -k compiler_check) sloppiness=$(ccache -k sloppiness)"
    echo "  os: $(sw_vers -productVersion 2>/dev/null || uname -r) image=${ImageVersion:-unknown}"
    for tool in "${tools[@]}"; do
        if [[ "$(uname -s)" == Darwin ]]; then
            compiler="$(xcrun -f "$tool")" || return 1
        else
            compiler="$(command -v "$tool")" || return 1
        fi
        metadata="$(stat "${stat_fmt[@]}" "$compiler")" || return 1
        digest="$("${sha256[@]}" "$compiler")" || return 1
        echo "  compiler: $compiler $metadata sha256=${digest%% *}"
        "$compiler" --version || return 1
    done
    echo "  env: $(env | grep -E '^(LANG|LC_[A-Z]+|DEVELOPER_DIR|MACOSX_DEPLOYMENT_TARGET)=' | sort | tr '\n' ' ')"
}

build_mac_wheel() {
    echo "Building CloudViewer wheel"
    options="$(echo "$@" | tr ' ' '|')"

    echo "Using cmake: $(command -v cmake)"
    cmake --version

    set +u
    if [[ "$DEVELOPER_BUILD" == "OFF" ]]; then
        echo "Building for a new cloudViewer Release"
    fi
    if [[ -f "${CLOUDVIEWER_ML_ROOT}/set_cloudViewer_ml_root.sh" ]] &&
        [[ "$BUILD_TENSORFLOW_OPS" == "ON" || "$BUILD_PYTORCH_OPS" == "ON" ]]; then
        echo "CloudViewer-ML available at ${CLOUDVIEWER_ML_ROOT}. Bundling CloudViewer-ML in wheel."
        # the build system of the main repo expects a main branch. make sure main exists
        git -C "${CLOUDVIEWER_ML_ROOT}" checkout -b main || true
        BUNDLE_CLOUDVIEWER_ML=ON
        # The packaging import guard loads the bundled ML modules as well.
        python -m pip install -r "${CLOUDVIEWER_ML_ROOT}/requirements.txt" || return
    else
        echo "CloudViewer-ML not available."
        BUNDLE_CLOUDVIEWER_ML=OFF
    fi
    if [[ "with_conda" =~ ^($options)$ ]]; then
        BUILD_WITH_CONDA=ON
        echo "BUILD_WITH_CONDA is on"
    else
        BUILD_WITH_CONDA=OFF
        CONDA_LIB_DIR=""
        echo "BUILD_WITH_CONDA is off"
    fi
    # USE_QT6 is set by the macOS app / wheel workflows and build scripts
    # (.ci/conda_macos*.yml ship Qt6 only); same knob as build_gui_app.
    if [[ -z "${USE_QT6:-}" ]]; then
        USE_QT6=OFF
        echo "USE_QT6 not set, defaulting to OFF (Qt5)"
    else
        echo "USE_QT6 is set to: $USE_QT6"
    fi
    if [[ "build_realsense" =~ ^($options)$ ]]; then
        echo "Realsense enabled in Python wheel."
        BUILD_LIBREALSENSE=ON
    else
        echo "Realsense disabled in Python wheel."
        BUILD_LIBREALSENSE=OFF
    fi
    _ci_apply_aicore_options "$options"
    set -u

    _ci_load_vulkan_build_env || true

    mkdir -p build
    # echo "Clean last build cache if possible."
    pushd build # PWD=ACloudViewer/build
    cmakeOptions=(
        "-DBUILD_SHARED_LIBS=OFF"
        "-DBUILD_UNIT_TESTS=ON"
        "-DDEVELOPER_BUILD=$DEVELOPER_BUILD"
        "-DCMAKE_BUILD_TYPE=Release"
        "-DUSE_QT6=$USE_QT6"
        "-DBUILD_BENCHMARKS=OFF"
        "-DBUILD_AZURE_KINECT=OFF" # not supported on macos
        "-DBUILD_LIBREALSENSE=$BUILD_LIBREALSENSE" # some issues with network locally
        "-DWITH_OPENMP=ON"
        "-DWITH_IPP=OFF" # not supported on macos
        "-DWITH_SIMD=ON"
        "-DUSE_SIMD=ON"
        "-DCVCORELIB_SHARED=ON"
        "-DCVCORELIB_USE_CGAL=ON" # for delaunay triangulation such as facet
        "-DCVCORELIB_USE_QT_CONCURRENT=ON" # for parallel processing
        "-DUSE_VTK_BACKEND=OFF" # VTK algorithms remain enabled; omit VtkEngine
        "-DBUILD_RECONSTRUCTION=ON"
        "-DBUILD_FILAMENT_FROM_SOURCE=ON"
        "-DBUILD_CUDA_MODULE=$BUILD_CUDA_MODULE"
        "-DBUILD_COMMON_CUDA_ARCHS=ON"
        "-DAICore_ENABLED=ON"
        # Metal is the Apple GPU chain: AICore_USE_METAL defaults ON on
        # Apple (cmake/AICoreOptions.cmake, single source). The earlier
        # contract-test aborts were the CVCoreLib __cxa_throw interposer
        # breaking dyld exception unwinding, fixed in 88385910d7 (the
        # interposer is built only outside __APPLE__). Per-task device
        # acceptance is tracked in llama-patches/metal-manifest.yaml.
        "-DAICore_BUILD_TESTS=ON"
        "-DAICore_USE_VULKAN=${AICore_USE_VULKAN}"
        "-DAICore_USE_CUDA=${AICore_USE_CUDA:-OFF}"
        "-DAICore_BUNDLE_CUDA_RUNTIME=${AICore_BUNDLE_CUDA_RUNTIME:-OFF}"
        "-DAICore_CPU_ALL_VARIANTS=${AICore_CPU_ALL_VARIANTS:-ON}"
        "-DBUILD_PYTORCH_OPS=$BUILD_PYTORCH_OPS"
        "-DBUILD_TENSORFLOW_OPS=$BUILD_TENSORFLOW_OPS"
        "-DBUNDLE_CLOUDVIEWER_ML=$BUNDLE_CLOUDVIEWER_ML"
        "-DCONDA_PREFIX=$CONDA_PREFIX"
        "-DCMAKE_PREFIX_PATH=$CONDA_LIB_DIR"
        "-DBUILD_WITH_CONDA=$BUILD_WITH_CONDA"
        "-DCMAKE_INSTALL_PREFIX=$CLOUDVIEWER_INSTALL_DIR"
        )

    echo
    echo Running cmake "${cmakeOptions[@]}" ..
    cmake "${cmakeOptions[@]}" ..
    echo
    echo "Build & install CloudViewer..."
    make pip-package -j"$NPROC"
    echo
    popd                                           # PWD=ACloudViewer
}

# check_ninja_build_graph <source_dir> <cmake options...>
#
# Configures <source_dir>/build_ninja_check with Ninja Multi-Config (the
# Windows CI generator) and the given options, checks the build graph with
# util/check_ninja_graph.py, then deletes the tree. Ninja rejects a link input
# that is missing and produced by no rule before it builds anything, while Make
# never checks it, so the Make build alone cannot catch this. Only configures:
# nothing is compiled. Problems in Windows-only branches still need a Windows
# configure.
check_ninja_build_graph() {
    local source_dir="$1"
    shift
    local graph_dir="${source_dir}/build_ninja_check"
    local status=0

    echo "Checking the Ninja build graph in ${graph_dir}..."
    rm -rf "${graph_dir}"
    # Both configurations: some link paths carry a $<CONFIG:Debug> suffix.
    # Check installation and the registry-derived native CI build closure.
    if ! cmake -S "${source_dir}" -B "${graph_dir}" -G "Ninja Multi-Config" \
            "$@" "-DCMAKE_CONFIGURATION_TYPES=Release;Debug"; then
        echo "Ninja Multi-Config configure failed"
        status=1
    elif ! python "${source_dir}/util/check_ninja_graph.py" "${graph_dir}" \
            --target cpp-tests-ci --target install; then
        status=1
    fi
    rm -rf "${graph_dir}"
    return "${status}"
}

build_gui_app() {

    echo "Building ACloudViewer gui app"
    options="$(echo "$@" | tr ' ' '|')"

    PLUGIN_PYTHON="${PLUGIN_PYTHON:-ON}"
    BUILD_PYTHON_MODULE="${BUILD_PYTHON_MODULE:-ON}"
    PLUGIN_PYTHON_COPY_MINIMAL_ENV="${PLUGIN_PYTHON_COPY_MINIMAL_ENV:-ON}"
    PLUGIN_PYTHON_COPY_ENV="${PLUGIN_PYTHON_COPY_ENV:-OFF}"

    if python_release_deps_required; then
        install_python_release_deps
    else
        echo "Skipping Python release deps (PLUGIN_PYTHON/minimal env disabled)"
    fi
    install_python_test_deps || return
    
    echo "Using cmake: $(command -v cmake)"
    cmake --version

    echo "Now build GUI package..."
    echo
    set +u
    if [[ "$DEVELOPER_BUILD" == "OFF" ]]; then
        echo "Building for a ACloudViewer GUI Release"
    fi
    if [[ "package_installer" =~ ^($options)$ ]]; then
        PACKAGE=ON
        echo "Package installer is on"
    else
        PACKAGE=OFF
        echo "Package installer is off"
    fi
    if [[ "with_gdal" =~ ^($options)$ ]]; then
        WITH_GDAL=ON
        echo "OPTION_USE_GDAL is on"
    else
        WITH_GDAL=OFF
        echo "OPTION_USE_GDAL is off"
    fi
    if [[ "with_pcl_nurbs" =~ ^($options)$ ]]; then
        WITH_PCL_NURBS=ON
        echo "WITH_PCL_NURBS is on"
    else
        WITH_PCL_NURBS=OFF
        echo "WITH_PCL_NURBS is off"
    fi
    if [[ "with_rdb" =~ ^($options)$ ]]; then
        BUILD_RIEGL=ON
        echo "PLUGIN_IO_QRDB is on"
    elif [[ "without_rdb" =~ ^($options)$ ]]; then
        BUILD_RIEGL=OFF
        echo "PLUGIN_IO_QRDB is off"
    else
        # Keep default behavior based on OS if option not specified
        echo "PLUGIN_IO_QRDB uses default: $BUILD_RIEGL (based on OS)"
    fi

    if [[ "with_conda" =~ ^($options)$ ]]; then
        BUILD_WITH_CONDA=ON
        echo "BUILD_WITH_CONDA is on"
    else
        BUILD_WITH_CONDA=OFF
        CONDA_LIB_DIR=""
        echo "BUILD_WITH_CONDA is off"
    fi

    # Check USE_QT6 environment variable (set by build_gui_app.sh or docker)
    if [[ -z "${USE_QT6:-}" ]]; then
        USE_QT6=OFF
        echo "USE_QT6 not set, defaulting to OFF (Qt5)"
    else
        echo "USE_QT6 is set to: $USE_QT6"
    fi
    # qSIBR (SIBR viewers) is not built on macOS in CI: OpenGL-on-Metal is unsupported for that plugin.
    # Override locally: export PLUGIN_STANDARD_QSIBR=ON before calling build_gui_app
    if [[ -n "${PLUGIN_STANDARD_QSIBR:-}" ]]; then
        echo "PLUGIN_STANDARD_QSIBR is set via environment: $PLUGIN_STANDARD_QSIBR"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        PLUGIN_STANDARD_QSIBR=OFF
        echo "PLUGIN_STANDARD_QSIBR is OFF (macOS; set PLUGIN_STANDARD_QSIBR=ON to force)"
    else
        PLUGIN_STANDARD_QSIBR=ON
        echo "PLUGIN_STANDARD_QSIBR is ON"
    fi
    _ci_apply_aicore_options "$options"
    set -u

    _ci_load_vulkan_build_env || true

    echo
    echo "Start building with ACloudViewer GUI..."
    mkdir -p build
    pushd build # PWD=ACloudViewer/build
    cmakeGuiOptions=("-DBUILD_SHARED_LIBS=OFF"
                "-DBUILD_UNIT_TESTS=ON"
                "-DDEVELOPER_BUILD=$DEVELOPER_BUILD"
                "-DCMAKE_BUILD_TYPE=Release"
                "-DUSE_QT6=$USE_QT6"
                "-DBUILD_JUPYTER_EXTENSION=OFF"
                "-DBUILD_LIBREALSENSE=OFF"
                "-DBUILD_AZURE_KINECT=OFF"
                "-DBUILD_PYTORCH_OPS=OFF"
                "-DBUILD_TENSORFLOW_OPS=OFF"
                "-DBUNDLE_CLOUDVIEWER_ML=OFF"
                "-DBUILD_BENCHMARKS=${CI_BUILD_BENCHMARKS:-ON}"
                "-DBUILD_WEBRTC=OFF"
                "-DWITH_OPENMP=ON"
                "-DWITH_IPP=ON"
                "-DWITH_SIMD=ON"
                "-DWITH_PCL_NURBS=$WITH_PCL_NURBS"
                "-DUSE_VTK_BACKEND=ON"
                "-DUSE_SIMD=ON"
                "-DPACKAGE=$PACKAGE"
                "-DBUILD_OPENCV=ON"
                "-DBUILD_RECONSTRUCTION=ON"
                "-DBUILD_CUDA_MODULE=$BUILD_CUDA_MODULE"
                "-DBUILD_COMMON_CUDA_ARCHS=ON"
                "-DCVCORELIB_USE_CGAL=ON"
                "-DCVCORELIB_SHARED=ON"
                "-DCVCORELIB_USE_QT_CONCURRENT=ON"
                "-DOPTION_USE_GDAL=$WITH_GDAL"
                "-DOPTION_USE_DXF_LIB=ON"
                "-DPLUGIN_IO_QDRACO=ON"
                "-DPLUGIN_IO_QLAS=ON"
                "-DPLUGIN_IO_QADDITIONAL=ON"
                "-DPLUGIN_IO_QCORE=ON"
                "-DPLUGIN_IO_QCSV_MATRIX=ON"
                "-DPLUGIN_IO_QE57=ON"
                "-DPLUGIN_IO_QMESH=ON"
                "-DPLUGIN_IO_QPDAL=OFF"
                "-DPLUGIN_IO_QPHOTOSCAN=ON"
                "-DPLUGIN_IO_QRDB=$BUILD_RIEGL"
                "-DPLUGIN_IO_QRDB_FETCH_DEPENDENCY=$BUILD_RIEGL"
                "-DPLUGIN_IO_QFBX=OFF"
                "-DPLUGIN_IO_QSTEP=OFF"
                "-DPLUGIN_STANDARD_QCORK=ON"
                "-DPLUGIN_STANDARD_QJSONRPC=ON"
                "-DPLUGIN_STANDARD_QCLOUDLAYERS=ON"
                "-DPLUGIN_STANDARD_MASONRY_QAUTO_SEG=ON"
                "-DPLUGIN_STANDARD_MASONRY_QMANUAL_SEG=ON"
                "-DPLUGIN_STANDARD_QBROOM=ON"
                "-DPLUGIN_STANDARD_QANIMATION=ON"
                "-DQANIMATION_WITH_FFMPEG_SUPPORT=ON"
                "-DPLUGIN_STANDARD_QCANUPO=ON"
                "-DPLUGIN_STANDARD_QCOLORIMETRIC_SEGMENTER=ON"
                "-DPLUGIN_STANDARD_QCOMPASS=ON"
                "-DPLUGIN_STANDARD_QCSF=ON"
                "-DPLUGIN_STANDARD_QFACETS=ON"
                "-DPLUGIN_STANDARD_QHOUGH_NORMALS=ON"
                "-DPLUGIN_STANDARD_QM3C2=ON"
                "-DPLUGIN_STANDARD_QMPLANE=ON"
                "-DPLUGIN_STANDARD_QPCL=ON"
                "-DPLUGIN_STANDARD_QPCV=ON"
                "-DPLUGIN_STANDARD_QPOISSON_RECON=ON"
                "-DPLUGIN_STANDARD_QRANSAC_SD=ON"
                "-DPLUGIN_STANDARD_QSRA=ON"
                "-DPLUGIN_STANDARD_3DMASC=ON"
                "-DPLUGIN_STANDARD_QTREEISO=ON"
                "-DPLUGIN_STANDARD_QVOXFALL=ON"
                "-DPLUGIN_STANDARD_G3POINT=ON"
                "-DPLUGIN_STANDARD_QSIBR=$PLUGIN_STANDARD_QSIBR"
                "-DAICore_ENABLED=ON"
                # Same Metal-chain rationale as build_mac_wheel above.
                "-DAICore_BUILD_TESTS=ON"
                "-DAICore_USE_VULKAN=${AICore_USE_VULKAN}"
                "-DAICore_USE_CUDA=${AICore_USE_CUDA:-OFF}"
                "-DAICore_BUNDLE_CUDA_RUNTIME=${AICore_BUNDLE_CUDA_RUNTIME:-OFF}"
                "-DAICore_CPU_ALL_VARIANTS=${AICore_CPU_ALL_VARIANTS:-ON}"
                "-DPLUGIN_STANDARD_QDA3=ON"
                "-DPLUGIN_STANDARD_QDEEPLSD=ON"
                "-DPLUGIN_STANDARD_QFACEDETECT=ON"
                "-DPLUGIN_STANDARD_QFREESPLATTER=ON"
                "-DPLUGIN_STANDARD_QLIGHTGLUE=ON"
                "-DPLUGIN_STANDARD_QRFDETR=ON"
                "-DPLUGIN_STANDARD_QRMBG=ON"
                "-DPLUGIN_STANDARD_QYOLO=ON"
                "-DPLUGIN_STANDARD_QSAM3=ON"
                "-DPLUGIN_STANDARD_QSAM3D=ON"
                "-DPLUGIN_STANDARD_QTRELLIS=ON"
                "-DPLUGIN_STANDARD_QGKD=ON"
                "-DPLUGIN_STANDARD_QOCR=ON"
                "-DPLUGIN_STANDARD_QRAM=ON"
                "-DPLUGIN_STANDARD_QRELATEANYTHING=ON"
                "-DPLUGIN_STANDARD_QLINGBOTMAP=ON"
                "-DPLUGIN_STANDARD_QANYLABELING=ON"
                "-DBUILD_SPIRULA=ON"
                "-DPLUGIN_STANDARD_QSPIRULA=ON"
                "-DPLUGIN_STANDARD_QMULTIVIEWRECON=ON"
                "-DPLUGIN_STANDARD_QOPENPCDET=ON"
                "-DPLUGIN_STANDARD_QINSTANTMESH=ON"
                "-DPLUGIN_STANDARD_QVLXSEEK=ON"
                "-DPLUGIN_STANDARD_QWEVISONE=ON"
                "-DPLUGIN_STANDARD_QQUERYSPLAT=ON"
                "-DPLUGIN_PYTHON=ON"
                "-DBUILD_PYTHON_MODULE=ON"
                "-DCONDA_PREFIX=$CONDA_PREFIX"
                "-DCMAKE_PREFIX_PATH=$CONDA_LIB_DIR"
                "-DBUILD_WITH_CONDA=$BUILD_WITH_CONDA"
                "-DCMAKE_INSTALL_PREFIX=$CLOUDVIEWER_INSTALL_DIR"
    )
    
    set -x # Echo commands on
    if [[ "ninja_graph_check" =~ ^($options)$ ]]; then
        check_ninja_build_graph "$(cd .. && pwd)" "${cmakeGuiOptions[@]}"
    fi
    echo
    echo Running cmake "${cmakeGuiOptions[@]}" ..
    cmake "${cmakeGuiOptions[@]}" ..
    echo
    set +x # Echo commands off

    echo "Build & install ACloudViewer..."
    make -j"$NPROC"
    make install -j"$NPROC"
    ls -hal $CLOUDVIEWER_INSTALL_DIR
    echo
    popd                                           # PWD=ACloudViewer
}

build_pip_package() {
    echo "Building CloudViewer wheel"
    options="$(echo "$@" | tr ' ' '|')"

    if [[ "$OSTYPE" == "darwin"* ]]; then
        BUILD_FILAMENT_FROM_SOURCE=ON
    else
        BUILD_FILAMENT_FROM_SOURCE=OFF
    fi

    set +u
    if [[ -f "${CLOUDVIEWER_ML_ROOT}/set_cloudViewer_ml_root.sh" ]] &&
        [[ "$BUILD_TENSORFLOW_OPS" == "ON" || "$BUILD_PYTORCH_OPS" == "ON" ]]; then
        echo "CloudViewer-ML available at ${CLOUDVIEWER_ML_ROOT}. Bundling CloudViewer-ML in wheel."
        # the build system of the main repo expects a main branch. make sure main exists
        git -C "${CLOUDVIEWER_ML_ROOT}" checkout -b main || true
        BUNDLE_CLOUDVIEWER_ML=ON
        # The packaging import guard loads the bundled ML modules as well.
        python -m pip install -r "${CLOUDVIEWER_ML_ROOT}/requirements.txt" || return
    else
        echo "CloudViewer-ML not available."
        BUNDLE_CLOUDVIEWER_ML=OFF
    fi
    if [[ "$DEVELOPER_BUILD" == "OFF" ]]; then
        echo "Building for a new CloudViewer release"
    fi
    if [[ "build_azure_kinect" =~ ^($options)$ ]]; then
        echo "Azure Kinect enabled in Python wheel."
        BUILD_AZURE_KINECT=ON
    else
        echo "Azure Kinect disabled in Python wheel."
        BUILD_AZURE_KINECT=OFF
    fi
    if [[ "build_realsense" =~ ^($options)$ ]]; then
        echo "Realsense enabled in Python wheel."
        BUILD_LIBREALSENSE=ON
    else
        echo "Realsense disabled in Python wheel."
        BUILD_LIBREALSENSE=OFF
    fi
    if [[ "build_jupyter" =~ ^($options)$ ]]; then
        echo "Building Jupyter extension in Python wheel."
        BUILD_JUPYTER_EXTENSION=ON
    else
        echo "Jupyter extension disabled in Python wheel."
        BUILD_JUPYTER_EXTENSION=OFF
    fi
    if [[ "with_conda" =~ ^($options)$ ]]; then
        BUILD_WITH_CONDA=ON
        echo "BUILD_WITH_CONDA is on"
    else
        BUILD_WITH_CONDA=OFF
        CONDA_LIB_DIR=""
        echo "BUILD_WITH_CONDA is off"
    fi

    # Check USE_QT6 environment variable
    if [[ -z "${USE_QT6:-}" ]]; then
        USE_QT6=OFF
        echo "USE_QT6 not set, defaulting to OFF (Qt5)"
    else
        echo "USE_QT6 is set to: $USE_QT6"
    fi
    _ci_apply_aicore_options "$options"
    set -u

    # A CUDA wheel records the torch of its CUDA pass (_build_config.py is
    # copied from that build) and ships the CPU pass ops as the GPU-less
    # fallback (make_python_package.cmake), and cloudViewer.ml.torch checks
    # the installed torch against the recorded version whichever ops it
    # loads. Both passes must therefore be built with the same torch
    # version: when the toolkit has no build of the pinned one, build the CPU
    # pass with the CPU build of the version the CUDA pass resolves to.
    local cpu_pass_torch_ver="${TORCH_VER}" cuda_ver
    if [[ "$BUILD_CUDA_MODULE" == "ON" && "$BUILD_PYTORCH_OPS" == "ON" && \
          "$OSTYPE" == "linux-gnu"* ]]; then
        cuda_ver="$(cuda_toolkit_version)"
        resolve_torch_cuda_build "${TORCH_VER}" "${cuda_ver}"
        if [[ "${TORCH_RESOLVED_VERSION}" != "${TORCH_VER}" ]]; then
            echo "PyTorch ${TORCH_VER} has no CUDA ${cuda_ver} build; building the CPU pass with torch ${TORCH_RESOLVED_VERSION}+cpu as well."
            python -m pip install -U "torch==${TORCH_RESOLVED_VERSION}+cpu" -f "$TORCH_REPO_URL"
            cpu_pass_torch_ver="${TORCH_RESOLVED_VERSION}"
        fi
    fi

    echo
    echo Building with CPU only...
    mkdir -p build
    pushd build # PWD=ACloudViewer/build
    cmakeOptions=("-DBUILD_SHARED_LIBS=OFF"
        "-DDEVELOPER_BUILD=$DEVELOPER_BUILD"
        "-DCMAKE_BUILD_TYPE=Release"
        "-DBUILD_AZURE_KINECT=$BUILD_AZURE_KINECT"
        "-DBUILD_LIBREALSENSE=$BUILD_LIBREALSENSE"
        "-DBUILD_UNIT_TESTS=ON"
        "-DBUILD_BENCHMARKS=OFF"
        "-DUSE_SIMD=ON"
        "-DUSE_QT6=$USE_QT6"
        "-DWITH_SIMD=ON"
        "-DWITH_OPENMP=ON"
        "-DWITH_IPP=ON"
        "-DCVCORELIB_SHARED=ON"
        "-DCVCORELIB_USE_CGAL=ON" # for delaunay triangulation such as facet
        "-DCVCORELIB_USE_QT_CONCURRENT=ON" # for parallel processing
        "-DUSE_VTK_BACKEND=OFF" # VTK algorithms remain enabled; omit VtkEngine
        "-DBUILD_RECONSTRUCTION=ON"
        "-DAICore_ENABLED=ON"
        # Metal is the Apple GPU chain: AICore_USE_METAL defaults ON on
        # Apple (cmake/AICoreOptions.cmake, single source). The earlier
        # contract-test aborts were the CVCoreLib __cxa_throw interposer
        # breaking dyld exception unwinding, fixed in 88385910d7 (the
        # interposer is built only outside __APPLE__). Per-task device
        # acceptance is tracked in llama-patches/metal-manifest.yaml.
        "-DAICore_BUILD_TESTS=ON"
        "-DAICore_USE_VULKAN=${AICore_USE_VULKAN}"
        "-DAICore_USE_CUDA=${AICore_USE_CUDA:-OFF}"
        "-DAICore_BUNDLE_CUDA_RUNTIME=${AICore_BUNDLE_CUDA_RUNTIME:-OFF}"
        "-DAICore_CPU_ALL_VARIANTS=${AICore_CPU_ALL_VARIANTS:-ON}"
        "-DBUILD_PYTORCH_OPS=$BUILD_PYTORCH_OPS"
        "-DBUILD_TENSORFLOW_OPS=$BUILD_TENSORFLOW_OPS"
        "-DBUNDLE_CLOUDVIEWER_ML=$BUNDLE_CLOUDVIEWER_ML"
        "-DBUILD_JUPYTER_EXTENSION=$BUILD_JUPYTER_EXTENSION"
        "-DBUILD_FILAMENT_FROM_SOURCE=$BUILD_FILAMENT_FROM_SOURCE"
        "-DCONDA_PREFIX=$CONDA_PREFIX"
        "-DCMAKE_PREFIX_PATH=$CONDA_LIB_DIR"
        "-DBUILD_WITH_CONDA=$BUILD_WITH_CONDA"
        "-DCMAKE_INSTALL_PREFIX=$CLOUDVIEWER_INSTALL_DIR"
    )
    _ci_load_vulkan_build_env || true
    set -x # Echo commands on
    cmake -DBUILD_CUDA_MODULE=OFF "${cmakeOptions[@]}" ..
    set +x # Echo commands off
    echo

    echo "Packaging CloudViewer CPU pip package..."
    time make VERBOSE=1 -j"$NPROC" pip-package
    if command -v ccache >/dev/null 2>&1; then
        ccache --show-stats
    fi
    echo "Finish make pip-package for cpu"
    # Fail loudly if the CPU pass did not produce a wheel. Without the CPU
    # wheel, the later CUDA wheel cannot bundle the cloudViewer/cpu fallback
    # bindings and imports fail on GPU-less machines (the two-pass scheme
    # reuses the CPU pass artifacts; see make_python_package.cmake).
    _cpu_wheels=(lib/python_package/pip_package/cloudviewer*.whl)
    if [ ! -f "${_cpu_wheels[0]}" ]; then
        echo "ERROR: 'make pip-package' produced no wheel (expected" \
             "lib/python_package/pip_package/cloudviewer*.whl)." >&2
        echo "Inspect the make output above for the root cause (compile error or" \
             "third-party download failure)." >&2
        exit 1
    fi
    mv -v "${_cpu_wheels[@]}" . # save CPU wheel

    if [ "$BUILD_CUDA_MODULE" == "ON" ]; then
        echo
        echo Installing CUDA versions of TensorFlow and PyTorch...
        install_python_dependencies with-cuda purge-cache
        
        # Double-check CUDA PyTorch is ready before proceeding with CUDA build
        if [ "$BUILD_PYTORCH_OPS" == "ON" ]; then
            echo "Final verification of CUDA PyTorch before CUDA build..."
            if ! python -c "import torch; assert torch.version.cuda, 'No CUDA support'" 2>/dev/null; then
                echo "ERROR: CUDA PyTorch verification failed. Cannot proceed with CUDA build."
                exit 1
            fi
            if [[ "${TORCH_RESOLVED_VERSION}" != "${cpu_pass_torch_ver}" ]]; then
                echo "ERROR: the CPU pass was built with PyTorch ${cpu_pass_torch_ver} but the CUDA pass resolved ${TORCH_RESOLVED_VERSION}; the wheel would mix two libtorch ABIs."
                exit 1
            fi
        fi
        
        echo
        echo Building with CUDA...
        rebuild_list=(bin lib/Release/*.a lib/_build_config.py* lib/ml)
        echo
        echo Removing CPU compiled files / folders: "${rebuild_list[@]}"
        rm -r "${rebuild_list[@]}" || true
        set -x # Echo commands on
        cmake --version
        cmake   -DBUILD_CUDA_MODULE=ON \
                -DBUILD_COMMON_CUDA_ARCHS=ON \
                "${cmakeOptions[@]}" ..
        set +x # Echo commands off
    fi
    echo

    echo "Packaging CloudViewer full pip package..."
    time make VERBOSE=1 -j"$NPROC" pip-package
    echo "Finish make CloudViewer full pip package"
    # The CUDA wheel must contain cloudViewer/cpu/pybind*.so (runtime fallback
    # for GPU-less machines); make_python_package.cmake enforces the staging
    # side. Restoring the CPU wheel keeps both variants in pip_package.
    _saved_wheels=(cloudviewer*.whl)
    if [ -f "${_saved_wheels[0]}" ]; then
        mv -v "${_saved_wheels[@]}" lib/python_package/pip_package/ # restore CPU wheel
    else
        echo "WARNING: no CPU wheel was saved to restore into pip_package." >&2
    fi
    popd                                           # PWD=ACloudViewer
}

# Run a Python snippet from a quoted heredoc. The common leading indentation
# is stripped, so the body can be indented like the surrounding shell code,
# and the shell never expands anything inside it.
# Usage: run_python [python options] <<'PY' ... PY
run_python() {
    python "$@" -c 'import sys, textwrap; exec(compile(textwrap.dedent(sys.stdin.read()), "<stdin>", "exec"))'
}

# Test wheel in blank virtual environment
# Usage: test_wheel wheel_path
test_wheel() {
    wheel_path="$1"
    python -m venv cloudViewer_test.venv
    # shellcheck disable=SC1091
    source cloudViewer_test.venv/bin/activate
    python -m pip install -U pip=="$PIP_VER"
    python -m pip install -U -c "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt" wheel setuptools
    echo -n "Using python: $(command -v python)"
    python --version
    echo -n "Using pip: "
    python -m pip --version
    echo "Installing CloudViewer wheel $wheel_path in virtual environment..."
    # Uninstall cloudViewer if already installed to ensure clean installation
    if python -c "import cloudViewer" 2>/dev/null; then
        echo "cloudViewer is already installed, uninstalling first..."
        python -m pip uninstall --yes cloudviewer cloudviewer-cpu 2>/dev/null || true
    fi
    python -m pip install "$wheel_path"
    run_python -X faulthandler -W default <<'PY'
    import cloudViewer
    print('Installed:', cloudViewer)
    print('BUILD_CUDA_MODULE: ', cloudViewer._build_config['BUILD_CUDA_MODULE'])
PY
    run_python -X faulthandler -W default <<'PY'
    import cloudViewer
    print('CUDA available: ', cloudViewer.core.cuda.is_available())
PY
    run_python -X faulthandler -W default <<'PY'
    import sys, cloudViewer as cv
    enabled = cv._build_config.get('AICore_ENABLED', False)
    devices = cv.aicore.devices() if enabled else []
    ids = {d['id'] for d in devices}
    cpu_available = cv.aicore.is_device_available('cpu') if enabled else False
    if enabled and 'cpu' not in ids and sys.platform == 'darwin':
        import ctypes
        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        for index in range(dyld._dyld_image_count()):
            name = dyld._dyld_get_image_name(index).decode()
            if any(part in name for part in ('libggml', 'libAICore', 'pybind')):
                print('Loaded AICore runtime image:', name, flush=True)
    assert not enabled or (cpu_available and 'cpu' in ids and 'blas' not in ids), (
        f'AICore device contract failed: enabled={enabled}, '
        f'cpu_available={cpu_available}, devices={devices}')
    assert not enabled or (callable(cv.aicore.prepare_examples) and callable(cv.aicore.run_examples))
    print('AICore devices:', devices)
PY
    run_python -W default <<'PY'
    import pathlib, cloudViewer as cv
    root = pathlib.Path(cv.__file__).resolve().parent / 'lib'
    bc = cv._build_config
    for name, flag in [('Vulkan', 'AICore_VULKAN_ENABLED'),
                       ('Metal', 'AICore_METAL_ENABLED'),
                       ('CUDA', 'AICore_CUDA_ENABLED')]:
        enabled = bc.get(flag, False)
        modules = list(root.glob(f'*ggml-{name.lower()}*'))
        if enabled:
            assert modules, f'ggml {name} module missing from {root}'
        print(f'  {name}: enabled={enabled}, modules={modules}')
PY
    # python -W default -c "import cloudViewer; cloudViewer.reconstruction.gui.run_graphical_gui()"
    # cloudViewer example reconstruction/gui
    echo

    echo
    HAVE_PYTORCH_OPS=OFF
    HAVE_TENSORFLOW_OPS=OFF

    if python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_PYTORCH_OPS'])"; then
        HAVE_PYTORCH_OPS=ON
    fi
    if python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_TENSORFLOW_OPS'])"; then
        HAVE_TENSORFLOW_OPS=ON
    fi

    if [ "$HAVE_PYTORCH_OPS" == "ON" ]; then
        # The ops were built against the torch that install_python_dependencies
        # resolved for the build toolkit; on CUDA 13.x that is newer than the
        # TORCH_VER pinned in the ML requirements, and cloudViewer.ml.torch
        # refuses to load. The wheel records the version it needs
        # (_build_config["Pytorch_VERSION"]): test with exactly that CPU build
        # and let pip pick the torchvision that requires it.
        local torch_reqs="${CLOUDVIEWER_ML_ROOT}/requirements-torch.txt"
        local built_torch_ver
        # cloudViewer/__init__.py prints import-time banners ("Using external
        # CloudViewer-ML in ...") to stdout, so keep only the version on the
        # last line and drop anything that is not a plain dotted version: it
        # must never reach the sed expression below.
        built_torch_ver=$(python -c "import cloudViewer; print(cloudViewer._build_config['Pytorch_VERSION'].partition('+')[0])" 2>/dev/null | tail -n1 || true)
        [[ "${built_torch_ver}" =~ ^[0-9]+([.][0-9]+)*$ ]] || built_torch_ver=""
        if [[ -n "${built_torch_ver}" && "${built_torch_ver}" != "${TORCH_VER}" ]]; then
            echo "Wheel was built with PyTorch ${built_torch_ver}; testing with its CPU build instead of the pinned ${TORCH_VER}."
            torch_reqs="$(mktemp "${RUNNER_TEMP:-/tmp}/requirements-torch.XXXXXX")"
            sed -E -e "s/^torch==[0-9.]+/torch==${built_torch_ver}/" \
                   -e "s/^torchvision==[0-9.]+(\+[A-Za-z0-9.]+)?/torchvision/" \
                "${CLOUDVIEWER_ML_ROOT}/requirements-torch.txt" > "${torch_reqs}"
        fi
        python -m pip install -r "${torch_reqs}"
        # fix issues of invalid pixel size; error code 0x17
        if [[ "$OSTYPE" == "darwin"* ]]; then
            MATPLOT_LIB_TARGET_VERSION="3.9.4"
            if pip install "matplotlib==$MATPLOT_LIB_TARGET_VERSION" &>/dev/null; then
                echo "Successfully installed matplotlib version $MATPLOT_LIB_TARGET_VERSION"
            else
                echo "Ignore matplotlib re-installation: $MATPLOT_LIB_TARGET_VERSION"
            fi
        fi
        python  -W default -c \
            "import cloudViewer.ml.torch; print('PyTorch Ops library loaded:', cloudViewer.ml.torch._loaded)"
    fi
    if [ "$HAVE_TENSORFLOW_OPS" == "ON" ]; then
        python -m pip install -r "$CLOUDVIEWER_ML_ROOT/requirements-tensorflow.txt"
        python  -W default -c \
            "import cloudViewer.ml.tf.ops; print('TensorFlow Ops library loaded:', cloudViewer.ml.tf.ops)"
    fi
    
    echo
    if [ "$HAVE_TENSORFLOW_OPS" == "ON" ] && [ "$HAVE_PYTORCH_OPS" == "ON" ]; then
        echo "Importing TensorFlow and torch in the reversed order"
        python -W default -c "import tensorflow as tf; import torch; import cloudViewer.ml.torch as o3d"
        echo "Importing TensorFlow and torch in the normal order"
        python -W default -c "import cloudViewer.ml.torch as o3d; import tensorflow as tf; import torch"
    fi
    deactivate cloudViewer_test.venv # argument prevents unbound variable error
}

# Run in virtual environment
# Note: This function expects cloudViewer_test.venv to exist (created by test_wheel)
# or creates a new one if it doesn't exist.
# Usage: run_python_tests [wheel_path]
run_python_tests() {
    wheel_path="${1:-}"
    # Create venv if it doesn't exist
    if [ ! -d "cloudViewer_test.venv" ]; then
        echo "Creating virtual environment cloudViewer_test.venv..."
        python -m venv cloudViewer_test.venv
    fi
    
    # shellcheck disable=SC1091
    source cloudViewer_test.venv/bin/activate
    
    # Install test requirements
    python -m pip install -U pip
    python -m pip install -U -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_test.txt"
    
    # Install cloudViewer from wheel if provided
    if [ -n "$wheel_path" ]; then
        # Uninstall cloudViewer if already installed to ensure clean installation
        if python -c "import cloudViewer" 2>/dev/null; then
            echo "cloudViewer is already installed, uninstalling first..."
            python -m pip uninstall --yes cloudviewer cloudviewer-cpu 2>/dev/null || true
        fi
        python -m pip install "$wheel_path"
    elif ! python -c "import cloudViewer" 2>/dev/null; then
        echo "Warning: cloudViewer not installed and no wheel_path provided. Tests may fail."
    fi
    
    echo "Add --randomly-seed=SEED to the test command to reproduce test order."
    pytest_args=("${CLOUDVIEWER_SOURCE_ROOT}/python/test/")
    
    # Check if ML ops should be tested by checking build configuration
    # This checks the actual installed cloudViewer package, not environment variables
    HAVE_PYTORCH_OPS=OFF
    HAVE_TENSORFLOW_OPS=OFF
    if python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_PYTORCH_OPS'])"; then
        HAVE_PYTORCH_OPS=ON
    fi
    if python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_TENSORFLOW_OPS'])"; then
        HAVE_TENSORFLOW_OPS=ON
    fi
    
    if [ "$HAVE_PYTORCH_OPS" == "OFF" ] && [ "$HAVE_TENSORFLOW_OPS" == "OFF" ]; then
        echo "ML Ops not built, skipping ml_ops tests"
        pytest_args+=(--ignore "${CLOUDVIEWER_SOURCE_ROOT}/python/test/ml_ops/")
    else
        echo "ML Ops built (PyTorch: $HAVE_PYTORCH_OPS, TensorFlow: $HAVE_TENSORFLOW_OPS), including ml_ops tests"
    fi
    
    # Run pytest with verbose output
    echo "======================================================================"
    echo "Running Python Unit Tests"
    echo "======================================================================"
    # Fixed seed: identical order on every run, so a failing test can be
    # reproduced locally with the same command (matches the windows.yml
    # --randomly-seed=42). Without it a crash mid-suite leaves only the
    # random-order progress dots in the log.
    python -m pytest -v --randomly-seed=42 "${pytest_args[@]}"
    pytest_result=$?
    
    echo ""
    if [ $pytest_result -eq 0 ]; then
        echo "======================================================================"
        echo "Python Unit Tests: PASSED"
        echo "======================================================================"
    else
        echo "======================================================================"
        echo "Python Unit Tests: FAILED (exit code: $pytest_result)"
        echo "======================================================================"
    fi
    
    # Deactivate venv (doesn't take arguments)
    deactivate || true
    
    # Optionally cleanup venv (commented out to allow reuse)
    # rm -rf cloudViewer_test.venv
    
    return $pytest_result
}

# CMake owns the configured C++ catalog, build closure and execution policy.
run_cpp_unit_tests() {
    local build_dir="${1:-${CLOUDVIEWER_SOURCE_ROOT}/build}"
    if [[ $# -eq 0 && -f CMakeCache.txt ]]; then
        build_dir=.
    fi
    local gtest_filter="${GTEST_FILTER-*}"
    if [[ "${LOW_MEM_USAGE-}" == "ON" ]]; then
        gtest_filter="-*Reduce*Sum*"
    fi
    GTEST_FILTER="$gtest_filter" GTEST_SHUFFLE="${GTEST_SHUFFLE:-1}" \
        cmake -DBUILD_DIR="$build_dir" -DCONFIG=Release -DPROFILE="${2:-ci}" \
        -P "${CLOUDVIEWER_SOURCE_ROOT}/tests/Run.cmake"
}

# Run all tests (C++ and Python)
# Usage: run_all_tests
# Should be run from the build directory
run_all_tests() {
    echo "======================================================================"
    echo "Running All Tests (C++ and Python)"
    echo "======================================================================"
    echo ""
    
    local cpp_result=0
    local python_result=0
    
    # Run C++ tests if BUILD_UNIT_TESTS is ON
    run_cpp_unit_tests
    cpp_result=$?
    
    # Run Python tests if venv exists or can be created
    if [ -d "cloudViewer_test.venv" ] || command -v python3 &>/dev/null; then
        run_python_tests
        python_result=$?
    else
        echo "Skipping Python tests: Python environment not available"
        echo ""
    fi
    
    # Summary
    echo ""
    echo "======================================================================"
    echo "Test Summary"
    echo "======================================================================"
    echo "C++ Tests:    $([ $cpp_result -eq 0 ] && echo 'PASSED' || echo 'FAILED')"
    echo "Python Tests: $([ $python_result -eq 0 ] && echo 'PASSED' || echo 'FAILED')"
    echo "======================================================================"
    
    # Return non-zero if any test failed
    if [ $cpp_result -ne 0 ] || [ $python_result -ne 0 ]; then
        return 1
    fi
    return 0
}

# Install dependencies needed for building documentation
# Usage: install_docs_dependencies "${CLOUDVIEWER_ML_ROOT}"
install_docs_dependencies() {
    echo
    echo Install ubuntu dependencies from $(pwd)
    util/install_deps_ubuntu.sh assume-yes
    $SUDO apt-get install --yes \
        libxml2-dev libxslt-dev \
        python3-dev python-is-python3 python3-pip \
        doxygen \
        texlive \
        texlive-latex-extra \
        ghostscript \
        pandoc \
        ccache
    echo
    echo Install Python dependencies for building docs
    command -v python
    python -V
    python -m pip install -U -q "pip==$PIP_VER"
    # CMake must be >= 3.24 (see the root CMakeLists.txt). Testing that a
    # `cmake` binary EXISTS is not enough: Ubuntu 22.04 ships 3.22.1, so this
    # check passed, pip never installed a newer one, and every configure step
    # failed with "CMake 3.24 or higher is required". The Python module was
    # therefore never built, which silently removed the whole Python API from
    # the published documentation -- PyAPIDocsBuilder enumerates modules by
    # importing them, so no module means no python_api/ tree and 404s on the
    # live site. Compare versions, do not test existence.
    cmake_ok() {
        local v major minor
        v=$(cmake --version 2>/dev/null | head -1 | sed 's/.*version //')
        [ -n "$v" ] || return 1
        major=${v%%.*}
        minor=$(echo "$v" | cut -d. -f2)
        # CMake 4 removes compatibility with cmake_minimum_required(<3.5),
        # which this tree still uses in vendored projects, so accept 3.x only.
        [ "$major" -eq 3 ] && [ "$minor" -ge 24 ]
    }
    if ! cmake_ok; then
        echo "cmake $(cmake --version 2>/dev/null | head -1 | sed 's/.*version //' || echo '(missing)') is below 3.24; installing a 3.x release via pip"
        python -m pip install -U -q 'cmake>=3.24,<4'
        hash -r
    fi
    cmake --version

    $SUDO apt remove python3-blinker -y
    pip install --ignore-installed -U blinker
    python -m pip install -U -q -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt"
    if [[ -d "$1" ]]; then
        CLOUDVIEWER_ML_ROOT="$1"
        echo Installing CloudViewer-ML dependencies from "${CLOUDVIEWER_ML_ROOT}"
        python -m pip install -r "${CLOUDVIEWER_ML_ROOT}/requirements.txt" \
            -r "${CLOUDVIEWER_ML_ROOT}/requirements-torch.txt"
    else
        echo CLOUDVIEWER_ML_ROOT="${1:-not specified}" - Skipping ML dependencies.
    fi
    echo
    python -m pip install -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements.txt" \
        -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_jupyter_build.txt" \
        -r "${CLOUDVIEWER_SOURCE_ROOT}/docs/requirements.txt"
}

# Build documentation
# Usage: build_docs $DEVELOPER_BUILD
build_docs() {
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📚 ACloudViewer Documentation Build"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "Using cmake: $(command -v cmake)"
    cmake --version
    echo "NPROC=$NPROC"
    echo ""
    
    set +u
    DEVELOPER_BUILD="$1"
    set -u
    if [[ "$DEVELOPER_BUILD" != "OFF" ]]; then
        DEVELOPER_BUILD=ON
        DOC_ARGS=""
        echo "📝 Developer build mode"
    else
        DOC_ARGS="--is_release"
        echo "🚀 Release build mode"
        echo ""
        echo "Building ACloudViewer with ENABLE_HEADLESS_RENDERING=ON for Jupyter notebooks"
        echo ""
    fi
    echo ""
    
    # Base cmake options
    cmakeOptions=("-DBUILD_SHARED_LIBS=OFF"
        "-DDEVELOPER_BUILD=$DEVELOPER_BUILD"
        "-DCMAKE_BUILD_TYPE=Release"
        "-DCMAKE_INSTALL_LIBDIR=lib"
        "-DWITH_OPENMP=ON"
        "-DBUILD_AZURE_KINECT=OFF"
        "-DBUILD_LIBREALSENSE=OFF"
        "-DBUILD_TENSORFLOW_OPS=OFF"
        "-DBUILD_PYTORCH_OPS=ON"
        "-DBUILD_EXAMPLES=OFF"
        "-DBUILD_DOCUMENTATION=ON"
        "-DBUILD_PYTHON_MODULE=ON"
        "-DUSE_VTK_BACKEND=OFF" # no need vtk for documentation
        "-DBUILD_JUPYTER_EXTENSION=OFF"
        "-DBUILD_UNIT_TESTS=OFF"
        "-DBUILD_BENCHMARKS=OFF"
        "-DCVCORELIB_SHARED=ON"
        "-DBUILD_FILAMENT_FROM_SOURCE=OFF"
        "-DBUILD_RECONSTRUCTION=OFF"
    )
    
    # Add CMAKE_PREFIX_PATH if QT_DIR is set
    if [ -n "${QT_DIR:-}" ]; then
        cmakeOptions+=("-DCMAKE_PREFIX_PATH:PATH=${QT_DIR}/lib/cmake")
    fi
    
    # First build: Headless rendering for Jupyter notebooks execution
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🔨 Build 1/2: Headless Rendering (for Jupyter notebooks)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    mkdir -p build
    cd build
    
    set -x
    # Both steps must abort the build on failure. Without the checks, a CMake
    # that is too old prints "CMake 3.24 or higher is required", falls through
    # to `make: *** No rule to make target 'python-package'`, and the function
    # still prints "✅ Headless build complete". Downstream then silently
    # produces docs with no Python API.
    if ! cmake "${cmakeOptions[@]}" \
        -DENABLE_HEADLESS_RENDERING=ON \
        -DBUNDLE_CLOUDVIEWER_ML=OFF \
        -DBUILD_GUI=OFF \
        -DBUILD_WEBRTC=OFF \
        ..; then
        set +x
        echo "❌ CMake configure failed (CMake $(cmake --version | head -1 | awk '{print $3}') found at $(command -v cmake))" >&2
        return 1
    fi
    if ! make python-package -j$NPROC; then
        set +x
        echo "❌ make python-package failed" >&2
        return 1
    fi
    set +x
    
    # Test Python module
    export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}$PWD/lib/python_package"
    python -c "import cloudViewer; print('✓ cloudViewer module:', cloudViewer)" || \
        echo "⚠️  Warning: Could not import cloudViewer module"
    
    echo ""
    echo "✅ Headless build complete"
    echo ""
    
    # Execute Jupyter notebooks with headless build
    # JupyterDocsBuilder will automatically execute notebooks that don't have output
    cd ../docs
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📓 Executing Jupyter notebooks (headless mode)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    set -x
    # Only build Sphinx to execute notebooks, skip Doxygen
    # Use --clean to start fresh, but executed notebooks will be saved in source/tutorial/
    # Use --clean-notebooks to clean existing notebooks before copying
    # Use --execute-notebooks=always to ensure notebooks are executed in headless mode
    # Use --py-api-rst=never and --py-example-rst=never to skip Python API/example generation in first build
    #
    # The exit status MUST be checked. This function ships with `set +u`, not
    # `set -e`, so a failing Sphinx run falls through to the "✅ complete"
    # banner below and the Docker layer exits 0. That is how a broken build
    # reached Pages as a plausible-looking but index-less tree: Doxygen still
    # wrote cpp_api/, so the upload had 96k files and nothing complained.
    if ! python make_docs.py $DOC_ARGS --clean --sphinx --strict --clean-notebooks --execute-notebooks=always --py-api-rst=never --py-example-rst=never; then
        set +x
        echo "❌ Notebook execution build failed (see the Sphinx output above)"
        return 1
    fi
    set +x
    
    echo ""
    echo "✅ Jupyter notebooks executed (outputs saved in source/tutorial/)"
    echo ""
    
    # Uninstall headless build before building GUI version
    cd ../build
    python -m pip uninstall --yes cloudviewer || echo "⚠️  cloudviewer not installed via pip"
    
    # Second build: GUI enabled for visualization.{gui,rendering} documentation
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🔨 Build 2/2: GUI Enabled (for visualization documentation)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    set -x
    if ! cmake "${cmakeOptions[@]}" \
        -DENABLE_HEADLESS_RENDERING=OFF \
        -DBUNDLE_CLOUDVIEWER_ML=ON \
        -DBUILD_GUI=ON \
        -DBUILD_WEBRTC=ON \
        ..; then
        set +x
        echo "❌ CMake configure failed for the GUI build (CMake $(cmake --version | head -1 | awk '{print $3}') found at $(command -v cmake))" >&2
        return 1
    fi
    if ! make python-package -j$NPROC; then
        set +x
        echo "❌ make python-package failed for the GUI build" >&2
        return 1
    fi
    set +x
    
    # Test Python module (may fail in headless CI, that's expected)
    export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}$PWD/lib/python_package"
    python -c "import cloudViewer; print('✓ cloudViewer module:', cloudViewer)" || \
        echo "⚠️  Warning: Could not import cloudViewer module (expected in headless CI)"
    
    echo ""
    echo "✅ GUI build complete"
    echo ""
    
    # Generate full documentation with GUI build
    cd ../docs
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📄 Generating Full Documentation"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "Build Strategy:"
    echo "  1. Doxygen   → Independent C++ API HTML"
    echo "  2. Sphinx    → Python API + Tutorials"
    echo "  3. Integration → Copy Doxygen HTML to Sphinx output"
    echo ""
    echo "Documentation structure:"
    echo "  ├── Tutorial (30+ Jupyter notebooks)"
    echo "  ├── Python API (47 modules, Sphinx autodoc)"
    echo "  └── C++ API (Doxygen HTML, independent)"
    echo ""
    echo "Reference: https://github.com/isl-org/Open3D"
    echo ""
    
    set -x
    # Build both Doxygen and Sphinx documentation
    # This follows Open3D's proven approach:
    # - Doxygen runs first, generates independent HTML
    # - Sphinx runs second, generates Python docs
    # - Notebooks already executed in first build, use --execute-notebooks=never to skip re-execution
    # - HTML outputs are combined via file system
    # Don't use --clean here to preserve executed notebook outputs from first build
    # Use --py-api-rst=always and --py-example-rst=always to generate Python API/example docs in second build
    if ! python make_docs.py $DOC_ARGS --sphinx --strict --doxygen --parallel --execute-notebooks=never --py-api-rst=always --py-example-rst=always; then
        set +x
        echo "❌ Full documentation build failed (see the Sphinx/Doxygen output above)"
        return 1
    fi
    set +x
    
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "✅ Documentation Build Complete"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    if [ -d "_out/html" ]; then
        echo "📊 Build Statistics:"
        echo "  - Total files: $(find _out/html -type f | wc -l)"
        echo "  - HTML pages: $(find _out/html -name '*.html' | wc -l)"
        echo "  - Total size: $(du -sh _out/html | cut -f1)"
        echo ""
        echo "📦 Output: docs/_out/html/"
        echo ""
        echo "🌐 Preview:"
        echo "  cd .. && python3 -m http.server --directory docs/_out/html 8080"
        echo "  Then open: http://localhost:8080"
    else
        echo "❌ Error: Documentation output not found (docs/_out/html)"
        return 1
    fi
    
    cd ..
}

maximize_ubuntu_github_actions_build_space() {
    # Enhanced version with better Docker space management
    # https://github.com/easimon/maximize-build-space/blob/main/action.yml
    echo "=== Initial disk space ==="
    df -h .                                  # => 26GB
    
    # Remove large pre-installed packages
    $SUDO rm -rf /usr/share/dotnet           # ~17GB
    $SUDO rm -rf /usr/local/lib/android      # ~11GB
    $SUDO rm -rf /opt/ghc                    # ~2.7GB
    $SUDO rm -rf /opt/hostedtoolcache/CodeQL # ~5.4GB
    $SUDO rm -rf "$AGENT_TOOLSDIRECTORY"
    
    # Additional cleanup for more space
    $SUDO rm -rf /usr/local/share/boost      # ~1GB
    $SUDO rm -rf /usr/share/swift            # ~1GB
    $SUDO rm -rf /opt/az                     # ~1GB
    $SUDO rm -rf /usr/local/.ghcup           # ~2GB
    $SUDO rm -rf /opt/microsoft              # ~1GB
    
    # Configure Docker to use efficient storage
    echo "=== Stopping Docker service ==="
    $SUDO systemctl stop docker.socket || true
    $SUDO systemctl stop docker.service || true
    $SUDO systemctl stop containerd || true
    
    # Wait for Docker to fully stop
    sleep 5
    
    # Create Docker daemon config for space optimization
    $SUDO mkdir -p /etc/docker
    $SUDO tee /etc/docker/daemon.json > /dev/null <<EOF
{
  "storage-driver": "overlay2",
  "log-driver": "json-file",
  "log-opts": {
    "max-size": "10m",
    "max-file": "3"
  },
  "max-concurrent-downloads": 3,
  "max-concurrent-uploads": 3
}
EOF
    
    echo "=== Starting Docker service ==="
    $SUDO systemctl start containerd || true
    $SUDO systemctl start docker.service
    $SUDO systemctl start docker.socket || true
    
    # Wait for Docker to be ready
    echo "=== Waiting for Docker to be ready ==="
    timeout 60 bash -c 'until docker info >/dev/null 2>&1; do echo "Waiting for Docker..."; sleep 2; done' || {
        echo "Docker failed to start, checking logs:"
        $SUDO journalctl -u docker.service --no-pager -l | tail -20
        $SUDO systemctl status docker.service
        exit 1
    }
    
    # Clean Docker system
    $SUDO docker system prune -a -f --volumes || true
    
    echo "=== Docker info ==="
    $SUDO docker info
    
    echo "=== Final disk space ==="
    df -h .                                  
    df -h /var/lib/docker                       # => /var/lib/docker -> ~101GB
}

maximize_ubuntu_github_actions_build_space_simple() {
    # https://github.com/easimon/maximize-build-space/blob/main/action.yml
    df -h .                                  # => 26GB
    $SUDO rm -rf /usr/share/dotnet           # ~17GB
    $SUDO rm -rf /usr/local/lib/android      # ~11GB
    $SUDO rm -rf /opt/ghc                    # ~2.7GB
    $SUDO rm -rf /opt/hostedtoolcache/CodeQL # ~5.4GB
    $SUDO docker image prune --all --force   # ~4.5GB
    $SUDO rm -rf "$AGENT_TOOLSDIRECTORY"
    df -h . # => 53GB
}
