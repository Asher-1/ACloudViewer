#!/usr/bin/env bash
#
# docker_build.sh is used to build cloudViewer docker images for all supported
# scenarios. This can be used in CI and on local machines. The objective is to
# allow developers to emulate CI environments for debugging or build release
# artifacts such as Python wheels locally.
#
# Guidelines:
# - Use a flat list of options.
#   We don't want to have a cartesian product of different combinations of
#   options. E.g., to support Ubuntu {20.04, 24.04} with Python {3.10, 3.13}, we
#   don't specify the OS and Python version separately, instead, we have a flat
#   list of combinations: [u2004_py310, u2004_py313, u2404_py310, u2404_py313].
# - No external environment variables.
#   This script should not make assumptions on external environment variables.
#   This make the Docker image reproducible across different machines.
set -euo pipefail

export BUILDKIT_PROGRESS=plain

__usage_docker_build="USAGE:
    $(basename $0) [OPTION]

OPTION:

    # Ubuntu CPU CI (Dockerfile.ci)
    cpu-focal                  : Ubuntu 20.04 CPU CI, developer mode
    cpu-jammy                  : Ubuntu 22.04 CPU CI, developer mode
    cpu-noble                  : Ubuntu 24.04 CPU CI, developer mode (Qt6)
    cpu-resolute               : Ubuntu 26.04 CPU CI, developer mode (Qt6)
    cpu-focal-release          : Ubuntu 20.04 CPU CI, release mode
    cpu-jammy-release          : Ubuntu 22.04 CPU CI, release mode
    cpu-noble-release          : Ubuntu 24.04 CPU CI, release mode (Qt6)
    cpu-resolute-release       : Ubuntu 26.04 CPU CI, release mode (Qt6)

    # CUDA CI (Dockerfile.ci)
    cuda-focal                 : CUDA CI, Ubuntu 20.04, developer mode
    cuda-jammy                 : CUDA CI, Ubuntu 22.04, developer mode
    cuda-noble                 : CUDA CI, Ubuntu 24.04, developer mode (Qt6)
    cuda-resolute              : CUDA CI, Ubuntu 26.04, developer mode (Qt6, CUDA 13.x)
    cuda-focal-release         : CUDA CI, Ubuntu 20.04, release mode
    cuda-jammy-release         : CUDA CI, Ubuntu 22.04, release mode
    cuda-noble-release         : CUDA CI, Ubuntu 24.04, release mode (Qt6)
    cuda-resolute-release      : CUDA CI, Ubuntu 26.04, release mode (Qt6, CUDA 13.x)

    # CUDA wheels (Dockerfile.wheel). Codename picks the Ubuntu/Qt/CUDA triple
    # like the app CI: focal=20.04/Qt5/12.6.3, jammy=22.04/Qt5/12.6.3,
    # noble=24.04/Qt6/12.6.3,
    # resolute=26.04/Qt6/13.x. The manylinux tag follows the build glibc.
    cuda_wheel_focal_py310_dev : CUDA Python 3.10 wheel, Ubuntu 20.04 (Qt5), developer mode
    cuda_wheel_focal_py311_dev : CUDA Python 3.11 wheel, Ubuntu 20.04 (Qt5), developer mode
    cuda_wheel_focal_py312_dev : CUDA Python 3.12 wheel, Ubuntu 20.04 (Qt5), developer mode
    cuda_wheel_focal_py313_dev : CUDA Python 3.13 wheel, Ubuntu 20.04 (Qt5), developer mode
    cuda_wheel_focal_py310     : CUDA Python 3.10 wheel, Ubuntu 20.04 (Qt5), release mode
    cuda_wheel_focal_py311     : CUDA Python 3.11 wheel, Ubuntu 20.04 (Qt5), release mode
    cuda_wheel_focal_py312     : CUDA Python 3.12 wheel, Ubuntu 20.04 (Qt5), release mode
    cuda_wheel_focal_py313     : CUDA Python 3.13 wheel, Ubuntu 20.04 (Qt5), release mode
    cuda_wheel_noble_py310_dev : CUDA Python 3.10 wheel, Ubuntu 24.04 (Qt6), developer mode
    cuda_wheel_noble_py311_dev : CUDA Python 3.11 wheel, Ubuntu 24.04 (Qt6), developer mode
    cuda_wheel_noble_py312_dev : CUDA Python 3.12 wheel, Ubuntu 24.04 (Qt6), developer mode
    cuda_wheel_noble_py313_dev : CUDA Python 3.13 wheel, Ubuntu 24.04 (Qt6), developer mode
    cuda_wheel_noble_py310     : CUDA Python 3.10 wheel, Ubuntu 24.04 (Qt6), release mode
    cuda_wheel_noble_py311     : CUDA Python 3.11 wheel, Ubuntu 24.04 (Qt6), release mode
    cuda_wheel_noble_py312     : CUDA Python 3.12 wheel, Ubuntu 24.04 (Qt6), release mode
    cuda_wheel_noble_py313     : CUDA Python 3.13 wheel, Ubuntu 24.04 (Qt6), release mode
    cuda_wheel_jammy_py310_dev : CUDA Python 3.10 wheel, Ubuntu 22.04 (Qt5), developer mode
    cuda_wheel_jammy_py311_dev : CUDA Python 3.11 wheel, Ubuntu 22.04 (Qt5), developer mode
    cuda_wheel_jammy_py312_dev : CUDA Python 3.12 wheel, Ubuntu 22.04 (Qt5), developer mode
    cuda_wheel_jammy_py313_dev : CUDA Python 3.13 wheel, Ubuntu 22.04 (Qt5), developer mode
    cuda_wheel_jammy_py310     : CUDA Python 3.10 wheel, Ubuntu 22.04 (Qt5), release mode
    cuda_wheel_jammy_py311     : CUDA Python 3.11 wheel, Ubuntu 22.04 (Qt5), release mode
    cuda_wheel_jammy_py312     : CUDA Python 3.12 wheel, Ubuntu 22.04 (Qt5), release mode
    cuda_wheel_jammy_py313     : CUDA Python 3.13 wheel, Ubuntu 22.04 (Qt5), release mode
    cuda_wheel_resolute_py310_dev : CUDA Python 3.10 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), developer mode
    cuda_wheel_resolute_py311_dev : CUDA Python 3.11 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), developer mode
    cuda_wheel_resolute_py312_dev : CUDA Python 3.12 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), developer mode
    cuda_wheel_resolute_py313_dev : CUDA Python 3.13 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), developer mode
    cuda_wheel_resolute_py310  : CUDA Python 3.10 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), release mode
    cuda_wheel_resolute_py311  : CUDA Python 3.11 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), release mode
    cuda_wheel_resolute_py312  : CUDA Python 3.12 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), release mode
    cuda_wheel_resolute_py313  : CUDA Python 3.13 wheel, Ubuntu 26.04 (Qt6, CUDA 13.x), release mode
"

HOST_CLOUDVIEWER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. >/dev/null 2>&1 && pwd)"

# Shared variables
CMAKE_VERSION=cmake-3.31.8-linux-x86_64
CMAKE_VERSION_AARCH64=cmake-3.31.8-linux-aarch64
CUDA_VERSION=12.6.3-cudnn
CUDA_VERSION_LATEST=12.6.3-cudnn
# Ubuntu 26.04 (resolute) has no nvidia/cuda 12.6.3 image; NVIDIA only publishes
# CUDA 13.x for ubuntu26.04. The CUDA architecture list for toolkit >= 12.0 is
# 75/80/86/89/90 (cmake/CloudViewerMakeCudaArchitectures.cmake), all supported by
# CUDA 13, so only the resolute cell moves to 13.x; focal/jammy/noble stay 12.6.3.
CUDA_VERSION_RESOLUTE=13.5.0-cudnn
UBUNTU_FOCAL=20.04
UBUNTU_JAMMY=22.04
UBUNTU_NOBLE=24.04
UBUNTU_RESOLUTE=26.04
UBUNTU_VERSION=$UBUNTU_JAMMY

# Qt major is a pure function of the Ubuntu release: focal/jammy ship only Qt5
# via apt (Qt 5.12/5.15); noble (24.04, Qt 6.4.2) and resolute (26.04, Qt 6.10.2)
# default to Qt6. QT_MAJOR drives the Dockerfile.ci / Dockerfile.wheel Qt package
# branch and the VTK/PCL version pair (Qt6 -> 9.4.2/1.15.1, Qt5 -> 9.3.1/1.14.1).
# System Qt6 (apt qt6-base-dev) installs qmake6 to /usr/bin and CMake configs to
# /usr/lib/<arch>/cmake/Qt6, so QT_BASE_DIR=/usr; Qt5 keeps its versioned prefix.
set_qt_vars() {
    case "${UBUNTU_VERSION}" in
        ${UBUNTU_NOBLE}|${UBUNTU_RESOLUTE})
            QT_MAJOR=6
            QT_BASE_DIR="/usr"
            ;;
        *)
            QT_MAJOR=5
            QT_BASE_DIR="/usr/lib/x86_64-linux-gnu/qt5"
            ;;
    esac
}

print_usage_and_exit_docker_build() {
    echo "$__usage_docker_build"
    exit 1
}

cuda_wheel_build() {
    # Codename picks the Ubuntu/Qt/CUDA triple, mirroring the app CI matrix:
    # focal=20.04/Qt5/CUDA 12.6.3, jammy=22.04/Qt5/12.6.3,
    # noble=24.04/Qt6/12.6.3,
    # resolute=26.04/Qt6/CUDA 13.x (NVIDIA publishes no 12.6.3 for 26.04).
    # The wheel's manylinux tag follows the build glibc (python/setup.py):
    # focal=2_31, jammy=2_35, noble=2_39, resolute=2_4x. Focal tests run
    # inside the built image; the other codenames have matching hosted runners.
    WHEEL_CUDA_VERSION=${CUDA_VERSION}
    options="$(echo "$@" | tr ' ' '|')"
    if [[ "focal" =~ ^($options)$ ]]; then
        UBUNTU_VERSION=${UBUNTU_FOCAL}
    elif [[ "jammy" =~ ^($options)$ ]]; then
        UBUNTU_VERSION=${UBUNTU_JAMMY}
    elif [[ "noble" =~ ^($options)$ ]]; then
        UBUNTU_VERSION=${UBUNTU_NOBLE}
    elif [[ "resolute" =~ ^($options)$ ]]; then
        UBUNTU_VERSION=${UBUNTU_RESOLUTE}
        WHEEL_CUDA_VERSION=${CUDA_VERSION_RESOLUTE}
    else
        echo "Invalid ubuntu codename."
        print_usage_and_exit_docker_build
    fi
    set_qt_vars
    BASE_IMAGE=nvidia/cuda:${WHEEL_CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}
    export BUILD_SHARED_LIBS=OFF

    echo "[cuda_wheel_build()] options: ${options}"
    if [[ "py310" =~ ^($options)$ ]]; then
        PYTHON_VERSION=3.10
    elif [[ "py311" =~ ^($options)$ ]]; then
        PYTHON_VERSION=3.11
    elif [[ "py312" =~ ^($options)$ ]]; then
        PYTHON_VERSION=3.12
    elif [[ "py313" =~ ^($options)$ ]]; then
        PYTHON_VERSION=3.13
    else
        echo "Invalid python version."
        print_usage_and_exit_docker_build
    fi
    if [[ "dev" =~ ^($options)$ ]]; then
        DEVELOPER_BUILD=ON
    else
        DEVELOPER_BUILD=OFF
    fi
    echo "[cuda_wheel_build()] PYTHON_VERSION: ${PYTHON_VERSION}"
    echo "[cuda_wheel_build()] QT_MAJOR: ${QT_MAJOR}"
    echo "[cuda_wheel_build()] QT_BASE_DIR: ${QT_BASE_DIR}"
    echo "[cuda_wheel_build()] UBUNTU_VERSION: ${UBUNTU_VERSION}"
    echo "[cuda_wheel_build()] DEVELOPER_BUILD: ${DEVELOPER_BUILD}"
    echo "[cuda_wheel_build()] BUILD_SHARED_LIBS: ${BUILD_SHARED_LIBS}"
    echo "[cuda_wheel_build()] BUILD_CUDA_MODULE=${BUILD_CUDA_MODULE}"
    echo "[cuda_wheel_build()] BUILD_TENSORFLOW_OPS=${BUILD_TENSORFLOW_OPS:?'env var must be set.'}"
    echo "[cuda_wheel_build()] BUILD_PYTORCH_OPS=${BUILD_PYTORCH_OPS:?'env var must be set.'}"

    pushd "${HOST_CLOUDVIEWER_ROOT}"
    rm -f ubuntu-wheel-compile.log ubuntu-wheel-ccache.log
    local log_attempt="${BASHPID}-${RANDOM}"
    # Reset only diagnostics, including when this build fails before compile.
    # The nonce must not enter the expensive wheel stage's cache key.
    docker build \
        --build-arg BASE_IMAGE="${BASE_IMAGE}" \
        --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
        --build-arg WHEEL_LOG_EXPORT="${log_attempt}" \
        --target wheel-log-reset -f docker/Dockerfile.wheel .
    if docker build \
        --build-arg BASE_IMAGE="${BASE_IMAGE}" \
        --build-arg QT_MAJOR="${QT_MAJOR}" \
        --build-arg QT_BASE_DIR="${QT_BASE_DIR}" \
        --build-arg DEVELOPER_BUILD="${DEVELOPER_BUILD}" \
        --build-arg CMAKE_VERSION="${CMAKE_VERSION}" \
        --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
        --build-arg BUILD_CUDA_MODULE="${BUILD_CUDA_MODULE}" \
        --build-arg BUILD_TENSORFLOW_OPS="${BUILD_TENSORFLOW_OPS}" \
        --build-arg BUILD_PYTORCH_OPS="${BUILD_PYTORCH_OPS}" \
        --build-arg BUILD_SHARED_LIBS="${BUILD_SHARED_LIBS}" \
        --build-arg PACKAGE="OFF" \
        --build-arg CI="${CI:-}" \
        -t cloudviewer-ci:wheel \
        -f docker/Dockerfile.wheel .; then
        :
    else
        local build_status=$?
        # Retrieve diagnostics from the failed RUN's cache mount. The nonce
        # reruns only this export stage, never the expensive wheel build.
        if ! docker build \
            --build-arg BASE_IMAGE="${BASE_IMAGE}" \
            --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
            --build-arg WHEEL_LOG_EXPORT="${log_attempt}-export" \
            --target wheel-log-export --output "type=local,dest=${PWD}" \
            -f docker/Dockerfile.wheel .; then
            echo "Could not export wheel diagnostics; see the outer build log." >&2
        fi
        popd
        return "$build_status"
    fi
    popd

    # Copy wheels and the untruncated compiler log to the host. BuildKit
    # clips RUN output before an outer workflow tee can record it.
    docker run -v "${PWD}:/opt/mount" --rm cloudviewer-ci:wheel \
        bash -c "cp /root/install/cloudviewer*.whl /opt/mount \
            && cp /root/install/wheel-build.log /opt/mount/ubuntu-wheel-compile.log \
            && cp /root/install/wheel-ccache.log /opt/mount/ubuntu-wheel-ccache.log \
            && chown $(id -u):$(id -g) /opt/mount/ubuntu-wheel-*.log \
            && chown $(id -u):$(id -g) /opt/mount/cloudviewer*.whl"

    export_ccache cloudviewer-ci:wheel
}

# Export the live container snapshot once. Overlaying it onto the restored
# host tree resurrected entries ccache evicted inside Docker and produced
# archives above GitHub's 2 GiB limit. Publish this exact archive instead.
# A bind-mounted file avoids the NVIDIA entrypoint banner on stdout.
export_ccache() {
    rm -f "${PWD}/.ccache-export.tgz"
    if docker run --rm -v "${PWD}:/opt/mount" "$1" bash -euc '
        cache_dir=$(ccache --get-config=cache_dir)
        ccache --show-stats > /opt/mount/.ccache-stats.txt
        tar -C "$cache_dir" -czf /opt/mount/.ccache-export.tgz .
        chown "$1:$2" /opt/mount/.ccache-export.tgz /opt/mount/.ccache-stats.txt
    ' bash "$(id -u)" "$(id -g)"; then
        echo "[cache] exported complete snapshot (stats: .ccache-stats.txt)"
    else
        rm -f "${PWD}/.ccache-export.tgz"
        echo "[cache] export failed; previous remote snapshots retained"
    fi
}

ci_build() {
    set_qt_vars

    echo "[ci_build()] DOCKER_TAG=${DOCKER_TAG}"
    echo "[ci_build()] BASE_IMAGE=${BASE_IMAGE}"
    echo "[ci_build()] QT_MAJOR: ${QT_MAJOR}"
    echo "[ci_build()] QT_BASE_DIR: ${QT_BASE_DIR}"
    echo "[ci_build()] DEVELOPER_BUILD=${DEVELOPER_BUILD}"
    echo "[ci_build()] CMAKE_VERSION=${CMAKE_VERSION}"
    echo "[ci_build()] PYTHON_VERSION=${PYTHON_VERSION}"
    echo "[ci_build()] BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS}"
    echo "[ci_build()] BUILD_CUDA_MODULE=${BUILD_CUDA_MODULE}"
    echo "[ci_build()] BUILD_TENSORFLOW_OPS=${BUILD_TENSORFLOW_OPS}"
    echo "[ci_build()] BUILD_PYTORCH_OPS=${BUILD_PYTORCH_OPS}"

    # Build parallelism: current hosted runners are 4 vCPU / 16 GB (runner
    # images 2026+), so CUDA builds default to 4 (nvcc peak ~2-4 GB per TU,
    # -j4 fits in 16 GB). The old 2 was tuned for the 2-core/7 GB era and
    # left half the CPUs idle. An explicit BUILD_JOBS override still wins.
    if [ "${BUILD_CUDA_MODULE:-OFF}" = "ON" ]; then
        BUILD_JOBS="${BUILD_JOBS:-4}"
    else
        BUILD_JOBS="${BUILD_JOBS:-4}"
    fi
    echo "[ci_build()] BUILD_JOBS=${BUILD_JOBS}"

    pushd "${HOST_CLOUDVIEWER_ROOT}"
    docker build \
        --build-arg BASE_IMAGE="${BASE_IMAGE}" \
        --build-arg QT_MAJOR="${QT_MAJOR}" \
        --build-arg QT_BASE_DIR="${QT_BASE_DIR}" \
        --build-arg DEVELOPER_BUILD="${DEVELOPER_BUILD}" \
        --build-arg CMAKE_VERSION="${CMAKE_VERSION}" \
        --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
        --build-arg BUILD_SHARED_LIBS="${BUILD_SHARED_LIBS}" \
        --build-arg BUILD_CUDA_MODULE="${BUILD_CUDA_MODULE}" \
        --build-arg BUILD_TENSORFLOW_OPS="${BUILD_TENSORFLOW_OPS}" \
        --build-arg BUILD_PYTORCH_OPS="${BUILD_PYTORCH_OPS}" \
        --build-arg BUILD_JOBS="${BUILD_JOBS}" \
        --build-arg PACKAGE="ON" \
        --build-arg CI="${CI:-}" \
        -t "${DOCKER_TAG}" \
        -f docker/Dockerfile.ci .
    popd

    docker run -v "${PWD}:/opt/mount" --rm "${DOCKER_TAG}" \
        bash -cx "cp /root/install/*run /opt/mount \
               && chown $(id -u):$(id -g) /opt/mount/*run"

    export_ccache "${DOCKER_TAG}"
}

# App CI targets pin one Python (the newest supported release) on every
# codename and branch, same single-Python policy as the macOS/Windows app
# matrices; only the wheel targets below own a multi-version matrix.
cuda-focal_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-focal

    export UBUNTU_VERSION=${UBUNTU_FOCAL}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-jammy_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-jammy

    export UBUNTU_VERSION=${UBUNTU_JAMMY}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION_LATEST}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-noble_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-noble

    export UBUNTU_VERSION=${UBUNTU_NOBLE}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION_LATEST}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-resolute_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-resolute

    export UBUNTU_VERSION=${UBUNTU_RESOLUTE}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION_RESOLUTE}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-focal-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-focal

    export UBUNTU_VERSION=${UBUNTU_FOCAL}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-jammy-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-jammy

    export UBUNTU_VERSION=${UBUNTU_JAMMY}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION_LATEST}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-noble-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-noble

    export UBUNTU_VERSION=${UBUNTU_NOBLE}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION_LATEST}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cuda-resolute-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cuda-resolute

    export UBUNTU_VERSION=${UBUNTU_RESOLUTE}
    export BASE_IMAGE=nvidia/cuda:${CUDA_VERSION_RESOLUTE}-devel-ubuntu${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=ON
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-focal_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-focal

    export UBUNTU_VERSION=${UBUNTU_FOCAL}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-jammy_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-jammy

    export UBUNTU_VERSION=${UBUNTU_JAMMY}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-noble_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-noble

    export UBUNTU_VERSION=${UBUNTU_NOBLE}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-resolute_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-resolute

    export UBUNTU_VERSION=${UBUNTU_RESOLUTE}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=ON
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-focal-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-focal

    export UBUNTU_VERSION=${UBUNTU_FOCAL}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-jammy-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-jammy

    export UBUNTU_VERSION=${UBUNTU_JAMMY}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-noble-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-noble

    export UBUNTU_VERSION=${UBUNTU_NOBLE}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

cpu-resolute-release_export_env() {
    export DOCKER_TAG=cloudviewer-ci:cpu-resolute

    export UBUNTU_VERSION=${UBUNTU_RESOLUTE}
    export BASE_IMAGE=ubuntu:${UBUNTU_VERSION}
    export DEVELOPER_BUILD=OFF
    export PYTHON_VERSION=3.13
    export BUILD_SHARED_LIBS=OFF
    export BUILD_CUDA_MODULE=OFF
    export BUILD_TENSORFLOW_OPS=OFF
    export BUILD_PYTORCH_OPS=OFF
}

function main() {
    if [[ "$#" -ne 1 ]]; then
        echo "Error: invalid number of arguments: $#." >&2
        print_usage_and_exit_docker_build
    fi
    echo "[$(basename $0)] building $1"
    case "$1" in

    # CPU CI
    cpu-focal)
        cpu-focal_export_env
        ci_build
        ;;
    cpu-jammy)
        cpu-jammy_export_env
        ci_build
        ;;
    cpu-noble)
        cpu-noble_export_env
        ci_build
        ;;
    cpu-resolute)
        cpu-resolute_export_env
        ci_build
        ;;
    cpu-focal-release)
        cpu-focal-release_export_env
        ci_build
        ;;
    cpu-jammy-release)
        cpu-jammy-release_export_env
        ci_build
        ;;
    cpu-noble-release)
        cpu-noble-release_export_env
        ci_build
        ;;
    cpu-resolute-release)
        cpu-resolute-release_export_env
        ci_build
        ;;
    # CUDA CIs
    cuda-focal)
        cuda-focal_export_env
        ci_build
        ;;
    cuda-jammy)
        cuda-jammy_export_env
        ci_build
        ;;
    cuda-noble)
        cuda-noble_export_env
        ci_build
        ;;
    cuda-resolute)
        cuda-resolute_export_env
        ci_build
        ;;
    cuda-focal-release)
        cuda-focal-release_export_env
        ci_build
        ;;
    cuda-jammy-release)
        cuda-jammy-release_export_env
        ci_build
        ;;
    cuda-noble-release)
        cuda-noble-release_export_env
        ci_build
        ;;
    cuda-resolute-release)
        cuda-resolute-release_export_env
        ci_build
        ;;

    # CUDA wheels
    cuda_wheel_*)
        if [[ "$1" =~ ^cuda_wheel_(focal|jammy|noble|resolute)_(py31[0-3])(_dev)?$ ]]; then
            cuda_wheel_build "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]#_}"
        else
            echo "Error: invalid wheel target: ${1}." >&2
            print_usage_and_exit_docker_build
        fi
        ;;
    *)
        echo "Error: invalid argument: ${1}." >&2
        print_usage_and_exit_docker_build
        ;;
    esac
}

# main() will be executed when ./docker_build.sh is called directly.
# main() will not be executed when ./docker_build.sh is sourced.
if [ "$0" = "$BASH_SOURCE" ]; then
    main "$@"
fi
