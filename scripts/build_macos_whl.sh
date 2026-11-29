#!/usr/bin/env bash
set -euo pipefail

# Requirements as follows:
# conda env create -f .ci/conda_macos.yml
# conda activate python3.13

# the conda env file ships Qt6 only
export USE_QT6=ON
export DEVELOPER_BUILD=OFF
export BUILD_SHARED_LIBS=OFF
export BUILD_CUDA_MODULE=OFF
export BUILD_PYTORCH_OPS=ON
export BUILD_TENSORFLOW_OPS=OFF
export PYTHON_VERSION=$1
export ACloudViewer_INSTALL=~/cloudViewer_install
export ENV_NAME="python${PYTHON_VERSION}"
# export NPROC=$(($(nproc) * 2))
export NPROC=$(nproc)
echo "ENV_NAME: " ${ENV_NAME}
echo "CLOUDVIEWER_ML_ROOT: " ${CLOUDVIEWER_ML_ROOT}
echo "nproc = $(getconf _NPROCESSORS_ONLN) NPROC = ${NPROC}"
CLOUDVIEWER_SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. >/dev/null 2>&1 && pwd)"

if [ -n "$CONDA_EXE" ]; then
    CONDA_ROOT=$(dirname $(dirname "$CONDA_EXE"))
elif [ -n "$CONDA_PREFIX" ]; then
    CONDA_ROOT=$(dirname "$CONDA_PREFIX")
else
    echo "Failed to find Miniconda3 install path..."
    exit -1
fi

echo "source $CONDA_ROOT/etc/profile.d/conda.sh"
source "$CONDA_ROOT/etc/profile.d/conda.sh"

conda config --set always_yes yes
if conda info --envs | grep -q "^$ENV_NAME "; then
    echo "env $ENV_NAME exists and start to remove..."
    conda env remove -n $ENV_NAME
fi

echo "conda env create and activate..."
export CONDA_PREFIX="${CONDA_ROOT}/envs/${ENV_NAME}"
cp ${CLOUDVIEWER_SOURCE_ROOT}/.ci/conda_macos.yml /tmp/conda_macos.yml
# only the conda `python=` pin; the env name is given by -n (python$PYTHON_VERSION)
sed -i "" "s/python=3\.[0-9]*/python=${PYTHON_VERSION}/" /tmp/conda_macos.yml
conda env create -n ${ENV_NAME} -f /tmp/conda_macos.yml
conda activate ${ENV_NAME} \
 && which python \
 && python --version

if [ $? -eq 0 ]; then
    echo "env $ENV_NAME activate successfully"
    echo "current Python path: $(which python)"
    echo "current Python version: $(python --version)"
else
    echo "Activate failed, please run mannually: conda activate $ENV_NAME"
fi

if [ -z "$CONDA_PREFIX" ] ; then
	echo "Conda env is not activated"
else
	echo "Conda env now is $CONDA_PREFIX"
fi

# Fail fast when the toolchain CMake cannot satisfy cmake_minimum_required
# (VERSION 3.24): the conda env from .ci/conda_macos.yml ships cmake 3.31.8,
# so a failure here means a broken/partial env or a stale PATH entry shadowing it.
cmake_ver="$(cmake --version 2>/dev/null | awk 'NR == 1 {print $3}' || true)"
if [ -z "${cmake_ver}" ] || \
   [ "$(printf '%s\n%s\n' "${cmake_ver}" "3.24" | sort -V | head -n1)" != "3.24" ]; then
	echo "ERROR: CMake >= 3.24 required (found: ${cmake_ver:-none})." >&2
	echo "Recreate the conda env from .ci/conda_macos.yml (ships cmake 3.31.8) or run 'brew install cmake'." >&2
	exit 1
fi
echo "Using CMake ${cmake_ver} at $(command -v cmake)"

export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH
export PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/pkgconfig:$CONDA_PREFIX/lib/cmake:$PATH

# Get build scripts and control environment variables
# shellcheck source=ci_utils.sh
source ${CLOUDVIEWER_SOURCE_ROOT}/util/ci_utils.sh

echo "Start to install python dependencies package On MacOS..."
echo
install_python_dependencies with-unit-test purge-cache

echo "Start to build wheel On MacOS..."
echo
# build_mac_wheel with_conda
build_mac_wheel with_conda build_realsense
echo

set -x # Echo commands on
df -h

echo
pushd build # PWD=ACloudViewer/build
echo "Try test cloudviewer Python package"
test_wheel lib/python_package/pip_package/cloudviewer*.whl
popd # PWD=ACloudViewer

echo
echo "Move to install path: ${ACloudViewer_INSTALL}"
mv build/lib/python_package/pip_package/cloudviewer*.whl ${ACloudViewer_INSTALL}

echo "Backup whl package to ${ACloudViewer_INSTALL}"
set +x # Echo commands off
echo