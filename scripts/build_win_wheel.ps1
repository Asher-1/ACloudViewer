param (
    [Parameter(Mandatory=$true, Position=0)]
    [string]$PythonVersion,
    [Parameter(Mandatory=$false, Position=1)]
    [PSDefaultValue(Value="C:\dev\cloudViewer_install")]
    [string]$ACloudViewerInstall,
    [Parameter(Mandatory=$false, Position=2)]
    [PSDefaultValue(Value="C:\Users\asher\develop\code\CloudViewer\CloudViewer-ML")]
    [string]$CloudViewerMLRoot
)

$ErrorActionPreference = "Stop"

# Set code page to UTF-8 (65001) to avoid MSVC compilation errors with Unicode characters
# This is especially important for Chinese Windows systems that default to GBK (936)
# GitHub Actions uses UTF-8 code page by default, which is why the issue doesn't occur there
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null
Write-Host "Code page set to UTF-8 (65001)" -ForegroundColor Green

$env:PYTHON_VERSION = $PythonVersion
$env:ENV_NAME = "python$env:PYTHON_VERSION"
# The conda env file ships Qt6 only (same knob as the Windows CI workflow,
# read by util/ci_utils.ps1 Build-PipPackage -> -DUSE_QT6).
$env:USE_QT6 = if ([string]::IsNullOrEmpty($env:USE_QT6)) { "ON" } else { $env:USE_QT6 }
$env:CLOUDVIEWER_INSTALL_DIR = [System.IO.Path]::GetFullPath("$ACloudViewerInstall")
$env:CLOUDVIEWER_ML_ROOT = [System.IO.Path]::GetFullPath("$CloudViewerMLRoot")
if (Test-Path "$env:CLOUDVIEWER_ML_ROOT") {
    Write-Host "CLOUDVIEWER_ML_ROOT: $env:CLOUDVIEWER_ML_ROOT"
} else {
    Write-Host "Invalid CLOUDVIEWER_ML_ROOT path: $env:CLOUDVIEWER_ML_ROOT"
    exit 1
}
$env:NPROC = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
Write-Host "CLOUDVIEWER_INSTALL_DIR: $env:CLOUDVIEWER_INSTALL_DIR"
Write-Host "CLOUDVIEWER_ML_ROOT: $env:CLOUDVIEWER_ML_ROOT"
Write-Host "ENV_NAME: $env:ENV_NAME"
Write-Host "USE_QT6: $env:USE_QT6"
Write-Host "nproc = $env:NPROC"

# setting env
if (-not [string]::IsNullOrEmpty($env:BUILD_CUDA_MODULE)) {
    $env:BUILD_CUDA_MODULE = $env:BUILD_CUDA_MODULE
} else {
    $cudaPath = [System.Environment]::GetEnvironmentVariable("CUDA_PATH")
    if (-not [string]::IsNullOrEmpty($cudaPath)) {
        Write-Output "CUDA toolkits path: $cudaPath"
        try {
            $nvccVersion = & nvcc --version
            Write-Output "nvcc version: $nvccVersion"
            $env:BUILD_CUDA_MODULE = "ON"
        } catch {
            Write-Output "Cannot find nvcc."
            $env:BUILD_CUDA_MODULE = "OFF"
        }
    } else {
        Write-Output "CUDA toolkits not found."
        $env:BUILD_CUDA_MODULE = "OFF"
    }
}
$env:IGNORE_TEST = if (-not [string]::IsNullOrEmpty($env:IGNORE_TEST)) { $env:IGNORE_TEST } else { "OFF" }
$env:STATIC_RUNTIME = if (-not [string]::IsNullOrEmpty($env:STATIC_RUNTIME)) { $env:STATIC_RUNTIME } else { "OFF" }
$env:DEVELOPER_BUILD = if (-not [string]::IsNullOrEmpty($env:DEVELOPER_BUILD)) { $env:DEVELOPER_BUILD } else { "OFF" }
$env:BUILD_SHARED_LIBS = if (-not [string]::IsNullOrEmpty($env:BUILD_SHARED_LIBS)) { $env:BUILD_SHARED_LIBS } else { "OFF" }
$env:BUILD_PYTORCH_OPS = if (-not [string]::IsNullOrEmpty($env:BUILD_PYTORCH_OPS)) { $env:BUILD_PYTORCH_OPS } else { "ON" }
$env:BUILD_TENSORFLOW_OPS = if (-not [string]::IsNullOrEmpty($env:BUILD_TENSORFLOW_OPS)) { $env:BUILD_TENSORFLOW_OPS } else { "OFF" }
$env:BUILD_JUPYTER_EXTENSION = if (-not [string]::IsNullOrEmpty($env:BUILD_JUPYTER_EXTENSION)) { $env:BUILD_JUPYTER_EXTENSION } else { "ON" }
$env:BUILD_AZURE_KINECT = if (-not [string]::IsNullOrEmpty($env:BUILD_AZURE_KINECT)) { $env:BUILD_AZURE_KINECT } else { "ON" }
$env:BUILD_LIBREALSENSE = if (-not [string]::IsNullOrEmpty($env:BUILD_LIBREALSENSE)) { $env:BUILD_LIBREALSENSE } else { "ON" }

$env:CLOUDVIEWER_SOURCE_ROOT = (Get-Location).Path
if ($env:CONDA_EXE) {
    $env:CONDA_ROOT = (Get-Item (Split-Path -Parent (Split-Path -Parent $env:CONDA_EXE))).FullName
} elseif ($env:CONDA_PREFIX) {
    $env:CONDA_ROOT = (Get-Item (Split-Path -Parent $env:CONDA_PREFIX)).FullName
} else {
    Write-Host "Failed to find Miniconda3 install path..."
    exit 1
}

Write-Host "Initializing conda..."
(& $env:CONDA_EXE "shell.powershell" "hook") | Out-String | Invoke-Expression
conda config --set always_yes yes
$existingEnv = conda env list | Select-String "^$env:ENV_NAME\s"
if ($existingEnv) {
    Write-Host "env $env:ENV_NAME exists and start to remove..."
    conda env remove -n $env:ENV_NAME
}

Write-Host "conda env create and activate..."
$env:CONDA_PREFIX = Join-Path $env:CONDA_ROOT "envs\$env:ENV_NAME"

$condaEnvFile = Join-Path $env:CLOUDVIEWER_SOURCE_ROOT ".ci\conda_windows.yml"
$tempCondaEnvFile = Join-Path $env:TEMP "conda_windows-$env:PYTHON_VERSION.yml"
# Only the conda `python=` pin; the env name is given by -n (python$PYTHON_VERSION).
Copy-Item $condaEnvFile -Destination $tempCondaEnvFile
(Get-Content $tempCondaEnvFile) -replace "python=3\.[0-9]+", "python=$env:PYTHON_VERSION" | Set-Content $tempCondaEnvFile

conda env create -n $env:ENV_NAME -f "$tempCondaEnvFile"
conda activate $env:ENV_NAME

$pythonPath = Get-Command python | Select-Object -ExpandProperty Source
$pythonVersion = python --version
if ($LASTEXITCODE -eq 0) {
    Write-Host "env $env:ENV_NAME activated successfully"
    Write-Host "current Python path: $pythonPath"
    Write-Host "current Python version: $pythonVersion"
} else {
    Write-Host "Activate failed, please run manually: conda activate $env:ENV_NAME"
    exit 1
}

if (-not $env:CONDA_PREFIX) {
    Write-Host "Conda env is not activated"
    exit 1
} else {
    Write-Host "Conda env now is $env:CONDA_PREFIX"
}

# deploy yarn with npm
if ($env:BUILD_JUPYTER_EXTENSION -eq "ON") {
    Write-Host "BUILD_JUPYTER_EXTENSION=ON and Start to deploy yarn"
    node --version
    npm --version
    npm install -g yarn
    yarn --version
}

$env:CONDA_LIB_DIR = "$env:CONDA_PREFIX\Library"
$env:EIGEN_ROOT_DIR = "$env:CONDA_LIB_DIR\include\eigen3"
$env:PATH = "$env:CONDA_PREFIX\Library;$env:CONDA_PREFIX\Library\cmake;$env:EIGEN_ROOT_DIR;$env:PATH"

# Fail fast when the toolchain CMake cannot satisfy cmake_minimum_required
# (VERSION 3.24): the conda env pin is 3.31.8 (.ci/conda_windows_cloudViewer.yml),
# but a stale PATH entry (older VS-bundled cmake) can shadow it.
$cmakeExe = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmakeExe) {
    throw "cmake not found on PATH. Recreate the conda env from .ci/conda_windows_cloudViewer.yml (ships cmake 3.31.8) or install CMake >= 3.24 from https://cmake.org/download/."
}
$cmakeVer = ((cmake --version | Select-Object -First 1) -replace '^.*\s(\d+(\.\d+){1,3}).*$', '$1')
if ([version]$cmakeVer -lt [version]"3.24.0") {
    throw "CMake $cmakeVer found but >= 3.24 is required (conda env ships 3.31.8; ensure '$env:CONDA_PREFIX\Library\cmake' wins on PATH, or install from https://cmake.org/download/)."
}
Write-Host "Using CMake $cmakeVer at $($cmakeExe.Source)"

Write-Host "echo Start to build GUI package on Windows..."
. (Join-Path $env:CLOUDVIEWER_SOURCE_ROOT "util\ci_utils.ps1")

Write-Host "Start to install python dependencies package On Windows..."
$install_options = @("with-unit-test")
if ($env:BUILD_PYTORCH_OPS -eq "ON") {
    $install_options += "with-torch"
}
if ($env:BUILD_TENSORFLOW_OPS -eq "ON") {
    $install_options += "with-tensorflow"
}
if ($env:BUILD_JUPYTER_EXTENSION -eq "ON") {
    $install_options += "with-jupyter"
}
Write-Host "Install options: $install_options"
Install-PythonDependencies -options $install_options

$build_options = @("with_conda", "with_vulkan")
if ($env:BUILD_CUDA_MODULE -eq "ON") {
    $build_options += "with_cuda"
}
if ($env:BUILD_PYTORCH_OPS -eq "ON") {
    $build_options += "with_torch"
}
if ($env:BUILD_TENSORFLOW_OPS -eq "ON") {
    $build_options += "with_tensorflow"
}
if ($env:BUILD_JUPYTER_EXTENSION -eq "ON") {
    $build_options += "build_jupyter"
}
if ($env:BUILD_AZURE_KINECT -eq "ON") {
    $build_options += "build_azure_kinect"
}
if ($env:BUILD_LIBREALSENSE -eq "ON") {
    $build_options += "build_realsense"
}
Write-Host "Build options: $build_options"
Build-PipPackage -options $build_options

if ($env:IGNORE_TEST -ne "ON") {
    # Find wheel file
    $wheel_file = $null
    Push-Location build  # PWD=ACloudViewer/build
    Write-Host "Try importing cloudviewer Python package"
    if ($env:BUILD_CUDA_MODULE -eq "ON") {
        $wheel_file = (Get-Item "lib/python_package/pip_package/cloudviewer-*.whl").FullName
        Write-Host "Test with cuda version: $wheel_file"
    } else {
        $wheel_file = (Get-Item "lib/python_package/pip_package/cloudviewer_cpu*.whl").FullName
        Write-Host "Test with cpu version: $wheel_file"
    }
    Write-Host "Wheel_file path: $wheel_file"
    Test-Wheel -wheel_path $wheel_file
    Pop-Location  # PWD=ACloudViewer

    # Run C++ unit tests
    Write-Host "======================================================================"
    Write-Host "Running C++ Unit Tests"
    Write-Host "======================================================================"
    Run-CppUnitTests
    $cppTestResult = $LASTEXITCODE

    # Run Python unit tests
    Write-Host "======================================================================"
    Write-Host "Running Python Unit Tests"
    Write-Host "======================================================================"
    Run-PythonTests -wheel_path $wheel_file
    $pythonTestResult = $LASTEXITCODE

    # Check test results
    if ($cppTestResult -ne 0 -or $pythonTestResult -ne 0) {
        Write-Host "======================================================================"
        Write-Host "Some tests failed. C++: $cppTestResult, Python: $pythonTestResult"
        Write-Host "======================================================================"
        if ($LASTEXITCODE -eq $null) {
            exit 1
        } else {
            exit $LASTEXITCODE
        }
    }
}

# Print sccache stats while the daemon is still alive: it is spawned inside
# this step's process tree, its stats are in-memory, and GitHub Actions
# runners terminate that tree on step exit — post-build stats observers
# therefore always report 0 requests on Windows. With the default
# SCCACHE_IDLE_TIMEOUT of 600 s the daemon also self-exits during packaging;
# windows.yml now sets SCCACHE_IDLE_TIMEOUT=36000, so these numbers are the
# real tally of the run. This job is the one that
# hits the 6h runner limit, so the hit rate is also the key tuning signal.
if (-not [string]::IsNullOrEmpty($env:CLOUDVIEWER_COMPILER_LAUNCHER)) {
    Write-Host "=== sccache stats (in-step, daemon alive) ==="
    & $env:CLOUDVIEWER_COMPILER_LAUNCHER --show-stats
}

Write-Host "Move to install path: $env:CLOUDVIEWER_INSTALL_DIR"
New-Item -ItemType Directory -Force -Path "$env:CLOUDVIEWER_INSTALL_DIR"
Move-Item -Path "build/lib/python_package/pip_package/cloudviewer*.whl" -Destination $env:CLOUDVIEWER_INSTALL_DIR -Force

Write-Host "Backup whl package to $env:CLOUDVIEWER_INSTALL_DIR"
Write-Host "LASTEXITCODE: $LASTEXITCODE"
# must do this at the end
Write-Output "BUILD_COMPLETE"
if ($LASTEXITCODE -eq $null) {
    exit 0  # success
} else {
    exit $LASTEXITCODE  # return error code if error
}
