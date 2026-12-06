param (
    [Parameter(Mandatory=$true, Position=0)]
    [string]$PythonVersion,
    [Parameter(Mandatory=$false, Position=1)]
    [PSDefaultValue(Value="C:\dev\cloudViewer_install")]
    [string]$ACloudViewerInstall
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
$env:ENV_NAME = "cloudViewer"
# The conda env file ships Qt6 only (same knob as the Windows CI workflow,
# read by util/ci_utils.ps1 Build-GuiApp -> -DUSE_QT6).
$env:USE_QT6 = if ([string]::IsNullOrEmpty($env:USE_QT6)) { "ON" } else { $env:USE_QT6 }
$env:CLOUDVIEWER_INSTALL_DIR = [System.IO.Path]::GetFullPath("$ACloudViewerInstall")
$env:NPROC = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
Write-Host "CLOUDVIEWER_INSTALL_DIR: $env:CLOUDVIEWER_INSTALL_DIR"
Write-Host "ENV_NAME: $env:ENV_NAME"
Write-Host "nproc = $env:NPROC"

# setting env
$env:IGNORE_TEST = if (-not [string]::IsNullOrEmpty($env:IGNORE_TEST)) { $env:IGNORE_TEST } else { "OFF" }
# ONLY_BUILD_CUDA: if set to "ON", only build CUDA version (skip CPU build)
$env:ONLY_BUILD_CUDA = if (-not [string]::IsNullOrEmpty($env:ONLY_BUILD_CUDA)) { $env:ONLY_BUILD_CUDA } else { "OFF" }
$env:STATIC_RUNTIME = if (-not [string]::IsNullOrEmpty($env:STATIC_RUNTIME)) { $env:STATIC_RUNTIME } else { "OFF" }
$env:DEVELOPER_BUILD = if (-not [string]::IsNullOrEmpty($env:DEVELOPER_BUILD)) { $env:DEVELOPER_BUILD } else { "OFF" }
$env:BUILD_SHARED_LIBS = if (-not [string]::IsNullOrEmpty($env:BUILD_SHARED_LIBS)) { $env:BUILD_SHARED_LIBS } else { "OFF" }
$env:BUILD_CUDA_MODULE = if (-not [string]::IsNullOrEmpty($env:BUILD_CUDA_MODULE)) { $env:BUILD_CUDA_MODULE } else { "ON" }
$env:BUILD_CUDA_MODULE_FLAG = if (-not [string]::IsNullOrEmpty($env:BUILD_CUDA_MODULE)) { $env:BUILD_CUDA_MODULE } else { "ON" }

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

# Reuse the environment pre-created by CI (setup-miniconda from the same env
# file) when its Python version matches; otherwise remove and recreate. The
# CI workflow used to pay for two full env installs per job (~10-20 min).
$envReuse = $false
if (conda env list | Select-String "^$env:ENV_NAME\s") {
    # conda activate is a hook function and does NOT set $LASTEXITCODE, so
    # verify activation via CONDA_PREFIX instead of the exit code.
    conda activate $env:ENV_NAME
    $expectedPrefix = Join-Path $env:CONDA_ROOT "envs\$env:ENV_NAME"
    if ($env:CONDA_PREFIX -and ($env:CONDA_PREFIX -ieq $expectedPrefix)) {
        $currentPy = python --version
        if ($currentPy -match $env:PYTHON_VERSION) {
            Write-Host "Reusing existing conda env '$env:ENV_NAME' ($currentPy)"
            $envReuse = $true
        } else {
            Write-Host "env $env:ENV_NAME has $currentPy but Python $env:PYTHON_VERSION requested; recreating..."
            conda deactivate
            conda env remove -n $env:ENV_NAME
        }
    } else {
        Write-Host "Failed to activate existing env $env:ENV_NAME; recreating..."
        conda env remove -n $env:ENV_NAME
    }
}

if (-not $envReuse) {
    Write-Host "conda env create and activate..."
    $env:CONDA_PREFIX = Join-Path $env:CONDA_ROOT "envs\$env:ENV_NAME"

    Copy-Item (Join-Path $env:CLOUDVIEWER_SOURCE_ROOT ".ci\conda_windows_cloudViewer.yml") -Destination "$env:TEMP\conda_windows_cloudViewer.yml"
    # Only the conda `python=` pin; the env name (cloudViewer) comes from the file.
    (Get-Content "$env:TEMP\conda_windows_cloudViewer.yml") -replace "python=3\.[0-9]+", "python=$env:PYTHON_VERSION" | Set-Content "$env:TEMP\conda_windows_cloudViewer.yml"

    conda env create -f "$env:TEMP\conda_windows_cloudViewer.yml"
    conda activate $env:ENV_NAME
}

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

# Build options - consistent with build_gui_app.sh
$buildOptions = @("with_conda", "with_pcl_nurbs", "package_installer", "with_vulkan")

if ($env:ONLY_BUILD_CUDA -eq "ON") {
    Write-Host "Start to build GUI package with CUDA only..."
    Write-Host ""
    $env:BUILD_CUDA_MODULE = "ON"
    # CI speed: this lane never runs tests.exe, and with the ggml CUDA backend
    # disabled the AICore binaries are identical to the CPU lane's (contract
    # tests run there), so building ~119 AICore test binaries plus tests.exe
    # here adds hours with zero coverage gain.
    $env:CI_BUILD_UNIT_TESTS = "OFF"
    $env:CI_AICORE_BUILD_TESTS = "OFF"
    # ggml CUDA backend (with_aicore_cuda) is disabled in CI: it hard-links
    # cuBLAS whose major version must match the build CUDA toolkit, and the
    # bundled runtime raises the target-machine driver floor. Keep CloudViewer
    # core CUDA (with_cuda) for qSIBR etc.
    $cudaBuildOptions = $buildOptions + @("with_cuda")
    Build-GuiApp -options $cudaBuildOptions
    Write-Host ""
} else {
    Write-Host "Start to build GUI package with CPU only..."
    Write-Host ""
    $env:BUILD_CUDA_MODULE = "OFF"
    Build-GuiApp -options $buildOptions
    Write-Host ""
    
    # Building with CUDA if CUDA is available
    if ($env:BUILD_CUDA_MODULE_FLAG -eq "ON") {
        Write-Host "Start to build GUI package with CUDA..."
        Write-Host ""
        $env:BUILD_CUDA_MODULE = "ON"
        # ggml CUDA backend disabled in CI (see comment above).
        $cudaBuildOptions = $buildOptions + @("with_cuda")
        Build-GuiApp -options $cudaBuildOptions
        Write-Host ""
    }
}

# Run C++ unit tests if not ignored
if ($env:IGNORE_TEST -ne "ON") {
    Write-Host "======================================================================"
    Write-Host "Running C++ Unit Tests"
    Write-Host "======================================================================"
    Run-CppUnitTests
    $cppTestResult = $LASTEXITCODE
    
    if ($cppTestResult -ne 0) {
        Write-Host "======================================================================"
        Write-Host "C++ Unit Tests failed with exit code: $cppTestResult"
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
# runners terminate that tree on step exit — the workflow-level stats step
# and the action post-run summary therefore always report 0 requests on
# Windows (measured: run 38918190501). Additionally, with the default
# SCCACHE_IDLE_TIMEOUT of 600 s the daemon self-exits during the ~11 min
# packaging window after the last compile (runs 39904120017/39944134589/
# 39994107226 all printed a fresh 0-request server here too), so windows.yml
# now sets SCCACHE_IDLE_TIMEOUT=36000 — these numbers are the real tally of
# the run and the authoritative hit/miss signal for the release-asset pool.
if (-not [string]::IsNullOrEmpty($env:CLOUDVIEWER_COMPILER_LAUNCHER)) {
    Write-Host "=== sccache stats (in-step, daemon alive) ==="
    & $env:CLOUDVIEWER_COMPILER_LAUNCHER --show-stats
}

Write-Host "Backup whl package to $env:CLOUDVIEWER_INSTALL_DIR"
Write-Host "LASTEXITCODE: $LASTEXITCODE"
# must do this at the end
Write-Output "BUILD_COMPLETE"
if ($LASTEXITCODE -eq $null) {
    exit 0  # success
} else {
    exit $LASTEXITCODE  # return error code if error
}
