# Set-ExecutionPolicy RemoteSigned -Scope CurrentUser

# if cmd: powershell -ExecutionPolicy Bypass -File "utils\ci_utils.ps1"

# $ErrorActionPreference = "Stop"

# Generator override hook (CI Windows app job uses "Ninja Multi-Config" via
# CLOUDVIEWER_GENERATOR; default stays the VS generator for local/wheel builds).
$env:GENERATOR = if (-not [string]::IsNullOrEmpty($env:CLOUDVIEWER_GENERATOR)) { $env:CLOUDVIEWER_GENERATOR } else { "Visual Studio 17 2022" }
$env:ARCHITECTURE = "x64"

# Only multi-config Visual Studio generators take the -A platform argument;
# Ninja (Multi-Config) derives the platform from the vcvars environment.
function Get-CMakeGeneratorArgs {
    $genArgs = @("-G", $env:GENERATOR)
    if ($env:GENERATOR -match "Visual Studio") {
        $genArgs += @("-A", $env:ARCHITECTURE)
    }
    return $genArgs
}

function Invoke-CMakeStage {
    param([string]$Name, [string[]]$CMakeArgs)
    $started = [DateTime]::UtcNow
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $code = $null
    try {
        & cmake @CMakeArgs
        $code = $LASTEXITCODE
    } finally {
        $timer.Stop()
        $nativeExitCode = $global:LASTEXITCODE
        try {
            Write-Host ("[timing] {0}: {1:N2}s; exit={2}" -f $Name, $timer.Elapsed.TotalSeconds, $code)
            if ($env:RUNNER_TEMP) {
                [ordered]@{
                    stage = $Name
                    started_utc = $started.ToString("o")
                    seconds = $timer.Elapsed.TotalSeconds
                    exit_code = $code
                    generator = $env:GENERATOR
                    parallelism = $env:NPROC
                    cold_build = $env:COLD_BUILD
                    image_version = $env:ImageVersion
                    msvc_version = $env:VCToolsVersion
                    cuda_version = $env:CUDA_VERSION
                    run_id = $env:GITHUB_RUN_ID
                    run_attempt = $env:GITHUB_RUN_ATTEMPT
                    revision = $env:GITHUB_SHA
                    build_directory = (Get-Location).Path
                    arguments = $CMakeArgs
                } | ConvertTo-Json -Compress | Out-File -FilePath (Join-Path $env:RUNNER_TEMP "build-timings.jsonl") -Encoding utf8 -Append -ErrorAction Stop
                if ($CMakeArgs[0] -eq "--build") {
                    $root = (Get-Location).Path
                    $snapshot = Join-Path $env:RUNNER_TEMP "ninja-$Name"
                    Get-ChildItem -Path $root -Filter ".ninja_log" -Recurse -File -Force -ErrorAction Stop | ForEach-Object {
                        $relative = $_.FullName.Substring($root.Length).TrimStart([char[]]@('/', '\'))
                        $destination = Join-Path $snapshot $relative
                        New-Item -ItemType Directory -Force -Path (Split-Path $destination) -ErrorAction Stop | Out-Null
                        Copy-Item -LiteralPath $_.FullName -Destination $destination -Force -ErrorAction Stop
                    }
                }
            }
        } catch { Write-Warning "[timing] write failed: $_" }
        finally {
            try {
                if ($CMakeArgs[0] -eq "--build" -and $env:SCCACHE_PATH -and $env:CLOUDVIEWER_COMPILER_LAUNCHER) {
                    Write-SccacheStats -Label "$Name (cumulative)" -FileName "sccache-$Name.json"
                }
            } finally { $global:LASTEXITCODE = $nativeExitCode }
        }
    }
}

function Write-SccacheStats {
    param([string]$Label, [string]$FileName = "sccache-stats.json")
    $previousExitCode = $global:LASTEXITCODE
    try {
        $raw = (& $env:SCCACHE_PATH --show-stats "--stats-format=json") -join "`n"
        if ($LASTEXITCODE -ne 0) { throw "sccache stats exit=$LASTEXITCODE" }
        if ($env:RUNNER_TEMP) {
            $raw | Out-File -FilePath (Join-Path $env:RUNNER_TEMP $FileName) -Encoding utf8 -ErrorAction Stop
        }
        $s = ($raw | ConvertFrom-Json -ErrorAction Stop).stats
        if ($null -eq $s -or $null -eq $s.compile_requests -or $s.compile_requests -lt 0) {
            throw 'missing or invalid compile_requests in sccache stats'
        }
        if ($s.compile_requests -eq 0) {
            Write-Host "[cache] empty stats process; hit rate not reported"
            return
        }
        $counters = @($s.cache_hits, $s.cache_misses, $s.cache_errors)
        $total = [long[]]@(0, 0, 0)
        $table = @()
        foreach ($field in @('counts', 'adv_counts')) {
            $keys = @{}
            foreach ($counter in $counters) {
                if ($counter.$field -isnot [PSCustomObject]) {
                    if ($field -eq 'counts') { throw 'missing or invalid sccache counts' }
                    continue
                }
                foreach ($p in $counter.$field.PSObject.Properties) { $keys[$p.Name] = $true }
            }
            if ($keys.Count -eq 0) {
                if ($field -eq 'counts') {
                    Write-Host "[cache] no cache events; hit rate not reported ($($s.compile_requests) compile requests)"
                    return
                }
                $table += "`nCompiler breakdown unavailable (adv_counts is missing or empty)."
                continue
            }
            $table += "`n#### $field`n"
            $table += @("| Category | hits | misses | errors | hit % |", "| --- | ---: | ---: | ---: | ---: |")
            foreach ($key in ($keys.Keys | Sort-Object)) {
                $values = @()
                $i = 0
                foreach ($counter in $counters) {
                    $property = if ($null -eq $counter.$field) { $null } else { $counter.$field.PSObject.Properties[$key] }
                    $value = if ($null -eq $property) { 0L } else { [long]$property.Value }
                    $values += $value
                    if ($field -eq 'counts') { $total[$i] += $value }
                    $i++
                }
                $rate = 100.0 * $values[0] / [math]::Max(1, $values[0] + $values[1] + $values[2])
                $table += "| {0} | {1} | {2} | {3} | {4:N2} |" -f $key, $values[0], $values[1], $values[2], $rate
            }
        }
        $line = "{0:N2}% - {1} hits, {2} misses, {3} errors ({4} compile requests)" -f (100.0 * $total[0] / [math]::Max(1, $total[0] + $total[1] + $total[2])), $total[0], $total[1], $total[2], $s.compile_requests
        Write-Host "::notice title=sccache stats - ${Label}::$line (includes CUDA sub-stage events)"
        Write-Host ($table -join "`n")
        if ($env:GITHUB_STEP_SUMMARY) {
            "### sccache stats ($Label)`n`n$line`n`nStatistics include CUDA sub-stage events and cannot be used as a source-file hit rate or an end-to-end speedup ratio.`n`n$($table -join "`n")" | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Encoding utf8 -Append
        }
    } catch { Write-Host "[cache] stats report skipped: $_" }
    finally { $global:LASTEXITCODE = $previousExitCode }
}

$env:STATIC_RUNTIME = if (-not [string]::IsNullOrEmpty($env:STATIC_RUNTIME)) { $env:STATIC_RUNTIME } else { "OFF" }
$env:DEVELOPER_BUILD = if (-not [string]::IsNullOrEmpty($env:DEVELOPER_BUILD)) { $env:DEVELOPER_BUILD } else { "OFF" }
$env:BUILD_SHARED_LIBS = if (-not [string]::IsNullOrEmpty($env:BUILD_SHARED_LIBS)) { $env:BUILD_SHARED_LIBS } else { "OFF" }
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:NPROC = (Get-CimInstance -ClassName Win32_ComputerSystem).NumberOfLogicalProcessors

$env:BUILD_RIEGL = "ON"
if ($env:CONDA_PREFIX) {
    $env:CONDA_LIB_DIR = "$env:CONDA_PREFIX\Library"
    if (-not [string]::IsNullOrEmpty($env:EIGEN_ROOT_DIR)) {
        # EIGEN_ROOT_DIR already set, use it
    } else {
        $env:EIGEN_ROOT_DIR = "$env:CONDA_LIB_DIR\include\eigen3"
    }
}

if (-not [string]::IsNullOrEmpty($env:CLOUDVIEWER_INSTALL_DIR)) {
    $env:CLOUDVIEWER_INSTALL_DIR = $env:CLOUDVIEWER_INSTALL_DIR
} else {
    $env:CLOUDVIEWER_INSTALL_DIR = "C:\dev\cloudViewer_install"
}

function Check-CondaEnv {
    if ($env:CONDA_PREFIX) {
        Write-Host "Conda env: $env:CONDA_PREFIX is activated."
    }
    else {
        Write-Host "Conda env is not activated!"
        exit 1
    }
}

function Get-DefaultAicoreUseVulkan {
    return "ON"
}

function Resolve-AicoreEnvOnOff {
    param([string]$Value)
    switch ($Value.ToUpper()) {
        { $_ -in @("ON", "1", "TRUE", "YES") } { return "ON" }
        default { return "OFF" }
    }
}

function Resolve-AicoreUseVulkan {
    param([string]$Options)
    if ($env:AICore_USE_VULKAN) {
        return (Resolve-AicoreEnvOnOff $env:AICore_USE_VULKAN)
    }
    if ($Options -match "without_vulkan") { return "OFF" }
    if ($Options -match "with_vulkan") { return "ON" }
    return (Get-DefaultAicoreUseVulkan)
}

function Set-AicoreUseVulkanOption {
    param([string]$Options)
    $fromEnv = if ($env:AICore_USE_VULKAN) { $env:AICore_USE_VULKAN } else { "" }
    $env:AICore_USE_VULKAN = Resolve-AicoreUseVulkan -Options $Options
    if ($fromEnv) {
        Write-Host "AICore_USE_VULKAN is $($env:AICore_USE_VULKAN) (from environment: $fromEnv)"
    } elseif ($Options -match "without_vulkan") {
        Write-Host "AICore_USE_VULKAN is OFF (without_vulkan)"
    } elseif ($Options -match "with_vulkan") {
        Write-Host "AICore_USE_VULKAN is ON (with_vulkan)"
    } else {
        Write-Host "AICore_USE_VULKAN uses platform default: $($env:AICore_USE_VULKAN)"
    }
}

function Import-ACloudViewerVulkanBuildEnv {
    if ($env:AICore_USE_VULKAN -ne "ON") {
        Write-Host "Skipping Vulkan build env (AICore_USE_VULKAN=$($env:AICore_USE_VULKAN))"
        return
    }
    $envScript = Join-Path $env:LOCALAPPDATA "acloudviewer\acloudviewer-vulkan-env.ps1"
    if (Test-Path $envScript) {
        . $envScript
        Write-Host "Loaded Vulkan build env from $envScript"
    }
}

function Resolve-AicoreUseCuda {
    param([string]$Options)
    if ($env:AICore_USE_CUDA) {
        return (Resolve-AicoreEnvOnOff $env:AICore_USE_CUDA)
    }
    if ($Options -match "with_aicore_cuda") { return "ON" }
    return "OFF"
}

function Set-AicoreUseCudaOption {
    param([string]$Options)
    $fromEnv = if ($env:AICore_USE_CUDA) { $env:AICore_USE_CUDA } else { "" }
    $env:AICore_USE_CUDA = Resolve-AicoreUseCuda -Options $Options
    if ($fromEnv) {
        Write-Host "AICore_USE_CUDA is $($env:AICore_USE_CUDA) (from environment: $fromEnv)"
    } elseif ($Options -match "with_aicore_cuda") {
        Write-Host "AICore_USE_CUDA is ON (with_aicore_cuda)"
    } else {
        Write-Host "AICore_USE_CUDA is OFF (default; pass with_aicore_cuda to enable)"
    }
}

function Resolve-AicoreBundleCudaRuntime {
    param([string]$Options)
    if ($env:AICore_BUNDLE_CUDA_RUNTIME) {
        return (Resolve-AicoreEnvOnOff $env:AICore_BUNDLE_CUDA_RUNTIME)
    }
    if ($Options -match "bundle_cuda_runtime") { return "ON" }
    return "OFF"
}

function Set-AicoreBundleCudaRuntimeOption {
    param([string]$Options)
    $fromEnv = if ($env:AICore_BUNDLE_CUDA_RUNTIME) { $env:AICore_BUNDLE_CUDA_RUNTIME } else { "" }
    $env:AICore_BUNDLE_CUDA_RUNTIME = Resolve-AicoreBundleCudaRuntime -Options $Options
    if ($env:AICore_BUNDLE_CUDA_RUNTIME -eq "ON" -and $env:AICore_USE_CUDA -ne "ON") {
        Write-Warning "bundle_cuda_runtime requires AICore_USE_CUDA=ON (add with_aicore_cuda)"
    }
    if ($fromEnv) {
        Write-Host "AICore_BUNDLE_CUDA_RUNTIME is $($env:AICore_BUNDLE_CUDA_RUNTIME) (from environment: $fromEnv)"
    } elseif ($Options -match "bundle_cuda_runtime") {
        Write-Host "AICore_BUNDLE_CUDA_RUNTIME is ON (bundle_cuda_runtime)"
    } else {
        Write-Host "AICore_BUNDLE_CUDA_RUNTIME is OFF (default)"
    }
}

function Resolve-AicoreCpuAllVariants {
    param([string]$Options)
    if ($env:AICore_CPU_ALL_VARIANTS) {
        return (Resolve-AicoreEnvOnOff $env:AICore_CPU_ALL_VARIANTS)
    }
    if ($Options -match "no_cpu_all_variants") { return "OFF" }
    return "ON"
}

function Set-AicoreCpuAllVariantsOption {
    param([string]$Options)
    $fromEnv = if ($env:AICore_CPU_ALL_VARIANTS) { $env:AICore_CPU_ALL_VARIANTS } else { "" }
    $env:AICore_CPU_ALL_VARIANTS = Resolve-AicoreCpuAllVariants -Options $Options
    if ($fromEnv) {
        Write-Host "AICore_CPU_ALL_VARIANTS is $($env:AICore_CPU_ALL_VARIANTS) (from environment: $fromEnv)"
    } elseif ($Options -match "no_cpu_all_variants") {
        Write-Host "AICore_CPU_ALL_VARIANTS is OFF (no_cpu_all_variants)"
    } else {
        Write-Host "AICore_CPU_ALL_VARIANTS is ON (release/wheel default)"
    }
}

function Install-PythonReleaseDeps {
    $reqFile = Join-Path $CLOUDVIEWER_SOURCE_ROOT "plugins\core\Standard\qPythonRuntime\requirements-release.txt"
    Write-Host "Installing Python release deps for qPythonRuntime..."
    python -m pip install -r $reqFile
    if ($LASTEXITCODE -ne 0) {
        throw "pip install requirements-release.txt failed with exit code $LASTEXITCODE"
    }

    # The Conda BLAS DLLs use generic names that conflict with SuiteSparse.
    # Install the matching PyPI wheel, whose numpy.libs DLL names are unique.
    $numpyVersion = python -c "import numpy; print(numpy.__version__)"
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($numpyVersion)) {
        throw "Failed to determine NumPy version from the Conda environment"
    }
    python -m pip install --force-reinstall --no-deps --only-binary=:all: `
        --timeout 60 --retries 3 "numpy==$numpyVersion"
    if ($LASTEXITCODE -ne 0) {
        throw "Installing the NumPy wheel for qPythonRuntime failed with exit code $LASTEXITCODE"
    }

    python -c `
        "import numpy; from pathlib import Path; libs = Path(numpy.__file__).parent.parent / 'numpy.libs'; " `
        "dlls = list(libs.glob('*.dll')); print('NumPy wheel DLLs:', dlls); raise SystemExit(not dlls)"
    if ($LASTEXITCODE -ne 0) {
        throw "NumPy wheel does not provide numpy.libs DLLs required by the Windows app bundle"
    }
}

function Test-PythonReleaseDepsRequired {
    $pluginPython = if ($env:PLUGIN_PYTHON) { $env:PLUGIN_PYTHON } else { "ON" }
    if ($pluginPython -eq "OFF") { return $false }

    $buildPythonModule = if ($env:BUILD_PYTHON_MODULE) { $env:BUILD_PYTHON_MODULE } else { "ON" }
    if ($buildPythonModule -eq "OFF") { return $false }

    # Full env copy skips verify_python_release_packages_available().
    $copyEnv = if ($env:PLUGIN_PYTHON_COPY_ENV) { $env:PLUGIN_PYTHON_COPY_ENV } else { "OFF" }
    if ($copyEnv -eq "ON") { return $false }

    $copyMinimal = if ($env:PLUGIN_PYTHON_COPY_MINIMAL_ENV) { $env:PLUGIN_PYTHON_COPY_MINIMAL_ENV } else { "ON" }
    if ($copyMinimal -eq "OFF") { return $false }

    return $true
}

# Dependency versions:
# CUDA: see docker/docker_build.sh
# ML
$TENSORFLOW_VER="2.19.0"
$TORCH_VER="2.7.1"
$TORCH_REPO_URL = "https://download.pytorch.org/whl/torch/"
$PIP_VER = "24.3.1"
$PROTOBUF_VER = "4.25.3"  # Changed from 4.24.0 due to tensorboard 2.19.0 incompatibility

$CLOUDVIEWER_SOURCE_ROOT = (Get-Location).Path

$MAX_RETRIES = 3
$RETRY_DELAY = 5 # seconds
function Install-Requirements {
    param (
        [Parameter(Mandatory=$true)]
        [string]$requirementsFile,
        [Parameter(Mandatory=$false)]
        [switch]$ForceUpdate
    )

    $originalErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    
    if (-not (Test-Path $requirementsFile)) {
        $errorMessage = "Requirements file not found: $($requirementsFile)"

        throw $errorMessage
    }
    
    $retry = 0
    $success = $false
    try {
        while (-not $success -and $retry -lt $MAX_RETRIES) {
            try {
                Write-Host "Attempting to install requirements from $requirementsFile (Attempt $($retry + 1) of $MAX_RETRIES)"
                
                $pipArgs = @()
                if ($ForceUpdate) { $pipArgs += "-U" }
                $pipArgs += @("-r", $requirementsFile)
                
                python -m pip install $pipArgs
                $success = $true
                Write-Host "Installation completed successfully."
            }
            catch {
                $retry++
                if ($retry -lt $MAX_RETRIES) {
                    Write-Warning "Installation failed. Retrying in $RETRY_DELAY seconds... Error: $_"
                    Start-Sleep -Seconds $RETRY_DELAY
                } else {
                    Write-Error "Failed to install requirements after $MAX_RETRIES attempts. Last error: $_"
                    return $false
                }
            }
        }
    } finally {
        $ErrorActionPreference = $originalErrorActionPreference
    }
    return $true
}

function Install-PythonDependencies {
    param (
        [string[]]$options
    )

    Check-CondaEnv
    Write-Host "Installing Python dependencies"

    python -m pip install -U pip=="$PIP_VER"
    python -m pip install -U -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt"
    if ($options -contains "with-unit-test") {
        Install-Requirements -ForceUpdate "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_test.txt"
    }

    if ($options -contains "with-cuda") {
        $TF_ARCH_NAME = "tensorflow"
        $TF_ARCH_DISABLE_NAME = "tensorflow-cpu"
        $CUDA_VER = (nvcc --version | Select-String "release ").ToString() -replace '.*release (\d+)\.(\d+).*','$1$2'
        $TORCH_GLNX = "torch==${TORCH_VER}+cu${CUDA_VER}"
    } else {
        if ($IsMacOS) {
            $TF_ARCH_NAME = "tensorflow"
            $TF_ARCH_DISABLE_NAME = "tensorflow"
        } else {
            $TF_ARCH_NAME = "tensorflow-cpu"
            $TF_ARCH_DISABLE_NAME = "tensorflow"
        }
        $TORCH_GLNX = "torch==${TORCH_VER}+cpu"
    }

    Install-Requirements "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements.txt"
    if ($options -contains "with-jupyter") {
        Install-Requirements "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_jupyter_build.txt"
    }

    if ($options -contains "with-tensorflow") {
        python -m pip uninstall --yes $TF_ARCH_DISABLE_NAME
        python -m pip install -U "${TF_ARCH_NAME}==${TENSORFLOW_VER}"
    }

    if ($options -contains "with-torch") {
        python -m pip install -U $TORCH_GLNX -f $TORCH_REPO_URL tensorboard
    }

    if ($options -contains "with-torch" -or $options -contains "with-tensorflow") {
        python -m pip install -U -c "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt" yapf
        # python -m pip install -U protobuf=="$PROTOBUF_VER"
        $output = & { 
            $ErrorActionPreference = 'Continue'
            python -m pip install -U protobuf=="$PROTOBUF_VER" 2>&1
        } | Out-String

        if ($LASTEXITCODE -ne 0) {
            if ($output -match "ERROR:" -and $output -notmatch "pip's dependency resolver does not currently take into account") {
                Write-Error "Install Failed: $output"
            } else {
                Write-Warning "Some warnigs found, but already done: $output"
            }
        } else {
            Write-Host "Install dependency finished!"
        }
    }

    if ($options -contains "purge-cache") {
        Write-Host "Purge pip cache"
        python -m pip cache purge
    }
}

function Build-GuiApp {
    param (
        [Parameter(ValueFromRemainingArguments=$true)]
        [string[]]$Arguments
    )

    Check-CondaEnv

    $PLUGIN_PYTHON = if ($env:PLUGIN_PYTHON) { $env:PLUGIN_PYTHON } else { "ON" }
    $BUILD_PYTHON_MODULE = if ($env:BUILD_PYTHON_MODULE) { $env:BUILD_PYTHON_MODULE } else { "ON" }
    $PLUGIN_PYTHON_COPY_MINIMAL_ENV = if ($env:PLUGIN_PYTHON_COPY_MINIMAL_ENV) { $env:PLUGIN_PYTHON_COPY_MINIMAL_ENV } else { "ON" }
    $PLUGIN_PYTHON_COPY_ENV = if ($env:PLUGIN_PYTHON_COPY_ENV) { $env:PLUGIN_PYTHON_COPY_ENV } else { "OFF" }
    # Test-build knobs (CI CUDA lane disables both — see build_win_app.ps1).
    $BUILD_UNIT_TESTS = if (-not [string]::IsNullOrEmpty($env:CI_BUILD_UNIT_TESTS)) { $env:CI_BUILD_UNIT_TESTS } else { "ON" }
    $AICORE_BUILD_TESTS = if (-not [string]::IsNullOrEmpty($env:CI_AICORE_BUILD_TESTS)) { $env:CI_AICORE_BUILD_TESTS } else { "ON" }

    if (Test-PythonReleaseDepsRequired) {
        Install-PythonReleaseDeps
    } else {
        Write-Host "Skipping Python release deps (PLUGIN_PYTHON/minimal env disabled)"
    }

    Write-Host "Building ACloudViewer gui app"
    $options = $Arguments -join "|"
    Write-Host "Using cmake: $(Get-Command cmake -ErrorAction SilentlyContinue)"
    cmake --version
    Write-Host "Now build GUI package..."
    Write-Host ""

    if ($env:DEVELOPER_BUILD -eq "OFF") {
        Write-Host "Building for a ACloudViewer GUI Release"
    }

    $PACKAGE = if ($options -match "package_installer") {
        Write-Host "Package installer is on"
        "ON"
    } else {
        Write-Host "Package installer is off"
        "OFF"
    }

    $WITH_GDAL = if ($options -match "with_gdal") {
        Write-Host "OPTION_USE_GDAL is on"
        "ON"
    } else {
        Write-Host "OPTION_USE_GDAL is off"
        "OFF"
    }

    $WITH_PCL_NURBS = if ($options -match "with_pcl_nurbs") {
        Write-Host "WITH_PCL_NURBS is on"
        "ON"
    } else {
        Write-Host "WITH_PCL_NURBS is off"
        "OFF"
    }

    $BUILD_WITH_CONDA = if ($options -match "with_conda") {
        Write-Host "BUILD_WITH_CONDA is on"
        "ON"
    } else {
        Write-Host "BUILD_WITH_CONDA is off"
        "OFF"
    }

    $BUILD_CUDA_MODULE = if ($options -match "with_cuda") {
        Write-Host "BUILD_CUDA_MODULE is on"
        "ON"
    } else {
        Write-Host "BUILD_CUDA_MODULE is off"
        "OFF"
    }

    # USE_QT6 comes from the workflow env (Windows CI ships Qt6 only); same knob as Build-PipPackage.
    $USE_QT6 = if ([string]::IsNullOrEmpty($env:USE_QT6)) { "OFF" } else { $env:USE_QT6 }
    Write-Host "USE_QT6 is $USE_QT6"

    Set-AicoreUseVulkanOption -Options $options
    Set-AicoreUseCudaOption -Options $options
    Set-AicoreBundleCudaRuntimeOption -Options $options
    Set-AicoreCpuAllVariantsOption -Options $options
    Import-ACloudViewerVulkanBuildEnv

    Write-Host ""
    Write-Host "Start building with ACloudViewer GUI..."
    
    New-Item -ItemType Directory -Force -Path "build"
    Push-Location "build"

    # Only use conda/system Eigen when a conda env (pinned eigen=3.4.*) is
    # active. Otherwise keep the ext_eigen download-build so non-conda builds
    # are unaffected. On the Windows CI runner conda is always set up, so this
    # reliably routes to the prebuilt Eigen instead of the ext_eigen
    # download/configure step that fails under MSVC.
    $useSystemEigen3 = if ($env:EIGEN_ROOT_DIR) { "ON" } else { "OFF" }

    $cmakeGuiOptions = @(
        "-DEIGEN3_ROOT_DIR=$env:EIGEN_ROOT_DIR",
        "-DUSE_SYSTEM_EIGEN3=$useSystemEigen3",
        "-DBUILD_SHARED_LIBS=$env:BUILD_SHARED_LIBS",
        "-DDEVELOPER_BUILD=$env:DEVELOPER_BUILD",
        "-DSTATIC_WINDOWS_RUNTIME=$env:STATIC_RUNTIME",
        "-DCMAKE_BUILD_TYPE=Release",
        # Pin the config list so multi-config generators (and any tool that
        # builds the "default" config) always produce Release artifacts.
        "-DCMAKE_CONFIGURATION_TYPES=Release",
        "-DUSE_QT6=$USE_QT6",
        "-DBUILD_UNIT_TESTS=$BUILD_UNIT_TESTS",
        "-DBUILD_JUPYTER_EXTENSION=OFF",
        "-DBUILD_LIBREALSENSE=OFF",
        "-DBUILD_AZURE_KINECT=OFF",
        "-DBUILD_PYTORCH_OPS=OFF",
        "-DBUILD_TENSORFLOW_OPS=OFF",
        "-DBUNDLE_CLOUDVIEWER_ML=OFF",
        "-DBUILD_BENCHMARKS=$(if ($env:CI_BUILD_BENCHMARKS) { $env:CI_BUILD_BENCHMARKS } else { 'ON' })",
        "-DBUILD_WEBRTC=OFF",
        "-DWITH_OPENMP=ON",
        "-DWITH_IPP=ON",
        "-DWITH_SIMD=ON",
        "-DWITH_PCL_NURBS=$WITH_PCL_NURBS",
        "-DUSE_VTK_BACKEND=ON",
        "-DUSE_SIMD=ON",
        "-DPACKAGE=$PACKAGE",
        "-DBUILD_OPENCV=ON",
        "-DBUILD_RECONSTRUCTION=ON",
        "-DBUILD_CUDA_MODULE=$BUILD_CUDA_MODULE",
        "-DBUILD_COMMON_CUDA_ARCHS=ON",
        "-DCVCORELIB_SHARED=ON",
        "-DCVCORELIB_USE_CGAL=ON", # for delaunay triangulation such as facet
        "-DCVCORELIB_USE_QT_CONCURRENT=ON", # for parallel processing
        "-DOPTION_USE_GDAL=$WITH_GDAL",
        "-DOPTION_USE_DXF_LIB=ON",
        "-DPLUGIN_IO_QDRACO=ON",
        "-DPLUGIN_IO_QLAS=ON",
        "-DPLUGIN_IO_QADDITIONAL=ON",
        "-DPLUGIN_IO_QCORE=ON",
        "-DPLUGIN_IO_QCSV_MATRIX=ON",
        "-DPLUGIN_IO_QE57=ON",
        "-DPLUGIN_IO_QMESH=ON",
        "-DPLUGIN_IO_QPDAL=OFF",
        "-DPLUGIN_IO_QPHOTOSCAN=ON",
        "-DPLUGIN_IO_QRDB=$env:BUILD_RIEGL",
        "-DPLUGIN_IO_QRDB_FETCH_DEPENDENCY=$env:BUILD_RIEGL",
        "-DPLUGIN_IO_QFBX=ON",
        "-DPLUGIN_IO_QSTEP=OFF",
        "-DPLUGIN_STANDARD_QCORK=ON",
        "-DPLUGIN_STANDARD_QJSONRPC=ON",
        "-DPLUGIN_STANDARD_QCLOUDLAYERS=ON",
        "-DPLUGIN_STANDARD_MASONRY_QAUTO_SEG=ON",
        "-DPLUGIN_STANDARD_MASONRY_QMANUAL_SEG=ON",
        "-DPLUGIN_STANDARD_QBROOM=ON",
        "-DPLUGIN_STANDARD_QANIMATION=ON",
        "-DQANIMATION_WITH_FFMPEG_SUPPORT=ON",
        "-DPLUGIN_STANDARD_QCANUPO=ON",
        "-DPLUGIN_STANDARD_QCOLORIMETRIC_SEGMENTER=ON",
        "-DPLUGIN_STANDARD_QCOMPASS=ON",
        "-DPLUGIN_STANDARD_QCSF=ON",
        "-DPLUGIN_STANDARD_QFACETS=ON",
        "-DPLUGIN_STANDARD_QHOUGH_NORMALS=ON",
        "-DPLUGIN_STANDARD_QM3C2=ON",
        "-DPLUGIN_STANDARD_QMPLANE=ON",
        "-DPLUGIN_STANDARD_QPCL=ON",
        "-DPLUGIN_STANDARD_QPCV=ON",
        "-DPLUGIN_STANDARD_QPOISSON_RECON=ON",
        "-DPLUGIN_STANDARD_QRANSAC_SD=ON",
        "-DPLUGIN_STANDARD_QSRA=ON",
        "-DPLUGIN_STANDARD_3DMASC=ON",
        "-DPLUGIN_STANDARD_QTREEISO=ON",
        "-DPLUGIN_STANDARD_QVOXFALL=ON",
        "-DPLUGIN_STANDARD_G3POINT=ON",
        "-DPLUGIN_STANDARD_QSIBR=ON",
        "-DAICore_ENABLED=ON",
        "-DAICore_BUILD_TESTS=$AICORE_BUILD_TESTS",
        "-DAICore_USE_VULKAN=$($env:AICore_USE_VULKAN)",
        "-DAICore_USE_CUDA=$($env:AICore_USE_CUDA)",
        "-DAICore_BUNDLE_CUDA_RUNTIME=$($env:AICore_BUNDLE_CUDA_RUNTIME)",
        "-DAICore_CPU_ALL_VARIANTS=$($env:AICore_CPU_ALL_VARIANTS)",
        "-DPLUGIN_STANDARD_QDA3=ON",
        "-DPLUGIN_STANDARD_QDEEPLSD=ON",
        "-DPLUGIN_STANDARD_QFACEDETECT=ON",
        "-DPLUGIN_STANDARD_QFREESPLATTER=ON",
        "-DPLUGIN_STANDARD_QLIGHTGLUE=ON",
        "-DPLUGIN_STANDARD_QRFDETR=ON",
        "-DPLUGIN_STANDARD_QRMBG=ON",
        "-DPLUGIN_STANDARD_QYOLO=ON",
        "-DPLUGIN_STANDARD_QSAM3=ON",
        "-DPLUGIN_STANDARD_QSAM3D=ON",
        "-DPLUGIN_STANDARD_QTRELLIS=ON",
        "-DPLUGIN_STANDARD_QGKD=ON",
        "-DPLUGIN_STANDARD_QOCR=ON",
        "-DPLUGIN_STANDARD_QRAM=ON",
        "-DPLUGIN_STANDARD_QRELATEANYTHING=ON",
        "-DPLUGIN_STANDARD_QLINGBOTMAP=ON",
        "-DPLUGIN_STANDARD_QANYLABELING=ON",
        "-DBUILD_SPIRULA=ON",
        "-DPLUGIN_STANDARD_QSPIRULA=ON",
        "-DPLUGIN_STANDARD_QMULTIVIEWRECON=ON",
        "-DPLUGIN_STANDARD_QOPENPCDET=ON",
        "-DPLUGIN_STANDARD_QINSTANTMESH=ON",
        "-DPLUGIN_STANDARD_QVLXSEEK=ON",
        "-DPLUGIN_STANDARD_QWEVISONE=ON",
        "-DPLUGIN_STANDARD_QQUERYSPLAT=ON",
        "-DPLUGIN_PYTHON=ON",
        "-DBUILD_PYTHON_MODULE=ON",
        "-DBUILD_WITH_CONDA=$BUILD_WITH_CONDA",
        "-DCONDA_PREFIX=$env:CONDA_PREFIX",
        "-DCMAKE_PREFIX_PATH=$env:CONDA_LIB_DIR",
        "-DCMAKE_INSTALL_PREFIX=$env:CLOUDVIEWER_INSTALL_DIR"
    )

    # CUDA architectures: always the repo default (BUILD_COMMON_CUDA_ARCHS
    # full matrix). Do not add a CI override here — shipped installers must
    # keep their full GPU compatibility (see note in windows.yml).

    # Optional compile-cache launcher (CI-only hook; cold runs leave it unset
    # for a vanilla from-scratch build). ExternalProject_CMAKE_ARGS forwards
    # all three launchers to VTK/OpenCV/COLMAP/ggml, nvcc included. The nvcc
    # path is gated, not assumed: on windows-2022 every *.cu.obj of the tree
    # (ExternalProject sub-build graphs included) was rebuilt bare and cached
    # with identical commands and parallelism, then adjudicated
    # byte/instruction-wise over COFF, cubin and PTX with zero cache misses.
    # Evidence: objects from run 40503002099, adjudicated by run 40677327810.
    # The measured gain is that nvcc phase alone, not a whole-CI speedup.
    if (-not [string]::IsNullOrEmpty($env:CLOUDVIEWER_COMPILER_LAUNCHER)) {
        Write-Host "Compile cache launcher: $env:CLOUDVIEWER_COMPILER_LAUNCHER"
        $cmakeGuiOptions += "-DCMAKE_C_COMPILER_LAUNCHER=$env:CLOUDVIEWER_COMPILER_LAUNCHER"
        $cmakeGuiOptions += "-DCMAKE_CXX_COMPILER_LAUNCHER=$env:CLOUDVIEWER_COMPILER_LAUNCHER"
        $cmakeGuiOptions += "-DCMAKE_CUDA_COMPILER_LAUNCHER=$env:CLOUDVIEWER_COMPILER_LAUNCHER"
    }

    Write-Host ""
    Write-Host "Running cmake $($cmakeGuiOptions -join ' ') .."
    $generatorArgs = Get-CMakeGeneratorArgs
    Invoke-CMakeStage -Name "app-$BUILD_CUDA_MODULE-configure" -CMakeArgs (@($generatorArgs) + $cmakeGuiOptions + @(".."))
    if ($LASTEXITCODE -ne 0) {
        Pop-Location
        throw "cmake configure failed with exit code $LASTEXITCODE"
    }

    Write-Host ""
    Write-Host "Build & install ACloudViewer..."
    
    Invoke-CMakeStage -Name "app-$BUILD_CUDA_MODULE-build" -CMakeArgs @("--build", ".", "--config", "Release", "--verbose", "--parallel", "$env:NPROC")
    if ($LASTEXITCODE -ne 0) {
        Pop-Location
        throw "cmake --build failed with exit code $LASTEXITCODE"
    }

    Invoke-CMakeStage -Name "app-$BUILD_CUDA_MODULE-install-and-package" -CMakeArgs @("--install", ".", "--config", "Release", "--verbose")
    if ($LASTEXITCODE -ne 0) {
        Pop-Location
        throw "cmake --install failed with exit code $LASTEXITCODE"
    }

    Write-Host ""
    Pop-Location
}

function Build-PipPackage {
    param (
        [string[]]$options
    )

    Check-CondaEnv
    Write-Host "Building CloudViewer wheel"
    
    $BUILD_FILAMENT_FROM_SOURCE = "OFF"
    $REAL_ML_SHELL_PATH = Join-Path $env:CLOUDVIEWER_ML_ROOT "set_cloudViewer_ml_root.sh"
    if ((Test-Path "$REAL_ML_SHELL_PATH") -and ($env:BUILD_TENSORFLOW_OPS -eq "ON" -or $env:BUILD_PYTORCH_OPS -eq "ON")) {
        Write-Host "CloudViewer-ML available at $env:CLOUDVIEWER_ML_ROOT. Bundling CloudViewer-ML in wheel."
        Push-Location $env:CLOUDVIEWER_ML_ROOT
        $currentBranch = git rev-parse --abbrev-ref HEAD
        if ($currentBranch -ne "main") {
            git show-ref --verify --quiet refs/heads/main
            if ($LASTEXITCODE -eq 0) {
                git checkout main 2>&1 | Out-Null
            } else {
                git checkout -b main 2>&1 | Out-Null
            }
        }
        Pop-Location
        $BUNDLE_CLOUDVIEWER_ML = "ON"
        # The packaging import guard loads the bundled ML modules as well.
        python -m pip install -r (Join-Path $env:CLOUDVIEWER_ML_ROOT "requirements.txt")
        if ($LASTEXITCODE -ne 0) {
            throw "CloudViewer-ML runtime dependency install failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Host "CloudViewer-ML not available."
        $BUNDLE_CLOUDVIEWER_ML = "OFF"
    }

    if ($env:DEVELOPER_BUILD -eq "OFF") {
        Write-Host "Building for a new CloudViewer release"
    }

    $BUILD_AZURE_KINECT = if ($options -contains "build_azure_kinect") {
        Write-Host "Azure Kinect enabled in Python wheel."
        "ON"
    } else {
        Write-Host "Azure Kinect disabled in Python wheel."
        "OFF"
    }

    $BUILD_LIBREALSENSE = if ($options -contains "build_realsense") {
        Write-Host "Realsense enabled in Python wheel."
        "ON"
    } else {
        Write-Host "Realsense disabled in Python wheel."
        "OFF"
    }

    $BUILD_JUPYTER_EXTENSION = if ($options -contains "build_jupyter") {
        Write-Host "Building Jupyter extension in Python wheel."
        "ON"
    } else {
        Write-Host "Jupyter extension disabled in Python wheel."
        "OFF"
    }

    $BUILD_WITH_CONDA = if ($options -contains "with_conda") {
        Write-Host "BUILD_WITH_CONDA is on"
        "ON"
    } else {
        Write-Host "BUILD_WITH_CONDA is off"
        "OFF"
    }

    $BUILD_PYTORCH_OPS = if ($options -contains "with_torch") {
        Write-Host "BUILD_PYTORCH_OPS is on"
        "ON"
    } else {
        Write-Host "BUILD_PYTORCH_OPS is off"
        "OFF"
    }

    $BUILD_TENSORFLOW_OPS = if ($options -contains "with_tensorflow") {
        Write-Host "BUILD_TENSORFLOW_OPS is on"
        "ON"
    } else {
        Write-Host "BUILD_TENSORFLOW_OPS is off"
        "OFF"
    }

    $BUILD_CUDA_MODULE = if ($options -match "with_cuda") {
        Write-Host "BUILD_CUDA_MODULE is on"
        "ON"
    } else {
        Write-Host "BUILD_CUDA_MODULE is off"
        "OFF"
    }

    # USE_QT6 comes from the workflow env (Windows CI ships Qt6 only); default Qt5 for local runs.
    $USE_QT6 = if ([string]::IsNullOrEmpty($env:USE_QT6)) { "OFF" } else { $env:USE_QT6 }
    Write-Host "USE_QT6 is $USE_QT6"

    Set-AicoreUseVulkanOption -Options ($options -join "|")
    Set-AicoreUseCudaOption -Options ($options -join "|")
    Set-AicoreBundleCudaRuntimeOption -Options ($options -join "|")
    Set-AicoreCpuAllVariantsOption -Options ($options -join "|")
    Import-ACloudViewerVulkanBuildEnv

    Write-Host "`nBuilding with CPU only..."
    
    New-Item -ItemType Directory -Force -Path "build"
    Push-Location "build"

    $cmakeOptions = @(
        "-DBUILD_SHARED_LIBS=$env:BUILD_SHARED_LIBS",
        "-DDEVELOPER_BUILD=$env:DEVELOPER_BUILD",
        "-DCMAKE_BUILD_TYPE=Release",
        # Pin the config list for multi-config generators (the wheel CI uses
        # Ninja Multi-Config so the sccache launcher is honored): without it
        # CMAKE_BUILD_TYPE is ignored, the 3rdparty ExternalProject args see
        # an empty config, and the default four-configuration set gets
        # registered. Same pin as Build-GuiApp.
        "-DCMAKE_CONFIGURATION_TYPES=Release",
        "-DUSE_QT6=$USE_QT6",
        "-DUSE_SYSTEM_EIGEN3=ON", # fix gdi32 in hwloc - not found
        "-DBUILD_AZURE_KINECT=$BUILD_AZURE_KINECT",
        "-DBUILD_LIBREALSENSE=$BUILD_LIBREALSENSE",
        "-DBUILD_UNIT_TESTS=ON",
        "-DBUILD_BENCHMARKS=OFF",
        "-DUSE_SIMD=ON",
        "-DWITH_SIMD=ON",
        "-DWITH_OPENMP=ON",
        "-DWITH_IPP=ON",
        "-DCVCORELIB_SHARED=ON",
        "-DCVCORELIB_USE_CGAL=ON", # for delaunay triangulation such as facet
        "-DCVCORELIB_USE_QT_CONCURRENT=ON", # for parallel processing
        "-DUSE_VTK_BACKEND=OFF",
        "-DAICore_ENABLED=ON",
        "-DAICore_BUILD_TESTS=ON",
        "-DAICore_USE_VULKAN=$($env:AICore_USE_VULKAN)",
        "-DAICore_USE_CUDA=$($env:AICore_USE_CUDA)",
        "-DAICore_BUNDLE_CUDA_RUNTIME=$($env:AICore_BUNDLE_CUDA_RUNTIME)",
        "-DAICore_CPU_ALL_VARIANTS=$($env:AICore_CPU_ALL_VARIANTS)",
        "-DBUILD_RECONSTRUCTION=ON",
        "-DBUILD_PYTORCH_OPS=$BUILD_PYTORCH_OPS",
        "-DBUILD_TENSORFLOW_OPS=$BUILD_TENSORFLOW_OPS",
        "-DBUNDLE_CLOUDVIEWER_ML=$BUNDLE_CLOUDVIEWER_ML",
        "-DBUILD_JUPYTER_EXTENSION=$BUILD_JUPYTER_EXTENSION",
        "-DBUILD_FILAMENT_FROM_SOURCE=$BUILD_FILAMENT_FROM_SOURCE",
        "-DBUILD_WITH_CONDA=$BUILD_WITH_CONDA",
        "-DCONDA_PREFIX=$env:CONDA_PREFIX",
        "-DCMAKE_PREFIX_PATH=$env:CONDA_LIB_DIR",
        "-DCMAKE_INSTALL_PREFIX=$env:CLOUDVIEWER_INSTALL_DIR"
    )

    # Optional compile-cache launcher (CI-only hook, same policy as
    # Build-GuiApp; applies to both the CPU and the CUDA reconfigure passes).
    if (-not [string]::IsNullOrEmpty($env:CLOUDVIEWER_COMPILER_LAUNCHER)) {
        Write-Host "Compile cache launcher: $env:CLOUDVIEWER_COMPILER_LAUNCHER"
        $cmakeOptions += "-DCMAKE_C_COMPILER_LAUNCHER=$env:CLOUDVIEWER_COMPILER_LAUNCHER"
        $cmakeOptions += "-DCMAKE_CXX_COMPILER_LAUNCHER=$env:CLOUDVIEWER_COMPILER_LAUNCHER"
        $cmakeOptions += "-DCMAKE_CUDA_COMPILER_LAUNCHER=$env:CLOUDVIEWER_COMPILER_LAUNCHER"
    }

    Write-Host "Executing cmake command..."
    $generatorArgs = Get-CMakeGeneratorArgs
    Invoke-CMakeStage -Name "wheel-CPU-configure" -CMakeArgs (@($generatorArgs) + @("-DBUILD_CUDA_MODULE=OFF") + $cmakeOptions + @(".."))
    if ($LASTEXITCODE -ne 0) {
        Pop-Location
        throw "cmake configure (CPU) failed with exit code $LASTEXITCODE"
    }

    Write-Host "`nPackaging CloudViewer CPU pip package..."
    Invoke-CMakeStage -Name "wheel-CPU-build-and-package" -CMakeArgs @("--build", ".", "--target", "pip-package", "--config", "Release", "--parallel", "$env:NPROC")
    if ($LASTEXITCODE -ne 0) {
        Pop-Location
        throw "cmake --build (CPU pip-package) failed with exit code $LASTEXITCODE"
    }
    Write-Host "Finish make pip-package for cpu"

    Write-Host "Backup lib/python_package/pip_package/cloudviewer*.whl to build path"
    Write-Host "Listing contents of lib/python_package/pip_package/ directory:"
    Get-ChildItem lib/python_package/pip_package/ -Force | Format-Table -AutoSize
    Move-Item lib/python_package/pip_package/cloudviewer*.whl . -Force

    if ($BUILD_CUDA_MODULE -eq "ON") {
        Write-Host "`nInstalling CUDA versions of TensorFlow and PyTorch..."
        Install-PythonDependencies -options "with-cuda","with-torch","purge-cache"

        Write-Host "`nBuilding with CUDA..."
        $rebuild_list = @(
            "bin",
            "lib/Release/*.lib",
            "lib/_build_config.py",
            # "libs",
            "lib/ml"
        )

        Write-Host "`nRemoving CPU compiled files / folders: $rebuild_list"
        foreach ($item in $rebuild_list) {
            Remove-Item $item -Recurse -Force -ErrorAction SilentlyContinue
        }

        Write-Host "Executing cmake command with CUDA..."
        Invoke-CMakeStage -Name "wheel-CUDA-configure" -CMakeArgs (@("-DBUILD_CUDA_MODULE=ON", "-DBUILD_COMMON_CUDA_ARCHS=ON") + $cmakeOptions + @(".."))
        if ($LASTEXITCODE -ne 0) {
            Pop-Location
            throw "cmake configure (CUDA) failed with exit code $LASTEXITCODE"
        }

        Write-Host "`ncmake --build with cuda..."
        Invoke-CMakeStage -Name "wheel-CUDA-build-and-package" -CMakeArgs @("--build", ".", "--target", "pip-package", "--config", "Release", "--parallel", "$env:NPROC")
        if ($LASTEXITCODE -ne 0) {
            Pop-Location
            throw "cmake --build (CUDA pip-package) failed with exit code $LASTEXITCODE"
        }
        Write-Host "Finish cmake --build with cuda"
    }

    Write-Host "Restore cloudviewer*.whl from build path"
    Move-Item cloudviewer*.whl lib/python_package/pip_package/ -Force
    Write-Host "Listing contents of lib/python_package/pip_package/ directory:"
    Get-ChildItem lib/python_package/pip_package/ -Force | Format-Table -AutoSize

    Pop-Location
}

function Test-Wheel {
    param (
        [Parameter(Mandatory=$true, Position=0)]
        [ValidateScript({Test-Path $_})]
        [string]$wheel_path
    )

    python -m venv cloudViewer_test.venv
    & .\cloudViewer_test.venv\Scripts\Activate.ps1

    python -m pip install -U pip==$env:PIP_VER
    python -m pip install -U -r "${CLOUDVIEWER_SOURCE_ROOT}/python/requirements_build.txt" wheel setuptools

    Write-Host "Using python: $(Get-Command python | Select-Object -ExpandProperty Source)"
    python --version
    Write-Host "Using pip: "
    python -m pip --version

    Write-Host "Installing CloudViewer wheel $wheel_path in virtual environment..."
    # Uninstall cloudViewer if already installed to ensure clean installation
    $cloudViewerInstalled = $false
    try {
        python -c "import cloudViewer" 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $cloudViewerInstalled = $true
        }
    } catch {
        $cloudViewerInstalled = $false
    }
    if ($cloudViewerInstalled) {
        Write-Host "cloudViewer is already installed, uninstalling first..."
        python -m pip uninstall --yes cloudviewer cloudviewer-cpu 2>&1 | Out-Null
    }
    python -m pip install $wheel_path

    python -W default -c "import cloudViewer; print('Installed:', cloudViewer); print('BUILD_CUDA_MODULE: ', cloudViewer._build_config['BUILD_CUDA_MODULE'])"
    python -W default -c "import cloudViewer; print('CUDA available: ', cloudViewer.core.cuda.is_available())"
    python -W default -c "import cloudViewer as cv; enabled=cv._build_config.get('AICore_ENABLED', False); devices=cv.aicore.devices() if enabled else []; ids={d['id'] for d in devices}; assert not enabled or (cv.aicore.is_device_available('cpu') and 'cpu' in ids and 'blas' not in ids); assert not enabled or (callable(cv.aicore.prepare_examples) and callable(cv.aicore.run_examples)); print('AICore devices:', devices)"
    python -W default -c "import pathlib, cloudViewer as cv; root=pathlib.Path(cv.__file__).resolve().parent/'lib'; bc=cv._build_config; vulkan=list(root.glob('*ggml-vulkan*')); cuda=list(root.glob('*ggml-cuda*')); assert not bc.get('AICore_VULKAN_ENABLED',False) or vulkan, f'ggml Vulkan missing from {root}'; assert not bc.get('AICore_CUDA_ENABLED',False) or cuda, f'ggml CUDA missing from {root}'; print('AICore backends: Vulkan=%s CUDA=%s' % (vulkan, cuda))"

    Write-Host ""
    $HAVE_PYTORCH_OPS = $false
    $HAVE_TENSORFLOW_OPS = $false

    # Check if PyTorch Ops are built
    python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_PYTORCH_OPS'])"
    if ($LASTEXITCODE -eq 0) {
        $HAVE_PYTORCH_OPS = $true
        Write-Host "BUILD_PYTORCH_OPS: ON"
    } else {
        Write-Host "BUILD_PYTORCH_OPS: OFF"
    }

    # Check if TensorFlow Ops are built
    python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_TENSORFLOW_OPS'])"
    if ($LASTEXITCODE -eq 0) {
        $HAVE_TENSORFLOW_OPS = $true
        Write-Host "BUILD_TENSORFLOW_OPS: ON"
    } else {
        Write-Host "BUILD_TENSORFLOW_OPS: OFF"
    }
    Write-Host ""

    $CLOUDVIEWER_ML_ROOT = [System.IO.Path]::GetFullPath("$env:CLOUDVIEWER_ML_ROOT")
    
    # Install and test PyTorch Ops if built
    if ($HAVE_PYTORCH_OPS) {
        $Requirements_Path = Join-Path $CLOUDVIEWER_ML_ROOT "requirements-torch.txt"
        Install-Requirements $Requirements_Path
        python -W default -c "import cloudViewer.ml.torch; print('PyTorch Ops library loaded:', cloudViewer.ml.torch._loaded)"
    }

    # Install and test TensorFlow Ops if built
    if ($HAVE_TENSORFLOW_OPS) {
        $Requirements_Path = Join-Path $CLOUDVIEWER_ML_ROOT "requirements-tensorflow.txt"
        Install-Requirements $Requirements_Path
        python -W default -c "import cloudViewer.ml.tf.ops; print('TensorFlow Ops library loaded:', cloudViewer.ml.tf.ops)"
    }

    # Test importing both libraries in different orders if both are built
    if ($HAVE_PYTORCH_OPS -and $HAVE_TENSORFLOW_OPS) {
        Write-Host ""
        Write-Host "Importing TensorFlow and torch in the reversed order"
        python -W default -c "import tensorflow as tf; import torch; import cloudViewer.ml.torch as o3d"
        Write-Host "Importing TensorFlow and torch in the normal order"
        python -W default -c "import cloudViewer.ml.torch as o3d; import tensorflow as tf; import torch"
    }

    deactivate
}

function Run-PythonTests {
    param (
        [Parameter(Mandatory=$false)]
        [string]$wheel_path = ""
    )

    # Create venv if it doesn't exist
    if (-not (Test-Path "cloudViewer_test.venv")) {
        Write-Host "Creating virtual environment cloudViewer_test.venv..."
        python -m venv cloudViewer_test.venv
    }
    
    # Activate venv
    & .\cloudViewer_test.venv\Scripts\Activate.ps1
    
    # Install test requirements
    python -m pip install -U pip
    $testReqPath = Join-Path $CLOUDVIEWER_SOURCE_ROOT "python\requirements_test.txt"
    Install-Requirements $testReqPath
    
    # Install cloudViewer if not already installed
    $cloudViewerInstalled = $false
    try {
        python -c "import cloudViewer" 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $cloudViewerInstalled = $true
        }
    } catch {
        $cloudViewerInstalled = $false
    }
    
    # Install cloudViewer from wheel if provided
    if ($wheel_path) {
        # Uninstall cloudViewer if already installed to ensure clean installation
        if ($cloudViewerInstalled) {
            Write-Host "cloudViewer is already installed, uninstalling first..."
            python -m pip uninstall --yes cloudviewer cloudviewer-cpu 2>&1 | Out-Null
        }
        python -m pip install $wheel_path
    } elseif (-not $cloudViewerInstalled) {
        Write-Warning "cloudViewer not installed and no wheel_path provided. Tests may fail."
    }
    
    Write-Host "Add --randomly-seed=SEED to the test command to reproduce test order."
    $testPath = Join-Path $CLOUDVIEWER_SOURCE_ROOT "python\test"
    $pytestArgs = @($testPath)
    
    # Check if ML ops should be tested by checking build configuration
    # This checks the actual installed cloudViewer package, not environment variables
    $HAVE_PYTORCH_OPS = $false
    $HAVE_TENSORFLOW_OPS = $false
    try {
        python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_PYTORCH_OPS'])" 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $HAVE_PYTORCH_OPS = $true
        }
    } catch {
        $HAVE_PYTORCH_OPS = $false
    }
    
    try {
        python -c "import sys, cloudViewer; sys.exit(not cloudViewer._build_config['BUILD_TENSORFLOW_OPS'])" 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $HAVE_TENSORFLOW_OPS = $true
        }
    } catch {
        $HAVE_TENSORFLOW_OPS = $false
    }
    
    if (-not $HAVE_PYTORCH_OPS -and -not $HAVE_TENSORFLOW_OPS) {
        Write-Host "ML Ops not built, skipping ml_ops tests"
        $mlOpsPath = Join-Path $CLOUDVIEWER_SOURCE_ROOT "python\test\ml_ops"
        $pytestArgs += @("--ignore", $mlOpsPath)
    } else {
        Write-Host "ML Ops built (PyTorch: $HAVE_PYTORCH_OPS, TensorFlow: $HAVE_TENSORFLOW_OPS), including ml_ops tests"
    }
    
    # Run pytest with verbose output
    Write-Host "======================================================================"
    Write-Host "Running Python Unit Tests"
    Write-Host "======================================================================"
    python -m pytest -v @pytestArgs
    $pytestResult = $LASTEXITCODE
    
    Write-Host ""
    if ($pytestResult -eq 0) {
        Write-Host "======================================================================"
        Write-Host "Python Unit Tests: PASSED"
        Write-Host "======================================================================"
    } else {
        Write-Host "======================================================================"
        Write-Host "Python Unit Tests: FAILED (exit code: $pytestResult)"
        Write-Host "======================================================================"
    }
    
    deactivate
    
    return $pytestResult
}

function Install-MesaSoftwareGL {
    param ([string]$Destination)
    # Headless Windows runners expose no GPU OpenGL 3.2, so VTK Render() in the
    # hardware-selection tests access-violates. Deploy a pinned Mesa3D llvmpipe
    # opengl32.dll (+ its sole dependency libgallium_wgl.dll) next to the test
    # binaries. The import closure was verified: opengl32.dll -> libgallium_wgl.dll
    # -> system DLLs only; the d3d12 compiler DLLs are not needed for llvmpipe.
    $version = "26.3.1"
    $sha256 = "64e84cf13d67dd354640bf443ed0445e6a83afd06a5729f0750b3744d633b3f1"
    $url = "https://github.com/pal1000/mesa-dist-win/releases/download/$version/mesa3d-$version-release-msvc.7z"
    $gl = Join-Path $Destination "opengl32.dll"
    $gallium = Join-Path $Destination "libgallium_wgl.dll"
    if ((Test-Path $gl) -and (Test-Path $gallium)) { return }
    $cacheRoot = if ($env:ACLOUDVIEWER_LOCAL_ROOT) { $env:ACLOUDVIEWER_LOCAL_ROOT } else { Join-Path $env:LOCALAPPDATA "acloudviewer" }
    $cache = Join-Path $cacheRoot "mesa-$version"
    New-Item -ItemType Directory -Force -Path $cache | Out-Null
    $archive = Join-Path $cache "mesa3d-$version-release-msvc.7z"
    if (-not (Test-Path $archive)) {
        Write-Host "Downloading Mesa3D $version software OpenGL"
        Invoke-WebRequest -Uri $url -OutFile $archive -UseBasicParsing
    }
    $hash = (Get-FileHash -Algorithm SHA256 $archive).Hash.ToLower()
    if ($hash -ne $sha256) { throw "Mesa3D archive SHA-256 mismatch: $hash" }
    $sevenZip = "C:\Program Files\7-Zip\7z.exe"
    if (-not (Test-Path $sevenZip)) { $sevenZip = (Get-Command 7z -ErrorAction SilentlyContinue).Source }
    if (-not $sevenZip) { throw "7-Zip not found for Mesa3D extraction" }
    & $sevenZip x -y "-o$cache" $archive x64/opengl32.dll x64/libgallium_wgl.dll | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Mesa3D extraction failed" }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Copy-Item (Join-Path $cache "x64/opengl32.dll") $gl -Force
    Copy-Item (Join-Path $cache "x64/libgallium_wgl.dll") $gallium -Force
}

function Run-CppUnitTests {
    param ([string]$Config = "Release", [string]$GtestExclude = "")
    $buildDir = Join-Path $CLOUDVIEWER_SOURCE_ROOT "build"
    $entry = Join-Path $CLOUDVIEWER_SOURCE_ROOT "tests/Run.cmake"
    $previousFilter = $env:GTEST_FILTER
    $previousShuffle = $env:GTEST_SHUFFLE
    $previousTmp = $env:TMP
    $previousTemp = $env:TEMP
    $previousGallium = $env:GALLIUM_DRIVER
    try {
        # GitHub runners expose TMP as an 8.3 short path (RUNNER~1). Python's
        # Path.resolve() expands it to the long form, so tempfile-based contract
        # tests mismatch their own expectations. Normalize TMP/TEMP to the long
        # path once so every child process agrees on a single spelling.
        $fso = New-Object -ComObject Scripting.FileSystemObject
        if ($env:TMP) { $env:TMP = $fso.GetFolder($env:TMP).Path }
        if ($env:TEMP) { $env:TEMP = $fso.GetFolder($env:TEMP).Path }
        # The unified gate includes Python contract tests; provide their declared
        # dependencies with the same interpreter CMake configured. torch comes
        # from the CPU index to avoid the multi-GB CUDA wheel on this CPU cell.
        $py = "python"
        $cacheFile = Join-Path $buildDir "CMakeCache.txt"
        if (Test-Path $cacheFile) {
            $m = Select-String -Path $cacheFile -Pattern '^Python3_EXECUTABLE:FILEPATH=(.+)$' | Select-Object -First 1
            if ($m) { $py = $m.Matches[0].Groups[1].Value }
        }
        & $py -m pip install -r (Join-Path $CLOUDVIEWER_SOURCE_ROOT "python/requirements_test.txt")
        if ($LASTEXITCODE -ne 0) { throw "Python test dependency install failed" }
        & $py -m pip install "torch==$TORCH_VER" --index-url https://download.pytorch.org/whl/cpu
        if ($LASTEXITCODE -ne 0) { throw "torch CPU install failed" }
        # The Render()-exercising regression tests live in bin/plugin_test/<cfg>
        # (cloudviewer_set_bin_runtime_output_directory); opengl32.dll must sit
        # next to the test executable to win the loader search.
        Install-MesaSoftwareGL -Destination (Join-Path $buildDir "bin/plugin_test/$Config")
        $env:GALLIUM_DRIVER = "llvmpipe"
        if (-not $env:GTEST_SHUFFLE) { $env:GTEST_SHUFFLE = "1" }
        if ($env:LOW_MEM_USAGE -eq "ON") {
            $env:GTEST_FILTER = "-*Reduce*Sum*"
        } elseif ($GtestExclude) {
            $env:GTEST_FILTER = "-$GtestExclude"
        }
        & cmake "-DBUILD_DIR=$buildDir" "-DCONFIG=$Config" -P $entry
        if ($LASTEXITCODE -ne 0) { throw "Unified C++ test gate failed" }
    } finally {
        $env:GTEST_FILTER = $previousFilter
        $env:GTEST_SHUFFLE = $previousShuffle
        $env:TMP = $previousTmp
        $env:TEMP = $previousTemp
        $env:GALLIUM_DRIVER = $previousGallium
    }
}

function Run-AllTests {
    param (
        [Parameter(Mandatory=$false)]
        [string]$wheel_path = "",
        [Parameter(Mandatory=$false)]
        [string]$Config = "Release"
    )

    Write-Host "======================================================================"
    Write-Host "Running All Tests (C++ and Python)"
    Write-Host "======================================================================"
    Write-Host ""
    
    $cppResult = 0
    $pythonResult = 0
    
    # Run C++ tests if BUILD_UNIT_TESTS is ON
    Run-CppUnitTests -Config $Config
    $cppResult = $LASTEXITCODE
    
    # Run Python tests if venv exists or can be created
    $venvPath = Join-Path $CLOUDVIEWER_SOURCE_ROOT "cloudViewer_test.venv"
    if ((Test-Path $venvPath) -or (Get-Command python -ErrorAction SilentlyContinue)) {
        Run-PythonTests -wheel_path $wheel_path
        $pythonResult = $LASTEXITCODE
    } else {
        Write-Host "Skipping Python tests: Python environment not available"
        Write-Host ""
    }
    
    # Summary
    Write-Host ""
    Write-Host "======================================================================"
    Write-Host "Test Summary"
    Write-Host "======================================================================"
    $cppStatus = if ($cppResult -eq 0) { "PASSED" } else { "FAILED" }
    $pythonStatus = if ($pythonResult -eq 0) { "PASSED" } else { "FAILED" }
    Write-Host "C++ Tests:    $cppStatus"
    Write-Host "Python Tests: $pythonStatus"
    Write-Host "======================================================================"
    
    # Return non-zero if any test failed
    if ($cppResult -ne 0 -or $pythonResult -ne 0) {
        return 1
    }
    return 0
}
