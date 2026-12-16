# Building ACloudViewer from Source

Complete guide for building ACloudViewer from source code on Windows, Linux, and macOS.

---

## 🚀 Quick Start

**Choose your platform and follow the detailed build guide:**

| Platform | Complete Build Guide | Quick Build Script |
|----------|---------------------|-------------------|
| 🪟 **Windows** | **[Windows Build Guide →](docs/guides/compiling_doc/compiling-cloudviewer-windows.md)** | `python scripts/build_win.py` |
| 🐧 **Linux (Docker)** | **[Linux Build Guide →](docs/guides/compiling_doc/compiling-cloudviewer-linux.md)** | `./docker/build-release.sh` |
| 🐧 **Linux (Docker + Conda)** | **[Linux Build Guide →](docs/guides/compiling_doc/compiling-cloudviewer-linux.md)** | `./docker/build-release-conda.sh` |
| 🐧 **Linux (Local, one-click)** | **[Linux Build Guide →](docs/guides/compiling_doc/compiling-cloudviewer-linux.md)** | `bash docs/guides/compiling_doc/setup_and_build_acloudviewer_linux.sh` |
| 🍎 **macOS** | **[macOS Build Guide →](docs/guides/compiling_doc/compiling-cloudviewer-macos.md)** | `./scripts/build_macos.sh` |

> 💡 **First time building?** The platform-specific guides include detailed setup instructions, dependency installation, and troubleshooting tips.
>
> 🐧 **Linux one-click script** runs end-to-end on a fresh Ubuntu machine: apt deps → pyenv Python 3.13 → Vulkan SDK env → VTK/PCL deps → qPythonRuntime requirements → CMake configure → build + `.run` installer. It is idempotent (re-running only redoes what is missing); see `--jobs N`, `--qt-dir DIR`, `--source-dir DIR`, `--prefix DIR`, `--skip-build` in the script header.
>
> 🐳 **Docker scripts** build inside pinned Ubuntu 22.04 containers (`build-release.sh` = pyenv/system path, `build-release-conda.sh` = `BUILD_WITH_CONDA=ON`); both require Docker and run from the repo root.

### Skip the Build: Install Prebuilt Binaries via npm

If you only want to **use** ACloudViewer (not develop it), the npm bootstrap installs the official release without compiling anything:

```bash
npm install -g @asher-1/acloudviewer   # installer bootstrap, requires Node.js >= 18
acloudviewer install                   # downloads + launches the installer for your platform
acloudviewer install --wheel           # alternative: install the Python cloudViewer wheel via pip (Python 3.10+)
```

- The npm package is an **installer bootstrap**: it fetches the official Windows/macOS/Linux installer (or Python wheel) from GitHub Releases and launches it — no source compilation on your machine.
- Published to npmjs.org (primary) and mirrored on GitHub Packages; details and troubleshooting in [npm/README.md](npm/README.md).
- No Node.js on the target machine? Download installers directly from the [Releases page](https://github.com/Asher-1/ACloudViewer/releases).

**Additional Resources:**
- 📚 **Comprehensive Reference**: [QUICKSTART.md](docs/guides/QUICKSTART.md) - Build options, environment setup, and advanced configuration
- 🤖 **Agent Integration**: [agent-integration/README.md](agent-integration/README.md) - JSON-RPC / MCP / CLI harness entry point for AI agent & automation development
- 🛠️ **Agent CLI Quick Reference**: [agent-integration/docs/CLI-QUICK-REFERENCE.md](agent-integration/docs/CLI-QUICK-REFERENCE.md) - One-page lookup for all `cli-anything-acloudviewer` commands (`[GUI]`/`[Headless]` tagged)
- 🔌 **JSON-RPC API**: [agent-integration/docs/JSON-RPC-API.md](agent-integration/docs/JSON-RPC-API.md) - JSON-RPC 2.0 over WebSocket (port 6001) for real-time GUI control

---

## 📋 System Requirements

### Supported Platforms

| Platform | Version | Compiler | Architecture |
|----------|---------|----------|--------------|
| **Windows** | 10/11 (64-bit) | Visual Studio 2022 | x64 |
| **Ubuntu** | 20.04, 22.04, 24.04 | GCC 9+, Clang 10+ | x64 |
| **macOS** | 13+ (Intel or Apple Silicon) | Xcode CLI (`xcode-select --install`) | ARM64 / x64 |

### Core Build Dependencies

**Required:**
- **CMake** 3.24 or newer (CI and supported developer toolchains use 3.31.8)
- **Python** 3.10+ (for build scripts)
- **Qt** 5.12+ or Qt 6.2+
- **C++17** compliant compiler

Qt6 builds do not require **Core5Compat**, which is an optional Qt Add-On.
Regular expressions use QtCore; named legacy codecs use native Windows services
or the system iconv implementation (provided by libc on Linux and libiconv on
macOS). The central compatibility API covers Qt6.0/6.1;
Qt6.2+ above remains the recommended full-application dependency baseline, not
an API lower bound or a claim of full Qt6 application acceptance.

**Recommended:**
- **Conda/Miniconda** (for dependency management)
- **CUDA** 12.0+ (for GPU acceleration)

---

## 🏗️ Build Targets

ACloudViewer supports multiple build configurations:

### Application Builds

```bash
# GUI Application (ACloudViewer)
cmake --build . --config Release --target ACloudViewer

# Viewer Application (CloudViewer)
cmake --build . --config Release --target CloudViewer

# Reconstruction Tools (COLMAP integration)
cmake --build . --config Release --target COLMAP
```

### Python Package

```bash
# Build Python package
make python-package

# Build and install pip wheel
make pip-package
make install-pip-package

# Uninstall
pip uninstall cloudViewer
```

### Full Install

```bash
# Install all components (binaries, plugins, resources)
cmake --build . --config Release --target install
```

---

## 🔧 CMake Configuration Options

### Core Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_SHARED_LIBS` | OFF | Build shared libraries instead of static |
| `BUILD_EXAMPLES` | ON | Build example programs |
| `BUILD_UNIT_TESTS` | OFF | Build unit tests |
| `BUILD_BENCHMARKS` | OFF | Unified root `benchmarks/`: CVViewer C++/Python, AICore performance/acceptance, numerical gates and A/B matrices; see [benchmarks/README.md](benchmarks/README.md) |
| `BUILD_PYTHON_MODULE` | ON | Build Python bindings (cloudViewer package) |
| `BUILD_GUI` | ON | Build GUI applications (ACloudViewer, CloudViewer) |
| `BUILD_RECONSTRUCTION` | OFF | Build COLMAP 3D reconstruction integration |
| `BUILD_DOCUMENTATION` | OFF | Build Doxygen + Sphinx documentation |

### CUDA & GPU Options

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_CUDA_MODULE` | OFF | Enable CUDA GPU acceleration |
| `BUILD_WITH_CUDA_STATIC` | ON | Use static CUDA libraries |
| `BUILD_COMMON_CUDA_ARCHS` | OFF | Build for common GPU architectures (for release) |
| `BUILD_CACHED_CUDA_MANAGER` | ON | Enable cached CUDA memory manager |

### Rendering & Visualization

| Option | Default | Description |
|--------|---------|-------------|
| `USE_VTK_BACKEND` | ON | Enable the App's VtkEngine renderer; wheel scripts set OFF while retaining VTK algorithms |
| `ENABLE_HEADLESS_RENDERING` | OFF | Use OSMesa for headless rendering (no GPU) |
| `USE_QT6` | OFF | Use Qt6 instead of Qt5 (requires Qt6 6.2+) |

### Performance & Optimization

| Option | Default | Description |
|--------|---------|-------------|
| `WITH_OPENMP` | ON | Enable OpenMP multi-threading |
| `WITH_IPP` | ON | Use Intel Integrated Performance Primitives |
| `USE_SIMD` | OFF | Enable SIMD optimizations |
| `STATIC_WINDOWS_RUNTIME` | OFF | Use static (MT/MTd) Windows runtime |

### Machine Learning Integration

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_TENSORFLOW_OPS` | OFF | Build TensorFlow operators |
| `BUILD_PYTORCH_OPS` | OFF | Build PyTorch operators |
| `BUNDLE_CLOUDVIEWER_ML` | OFF | Include CloudViewer-ML repo in Python wheel |
| `AICore_ENABLED` | OFF | Build unified AI core (`libAICore.so`) — DA3 depth/pose + FreeSplatter 3D Gaussians (auto-enables `GGML_ENABLED`) |
| `AICore_BUILD_TESTS` | OFF | Build the lightweight public ABI/runtime contract suite |
| `AICore_BUILD_WHITEBOX_TESTS` | OFF | Also build private implementation tests (slower; duplicates AICore objects) |
| `GGML_ENABLED` | (internal) | Auto-synced from `AICore_ENABLED`; not a separate user switch |
| `AICore_USE_METAL` | Apple: ON, else OFF | Metal backend (Apple only; macOS Auto default) |
| `AICore_USE_VULKAN` | Linux/Win: ON, macOS: OFF | **ON:** build Vulkan backend; configure **fails** if glslc/Vulkan/SPIR-V deps missing |
| `AICore_USE_CUDA` | OFF | Developer CUDA backend (independent of `BUILD_CUDA_MODULE`). When ON, Auto becomes **CUDA → Vulkan → CPU** on Linux/Windows. |
| | | **Linux:** `libggml-cuda.so` links `CUDA::cudart_static` (no DT_NEEDED on `libcudart.so.*`). FORCE_MMQ routes quantized matmul through MMQ kernels, but ggml hardwires **non-quantized matmul to cuBLAS**, so `libcublas.so.*` is still a DT_NEEDED dependency. **Driver-only machines need the bundled runtime**: add `-DAICore_BUNDLE_CUDA_RUNTIME=ON` to ship `libcublas.so.*` under `lib/cuda-runtime/` (auto-added to `LD_LIBRARY_PATH` by `ACloudViewer.sh`). |
| | | **Windows:** `cudart_static` not available (MSVC CRT `/MT` vs `/MD` conflict). Falls back to dynamic `CUDA::cudart` via PRIVATE link. Use `AICore_BUNDLE_CUDA_RUNTIME=ON` to bundle cudart64_*.dll (and any other CUDA DLLs detected by dumpbin) into `lib/cuda-runtime/` inside the installer. `ACloudViewer.bat` auto-adds this dir to `%PATH%`. **Result: no CUDA toolkit needed on target machine — only the NVIDIA driver (nvcuda.dll).** |
| `AICore_USE_SYCL` | OFF | Intel GPU backend; requires oneAPI compiler and a validated runtime bundle |
| `AICore_SYCL_USE_DNN` | ON | oneDNN kernels in SYCL backend (requires `AICore_USE_SYCL=ON`) |
| `AICore_USE_OPENCL` | OFF | Legacy/Adreno developer opt-in; not part of desktop distributions |
| `AICore_OPENCL_TARGET_VERSION` | 200 | OpenCL host API target: 120, 200, or 300 |
| `AICore_BUNDLE_CUDA_RUNTIME` | OFF | **`option()`** in `cmake/AICoreOptions.cmake`: redist CUDA runtime into installer; **requires `AICore_USE_CUDA=ON`**. Bundles `libcublas.so.*` (Linux) / cudart64_*.dll + cublas64_*.dll etc. (Windows) into `lib/cuda-runtime/` for **driver-only deployment** — required on both platforms since `libggml-cuda.so` always links cuBLAS. `ACloudViewer.sh` / `ACloudViewer.bat` auto-add this dir to `LD_LIBRARY_PATH` / `%PATH%`. |
| `AICore_CPU_ALL_VARIANTS` | OFF | Build all ggml CPU ISA variants (`libggml-cpu-*.so`; compiler-adaptive; CI release/wheel default ON). Matches [llama.cpp release](https://github.com/ggml-org/llama.cpp/blob/master/.github/workflows/release.yml) flags: `-DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON`. Older GCC (e.g. Ubuntu 20.04) skips BF16/AMX/VNNI variants automatically. |
| `AICore_USE_SAM3D_PBR` | (auto) | **`option()`**: SAM3D official native PBR assembly (CUDA-only, mirrors upstream `SAM3D_GGML_NATIVE_PBR`): VTK quadric simplify → nvdiffrast visibility min-cut → pymeshfix repair → xatlas UV → 100-view mip-splatting render → 2500-step Adam/TV texture bake → Telea → Y-up GLB. **Default: follows `AICore_USE_CUDA`**, independently of plugin consumers; an explicit `-DAICore_USE_SAM3D_PBR=ON/OFF` always wins. Requires the project-managed `3rdparty_vtk` (a prebuilt 9.3 archive is downloaded, VTK is built from source, or `USE_SYSTEM_VTK` opt-ins the system package) — when that target was never created the chain degrades with a warning (info_json reports `"pbr":false`, the plugin falls back to the backend-agnostic CPU projection bake); OpenCV `photo` is wired automatically from this switch on a bundled `BUILD_OPENCV=ON` build. All four third-party trees are **vendored** under `core/AICore/src/tasks/sam3d/pbr/third_party/` at pinned upstream commits (nvdiffrast `253ac4f`, pymeshfix `79adef9`) with their license texts — no configure-time network fetch. License-gated compile/link opt-ins `AICore_USE_SAM3D_PBR_NVDIFFRAST` (nvdiffrast, NVIDIA non-commercial) / `AICore_USE_SAM3D_PBR_MESHFIX` (pymeshfix TMesh, GPL-3.0) both default ON under this gate — never compiled or linked otherwise. qSAM3D exposes the result as its "Official PBR texture bake" option. |
| `AICore_METAL_ENABLED` | (auto) | Read-only: ON when Metal backend was built |
| `AICore_VULKAN_ENABLED` | (auto) | Read-only: ON when Vulkan backend was built |
| `AICore_CUDA_ENABLED` | (auto) | Read-only: ON when CUDA backend was built |
| `AICore_SYCL_ENABLED` | (auto) | Read-only: ON when SYCL backend was built |
| `AICore_OPENCL_ENABLED` | (auto) | Read-only: ON when OpenCL backend was built |

Compile-time macros (injected by CMake into `libAICore` / tests — **not** user `-D` flags):

| Macro | When set |
|-------|----------|
| `AICORE_BACKEND_DL` | Dynamic ggml backend modules (default packaging) |
| `AICORE_CUDA_STATIC_LINKED` | CUDA statically linked into libAICore (non-DL dev builds) |
| `AICORE_AUTO_INCLUDE_CUDA` | CUDA in Auto fallback (`AICore_CUDA_ENABLED`) |

> **AICore CMake naming:** All switches (`AICore_ENABLED`, tests, backends,
> packaging) are defined in `cmake/AICoreOptions.cmake`. ggml keeps internal `GGML_*`
> names synced automatically; **`-DGGML_*` is ignored** (stale cache entries are
> cleared with a warning). After upgrading from older builds, run
> `cmake -U GGML_USE_METAL -U GGML_USE_VULKAN ...` once or use a fresh build dir.
> When adding a new option, update `cmake/AICoreOptions.cmake`, this table,
> `util/ci_utils.{sh,ps1}`, compile guides, and `core/AICore/README.md`.

### Sensor Support

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_LIBREALSENSE` | OFF | Intel RealSense camera support |
| `BUILD_AZURE_KINECT` | OFF | Azure Kinect sensor support |

### Build Environment

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_WITH_CONDA` | OFF | Build with Conda environment |
| `DEVELOPER_BUILD` | ON | Add +commit_hash to version (for development) |
| `PACKAGE` | OFF | Create installer package after build |
| `GLIBCXX_USE_CXX11_ABI` | ON | Use C++11 ABI (Linux) |

### System Libraries (Advanced)

Use pre-installed system libraries instead of bundled versions:

| Option | Default | Description |
|--------|---------|-------------|
| `USE_SYSTEM_EIGEN3` | OFF | Use system Eigen3 |
| `USE_SYSTEM_OPENCV` | OFF | Use system OpenCV |
| `USE_SYSTEM_PCL` | OFF | Use system PCL |
| `USE_SYSTEM_VTK` | Platform-dependent | macOS: ON; Linux: follows `USE_VTK_BACKEND`; Windows: OFF (shared prebuilt archive) |
| `USE_SYSTEM_FLANN` | OFF | Use system FLANN |
| `USE_SYSTEM_ASSIMP` | OFF | Use system Assimp |
| `USE_SYSTEM_GLFW` | OFF | Use system GLFW |
| `USE_SYSTEM_GLEW` | OFF | Use system GLEW |
| `USE_SYSTEM_FMT` | OFF | Use system fmt |
| `USE_SYSTEM_PYBIND11` | OFF | Use system pybind11 |
| `USE_SYSTEM_TBB` | OFF | Use system TBB |
| `USE_BLAS` | OFF (ON for ARM) | Use BLAS/LAPACK instead of MKL |

> ⚠️ **Note**: Using system libraries may cause compatibility issues. Only enable if you know what you're doing.

### App / Wheel Dependency Matrix

The release build scripts select these dependencies. `BUILD_SHARED_LIBS=OFF`
describes CloudViewer's own libraries; it does not force VTK or PCL to be static.

| Platform | App VTK / PCL | Wheel VTK / PCL | Dependency delivery |
|----------|---------------|-----------------|---------------------|
| macOS 13+ (CI: Apple Silicon only) | Conda VTK 9.4 shared dylibs + PCL 1.15.1 | Conda VTK 9.4 shared dylibs; PCL plugins disabled | App and wheel use conda-forge with Qt6 and `MACOSX_DEPLOYMENT_TARGET=13.0`; package the required dylibs. No macOS VTK archive producer or download. |
| Windows x64 | Prebuilt VTK 9.3.1 shared DLLs; PCL 1.14.1 built from source against that VTK | The same VTK archive, linking non-Qt modules; PCL plugins disabled | Qt6 conda environment plus the pinned VTK archive; bundle required DLLs. MSVC runtime is MD/MDd (`STATIC_WINDOWS_RUNTIME=OFF`). |
| Linux x86_64 (20.04 / 22.04) | Prebuilt VTK 9.3.1 + PCL 1.14.1 shared libraries, matched to distro Qt5 | VTK 9.3.1 static archive built on 20.04, linking non-Qt modules; PCL plugins disabled | App uses the distro-specific dependency prefix; wheel embeds VTK in its extension. |
| Linux x86_64 (24.04 / 26.04) | Prebuilt VTK 9.4.2 + PCL 1.15.1 shared libraries, matched to distro Qt6 | VTK 9.3.1 static archive, linking non-Qt modules; PCL plugins disabled | App prefixes remain separate per distro/Qt minor; wheel reuses the 20.04-built static VTK archive. |

Ubuntu wheel CI covers focal/jammy/noble/resolute with Python 3.10–3.13 on
main/tags. All four Ubuntu versions build and test only Python 3.13 on
non-main branches, including PRs. Each focal cell tests both CPU and CUDA
wheels with the original Python suite inside its Ubuntu 20.04 build image,
preserving the glibc 2.31 baseline without requiring a retired hosted runner.

The pinned Linux archive also contains three legacy Qt support libraries;
wheels do not link them. The archive producer excludes Qt modules through
its existing `VTK_GROUP_ENABLE_Qt=NO` setting.

`USE_VTK_BACKEND` defaults to ON on all three operating systems. App scripts
set it ON and wheel scripts set it OFF. It selects VtkEngine rendering, not
the VTK dependency source or shared/static linkage. Linux arm64 retains a
source-build fallback because no matching prebuilt archive is published.

Conda is a build dependency on macOS; installed Apps and pip wheels must carry
their required runtime libraries and work without the build conda environment.
Windows prebuild output is published to `ACloudViewer/windows-prebuild-deps`;
consumers currently use the checksum-pinned `cloudViewer_downloads/vtk` asset.
Promoting a new archive requires publishing the real asset and updating its URL
and SHA-256 together; running the producer alone does not change the consumer.

This matrix aligns dependency ownership and App/wheel build policy. It does
not establish interchangeable C++ ABIs between platforms, Linux distributions,
Qt minors, or App and wheel binaries. In particular, Linux App and wheel VTK
versions/linkage differ. Each release still needs native build, package-load,
and runtime tests; conda version ranges alone do not lock identical builds.

### Plugin Options

Expand the `INSTALL` group in CMake GUI to enable plugins:

#### Standard Plugins

|       Plugin Name       |         CMake Option                     | Default Value | Description
|-------------------------|------------------------------------------|---------------|-------------
| q3DMASC                 | PLUGIN_STANDARD_3DMASC                   | OFF           | Automatic point cloud classification: https://lidar.univ-rennes.fr/en/3dmasc
| qAnimation              | PLUGIN_STANDARD_QANIMATION               | OFF           | Plugin to create videos: https://www.cloudcompare.org/doc/wiki/index.php/Animation_(plugin).
| qBroom                  | PLUGIN_STANDARD_QBROOM                   | OFF           | Interactive cloud cleaning tool: https://www.cloudcompare.org/doc/wiki/index.php/Virtual_broom_(plugin)
| qCanupo                 | PLUGIN_STANDARD_QCANUPO                  | OFF           | Automatic point cloud classification: https://www.cloudcompare.org/doc/wiki/index.php/CANUPO_(plugin)
| qCloudLayers            | PLUGIN_STANDARD_QCLOUDLAYERS             | OFF           | Manual point cloud classification/labelling: https://www.cloudcompare.org/doc/wiki/index.php/QCloudLayers_(plugin)
| qColorimetricSegmenter  | PLUGIN_STANDARD_QCOLORIMETRIC_SEGMENTER  | OFF           | Point cloud color-based segmentation: https://www.cloudcompare.org/doc/wiki/index.php/Colorimetric_Segmenter_(plugin)
| qCompass                | PLUGIN_STANDARD_QCOMPASS                 | OFF           | Digitization of geological structures and structural traces on point clouds: https://www.cloudcompare.org/doc/wiki/index.php/Compass_(plugin)
| qCork                   | PLUGIN_STANDARD_QCORK                    | OFF           | Mesh Boolean Operations: https://www.cloudcompare.org/doc/wiki/index.php/Cork_(plugin)
| qCSF                    | PLUGIN_STANDARD_QCSF                     | OFF           | Automatic ground/non-ground classification: https://www.cloudcompare.org/doc/wiki/index.php/CSF_(plugin)
| qFacets                 | PLUGIN_STANDARD_QFACETS                  | OFF           | Structural geology plugin: https://www.cloudcompare.org/doc/wiki/index.php/Facets_(plugin)
| qG3Point                | PLUGIN_STANDARD_G3POINT                  | OFF           | Structural geology — discontinuity orientation analysis (G3Point)
| qHoughNormals           | PLUGIN_STANDARD_QHOUGH_NORMALS           | OFF           | Normals computation: https://www.cloudcompare.org/doc/wiki/index.php/HoughNormals_(plugin)
| qHPR                    | PLUGIN_STANDARD_QHPR                     | OFF           | Hidden Point Removal: https://www.cloudcompare.org/doc/wiki/index.php/Hidden_Point_Removal_(plugin)
| qM3C2                   | PLUGIN_STANDARD_QM3C2                    | OFF           | Robust point cloud distances computation: https://www.cloudcompare.org/doc/wiki/index.php/M3C2_(plugin)
| qMasonry                |                                          |               | Segmentation of masonry structures: https://www.cloudcompare.org/doc/wiki/index.php/Masonry_Segmentation_(plugin)
|  - qAutoSeg             | PLUGIN_STANDARD_MASONRY_QAUTO_SEG        | OFF           |
|  - qManualSeg           | PLUGIN_STANDARD_MASONRY_QMANUAL_SEG      | OFF           |
| qMeshBoolean            | PLUGIN_STANDARD_QMESH_BOOLEAN            | OFF           | Mesh Boolean Operations: https://www.cloudcompare.org/doc/wiki/index.php/Mesh_Boolean_(plugin)
| qMPlane                 | PLUGIN_STANDARD_QMPLANE                  | OFF           | Normal distance measurements against a defined plane: https://www.cloudcompare.org/doc/wiki/index.php/MPlane_(plugin)
| qPCL                    | PLUGIN_STANDARD_QPCL                     | OFF           | Interface to some algorithms of the PCL library: https://www.cloudcompare.org/doc/wiki/index.php/Point_Cloud_Library_Wrapper_(plugin)
| QPCL_PLUGIN_TOOLBAR     | QPCL_PLUGIN_TOOLBAR                      | OFF           | Opt-in PCL Algorithms toolbar in the main window (the PCL menu stays regardless); requires PLUGIN_STANDARD_QPCL
| qPCV                    | PLUGIN_STANDARD_QPCV                     | OFF           | Ambient Occlusion for meshes or point clouds: https://www.cloudcompare.org/doc/wiki/index.php/ShadeVis_(plugin)
| qPoissonRecon           | PLUGIN_STANDARD_QPOISSON_RECON           | OFF           | Surface Mesh Reconstruction: https://www.cloudcompare.org/doc/wiki/index.php/Poisson_Surface_Reconstruction_(plugin)
| qRANSAC_SD              | PLUGIN_STANDARD_QRANSAC_SD               | OFF           | Automatic RANSAC shape detection: https://www.cloudcompare.org/doc/wiki/index.php/RANSAC_Shape_Detection_(plugin)
| qSRA                    | PLUGIN_STANDARD_QSRA                     | OFF           | Surface of Revolution Analysis: https://www.cloudcompare.org/doc/wiki/index.php/Surface_of_Revolution_Analysis_(plugin)
| qTreeIso                | PLUGIN_STANDARD_QTREEISO                 | OFF           | Individual Tree Isolation: https://www.cloudcompare.org/doc/wiki/index.php/Treeiso_(plugin)
| qVoxFall                | PLUGIN_STANDARD_QVOXFALL                 | OFF           | Rockfall simulation and analysis (voxel-based)
| qPythonRuntime          | PLUGIN_PYTHON                            | OFF           | Python script runtime |
| qJSonRPCPlugin          | PLUGIN_STANDARD_QJSONRPC                 | OFF           | JSON-RPC server for AI agent integration |
| qSIBR                   | PLUGIN_STANDARD_QSIBR                    | OFF           | SIBR Gaussian Splatting viewers (**Linux/Windows**; CI and docs default **OFF on macOS**) |
| qDA3                    | PLUGIN_STANDARD_QDA3                     | OFF           | Depth Anything V3 — monocular depth, camera pose, COLMAP/GLB export, Automatic Reconstruction integration ([README](plugins/core/Standard/qDA3/README.md)). Requires `AICore_ENABLED=ON` (and `BUILD_RECONSTRUCTION=ON` for pipeline integration). |
| qGKD                    | PLUGIN_STANDARD_QGKD                     | OFF           | GKDT general keypoint detection — text / 1-shot visual / multimodal prompts, multi-object via YOLO-World ([README](plugins/core/Standard/qGKD/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/gkd`). |
| qLingbotMap             | PLUGIN_STANDARD_QLINGBOTMAP              | OFF           | LingBot-Map (GCT) streaming RGB-D 3D reconstruction from an ordered image sequence — per-frame depth/pose, fused colored point clouds, native sky masking ([README](plugins/core/Standard/qLingbotMap/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/lingbot`). |
| qFreeSplatter           | PLUGIN_STANDARD_QFREESPLATTER            | OFF           | FreeSplatter 3D Gaussian Splatting — uncalibrated photos to 3D Gaussians, pose recovery, SIBR-compatible PLY export, optional in-app viewer via qSIBR ([README](plugins/core/Standard/qFreeSplatter/README.md)). Requires `AICore_ENABLED=ON`; pair with `PLUGIN_STANDARD_QSIBR=ON` for visualization. |
| qLightGlue              | PLUGIN_STANDARD_QLIGHTGLUE               | OFF           | Sparse matching — **SIFT/ALIKED LightGlue** via GGUF ([README](plugins/core/Standard/qLightGlue/README.md)). Requires `AICore_ENABLED=ON`. |
| qDeepLSD                | PLUGIN_STANDARD_QDEEPLSD                 | OFF           | DeepLSD wireframe extraction (df/angle GGUF) ([README](plugins/core/Standard/qDeepLSD/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/deeplsd`). |
| qFaceDetect             | PLUGIN_STANDARD_QFACEDETECT              | OFF           | face-detect.cpp — SCRFD/YuNet detection, ArcFace/SFace verify, age/gender ([README](plugins/core/Standard/qFaceDetect/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/facedetect`). |
| qYOLO                   | PLUGIN_STANDARD_QYOLO                    | OFF           | YOLOv8/YOLO26 — detection, segmentation, metric depth, pose, OBB, classification + open-vocab prompts ([README](plugins/core/Standard/qYOLO/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/yolo`). |
| qAnyLabeling            | PLUGIN_STANDARD_QANYLABELING             | OFF           | Native Qt X-AnyLabeling-compatible workspace with AICore DA3 depth, DeepLSD/ALIKED proposals, YOLO/RF-DETR/GKD/FaceDetect, SAM3 image and video tracking, exact-mask brush editing, and import/export sidecars ([README](plugins/core/Standard/qAnyLabeling/README.md)). Requires `AICore_ENABLED=ON`. |
| qSAM3                   | PLUGIN_STANDARD_QSAM3                    | OFF           | SAM 2 / 2.1 / 3 promptable segmentation and video tracking ([README](plugins/core/Standard/qSAM3/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/sam3`). |
| qSAM3D                  | PLUGIN_STANDARD_QSAM3D                   | OFF           | SAM 3D Objects — single image to Gaussian PLY / FlexiCubes mesh ([README](plugins/core/Standard/qSAM3D/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/sam3d`). |
| qTrellis                | PLUGIN_STANDARD_QTRELLIS                 | OFF           | TRELLIS.2 — single image to PBR-textured mesh / GLB ([README](plugins/core/Standard/qTrellis/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/trellis`). |
| qMultiViewRecon            | PLUGIN_STANDARD_QMULTIVIEWRECON             | OFF           | MultiViewRecon family — universal feed-forward metric 3D reconstruction from multi-view image sets or single-image monocular depth (VGGT-Omega / VGGT / Pi3 / Pi3X / Pi4 / MapAnything / DUSt3R / MoGe-2 / MoGe-3) ([README](plugins/core/Standard/qMultiViewRecon/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/multi_view_recon`, upstream <https://github.com/Asher-1/MultiViewRecon>). |
| qRFDetr                 | PLUGIN_STANDARD_QRFDETR                  | OFF           | RF-DETR detection & instance masks with per-class allowlist ([README](plugins/core/Standard/qRFDetr/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/rfdetr`). |
| qRMBG                   | PLUGIN_STANDARD_QRMBG                    | OFF           | RMBG-2.0 background removal — transparent RGBA / alpha matte ([README](plugins/core/Standard/qRMBG/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/rmbg`). |
| qOpenPCDet              | PLUGIN_STANDARD_QOPENPCDET               | OFF           | OpenPCDet LiDAR point cloud 3D object detection (PointPillars / SECOND, KITTI & nuScenes GGUFs, CUDA/Vulkan/CPU) ([README](plugins/core/Standard/qOpenPCDet/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/openpcdet`). |
| qInstantMesh            | PLUGIN_STANDARD_QINSTANTMESH             | OFF           | InstantMesh image-to-3D mesh/gaussian reconstruction (DINO + LRM + FlexiCubes, optional Zero123++ multi-view diffusion; f32/f16/q8_0 GGUFs, geometry-only or textured GLB) ([README](plugins/core/Standard/qInstantMesh/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/instantmesh`). |
| qQuerySplat             | PLUGIN_STANDARD_QQUERYSPLAT              | OFF           | QuerySplat multi-view image-to-3DGS prediction (VGGT-Omega encoder shared with qMultiViewRecon + QuerySplat decoder, gsplat-semantics rendering, TTO, 3DGS PLY export) ([README](plugins/core/Standard/qQuerySplat/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/querysplat`). |
| qVLXSeek                | PLUGIN_STANDARD_QVLXSEEK                 | OFF           | VLX-Seek 1.5-10B fine-grained open-vocabulary grounding (region-reference retrieval: detection / grounding / counting / region caption / region OCR; en+zh templates; f16/q8_0 GGUFs) ([README](plugins/core/Standard/qVLXSeek/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/vlx_seek`). |
| qWeVisOne               | PLUGIN_STANDARD_QWEVISONE                | OFF           | WeVisOne-VL 2B/4B unified vision-language grounding (detection / referring / point / count_box / count_point / OCR / OCR grounding / segmentation / matting / visual prompt / freeform; pixel-decoder alpha mattes; f16/q8_0/q4_K_M GGUFs) ([README](plugins/core/Standard/qWeVisOne/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/wevisone`). |
| qRAM                    | PLUGIN_STANDARD_QRAM                     | OFF           | Recognize Anything — RAM, RAM++, and Tag2Text image tagging/captions through all published F32/F16/Q8_0 GGUF models ([README](plugins/core/Standard/qRAM/README.md)). Requires `AICore_ENABLED=ON` (sources in `core/AICore/src/tasks/tagging`). |
| qRelateAnything | PLUGIN_STANDARD_QRELATEANYTHING | OFF | Scene relations for images/video, all 12 published relation/text GGUFs; public YOLO regions and shared cache ([README](plugins/core/Standard/qRelateAnything/README.md)). Requires `AICore_ENABLED=ON`. |
| qManualCalib            | PLUGIN_STANDARD_QMANUAL_CALIB            | OFF           | Manual sensor extrinsic calibration and AVM view adjustment — **lives on the `qcalib` branch only** (one-click test data, ROS bag v2.0, BEV, LiDAR projection). Requires `BUILD_OPENCV=ON`. |
| qSpirula                | PLUGIN_STANDARD_QSPIRULA                 | OFF           | Spirula Studio — official upstream 3DGS trainer as a standalone executable built by `-DBUILD_SPIRULA=ON` (`SPIRULA_TAG`, `SPIRULA_BACKEND=vulkan\|cuda`; process-boundary integration, launch + import, no AICore link) ([README](plugins/core/Standard/qSpirula/README.md)). |

> 📖 **Plugin catalog:** [plugins/README.md](plugins/README.md) — per-plugin README index and AICore build recipes.

#### I/O Plugins

## IO Plugins

|       Plugin Name       |         CMake Option                     | Default Value | Description
|-------------------------|------------------------------------------|---------------|-------------
| qAdditionalIO           | PLUGIN_IO_QADDITIONAL                    | OFF           |
| qCoreIO                 | PLUGIN_IO_QCORE                          | OFF           |
| qCSVMatrixIO            | PLUGIN_IO_QCSV_MATRIX                    | OFF           | Add support for CSV matrix files.
| qDracoIO                | PLUGIN_IO_QDRACO                         | OFF           | Add support for Draco (.drc) files
| qE57IO                  | PLUGIN_IO_QE57                           | OFF           | Add support for e57 files using **libE57**.
| qFBXIO                  | PLUGIN_IO_QFBX                           | OFF           | Add support for AutoDesk FBX files using the official **FBX SDK**
| qLASFWFIO               | PLUGIN_IO_QLAS_FWF                       | OFF           | Windows only. Support for LAS/LAZ with and without waveform using LIBlas (***deprecated, consider using qLASIO instead***).
| qLASIO                  | PLUGIN_IO_QLAS                           | OFF           | Support for LAS/LAZ with and without waveform (all platforms) using **LASZIP**.
| qMeshIO                 | PLUGIN_IO_QMESH                          | OFF           | Additional mesh file formats (MeshIO driver).
| qPDALIO                 | PLUGIN_IO_QPDAL                          | OFF           | Add support for LAS/LAZ files using PDAL (***deprecated, consider using qLASIO instead***).
| qPhotoscanIO            | PLUGIN_IO_QPHOTOSCAN                     | OFF           |
| qRDBIO                  | PLUGIN_IO_QRDB                           | OFF           | Add support for RDB.
| qStepCADImport          | PLUGIN_IO_QSTEP                          | OFF           | Add support for STEP files.


> 📖 **For detailed plugin configuration**, see the platform-specific build guides.

---

## 🐛 Troubleshooting

### Common Issues

**Windows:**
- **DLL not found**: Ensure all DLLs are in PATH or installed directory
- **MSVC compiler errors**: Use Visual Studio 2022 or newer
- **Qt not found**: Set `QT_DIR` to your Qt installation

**Linux:**
- **Missing dependencies**: Install via `apt-get` or build from source
- **CUDA errors**: Ensure CUDA toolkit is properly installed
- **Qt plugin errors**: Install Qt platform plugins

**macOS:**
- **Code signing issues**: See macOS build guide for signing instructions
- **Architecture mismatch**: Build for your target architecture (x64/ARM64)

**For detailed troubleshooting**, refer to your platform's build guide linked above.

---

## 📦 Advanced Build Configuration

### Common Build Scenarios

#### Minimal Build (Core Only)

```bash
cmake -DBUILD_GUI=OFF \
      -DBUILD_PYTHON_MODULE=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_UNIT_TESTS=OFF \
      ..
cmake --build . --config Release
```

#### Full Featured Build (GUI + Python + CUDA)

```bash
cmake -DBUILD_CUDA_MODULE=ON \
      -DBUILD_PYTHON_MODULE=ON \
      -DBUILD_GUI=ON \
      -DBUILD_RECONSTRUCTION=ON \
      -DPLUGIN_STANDARD_QJSONRPC=ON \
      -DPLUGIN_STANDARD_QSIBR=ON \
      -DAICore_ENABLED=ON \
      -DPLUGIN_STANDARD_QDA3=ON \
      -DPLUGIN_STANDARD_QDEEPLSD=ON \
      -DPLUGIN_STANDARD_QFACEDETECT=ON \
      -DPLUGIN_STANDARD_QFREESPLATTER=ON \
      -DPLUGIN_STANDARD_QLIGHTGLUE=ON \
      -DPLUGIN_STANDARD_QSAM3=ON \
      -DPLUGIN_STANDARD_QSAM3D=ON \
      -DPLUGIN_STANDARD_QYOLO=ON \
      -DPLUGIN_STANDARD_QTRELLIS=ON \
      -DPLUGIN_STANDARD_QRFDETR=ON \
      -DPLUGIN_STANDARD_QRMBG=ON \
      -DPLUGIN_STANDARD_QGKD=ON \
      -DPLUGIN_STANDARD_QOCR=ON \
      -DPLUGIN_STANDARD_QRAM=ON \
      -DPLUGIN_STANDARD_QRELATEANYTHING=ON \
      -DPLUGIN_STANDARD_QLINGBOTMAP=ON \
      -DPLUGIN_STANDARD_QANYLABELING=ON \
      -DPLUGIN_STANDARD_QMULTIVIEWRECON=ON \
      -DPLUGIN_STANDARD_QOPENPCDET=ON \
      -DPLUGIN_STANDARD_QINSTANTMESH=ON \
      -DPLUGIN_STANDARD_QVLXSEEK=ON \
      -DPLUGIN_STANDARD_QWEVISONE=ON \
      -DPLUGIN_STANDARD_QQUERYSPLAT=ON \
      ..
cmake --build . --config Release
```

#### AICore Build (all AICore plugins: qDA3 + qDeepLSD + qFaceDetect + qFreeSplatter + qLightGlue + qRAM + qSAM3 + qSAM3D + qYOLO + qTrellis + qRFDetr + qRMBG + qGKD + qLingbotMap + qOpenPCDet)

Builds `libAICore.so` (shared ggml inference core for DA3, DeepLSD, FaceDetect, FreeSplatter, LightGlue, RAM/RAM++/Tag2Text, SAM3, SAM 3D Objects, YOLO, Trellis, RF-DETR, RMBG, GKD, LingbotMap, and OpenPCDet) and the selected GUI plugins. Runtime **Auto** uses Metal → CPU on macOS and Vulkan → CPU on Linux/Windows by default. When `-DAICore_USE_CUDA=ON` and the CUDA backend is built, Auto becomes **CUDA → Vulkan → CPU** on Linux/Windows. SYCL remains explicit-only. CUDA is only enabled by `-DAICore_USE_CUDA=ON`; the unrelated CloudViewer `BUILD_CUDA_MODULE` option no longer adds CUDA to distributed AICore packages.

```bash
cmake -DBUILD_GUI=ON \
      -DBUILD_RECONSTRUCTION=ON \
      -DAICore_ENABLED=ON \
      -DPLUGIN_STANDARD_QDA3=ON \
      -DPLUGIN_STANDARD_QDEEPLSD=ON \
      -DPLUGIN_STANDARD_QFACEDETECT=ON \
      -DPLUGIN_STANDARD_QFREESPLATTER=ON \
      -DPLUGIN_STANDARD_QLIGHTGLUE=ON \
      -DPLUGIN_STANDARD_QSAM3=ON \
      -DPLUGIN_STANDARD_QSAM3D=ON \
      -DPLUGIN_STANDARD_QYOLO=ON \
      -DPLUGIN_STANDARD_QTRELLIS=ON \
      -DPLUGIN_STANDARD_QRFDETR=ON \
      -DPLUGIN_STANDARD_QRMBG=ON \
      -DPLUGIN_STANDARD_QGKD=ON \
      -DPLUGIN_STANDARD_QOCR=ON \
      -DPLUGIN_STANDARD_QRAM=ON \
      -DPLUGIN_STANDARD_QRELATEANYTHING=ON \
      -DPLUGIN_STANDARD_QLINGBOTMAP=ON \
      -DPLUGIN_STANDARD_QANYLABELING=ON \
      -DPLUGIN_STANDARD_QMULTIVIEWRECON=ON \
      -DPLUGIN_STANDARD_QOPENPCDET=ON \
      -DPLUGIN_STANDARD_QINSTANTMESH=ON \
      -DPLUGIN_STANDARD_QVLXSEEK=ON \
      -DPLUGIN_STANDARD_QWEVISONE=ON \
      -DPLUGIN_STANDARD_QQUERYSPLAT=ON \
      ..
cmake --build . --config Release --target ACloudViewer
```

Release and CI builds on Linux/Windows require Vulkan explicitly:

```bash
cmake -DAICore_ENABLED=ON \
      -DAICore_USE_VULKAN=ON \
      ...
```

On macOS, use `-DAICore_USE_METAL=ON` (default) and `-DAICore_USE_VULKAN=OFF`.
Vulkan is unsupported on macOS due to MoltenVK SPIR-V translation limitations.

CPU-only build (no Vulkan SDK on the machine): `-DAICore_USE_VULKAN=OFF`.

`AICore_VULKAN_ENABLED` is the read-only outcome after dependency detection (same
pattern as `AICore_USE_CUDA` vs `AICore_CUDA_ENABLED`).

Vulkan development environment setup does not use Conda for the **system/pyenv**
Linux path. Use one platform script; all write the same env variable names.

| Platform | One-shot setup | Env file (source before `cmake`) |
|----------|----------------|----------------------------------|
| **Linux** | `util/install_deps_ubuntu.sh assume-yes` | `~/.local/share/acloudviewer/acloudviewer-vulkan-env.sh` |
| **Linux** (Vulkan only) | `util/vulkan/install_vulkan_env.sh` | same |
| **Windows** | `.\util\vulkan\install_vulkan_sdk_windows.ps1` | `%LOCALAPPDATA%\acloudviewer\acloudviewer-vulkan-env.ps1` |

macOS builds use **Metal + CPU only**; no Vulkan SDK setup is required or supported.
See [compiling-cloudviewer-macos.md](docs/guides/compiling_doc/compiling-cloudviewer-macos.md).

Shared variables set by all scripts: `VULKAN_SDK`, `ACLOUDVIEWER_GLSLC`,
`ACLOUDVIEWER_SPIRV_HEADERS_DIR` (Linux SPIRV-Headers CMake package) or
`ACLOUDVIEWER_SPIRV_INCLUDE_DIR` (Windows SDK `Include`), and on Linux
`ACLOUDVIEWER_VULKAN_LIBRARY` (system `libvulkan.so`). CMake reads these
automatically; no manual `-DVulkan_*` flags after setup.

**Linux glslc note:** LunarG SDK **headers** are used on 20.04/22.04, but SDK
`bin/glslc` often requires GLIBC 2.34+ and fails on focal. `util/vulkan/install_vulkan_linux.sh`
prefers SDK `glslc` when runnable, otherwise apt `glslc` or a pinned local shaderc
build (`~/.local/bin/glslc`).

**Conda Docker deps:** `Dockerfile_deps_conda` runs the same `util/vulkan/install_vulkan_env.sh`
as other Linux images (with `ACLOUDVIEWER_UPDATE_BASHRC=0` in containers).

### Build-time vs runtime dependencies (all platforms)

| Component | Build machine | Installed app / wheel | End-user machine |
|-----------|---------------|----------------------|------------------|
| LunarG **Vulkan SDK** | Yes (or apt+scripts on Linux) | **No** | **No** |
| **`glslc`** | Yes | **No** | **No** |
| **SPIR-V / Vulkan headers** | Yes | **No** (shaders already embedded) | **No** |
| **`libggml-vulkan.so`** | Built locally (Linux/Windows) | **Yes** (bundled on Linux/Windows) | **Yes** (Linux/Windows only) |
| **GPU Vulkan driver / ICD** | Optional (for tests) | **No** | **Yes** (NVIDIA/AMD/Intel/Mesa) |
| **`libAICore.so`** | — | **Yes** | **Yes** |

**Can you copy the installer/wheel to another machine and run?** Yes, **if** the
target has a compatible OS/GPU driver and the same CPU architecture. The package
does **not** include the Vulkan SDK; it includes precompiled SPIR-V inside
`libggml-vulkan.so` on Linux/Windows. Without a working Vulkan ICD the app still runs on **CPU**
(Auto fallback). macOS production **Auto** uses Metal + CPU only; Vulkan is unsupported.

```bash
# Linux
util/vulkan/install_vulkan_env.sh
# or Linux full deps:
util/install_deps_ubuntu.sh assume-yes

# Windows (PowerShell)
.\util\vulkan\install_vulkan_sdk_windows.ps1
```

Optional: skip shell profile hooks — Linux:
`ACLOUDVIEWER_UPDATE_BASHRC=0 util/vulkan/install_vulkan_env.sh`; Windows:
`.\util\vulkan\install_vulkan_sdk_windows.ps1 -SkipProfile`

The helper writes `acloudviewer-vulkan-env.sh` (or `.ps1` on Windows) and,
by default, installs a hook at the **top** of `~/.bashrc` and `~/.profile`
(PowerShell profile on Windows).

**Why `source ~/.bashrc` may not load Vulkan:** stock Ubuntu/Debian
`~/.bashrc` returns immediately for non-interactive shells (`case $- in *i*) ;;
*) return;; esac`). Hooks appended at the bottom never run when a script or IDE
runs `source ~/.bashrc`. Use one of:

```bash
source ~/.local/share/acloudviewer/acloudviewer-vulkan-env.sh   # recommended in scripts
# or open a new interactive terminal (login/interactive bash reads the top hook)
```

Re-run `util/vulkan/install_vulkan_env.sh` to migrate an older bottom-of-bashrc hook.

Typical local configure/build after setup:

```bash
source ~/.local/share/acloudviewer/acloudviewer-vulkan-env.sh
cd build_app && cmake .. -DAICore_ENABLED=ON -DAICore_USE_VULKAN=ON
make -j"$(nproc)"
```

**GitHub CI (Linux / Windows):** workflows install the Vulkan SDK
(`install_vulkan_*` scripts). Build scripts pass `with_vulkan` to
`build_gui_app` / `build_pip_package` (maps to `-DAICore_USE_VULKAN=ON`; use
`without_vulkan` or `export AICore_USE_VULKAN=OFF` to disable). macOS CI builds
Metal + CPU only (no Vulkan). Linux Docker CI runs `install_deps_ubuntu.sh`,
which includes the same Vulkan setup.

Example:

```bash
source util/ci_utils.sh
build_gui_app with_conda package_installer with_vulkan
build_pip_package with_vulkan build_realsense build_jupyter
```

`glslc`, Vulkan headers, and SPIR-V headers are build-only dependencies. The
Linux/Windows package contains the generated shaders and `ggml-vulkan` module,
not the SDK or validation layers. Linux/Windows users still need a Vulkan-capable display
driver. macOS uses Metal + CPU only.

**Outputs:** `bin/libAICore.so`, private `libggml` core libraries,
`libggml-cpu` (required), optional backend modules, and the selected plugins.

**Models:**
- **DA3** GGUF: downloaded on first use to `~/cloudViewer_data/extract/da3_models` — [mudler/depth-anything.cpp-gguf](https://huggingface.co/mudler/depth-anything.cpp-gguf)
- **FreeSplatter** GGUF: auto-downloaded from [cloudViewer_downloads/3dgs](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/3dgs)

**Notes:**
- `AICore_ENABLED=ON` auto-enables `GGML_ENABLED`.
- ggml core and backends are private runtime files. Consumers never include or
  link ggml. `libAICore` has no hard CUDA dependency; `libggml-cuda` is loaded
  only when its driver and matching CUDA-major runtime are available.
- `libCV_DB_LIB` links AICore for the existing `ccImage` Qt adapter. COLMAP,
  pybind, qDA3, and qFreeSplatter otherwise use the public AICore API directly.
- CUDA is a developer backend: add `-DAICore_USE_CUDA=ON` explicitly.
> **Linux & Windows:** For driver-only CUDA installers, add
> `-DAICore_BUNDLE_CUDA_RUNTIME=ON` to bundle CUDA runtime libs into
> `lib/cuda-runtime/`. Required on both platforms: `libggml-cuda.so` still
> links `libcublas.so.*` (ggml hardwires non-quantized matmul to cuBLAS),
> and cudart is dynamic on Windows.
- qFreeSplatter **Visualize** button requires `-DPLUGIN_STANDARD_QSIBR=ON` (Linux/Windows; **not supported on macOS** by default).
- **PostInstall** copies qSIBR runtime assets (`shaders/`, `sibr_resources/`, `ibr_resources.ini`) on **Linux and Windows only** when those directories exist in the build tree.

See [plugins/README.md](plugins/README.md), [qDA3 README](plugins/core/Standard/qDA3/README.md), and [qFreeSplatter README](plugins/core/Standard/qFreeSplatter/README.md).

#### DA3-only Build (legacy recipe)

Same as AICore build with only qDA3 enabled:

```bash
cmake -DBUILD_GUI=ON \
      -DBUILD_RECONSTRUCTION=ON \
      -DAICore_ENABLED=ON \
      -DPLUGIN_STANDARD_QDA3=ON \
      -DBUILD_CUDA_MODULE=ON \
      ..
cmake --build . --config Release --target ACloudViewer
```

**Outputs:** `bin/libAICore.so`, `bin/libQDA3_PLUGIN.so`

#### Python Package Only

```bash
cmake -DBUILD_PYTHON_MODULE=ON \
      -DBUILD_GUI=OFF \
      -DBUILD_CUDA_MODULE=ON \
      -DBUILD_PYTORCH_OPS=ON \
      ..
make python-package
make install-pip-package
```

#### AI Agent Development Build

```bash
cmake -DBUILD_GUI=ON \
      -DPLUGIN_STANDARD_QJSONRPC=ON \
      -DBUILD_PYTHON_MODULE=ON \
      ..
cmake --build . --config Release
```

### Building with Conda (Recommended)

```bash
# Create conda environment
conda env create -f .ci/conda_<platform>_cloudViewer.yml
conda activate cloudViewer

# Configure with conda
cmake -DBUILD_WITH_CONDA=ON \
      -DCONDA_PREFIX=$CONDA_PREFIX \
      ..

# Build
python scripts/build_<platform>.py
```

### Custom Installation Prefix

```bash
cmake -DCMAKE_INSTALL_PREFIX=/path/to/install ..
cmake --build . --config Release --target install
```

### Parallel Build

```bash
# Windows
cmake --build . --config Release --parallel %NUMBER_OF_PROCESSORS%

# Linux/macOS
cmake --build . --config Release --parallel $(nproc)
```

### Development vs Release Build

**Development Build** (default):
```bash
cmake -DDEVELOPER_BUILD=ON ..  # Adds git commit hash to version
```

**Release Build** (for distribution):
```bash
cmake -DDEVELOPER_BUILD=OFF \
      -DBUILD_COMMON_CUDA_ARCHS=ON \
      -DPACKAGE=ON \
      ..
cmake --build . --config Release --target install
```

> **Linux installer (`PACKAGE=ON`):** release packages contain
> Vulkan/CPU when their build tools are available. CUDA is excluded unless
> explicitly requested with `AICore_USE_CUDA=ON`. For driver-only CUDA
> deployment add `-DAICore_BUNDLE_CUDA_RUNTIME=ON`: `cudart_static` removes the
> `libcudart.so.*` dependency, but `libggml-cuda.so` still links `libcublas.so.*`
> (non-quantized matmul is hardwired to cuBLAS), which gets bundled into
> `lib/cuda-runtime/`. Vulkan users need only a compatible GPU driver/ICD.
>
> **Windows installer (`PACKAGE=ON`):** Same defaults. For driver-only CUDA
> deployment, add `-DAICore_BUNDLE_CUDA_RUNTIME=ON` to bundle cudart64_*.dll
> into `lib/cuda-runtime/`. Target machines need only a compatible NVIDIA
> driver (provides `nvcuda.dll`) — no CUDA Toolkit required.

**Windows: Custom CUDA installer (driver-only, not CI default):**

```cmake
cmake -DDEVELOPER_BUILD=OFF \
      -DAICore_ENABLED=ON \
      -DAICore_USE_CUDA=ON \
      -DAICore_BUNDLE_CUDA_RUNTIME=ON \
      -DPACKAGE=ON \
      ..
cmake --build . --config Release --target install
```

Windows CI helper:

```powershell
. util\ci_utils.ps1
Build-GuiApp with_conda package_installer with_aicore_cuda bundle_cuda_runtime
```

Both `ci_utils.sh` and `ci_utils.ps1` accept `bundle_cuda_runtime` as an option.
On Linux it bundles `libcublas.so.*` (and any other CUDA libs that
`libggml-cuda.so` pulls in) into `lib/cuda-runtime/`:
```bash
# Linux (CUDA driver-only installer):
build_gui_app with_conda package_installer with_aicore_cuda bundle_cuda_runtime
```

> **End result on both platforms:** Target machines need only a compatible NVIDIA
> driver whose version meets the CUDA major version used at build time. No CUDA
> Toolkit install required.

> **Python plugin (`PLUGIN_PYTHON=ON`):** By default only a **minimal** embedded runtime is installed (`PLUGIN_PYTHON_COPY_MINIMAL_ENV=ON`): Python stdlib + packages listed in `plugins/core/Standard/qPythonRuntime/requirements-release.txt`. It does **not** copy your entire pyenv/conda `site-packages` (which can be several GB if torch/Jupyter/etc. are installed). For release installers, point CMake at a **clean** interpreter:
>
> ```bash
> python -m venv /tmp/acloudviewer-python-pack
> /tmp/acloudviewer-python-pack/bin/pip install -r plugins/core/Standard/qPythonRuntime/requirements-release.txt
> cmake ... -DPython3_EXECUTABLE=/tmp/acloudviewer-python-pack/bin/python \
>             -DPLUGIN_PYTHON=ON -DPLUGIN_PYTHON_COPY_MINIMAL_ENV=ON \
>             -DPLUGIN_PYTHON_COPY_ENV=OFF
> ```
>
> To copy a larger dev environment (with bloat packages filtered), set `-DPLUGIN_PYTHON_COPY_ENV=ON`. To ship **no** bundled Python tree (embedded pycc/cccorelib only), set both `PLUGIN_PYTHON_COPY_ENV=OFF` and `PLUGIN_PYTHON_COPY_MINIMAL_ENV=OFF`.

> **macOS `.app` bundle (`lib_bundle_app.py --embed_python`):** Default **`--python_minimal`** embeds the same minimal set (stdlib + `requirements-release.txt`). NVIDIA CUDA runtime dylibs are **not** copied into `Frameworks/` (aligned with Linux/Windows packagers). Use `--python_full` only for local dev debugging with a complete conda env.

---

## 📚 Additional Documentation

- **[Agent Integration](agent-integration/README.md)** - Building for AI agent development (JSON-RPC WebSocket / MCP server / CLI harness)
- **[Agent CLI Quick Reference](agent-integration/docs/CLI-QUICK-REFERENCE.md)** - Fast lookup for all `cli-anything-acloudviewer` commands
- **[JSON-RPC API](agent-integration/docs/JSON-RPC-API.md)** - JSON-RPC 2.0 over WebSocket (port 6001) exposed by `qJSonRPCPlugin`
- **[Command Mapping](agent-integration/docs/COMMAND-MAPPING.md)** - CLI commands ↔ MCP tools ↔ JSON-RPC methods mapping
- **[SIBR Viewer CLI](agent-integration/docs/SIBR-VIEWER-CLI.md)** - Launching SIBR Gaussian Splatting viewers through the unified agent CLI
- **[Agent Integration Testing](agent-integration/docs/TESTING.md)** - End-to-end testing of the agent integration chain (GUI → AI agent)
- **[Agent Integration Troubleshooting](agent-integration/docs/TROUBLESHOOTING.md)** - Common agent/CLI/RPC issues and fixes
- **[npm Bootstrap](npm/README.md)** - Install prebuilt binaries via npm without building from source
- **[Windows Build Guide](docs/guides/compiling_doc/compiling-cloudviewer-windows.md)** - Detailed Windows build instructions
- **[Linux Build Guide](docs/guides/compiling_doc/compiling-cloudviewer-linux.md)** - Ubuntu/Debian build instructions
- **[macOS Build Guide](docs/guides/compiling_doc/compiling-cloudviewer-macos.md)** - macOS build instructions
- **[QUICKSTART.md](docs/guides/QUICKSTART.md)** - Comprehensive build reference
- **[Agent Integration](agent-integration/README.md)** - Building for AI agent development
- **[Plugin catalog](plugins/README.md)** - Per-plugin README index (AI, Standard, I/O)
- **[qDA3 Plugin](plugins/core/Standard/qDA3/README.md)** - Depth Anything V3 build, models, and Automatic Reconstruction integration
- **[qFreeSplatter Plugin](plugins/core/Standard/qFreeSplatter/README.md)** - FreeSplatter 3D Gaussian Splatting, models, and SIBR export
- **[qLightGlue Plugin](plugins/core/Standard/qLightGlue/README.md)** - SIFT/ALIKED LightGlue matching (GGUF)

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build requirements and development guidelines.

---

## 📝 Notes

### Platform-Specific Notes

**Windows:**
- Use Visual Studio 2022 for best compatibility
- Release App and wheels use the dynamic MSVC runtime and Qt6.

**Linux:**
- Ubuntu 20.04+ recommended
- Install development packages for all dependencies
- Consider using system Qt for easier deployment

**macOS:**
- CI builds Apple Silicon packages targeting macOS 13.0 or later.
- Code signing required for distribution
- Build dependencies come from conda-forge.

### Qt Serialization Compatibility

Binary archives containing persistent object metadata use DB format **5.9 (59)**
and the **Qt 5.12 QDataStream wire format** on both Qt majors. Metadata-free
objects and `.nosave` metadata retain their previous minimum file version.
Older application builds that support at most format 58 cannot read the new
metadata archives.

Format 58 and earlier retain their original compiled-SDK stream interpretation;
those files did not record the Qt stream version, so historical cross-major
readability is not guaranteed. The legacy LAS fallback still uses ABI-specific
raw records; this change does not make that payload architecture-independent.

### CloudCompare Qt6 Migration Reference

The local CloudCompare reference at commit
`c7d5bb7eb9187203c17fb557bc7bf372638a31d4` uses Qt6 directly and
`QRegularExpression` in the matrix dialogs and filename validation. ACloudViewer
uses the same regex API through its existing `core/include/QtCompat.h` owner,
while retaining Qt 5.12 support and explicit whole-string matching where needed.

CloudCompare's bundled QuaZIP still optionally discovers Core5Compat. Without
it, its `QuazipTextCodec` uses `QStringEncoder`/`QStringDecoder`, reduces the
available encodings, and defaults unrecognized names to UTF-8. ACloudViewer does
not copy that fallback: Qt6 Unicode conversion uses QtCore, legacy named codecs
use platform services, and unavailable names return `nullptr`. This preserves
the declared archive encoding rather than silently changing it. Platform codec
availability and malformed-input behavior still require platform-specific tests.
The format-59 and bounded LAS restoration rules above are independent of this
migration and must not be reverted to CloudCompare's unconditional LAS skip.

### Build Performance Tips

- Use parallel builds (`--parallel`)
- Enable Unity builds for faster compilation
- Use `ccache` or `sccache` for incremental builds
- Disable unused plugins to reduce build time

## Unified C++ Tests

After configuring your normal platform options, enable and run tests from the
repository root:

```bash
cmake -S . -B build_app -DBUILD_UNIT_TESTS=ON
cmake -DBUILD_DIR=build_app -DCONFIG=Release -DJOBS=4 -P tests/Run.cmake
```

For AICore suites enable `AICore_BUILD_TESTS`; whitebox suites additionally need
`AICore_BUILD_WHITEBOX_TESTS`. The root [tests module](tests/README.md) derives
prerequisites and runs all enabled headless registrations. Select
`-DPROFILE=graphics`, `gpu`, `model`, `all`, or a union such as `ci,gpu` explicitly.
New modules register tests in CMake without CI execution lists. GoogleTest is
the first-party C++ unit framework; third-party suites, standalone compiler
fixtures, Python/package tests and strict model validation retain their scope.

### Benchmark ownership and targets

`-DBUILD_BENCHMARKS=ON` is required for `benchmarks_aicore`, all AICore `bench_*`
executables, `aicore-validate-all` and `aicore-yolo-model-matrix`. Runtime
benchmarks and acceptance never belong under `core/AICore/`. Correctness probes
remain controlled by `AICore_BUILD_TESTS` and are exported to the root gate.
See [benchmarks/README.md](benchmarks/README.md) for C++/Python, matrix and upgrade
commands and `check_benchmark_boundaries.py` for the automatic ownership check.
