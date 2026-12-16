# AGENTS.md — ACloudViewer Guide

Reference layout: Use this file when you need a **full-repo map** (build, modules, conventions). For scoped rules, also read `.agents/rules/*.mdc`.

## Task Routing

| Task | Authoritative instructions |
|------|----------------------------|
| AICore ABI, pipeline, plugin worker, performance, or ggml operator | `.agents/skills/acloudviewer-aicore-plugin/SKILL.md` |
| ggml version upgrade and controlled A/B | `.agents/skills/ggml-upgrade/SKILL.md`, `docs/guides/ggml_upgrade_pipeline.md` |
| Benchmark registration, metrics and A/B orchestration | `.agents/skills/acloudviewer-benchmarks/SKILL.md`, `benchmarks/README.md` |
| General plugin structure and UI | `.agents/rules/acloudviewer-plugin-dev.mdc` |
| Third-party dependency integration, Qt framework ports and dynamic Git patches | `.agents/rules/acloudviewer-plugin-dev.mdc` § Third-Party Dependencies; inspect `3rdparty/libpng/libpng.cmake` and the relevant existing patch recipe first |
| ggml ExternalProject details | `.agents/rules/acloudviewer-ggml-aicore.mdc` |
| Agent/RPC/CLI integration | `.agents/rules/acloudviewer-agent-dev.mdc`, `agent-integration/README.md` |
| Qt 5.12+/Qt6 dual-compat, GL/VTK porting, Qt6 CI / Ubuntu 26.04 | `.agents/skills/acloudviewer-qt-compat/SKILL.md`, `core/include/QtCompat.h` |
| CLI harness deploy/operate (install, MCP client registration, headless batch, AICore batch) | `.agents/skills/acloudviewer-cli-agent/SKILL.md` |
| GitHub Actions runner failures | `.agents/skills/github-ci-runner-debugging/SKILL.md`, `.agents/rules/acloudviewer-ci-debugging.mdc` |

For AICore work, the skill is the engineering contract. Current public headers,
CMake, `3rdparty/llama/llama-patches/manifest.yaml`, and current test output override
stale prose or historical benchmark reports.

## Core Principles

Action hierarchy for every change: **Delete > Replace > Add**. The simplest
complete solution wins; this repo's layered architecture (Module Layers below)
means most behavior already has an owner.

1. **Solve at the owner.** Put behavior in the code path that owns or observes
   it; extend the existing owner instead of creating a parallel abstraction.
   Concretely: one monolithic `libAICore` (never a per-task shared lib), one
   task model catalog (never a second plugin-side table — qTrellis reads
   `aicore_trellis_model_entry`), ggml changes as ordered patches in
   `3rdparty/llama/llama-patches/manifest.yaml` (never in-place edits of
   extracted `build*/ggml/` trees). For fixes, relocate the trigger and delete
   the wrong path rather than guarding a symptom with a staleness check,
   init flag, skip-first-call branch, or `try/catch` around broken logic.
2. **Search and reuse first.** Search the whole repo before adding a feature,
   component, helper, or utility. Reuse `CVCoreLib` algorithms,
   `ecvDisplayTools`, `ecvPluginDbNaming`, the shared AICore runtime / timing
   structs, and existing plugin scaffolding (`AddPlugin()`). Three similar
   lines beat a helper nobody else calls.
3. **Delete/modify existing code before creating new code.** A new file must
   first prove it cannot fit cleanly in an existing owner. Bugfixes are
   net-negative by default unless deletion/relocation is demonstrably
   impossible.
4. **Keep scope minimal.** Implement only the simplest complete solution; no
   speculative flags, compatibility shims, policy scaffolding, or unrelated
   cleanup. Match the surrounding file's style (Naming table below). Tests are
   out of scope by default — rely on `ctest` and the AICore validation gate;
   add minimal test code only for an uncovered, high-risk regression path.
5. **Ship zero-regression, production-ready changes.** Understand what you
   remove instead of keeping broken code as insurance. Run the relevant gate
   before handing back: `ctest`, `validate_all.py` on **every affected
   backend**, and controlled A/B (`--baseline-build`) for any performance
   claim. Accuracy needs task-specific numeric gates; backend parity does not
   replace upstream-framework truth. Any VTK or Qt code change additionally
   requires the **VTK / Qt Compatibility Gate** below.

**Review gate:** for every addition, decide whether deleting or changing
existing code would have fixed the problem instead — if it would, that is a
blocking finding. AI/automation CLI must go through the
`cli-anything-acloudviewer` toolchain (never guess binary args). Doc edits stay
incremental (add rows/sections; do not rewrite existing paragraphs).

## Project Overview

ACloudViewer is an open-source **3D point cloud and mesh processing** application and library, descended from CloudCompare with integrations for Open3D, ParaView-style visualization, **COLMAP** reconstruction, VTK rendering, Python bindings, and optional **AI inference** (Depth Anything V3, FreeSplatter via ggml). Primary language: **C++17**. GUI: **Qt 5/6**. Optional **CUDA**, **Vulkan** (Linux/Windows), **Metal** (macOS), and **Python 3.10+**.

Main deliverables:

| Target | Description |
|--------|-------------|
| **ACloudViewer** | Full Qt GUI (`app/`) |
| **CloudViewer** | Library / lighter viewer build |
| **libAICore.so** | Monolithic inference runtime for all AICore tasks (`core/AICore/`) |
| **COLMAP** | Reconstruction stack (`libs/Reconstruction/`, optional) |
| **Python** | `cloudViewer` package via pybind (`libs/Python/`) |
| **Plugins** | Dynamic `.so` / `.dylib` under `plugins/core/` |

Agent control: JSON-RPC WebSocket plugin, MCP server, CLI harness — see `agent-integration/README.md`.

> **AI / automation must use the agent toolchain (important)**: all CLI interaction aimed at AI agents or automation scripts **must** go through the `cli-anything-acloudviewer` toolchain provided by `agent-integration/` (headless: calls the binary directly; GUI: goes through JSON-RPC). **Do not** guess binary arguments. Read `agent-integration/README.md` and `agent-integration/docs/CLI-QUICK-REFERENCE.md` first. Install: `pip install git+https://github.com/Asher-1/CLI-Anything.git#subdirectory=acloudviewer/agent-harness` (v3.1.0 installed on this machine).

## Directory Structure

| Path | Description |
|------|-------------|
| `CMakeLists.txt` | Root build; options for GUI, CUDA, plugins, AICore, reconstruction |
| `cmake/` | Version config, dependency helpers, print summaries |
| `3rdparty/` | Vendored and fetched deps (ggml, OpenCV, VTK, etc.) |
| `core/` | **CVCoreLib** (octree, algorithms) + **AICore** (DA3, FreeSplatter) |
| `libs/` | Application libraries (see Module Layers) |
| `app/` | **ACloudViewer** GUI: MainWindow, DB tree, reconstruction UI, plugins manager |
| `plugins/` | Qt plugins (`core/Standard/`, `core/IO/`), `cmake/Plugins.cmake` |
| `benchmarks/` | BUILD_BENCHMARKS-gated C++/Python benchmarks, task acceptance, numerical gates and A/B matrices |
| `examples/` | Sample C++ programs |
| `docs/` | Sphinx guides, compiling docs, plugin user guides |
| `docker/` | Container build scripts |
| `agent-integration/` | JSON-RPC / MCP / CLI agent docs and examples |
| `util/` | CI helpers (`ci_utils.sh`, `ci_utils.ps1`) |
| `scripts/` | Platform build scripts |
| `.github/workflows/` | CI: Ubuntu, macOS, Windows, CUDA, docs, agent-integration |
| `BUILD.md` | CMake option table and build recipes |
| `plugins/README.md` | Plugin catalog index |

## Module Dependency Layers (bottom → top)

| Layer | Path | Description |
|-------|------|-------------|
| Third-party | `3rdparty/` | ggml, Eigen, FLANN, zlib, optional OpenCV/FFmpeg |
| Core algorithms | `core/` (`CVCoreLib`) | Point cloud structures, octree, scalar fields, basic processing |
| AI inference | `core/AICore/` | One `libAICore`: public C ABI, task sessions, shared runtime, private ggml backends |
| Database / entities | `libs/CV_db/` | `ccHObject`, `ccPointCloud`, `ccMesh`, `ecvImage`, DB tree model |
| I/O | `libs/CV_io/` | File readers/writers shared with core |
| Visualization | `libs/VtkEngine/` | VTK/GL pipeline, display tools, LOD |
| App common | `libs/CVAppCommon/` | Shared dialogs, UI widgets |
| Reconstruction | `libs/Reconstruction/` | COLMAP-derived SfM/MVS; `DA3DepthController`, fusion |
| Unified library | `libs/cloudViewer/` | Object libraries assembled into CloudViewer lib |
| Python | `libs/Python/` | pybind11 module |
| Plugin API | `libs/CVPluginAPI/`, `libs/CVPluginStub/` | `ccStdPluginInterface`, stub loader |
| GUI app | `app/` | Main window, properties tree, reconstruction widgets |
| Plugins | `plugins/core/` | qDA3, qFreeSplatter, qManualCalib, qSIBR, qGKD, qLingbotMap, I/O filters, … |

## Key Classes & Files

| Class / File | Location | Purpose |
|--------------|----------|---------|
| `ccHObject` | `libs/CV_db/` | Base of DB hierarchy (clouds, meshes, groups, images) |
| `ccPointCloud` | `libs/CV_db/include/ecvPointCloud.h` | Point cloud + scalar fields + colors + octree child |
| `ccMesh` | `libs/CV_db/` | Triangle mesh entity |
| `ecvImage` | `libs/CV_db/include/ecvImage.h` | Raster / depth image in DB; DA3 depth hooks |
| `ecvMainAppInterface` | `libs/CVAppCommon/` | App facade: DB root, views, console, selection |
| `ecvDisplayTools` / `ecvGenericGLDisplay` | `libs/VtkEngine/` | Opacity, light intensity, redraw, multi-view refresh |
| `ccStdPluginInterface` | `libs/CVPluginAPI/` | Standard plugin base; `getActions()`, selection callbacks |
| `AddPlugin()` | `plugins/cmake/Plugins.cmake` | Register plugin target (Standard / IO / GL) |
| `AutomaticReconstructionController` | `app/reconstruction/` | GUI wrapper for automatic SfM/dense pipeline |
| `DA3DepthController` | `libs/Reconstruction/src/controllers/` | DA3 sparse/dense integration with reconstruction |
| `aicore_depth_*` | `core/AICore/include/aicore/depth_capi.h` | DA3 C API |
| `aicore_gaussian_*` | `core/AICore/include/aicore/gaussian_capi.h` | FreeSplatter C API |
| `aicore_image_view` | `core/AICore/include/aicore/image_view.h` | Borrowed, stride-aware decoded-image input |
| `aicore_pipeline_timings` | `core/AICore/include/aicore/pipeline_timing.h` | Common stage timing contract |
| `aicore_runtime_shutdown` | `core/AICore/include/aicore/runtime_capi.h` | Idempotent process-runtime cleanup |
| `JsonRPCPlugin` | `plugins/core/Standard/qJSonRPCPlugin/` | WebSocket RPC for agents (port 6001) |
| `ecvPropertiesTreeDelegate` | `app/db_tree/` | DB property panel (opacity, light, recursive group apply) |

Plugin entry: each plugin implements `QObject` + `ccStdPluginInterface`, ships `info.json` + `.qrc`.

## Benchmark Ownership Contract

Follow the Open3D/COLMAP separation: root `benchmarks/` owns all performance,
backend acceptance, speed/A-B matrices and numerical regression gates. AICore
`include`/`src` own production ABI/inference/catalogs, `tests` owns correctness,
and `tools` owns offline artifact producers. Enable `BUILD_BENCHMARKS=ON` to
build benchmark targets, `aicore-validate-all` or `aicore-yolo-model-matrix`.
Run `python3 benchmarks/contracts/check_benchmark_boundaries.py --root .` before
review; do not add benchmarks or gates back under production libraries.

## AICore Architecture Contract

- Keep one monolithic `libAICore`; do not add a shared library per task.
- Plugins consume public `aicore/*` C headers. Qt, STL, OpenCV, exceptions, and
  ggml types never cross the ABI.
- Decoded images cross the boundary as borrowed `aicore_image_view` values with
  their actual row stride and RGB/RGBA/GRAY/BGR/BGRA format.
- Inference returns typed results. Path, tight-RGB, JSON, and encoded-image APIs
  are compatibility/export boundaries and must not drive frame inference.
- Every pipeline uses the common timing struct and reports only truthful stages
  through `valid_fields`.
- Each context owns model/session/cache state; physical backend handles may be
  shared by `BackendLease`. Cache invalidation must be owner-scoped.
- Per-task shutdown delegates to `aicore_runtime_shutdown()` and must not destroy
  live contexts.
- Task behavior is configured through options, never task-local environment
  variables. Production code contains no developer-machine absolute paths.
- ggml changes are ordered patches in `3rdparty/llama/llama-patches/manifest.yaml`;
  extracted `build*/ggml/` trees are disposable.
- Accuracy requires task-specific numeric gates. Backend parity does not replace
  upstream-framework truth. Performance claims require controlled A/B evidence.

See `.agents/skills/acloudviewer-aicore-plugin/SKILL.md` for the full data-flow,
lifecycle, plugin-worker, testing, and review checklist.

## VTK / Qt Compatibility Gate (mandatory for every VTK / Qt change)

Every change touching Qt code (widgets, signals, events, dialogs), the VTK
rendering pipeline, GL symbol linkage, or platform-conditional paths must pass
this gate before hand-back. Full contract:
`.agents/skills/acloudviewer-qt-compat/SKILL.md`; root-cause ledger:
`.agents/skills/acloudviewer-qt-compat/references/root-causes.md`; single
source of truth for Qt shims: `core/include/QtCompat.h`.

**Support matrix — no cell may regress:**

| Platform / CI | Qt | VTK / PCL | Hard rules |
|---|---|---|---|
| Linux focal/jammy (20.04/22.04) | Qt 5.12.8 / 5.15.3 (dev 5.14.2) | VTK 9.3.1 + PCL 1.14.1 | system Qt5 only; `-DUSE_QT6=OFF` |
| Linux noble (24.04) | Qt 6.4.2 (apt) | VTK 9.4.2 + PCL 1.15.1 | `-DUSE_QT6=ON` |
| Linux resolute (26.04) | Qt 6.10.2 (apt) | VTK 9.4.2 + PCL 1.15.1 | CUDA 13.x images force gcc-14 |
| macOS (conda) | Qt 6 (`qt6-main`) | conda VTK | no Vulkan; `PLUGIN_STANDARD_QSIBR=OFF`; QVTK reports device pixels |
| Windows (conda) | Qt 6 (`qt6-main`) | Prebuilt VTK 9.3.1 shared DLLs; App builds PCL 1.14.1 | Vulkan/CUDA allowed |

A Qt6 build pairs with VTK 9.4.2 (`-DVTK_QT_VERSION=6`), a Qt5 build with
VTK 9.3.1; each Qt minor needs its own VTK/PCL prefix (forward-ABI only).
VTK ≥ 9.1 officially supports Qt6 — a Qt6-only failure is GL linkage or Qt
behavior, never "VTK incompatible with Qt6"; do not downgrade versions to mask it.

**Pre-change checks (design):**

1. Qt version differences resolve in `core/include/QtCompat.h`
   (QtCore/QtWidgets level), never scattered `#if QT_VERSION` at call sites.
   A shim needing a module not every consumer links (e.g. Qt Svg) stays in the
   private holder (qlementine's `QtCompat.hpp`), never in the repo-wide header.
2. VTK version differences gate on
   `VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(...)` at the owning file (see
   `libs/VtkEngine/`). Load-bearing deltas: 9.4 loads GL via glad and drops
   `VTK::opengl`; ≥ 9.3 aborts `DeviceRender` if `UseImageBasedLightingOn()`
   is set without an environment texture.
3. GL-symbol and rpath problems are fixed in CMake only (GLEW hidden
   visibility, `--exclude-libs,libbluegl.a` for filament, `--disable-new-dtags`
   rpath) — never worked around in source or by bundling another GL loader.
4. Platform and version conditions combine: macOS && VTK ≥ 9.4 needs the glad
   `dlsym` preload in `QVTKOpenGLWidgetBase`; macOS Qt6 needs TouchPad touch
   filtering; event delivery to VTK scales by `devicePixelRatioF()` and
   forwards modifiers on every platform.
5. New Qt API usage must exist across 5.12 → all 6.x minors; if behavior
   differs, extend `QtCompat.h` with the next feature number (feature list at
   the top of the header).

**Verification (hand-back):**

1. Build the affected targets and run the focused `ctest -R <subset>` on
   **both** Qt majors — `build_app` (Qt5) and the Qt6 per-minor trees
   `build_app_qt64` (Qt 6.4.2, noble CI cell) / `build_app_qt610` (Qt 6.10.2,
   resolute CI cell). Build with `-j24` max; repeat flaky GUI/GL tests 3×.
2. Offscreen GL tests need a real GL context: `xvfb-run -a` +
   `QT_QPA_PLATFORM=xcb` (the offscreen platform has no `QOpenGLWidget` GL).
   Graphics and model selections skip under a bare ctest; export
   `CLOUDVIEWER_TEST_RUN_HEAVY=1` to run them.
3. A failing test is an unlocated bug: never skip, weaken assertions, or mark
   "legacy". Both Qt majors must pass after the fix.
4. Append a symptom → essence → fix triple to `references/root-causes.md` **only**
   when the root cause is a cross-Qt-major behavior difference, GL symbol linkage,
   rpath propagation, a platform-conditional path, or a `QtCompat.h` shim. Any other
   root cause (generic C++/MSVC/Windows-SDK, model-catalog or inference logic,
   test-harness/CI plumbing, version-independent VTK rendering ownership) belongs to
   its owning subsystem, not to this ledger.
5. CI stays single-sourced: Linux Qt major derives from the Ubuntu release via
   `docker/docker_build.sh` (`set_qt_vars`); macOS/Windows are Qt6-only (conda).
   Never reintroduce parallel Qt6 scripts, env files, or target names.

## Common Commands (quick reference)

Verified against the repo's actual scripts; full recipes follow in Build
Instructions / Testing. Run from the repo root unless noted. Current CMake
targets and test output override historical command names.

```bash
# format / lint — pinned in python/requirements_style.txt (clang-format 18, yapf 0.43)
pip install -r python/requirements_style.txt
python util/check_style.py            # check C++ (.clang-format: Google, 4-space, 80-col) + Python (.style.yapf)
python util/check_style.py --apply    # auto-fix in place

# C++ unit tests (BUILD_UNIT_TESTS defaults OFF)
cmake -S . -B build_app -DBUILD_UNIT_TESTS=ON ...    # full flags: see Build Instructions
cmake --build build_app -j "${BUILD_JOBS:-4}"
ctest --test-dir build_app --output-on-failure
# Bare ctest runs the hermetic unit selection; capability probes (model, gpu,
# graphics, network) exit with skip code 77 unless CLOUDVIEWER_TEST_RUN_HEAVY=1
# is set. tests/Run.cmake sets it for every profile entry; a focused manual
# probe run opts in with CLOUDVIEWER_TEST_RUN_HEAVY=1 ctest -R <test>
# (see tests/README.md).

# AICore real-asset gate (requires BUILD_BENCHMARKS=ON; LIGHT tier default; --full = complete matrix / release evidence)
cmake --build build_app --target aicore-validate-all -j1   # one-click: build probes + fetch catalog + run
python3 benchmarks/aicore/gates/validate_all.py --build build_app --backend cuda \
  --output build_app/Testing/aicore_validation.json        # + --full / --baseline-build <before> / --models <glob>
# focused AICore targets: aicore-fast-tests, aicore-contract-tests, aicore-model-tests

# CI helper — a FUNCTION LIBRARY, not a CLI (source it, then call functions)
source util/ci_utils.sh               # build_gui_app / run_cpp_unit_tests / run_all_tests / build_docs / ...
bash util/tests/test_ci_utils.sh      # contract test for the helper itself

# platform build scripts
util/install_deps_ubuntu.sh assume-yes          # Linux apt deps (ACLOUDVIEWER_SKIP_VULKAN_SETUP=1 to skip Vulkan)
./scripts/build_macos.sh                         # macOS app + wheels (conda activate first)
python ./scripts/build_win.py                    # Windows app + wheel (conda activate first)
docker/build-release.sh                          # Linux CUDA wheel (22.04); build-release-conda.sh adds BUILD_WITH_CONDA=ON

# agent CLI / MCP — headless unless noted; never guess binary args (see agent-integration/)
cli-anything-acloudviewer info                   # environment
cli-anything-acloudviewer convert in.ply out.pcd
cli-anything-acloudviewer process subsample in.ply -o out.ply
cli-anything-acloudviewer reconstruct auto ./imgs -w ./ws --quality high
cli-anything-acloudviewer --json scene list      # GUI scene tree (needs GUI)
cli-anything-acloudviewer-mcp --mode headless    # MCP stdio server

# ggml upgrade / reconstruction alignment verification
python benchmarks/aicore/gates/ggml_upgrade_verify.py            # contract: .agents/skills/ggml-upgrade
python scripts/check_colmap_alignment.py
```

> Stale-name guard: `test_capi` and `test_bag_reader` from older prose do not
> exist on this branch — use the AICore targets above; qManualCalib tests live
> on the `qcalib` branch only.

## Build Instructions

**Canonical references** (full flag lists, wheel builds, troubleshooting):

| Platform | Guide | Automation |
|----------|-------|------------|
| Linux (Ubuntu) | [compiling-cloudviewer-linux.md](docs/guides/compiling_doc/compiling-cloudviewer-linux.md) | [docker/build-release.sh](docker/build-release.sh), [docker/build-release-conda.sh](docker/build-release-conda.sh) |
| macOS | [compiling-cloudviewer-macos.md](docs/guides/compiling_doc/compiling-cloudviewer-macos.md) | [scripts/build_macos.sh](scripts/build_macos.sh) |
| Windows | [compiling-cloudviewer-windows.md](docs/guides/compiling_doc/compiling-cloudviewer-windows.md) | [scripts/build_win.py](scripts/build_win.py) |

CMake option reference: **[BUILD.md](BUILD.md)**.

### Python environment: Conda vs pyenv

| Platform | Recommended path | Key CMake flags |
|----------|------------------|-----------------|
| **Linux** | **Option A — pyenv + apt** (CI, clean env) | `-DBUILD_WITH_CONDA=OFF`, explicit `-DPython3_EXECUTABLE` / `-DPython3_LIBRARY`, `-DCMAKE_PREFIX_PATH=<Qt>` |
| **Linux** | **Option B — Conda** (reproducible Qt/VTK/CGAL) | `-DBUILD_WITH_CONDA=ON`, `-DCONDA_PREFIX=$CONDA_PREFIX`, `-DCMAKE_PREFIX_PATH=$CONDA_PREFIX` |
| **macOS** | **Conda only** (see guide) | Same as Linux Option B + `-DUSE_QT6=ON`; env from `.ci/conda_macos_cloudViewer.yml` (Qt6, Python 3.10–3.13) |
| **Windows** | **Conda only** (see guide) | Same as Linux Option B + `-DUSE_QT6=ON`; run `scripts/setup_conda_env.ps1`; env from `.ci/conda_windows_cloudViewer.yml` (Qt6, Python 3.10–3.13) |

Linux Option A also runs `util/install_deps_ubuntu.sh assume-yes` and sets up **pyenv** Python 3.10–3.13 before configure. Conda paths on all platforms: create env → `conda activate cloudViewer` → export `PKG_CONFIG_PATH` / `LD_LIBRARY_PATH` (Linux) or `PATH` (macOS) as in the platform guide.

> **Qt note:** Qt 6 only on Ubuntu 24.04+; on 20.04/22.04 use `-DUSE_QT6=OFF`. **macOS / Windows:** the conda env files ship Qt6 only (`qt6-main`), so both the app (Python 3.13 only on every branch; one package name on every platform) and the wheels (3.10–3.13 on main/tags, same range as Linux; 3.13 only on non-main) build with `USE_QT6=ON`; no `boost` pin (the conda-forge `boost` meta package has no cp313 build, `libboost-devel` comes via flann/cgal/pcl/vtk). **macOS:** `PLUGIN_STANDARD_QSIBR=OFF` in CI (OpenGL/Metal limits).

### Parallel jobs and memory

Full builds (many plugins + OpenCV + reconstruction + AICore) can **OOM** on machines with ≤16 GB RAM if you use all cores.

```bash
# Linux — default (enough RAM, e.g. 32GB+)
BUILD_JOBS=$(nproc)

# Linux / macOS — limited RAM: cap jobs (CI uses 4; docs suggest -j4)
BUILD_JOBS=4
# or: BUILD_JOBS=$(( $(nproc) / 2 ))
```

| Platform | Build command |
|----------|---------------|
| Linux (Make) | `make -j"${BUILD_JOBS}"` after `cmake ..` in `build_app/` |
| Linux/macOS (Ninja) | `cmake --build build_app -j "${BUILD_JOBS}"` |
| macOS (Make) | `make -j"$(sysctl -n hw.logicalcpu)"` — or set `BUILD_JOBS` lower if OOM |
| Windows | `$env:NPROC = 4` then `cmake --build . --config Release --parallel $env:NPROC` |

If linking fails with “Killed” or “c++: fatal error: Killed”, reduce `BUILD_JOBS`, add swap, or disable heavy targets (`-DBUILD_CUDA_MODULE=OFF`, fewer `PLUGIN_*`).

### Linux — Option A (pyenv + system packages)

```bash
util/install_deps_ubuntu.sh assume-yes
# pyenv: install Python 3.13, then resolve paths (see linux guide § A2–A3)

mkdir -p build_app && cd build_app
cmake \
    -DDEVELOPER_BUILD=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_WITH_CONDA=OFF \
    -DCMAKE_PREFIX_PATH="${QT_DIR}" \
    -DPython3_EXECUTABLE="${PYTHON_EXE}" \
    -DPython3_ROOT_DIR="${PYTHON_ROOT}" \
    -DPython3_LIBRARY="${PYTHON_LIB}" \
    -DBUILD_OPENCV=ON \
    -DBUILD_RECONSTRUCTION=ON \
    -DUSE_VTK_BACKEND=ON \
    -DUSE_QT6=OFF \
    -DAICore_ENABLED=ON \
    -DPLUGIN_STANDARD_QDA3=ON \
    -DPLUGIN_STANDARD_QDEEPLSD=ON \
    -DPLUGIN_STANDARD_QFACEDETECT=ON \
    -DPLUGIN_STANDARD_QFREESPLATTER=ON \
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
    -DPLUGIN_STANDARD_QLIGHTGLUE=ON \
    -DPLUGIN_STANDARD_QANYLABELING=ON \
    -DPLUGIN_STANDARD_QMULTIVIEWRECON=ON \
    -DPLUGIN_STANDARD_QOPENPCDET=ON \
    -DPLUGIN_STANDARD_QINSTANTMESH=ON \
    -DPLUGIN_STANDARD_QVLXSEEK=ON \
    -DPLUGIN_STANDARD_QWEVISONE=ON \
    -DPLUGIN_STANDARD_QQUERYSPLAT=ON \
    -DPLUGIN_STANDARD_QJSONRPC=ON \
    ..
make -j"${BUILD_JOBS:-$(nproc)}"
```

### Linux — Option B (Conda)

```bash
conda env create -f .ci/conda_cloudViewer.yml   # adjust Python version per guide
conda activate cloudViewer
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

mkdir -p build_app && cd build_app
cmake \
    -DDEVELOPER_BUILD=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_WITH_CONDA=ON \
    -DCONDA_PREFIX=$CONDA_PREFIX \
    -DCMAKE_PREFIX_PATH=$CONDA_PREFIX \
    -DBUILD_OPENCV=ON \
    -DBUILD_RECONSTRUCTION=ON \
    -DAICore_ENABLED=ON \
    -DPLUGIN_STANDARD_QDA3=ON \
    -DPLUGIN_STANDARD_QDEEPLSD=ON \
    -DPLUGIN_STANDARD_QFACEDETECT=ON \
    -DPLUGIN_STANDARD_QFREESPLATTER=ON \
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
    -DPLUGIN_STANDARD_QLIGHTGLUE=ON \
    -DPLUGIN_STANDARD_QANYLABELING=ON \
    -DPLUGIN_STANDARD_QMULTIVIEWRECON=ON \
    -DPLUGIN_STANDARD_QOPENPCDET=ON \
    -DPLUGIN_STANDARD_QINSTANTMESH=ON \
    -DPLUGIN_STANDARD_QVLXSEEK=ON \
    -DPLUGIN_STANDARD_QWEVISONE=ON \
    -DPLUGIN_STANDARD_QQUERYSPLAT=ON \
    -DPLUGIN_STANDARD_QJSONRPC=ON \
    ..
make -j"${BUILD_JOBS:-$(nproc)}"
```

### macOS / Windows

Follow the platform guide; do **not** copy the Linux pyenv recipe on macOS/Windows.

```bash
# macOS (after conda activate)
./scripts/build_macos.sh 2>&1 | tee build.log
```

```powershell
# Windows (PowerShell, after conda activate)
python .\scripts\build_win.py
# or manual: cmake -G "Visual Studio 17 2022" -A x64 -DBUILD_WITH_CONDA=ON ...
#            cmake --build . --config Release --parallel $env:NPROC
```

### Feature toggles (add to any configure line)

```bash
# Manual calibration — the plugin lives on the `qcalib` branch
# only; the switch is a no-op on branches without plugins/core/Standard/qManualCalib.
-DPLUGIN_STANDARD_QMANUAL_CALIB=ON

# Agent JSON-RPC
-DPLUGIN_STANDARD_QJSONRPC=ON

# qSIBR viewer (Linux/Windows; OFF on macOS)
-DPLUGIN_STANDARD_QSIBR=ON

# GPU (Linux/Windows; not macOS)
-DBUILD_CUDA_MODULE=ON -DBUILD_COMMON_CUDA_ARCHS=ON
```

| Option | Role |
|--------|------|
| `BUILD_WITH_CONDA` | ON = Conda-managed deps; OFF = system apt + pyenv (Linux only) |
| `AICore_ENABLED` | Build `libAICore.so`; auto-enables `GGML_ENABLED` |
| `BUILD_RECONSTRUCTION` | COLMAP + automatic reconstruction UI |
| `BUILD_CUDA_MODULE` | CloudViewer core CUDA (algorithms, pybind, qSIBR); independent of `AICore_USE_CUDA` |
| `PLUGIN_STANDARD_*` | Per-plugin toggles (see `BUILD.md`) |
| `MCALIB_BUILD_TESTS` / `MCALIB_BUILD_TOOLS` | qManualCalib tests and CLI tools |

**Outputs:** Linux/macOS → `build_app/bin/ACloudViewer`, `build_app/bin/libAICore.so`, `build_app/bin/plugins/libQ*_PLUGIN.so`; Windows → `build_app/bin/Release/ACloudViewer.exe` (plus plugins under `Release/`).

## Testing

```bash
# C++ unit tests (when BUILD_UNIT_TESTS=ON); hermetic selection only —
# capability probes skip (77) unless CLOUDVIEWER_TEST_RUN_HEAVY=1 is set
cd build_app && ctest --output-on-failure

# qDA3 / AICore tests (need GGUF assets; missing → exit 77 skip)
cmake -DAICore_ENABLED=ON -DAICore_BUILD_TESTS=ON -DBUILD_BENCHMARKS=ON ..
cmake --build build_app --target aicore-contract-tests -j "${BUILD_JOBS:-4}"   # real target; legacy name test_capi no longer exists

# Real-asset validation; default LIGHT tier (sam3/trellis run only their
# declared lightweight subsets). Missing rows fail unless explicitly allowed.
python3 benchmarks/aicore/gates/validate_all.py \
  --build build_app --backend cuda \
  --output build_app/Testing/aicore_validation.json

# Complete real-asset matrix (all sam3/trellis models and pipeline scenarios)
python3 benchmarks/aicore/gates/validate_all.py \
  --build build_app --backend cuda --full \
  --output build_app/Testing/aicore_validation.json

# Canonical one-click form: builds probes, verifies/downloads the catalog
# models of the selected tier under ~/cloudViewer_data/extract plus pinned
# task input fixtures, then runs that tier's matrix. Shared fixture archives
# are retained under ~/cloudViewer_data/download and their extracted consumed
# files are verified. Probe outputs and the model cache are kept by default;
# pass --clean-probe-outputs and/or --clean-model-cache (e.g. on
# space-constrained CI runners) to delete each task's raw probe outputs
# and/or consumed cached models as its rows are summarized.
cmake --build build_app --target aicore-validate-all -j1

# Local diagnosis only: unavailable downloads and exit-77 probes are recorded
# and skipped; the report verdict is INCOMPLETE and is not release evidence.
python3 benchmarks/aicore/gates/validate_all.py \
  --build build_app --backend cuda --allow-incomplete \
  --output build_app/Testing/aicore_validation-incomplete.json

# qManualCalib bag reader
cmake -DPLUGIN_STANDARD_QMANUAL_CALIB=ON -DMCALIB_BUILD_TESTS=ON ..
cmake --build build_app --target test_bag_reader -j
./build_app/bin/plugins/test_bag_reader

# Agent integration (Python, separate harness repo)
pytest cli_anything/acloudviewer/tests/ -v
```

Test data: `examples/test_data/` (CMake download list); qManualCalib ships `plugins/core/Standard/qManualCalib/tests/data/`.

### Reusing the AICore one-click gate

The default gate is the LIGHT tier for the selected backend and task set: it
reads the built model catalog, validates pinned SHA-256 values, downloads
missing or corrupt GGUF files into their task folders under
`~/cloudViewer_data/extract`, and fails on any unavailable model, uncovered
catalog row (within the tier), probe skip, accuracy error, unstable output,
or performance regression. It must not infer the supported matrix from
whichever files happen to be cached locally. Tasks that declare a lightweight
subset in `validation_manifest.json` (`"light": true` / `"light_globs"` —
currently sam3: two tiny q8_0 SAM variants; trellis: coarse q8 pipeline;
yolo: per-task-head q8_0 subset handed to the matrix script via
`--model-globs`; gaussian/freesplatter: the three q8_0 variants) run only
that subset by default because their full
families are large and slow; pass `--full` for the complete matrix — it is
the only form that is evidence for a complete regression, release, parity,
or speedup claim. `--models` (fnmatch patterns against model file names or
bundle scenario ids) runs individual models, bypassing the tier for the
selected tasks while narrowing the preflight and coverage audit to the
selection. Raw probe
outputs (`Testing/probes/`, `Testing/baseline-probes/`) and the model cache
are kept by default; `--clean-probe-outputs` deletes each task's probe
outputs and `--clean-model-cache` deletes the model files the run consumed
for each task as soon as its rows are summarized (intended for
space-constrained hosts such as CI runners; the model prune only removes
the tier's consumed files in the pinned catalog layout, shared models wait
for their last referencing task, and input fixtures are never deleted).

When repairing AICore or optimizing ggml ops, run the default command above on
every affected backend. Preserve before/after build directories and pass
`--baseline-build <before-build>` for controlled performance A/B. Use
`--allow-incomplete` only for an explicitly incomplete local loop: downloads
are still attempted, but unavailable models and their dependent scenarios are
listed in the JSON/Markdown report and skipped while available rows continue.

When adding an AICore task, model, pipeline, or dependent plugin, update all of:

1. The task model catalog, stable release URL, destination folder, and
   `core/AICore/include/aicore/asset_digests.h` SHA-256 entry.
2. `test_catalog_dump_urls --json`, so the model participates in automatic
   cache verification/download rather than private plugin logic.
3. A task-specific accuracy/performance/stability probe and its CMake target.
4. `benchmarks/aicore/gates/validation_manifest.json`, including exact ownership,
   coverage, dependencies, backend, pipeline, and quantization rows.
5. Runner tests proving failed downloads, incomplete filtering, scenario
   expansion, and that every catalog model has an inference consumer.

For TRELLIS specifically, `core/AICore/src/tasks/trellis/model_catalog.cpp` is
the source of truth for the complete published
`Asher-1/Trellis2-models` Hugging Face inventory. It owns resolver URLs, exact
LFS sizes, and SHA-256 values; qTrellis must read those values only through
`aicore_trellis_model_entry`. When HF publishes a new GGUF, add it to this
catalog, `asset_digests.h`, and a mandatory f16/q8/f32 manifest consumer before
claiming complete regression coverage. Do not add a second plugin model table
or mark published TRELLIS entries `local_only`. RMBG is a shared dependency:
qTrellis resolves it from `rmbg_models` through the RMBG cache API, while only
the TRELLIS pipeline weights belong in `trellis_models`; the regression catalog
must register each RMBG file once.

The authoritative detailed checklist and acceptance rules are in
`.agents/skills/acloudviewer-aicore-plugin/SKILL.md`.

## Documentation

| Audience | Location |
|----------|----------|
| Build / CMake | `BUILD.md`, `docs/guides/compiling_doc/` |
| Plugin catalog | `plugins/README.md` |
| AICore architecture and runtime | `core/AICore/README.md`, `core/AICore/docs/ARCHITECTURE.md` |
| AICore engineering contract | `.agents/skills/acloudviewer-aicore-plugin/SKILL.md` |
| AI user guides | `docs/guides/plugins/` |
| Per-plugin dev docs | `plugins/core/<Category>/<Plugin>/README.md` |
| Model / sample data cards | `plugins/core/Standard/q*/models/MODEL_CARD.md`, `qManualCalib/tests/data/DATA_CARD.md` |
| Sphinx API | `docs/source/` (plugin READMEs synced at doc-build via `docs/source/conf.py`) |
| Agents | `agent-integration/README.md` |

**When editing docs:** prefer **incremental** changes — add rows/sections for new plugins; do not rewrite existing paragraphs, retitle files, or merge unrelated links into one line (reduces merge conflicts).

## Code Style & Conventions

### Naming (CloudCompare heritage + newer code)

| Kind | Convention | Examples |
|------|------------|----------|
| Core entity classes | `cc` + PascalCase | `ccPointCloud`, `ccHObject`, `ccMesh` |
| App / engine classes | `ecv` prefix | `ecvMainAppInterface`, `ecvDisplayTools` |
| Plugins | `q` + PascalCase folder | `qDA3`, `qFreeSplatter`, `qManualCalib` |
| Plugin CMake target | `QDA3_PLUGIN`, `QFREESPLATTER_PLUGIN` | Uppercase + `_PLUGIN` |
| Files | Often camelCase with prefix | `ecvPointCloud.cpp`, `DA3Dialog.cpp` |
| CMake options | `PLUGIN_STANDARD_QDA3`, `AICore_ENABLED` | UPPER_SNAKE |
| DB export naming | `ecvPluginDbNaming` | Prefixed entity names for plugin outputs |

New AICore / reconstruction code may use `snake_case` for functions and `PascalCase` for types; match the **surrounding file**.

### UI performance (VTK property panel)

- **Slider drag:** lightweight VTK preview + debounced `renderScene()`; avoid full DB/representation rebuild on every tick.
- **Slider release / spinbox commit:** full sync (`ensureRepresentation`, `changeEntityProperties`, refresh).
- **Folder recursion:** use `obj->isGroup()` (`HIERARCHY_OBJECT`), not merely `getChildrenNumber() > 0`.

### Plugins

- Standard: `plugins/core/Standard/<Name>/` — `CMakeLists.txt`, `info.json`, `.qrc`, `README.md`
- I/O: `plugins/core/IO/<Name>/`
- Register with `AddPlugin(NAME ...)`; link `CVCoreLib`, `CVPluginAPI`, `CVPluginStub`
- Scoped Cursor rules: `.agents/rules/acloudviewer-plugin-dev.mdc`

### Agent integration

- RPC methods: `category.action` in `JsonRPCPlugin::execute()`; update `rpcMethodsList()`
- Scoped rules: `.agents/rules/acloudviewer-agent-dev.mdc`
- **Three interfaces** (see `agent-integration/README.md`):
  - **JSON-RPC** (WebSocket 6001, real-time GUI control) — plugin `qJSonRPCPlugin`, `PLUGIN_STANDARD_QJSONRPC=ON`
  - **MCP Server** (stdio, for OpenClaw/Cursor/Claude Code) — `cli-anything-acloudviewer-mcp`
  - **CLI Harness** (Click, headless calls the binary directly / GUI via RPC) — `cli-anything-acloudviewer`
- **Common CLI operations** (headless, no GUI needed):
  - `cli-anything-acloudviewer info` / `formats` — environment and formats
  - `cli-anything-acloudviewer convert in.ply out.obj` — format conversion
  - `cli-anything-acloudviewer process <op> in.ply -o out.ply` — 55+ processing ops (subsample/normals/crop/icp/csf/ransac/m3c2/canupo/poisson/cork, etc.)
  - `cli-anything-acloudviewer reconstruct auto ./imgs -w ./ws` — COLMAP reconstruction
  - `cli-anything-acloudviewer view screenshot out.png` — GUI screenshot (requires GUI)
  - `cli-anything-acloudviewer --json scene list` — GUI scene tree
- **Running Python scripts (qPythonRuntime)**: run manually from the plugin panel in GUI mode; in CLI use `ACloudViewer -SILENT -PYTHON_SCRIPT x.py` (headless). Script examples: `plugins/core/Standard/qPythonRuntime/script_examples/`

### Formatting

- C++: clang-format — root `.clang-format` (Google base, 4-space indent, 80-col, C++17); pinned **clang-format 18** in `python/requirements_style.txt` (the historical clang-format-10 reference is stale). Check/fix via `python util/check_style.py [--apply]` (used by `style.yml`); match surrounding style in each module
- Python: yapf — `.style.yapf` (google), pinned **yapf 0.43** in `python/requirements_style.txt`; same `util/check_style.py` entry. Agent harness follows Click + pytest patterns. No root pre-commit config

## External Dependencies (summary)

| Library | Role |
|---------|------|
| Qt 5.12+ / 6.2+ | GUI, plugins, concurrent |
| Eigen3 | Linear algebra (core, reconstruction, AICore) |
| VTK | Rendering (`libs/VtkEngine/`) |
| OpenCV | Optional; required for qManualCalib, some reconstruction / image paths |
| ggml | ML inference backend in AICore |
| CUDA / Vulkan / Metal | Optional GPU (core, ggml, BEV in qManualCalib, qSIBR); Vulkan Linux/Windows only, Metal macOS only |
| FFmpeg | Optional H.264/HEVC in qManualCalib bag decode |
| COLMAP stack | Bundled under `libs/Reconstruction/` when `BUILD_RECONSTRUCTION=ON` |

Large downloads: [cloudViewer_downloads](https://github.com/Asher-1/cloudViewer_downloads) (GGUF releases `DA3`, `3dgs`; test assets in repo or `examples/test_data/download_file_list.json`).

### Platform ggml Backend Support

| Platform | Default GPU | Auto Device Order | Vulkan | Metal | CUDA | Notes |
|----------|------------|-------------------|--------|-------|------|-------|
| **macOS** | Metal | Metal → CPU | OFF (unsupported) | ON | OFF | MoltenVK translation limitations prevent Vulkan use |
| **Linux** | Vulkan | Vulkan → CPU | ON | OFF | Optional | CUDA priority when enabled: CUDA → Vulkan → CPU |
| **Windows** | Vulkan | Vulkan → CPU | ON | OFF | Optional | Same priority as Linux |

> **macOS Vulkan defect:** MoltenVK SPIR-V → MSL translation fails for complex ggml compute shaders (conv_transpose, quantized matmul). Metal is both native and faster. Vulkan support was removed from macOS builds in v3.9.5.

## Notable Plugins (quick index)

| Plugin | CMake | Notes |
|--------|-------|-------|
| qDA3 | `PLUGIN_STANDARD_QDA3` | Depth/pose/COLMAP; needs `AICore_ENABLED` |
| qLingbotMap | `PLUGIN_STANDARD_QLINGBOTMAP` | LingBot-Map (GCT) streaming RGB-D reconstruction; needs `AICore_ENABLED` (task `lingbot`) |
| qGKD | `PLUGIN_STANDARD_QGKD` | General keypoint detection (GKDT); needs `AICore_ENABLED` (task `gkd`) |
| qYOLO / qSAM3 / qTrellis / qRFDetr / qRMBG | `PLUGIN_STANDARD_QYOLO` etc. | Detection / segmentation / 3D-generation AICore plugins |
| qFreeSplatter | `PLUGIN_STANDARD_QFREESPLATTER` | 3D Gaussian splats; optional qSIBR viewer |
| qManualCalib | `PLUGIN_STANDARD_QMANUAL_CALIB` | Sensor/AVM calibration; sample data in-tree — **`qcalib` branch only** |
| qSIBR | `PLUGIN_STANDARD_QSIBR` | Gaussian / ULR viewers (CUDA, Linux/Win) |
| qJSonRPCPlugin | `PLUGIN_STANDARD_QJSONRPC` | Agent WebSocket API |

Full table: [plugins/README.md](plugins/README.md) and [BUILD.md](BUILD.md).

## CI & Release

- Workflows: `.github/workflows/ubuntu.yml`, `macos.yml`, `windows.yml`, `documentation.yml`, `agent-integration.yml`, `codeql.yml`
- Local CI helpers: `util/ci_utils.sh` (Linux), `util/ci_utils.ps1` (Windows)
- Version: `libs/cloudViewer/version.txt`; changelog: `CHANGELOG.md`

## Agent Token Economy

Rules for agent sessions (dsh web / CLI) to keep per-request context small:

- Build/test output enters context truncated: `cmake --build … 2>&1 | tail -n 40`,
  `ctest --output-on-failure 2>&1 | tail -n 60`; full logs go to a file
  (`> /tmp/build.log`) and only the tail is read on failure.
- Batch independent shell commands into one call; poll background jobs once
  after expected completion, never in tight loops.
- Start a new session for a new task; do not resume sessions idle for hours
  (prompt-cache expiry re-bills the entire context as fresh input).
- Keep the tool surface minimal: unused bundles (browser / widget-board /
  task-board) are disabled in the dsh web profile patch; do not re-enable them.
- Prefer low reasoning effort for routine edits; reserve high/xhigh for hard problems.

