# GitHub Actions Workflows

Reference for every workflow in `.github/workflows/`: trigger/runner/matrix
configuration, the compiler-cache mechanism of each job, and everything each
job uploads (artifacts and releases).

## 1. Workflow Inventory

| Workflow | File | Triggers | Runner(s) | Matrix / cells | Jobs |
|---|---|---|---|---|---|
| Windows | `windows.yml` | `workflow_dispatch` (`developer_build`, `cold_build`), `schedule` (Mon 03:00 UTC, cold-build gate), `push: main`, `release: released`, `pull_request` | `windows-2022` | app: `CONFIG` (Release/Debug) x `BUILD_CUDA_MODULE` (ON/OFF), py3.13 only; agent: CUDA ON/OFF; wheel: CUDA ON x py3.10–3.13 (PR: py3.13); test-wheel: py3.10–3.13 (PR: py3.13) | `windows`, `agent-integration`, `build-wheel`, `test-wheel` |
| Ubuntu | `ubuntu.yml` | `workflow_dispatch`, `push: main`, `release: released`, `pull_request` | `ubuntu-latest` (+ `ubuntu-20.04/22.04/24.04` for agent job) | docker: `cpu-focal`, `cpu-jammy`, `cpu-noble` (app: py3.13 via pyenv) | `skip-check`, `build-and-run-docker`, `agent-integration`, `aicore-tests` |
| Ubuntu CUDA | `ubuntu-cuda.yml` | same as Ubuntu | `ubuntu-latest` | docker: `cuda-focal`, `cuda-jammy`, `cuda-noble` (app: py3.13 via pyenv) | `skip-check`, `build-and-run-docker` |
| Ubuntu Wheel | `ubuntu-wheel.yml` | `workflow_dispatch`, `push: main`, `release: released`, `pull_request` | build: `ubuntu-latest` + Docker; test: focal build container, jammy/noble/resolute matching hosted release | focal/jammy/noble/resolute × py3.10–3.13 (non-main: py3.13); CPU + CUDA packages; fork PRs skipped | `skip-check`, `build-wheel` (includes focal runtime tests), `test-wheel` |
| MacOS | `macos.yml` | `workflow_dispatch`, `push: main`, `release: released`, `pull_request` | `macos-15` arm64 | app: py3.13 only; wheel: py3.10–3.13 (PR: py3.13) | `MacOS`, `agent-integration` (macos-15), `build-wheel` (includes wheel tests) |
| CodeQL Security Analysis | `codeql.yml` | `push: main`, `pull_request: main`, `schedule` (Mon 00:00 UTC), `workflow_dispatch` (`cpp-optimization`) | `ubuntu-24.04` | Python + C/C++ analyses | `analyze-python`, `analyze-cpp` |
| Documentation | `documentation.yml` | `workflow_dispatch`, `push: main`, `pull_request`, `release` | `ubuntu-latest` | — | `build-docs`, `deploy-docs` |
| Style Check | `style.yml` | `workflow_dispatch`, `push: main`, `pull_request` | `ubuntu-latest` | — | `style-check` (auto-formats PR branches, plus Vulkan/RealSense script checks) |
| Agent Integration | `agent-integration.yml` | `workflow_dispatch`, `push`/`pull_request` with `agent-integration/**`, `core/AICore/**`, plugin/AICore paths | per matrix | OS x Python (newest interpreter on macOS/Windows) | `test-basic` (Level 1+2+5), more levels |
| Prebuild App deps (VTK/PCL) | `app-prebuild-deps.yml` | `workflow_dispatch` only | docker (ubuntu) + `windows-2022` | Linux: per-codename tarball `vtk-pcl-deps-<codename>-vtk9.3.1-pcl1.14.1.tar.gz`; Windows: `vtk_9.3_win_shared.tar.gz` (Qt6-linked) | Linux job skips when the asset already exists; Windows job re-publishes on every dispatch (macOS app uses conda pcl/vtk instead — no packaging job) |
| Update Downloads Data | `update-downloads.yml` | `workflow_run` after Windows/MacOS/Ubuntu (main-branch completions only), `release` events, `workflow_dispatch` | `ubuntu-latest` | — | refreshes `downloads_data.json` |
| Clean release | `update-release.yml` | `workflow_run` after Windows/MacOS/Ubuntu/Ubuntu CUDA/Ubuntu Wheel (main-branch completions only) | `ubuntu-latest` | — | idempotent release-asset cleanup |
| npm publish | `npm-publish.yml` | `push: main` (npm/**), tags `npm-v*`, `workflow_dispatch`, `workflow_run` after the 5 uploaders (main-branch completions only), `release: published` (targeting main) | `ubuntu-latest` | — | `uploaders-complete` gate, `publish` (reconciles stable/`next` channels on npmjs + GitHub Packages mirror) |
| Wheel VTK Packages (static, no Qt) | `wheel-vtk-package.yml` | `workflow_dispatch` only | `ubuntu-latest` + Ubuntu 20.04 Docker | Linux static VTK archive (Windows shares the app archive; macOS uses conda — see §6) | `Linux` |
| WebRTC | `webrtc.yml` | `workflow_dispatch` only (pin commits) | Linux / Windows | — | WebRTC static libs build |

Notes:
- All build workflows honor `[skip ci]` in the head-commit message.
- PR runs on forks are skipped for publish-capable jobs (Ubuntu Wheel uses an
  explicit `skip-check` job; Windows/macOS use repo checks).
- Windows `COLD_BUILD=true` (releases, weekly schedule, explicit dispatch
  input) disables the compile cache end-to-end so shipped artifacts stay
  reproducible from clean sources; builds keep the full 360 min budget.

### Python version policy (all platforms)

One rule set, every platform — the per-workflow rows above are projections
of it:

- **App builds: one single Python on every branch, always the newest
  supported release (currently 3.13).** macOS/Windows ship Qt6 for every
  supported Python, and the Ubuntu docker lanes install one pyenv Python
  per codename, so a second app interpreter adds no dependency coverage
  anywhere.
  - macOS/Windows: `python_version: ['3.13']` in the app matrix
    (`macos.yml`, `windows.yml`).
  - Ubuntu: the `PYTHON_VERSION` pin of every app target in
    `docker/docker_build.sh` (cpu/cuda × focal/jammy/noble/resolute ×
    dev/release), consumed by `Dockerfile.ci`'s pyenv install.
- **Wheel builds own the multi-version matrix**: full supported range
  (3.10–3.13) on main/tags; newest supported version only on non-main
  branches (`is_main` + `exclude` pattern, `ubuntu-wheel.yml` is the
  reference; macOS/Windows mirror it).
- **Focal wheel coverage:** Ubuntu 20.04 follows the same Python matrix as
  the other Ubuntu versions: 3.10–3.13 on main/tags, 3.13 on non-main branches.
  Its CPU and CUDA wheels run `test_wheel` and the original
  `run_python_tests` suite inside the built focal image before artifact upload;
  a newer hosted runner does not establish the glibc 2.31 runtime baseline.
- **When a newer Python becomes the newest supported release**, move all
  app pins together (both workflow matrices + the docker app targets +
  the one-click local app builder
  `docs/guides/compiling_doc/setup_and_build_acloudviewer_linux.sh`) and
  extend the wheel range; never bump one platform alone.
- **Exempt (test harnesses, not app builds)**: the `agent-integration`
  jobs' `setup-python` interpreter on every platform, and the
  `aicore-tests` torch pin in `ubuntu.yml` (documented at the step).

## 2. Compiler-Cache Mechanisms

Cache never gates CI: every failure path degrades to a cold build
(`continue-on-error` everywhere; restore failure = cold build).

| Workflow / job | Mechanism | Key / storage | Path on disk | Restore / save policy |
|---|---|---|---|---|
| Windows `windows` (app) | sccache daemon + stash artifact pool | `sccache-win-app-cuda${ON/OFF}` (apache/infrastructure-actions/stash; one artifact per cell, newest run wins) | `${{ runner.temp }}\sccache` | restore → launcher wired via `CLOUDVIEWER_COMPILER_LAUNCHER` → trim (drop entries untouched since `SCCACHE_POOL_T0`, success only) → save on success/failure/cancelled build; retention 14 d, compression 0; skipped when `COLD_BUILD=true`; build timeout 330 min cached / 360 min cold |
| Windows `build-wheel` | sccache daemon + stash artifact pool | `sccache-win-wheel-cuda${ON/OFF}-py${py}`; **seeded** from both `sccache-win-app-cuda*` pools when its own stash missed (cold-start deadlock breaker) | `${{ runner.temp }}\sccache` | same trim/save policy as the app job (20 GB ceiling for the two-pass CUDA+CPU build) |
| Windows `agent-integration`, `test-wheel` | none | — | — | downloads artifacts only |
| Ubuntu / Ubuntu CUDA (docker build) | ccache snapshots on release assets | `ccache-ubuntu-${CI_CONFIG}-run-${run_id}-${attempt}.tar.gz` on `Asher-1/cloudViewer_downloads` release `ci-ccache` | `.ccache/` restored before Docker COPY; `.ccache-export.tgz` exported once by `docker/docker_build.sh` | `util/ci_cache.py`: newest complete generation → older generation → legacy fixed-name seed; publish only completed exports in [50 MiB, 2 GiB), verify upload, then retain two generations; **no branch dimension**, no destructive `--clobber`; uploads use `ACCESS_TOKEN` |
| Ubuntu Wheel (docker build) | ccache snapshots on release assets | `ccache-ubuntu-wheel-${codename}-py${py}-run-${run_id}-${attempt}.tar.gz` (noble omits `${codename}-` for compatibility) | `.ccache/` → container → `.ccache-export.tgz` | same publication policy as Ubuntu; per-codename/Python pools; compressed entries on ccache 3.7 and 4.x; counters reset once before the two-pass build |
| MacOS `MacOS` (app) | ccache + stash artifact pool | `ccache-macos-${runner.arch}-app` | `${{ github.workspace }}/.ccache` | local `restore-stash` retries metadata queries with stderr, then tries the base/default branch; upstream stash/save format unchanged; `ccache -z` before build; save on success/failure build, retention 14 d |
| MacOS `build-wheel` | ccache + stash artifact pool | `ccache-macos-${runner.arch}-wheel-py${py}` | `${{ github.workspace }}/.ccache` | same restore/save policy as the app; no obsolete release-asset fallback (Python 3.13 never had a legacy seed) |
| CodeQL | CodeQL built-in caches (traps/queries) | managed by `github/codeql-action` | runner-managed | not repo-visible; no `actions/cache` steps |
| Documentation, Style, VTK Packages, WebRTC, App Prebuild deps, Update-* | none | — | — | prebuilt-deps are the cache for normal CI (see `linux-prebuild-deps` / `windows-prebuild-deps` releases below) |

## 3. Artifact & Release Uploads

Artifact uploads marked *always* run with `if: always()` +
`continue-on-error: true` (evidence survives failed builds).

| Workflow / job | Name | Path | When |
|---|---|---|---|
| Windows `windows` | `windows-diagnostics-<CONFIG>-cuda<CUDA>` | `${{ runner.temp }}\windows-build.log`, `build-timings.jsonl`, `sccache-*.json`, `ninja-*`, `build\**\.ninja_log` | always |
| Windows `windows` | `ACloudViewer-<ver>-<cuda/cpu>-win64.exe` (installer, `PACKAGE_INSTALLER_NAME`) | `${{ env.INSTALL_DIR }}\<installer>` | Release lane (`BUILD_SHARED_LIBS=OFF`) |
| Windows `windows` | release `main-devel` asset | installer `.exe` | `push: main` |
| Windows `windows` | tag release asset (softprops) | installer `.exe` | `release` tag |
| Windows `agent-integration` | — (downloads the installer artifact) | — | — |
| Windows `build-wheel` | `windows-wheel-diagnostics-py<py>-cuda<CUDA>` | `windows-wheel-build.log` + the same profiling evidence set | always |
| Windows `build-wheel` | `cloudviewer-*.whl` artifact | `${{ env.INSTALL_DIR }}/cloudviewer*.whl` (CUDA + CPU) | build success |
| Windows `build-wheel` | release `main-devel` / tag release | wheels | `push: main` / tag |
| Ubuntu `build-and-run-docker` | `ubuntu-build-log-<CONFIG>` | `/tmp/ubuntu-build.log` | always |
| Ubuntu `build-and-run-docker` | `ACloudViewer-devel-linux-x86_64-<CONFIG>` | `ACloudViewer-*.run` | build success |
| Ubuntu | release `main-devel` / tag release | `.run` installer | `push: main` / tag |
| Ubuntu CUDA | `ubuntu-cuda-build-log-<CONFIG>` | `/tmp/ubuntu-cuda-build.log` | always |
| Ubuntu CUDA | `ACloudViewer-devel-linux-x86_64-<CONFIG>` | `ACloudViewer-*run` | build success |
| Ubuntu CUDA | release `main-devel` / tag release | `.run` installer | `push: main` / tag |
| Ubuntu Wheel `build-wheel` | `ubuntu-wheel-build-log-<codename>-py<py>` | `/tmp/ubuntu-wheel-build.log`; `ubuntu-wheel-compile.log`, `ubuntu-wheel-ccache.log` from the compiler RUN | always (available files) |
| Ubuntu Wheel | `cloudviewer-*.whl` artifact | CUDA + CPU wheels in workspace root | build success |
| Ubuntu Wheel | release `main-devel` / tag release | wheels | `push: main` / tag |
| MacOS `MacOS` | `macos-build-log-<arch>` | `/tmp/macos-build.log`, `build/Testing/Temporary/LastTest.log`, `~/Library/Logs/DiagnosticReports/test_*.ips` | always |
| MacOS `MacOS` | `ACloudViewer-app-macosx-<arch>` | `${{ env.INSTALL_DIR }}/${{ env.DEVEL_PKG_NAME }}` (DMG) | build success |
| MacOS | release `main-devel` / tag release | DMG | `push: main` / tag |
| MacOS `build-wheel` | `macos-wheel-build-log-py<py>` | `/tmp/macos-wheel-build.log` | always |
| MacOS `build-wheel` | `cloudviewer-*.whl` artifact | `build/lib/python_package/pip_package/` | build success |
| MacOS `build-wheel` | release `main-devel` / tag release | wheels | `push: main` / tag |
| CodeQL `analyze-cpp` | `codeql-cpp-evidence-<opt>-<run_id>` | `codeql-evidence/`, `build/**/compile_commands.json` | after C++ analysis |
| Documentation `build-docs` | docs archive artifact (`acloudviewer-*-docs.tar.gz`) | repo-root archive | build success |
| Documentation | `docs-output`, `website-deploy` | build outputs, retention 1 d (hand-off to deploy job) | build success |
| Documentation | release `main-devel` / versioned release | docs archive | `push: main` / `release` |
| App Prebuild deps | `${TARBALL}` / `vtk_windows_shared` artifact + `linux-prebuild-deps` / `windows-prebuild-deps` release | `vtk-pcl-deps-<codename>-*.tar.gz` / `vtk_9.3_win_shared.tar.gz` | build success (Linux published once then skipped; Windows re-published with --clobber) |
| VTK Packages (Linux wheel static) | `vtk_linux_static` | `vtk*.tar.gz` + `checksum*.txt` | build success |
| WebRTC | `webrtc_release_<os>` | `webrtc_*.tar.gz` / `webrtc_*.zip` + `checksum_*.txt` | build success |
| Update Downloads Data | release `main-devel` | `downloads_data.json` | after build workflows |

## 4. Evidence Files Consumed from Artifacts

- `build-timings.jsonl` / `sccache-*.json` / `ninja-*` / `.ninja_log`
  (Windows diagnostics artifact): the only sources for stage-level timeout
  attribution and compiler-cache A/B once the ephemeral runner is gone.
  Written by `util/ci_utils.ps1` (`Invoke-CMakeStage`, `Write-SccacheStats`),
  whose contracts are unit-tested by `util/tests/test_ci_utils.ps1`.
- `.ccache-stats.txt` (Ubuntu docker builds): rendered into the job summary
  by the "Report ccache stats" step.

## 5. Maintenance Notes

- Consolidated platform test scripts (invoked one-line from their workflow;
  each is also runnable locally):
  - Windows: `scripts/platforms/windows/test_cumesh_smoke.ps1` — the CUDA
    lane's C++ contract test: a standalone plain-CUDA consumer (outside the
    main build tree) builds and its binaries are DLL-self-contained under a
    system-only PATH. It cannot live inside `tests.exe` by construction: the
    subject is standalone-ness of a consumer of the build, not code in it.
  - Windows: `scripts/platforms/windows/test_installer.ps1` — silent
    installer install, DLL-path setup, `ACV_BINARY` detection and
    `STATUS_DLL_NOT_FOUND` triage (plus `-Cleanup`).
  - macOS: `scripts/platforms/mac/test_installer.sh` — DMG attach, installer
    copy off the volume, Qt IFW silent install, detach retry, `ACV_BINARY`
    detection (plus `--cleanup`), invoked one-line from `macos.yml`.
- Tool-library unit tests: `util/tests/test_ci_utils.ps1` (pwsh 7.3+, run
  from `windows.yml`) covers the build-diagnostics layer of
  `util/ci_utils.ps1`; `util/tests/test_ci_utils.sh` (bash only, run from
  `ubuntu.yml` before any step sources the library) covers the strict-mode
  sourcing contract, the `CLOUDVIEWER_CMAKE_BIN` guard, the AICore `USE_*`
  option resolvers and the `python_release_deps_required` gate of
  `util/ci_utils.sh`.
- Windows C++ testing is unified in `Run-CppUnitTests`
  (`util/ci_utils.ps1`): `tests.exe` + foundation portability CTest
  executables + qPythonRuntime native gate — all unconditional parts of the
  entry (core/tests registers the foundation executables under
  `BUILD_UNIT_TESTS`, which every caller enables), shared by `windows.yml`,
  `build_win_app.ps1` and `build_win_wheel.ps1`.
- Windows compile-cache incident history and tuning rationale live in the
  step comments of `windows.yml` (ghac quota flood, release-asset 2 GiB
  thrashing, sccache version pinning).

## 6. Prebuilt Dependency Distribution Map (app vs wheel)

Linux builds use per-distribution dependency layers for the App and a
Focal-built static VTK archive for wheels. Windows shares a VTK archive
between the App and wheel. Both macOS builds use conda-forge.

| Consumer | Package | Producer workflow | Published at | Notes |
|----------|---------|-------------------|--------------|-------|
| Linux app (`ubuntu.yml`, `ubuntu-cuda.yml`) | `vtk-pcl-deps-<codename>-vtk9.3.1-pcl1.14.1.tar.gz` (+ noble/resolute vtk9.4.2/pcl1.15.1) | `app-prebuild-deps.yml` (Docker, `PREBUILD_DEPS_ONLY=ON`) | ACloudViewer release `linux-prebuild-deps` | installed into `/usr`; consumed via `docker/build_vtk_pcl_deps.sh consume` |
| Windows app (`windows.yml`) | `vtk_9.3_win_shared.tar.gz` (Qt6-linked shared) | `app-prebuild-deps.yml` Windows job | ACloudViewer release `windows-prebuild-deps` | Uses the pinned asset from the cloudViewer_downloads `vtk` release; see [BUILD.md](../../BUILD.md#app--wheel-dependency-matrix) for archive promotion. The App builds PCL from source against this VTK. |
| macOS app (`macos.yml`) | conda `pcl=1.15.1` + `vtk=9.4.*` (Qt6) | none (conda-forge) | `.ci/conda_macos_cloudViewer.yml` | headless PCL + Qt6-enabled VTK from conda-forge |
| Windows wheel (`windows.yml build-wheel`) | `vtk_9.3_win_shared.tar.gz` (Qt6-linked shared — **same archive as the Windows app**) | `app-prebuild-deps.yml` Windows job | ACloudViewer release `windows-prebuild-deps` | Uses the same pinned asset as the App, with `STATIC_WINDOWS_RUNTIME=OFF` and `USE_VTK_BACKEND=OFF`. The wheel links non-Qt VTK modules. |
| Linux wheel (`ubuntu-wheel.yml`) | `vtk_9.3_linux_x86_64_static.tar.gz` (static, non-Qt link set) | `wheel-vtk-package.yml` Linux job | cloudViewer_downloads release `vtk` | `vtk_build_or_download.cmake` UNIX branch (BUILD_VTK_FROM_SOURCE=OFF); focal baseline, compatible with focal/jammy/noble/resolute consumers. The pinned archive's objects identify Ubuntu 20.04/GCC 9.4; its URL and SHA-256 are unchanged |
| macOS wheel (`macos.yml build-wheel`) | conda `vtk=9.4.*` shared dylibs | conda-forge | `.ci/conda_macos.yml` | arm64 only in CI; `USE_SYSTEM_VTK=ON` even with `USE_VTK_BACKEND=OFF`. The existing wheel bundler copies the dependency closure, rewrites install names and signs the payload; no macOS VTK archive |

Rules:
- The Qt-bound VTK modules (`GUISupportQt` / `RenderingQt` / `ViewsQt`) are
  gated behind `USE_VTK_BACKEND=ON` in `vtk_build_or_download.cmake`: app
  builds enable them; wheel builds set `USE_VTK_BACKEND=OFF` and never link
  them. The Linux wheel archive producer excludes the Qt modules.
- Workflow files must exist on the default branch for `workflow_dispatch`
  to find them; dispatching a renamed workflow against a feature branch
  requires merging it to main first.
- Retired: `prebuild-deps.yml` (renamed), `vtk_packages.yml` (renamed),
  `vtk_build.cmake` (VTK 9.1-era wheel source-build file, superseded by
  `vtk_build_or_download.cmake`).

### macOS conda consolidation (2026-12-01)

Both macOS builds consume shared VTK from conda-forge and the App also
uses PCL. The macOS archive job, Intel download branch and Apple VTK
source-patch path have been removed.
`USE_VTK_BACKEND` keeps its original application rendering meaning and defaults
ON on all three operating systems; wheel builders explicitly set it OFF while
retaining VTK algorithms. Declare it before selecting the dependency source.
The standalone archive project uses VTK's `VTK_GROUP_ENABLE_Qt=YES/NO` setting
(default NO); the Windows producer explicitly selects YES. There is no second
`USE_VTK_BACKEND` default in the archive project.

The macOS wheel is intended to run without the build conda environment. Keep
both the existing Mach-O minimum-version check and the fresh-Python wheel test;
configuration or bundler unit checks do not establish native acceptance.

## Wheel scheduling and compiler-cache recovery

Each wheel matrix cell calls `ubuntu-wheel-cell.yml`, `macos-wheel-cell.yml`
or `windows-wheel-cell.yml`. On Windows and non-focal Ubuntu, the test job
depends only on its own build, uses an independent clean runner and downloads
only that cell's Python/platform artifacts. Ubuntu focal retains the CPU/CUDA
Docker tests on glibc 2.31 because
there is no Ubuntu 20.04 hosted runner. Main/product tags retain Python
3.10–3.13; non-main branches retain Python 3.13 only.

macOS tests reuse the cell's build runner to avoid another hosted arm64
allocation. `setup-python` selects independent CPython and `test_wheel` creates
a fresh venv; the build conda environment is temporarily renamed so its
libraries cannot hide missing wheel dependencies. The tests install the
produced wheel before artifact/release publication. A build and its test are serial within each cell; the full
four-Python matrix remains independent. This removes four runner acquisitions
per main/tag wave, but initial build allocation still depends on hosted capacity.

`util/ci_cache.py` owns release snapshot publication and the local
`restore-stash` action used by both macOS and Windows. Stash restore filters
expired artifacts and foreign repositories, retries read failures with the
original diagnostic and continues to the base branch if the head lookup fails.
Release publication never removes a working pool before a replacement is
verified; the legacy fixed-name asset remains a migration seed. Container
exports replace snapshots rather than overlaying evicted files onto old host
pools. The recovery/publication failure paths run in Style Check via
`python -W error util/tests/test_ci_cache.py -v`.

### End-to-end timing acceptance

Measure from workflow creation until **every expected wheel cell has built,
tested and uploaded successfully**, including acquisition queues and retry
delays. Record failed attempts separately; cancellation-to-rerun time is not
runner queue time. A shorter dependency wait or higher cache hit rate alone
does not establish full-matrix speedup.

The 2026-12-07 main observations (`5be21d942a6cfb89fb8b56f32e99f9cb21dbf6e4`
versus `40afb334475cc9456cb5753752cbdab70ac48853`) did not pass this gate:
Windows completed sooner, while Linux and macOS completed later. These are
historical observations, not controlled A/B results. In focal cp310, the CPU
changed from EPYC 9V45 to EPYC 7763; even the identical Python 3.10.22 build
before compiler-cache restoration was materially slower. In cp313, both
runs used EPYC 9V74 and the wheel build layer was faster after the split.
Do not attribute the whole focal matrix delay to the workflow change.

For a performance acceptance, compare matching source/build options, Python,
CPU model/core count, image/toolchain and cold/warm cache state, repeat samples,
and retain both full-matrix elapsed time and per-stage timings. Linux wheel
artifacts include the outer Docker log, the log teed **inside** the container
(`ubuntu-wheel-compile.log`), and per-compilation cache decisions
(`ubuntu-wheel-ccache.log`). An outer `tee` cannot recover BuildKit-clipped
output. CPU/full build phases print real/user/system times and cache counters;
the compile log records hardware and compiler digests before compilation.
The compiler RUN writes logs to a cache mount. Before each build,
`wheel-log-reset` clears prior diagnostics without invalidating compiled layers;
if the build fails, `wheel-log-export` retrieves this attempt's logs and the
caller returns the original build failure. Earlier dependency failures have
only the outer log; interrupted or failed diagnostic exports remain incomplete.
Native validation and full-matrix speedup for the macOS runner reuse change
remain pending until observed on the resulting commit.

Acceptance requires all expected Python/platform cells to pass build, wheel
tests and upload on that exact main SHA. Compare each platform's elapsed time
with its baseline, retaining every attempt and the raw job/step timestamps;
an incomplete or slower platform does not pass the full-matrix speedup gate.
Report the reduction in macOS wheel allocations (eight to four per main/tag
wave) separately from elapsed-time improvement. It removes the second
acquisition boundary but neither guarantees the first acquisition nor proves
an end-to-end speedup.
