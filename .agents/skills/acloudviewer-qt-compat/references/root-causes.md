# Qt5/Qt6 Root-Cause Ledger

Each entry: **Symptom → Essence → Fix (owner) → Verification**. Append new entries here.

## 1. Startup SIGSEGV: GLEW static symbol hijack

- **Symptom**: `0x0000000000000000 in ?? ()` called from
  `/opt/qt6/.../plugins/xcbglintegrations/libqxcb-glx-integration.so` →
  `QOpenGLContext::create()` → `QGuiApplicationPrivate::init()` → `ecvApplicationBase`.
- **Essence**: the executable statically links GLEW with default symbol visibility, so
  GLEW's `glGetString`/`glXGetProcAddress`-resolved functions are exported as dynamic
  symbols. The dynamic linker binds Qt's xcb-glx plugin GL calls to GLEW's
  **uninitialized** function pointers → call through NULL.
- **Fix**: `3rdparty/glew/CMakeLists.txt` set `C_VISIBILITY_PRESET hidden` and
  `CXX_VISIBILITY_PRESET hidden` on the GLEW target. Verify with
  `nm -D build_app_qt6/bin/ACloudViewer | grep glGetString` → must be `U` (undefined,
  resolved from system libGL at runtime), not `T`/`W`.
- **Verification**: GUI smoke under xvfb starts and renders; no startup crash.

## 2. Runtime library resolution: DT_RPATH vs DT_RUNPATH

- **Symptom**: Qt6/VTK 9.4 libraries under `/opt/qt6*` not found when launching the exe
  or loading plugins, despite rpath being set.
- **Essence**: `DT_RUNPATH` (new dtags) is **not transitive** — it only applies to the
  direct dependencies of the object that carries it, not indirect ones. `DT_RPATH`
  (old dtags) is transitive.
- **Fix**: link with `-Wl,--disable-new-dtags` to emit `DT_RPATH`; add the dependency
  lib dirs (`/opt/qt6-deps/lib`, `/opt/qt6/6.5.3/gcc_64/lib`) to shared-library rpath.
  Owners: `tests/Runtime.cmake` (test targets), `libs/Reconstruction/cmake/CMakeHelper.cmake`,
  and configure-level `CMAKE_BUILD_RPATH`/`CMAKE_INSTALL_RPATH` for the app.
- **Verification**: the rpath-dependent test subset (12 tests) passes; `ldd` resolves all libs.

## 3. VTK 9.4 glad runtime GL loading

- **Symptom**: VTK 9.4 build fails on `VTK::opengl` module / GL headers.
- **Essence**: VTK 9.4 "loads the appropriate OpenGL library at runtime using `glad`
  and no longer provides the `VTK::opengl` module" (official 9.4 release notes).
- **Fix**: gate GL header inclusion / module linkage by VTK version macros in VtkEngine.
- **Verification**: VtkEngine compiles against VTK 9.4.2 (Qt6) and 9.3.1 (Qt5).

## 4. Qt6 offscreen platform has no GL

- **Symptom**: GL-widget tests fail/skip under `QT_QPA_PLATFORM=offscreen` on Qt6.
- **Essence**: the offscreen platform plugin does not provide a real OpenGL context for
  `QOpenGLWidget`.
- **Fix**: run GL tests under `xvfb-run -a` with `QT_QPA_PLATFORM=xcb`. Owner:
  `plugins/core/Standard/qAnyLabeling/tests/CMakeLists.txt` (COMMAND override + remove
  stale `offscreen` ENVIRONMENT entry before appending `xcb`).
- **Verification**: 452/449 GL workflow tests pass.
- **Qt 6.4 is worse (no GL is not the only problem)**: the full GUI under
  `QT_QPA_PLATFORM=offscreen` on Qt 6.4.2 (noble) segfaults on the first
  expose as soon as a `QOpenGLWidget` is on screen —
  `QPlatformBackingStore::rhiFlush` ← `QWidgetRepaintManager::flush` ←
  `QApplicationPrivate::notify_helper` ← `processExposeEvent` (Qt's own
  bug; Qt 6.10 and Qt 5.15 only print "QOpenGLWidget is not supported on
  this platform" and stay up). Reproduced locally: qt64 offscreen rc=139,
  qt64/qt610/qt5 xcb and qt610/qt5 offscreen alive after 15 s. So a step
  that already runs inside `xvfb-run` must not force `offscreen`; owner
  `.github/workflows/ubuntu.yml` Level 4 (`QT_QPA_PLATFORM: xcb`).

- **Symptom**: macOS App CI builds and packages successfully, then the facet
  render assertions fail at `GetReadyForRendering()`.
- **Essence**: the unified CI profile exports `QT_QPA_PLATFORM=offscreen`,
  so the facet test cannot initialize its `QOpenGLWidget`.
- **Fix**: unset the inherited QPA at the `facet_scene_perf` CTest entry.
  Qt selects Cocoa on macOS, Windows QPA on Windows, and xcb under Linux Xvfb.

## 5. QFileDialog::selectFile() is async on Qt6 (feature 28)

- **Symptom**: test times out "Select a specific flags file", or exports to the wrong
  (stale) directory.
- **Essence**: Qt5 `selectFile()` takes effect synchronously; Qt6 only applies it once
  the directory model loads. Until then `selectedFiles()` reports the **old** directory
  (non-empty but wrong), and `accept()` validates `selectedFiles()` — rejecting the
  close or accepting the wrong path. In Directory mode `directory()` does not follow
  `selectFile`.
- **Fix**: `QtCompat.h` feature 28 `qtCompatFileDialogSelectAndAccept()` polls until
  `QDir::cleanPath(selectedFiles().value(0)) == QDir::cleanPath(path)` then accepts.
  `afterAccept` uses `qApp` as context (a stack chooser is destroyed right after accept).
- **Verification**: 452 passes 5/5; classifier export lands in the intended directory.

## 6. QAction::trigger() honors enabled state on Qt6

- **Symptom**: 483 `attribute_run_path` — `launchBatch selected=0`, batch range dialog
  never appears, status stays "Inference inputs changed; run again". Qt5 passes.
- **Essence**: Qt6 `QAction::activate()` returns early when the action is disabled;
  Qt5 fired `triggered` even for disabled actions. `autoRun` is legitimately disabled
  because `m_modelPanel->isVisible()` is false — the test never opened the AI panel.
- **Fix (test side, app is correct)**: toggle the `auto_label` toolbar action
  (`setChecked(true)`) to open the panel before triggering `auto_run`. Applied in both
  the attribute and relate Auto-Run sections of `test_run_path.cpp`.
- **Verification**: 483 passes 3/3 on Qt6; default run_path passes; Qt5 still passes.

## 7. Test SIGSEGV after all tests passed: static QApplication at atexit

- **Symptom**: 476/477 — `[ PASSED ] 9 tests` then SIGSEGV in
  `QGuiApplicationPrivate::~QGuiApplicationPrivate()` from `__run_exit_handlers`.
- **Essence**: a function-local `static QApplication` (in `SetUpTestSuite`) is destroyed
  during C++ atexit teardown, interleaved with Qt's own global-static destructors →
  crash. QApplication must be destroyed while Qt internals are still alive.
- **Fix**: custom `int main()` with a **stack** `QApplication` (destroyed when main
  returns, before atexit), `InitGoogleTest` + `RUN_ALL_TESTS`; remove the static
  `SetUpTestSuite` app; link `gtest` instead of `gtest_main`. Owners:
  `test_relation_filter.cpp`, `test_relate_options.cpp`, qAnyLabeling tests `CMakeLists.txt`.
- **Verification**: 476/477 pass on Qt6 and Qt5 (was SEGFAULT on both).

## 8. Model-test asset provisioning (486 LLM batch)

- **Symptom**: 486 `llm_batch_models` fails "Every real LLM asset and plugin must exist".
- **Essence**: the test reads `AICORE_TEST_LLM_TEXT_MODEL` / `_VISION_MODEL` / `_MMPROJ`
  but nothing wired them. The AICore model-test env owner is
  `aicore_configure_model_test_assets()` (`core/AICore/tests/CMakeLists.txt`), resolving
  paths from the `AICORE_TEST_ASSET_ROOT` cache var (`~/cloudViewer_data/extract`).
  core is processed before plugins, so the plugin test wires its own env from that same
  cache var (filenames mirror `core/AICore/src/tasks/llm/model_catalog.cpp`).
- **Fix**: in qAnyLabeling tests `CMakeLists.txt`, append the three LLM env paths
  (`llm_models/qwen2.5-0.5b-instruct-q8_0.gguf`, `SmolVLM-500M-Instruct-Q8_0.gguf`,
  `mmproj-SmolVLM-500M-Instruct-Q8_0.gguf`) to `test_qanylabeling_llm_batch_models`.
- **Verification**: 486 passes (24.7s real inference) on Qt6 and Qt5.

## 9. qlementine ExternalProject port (features 23/24)

- **Symptom**: qlementine EP fails on Qt 5.14.2 (`QTabBar::isTabVisible`,
  `SE_PushButtonBevel` missing); `-Wswitch` error on `SE_CustomBase+N`.
- **Essence**: those are Qt 6.7+ APIs; `SE_CustomBase+N` is out of enum range and cannot
  be a `case` label under `-Wswitch -Werror`.
- **Fix**: `QtCompat.h` features 23 (`qtCompatTabBarIsTabVisible`) / 24
  (`qtCompatPushButtonBevelSubElement`); intercept out-of-range values with `if` before
  the `switch`. SVG shim stays in the port-private `QtCompat.hpp` (module boundary).
  `qlementine.cmake` folds the unified header SHA-256 into `source_id`.
- **Pitfalls**: `find_package` prefers cached `Qt5_DIR` over `CMAKE_PREFIX_PATH` — check
  `CMakeCache` first. EP patch regeneration needs `git add -A` then `git diff --cached`
  (plain `git diff` omits new untracked files). Use `CMAKE_SOURCE_DIR`, not
  `PROJECT_SOURCE_DIR`, in included subproject context.

## 10. Bare Xvfb window-activation race (452)

- **Symptom**: "Host default shortcut was not suspended" intermittently.
- **Essence**: a bare Xvfb display has no window manager; show/activate events arrive
  async and interleave. `syncHostShortcuts` is driven by WindowActivate/Deactivate →
  `singleShot(0)` reading `activeWindow()`; a late Deactivate restores the host action.
- **Fix (test side)**: re-assert activation until the suspension survives a settling
  window (20 consecutive stable iterations), drop trailing blind `processEvents`.
- **Verification**: 452 passes 5/5.

## 11. Fake virtual override wrapped in `#if QT_VERSION` (evasive-fix trap)

- **Symptom**: `model_viewer_widget.h` switched `cleanupGL()` `override` on/off via
  `#if QT_VERSION`; flipping the branch only moves the compile error between build trees.
- **Essence**: `QOpenGLWidget::cleanupGL()` does not exist in **any** Qt version (the only
  virtuals are `initializeGL/resizeGL/paintGL`) — both branches override a non-existent
  virtual. The real invariant is "GPU resource deletion needs a current GL context";
  the `#if` made Qt5 run a context-less manual `Release()` and Qt6 skip release entirely
  (silent runtime divergence; `QOpenGLVertexArrayObjectPrivate::destroy()` does
  `if (vao && ctx)` — no ctx, no delete).
- **Fix**: delete the whole `#if` block and the manual cleanup; express the invariant
  version-neutrally — derived destructor body calls `makeCurrent()` (no `doneCurrent()`),
  letting value-member `QOpenGLShaderProgram/VAO/Buffer` RAII destructors delete under a
  current context. Delete the dead `painter Release()` (its only caller was the removed
  cleanup). Matches upstream COLMAP `~ModelViewerWidget() { makeCurrent(); }`.
- **Lesson**: never flip/add a `#if QT_VERSION` branch to make one tree compile — grep the
  actually-installed Qt headers to confirm which virtuals exist, then express the real
  invariant version-neutrally. Verify with `nm -C` that the old symbols vanish and rebuild
  downstream TUs (single-target build is not proof).
- **Verification**: ColmapLib builds on Qt 5.14.2 and Qt 6.5.3; net -63 lines, zero
  `QT_VERSION` branches; GPU resources provably released on both.

## 12. Qt 6.10 `QJsonValueRef == QJsonArray` ambiguous overload

- **Symptom**: `test_run_path.cpp` `readJson(sidecar)["shapes"] == detected` fails to
  compile on Qt 6.10.2: "ambiguous overload for operator== (QJsonValueRef and const
  QJsonArray)". Compiles fine on Qt 5.x / 6.5.3.
- **Essence**: Qt 6.10 added `Q_DECLARE_EQUALITY_COMPARABLE` overloads
  (`QJsonValueConstRef==QJsonValue` and `QJsonArray==QJsonValue`). A non-const
  `QJsonObject::operator[]` yields `QJsonValueRef`; comparing it to a concrete
  `QJsonArray` now has two viable conversion paths → ambiguity. Older Qt had fewer
  overloads so it resolved.
- **Fix (version-neutral)**: compare concrete arrays —
  `readJson(sidecar)["shapes"].toArray() == detected` (and `.toArray()` on both sides
  when both are refs). `QJsonArray==QJsonArray` is unambiguous on every Qt version and
  semantically identical (the value IS an array). Do NOT add `#if QT_VERSION` casts.
- **Verification**: builds + passes on Qt 5.14.2 / 6.5.3 / 6.4.2 / 6.10.2.

## 13. Qt 6.10 canonicalizes HTTP header names (case)

- **Symptom**: `test_chat.cpp` asserts `headers.contains("x-api-key: test-key")` on the
  raw request captured by a local QTcpServer; passes on 6.5.3, fails on 6.10.2.
- **Essence**: Qt 6.10's `QNetworkAccessManager` (QHttpHeaders) normalizes header NAMES
  to canonical title-case: `setRawHeader("x-api-key",...)` is sent as `X-Api-Key`,
  `anthropic-version` as `Anthropic-Version`. Header VALUES are unchanged. HTTP header
  names are case-insensitive (RFC 7230), so the test's case-sensitive name match was
  always fragile.
- **Fix (version-neutral)**: match header names case-insensitively —
  `headers.toLower().contains("x-api-key: test-key")`. Keep request-line/path checks
  case-sensitive; value-only substrings (e.g. `Bearer test-key`) are unaffected.
- **Diagnosis tip**: dump the captured `headers` QByteArray (fprintf %s) — grep shows
  only the first line because the buffer embeds `\r\n`; use `grep -A15`.
- **Verification**: chat test passes on Qt 5.14.2 / 6.5.3 / 6.4.2 / 6.10.2.

## 14. Concurrent builds sharing `3rdparty_downloads` truncate a fetch

- **Symptom**: two app build trees configured/building in parallel both fetch the same
  ExternalProject archive (e.g. spirula) into the shared `3rdparty_downloads/` cache;
  one writes a truncated tar → other's extraction misses files (`Languages.h` missing,
  `cmake -E tar: Truncated tar archive`).
- **Essence**: the download cache is a shared mutable resource with no lock; concurrent
  writers race. Not a Qt issue.
- **Fix**: after the race, the cached tar is usually complete (`gzip -t` OK). Remove the
  affected build tree's `<dep>/` ExternalProject dir entirely and RE-CONFIGURE (deleting
  only the stamp dir breaks ninja's generated rule graph: "patch-info.txt missing, no
  known rule"). Then rebuild. Avoid by serializing fetch-heavy phases or per-tree caches.
- **Verification**: reconfigure + rebuild extracts cleanly; build proceeds.
## 15. Startup SIGSEGV on Qt 6.4 + new Mesa: precompiled bluegl symbol hijack

- **Symptom**: the installed `.run` binary segfaults at `QApplication` init
  (`QOpenGLContext::create()` → `libqxcb-glx-integration.so` → call to `0x0`)
  on Ubuntu 24.04/26.04 runners with Mesa ≥ 25.2; Qt5 and Qt ≥ 6.5 builds pass
  on the same host. `LD_DEBUG=bindings` shows `libQt6Gui.so.6` binding
  `glGetString` to the **ACloudViewer executable itself**, not libGL.
- **Essence**: same class as entry 1, different owner: the precompiled filament
  archive `libbluegl.a` ships real GL entry points (`glGetString`, …, ~2574
  symbols) as globals in its assembly object. When the link pulls that member
  in, the executable exports them and interposes Qt 6.4 Gui's direct
  `glGetString` reference; bluegl's pointer table is still uninitialized →
  jump to NULL. Qt ≥ 6.5 resolves GL through its own dispatch and never binds
  the exe symbol, which is why only the 6.4-generation build crashes. Mesa
  version is a red herring — the container's llvmpipe stack was healthy
  (`glxinfo` OK).
- **Fix**: `3rdparty/find_dependencies.cmake`, right after
  `import_3rdparty_library(3rdparty_filament ...)`, adds
  `target_link_options(3rdparty_filament INTERFACE "LINKER:--exclude-libs,libbluegl.a")`
  for GNU on Linux — the repo's existing `import_3rdparty_library` HIDDEN
  idiom, covering both the download and the source-build branch. Only the
  dynamic export stops; `libbackend.a`'s references (`glInsertEventMarkerEXT`,
  `glPushGroupMarkerEXT`, `glPopGroupMarkerEXT`) keep resolving to bluegl
  statically. Do NOT use `--exclude-libs,ALL`: plugins legitimately consume
  exe-exported LZ4 symbols.
- **Failed attempt (lesson)**: `objcopy --localize-symbols` on the archive
  (`localize-bluegl` ExternalProject step, reverted) made bluegl's symbols
  STB_LOCAL, and a local symbol cannot satisfy references from another
  object: CI cpu-noble/cuda-noble/cuda-resolute failed to link `CloudViewerApp`
  with `undefined reference to glInsertEventMarkerEXT` from
  `libbackend.a(OpenGLDriver.cpp.o)`. The dev trees passed only because the
  host link line also carries `/usr/lib/x86_64-linux-gnu/libGL.so` (mesa
  exports those EXT functions). A CI-equivalent check must (a) link
  `CloudViewerApp` — the executable CI actually links; `CloudViewer` is a
  static lib — and (b) drop the system `libGL.so` from the link line.
- **Diagnosis tip**: `nm -D <exe> | grep " T gl"` — any hit is a hijack risk;
  `LD_DEBUG=bindings` proves which object Qt bound to. Decisive runtime proof:
  gdb-rewrite the exe's leaked GL wrappers to jump into real libGL → crash
  disappears and the same CLI command produces its output file.
- **Verification**: CI-equivalent relink of the Qt 6.4 `CloudViewerApp` without
  system libGL: with `--exclude-libs` rc=0 and 0 gl* dynamic exports; without
  it rc=0 and 2574 exports (the leak condition, reproduced). Three trees
  (Qt 5.15.2 / 6.4.2 / 6.10.2): both executables export 0 gl* symbols, LZ4
  exports intact, headless PCV rc=0 (1875-byte output), binding contracts
  50/50. Earlier decisive proof: CI noble artifact + gdb redirect of the
  leaked GL wrappers → PCV output produced.

## 16. Qt ≥ 6.5 forces C.UTF-8: C-locale child assertions must accept both

- **Symptom**: `test_binding_contracts.py` unicode-path cases assert the
  embedded-Python child's `LC_CTYPE == "C"`; fails only on Qt ≥ 6.5 builds
  (`C.UTF-8` observed), passes on Qt5 / Qt 6.4.
- **Essence**: Qt ≥ 6.5 switches a C/POSIX `LC_CTYPE` to `C.UTF-8` at
  `QCoreApplication` init ("Qt depends on a UTF-8 locale"); libQt6Core strings
  contain the message, 6.4/Qt5 do not. Not glibc, not Python (isolated config).
- **Fix**: accept `("C", "C.UTF-8")` for `child_locale`; keep the strict
  `filesystem_encoding == "utf-8"` assertion — that is the real Unicode guard.

## 17. Windows install: `cloudViewer_install_ext` takes ONE file per call

- **Symptom**: Windows Release build compiles for ~72 min (exit 0) then the
  install step fails with `file cannot create directory:
  .../build/external/bin/opencv_videoio_ffmpeg470_64.dllC:/dev/cloudViewer_install/bin/ACloudViewer`.
- **Essence**: `cloudViewer_install_ext` (`cmake/CMakeInclude.cmake`) is
  positional: `ARGV1` = the single source file, `ARGV2` = the destination,
  `ARGV3` = the suffix. `opencv_build.cmake` passed a two-element file list
  (`opencv_world470.dll` + the ffmpeg plugin DLL), so the second path became
  the destination. Not a compile error — the main job log is silent because
  `Tee-Object` buffers; the real error is at the end of the
  `windows-diagnostics-<Config>-cuda<ON|OFF>` artifact's `_temp/windows-build.log`
  and `_temp/build-timings.jsonl` (`app-ON-build` exit 0,
  `app-ON-install-and-package` exit 1).
- **Fix**: loop `foreach(_opencv_install_file ${_opencv_install_files})`
  with one `cloudViewer_install_ext( FILES ${_opencv_install_file}
  ${INSTALL_DESTINATIONS} "")` per file — the form used before the ffmpeg DLL
  was appended, and the same shape as `suitesparse_build.cmake`.
- **Verification**: Windows-only path; no local Windows build — CI is the gate.

## 18. Wheel on CUDA 13.x: `torch==<pin>+cu<toolkit>` does not exist

- **Symptom**: wheel resolute (CUDA 13.5 image) `pip install` fails with
  `No matching distribution found for torch==2.7.1+cu135`.
- **Essence**: PyTorch publishes a fixed, version-dependent CUDA build set
  (2.7.1: cu118/cu126/cu128; cu13x only from 2.9.0 on). Bumping the tag alone
  is not enough: `torch.utils.cpp_extension._check_cuda_version` raises when
  the toolkit CUDA **major** differs from the one torch was built with (a
  minor mismatch only warns), so CUDA 13.x needs a torch with a cu13x build.
- **Fix**: `util/ci_utils.sh` `resolve_torch_cuda_build` reads the same pip
  index (`TORCH_REPO_URL`) and picks the lowest torch ≥ `TORCH_VER` with a
  same-major `+cuNNN` not above the toolkit (else the lowest same-major tag);
  unreachable index → pinned version + raw tag (old behavior). Callers that
  only use `+cpu` (`test_wheel`, tiered unit-test lane) are unaffected.
- **Verification**: resolver cases (118/121/126/128/129/130/132/135/112,
  unreachable, empty) pass; `util/tests/test_ci_utils.sh` 22/22. The CUDA
  13.5 container itself is not buildable locally (image pull blocked) — CI is
  the gate for `CloudViewer-ML` building against the resolved torch.
- **CI verdict (494e2fe65f, wheel resolute)**: the build now passes; the
  failure moved to `Test wheel resolute` step "Test Python package (CUDA)":
  `Version mismatch: CloudViewer needs PyTorch version 2.9.*, but version
  2.7.1+cpu is installed!`. The resolver had only been applied to the build
  side; `test_wheel` still installed the ML repo's `requirements-torch.txt`,
  which pins `torch==2.7.1+cpu`, while the ops were compiled against 2.9 and
  `cloudViewer/ml/torch/__init__.py` checks `_build_config["Pytorch_VERSION"]`
  major.minor on import. Lesson: a version that one stage *derives* must be
  read back from the artifact by every later stage, never re-derived from the
  pin.
- **Fix (test side)**: `test_wheel` reads
  `cloudViewer._build_config['Pytorch_VERSION']` from the installed wheel and,
  when it differs from `TORCH_VER`, installs a copy of the ML requirements
  with `torch==<built>+cpu` and `torchvision` unpinned (pip picks the release
  that requires exactly that torch: 0.24.0+cpu ↔ 2.9.0). Equal version → the
  file is used unchanged (CPU wheel, macOS, CUDA ≤ 12 cells).
- **Verification**: `bash -n`, `test_ci_utils.sh` 22/22, three-branch
  simulation with a stub `cloudViewer` (2.9.0+cu135 → rewritten file;
  2.7.1+cpu and empty → original file), and a pip dry-run of the rewritten
  file for cp313 resolving `torch-2.9.0+cpu torchvision-0.24.0+cpu`.
- **Open**: `util/ci_utils.ps1` still builds the raw tag; Windows CI is on
  CUDA 12.6 (`+cu126` exists), so port the resolver when its CUDA is bumped.

## 19. Windows: a file that is still open cannot be removed or replaced

- **Symptom**: Windows unified headless C++ gate (343/347):
  `test_qanylabeling_exporter` "Cannot stage existing PPOCR artifact:
  Label.txt"; `test_qanylabeling_video_ui` "exported clip replace or JPEG
  failed" followed by a 1200 s timeout. Green on Linux/macOS.
- **Essence**: POSIX unlink/rename ignores open handles; Windows refuses
  both. Both tests held the output open themselves: `test_exporter.cpp`
  kept reading `ppocrLabels`/`ppocrGt` (`QFile`) while the replacement
  export moved them aside (`AnnotationPpocr.cpp` `movePath` →
  `QFile::remove`), and `test_video_ui.cpp` kept `cv::VideoCapture
  exportedClip(clipExport)` open while the second export replaced the clip
  through `QSaveFile`.
- **Fix**: the test releases what it holds before asking for a replacement
  (`ppocrLabels.close(); ppocrGt.close();` / `exportedClip.release();`).
  Production code is unchanged — it is the caller's handle, not an exporter
  bug. Also fixed the Windows-only runner assertion
  `Path(...).name == "test_relate_temporal_replay"` → `.stem`
  (`core/AICore/scripts/test_validate_all.py`; `.exe` suffix).
- **Verification**: three test targets pass on Qt 6.4.2 and Qt 5.15.2 trees;
  `test_validate_all` 166/166. No local Windows build — CI is the gate.
- **The 1200 s hang is a cascade, not a second bug**: once an assertion fails,
  the dialog is still dirty and the fixture's `TearDown() { dialog.close(); }`
  blocks in `closeEvent → confirmSave → QMessageBox::question` (reproduced on
  Linux with Qt 6.4; stack taken by launching the test under gdb — ptrace_scope
  forbids attaching — and interrupting the inferior).
  `set_tests_properties(test_qanylabeling_video_ui PROPERTIES TIMEOUT 300)`
  bounds it; the product behaviour (ask before discarding) is unchanged.

## 20. Windows: OpenCV narrow-string file APIs take the ANSI code page

- **Symptom**: `test_qanylabeling_video_dataset` `ExportsUnsavedUnicodeLabel`
  fails only on Windows ("Failed to write frame"): the RawFrames export
  writes into `rawframes/行人/…`.
- **Essence**: `cv::imwrite(path.toStdString(), …)` and friends call
  `fopen` on a `const char*`; on Windows that is the ANSI code page, so a
  UTF-8 path with non-ASCII characters cannot be opened. `QFile` uses the
  wide API. (The Video path is safe: ffmpeg is a `QProcess` with
  `QStringList` arguments.)
- **Fix**: `VideoSegmentExporter.cpp` encodes with `cv::imencode(".jpg")`
  and writes the buffer through `QFile`. No repository-wide `imwrite`
  wrapper exists; the one `imwrite` in qAnyLabeling `src` was the only
  writer.
- **Verification**: 6/6 on Qt 6.4.2 and Qt 5.15.2 trees (Linux cannot fail
  this way — it only proves no regression); CI is the gate for the Unicode
  path.
- **Open**: `source.openVideo(request.videoPath.toStdString())` has the
  same narrow-path shape for a Unicode *input* video; not changed (no
  failing test, no Windows build to validate a fix).

## 21. Timeline drag test driven by pixel percentages lands on a half-frame

- **Symptom**: `test_qanylabeling_video_ui`
  `LabelTimelineExportsSplitHistoryAndDropRoundTrip` fails on Qt 6.4.2 with
  "exported frame range is incorrect" (segment `[1600, 2000)` instead of
  `[1400, 1800)`), then hangs (entry 19). Green on Qt 5.15.2. Never seen in
  Linux CI: the `test-ci` label set excludes qAnyLabeling tests; only the
  Windows unified headless gate runs them.
- **Essence**: the test converted percentages of the timeline width into drag
  coordinates (`trackWidth * 55 / 100`). `VideoSegmentTimeline::snapTime`
  rounds to the nearest frame (`llround(ms / frame)`), and 55 % / 75 % are the
  half-frame marks of a 2000 ms, 5 fps clip (1100 ms = frame 5.5, 1500 ms =
  frame 7.5). Whether a landing point sits just below or exactly on the mark
  depends on the widget width, which differs per Qt version: Qt 6.4 lays the
  timeline out 904 px wide (track 880 = 20 × 44, so 55 % is exactly 1100.0 →
  rounds up to 1200), Qt 5.15 901 px (track 877, 55 % is 1099 ms → 1000).
  Evidence: temporary prints of `mousePressEvent` (track 12..891, hit
  Right/1) and of `segmentEdited` (receiving `1200,1600` directly, no
  `editRange` in between). The plugin behaves as designed.
- **Fix**: the test maps times to pixels (`xAt(ms) = 12 + trackWidth * ms /
  2000`) and uses landings ≥ 50 ms away from every half-frame mark (1050,
  1250, 1450, 1150, 1650): create `[1000, 1200)`, grow the right handle to
  1400, slide the body to `[1400, 1800)`. Assertions unchanged.
- **Verification**: 3/3 on Qt 6.4.2, Qt 6.10.2 and Qt 5.15.2 trees.
- **Rule**: a synthetic drag on a snapping widget must be specified in the
  snapped domain (frames) with margin, never as a percentage of an unknown
  width.

## 22. A hidden `QProgressDialog` pops up by itself 4 s after construction

- **Symptom**: `test_qanylabeling_chat` `ProviderAndWorkspaceWorkflows`
  on Ubuntu 20.04 (Qt 5.12.8) either hangs until the ctest timeout
  (cuda-focal: `***Timeout 1200.10 sec`, log silent after the `R,G,p`
  sequence) or segfaults inside `QLineEdit::setText` with XMM registers
  full of `0x7a` ('z'). Both are the same timer.
- **Essence**: `ChatbotDialog` constructed
  `QProgressDialog(0, 0)` + `setWindowModality(WindowModal)` +
  `setMinimumDuration(0)` + `hide()`. The private constructor arms
  `forceTimer->start(showTime = 4000)`. `setMinimumDuration()` only
  re-arms while `bar->value() == bar->minimum()`; a fresh busy bar is
  `-1` vs minimum `0`, so the timer survives and `hide()` does not stop
  it. ~4 s after construction `forceShow()` shows the hidden modal
  dialog from a `QTimer::timeout`:
  - `QWidgetPrivate::show_helper` closes every active `Qt::Popup` when a
    non-popup top-level window is shown → the open `ChatModelPopup`
    (`WA_DeleteOnClose`) is deleted → a raw `QLineEdit*` cached by the
    test dangles.
  - `showModalWindow()` prepends it to `modalWindowList`, so
    `QApplication::activeModalWidget()` is no longer the
    `ChatBatchOptions` dialog whose `exec()` is running → the test's
    single-shot watchdog never clicks Ok → `exec()` never returns.
  Proof: a 20-line program reproduces the self-show on Qt 5.12.8; an
  in-process event filter with `backtrace()` captured
  `show_helper ← QDialog::setVisible ← QProgressDialog::forceShow ←
  QTimer::timeout` closing the popup; delaying the batch launch to
  3950–4010 ms after construction hung 7/7, 3700–3940 and 4020–4100
  passed 100 %.
- **Fix**: call `reset()` right after construction (owner side) in
  `ChatbotDialog` and in `AnnotationClassifier::remoteProgress`;
  `reset()` stops `forceTimer`. Nothing else changes: `configureBatch`
  still calls `setRange/setValue/show()` on demand.
- **Verification**: container Qt 5.12.8, the same 3950–4010 sweep 0/6
  hangs; 48 concurrent instances (`--cpus 2`) 0 segfaults vs 25–29 %
  before. Green on Qt 5.14.2, 6.4.2 and 6.10.2 trees. The residual
  `test_chat.cpp:2375` 5 s wait failure under 12× oversubscription is
  pre-existing (A/B with the unfixed plugin: 3/45 vs 3/48) and does not
  occur in serial CI.
- **Rule**: a `QProgressDialog` that is created hidden must be followed by
  `reset()` (or be created lazily at first use); `setMinimumDuration(0)`
  + `hide()` do not cancel the constructor-armed force-show timer.

## 23. `_opencv_videoio` consumer list lagged behind the plugins linking `video_base`

- **Symptom**: found while repairing entry 17 on Windows: the
  bundled OpenCV is built without `videoio`/ffmpeg whenever only
  qAnyLabeling, qRAM or qRelateAnything need video decoding, so those
  plugins would have no decoder at run time.
- **Essence**: `3rdparty/opencv/opencv_build.cmake` decides whether the
  bundled OpenCV builds `videoio` + the ffmpeg backend from a hard-coded
  list of plugin options. qAnyLabeling, qRAM and qRelateAnything link
  `video_base` but were not in the list (the list had not been kept in
  sync with the `video_base` consumers).
- **Fix**: add the three options to the `_opencv_videoio` condition (the
  list must mirror the `video_base` consumers in the plugin CMakeLists).
- **Verification**: Windows CI only (no local Windows toolchain); recorded
  as a pending gate until the Windows job of the fixing SHA is green.

## 24. dlib silently drops CUDA on CUDA 13 because its probe pins `sm_50`

- **Symptom**: only visible in the build log of a CUDA 13 image (the
  `cuda-resolute` cell): `CUDA was found but your compiler failed to compile
  a simple CUDA program so dlib isn't going to use CUDA`, preceded by
  `nvcc fatal : Unsupported gpu architecture 'sm_50'`. Nothing fails; the
  qCanupo `ext_dlib` build just continues without CUDA.
- **Essence**: `dlib/cmake_utils/test_for_cuda/CMakeLists.txt` appends
  `-arch=sm_50` to the probe, and CUDA 13 removed every architecture below
  7.5. `plugins/core/Standard/qCanupo/cmake/dlib_build.cmake` passes no
  `DLIB_USE_CUDA`, so the probe result decides: ON with CUDA 12.x, OFF with
  CUDA 13.x. No qCanupo source includes `dlib/cuda`, so the plugin is
  unaffected either way.
- **Not a failure**: the remote `cuda-resolute` jobs behave the same and
  pass. Do not "repair" it to turn CI green.
- **If it is ever cleaned up**: pass `-DDLIB_USE_CUDA=OFF` explicitly in
  `dlib_build.cmake` so the result no longer depends on the toolkit, instead
  of patching the probe to a newer architecture.

## 25. CUDA wheel: the two build passes used different torch versions

- **Symptom**: `Test wheel resolute` (CUDA 13.5 image, GPU-less hosted
  runner) fails at "Test Python package (CUDA)" with
  `OSError: .../cloudViewer/cpu/cloudViewer_torch_ops.so: undefined symbol:
  _ZNK3c106SymInt6sym_neERKS0_`, right after the test-side branch of #18
  installed `torch==2.9.0+cpu` ("CUDA available: False").
- **Essence**: `build_pip_package` builds a CUDA wheel in two passes. Pass 1
  (`BUILD_CUDA_MODULE=OFF`, plain `install_python_dependencies`) compiled
  `lib/Release/cpu/cloudViewer_torch_ops.so` against the pinned
  `torch==2.7.1+cpu`; pass 2 re-ran `install_python_dependencies with-cuda`
  and compiled the `cuda/` ops against the resolved `2.9.0+cu130`.
  `make_python_package.cmake` ships the pass-1 `cloudViewer/cpu/` tree as the
  GPU-less fallback and copies `_build_config.py` from pass 2 only
  (`Pytorch_VERSION=2.9.0+cu130`). `cloudViewer/ml/torch/__init__.py`
  validates the installed torch against that record and then loads the
  `cpu/` ops whenever `torch.cuda.is_available()` is false. Every GPU-less
  user of that wheel is therefore pushed to torch 2.9.0 and then loads ops
  compiled against 2.7.1 headers (`SymInt::sym_ne` is out-of-line in 2.7.1,
  inline in 2.9.0). The CUDA ≤ 12 cells passed only because both passes
  resolved to 2.7.1. #18 fixed the build side of one pass; the fallback ops
  of the other pass were missed.
- **Evidence blind spot**: the resolute build job log (and the
  `ubuntu-wheel-build-log-*` artifact) loses stdout after the first
  `make pip-package`; the pass-2 `Installing PyTorch: torch==2.9.0+cu130`
  line is not in it. The proof is the test log plus the packaging and ops
  selection code, not the build log.
- **Fix (owner)**: `build_pip_package` resolves the CUDA-pass torch before
  pass 1 and, when it differs from the pin, builds the CPU pass with
  `torch==<resolved>+cpu`; after pass 2 it fails when the two passes resolved
  differently (e.g. the index was unreachable in pass 1).
  `cuda_toolkit_version` now owns the nvcc "release" parsing for both
  callers. The test-side branch of #18 is correct as it stands.
- **Verification**: stub run of `build_pip_package` (fake
  nvcc/curl/python/cmake/make): 13.5 → pass 1 `torch==2.9.0+cpu`, pass 2
  `torch==2.9.0+cu130`, exit 0; 12.6 → no pass-1 install, `2.7.1+cu126`
  (unchanged); index unreachable in pass 1 only → exit 1 "would mix two
  libtorch ABIs"; `BUILD_CUDA_MODULE=OFF` → no torch install. `bash -n`,
  `test_ci_utils.sh` 18/18. CI gate: wheel run of `fbe5be0631a` (pending
  when written).
- **Residual**: a GPU-less user of a CUDA 13 wheel must install the CPU
  build of the *resolved* torch (2.9.0), not the pinned 2.7.1; that follows
  from recording the CUDA pass version and is reported by the import-time
  version check.
- **CI result**: `74f6b6800b` wheel run 46151014283 — all four "Build
  wheel" jobs and the noble/jammy tests pass; resolute now fails later, in
  the Python unit tests (#26).

## 26. DLPack: the versioned capsule was named `dltensor`

- **Symptom**: `Test wheel resolute` (run 46151014283, job 141009381050,
  wheel built against torch 2.9.0 after #25) now passes "Test Python
  package (CUDA)" (`PyTorch Ops library loaded: True`) and fails in "Run
  Python unit tests (CUDA)" with 4782 passed and
  `test_torch_integration.py::test_tensor_{from_to_pytorch,to_pytorch_scope}[device0]`
  raising `BufferError: Unsupported device_type: 839175872` from
  `torch/utils/dlpack.py:172` (`torch._C._from_dlpack(dlpack)`).
- **Essence**: `Tensor.__dlpack__` in `libs/Python/pybind/core/tensor.cpp`
  takes the versioned branch whenever the caller passes
  `max_version.major > 0` and returns the `DLManagedTensorVersioned*`
  in a capsule still **named `dltensor`**. torch < 2.9 calls
  `__dlpack__()` without `max_version`, so only the unversioned branch
  ran and the name was never exercised. torch >= 2.9 passes
  `max_version=(1, 0)`: `aten/src/ATen/DLConvertor.h` selects the layout by
  capsule name (`"dltensor"` → `DLManagedTensor`, `"dltensor_versioned"` →
  `DLManagedTensorVersioned`). With the old name it reads the struct as an
  unversioned `DLManagedTensor`, whose `dl_tensor` is at offset 0, while
  in the DLPack 1.2 layout (vendored `libs/cloudViewer/core/DLPack.h`,
  identical to torch's vendored copy) `dl_tensor` follows `version`,
  `manager_ctx`, `deleter` and `flags` (offset 40). `device_type` is read
  from the `DLPackVersion`/`manager_ctx` bytes → garbage value. The noble
  and jammy cells stayed on torch 2.7.1, so only the resolute cell (2.9.0
  through #25's resolution) exposed it. Open3D `main` carries the same
  code.
- **Fix (owner)**: the versioned branch names its capsule
  `"dltensor_versioned"` and its destructor reads the pointer back under
  that name. No layout change: the producer and torch 2.9 vendored the same
  DLPack 1.2 `DLManagedTensorVersioned`; only the name was wrong.
- **Verification**: rebuilt `pybind` in `build_app` (Qt 5.14.2 tree) and ran
  the two test bodies plus a direct `b.__dlpack__(max_version=(1, 0))` →
  `torch._C._from_dlpack` round trip against torch 2.13.0 (also passes
  `max_version`): shared memory in both directions, capsule reports
  `dltensor_versioned`, no fault after releasing the consumed capsule. CI
  result: wheel run 46159686247 of the fixing commit `0dd32c35` is green —
  `Test wheel resolute` (job 141033340612, torch 2.9.0+cpu) and the noble /
  jammy cells (torch 2.7.1, unversioned branch) each pass both the CUDA
  and the CPU pass with 4784 passed, 33 skipped; both tests report `PASSED`.

## 27. CodeQL: `float * int` is evaluated in `float` before the widening

- **Symptom**: the commit-level `CodeQL` check of github-advanced-security
  (check-run 141024842617 on `0dd32c35`) fails with "1 new alert including
  1 high" and the PR turns `mergeable_state: unstable` although all nine
  workflow runs are green:
  `libs/VtkEngine/VTKExtensions/Views/vtkChartView.cpp:3136`
  "Multiplication result may overflow 'float' before it is converted to
  'double'".
- **Essence**: `ccImage::getAspectRatio()` returns `float`.
  `m_image->getAspectRatio() * source.height()` is a `float` multiplication
  (24-bit significand); only the subsequent division widens to `double`, so
  the product has already lost its low bits. The line landed with the
  03d8e4db7aa image-chart change of this PR, so CodeQL reports it as new.
- **Fix (owner)**: widen the ratio first —
  `static_cast<double>(m_image->getAspectRatio()) * source.height() /
  static_cast<double>(source.width())`.
- **Verification**: the object `vtkChartView.cpp.o` recompiles with exit 0
  and no new warning on Qt 5.14.2 (`build_app`, Makefiles) and on Qt 6.4.2
  / 6.10.2 (`build_app_qt64` / `build_app_qt610`, Ninja); clang-format 18
  and `check_style.py` report nothing for the file. CI result: the fixing
  commit `1549dd667f` is green — all nine workflow runs succeed and
  the GHAS
  `CodeQL` check-run 141073469252 reports "No new alerts in code changed by
  this pull request". That check-run stays `neutral` ("1 configuration not
  found") until `analyze-cpp` has uploaded, 94 min after the push; only then
  is it evidence. The instance of alert 7109 turns `fixed` and PR #160
  returns to `mergeable_state: clean`.

## 28. macOS `USE_QT6=ON` generate fails on `$<TARGET_FILE_DIR:Qt5::Gui>`
- **Symptom**: `cmake` configure ends with "CMake Generate step failed" and
  hundreds of `Error evaluating generator expression: $<TARGET_FILE_DIR:Qt5::Gui>
  Target "Qt5::Gui" is not an executable or library` for every AICore test
  target (macOS only, Qt6 build; Qt5 builds fine).
- **Essence**: `cmake/CMakeExternalLibs.cmake` creates `Qt5::*` **INTERFACE
  IMPORTED** aliases under `USE_QT6` for backward compatibility. The AICore test
  rpath helper in `tests/Runtime.cmake` tested `if(TARGET Qt5::Gui)` first, so
  under Qt6 it picked the alias — an INTERFACE library has no file location.
  The AICore test loops (`Qt6::Core Qt5::Core` + `break()`) were already safe.
- **Fix**: owner `tests/Runtime.cmake` — iterate
  `Qt${QT_VERSION_MAJOR}::Gui Qt6::Gui Qt5::Gui` (the `Qt::Gui` ALIASED_TARGET
  fallback included) and accept only a target whose `TYPE` is
  `SHARED_LIBRARY`; never decide on target existence alone.
- **Verification**: `build_app_qt6` (Qt 6.9.3 conda) configures with 0 errors;
  test link lines carry `-rpath .../cloudViewer_qt6/lib`; Qt6 build of
  qGKD/qVLXSeek/qWeVisOne/qQuerySplat/qInstantMesh + 4 dialog tests passes 4/4.
  Qt5 `build_app` re-configures and keeps `.../cloudViewer/lib` in the rpath.

## 29. macOS Qt6 build: textured mesh not rendered, half-speed drag, distorted corner widgets

Three different owners behind one user report ("Qt6 looks nothing like Qt5").
Ruled out first, with a standalone QVTK probe run on both conda envs (Qt 5.15.8 +
VTK 9.2.6 vs Qt 6.9.3 + VTK 9.4.1): viewport pollution, `QSurfaceFormat` /
`InitOpenGL` differences, dpr or event scaling in the QVTK adapter layer —
**all identical**. ParaView needs no special Qt6 wiring either; its
`QVTKInteractorAdapter` is the same code VTK ships. The real causes were
repo code that a VTK minor bump or a Retina screen exposed.

- **Symptom A**: `monkey.obj` (PBR textures) shows nothing on Qt6 while the
  untextured `monkey_solid.obj` renders. **Essence**: `VtkMultiTextureRenderer`
  called `renderer->UseImageBasedLightingOn()` but the repo never sets an
  `EnvironmentTexture`. On VTK 9.2 that is a visual no-op (probe frames
  byte-identical with/without IBL). VTK ≥ 9.3 defaults `UseSphericalHarmonics`
  on and `vtkOpenGLRenderer::DeviceRender` does
  `vtkErrorMacro("Cannot compute spherical harmonics without an image data texture"); return;`
  — the **whole renderer draws nothing for that frame**; turning SH off still
  fails in `vtkPBRPrefilterTexture` ("No input cubemap specified"). The app
  calls `vtkObject::GlobalWarningDisplayOff()`, so the error is invisible.
  **Fix**: delete the `UseImageBasedLightingOn()` call (owner
  `VtkMultiTextureRenderer.cpp`). Probe: `pbr` mode 0 non-background pixels
  on 9.4.1, renders (0.520798 coverage) on 9.2.6 and on 9.4.1 with IBL off.
- **Symptom B**: camera rotates/pans at half speed on Retina, Ctrl/Shift
  drags dead. **Essence**: `QVTKWidgetCustom::event()` intercepts mouse moves
  during a drag and the 16 ms timer replays them with
  `iren->SetEventInformationFlipY(logical)` — no device-pixel-ratio, no
  modifiers — while every VTK-delivered event goes through
  `QVTKInteractorAdapter` (scales by `DevicePixelRatio`, passes Ctrl/Shift/Alt).
  ParaView-style manipulators compute `360 * dx / rendererSize` in device
  pixels, so logical deltas are halved. Same on Qt5 (dpr ≠ 1 is the trigger,
  not the Qt major). **Fix**: store `localPos()` as `QPointF` plus
  `modifiers()`, scale by `devicePixelRatioF()` and forward the modifiers
  in the timer (owner `QVTKWidgetCustom.{h,cpp}`).
- **Symptom C**: top-right `vtkCameraOrientationWidget` is a 50-px distorted
  ball with blurry labels. **Essence**: `VtkVis::cameraOrientationWidgetPixelSize`
  returned a fixed 100 on `__APPLE__` on the false premise that the render
  window reports logical pixels (`GetSize()` == device pixels on every
  platform with QVTK HiDPI), and the label font was overridden to 10 px
  (VTK default 128; the font only sets the label texture resolution, the
  handle size is fixed). **Fix**: remove both Apple branches — one rule
  `max(64, round(100 * dpr))`, keep VTK's font size (owner `VtkVis.cpp`).
- **Diagnosis tip**: `vtkObject::GlobalWarningDisplayOff()` hides exactly this
  class of failure. Reproduce the render sequence in a standalone probe with
  warnings on and count non-background pixels with `vtkWindowToImageFilter`.
- **Verification**: `test_view_linkage` passes on `build_app_qt6` (107 s) and
  `build_app` (75 s); RPC screenshots of `monkey.obj` are visually identical
  on Qt5 and Qt6, orientation widget sized/labelled correctly, `view orient
  left` reflected. Symptom B is verified by code equivalence with
  `QVTKInteractorAdapter` plus build/ctest on both (OS-level synthetic drags
  are blocked by the macOS accessibility sandbox here; manual feel check
  pending). Not changed: the bottom-left `vtkOrientationMarkerWidget` axes
  render small with overlapping labels on **both** Qt5 and Qt6 — committed
  behaviour (`CreateCoordinate(1.8)`, `SetZoom(1.0)`), not a Qt6 regression.
- **Launch note**: starting the app from a shell with stdin **closed** makes the
  embedded Python fail ("can't initialize sys standard streams") and the GUI
  stalls before the JSON-RPC server starts (no port 6001). Always launch with
  `< /dev/null`.

## 30. macOS Qt6 build: a single-finger trackpad swipe makes every hover rotate the camera

- **Symptom**: with Qt6 on macOS, one finger moving on the trackpad (no button
  pressed) starts a camera rotation that persists: afterwards every hover move
  rotates the view. Qt5 behaves normally. Qt6 cocoa synthesizes multi-touch
  drags as real mouse drags, so the user never pressed the left button at all.
- **Essence**: `QVTKWidgetCustom` sets `WA_AcceptTouchEvents` and its
  `event()` handles `TouchBegin/TouchUpdate/TouchEnd` (two-finger pinch zoom)
  and then still forwards them to `QVTKOpenGLNativeWidget::event()` →
  `QVTKInteractorAdapter::ProcessEvent`, which maps every touch point with
  state `Pressed` to `LeftButtonPressEvent`, `Released` to
  `LeftButtonReleaseEvent`, `Moved` to `MouseMoveEvent` (identical code in VTK
  9.2.6 and 9.4.x), skipping points with `id() >= VTKI_MAX_POINTERS`.
  Qt6 cocoa reports trackpad touch points with `id=0`, so a single-finger
  `TouchBegin` (device `trackpad`, type `TouchPad`, state `Pressed`) became a
  VTK left press → `vtkCustomInteractorStyle::OnButtonDown` registers the
  rotate manipulator. Qt6 delivers no `TouchEnd` for that point, so no
  release ever arrives and the manipulator stays armed. Qt5 was immune **by
  accident**: its cocoa plugin reported `id=33554433` (≥ `VTKI_MAX_POINTERS`),
  so the adapter dropped the point before mapping it.
- **Evidence** (standalone QVTK probe, same user swipe): Qt 6.9.3/VTK 9.4.2:
  `TouchBegin dev[trackpad type=4] pt(id=0 state=Pressed)` → `VTK
  LeftButtonPress`, no `TouchEnd`, no release. Qt 5.15.8/VTK 9.2.6:
  `TouchBegin dev[type=1] pt(id=33554433 state=Pressed)`, 0 VTK presses,
  all mouse moves forwarded.
- **Fix**: a trackpad gesture already arrives as mouse / wheel events; its
  touch events must never reach the VTK adapter. `QVTKWidgetCustom::event()`
  keeps the pinch handling, `accept()`s touch events whose device is a
  `TouchPad` (`qtCompatTouchEventFromTouchPad()`, `QtCompat.h` feature 29) and
  returns without forwarding them; touch screens keep the VTK path. Probe after
  the fix: 10 `TouchBegin` consumed, 0 touch-induced presses, 2500+ hover
  moves still forwarded to VTK.
- **Verification**: user-confirmed on the Qt6 app (swipe/hover no longer
  rotate, left-button drag still rotates); `test_view_linkage` passes on
  `build_app_qt6` (116 s) and `build_app` (84 s).
- **Update (same symptom in the OrthographicSliceView 3D pane)**: the filter
  lived only in `QVTKWidgetCustom::event()`, but the repo has five QVTK
  sites — `QVTKWidgetCustom`, `VtkUtils::VtkWidget`, `VtkUtils::VtkPlotWidget`,
  `vtkChartView` and `vtkOrthoSliceViewWidget` create a raw
  `QVTKOpenGLWidgetBase` with `vtkInteractorStyleTrackballCamera`, which never
  passed through the custom class. A subclass `event()` override that ends
  with the *qualified* `QVTKOpenGLNativeWidget::event(evt)` also bypasses
  `QVTKOpenGLWidgetBase::event()`. Fix moved to the owner: the filter now
  lives in `QVTKOpenGLWidgetBase::event()` (every site inherits it);
  `QVTKWidgetCustom::event()` keeps only the pinch bookkeeping and forwards
  through `QVTKOpenGLWidgetBase::event(evt)`. Compiled on both majors
  (`QVTK_ENGINE_LIB` in `build_app` / `build_app_qt6`). Lesson: an event
  filter for a widget family belongs in the family's common base, and a
  subclass must chain through its direct base, never a grandparent.
## 31. macOS + VTK >= 9.4: first QVTK widget `initializeGL()` crashes at `pc=0x0`

- **Symptom**: on a macOS build linked against VTK 9.4.x (glad-based GL
  loading, e.g. the `cloudViewer_qt6` conda env: VTK 9.4.2 / PCL 1.15.1),
  the first `QVTKOpenGLNativeWidget` that shows crashes inside
  `QVTKOpenGLNativeWidget::initializeGL()` with a call to address 0. Qt5 +
  VTK 9.2.6 (GLEW) is unaffected.
- **Essence**: VTK 9.4 `initializeGL()` installs a symbol loader built on
  `QOpenGLContext::getProcAddress()` and calls `OpenGLInit()`. On macOS
  `getProcAddress` is a tail call to `dlsym(RTLD_NEXT, name)`; the whole
  chain (VTK's loader lambda, Qt, `QCocoaGLContext`) is compiled as tail
  calls, so dyld treats **libvtkglad** as the calling image, and RTLD_NEXT
  from there searches only libvtkglad's dependency closure (libSystem) —
  no GL symbol is found, every glad pointer stays NULL, `OpenGLInit()`
  fails and the unconditional `vtkOpenGLState::Reset()` right after it
  dereferences NULL. The same happens to VTK's own `gladLoaderLoadGL()`.
- **Fix** (owner: every widget's shared base, `VtkEngine/VTKExtensions/
  Widgets/QVTKOpenGLWidgetBase.{h,cpp}`): `initializeGL()` first loads the
  render window's symbols with a `dlsym(RTLD_DEFAULT, name)` loader (flat
  search, independent of the calling image) through the qualified call
  `rw->vtkOpenGLRenderWindow::OpenGLInit()` — skipping the
  `vtkGenericOpenGLRenderWindow::OpenGLInit()` override, which resets the
  state *before* the pointers exist. The base class then sees
  `GetInitialized() == true` and keeps these symbols. The five
  `QVTKOpenGLNativeWidget` sites (`QVTKWidgetCustom`, `VtkWidget`,
  `VtkPlotWidget`, `vtkChartView`, `vtkOrthoSliceViewWidget`) inherit it;
  nothing else changes on Linux/Windows/Qt5.
- **Version boundary**: `SetOpenGLSymbolLoader()` and the Qt-context
  loader both appeared in **VTK 9.4.0** (absent from 9.2.6, 9.3.0, 9.3.1
  headers; 9.2 still uses GLEW `vtk_glew.h`), so the guard is
  `defined(Q_OS_MAC) && VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)`
  — verified with a `clang -E` probe against `vtk-9.2` (block compiled
  out) and `vtk-9.4` (block active) include trees.
- **Verification**: `clang -E` guard probe (above) plus the compiled
  objects: `build_app` (VTK 9.2.6) compiles the class to the pre-change
  code, `build_app_qt6` (VTK 9.4.2) compiles the active block;
  `test_view_linkage` passed on `build_app_qt6` (116 s) with this class in
  the tree. The guard-only change 9.3.0 -> 9.4.0 alters neither build (both
  CI VTK versions evaluate it identically).

## 32. Shared selection appearance changes miss other observers

- **Symptom**: a property panel forwards color/opacity edits while blocking the
  shared highlighter's signals, so other panels cannot observe the update. The
  forwarding callback also unconditionally unblocks a previously blocked owner.
- **Essence**: feedback prevention belongs to the UI readback path, not the shared
  state object. This is a version-independent Qt signal ownership issue.
- **Fix**: in `cvSelectionPropertiesWidget.cpp`, leave highlighter notifications
  enabled, use scoped `QSignalBlocker` on opacity controls during UI readback, and
  send current and legacy color actions through one existing forwarding path.
  The blocker uses APIs available throughout Qt 5.12 / Qt6; no shim is needed.
- **Verification**: production-linked `test_vtk_shortcuts` and its Xvfb graphics
  registration each pass three consecutive runs on Qt 5.15.2 / VTK 9.3. Tests
  cover two shared panels, all four modes, notification counts, idempotent writes,
  existing owner signal blocks, and color dialog apply/cancel. No Qt6 app build
  is available locally; Qt6 and other VTK versions remain unverified at runtime.

## 33. Facet normal arrows render at the origin / wrong pose, one arrow per scene

- **Symptom**: `ccFacet` normal arrows (shared unit cylinder + cone templates
  drawn via `ccPlanarEntityInterface::glDrawNormal`) appear as a tiny stick
  near the origin instead of on the facet; with N facets only the first
  arrow is posed; arrow color falls back to the default mesh color.
- **Essence**: four independent ownership bugs in the retained-mode VTK
  path, all version-independent: (1) `VtkDisplayTools::draw`'s trailing
  GL-trans block overwrote the `transformInfo` pose written by
  `transformEntities`; (2) `transformInfo` leaked across sibling entities
  because `ccHObject::draw` did not save/restore it; (3) the pose apply was
  gated on `isRedraw()`, but `ccHObject::draw` consumes the shared
  template's redraw flag on the FIRST instance, so instances 2..N never
  got a pose; (4) `m_bodyId`/`m_headId` were computed before the lazy
  symbol creation, leaving the first facet's IDs empty. Color: for
  colorless meshes `ccMesh::draw` re-derives `defaultMeshColor` from
  `defaultMeshFrontDiff`, discarding a caller-set `defaultMeshColor`.
- **Fix**: gate the GL-trans block so it never clobbers `transformInfo`;
  save/restore `transformInfo` in `ccHObject::draw`; call
  `vis->transformEntities(context)` every pass (no-op without
  transformInfo, change-detected actor write); compute IDs after symbol
  creation; `glDrawNormal` pins both `defaultMeshColor` and
  `defaultMeshFrontDiff`. Performance: arrows are retained actors (removed
  only on hide/delete), and `VtkVis::drawMesh` caches one polydata per
  fixed-ID colorless template mesh (N facets -> O(1) conversions).
- **Verification**: new `planar_normal_arrow` test (two facets, distinct
  contour colors) asserts per-facet body+head poses, per-facet diffuse
  color, actor retention across plain redraws, and exact removal on hide;
  passes 3x under Xvfb/xcb on Qt5/VTK 9.3 (`build_app`). No Qt6 tree
  available locally; Qt6 runtime unverified.

## 34. Test reads vtkProperty::GetColor() and sees a blended tint

- **Symptom**: after `SetColor(1,0,0)` the test reads back
  (0.917, 0.083, 0.083) although probes prove the write and an immediate
  readback inside the writer are pure red.
- **Essence**: `vtkProperty::GetColor()` is NOT the diffuse color — it
  recomputes `ComputeCompositeColor(Ambient, AmbientColor, Diffuse,
  DiffuseColor, Specular, SpecularColor)` on every call (VTK
  `vtkProperty.cxx`). With the app's light coefficients
  (ambient 0.3 / diffuse 0.7 / specular 0.2) the composite mixes in the
  specular color, producing the 1/12-scale deviation. The rendered color
  was correct; only the test's read API was wrong.
- **Fix**: assert per-entity tints with `GetDiffuseColor()`, which returns
  exactly what `SetColor` writes; never use `GetColor()` for single-color
  assertions.
- **Verification**: `planar_normal_arrow` color assertions pass 3x after
  the switch; no production code change was needed.

## 35. Facet Opacity / Light Intensity sliders do nothing (+ "Mesh not found")

- **Symptom**: selecting a `ccFacet` and dragging the property panel's Opacity
  slider logs `[VtkVis::setMeshOpacity] Mesh with id <N> not found` and changes
  nothing; the Light Intensity slider is silently inert.
- **Essence**: a facet owns NO actor under its own viewID — its renderable
  content is the contour polyline + polygon mesh CHILDREN (each with its own
  ID). The panel's single-entity path addresses the facet's own ID, so opacity
  hits `setMeshOpacity`'s not-found branch (no actor, no source-object mapping)
  and light stores an override under an ID no actor reads. The panel already
  has recursive group-apply machinery (`applyOpacityToVtkOnly` /
  `applyLightIntensityToObjects`), but `isOpacityFolder == isGroup()` excluded
  facets. Version-independent ownership/routing issue, not a Qt/VTK delta.
- **Fix** (owner: `app/db_tree/ecvPropertiesTreeDelegate.cpp`): add
  `isOpacityComposite = isGroup || FACET` and route the opacity/light apply +
  readback paths through it (reusing the existing recursion). Add
  `ownsAppearanceActor = isOpacityRenderable && !FACET` so the opacity recursion
  skips the facet's actor-less self-ID (avoids the warning) and descends into
  children; persist the facet's own opacity for slider readback. Light keeps its
  harmless self-override (aids the descendant-average readback).
  `setPointCloudOpacity`/`setShapeOpacity` already no-op silently on absent
  actors, so the hidden contour-vertices cloud raises no new warning.
- **Verification**: `ACloudViewer` compiles+links; focused subset
  (planar_normal_arrow / vtk_shortcuts / vtk_shortcuts_graphics / view_linkage)
  passes 3x under Xvfb/xcb on Qt5/VTK 9.3. No Qt6 tree locally; change contains
  no Qt-version conditional.

## 2026-12-01 VTK packaging and Qt6 compiler failures

- **Symptom** Windows Release moc compilation fails in `qmetatype.h` with
  `vtkObjectBase::operator new` taking too few arguments. **Essence** VTK's
  Windows class allocator hides placement new inherited by the QObject/VTK
  widget observers. Qt6 instantiates their default constructors in preallocated
  metatype storage. **Fix** expose placement new in `AbstractWidgetObserver`
  while retaining the inherited VTK allocator for ordinary allocation.
- **Symptom** Windows CUDA wheel compilation fails Qt6's `__cplusplus` check.
  **Essence** Qt's CXX compile options do not reach nvcc's MSVC host compiler.
  **Fix** propagate `/Zc:__cplusplus` through `-Xcompiler` on `Qt6::Core` for
  NVIDIA CUDA compilation with an MSVC host.
- **Symptom** CodeQL's VTK/TBB build fails on `profiling.h` declarations of
  `emit()`. **Essence** Qt's `emit` macro is already active when VTK includes
  TBB. **Fix** include `vtkSMPTools.h` before Qt-bearing headers in the owning
  selection highlighter translation unit.
- **Symptom** macOS arm64 wheel fails in VTK 9.3.1 `octree_node.txx` on
  `_M_chilren`. **Essence** the const child accessor contains a misspelled
  member, diagnosed by AppleClang during RenderingLabel compilation. **Fix**
  apply the checked VTK macOS patch to use `m_children`, alongside the existing
  libpng `<fp.h>` fix.
- **Verification boundary** patch application/replay and rejection probes,
  allocator syntax probes and the local Qt5 build are recorded under
  `/tmp/acloudviewer-ci-vtk-20261201`. Native macOS, Windows/MSVC/CUDA and Qt6
  acceptance still require their corresponding builds and tests.
- **Symptom** the Qt-free wheel archive project requires Qt5 during configure.
  **Essence** it unconditionally includes the application's Qt discovery despite
  the packaging environment intentionally containing no Qt. **Fix** discover Qt
  only when `USE_VTK_BACKEND=ON`. Configure with both Qt package discoveries
  disabled fails before the fix and passes after it. The generated child command
  retains `BUILD_SHARED_LIBS=OFF` and disables the Qt modules.
- **Symptom** the macOS x86_64 prebuilt URL names a missing asset. **Essence**
  the published asset has a `_static` suffix and a different SHA-256. **Fix**
  pin the actual downloaded `vtk_9.3_macos_12.6_static.tar.gz` and its verified
  digest. Archive inspection finds 152 static libraries, including legacy Qt
  modules. Compatibility with the consumer's older macOS deployment target remains
  unverified.

### Follow-up: macOS dependency ownership (2026-12-01)

- **Symptom** App uses conda VTK while the arm64 wheel recompiles VTK 9.3.1
  and encounters bundled zlib/libpng/octree failures; an unused Intel archive
  branch also remains. **Essence** `USE_VTK_BACKEND=OFF` incorrectly selects a
  separate dependency source on macOS, although only VtkEngine rendering is
  disabled and conda already provides compatible shared VTK. **Fix** always
  discover macOS VTK from the conda prefix, add the same VTK 9.4 constraint to
  the wheel environment, and remove the macOS archive job/download/source
  patch path. This supersedes the source-patch and Intel URL fixes above.
- **Symptom** a clean default configure selects the wheel dependency path
  while VtkEngine ultimately defaults ON; the archive project separately
  defaults the same option OFF. **Essence** dependency selection reads
  `USE_VTK_BACKEND` before its declaration, and archive Qt-module selection
  reuses an application option. **Fix** declare the application option once,
  before selecting dependencies; the archive project uses VTK's own
  `VTK_GROUP_ENABLE_Qt` (NO by default, YES in the Windows producer).
- **Acceptance still required** native macOS conda configure/build, dylib
  closure/signature and clean-environment wheel import, plus native Windows
  and Qt6 regression checks. Linux configuration/unit probes cannot establish
  those results.

- **Local verification** all five macOS arm64 conda environment dry-runs
  succeeded (App Python 3.13; wheel 3.10–3.13). Downloaded solver-selected VTK
  9.4.2 and Qt 6.9.3 packages pass their SHA-256 checks; 283 VTK and 156 Qt
  Mach-O libraries/modules declare minimum macOS versions no higher than 11.0.
  Qt5 VtkEngine rebuild passed; four Xvfb/xcb graphics selections passed 3×;
  existing shell contracts (18) and wheel bundler unit cases (22) passed.
  Evidence and remaining native gates:
  `/tmp/acloudviewer-ci-vtk-conda-20261201/REPORT.md`.

### Follow-up: remaining CI compiler and harness failures (2026-12-01)

- **Symptom** Qt6.4 rejects comparisons between `QXmlStreamReader::name()`
  and narrow string literals in the shortcut tests. **Essence** the returned
  string-view type does not provide that implicit conversion on every supported
  Qt minor. **Fix** use the existing `QStringLiteral` comparison pattern for
  all four remaining XML element names; assertions and cases are unchanged.
- **Symptom** Qt6.10 rejects `findChild<LabelColorButton*>()`. **Essence** the
  subclass lacks its own Qt meta-object, so a typed QObject search cannot
  identify it correctly (older Qt could match a different QPushButton). **Fix**
  add `Q_OBJECT` and the translation unit's automoc include.
- **Symptom** annotation-tool CI reports a display skip and then segfaults.
  **Essence** `GTEST_SKIP()` returns from its helper, not the calling test;
  the test continues into VTK rendering without a display. **Fix** move the
  existing capability check and GUI setup into fixture `SetUp()`, where GoogleTest
  suppresses the body on a skip. Preserve all 23 cases and assertions; execute
  the complete selection with a real Xvfb/xcb context for graphics acceptance.
- **Symptom** source VTK consumers export a CMake directory outside the install
  tree and Windows Ninja may wait for nonexistent `lib/*.dll` byproducts.
  **Essence** the recipe reads an unset `SOURCE_DIR` and confuses DLLs with
  import libraries. **Fix** export `INSTALL_DIR/lib/cmake/vtk-9.3` and declare
  Windows `lib/*.lib` byproducts. The standalone producer now resolves and
  validates its conda prefix before Qt/child dependency discovery.

- **Verification** Qt5 annotation, shortcut and video UI targets rebuild; six
  CTest registrations pass 3x with Xvfb/xcb. The displayless annotation negative
  case exits cleanly with 23 skips; graphics runs execute the cases. Existing
  CI shell contracts (18) and wheel bundler unit cases (22) pass. Native Qt6,
  macOS and Windows acceptance remains assigned to the new CI revision.

## 2026-12-01 Facet performance instrument: render readiness and ownership

- **Symptom** 1142 facets report `Render=0ms`; the test prints timings but
  does not finish teardown. **Essence** the explicitly hidden QVTK child was
  never displayed, so the generic render window remained not ready at 0x0.
  Separately, the test declared the DB root after the view fixture, destroying
  the root before the view destructor detached its entities. **Fix owner**
  `tests/Visualization/test_facet_scene_perf.cpp`: show the central QVTK
  widget, require ready/nonzero dimensions and framebuffer geometry changes;
  make the scene outlive the fixture, and own QApplication on the main stack.
  Do not add a shutdown skip to production to conceal the invalid fixture.
- **Symptom** diagnostic bucket totals suggest expensive name work even when
  no names are shown, and disabling logs leaves thousands of timing calls.
  **Essence** probes span recursion and overlap; the gate only suppressed
  printing. **Fix owner** existing `ccHObject` / `VtkDisplayTools` probes:
  time only when diagnostics is enabled, end pre/name scopes before recursion,
  and identify children as inclusive rather than adding it to the threshold.
  Evaluate ancestor-name eligibility only when a name is actually requested;
  preserve the existing cleanup, visibility and view checks.
- **Verification boundary** Qt5/VTK9.3: nine related CTest registrations pass
  three consecutive runs with real Xvfb/xcb contexts. The repaired instrument
  renders geometry and exits for small and 1142-facet scenes; mapper experiments
  additionally enforce an image-difference sentinel. Qt6/VTK9.4, hardware-GPU
  performance and production batch integration remain unverified; see
  `FACET_SCENE_PERF.md` section 7 for the current evidence and limitations.
- **Symptom** a mapper-only facet batch is faster but changes the reference
  image. **Essence** copying `vtkProperty` omits actor force-opaque/translucent
  state; glyph fallback RGB is a weighted property color, then replaces both
  ambient and diffuse in the shader. **Fix owner** the experimental performance
  instrument copies mapper/actor state, uses explicit compatible glyph RGB,
  and isolates an explicitly opaque comparison. Default overlapping opacity
  still differs after these fixes and is not accepted for production batching;
  its failing logs/images remain recorded, not hidden by a relaxed assertion.

## D-FINE graph lowering collides with Qt keyword macros

- **Symptom** macOS and Windows Qt6 builds fail at the private
  `Lower::emit` declaration in `core/AICore/src/tasks/dfine/graph.cpp`; later
  member-not-found diagnostics are parser fallout.
- **Essence** `aicore_log.hpp` includes `CVLog.h` and `QString`. Qt6's
  `qnamespace.h` includes `qtmetamacros.h`, defining the empty `emit` macro.
  The same Qt5 QString include chain does not expose that macro.
- **Fix owner** rename the private graph-output helper to `store_output` and
  update its two callers. Keep graph operations, Qt keywords, logging and the
  public AICore ABI unchanged.
- **Verification boundary** the original source fails with Qt6 6.9.3 headers
  and with Qt5's keyword header explicitly included. The repaired source
  compiles with both header sets. Native macOS/Windows builds remain the CI
  acceptance gate; local checks do not establish their runtime acceptance.

## Windows DLL class and member exports conflict

- **Symptom** Windows App and wheel compilation fails with MSVC C2487 on
  `NormsIndexesTableType` in `ecvAdvancedTypes.h`.
- **Essence** the class-level `CV_DB_LIB_API` already exports its members;
  repeating it on the constructor and `fromFile_MeOnly` is invalid on MSVC.
- **Fix owner** remove the two member export annotations, retaining class-level
  export so Linux consumers still resolve the virtual type information.
- **Verification boundary** Qt5 object compilation, shared-library relink,
  serialization CTest and dynamic constructor/vtable/typeinfo exports pass;
  Qt6 headers pass syntax compilation. Native Windows CI remains required.

## Facet stippling, derived normal appearance and view ownership

- **Symptom** facet stippling overwrites user opacity with 0.5; batching changes
  the default appearance. Editing facet opacity/light leaves its normal arrow
  opaque/bright, and explicit edits can reach another window's same source ID.
- **Essence** polygon coverage was approximated by alpha blending. Normal
  body/head actors are generated instances outside the DB child traversal;
  shared templates overwrite caller opacity, and nested draws leak it back.
  `setOpacity()` cancels an already pending geometry redraw. Global facade
  lookup also loses the receiving window's ownership of mesh properties.
- **Fix owner** actor shader discard restores independent screen-pixel coverage;
  only compatible opaque facet polygons join existing composite style families.
  Per-leaf style changes synchronously restore dedicated actors. The planar
  owner updates both arrow instances, fixed-ID templates inherit caller opacity,
  `ccHObject::draw` restores it on return, and the drawable setter preserves
  pending work. `vtkGLView` routes mesh opacity/object light to its visualizer.
  Group light coverage follows private facet containers without leaf eviction.
- **Verification boundary** Qt5/VTK9.3 pixel, depth-hole, geometric/hardware pick,
  batch-style and two-view arrow probes cover these paths; Qt6/VTK9.4 and native
  Windows/macOS remain separate required acceptance evidence.

## Point-cloud Qt6 container sizes and transactional GL preparation

- **Symptom** the focused Qt6 camera-panel build rejects `std::min(3,
  sources.size())`; a failed GL allocation during frame replacement can also
  discard the previously editable document if it is committed before drawing.
- **Essence** Qt6 container sizes use `qsizetype`, while this camera layout
  counts a small integer number of columns. Rendering resources belong to the
  viewport and must be validated before the workspace commits a new document.
  Rendering a hidden `QOpenGLWidget` creates a throwaway context on Qt5.
- **Fix owner** convert the bounded camera count to `int` at its owning
  expression. Prepare visible viewport buffers/framebuffer first and restore
  the previous frame/camera on failure; commit the document only after success.
  Hidden widgets initialize through the normal show path. No version shim is
  needed for these common Qt5/Qt6 APIs.
- **Verification boundary** actual owner sources build on Qt5 5.15.2 and Qt6
  6.5.3. Real xcb/GL tests force framebuffer allocation failure through the
  device size limit and assert document, labels, dirty state and camera
  retention. The Qt6 build is a focused source build; full application/VTK and
  native macOS/Windows acceptance remain separate evidence.

## Facet contour batches lose leaf picks or change appearance on style edits

- **Symptom** a line-only composite click returns the container ID; orthographic
  clicks miss contours. Switching one contour to its own actor can change its
  color/visibility, and group lighting can enable contour shading.
- **Essence** CPU broad-phase picking interpreted VTK's interleaved bounds as
  two XYZ triples; its line tolerance assumed perspective and rigid transforms.
  A software prop hint returned a group before the leaf fallback. Composite
  eviction omitted per-block line state, and material initialization overrode
  the contour's final-color, unlit contract.
- **Fix owner** `VtkVis` separates bound endpoints, uses pixel-scale tolerance
  in both projection modes and world-space segment distances, and honors block
  visibility/pickability. Only dedicated software hints bypass leaf resolution.
  Facet contour eviction preserves color, width, visibility, pickability and
  material; its lighting owner retains the unlit contract after group edits.
- **Style scope regression** extending `drawPolygon` synchronization to every
  composite line let one ordinary polyline's context change its siblings'
  shared line width. Restrict the new synchronization to `facet->getContour()`;
  the negative control reproduces width 2 changing to 5 with the provisional
  library and preserves width 2 with the final library.
- **Verification boundary** focused Qt5/VTK9.3 tests cover the real selector,
  background misses, projections, scaled groups, independent views, immediate
  style fallback, unchanged geometry and final-group removal. Qt6/VTK9.4,
  native platforms and hardware rendering remain separate required gates.

## MSVC template-base exports and Qt6 camera row counts

- **Symptom** Windows App/wheel linking reports LNK2005 for `std::vector<unsigned int>`
  from CV_DB_LIB versus PlyOpenDlg; Qt6 Linux builds reject `std::min(int, qsizetype)`
  in `PointCloudCameraConfigurationDialog::updateSourcesHeight`.
- **Essence** MSVC class export implicitly exports template base specializations;
  ELF/Mach-O RTTI visibility and Windows DLL member export need different scopes.
  Qt6 changes QList::size() from int to qsizetype, so min cannot deduce one type.
- **Fix owner** `ecvAdvancedTypes.h` keeps class visibility outside Windows and
  exports only the two out-of-line members on Windows. The camera row-count
  expression converts the QList size to the existing int pixel/count domain.
- **Verification boundary** real Qt5 source compile, isolated CV_DB_LIB relink,
  serialization CTest and dynamic RTTI checks pass; Qt6 headers compile. Camera
  source at HEAD plus only the CI repair builds with Qt5 and Qt6. The 13
  camera/task-dialog GoogleTest cases pass three CTest repetitions per major.
  Native Windows CI remains required to establish the MSVC link result.

## macOS conda runtime baseline and duplicate wheel rpaths

- **Symptom** the wheel checker rejects a macosx_12_0 wheel against target 11.0:
  its bundled conda libglib requires macOS 12.1. Repeated install_name_tool
  -add_rpath commands also report duplicate paths while their errors are ignored.
- **Essence** a compiler flag cannot lower an already compiled dylib's minimum
  OS. Wheel tags from macOS 11 onward express major versions only. Existing
  rpaths must be inspected before adding a path; other modification failures
  must remain fatal.
- **Fix owner** the existing shared Darwin branch in `util/ci_utils.sh` sets
  App and wheel to the documented macOS 13+ baseline; remove the App's stale
  local 11.0 setting. The wheel bundler checks existing LC_RPATH entries and
  adds missing entries with checked subprocess status.
- **Verification boundary** the 22 existing bundler tests pass; focused probes
  accept Mach-O 12.1 under target 13.0, reject 14.0, verify idempotent rpath
  insertion and failure propagation, and source the real Darwin CI branch.
  Native macOS packaging/runtime acceptance remains a separate CI gate.

## Point Cloud shortcut search lifetime

- **Symptom** the complete Point Cloud workspace ASan run passes 156 cases,
  then LeakSanitizer reports a direct allocation from `pointCloudShowShortcuts`.
- **Essence** the dialog's text-change connection captured a raw heap pointer
  to `ShortcutSearch`; neither QObject parenting nor a C++ owner reclaimed it.
- **Fix owner** keep the search state by value in the existing mutable signal
  lambda. Qt destroys the connection and its state with the dialog.
- **Verification boundary** the pre-fix leak trace is retained in
  `build_app/Testing/parity-continuation/asan-ui.log`. Post-fix dual-Qt and
  sanitizer results are recorded in the qAnyLabeling parity audit.


## Hidden parallel-coordinate receiver keeps stale linked rows

- **Symptom** a spreadsheet selection updates the annotation link, but the
  parallel-coordinate plot retains the preceding row list while its render
  window cannot paint. A native facet acceptance recheck first exposed this.
- **Essence** VTK 9.3 `vtkChartParallelCoordinates::Paint`, rather than `Update`,
  transfers annotation-link rows into the plot. A receiver's selection state
  therefore depended on window exposure and GL readiness.
- **Fix owner** `vtkChartView::applySourceSelection` writes the parallel plot's
  rows when it consumes source selection, as the XY and histogram branches
  already do. Mark the link modified afterward so the next VTK paint still
  resets its native axis ranges. No synthetic user event is emitted.
- **Regression evidence** the existing real chart/spreadsheet round trip
  temporarily disables `ReadyForRendering` for the hidden parallel receiver.
  With the frozen baseline library it keeps two rows instead of one:
  `build_app/Testing/facet_contour_ab/gpu-native-linux/linkage-negative-control.json`.
  Linux dual-Qt follow-up results are recorded in `FACET_SCENE_PERF.md` section 10.
- **Upstream** https://github.com/Kitware/VTK/blob/v9.3.1/Charts/Core/vtkChartParallelCoordinates.cxx#L176-L208


## GUI Plugin API dependency exposed by a minimal Qt6 build

- **Symptom** the Qt6 application cannot find `ecvMainAppInterface.h` and
  `ecvOverlayDialog.h` with reconstruction and optional plugins disabled.
- **Essence** the app directly uses Plugin API headers and symbols, but linked
  only to `CVAppCommon`, whose Plugin API dependency is private. Other enabled
  modules had masked the missing direct dependency in the full Qt5 build.
- **Fix owner** add `CVPluginAPI` to the application's existing link list;
  do not expose a private dependency from the shared common library.
- **Verification boundary** the complete Qt5 application/view-linkage target
  and the isolated Qt6 application/view-linkage target compile and link.
  Rendering follow-up is recorded in `FACET_SCENE_PERF.md` section 10.

## Facet acceptance fixture requires CGAL triangulation

- **Symptom** an isolated Qt6 gate reports four misplaced facet arrows and
  crashes when the property fixture accesses a facet polygon.
- **Essence** `CVCORELIB_USE_CGAL` defaults to OFF. A valid contour-only facet
  has no polygon and zero surface area; its arrow legitimately uses the
  contour-length fallback, while these fixtures require triangulated facets.
- **Fix owner** enable the same CGAL capability as the Qt5 acceptance build.
  Assert the required polygon/surface in the existing fixtures before use.
  Do not alter arrow scaling or weaken the geometry/material expectations.
- **Verification evidence** `qt6-noble/pose-diagnostic.log` records zero area,
  the correct normals and actual fallback poses; `facet-editor-gdb.log`
  locates the null-polygon access. Both are under
  `build_app/Testing/facet_contour_ab/gpu-native-linux/`; the corrected full
  gate is recorded in `FACET_SCENE_PERF.md` section 10.


## Optional video capture boundary in the shared SAM3 tracking page

- **Symptom** a Qt6 qAnyLabeling build with `BUILD_OPENCV=OFF` fails on missing `VideoFrameReader` methods and `cvMatToQImage`.
- **Essence** the shared `VideoTab` compiled capture-dependent calls even though the existing no-capture reader deliberately exposes only a QObject shell. This is a feature boundary, independent of the Qt major.
- **Fix owner** guard decoding and its frame callback at `VideoTab` with the existing `HAS_OPENCV_FACE_CAPTURE` capability; keep Open video disabled when capture is unavailable. No fake reader methods or Qt-version branch is added.
- **Verification boundary** the independent Qt6 CPU build compiles this no-OpenCV path; the normal Qt5 build retains its OpenCV capture path. Focused dual-Qt results are recorded in the qAnyLabeling parity audit.

## CI: VTK smart-pointer completeness, CUDA export boundary and image codecs

- **Symptom** MSVC Release cannot instantiate the exported `Annotaions` assignment: `vtkBalloonWidget*` cannot convert to `vtkObjectBase*`.
- **Essence** the implicit assignment instantiates `vtkSmartPointer<T>` in translation units that only see a forward declaration of `T`.
- **Fix owner** `Annotaion.h` includes `vtkBalloonWidget.h`; do not cast around the missing inheritance information. Forced assignment fails before and compiles after with both Qt majors.
- **Symptom** Windows CUDA wheel compilation fails in Qt6 `QTypeInfoMerger` fold expressions.
- **Essence** `Logging.h` needs the core export macro, but `CVCoreLibWin.h` pulled all of `QtGlobal` into otherwise Qt-free CUDA code.
- **Fix owner** keep the same Windows import/export and ELF/Mach-O default visibility directly in `CVCoreLibWin.h`. All 25 core CUDA dependency scans are Qt-free; the three failing CUDA translation units compile locally. Native NVCC/MSVC remains a CI gate.
- **Symptom** Qt6 Linux workspace integration times out after loading official sample data.
- **Essence** Qt6 Docker images omitted image-format plugins present in the Qt5 images. WebP opens an unsupported-format modal warning and blocks the original test. This was reproduced with a debugger at `AnnotationWindow::openFile` for `02_polygon_cat_dog.webp`.
- **Fix owner** install `qt6-image-formats-plugins` in both App and wheel Docker images. Preserve the cold download, all sample inputs, assertions and timeout. Restoring the plugin makes the original workspace test pass; the Qt6 decoder probe reads all 26 images.
- **Symptom** independent CodeQL check reports type confusion in facet/plane normal-arrow dispatch.
- **Essence** enum-based tests do not establish a C++ dynamic type for an unchecked downcast.
- **Fix owner** checked `dynamic_cast` at all three hide/show dispatch sites in `ecvHObject.cpp`, retaining null handling and derived-type support.

### PPOCR recent-record selection and deferred row deletion

- **Symptom:** Qt6 `test_qanylabeling_ppocr_document` intermittently saves a
  different record in `ui_state.json` favorites; the same original test can pass
  on Qt5. Captured callback: `input.png` while current record is `input_1.png`.
- **Essence:** `refresh()` alone updates row selection and the selected favorite
  button identity. Later `currentItemChanged` only loads the document. Retired
  row widgets also keep that identity until Qt delivers deferred deletion.
- **Fix:** `PpocrDialog::selectRecord()` synchronizes every live record row;
  `refresh()` releases the previous selected row before clearing the list. The
  original document/service/editor test passes ten repeats each on Qt5 and Qt6
  using isolated builds of committed sources; no test assertions or timing
  changes. Full hosted platform acceptance remains tied to the new CI SHA.

## CI: direct assert dependency and headless PCL conversion boundary

- **Symptom** Windows App and CUDA wheel builds fail in `CPUInfo.cpp` with
  C3861: `assert` not found after the core export header stops importing Qt.
- **Essence** the Windows-only processor probe relied on an unrelated header
  to provide the C assert macro; it never included its owning standard header.
- **Fix owner** include `<cassert>` directly in `CPUInfo.cpp`. The original
  Windows source fails before and compiles after in both Release and Debug
  with a Windows cross compiler; native MSVC acceptance remains a CI gate.
- **Symptom** the macOS Qt6 App cannot find `pcl/io/vtk_lib_io.h` with the
  selected conda-forge PCL 1.15.1 headless package.
- **Essence** two unused plugin-internal conversion methods import PCL's
  optional VTK bridge. Active mesh conversion already constructs VTK polydata;
  neither method has a caller or belongs to the supported headless dependency.
- **Fix owner** remove those methods, declarations and optional bridge headers
  from `cc2smReader`; retain the active PCL/cloud/mesh and direct VTK paths.
- **Verification boundary** the changed source compiles with both Qt majors
  and the actual macOS CI PCL headless headers; all 48 qPCL algorithm sources
  pass Qt6 compilation checks. The Qt5 plugin relinks, and a real cloud/mesh
  conversion probe retains three coordinates and one triangle in PCL and VTK.
  Native macOS Qt6 runtime acceptance remains tied to the new CI SHA.

## Model Run test event polling competes with CPU inference

- **Symptom** Florence's real Run test exceeds its unchanged ten-minute wait
  on Qt6, while the same public inference call completes from a worker thread.
- **Essence** `test_run_path.cpp::waitFor()` repeatedly calls `processEvents()`
  without blocking when the event queue is empty. The GUI thread consumes a CPU
  core while the inference worker's OpenMP team waits at matrix barriers. Stack
  captures show active matrix computation rather than a Qt event deadlock.
- **Fix owner** the test wait uses a timer-driven `QEventLoop`, retaining event
  delivery, the original deadline and every result assertion. This changes no
  product scheduling, thread-count option or model arithmetic.
- **Verification boundary** both Qt targets rebuild; the original Run test
  passes three repetitions on each Qt major with the fixed Florence runtime. The dual-Qt logs
  live under `model-port-inspection/florence/blocking-wait-qt*-run-repeat3.log`
  in the qAnyLabeling continuation evidence directory.

## Qt6 workspace tests lose their virtual display wrapper

- **Symptom** the qAnyLabeling plugin and review-status tests use `xcb` but fail
  to connect to a display when CTest runs without an outer X server.
- **Essence** assigning a `COMMAND` test property does not replace the command
  registered by `add_test()`. The ineffective override removed `offscreen`
  without actually launching the virtual display.
- **Fix owner** qAnyLabeling's test CMake passes the Qt6 `xvfb-run -a` prefix
  directly to `cloudviewer_add_test()` for both workspace tests. The existing
  Qt5 registration and per-test platform environments retain their semantics.
- **Verification boundary** both Qt build trees must regenerate; repeat both
  workspace tests three times without an outer display on Qt6, and run their
  Qt5 counterparts before recording the final aggregate verdict.

## Workspace recreation test compares freed allocation addresses

- **Symptom** `DestroyedWindowReopensFresh` confirms the owner's reference is
  cleared, then fails because the newly created window has the old address.
- **Essence** a memory allocator can reuse a freed address. Pointer inequality
  is not evidence that a QObject was destroyed or that the next one is fresh.
- **Fix owner** the integration test keeps a `QPointer` to the original window,
  verifies it becomes null after deferred deletion, checks the owner's cleared
  reference, and then verifies the newly opened window is visible.
- **Verification boundary** rebuild and repeat the integration suite on both
  Qt majors. Run permission-dependent workspace suites as a non-root user so
  their read-only-directory failures exercise the real save/rollback path.

## Model workflow test hardcodes an unavailable accelerator

- **Symptom** the registered WeVisOne workspace test requests CUDA even in a
  CPU-only AICore build, whose device combo cannot enumerate CUDA.
- **Essence** the workflow contract requires an available inference device;
  compiled accelerator support and physical device discovery belong to the
  runtime, not to a hardcoded test default.
- **Fix owner** the Run probe defaults to the existing runtime `auto` device.
  Its explicit device argument still supports forced-backend verification;
  detection, OCR, matting and all result assertions are unchanged.
- **Verification boundary** run the workflow on both Qt majors and record the
  resolved backend. Host GPU tests remain serialized with model truth gates.


### Explicit QSettings format in point-cloud UI fixtures

- **Symptom:** the Qt6 point-cloud UI gate blocks in a modal class-save warning
  when run as an ordinary container user; the same fixture could access the
  developer's settings on a writable desktop profile.
- **Essence:** `QSettings(organization, application)` selects `NativeFormat`.
  Changing the default format and redirecting only `IniFormat` does not isolate
  those explicit settings. A QtCore-only reproduction resolves the path to
  `/.config/anylabeling/pointcloud.conf` and returns `AccessError`.
- **Fix owner:** the existing point-cloud UI fixtures redirect both `IniFormat`
  (default-constructed camera settings) and `NativeFormat` (explicit organization
  settings) to their own temporary user paths. The test process also establishes
  temporary paths before constructing a window. Redirecting only NativeFormat
  lets camera preferences leak between process runs and breaks the default-value
  assertion on Qt5. Product persistence and its error dialog are unchanged.
- **Verification:** evidence is retained under
  `build_app/Testing/parity-continuation/model-port-inspection/grounding/`;
  complete UI CTest repetitions pass three times on each Qt major in
  `qt{5,6}-settings-both-ui-repeat3-v25.log`. The separately enabled real KITTI
  projection/screenshot case also passes three times on each major in
  `native-kitti-qt{5,6}-repeat3-v25.log`. Both settings paths remain covered
  without weakening default-value or persistence assertions.

## Workspace test exits during legitimate vision-language inference

- **Symptom:** the populated-cache Qt6 plugin workspace test segfaults at
  approximately 30 seconds; the same test passes quickly without vision assets.
- **Essence:** a process-wide 30-second timer calls `std::exit(1)` even when no
  dialog is blocked. The existing AI Describe checks permit 240 seconds for
  each real image/crop inference. GDB shows the timer exiting the main thread
  while LocalChatEngine is computing; static teardown destroys ggml CPU state
  before the engine's worker has joined.
- **Fix owner:** delete the conflicting timer from `test_plugin.cpp`. Retain
  the existing per-inference deadlines, CTest timeout, real model calls and
  caption/persistence assertions. Normal QApplication teardown joins the worker
  through its existing post routine.
- **Verification boundary:** rebuild the workspace probe on both Qt majors;
  repeat the populated-cache plugin/review tests three times and rerun both
  configured qAnyLabeling aggregates before claiming final acceptance. The
  original GDB receipt is `grounding/qt6-plugin-crash-gdb-v26.log` under the
  model-port continuation evidence directory.

## Region description leaves the completed crop in its queue

- **Symptom:** the populated-cache workspace aggregate returns an image-level
  AI Describe caption while the selected shape's description editor and saved
  sidecar remain empty. The single-test repetitions can pass with a different
  inherited object selection.
- **Essence:** the completion callback removes the target index but retains
  the corresponding crop at the queue head. The next submission repeats that
  crop; after the last target is consumed, its reply enters the image-level
  completion branch instead of finishing the object queue.
- **Fix owner:** remove the completed crop in the same callback that consumes
  its target. The existing queue then submits each crop once, refreshes object
  descriptions, and reaches its original completed-object status. The existing
  whole-image test explicitly clears object selection before its image request.
- **Verification boundary:** rebuild both Qt plugin/probe targets; retain the
  existing real image/crop persistence assertions, repeat each workspace test
  three times, and rerun the configured aggregates. The retained failing
  receipt is `grounding/final-aggregate-qt6-v26-ctest.log` under the model-port
  continuation evidence directory.

## Model workflow receives SIGTERM from host earlyoom

- **Symptom:** the CPU WeVisOne real Run test terminates during matting after
  roughly five minutes, before its CTest timeout, while container OOM counters
  remain zero. Signal tracing reports an external root sender (`si_pid=0`
  across the container PID namespace).
- **Essence:** the host `earlyoom` service sends SIGTERM when available RAM
  and free swap both fall below 5 percent. Its journal identifies the test
  process and 32--33 GiB RSS. Concurrent source-truth matrices consume the
  remaining headroom; absence of a kernel/container OOM event does not rule
  out this userspace memory-pressure termination.
- **Fix owner:** serialize the large-memory model acceptance commands after
  the numerical matrices and run the configured plugin aggregate with one
  CTest job. Preserve the real model calls, assertions and timeouts. Do not
  disable the host service or terminate unrelated desktop processes.
- **Verification boundary:** retain the failing v28/v31 runs and the host
  service journal (`grounding/qt6-wevisone-earlyoom-v36.log` in the model-port
  continuation evidence directory); require three completed real Run
  repetitions and the complete aggregate under the serialized schedule.


### Optional video signals unresolved after enabling OpenCV

- Symptom: Qt6 C++ objects compiled with `HAS_OPENCV_FACE_CAPTURE` fail to
  link `VideoFrameReader::frameReady` and `frameReadFailed` after reconfiguring
  an existing OpenCV-disabled build.
- Essence: the retained AUTOMOC output still has the old empty signal table;
  the current autogen metadata already contains the correct OpenCV define.
- Fix: regenerate through CMake's existing `cmake_autogen` driver and rebuild
  the owning video library and consumers. Confirm both generated signals and
  all three video CTest registrations before runtime acceptance.


## A first model download bypasses composed-model preparation

- **Symptom**: a newly published GroundingSAM or OpenVision detector can finish
  downloading and enter inference before its missing SAM partner is prepared.
- **Essence**: the download-finished callback branches on a second mutable
  dependency flag and directly calls inference for primary model downloads.
  Primary-file readiness does not establish composed-pipeline readiness.
- **Fix owner**: `AnnotationWindow` resumes its existing `runDetection()` asset
  preparation after every successful current-generation download. The direct
  inference bypass, dependency flag and all flag assignments are deleted.
  Dual-Qt build, existing cold/warm download repetitions and complete runtime
  checks are required; unpublished Grounding assets still have no download
  acceptance claim.

## A focused filename edit prevents automated file selection

- **Symptom**: the Qt6 point-cloud aggregate blocks in
  `SaveLabelsExportsCurrentClassesAndKeepsSetup`; the non-native Save labels
  dialog shows the correct directory but an empty filename and disabled Save.
- **Essence**: `QFileDialog::selectFile()` deliberately preserves the filename
  edit while that edit has focus. Waiting for a path selected only once cannot
  correct a selection that was never applied. A standalone Qt6 reproducer
  times out with only the directory selected; reconnecting directory-loaded
  events without moving focus also fails. The Qt source condition is in
  `qt/qtbase` v6.4.2 `src/widgets/dialogs/qfiledialog.cpp`, `selectFile()`.
- **Fix owner**: feature 28 in `core/include/QtCompat.h` moves focus to the
  dialog before its existing `selectFile()` call. No caller, timeout, assertion
  or acceptance selection changes. The standalone save-new-file, open-existing-
  file and directory probes pass on both Qt5 and Qt6, including their queued
  completion callbacks. Evidence is under
  `build_app/Testing/parity-continuation/model-port-inspection/grounding/`,
  `file-dialog-{before-qt6,focus-qt6,after-qt5-*,after-qt6-*}-v51.log`.
  The interrupted v49 aggregate remains a failure; current dual-Qt rebuilds,
  three-repeat point-cloud UI checks and complete aggregates are required.

- **Focused runtime evidence**: the current Qt6 v52 build passes
  `test_qt_compat` and all seven focused registrations three times, including
  the unchanged save-labels case in each 155-case point-cloud UI pass.
  `grounding/qt6-opencv-video-plugin-repeat3-v52.log` records the 323.15-second
  run. The current Qt5 rebuild also succeeds; final aggregate checks remain
  pending in the v52/v53 queue summaries.


## Exported annotation owners instantiate invalid implicit copies on MSVC

- **Symptom**: PR #160 head `8524b03970290468ee38936f0354d06a4476fa58`,
  Windows CUDA App job `142754886084`, fails with C2665 in
  `vtkSmartPointer::operator=` for `vtkBoxWidgetRestricted` and
  `vtkBoxWidgetCallback1`; both instantiations originate in
  `Annotation::operator=`. The CPU sibling is cancelled by matrix fail-fast.
- **Essence**: exporting the class makes MSVC instantiate its implicit copy
  operations where the VTK pointees are incomplete. Including the balloon
  widget header only addressed one member of the collection. More
  fundamentally, `Annotation` owns and deletes its anchor-point arrays, and
  `Annotaions` owns and deletes its annotations and label buffer: shallow
  copies cannot preserve those ownership contracts. All repository consumers
  access these owners through pointers, not value copies.
- **Fix owner**: explicitly delete copy construction and assignment on both
  annotation owners in `Annotaion.h`; restore the balloon widget forward
  declaration. Do not generate unused copies or expose implementation headers
  to make unsafe copies compile. Existing constructors, layout and runtime
  annotation behavior are unchanged.
- **Verification**: a pre-fix header consumer reproduces incomplete-pointee
  assignment errors; a post-fix compile probe verifies both owners are
  noncopyable. From an isolated HEAD source snapshot plus this header, compile
  all three annotation implementation units and all three existing annotation
  tests, relink the VtkEngine library and test consumers using generated build
  commands, then run `annotation`, `annotation_box_widget`, `annotation_tool`
  under Xvfb/xcb three times on Qt 5.15.2 / VTK 9.3 and Qt 6.4.2 / VTK 9.4.
  All 43 GoogleTest cases pass per repetition on both majors (258 executions,
  no skips). Other linked objects and dependencies come from the existing
  respective build trees. Native MSVC acceptance remains a remote CI gate.
  Evidence: `/tmp/acloudviewer-ci-annotation-20261202/`.

## A still-image SAM-HQ model appears in the video model selector

- **Symptom**: adding SAM-HQ to the shared SAM catalog also offers it in
  qSAM3's video selector and generic video acceptance probe.
- **Essence**: catalog membership describes a loadable model, not video-memory
  capability. SAM-HQ's image decoder has no SAM2/SAM3 tracker state.
- **Fix owner**: `VideoTab::populateModelCombo()` excludes the `sam-hq` family.
  Still-image consumers retain the same catalog entry; the validation manifest
  requires a dedicated source-reference mask consumer instead of the generic
  tracker probe. No Qt-version condition is needed. Qt5/Qt6 plugin builds and
  focused contracts pass; the final heavy model-path readback is recorded in
  `build_app/Testing/parity-continuation/model-port-inspection/`
  `reuse-compatibility-v68/v69/` and remains incomplete: CPU and CUDA source
  matrices pass 23/23, while five of 23 individually reported Vulkan scenarios
  pass. The resumed Vulkan queue was stopped during scenario six at user
  direction. Qt5/Qt6 real image/PVS contracts and Qt6 distinct-frame video pass;
  Qt5 distinct-frame video and math-test compile readbacks were not run. The first
  interruption is retained under
  `build_app/Testing/parity-continuation/model-port-inspection/`
  `reuse-compatibility-v68/v69/interrupted-trip-mask-vulkan-20261202T0832Z/`;
  the stopped scenario is retained under
  `reuse-compatibility-v68/v69/stopped-vulkan-after-extended-run-20261202T0919Z/`.

## Windows SDK macro expands the selection subtraction enum

- **Symptom** — PR #160 head `38e0a7700`, Windows CUDA Release App job
  [143185143969](https://github.com/Asher-1/ACloudViewer/actions/runs/46800409160/job/143185143969),
  reaches `cvSelectionAlgebra.cpp:220` after compiling all three annotation
  units and stops with MSVC C2589 and C2062. Matrix fail-fast cancels the
  CPU Release job before it finishes.
- **Cause** — The Windows SDK defines `DIFFERENCE` as `11`. Platform
  headers can introduce the macro after the header's early `#undef`, and the
  preprocessor expands it even after the scope operator in
  `Operation::DIFFERENCE`.
- **Fix** — Name the enumerator `SUBTRACTION` and remove the `#undef` from
  the public header. The enumerator keeps value 2 and calls `differenceOf`.
  The Windows App matrix lets both CPU and CUDA builds finish independently.
- **Verification** — A MinGW probe with the real Win32 headers expands
  the former switch label to `Operation::11` and fails. The new enumerator
  compiles to a Windows object with the SDK macro still defined. Rebuild the
  four selection-tool translation units and Qt metadata, relink VtkEngine
  and the seven selection test targets, and run them with Xvfb/xcb. All 57
  cases pass in each of three repetitions on both Qt 5.15.2 / VTK 9.3 and
  Qt 6.4.2 / VTK 9.4. Other objects and dependencies come from their
  existing build trees. Local evidence is in
  `/tmp/acloudviewer-ci-selection-20261202/`. The native proof is the
  Windows Release App matrix on the repair commit.

## Windows FAR loses its empty expansion after QtCompat removes far

- **Symptom** — PR #160 head `f18a77103` compiles selection algebra on
  Windows. Both [CPU Release](https://github.com/Asher-1/ACloudViewer/actions/runs/46815710411/job/143236689480)
  and [CUDA Release](https://github.com/Asher-1/ACloudViewer/actions/runs/46815710411/job/143236689158)
  reach QuaZip's `JlCompress.cpp` and fail at Conda `zconf.h:421` with
  C2146 at `Bytef` and C2371 for `far`.
- **Cause** — The Windows SDK defines `FAR` and `NEAR` as aliases of
  empty `far` and `near` macros. QtCompat removes the lowercase macros
  for C++ code using those parameter names. zlib sees `FAR` is still
  defined, and its type declaration receives the unexpanded token `far`.
- **Fix** — At the QtCompat Windows header boundary, keep the uppercase
  macros empty when removing the lowercase macros. QuaZip and Filament
  retain their respective header contracts across include order.
- **Verification** — With the Microsoft macro definitions and conda-forge
  win-64 zlib headers, a MinGW probe reproduces the `Bytef` error before
  the change. The fixed header block cross-compiles the zlib typedefs and
  permits ordinary parameters named `near` and `far`. The complete QuaZip
  target, a ZIP write/read round trip and all 10 existing QtCompat tests
  pass three times each with Qt 5.15.2 and Qt 6.4.2. Local evidence is in
  `/tmp/acloudviewer-ci-quazip-20261202/`. Native Windows Release App
  builds and the wheel build/test are the CI acceptance gates.

## qLASIO disables std::byte required by Qt 6 on Windows

- **Symptom** — In PR #160 at `22873d412`, the [CUDA Release App build](https://github.com/Asher-1/ACloudViewer/actions/runs/46827234379/job/143275805042)
  compiles and links QuaZip. The qLASIO moc compilation then fails in
  `QtCore/qtypes.h:16` with C1189.
- **Cause** — qLASIO passes `_HAS_STD_BYTE=0`, a workaround added before
  the current Qt 6 build. Qt requires `std::byte` and rejects this flag.
  qLASIO uses the LASzip API's `laszip_U8` types for byte data.
- **Fix** — Delete the target-local override and use the toolchain's
  C++17 standard library configuration.
- **Verification** — Generated commands with the Windows CMake branch
  enabled lose the flag on all qLASIO translation units. Qt's header guard
  reproduces the error in a MinGW probe with the Windows and conda-forge
  LASzip headers. With the flag removed both byte types and the LASzip VLR
  interface compile. The complete plugin links and all four LAS VLR cases pass
  on Qt 5.15.2 and Qt 6.4.2, with three test repetitions on each.

## Conda LASzip 3.4.3 pollutes Windows RPC byte lookup

- **Symptom** — At PR #160 head `2720e8276`, the [CPU Release App](https://github.com/Asher-1/ACloudViewer/actions/runs/46842541771/job/143327520450)
  and [CUDA Release App](https://github.com/Asher-1/ACloudViewer/actions/runs/46842541771/job/143327519967)
  reach the qLASIO source files and fail in `rpcndr.h` with C2872.
- **Cause** — The Conda LASzip 3.4.3 API header has a global `using namespace std;`.
  `LasDetails.cpp` and `LasMetadata.cpp` see it before the SDK's RPC declarations.
  Unqualified `byte` in those declarations then resolves to both `::byte` and
  `std::byte`. The previous probe included the SDK before LASzip.
- **Fix** — `FindLASzip.cmake` exposes a build-local header to Windows qLASIO
  consumers. It removes the using directive and qualifies the two stream types
  as LASzip 3.5 does. The original package provides the DLL and import library.
- **Verification** — LASzip-first inclusion reproduces the ambiguity with the
  conda-forge win-64 header and MinGW RPC headers. The CMake target selects the
  generated header before the Conda prefix and links against `laszip3.dll`.
  The LAS test source now includes the SDK after `LasVlr.h` on Windows.
  The qLASIO target links and the LAS tests pass on Linux with Qt 5.15.2 and
  Qt 6.4.2. Native Release App acceptance still requires the Windows runner.

### Fixed IDs, per-view opacity, and facet actor transitions

- **Symptom** — Three-point labels rendered their translucent fill as opaque.
  The isolated label probe also crashed at exit in
  `ccHObject::notifyGeometryUpdate` while destroying the shared facet.
- **Cause** — The draw path treated any fixed ID as a request to copy the
  caller's opacity. The shared label geometry outlived Qt application
  cleanup and retained a binding to the drawing view.
- **Fix** — Normal arrows explicitly request caller-owned opacity. Labels
  draw mutable geometry through their own fixed instance IDs and release the
  shared facet during Qt application teardown.

- **Symptom** — A mesh bound to a secondary view did not update in live
  opacity preview when the primary view was active.
- **Cause** — Preview targeted the active view before resolving the object's
  display binding. VTK's mesh property update was local to the target view.
- **Fix** — Preview and commit resolve the same eligible view per entity.
  The preview timer updates each registered view that received an edit.

- **Symptom** — Editing the opacity of a hidden batched facet made its new
  dedicated actor visible. A facet that inherited group lighting could stay
  dedicated after restoring opacity to one.
- **Cause** — The transition discarded the block's visibility and pickability.
  It wrote a copy of the group's lighting into the leaf override map.
- **Fix** — Preserve effective visibility, pickability, and material during
  eviction. Dedicated facet polygons without an explicit override read
  lighting from the same group owner as their batch.

### Appearance editing and hardware selection across views

- **Symptom** — The light editor could preview or commit against the active
  view while the selected object was displayed in a secondary view.
- **Cause** — The editor resolved the active view separately for each phase.
  A group can have descendants with different display bindings.
- **Fix** — Resolve the preferred view once per edit and use the same
  per-entity resolver for the editor value, preview, and commit. Apply shared
  group material per owning view and retain explicit facet polygon overrides.

- **Symptom** — Keyboard steps on a batched facet's light slider could update
  the editor without applying the facet material.
- **Cause** — Drags defer the leaf override to the release signal. A slider
  action without a drag does not emit that signal.
- **Fix** — Commit non-drag slider changes in the value-change handler and
  keep drag changes deferred until release.

- **Symptom** — A surface selection attempted while the Qt OpenGL window was
  unready could produce an empty result indistinguishable from a pick miss.
- **Cause** — The generic window skips rendering until it is ready. The
  hardware selector can still return success or reuse the previous capture.
- **Fix** — Check render readiness before using or creating a capture,
  invalidate that capture on failure, and use the pipeline's failure reporting.
  Regression coverage exercises successful capture, failed capture, and
  successful recapture while preserving the single-publication assertion.

- **Symptom** — A rectangle hit two VTK props but published nothing after
  releasing Shift or unchecking the toolbar's subtract modifier.
- **Cause** — The reaction wrote the gesture's keyboard modifier into the
  persistent manager state. The controller ignored the last unchecked
  action, leaving its previous modifier in that same state.
- **Fix** — Resolve keyboard overrides in the reaction for each gesture.
  Let the controller update the persistent toolbar modifier and return it to
  Default when all modifier actions are unchecked.

- **Symptom** — Running the facet timing cases displayed a window on the
  desktop unless the runner opted into the quiet mode.
- **Cause** — The benchmark needs a mapped Qt widget to initialize the native
  OpenGL framebuffer. Its default top-level window was visible.
- **Fix** — Keep the benchmark window mapped, transparent, and out of input
  and activation by default. `ACV_PERF_SHOW_WINDOW` enables visual debugging.
  The DB benchmark restores the shared test window before the next case.

- **Symptom** — A keyboard step on the opacity slider changed the preview
  without updating the object. Values such as 0.29 could also appear one step
  lower on the slider.
- **Cause** — Opacity committed only on a drag release or on spin-box editing
  completion. Converting a floating-point value to a slider step truncated
  rounding errors toward zero.
- **Fix** — Commit slider changes made outside a drag immediately and round to
  the nearest step when synchronizing the two controls. Resolve the same view
  when reading and updating the object's representation.


## Qt5 workspace assertions ran without a valid GL context

- **Symptom:** the qAnyLabeling workspace test used the Qt offscreen platform
  on Qt5 and emitted shader/context errors while still checking widget state.
- **Essence:** the workspace contains QOpenGLWidget on both Qt majors; a
  passing non-rendering assertion does not establish a working GL context.
- **Fix owner:** qAnyLabeling tests/CMakeLists.txt applies its existing
  xvfb-run prefix and xcb environment to both Qt majors when Xvfb is available.
- **Verification:** exact-model/cache-picker workspace checks pass three times
  each on Qt5 5.15.2 and Qt6 6.4.2 with isolated data roots. The receipt is
  `build_app/Testing/parity-continuation/model-port-inspection/reuse-compatibility-v68/v80-cache-picker/receipt.json`.
  The earlier populated-cache local-VLM timeout remains outside this result.

### Populated-cache workspace follow-up — 2026-12-02

After the xvfb/xcb registration fix, the unchanged workspace assertions also
complete with downloaded catalog VLMs: three repetitions each on Qt5 5.15.2
and Qt6 6.4.2, including stored whole-image and selected-region descriptions.
The previous Qt5 1200-second timeout does not reproduce in these current
runs; this readback does not establish that every earlier timeout shared the
same cause. Receipt:
`build_app/Testing/parity-continuation/model-port-inspection/grounding/common-v81-scoped-strict-f32/cached-workspace-receipt.json`.


## Facet and mixed-scene CPU sync repeatedly constructed unused materials

- **Symptom** — A frame-free scene sync spent most of its time in disabled
  objects' visibility handling. Ordinary mixed-scene sync constructed 4,173
  default materials per sample for a scene with nine actors.
- **Essence** — The visibility and selection-box cleanup paths used a full
  draw context. That requested a new material and UUID for each context.
  A typed null pointer also constructs a QSharedPointer control block on
  Qt5 and Qt6.
- **Fix** — Use the visibility context in `ccHObject` to initialize an empty
  material pointer directly. Preserve the regular draw context for rendering,
  including the octree path, and retain visibility dispatch in the bound views.
- **Verification** — Ten focused tests passed three times each with Qt5 and
  Qt6 under Xvfb. A callback trace recorded 20 material constructions per
  mixed-scene sample after the change. Actor and visibility-dispatch counts
  matched. See `FACET_SCENE_PERF.md` §10.15 for details.

## Model-file deletion test dismissed a question without choosing its button

- **Symptom:** the custom-GGUF workspace test reached a delete confirmation but
  the selected cache file remained after its simulated Yes response.
- **Essence:** calling `QMessageBox::done()` did not select a standard button;
  the static `question()` result therefore did not exercise the Yes path.
- **Fix owner:** the existing plugin test clicks the requested standard button,
  as a user does. Production confirmation keeps No as the default.
- **Verification:** import, reference removal, cancelled deletion and selected
  cache-file deletion pass three times on Qt5 5.15.2 and Qt6 6.4.2. Evidence is
  retained under `build_app/Testing/parity-continuation/model-port-inspection/custom-gguf-v84/`.

## Closing a comparative view called a private selection binding method

- **Symptom** — The VTK application failed to compile with both Linux Qt
  majors because `ecvMultiViewWidget::onCloseView()` called the private
  `cvSelectionToolController::setVisualizer()` method.
- **Essence** — The layout duplicated the comparative view's teardown. The
  comparative view clears its active subview through `ecvViewManager`, and
  the selection controller owns the binding through `activeViewChanged`.
- **Fix** — Close through `vtkComparativeViewWidget::shutdown()`. Its teardown
  releases the active subview and detaches highlighting before destroying the
  subviews. The layout disconnects the view's outgoing signals before removal.
- **Verification** — Recompiled and linked `ACloudViewer` with Linux Qt 5.15.2
  and VTK 9.3.1, and with Qt 6.4.2 and VTK 9.4.2. Eleven focused CTest targets
  passed three times on each setup under Xvfb with software GL. The added
  regression closes an active comparative subview through the layout and
  checks that the controller releases its visualizer and the view manager
  unregisters the subviews.

## Renamed OCR GGUF changed the reported recognition language

- **Symptom:** importing an English recognition GGUF with a custom filename
  completed inference but reported Chinese; the paired real Run comparison
  failed on both Qt majors.
- **Essence:** the OCR context derived its language tag from the path basename,
  even though the converter already records the source identity in GGUF.
- **Fix owner:** `ocr_capi.cpp` reads `ocr.source.name` and maps the existing
  English/Japanese source prefixes there. Recognition math is unchanged.
- **Verification:** canonical and renamed English, Chinese and Japanese files
  return identical typed results and language tags. All four custom-import
  registrations pass three times on Qt5 and Qt6; seven selected OCR CPU
  numerical scenarios pass. GPU numerical verification remains queued.


## SCRFD confidence and IoU controls did not reach detector postprocessing

- **Symptom:** lowering confidence below the GGUF default did not return new
  faces; the workspace IoU control was hidden despite a catalog NMS default.
- **Essence:** the worker filtered already-suppressed typed results, while the
  owning context kept fixed GGUF thresholds. The plugin omitted the catalog's
  IoU value when creating its existing model entry.
- **Fix owner:** additive FaceDetect context threshold setters configure the
  existing host filter/NMS; AnnotationWindow copies the catalog IoU default.
  The worker uses the unchanged inference graph and typed result API.
- **Verification:** real SCRFD Run, threshold updates and empty Replace pass
  three times on Qt5 and Qt6. Default source numerics pass, but low-threshold
  source count/order differences remain explicitly failed in the AICore gate;
  UI workflow success does not qualify those numeric cases.


## Local pinned GGUF preparation appears as a missing model after native SDK migration

- **Symptom:** populated-cache Florence, D-FINE, SCRFD and Grounding Run
  checks fail after adopting the shared native asset SDK. Some tests stop as
  soon as the progress label says `Preparing`.
- **Essence:** presence checks were incorrectly treated as pinned ledger
  verification; a valid local-only model with no transport URL was rejected
  before the existing asynchronous native verifier could consume it. Unix
  `QFile::link` fixtures also created symlinks instead of regular cache files,
  and the Run test interpreted a newly legitimate progress state as completion.
- **Fix owner:** qAnyLabeling checks file presence in the picker and routes
  pinned local preparation to `ecvModelDownloader`; that existing adapter
  verifies no-URL inputs on its native worker. Run fixtures stage exact regular
  files and wait through `Preparing`. Native SHA-ledger checks and result
  assertions retain their strict contract.
- **Verification boundary:** owning targets build on Qt5 5.15.2 and Qt6 6.4.2.
  v172 focused test repetitions are retained independently. A concurrent build
  changed Qt5's shared runtime, invalidating that run's artifact freeze; the
  physical v176 closures must pass the replacement focused and complete gates
  before final acceptance. Receipts are under
  `build_app/Testing/parity-continuation/model-port-inspection/dual-qt-aggregate-v163/`.


### qAnyLabeling Qt6 generic Run fixture omission (2026-12-03)

- **Symptom**: the Qt6 focused CTest process returns zero while its generic
  `test_qanylabeling_run_path` is skipped because `ram_datasets/demo/demo1.jpg`
  is absent in the container's mirrored shared data root. Qt5 executes it.
- **Essence**: CTest's skip return code is not successful inference, and the
  test asset mirror omitted a required dataset. This is fixture preparation,
  not a Qt-version behavior difference or a missing application fallback.
- **Fix**: verify all 68 RAM dataset members against the existing shared
  sample catalog, prepare the mirror, retain the failed receipt, and repeat
  the original frozen binaries with unchanged assertions and zero-skip gates.
  The v187 replacement gate remains pending until all repetitions finish.


### qYOLO catalog mirror rejects local conversion recipes (2026-12-03)

- **Symptom**: both Qt-major owning builds succeed, but the v189 catalog
  mirror test fails HTTPS/repository URL assertions for all three newly
  registered YOLO11s source recipes.
- **Essence**: the shared native catalog distinguishes local pinned recipes
  from published transport assets. The test projected a publication-only URL
  assumption onto the complete catalog; this is not a Qt-version difference.
- **Fix**: retain the strict URL checks for all 230 published YOLO entries,
  require empty URLs and acceptance-pending labels for exactly three local
  recipes, and continue comparing the full 691-row published export bytewise.
  The plugin still reads the single public AICore catalog.
- **Verification boundary**: Qt6's four owning registrations pass 3x without
  skips; loader audits resolve the frozen AICore library and verify unchanged
  files. Its existing qAnyLabeling picker test also passes 3x against the new
  catalog. Qt5 is queued behind the unrelated shared pybind build. Original
  v189 failures remain under `yolo11s-v189-build/`; replacement receipts are
  in `yolo11s-v190-build/` and `yolo11s-v192-picker/` beneath
  `build_app/Testing/parity-continuation/model-port-inspection/`.

- **v198 readback:** both Qt majors now pass the v190 four-registration
  owning gate and v192 picker gate three times, zero skips and unchanged
  artifacts. The v187 RAM fixture repair also closes the complete
  21-registration focused selection on both majors three times, zero skips;
  its frozen runtime hashes remain unchanged. The complete 57-registration
  aggregate is still pending and is not implied by these focused passes.


### qAnyLabeling YOLO segmentation differs from pinned source polygons (2026-12-03)

- **Symptom**: the workspace's nearest-upsample/largest-contour polygons differ
  from the upstream's segmentation output on both Qt majors.
- **Essence**: probability interpolation and proto-grid cropping do not commute
  with thresholding; inverse image mapping before contour extraction also changes
  approximation. The pinned source selects the first surviving external contour
  after its small-fragment filter, not the largest source-image component.
- **Fix owner**: the existing AICore mask composer owns an explicit probability
  policy and borrowed cropped canvas window; the existing MaskPolygon owner and
  AnnotationWorker apply source ordering, closure and floating inverse mapping.
  Other consumers keep their original nearest/logit contracts.
- **Verification**: Qt5/Qt6 each pass ten registrations 3x with zero skips and
  frozen loaders. Real Run's four F32 polygons have exact source vertices on
  both majors. CPU source accuracy is 7/9: retained Q8 failures remain open,
  and GPU gates are queued. Evidence: `yolo26s-seg-v218-build/`,
  `yolo26s-seg-v217-readback/` and `yolo26s-seg-v222-source/` beneath
  `build_app/Testing/parity-continuation/model-port-inspection/`.

### YOLO segmentation Run fixture selected a display label as family identity (2026-12-03)

- **Symptom**: v214 owning builds fail for a missing public YOLO header;
  after that repair, v215 Run selects the default model instead of segmentation.
- **Essence**: the new integration fixture omitted the public catalog declaration
  and compared combo item data with a translated/display label. The Qt6 asset
  mirror also omitted this fixture's published model. These are test setup bugs,
  not Qt-version behavior differences.
- **Fix owner**: the existing Run test includes the public header, selects stable
  family id `yolo26s-seg`, and stages verified model/image files in an isolated
  data root. Production catalog identities and default selection are unchanged.
- **Verification**: v218 real Run and Preserve pass three times per Qt major,
  zero skips. Original failed receipts remain in v214/v215/v217 evidence.

### YOLO source probe compares canvas boxes and rejects matching empty polygons (2026-12-03)

- **Symptom**: the first YOLOv8s segmentation source diagnostic reports all
  default boxes unmatched; after coordinate normalization, low-threshold F32
  still fails despite identical masks and identical polygon arrays.
- **Essence**: the pinned non-end-to-end postprocessor leaves boxes on the
  model canvas, whereas native typed results use source-image units. The
  polygon comparator also applies a nonempty closure requirement to matching
  empty instances, which the source intentionally omits from saved shapes.
- **Fix owner**: the existing offline source probe applies the pinned box
  inverse transform while retaining raw coordinates, and accepts absent
  polygons only when both polygons and both masks are empty. No production
  inference or polygon rule changes for this reference correction.
- **Verification**: eleven retained-output controls include one-sided empty
  pixel and missing nonempty shape rejection. Final CPU F32 default/low rows
  pass with mask IoU 1 and polygon error 0; F16/Q8 failures remain strict.
  Qt5/Qt6 each pass eleven owning registrations 3x without skips and real UI
  sidecars retain six exact source polygons. Evidence: `yolov8s-seg-v233-controls/`,
  `yolov8s-seg-v239-ui-build/`, `yolov8s-seg-v240-readback/` and
  `yolov8s-seg-v244-source/` under
  `build_app/Testing/parity-continuation/model-port-inspection/`.

- **Build identity boundary**: the v236 Qt5 compilation succeeded but its
  sample catalog source changed concurrently in the SDK `examples` metadata.
  The before/after source check correctly rejected that artifact. Preserve
  the failed receipt and rebuild current sources; v239 verifies both majors
  without overwriting the parallel SDK edit or weakening identity checks.

### Additional YOLOv8 segmentation Run cases exit before model selection (2026-12-03)

- **Symptom**: v247 builds succeed, but all four new size-specific Run cases
  immediately exit with code 2 on both Qt majors. The eleven existing cases
  still pass; the numerical and UI readback controllers reject the failed
  owning gate before running inference or comparing outputs.
- **Essence**: the existing fixture accepts an optional segmentation-family
  argument, but its main entry point still rejects argc greater than four.
  This is a test entry-point contract mismatch, independent of the Qt version.
- **Fix owner**: extend that existing guard to accept five arguments only for
  the segmentation fixture mode. Keep all shape, label, closure, score and
  Preserve assertions and production model selection unchanged.
- **Verification**: v252 Qt5/Qt6 each pass fifteen owning registrations 3x,
  zero skips, unchanged frozen artifacts, verified loaders and identical
  691-row published metadata. v254 compares all eight real saved F32 UI
  outputs with the pinned source: exact polygon vertices on both majors.
  Original v247 build/test failures and v248/v250 gate rejections remain
  under `build_app/Testing/parity-continuation/model-port-inspection/`.

### YOLO11s segmentation catalog additions fail stale mirror counts (2026-12-03)

- **Symptom**: the new real Run/Preserve case passes, while the Qt6 owning
  gate rejects the native and qYOLO catalog mirrors (236 versus 233 total,
  33 versus 30 closed-set segmentation entries).
- **Essence**: three new local segmentation recipes were registered without
  synchronizing the existing exact catalog assertions or the local-URL branch.
  This is a catalog contract omission, independent of the Qt major.
- **Fix owner**: update the existing counts and validate all six local recipes;
  keep published HTTPS, role partition, source thresholds and UI assertions.
- **Verification**: v264 both Qt majors pass sixteen owning registrations 3x,
  zero skips; v266 saves five exact source polygons on both majors. Original
  v261 failures and source-identity rejection remain. Evidence is under
  `build_app/Testing/parity-continuation/model-port-inspection/`.

### Installed Python wheel preloads a build-tree AICore (2026-12-03)

- **Symptom**: an external wheel installation imports and runs CPU examples,
  while `/proc/self/maps` reveals AICore and ggml from the workspace. Inspecting
  only pybind's `ldd` output misses this dependency choice.
- **Essence**: Python preloads CV_db before importing pybind. CV_db's Linux
  runtime search lists its build directories before the deployed library
  directory, so the loader has already selected AICore before pybind loads.
- **Fix owner**: the AICore-linked CV_db target puts `$ORIGIN` first in its
  build/install runtime search. Keep the existing wheel assembly and global
  installation scripts. No Qt source or platform shim is needed.
- **Verification**: the actual Qt5 CPU/Vulkan wheel passes import, cold ALIKED,
  four warm CPU examples and dependency inspection with the original build
  directory unavailable. Its standalone Vulkan example also uses the installed
  backend. Evidence is in
  `build_aicore_wheel_cpu/Testing/integration-audit/installed-wheel/`.
  Native Qt6 CV_db/wheel and other-platform loader acceptance remain open;
  Qt6 asset-service tests do not establish that wheel boundary.

### Pose annotations differ from the pinned source (2026-12-03)

- **Symptom**: typed pose coordinates agree with the source, but saved UI
  annotations include different visible points or retain fractional positions.
- **Essence**: the plugin owns the visibility and shape conversion decisions.
  The pinned source uses visibility 0.25, integer coordinates and points inside
  the detection box; a different plugin filter changes the saved annotation
  even when inference is correct.
- **Fix owner**: `AnnotationWorker` applies those source decisions while
  consuming the existing public typed pose result. The existing real Run /
  Preserve fixture covers both YOLO11s and YOLO26s.
- **Verification**: Qt5 and Qt6 each pass eighteen owning registrations 3x,
  with zero skips. Four saved F32 outputs match source labels, grouping and
  50/49 visible points. Maximum coordinate error is 0.0001220703125 px.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/`
  `yolo11s-pose-v273-registration/ui-source-keypoints.json` and
  `yolo11s-pose-v276-build/`. Quantized numeric and GPU acceptance are separate.

### Qt6 pose regression skips a previously supported model (2026-12-03)

- **Symptom**: seventeen Qt6 tests pass, while the old YOLO26 pose Run fixture
  exits with skip code 77 after adding the YOLO11 pose case.
- **Essence**: the isolated Qt6 asset root lacks the exact old F32 model;
  compiling a test or supplying only the new model does not supply its fixtures.
- **Fix owner**: the acceptance controller explicitly stages and hashes the
  canonical YOLO26 F32 model in the isolated asset root. No test assertion or
  application fallback changes.
- **Verification**: the original failed receipt remains under
  `yolo11s-pose-v274-build/`; `yolo11s-pose-v276-build/` passes all eighteen
  registrations 3x on each Qt major without skips.

### Source classifier Run hangs on both Qt majors (2026-12-04)

- **Symptom**: the new classifier Run fixture times out on Qt5 and Qt6; the
  native probe reports an attention-configuration mismatch before inference.
- **Essence**: the offline converter wrote `yolo.nl=0`, so the existing loader
  rejects the model. The probe checked allocation without checking readiness.
  The UI reaches its ordinary load-error path; this is independent of Qt major.
- **Fix owner**: the existing source converter uses the established classifier
  metadata `nl=1`; the probe checks the public readiness API before inspecting
  a loaded context. Original invalid models and failed gates remain retained.
- **Verification**: pending the regenerated models' dual-Qt and source gates
  under `yolo11s-cls-v298-diagnosis/` and the subsequent owning build.

- **Subsequent verification (v299/v302)**: the corrected classifier passes all
  22 registrations 3x on Qt5 and Qt6 without skips. Actual saved JSON contains
  the exact 1000 source flags and retains manual shapes and metadata. Full
  source acceptance remains separate; v305 exposes a missing fixture and
  v308 registers its independently pinned shared asset before rerunning.

### World source checkpoint rejects an empty prompt on both Qt majors (2026-12-04)

- **Symptom**: a World v2 checkpoint with a valid embedded vocabulary cannot run
  without a text prompt and unnecessarily requests a separate text encoder.
- **Essence**: the UI and worker apply the custom-class requirement to the
  checkpoint-vocabulary path. The loaded model already owns the class vectors.
- **Fix owner**: AnnotationWindow permits the empty World prompt and requests
  text weights only for explicit classes; AnnotationWorker calls the existing
  typed detect-image API for the embedded vocabulary. Explicit class inference
  retains the established public API and text-encoder ownership.
- **Verification**: `yolow-v318-build/` passes thirty registrations 3x on each
  Qt major, including the four source vocabulary flows and existing custom
  World plus RAM flow. Eight real saved F32 sidecars match source outputs with
  maximum coordinate error 0.000125885009765625 px. Quantized and GPU numeric
  qualification remains separate under `yolow-v319-source/`.


### YOLOv9 hides NMS controls after a catalog registration (2026-12-04)

- **Symptom**: the Qt6 catalog contract rejects twelve newly added YOLOv9
  source entries; the UI hides their IoU control.
- **Essence**: the new rows copied the YOLOv10 end-to-end flag even though
  the selected YOLOv9/GELAN output requires NMS. The runtime graph metadata
  and the catalog describe different heads; this is independent of Qt major.
- **Fix owner**: the existing task catalog sets end2end to zero for all
  twelve entries. Existing assertions and the native head remain unchanged.
- **Verification**: retain the failed v354 evidence. The corrected 47-case
  Qt5/Qt6 gate is v364; full source acceptance is separately owned by v365.
  v364 completes all 47 cases three times on each Qt major, with no failures
  or skips. Eight saved source sidecars pass; both published catalogs retain
  the same 691 entries. The v365 source freeze recovers the exact compiled
  sample catalog from the hash-verified Qt6 mirror after an unrelated SDK
  example changes in the live workspace; the SDK update is preserved.

### DeepLSD color image conversion differs between Qt majors (2026-12-04)

- **Symptom**: the installed Python example rejects RGB images; accepting an
  RGB888 view then produces different distance/angle fields from the plugin's
  grayscale input on Qt6.
- **Essence**: the facade only accepted grayscale, while the registered sample
  decodes as color. Qt6's RGB888 grayscale kernel also rounds differently from
  the RGB32 conversion used by the decoded plugin image.
- **Fix owner**: the public DeepLSD image-view entry point reuses native view
  validation and packed RGB conversion, then converts through RGB32 to
  Grayscale8. The existing grayscale inference API and plugin remain unchanged.
- **Verification**: the real model probe checks bit-exact distance/angle fields
  and cleared outputs after an invalid stride. Qt5 contract/model CTests and
  isolated Qt6 CPU/Vulkan model CTests pass. Evidence is retained in
  `build_aicore_wheel_cpu/Testing/integration-audit/no-new-dependencies/`.

### Copied private headers leave mixed object layouts (2026-12-04)

- **Symptom**: the YOLOv5 Qt6 gate crashes in existing inference scenarios
  with invalid frees and missing ggml context storage; Qt5 initially lists
  52 cases despite five newly registered CMake tests.
- **Essence**: reviewed proposals were applied with `copy2`, preserving older
  timestamps. Some objects used the extended private model structure while
  other objects retained its previous layout. Generated CTest files also
  retained the earlier registration set. Matching source bytes alone did
  not prove that every dependent object had been rebuilt.
- **Fix owner**: proposal application uses `copyfile`; mirrored build inputs
  refresh dependency timestamps, and owning build controllers explicitly
  configure before compiling. All YOLO translation units are rebuilt before
  freezing the runtime and its compiled-source snapshot.
- **Verification**: preserve the failed v407 Qt6 runtime and receipts. The
  corrected Qt5 v407 and Qt6 v412 controllers each require 57 cases three
  times, loader checks and source sample checks. Subsequent v414 controllers
  retain the same dependency and configuration rules for 63 cases. Numeric
  source and backend checks remain independent mandatory gates.


### DAMO filtering and result caps differ from the source (2026-12-04)

- **Symptom**: newly migrated DAMO models lose selected classes and omit
  low-confidence detections in the annotation workflow.
- **Essence**: the source filters classes before class-agnostic NMS and does
  not impose the inherited 300-box cap. Source low-threshold scenes retain
  493-588 boxes; the mismatch is independent of Qt major.
- **Fix owner**: the existing D-FINE context owns class selection, clearing
  and source NMS semantics. The existing worker forwards the class selection
  and requests uncapped results for this workflow.
- **Verification**: v477 freezes the compiled owners and completes 81 cases
  three times on both Qt majors, plus loader and public-sample audits.
  v484 separately passes all 63 CPU numeric rows; Vulkan/CUDA acceptance
  continues in the serialized v483 queue. No numeric threshold is changed.

### RT-DETR catalog assertions crossed task ownership (2026-12-04)

- Symptom: the v504 Qt6 CatalogMirror check expects 355 entries but the
  public YOLO catalog reports 353; the two new RT-DETR UI cases pass.
- Essence: RT-DETR L/X belong to the D-FINE catalog. qYOLO mirrors the
  independent YOLO catalog, so adding D-FINE rows to its count assertions
  mixes owners without changing the consumer's actual data source.
- Fix: remove the unrelated count increases from the existing qYOLO test;
  retain the RT-DETR registrations and all source numeric/UI checks. v514
  rebuilds frozen binaries for the complete repeated dual-Qt gate. The
  v504 failure is retained and is not superseded until both majors pass.

### Standalone installed-wheel probe cannot decode an image (2026-12-04)

- **Symptom**: the external ALIKED probe links the installed wheel's Qt5
  runtime but QImage cannot decode its verified JPEG fixture.
- **Essence**: that Qt runtime's compiled plugin prefix points outside the
  relocated installation. The standalone test process did not configure the
  wheel's installed image-format plugin directory; Python package initialization
  already owns that setup for normal wheel users.
- **Fix owner**: the external probe fixture sets `QT_PLUGIN_PATH` to the
  installed wheel's `lib` directory. No production decoder or Qt API changes
  are required. The same fixture passes the CPU and Vulkan probe checks; an
  isolated Qt6 CPU probe also passes. Its CPU-only runtime cannot accept Vulkan.

## In-flight tagger-change test instead changes model preparation

- **Symptom**: the Qt6 tagged run-path regression fails its stale-result
  assertion after downloading an already correct CLIP GGUF into a fresh cache.
- **Essence**: hardlinked model bytes have no integrity ledger. The shared
  cheap-check preparation path correctly starts verification/download, while
  the test's timer changes the generation before inference starts. Preparation
  then correctly declines to restart an obsolete generation. The test never
  exercised the in-flight inference transition its assertion describes.
- **Fix owner**: qAnyLabeling's tagged run-path fixture deeply verifies each
  pinned GGUF through ecvAssetIntegrity before triggering inference and its
  generation-change timer. Product download and generation behavior, and all
  existing stale-result/save/undo assertions, remain unchanged.
- **Verification**: v645 passes three Qt6 runs with independent initially
  ledger-free caches and records all model digests and unchanged runtime
  identities. Qt5 and the complete repeated dual-Qt matrix remain pending.

## YOLO segmentation class selection does not reach inference

- **Symptom**: real Qt5 and Qt6 segmentation run paths retain every class
  after the class-selection dialog accepts `person` (v692).
- **Essence**: the window, worker and C API each restricted filtering to older
  detection paths. Showing the button alone left a second filename-based
  request filter that silently dropped the accepted selection.
- **Fix owner**: the existing window exposes closed-set detection/segmentation
  controls and forwards the selection when that control is available. The
  existing worker and C API pass it to the segmentation postprocessor. No new
  inference path or Qt-version shim is needed.
- **Verification**: the original-model F32 person-filter probe passes with
  exact masks and polygons; focused contracts pass both Qt majors. v693 passes
  eight real-window scenes three times on each Qt major, with no skips and
  unchanged frozen payloads. The original v692 failures remain preserved.


## Deferred model catalogs are empty during real-window tests (2026-12-04)

- **Symptom**: Qt5 v714 fails family selection with zero model choices; the
  earlier single `processEvents()` call had not delivered the existing deferred
  catalog callback. Candidate preloads also reached the X server launcher.
- **Essence**: one event-loop pass does not establish asynchronous readiness.
  The test selected a model before its owning window populated the catalog.
- **Fix owner**: the existing run-path test waits for populated model and device
  combos before selecting. Product initialization remains owned by the window.
  The regression launcher applies candidate loader variables after `xvfb-run`,
  so the X server and its teardown keep their own runtime.
- **Verification**: v723 Qt6 classifier plus both RiO scenes pass three complete
  repeats, without skips; frozen runtime and asset hashes remain unchanged.
  v721 Qt5's full 96-scene rerun remains active. The original v714 failures and
  v721 Qt6 selection-setup failure remain preserved.

## Facet scene tests abort on displayless Linux CI

- **Symptom** — `facet_scene_perf` aborts with
  `QWidget: Must construct a QApplication before a QWidget` on Jammy CPU,
  Noble CPU, and Noble CUDA.
- **Essence** — The test entry point ran GoogleTest before constructing
  `QApplication` when `DISPLAY` was absent. The scene-style and name-traversal
  tests still run in this mode, and the scene-style fixture creates a widget.
- **Fix** — Create a stack `QApplication` whenever the suite is enabled.
  On displayless Linux, default to the offscreen platform when the caller
  has not selected a platform. Keep the existing per-test Xvfb guards for GL.
- **Verification** — Both displayless cases pass on Qt 5.15.2 / VTK 9.3.1
  and Qt 6.4.2 / VTK 9.4.2. All nine cases pass three times on each build
  under Xvfb with the xcb platform.

## Windows Qt deployment fails after linking the app

- **Symptom** — The Release post-build step rejects the deployment options
  `--no-angle` and `--concurrent`, or the plugin deployment command consumes
  a DLL path as its `--dir` argument.
- **Essence** — The Qt deployment CLI varies with the Qt version. Conda also
  installs the Qt query tools separately from the deployment executable.
  The plugin commands used the staged executable variable before it was set.
- **Fix** — Use the Qt installation's `qmake` or `qtpaths` as appropriate. Pass
  the staging directory and scan the executable and plugin DLLs in one
  `windeployqt` invocation.
- **Verification** — The generated commands passed with Qt 5.15, 6.8, and
  6.12 layouts and both Ninja generators. The conda-forge Qt 6.12 deployment
  executable under Wine copied a Qt DLL needed only by the input plugin.

## Linux wheels cannot find bundled libraries on a clean runtime

- **Symptom** — Import reports missing `libQt6Gui.so.6` or
  `libCV_IO_LIB.so` even though the wheel contains them.
- **Essence** — Linux wheel staging copied ELF objects with build-host
  search paths. Updating `LD_LIBRARY_PATH` during Python import does not
  change the dynamic loader's search path for that process. Preloads also
  cannot guarantee resolution for each library's indirect dependencies.
- **Fix** — Give each staged wheel library and plugin a loader-relative
  RUNPATH to the wheel's `lib/` directory. Stage TBB and the LLVM C++
  runtime once in that directory, including the explicit unwinder preload.
- **Verification** — Replayed relocation on the CI artifacts in clean
  Ubuntu 22.04 (Qt5), 24.04 (Qt6), and 26.04 (Qt6) containers. The CPU
  and CUDA-fallback cases reach OpenGL on Xvfb and load the wheel's Qt
  libraries without an externally configured library path.

## macOS headless CLI starts with the GUI platform plugin

- **Symptom** — The installed app defaults `-SILENT` to Cocoa when the caller
  leaves `QT_QPA_PLATFORM` unset.
- **Essence** — When `QT_QPA_PLATFORM` is unset, macOS `-SILENT` startup
  queried `applicationDirPath()` before constructing `QApplication`. Qt
  returned an empty path. The deployer also omitted the offscreen plugin,
  leaving Cocoa as the default in the installed app.
- **Fix** — Bundle the offscreen plugin alongside Cocoa and let Qt try the
  platform list during startup. Terminate the CLI process tree when a
  contract test times out.
- **Verification** — The deployer regression test confirms both required
  plugins are staged. Qt 5.15.2 and 6.4.2 probes reproduce the empty early
  path and verify platform priority, fallback, and explicit overrides.
  The macOS installed binding-contract job covers native startup.


## Embedded Python on macOS retains Conda library paths

- **Symptom** — The bundled ncurses libraries refer to `libtinfo.6.dylib` and
  `libtinfow.6.dylib` under the runner's Conda prefix. Both files are absent
  from the installer payload, leaving `readline` and `curses` with unresolved
  dependencies on a clean macOS host.
- **Essence** — The app bundler compared the full Mach-O load path with the
  configured library directory. That comparison dropped the dependency from
  both app and embedded Python collection passes.
- **Fix** — Follow absolute load paths inside the configured library directory,
  copy the referenced libraries into `Contents/Frameworks`, and rewrite the
  load paths relative to the bundled binaries before signing the app.
- **Verification** — Repacked the PR's arm64 installer payload on Linux with
  Apple cctools' Mach-O editor. The embedded standard-library closure grew
  from 93 to 95 images and its unresolved load commands dropped from two to
  zero. Native process startup still requires the macOS runner.


## macOS installed plugin loading hangs in an SDL dialog

- **Symptom** — The installed headless app times out loading plugins. The
  [runner's native sample](https://github.com/Asher-1/ACloudViewer/actions/runs/47286725823/job/144942996932)
  shows `libSDL2-2.0.0.dylib` opening a modal `NSAlert` during `dlopen`.
- **Essence** — FFmpeg pulls in `sdl2-compat`, which looks for
  [`@loader_path/libSDL3.dylib`](https://github.com/libsdl-org/sdl2-compat/blob/release-2.32.56/src/sdl2_compat.c#L345-L391)
  during initialization. The runtime dependency has no Mach-O load command,
  so the installer omitted it.
- **Fix** — Collect SDL3 from the same dependency prefix when the SDL2
  binary contains the runtime load path. Copy it under the filename that
  `sdl2-compat` opens and fail packaging if its provider is missing.
- **Verification** — Replayed packaging against the arm64 installer payload
  and the Conda SDL3 build used by CI. The resulting `libSDL3.dylib` sits
  beside SDL2 and links only to system libraries.


## macOS installed binding tests expect the Linux locale name

- **Symptom** — A binding script running from a Unicode path succeeds, but
  its locale assertion rejects the observed `LC_CTYPE=UTF-8` on macOS.
  [Runner log](https://github.com/Asher-1/ACloudViewer/actions/runs/47322790689/job/145068642393)
- **Essence** — Qt's
  [Darwin locale initialization](https://github.com/qt/qtbase/blob/v6.9.3/src/corelib/kernel/qcoreapplication.cpp#L530-L574)
  uses `UTF-8` for the neutral UTF-8 character type when starting in the C
  locale. The assertion expected the Linux spelling `C.UTF-8`.
- **Fix** — Assert the platform's neutral locale name and keep the C locale
  input, UTF-8 filesystem encoding, and real Unicode path checks.

## Building the AICore asset ledger with Qt 5.12 fails on QDateTime

- **Symptom** — The focal App and wheel builds fail when the ledger reads
  `QFileInfo::lastModified().toMSecsSinceEpoch()`.
  [Runner log](https://github.com/Asher-1/ACloudViewer/actions/runs/47390319577/job/145241665394)
- **Essence** — Qt 5.12's headers forward-declare the `QDateTime` return
  type. Calling its members requires the full definition.
- **Fix** — Include `QDateTime` in the asset ledger implementation.

## qMapAnything scene ZIP dimensions fail to compile with Qt 6

- **Symptom** — Apple Clang rejects four point-chunk array dimensions when
  building the macOS App.
  [Runner log](https://github.com/Asher-1/ACloudViewer/actions/runs/47417722059/job/145337775639)
- **Essence** — Qt 6 returns `qsizetype` from `QByteArray::size()`. The
  scene exporter used an initializer list of `int` for array dimensions.
- **Fix** — Use 64-bit dimensions in the scene exporter and write them as
  JSON numbers, matching its offset and byte-count fields. The viewer
  budget and ZIP32 format keep all dimensions exactly representable.
- **Verification** — An archive with unaligned color, motion, and track
  arrays also exposed offsets recorded before padding. The shared writer
  now returns the aligned start used by both points and tracks. The Qt
  5.15.2 helper suite and the Qt 6.4.2 scene tests pass, and both majors
  write matching array metadata and payloads.

## qMapAnything worker uses a QVector constructor newer than Qt 5.12

- **Symptom** — focal App builds reject the seven conversions of Pi4
  tracking and dense-frame results to `QVector<float>`.
  [Runner log](https://github.com/Asher-1/ACloudViewer/actions/runs/47417722017/job/145337827602)
- **Essence** — The iterator-range constructor was introduced in Qt 5.15.
- **Fix** — Use the common Qt compatibility layer to select the native
  range constructor or the older `fromStdVector` conversion.

## Destroying a busy model downloader can call into a deleted dialog

- **Symptom** — qSAM3D and qTrellis crash during dialog destruction with
  a transfer still in progress.
  [Runner log](https://github.com/Asher-1/ACloudViewer/actions/runs/47417722017/job/145337827694)
- **Essence** — The child downloader's destructor emits `finished` during
  cancellation. The dialog's slot still receives it while its widgets are
  being deleted. A debugger reproduces the crash in `QLabel::setText`.
- **Fix** — Cancel and join the worker with signals blocked during
  destruction. An explicit user cancellation still emits `finished`.

## Paused libmpv seeks can return before the target frame is rendered

- **Symptom** — The preview keeps the old pixels after a paused seek.
  [Runner log](https://github.com/Asher-1/ACloudViewer/actions/runs/47417722017/job/145337827694)
- **Essence** — libmpv acknowledges the seek before rebuilding playback.
  During that interval `time-pos` can already name the target while
  software rendering still shows the previous frame. A paused preview
  issues one read and cannot rely on the playback clock for another one.
- **Fix** — Publish seek frames after libmpv reports playback restart.
  A paused seek on the reader thread waits for that rendered frame before
  the one-shot read.
