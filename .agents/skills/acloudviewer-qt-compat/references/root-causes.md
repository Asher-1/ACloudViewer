# Qt5/Qt6 Root-Cause Ledger

Each entry: **Symptom → Essence → Fix (owner) → Verification**. Append new entries here.

**Admission**: append an entry only when the root cause is one of these five classes —
(1) behavior that differs across Qt majors, (2) GL symbol linkage, (3) rpath propagation,
(4) platform-conditional paths, (5) a `core/include/QtCompat.h` shim. Everything else
(generic C++/MSVC/Windows-SDK issues, model-catalog and inference-logic bugs, test-harness
and CI plumbing, VTK rendering ownership that is version-independent) does not belong in
this ledger; fix it at its owner and record it with the owning subsystem instead.

**Numbering**: top-level entries are numbered and the numbers are stable — never renumber
an existing entry, and never reuse a retired number. Append at the next free number;
a same-cause follow-up stays a `###` sub-entry under its parent.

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

### macOS CLI must retain the native GL platform

- **Symptom**: the installed DMG passes all 50 Python binding contracts, but
  the subsequent PCV headless test fails with
  `This plugin does not support createPlatformOpenGLContext!`.
- **Essence**: making macOS `-SILENT` prefer the offscreen QPA globally also
  redirects GL commands away from Cocoa. A `QOffscreenSurface` still requires
  a GL-capable platform; it does not require the offscreen QPA.
- **Fix**: prefer Cocoa before offscreen/minimal when the caller has not set
  `QT_QPA_PLATFORM`. The Python binding contracts explicitly request the
  bundled offscreen QPA. Keep PCV enabled and retain its exit-code and
  output-file assertions.
- **Verification**: the original failure is recorded in macOS Agent
  Integration job `145852702587`. Linux Qt 5.15.2 and 6.10.2 probes confirm
  that a native QPA creates the PCV-style GL context and offscreen surface;
  the existing Linux PCV headless test passes three times. Native Cocoa
  startup and installed-DMG acceptance remain the exact-head macOS CI gate.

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
- **Follow-up (2026-12-05)**: the newly added YOLOv6 Face repeat-run assertion
  reintroduced this comparison in `runYoloFace`. Both
  [cpu-resolute](https://github.com/Asher-1/ACloudViewer/actions/runs/47530259300/job/145706588785)
  and [cuda-resolute](https://github.com/Asher-1/ACloudViewer/actions/runs/47530259352/job/145706538608),
  plus [macOS](https://github.com/Asher-1/ACloudViewer/actions/runs/47530259380/job/145705762585),
  failed compiling it. Apply the same `.toArray()` conversion, retaining the
  complete sidecar equality assertion. The original full translation unit
  reproduces the ambiguity in Ubuntu 26.04 / Qt 6.10.2; the repaired unit passes
  syntax compilation on Qt 5.12.8, 5.15.2, 6.4.2 and 6.10.2. A focused JSON
  round-trip executable verifies equality and rejects changed shapes on Qt
  5.12.8, 5.15.2 and 6.10.2. Full native plugin CI remains a separate gate.
- **Follow-up (2026-12-14)**: the InternImage repeat-run assertion reintroduced
  the proxy/array comparison; macOS and Windows CI at `ce6a9909291a84477d550fc5fa2c2b3e1bed00b5`
  fail at `test_run_path.cpp:3723`. Compare `.value("flags")` / `.value("shapes")`
  with explicit `QJsonValue(flags)` / `QJsonValue(shapes)` to retain type-and-value
  equality without proxy conversions. Six strict runtime comparisons pass Qt
  5.15.2 and Qt 6.9.2; syntax/header probes also pass Qt 6.2.4 and 6.12.1.
  Full Qt6 application and target-platform builds remain separate verification.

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

## 21. Timeline drag test driven by pixel percentages lands on a half-frame

- **Symptom**: `test_qanylabeling_video_ui`
  `LabelTimelineExportsSplitHistoryAndDropRoundTrip` fails on Qt 6.4.2 with
  "exported frame range is incorrect" (segment `[1600, 2000)` instead of
  `[1400, 1800)`), then hangs in the dirty-dialog teardown. Green on Qt 5.15.2.
  Never seen in Linux CI: the `test-ci` label set excludes qAnyLabeling tests;
  only the Windows unified headless gate runs them.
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

## 36. VTK packaging and Qt6 compiler failures (2026-12-01)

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

## 37. D-FINE graph lowering collides with Qt keyword macros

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

## 38. Point-cloud Qt6 container sizes and transactional GL preparation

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

## 39. MSVC template-base exports and Qt6 camera row counts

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

## 40. macOS conda runtime baseline and duplicate wheel rpaths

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

## 41. GUI Plugin API dependency exposed by a minimal Qt6 build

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

## 42. CI: VTK smart-pointer completeness, CUDA export boundary and image codecs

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

## 43. Qt6 workspace tests lose their virtual display wrapper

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

## 44. A focused filename edit prevents automated file selection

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

## 45. Windows FAR loses its empty expansion after QtCompat removes far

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

## 46. qLASIO disables std::byte required by Qt 6 on Windows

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

## 47. Qt5 workspace assertions ran without a valid GL context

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

## 48. Installed Python wheel preloads a build-tree AICore (2026-12-03)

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

## 49. DeepLSD color image conversion differs between Qt majors (2026-12-04)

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

## 50. QStringList brace assignment is ambiguous on Qt5 (2026-12-05)

- **Symptom**: the real qAnyLabeling inference-test target fails to compile
  on Qt5 at the detector class-filter assignment.
- **Essence**: assigning a brace list directly to an existing `QStringList`
  leaves multiple Qt5 assignment overloads viable. The same minimal expression
  compiles on Qt6; this is a Qt-major overload difference.
- **Fix owner**: explicitly construct the `QStringList` value at the existing
  test assignment. No Qt-version branch or change to inference assertions.
- **Verification**: sequential one-thread syntax probes reproduce the original
  failure on Qt5 and success on Qt6; explicit construction passes both.
  Evidence: `build_app/Testing/parity-continuation/model-port-inspection/qt5-list-v855-fix/syntax-receipt.json`.
  Full target builds and the real CSL worker/source gate remain queued; the
  syntax result does not establish complete Qt or model acceptance.

## 51. QtPdf page-size API renamed between Qt5 and Qt6 (2026-12-06)

- **Symptom**: using the official Qt6 `QPdfDocument::pagePointSize()` call
  directly does not compile with the Qt5 PDF interface.
- **Essence**: Qt5 names the point-size query `pageSize(int)`; Qt6 names it
  `pagePointSize(int)`. QtPdf is optional and must not become a dependency of
  every consumer of the shared compatibility header.
- **Fix owner**: `QtCompat.h` feature 31 uses a dependent template to select
  the method without including or linking QtPdf. qAnyLabeling discovers and
  links the optional component from its selected Qt prefix.
- **Verification**: the current PDF document implementation passes syntax
  checking against the official Qt 5.15.2 PDF headers and the installed Qt5
  Core/Gui/Widgets headers. Qt5 plugin build and six focused CTests pass without
  QtPdf; isolated current-source Qt6.4.2 PDF/UI CTest passes with QtPdf. The
  actual plugin CMake configures with the expected definitions and links on
  both majors. A Qt5 PDF runtime, complete Qt6 plugin build, and native
  Windows/macOS execution remain unverified. Evidence:
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-08/`.

## 52. Qt5 FreeType line metrics shift annotation attributes (2026-12-07)

- **Symptom**: nine official canvas comparisons fail on Qt5, including small
  and large attribute fonts, while the current Qt6 probe passes all 50 cases.
  Matching the Arial file, DPI and fontconfig hinting rules does not fix Qt5.
- **Essence**: Qt5 FreeType rounds face ascent/descent before layout; Qt6
  `QFontEngine::initializeHeightMetrics()` derives scalable-font heights from
  OpenType OS/2 or hhea design metrics. Using native Qt5 line heights changes
  attribute-box bounds and text baselines even with identical glyph rendering.
- **Fix owner**: `QtCompat.h` feature 32 reproduces the Qt6 vertical design
  metrics on Qt5, retaining native metrics for bitmap or invalid fonts. The
  existing annotation-attribute painter consumes that result; glyph widths
  and rendering thresholds are unchanged. Qt6 keeps native `QFontMetrics`.
- **Verification**: both current actual qAnyLabeling plugin targets build.
  Both Qt5.15.2 and Qt6.4.2 official canvas comparisons pass 50/50, including
  6–48 pt attributes. All 39 selected current CTests pass three repetitions on
  each major, with capability checks enabled. The prior failing same-font
  experiments and Qt source provenance remain beside the final reports in
  `build_app/Testing/qany-upstream-alignment-20261206/continuation-09/`.
  Native Windows/macOS and a complete fresh Qt6 application remain unverified.

## 53. Recursive wheel collection mixes Qt minor versions (2026-12-07)

- **Symptom**: the CPU wheel builds but import first reports missing `Qt_5.15`,
  then undefined `QWidget::screen()`. Installed Qt libraries include system
  Qt 5.12 despite linking the extension against Qt 5.15.
- **Essence**: recursively running `ldd` on each child changes the root ELF
  resolution context. Running it on relocated Qt plugins also changes their
  `$ORIGIN`; both paths can select old system Qt and overwrite correct files.
- **Fix owner**: the existing Linux collector copies the root `ldd` closure,
  resolving only missing extra-path dependencies separately. It gives the
  selected staged runtime precedence on subsequent passes. The existing wheel
  packager resolves Qt plugins from their original folders. CPU binding import
  propagates its original loader error instead of continuing to a `NameError`.
- **Verification**: compiled ELF negative control fails with the old collector;
  both root-context and transitive-origin cases pass with the correction.
  Canonically rebuilt/installed CPU r64 and repackaged CUDA r67/r68 import
  without `LD_LIBRARY_PATH`, pass three flags/import-error tests, dependency
  closure and real ReID tests on CPU/Vulkan. The CUDA distribution reuses its
  matching compiled extensions; it is not a fresh CUDA compilation. Focused
  Qt5/Qt6 crop checks pass; full native Qt6 application acceptance remains
  separate. Evidence:
  `build_aicore_wheel_cpu/Testing/open3d-api-ci-r21/pack-origin-r53/receipt.json`
  and `current-cpu-r64/receipt.json`, `current-gates-r66/receipt.json`,
  `current-cuda-r68/receipt.json`.

## 54. Qt 6.10 QObject::findChild static_assert rejects QObject subclasses without Q_OBJECT (2026-12-15)

- **Symptom**: the Qt 6.10.2 build of `test_qanylabeling_pointcloud_ui` fails
  at `window.findChild<PointCloudView*>()` with `static assertion failed: No
  Q_OBJECT in the class passed to QObject::findChild`; the same source builds
  on Qt 5.14.2 and Qt 6.4.2.
- **Essence**: `PointCloudView` inherits `QOpenGLWidget` without declaring
  `Q_OBJECT` (it exposes no signals/slots). Qt 6.10 added the
  `HasQ_OBJECT_Macro` static assertion to `QObject::findChild`, while Qt 5 and
  Qt 6.4 resolved the inherited `staticMetaObject`.
- **Fix owner**: `plugins/core/Standard/qAnyLabeling/tests/test_pointcloud_ui.cpp`
  looks up the uniquely named `PointCloudMainView` through its
  `QOpenGLWidget` base (`findPointCloudView`) and casts to `PointCloudView` at
  the call sites; no production class or Qt-version branch is added.
- **Verification**: Qt 6.10.2 (`build_app_qt610`), Qt 6.4.2 (`build_app_qt64`)
  and Qt 5.14.2 (`build_app`) build `test_qanylabeling_pointcloud_ui` and
  `test_qanylabeling_pointcloud_ui` passes 158/158 under `xvfb-run -a` with
  `CLOUDVIEWER_TEST_RUN_HEAVY=1` on all three trees.

## 55. Qt 6.10 ExtendedSelection Shift-click toggles the range instead of extending it (2026-12-15)

- **Symptom**: `PointCloudControlsTest.ModifierMultiselectionAndLastCtrlDeselection`
  fails deterministically on Qt 6.10.2: after plain-click row 0, Ctrl-click
  row 1 and Shift-click row 2, row 1 is deselected and row 2 is selected;
  Qt 5.14.2 and Qt 6.4.2 keep rows 1 and 2 selected.
- **Essence**: Qt 6.10's `QAbstractItemView` ExtendedSelection Shift-click
  applies a toggle to the current..clicked range, removing already-selected
  rows inside that range, instead of the additive range selection shipped in
  Qt 5 and Qt 6.4 (a minimal `QListWidget` reproduces the difference).
- **Fix owner**: `plugins/core/Standard/qAnyLabeling/src/PointCloudControls.cpp`
  (`PointCloudListWidget::mousePressEvent`) handles plain Shift-click
  explicitly with `QItemSelectionModel::Select | Rows` over the
  current..clicked range before delegating to `QListWidget`; behavior is
  identical on every Qt version (no `QT_VERSION` branch).
- **Verification**: the focused test passes on Qt 5.14.2, Qt 6.4.2 and
  Qt 6.10.2, and the full `test_qanylabeling_pointcloud_ui` suite passes
  158/158 on all three builds under `xvfb-run -a` with
  `CLOUDVIEWER_TEST_RUN_HEAVY=1`.
