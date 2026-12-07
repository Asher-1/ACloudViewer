ACloudViewer Version History
============================

v3.9.5-Beta (Asher) - 08/04/2026
--------------------------------
- Rename qMapAnything to qMultiViewRecon (plugin, AICore task, C ABI, assets):
    - Plugin `qMultiViewRecon` (was `qMapAnything`), CMake option
      `PLUGIN_STANDARD_QMULTIVIEWRECON`, target `QMULTIVIEWRECON_PLUGIN`,
      class prefix `MultiViewRecon*`, headless keyword
      `-MULTI_VIEW_RECONSTRUCT`, JSON-RPC method `multiviewrecon.reconstruct`.
    - AICore task `core/AICore/src/tasks/multi_view_recon/` and public header
      `aicore/multi_view_recon_capi.h`.
    - BREAKING C ABI: `aicore_map_anything_*` is removed; the symbols are
      `aicore_multi_view_recon_*` and
      `aicore_multi_view_recon_abi_version()` returns 2. Python
      `MapAnythingSession` is now `MultiViewReconSession`.
    - Models: Hugging Face repository `Asher-1/multi_view_recon`, renamed from
      `Asher-1/map_anything_vggt`. Every catalog row also publishes its
      pre-rename URL as a download mirror because Hugging Face redirects a
      renamed repository (verified 2026-12-07: the pre-rename repository
      answers `307` onto the canonical one and the pinned file answers `200`),
      so a rename window never blocks a fetch while the pinned digest still
      gates the final bytes. An existing `map_anything_models` cache keeps
      resolving through the renamed-cache fallback, so the rename never forces
      a re-download. Stale `MapAnything_*` DB entities are still recognized by
      result cleanup.
    - Test data: the GitHub release tag is `multi_view_recon_test_data` (the
      same 13 scene zips, same names and digests). GitHub does NOT redirect a
      renamed tag — both pre-rename tags answer `404` — so, unlike the
      Hugging Face model rows, no mirror URL is published for it; the release
      rename and the repository rows were verified together.
    - The ggml patch owner directory is now `multi_view_recon_merged/`. Its
      patch file keeps the upstream name `0001-map-anything-ggml-parity.patch`
      because the file name records where the port came from. Every `.patch`
      under the owner directory is SHA-256'd into the ExternalProject patch
      signature, so the move discards the fetched source tree and replays the
      whole chain from pristine; all six manifests (CPU, CUDA, Vulkan,
      CUDA+Vulkan, Metal, llama-root) replay clean.
    - Upstream-parity identifiers stay untouched on purpose: the
      `ggml_cuda_mapany` namespace, the `mapany_*` flash-attention and refiner
      node-name prefixes, and the `MAPANY_*` macros. They are a two-sided
      contract — the graph sets the name and the patch gates on
      `strncmp(name, "mapany_", 7)` — and they name the reference
      implementation's node vocabulary, not this plugin, so moving them means
      a synchronized CUDA + Vulkan kernel edit plus a bit-exact re-gate.
    - Second rename pass over the identifiers the first one missed:
      `ecvTestDataRepository::Dataset::MapAnything*` (13 scene enums),
      `getMapAnythingSceneImages()`, the `MapAnythingScene` /
      `kMapAnythingScenes` / `kMapAnythingTestGroupDir` /
      `kMapAnythingDownloadBase` helpers and their scene display labels are
      now `MultiViewRecon*` / `getMultiViewReconSceneImages()`; the plugin's
      own `mapAnythingPi4Examples()` and the `mapAnythingModelList` /
      `mapAnythingRefImages` / `mapAnythingPanel` Qt object names (QSS
      selector included) follow the plugin name; the DB-image staging temp
      file is `multi-view-recon-<uuid>.png`. Strings that name an EXTERNAL
      pinned asset keep their published bytes: the zip file names, the
      `mapanything-*.gguf` files and their digests, the `map_anything_ggml`
      reference token, and the legacy `MapAnything_*` /
      `map_anything_models` / `map_anything_test_data` compatibility
      fallbacks. The `mapanything` architecture key is the GGUF
      `general.architecture` value — the model family name — and is unchanged.
    - Fix: `cloudViewer.aicore` example selection still matched the removed
      `MapAnythingSession`, so `MultiViewReconSession` recipes fell through to
      the strict input-count check and rejected a custom `input_paths` list
      whose length differs from the recipe's declared inputs.
    - Rebase onto `43b3bb652f` resolved four conflicts by taking the union of
      upstream's additions and the rename (AICore tests CMakeLists, the pi4
      capi-load probe, the pybind module and the Python examples README), and
      fixed the residues that merge exposed: `test_querysplat_lpips` still
      called `map_anything::init_backend`, and the `multi_view_recon` sample
      catalog entry still pointed `default_model` at the old
      `map_anything_models` cache directory.
    - Upstream parity: `multi_view_recon-upstream-frames` is bit-exact
      (`max_diff 0.0`) on CUDA; `frames-pi4` passes on CPU (0.222) and on CUDA
      (q8_0 0.597, f16 0.550); `frames-pi4-tracking` passes on CPU (0.668) and
      on CUDA through its authoritative gate
      (`tests/check_pi4_tracking_upstream.py` on the kart fixture the bounds
      were calibrated on: 0.390 CUDA / 0.191 CPU, `failures` empty). The
      manifest row `multi_view_recon-upstream-frames-tracking` still reports
      1.382 on CUDA because it applies the kart 8-frame bounds to the
      sacre_coeur 3-view pair — a fixture/calibration mismatch, not a head
      defect. `is_island_weight` was aligned to upstream's exact list
      (371 staged island weights, was 373). See the plugin README.
    - The `images` upstream-parity gate had thresholds but no driver: nothing in
      the repository could execute it. Both halves exist now —
      `tests/test_multi_view_recon_upstream_images.cpp` (borrowed
      `aicore_image_view` values through `aicore_multi_view_recon_run_images`,
      the typed hot path) and
      `run_multi_view_recon_upstream_parity.py --input-mode images`, which hands
      `vggt-cli --images` the candidate's own effective patch-floored image size
      and accepts only the calibrated (`vggt-omega-1b-512-q8_0`, `cuda`) row.
      Measured on CUDA: a 512x512 lossless PNG pair is **bit-identical**
      (`max_abs 0` on pose / depth / depth_conf), while the ETH3D courtyard pair
      at native 6205x4135 lands 2.4x / 3.2x / 2.6x over the profile because that
      profile bounds the stb-vs-Catmull-Rom resampler disagreement and the
      disagreement grows with the downscale ratio. The bounds are deliberately
      not widened.
- Fix: the CUDA/Vulkan tier of qMultiViewRecon was silently disabled.
  `aicore::runtime::canonical_device_id` normalizes the backend lease identity
  to a lowercase family id (`cuda` / `vulkan` / `cpu`), but 17 gates in
  `multi_view_recon_graph.cpp` still matched `be.name.rfind("CUDA", 0)` /
  `rfind("Vulkan", 0)` and therefore matched nothing. On CUDA this turned off
  the pi4 F16 activation islands (upstream lev8 `dec16` / lev9 `ph16` /
  `enc16` and the lev22 load-time F16 weight staging), the device refiner
  index build, the fused pool / submconv kernels and the quantized dequant
  staging. Every gate now goes through `ggml_common::to_lower(be.name)`,
  matching the 20 sites that were already correct. `frames` stays bit-exact
  and the CPU rows are unchanged.
- `validate_all.py` can now actually produce a verdict for `multi_view_recon`.
  Two pre-existing properties kept the task from ever running: every scenario was
  `for_each_model`, so `minimal_tier_narrow` had no default-tier candidate and the
  task collapsed to zero scenarios (`selected validation scope expanded to zero
  scenarios` under `--tasks`); and for a selected task the model-cache preflight
  narrows only through that task's declared `light_globs`, so a default-tier run
  would otherwise verify the whole family. The new bundle row
  `multi_view_recon-upstream-frames-light` pins the task's own light checkpoint,
  carries the same structured upstream contract
  (`bound_ratio <= 1.0`, `raw_files_compared >= 3`) and declares `light_globs`,
  which takes the preflight from 25 models to 1. `validate_all.py --build
  build_app --backend cuda --tasks multi_view_recon --model-budget-mib 2048
  --reference map_anything_ggml=<checkout>` now selects, prefetches and executes
  that row. Requiring a reference in the default tier is the established pattern
  (202 of the 250 default-tier candidates already do, and `querysplat` / `sam3` /
  `florence2` / `grounding` have no other candidate). `--full --tasks
  multi_view_recon` is still refused by
  `release_manifest_accuracy_contract_failures` because the task's own probe row
  is `probe_invariant`; that preflight was not relaxed and no numeric threshold
  was invented for a structural-invariant row. The plugin README's release-matrix
  invocation, which claimed otherwise, is corrected.
- Fix: a manifest argument that addressed the renamed model cache literally
  (`{assets}/multi_view_recon_models/...`) bypassed the renamed-cache fallback
  that prefetch applies, so on a pre-rename cache the probe failed with
  `failed to open GGUF`. `resolve_token` gained `{model_asset:REL}`, which
  resolves one catalog relative path through the same
  `legacy_model_destination` fallback the prefetch destination uses; all five
  such arguments (the bundle row above plus QuerySplat's four `--encoder` rows)
  now use it, and a manifest test keeps `{assets}` from addressing a renamed
  directory again. `{assets}` stays literal on purpose: it also addresses input
  fixtures, which have no rename mapping.
  Measured: `validate_all.py --build build_app --backend cuda --tasks
  multi_view_recon --model-budget-mib 2048 --reference
  map_anything_ggml=<pristine checkout>` now reports `verdict: PASS` with
  `max_diff 0.0` / `bound_ratio 0.0` / `raw_files_compared 3` against a freshly
  built pristine `map-anything-ggml@aae92dc` (ggml `456172ec` plus the pinned
  patch, `ggml_diff_sha256 46f0572b…`). That reference build must pass
  `-DMAP_GGML_CUDA=ON`, not only `-DGGML_CUDA=ON`: without it `MAP_USE_CUDA`
  stays undefined, `vggt-cli` silently resolves `CPU`, and the gate refuses the
  row with `reference resolved backend 'CPU', requested 'CUDA0'` — the gate
  working, not a candidate defect.
- The cache migration and the renamed Hugging Face repository are now verified
  rather than asserted: `core/AICore/tests/common/test_data_root.cpp` covers
  `multi_view_recon_model_cache_dir()` against a `CLOUDVIEWER_DATA_ROOT` that
  holds only the pre-rename `map_anything_models` (legacy wins while the
  renamed directory is absent, the renamed directory wins once it exists, and
  QuerySplat's encoder follows the same owner) — 5/5 on both Qt majors; and a
  cold-cache `validate_all` run against an empty assets root downloads the
  light checkpoint from `Asher-1/multi_view_recon`, verifies the pinned
  SHA-256 and reaches `verdict: PASS` with `max_diff 0.0`. The repository
  rename has landed (the pinned revision answers `302` on the renamed
  repository and the pre-rename name now `307`-redirects onto it), so the
  plugin README's "the renamed repository does not exist yet" note is
  corrected. The catalog was re-counted against the live repository instead of
  from memory: 25 rows over 9 variants (2-3 published quantizations each), all
  25 answering `200` at the pinned revision.
- Renamed-cache fallback proven against the real ~39 GB cache rather than a
  fixture, with the network disabled. On a data root that contains only the
  pre-rename directories (`extract/map_anything_test_data` = 9.3 GB, 13 scenes;
  `extract/map_anything_models` = 30 GB) and no `multi_view_recon_*` directory
  at all, `ecvTestDataRepository` run under `QNetworkProxy::NoProxy` resolves
  13/13 scenes and 454 frames with every URL on the canonical release tag, and
  `validate_all.py --offline` reports `verified_cached 22 / downloaded 0 /
  downloaded_bytes 0`. The rename therefore costs no re-download; the one
  `download/map_anything_test_data/courtyard.zip` row that `--offline` cannot
  confirm is a QuerySplat input whose pinned bytes are a local symlink in this
  machine's cache, rejected by `verify_asset`'s no-symlink rule — the same
  result at `HEAD`, which has no test-data fallback mapping at all.
- Optional bundle-adjustment post-processing for qMultiViewRecon (off by
  default; dialog toggle "Bundle-adjust the result", headless `BA 1`, needs
  `BUILD_RECONSTRUCTION=ON`):
    - The stage reuses the repository's COLMAP adjuster
      (`colmap::CreateDefaultBundleAdjuster`, Caspar-first with a Ceres
      fallback) instead of adding an optimizer, and runs inside the shared
      Qt-free scene driver, so the GUI worker and `-MULTI_VIEW_RECONSTRUCT`
      execute the identical code.
    - Intrinsics: published (vggt-family FoV) or fitted from each view's own
      camera-frame points; a non-pinhole camera frame refuses the stage.
      Tracks: geometric depth-consistency links over a confidence-gated grid,
      or pi4's own tracking head. DUSt3R publishes no pose and fails closed.
    - Poses and points are refined; the focal is NOT refined by default
      (focal / depth coupling). The refined cameras are mapped back into the
      scene's own frame and unit with one robust Horn Sim3 and every dense
      output is re-lifted through them, so the reference anchor, the 2 cm
      conf-priority voxel and the documented output frame are unchanged.
    - Fails closed on a diverged solve (non-finite cameras, Sim3 scale outside
      [0.5, 2], or a reprojection error that did not improve) and keeps the
      model's own solution. The guards run per backend, so a refused or
      rejected Caspar solution rebuilds the problem from the model's own
      solution and retries on Ceres. RESULT_JSON gains a `ba` object.
    - New hermetic ctest `test_qmultiviewrecon_ba` (synthetic ray-cast
      pinhole scene; no model, images or GPU).
- CUDA deployment: ggml-cuda backend uses FORCE_MMQ + cudart_static on Linux
    - libAICore.so has zero dynamic dependency on libcudart.so.* / libcublas.so.*
    - GPU inference works on any host with only the NVIDIA driver (no CUDA toolkit)
    - qSIBR plugin follows the same cudart_static strategy (already established)
    - Windows: falls back to dynamic CUDA::cudart (no static cudart in MSVC CRT model)
    - CI: AICore_USE_CUDA=ON automatically when building with CUDA_MODULE flag
- CI: add DT_NEEDED regression guard for libAICore.so (VerifyNoDynamicCuda.cmake)
- CI: CodeQL keeps the existing build scope and security-extended queries,
  stops on compilation failures, and uses O1 code generation with Release
  macros retained; manual O3 runs provide a same-revision baseline. Preserve
  build timing and compilation inventories, and skip disk cleanup when an
  80 GiB free-space budget is already available. Vendored dependency targets
  are compiled before tracer initialization, so extraction covers first-party
  translation units only; the complete build and query suite are unchanged.
- Fix VTK LOD compilation with system VTK: include vtkWeakPointer.h directly.
- Fix complete CodeQL builds with VTK 9.1: only use chart matrix padding on
  VTK 9.2+, preserving the existing gutter and borders on older versions.
- Fix octree constant linkage at low optimization levels: use C++17 constexpr
  storage for subdivision limits and the invalid-cell sentinel; add a regression
  test that requires their addresses to resolve.
- Fix pinned Filament libpng on modern Apple SDKs: select math.h instead of
  the classic Mac fp.h without disabling floating-point PNG support.
- CI: compiler cache storage overhaul — all pools moved off the GitHub
  actions cache onto persistent release assets (cloudViewer_downloads,
  tag ci-ccache, per-cell names overwritten in place with --clobber):
    - ubuntu/ubuntu-cuda/ubuntu-wheel: ccache pools as per-cell assets
      (public HTTPS restore, gh release upload save)
    - macos: same pattern for the app and wheel pools (ccache -M 1500M)
    - windows: sccache pools as per-cell assets (curl.exe restore,
      tar + gh upload after --stop-server flush); removes the sccache
      ghac per-object backend whose 12k+ entries flooded the 10 GB
      actions-cache quota and stalled builds (6.03 h run incident)
    - windows wheel job cross-pool restore: seeds its local pool from
      both app pools so the cold double pass fits the 360 min runner cap
    - actions/cache now has zero compiler-cache consumers (immune to the
      10 GB quota, PR-merge scoping, and 7-day idle eviction)
    - fix focal (ccache 3.7.7) export: its -p output is "(origin) key =
      value" so the field-position awk matched nothing; read the dir via
      ccache --get-config=cache_dir, version-proof on 3.7.x and 4.x
    - windows: set SCCACHE_IDLE_TIMEOUT=36000 (the 600 s default
      self-exited during the ~11 min packaging window, so every stats
      observer reported a fresh 0-request server and the real hit/miss
      tally was invisible) and start the daemon explicitly with a
      location/size printout proving the restored pool is visible
    - all save steps refuse uploads below 50 MB so a cancelled run can no
      longer clobber a healthy pool with a near-empty tarball, and retry
      one --clobber to soften the main-push vs PR-save race; pool names
      stay branch-agnostic (content-addressed keys) and need no periodic
      cleanup, matching Open3D's fixed-name GCS pools
    - windows: sccache pools moved from release assets to
      apache/infrastructure-actions/stash (Apache Arrow's Windows MSVC
      cache backend, one artifact per cell and branch). The 2 GiB asset
      limit forced SCCACHE_CACHE_SIZE=1900M below the ~4 GB working set,
      so every pool sat at the cap and LRU thrashed (62.15% -> 5.89% hits
      on the same image, MSVC and sources). Pools now trim to the entries
      the job touched (DuckDB evict-old-files: job semantics) before save;
      cached builds stop at 330 min and failed, timed-out or cancelled
      builds save their partial pool, so a near-cold round can no longer
      hit the 360 min cap without saving and stay cold forever
    - windows: the sccache stats notice and job summary now come from the
      live daemon before --stop-server. sccache-action's post step queried
      a freshly spawned daemon after the stop and annotated every warm
      round as "0% - 0 hits" while the builds hit 95.67-98.97%
    - ubuntu/ubuntu-cuda focal: CCACHE_COMPRESS=1. ccache 3.7.7 stores
      objects uncompressed by default, so the focal pools overflowed the
      1500M cap (1.4/1.5 GB, 193 cleanups, 7.7-23% hits) while the zstd
      pools of ccache 4.x on jammy/noble/wheel hold the same tree in
      0.9-1.0 GB at 84%; focal compiled for 135 min instead of 27 and was
      the 3 h critical path of both workflows. The focal shaderc (glslc)
      source build now uses ccache as well
- Fix reconstruction JobQueue::Stop lost wakeup (upstream COLMAP parity):
  stop_ was set without the mutex, so a Pop()/Push() between its predicate
  check and wait() missed the notify and blocked forever; it hung
  controllers_feature_extraction_test for 4 h until the 360 min job cap.
  The reconstruction ctest gates now pass --timeout 1200 so a hang fails
  fast
- Fix macOS wheel packaging: skip symlinked libraries in the codesign
  set (a concurrent worker rewriting the link target transiently
  dangles the link, failing remove-signature)
- Remove dead duplicate qSIBR/cmake/VerifyNoDynamicCudart.cmake (superseded by common cmake/VerifyNoDynamicCuda.cmake)
- Multi-window system (ref: ParaView multi-view architecture, CloudCompare ccGLWindow per-view state):
    - Add multiple 3D windows support with independent per-view rendering state
      (camera, interaction, picking, viewport parameters per window)
    - Refactor ecvDisplayTools from static singleton to per-view architecture
      (Phase 1-5 singleton migration, Phase M1-M6, Phase N1-N2b)
      - Move global state from ecvDisplayTools singleton to ecvViewManager
      - Per-view VTK widgets and ecvViewManager signal relay
      - Per-view active items, message system, CaptureModeOptions
      - Parameterize 27 effectiveCtx() functions with ecvViewContext&
      - Python binding cleanup and representation audit
      - Remove primary/secondary view distinction (ecvGLView as sole view type)
    - Add vtkChartView with 7 chart types: line, bar, histogram, box, point,
      parallel coordinates, scatter matrix (ref: ParaView pqChartView)
    - Add OrthoSlice view with vtkCutter/vtkPlane slice geometry, 3D picking,
      translucent RGB-colored plane indicators in perspective viewport,
      display/lighting properties (ref: ParaView Orthographic Slice View)
    - Add Comparative view with overlay compositing, display property sync,
      chart comparative cue effect (ref: ParaView pqComparativeVisPanel)
    - Add VtkCameraLink: ParaView-style pairwise named camera links with
      Manage Links UI dialog (ref: ParaView pqLinksModel/vtkSMCameraLink)
    - Align all view types with ParaView defaults:
      - Chart selection via left click (ref: ParaView pqContextView pattern)
      - Histogram color picker and log scale Y-axis
      - Line Chart Series Parameters table (visibility, color, legend name)
      - Parallel Coordinates per-axis log scale, axis titles, Arial font
      - Plot Matrix scatter/diagonal display with distinct colors
      - OrthoSlice scalar coloring with dynamic array selection
    - Fix cc2DLabel performance and garbled number display
      (ref: CloudCompare cc2DLabel rendering)
    - Optimize ccCameraSensor/ccGBLSensor frustum rendering with dirty-flag
      and transform caching, per-view mode for sensors
    - Remove bubble-view mode overlay (hot zone point size/line width HUD)
    - Fix: window management, crashes on exit/view open, Link 3D interactions
    - Fix: point picking and octree tools in multi-window context
    - CI: fix Windows, Ubuntu focal, and cross-platform link issues

- Agent integration:
    - Add agent-integration module for AI agent frameworks (OpenClaw, Cursor, Claude Code)
    - JSON-RPC plugin: expand from 12 to 32 RPC methods
      - Cloud colorization: paintUniform, paintByHeight, paintByScalarField
      - Scene management: scene.list, scene.info, scene.remove, scene.setVisible, scene.select
      - View control: screenshot, getCamera, setPerspective, setPointSize
      - Entity: rename, setColor
      - Mesh processing: simplify, smooth, subdivide, samplePoints
      - Transform, scalar fields, and more
    - MCP (Model Context Protocol) server: 23 tools for AI agent interaction
      - Headless mode: calls ACloudViewer binary via subprocess (-SILENT CLI)
      - GUI mode: controls running ACloudViewer via JSON-RPC WebSocket
      - No dependency on cloudViewer Python package or open3d
    - CLI harness: 15 processing commands (subsample, normals, ICP, SOR, C2C/C2M distance, etc.)
    - OpenClaw skill configuration (openclaw-skill.json)
    - Cursor IDE MCP configuration (.agents/mcp.json)
    - Unified 5-level test suite (33 integration tests + 21 harness tests)
    - GitHub Actions CI workflow for agent-integration tests (Level 1/2/5)
    - Python package: cli-anything-acloudviewer (CLI: cli-anything-acloudviewer,
      MCP: cli-anything-acloudviewer-mcp) under the standard cli_anything namespace
    - Colmap-based 3D reconstruction: automatic pipeline, individual SfM/MVS steps,
      meshing, model conversion (14 CLI commands, 8 MCP tools)
    - Add SIBR viewer support for cli-anything-acloudviewer
    - Expand integration tests for full CLI/RPC/MCP coverage
    - Sync tests, simplify shell runner, expand format coverage
    - Optimize RPC plugin logging format text
    - Fix qSIBR command issues for agent-integration and reconstruction
    - Fix: CVLog::Print arg() crash with QMap parameter (use qDebug instead)
    - CLI harness: auto-install with progress bar, retry mechanism (3x exponential
      backoff), and platform-specific silent installation (Linux .run, macOS DMG, Windows .exe)
    - CLI harness: fix ASCII format conversion (use ASC keyword matching AsciiFilter default extension)
    - CI: improve reliability, CLI usability, and packaging
    - CI: fix macOS agent-integration to use Qt IFW silent install from DMG
    - CI: add missing Qt XCB runtime dependencies for Ubuntu agent-integration jobs
      (libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-render-util0, libxcb-xkb1, libxkbcommon-x11-0)
    - CI: fix Windows, macOS, and Ubuntu-focal test issues
    - Expand agent-integration docs: CLI-QUICK-REFERENCE with full command catalog,
      COMMAND-MAPPING with CLI↔MCP↔RPC cross-reference tables (including PCV, Compass,
      VoxFall, 3DMASC, SRA, TreeIso, IO settings), JSON-RPC-API with error semantics
      and structured error.data diagnostics

- Plugin CLI/MCP support:
    - Add CLI command registration (`registerCommands`) for 24 plugins via new
      `*Commands.h`/`*Commands.cpp` files:
      - Standard: qCSF (`-CSF`), qCork (`-CORK`), qPCV (`-PCV`), qM3C2 (`-M3C2`),
        qRANSAC_SD (`-RANSAC`), qCanupo (`-CANUPO`), qFacets (`-FACETS`),
        qHoughNormals (`-HOUGH_NORMALS`), qPoissonRecon (`-POISSON_RECON`),
        qAnimation (`-ANIMATION`), qCloudLayers (`-CLOUD_LAYERS`),
        qColorimetricSegmenter (`-COLOR_SEG_*`), qMPlane (`-MPLANE`),
        qMasonry (`-AUTO_SEG`, `-MANUAL_SEG`), qCompass (`-COMPASS_EXPORT`,
        `-COMPASS_IMPORT_FOL`, `-COMPASS_REFIT`, `-COMPASS_P21`),
        qSRA (`-SRA`), qVoxFall (`-VOXFALL`), qG3Point (`-G3POINT`),
        qTreeIso (`-TREEISO`), q3DMASC (`-3DMASC_CLASSIFY`)
      - IO: qLASIO, qE57IO, qDracoIO, qMeshIO, qCSVMatrixIO, qPhotoscanIO,
        qCoreIO, qLASFWFIO
    - qPCL: register all 18 PCL CLI commands via PclCommands::RegisterAll
      (SOR, normal estimation, MLS, Euclidean cluster, SAC segmentation,
      region growing, greedy triangulation, Poisson, marching cubes, hull,
      DON, min-cut, FGR, SIFT, projection, generic filter, template align,
      correspondence matching); add PCL_NO_PRECOMPILE + explicit OMP template
      instantiation includes (fpfh_omp, normal_3d_omp, shot_omp)

- Plugin fixes (VTK adaptation):
    - qBroom: VTK engine integration fixes
      - Fix RemoveAllManipulators to clear CurrentManipulator (prevents stale
        camera rotation after interaction mode switch)
      - Fix duplicate itemPicked signal delivery in vtkViewManagerSetupRelay
        (broke cc2DLabel Distance/Area multi-point picking)
      - Add GL transform accumulation (ccGLMatrix stack emulation for VTK):
        glTransAccum/hasGLTransAccum in CC_DRAW_CONTEXT, applyGLTransform/
        clearGLTransform in VtkVis, accumulation logic in ccHObject::draw
      - Add picking signal relay from ecvDisplayTools to per-view vtkGLView
        (enables embedded view picking for plugins like qBroom)
      - Sync viewportParams.viewMat from VTK camera in syncVtkCameraToContext
        (fixes stale matrices for trianglePicking/unproject)
      - Add VTK actor picking fallback in ecvDisplayTools::StartOpenGLPicking
      - Normalize DEFAULT_PICKING → ENTITY_PICKING in vtkGLView::setPickingMode
      - Suppress noisy "overlay INVALID" warnings for 3D-mode labels
    - qColorimetricSegmenter: full CC→ACV API alignment (headers, namespaces,
      UI files, hasColors() guard for safe color access)
    - qFacets: fix kd-tree display (remove incorrect opacity/color defaults),
      add display propagation in facetsClassifier.h, fix SHP export global
      center fields, add facetsExportDlg.ui enhancements
    - qCompass: fix plane fitting failure "Not enough points in input cloud"
      - Add octree existence check and auto-computation before neighbourhood search
      - Add radius/viewport validation (reject r≤0 with diagnostic message)
      - Add camera-consistent plane normal orientation (flip toward viewer)
      - Adapt all rendering from OpenGL to VTK: ccTrace (polyline rendering,
        cost-path waypoint visualization), ccSNECloud (SNE attribute display),
        ccPointPair (marker scale 5.0f→1.5f for VTK visual parity),
        ccMouseCircle (overlay circle rendering), ccFitPlaneTool, ccLineationTool,
        ccPinchNodeTool, ccThicknessTool
      - Fix memory management and thread safety across measurement tools
      - Export/import code uses QtCompat for cross-platform line endings
    - qPCV: export Windows symbols (WINDOWS_EXPORT_ALL_SYMBOLS) so JSON-RPC
      plugin can link PCV::Launch/GenerateRays; register PCVCommand for CLI
    - qJSonRPCPlugin: add optional PCV integration (HAS_PCV_PLUGIN compile flag)
      for ambient occlusion RPC methods when qPCV is available
    - q3DMASC: fix ContextBasedFeature, PointFeature, q3DMASCClassifier, and
      q3DMASCTools for VTK-based rendering and updated API signatures;
      fix CMakeLists.txt broken source dir variable, pass m_app to
      classifier.classify() for confusion matrix display, call show() on matrix
    - qVoxFall: fix VoxFallProcess cluster labeling and parallel pipeline
      for VTK compatibility (bool→int type fixes for OMP reduction)
    - qTreeIso: fix CutPursuit_L2/CutPursuit_SPG Boost graph template
      compilation issues
    - qHoughNormals: fix Normals.h header compatibility (atomic, Eigen,
      nanoflann includes, USE_OPENMP_FOR_NORMEST guards)
    - qCanupo/qSRA/QCustomPlot: replace event->position()/posF() with
      qtCompatWheelEventPos() for Qt5/Qt6 compatibility

- Core library fixes (CV_db):
    - Fix OpenMP multi-threading crash in point/triangle picking:
      - ecvGenericPointCloud: per-thread local best candidate + omp critical
        reduction (fixes race condition on shared nearestPointIndex)
      - ecvGenericMesh: per-thread local best triangle + omp critical reduction
        (fixes race condition on shared nearestTriIndex/nearestPoint)
    - Fix OpenMP data race in FPFH feature computation (ecvFeature):
      - Replace vector<bool> mask with vector<uint8_t> + omp atomic write
        (vector<bool> is not thread-safe for concurrent writes)
    - Fix ISS keypoint detector OMP crash (ISSKeypoint):
      - Replace shared vector push_back with per-element boolean flag array
        + sequential collection (fixes concurrent emplace_back race)
    - Fix ecvPointCloud lazy alpha channel allocation:
      - Only allocate/resize m_pointColorAlphas when alpha is actually used
      - Fix out-of-bounds access when appending clouds without alpha
    - Fix PointCloudFactory and ecvDisplayTools for VTK backend compatibility
    - Fix setDisplay(nullptr) semantic mismatch: guard setDisplay_recursive
      with null check in ecvFacet.cpp and facetsClassifier.h; change
      setDisplay(nullptr) to setDisplayAll() in ecvTracePolylineTool.cpp
    - Guard addChild display propagation against null parent display

- Documentation:
    - Comprehensive plugin documentation overhaul: rewrite 37 plugin READMEs
      (24 Standard + 13 IO) with self-contained content, CLI usage, parameters,
      build instructions, and references — faithfully aligned with CloudCompare wiki
    - Download and embed 58 wiki images across plugin READMEs for offline reference
    - Add Sphinx auto-sync hooks in conf.py (builder-inited / build-finished) to
      integrate plugin READMEs into the documentation website without symlinks;
      add docs/source/plugins/ to .gitignore (pure build artifact)
    - Fix Sphinx C++ API sidebar hierarchy: Overview, Quick Start, and Plugin System
      are now siblings of C++ Documentation under the C++ API section
    - Achieve zero-warning Sphinx build:
      - Fix RST title underlines (overview.rst, headless_rendering.rst)
      - Fix malformed hyperlink target (tutorial/core/index.rst)
      - Fix literalinclude line range out of bounds (integration.rst)
      - Fix non-consecutive header levels in README.md
      - Convert repo-relative links to GitHub URLs in README.md
      - Add 3 notebooks to visualization toctree
      - Suppress unreferenced citations, auto-generated python_api refs,
        and MyST heading warnings
    - Expand plugins.rst Plugin System page with categorized plugin toctrees
    - Add CLI-Anything Hub link to README AI Agent Integration section

- CLI & packaging:
    - Add --version/-v flag to ACloudViewer binary for quick version queries
    - Add --help/-h flag with comprehensive categorized command reference
      (I/O, processing, filters, registration, mesh, scalar fields, plugins, Colmap)
    - Enable headless texturing and macOS CLI for Colmap reconstruction
    - Fix .desktop file version not updated during packaging
      (add replace_version_in_file for deployed data files in PostInstall.cmake)
    - Fix CMake cached version variables not refreshing after version.txt updates
      (add FORCE to CLOUDVIEWER_VERSION_FULL and CLOUDVIEWER_ABI_VERSION)

- New plugins:
    - Add qBroom plugin: interactive point cloud cleaning tool (ported from CloudCompare)
      - Movable broom rectangle for selective point removal with undo support
      - Full VTK integration: embedded 3D view with dynamic interaction mode
        switching (camera rotation ↔ signal-only for broom dragging/automation)
      - Reposition (two-point picking), automation (area polyline), apply/validate
      - Fix CC bug: bottomViewToolButton wired to CC_TOP_VIEW → CC_BOTTOM_VIEW
    - Add qSIBR plugin: Full SIBR (System for Image Based Rendering) integration
      - Embedded SIBR core engine (system, graphics, assets, raycaster, scene, video, view, renderer, imgproc)
      - ULR Viewer, ULR v2/v3 Viewer, Textured Mesh Viewer, Point-Based Viewer
      - 3D Gaussian Splatting Viewer with CudaRasterizer (CUDA required)
      - Remote Gaussian Viewer for live training monitoring
      - 10 dataset preprocessing tools (prepareColmap4Sibr, alignMeshes, textureMesh, etc.)
      - Parameter configuration dialog for viewer settings (resolution, model path, CUDA device)
      - Multi-threaded viewer architecture with GLFW windows in separate QThreads
      - Reuses ACloudViewer 3rdparty targets (OpenGL, OpenMP, Boost, OpenCV, GLEW, GLFW, Assimp, Embree, Eigen, zlib, tinyfiledialogs)
    - Add qDA3 plugin: Depth Anything V3 monocular depth + camera pose (based on
      [depth-anything.cpp](https://github.com/mudler/depth-anything.cpp) / ggml)
      - Shares unified `core/AICore` → `libAICore.so` (ggml linked once with qFreeSplatter and qLightGlue)
      - Public C API: `aicore/depth_capi.h` (`aicore_depth_*`); Qt helper `aicore/depth_image.h`
      - GUI plugin: single/multi-view depth, pose export, Gaussian reconstruction,
        GLB/COLMAP export, GGUF quantization, model info; DB-tree image input
      - `ccImage::estimateDepth` / `estimateDepthAndPose` (thin wrappers; link `AICore` via `CV_db` with `EXCLUDE_CUDA_STATIC` to avoid nv_fatbin bloat)
      - Automatic Reconstruction integration via `DA3DepthController`:
        sparse model mode **DA3 (depth+pose)** and stereo mode **DA3 depth inference**
        (nested AnyView/Metric models; auto-download from HuggingFace)
      - **COLMAP + DA3 hybrid dense (≥3 views):** COLMAP sparse poses, sequential
        per-view DA3 metric depth as `.photometric.bin` priors (replaces COLMAP
        photometric PatchMatch), fast geometric-only PatchMatch refine, then
        COLMAP StereoFusion; auto-fallback to full PatchMatch if fusion is sparse
        (`DA3_FULL_PATCHMATCH=1` forces full NCC re-optimization)
      - Align DA3 metric depth to COLMAP sparse scale before export; skip aggressive
        COLMAP-camera cleaning when exporting photometric priors for PatchMatch refine
      - Sequential multiview inference: single ggml backend, O(1) VRAM vs view count;
        `DA3_FORCE_JOINT_MV=1` optional joint multiview (OOM risk on large sets)
      - Hybrid dense hardening: per-view `*Ready()` checks via `fusion.cfg`, dense-only
        resume loads workspace sparse, CUDA-missing skips one dense model (not all),
        PatchMatch photometric init uses DA3 depth+normal priors, UI tooltips for
        automatic hybrid path (≥3 images + DA3 sparse/stereo)
      - Hybrid dense perf/UX: VRAM cap warning (console + UI dialog), skip per-pixel
        consistency-graph export on photometric-prior path (sparse co-visibility for
        `vis.dat`/`patch-match.cfg` only), cap sparse scale-alignment samples at 2048
      - `DA3_SKIP_GEOMETRIC_REFINE=1` / UI “Skip geometric refine”: fuse DA3 priors
        via DA3 voxel fusion on `.photometric.bin` (auto-fallback to PatchMatch
        geometric refine when point count is low); fast export path (low-res scale
        align, bilinear upsample, fusion-resolution cap); direct-fusion quality gate
        now requires ≥3% multi-view consensus acceptance (not just point count);
        tighter direct-prior profile (`point_dist=0.07m`, `depth_err=0.06`); poor
        consensus skips relaxed retry and falls back to PatchMatch geometric refine
      - Runtime **Auto** backend fallback in `libAICore`: default **Vulkan → CPU**
        (Linux/Windows) or **Metal → CPU** (macOS); with `-DAICore_USE_CUDA=ON`,
        Auto becomes **CUDA → Vulkan → CPU**; SYCL/CUDA/OpenCL remain explicit device IDs
      - All AICore CMake switches use `AICore_*` (`cmake/AICoreOptions.cmake`); internal
        `GGML_*` synced automatically; stale `-DGGML_*` cache entries cleared with warning
      - GGUF model cache: `~/cloudViewer_data/extract/da3_models`
        ([mudler/depth-anything.cpp-gguf](https://huggingface.co/mudler/depth-anything.cpp-gguf))
      - Python: `_build_config.AICore_ENABLED` + preload `libAICore.so` in `cloudViewer/__init__.py`
    - Add qFreeSplatter plugin: [FreeSplatter](https://github.com/TencentARC/FreeSplatter)
      3D Gaussian Splatting from plain photos — no camera poses, no Python runtime
      - Inference in `libAICore` gaussian module via `aicore/gaussian_capi.h` (`aicore_gaussian_*`)
      - GUI: **Plugins → FreeSplatter 3D Reconstruction** (`FreeSplatterDialog` + background worker)
        - Scene model (2 views) and Object model (3+ views); six GGUF variants (F16/F32/Q8_0)
        - Image input from files, folders, or DB tree multi-select; device `auto` / `cpu` / `vulkan` / `cuda`
        - Optional PnP pose estimation, opacity threshold, Basic/Full PLY export fields
        - Results registered to DB tree; progress and error reporting on worker thread
      - SIBR-compatible PLY export (OpenGL coords, SH / opacity / scale / rotation)
      - **Visualize** button: runtime launch of qSIBR Gaussian Viewer from in-memory PLY
        (`PLUGIN_STANDARD_QSIBR=ON`; no static link to avoid CUDA/ggml conflicts)
      - GGUF model auto-download from [cloudViewer_downloads/3dgs](https://github.com/Asher-1/cloudViewer_downloads/releases/tag/3dgs);
        cache dir `~/cloudViewer_data/extract/freesplatter_models`
      - Optional CLI `free_splatter-cli` (`PLUGIN_STANDARD_QFREESPLATTER_TOOLS=ON`, OpenCV decode)
      - White-box tests under `core/AICore/tests/gaussian/` (`AICore_BUILD_TESTS=ON`);
        depth implementation tests under `core/AICore/tests/depth/whitebox/`
        (`AICore_BUILD_WHITEBOX_TESTS=ON`, requires `AICore_BUILD_TESTS=ON`):
        loader, graph blocks, image ingest, pose math, optional GGUF parity tier
      - CMake: `PLUGIN_STANDARD_QFREESPLATTER=ON` + `AICore_ENABLED=ON`
    - Add qDeepLSD plugin: native DeepLSD wireframe extraction through `libAICore.so`
      - GGUF distance/angle inference with AFM-guided LSD post-process and DB-tree overlays
      - GUI device selection, model download/cache, and optional segment/polyline export
      - CMake: `PLUGIN_STANDARD_QDEEPLSD=ON` + `AICore_ENABLED=ON`
    - Add qFaceDetect plugin: native GGUF face detection and identity recognition
      - SCRFD/YuNet detection, ArcFace/SFace embeddings, age/gender, verification, and anti-spoof support
      - SQLite face registry, vectorized cosine-distance matching, and live camera/video recognition
      - CMake: `PLUGIN_STANDARD_QFACEDETECT=ON` + `AICore_ENABLED=ON`
    - Add qLightGlue plugin: sparse feature matching via GGML LightGlue
      - Native C++ **SIFT** path: OpenCV RootSIFT → AICore LightGlue matcher — no Python,
        no ONNX at runtime (COLMAP-aligned two-stage pipeline)
      - Inference in `libAICore` lightglue module via `aicore/lightglue_capi.h`
        (`aicore_lightglue_*`)
      - GUI: **Plugins → LightGlue Feature Matching** — dual image preview, built-in GGUF
        download/cache (SIFT / ALIKED matcher weights), match visualization in DB tree,
        JSON export, Model Info mode
      - CMake: `PLUGIN_STANDARD_QLIGHTGLUE=ON` + `AICore_ENABLED=ON` + `BUILD_OPENCV=ON`
    - Add qManualCalib plugin: manual multi-sensor extrinsic calibration
      (sensor / AVM / LiDAR-camera fusion)
      - **Manual Sensor Calibration** dialog: Load Config (cameras/lidars/ground `.cfg`)
        → Load Bag → 6-DOF per-sensor extrinsic fine-tune → Save Config / export
      - Bird's Eye View (BEV) stitching with distance-weighted alpha fusion;
        CUDA / OpenCL / CPU remap backends
      - LiDAR-Camera fusion with depth coloring; BEV / LiDAR Projection / Single Frame modes
      - Native ROS Bag v2.0 reader (BZ2/LZ4), multi-bag Flat / Nested / SingleFile layout
        auto-discovery, topic-group time sync, HEVC/H.264 online camera decode (FFmpeg)
      - **“use test data”** button (Sensor Calibration & AVM Adjust dialogs):
        one-click download/cache/extract of sample bag + configs from
        `cloudViewer_downloads` into `~/cloudViewer_data/extract/qcalib_test_data/`
        with a live Qt download/extract progress bar; custom user data still
        supported via Load Config / Load Bag
      - Optional CLI tools (`MCALIB_BUILD_TOOLS`) and `test_bag_reader` (`MCALIB_BUILD_TESTS`)
      - CMake: `PLUGIN_STANDARD_QMANUAL_CALIB=ON` + `BUILD_OPENCV=ON`
    - Add qGKD plugin: general (open-world) keypoint detection with the GKDT-L
      transformer (ECCV 2026) running natively on ggml — no Python at runtime
      - Four prompt modes: Text, Visual (1-shot), Multimodal (official fusion
        semantics), and Multi-object (YOLO-World boxes → GKD per box;
        class-aware NMS IoU 0.6, calibrated defaults l-world + conf 0.25)
      - Model catalog via `aicore_gkd_model_*`; missing GGUFs auto-download
        from Hugging Face with SHA-256 verification; custom paths accepted
      - One-click sample data per mode panel; DB results (`GKD_` prefix) with
        labeled keypoints/boxes, metadata timings, and PNG export
      - Multi-object presets aligned with the upstream predefined_keypoints
        schemas (statues: coco full-body 17 texts; dish washing: `human_hand`
        + onehand10k 21 texts; car: carfusion `car keypoint 1..14`); scene
        conf override for the fish school (0.10, 25 → 46 real-fish boxes)
        and plural `pigs` class prompt (2 → 4 boxes) — all measured via the
        public C ABI on the bundled scenes
      - Official-demo skeleton rendering: preset scenarios carry the upstream
        `--skeleton` / predefined_keypoints.py bone topology (coco,
        animal_pose, carfusion, onehand10k, keypoint5, face demos) and draw
        the bone connections between shown keypoints; x-ray/awa_pose (empty
        upstream) and scenarios without an official schema render points only
      - Official pipeline parity: batched multi-ROI GKD forward (new
        `aicore_gkd_detect_*_multi` C API + per-ROI accessors; the multi-object
        mode and multi-box ROI rows run one N-box batch like the official
        top-down pipeline, byte-identical to the upstream gkd-cli on CPU),
        preset scenarios for tiger/penguin/fish/birds aligned with the
        official predefined_keypoints retrieval (awa_pose 39 / animalweb 9 +
        skeleton / CUB 15 / NABird 11 — all measured on the bundled scenes),
        and an official-style COCO prediction JSON export (categories with
        keypoint names + skeleton, xywh boxes with detector scores)
      - CMake: `PLUGIN_STANDARD_QGKD=ON` + `AICore_ENABLED=ON`
    - AICore VRAM admission guard on the yolo/gkd model loads: when free
      device memory cannot hold the GGUF plus a fixed compute headroom, the
      load fails with an actionable message instead of a fatal backend
      abort under memory pressure (the reported x-world "CUDA crash" was
      exactly this — cuBLAS hitting GGML_ABORT while an unrelated process
      held most of the VRAM; the model itself measures clean end-to-end).
      qGKD retries such loads once on CPU
    - Add qLingbotMap plugin: LingBot-Map (GCT) streaming RGB-D 3D reconstruction
      from an ordered image folder or video, native on ggml (CPU / CUDA / Vulkan / Metal)
      - Per-frame colored point clouds + camera trajectory polyline in the DB tree
        (`LingbotMap_*` groups; visibility-confidence and optional sky filtering)
      - Video input via the shared `video_base` module (optional `BUILD_OPENCV=ON`),
        native sky-segmentation GGUF, official demo test-data scenes
      - Upstream-parity advanced KV-cache/sampling options with VRAM auto-tiering
        (f16 default; GGUF auto-download from Hugging Face with pinned SHA-256)
      - CMake: `PLUGIN_STANDARD_QLINGBOTMAP=ON` + `AICore_ENABLED=ON`
    - Add qOCR plugin: PP-OCRv4 text detection + recognition natively on ggml
      - First-party Paddle inference → GGUF conversion
        (`core/AICore/tools/convert_paddle_ocr_gguf.py`); recognition
        dictionaries embedded in the rec GGUFs, published with pinned SHA-256
        in `asset_digests.h`
      - **OCR Workspace** dialog: recognition language / quantization (det+rec
        GGUF pairs from the published catalog), device / threads, one-click
        sample data, and the unified model downloader with SHA-256 verification
      - Background `OCRWorker` runs on the shared AICore device task queue with
        cooperative cancellation, stage-based progress, and a console heartbeat
      - **Add result to DB** exports an annotated image (boxes + transcriptions
        drawn over the source) with metadata, named via `ecvPluginDbNaming`
      - CMake: `PLUGIN_STANDARD_QOCR=ON` + `AICore_ENABLED=ON`
    - Add qSAM3D plugin: SAM 3D Objects single-image → 3D reconstruction on the
      in-tree ggml runtime (`libAICore` task `sam3d`)
      - Gaussian splat PLY (full neural pipeline) + optional FlexiCubes mesh
        (101-channel sparse mesh decoder) registered to the DB tree
      - Multi-object scene mode: SAM3 text-prompt segmentation builds per-object
        masks, with a masks-over-image preview to tune the prompt set before the
        per-object reconstruction; official per-object mask directories also supported
      - Object isolation via the shared RMBG model, image alpha channels, or
        mask images (binary alpha contract)
      - Optional official PBR texture bake (xatlas UV unwrap → PBR → Y-up GLB;
        CUDA, build-capability gated) replacing the projection bake
      - Device / quantization / steps / seed controls following the official
        trajectory gate (q4_k, 25 steps, seed 42); GGUF auto-download with
        pinned SHA-256 from Asher-1/SAM_3D_OBJECTS_GGUF
      - CMake: `PLUGIN_STANDARD_QSAM3D=ON` + `AICore_ENABLED=ON`
    - Add qAnyLabeling plugin: native Qt image / video / point-cloud annotation
      workspace inspired by X-AnyLabeling (upstream images under GPL-3.0;
      independent C++ implementation on Qt + AICore)
      - Image workspace: X-AnyLabeling JSON sidecars, polygon / rectangle /
        rotation / quadrilateral / circle / line / point / line-strip / cuboid
        shapes, brush + magic-wand editing, exact-alpha semantic masks,
        undo/redo, label / shape / tag managers, Navigator + Compare View,
        canvas display panel (opacity / brightness / contrast), and i18n
        (en / zh_CN / ja_JP / ko_KR)
      - Import / export: YOLO (boxes, segments, OBB, pose), COCO (det / seg /
        keypoints incl. RLE masks), VOC, DOTA, MOT / MOTS, ODVG, VLM-R1 OVD,
        PP-OCR Rec / KIE, image-flag templates, and video classification sidecars
      - AI model panel over the AICore catalogs: DA3 depth, DeepLSD, ALIKED,
        YOLO / YOLO-World / YOLOE (text, prompt-free, SAVPE visual prompts),
        RF-DETR, SAM 2.1 / SAM 3 (point / box / text prompts), RMBG, GKD
        keypoints, FaceDetect (+ dense landmarks), and the LoMa bridge;
        Auto Run batch inference with atomic per-image saves
      - SAM3 video tracking: text / box / point prompts, per-instance masks
        with track IDs, archive export / import (`manifest.json` + PNG masks),
        video classifier segments, clip export, and per-label dataset export
      - Point-cloud annotation: `.bin` XYZI + PLY with `.label` semantic /
        instance streams (16-bit semantic + 16-bit instance), orbit / top /
        front / side views, brush and polygon assignment, and class definition JSON
      - CMake: `PLUGIN_STANDARD_QANYLABELING=ON` + `AICore_ENABLED=ON`
- New features:
    - Unified AICore inference core (`core/AICore` → `libAICore.so`)
      - Single ggml link for depth (DA3), gaussian (FreeSplatter), and lightglue modules
      - Public C APIs: `depth_capi.h`, `gaussian_capi.h`, `lightglue_capi.h`
      - User CMake switches consolidated in `cmake/AICoreOptions.cmake` (`AICore_ENABLED`,
        tests, backends, packaging); `-DGGML_*` no longer user-facing
      - Dynamic ggml backend modules with runtime Auto fallback; optional CUDA runtime
        redist for driver-only installers (`AICore_BUNDLE_CUDA_RUNTIME`)
      - Intel SYCL tuning: `AICore_SYCL_USE_DNN` (oneDNN kernels, default ON when SYCL enabled)
      - Contract + whitebox test tiers: `AICore_BUILD_TESTS` / `AICore_BUILD_WHITEBOX_TESTS`
    - Add Point Gaussian rendering support for point clouds and meshes
      - 6 shader presets: Gaussian Blur, Sphere, Black-edged Circle, Plain Circle, Triangle, Square Outline
      - Configurable Gaussian Radius with Slider + SpinBox UI (like Light Intensity)
      - Emissive mode toggle
      - Properties available for both point clouds and meshes via ccDrawableObject base class
    - Add mesh stippling rendering support
      - Approximated via reduced opacity + edge visibility (VTK OpenGL2 backend)

- Bug fixes:
    - Fix thread safety of UniformTSDFVolume::ExtractVoxelGrid
        - Create per-thread std::vector<geometry::Voxel> in parallel with OpenMP
        - Insert data into std::unordered_map outside of parallel section to avoid race conditions
        - Improve performance by eliminating #pragma omp critical bottleneck
        - Based on Open3D commit 1e1e4ec
    - Fix PyTorch installation failures in Docker builds due to network issues
        - Add retry mechanism (3 attempts with 30s delay) for PyTorch installation
        - Add CUDA PyTorch verification to ensure correct variant is installed
        - Fail immediately if CUDA PyTorch installation fails to prevent "undefined symbol" errors at link time
        - Clear pip cache before retry to avoid corrupted downloads
    - Fix setup.py create_cmdclass NameError when jupyter_packaging import fails
        - Add proper error handling with _jupyter_packaging_available flag
        - Fallback to empty cmdclass dict when jupyter dependencies are not available
    - Fix Python 3.11 + CUDA build restrictions
        - Remove outdated BUILD_PYTORCH_OPS=OFF workaround for Python 3.11
        - Verified that PyTorch 2.7.x has fixed the previous Python 3.11 compatibility issues
    - Fix Docker build configuration inconsistencies
        - Update docker_build_local.sh to use Ubuntu 22.04 (was 20.04) to match GitHub CI
        - Update CUDA version to 12.6.3-cudnn (was 11.8.0-cudnn8) to match GitHub CI
        - Ensure consistent build environment between local and CI builds
    - Fix Docker test_wheel_runtime.sh network connectivity issues
        - Add --network host flag to docker run command
        - Add network connectivity check before running tests
        - Skip tests gracefully if network is unavailable (wheel is already built successfully)
    - Fix View properties Opacity and Light Intensity slider responsiveness (ParaView-style)
        - Drag preview updates VTK actors only with 1 ms coalesced `renderScene()`; full DB/rep
          sync and multi-view refresh on slider release or spinbox `editingFinished`
        - Fix group detection: only `HIERARCHY_OBJECT` folders recurse; point clouds with
          metadata children (e.g. octree) no longer enter folder recursive path
        - Light Intensity: recursive apply to all renderable descendants in groups (aligned
          with Opacity); `setObjectLightIntensity(..., triggerRender=false)` during drag
    - Fix light intensity adjustment issues (legacy per-object/global path)
    - Fix image slice display orientation in 2D viewer
        - Reset camera ViewUp to (0,1,0) so image is always upright regardless of 3D scene rotation
        - Use ResetCameraClippingRange() instead of ResetCamera() to preserve configured camera parameters
    - Fix bbox selection block issues
    - Fix interactor style shortcuts conflicts issues 
    - Fix interactor Usertimer issues with mouse
    - Fix select points/cells through tools issues
    - Fix select block through or on surface tools issues
    - Fix camera clipping range for elongated 3D point clouds (ParaView BUG #13534 alignment)
        - Add ResetCameraClippingRangeEvent observer on renderer to override VTK default clipping with GeometryBounds
        - Add StartEvent observer on render window to reset clipping before every render frame
        - Remove ScaleAboutCenter(2,2,2) hack, use VTK's built-in ExpandBounds + ClippingRangeExpansion
        - Add cached bounds mechanism to avoid expensive ComputeVisiblePropBounds per frame
        - GeometryBoundsDirty flag tracks when bounds need recomputation (on actor add/remove)
    - Fix Freeze Selection behavior to align with ParaView
        - Freeze now stores a snapshot of current selection IDs (was incorrectly creating new objects)
        - Remove extraction logic from MainWindow freeze handler (Extract button handles object creation)
    - Fix Point Gaussian sub-properties not greyed out when disabled
        - Shader Preset, Gaussian Radius, and Emissive are now disabled when Point Gaussian is unchecked
        - Sub-properties dynamically enable/disable when checkbox state changes
    - Fix Selection Editor tool issues
        - Fix Create selection issues
    - Fix Selection Tools "Create Data" panel bugs
        - Fix double extractSelectionRequested signal emission causing duplicate handlers
        - Fix updateSelection using singleton instead of injected m_selectionManager
        - Fix button layout: Freeze/Extract/PlotOverTime buttons were duplicated in two layouts
        - Fix "containing" operator to use vtkCellLocator for accurate point-in-cell tests (was bounding box only)
        - Fix Find Data / Clear Selection not notifying selection manager
    - Fix Eigen3 configuration file compatibility issues
    - Fix DB tree and properties panel default width too narrow
        - Increase minimum width from 180px to 240px for both panels
        - Increase default width range to 250-380px (18% of screen width)
        - Properties tree value column now stretches to fill available space
    - Fix Create Selection "is in range" operator using wrong comparison (ParaView alignment)
        - Change from closed interval (>=, <=) to open interval (>, <) to match ParaView expression: ({term} > {value_min}) & ({term} < {value_max})
        - Fix filterByAttributeRange to use same open interval semantics
        - Fix mean value calculation to exclude NaN elements from denominator
    - Fix Create Selection querying wrong dataset when Data Producer is selected
        - Add getPolyDataForDataProducer() to resolve polyData from the selected Data Producer combo
        - executeFindDataQuery and performFindData now prioritize Data Producer's polyData
        - Fixes intensity-based selection returning more points than ParaView
    - Fix Selection Pipeline extractSelectionIds only using first selection node
        - Merge IDs from all matching selection nodes (ParaView vtkSelection::Union behavior)
        - Properly filter nodes by field type (CELL vs POINT)
    - Fix Create Selection not clearing selection when query is empty (ParaView alignment)
    - Fix Selection Editor bugs to align with ParaView pqSelectionEditor behavior
        - Fix removing selection not updating expression (renumber remaining names, clean dangling operators, handle negated !sN)
        - Add element type compatibility check when adding selection (warn on Point vs Cell mismatch; on confirm, clear existing selections and replace with new type — matches ParaView CombineSelection behavior)
        - Clear saved selections when data producer changes (prevents stale IDs from previous source)
        - Add clearInteractiveSelection() matching ParaView's behavior (clear table selection + PRESELECTED 3D highlight)
        - Call clearInteractiveSelection on Add, Remove, Remove All, and Activate Combined
        - Add clearHighlight(HighlightMode) API to cvSelectionHighlighter for per-mode clearing
        - Change table selection mode from ExtendedSelection to SingleSelection to match ParaView
        - Fix Remove All not re-enabling Add button and not disabling Expression/ElementType
        - Fix table columns not stretching (add QHeaderView::Stretch, remove resizeColumnsToContents)
        - Add Element Type icon display (pqPointData.svg / pqCellData.svg) matching ParaView's setElementType
        - Fix onTableSelectionChanged to hide PRESELECTED highlight when no row is selected (ParaView hideInteractiveSelection)
        - Apply saved selection color to SELECTED highlight when Activate Combined is clicked
    - Fix Selection Editor per-selection coloring not applied on Activate Combined (ParaView alignment)
        - Each sub-selection now renders with its own Color column color via per-cell/point scalar coloring
        - Previously only used the first saved selection's color for all highlights
        - Add highlightMultiColorSelections() to cvSelectionHighlighter: extracts geometry per sub-selection, assigns vtkSelectionColor array, merges with vtkAppendFilter, renders with ScalarVisibilityOn + DirectScalars
        - Activate Combined now intersects each saved selection's IDs with the expression result and passes per-selection colors
    - Fix Selection Editor Add Selection element type mismatch not replacing properly
        - Deep-copy m_selectionData before showing QMessageBox to prevent nested event loop race condition
        - Fix dialog return value check: use != Ok instead of == Cancel to handle non-standard close
        - Block expression edit signals during clear to prevent cascading state changes
        - Always update element type display when adding selections

- Enhancements:
    - Add GetThreadNum() utility function to Parallel.h/cpp for thread-safe operations
    - Apply EXIF orientation when loading images
        - Use QImageReader::setAutoTransform(true) in ccImage::load and ImageFileFilter::loadFile
        - Images taken with a rotated camera (e.g. portrait mode) are now displayed upright
    - Upgrade to pybind11 3.0 for python plugins
    - Add CodeQL CI support for security scanning
    - Update translations
    - Clean up OpenGL surface format initialization order in ecvApplicationBase
    - Rename PCLUtils to Visualization
    - Remove pcl data structure dependency to speedup loading data and rendering
    - Rename PCLEngine to VTKEngine and remove pcl dependency with VTKEngine
    - Set PLUGIN_STANDARD_QPCL=OFF as default
    - Align Freeze/Extract Selection with ParaView behavior
        - Freeze: converts dynamic selection to persistent index-based snapshot
        - Extract: creates new ccHObject from selected elements and adds to scene

### Supported Platforms:
- Windows `x86/64`
- Linux `x86/64`
- MacOS `arm64 (M1-5)`


v3.9.4 (Asher) - 02/01/2026
--------------------------------

- New features:
    -   Add code style check support
    -   Add vtk PBR rendering support for multiple texturing
    -   Add Texturing Atlas support for reconstruction module
    -   Add Excellent Texture mesh rendering support
    -   Add 2D Image Rendering support with transparency feature
    -   Add Qt6 compatible interface strategy support
    -   Add Cork plugin for linux and macos
    -   Add ruler widget based on vtk support for measurement tools
    -   Add protractor widget based on vtk support for measurement tools
    -   Add contour widget based on vtk support for measurement tools
    -   Add selection tools based on vtk
    -   Add memory monitoring module in the bottom-right corner of the application
        -   Real-time display of current memory usage and available memory
        -   Visual indicator for memory status with color-coded alerts
        -   Helps users monitor system resources during intensive operations
    -   New 'Display > Display settings' options:
        -   Restore default window geometry on startup
        -   option to control whether the default window geometry (size and position) should be restored or not
    -   Edit > Color > Gaussian filter
    -   Edit > Color > Bilateral filter
    -   Edit > Color > Median filter
    -   Edit > Color > Mean filter
        -   to improve coloring by applying a color filter
    -   New setting dialog to customize keyboard shortcuts for all actions
    -   DB tree: new context menu option 'Export images'
        -   to export as PNG files all images highlighted or children of highlighted entities (recursive)
        -   thanks to https://github.com/stolariks for the initial contribution
    -   New entity: Circle
        -   specific polyline that is currently the result of the 'Tools > Fit > Circle' method
        -   the user can control the radius and the display resolution
        -   New method: 'Edit > Circle > Promote to Cylinder'. can be used on a Circle entity to derive a cylinder from it (CC will simply ask for the cylinder height)
    -   New entity: Disc
        -   the user can control the radius and the display resolution
        -   distances between a point cloud and a disc can be computed with 'Tools > Distances > Cloud/primitive dist'
    -   Add View (Render view) property for ccObject
    -   Add Light specular intensity adjustment support
    -   Add AxesGrid support for ccObject
    -   Add documentation support
    -   New 'Display > Display settings' BoundingBox options:
        -   Show BoundingBox on selected (checkbox)
        -   BoundingBox opacity (0.0-1.0 slider)
        -   BoundingBox line width (spinbox)
        -   Automatically hide BoundingBox when Axes Grid is visible
        -   All settings are persistent across sessions
    -   Add multiple theme support with new themes:
        -   Catppuccin theme
        -   Dracula theme
        -   Fluent theme
        -   Gruvbox theme
        -   macOS theme
        -   Material Dark theme
        -   Material Light theme
        -   Nord theme
        -   OneDark theme
        -   Tokyo Night theme

- Bug fixes:
    -   Fix code style
    -   Fix ubuntu wheel import warning
    -   Fix ubuntu wheel cuda testing
    -   Fix Illegal instruction issues with pcl and ACloudViewer with -march=native
    -   Remove cloudViewer::make_shared and EIGEN_MAKE_ALIGNED_OPERATOR_NEW as no need any more with C++17
    -   Replace EIGEN_STL_MAP with std::unordered_map for Reconstruction module
    -   Fix crash on ubuntu22.04 for reconstruction due to misalignment
    -   Fix python env package issues with pyenv manager
    -   Fix numpy version > 2.x issues and now support numpy > 2.x version
    -   Fix ReconstructionOptionsWidget crash issues due to no PBA_ENABLED compile_definitions for ACloudViewer
    -   Fix CHANGLOG.xxx format
    -   macOS x86_64 not longer supported, only macOS arm64 is supported.
    -   Fix log verbosity level handling to align with CloudCompare
        -   Fix CVLog::Print messages not printing when log level is "Standard"
        -   Fix all log messages appearing in red color
        -   Fix PrintDebug messages not appearing when verbosity level is "Verbose"
        -   Fix log filtering logic to match CloudCompare behavior
    -   Fix axes grid bounds not being set when selecting folders/parent nodes
        -   When selecting a folder or parent node, axes grid now correctly displays the overall bounding box of all contained objects
        -   Added recursive search in scene DB to find objects by viewID when not in source object map
        -   Uses getDisplayBB_recursive(false) to calculate aggregate bbox for all children
    -   Fix opacity property UI disappearing when selecting folders
        -   Opacity control now appears for folders in addition to renderable objects
        -   When adjusting opacity on a folder, all renderable children are recursively updated with the new opacity value
        -   Initial opacity value for folders is calculated as the average opacity of all renderable children
        -   Slider drag no longer triggers redundant full-scene refresh on every step (see View properties fix above)
    -   Fix plugin DB tree naming and activation for AI plugins
        -   Header-only `ecvPluginDbNaming` for unique prefixed exports (qFreeSplatter, qDA3, qManualCalib)
        -   qFreeSplatter **Visualize** gated on `PLUGIN_STANDARD_QSIBR`; fix qSIBR include and symbol export issues
    -   Fix 2DLabel caption text font size issues on macOS
    -   Fix Find data UI issues
    -   Fix GitHub CI issues for macOS, Windows, and Ubuntu workflows
        -   Fix curl and MKL/TBB CMake configuration issues
    -   Fix PLY filter error handling and metadata preservation
        -   Fix ply.comments metadata not being preserved when saving PLY files
        -   Fix incorrect error code returned when PLY file opening fails
        -   Fix scalar field value saving to use getValue() instead of getGlobalShift() + getValue()
    -   Fix Qt platform plugin missing issue in Python wheel packages
        -   Fix CMake variable name mismatch (QT5_PLUGINS_PATH_LIST -> QT_PLUGINS_PATH_LIST) causing Qt plugins not being copied to wheel
        -   Fix Qt plugin path environment variable setup for Linux, macOS, and Windows platforms
    -   Fix Qt library version conflict issues on all platforms
        -   Add library path isolation to prevent mixing system Qt libraries with package Qt libraries
        -   Linux: Filter system Qt paths from LD_LIBRARY_PATH before loading any libraries
        -   macOS: Filter system Qt paths from DYLD_LIBRARY_PATH and DYLD_FRAMEWORK_PATH
        -   Windows: Filter system Qt paths from PATH environment variable
        -   Unified library path filtering logic across all platforms to prevent "Cannot mix incompatible Qt library" errors

- Enhancements:
    -   Replace `#ifndef` with `#pragma once`
    -   Use GLIBCXX_USE_CXX11_ABI=ON by default
    -   Remove `setuptools` and `wheel` from requirements for end users
    -   CUDA support 11.8 -> 12.6.3 Tensorflow 2.16.2 -> 2.19.0. PyTorch 2.2.2 -> 2.7.1
    -   Change python package file name from `cloudViewer*` to `cloudviewer*` due to PEP 503 standard behavior
    -   Opt win wheel testing with cuda and cpu
    -   Opt Cuda test wheel strategy on ubuntu
    -   Rename docker scripts
    -   Remove deprecated module: libs/PCLEngine/VtkWidgets
    -   Refactor module: libs/PCLEngine/Tools
    -   Fix performance for non-contiguous NumPy array conversion in pybind vector converters. This change removes restrictive `py::array::c_style` flags and adds a runtime contiguity check, improving Pandas-to-Open3D conversion speed by up to ~50×
    -   Add VoxelGrid transform, rotate, translate and scale support
    -   Update DLPack to v1.2
    -   Align logging system with CloudCompare
        -   Reorder CVLog::MessageLevelFlags to match CloudCompare (LOG_VERBOSE=0, LOG_STANDARD=1, LOG_IMPORTANT=2, LOG_WARNING=3, LOG_ERROR=4)
        -   Centralize log filtering in CVLog::LogMessage() based on global verbosity level
        -   Update ecvOptions to use CVLog::MessageLevelFlags directly
        -   Print current log verbosity level during initialization
    -   Improve serialization interface
        -   Add verboseDescription parameter to GenericArrayFromFile and GenericArrayFromTypedFile interfaces
        -   Align with CloudCompare serialization implementation
        -   Update all serialization call sites to include descriptive verbose messages
    -   Improve draw method interface consistency
        -   Unified draw method interface for ccBBox and ecvOrientedBBox
        -   Both classes now support draw(context) with default color and draw(context, color) with custom color
        -   Simplified calling code by using context.bbDefaultCol instead of explicit color parameters
    -   Optimize theme system and add multiple popular themes
        -   Enhanced theme selection UI in Display settings
        -   Improved theme loading and application performance
        -   Updated compilation documentation with theme information
    -   Refactor project structure and module naming
        -   Rename main application folder from `eCV` to `app` for better clarity and consistency
        -   Rename library modules from `eCV_db`/`eCV_io` to `CV_db`/`CV_io` to align with naming conventions (CVViewer, CVAppCommon, CVPluginAPI)
        -   Update all CMakeLists.txt, build scripts, documentation, and UI resource paths to reflect new folder structure
        -   Maintain backward compatibility with CMake target names (CV_DB_LIB, CV_IO_LIB)
    -   Add CMake option for ScalarType precision
        -   Add CVCORELIB_SCALAR_DOUBLE option to define ScalarType as double (instead of float)
        -   Default value is ON (double precision)
        -   Allows users to choose between float and double precision for scalar computations
    -   Align PLY filter implementation with CloudCompare
        -   Remove tuComboBox and tvComboBox texture coordinate selection UI elements
        -   Remove special_texture logic and texCoords_cb2 function
        -   Fix scalar field saving logic to properly handle originalStdPropsNames and compute min/max values
        -   Fix texture saving to use mirrored().save() method
        -   Fix TextureFile comment handling to use "TextureFile" keyword
        -   Fix ply.comments metadata handling to preserve existing comments or add createdBy/createdDateTime
        -   Fix error code for ply_open failures (use CC_FERR_THIRD_PARTY_LIB_FAILURE instead of CC_FERR_READING)
        -   Update PLY open dialog UI to use QListWidget for scalar fields selection instead of fixed combo boxes
        -   Improve scalar field type selection based on value ranges (int8, uint8, int16, uint16, float32, float64)
    -   Refactor Python library path management for better maintainability
        -   Unified library path filtering and setup logic across Linux, macOS, and Windows platforms
        -   Extract common Qt path filtering into reusable functions (_filter_qt_paths, _setup_library_paths_early)
        -   Improve code organization and reduce duplication in platform-specific library loading
    -   Improve documentation deployment process
        -   Replace hardcoded version number in index.html with @VERSION@ placeholder
        -   Update make_docs.py to automatically replace version placeholder during deployment
        -   Main repository no longer needs manual version number updates in documentation files

- New plugins:
    - G3 Point - Granulometry made simple in ACloudViewer
        - github repository: https://github.com/p-leroy/qG3Point
        - author page: https://lidar.univ-rennes.fr/en/g3point

### Supported Platforms:
- Windows `x86/64`
- Linux `x86/64`
- MacOS `arm64 (M1-4)`

v3.9.3 (Asher) - 10/14/2025
----------------------

## ACloudViewer 3.9.3 Release Notes
We are excited to present ACloudViewer 3.9.3!

We welcome you to the 3.9.3 beta release of ACloudViewer. This release is full of exciting new features with a strong emphasis in real-time pipelines, but also full of bug fixes and usability improvements. The big highlights of this release are as follows:

- New features:
    - Add ScaleBar support!
    - Add Doppler ICP in tensor registration pipeline
    - Support in memory loading of XYZ files
    - Add Python pathlib support for file IO
    - Add albedo texture to a mesh from calibrated images
    - New FlyingEdges algorithm for extracting an isosurface (triangle mesh) from a dense 3D volume
    - New Doppler ICP registration for FMCW Lidars
    - Add O3DVisualizer API to enable collapse control of verts in the side panel
    - Add radio button support
    - Update to latest GLFW
    - Update jupyter web_visualizer for ipywidgets

- Bug fixes:
    -   Fix build with librealsense v2.44.0 and upcoming VS 2022 17.13
    -   Fix windows ci issues with migrate VS 16 2019 to VS 17 2022 and replace windows-2019 with windows-2022
    -   Fix the display issues with text on macos
    -   Fix TriangleMesh::SamplePointsUniformly and TriangleMesh::SamplePointsPoissonDisk now sampling colors from mesh if available
    -   Fix TriangleMesh::SamplePointsUniformly not sampling triangle meshes uniformly
    -   Fix tensor based TSDF integration example.
    -   Fix for depth estimation for VoxelBlockGrid
    -   Raycasting scene: Allow setting of number of threads that are used for building a raycasting scene
    -   Fix Python bindings for CUDA device synchronization, voxel grid saving
    -   Fix geometry picker Error when LineSet objects are presented
    -   Fix regression in printing cuda tensor from 🐛
    -   Changed TriangleMesh to store materials in a list so they can be accessed by the material index
    -   Fix render to depth image on Apple Retina displays
    -   Close window on ESC keypress
    -   Avoid deadlock while PostToMainThread is called inside a Posted
    -   Fix bug in emissive color default value and writing triangle UVs to glb
    -   Fix the textures loading in .glb file
    -   Fix triangle mesh docs and spelling with create_mobius
    -   Fix missing loading liblapack.so* issues
    -   Fix Ubuntu ci building issues with missing GLIB_XXX version issues with no conda env
    -   Fix missing emissive_color SUPPORTED_PROPERTIES for demo_sence for tensorboard usage
    -   Exposed `get_plotly_fig` and modified `draw_plotly` to return the `Figure` it creates
    -   Fix CloudViewerApp no GUI display issues
    -   Fix compiling missing cloudViewer_core_cuda_device_count issues on macos

- Enhancements:
    -   Update 3rparty version
    -   Exposed more functionality in SLAM and odometry pipelines
    -   Reserve fragment buffer for VoxelBlockGrid operations
    -   select_by_index method to Feature class
    -   Support msgpack versions without cmake
    -   lowercase types when reading PCD files
    -   Refactor python examples directory
    -   Add default dataset loading in reconstruction system.
    -   Robust image I/O

### Supported Platforms:
- Windows `x86/64`
- Linux `x86/64`
- MacOS `X64 && arm64 (M1-4)`



v3.9.2 (Asher) - 12/22/2024
----------------------

## ACloudViewer 3.9.2 Release Notes
We are excited to present ACloudViewer 3.9.2!

We welcome you to the 3.9.2 beta release of ACloudViewer. This release is full of exciting new features with a strong emphasis in real-time pipelines, but also full of bug fixes and usability improvements. The big highlights of this release are as follows:

- New features:
    - New menu entry: Save project
        - File > Save project (or CTRL+SHIFT+S)
        - Saves all entities in the DB as a bin file
    - Tools > Fit > circle
        - fits a 2D circle on a 3D point cloud (thanks to https://github.com/truebelief)
        - works also on cylinders
    - CI support (continuous integration)
        - now using Github action CI
        - platform (Macos, Windows, Linux)
        - build (debug, release)
        - 32/64 bits

- New plugins:
    - New unified plugin to load LAS files (by Thomas Montaigu)
        - based on LASzip
        - should work on all platforms (Windows, Linux, macOS)
        - manages all versions of LAS files (1.0 to 1.4)
        - gives much more control over extended fields (Extra-bytes VLR) as well as custom mapping between
            the existing fields of a cloud and their destination in the LAS file
    - VoxFall: non-parametric volumetric change detection for rockfalls
        - computes volume differences between 2 meshes, with some visual representation
    - New plugin: q3DMASC
        - 3DMASC is an advanced plugin for 3D point cloud classification, that uses Multiple Attributes, Scales and Clouds
        - It is possible to use it with the GUI but also to call it with the command line
        - See https://lidar.univ-rennes.fr/en/3dmasc
    - New plugin: qTreeIso
        - a 3D graph-based individual-tree isolator (treeiso) from Terrestrial Laser Scanning point clouds
        - by Zhouxin Xi and Chris Hopkinson, Artemis Lab, Department of Geography & Environment, University of Lethbridge (Canada)
    - New plugin: qPythonRuntime
        - Early step attempt at allowing to use Python to automate some stuff in ACloudViewer
        - See https://github.com/tmontaigu/CloudCompare-PythonRuntime
        - The [documentation](https://tmontaigu.github.io/CloudCompare-PythonRuntime/index.html) is hosted using GitHub pages
    - New Python-based plugin: 3DFin (3D Forest Inventory)
        - automatic computation of tree parameters in terrestrial point clouds
        - accessible via the Python plugin (check the option to install it via the Windows installer)
        - see https://github.com/3DFin/3DFin
        - developed at the Centre of Wildfire Research of Swansea University (UK) in collaboration with the
            Research Institute of Biodiversity (CSIC, Spain) and the Department of Mining Exploitation of
            the University of Oviedo (Spain)

- Enhancements:
    - Command line mode
        - I/O plugins are now loaded in command line mode (i.e. the FARO, DP and PCD formats can now be used)
        - set the default PCD output file format: -PCD_OUTPUT_FORMAT {format}
            - format can be one of 'COMPRESSED_BINARY', 'BINARY' or 'ASCII'
            - default format is 'COMPRESSED_BINARY'
    - PCD:
        - Can now load PCL files with integer xyz coordinates (16 and 32 bits) as well as double (64 bits) coordinates
        - Can now load 'scan grids' corresponding to structured clouds (so as to compute robust normals for instance)
        - the (standard ?) 16bytes alignment for the various fields has been removed, so as to drastically reduce the memory consumption and the output file size!
        - PCD now supports loading more field types (8 bit signed and unsigned, 16 bit signed and unsigned, 32 bit unsigned, 64 bit floating point)
        - PCD files can now be loaded or saved with local characters. PCD files will also be saved as compressed files by default
        - PCD format:
            - a new dialog will appear when saving PCD file, to choose the output format (between compressed binary, binary and ASCII/text)
            - this dialog can be hidden once and for all by clicking on the 'Yes to all' button
            - the default output format can also be set via the command line (see above)
    - The Animation plugin now uses ffmpeg 6.1

### Supported Platforms:
- Windows `x86/64`
- Linux `x86/64`
- MacOS `X64 && arm64 (M1 and M2)`

v3.9.1 (Asher) - 15/11/2024
----------------------

## ACloudViewer 3.9.1 Release Notes
We are excited to present ACloudViewer 3.9.1!

We welcome you to the 3.9.1 beta release of ACloudViewer. This release is full of exciting new features with a strong emphasis in real-time pipelines, but also full of bug fixes and usability improvements. The big highlights of this release are as follows:
- Linux auto ci support for ubuntu18.04-ubuntu22.04.
- Fully supported docker building.
- Update PCL version from 1.11.1 to 1.14.1.
- Update VTK version from 8.2.0 to 9.3.1.
- migrate from C++14 to C++17 support as default.
- Python 3.12 support

### supported platform:
- Windows `x86/64`
- Linux `x86/64`
- MacOS `arm64 (M1 and M2)`

v3.9.0 (Asher) - 05/04/2023
----------------------

## ACloudViewer 3.9.0 Release Notes
We are excited to present ACloudViewer 3.9.0!

We welcome you to the 3.9.0 beta release of ACloudViewer. This release is full of exciting new features with a strong emphasis in real-time pipelines, but also full of bug fixes and usability improvements. The big highlights of this release are as follows:
- New Lock rotation axis feature.
- New Animation display features supported.
- New scalar filed switch feature supported.
- New ply mesh texture_u and texture_v supported.
- New platform support: MacOS!

### supported platform:
- Windows `x86/64`
- Linux `x86/64`
- MacOS `arm64 (M1 and M2)`

v3.8.0 (Asher) - 10/10/2021
----------------------

## ACloudViewer 3.8.0 Release Notes
We are excited to present ACloudViewer 3.8.0!

We welcome you to the 3.8.0 release of ACloudViewer. This release is full of exciting new features with a strong emphasis in real-time pipelines, but also full of bug fixes and usability improvements. The big highlights of this release are as follows:
- New 3D reconstruction system heavily based on colmap.
- New real-time 3D reconstruction pipeline, featuring GPU and CPU support based on VoxelHashing.
- New real-time point cloud registration algorithm, featuring a high-performance version of Iterative Closest Point (ICP).
- New Neighbor Search module, introducing your favorite search algorithms such as KNN and RadiusSearch, with support for GPU and CPU devices through a common interface.
- New web visualizer, which enables users to access the advanced rendering and visualization features of CloudViewer in your favourite web environments (remote and locally!), including Jupyter notebooks, Jupyter lab, and standalone web applications.
- New 3D machine learning models and datasets, featuring PointRCNN for 3D object detection, SparseConvNets for point cloud semantic segmentation, and support for ScanNet and SunRGBD.
- Upgraded GUI module, providing improved and more versatile versions of existing widgets, and new ones: ImageWidget and ToggleSwitch.
- Upgraded build system, adding support for CUDA 11.

### Real-time 3D reconstruction
We introduce a new CUDA accelerated pipeline including RGBD odometry, frame-to-model tracking, and volumetric integration.
![Figure 1. Example of 3D reconstruction from an RGB-D sensor.](docs/images/real-time-3D-Reconstruction.png)
#### Odometry
We introduce the tensor based real-time RGBD Odometry pipeline. In addition to the legacy Hybrid and Intensity based methods, we support the popular point-to-plane method.
#### TSDFVoxelGrid
We further accelerate volumetric integration and introduce fast ray casting for rendering.
#### VoxelHashing
Based on the accelerated RGBD odometry and raycasting, we present the fully functional VoxelHashing system. It performs dense volumetric reconstruction with fast frame-to-model tracking. We present an easy-to-use GUI that also shows real-time interactable surface reconstruction.
#### SLAC
We have further enhanced our legacy offline reconstruction system by introducing the Simultaneous Localization and Calibration (SLAC) algorithm. This algorithm applies advanced dense multi-way registration along with non-rigid deformation to create highly-accurate reconstructions.

### Real-time point cloud registration
We present a high-performance implementation of ICP using CloudViewer’ Tensor library. This module is one of the first on leveraging the new Neighbor search module and the newly crafted parallel kernels. This implementation brings support for multi-scale ICP, which allows us to do iterations on different resolutions in order to accelerate convergence while keeping computation low.
![Figure 2. ICP registration of multiple point clouds from a driving dataset.](docs/images/ICP-registration.png)
### New Neighbor Search module
Neighbor search is at the core of many 3D algorithms. Therefore, it is critical to have access to a fast implementation able to execute a large number of queries in a fraction of a second. After months of development, the CloudViewer team is proud to present the new Neighbor Search module!

This module brings support for core search algorithms, such as KNN, Radius search, and Hybrid search. All these algorithms are provided with support for both CPU and GPU, through a common and easy-to-use interface. Write your code once and support multiple devices! Moreover, we have not sacrificed a single flop of computation, making this module one of the fastest neighbor search libraries ever created.

### Web visualizer
The need for visualizing complex 3D data in web environments has surged considerably in the past few years, in part thanks to the proliferation of sensors like LIDAR and RGBD cameras. New use cases, such as online dataset inspection and remote visualization are now an integral part of many tasks, requiring the crafting of ad-hoc tools, which often are cumbersome to use.
![Figure 3. Standalone visualization of a semantic segmentation model in a browser.](docs/images/web_visualizer.png)
In order to improve this situation, we introduce our new web-based visualization module, which enables 3D visualization from any browsers and any location. This module lets users run advanced rendering and visualization pipelines, both remote and locally through your web browser. All the power of CloudViewer’ rendering engine --including support for PBR materials, multiple lighting systems, 3D ML visualization, and many other features--, are now supported in your browser. This module also includes a Jupyter extension for interactive web-based visualization! This new feature allows you to run compute-intensive 3D processing in a dedicated server while visualizing the results remotely on any device through your browser.
![Figure 4. Visualization of a 3D model on a Jupyter notebook.](docs/images/jupyter_visualizer.png)

### Build System
Our pip packages now include support for CUDA 11.0, PyTorch 1.7.1, and TensorFlow 2.4.1 to enable RTX 3000 series devices. Please, notice that we provide custom PyTorch wheels for Linux to work around an incompatibility between CUDA 11, PyTorch, and extension modules such as CloudViewer-ML.

This release also brings new improved support for CUDA on Windows. Users can now build CUDA accelerated Python wheels for Windows. CloudViewer is now built with security options enabled by default.

We hope you find CloudViewer 0.13.0 exciting and useful. Happy coding!
Remember that you can reach out with questions, requests, or feedback through the following channels:

[e-mail](ludahai19@163.com)

[Documentation](https://asher-1.github.io/ACloudViewer/docs)

[Downloads](https://asher-1.github.io/ACloudViewer/downloads)


v3.7.0 (Asher) - 11/12/2020
----------------------

## ACloudViewer 3.7.0 Release Notes
We are excited to present ACloudViewer 3.7.0!

CloudViewer 0.3.7 introduces a brand new 3D Machine Learning module, nicknamed [CloudViewer-ML](https://github.com/Asher-1/CloudViewer-ML). CloudViewer-ML is an extension of your favorite library to bring support for 3D domain-specific operators, models, algorithms, and datasets. In a nutshell, users can now create new applications combining the power of 3D data and state-of-the-art neural networks! CloudViewer-ML is included in all the binary releases of CloudViewer 0.3.7.

CloudViewer-ML comes with support for [Pytorch +1.4](https://pytorch.org/) and [TensorFlow +2.2](https://www.tensorflow.org), the two most popular machine learning frameworks. The first iteration of this module features a 3D semantic segmentation toolset, including training and inference capabilities for [RandlaNet](https://arxiv.org/abs/1911.11236) and [KPConv](https://arxiv.org/abs/1904.08889). The toolset supports popular datasets such as [SemanticKITTI](http://semantic-kitti.org), [Semantic3D](http://www.semantic3d.net), 3D Semantic Parsing of Large-Scale Indoor Spaces S3DIS, [Toronto3D](https://arxiv.org/abs/2003.08284), [Paris-Lille-3D](https://npm3d.fr/paris-lille-3d) and [Electricity3D](https://asher-1.github.io/ACloudViewer/). CloudViewer-ML also provides a new model zoo compatible with Pytorch and TensorFlow, so that users can enjoy state-of-the-art semantic segmentation models without hassles.

We have endowed the new CloudViewer-ML module with a new data viewer tool. Users can now inspect their datasets and model’s predictions in an intuitive and simple way. This visualization tool includes support for Pytorch and TensorFlow frameworks and is fully customizable due to its Pythonic nature.

This viewer has been built upon the new visualization API, integrating the new Rendering and GUI modules. Thanks to the new visualization API, users can perform advanced rendering, fully programmatically from Python and C++. Users can also create slick GUIs with a few lines of Python code. Check out how to do this here.

- The CloudViewer app has also been extended to include the following features:

	- Support for FBX and glTF2 assets
	- Full support for PBR models.
	- CloudViewer 0.3.7 includes for the first time support for Linux ARM (64-bit) platforms. This has been a long-time requested 	feature that finally made it into the release. You can now enjoy all CloudViewer features, including our new rendering and visualization pipelines in OpenGL-enabled ARM platform.

[Breaking] Please, notice that the API and the structure of CloudViewer have changed considerably after an intense refactoring process. You will need to update your code to use the new namespaces. Please, check the full changelog and the documentation for further information.

We hope you find CloudViewer 0.3.7 exciting and useful. Happy coding!

Remember that you can reach out with questions, requests, or feedback through the following channels:

[e-mail](ludahai19@163.com)

[Discourse forum](https://asher-1.github.io/ACloudViewer/)

[Discord network](https://asher-1.github.io/ACloudViewer/)

The ACloudViewer team

- Legend:
	- [Added]: Used to indicate the addition of new features
	- [Changed]: Updates of existing functionalities
	- [Deprecated]: Functionalities / features removed in future releases
	- [Removed]: Functionalities/features removed in this release
	- [Fixed]: For any bug fixes
	- [Breaking] This functionality breaks the previous API and you need to check your code

- Installation and project structure
	- [Added] fetch Filament with CMake FetchContent (#2085)
	- [Added] speeds up compilation by caching 3rdparty downloads (#2155)
	- [Added] Show STATIC_WINDOWS_RUNTIME in cmake summary when configuring for Windows (#2176)
	- [Added] Move master releases to new bucket for lifecycle management (#2453)
	- [Added] added missing license header in ml module py files (#2333)
	- [Added] add vis namespace (#2394)
	- [Added] Devel wheels for users (#2429)
	- [Added] Build Filament on ARM64 (#2415)
	- [Changed] cmake: pickup python from PYTHON_EXECUTABLE or from PATH (#1923)
	- [Changed] avoid deduplication of the -gencode option (#1960)
	- [Changed] do not link main library when building the tf ops lib because of (#1981)
	- [Changed] do not use system jsoncpp (#2005)
	- [Changed] update Eigen to use the GitLab commit id (#2030)
	- [Changed] update formatter: clang-format-10, yapf 0.30.0 (#2149)
	- [Changed] disable CMP0104 warning (#2175)
	- [Changed] Build examples iteratively on Windows CI (#2199)
	- [Changed] simplify filament build-from-source (#2303)
	- [Changed] set cmake minimum to 3.15 to support generator expressions in (#2392)
	- [Changed] cmake 3.18 required for windows (#2435)
	- [Changed] ubuntu 20.04 build filament from source CI (#2438)
	- [Fixed] turobojpeg windows static runtime (#1876)
	- [Fixed] fix auto & warning (as error) for clang 10 (#1924)
	- [Fixed] Fix Eigen warning when using CUDA (#1926)
	- [Fixed] fix bug in import_3rdparty_library for paths without trailing '/' (#2084)
	- [Fixed] Fix tbb build (#2311)
	- [Fixed] Fix for cmake externalproject_add patch_command (#2431)
	- [Breaking] restructure project directory and namespace (#1970)
	- [Breaking] reorg: opend3d::gui -> cloudViewer::visualization::gui (#1979)
	- [Breaking] change folder case (#1993)
	- [Breaking] Reorg: Added namespace 'rendering' for visualization/rendering (#2002)
	- [Breaking] remove voxel_pooling namespace (#2014)
	- [Breaking] reorg: remove hash_* namespaces (#2025)
	- [Breaking] Rename GLHelper namespace (#2024)
	- [Breaking] Removed visualization::gui::util namespace (#2013) 
	- [Breaking] lower case "cloudViewer/3rdparty" intall dir (#2083)
	- [Breaking] refactor pybind namespace (#2249)
	- [Breaking] renamed torch python namespaces (#2330)
	- [Breaking] Move geometry to cloudViewer::t (#2403)
	- [Breaking] move io to cloudViewer::t (#2406)

- CORE features and applications
	- [Added] Add cleanup flag in TriangleMesh::select_by_index (#1883)
	- [Added] Orient normals using propagation on MST of Riemannian graph (#1895)
	- [Added] PointCloudIO: UnitTests and Benchmarks (#1891)
	- [Added] expose UniformTSDFVolume's origin in Python API (#1762)
	- [Added] cloudViewer_show_and_abort_on_warning(Core) (#1959)
	- [Added] ml-module (#1958)
	- [Added] add make check-cpp-style, apply-cpp-style (#2016)
	- [Added] ml op test code and torch reduce_subarrays_sum op (#2050)
	- [Added] CUDA header as system header for CMake 3.16 (#2058)
	- [Added] scalar support to more binary ops (#2093)
	- [Added] Tensor api demo (#2067)
	- [Added] Initial tensor-based pointcloud (#2074)
	- [Added] support Tensor.item() in pybind (#2130)
	- [Added] MKL integration with tests (#2128)
	- [Added] Linear algebra module (#2103)
	- [Added] rpc visualization interface (#2090)
	- [Added] Pick the color for all voxels when creating a dense VoxelGrid. (#2150)
	- [Added] Assimp Base integration (#2132)
	- [Added] ISS(Intrinsic Shape Signature) Keypoint Detection Module (#1966)
	- [Added] ask assimp to build zlib (#2188)
	- [Added] initial tensor-based image class (#2161)
	- [Added] Enable CI on Ubuntu 20.04 (focal) with CUDA on GCE (#2308)
	- [Added] ARM CI (#2414)
	- [Added] initial support for tensor-based mesh (#2167)
	- [Added] pybind for tpoincloud (#2229)
	- [Added] Add pybind for Application::PostToMainThread, fix grammar error in comment (#2237)
	- [Added] Tensor for custom object data types (#2244)
	- [Added] Nearest Neighbor module (#2207)
	- [Added] torch wrapper for voxel pooling (#2256)
	- [Added] Support cuda memory cacher (#2212)
	- [Added] ml-contrib subsample library (#2254)
	- [Added] python binding of NN class (junha/nn pybind) (#2246)
	- [Added] contrib neighbor search for ML ops (#2270)
	- [Added] GCE GPU CI docker (PyTorch + cuDNN) (#2211)
	- [Added] Re-add multithreaded performance improvements to ClassIO (#2230) 
	- [Added] torch continuous conv wrappers (#2287)
	- [Added] Support Float32 and Float64 neighbor search (#2241)
	- [Added] Layer interface for voxel_pooling op (#2322)
	- [Added] Fast compression mode for png writing (issue #846) (#2325)
	- [Added] Added pybinds for scene, fixed bug with CloudViewerScene and LOD (#2323)
	- [Added] NanoFlann Parallel Search (#2305)
	- [Added] XYZI format IO with tgeometry::PointCloud (#2356)
	- [Added] Support CPU/GPU hashmap (#2226)
	- [Added] OpenBLAS/LAPACK and support for ARM (#2205)
	- [Added] Added max error threshold (#2411)
	- [Added] Add function to compute the volume of a watertight mesh (#2407)
	- [Added] Ray/line to axis-aligned bounding box intersections (#2358)
	- [Added] IO wrapper for geometry::PointCloud -> t::geometry::PointCloud (#2462)
	- [Added] Nacho/robust kernels (#2425)
	- [Changed] test_color_map.py: adjust rtol to allow enough FP tolerance for OPENMP reordering; add .request to all import urllib (#1897)
	- [Changed] Refactor CMake buildsystem (#1782)
	- [Changed] Refactor pointcloud tests (#1925)
	- [Changed] expose poisson rec threads param (#2035) 
	- [Changed] TensorList refactoring and comparison tensor ops (#2066)
	- [Changed] updated internal fields of conv layers to ease debugging (#2104)
	- [Changed] speeds up legacy pointcloud converter (#2216)
	- [Changed] Update TriangleMeshSimplification.cpp (#2192)
	- [Changed] object-oriented dtype (#2208)
	- [Changed] use pybind11's gil management (#2278)
	- [Changed] use link target torch_cpu for cpu builds (#2292)
	- [Changed] make 3rdparty_tbb depend on ext_tbb (#2297)
	- [Changed] Update camera.cpp (#2312)
	- [Changed] Delay cuSOLVER and cuBLAS init so exceptions are transferred to Python. (#2319)
	- [Changed] convert noncontiguous tensors instead of throwing an exception. (#2354)
	- [Changed] Refector some image tests failing on arm simulator (#2393)
	- [Changed] Ensure C++ and Python units tests always run (#2428)
	- [Removed] disable CreateFromPointCloudPoisson test for macos (#2054)
	- [Removed] Remove looking for X11 on macOS (#2334)
	- [Removed] Remove unused variable from SolveJacobianSystemAndObtainExtrinsicMatrix (#2398)
	- [Removed] Nacho/remove openmp guards (#2408)
	- [Fixed] fix coord frame origin bug (#2034)
	- [Fixed] fix utility::LogXX {} escape problem (#2072)
	- [Fixed] Release Python GIL for fast multithreaded IO (#1936)
	- [Fixed] PointToPlane and ColoredICP only require target normal vectors. Fix #2075 (#2118)
	- [Fixed] fixed radius search op for torch (#2101)
	- [Fixed] fix windows python dtype convert (#2277) 
	- [Fixed] list pytorch device correctly for pytest (#2304)
	- [Fixed] Fix handling of 4 channel images on PNG export (#2326)
	- [Fixed] Fix for "symbol already registered" (#2324)
	- [Fixed] Slice out-of-range (#2317)
	- [Fixed] fix NanoFlannIndexHolderBase mem leak (#2340)
	- [Fixed] fix c_str() temp address warning (#2336)
	- [Fixed] fix required_gradient propagation for the offset parameter (#2350)
	- [Fixed] -bugfix for float extents for torch cconv layer (#2361)
	- [Fixed] Fix nvidia download error (#2423)
	- [Fixed] fix filament default CLANG_DEFAULT_CXX (#2424)

- Rendering and visualization
	- [Added] App: add option to material combobox to restore to original values from file (#1873)
	- [Added] Add support for PNG with alpha channel (#1886)
	- [Added] GUI: implements image widget (#1881)
	- [Added] GUI: added threading and loading dialog to app (#1896)
	- [Added] Integrates point cloud I/O progress into app loading progress bar (#1913)
	- [Added] Adds menu option on macOS to make CloudViewer viewer default for file types (#2031)
	- [Added] Implements python bindings for gui namespace (#2042)
	- [Added] Added gui::TreeView widget (#2081)
	- [Added] Adds ability to set button padding (#2082)
	- [Added] gui::TreeView now supports arbitrary widgets for its cells (#2105)
	- [Added] Added FBX to CloudViewerViewer dialog (#2204)
	- [Added] GUI changes for CloudViewer-ML visualization (#2177)
	- [Added] Enable transparency for lit material (#2239)
	- [Added] Add shader for materials with transparency (#2258)
	- [Added] Unconditionally take base color from MATKEY_COLOR_DIFFUSE (#2265)
	- [Added] Added unlitGradient shader for colormaps and LUT (#2263)
	- [Added] Expose method to update vertex attributes (#2282)
	- [Added] Added ability to change downsample threshold in CloudViewerScene (#2349)
	- [Added] Faster Filament geometry creation for TPointCloud (sometimes up to 90%) (#2351)
	- [Added] Better algorithm for downsampling (#2355)
	- [Added] Add bounding-box-only mode for rotation. (#2371)
	- [Added] Add "__visualization_scalar" handling to FilamentScene::UpdateGeometry (#2376)
	- [Added] Enable python to render to image (#2413)
	- [Added] Added ability to set the preferred with of gui::NumberEdit (#2373)
	- [Added] Expose caching related functions in Python (#2409)
	- [Added] TPointCloud support for new Scene class (#2213)
	- [Added] Downsample point clouds with by using a different index array (#2318)
	- [Added] Added unlitSolidColor shader (#2352)
	- [Added] Added special name for TPointCloud rendering to create UV arrays from scalar on C++ side (#2363)
	- [Added] Add has_alpha to pybind for Material (#2383)
	- [Added] Add alpha to baseColor of shader (and simplify some shader calculations) (#2396)
	- [Changed] update_progress callbacks for ReadPointCloud and WritePointCloud (#1907)
	- [Changed] only update single geometry in Visualizer::AddGeometry and Visualizer::RemoveGeometry (#1945)
	- [Changed] Updated Info.plist file for app to claim it edits and is the default type for the file associations. Also adds .pcd as a supported file type. (#2001)
	- [Changed] overload draw_geometries (#1997)
	- [Changed] Visualization refactor: CloudViewerViewer and rendering::Scene (#2125)
	- [Changed] Disable MTL file saving for OBJ files with no UVs and textures (issue #1974) (#2164)
	- [Changed] Upgrade CloudViewer to use Filament 1.8.1 (#2165)
	- [Changed] Improve UI responsiveness when viewing large models (#2384)
	- [Changed] Force scene redraw when layout changes (#2412)
	- [Fixed] Fix window showing buffer from last resize when a window is moved on macOS (#2076)
	- [Fixed] Fixed crash when create an autosizing window with no child windows (which would autosize to (0, 0), which doesn't go over well) (#2098)
	- [Fixed] Fixed hidpi on Linux (#2133)
	- [Fixed] Tell macOS that Python using GUI on macOS works like an app (#2143)
	- [Fixed] Fix GUI to build with Windows (#2153)
	- [Fixed] Model loading and rendering (#2194)
	- [Fixed] Fix rendering anomalies with ao/rough/metal texture (#2243)
	- [Fixed] Fix vis-gui.py not being able to load any geometry (#2273)
	- [Fixed] fix screen rendering in offscreen mode (#2257)
	- [Fixed] Fix 'All' option in file dialog in vis-gui.py (#2274)
	- [Fixed] Fix left side of checkboxes in a treeview on the left not being clickable (#2301)
	- [Fixed] Fix checkboxes in treeview not always redrawing when clicked (#2314)
	- [Fixed] Fix crash on Abandoned FBX model (#2339)
	- [Fixed] Fixes for UI anomalies caused by responsiveness changes (#2397)
	- [Fixed] Force redraw when menu visibility changes (#2416)
	- [Fixed] Fix Scene::SetBackgroundColor() not working if ShowSkybox() not previously called (#2452)
	- [Fixed] Caching Related Bug Fixes (#2451)
	- [Fixed] Clean up Filament to avoid crashes. (#2348)
	- [Removed] Eliminate union in MaterialParameter as it was being used incorrectly (#1879)

- Improvements
	- Update VTK Rendering Engine from QVTKWidgets to QVTKOpenGLNativeWidgets, faster!
	- Update rendering window when call removeFromDB function.
	- Simplify installation.
	- Support CUDA SpeedUp now!
	- Support Linux and Mac Platform now!
	- Better support for High DPI screens (4K) on Windows, Linux and Mac platforms!


v3.6.0 (Asher) - 12/10/2020
----------------------

- New features:
    - Edit > Clean > Voxel Sampling: to voxel sample point cloud with voxel size given by users
    - Edit > Mesh > Convex Hull: to compute convex hull for point cloud
    - Edit > Mesh > Poisson Reconstruction: to triangulation on point cloud given by users with poisson algorithm
    - Edit > Scalar Field > Import SF from file: to import scalar field data from file
    - Edit > Scalar Field > Filter by lables: to filter point clouds by labels in scalar field mode imported from file or exported from semantic annotation tools
    - New tool:
        - Tools > Segmentation > DBSCan Cluster
            - Cluster ccPointCloud using the RANSAC algorithm. Wrapper to Schnabel et al. library for automatic shape detection in point cloud, "Efficient RANSAC for Point-Cloud Shape Detection", Ruwen Schnabel, Roland Wahl and Reinhard Klein, in Computer Graphics Forum(June 2007), 26:2(214 - 226) http://cg.cs.uni-bonn.de/en/publications/paper-details/schnabel-2007-efficient/
            - Returns a list of ransac point labels and shape entity(ccGenericPrimitive)
        - Tools > Segmentation > Plane Segmentation
            - Segment ccPointCloud plane using the RANSAC algorithm
            - Returns the plane model ax + by + cz + d = 0 and the indices of the plane inliers
    - New Plugins:
        - qColorimetricSegmenter, The purpose of the plugin is to perform color segmentation.
            The available filters are RGB, HSV and scalar value filtering
        - qHoughNormals, Normal Estimation in Unstructured Point Clouds with Hough transform
        - qMPlane, MPlane is to perform normal distance measurements against a defined plane
            - Fit a plane through a point cloud by selecting at minimum 3 reference points. A scalarfield for visualizing the normal distance is created and applied automatically
            - Perform normal distance measurements against the plane
            - Save measurements as a .csv file
        - qMasonry, enables the segmentation of dense point clouds (principally from laser scanning) of masonry structures into their individual stones. The plugin contains two tools: one is for the automated segmentation of the point cloud into the wall's constitutive stones. The other one is to conduct this process manually either from scratch or (most commonly) to correct the errors of the automated tool (it's hard to create a perfect tool!)
            - qAutoSeg. The objective of this plugin is to automatically detect stones and mortar joints within a masonry wall, segmenting and saving the outcomes as distinct entities that can be later exploited independently. More information on the segmentation algorithm can be found in Valero et al.
            - qManualSeg. This plugin can be used to manually segment a point cloud of a masonry wall, or to correct and edit the segmentation of one that has been already subject to a previous segmentation process

- Improvements:
    - More efficient scalar field rendering strategies
    - Update rendering window when call removeFromDB function

- Changes:
    - Reconstruct CVCoreLib, CV_DB_LIB, ECV_IO_DB direction structure
    - Add CVAppCommon, CVPluginAPI and CVPluginStub modules
    - Reconstruct plugin Standard and IO module direction structure
    - Remove Contribs directory and put some third parties into plugins itself
    - add more python interfaces for custom geometry like primitives and some generic mesh and cloud geometry

- Bug fixes:
    - Repair primitives normals showing mode in OpenGL mode for python interface
    - Remove some dummy cmake steps and clearn cmakelist files
    - Auto seg plugin or manual seg plugin: at log time, the log file should not be created in software directory. should be as follows:
        - APS_log_timestamp_random.txt for auto seg plugin
        - MSP_log_timestamp_random.txt for manual seg plugin


v3.5.0 (Asher) - 06/08/2020
----------------------

- New features:
    - Headless rendering
    - Non-blocking visualization
    - Docker for cloudViewer
    - Refined build system
    - Fast global registration
    - Color map optimization
    - PyPi support
    - Changing Python package name: py3d -> cloudViewer
    - Many bug fixes
    - support jupyter interface in python mode
	- 3 methods to quickly change the coordinate system of one or several entities
		- Tools > Registration > Move bounding-box center to origin
		- Tools > Registration > Move bounding-box min corner to origin
		- Tools > Registration > Move bounding-box max corner to origin
	- Edit > Plane > Flip: to flip the selected planes
	- Edit > Plane > Compare: to compare the two selected planes (angle and relative distances)
	- Edit > Mesh > Flip triangles: to flip the triangles (vertices) in case they are defined in the wrong order
	- Tools > Distances > Cloud/Primitive Dist
		- Used to calculate distance to primitive shape (supports spheres, planes, cylinders, cones and boxes) rather than the mesh of that shape (more accurate results for spheres)
		planes are now optionally treated as bounded or unbounded.
		for cones this will not work with Snout mode cones.
	- New tool:
		- Edit > Normals > Export normals to SF(s) (or equivalently Edit > Scalar fields > Export normals to SF(s))
		- Command line argument: -NORMALS_TO_SFS (all dimensions are exported by default as 3 scalar fields)
	- Command line:
		- '-H_EXPORT_FMT' added to select format for hierarchy objects exported
		- The PCV tool can now be accessed via the command line:
			- Option '-PCV' (see https://www.cloudcompare.org/doc/wiki/index.php?title=Command_line_mode for sub-options)
			- Can be called on any number of clouds or meshes
			- (the tool was already accessible in V2.10, but in a very limited way)
		- RANSAC plugin support added, all parameters below are optional and can be added in any order, and will work on all clouds opened and already loaded when called
			- '-RANSAC' (main command)
				- EPSILON_ABSOLUTE - max distance to primitive
				- EPSILON_PERCENTAGE_OF_SCALE - max distance to primitive as a percentage of cloud scale 0.0-1.0 exclusive
				- BITMAP_EPSILON_PERCENTAGE_OF_SCALE - sampling resolution as a percentage of cloud scale 0.0-1.0 exclusive
				- BITMAP_EPSILON_ABSOLUTE - sampling resolution
				- SUPPORT_POINTS - min Support points per primitive
				- MAX_NORMAL_DEV - max normal deviation from the ideal shape normal vector [in Degrees]
				- PROBABILITY - probability that no better candidate was overlooked during sampling, the lower the better!
				- OUT_CLOUD_DIR - path to save detected shapes clouds to, current dir if unspecified
				- OUT_MESH_DIR - path to save detected shapes meshes to, current dir if unspecified
				- OUT_PAIR_DIR - path to save detected shapes clouds & meshes to, current dir if unspecified
				- OUT_GROUP_DIR - path to save all shapes and primitives to as a single file, current dir if unspecified
				- OUTPUT_INDIVIDUAL_SUBCLOUDS - output detected shapes clouds
				- OUTPUT_INDIVIDUAL_PRIMITIVES - output detected shapes meshes
				- OUTPUT_INDIVIDUAL_PAIRED_CLOUD_PRIMITIVE - output detected shapes clouds & meshes
				- OUTPUT_GROUPED - output all detected shapes clouds & meshes as single file
				- ENABLE_PRIMITIVE - each shape listed after this option will be searched for
					- Shapes are: PLANE, SPHERE, CYLINDER, CONE, TORUS
	    - '-NORMALS_TO_DIP': converts the loaded cloud normals to dip and dip direction (scalar fields)
	    - '-NORMALS_TO_SFS': converts the loaded cloud normals to 3 scalar fields (Nx, Ny and Nz)
		- '-REMOVE_RGB': to remove RGB colors (from all loaded entities, i.e. clouds or meshes)
		- '-REMOVE_Normals': to remove normals (from all loaded entities, i.e. clouds or meshes)
	    - The 1st Order Moment tool (Tools > Other > Compute geometric features) can now be accessed via
	    	the command line mode with option -MOMENT {kernel size}
	    	- Computes 1st order moment on all opened clouds and auto saved by default.
	    - The Feature tools (Tools > Other > Compute geometric features) can now be accessed via
    		the command line mode with option -FEATURE {type} {kernel size}
	    	- type is one of the following: SUM_OF_EIGENVALUES, OMNIVARIANCE, EIGENTROPY, ANISOTROPY, PLANARITY, LINEARITY, PCA1, PCA2, SURFACE_VARIATION, SPHERICITY, VERTICALITY, EIGENVALUE1, EIGENVALUE2, EIGENVALUE3.
	- 4 new default color scales:
		- Brown > Yellow
		- Yellow > Brown
		- Topo Landserf
		- High contrast

- Improvements:
    - Better support for High DPI screens (4K) on Windows
    - Both the local and global bounding-box centers are now displayed in the cloud properties (if the cloud has been shifted)
    - The PoissonRecon plugin now relies on the PoissonRecon V12 library
        - new algorithm
        - option to set the final 'resolution' instead of the octree depth
    - Align (Point-pair based registration) tool
        - can now be used with several entities (both several aligned and several reference entities)
        - option to pick the center of sphere entities as registration point(CC will ask whether to use the sphere center or not when picking a point anywhere on a sphere entity)
    - All parameters should now be properly remembered from one call to the other (during the same session)
    - The current box/slice position can now be exported (resp. imported) to (resp. from) the clipboard via the 'Advanced' menu
    - Command line tool:
        - The C2M_DIST command (Cloud-to-Mesh distances) can now be called with 2 meshes as input. In this case the first mesh vertices are used as compared cloud
        - New suboption for the -O -GLOBAL_SHIFT option: 'FIRST'
            To use the first encountered (non null) global shift for all loaded entities (must be defined for all entities nevertheless ;)
        - The CROP command will now remove the input cloud if it's totally 'cropped out' (instead of leaving the full original cloud loaded)
        - The 'FWF_O' command (to load LAS files with associated waveform data) now properly supports the '-GLOBAL_SHIFT' option
        - No more popup will appear when loading a raster file via the command line mode in SILENT mode (raster is never loaded as a textured quad, and invalid points are always ignored and not loaded)
        - One can now use the 'auto' value for the radius value input after -OCTREE_NORMALS to automatically guess the normal computation radius
    - Graphical segmentation:
        - points are now exclusively segmented inside/outside the frustum
    - Plugins:
        - plugins may now be enabled/disabled in the plugin info window
        - to take effect, ACloudViewer must be restarted
        - all plugins are still available on the command line
    - PCD now supports loading more field types (16 bit signed and unsigned, 32 bit unsigned, 64 bit floating point)
    - OBJ files:
        - we now correctly handle faces with more than 4 vertices! (they should be properly tessellated)
        - support of escaped lines ('\' at the end of the line)
        - now accepts MTL files with the 'Tf' keyword (well, CC just ignores it and doesn't complain about a wrong MTL file anymore ;)
        - enhanced progress report (thanks to https://gitlab.com/Epic_Wink)
    - M3C2:
        - the computation speed should be improved when using a small projection radius (smarter selection of the octree level)
    - LAS files:
        - the standard LAS Filter now handles the OVERLAP classification bit (for point format >= 6)
        - improved/fixed management of classification and classification flags
        - LAS offset (chosen at saving time) should be a little bit smarter:
            - CC will try to keep the previous one, or use the bounding-box min corner ONLY if the coordinates are too large
            - CC won't use the previous scale if it is too small for the current cloud
            - the 'optimal' scale is simpler (round values + the same for all dimensions)
        - The LAS 1.3/1.4 filter (Windows only) has been improved:
            - option to save any scalar field as extra bytes (and load extra bytes as scalar fields)
            - proper minor version setting
            - proper header size
            - using the latest version of LASlib with proper management of UTF8/UTF16 ('foreign') characters
    - ASCII files:
        - now allows mixed white space (spaces / tabs)
        - the ASCII load dialog option has now an option to load numerical values with a comma as digit separator ('use comma as decimal character' checkbox)
    - Unroll
        - ability to set the start and stop angles for the cone unrolling options
        - ability to unroll meshes
        - new unrolling mode: 'Straightened cone' (the previous one has been renamed 'Straightened cone (fixed radius)'). This new mode unrolls the cone as a cylinder but with a varying radius
    - The 'Straightened cone' options are now using the real curvilinear abscissa (0 = cone apex)
    - Tools > Others > Compute geometric features
        - option to compute the 1st moment added
        - option to compute the 1st, 2nd and 3rd eigenvalues added
    - SBF files
        - format slightly updated to accommodate with scalar fields 'shift' (backward compatibility maintained)
        - format description is here: https://www.cloudcompare.org/doc/wiki/index.php?title=SBF

- Changes:
    - Command line tool:
        - The `-FBX_EXPORT_FMT` command is now split. Use `-FBX -EXPORT_FMT`
    - Plugins:
        - The I/O plugin interface has changed, so if you have your own I/O plugins, you will need to update them
            - The interface name changed from `ccIOFilterPluginInterface` to `ccIOPluginInterface`
            - The `ccIOPluginInterface::getFilter()` method was removed in favour of `ccIOPluginInterface::getFilters()`
            - The `FileIOFilter` base class now takes a struct as an argument containing all the static info about a filter - extensions, features (import/export), etc.. See `FooFilter` in the `ExampleIOPlugin` and the comments in `FileIOFilter::FilterInfo`
            - The use of `FileIOFilter::FilterInfo` means that the following virtual functions in I/O filters are no longer virtual/required:
                - importSupported
                - exportSupported
                - getFileFilters
                - getDefaultExtension
                - canLoadExtension
        - The GL plugin interface has changed, so if you have your own GL plugins, you will need to update them
            - The interface name changed from `ccGLFilterPluginInterface` to `ccGLPluginInterface`
    - CC will now handle external matrices (loaded or input via the 'Edit > Apply Transformation' tool) with a 16th component different than 0
        (this 16th component will be considered as the inverse scale)
    - Attempt to improve gamepads detection/connection

- Bug fixes:
	- repair ccPlane Entity bounding box showing bugs and normal vector showing bugs
	- LAS classification flags were not always properly extracted/saved by the standard LAS filter (depending on the point format)
	- Trace Polyline tool: when changing the OpenGL camera position while tracing a polyline AND using oversampling, strange spikes could appear
	- The Unroll dialog was not enabling all the apex coordinate fields after switching from Cylinder to Cone mode
	- The Clipping-box tool 'edit' dialog would sometimes move the box in an unexpected way when opening and closing it without making any change
	- M3C2: the 'subsampling' option was not properly restored when loading the parameters from a file (if 'SubsampleEnabled = false')
	- Orienting normals with a sensor position could lead to a crash
	- Shapefile: at export time, the SHX file (created next to the SHP file) was malformed
		- this prevented loading the file in most GIS tools
		- polylines were mistakenly exported as polygons
	- SRS (Spatial Reference System) information could be lost when loading LAS files
	- The cartesian bounding-box of exported E57 files was wrongly expressed in the file-level coordinate system (instead of the local one)
	- Data could be lost when merging two clouds with FWF data
	- When VBOs were activated with an ATI card, ACloudViewer could crash (because ATI only supports 32bit aligned VBOs :p)
	- The LAS 1.3/1.4 filter was not compressing files with a minor case 'laz' extension :(
	- The iteration stop criteria has been changed in the CSF plugin to fix a small bug

v3.4.0 (Asher) - (in development)
----------------------

- Enhancements:
    - Speed up the Fit Sphere tool and point picking in the Registration Align (point pairs picking) tool
    - Translation:
        - new (argentinian) Spanish translation

- Bug fixes:
        - the 'EXTRACT_VERTICES' option was actually deleting the extracted vertices right after extracting them, causing a crash when trying to access them later :| (#847)
        - fix handling of SF indices in SF_ARITHMETIC and COMMAND_SF_OP
        - the COMMAND_ICP_ROT option of the ICP command line tool was ignored (#884)
        - when loading a BIN file from the command line, only the first-level clouds were considered
    - Fix loading LAS files with paths containing multi-byte characters when using PDAL (#869)
    - When saving a cloud read from LAS 1.0 let PDAL choose the default LAS version (#874)
    - Fix potential crash or use of incorrect data when comparing clouds (#871)
    - Fix potential crash when quitting or switching displays
    - Quitting the "Section extraction tool" (and probably any tool that uses a temporary 3D view, such as the Align tool) would break the picking hub mechanism (preventing the user from picking points typically) (#886)
    - Fix the camera name being displayed in the wrong place (#902)
    - The layers management of the Rasterize tool was partially broken
    - the C2C/C2M distance computation tool called through the command line was always displaying progress dialogs even in SILENT mode
    - the ICP registration tool called through the command line was always displaying progress dialogs even in SILENT mode
    - Fix potential crash with qCSF (see github issue #909)
    - In some cases, the (subsampled) core points cloud was not exported and saved at the end of the call to M3C2 through the command line
    - Some points were incorrectly removed by the 'Clean > Noise filer' method (parallelism issue)
    - The radius was not updated during the refinement pass of the Sphere fitting algorithm (i.e. the final radius was not optimal)

v3.3.0 (Asher) - 24/02/2019
----------------------

- Bug fixes:
    - Rasterize tool:
        - interpolating empty cells with the 'resample input cloud' option enabled would make CC crash
        - change layout so it works better on lower-resolution monitors
    - Command line:
        - the 'EXTRACT_VERTICES' option was not accessible
        - calling the -RASTERIZE option would cause an infinite loop
        - the Global Shift & Scale information of the input cloud was not transferred to the output cloud of the -RASTERIZE tool
    - glitch fix: the 3D window was not properly updated after rendering the screen as a file with a zoom > 1
    - glitch fix: the name of the entity was not displayed at the right place when rendering the screen as a file with a zoom > 1
    - the Surface and Volume Density features were potentially outputting incorrect values (the wrong source scalar field was used when applying the dimensional scale!)
    - the chosen octree level could be sub-optimal in some very particular cases
    - E57 pinhole images:
        - fix sensor array information (it was displaying total image size for the width of the image)
        - fix pixel width & height

- Translations:
    - updated Russian translation (thanks to Eugene Kalabin)
    - added Japanese translation (thanks to the translators at CCCP)

- macOS Note:
    - I (Andy) had to update ffmpeg, which is used by the animation plugin, for this patch release. Normally I would wait for 2.11, but homebrew changed their policies and started including everything in their build, so I can no longer use it. The good news is that compiling ffmpeg myself and statically linking shaves about 30 MB off the size of ACloudViewer.app...
    - it has been reported that this fixes a potential crash in ffmpeg's libavutil.56.dylib

v3.2.0 (Asher) - 01/16/2019
----------------------

- Bug fixes:

  - writing E57 files was broken
  - an exception was being thrown when you close CC after saving an ASCII file (#834)

v3.1.0 (Asher) - 01/06/2019
----------------------

- New features:
    - Edit > Polyline > Sample points
        - to regularly samples points on one or several polylines
    - New set of geometrical features to compute on clouds:
        - Tools > Other > Compute geometric features
        - features are all based on locally computed eigen values:
            - sum of eigen values
            - omnivariance
            - eigenentropy
            - anisotropy
            - planarity
            - linearity
            - PCA1
            - PCA2
            - surface variation
            - sphericity
            - verticality
        - most of the features are defined in "Contour detection in unstructured 3D point clouds", Hackel et al, 2016
    - Localization support
        - Display > Language translation
        - currently supported languages:
            - English (default)
            - Brazilian portuguese (partial)
            - French (very partial)
            - Russian (partial)
        - volunteers are welcome: https://www.CLOUDVIEWER .org/forum/viewtopic.php?t=1444

- Enhancements:
    - Roughness, Density and Curvature can now all be computed via the new 'Tools > Other > Compute geometric features' menu
        (Approx density can't be computed anymore)
    - Global Shift & Scale dialog
        - new option "Preserve global shift on save" to directly control whether the global coordinates should be preserved
            at export time or simply forgotten
    - The 'Display > Lock vertical rotation' option has been renamed 'Display > Lock rotation about an axis' (Shortcut: L)
        - CC will now ask for the rotation axis to be locked (default: Z)
    - The M3C2 plugin can now be called from the command line:
        - the first time you'll need the configuration file saved with the GUI tool
            (Use the 'Save parameters to file' button in the bottom-left corner of the M3C2 dialog --> the floppy icon)
        - then load 2 files (cloud 1 and cloud2)
        - optionally load a 3rd cloud that will be used as core points
        - and eventually call the -M3C2 option with the parameter file as argument:
            ACloudViewer -O cloud1 -O cloud2 (-O core_points) -M3C2 parameters_file
        - new option to use the core points cloud normals (if any)
    - The Canupo plugin is now open-source!
        - Thanks (once again) to Dimitri Lague for this great contribution
        - the code is here: https://github.com/ACloudViewer/ACloudViewer/tree/master/plugins/core/qCanupo
    - The "Classify" option of the Canupo plugin can now be called from the command line:
        - you'll need a trained classifier (.prm file)
        - main option: -CANUPO_CLASSIFY classifier.prm
        - confidence threshold:
            - -USE_CONFIDENCE {threshold} (threshold must be between 0 and 1)
            - (use the 'SET_ACTIVE_SF' after loading a cloud to set the active scalar field if
                you want it to be used to refine the classification)
        - syntax:
            ACloudViewer -O cloud1 ... -O cloudN -CANUPO_CLASSIFY (-USE_CONFIDENCE 0.9) classifier.prm
    - Labels can now be imported from ASCII files:
        - new column role in the ASCII loading dialog: "Labels"
        - labels can be created from textual or numerical columns
        - one "2D label" entity is created per point (don't try to load too many of them ;)
        - labels are displayed in 3D by default (i.e. next to each point), but they can also be displayed in 2D (see the dedicated check-box)
    - FBX units:
        - default FBX units are 'cm'
        - if a FBX file with other units is imported, CC will now store this information as meta-data and will set it correctly
            if the corresponding meshes are exported as FBX again
    - Command line mode:
        - scalar field convert to RGB:
            - '-SF_CONVERT_TO_RGB {mixWithExistingColors bool}'
        - scalar field set color scale:
            - '-SF_COLOR_SCALE {filename}'
        - extract all loaded mesh vertices as standalone 'clouds' (the mesh is discarded)
            - '-EXTRACT_VERTICES'
        - remove all scan grids
            - '-REMOVE_SCAN_GRIDS'
        - new sub-option of 'SAVE_CLOUDS' to set the output filename(s) (e.g. -SAVE_CLOUDS FILE "cloud1.bin cloud2.bin ..."
        - new options for the 'OCTREE_NORMALS' (thanks to Michael Barnes):
            - '-ORIENT' to specify a default orientation hint:
                - PLUS_ZERO
                - MINUS_ZERO
                - PLUS_BARYCENTER
                - MINUS_BARYCENTER
                - PLUS_X
                - MINUS_X
                - PLUS_Y
                - MINUS_Y
                - PLUS_Z
                - MINUS_Z
                - PREVIOUS
            - '-MODEL' to specify the local model:
                - LS
                - TRI
                - QUADRIC
    - Unroll tool:
        - the cylindrical unrolling can be performed inside an arbitrary angular range (between -3600 and +3600 degrees)
        - this means that the shape can be unrolled on more than 360 degrees, and from an arbitrary starting orientation
    - New options (Display > Display options):
        - the user can now control whether normals should be enabled on loaded clouds by default or not (default state is now 'off')
        - the user can now control whether load and save dialogs should be native ones or generic Qt dialogs
    - Normals:
        - ergonomics of 'Normals > compute' dialog have been (hopefully) enhanced
        - normals can now be oriented toward a sensor even if there's no grid associated to the point cloud
        - the Normal Orientation algorithm based on the Minimum Spanning Tree now uses much less memory (~1/10)
    - PCV:
        - the PCV plugin can now be applied on several clouds (batch mode)
    - LAS I/O:
        - ACloudViewer can now read and save extra dimensions (for any file version) - see https://github.com/ACloudViewer/ACloudViewer/pull/666
    - E57:
        - the E57 plugin now uses [libE57Format] (https://github.com/asmaloney/libE57Format) which is a fork of the old E57RefImpl
        - if you compile ACloudViewer with the E57 plugin, you will need to use this new lib and change some CMake options to point at it - specifically **OPTION_USE_LIBE57FORMAT** and **LIBE57FORMAT_INSTALL_DIR**
        - the E57 plugin is now available on macOS
    - RDS (Riegl)
        - the reflectance scalar field read from RDS file should now have correct values (in dB)
    - SHP:
        - improved support thanks to T. Montaigu (saving and loading Multipatch entities, code refactoring, unit tests, etc.)
    - Cross section tool:
        - can now be started with a group of entities (no need to select the entities inside anymore)
        - produces less warnings
    - Plugins (General):
        - the "About Plugins" dialog was rewritten to provide more information about installed plugins and to include I/O and GL plugins
        - [macOS] the "About Plugins..." menu item was moved from the Help menu to the Application menu
        - added several fields to the plugin interface: authors, maintainers, and reference links
        - I/O plugins now have the option to return a list of filters using a new method *getFilters()* (so one plugin can handle multiple file extensions)
        - moved support for several less frequently used file formats to a new plugin called qAdditionalIO
            - Snavely's Bundler output (*.out)
            - Clouds + calibrated images [meta][ascii] (*.icm)
            - Point + Normal cloud (*.pn)
            - Clouds + sensor info. [meta][ascii] (*.pov)
            - Point + Value cloud (*.pv)
            - Salome Hydro polylines (*.poly)
            - SinusX curve (*.sx)
            - Mensi Soisic cloud (*.soi)
    - Misc:
        - some loading dialogs 'Apply all' button will only apply to the set of selected files (ASCII, PLY and LAS)
        - the trace polyline tool will now use the Global Shift & Scale information of the first clicked entity
        - when calling the 'Edit > Edit Shift & Scale' dialog, the precision of the fields of the shift vector is now 6 digits
            (so as to let the user manually "geo-reference" a cloud)
        - the ASCII loading dialog can now load up to 512 columns (i.e. almost as many scalar fields ;). And it shouldn't become huge if
            there are too many columns or characters in the header line!

- Bug fixes:
    - subsampling with a radius dependent on the active scalar field could make CC stall when dealing with negative values
    - point picking was performed on each click, even when double-clicking. This could actually prevent the double-click from
        being recognized as such (as the picking could be too slow!)
    - command line mode: when loading at least two LAS files with the 'GLOBAL_SHIFT AUTO' option, if the LAS files had different AND small LAS Shift
    - point picking on a mesh (i.e. mainly in the point-pair based registration tool) could select the wrong point on the triangle, or even a wrong triangle
    - raster I/O: when importing a raster file, the corresponding point cloud was shifted of half a pixel
    - the RASTERIZE command line could make CC crash at the end of the process
    - hitting the 'Apply all' button of the ASCII open dialog would not restore the previous load configuration correctly in all cases
        (the header line may not be extracted the second time, etc.)
    - align tool: large coordinates of manually input points were rounded off (only when displayed)
    - when applying an orthographic viewport while the 'stereo' mode is enabled, the stereo mode was broken (now a warning message is displayed and
        the stereo mode is automatically disabled)
    - the global shift along vertical dimension (e.g. Z) was not applied when exporting a raster grid to a raster file (geotiff)
    - the 2.5D Volume calculation tool was ignoring the strategy for filling the empty cells of the 'ceil' cloud (it was always using the 'ground' setting)
    - [macOS] fixed the squished text in the Matrix and Axis/Angle sections of the transformation history section of the properties
    - [macOS] fixed squished menus in the properties editor
    - the application options (i.e. only whether the normals should be displayed or not at loading time) were not saved!
    - DXF files generated by the qSRA plugin were broken (same bug as the DXF filter in version 2.9)
    - the OCTREE_NORMALS command was saving a file whatever the state of the AUTO_SAVE option
    - the Align tools could make CC crash when applying the alignment matrix (if the octree below the aligned entity was visible in the DB tree)
    - the clouds and contour lines generated by the Rasterize tool were shifted of half a cell
    - in some cases, merging a mesh with materials with a mesh without could make CC crash
    - command line mode: the VOLUME command parser would loop indefinitely if other commands were appended after its own options + it was ignoring the AUTO_SAVE state
    - some files saved with version 2.6 to 2.9 and containing quadric primitives or projective camera sensors could not be loaded properly since the version 2.10.alpha of May 2018
    - for a mysterious reason, the FWF_SAVE_CLOUDS command was not accessible anymore...
    - when computing C2C distances, and using both a 2.5D Triangulation local model and the 'split distances along X, Y and Z' option, the split distances could be wrong in some times

v2.0.0 (Asher) - 11/03/2019
----------------------

- Enhancements:
    - Primitive factory
        - sphere center can now be set before its creation (either manually, or via the clipboard if the string is 'x y z')

- Bug fixes:

	* DXF export was broken (styles table was not properly declared)
	* PLY files with texture indexes were not correctly read

v1.0.0 (Asher) - 10/22/2019
----------------------

- New features:
    - New plugin: qCompass
        - structural geology toolbox for the interpretation and analysis of virtual outcrop models (by Sam Thiele)
        - see http://www.CLOUDVIEWER .org/doc/wiki/index.php?title=Compass_(plugin)
    - 3D view pivot management:
        - new option to position the pivot point automatically on the point currently at the screen center (dynamic update)
            (now the default behavior, can be toggled thanks to the dedicated icon in the 'Viewing tools' toolbar or the 'Shift + P' shortcut)
        - double clicking on the 3D view will also reposition the pivot point on the point under the cursor
        - the state of this option is automatically saved and restored when CC starts
    - New tool to import scalar fields from one cloud to another: 'Edit > SFs > Interpolate from another entity'
        - 3 neighbor extraction methods are supported (nearest neighbor, inside a sphere or with a given number of neighbors)
        - 3 algorithms are available: average, median and weighted average
    - New sub-menu 'Tools > Batch export'
        - 'Export cloud info' (formerly in the 'Sand-box' sub-menu)
            - exports various pieces of information about selected clouds in a CSV file
            - Name, point count, barycenter
            - for each scalar field: name, mean value, std. dev. and sum
        - 'Export plane info'
            - exports various pieces of information about selected planes in a CSV file
            - Name, width, height, center, normal, dip and dip direction
    - New interactor to change the default line width (via the 'hot zone' in the upper-left corner of 3D views)
    - New option: 'Display > Show cursor coordinates'
        - if activated, the position of the mouse cursor relatively to the 3D view is constantly displayed
        - the 2D position (in pixels) is always displayed
        - the 3D position of the point below the cursor is displayed if possible
    - New shortcut: P (pick rotation center)

- Enhancements:
    - When a picking operation is active, the ESC key will cancel it
    - qBroom plugin:
        - now has a wiki documentation: https://asher-1.github.io/ACloudViewer/docs
    - qAnimation plugin:
        - new output option 'zoom' (alternative to the existing 'super resolution' option)
        - the plugin doesn't spam the Console at each frame if the 'super resolution' option is > 1 ;)
    - M3C2 plugin:
        - "Precision Maps" support added (as described in "3D uncertainty-based topographic change detection with SfM
            photogrammetry: precision maps for ground control and directly georeferenced surveys" by James et al.)
        - Allows for the computation of the uncertainty based on precision scalar fields (standard deviation along X, Y and Z)
            instead of the cloud local roughness
    - 'Unroll' tool:
        - new cone 'unroll' mode (the true 'unroll' mode - the other one has been renamed 'Straightened cone' ;)
        - option to export the deviation scalar-field (deviation to the theoretical cylinder / cone)
        - dialog parameters are now saved in persistent settings
    - Plugins can now be called in command line mode
        (the 'ccPluginInterface::registerCommands' method must be reimplemented)
        (someone still needs to do the job for each plugin ;)
    - Trace polyline tool
        - the tool now works on meshes
        - Holding CTRL while pressing the right mouse button will pan the view instead of closing the polyline
        - new 'Continue' button, in case the user has mistakenly closed the polyline and wants to continue
    - Command line mode
        - the Rasterize tool is now accessible via the command line:
            - '-RASTERIZE -GRID_STEP {value}'
            - additional options are:
                - VERT_DIR {0=X/1=Y/2=Z} - default is Z
                - EMPTY_FILL {MIN_H/MAX_H/CUSTOM_H/INTERP} - default is 'leave cells empty'
                - CUSTOM_HEIGHT {value} - to define the custom height filling value if the 'CUSTOM_H' strategy is used (see above)
                - PROJ {MIN/AVG/MAX} - default is AVG (average)
                - SF_PROJ {MIN/AVG/MAX} - default is AVG (average)
                - OUTPUT_CLOUD - to output the result as a cloud (default if no other output format is defined)
                - OUTPUT_MESH - to output the result as a mesh
                - OUTPUT_RASTER_Z - to output the result as a geotiff raster (altitudes + all SFs by default, no RGB)
                - OUTPUT_RASTER_RGB - to output the result as a geotiff raster (RGB)
                - RESAMPLE - to resample the input cloud instead of generating a regular cloud (or mesh)
            - if OUTPUT_CLOUD and/or OUTPUT_MESH options are selected, the resulting entities are kept in memory.
                Moreover if OUTPUT_CLOUD is selected, the resulting raster will replace the original cloud
        - 2.5D Volume Calculation tool
            - '-VOLUME -GRID_STEP {...} etc.' (see the wiki for more details)
        - Export coord. to SF
            - '-COORD_TO_SF {X, Y or Z}'
        - Compute unstructured cloud normals:
            - '-OCTREE_NORMALS {radius}'
            - for now the local model is 'Height Function' and no default orientation is specified
        - Clear normals
            - '-CLEAR_NORMALS'
        - New mesh merging option
            - '-MERGE_MESHES'
        - Compute mesh volume:
            - '-MESH_VOLUME'
            - optional argument: '-TO_FILE {filename}' to output the volume(s) in a file
        - LAS files:
            - when loading LAS files without any specification about Global Shift, no shift will be applied, not even the LAS file internal 'shift' (to avoid confusion)
            - however, it is highly recommanded to always specifiy a Global Shift (AUTO or a specific vector) to avoid losing precision when dealing with big coordinates!
        - Other improvements:
            - the progress bar shouldn't appear anymore when loading / saving a file with 'SILENT' mode enabled
            - the ASCII loading dialog shouldn't appear anymore in 'SILENT' mode (only if CC really can't guess anything)
            - the default timestamp resolution has been increased (with milliseconds) in order to avoid overwriting files
                when saving very small file (too quickly!)
    - Rasterize tool
        - contour lines generation is now based on GDAL (more robust, proper handling of empty cells, etc.)
        - new option to re-project contour lines computed on a scalar field (i.e. a layer other than the altitudes)
            on the altitudes layer
        - the grid step bounds have been widened (between 1E-5 and 1E+5)
    - Edit > SF > Compute Stat. params
        - the RMS of the active SF is now automatically computed and displayed in the Console
    - PLY I/O filter
        - now supports quads (quads are loaded as 2 triangles)
    - DXF I/O filter
        - now based on dxflib 3.17.0
        - point clouds can now be exported to DXF (the number of points should remain very limited)
        - see fixed bugs below
    - LAS I/O filter
        - the 'Spatial Reference System' of LAS files is now stored as meta-data and restored
            when exporting the cloud as a LAS/LAZ file
    - [Windows] qLAS_FWF:
        - the plugin (based on LASlib) can now load most of the standard LAS fields
        - the plugin can now save files (with or without waveforms)
        - the plugin can now be called in command line mode:
            - FWF_O: open a LAS 1.3+ file
            - FWF_SAVE_CLOUDS: save cloud(s) to LAS 1.3+ file(s) (options are 'ALL_AT_ONCE' and 'COMPRESSED' to save LAZ files instead of LAS)
    - New method: 'Edit > Waveforms > Compress FWF data'
        - To compress FWF data associated to a cloud (useful after a manual segmentation for instance
            as the FWF data is shared between clouds and remains complete by default)
        - Compression is done automatically when saving a cloud with the 'LAS 1.3 / 1.4' filter (QLAS_FWF_IO_PLUGIN)
            (but it's not done when saving the entity as a BIN file)
    - Oculus support
        - CC now displays in the current 3D view the mirror image of what is displayed in the headset
        - using SDK 1.15
    - Point List Picking tool
        - the list can now be exported as a 'global index, x, y, z' text file
    - Scale / Multiply dialog:
        - new option to use the same scale for all dimensions
        - new option to apply the scale to the 'Global shift' (or not)
    - New Menu Entry: 'Edit > Grid > Delete scan grids'
        - scan grids associated to a cloud can now be deleted (to save space when saving the cloud to a BIN file for instance)
    - qEllipser plugin:
        - option to export the image as a (potentially scaled) point cloud
    - Normal computation tool:
        - new algorithm to compute the normals based on scan grids (faster, and more robust)
        - the 'kernel size' parameter is replaced by 'the minimum angle of triangles' used in the internal triangulation process
        - Plane and Quadric modes will now automatically increase the radius adaptively to reach a minimum number of points and to avoid creating 'zero' (invalid) normals
    - Edit the scalar value of a single point
        - create a label on the point (SHIFT + click)
        - make sure a scalar field is active
        - right click on the label entry in the DB tree and select 'Edit scalar value'
    - Merge (clouds)
        - new option to generate a scalar field with the index of the original cloud for each point
    - Other
        - color scales are now listed in alphabetical order
        - polylines exported from the 'Interactive Segmentation' tool will now use the same Global Shift as the segmented entity(ies)
        - when changing the dip and dip direction of plane parallel with XY, the resulting plane shouldn't rotate in an arbitrary way anymore
        - the filter and single-button plugin toolbars are now on the right side of the window by default (to reset to the default layouts, use "reset all GUI element positions" at the bottom of the Display menu)
        - the Plane edition dialog now lest the user specify the normal plane in addition to its dip and dip direction
        - new 'Clone' icon with a colored background so as to more clearly spot when the icon is enabled (Nyan sheep!)
        - now using PoissonRecon 9.011
        - the default maximum point size and maximum line width increased to 16 pixels

- Bug fixes:
    - STL files are now output by default in BINARY mode in command line mode (no more annoying dialog)
    - when computing distances, the octree could be modified but the LOD structure was not updated
        (resulting in potentially heavy display artifacts)
    - glitch fix: the 'SF > Gradient' tool was mistakenly renaming the input scalar field ('.gradient' appended)
    - glitch fix: the picking process was ignoring the fact that meshes could be displayed in wireframe mode (they are now ignored in this case)
    - command line 'CROSS_SECTION' option: the repetition of the cuts (<RepeatDim> option) could be incomplete in some cases (some chunks were missing)
    - raster loading: rasters loaded as clouds were shifted of half a pixel
    - the 'Edit > Sensors > Camera > Create' function was broken (input parameters were ignored)
    - merging clouds with FWF data would duplicate the waveforms of the first one
    - invalid lines in ASCII (text) files could be considered as a valid point with coordinates (0, 0, 0)
    - Point-pair based alignment tool:
        - extracting spheres on a cloud with Global Shift would create the sphere in the global coordinate system instead of the local one (i.e. the sphere was not visible)
        - deleting a point would remove all the detected spheres
    - The FARO I/O plugin was associating a wrong transformation to the scan grids, resulting in weird results when computing normals or constructing a mesh based on scan grids
    - When editing only the dip / dip direction of a plane, the rotation was not made about the plane center
    - qSRA plugin: profile polyline automatically generated from cylinders or cone were shifted (half of the cylinder/cone height), resulting in a 'shifted' distance map
        (half of the cloud was 'ignored')
    - DXF export
        - the I/O filter was mistakenly exporting the vertices of polylines and meshes as separate clouds
        - the I/O filter was not exporting the shifted point clouds at the right location
    - Render to file:
        - when the 'draw rounded points' option was enabled, pixel transparency could cause a strange effect when exported to PNG images
    - Octree rendering:
        - the 'Cube' mode was not functional
        - the 'Point' mode with normals was not functional
