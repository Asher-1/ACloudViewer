# Python wheel integration and visualization gate

Read for every new inference task, model-family extension, Python option/result
change, or wheel visualization/lifecycle change. Extends the parent skill's
integration surfaces; creates no second model catalog or acceptance system.

## Owners and dependency direction

- `core/AICore/` — inference, public C ABI, device admission, models, assets,
  samples, recipes. One monolithic runtime; never depends on CloudViewer,
  pybind, GUI, app or plugins.
- `libs/cloudViewer/aicore/<task>/` — C++ RAII sessions and owned typed results
  from public AICore headers only. Share `common/` result types only when
  several tasks consume one contract.
- `libs/Python/pybind/aicore/<task>/` — Python conversion/registration in the
  existing CMake list and `aicore.cpp`; register shared result types before
  sessions. No second extension or task runtime library.
- `python/cloudViewer/_aicore_examples.py` plus native recipes — installed
  batch execution/selection; examples and tests consume them.
- `examples/Python/aicore/` — task presentation, reusing `_common.py`,
  `image_visualization.py`, `geometry_visualization.py`, `visualize_results.py`
  and `examples/Python/visualization/` precedents.

References: `libs/cloudViewer/aicore/README.md`,
`examples/Python/aicore/README.md`, `python/test/aicore/README.md`.
`core/AICore/docs/PYTHON_BINDINGS_DESIGN.md` is proposal text, not proof of
implementation. Do not copy inventories or frozen acceptance counts here.

## Required task and parameter inventory

Compare the public C header against facade, Python constructor/methods/result
bindings, native recipe modes, example CLI and visualization. Give every
user-facing option and typed output — architecture-specific fields, optional
stages, stateful operations — one disposition: **bound**, **native-only (with
reason)** or **missing**.

- Debug dumps and profiling need not become product flags; backend/numerical
  settings that change inference semantics must not disappear silently.
- Every upstream default, preset/mode matrix and official preprocessing choice
  gets a disposition via [upstream-behavior-parity.md](upstream-behavior-parity.md).
  The Python constructor defaults must equal the native C ABI, GUI/worker and
  headless defaults; when an upstream named preset is encoded as booleans or
  thresholds, test every preset mapping, record it in `wheel-audit.md`, and
  expose the upstream preset name/default in the example CLI. Never leave a
  new default reachable only through a non-default Python call.
- Audit session defaults separately from per-call overrides: tracker options
  reach tracker creation, detection caps affect decoded results, render
  background/size and export opacity reach their native owners. Preserve native
  defaults/sentinels and document dimension order.
- Omitted is not zero: `value or default` discards valid zero thresholds.
  Check constructor and per-call routes, including tracking modes.
- Multi-view additions use borrowed image views plus the existing owned
  camera/depth result; verify stride, inverse camera transforms, native parity.
- Optional stages (e.g. SAM3D PBR) expose capability/error semantics and owned
  outputs, with no disk writes by default.
- Installed-wheel tests must exercise non-default values; a present signature
  does not close a parameter finding.
- Every advertised family mode resolves to a real method/component closure and
  matching fixture; a family count or working detect path does not cover
  segmentation, pose, classification, OBB, semantic/depth, text/visual prompts,
  tracking, reconstruction variants or texture stages. Never invent missing
  confidence, poses or scores.

### Native option audit disposition

Per-family dispositions and the still-open sample/parity audit items live in
[wheel-audit.md](wheel-audit.md). Extend that table in the same delivery as a
new task: a setter absent from the facade is not automatically a missing
feature, so record its semantic route or a concrete native-only reason there.

## Delivery checklist

Catalog flags: `default` picks a task script's no-argument recipe;
`batch_default` picks recipes for the all-task low-resource batch and native
acceptance profile, falling back to `default` on older rows. Set
`batch_default_enabled: false` when the smallest complete recipe is too large
for a quick multi-task run, keeping `default_enabled: true` if the direct
example still needs a no-argument route. Test both paths.

1. Public ABI/catalog/sample recipe and the existing native validation scenario.
2. Facade session/options/results, includes, explicit CMake registration.
3. Pybind class/methods/options/results, registration, readable Python help.
4. `python/test/aicore/test_<task>.py` on the shared signature/inference
   helpers, plus only uncovered ownership/shape/state regressions.
5. Existing recipe execution/export dispatch and a full catalog-consumer check.
6. Directly executable `<task>_inference.py`, installed module entry, default
   sample/model, family selectors, upstream presets/defaults and official
   preprocessing choices, correct interactive result adapter.
7. Incremental example/test docs and an evidence-linked acceptance ledger
   separating implemented, exercised and numerically qualified scope.
8. When the upstream default changes (memory schedule, precision profile,
   preprocessing or stopping rule), update the Python defaults and example CLI
   in the same delivery and test the production default path, not only
   non-default options.

## Python input, result and lifetime contract

- Preserve decoded image dtype, channels, positive row stride and dimensions;
  keep Python owners alive across the native call; reject invalid arrays
  clearly. Path/JSON round trips are export boundaries, not inference.
- Returned NumPy arrays own their memory, outlive session/result destruction
  and never alias mutable native scratch buffers — every instance/view, not just
  the first mask, mesh, camera or frame. Verify shapes/coordinates, optional
  fields, non-finite filtering and reuse after later inference.
- Deterministic `close()` plus context-manager lifetime: idempotent close,
  predictable post-close failure. Release the GIL during heavy native work
  while retaining input owners. Trackers and streaming models need reset,
  repeated-frame and teardown coverage, not just constructor signatures.
- Constructors take local model paths and never download implicitly. Explicit
  preparation APIs reuse native asset locking, integrity, resume, extraction,
  sample manifests and the common data root.
- Default to native `device="auto"`; do not reimplement backend ordering in
  Python or infer AICore CUDA support from `cloudViewer.__DEVICE_API__` —
  CloudViewer's extension choice and AICore backends are independent. Test a
  ggml-CUDA-disabled wheel (CPU + Vulkan on Linux/Windows, CPU + Metal on
  macOS); an explicitly unavailable device must fail clearly.
- Both CPU and CUDA extensions bind GUI when `BUILD_GUI=ON`; hidden or
  unavailable CUDA falls back to a CPU extension with the same GUI surface.

## Examples and task-appropriate visualization

- Import `cloudViewer as cv` at module scope; keep optional GUI imports inside
  the visualization boundary so headless inference/export stays usable. Support
  direct execution and `python -m cloudViewer.examples.aicore.<task>_inference`.
- Zero arguments prepare a small usable native recipe with a task-matched
  sample, infer with automatic device selection and open the viewer; explicit
  model/mode/device/options stay available. Never reuse one generic picture for
  every task — object-centric reconstruction needs its alpha/background and
  framing, scene reconstruction needs ordered overlapping views. Inspect actual
  default outputs before calling a default useful.
- Sequence models: compare the plugin's real sample menu and defaults, not its
  name. Reuse the pinned clip catalog, stride, frame cap, preprocessing and
  source timestamps, retained through export/reopen. Keep replay, frame
  navigation and camera actions reachable when sections collapse. Verify native
  mouse callbacks and rendered camera changes with real typed outputs; calling
  a callback directly is not mouse evidence. Register required decoders in
  conditional dependencies and audit archive members independently of small
  fixtures. No full-parity claim from a small subset; never invent calibration
  for a model without an intrinsics head.
- Pi4: glyph sizing uses live view depth (including manual orbit/zoom), native
  near-camera clipping and current/followed-camera visibility. Reuse
  `SceneWidget`/`CloudViewerScene` transforms and materials; do not change the
  shared visualization module for example styling. Batch video callbacks retain
  decoded RGB plus source frame indices and timestamps — a filename cannot
  stand in for the input array when building previews or coloring a point map.
  Carry the actual resize mode into the result adapter.
- Normal runs create no output directory and export nothing; summaries stay in
  the terminal. `--output-dir` or an interactive export enables files,
  `--no-visualize` supports automation. Export native-resolution results and
  calibration metadata without substituting a decimated preview; test that saved
  results read back with units, layouts and conventions intact.
- Reuse existing ImGui/Filament widgets and Open3D-style File/Settings/Help,
  scene controls and material/lighting presets. Hide controls with no effect on
  the current result. Verify resizable sidebar/viewport/footer layout, keyboard
  shortcuts, selection, legends, native window icon and reopening windows.

### Model composition and defaults

- Prefer the smallest usable task-matched composition, including preprocessing
  dependencies; do not promote a whole family to F16/F32 because one variant
  fails or lacks a reference.
- A larger default needs pinned failed and passing numerical receipts for the
  affected automatic backends, the exact failed metric and unchanged bound, and
  before/after composition weight sizes.
- Keep published assets distinct from corrected unpublished candidates: a
  feature-count comparator error is not downstream matching accuracy, and strict
  float-reference failures alone do not establish task-quality loss. Record a
  float fallback as temporary mitigation, retain the quantized finding, and
  restore the smaller default once the repaired artifact qualifies. Changing a
  default never justifies deleting a selectable variant or claiming
  speed/memory gains from file size alone; check plugin and wheel defaults
  separately against their catalog/recipe owners.

| Output kind | Minimum meaningful presentation |
|---|---|
| Detection/OBB/pose | Class and score, correct pixel/3D coordinates, class/score filters, synchronized list/selection, distinct colors and readable labels |
| Segmentation/matting | Every instance, alpha/mask overlays, class legend, confidence filters where scores exist, preserved source resolution |
| Classification/text/OCR | Readable ranked scores or text/regions and original image; do not manufacture missing scores or render a summary screenshot |
| Points/3D boxes | RGB or intensity/scalar coloring with scale/legend; class-colored boxes, selectable details, controlled dense label overlap |
| Depth/reconstruction | Input, depth and point maps, fused/per-frame points, available cameras/intrinsics/poses, valid/confidence/sky filtering and coordinate-aware exports |
| Streaming/Pi4 | Native frame order, cumulative/current-frame playback, seek/reset/speed, cameras/trajectory, available motion tracks and visibility; compare plugin semantics |
| Mesh/Gaussians | Input plus geometry; preserve UVs, textures, alpha, normals and available PBR maps; mesh/material/wireframe modes, lighting and appropriate depth/render outputs |

## Protect shared visualization and process shutdown

- Task-specific layout, coloring, filtering, playback and export belong in the
  example adapters, not general `libs/cloudViewer/visualization` classes. A
  shared change needs a general-use reproducer independent of AICore, comparison
  with the local Open3D owner, a reason it cannot be fixed in the adapter, and
  focused ordinary GUI/rendering regressions. Preserve public interfaces and
  default material/geometry behavior. Never add AICore imports, branches,
  backend selection or global shutdown hooks to the renderer.
- Inspect explicitly: uniform versus per-element colors, singleton point bounds,
  transparent versus opaque material parameters, selected versus hidden
  tab/stack event routing, fast mouse transitions between slow frames. A mesh
  opening successfully covers none of them. Offscreen image/depth, traditional
  viewers, repeated GUI runs and multiple windows stay supported.
- Window disappearance is not process-exit evidence: run the installed example
  entry in a separate process, close its native window or use its real Quit
  action, wait for exit code zero, repeat. Exercise the normal playback/tick
  callback — replacing `ResultWindow.run` or its tick handler can hide the
  defect. Capture a blocked process/thread stack before changing lifetime logic.
- Never use `os._exit`, forced kills, swallowed exceptions or arbitrary sleeps
  as a production fix. Destroy only resources owned by the failing path, keep
  the GUI application's repeated `run()` behavior, and let worker threads finish
  before their owning context is released.

## Evidence and packaged-artifact acceptance

- Use the commands in `python/test/aicore/README.md`; add no second test runner
  or copied thresholds. Verify the installed package in a clean environment,
  outside the checkout, with no build-tree fallback. Record interpreter/package
  path, wheel hash, native runtime/backend hashes, configuration and source
  revision/dirty snapshot. A file edited after packaging has no installed
  acceptance until rebuilt and reinstalled.
- Run signature/catalog/owned-array/error/lifetime contracts, then real selected
  model and visualization/export checks on each affected available backend; use
  the native numeric bridge against matching library hashes for upstream
  accuracy, and the full selected profile for release claims. Enumeration and
  source AST tests prove discoverability and wiring only — functional inference,
  backend parity, independent numerical accuracy, GUI interaction, native
  platform acceptance and performance are separate evidence. Skipped, missing
  and failed checks stay visible and never count as complete.
- Follow the host `AGENTS.md` admission policy: hold its shared slot once around
  the outer foreground command, run backend/model steps sequentially, preserve
  cancelled logs and partial outputs as interrupted. A passing assertion or
  report does not override a nonzero launcher exit; exit 125 from worker
  cleanup is incomplete. For `docker exec`, apply the admitted CPU list and
  thread limits to that container command while holding the slot. Record the
  final launcher exit before claiming process-lifetime acceptance;
  resource-limited runs give no controlled performance evidence.
- Packaging depends on successful builds — wait for each stage. Preserve the
  wheel dependency closure and optional feature configuration; verify clean
  import and CPU GUI fallback, `pip check`, installed examples/resources, real
  process exit and ordinary non-AICore GUI regressions on the final artifact.
  Native Windows/macOS and full Qt application acceptance need their real
  platforms; Linux wheel tests cannot certify them.
- On a reported direct or `python -m` failure, identify that shell's
  interpreter and installed native hashes as well as the isolated test
  environment; equal version strings do not mean equal artifacts. Preserve the
  failure receipt before replacing an installation, then verify the exact
  replacement wheel with the user's original entry point. Xvfb/software
  rendering does not certify the desktop renderer — exercise both paths when
  shutdown depends on the graphics context, and capture only the tested window.
- Resolve and execute required packaging tools, including Linux `patchelf`,
  **before** a long build; a cached path or symlink into an old virtual
  environment is not proof the tool exists. Preserve the failed packaging log,
  record the replacement tool's version/path/hash, then rerun packaging and
  installed checks — never substitute a previously built wheel for the failed
  current-source artifact.
