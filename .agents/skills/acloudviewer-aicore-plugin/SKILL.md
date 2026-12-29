---
name: acloudviewer-aicore-plugin
description: ACloudViewer AICore architecture, plugin and Python wheel integration contract. Use for public C ABI, new inference tasks or model variants, model catalogs, plugin workers, C++ sessions, pybind interfaces, installed-wheel tests, executable examples, ImGui/Filament result visualization, batch CLI/JSON-RPC/MCP automation, lifecycle fixes, ggml patches, numerical parity and performance work.
---

# ACloudViewer AICore Plugin Contract

Use this skill whenever a change crosses `core/AICore/` and an AI plugin,
CloudViewer facade, Python binding, wheel, test or example. The
current public headers, CMake, task catalogs, ggml patch manifest, validation
reports, and tests are the executable source of truth. This skill is the
integration gate, not a replacement for those owners.

## Engineering Text Language

- Use English for all new or modified engineering text in repository files:
  source comments, documentation, diagnostic messages, CMake descriptions,
  tests, and temporary validation scripts. Conversation language does not
  change this file policy; temporary probes have no language exemption.
- Preserve genuine Unicode test/input data and existing localized resources.
  Prefer language-appropriate Unicode escapes for new test literals without
  changing their runtime content. Source escapes must decode to real Unicode
  and NUL characters, not literal backslash sequences. Do not translate payloads
  to pass a text scan.
- Wording cleanup must not rewrite historical reports, frozen models or
  baselines, or numeric/performance acceptance gates.

## Read the Right Detail

- [validation-gates.md](references/validation-gates.md): manifest schema,
  accuracy thresholds, developer/release profiles, and evidence claims.
- [reuse-contract.md](references/reuse-contract.md): ownership, C ABI, data
  flow, and plugin boundary check.
- [plugin-workflow.md](references/plugin-workflow.md): classification, worker
  lifetime, live-frame completion, UI and automation workflow.
- [python-wheel.md](references/python-wheel.md): mandatory task/variant delivery
  through the C++ facade, pybind, installed-wheel tests, examples and shared GUI;
  parameter coverage, native shutdown and artifact provenance.
- [wheel-audit.md](references/wheel-audit.md): per-family native/wheel option
  dispositions and the still-open sample/parity audit items.
- [upstream-behavior-parity.md](references/upstream-behavior-parity.md):
  upstream defaults/presets/preprocessing protocol/long-sequence schedule/
  headline benchmark protocol and model-regime extraction, comparative-claim
  gate, reference revision policy and official-metric E2E gate.
- `.agents/rules/acloudviewer-ggml-aicore.mdc`: ExternalProject, patch replay,
  backend loading, and platform constraints.
- `.agents/rules/acloudviewer-plugin-dev.mdc`: Qt plugin structure and UI rules.
- `.agents/skills/ggml-upgrade/SKILL.md`: pinned ggml upgrade and controlled A/B.

## First Principles

The shortest supported chain is:

```text
caller-owned decoded image
  -> borrowed aicore_image_view
  -> task-owned preprocess/session
  -> typed result and common timing
  -> plugin rendering/export
```

Every proposed abstraction must answer four questions:

1. What stable input/output/lifecycle contract does a caller need?
2. Which single module owns each model, device, cache, timing, and error fact?
3. What evidence distinguishes correctness, parity, stability, and speed?
4. What is the smallest change that satisfies that contract?

Do not add a layer merely because two files look similar. Promote a helper only
when at least two real consumers share semantics, ownership, error behavior,
and lifecycle, or when it enforces a named cross-cutting invariant.

## Non-Negotiable Architecture

- Keep one monolithic `libAICore`; never create a shared library per task.
- Keep the compiled task contract build-invariant. Do not add public
  `AICore_USE_<TASK>` switches; plugin switches control optional consumers,
  while task-specific backend dependencies stay in private build wiring.
- Plugins link `AICore` and include only public `core/AICore/include/aicore/*`.
- Public C headers do not expose Qt, STL, OpenCV, exceptions, or ggml types.
- Use opaque contexts, explicit options, typed results, release functions,
  `last_error`, readiness, common timing, and real shutdown.
- Extensible structs validate `struct_size` and `abi_version`.
- Decoded images cross the ABI as borrowed, read-only, stride-aware
  `aicore_image_view`; preserve RGB/RGBA/GRAY/BGR/BGRA format.
- Typed results are the inference path. JSON, encoded images, paths, and files
  are compatibility/export boundaries only.
- A context owns model/session/cache state. Backend handles may be shared only
  through the existing `BackendLease`; invalidation is owner-scoped.
- Per-task shutdown delegates to `aicore_runtime_shutdown()` and never destroys
  live contexts.
- Options configure task behavior. Production task logic does not read private
  environment variables or developer-machine absolute paths.
- ggml changes are ordered files in `3rdparty/llama/llama-patches/manifest.yaml`, not
  edits in extracted `build*/ggml/` trees.

## Classify Before Coding

| Change | Landing | Must not do |
|---|---|---|
| Existing-task UI/workflow | Plugin worker/UI using current ABI | Clone task, graph, catalog, cache, or backend |
| Model variant | Owning task catalog/loader, digest, probe, manifest | Add a product-name task or plugin model table |
| New inference contract | One task under `src/tasks/<task>/` plus public C ABI | Put inference in a Qt worker or task shared library |
| UI composition | Plugin orchestration of public task APIs | Private task-to-task coupling or file/JSON transport |
| Reusable headless composition | First-class AICore pipeline contract | Hide it in one plugin helper |

Before a new task, write its input ownership, typed output/release path,
options, errors, timing boundaries, backend matrix, assets, and numeric gate.
If these cannot be stated, the task contract is not ready.

## Ownership Map

| Fact | Owner | Consumer rule |
|---|---|---|
| Device discovery, queues, leases, cancellation, cleanup | AICore runtime/common | Use the public runtime/backend API |
| Image representation | `aicore/image_view.h` | Borrow native storage and actual stride |
| Graph, preprocess, postprocess, session/cache | Task context | Treat it as an opaque service |
| Published model role/URL/digest/cache folder | Task catalog/cache API + `asset_digests.h` | Read exported catalog/cache entries |
| Download transport, integrity, shared data root | AICore catalog + shared plugin services | Use catalog metadata with `ecvModelDownloader` / `ecvAssetIntegrity` |
| UI/DB/render/export | Plugin | Keep Qt/application types outside ABI |
| Accuracy/stability/performance | Task probe + validation manifest | Extend the common runner |

The plugin must not implement a private downloader, cache root, model URL/SHA
table, backend registry, device lock, scheduler, graph, task-specific
preprocessing, or second validation runner. A plugin may orchestrate the shared
`ecvModelDownloader` with URL/digest metadata read from an AICore catalog.
Model-specific code remains task-private; Qt-free generic runtime helpers belong
in AICore common code; Qt-aware reuse belongs in shared plugin API.

## Worker and UI Contract

Plugin inference and download messages go to the application's existing
console through `CVLog` / `aicore_inference_log::log`. No plugin-local log
widget, nested log scroll area, or duplicate history buffer is permitted;
absence of `std::cout` does not prove compliance. Keep input/sample actions and
run/cancel/stage/progress visible at the supported minimum window size; scroll
configuration only. A recoverable sample-cache miss starts shared preparation,
not Error logging (GUI-thread `CVLog::Error` can open a modal dialog). Report
real download/integrity/extraction failures, and discard results after closure.

| Tempting shortcut | Required action |
|---|---|
| Keep or share a private log widget | Delete it; route messages to the existing application console |
| Silence modal errors globally or change verbosity | Reject. Start shared preparation on a recoverable cache miss without Error logging; preserve Error for real failures |
| Shrink a fixed-height whole-page scroll | Reject. Fix input/actions/progress outside the configuration scroll; verify their visible geometry |
| Certify a first download using a warm cache or local demo | Reject. Cold evidence requires a previously absent root, one real shared ZIP download and verified extracted-member autofill; warm reuse is a separate test |
| Hide the horizontal scrollbar to disguise clipped fields | Reject. Measure minimum widths, make fields shrink or reflow, and verify zero horizontal overflow with every field accessible |
| Add plugin-private archive download or extraction | Reject. Call the existing repository's ensureDatasetReady and consume its datasetReady signal |
| Fill shared sample data into a page whose input mode ignores it (image list filled while a Video/Images page stays on Video) | Reject. Shared sample/scene controls follow the active variant page, and a fill switches the page's input mode to the one consuming the filled data; test page-switch sync and fill -> Run on the real dialog |
| Hardcode a device combo (`auto/cpu/cuda/vulkan` strings), decide the backend with `#ifdef __APPLE__`, hand-write a task device whitelist, or pass a combo's display text as the runtime device | Reject. Device availability is runtime fact owned by AICore common (`aicore/backend_capi.h`); task-restricted support is owned by the task ABI (`aicore_model_device_info_query`). AICore-linked UI populates through `ecvAICoreDeviceUiHelper.h` — `populateDeviceCombo()` (or the model-aware overload that leaves task-rejected devices visible but disabled with the ABI's rejection reason) / `currentDeviceId()` / `restoreDeviceCombo()` |

If the sample cache is absent, call shared preparation: absence is not a failed
operation and must not open an Error dialog. If transport, digest verification
or extraction fails, keep the application's genuine Error path. An absent cache
is not a reason to ask users to dismiss an Error dialog before downloading.

For a narrow form, catalog text belongs in the combo popup; its longest label
must not force the form's minimum width. Keep full options and their identities,
shorten redundant labels or reflow rows, and test actual viewport/field geometry.
Changing scrollbar visibility alone does not fix clipping.

Closing or rejecting detaches the sample consumer. Reopening restores enabled
actions from current busy/running state; it must not retain a disabled button
from a completed preparation or accept results into a still-closed window.

Deadline pressure does not waive any of these constraints.

Contexts are created and destroyed on the worker thread. Results carry source
identity and generation; stale results are discarded before DB/UI mutation.
Live input is consumer-driven with at most one running frame and one latest
pending frame. Every success, cancel, error, stale, and teardown path calls the
shared completion hook exactly once. Heavy inference never runs on the Qt GUI
thread.

Qt5/Qt6 dual compatibility is mandatory in plugin UI code: every call to a
version-divergent Qt API goes through `core/include/QtCompat.h` instead of
`QT_VERSION` branches, deprecated Qt5-only methods, or plugin-local shims.
This covers (catalog in the header comment) QRegExp/QRegularExpression,
QStringRef/QStringView, split behavior, font metrics, text codec, endl,
mouse/wheel/drop event positions, QMap insertMulti/unite, QVariant type
queries, tab stops, container range constructors, atomic relaxed access,
BGR888, font family fallback, and QDataStream versions. QtCompat.h is the
single owner of those facts: missing wrappers are added there, never per
plugin. This lives entirely in the Qt layer and does not relax the ABI rule
above - nothing Qt crosses the public C ABI.

Reuse `ecvAICoreRuntimeHelpers.h`, `ecvAICoreUiHelper.h`, shared video
components, `ecvTestDataRepository`, and the existing plugin interfaces. Add
the normal `AddPlugin` target, `info.json`, resources, README, and build/index
rows. Every AICore plugin also exposes a headless batch command through
`ecvAICoreBatchCommand.h`; established commands may use its schema-only
compatibility bridge while retaining their proven runtime parser.

### Plugin menu and toolbar grouping

Plugins self-declare a UI group via the optional `"group"` field in
`info.json` (read by `ccDefaultPluginInterface::pluginGroup()`); the
application never hardcodes a plugin-name list. `ccPluginUIManager` keeps
grouped plugins behind their own `Plugins` menu section (`addSection`, the
same pattern as the third-party section) and on their own `QToolBar`, which
is the draggable-as-a-unit surface. The only group today is `"aicore"`.

- A new AICore plugin joins the group by adding `"group": "aicore"` to its
  `info.json` — no app-layer change, no menu/toolbar code edit.
- The group toolbar is created even when empty; its show/hide toggle only
  enables once the toolbar has actions. A toolbar that is intentionally not
  added to the main window (e.g. the PCL algorithms toolbar keeps menu-only
  presence) must also lose its `menuToolbars` toggle, or the menu exposes a
  dead switch.
- **Stub vtable hazard**: `CVPluginStub` is a static library linked into
  every plugin and is NOT in the `ACloudViewer` target closure. Adding a
  virtual to a stub interface and rebuilding only `--target ACloudViewer`
  leaves every plugin with a stale vtable — undefined behavior the moment
  the app calls the new slot. Rebuild the full tree
  (`cmake --build build_app -j`) and verify the stub → plugin `.so`
  timestamp chain before shipping any grouped-plugin UI change.

### AICore plugin CMake closure

Keep each AICore standard plugin structurally consistent with the maintained
plugin targets: `AddPlugin(NAME ...)`, followed by `add_subdirectory(include)`
and `add_subdirectory(src)`, with headers and implementation files registered
through those two target-owned `CMakeLists.txt` files. Add the plugin's own
`include/` directory privately and link every library that its sources consume
directly. `AddPlugin` already closes the common `CVCoreLib`, `CVPluginAPI`, and
`CVPluginStub` ABI dependencies, but a plugin that calls `CVPluginAPI` services
directly should also list `CVPluginAPI` in its own `target_link_libraries` so
the source-level dependency stays explicit and survives future changes to
transitive links. Shared `video_base` remains optional and is linked only when
the target exists; it must not be the hidden owner of the plugin's API or Qt
dependencies.

### Shared plugin sample data

When a plugin has a "Use test data" / demo-fill action, register its dataset in
`ecvTestDataRepository` and use that repository's shared archive download,
SHA-256 verification, cache-under-`cloudViewer_data/download`, and extraction
into `cloudViewer_data/extract` flow. Do not add a plugin downloader, private
cache directory, or plugin-specific ZIP extraction. Prefer the upstream's
recommended demo image as the deterministic first-fill choice, even when the
archive also contains larger evaluation datasets. Pin the archive digest and
the selected extracted member digest/size in the common validation manifest;
have the plugin action select and display that same extracted file. Add focused
coverage for cached/offline reuse, automatic fill, selected path, and missing
or invalid data handling. This requirement applies to newly integrated AICore
plugins as well as existing plugin workflows.

Model and sample caches honor the same global `CLOUDVIEWER_DATA_ROOT` override,
falling back to `~/cloudViewer_data`. Test a first download in an isolated empty
data root; require the initial demo to be absent, then verify the retained ZIP,
extracted member, and automatic UI fill. Do not count a warm default cache as
evidence of a cold download.

Reference inputs and truth data are external test assets, not source files.
Declare a stable remote archive and its digest in the common asset manifest, or
generate a transient reference under the build directory or `TMPDIR` from a
pinned upstream revision. Tests must accept the resolved asset/reference path,
fail clearly when it is unavailable, and record the revision and digest used.
Never check in generated logits, model outputs, or machine-specific truth
fixtures merely to make a local probe pass. A plugin may choose the upstream
recommended demo member for its first-fill action, but that choice belongs in
the plugin's manifest and documentation rather than in this general contract.

## Required Integration Surfaces

| Classification | Required surfaces |
|---|---|
| Existing-task consumer | Plugin target/registration, worker/UI, helper/workflow tests, docs |
| Model variant | Catalog, stable URL/cache/digest, catalog dump, probe, structured manifest row, runner tests |
| New task | Public header, task implementation, monolithic CMake/test closure, catalog/digest, probe, manifest, ABI tests |
| Python task or model variant | Existing facade and pybind registration, owned typed results/options, native recipe consumer, installed-wheel task tests, zero-argument example and task-appropriate interactive visualization; [wheel gate](references/python-wheel.md) |
| New plugin | CMake option/registration, `info.json`, resources, README, focused worker/UI tests |
| Automation | Native batch command + `HELP RESULT_JSON` schema, `aicore.batch` whitelist, Python AI registry/CLI, `AICORE_BATCH_COMMANDS` test row, four generic MCP tools, L1–L5 tests, docs; CLI-Anything lands first ([plugin-workflow.md](references/plugin-workflow.md#automation-delivery)) |
| Upstream integration / default, preset, preprocessing or benchmark change | Upstream behavior inventory + cross-surface default/preset disposition matrix, named official preprocessing mode, long-sequence native schedule proof, official headline protocol + model-regime provenance, comparative-claim gate, official-metric E2E manifest scenarios, pinned/dynamic reference revision policy ([upstream-behavior-parity.md](references/upstream-behavior-parity.md)) |

Do not claim coverage when any row is absent. A catalog model is incomplete
until it is exposed by `test_catalog_dump_urls --json` and consumed by an
expanded manifest scenario.

A new public inference task also requires the Python delivery row unless the
user explicitly excludes it. Extending an existing family requires auditing its
Python modes, options, result fields and visualization, not merely adding a
catalog entry. C++ availability alone does not complete a wheel integration.

## Unified C++ Test Integration

The repository-root `tests` module is the single owner of C++ test registration,
build closures, profiles, and execution policy. New modules add their CMake
subdirectory, link their unit-test targets to GoogleTest, and register commands
with `cloudviewer_add_test(NAME ... COMMAND ... [BUILD_TARGETS ...] [LABELS ...])`.
AICore's existing registration helpers forward to that owner. CI calls
`cmake -DBUILD_DIR=build_app -DCONFIG=Release -DJOBS=4 -P tests/Run.cmake`;
adding a module must not require editing CI or maintaining another module list.
Use capability labels for assets, graphics, GPU, network, benchmarks, and slow
cases. Legacy `check-cpp*` and AICore group targets are forwarding interfaces,
not additional execution-policy owners.

Unit assertions must be actual GoogleTest cases. Linking `gtest` around a
handwritten `main()` or testing only its final exit status does not complete a
migration. C compiler/ABI fixtures and externally consumed process probes may
retain their protocols and declare `CLOUDVIEWER_TEST_KIND integration`; audit
their real script/manifest consumers before changing arguments, stdout, or exit
codes. Missing prerequisites may return 77, but explicitly supplied corrupt
assets must fail. A skip is not successful model inference or numeric coverage.

Test-system consolidation changes registration and execution only. Preserve
existing test implementations, assertions, names, fixture inputs, dynamic
downloads and enabled source lists. In particular, CVViewer consolidation must
not replace remote datasets with synthetic/offline fixtures, add asset skip
gates, adjust tolerances, enable dormant sources or change production algorithms.
Such repairs require a separate explicit request. Keep the original suite
behind one registration; existing failures remain visible.

Audit duplicate process registrations using the full command, environment,
working directory, device and inputs; different quantizations/devices/oracles
are separate coverage. Distinguish a selected CI pass from complete asset and
backend acceptance. The registration contract lives in `tests/README.md`.

## Validation Ladder

Run the narrowest relevant checks first, then the real matrix:

```bash
cmake --build build_app --target AICore -j4
cmake --build build_app --target aicore-contract-tests -j4
ctest --test-dir build_app -L capi --output-on-failure -j1   # hermetic members run; model-asset members skip (77) unless CLOUDVIEWER_TEST_RUN_HEAVY=1
python3 benchmarks/contracts/check_benchmark_boundaries.py --root .
python3 core/AICore/tests/check_capi_coverage.py
python3 core/AICore/tests/check_plugin_aicore_boundaries.py --root . --strict
python3 -m pytest agent-integration/tests/test_integration.py -v \
  -k "level1 or level2 or level5"
# With the packaged binary and CLI harness installed:
python3 -m pytest agent-integration/tests/test_integration.py -v \
  -k "level3_aicore_schema"
# Against a running GUI (ACV_RPC_PORT on the GUI, ACV_RPC_URL on the client):
ACV_RPC_URL=ws://127.0.0.1:6001 python3 -m pytest \
  agent-integration/tests/test_integration.py -v -k "level4"
```

For release, parity, or speed claims use the release profile with a same-host
baseline; see [validation-gates.md](references/validation-gates.md). Run real
checkpoints on every claimed backend and quantization. `--allow-incomplete`,
exit 77, synthetic outputs, contract tests, parity alone, and stable hashes do
not prove release accuracy or performance.

Before declaring an upstream integration or default/schedule/preprocessing
change complete, run the [upstream behavior parity gate](references/upstream-behavior-parity.md):
record the upstream defaults/presets/protocol inventory, verify the production
default across every delivery surface, validate any named benchmark
preprocessing against upstream GT, prove the large-sequence default path keeps
one joint forward with native chunking/offload, and pass an official-metric E2E
manifest scenario on the shipped path.

For every AICore-dependent plugin, also verify real headless inference before
the still/live/cancel/stale/error/teardown UI workflow. Record model and input
digests, backend/device, quantization, build revision, dirty state, warmups,
iterations, p50/p95, accuracy checks, and stability result.

## Full-Path Include Convention

AICore task and vendored sources use the full-path include style
(`#include "tasks/<task>/..."` and `#include "aicore/..."`), never
sibling-relative includes. The style requires the includer's CMake target to
carry the matching roots: every target that compiles files under
`core/AICore/src/` needs `${CMAKE_CURRENT_SOURCE_DIR}/src` (or `../src` from
`tests/`) as a PRIVATE include directory — the main `AICore` target has it,
and internal static libs (for example the `AICore_sam3d_*` PBR helpers in
`src/tasks/sam3d/cmake/pbr.cmake`) and direct-compile test targets each need
it added explicitly. A migration that rewrites include lines without adding
the roots, or removes a header guard while leaving its `#endif` behind (or
drops the wrong pair member, breaking a later `#ifndef`), fails the whole
build; after any such sweep, re-verify with a conditional-compilation stack
scan over every touched header (`#if/#ifdef/#ifndef` must nest correctly,
not merely balance numerically) and a full build of the internal helper
targets, not only the main library.

## Scripts & Tools Layout

The Open3D/COLMAP separation is mandatory: `core/AICore/include` and
`src` contain production inference, public ABI and catalogs; `tests` contains
unit, ABI, whitebox and parity correctness tests; `tools` contains offline
converters, quantizers, fixture exporters and calibration/QAT producers.
`core/AICore/scripts` retains shared runtime/artifact helpers and correctness
probe adapters. Never place benchmarks, performance executables, backend
acceptance, speed matrices, A/B harnesses or numerical gating engines in any
`core/AICore` directory. Their single owner is `benchmarks/aicore`, enabled
only with `BUILD_BENCHMARKS=ON`; read
[the benchmark skill](../acloudviewer-benchmarks/SKILL.md) before changing them.
The only matrix/threshold owner is `benchmarks/aicore/gates/validate_all.py`
and its adjacent `validation_manifest.json`. Shared correctness probes are
exported by `AICORE_VALIDATION_TARGETS` and consumed by that benchmark closure.

Maintenance rules:

- Shared small helpers belong in one module per concern (for example
  `scripts/digest_utils.py` owns the streamed SHA-256 helper). When a second
  script needs a helper, promote it instead of copying; do not re-implement
  per script.
- A script never invents a second copy of a shared helper "just for one
  call"; import it. The `sys.path` anchor used by `tools/` to reach
  `scripts/` (see `tools/check_ocr_qat_math.py`) is the approved cross-role
  import pattern.
- Script deletions and moves must update every consumer in the same change:
  CMake/CTest wiring, `validation_manifest.json` command templates, the
  manifest self-tests in `benchmarks/aicore/gates/test_validate_all.py` (row-count and
  coverage assertions pin the retired/growing matrix), and the owning docs.
- Removing or renaming a shared helper must also update every cross-module
  importer in the same change: grep `from <module> import` across BOTH
  directories, not just the file that owns the helper (a partial rename once
  broke ten downstream importers while their own file compiled fine).
- Obsolete-script identification is a consumer audit, not an impression: grep
  each file's basename AND its import stem repo-wide (exclude only the file
  itself); the manifest command templates and sibling `test_*.py` files count
  as consumers even when they sit in the same directory. A zero-consumer file
  whose capability is superseded gets deleted; a zero-consumer file with a
  unique capability stays — conversion-host-only tooling (paddle/onnx/torch
  experiment families, LoMa conversion) is intentionally not wired into CTest
  because CI lacks those dependencies, and that is by design, not debt.
  Hermetic stdlib-only sibling tests that lack CTest rows get wired with the
  existing `add_test` + LABELS pattern instead of being left discoverable
  only by pytest.
- Every script stays a standalone CLI with `--help`; shared modules expose
  functions only and never execute at import time.

## Accuracy and Performance Gates

Accuracy gates are task-specific numeric or explicitly probe-owned invariants;
the prose `accuracy_gate` label is not a threshold. New manifest rows must use
the structured `accuracy` object, and the release profile rejects every
selected legacy-prose row. Distinguish upstream/golden correctness from
CPU/backend parity. A quantized weight file does not prove lower activation,
attention, or KV-cache allocation and does not imply lower latency.

For quantized models, record both the error against the independent framework
checkpoint and any error added relative to the same weights in upstream.
Declare absolute numeric bounds and quantization allowances explicitly in the
owning manifest. Preserve failing metrics in the report; agreement with an
upstream quantized output alone cannot replace independent correctness checks.
Check added error per output as well as aggregate scores so improvements in
one class cannot hide a regression in another.
When intentionally changing activation arithmetic, expose the choice through
context options, identify both modes in reports, and verify the original mode's
upstream compatibility separately. The new default must still meet its absolute
independent-checkpoint accuracy and original-baseline performance bounds. Keep
its per-output upstream differences visible; improved aggregate accuracy never
proves that every output improved.

Performance claims require same hardware, model, input, backend, build mode,
and sampling protocol. Use p50/p95, repeated processes, warmups, and a
controlled candidate/baseline A/B. Never publish a speedup from a single wall
clock or from different model/input/quantization rows.

Operator-level parity probes are not official end-to-end truth. When upstream
ships an inference default preset, benchmark preprocessing protocol or
long-sequence memory schedule, the production default path must reproduce it,
and an official-metric E2E gate on the shipping path must pass both absolute
bounds and upstream-reference deltas; see
[upstream-behavior-parity.md](references/upstream-behavior-parity.md).

Comparative and superlative claims ("best", "outperforms", accuracy/latency
leader) additionally obey the
[comparative-claim gate](references/upstream-behavior-parity.md#comparative-and-superlative-claim-gate):
same protocol/assets/sampler/preprocessing/shipped path/production defaults and
precision policy across all arms, the full official metric table, the model's
native input-axis sweep (for example view-count), outlier accounting for
heavy-tailed means, and explicit separation of paper context from locally
reproduced evidence. A single-scene window, a legacy 2-view slice or a
different upstream harness cannot support a cross-model ranking.

## Review Checklist

- [ ] `python3 benchmarks/contracts/check_benchmark_boundaries.py --root .` passes;
      no benchmark/gate/acceptance/A-B code is added under `core/AICore`.

- [ ] New or modified engineering text is English, including comments and
      temporary scripts; genuine Unicode payloads and historical evidence remain intact.
- [ ] Change classified as existing consumer, model variant, new task, or pipeline.
- [ ] One owner exists for model, cache, device, timing, error, and UI facts.
- [ ] No plugin private ggml/task include, catalog source, downloader
      implementation, backend, env, absolute path, or frame file/JSON round trip.
- [ ] Public ABI has ownership, release, error, readiness, timing, version, and
      shutdown behavior; image stride/format is preserved.
- [ ] Context lifecycle, repeated inference, context recreation, cancellation,
      stale generation, and teardown are covered.
- [ ] Every model has stable URL/cache/digest/catalog-dump/manifest consumer.
- [ ] New/changed tasks and variants complete the [Python wheel gate](references/python-wheel.md):
      facade, pybind, parameters/results, installed tests, zero-argument example,
      task-specific visualization and native window/process shutdown.
- [ ] Shared visualization changes have a general-use reproducer, unchanged
      existing public interfaces and non-AICore regression evidence; task layout,
      filters and exports remain in the example adapter.
- [ ] Structured accuracy checks identify their reference and required metrics.
- [ ] Official headline benchmark protocol, model-native input regime (for
      example view-count sweep), aggregation rule and upstream reference table
      are recorded; paper-context, same-protocol cross-model and single-model
      parity evidence are not mixed.
- [ ] Any comparative/superlative claim (best, leads, outperforms, faster) has
      same-protocol same-shipping-path evidence with matched precision policy,
      the full metric table and the input-axis sweep; stale superlative docs
      are corrected.
- [ ] Upstream behavior inventory completed: every upstream default, preset,
      preprocessing protocol, long-sequence schedule and export-order default
      has a bound/native-only disposition on every surface (C ABI, facade/
      pybind, example CLI, GUI/worker, headless, JSON-RPC, docs/tests), with the
      production default matching upstream and legacy overrides tested.
- [ ] Official benchmark preprocessing is a named task-owned mode validated
      against upstream GT transforms; prepared-input shortcuts are proven
      identity-equivalent and documented.
- [ ] Large-sequence default path keeps the upstream joint forward with native
      chunking/offload (no silent shared-driver sliding-window split); a long
      run report proves chunks/frames-per-pass, offload and memory bound, and
      the other upstream presets are exercised.
- [ ] Official-metric E2E gate runs the shipping path with production defaults
      through the upstream benchmark protocol, registered as a structured
      manifest scenario with absolute thresholds and reference deltas; reference
      pins/dynamic revisions are enforced or recorded and docs match.
- [ ] Real backend/model evidence exists; parity is not called truth.
- [ ] Release performance has controlled A/B, p50/p95, and matching protocol.
- [ ] `check_plugin_aicore_boundaries.py --strict` passes repository-wide.
- [ ] `ai list` exactly matches every registered AICore batch command.
- [ ] Every registry task returns a non-empty `acloudviewer.aicore.batch/1`
      schema from the installed plugin on Linux, macOS, and Windows.
- [ ] JSON-RPC `aicore.batch` and MCP list/schema/run surfaces are covered;
      ordinary plugin passthrough remains isolated in a headless child.
- [ ] RPC handlers that spawn a child use `runChildProcess()`; none calls
      `QProcess::waitForFinished()` on the GUI thread.
- [ ] Qt5/Qt6-divergent UI APIs go through `core/include/QtCompat.h` — no
      `QT_VERSION` branches, Qt5-only calls, or plugin-local shims; both the
      Qt5 (Ubuntu 22.04 CI) and Qt6 (noble) paths compile.
- [ ] Device combos come from `ecvAICoreDeviceUiHelper.h`
      (`populateDeviceCombo`/`currentDeviceId`/`restoreDeviceCombo`): no
      hardcoded device list, no platform `#ifdef` backend decision, device
      persistence uses item-data identity (`currentData`/`findData`), task
      restrictions come from the owning task ABI via the model-aware
      `populateDeviceCombo(combo, model)` overload (never a plugin-side
      whitelist), and `ecvAICoreUiHelper.h` stays Qt-only (optional
      consumers such as video_base include it without an AICore include
      path).
- [ ] Documentation updates the owning source and links here rather than
      copying another long checklist.
- [ ] Plugin UI grouping is self-declared via info.json `"group"`; after any
      stub-interface virtual addition the full tree (every plugin) was
      rebuilt — no stale-vtable plugin .so remains next to the new binary.
- [ ] GUI workflow evidence comes from a process started after the plugin
      rebuild: a running GUI keeps its startup-loaded plugin image (maps
      `(deleted)`); on-disk rebuild timestamps alone never certify a live fix.
