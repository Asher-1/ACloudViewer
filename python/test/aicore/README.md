# AICore wheel tests

Like Open3D's `python/test/data` and module-specific suites, these tests import
the installed package and exercise public Python APIs. Install an AICore-enabled
wheel and the existing `python/requirements_test.txt`. There is no build-tree
extension fallback that could silently test another binary.

The root [tests/RunAICorePython.cmake](../../../tests/RunAICorePython.cmake)
also invokes this suite with an explicit installed-wheel interpreter and retains
JSON/JUnit reports. It forwards `PYTEST_ARGS` directly to the existing pytest
selection and acceptance rules; native CTest keeps its separate build closure.

```bash
# Interface, catalog, lifetime, owned arrays, recipe signatures and batch policy.
python -m pytest python/test/aicore -q --aicore-report=contracts.json

# Selected small-weight functional run, including preparation, inference and interface tests.
# Numeric acceptance is the separate command below.
python -m pytest python/test/aicore -q --aicore-run-models \
  --ignore=python/test/aicore/test_native_acceptance.py --aicore-require-assets \
  --aicore-tasks=aliked --aicore-models=aliked-n16rot-q8_0.gguf \
  --aicore-device=cpu --aicore-data-root=/tmp/aliked-python-cache \
  --aicore-report=aliked.json --junitxml=aliked-junit.xml

# List every selected model/recipe as an individual pytest case before execution.
python -m pytest python/test/aicore --collect-only -q \
  --aicore-tasks=ocr --aicore-models=all

# Audit remote metadata without downloading. Unqualified catalog entries FAIL.
python -m pytest python/test/aicore/test_assets.py \
  -k published_model_metadata --aicore-require-assets --aicore-report=assets.json

# Selected native numeric gate through pytest, using the exact wheel runtime.
python -m pytest python/test/aicore/test_native_acceptance.py \
  --aicore-native-build=build_aicore_wheel_cpu --aicore-device=vulkan \
  --aicore-tasks=aliked --aicore-models=aliked-n16rot-q8_0.gguf --aicore-threads=4

# Selected low-weight release acceptance: real Python models + existing numeric gate.
python -m pytest python/test/aicore --aicore-acceptance \
  --aicore-native-build=build_aicore_wheel_cpu \
  --aicore-baseline-build=build_aicore_before --aicore-device=vulkan \
  --aicore-reference=querysplat_ggml=/path/to/pinned/reference \
  --aicore-reference=querysplat_cli=/path/to/independent/querysplat-cli \
  --aicore-report=release.json --junitxml=release-junit.xml
```

Default collection uses curated low-weight recipes from registered families,
preferring quantized models and smaller model families where available.
QuerySplat TTO, VLX Seek's paired 10B vision/LLM models, high-memory
diagnostics and numerically unqualified variants remain available by explicit
ID but are excluded from that profile.
The numeric bridge expands `--aicore-models=default` to the selected recipes'
exact native model IDs before invoking the existing validator. Tasks/models are
explicit comma-separated filters; exact recipe IDs select composed recipes,
while a dependency filename can select multiple consumers. Dependencies of a
selected recipe stay in scope even when another task owns them. The numeric
gate accepts its existing native model/scenario selectors, not arbitrary
recipe IDs; use shared model filenames when running both layers together.
Use `--aicore-scenarios` to forward exact scenario IDs to the native gate;
the JSON report records this narrower numeric scope separately from Python
recipe selection. For example, `--aicore-tasks=querysplat
--aicore-models=querysplat-paper-q8_0.gguf --aicore-scenarios=querysplat`
selects Q8 forward accuracy without selecting `querysplat-tto`, whose backward
graph requires about 24.6 GiB even with Q8 weights. The Python selection still
runs its matching recipes; use the native test file alone when checking only
forward numerics. Omitting the scenario selector keeps every matching native
scenario, including TTO, in scope. An unavailable selected scenario still fails.
`--aicore-models=default` selects the curated profile for functional and
numeric tests. `--aicore-models=all` selects every model and also includes every native sample
asset belonging to the selected tasks, including their numeric fixtures;
an explicit model filter prepares only the selected recipes' input samples.
The complete catalog identity tests also inspect shared/UI-only assets with
an intentionally empty task list; inference acceptance does not download them.

Ordinary tests skip real-model and numeric execution unless requested. Their
JSON report is `INCOMPLETE` when cases were skipped. `--aicore-acceptance`
requires both build paths, enables every selected asset/inference case and
turns all skips into failures. It invokes the existing `validate_all.py`
release/full gate without `--allow-incomplete`; missing assets, references,
scenarios, numeric metrics or baselines fail. The installed AICore runtime
and ggml libraries must match the native candidate build by SHA-256. On Linux,
when necessary, identity checking replays the existing packager's `$ORIGIN`
RPATH transformation on a temporary build copy before comparing whole files;
put the packager's `patchelf` on `PATH`. Originals remain unchanged, and changed
backend code still fails identity checks. The native bridge uses one probe and
one download worker and forwards `--aicore-threads` (default 4). Functional
recipe tests pass the same count to primary and auxiliary sessions. No golden
values, thresholds or scenario matrices are duplicated here. Preserve pytest's
temporary native reports/logs with `--basetemp=<new-directory>` when collecting
evidence.

`--aicore-native-timeout` forwards the native per-scenario deadline in seconds
(default 3600). It includes the independent reference process. CPU QuerySplat
TTO can need longer; use an explicit value such as
`--aicore-native-timeout=172800` for that scope. The native CLI equivalent is
`validate_all.py --timeout 172800`. This changes the deadline only, preserving
the release sampling and numerical thresholds.

For QuerySplat TTO, the probe applies the requested warmup and measured counts
to refinement as well as forward inference. Each refinement starts from the
same freshly inferred KV state, rather than extending the preceding optimizer
run. Its native receipt records actual counts, median and nearest-rank p95;
the comparator rejects missing counts or fewer TTO samples than requested.
The default release protocol therefore includes two TTO warmups and ten
measured refinements in each of three processes. A single two-step numerical
comparison does not establish that release stability or timing protocol.

Timed-out native scenarios terminate their own adapter/reference process tree
before the next attempt, so an expired adapter cannot leave hidden inference
running alongside later rows. This does not change host resource settings or
touch unrelated processes.

The native whitebox suite also registers `test_querysplat_lpips` when
`AICore_BUILD_WHITEBOX_TESTS=ON`. It creates two different synthetic LPIPS
models and checks loss/gradient isolation across live sessions, destruction
and reload. This is a session-ownership regression test, not the independent
real-model QuerySplat precision/TTO gate.

Native preflight failures also write a `FAIL` JSON/Markdown receipt with the
requested selection, failure phase and `execution_started=false`. No inference
ran in that case; a previous successful report at that output path is replaced.
Strict selected/full validation rejects both structure-only `probe_invariant`
checks and CPU/backend-only reference comparisons as accuracy evidence. Keep
those useful diagnostics, but provide an independent upstream or fixed golden
numeric reference for each selected scenario before claiming full acceptance.

The coverage layers have different meanings:

| Test | What it establishes |
| --- | --- |
| Catalog and binding tests | Every native model/recipe is visible; constructor/method keywords bind correctly |
| Asset tests | Pinned metadata, actual SHA-256, cache reuse and data adapter identity |
| Recipe tests | Real preparation, inference, finite owned export and per-item timing |
| Lifetime/array tests | Invalid inputs, stride handling, ownership after close and idempotent cleanup |
| Native acceptance | Existing task-specific numerical, stability and controlled A/B gates |

The task recipe cases also exercise stateful calls that are not the recipe's
primary inference method: D-FINE class/IoU setters and restoration, Relation
text embeddings and ownership, LingBot stream reset, SAM instance addition,
propagation and reset (including SAM-HQ's explicit tracker rejection), and
QuerySplat Gaussian PLY export. These checks require `--aicore-run-models`;
collecting them or passing a default run with skips is not execution evidence.
The PLY check reads the written vertex count and binary coordinates, rather
than merely checking that a file appeared. QuerySplat TTO accuracy remains a
separate native numerical gate.

Relation exports preserve the native fixed-size pair slots: `valid` masks
unused rows, and their `pair_logits` may be negative infinity. Tests require
finite logits for valid rows and reject NaN/positive infinity everywhere;
other exported arrays still require finite values.

Run every claimed backend/platform separately. A Linux CPU pass does not
accept Vulkan, CUDA, Windows or macOS. An example completing is not upstream
accuracy. The previously recorded unqualified assets and QuerySplat/reference
failures remain blockers until these tests and their native oracles pass;
they are not xfailed, skipped in acceptance mode or replaced with synthetic
expected values. New models enter parametrization through the native catalog
and recipes without adding a second Python inventory.

## Task source layout

Each `aicore/test_<native-task>.py` owns its signature adaptation and one
inference case per native recipe. Shared assertions live in `signatures.py` and
`inference.py`; asset/runtime/lifetime checks, batch policy and the existing
numeric gate bridge remain separate `test_*.py` files in the same directory.
`conftest.py` alone selects parameters from task filenames and records case
outcomes. No model inventory or accuracy thresholds are copied into test files.

For example, `python -m pytest python/test/aicore/test_aliked.py -q` collects ALIKED
recipes only. For complete selected acceptance, run the suite root with
`--aicore-tasks=aliked` so shared asset and numeric gates remain mandatory.
