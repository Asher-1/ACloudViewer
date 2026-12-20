# AICore Validation Gates

This file owns the executable validation policy. The runner and probes are
authoritative; this document defines what a report is allowed to claim.

## Benchmark ownership

Configure `-DBUILD_BENCHMARKS=ON` before building `aicore-validate-all`,
`aicore-yolo-model-matrix`, or any `bench_*` executable. Root
`benchmarks/aicore/gates` owns numerical acceptance, manifests and upgrade
verification; `benchmarks/aicore/tasks` owns task performance/A-B tools.
AICore production code, offline producers and correctness tests do not own
these tools. Run `python3 benchmarks/contracts/check_benchmark_boundaries.py
--root .` in the validation ladder and before review. See the
[benchmark skill](../../acloudviewer-benchmarks/SKILL.md).

## Local GPU-only acceptance

The user's 2026-12-11 instruction requires GPU-only acceptance and end-to-end
validation. Select an explicit supported GPU backend: Vulkan for the Linux
release-style wheel, CUDA only when both compared builds support it, and Metal
on macOS. Match the plugin and wheel backend, model, inputs and options. Do not
run or queue CPU acceptance, or retry GPU failures on CPU. A GPU capacity or
availability failure remains failed/incomplete until its cause is addressed.
Preserve historical CPU receipts as history; they do not satisfy this scope.
The `cloudviewer_cpu` extension name does not select the AICore inference
backend. Record the actual GPU selected by the native runtime. This acceptance
restriction does not remove the product's CPU API or automatic fallback support.

## Manifest Contract

`benchmarks/aicore/gates/validation_manifest.json` is the single matrix owner. A
scenario owns its model globs, required dependencies, probe, backend, pipeline
and quantization coverage. Every catalog model must expand into at least one
scenario in the requested tier.

The manifest uses schema `2`. `accuracy_gate` remains a short display label for
compatibility, but new scenarios must add:

```json
"accuracy": {
  "reference": "cpu_reference|upstream|golden|probe_invariant",
  "reference_id": "stable probe or fixture identity",
  "checks": [
    {"metric": "kpt_median_px", "op": "<=", "value": 0.005},
    {"metric": "cpu_compatibility_error", "op": "<=", "value": 0.0001,
     "backends": ["cpu"]}
  ],
  "require_metrics": ["kpt_median_px"]
}
```

Supported operators are `<`, `<=`, `>`, `>=`, `==`, `!=`, and `finite`.
Metric names may be complete flattened JSON paths or a unique leaf name. Any
numeric leaf a row's own `checks`/`require_metrics` name is collected as a
metric; no runner whitelist entry is needed. A
missing or non-finite required metric fails the scenario. A check may declare
a non-empty `backends` list only for a metric whose mode exists on those
backends; other backends must still satisfy their independent checks. Do not
use `backends` to hide a failing metric with identical semantics everywhere. A legacy string is
reported as `probe_legacy`; it is accepted only by the developer profile, is
not a numeric threshold, and must not be used as release or upstream-accuracy
evidence.

When a probe prints a JSON summary and writes a JSON report containing the same
metrics, use explicit paths in both `checks` and `require_metrics`; duplicate
leaf names are deliberately ambiguous. Exercise the real stdout-plus-report
shape in the manifest contract test, including a failing numeric value. Keep
the manifest immutable while a gate runs; use a frozen `--manifest` snapshot
when further edits are needed, and rerun any gate that detected source drift.

Tensor comparators must reject non-finite candidate and reference elements
before computing errors; `abs(NaN) > tolerance` is false and can otherwise
report a false pass. Reject non-finite or negative tolerances as well. Keep a
model-free regression for invalid values on both sides of the comparison.

Use `upstream` or a pinned `golden` reference for semantic correctness. Use
`cpu_reference` only for a backend parity claim. Use `probe_invariant` for
finite/non-empty/role/geometry conditions implemented by the probe and record
those conditions in its output and tests. All other references must declare at
least one `checks` or `require_metrics` entry. A `probe_invariant` row may leave
both lists empty only when a nonzero probe exit code enforces the named
conditions; it proves structural correctness, not upstream semantic accuracy.

An `upstream` row that executes an external reference program pins the
program's source identity (revision, clean tree, submodule revision and the
sha256 of any submodule working-tree diff) and fails when the reference
binary is older than any file it is compiled from: a source pin over a stale
binary certifies a different program (`run_multi_view_recon_upstream_parity.py`).

A bit-exact (`max_diff <= 0`) claim is only meaningful when the reference
itself is deterministic across backends. When the upstream program's own
backends disagree (upstream reference pi4: cpu-vs-cuda depth mean |diff| 0.53,
31% of pixels off by >1%, pose translation 0.30), measure that
cross-backend spread first, then gate AICore-vs-same-backend-reference with
a tolerance bound strictly inside it (mean |diff| per tensor plus an
in-tolerance pixel fraction), and report a single normalized margin
(`bound_ratio <= 1`; `inf` under the bit-exact profile) so the manifest
check stays a scalar. Record the spread in the comparator profile comment;
never widen a bit-exact profile to absorb an unexplained residual.

Whether an upstream row is bit-exact against a differently built reference
ggml is a per-(model, backend) fact, not a quant-class rule. Measure every
catalog row on every backend first; list the measured non-bit-exact rows in
one explicit routing table (`run_multi_view_recon_upstream_parity.GGML_DRIFT_ROWS`)
and keep `atol 0` as the default for everything else. Measure every row:
extrapolating a CPU result to the GPU rows that were not run produced a
false "bit-exact" claim. Upstream reference examples that broke class rules:
dust3r/omega/vggt-1b are bit-exact everywhere while the mapanything family
(1.9e-6 pose) and `pi3-f16` (not `pi3-q8_0`) drift on CUDA/Vulkan;
`pi3x-q8_0` is bit-exact on Vulkan while pi3x f16/q6_K are not. Mechanisms
behind the measured rows (CPU K-quant native vec_dot with Q8_K activation
quantization, reference CUDA `-use_fast_math` feeding pi3x's `exp(z)`, CPU
F32 reduction order) explain the residues but do not predict the rows. A
unit test must cross-check every routing-table stem against the owning
catalog source so a retired model cannot linger.

Exact repeated-forward and context-recreation hashes also require every
run to execute the same program state. A graph whose widths follow
data-dependent capacities must re-derive them from the run's own inputs and
never carry them across runs: a GEMM selects its kernel from its column
count, so capacities that only grew made the second run of a pi4 context
differ from the first on CUDA and Vulkan while a fresh process stayed
deterministic (`test_multi_view_recon_capi_load` covers it with two runs and a
recreated context; fix the owner, do not relax the hash).

Every model glob of a selected task (`model_glob`, `owned_globs`,
`covered_globs`, `required_globs`, `light_globs`) must match at least one
`test_catalog_dump_urls --json` row; the preflight fails closed on a pattern
that names an unpublished file (`local_only` rows excepted). Under the default
`exact` fingerprint policy a probe must print at least one string leaf whose
name contains `hash`/`sha`/`digest` (a byte hash of its typed outputs).

## Profiles and Claims

The runner has explicit profiles:

```bash
# Fast local diagnosis. Not release evidence.
python3 benchmarks/aicore/gates/validate_all.py --profile developer \
  --build build_app --backend cuda --output build_app/Testing/aicore.json

# Release/regression claim. Requires a same-host baseline.
python3 benchmarks/aicore/gates/validate_all.py --profile release \
  --build build_app --baseline-build build_app.before --backend cuda \
  --full --output build_app/Testing/aicore-release.json
```

Developer defaults are 2 process repeats, 1 warmup, and 2 timed forwards.
Release defaults are 3 repeats, 2 warmups, and 10 timed forwards; release
requires `--baseline` or `--baseline-build`, rejects `--allow-incomplete`,
rejects every selected row whose accuracy is still legacy prose, and rejects
weaker sampling overrides.

Release and full-matrix accuracy also require an independent `upstream` or
pinned `golden` numeric reference for every selected scenario. Backend-only
`cpu_reference`/`backend_parity`, structural `probe_invariant`, and finite-only
checks cannot qualify. The runner rejects these contracts before preparation
or inference and records `execution_started=false`; a failed preflight is not
an executed numerical matrix.
When one structural or integration row is covered by a sibling numerical row,
the manifest may name `accuracy_owner_scenarios`. Every owner must be selected
in the same strict run, belong to the same task, carry its own independent
numeric gate for the selected backend, and collectively cover every model
asset in the delegated row. The structural row still runs and must pass;
authentication, repeatability, positive detection or box counts, and timing
checks do not count as numerical accuracy evidence. Selecting a delegated row
without its owners fails before downloads.
Baseline comparison requires identical backend, profile, tier, input/model
digests, host identity, and sampling protocol. It compares p50/p95 and other
timing fields with both relative and absolute noise floors.

`--allow-incomplete` is diagnostic-only. Missing downloads, exit-77 probes,
uncovered models, and resource skips are reported as `INCOMPLETE`; that report
cannot support a release, parity, accuracy, or speed claim. `--full` is needed
for a complete matrix claim. The light tier is a declared subset, not an
implicit local-cache discovery. Light members are declared per task: the
sole published quantization when only one exists, full quantization
coverage for small models (ocr/table), and the cheapest behavior-complete
representative (typically q8: the sensitive error amplifier that also
exercises the quantized mul_mat paths) for large multi-quantization
families; f16 acts as the attribution middle layer between q8 and the f32
anchor and belongs to `--full` evidence. There is no quantization-suffix
rule - f32 entries in the light tier are legitimate where they are the
only published tier (loma, deeplsd, facedetect, lightglue).

## Required Evidence Ladder

1. Build and export/ABI contract tests.
2. Probe-level numeric accuracy against the declared reference.
3. Official-protocol end-to-end metric gate on the shipping path with
   production defaults (preprocessing, memory/precision preset, stopping rule)
   and absolute bounds plus upstream-reference deltas.
4. Repeated-forward stability and context recreation.
5. Real checkpoint execution on every claimed backend and quantization.
6. Controlled release-profile A/B for performance changes.
7. Plugin still/live/cancel/stale/error/teardown workflow tests.
8. Agent automation closure: native HELP schema, RPC whitelist, exact CLI
   registry, MCP tools, installed-plugin L3 checks on all three platforms,
   and L4 against the packaged GUI under the offscreen QPA.

Parity is not upstream truth. A stable output hash is not semantic accuracy.
Weight quantization is not evidence of lower activation/KV memory or lower
latency; inspect the graph reservation and report the requested frame/window.

Stored-precision graph parity and checkpoint accuracy are separate claims.
Verify converted GGUF weights against the pinned checkpoint, but do not copy
the candidate's dequantized weights into a reference used to certify original
checkpoint accuracy. Keep the original reference weights and numeric limits;
record quantization failures without relabeling graph parity as accuracy.

When the framework also reproduces a quantized artifact's failure, repair the
artifact instead of switching the whole family to float or changing the
reference. Keep its original filename/digest and failed receipt distinguishable
from the replacement. If correction needs residual tensors or retained float
layers, declare the mixed format, reconstruct at the weight owner before every
backend upload, and test malformed/missing pairs. Pin the new digest and
reproduction tool; verify the unchanged independent gate on all affected
backends and the installed wheel. Publication and fresh-cache preparation are
separate acceptance items; a validated local file does not prove its URL works.

Authenticate checkpoint lineage before choosing an upstream reference. The
release `rmbg_f16/f32.gguf` files contain ZhengPeng7/BiRefNet weights;
`bria-rmbg-*-source-*.gguf` files contain BRIA ONNX exports. Their shared
backbone does not make their weights or image pipelines interchangeable.
Inspect GGUF metadata and pin the matching framework source and weight digest.
Read its actual input and output transforms, including interpolation defaults
and whether uint8 conversion precedes resizing. Test default and strict math
profiles separately; a strict pass does not certify the default profile.

Locate the first divergent tensor before changing numeric policy. Freeze the
reference's optimized graph before adding intermediate outputs, then disable
further optimization for the capture; adding outputs can otherwise change
fusion and make the diagnostic compare different operators. Distinguish
centered RMS, Welford LayerNorm and residual SkipLayerNorm reduction/affine
arithmetic. Reuse the corresponding existing `source_math` implementation
instead of adding another normalization helper. Isolate one backend dispatch
choice at a time and rerun the default profile plus other checkpoint consumers
after the owner fix; a strict-only pass or identical backend hashes is not a fix.

Small golden references consumed by a release gate belong in the repository
with provenance and a verified digest. A temporary reference directory is a
local receipt, not a durable runtime dependency of the manifest; verify the
repository-owned path in the runner tests and rerun the numerical consumer.

## Upstream Behavior and Benchmark Protocol Parity

Operator parity against one upstream CLI call validates tensor math only. An
upstream integration is incomplete until the upstream behavior contract is
audited and implemented across every surface: default inference/memory/
precision/stopping presets and their presets matrix, official benchmark
preprocessing protocol (resize/crop/interpolation/grid), long-sequence single
joint-forward semantics with native chunking/offload, export ordering and
off-by-default post-processing, and official benchmark datasets/metrics.

Every item needs a bound/native-only disposition across C ABI, facade/pybind,
example CLI/recipe, GUI/worker, headless command, JSON-RPC, docs and tests,
with the production default matching upstream and legacy overrides tested.
Named benchmark preprocessing must be owned by the task and validated against
upstream GT transforms; prepared-input shortcuts require an equivalence proof
and a gate on the original-image path. The shipped path needs an
official-metric E2E manifest scenario using the upstream dataset wrappers and
metric functions, recording model/input digests, effective options, backend,
and reference revision. See
[upstream-behavior-parity.md](upstream-behavior-parity.md) for the full gate.

## New Task / Model Gate

Update the owning task catalog, stable URL/cache folder, digest header, catalog
dump, probe target, structured manifest rows, and runner tests together. Add
negative tests for bad downloads, missing coverage, malformed accuracy checks,
and incomplete filtering. Preserve the JSON and Markdown report from the exact
revision and dirty state used for the claim.

## Automation Gate

A new AICore plugin or command is incomplete until all of these identities are
the same: native command keyword, JSON-RPC `aicore.batch` whitelist, Python AI
registry, CLI output, and MCP task resolution. Option metadata has one runtime
owner: the native `HELP RESULT_JSON` schema. Python must not duplicate defaults.

Run L1/L2/L5 without a binary (Linux, macOS, Windows), then L3 against the
packaged binary. L3 queries
every registry task, requires a non-empty option list containing `RESULT_JSON`,
and requires schema `acloudviewer.aicore.batch/1`. Linux CPU/CUDA, macOS, and
Windows installer jobs are separate evidence; success on one platform does not
cover another. Missing plugins and unknown commands fail rather than skip.

L4 runs on the Ubuntu installer job: the GUI starts under `offscreen` on
Xvfb with software Mesa, must serve `ping` before the suite starts, and must
still be alive after it. A GUI that cannot start (no GL context, port taken)
exits or logs instead of crashing or waiting on a modal dialog; that is what
makes an unattended start observable. The CLI-Anything change that a new
registry row depends on must reach its default branch before the
ACloudViewer change is pushed.

## Upstream Reference Checkouts

Every upstream-parity row needs a pinned checkout of the upstream
[MultiViewRecon](https://github.com/Asher-1/MultiViewRecon) reference whose
`vggt-cli` runs the SAME tensor. The current manifest pin (2026-12-15) is
upstream main `4d95fea530aff7be0262a7d1a5325cfddfc1e0a8` with its
`third_party/ggml` submodule at **v0.27.0**
(`a05c9922613c6a2230dbb1d0de679519ecafb4f0`, "ggml : bump version to 0.27.0")
and the four upstream patches `0001`–`0004` (working-tree diff sha256
`80075fbd38f616ba93100704b359ff83e925c1ca3012d3738863dc437e969142`). The
current repository promotes the former `cpp_ggml/` tree to the repository
root; the parity scripts resolve both that root layout and the legacy
`cpp_ggml/` layout carried by older pinned checkouts, and the remote
repository address is the source of truth. The parity probe mirrors upstream
`vggt-cli`'s default GPU runtime profile: CUDA exact-F32 cuBLAS
(`GGML_CUDA_DISABLE_TF32=1`) and Vulkan with NV_coopmat2 off
(`GGML_VK_DISABLE_COOPMAT2=1`), unless the shell overrides those variables.
Upstream v0.27.0 also defaults to the occupancy-aware Vulkan matmul tile
selector (`0020-acv-vulkan-operators`). Building it wrong
fails in two silent ways, both reported as
`reference resolved backend 'CPU', requested '<GPU>'`:

1. The backend switch is the upstream project's own `MAP_GGML_CUDA` /
   `MAP_GGML_VULKAN` (declared in the upstream CMakeLists.txt), not ggml's
   `GGML_CUDA` / `GGML_VULKAN`. `-DGGML_CUDA=ON` alone builds
   `libggml-cuda.so` but leaves `MAP_USE_CUDA` undefined, so `try_cuda()` is
   compiled out and every run falls back to CPU.
2. ggml registers a backend through static initializers, so the default
   `--as-needed` drops `libggml-cuda.so` from `vggt-cli` when no symbol in
   it is referenced directly. Pass
   `-DCMAKE_EXE_LINKER_FLAGS=-Wl,--no-as-needed`.

Verify with `ldd <cli> | grep ggml-cuda` before running a gate. Identity
(`--expect-revision`, `--expect-ggml-revision`, `--expect-ggml-diff-sha256`)
is computed from the working tree, so a checkout carrying unrelated
uncommitted work fails the gate; use a detached worktree of the pinned
revision instead of disturbing a development tree.

`git apply` cannot reproduce a pinned submodule diff that contains staged
files: they become untracked and drop out of `git diff HEAD`, so the hash
misses. Copy the submodule working tree and point its `.git` gitfile at the
shared modules directory when a byte-identical `ggml_diff_sha256` is needed.

LoopMap uses its own reference checkout (`loopmap-ggml`). The frames parity row
`multi_view_recon-upstream-frames-loopmap` pins revision
`07309b3792fef01547f9c3ce9c4b785a3d91de93` with `cpp_ggml` at ggml v1.2.0
`4b326040f9303c302abf1ab9703261be2286b167` and the
`loopmap-ggml-{cpu,cuda,vulkan,alloc}` patch working-tree diff sha256
`4b9c2fdd...`; its identity check rejects a dirty or advanced checkout, so run
it from a detached worktree of that revision. The LoopMap E2E rows
(`multi_view_recon-loopmap-e2e-recon-alignment`,
`multi_view_recon-loopmap-e2e-eth3d-multiview`) resolve the `loopmap_ggml`
reference root supplied to the runner and record its resolved revision (plus
any reference-metric digest) in the report instead of pinning the older
frames-parity revision. The multiview row is the default ETH3D gate: the
TDX-style 2-32-view composition (66 scene x view-count pairs; the manifest
row runs 1 set per pair = 66 sets, the script default is 14 sets per pair =
924 sets) averaged per view count then equally across view counts, with
ETH3D WAI scenes auto-filled from the shared ACloudViewer test-data cache
when the reference checkout carries no data tree. The legacy 2-view
`eth3d-130` protocol is no longer the default. Do not conflate
the two policies: keep pinned rows exact, record the resolved revision in
dynamic E2E reports, and update pins or docs deliberately when upstream
advances.
