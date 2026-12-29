# Upstream Behavior Parity Gate

Read whenever integrating or porting an upstream model, task, model family,
default, preset, preprocessing path, execution schedule, or benchmark claim.
Extends the parent skill: operator-level parity is necessary but not
sufficient. A production integration must reproduce the upstream behavior on
its default path and must prove that with official metrics, not only a probe
against one upstream CLI invocation.

## Why this gate exists

Model math can be ported correctly while the product still diverges from
upstream in ways users notice immediately:

- the upstream highest-value default preset (memory schedule, precision
  profile, stopping rule) is left opt-in instead of becoming the default;
- official benchmark preprocessing (resize/crop/interpolation/grid) is replaced
  by a generic resize path, so numbers stop matching the official protocol;
- the shared application driver silently splits a long multi-view sequence into
  overlapping sliding windows even though the native scheduler owns joint
  attention and internal chunking;
- only a frames-level parity probe against upstream tensor inputs exists, while
  the shipped image-to-result path has no official benchmark gate;
- new options/defaults are wired in headless only, leaving GUI, worker, Python,
  JSON-RPC, legacy overrides, docs or result reports inconsistent;
- upstream reference pins/docs drift from the checkout actually used by the E2E
  gate;
- the convenient legacy slice (for example a 2-view slice or one scene window)
  replaced the model's official headline protocol, hiding view-count-dependent
  gains and producing wrong cross-model rankings;
- a comparative claim mixed published paper rows, differently measured
  upstream harnesses/precision policies and one local arm, or extrapolated a
  least-favourable regime to a universal "best model" statement.

Treat these as integration defects of the same severity as wrong output math.

## Phase 0 - Upstream behavior inventory (before implementation)

Inspect the upstream repository entrypoints, configs, benchmark scripts and
dataset wrappers first. Record in the task README/design notes and in the
manifest gate:

1. **Inference modes, presets and defaults.** Every upstream entrypoint
   (CLI flags, Python orchestrator, benchmark runner) and all of its defaults:
   memory/acceleration schedule presets and their exact values (chunk sizes,
   offload thresholds, retained-output modes), precision/accuracy profiles,
   adaptive stopping loop defaults, seeds/thresholds/caps, optional heads and
   post-processing stages that are off by default.
2. **Preprocessing and benchmark protocol.** For both normal inference and
   each official benchmark wrapper: decode format, target grid, aspect-ratio
   rule, resize/crop/pad order, interpolation filter per upscale/downscale,
   rounding/floor rules, patch alignment, and how depth/intrinsics/poses are
   transformed with the image.
3. **Long-sequence / large-set execution semantics.** Whether the upstream
   default runs one joint forward over all views/frames with internal chunking
   and host offload, or external windows. Which knobs bound frames per pass or
   query tokens, and whether any automatic fallback changes semantics.
4. **Output and export ordering.** Camera/intrinsics conventions, anchor
   conventions, raw/parity export ordering relative to any optional anchor or
   bundle-adjustment stage, and which stages default to disabled.
5. **Official evaluation protocol and reference receipts.** Dataset
   builder/version/split/seed/view selection, metric formulas, absolute
   thresholds, reference arms (backend and quantization), and reference
   checkout revision/digests.
6. **Official headline benchmark protocol and reference table.** From the
   upstream paper/project page, repository README and benchmark scripts,
   extract the protocol the model claims its headline numbers on:
   datasets/splits/samplers/seed, view-count or sequence-length sweep,
   resolution/preprocessing, iteration/preset/stopping rule, precision and
   TF32/autocast policy, aggregation rule (per-view-count equal weight vs
   pooled sets), every reported metric with its direction, and the published
   reference rows of competitor baselines. Record which numbers are
   reproducible locally and which are paper-only context (for example an
   unpublished view-selection sampler). Record the model's native input
   regime (multi-view iterative refinement, pair-wise, monocular) and the
   slices that are valid only for parity/history, never for headline ranking.

New upstream revisions must update this inventory together with the affected
code, tests and docs.

## Required cross-surface disposition matrix

Every upstream preset, default and behavior item gets one disposition across
all delivery surfaces: **bound**, **native-only (explicit reason)** or
**missing**. Missing is a blocker.

| Upstream item | C ABI | facade / pybind | example CLI / recipe | plugin GUI + worker | headless command | JSON-RPC | docs + tests | Default matches upstream? |
|---|---|---|---|---|---|---|---|---|

Rules:

- The production default on every surface must match the upstream default; no
  surface may silently keep a legacy default after an upstream-default change.
- A named upstream preset gets a stable enum/setter in the public C ABI and
  named values in CLI/JSON-RPC (`off|on|offload`, etc). Legacy booleans and
  thresholds remain accepted overrides with documented precedence and tests.
- If a preset is encoded as a boolean/threshold pair in facade/pybind, record
  the exact mapping and precedence in `wheel-audit.md`, expose the upstream
  preset name in the example CLI, and test all three modes plus invalid values.
- Worker and headless must pass the effective schedule into the task and emit
  it once in the console log; result/report JSON carries the effective preset
  name and resolved numeric values.
- Add precedence tests for: default, each preset, each legacy override, and
  invalid values (C ABI contract test plus headless/example path).

## Official benchmark preprocessing gate

- Implement each official benchmark preprocessing path as a named
  preprocessing/resize mode owned by the task (AICore), matching upstream
  order, interpolation filter, cover/contain rule, center crop, rounding and
  target grid ratio. Do not approximate it with an existing generic resizer.
- Validate the named mode against the upstream transform function on edge
  inputs: landscape and portrait sources, aspect mismatch, downscale and
  upscale, exact-grid identity, and intrinsics/depth transforms. Assert the
  output grid and numeric transform bounds.
- A prepared-input fast path is allowed only when the official dataset wrapper
  has already produced the exact final frames and the task path is identity on
  them. Document that equivalence and keep at least one gate exercising the
  original-image preprocessing mode.

## Official headline protocol and model-regime gate

- Do not substitute a convenient slice, legacy wrapper or single scene window
  for the upstream headline protocol. If upstream defines a view-count,
  frame-count or sequence-length axis (for example TDX-style ETH3D 2-32 views
  with equal weight per view count), run the sweep and report the curve;
  never extrapolate a cross-model ranking from a 2-view/least-favourable slice
  or one scene/window.
- Record the model's native operating regime (multi-view iterative refinement,
  pair-wise, monocular, streaming) and reject protocols outside it from
  "headline accuracy" claims. A slice that is legitimate for integration
  parity can still be invalid for ranking; label it as parity/history only.
- Extract and keep the upstream published reference row(s) for the headline
  protocol, including competitor rows when published. Distinguish three
  evidence classes and never merge them into one ranking:
  1. paper/project-page context (possibly unpublished sampler or harness),
  2. same-protocol same-harness cross-model measurement (all arms rerun on the
     same assets, sampler, preprocessing, metrics and precision policy),
  3. single-model upstream parity (integration vs its own upstream reference).
- If the paper's headline protocol cannot be reproduced exactly (unpublished
  sampler/seed/checkpoint), say so in the report and label local numbers as a
  composition reproduction, not a paper reproduction target.

## Long-sequence and memory-schedule gate

- When the upstream default is a chunked/offload joint schedule, GUI worker and
  headless must default to it and keep one joint forward over all views/frames;
  the native scheduler owns internal chunking. The shared driver must not
  silently split the sequence into overlapping windows while the native
  schedule preserves global attention.
- Explicit frames-per-pass/window overrides and responsive streaming remain
  deliberate escape hatches; label that their quality can differ from the
  single joint forward.
- Verify a sequence larger than the legacy shared-driver budget: the report
  must show one driver chunk / `frames_per_pass == N`, active internal
  query/frame chunks and offload, bounded pool/memory use, and truthful
  timing. Exercise the other upstream presets on a small sequence too.
- Log the effective schedule once per run and report effective values in
  `RESULT_JSON`/result metadata.

## Official-metric E2E accuracy gate

- A same-tensor parity probe against an upstream CLI validates operator path
  only; it does not validate the shipped image-to-result path or production
  defaults. Every claimed family needs an E2E gate that runs the shipping
  headless or installed plugin path with production defaults through the
  official benchmark protocol.
- Use upstream dataset wrappers and metric functions from the pinned reference
  checkout rather than re-deriving approximations. Report official metric
  families (pointmap/depth/pose/stopping/cloud etc.), absolute thresholds and
  deltas against the published/reference arm.
- Register the gate as a structured manifest scenario (schema 2 `accuracy`
  object, `require_metrics`, model glob bounded to the evaluated files) and
  write a report JSON containing model SHA, backend/device, effective options,
  per-case diagnostics, reference revision and digests.
- Missing reference checkouts or assets exit 77; explicitly supplied corrupt
  assets fail. Do not replace official metrics with synthetic checks or
  lower thresholds to pass.
- Prepared-input E2E shortcuts must be paired with validation of the
  original-image preprocessing mode, and both must be named in the report.

## Comparative and superlative claim gate

Any "best", "leading", "outperforms", "faster than" or "beats <model>"
claim in code, docs, console output, examples, reports or hand-back notes
requires all of:

- same protocol, assets, sampler/seed, preprocessing, metric formulas,
  backend/device, quantization/tier, shipped inference path and production
  defaults across every compared arm;
- matched precision policy (TF32 on/off, bf16/fp32, accuracy profile) or an
  explicit both-policy sensitivity measurement proving the ranking does not
  depend on it;
- the complete official metric table (all metrics with direction) and the
  native input-axis sweep, not a hand-picked subset or a single slice;
- heavy-tailed distributions reported with median and outlier-trimmed means
  beside the raw mean, naming catastrophic samples that dominate the mean;
- a machine-readable report with model digests, revisions, effective options,
  per-case diagnostics and the claim's protocol provenance;
- explicit labeling when a statement quotes an upstream published table rather
  than a local rerun, and never mixing a local arm with a differently measured
  upstream competitor row.

If a superlative claim cannot meet this bar, downgrade it to a neutral
description ("supports X", "measured on protocol Y with defaults Z") or label
it "upstream paper context, not reproduced locally". When new same-protocol
evidence changes a ranking, update the stale superlative sentences in plugin
READMEs, guides, CLI/RPC docs, Python help and table notes in the same
change.

## Reference revision policy

- Pinned parity rows declare the exact upstream revision, submodule/ggml
  revision and patch diff hash, and enforce them at runtime. A dirty or
  unexpected checkout fails instead of silently passing; use a detached
  worktree for the pinned revision.
- Dynamic E2E rows may consume a resolved reference checkout
  (`--reference`). They must record the resolved revision (and any
  reference-metric digest) in every report, fail loudly when an optional
  expected pin is supplied and mismatches, and still exit 77 when the reference
  is genuinely absent.
- Docs and manifest text must distinguish pinned parity revisions from dynamic
  E2E revisions. When upstream advances, update the pin or re-baseline
  deliberately; do not leave stale pin prose or silently drop identity checks.

## Exit criteria

- [ ] Upstream behavior inventory exists and covers defaults, presets,
      preprocessing protocol, long-sequence schedule, export order and official
      metrics/reference receipts.
- [ ] Cross-surface disposition matrix has no missing item; production default
      matches upstream on C ABI, facade/pybind, example CLI, GUI/worker,
      headless and JSON-RPC.
- [ ] Named official preprocessing mode is implemented and validated against
      upstream GT transforms; prepared-input shortcuts document equivalence.
- [ ] Long-sequence run proves single joint forward plus native chunk/offload
      behavior and memory bound under the default preset.
- [ ] Official-protocol E2E numeric gate runs with production defaults, is
      registered in the manifest, and passes absolute and reference deltas.
- [ ] Reference pins/dynamic revisions are documented, enforced or recorded,
      and the evidence report names revision, digest, backend and options.
- [ ] Official headline benchmark protocol, model-native input regime (for
      example view-count sweep), aggregation rule and upstream reference table
      are recorded; paper-context, same-protocol cross-model and single-model
      parity evidence are separated.
- [ ] Every comparative/superlative claim has same-protocol same-shipping-path
      evidence with matched precision policy, the full metric table and the
      input-axis sweep; stale superlative docs are corrected.
- [ ] No stale default/preset/preprocessing sentence remains in plugin README,
      guides, JSON-RPC descriptions, CLI docs or Python help.
