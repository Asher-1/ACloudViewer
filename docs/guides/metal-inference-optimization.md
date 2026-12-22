# Metal Inference Performance Optimization Experience (ggml)

This document summarizes the **reusable patterns** and **pitfall checklist** accumulated while optimizing ggml Metal backend inference performance on Apple Silicon (M2 Max). Applicable scenario: when integrating a new model (YOLO detection/segmentation, RF-DETR, depth, etc.), if first-time Metal inference is slow, use this document to systematically locate and eliminate bottlenecks.

> **Core conclusion (first principles)**: Apple Silicon's GPU compute is released through **dedicated matrix units** (simdgroup matrix multiply). If a kernel does not take the matrix-unit path (e.g., scalar element-wise loops, too few elements per thread causing low threadgroup utilization), performance can differ by 10–100×. All optimizations revolve around this constraint.

---

## 1. Profiling Methodology: Find the Real Bottleneck with per-op Profile

### 1.1 Don't guess, measure

ggml-metal ships the **GGML_METAL_OP_PROFILE** environment variable (must be enabled in `ggml-metal-context.m`), which gives per-op GPU execution time:

```objc
// Insert an env-gated branch at the start of the @autoreleasepool in ggml_metal_graph_compute
if (getenv("GGML_METAL_OP_PROFILE") != NULL) {
    static int s_profile_after = 3;  // start after the 3rd compute (ensure pipeline cache)
    if (s_profile_after > 0 && --s_profile_after == 0) {
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        // op_init 9-arg signature: dev, cb, gf, gi, gi+1, false, false, false, 0, 0
        ggml_metal_op_t op = ggml_metal_op_init(ctx->dev, cb, gf, gi, gi + 1,
                                                 false, false, false, 0, 0);
        ggml_metal_op_encode(op, 0);
        ggml_metal_op_free(op);      // free first (internal endEncoding) then commit
        [cb commit];
        [cb waitUntilCompleted];
        fprintf(stderr, "[op-profile] idx=... src=[%s,%s] k=%lld ... gpu=...us\n", ...);
        return GGML_STATUS_SUCCESS;
    }
}
```

> **Attention**: do **not commit** the profile branch (it is an env-gated local debugging tool). It must not be included in patches.

### 1.2 Bottleneck Pattern Recognition

Identify three root-cause classes from profile output:

| Pattern | Signature | Root cause |
|---------|-----------|------------|
| **Fragmented threadgroups** | op avg duration short (<10μs) but huge count (hundreds of same-class ops), large total | too few elements per threadgroup, low GPU core utilization |
| **Scalar path** | mul_mat with K<64 significantly slow (0.1 TFLOPS class) | Apple Matrix Unit requires K≥64 to activate the matrix path; when K is too small it degrades to element-wise scalar kernels |
| **Bandwidth saturation** | UNARY / CPY-class ops reach ~310 GB/s | kernel is at the hardware bandwidth limit; further optimization requires reducing intermediate tensor traffic (graph-level fusion) |

---

## 2. Six Reusable Kernel Optimization Patterns

Each pattern below includes applicable conditions and measured benefit magnitude (based on BiRefNet-Swin-L / YOLOv8 / RF-DETR on M2 Max 64GB).

### Pattern A: Flat-grid flattening + division elimination

**Root cause**: IM2COL defaults to a 3D `(OC, OH, OW)` layout; when `[IC, KH, KW]` is large while `OC` is small (e.g., conv with OC=1), each threadgroup processes only 1×9 elements, leaving the GPU execution units severely idle.

**Solution**: collapse the multi-dimensional grid into a 1D `total/thread_elements`, using an **hw-carry increment** (hw-carry chain) inside the thread instead of per-element modulo division:

```metal
// each thread processes 16 channels (4×float4)
const int total = IC * OH * OW;        // CHW
const int total4 = total >> 2;
const int i0 = idx * 16;               // 4 float4 per thread
for (int j = 0; j < 16; j += 4) {
    int c = (i0 + j) >> 2;             // carry: h*w increments, c carries
    int h = c / OW;
    int w = c - h * OW;
    // ... im2col gather
}
```

**Applicable conditions**: most beneficial when `OC * N == 1` and `CHW` is a multiple of 4 (float4 alignment). Even better when `CHW` is large and 16-aligned.

**Benefit magnitude**: IM2COL from 1382ms → 142ms (**-90%**), the single largest kernel win in this optimization pass.

### Pattern B: Multi-element per thread + float4 vectorization

**Root cause**: each threadgroup dispatch has fixed overhead; kernels processing 1 element per thread make the GPU spend most time on dispatch and threadgroup management.

**Solution**: each thread processes 4 or 16 elements, loading/storing once with `float4` / `float16` vector types; the grid shrinks to `1/4` or `1/16`.

```metal
// each thread processes 4 float4s (16 elements total)
const int total = args.ne * ...;
const int idx = tgpig.x * ntg * ... + tiitg;
const int i0 = idx * 16;
// read 4 float4s
float4 v0 = src[i0/4 + 0];
float4 v1 = src[i0/4 + 1];
float4 v2 = src[i0/4 + 2];
float4 v3 = src[i0/4 + 3];
```

**Applicable conditions**: large `total` (>10000 elements), bandwidth-bound kernels (UNARY, BIN, GET_ROWS). Not suitable for compute-intensive kernels (matrix multiply), where thread count is already saturated.

**Benefit magnitude**: BIN_OP from ~146ms down 60%+; GET_ROWS from 7.2ms → ~2ms (**-72%**).

### Pattern C: Broadcast / row-special-case modulo elimination

**Root cause**: when a matrix is broadcast by row (`ne0 == ne10`), the per-element `i0 % args.ne10` modulo instruction costs many GPU cycles.

**Solution**: extract the **broadcast special case** (`args.ne10 <= 1`: global scalar) and the **row-aligned special case** (`args.ne10 == args.ne0`: same value per row), using branchless unconditional assignment to eliminate division:

```metal
const bool b_scalar = args.ne10 <= 1;
const bool b_row = args.ne10 == args.ne0;
if (FC_bin_op == 0) {       // ADD
    for (int j = 0; j < 4; ++j) {
        const int i0j = i0 + j;
        const int i10 = b_scalar ? 0 : (b_row ? i0j : i0j % args.ne10);
        d[i0j] = a[i0j] + b[i10];
    }
}
```

**Applicable conditions**: binary ops with `M=N` (or `ne0 == ne10`). Metal's threadgroup uniform branch overhead is near zero when all threads in a warp take the same path.

**Benefit magnitude**: BIN_OP saves 1 integer division and 1 modulo per row; combined -20~50% (when combined with per-thread multi-element).

### Pattern D: K<64 F16 matrix multiplication threshold relaxation

**Root cause**: Metal's simdgroup matrix multiply requires K≥64 to activate the matrix-unit path (`kernel_mul_mm`); with K<64 it degrades to the matrix-vector scalar kernel (`kernel_mul_mv_f32_f32`) at roughly **0.1 TFLOPS** (1/100 of the matrix path).

**Solution**: relax the threshold from 64 to 16 for `f16×f16` combinations:

```cpp
// in ggml-metal-ops.cpp, in get_extra_buffers_mul_mat or the dispatch branch
props_dev->has_simdgroup_mm &&
    ((ne00 >= 16 && op->src[0]->type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F16)
     || (ne00 >= 64))
    && ne11 > ne11_mm_min
```

> **Extremely important constraint**: **relax only for f16×f16**. For f32, taking the matrix path with K<64 is catastrophically slow (regresses from 38ms on the scalar path to 2487ms), because the f32 matrix path's dequantize_f32 overhead is unacceptable at small K.

**Applicable conditions**: the model has multiple `[M, K]×[K, N]` shapes with f16 weights where K is in [16, 63] (typical: conv K=27 output channels, MLP K=32, etc.). f16 models (recommended inference format) benefit directly.

**Benefit magnitude**: conv K=27 from 38.4ms → 1.6ms; the whole YOLO v8 inference chain from 51.4ms → 14.5ms (**-72%**, including accumulated IM2COL speedup).

### Pattern E: Small-K GEMM f16 weight conversion (matrix-unit path lock-in)

**Root cause**: f32 weights go through `kernel_mul_mm_f32_f32` in Metal, where weight loading uses the `dequantize_f32` scalar path (4-byte loads instead of 64-byte cacheline bursts), giving poor bandwidth utilization — especially impactful for small-K conv/MLP GEMMs.

**Solution**: in the AICore graph construction phase, specify conv weights and QKV/Proj linear-layer weights as F16 for the `use_metal` path:

```cpp
// in rmbg_graph.cpp
ggml_tensor *w16 = weight_f16(prefix + "weight");  // F16 weights
ggml_tensor *col16 = ggml_im2col(ctx, w16, ..., GGML_TYPE_F16);
// F16 im2col + F16 weight → kernel_mul_mm_f16_f16 matrix-unit path
```

Also set the F16 im2col output to F16 (reduces write bandwidth), controlled together with the `metal_f16_gemm` option in Metal graph construction.

**Applicable conditions**: the model has many small-K (≤256) GEMMs (conv IC→OC, MLP hidden→4×hidden, etc.). For large-K GEMMs (≥3072) the matrix path is **already saturated** (~10 TFLOPS), and f16 conversion brings no benefit.

**Benefit magnitude**: f16 conversion of the conv chain reduces ~50%+ (K-size dependent); full model from 2534ms → 933ms (**-63%**, combining all optimizations).

### Pattern F: Graph-level Op Fusion

**Root cause**: ggml computation graphs contain many reshape/cont/permute copy operations (RMBG original graph: 6461 nodes, including RESHAPE 1266, CONT 551, PERMUTE 359). These ops add no compute but move large tensors ([3072, 1024] class), accumulating significant time.

**Solution**: replace common multi-op chains with custom kernels:

| Fusion scenario | Before | After | Benefit |
|-----------------|--------|-------|---------|
| **SWIN_QKV Layout** | add + 3×(cont + permute + cont) | 1 kernel (bias fusion + reorder write) | -179ms |
| **Flash Attention** | QK matmul + scale + softmax + AV matmul | 1 kernel (kernel_flash_attn_ext_f32) | -828ms |
| **Conv + Bias** | im2col + matmul + add + bias | 1 kernel (GPU-generic, needs custom op) | depends |

**Applicable conditions**: identifiable at graph-construction time (fixed graph structure), and the new kernel's flag-reorder logic must be **bitwise-equivalent** to the original copy chain (verified with output_hash).

**Benefit magnitude**: flash attention always pays off (-800~1000ms class, proportional to QKV reorder count). qkv layout fusion saves ~3 cont+permute per block when multiple attention blocks exist.

---

## 3. Graph Construction Decision Patterns (AICore layer)

### 3.1 Metal backend detection

**MTL0 trap**: `ggml_backend_name()` returns the device name (e.g., `"MTL0"`), **not** the fixed `"Metal"` string. Must match both:

```cpp
use_metal = name && (std::strstr(name, "Metal") || std::strstr(name, "MTL"));
```

### 3.2 Conditional gating for f16 weight conversion

Configure Metal independently in `GraphOptions`:

```cpp
struct GraphOptions {
    bool cuda_f16_gemm = false;       // CUDA default OFF (explicit user opt-in)
    bool metal_f16_gemm = true;       // Metal default ON (F16 is the only matrix-unit path)
};
```

Derivation of `use_f16_gemm`:

```cpp
use_f16_gemm =
    (use_cuda_custom && !strict_math && cuda_f16_gemm) ||
    (use_metal && !strict_math && metal_f16_gemm);
```

In `strict_math` mode, f16 conversion is forbidden to keep pure FP32 precision.

### 3.3 Three-quantization consistency verification

> Before grayscale release, verify precision consistency across f32/f16/q8 **three quantizations** (f32/f16 output_hash should be exactly identical; q8 differs in hash due to the dequantization path, but contract passes).

```bash
# RMBG contract tests
AICORE_TEST_RMBG_MODEL=<f16.gguf> test_rmbg_capi_contract
AICORE_TEST_RMBG_MODEL=<f32.gguf> test_rmbg_capi_contract
AICORE_TEST_RMBG_MODEL=<q8.gguf> test_rmbg_capi_contract
# Performance should be consistent across the three quantizations (±1%) — Metal bottleneck is the activation path, weight quantization does not affect performance
```

Three-quantization performance consistency (±1%) is a unique Metal characteristic (q8 is faster on CUDA); the reason: the bottleneck is in the **activation path** (the matrix multiply itself), not weight bandwidth.

### 3.4 Hoist step-invariant operands out of the replay loop (sam3d SS flow)

A diffusion/flow-matching graph built once and replayed per Euler step (and per
CFG branch) recomputes every node whose operands never change. Two such classes
exist in the sam3d SS flow, both hoisted Metal-only in `session.cpp` with the
same mechanism: bind an external persistent buffer BEFORE `alloc` (the gallocr
then treats the node as external), compute it once in a prep graph, clear
`GGML_TENSOR_FLAG_COMPUTE` so every replay skips it (bit-exact: same kernel,
same operands, only the computation timing changes).

1. **Weight CPY**: dequantize/upcast casts whose src is a leaf GGUF tensor
   (475 nodes, ~963M redundant elements per replay removed).
2. **Cross-attn K/V GEMMs**: `MUL_MAT` nodes with `src[1] == cond` (48 nodes =
   24 blocks x 2 modalities). The cond tokens are step-invariant, but CFG feeds
   two variants (real tokens / zeros), so each node owns TWO persistent buffers;
   a prep replay per variant fills them, and the replay loop only swaps the
   active `->data`/`->buffer` pointer before `run` (no re-alloc needed: the
   backend encodes kernels from the current tensor pointers each compute).

Evidence (M2 Max, q4_k, sacre_coeur1.jpg, 25 steps, clean 0035+0036 lib):
349 per-step SS dumps bit-exact (rel_rmse = 0) vs the pre-hoist baseline and the
F32 reference; controlled bench A/B SS flow 166.3s -> 149.5s (-10.1%). The
residual bias-add and K/V split copies stay in the replay (cheap elementwise).
Do NOT hoist nodes whose operands depend on the evolving latent (Q projections,
self-attn K/V, adaLN) — only pure functions of invariant inputs qualify.

The same mechanism was trialed on the SLat flow (24 cross-attn `to_kv` GEMMs
over the F16 cond cast, two CFG variants) and REJECTED by controlled A/B: it is
bit-exact (13/13 per-step SLat latents identical, rel_rmse = 0, full-pipeline
geometry hash unchanged), but the thermal-matched SLat-only 25-step wall clock
is 164.6s with vs 164.7s without — no measurable dividend. The K/V share of the
SLat loop is only ~3% of its FLOPs (5496 cond tokens against a heavy sparse
trunk), unlike SS where the hoist removed ~10%. Fixed-order A/B pairs on this
host faked a +9-14% "regression" purely from thermal inheritance (the second
run inherits a hotter GPU); cooldown-matched, order-reversed runs were required
to see the truth. Do not land the SLat hoist; the stage bisect gained
`--coords-path` from this experiment, which makes `--stage slat` usable with a
pinned SS coords.samt.

### 3.5 Size the GraphContext pool for the sparse mesh decoder (SIGSEGV)

The portable SLat mesh decoder graph (`mesh_decoder_graph.cpp`) materializes one
tensor object per sparse-conv kernel offset (27 per token tile) and per swin
attention bucket, and the two-stage SparseSubdivide multiplies the support by 64
(28k input tokens -> 1.82M output tokens). On a real surface support the build
consumes ~31 MB of context pool; the default 32 MB `GraphContext` reserve then
cannot fit the 65536-node cgraph (several MB more). In a release ggml build
`ggml_new_object` returns NULL once the pool is exhausted and
`ggml_new_graph_custom` dereferences it -> SIGSEGV at address 0x0 (with
assertions enabled the same exhaustion aborts inside `ggml_new_object`).
`run_mesh_decoder` now reserves 256 MB. The Gaussian decoder does NOT subdivide
(it stays at the input support), but its portable swin path has the SAME
per-bucket tensor explosion: on a larger real-surface support than the
sacre_coeur gate image, its default 32 MB pool exhausted mid-build and crashed
the GUI plugin with the identical signature (`ggml_new_graph_custom` NULL-object
deref, return site right after `GsDecoderGraph::build()` in `cmd_e2e`). The
"no subdivision => fits 32 MB" assumption was falsified by that crash; the
Gaussian decoder `GraphContext` in `session.cpp` now reserves the same 256 MB.
Diagnose with `sam3d_mesh_graph_probe <models_dir> [n_tokens]
[reserve_mb] [backend] [dense|scatter|shell]`, which prints pool usage and whether
the cgraph allocation succeeds; a smooth synthetic shell understates the bucket
count of a real surface, so validate the fix with the production bench.

### 3.6 Distilled 12-step SLat deployment schedule (sam3d)

The repository trajectory gate fixes 25 Euler steps for both samplers; the
official deployment pipeline (`pipeline.yaml`) distills the SLat trajectory to 12
steps (rescale_t = 1, CFG strength = 1). The step counts are independent options
(`aicore_sam3d_options_set_steps(opts, ss_steps, slat_steps)`); the SS gate stays
25 while SLat runs 12. Measured on M2 Max (q4_k, sacre_coeur1.jpg, seed 42,
production C API path): full e2e 316.9s (SLat 25) -> 189.0s (SLat 12), a 1.68x
speedup, with identical Gaussian count (910080 = 28440 coords x 32, set by the
unchanged SS occupancy) and a valid finite mesh (529478 vertices vs 526250 at 25
steps). The distilled schedule changes Gaussian attributes / mesh geometry
slightly, so it is a deployment-caliber A/B, not a bit-exact transform: gate it on
finite/stable output plus Metal-vs-CPU parity at the same step count, not on
identity with the 25-step trajectory.

Geometry gate closure (M2 Max, q4_k, sacre_coeur1.jpg, seed 42, production cond
path): Metal SS25/SLat12 gives 57745 occupancy coords -> 28440 surface-pruned
support, 910080 Gaussians, 529478 mesh vertices / 1059080 triangles, finite and
hash-stable across repeats (geometry_sha12 bf194e79c226). The CPU reference at
the same schedule gives 57826 -> 28539, 913248 Gaussians, 536736 vertices /
1073516 triangles, also finite/stable. The 81-token occupancy gap (0.14%) is a
pre-existing SS-stage backend difference, NOT a distillation effect: CPU at
SLat 25 and SLat 1 both report 57826, and Metal reports 57745 at both SLat step
counts (occupancy is fixed before SLat runs). Direct set comparison with a
pinned Metal-fused condition (stage bisect `--stage ss`, coords.samt export):
28028 shared coords of 29056 union = IoU 0.9646; the fused cond tokens differ
by max 1.87e-2 abs (mean 6.2e-4 vs 0.55 rms) from F32 reduction-order
differences in the DINO/fuser matmuls, which the hard occupancy threshold
amplifies into boundary-token flips. Gate verdict: deployment-caliber parity
holds (finite/stable/non-degenerate, IoU >= 0.95, counts within ~1.5%); trajectory
bit-exactness across backends does not hold and is not claimed. The distilled
schedule is registered as manifest scenario `sam3d-e2e-q4k-slat12`.

Note the two condition-attention modes are NOT interchangeable: the production C
API path sets `cond_manual_attention = true` (strict-F32 condition attention; the
flash K/V path perturbs the DINO outlier channels), while the stage-bisect parity
ladder uses the default flash path. They produce different condition tokens and
therefore different occupancy (e.g. 57745 production vs 11046 bisect on the same
image). This is a backend-agnostic graph-construction flag, not a Metal bug;
compare like-for-like when attributing coords differences.

### 3.7 Context-owned readback buffers (lingbot Metal exit-time assert)

Symptom: inference passes with a stable output hash, but the process aborts at
exit with `GGML_ASSERT([rsets->data count] == 0)` in `ggml_metal_rsets_free`.
Root cause: a function-local `static ggml_backend_buffer_t` used for the KV
cache-capture D2H readback was never freed at context release. On Metal the
device exposes no host buffer type (`get_host_buffer_type = NULL`), so the
"pinned host buffer" fallback allocates a device buffer that registers in the
residency sets; the static outlives `release()` and the assert fires when the
static Metal device vector is destroyed during process exit. Diagnosis lever:
`GGML_METAL_NO_RESIDENCY=1` A/B isolates residency as the trigger (exit 0 with
it, abort without); then grep the task for process-lifetime ggml objects.
Fix: move the buffer into the task context state and free it in `release()`
before the backend lease is released — no ggml patch. Verified: exit 0, identical
output hash (`ae3f7f6dcc396308`), lingbot capi tests pass. Rule: any ggml object
that registers device-side state must be context-owned, never a function-local
static.

### 3.8 Multi-plugin Metal acceptance snapshot (M2 Max, measured)

| Plugin / task | Probe | Result |
|---|---|---|
| qSAM3D / sam3d | bench_sam3d_backend_acceptance (q4_k, seed 42) | SLat25 316.9s -> SLat12 189.0s (1.68x); finite/stable; coords IoU 0.9646 vs CPU at the same schedule; runner scenario sam3d-e2e-q4k-slat12 PASS |
| qLingbotMap / lingbot | test_lingbot_capi_load (metal) + dump_lingbot_frames A/B vs upstream lingbot-map-cli rebuilt on this host | exit 0 after the context-owned readback fix; output_hash ae3f7f6dcc396308 unchanged; capi ctest 2/2. Metal tracks the engine CPU path (same drift signature); the engine itself drifts from the pinned upstream goldens in depth/conf on BOTH backends — see §3.9 |
| qVLXSeek / vlx | test_vlx_probe (q8_0 vision+llm, detection) | PASS; e2e p50 1.60s; Metal vs CPU token_hash BIT-EXACT equal (2a9522e8...) and identical answer; CPU p50 27.3s -> Metal 17.1x |
| qMultiViewRecon / multi_view_recon | test_multi_view_recon_upstream_frames (vggt-omega q8_0, courtyard pair, 3 views) + upstream vggt-cli reference built on this host | AICore CPU vs upstream CPU BIT-EXACT (max_abs 0 on depth/conf/pose); Metal vs upstream Metal max_rel 4.6e-4 (passes the official images-profile tolerances, fails the atol-0 frames profile); Metal e2e 1.25s vs upstream Metal 45.9s |

CUDA/Vulkan cannot execute on this macOS host; cross-backend alignment is
evidenced against the CPU reference at identical schedules plus the op-level
bit-exact dumps, and the strict-F32 throughput ceiling vs CUDA TF32/f16 fast
paths is a documented physical limit (Apple Silicon matrix units are f16-only
until M5), not a pending optimization.

### 3.9 Upstream-truth audit on the Metal host (measured)

> Historical note (2026-12-15): the §3.9/§3.10 measurements below were taken
> against earlier pinned upstream reference snapshots and are kept as
> historical evidence only. Current upstream
> [MultiViewRecon](https://github.com/Asher-1/MultiViewRecon) main (`4d95fea5`)
> pins `third_party/ggml` at **v0.27.0** (`a05c9922`) with the four-patch stack
> `0001-0004`; AICore's embedded llama.cpp ggml is also 0.27.0, so the CUDA
> flash-attention twin has been retired.

Method: clone the pinned upstream reference repos into disposable local
checkouts, build their CLI for the backends this host can run, feed both
engines the IDENTICAL preprocessed f32 tensor bytes, and compare every typed
output with the official comparators. This upgrades the audit from "Metal vs
CPU proxy" to "Metal vs upstream truth on the same backend kind".

- qVLXSeek: Metal and CPU produce the BIT-EXACT same token_hash
  (2a9522e8...) and identical detection answer on the pinned demo image;
  Metal p50 1.60s vs CPU 27.3s (17.1x). Closed.
- qMultiViewRecon ([MultiViewRecon](https://github.com/Asher-1/MultiViewRecon)
  historical snapshot, then-pinned reference): AICore CPU vs
  upstream CPU is BIT-EXACT
  (max_abs 0 on depth/depth_conf/pose, 3 views, courtyard pair, q8_0). AICore
  Metal vs upstream Metal: max_rel 4.6e-4 (depth 1.4e-4 abs, conf 3.9e-3 abs,
  pose
  1.2e-7 abs) — passes the official `images`-profile tolerances, fails the
  atol-0 `frames` profile. The residual is ggml-lineage kernel noise (AICore
  carries the llama.cpp-embedded ggml, the then-pinned reference had a
  different kernel lineage); closing it to bit-exact would need a Metal
  kernel twin vendored like the former CUDA one. Speed: AICore Metal e2e
  1.25s vs upstream
  Metal 45.9s. Note: the pinned ggml
  working-tree diff sha256 (8e87111a...) is not reproducible from the
  published patches on a fresh checkout (measured be4f9914...); both patches
  touch CUDA-only translation units and are inert
  in the CPU/Metal reference builds, so the manifest row was fail-closed until
  the current v0.27.0 re-pin while this manual comparison remains valid
  historical evidence.
  The upstream-frames probe also needed a Metal family-name fix: ggml reports
  "MTL0", which the fail-closed fallback guard misclassified as a backend
  fallback (`device_matches` now accepts the mtl/metal spellings).
- qLingbotMap (`lingbot-map-ggml@156117ff`, ggml 8599e0e Aug-2026 llama.cpp
  sync; the pinned revision has NO Metal backend, so upstream Metal truth
  does not exist): the upstream CLI rebuilt on this host (ARM CPU, 4 threads,
  --kv-f16 strict --kv-scale 2 --kv-window 8, same frames.bin) PASSES every
  x86-captured CPU golden tolerance (depth_pool 0.0034 <= 0.02, conf 0.0165
  <= 0.05), while the AICore engine fails depth/conf on BOTH CPU and Metal
  with the same signature (depth_pool ~0.068, conf ~4.0; pose/quat stay in
  band). Root cause: the goldens were captured 2026-09-27, BEFORE the
  repository replaced standalone ggml with the llama.cpp-embedded ggml
  (Nov-2026 sync); the recursive KV stream amplifies the kernel-lineage fp
  delta into O(1) conf differences. This is an engine-level parity gap, NOT
  a Metal misalignment: Metal executes the same numerics as the engine CPU
  path. Closure requires re-capturing the goldens against the current ggml
  lineage on the calibration host (or a stage-bisect proving the delta is
  benign reduction-order noise), not a Metal kernel change.

### 3.10 multi_view_recon Metal residual closed by same-lineage upstream rebuild

The §3.9 multi_view_recon residual (max_rel 4.6e-4 vs the then-pinned
older-lineage upstream Metal reference) is now attributed and closed WITHOUT
any AICore code change or kernel-twin vendoring:

- Method: rebuild the then-pinned upstream MultiViewRecon CLI
  (https://github.com/Asher-1/MultiViewRecon) against the repository's EXACT
  ggml tree (the llama.cpp-embedded ggml, ACV Metal patches included) in a
  disposable reference checkout/build. All 93 ggml API symbols the upstream
  uses exist unchanged in the current headers — zero upstream source edits.
  The two published upstream ggml patches touch CUDA-only translation units
  (inert on Metal), so omitting
  them in the same-lineage build is numerically justified.
- Gate: AICore Metal candidate vs same-lineage upstream Metal (identical
  frames.bin, q8_0, 3 views, courtyard pair) is BIT-EXACT — max_abs 0 on
  depth/depth_conf/pose, official `frames` profile (atol 0) PASS
  (`compare_multi_view_recon_parity.py --profile frames`).
- Attribution: the two upstream Metal builds themselves (same-lineage vs
  then-pinned older lineage, AICore not involved) differ by depth max_abs
  1.448e-4, depth_conf 3.936e-3, pose 1.192e-7 — the entire §3.9 residual
  lives between the ggml lineages, not in the AICore graph or dtype path.
- Conclusion: the AICore multi_view_recon Metal path is numerically exact against
  same-lineage upstream truth; the atol-0 gap vs the then-pinned old-lineage
  reference is pure ggml kernel-lineage drift. No Metal kernel twin is needed;
  the manifest row has since been re-pinned to upstream main `4d95fea5` /
  ggml v0.27.0 `a05c9922` (see the qMultiViewRecon README).

### 3.11 Post-fix Metal defect sweep (M2 Max, measured)

After the Gaussian-decoder GraphContext fix (§3.5), all four tasks were
re-probed on Metal with real assets; no crash, numeric anomaly, or speed
regression remains:

| Task | Probe | Result |
|---|---|---|
| sam3d | production bench (q4_k, SS25/SLat12, seed 42) | 910080 gaussians / 529478 verts, geometry_sha12 bf194e79c226 unchanged, finite/stable, e2e 192.9s, no SIGSEGV |
| lingbot | test_lingbot_capi_load (metal) | f16 exit 0, output_hash ae3f7f6dcc396308 unchanged; q8 exit 0, hash 0519adf2089eee80 stable; no exit-time residency assert |
| vlx | test_vlx_probe (q8_0 vision+llm) | PASS, token_hash 2a9522e8... unchanged, p50 1.45s |
| multi_view_recon | test_multi_view_recon_capi_load (q8_0, courtyard pair) | exit 0, output_hash db6032ede6c61d4c unchanged, e2e 1.07s |

The pool-exhaustion audit found no further fixed-32MB `GraphContext` sites
with scene-scaled object counts: the SS flow latent is fixed (64^3), the SLat
flow uses `gb_attention` + bounded gather chunks, and trellis/querysplat size
their contexts from declared node budgets.

Side fix found by the sweep: the qVLXSeek cold-download test gated on
`https_proxy` being set but never applied it to Qt (`QNetworkAccessManager`
does not read proxy environment variables), so on a proxy-only host the
download attempted a direct blocked connection, timed out with a zero-byte
`.part`, and left the demo cache deleted. The test now sets the application
proxy from the env URL (`test_vlxseek_testdata.cpp`, +12 lines); the cold
chain passes in 8.6s with digest-verified extraction and demo autofill.

### 3.12 qVLXSeek counting / latency report investigated — no Metal defect

A GUI report claimed counting was wrong (water_bottles_table.jpg returned
"No requested objects are present", 0 boxes) and inference was too slow
(~7s). Both were reproduced and attributed against the pristine upstream
Metal reference (Asher-1/VLX-Seek-GGML@e63d16d vlx-cli, rebuilt on this host
with -DVLX_GGML_METAL=ON; note its ggml names the Metal registry "MTL", so
the CLI device flag is `--device MTL`, not `metal`):

- Counting is correct. With the matching query text "water bottles" both
  AICore Metal and upstream Metal return 6 boxes / "is 6" (the image has 6
  bottles). The GUI's 0-box answer means the query actually sent did not
  match the image: the console log previously omitted the query text, so a
  0-box "no objects" answer was opaque (wrong/stale query vs. a real recall
  failure could not be told apart). Probe reproductions confirm the runtime
  is query-sensitive and correct: "water bottles" -> 6, empty text -> "The
  requested objects are not present." / 0, "people riding electric bikes" ->
  "No objects matching your request were found." / 0. `targets=-` is normal
  for counting (target indexes are only consumed by the region tasks). The
  fix is observability, not inference: the log line now prints
  `text="<query>"` (`qVLXSeek.cpp`), so the deciding input is visible. To get
  a correct counting demo, use "Try sample data" (it sets the task-matching
  query) or type the object name that matches the image.
- Latency is inherent, not a Metal regression. e2e scales with vision-token
  count: demo_image.jpg (500x399) = 412 prompt tokens / 1.6s, while the
  1280px demo images = 1312 prompt tokens / 6.3-7.0s. Upstream Metal on the
  same 1280px images takes 8.6-8.9s wall (load + inference) and produces
  bit-identical output (detection ebike_riders.jpg: obj24/obj14/obj2, 3 boxes,
  1312 prompt / 22 completion tokens — exactly the GUI result). AICore Metal
  inference (~7s) is therefore no slower than the pristine upstream Metal
  path; the earlier 1.6s figure was a smaller image, not a faster code path.

No inference code change was warranted; the only production change is the
query-text field added to the console log. To get a correct counting demo,
use "Try sample data" (it sets the task-matching query) or type the object
name that matches the image.

Correction (see §3.13): the specific GUI counting failure on
water_bottles_table.jpg ("No requested objects are present", 0 boxes) was
subsequently traced to the cross-image stale-sized vision graph, NOT a stale
query text. With the §3.13 fix, a reused context (ebike detection ->
water_bottles counting "water bottles") returns the correct 6 boxes, matching
a fresh context. The query-sensitivity facts above remain true for a fresh
context; the GUI's wrong answer was the stale-graph defect.

### 3.13 qVLXSeek cross-image context reuse: stale-sized vision graphs (fixed)

A GUI report showed `reasoning_detection` on demo_image2.jpg ("the woman
wearing red clothes") returning 0 boxes and reasoning about the PREVIOUS
image (ebike_riders.jpg: "men near cars / motorcycle"), while a fresh-context
probe and the pristine upstream Metal CLI both correctly return 2 boxes on
that image. Root cause: the resident vision graphs cache their input grid.
`MmprojGraph::run` invalidated on `N != cur_n` but forgot to clear
`graphs_ready`, so a reused context seeing a different-sized image kept the
first image's stale-sized graph and fed it the new patches -> garbage vision
features -> the LLM reasons about the wrong image. `RadioGraph` /
`SimpleFpnGraph` already invalidate on grid change; mmproj was the outlier.

Fix (task layer, no ggml patch):
- `vlx_mmproj_graph.cpp` `run()`: invalidate on `grid_h/grid_w` change (also
  covers equal-N different-aspect) and clear `graphs_ready` so the graph is
  rebuilt for the new grid (mirrors `run_diag`).
- `vlx_mmproj_graph.cpp` `build_graphs()` / `prepare_host_tables()` and
  `vlx_simplefpn_graph.cpp` `build_graph()`: free the previous `allocr`/`gctx`
  and `ibuf`/`ictx` before recreating them on rebuild. Without this, every
  distinct image leaked a Metal input buffer whose residency set survived to
  process exit, tripping `ggml_metal_rsets_free`'s `[rsets->data count]==0`
  assert (the leaked objects were 2 `AGXG14XFamilyResidencySet`, confirmed via
  lldb). RadioGraph already freed these; mmproj/fpn were the leak sites.

Validation: a temporary one-context two-image repro (ebike detection ->
demo_image2 reasoning_detection) went from 0 boxes / exit-abort to 2 boxes /
exit 0, matching the fresh-context and upstream Metal result. The
`test_qvlxseek_ctx_reuse` smoke gained a cross-image phase (run a second,
different-sized image through the reused context and assert it equals a
fresh-context run of that image); vlx ctest 4/4, clang-format clean on the
touched hunks. The earlier same-image-only reuse test could not catch this.

The same root cause unified the other GUI reports on the pre-fix build: once
the graph failed to rebuild it stayed sized for the FIRST image (ebike) and
corrupted every later different-sized image. Verified fixed with one-context
two-image repros (all exit 0, reused == fresh): counting water_bottles after
ebike -> 6 boxes / "is 6" (was "No requested objects", 0); region_ocr
demo_image2 (ocr-det proposals, target 0) after ebike -> "FANTASY [obj0]"
(was garbage "1993 [obj0]"); reasoning_detection demo_image2 after ebike ->
2 boxes (was 0 / ebike reasoning).

### 3.14 multi_view_recon vggt_omega / vggt Metal pass and prep rewrite

Measured on M2 Max with `vggt-omega-1b-512-q8_0.gguf`, ETH3D courtyard
38 views, `resize_mode=balanced` (512 -> 624x416), Metal:

- **Per-op profile (16f, ACV_OPTIME=1 per-node)**: FLASH_ATTN_EXT 39.5%
  (19 global attention nodes over 16496 tokens = 2.62 s of 3.08 s), MUL_MAT
  36.9%, CONV_TRANSPOSE_2D 6.6% (one F32 k==s==4 4x4 pixel-shuffle node =
  460 ms), ADD/MUL elementwise 9.1%, IM2COL 2.0% (F32 3x3 conv, 2.4 GB
  materialized per call), CONT 1.7% (the 3 permute+cont copies per
  attention), CONCAT 1.3% (rope). No GET_ROWS or separate SOFT_MAX nodes
  (flash-attention folds softmax), so the small-row dispatch pathologies do
  not occur in this graph.
- **Bit-identical fixes**: strided q/k/v views into fa_steel (drop 3 cont
  per attention); fused F32 rope custom op `acv_vggt_rope` (two layouts:
  mode 0 omega pair halves, mode 1 original VGGT four 16-wide segments;
  volatile F32 products preserve per-op rounding); F32 k==s==4
  conv_transpose_2d threadgroup-staged kernel
  (`kernel_acv_conv_transpose_2d_ks4_f32`: coalesced float4 weight staging,
  2 adjacent input pixels per lane, same ascending in_c accumulation).
  All three keep the 16-frame hash `5d839ea724188a38` unchanged.
- **Metal F16 attention K/V** (pi4 parity): cast contiguous {dh,nh,T,B}
  k/v BEFORE the permute so the cast is coalesced, then feed the strided
  F16 views to fa_steel (F32 Q x F16 KV). Casting after the permute (strided
  source) cost 1.15 s/38f in CPY; pre-permute casting is ~3x cheaper. Recorded
  hash offset: 16f `5d839ea724188a38` -> `be979ba5728e65b3`, 38f
  `a04d973f155d1262` -> `9abb840fdb298bc1`; drift vs F32-KV baseline:
  depth rel-L2 9.2e-4, depth_conf 8.0e-4, pose 5.6e-5, all finite.
- **im2col F16 rejected for this model**: despite the pi4 contract, feeding
  F16 im2col into the F32-weight conv GEMM changed the output (depth rel-L2
  4.0e-5, conf 9.9e-5, hash `4fa1348300effbc7`) for only ~1% speedup; kept
  F32 im2col to preserve bit-exact geometry.
- **38-frame result**: prep 11263 -> 568-664 ms, infer 27713 -> 21321-21689
  ms, wall 39507 -> 22257-22465 ms.
- **Prep root cause**: the 11.3 s was not Qt decoding (`QtConcurrent::blockingMap`
  is genuinely parallel); it was AICore `preprocess_official` -> single-thread
  `resize_rgb_catmullrom`, which rebuilt the full Catmull-Rom tap table for
  every source row (4135x per 6201x4135 PNG), transposed two float staging
  buffers, and grew the padded CHW tensor with per-float push_back. Rewrote
  it to precompute the 1D tap plans once, resample rows/columns with the same
  per-element accumulation order (bit-identical uint8), fill the padded CHW
  tensor once (white default) and parallelize independent views with OpenMP.
  16-frame `run_images` hash stayed `5d839ea724188a38` with GPU changes off.
- **n_cb**: the same fusion-safe adaptive watchdog scheduler from 0059 is
  used automatically because the vggt graph contains long-KV attention nodes
  (`acv_node_fa_work` > 0); no vggt-specific scheduling is needed. The
  `n_cb > 2` warning is expected and benign in this path.
- **GUI visible-window verification**: build_app/bin/ACloudViewer.app (plus
  the deployqt/app bundles) Frameworks synced with build_app/bin
  libAICore.dylib + libggml-metal.so + libggml CPU backends and re-signed
  (`codesign --force --deep --sign -`, strict verify rc=0). Launched the
  bundle binary directly with display awake/unlocked
  (IOConsoleLocked=No, caffeinate -d -i), 1728x1029 layer-0 window onscreen
  and frontmost, skipped AGX_RELAX_CDM_CTXSTORE_TIMEOUT in the environment;
  RPC trigger-action -> MultiViewReconDialog::onUseTestData (courtyard, 38
  views) -> onRun (vggt_omega, metal, 12 threads). Result: prep 620 ms,
  infer 22727 ms, post 595 ms, Done in 23942 ms (onRun -> Results grouped
  31 s); same dialog baseline was prep 11321 ms, infer 35895 ms, post 538
  ms, Done in 47755 ms (Model loaded -> Results grouped 55 s), i.e. -49.9%
  Done total, -36.7% infer, -94.5% prep and -45.5% GUI wall. Zero status 5 /
  Impacting Interactivity / Task failed / [Error] lines. GUI output: 4,768,190
  points vs baseline 4,768,112 (+78, +0.0016%), 38 depth rasters, 38 camera
  sensors, Sim3 scale 11.2591 vs 11.2594, median camera residual 0.03967 vs
  0.03994.

---

## 4. Pitfall Checklist (must avoid)

### 4.1 MSL / C struct layout consistency (SIGKILL)

**Symptom**: runtime SIGKILL (Kill: 9) with no error output.

**Root cause**: the MSL kernel-side `constant struct kargs_im2col` contains fields `OH`/`OW`, but the corresponding C-side struct (`impl.h`) does not → **the MSL-read args.OH/args.OW are garbage pointers** → GPU out-of-bounds access → GPU reset → OS sends SIGKILL.

**Fix**: the C-side `kargs_im2col` must **strictly match** the MSL-side field order and types. `sed` template expansion also shifts offsets — declare the struct uniformly with `#include "impl.h"`.

**Prevention**: every time new kernel args are added on the MSL side, synchronously update the C-side struct in `impl.h`. Run contract immediately after compiling the metallib to confirm no SIGKILL.

### 4.2 ExternalProject incremental build mtime trap

**Symptom**: after modifying a patch file and cleaning the install stamp, `metallib` is not recompiled.

**Root cause**: the mtime written by the Python script to the .metal file lands in the same second as the previous .o compile time → make considers the source up-to-date → skips metallib recompilation.

**Fix**: after every patch-chain change, clear the build + install + done stamps together:

```bash
rm -f build_app/ggml/src/ext_ggml-stamp/ext_ggml-{build,install,done}
# extreme case: wipe the whole source dir so ExternalProject re-extracts
rm -rf build_app/ggml/src/ext_ggml
cmake --build build_app --target ext_ggml -j4
```

### 4.3 ggml_view_4d stride inheritance trap

**Symptom**: Flash attention output degenerates on large inputs (1024²) (alpha values all in [253,255]).

**Root cause**: `ggml_view_4d(src, ne0, ne1, ne2, ne3)` does not recompute the nb array — it **inherits the parent tensor's strides**. When a view is used for dimension splitting (e.g., splitting [3C] into [hd, heads]), the inherited strides make the kernel read wrong addresses.

**Prevention**: view operations involving dimension splits require manual verification of the nb pointers. For kernels like Flash Attention, do not pass strided views; do `ggml_cont` first to ensure contiguity, then pass.

### 4.4 Profile branch must not be committed

The profile branch (see §1.1) is a **purely local debugging tool** containing internal headers like `#import "ggml-metal-impl.h"` — **do not commit it into patches**. Patches are production-oriented stable optimizations and must not contain debug code.

### 4.5 K<64 global threshold disaster

**Never** unconditionally route all K<64 mul_mats onto the matrix path. For f32 with large M, K<64 on the matrix path produces catastrophic regression:

```cpp
// Wrong:
// (ne00 >= 16 && op->src[0]->type == GGML_TYPE_F32)  // ← disaster!
// Correct (f16×f16 only):
(ne00 >= 16 && op->src[0]->type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F16)
```

Measured: f32 on the mul_mm path regresses from 38ms to 2487ms (**65× regression**). The root cause is that the f32 matrix path's dequantize_f32 load is extremely inefficient at small K.

---

## 5. New-Model Acceleration Checklist

When integrating a new model (e.g., a new YOLO variant, depth model, MLP-only model) with slow Metal inference, check in this order:

1. **Run per-op profile** → identify hot op types
   - MUL_MAT dominated → check K distribution, confirm K≥64 takes the matrix path; handle K<64 per Pattern D
   - IM2COL dominated → optimize per Pattern A flat-grid (best when CHW is aligned)
   - BIN_OP / UNARY / GET_ROWS dominated → vectorize per Patterns B + C
   - CONT / CPY / PERMUTE dominated → consider graph-level fusion (Pattern F)

2. **Check weight type** → if f32, evaluate f16 conversion benefit (Pattern E)
   - Many small-K GEMMs → large f16 benefit
   - Many large-K GEMMs (≥3072) → already saturated, only check the K<64 threshold

3. **Check attention blocks** → if present, enable Flash Attention (Pattern F)

4. **Three-quantization verification** → run contract for f32/f16/q8 each, confirm precision consistency

5. **Regression**: after all contracts pass, check whether CUDA/Vulkan/CPU baselines regressed (ggml-metal code is isolated and should not regress)

---

### 5.1 LoopMap Metal optimization record (2026-12-20)

Patch `0070-acv-metal-loopmap.patch` (Metal manifest only) adds:
- `acv_linear_f32`: F16/F32 weight x F32 activation + F32 bias -> F32 in the
  non-tensor 64x32 `kernel_mul_mm` epilogue (same accumulator bits as
  `ggml_mul_mat`, one F32 bias add -> bit-identical to `MUL_MAT + ADD`);
  `ggml_metal_library_get_pipeline_mul_mm` sizes the staging smem to 8192 B
  when `with_bias` is set; `supports_op` rejects the Metal4 tensor API.
- F16 `NORM + MUL + ADD` fusion in `ggml_metal_fusion_check_norm` (RMS_NORM
  and NORM_SCALE stay F32); the fused F16 norm kernels round each step to
  half like the unfused norm -> mul -> add chain.

Companion AICore changes in `multi_view_recon_loopmap.cpp`:
- W8A16 trunk weights staged F16 on Metal in both profiles (bit-identical;
  weights buffer 4.58 -> 2.77 GB). The remaining 27 legacy-quant weights
  stay F32 on the F32 profile: staging them F16 changed the PLY hash/ATE.
- `acv_linear_f32` on Metal F32 linears (encode/refine/camera/fusion/DPT
  `projects`).
- Fast-profile Metal F16 activation island: aggregator `dt=F16`, F16-staged
  norm/bias/LayerScale parameters, `acv_linear_f16`, F16
  norm/rope_vision/fa_steel/gelu. Guarded by `metal_fast() &&
  !uses_chunked_schedule()`; `LOOPMAP_NO_METAL_F16_ACT=1` is the control arm.
- Fast-profile F16 im2col for `conv_2d_f32` (halves im2col write and GEMM read
  traffic; `LOOPMAP_NO_METAL_IM2COL_F16=1` control). The F32-accuracy profile
  keeps F32 im2col because F16 im2col was measured NOT bit-identical there
  (PLY sha256 `4e54bc4a...` vs `39392876...`).

Measured on M2 Max / Metal, `loopmap-q8_0.gguf`, courtyard 2 views 512x336
`crop_resize`, `MEMORY_MODE auto` (W8A16), `maxSteps=4`, `LOOP_DECODE_ALL=0`,
2 alternating rounds after warm-up (median):

| profile | infer ms | encode ms | refine ms (per pass) | decode ms |
|---|---|---|---|---|
| F32 baseline | 1077.7 | 134.9 | 889.0 (222.3) | 53.7 |
| F32 after | 990.9 (-8.1%) | 119.1 | 819.8 (204.5, -8.0%) | 51.9 |
| fast baseline | 1008.9 | 124.3 | 831.8 (207.9) | 52.6 |
| fast after | 902.2 (-10.6%) | 116.9 | 736.6 (183.4, -11.8%) | 48.6 (-7.6%) |

F32-accuracy profile PLY sha256 is bit-identical before/after
(`39392876e774576969c7a39245bb5799016753867744ea558355b1b58f6d9e85`) and the
2-view result metrics are identical. Fast profile 2-view courtyard metrics:
depth abs_rel 0.00860 -> 0.00869, pose ATE 0.00120 -> 0.00112, f-score
0.96329 -> 0.96325, all outputs finite (the official 66-set accuracy gate
needs the upstream loopmap-ggml reference checkout, which is not present on
this host). Cross-model regression: Pi4 and VGGT-Omega 2-view courtyard PLY
sha256 are unchanged before/after (pi4 `3a2de877...`, vggt-omega
`9a59888f...`), so the shared F16 norm fusion keeps their output bits. A
4-view adaptive-stopping run (cutoff 0.2, maxSteps 8) stops at K_stop=4 on
both profiles: depth abs_rel 0.005589 (f32) vs 0.005585 (fast), pose ATE
0.000420 vs 0.000394, F-score 0.96737 vs 0.96738. Island-only control
(`LOOPMAP_NO_METAL_F16_ACT=1`): refine
196.7 ms/pass (island saves 13.3 ms/pass, -6.8%); F16 im2col control
(`LOOPMAP_NO_METAL_IM2COL_F16=1`): decode 51.4 ms vs 48.5 ms (-5.6%).

#### Follow-up pass (2026-12-21): bottleneck re-location and decode convT

Same-host upstream check (`loopmap-ggml@2523b8a`, ggml v1.2.0, same inputs):
encode 117.1 ms, refine 938.7 ms (234.7 ms/pass), decode 17152.6 ms,
total 18208 ms. The upstream tree has no Metal patch or Metal benchmark;
ACloudViewer matches encode (~115-120 ms), is faster on refine
(203.5 ms/pass F32, 184 ms/pass fast), and avoids the upstream Metal
decode slow path. The official LoopMap accuracy gate still exits 77 on
this host (no configured loopmap-ggml reference checkout; a temporary
clone at 2523b8a also lacks the Python `einops` dependency, and the
pinned manifest revision is 07309b3), so local regression relies on the
2-view courtyard metrics below. Remaining bottleneck (measured end-to-end): fast refine
~184 ms/pass is GEMM ~142 ms (~77%, ~10.5 TFLOPS vs 11.7-12.1 TFLOPS
kernel peak), FA ~27 ms (~15%), elementwise/norm/rope ~14 ms (~8%);
F32 refine ~203.5 ms/pass is GEMM ~142 ms, FA ~32 ms, elementwise ~20 ms;
decode ~46-49 ms is MUL_MAT 18-19 ms, IM2COL 10-12 ms, CUSTOM 5.6 ms,
CONV_TRANSPOSE 5.2 ms. Per-op command-buffer profiling was used only for
attribution because it overstates small kernels.

Patch `0070` now also adds (all bit-identical to the prior patch):
- `kernel_acv_conv_transpose_2d_ks2_f32` for contiguous F32/F32/F32
  `k == s == 2` (64 threads, conflict-free `[tap][oc]` shared weights
  reused 8x, same ascending `in_c` accumulation order); ks4 threadgroup
  weight staging transposed `[tap][oc]` to remove the shared bank
  conflict; unchanged generic fallback for all other shapes.
- `kernel_mul_mm` non-F16 store uses all 128 threads writing coalesced
  float4 chunks through the shared staging tile instead of the former
  single-simdgroup 32-thread serial copy (bias epilogue preserved).
- F32 fused norm recomputes `(x - mean)` in passes 2/3 instead of the
  thread-memory round trip; the F16 volatile round-to-half helpers stay.

Follow-up A/B (prior 0070 build vs this patch, 2 alternating rounds after
warm-up, median, same inputs):

| profile | infer ms | encode ms | refine ms | decode ms |
|---|---|---|---|---|
| F32 prior 0070 | 986.8 | 115.7 | 819.4 | 51.6 |
| F32 follow-up | 978.2 (-0.9%) | 114.7 | 814.1 (-0.65%) | 49.3 (-4.6%) |
| fast prior 0070 | 902.1 | 116.1 | 737.5 | 48.5 |
| fast follow-up | 905.8 (noise) | 120.5 | 738.7 (noise) | 46.4 (-4.2%) |

F32 PLY sha256 and all accuracy metrics are unchanged
(`39392876e774576969c7a39245bb5799016753867744ea558355b1b58f6d9e85`,
depth abs_rel 0.008594558901857126, pose ATE 0.001206244351881998,
f-score 0.9632299026655763); fast PLY sha256
`56611efcb41210c397007ade3701f96a5f7e64668942459aab30ca5899bc8739` is
unchanged (depth abs_rel 0.008691103087495608, ATE 0.0011236645408398724,
f-score 0.963247843340188). Rejected after measurement and reverted:
removing the F16 norm volatile helpers (fast hash 56611efc -> 68067f29,
refine change within noise); FA BQ64 for T=677/689 (F32 encode FA
16.59 -> 19.73 ms); F32 implicit conv (slower than im2col + GEMM). The
prior manifest note quoted stale baseline numbers; the table above
matches the recorded baseline->first-patch table earlier in this section.

---

## 6. References

- Merged Metal optimization patch: `3rdparty/ggml/patches/metal_merged/0001-metal-optimizations.patch`
- AICore graph construction: `core/AICore/src/tasks/rmbg/rmbg_graph.cpp` (Metal-branch reference implementation)
- ggml code modification rules: `.agents/rules/acloudviewer-ggml-aicore.mdc`
