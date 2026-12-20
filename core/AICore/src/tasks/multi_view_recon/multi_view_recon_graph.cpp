// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// VGGT-Omega compute graph for ggml (multi_view_recon). See vggt_graph.hpp for
// the layout contract. Mirrors facebookresearch/vggt-omega (see
// third_party/vggt-omega-src): patch 16, DINOv3-style backbone with axial
// RoPE and 4 storage tokens, frame + inter-frame (global|register) blocks
// with QK-norm and LinearKMaskedBias (masks folded into the biases by the
// converter), single-pass camera head, and a pixel-shuffle dense head.
//
// Dimension conventions:
//   - GGUF tensors store ggml ne[] = reverse(torch shape) (done by gguf-py).
//   - Conv2d kernels ne {KW, KH, IC, OC}; ConvTranspose2d {KW, KH, OC, IC}.
//   - Conv2d output {OW, OH, OC, N}.
//   - Tokens {C, T, B}; attention {dh, nh, T, B} -> FA {dh, T, nh, B}.
//   - Rope rows: per-token cos/sin vectors of length dh (axial layout
//     [Ah|Aw|Ah|Aw], rotate pairs (i, i+dh/2)), identity rows for the
//     camera/register/cls/storage prefix, fed as {dh, 1, T, 1} inputs.

#include "tasks/multi_view_recon/multi_view_recon_graph.hpp"

#include <string.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "FileSystem.h"
#include "Parallel.h"
#include "common/ggml_backend_utils.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda-refiner.h"  // pi4 device-idx struct; procs via registry
#include "ggml-vk-refiner.h"    // Vulkan refiner structs; procs via registry
#include "ggml.h"
#include "tasks/multi_view_recon/multi_view_recon_graph_builder.hpp"

namespace multi_view_recon {

// Parity stage-dump hooks are compiled only when requested at configure
// time (cmake -DMULTI_VIEW_RECON_ENABLE_DUMP=ON); production builds drop them
// to save binary size and compile time. At runtime they are driven by
// RuntimeOptions::dump_dir (explicitly passed through the VGGTRuntime
// constructor — no environment variables).
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
#define MAP_DUMP_ACTIVE() (!opts.dump_dir.empty())
#define MAP_DUMP_DIR() (opts.dump_dir.c_str())
#else
#define MAP_DUMP_ACTIVE() false
#define MAP_DUMP_DIR() ""
#endif

namespace {

constexpr float kEpsLN = 1e-5f;   // torch nn.LayerNorm default (all LNs here)
constexpr float kFovMin = 0.01f;  // camera activation fov = relu(x) + 0.01

// RopePositionEmbedding (base=100): periods_j = base^(2j/(D/2)), j < D/4.
// Row layout for one head: angles = [Ah(D/4) | Aw(D/4)] tiled twice, so the
// rotate pairs (i, i+D/2) reuse the same angle entries.
void build_rope_rows(int Hp,
                     int Wp,
                     int D_head,
                     int prefix_rows,
                     bool sin_table,
                     const float* periods_ckpt,
                     std::vector<float>& out) {  // out: (T, dh) rows
    // periods come from the checkpoint buffer (f16-rounded values!) —
    // recomputing from the formula shifts every angle and breaks parity
    const int grid = Hp * Wp;
    const int n_tok = prefix_rows + grid;
    const int D4 = D_head / 4;
    std::vector<double> periods(D4);
    for (int j = 0; j < D4; j++) periods[j] = periods_ckpt[j];
    const double max_hw = std::max(Hp, Wp);
    out.assign((size_t)n_tok * D_head, sin_table ? 0.0f : 1.0f);
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            const double ch = 2.0 * ((h + 0.5) / max_hw) - 1.0;
            const double cw = 2.0 * ((w + 0.5) / max_hw) - 1.0;
            float* row = &out[(size_t)(prefix_rows + h * Wp + w) * D_head];
            for (int j = 0; j < D4; j++) {
                const double ah = 2.0 * M_PI * ch / periods[j];
                const double aw = 2.0 * M_PI * cw / periods[j];
                // axial layout [Ah | Aw | Ah | Aw]
                const double vals[4] = {ah, aw, ah, aw};
                for (int k = 0; k < 4; k++) {
                    row[j + k * D4] = sin_table ? (float)std::sin(vals[k])
                                                : (float)std::cos(vals[k]);
                }
            }
        }
    }
}

// make_sincos_pos_embed (omega_0=100, torch computes omega in float64):
// row = [sin(pos*omega)_0..D/2-1 | cos(pos*omega)_0..D/2-1].
void make_sincos(int D,
                 const std::vector<double>& pos,
                 std::vector<float>& out) {
    const int half = D / 2;
    out.assign(pos.size() * (size_t)D, 0.0f);
    for (size_t m = 0; m < pos.size(); m++) {
        for (int j = 0; j < half; j++) {
            const double omega =
                    1.0 / std::pow(100.0, (double)j / (double)half);
            const double ang = pos[m] * omega;
            out[m * (size_t)D + (size_t)j] = (float)std::sin(ang);
            out[m * (size_t)D + (size_t)half + (size_t)j] =
                    (float)std::cos(ang);
        }
    }
}

// DenseHead _apply_pos_embed source values (pre ratio=0.1) on an (Hp, Wp)
// grid with oc channels: per pixel [sincos_x(oc) | sincos_y(oc)].
// create_uv_grid spans [-span*(N-1)/N, +span*(N-1)/N] (torch utils.py), NOT
// the full [-span, +span]; with omega_0=100 even a 3% span error shifts the
// j=0 phase by ~2.6 rad and corrupts the whole depth field.
void build_dpt_uv_embed(int Hp, int Wp, int oc, std::vector<float>& out) {
    const double ar = (double)Wp / (double)Hp;
    const double diag = std::sqrt(ar * ar + 1.0);
    const double span_x = ar / diag, span_y = 1.0 / diag;
    const double ex_x = span_x * (double)(Wp - 1) / (double)Wp;
    const double ey_y = span_y * (double)(Hp - 1) / (double)Hp;
    std::vector<double> xs(Wp), ys(Hp);
    for (int i = 0; i < Wp; i++) {
        xs[i] = -ex_x + 2.0 * ex_x * ((double)i / (double)(Wp - 1));
    }
    for (int i = 0; i < Hp; i++) {
        ys[i] = -ey_y + 2.0 * ey_y * ((double)i / (double)(Hp - 1));
    }
    std::vector<double> px((size_t)Hp * Wp), py((size_t)Hp * Wp);
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            px[(size_t)h * Wp + w] = xs[w];
            py[(size_t)h * Wp + w] = ys[h];
        }
    }
    std::vector<float> ex, ey;
    // torch position_grid_to_embed: each axis gets embed_dim/2 channels from
    // its own make_sincos (=[sin(oc/4) | cos(oc/4)]), then concat ->
    // [sin_x | cos_x | sin_y | cos_y]. Passing the full oc here drops all
    // cos channels and doubles the per-axis frequency span.
    make_sincos(oc / 2, px, ex);
    make_sincos(oc / 2, py, ey);
    out.resize((size_t)Hp * Wp * oc);
    // torch concatenates [sincos_x | sincos_y] on the channel dim
    // (position_grid_to_embed), it does NOT add them; adding sin_x+sin_y
    // keeps the magnitude but biases every pixel systematically.
    // ggml tensor ne = {Wp, Hp, oc, 1}: linear idx = c*Wp*Hp + h*Wp + w.
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            const size_t m = (size_t)h * Wp + w;
            const int half = oc / 2;
            for (int c = 0; c < oc; c++) {
                const float v = (c < half) ? ex[m * half + c]
                                           : ey[m * half + (c - half)];
                out[(size_t)c * Wp * Hp + (size_t)h * Wp + w] = 0.1f * v;
            }
        }
    }
}

// Upstream-parity node naming. The upstream reference runs on
// pristine ggml + its own k==s CUDA kernel (part A); our chain carries
// overrides (RMBG F32-direct F16 GEMM output, the SAM3 2x2/s2 conv_transpose
// cuBLAS fast path, the cuBLAS route for small-N F32 GEMMs, the sam3d
// precise-math SiLU) that perturb every stage from the patch embed onward. The
// CUDA backend keeps the pristine kernel selection for nodes whose name starts
// with "parity_" (ggml_cuda_parity_pristine_node in
// 0010-acv-cuda-operators.patch), so every mul_mat / conv_transpose / SiLU
// output built here must carry that prefix. The Vulkan backend does the same
// for its flash-attention and conv_transpose overrides (RMBG F32-K/V scalar
// FA, SAM3 2x2/s2 fast path, lingbot F32 conv_transpose scalar routing;
// ggml_vk_parity_pristine_node in 0020-acv-vulkan-operators.patch). The
// prefix is inert on CPU/Metal.
constexpr const char* kMatmulName = "parity_mm";
constexpr const char* kConvTransposeName = "parity_convT";
constexpr const char* kSiluName = "parity_silu";
constexpr const char* kFlashAttnName = "parity_fa";
// Pristine Vulkan FMHA routed to coopmat1 (upstream runs with coopmat2 off).
constexpr const char* kFlashAttnCm1Name = "parity_fa_cm1";
// MoGe CUDA F16 GEMM: F16 operands + F32 accumulate + F16 intermediate output
// (upstream MultiViewRecon MAPGGML_F16_GEMM_ACC32), owner-scoped by node name.
constexpr const char* kMogeF16AccName = "parity_moge_f16acc";
// MoGe CPU GELU_ERF: upstream AVX2 erf polynomial instead of scalar erff().
constexpr const char* kMogeGeluErfName = "moge_gelu_erf";
// MoGe conv_transpose: keeps the parity_ prefix (Vulkan pristine route) while
// staying distinct from the shared kConvTransposeName used by other models.
constexpr const char* kMogeConvTransposeName = "parity_moge_convT";

// IEEE round-to-nearest-even float -> half bit pattern for host-side F16
// tensor preparation (matches the in-graph ggml cast kernel).
static inline ggml_fp16_t acv_f32_to_f16_bits(float f) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    const __fp16 h = (__fp16)f;
    ggml_fp16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
#else
    return ggml_fp32_to_fp16(f);
#endif
}

// Exact (non-flash) attention over contiguous {dh, T, nh, B} q/k/v: identical
// math to ggml_flash_attn_ext (scale -> softmax over keys -> weighted V sum)
// but F32 softmax/matmul throughout. The CUDA flash kernels convert F32 K/V
// to F16 (~5e-4 relative per call), which deep stacks amplify;
// RuntimeOptions::f32_accuracy routes here for CUDA/Vulkan strict sessions.
// Returns head-major {dim, T, B} — a drop-in replacement for
// flash_attn_ext + reshape_3d(dim, T, B).
ggml_tensor* exact_attention_core(ggml_context* ctx,
                                  ggml_tensor* q,
                                  ggml_tensor* k,
                                  ggml_tensor* v,
                                  float scale) {
    const int64_t dh = q->ne[0], T = q->ne[1], nh = q->ne[2], B = q->ne[3];
    ggml_tensor* qf = ggml_reshape_3d(ctx, q, dh, T, nh * B);
    // k/v may carry a different token count (cross-attention): their own ne
    ggml_tensor* kf =
            ggml_reshape_3d(ctx, k, k->ne[0], k->ne[1], k->ne[2] * k->ne[3]);
    ggml_tensor* vf =
            ggml_reshape_3d(ctx, v, v->ne[0], v->ne[1], v->ne[2] * v->ne[3]);
    ggml_tensor* scores =
            ggml_common::mul_mat(ctx, kf, qf, true);  // {Tq, Tk, nh*B}
    scores = ggml_scale(ctx, scores, scale);
    scores = ggml_soft_max(ctx, scores);  // normalize along keys
    ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, vf));  // {Tk, dh, m}
    ggml_tensor* o =
            ggml_common::mul_mat(ctx, vt, scores, true);  // {dh, Tq, nh*B}
    o = ggml_reshape_4d(ctx, o, dh, T, nh, B);
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));  // {dh, nh, T, B}
    return ggml_reshape_3d(ctx, o, dh * nh, T, B);
}

// EVERY multi_view_recon SiLU must go through this helper: an unnamed node hits
// the sam3d precise device-math SiLU (double exp + __fdiv_rn) on CUDA, while
// the reference runs pristine x/(1+expf(-x)) under -use_fast_math. The ULP
// gap in the F32 time gates quantizes into F16 and compounds through the
// 16-step decoder (measured: tracks_3d mean 0.1275 -> 0.0870 after naming).
ggml_tensor* silu(ggml_context* ctx, ggml_tensor* x) {
    ggml_tensor* r = ggml_silu(ctx, x);
    ggml_set_name(r, kSiluName);
    return r;
}

// Dispatch: flash by default (exact on CPU/Vulkan already); exact F32
// attention under RuntimeOptions::f32_accuracy (CUDA/Vulkan strict mode).
ggml_tensor* flash_attn(ggml_context* ctx,
                        ggml_tensor* q,
                        ggml_tensor* k,
                        ggml_tensor* v,
                        float scale,
                        bool f32_accuracy = false,
                        bool parity_name = true,
                        bool cm1_name = false) {
    ggml_tensor* r = f32_accuracy ? exact_attention_core(ctx, q, k, v, scale)
                                  : ggml_flash_attn_ext(ctx, q, k, v, nullptr,
                                                        scale, 0.0f, 0.0f);
    if (cm1_name) {
        ggml_set_name(r, kFlashAttnCm1Name);
    } else if (parity_name) {
        ggml_set_name(r, kFlashAttnName);
    }
    return r;
}

// Same op decomposition as ggml_conv_2d (im2col -> mul_mat -> permute); two
// additions: the im2col activations stay F32 (upstream conv_2d_f32,
// upstream reference 813173d + 774f3c8 "route every conv through the
// F32-im2col variant" — ggml_conv_2d hardwires F16 im2col unless the weight
// is BF16, injecting f16-quantization noise into every conv output; the f16
// patch tokens were amplified ~200x by near-cancellations in querysplat's
// downstream layer fusion), and the name on the inner mul_mat, which
// ggml_conv_2d does not expose — the parity_mm prefix drives the
// pristine-node routing of the CUDA/Vulkan operator patches (upstream needs
// no name because pristine ggml has no overrides). The CPU F16-weight
// cast the upstream helper keeps is dead here by construction:
// stage_weights() stores every F16 tensor as F32 (upstream a759947), so `a`
// is never F16.
// PI4 callers use the default and tag F32 matmuls when finalizing their graphs.
ggml_tensor* parity_conv_2d(ggml_context* ctx,
                            ggml_tensor* a,
                            ggml_tensor* b,
                            int s0,
                            int s1,
                            int p0,
                            int p1,
                            int d0,
                            int d1,
                            bool strict_f32 = false,
                            bool im2col_f16 = false) {
    // Metal: the mul_mm kernels narrow the F32 im2col activations to half for
    // the tensor-core multiply (only strict_f32 / GGML_PREC_F32 keeps them in
    // F32, and Metal does not consume the F32_NO_TF32 hint). An F16 im2col
    // therefore rounds the same values once at write time instead of inside
    // the GEMM: bit-identical on Metal, half the materialized 27*C*cap
    // traffic, and the *_f16 kernel reads half the bytes again. The K >= 64
    // and H >= 8 guards keep the matmul on the mul_mm path that owns the
    // *_f16 kernels (small K/H keep the F32 im2col).
    const bool im2col_hw_ok =
            (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 ||
             a->type == GGML_TYPE_Q8_0) &&
            (int64_t)a->ne[0] * a->ne[1] * a->ne[2] >= 64 && b->ne[1] >= 8;
    const ggml_type im2col_type = im2col_f16 && !strict_f32 && im2col_hw_ok
                                          ? GGML_TYPE_F16
                                          : GGML_TYPE_F32;
    ggml_tensor* im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true,
                                      im2col_type);  // [N, OH, OW, IC*KH*KW]
    ggml_tensor* result = ggml_common::mul_mat(
            ctx,
            ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                            im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]),
            strict_f32);
    ggml_set_name(result, kMatmulName);
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2],
                             im2col->ne[3], a->ne[3]);  // [OC, N, OH, OW]
    return ggml_cont(ctx,
                     ggml_permute(ctx, result, 0, 1, 3, 2));  // [N, OC, OH, OW]
}

// The F16-im2col twin of parity_conv_2d, matching ggml_conv_2d's own type
// rule (BF16 weights get F32 im2col, everything else F16). The upstream tree
// keeps exactly two call sites on this variant (upstream reference 774f3c8
// converted 11 sites to conv_2d_f32 but left the dust3r encoder patch_embed
// and the pi3x output_block "0.2" 1x1 conv on ggml_conv_2d), so the frames
// parity gate requires the same split here. Same parity_mm naming as above
// for the pristine-node routing.
ggml_tensor* parity_conv_2d_f16(ggml_context* ctx,
                                ggml_tensor* a,
                                ggml_tensor* b,
                                int s0,
                                int s1,
                                int p0,
                                int p1,
                                int d0,
                                int d1,
                                bool strict_f32) {
    ggml_tensor* im2col = ggml_im2col(
            ctx, a, b, s0, s1, p0, p1, d0, d1, true,
            a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);
    ggml_tensor* result = ggml_common::mul_mat(
            ctx,
            ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                            im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]),
            strict_f32);
    ggml_set_name(result, kMatmulName);
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2],
                             im2col->ne[3], a->ne[3]);  // [OC, N, OH, OW]
    return ggml_cont(ctx,
                     ggml_permute(ctx, result, 0, 1, 3, 2));  // [N, OC, OH, OW]
}

ggml_tensor* parity_conv_transpose_2d_p0(ggml_context* ctx,
                                         ggml_tensor* a,
                                         ggml_tensor* b,
                                         int stride) {
    ggml_tensor* r = ggml_conv_transpose_2d_p0(ctx, a, b, stride);
    ggml_set_name(r, kConvTransposeName);
    return r;
}

}  // namespace

// The vggt-omega builder: one implementation of the IGraphBuilder registry
// interface (see src/graph_builder.hpp). New architectures (vggt original,
// pi3, ...) add their own Impl + RegisterBuilder in a sibling file.
struct VGGTRuntime::Impl : IGraphBuilder {
    static constexpr int kPrefixBB = 5;  // 1 cls + 4 storage tokens

    const GGUFModel* m = nullptr;
    Backend be;
    int S = 0, H = 0, W = 0;
    int Hp = 0, Wp = 0;
    int C = 0, nh = 0, dh = 0;
    int P = 0;     // patch tokens per view
    int Nbb = 0;   // backbone tokens per view (5 + P)
    int Nagg = 0;  // aggregator tokens per view (1 + nreg + P)
    int Ncr = 0;   // camera+register tokens per view (1 + nreg)

    // staged weights (single backend buffer)
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::map<std::string, ggml_tensor*> wt;

    // single inference graph: backbone -> aggregator -> heads, so the
    // backbone output feeds the aggregator in-graph (no host bridge) and one
    // backend synchronization covers the whole model; dump hooks collect
    // intermediate tensors only in MULTI_VIEW_RECON_ENABLE_DUMP builds
    ggml_context* gctx = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph* graph = nullptr;           // backbone + aggregator + heads
    ggml_tensor* out_patches = nullptr;     // backbone output (dump point)
    ggml_tensor* out_last = nullptr;        // cached layer 23 output
    std::vector<ggml_tensor*> inter_nodes;  // aggregator cached outputs
    ggml_tensor* in_images = nullptr;       // {W, H, 3, S}
    ggml_tensor* in_mean = nullptr;         // {1,1,3,1}
    ggml_tensor* in_std = nullptr;          // {1,1,3,1}
    ggml_tensor* in_one = nullptr;          // {1,1,1,1}
    ggml_tensor* in_fov_min = nullptr;      // {1,1,1,1}
    ggml_tensor* in_cos_bb = nullptr;       // {dh, 1, Nbb, 1}
    ggml_tensor* in_sin_bb = nullptr;
    ggml_tensor* in_cos_agg = nullptr;  // {dh, 1, Nagg, 1}
    ggml_tensor* in_sin_agg = nullptr;
    ggml_tensor* uv_dp[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    ggml_tensor* out_pose = nullptr;    // {9, S}
    ggml_tensor* out_depth = nullptr;   // {W, H, 1, S}
    ggml_tensor* out_depthc = nullptr;  // {W, H, 1, S}
    // original-VGGT point head outputs (VGGTImpl only)
    ggml_tensor* out_pts = nullptr;      // {W, H, 3, S}
    ggml_tensor* out_text = nullptr;     // {2048, 1, 1} text alignment (omega)
    ggml_tensor* dbg_all_tok = nullptr;  // dump-only copy of backbone tokens
    ggml_tensor* out_ptsc = nullptr;     // {W, H, 1, S}

    // host caches for the shape-derived graph inputs
    std::vector<float> host_cos_bb, host_sin_bb, host_cos_agg, host_sin_agg;
    std::vector<float> host_uv_dp[5];
    double build_ms = 0.0;  // weights staging + graph build (set by ctor)
    // explicit runtime switches (dump_dir / dot_path — see RuntimeOptions);
    // read by the MAP_DUMP_ACTIVE/MAP_DUMP_DIR macros below, so every dump
    // site must stay inside an Impl member function
    RuntimeOptions opts;

    // Strict CUDA/Vulkan sessions select F32 attention locally. This does not
    // change the shared device settings or default MultiViewRecon policy.
    bool f32_attn() const {
        return opts.f32_accuracy &&
               (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 ||
                ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
    }

    // Metal flash-attention steel kernel (dk == dv == 64/96, maskless) reads
    // the permuted q/k/v views directly: the head dim stays contiguous and
    // the row/head/batch strides are 16-byte aligned, so the three
    // permute+cont copies per attention disappear (same predicate as pi4's
    // attention4/attention4_16; not for f32_accuracy, whose exact-attention
    // path keeps contiguous operands).
    bool fa_strided(int dh_l) const {
        return (dh_l == 64 || dh_l == 96) &&
               ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
               !opts.f32_accuracy;
    }

    // Metal attention K/V F16 (fa_steel reads half the KV bytes and the F16
    // matrix path); scoped to the vggt/vggt_omega builders, F32 stream.
    bool kv_metal_f16() const {
        return (m->meta.architecture == "vggt_omega" ||
                m->meta.architecture == "vggt") &&
               ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
               !opts.f32_accuracy;
    }

    // Metal fused F32 RoPE for the two VGGT rope layouts: mode 0 is the
    // vggt_omega pair rotation over the two halves of each dh=64 row, mode 1
    // the original VGGT four 16-wide segments. One custom op replaces the
    // mul/mul/sub/add + concat ladder; volatile products keep the per-op F32
    // rounding so the result is bit-identical to the decomposed graph.
    ggml_tensor* rope_fused_metal(ggml_context* ctx,
                                  ggml_tensor* x,
                                  int dh_l,
                                  ggml_tensor* cos_rows,
                                  ggml_tensor* sin_rows,
                                  int mode) const {
        if (dh_l != 64 ||
            ggml_common::to_lower(be.name).rfind("metal", 0) != 0 ||
            opts.f32_accuracy || x == nullptr || cos_rows == nullptr ||
            sin_rows == nullptr || x->type != GGML_TYPE_F32 ||
            cos_rows->type != GGML_TYPE_F32 ||
            sin_rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(cos_rows) || !ggml_is_contiguous(sin_rows)) {
            return nullptr;
        }
        const int64_t total = ggml_nelements(x);
        if (total <= 0 || ggml_nelements(cos_rows) != total ||
            ggml_nelements(sin_rows) != total) {
            return nullptr;
        }
        ggml_tensor* args[3] = {x, cos_rows, sin_rows};
        ggml_tensor* r = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1],
                                        x->ne[2], x->ne[3], args, 3, nullptr,
                                        GGML_N_TASKS_MAX, nullptr);
        if (r == nullptr) return nullptr;
        ggml_set_name(r, "acv_vggt_rope");
        ((int32_t*)r->op_params)[0] = mode;
        if (ggml_backend_supports_op(be.handle, r)) return r;
        return nullptr;
    }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
    mutable std::vector<ggml_tensor*> dbg_nodes;  // dumped after stage 1
    mutable std::vector<std::string> dbg_names;
    mutable std::vector<ggml_tensor*> dbg_nodes_late;  // dumped after stage 3
    mutable std::vector<std::string> dbg_names_late;
    // first attention of this graph only; per-Impl so one context's dump
    // state never leaks into another context built later in the process
    mutable bool dbg_attn_done = false;
    // gdec loop step counter for the step-12 frame-block internal taps
    mutable int dbg_step = -1;
    // pi4 island-parity tap: mark the tensor as a graph output (gallocr
    // never reuses outputs) and register it for the post-compute readback
    void dump_node(ggml_tensor* t, const std::string& nm) const {
        ggml_set_output(t);
        dbg_nodes.push_back(t);
        dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + nm + ".bin");
    }
#endif

    ggml_tensor* w(const char* name) const {
        auto it = wt.find(name);
        if (it == wt.end()) {
            log_error("missing weight tensor: %s", name);
            return nullptr;
        }
        return it->second;
    }

    ggml_tensor* ln(ggml_context* ctx,
                    ggml_tensor* x,
                    ggml_tensor* nw,
                    ggml_tensor* nb,
                    float eps = kEpsLN) const {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), nw), nb);
    }

    // block quants every backend's cpy kernel can dequantize (not K-quants)
    static bool legacy_quant(ggml_type t) {
        return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 ||
               t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 ||
               t == GGML_TYPE_Q5_1;
    }

    ggml_tensor* lin(ggml_context* ctx,
                     ggml_tensor* x,
                     ggml_tensor* w_,
                     ggml_tensor* b) const {
        // CPU mul_mat with an F16 weight against an F32 activation produced
        // wrong values in this shape family, so F16 weights are cast to F32
        // there — ONCE PER CALL, which on GPUs would re-copy the whole
        // weight matrix for every lin() (~350 casts per inference). GPU
        // backends handle F16-weight x F32-activation mul_mat natively
        // (verified vs f32 reference below 0.02 rel), so no cast there.
        // K-quant weights keep their native type everywhere (CUDA's cpy
        // kernel cannot cast K-quants; mul_mat dispatches to the quantized
        // vec_dot kernels). Exception: under f32_accuracy a Q8_0/Q4_0-family
        // weight on CPU/CUDA is dequantized to F32 per call, because those
        // backends' quantized GEMMs also quantize the ACTIVATION (CPU vec_dot
        // -> q8_0, CUDA MMQ -> q8_1); measured ~1 dB render loss vs GT on the
        // querysplat q8_0 tier, vs none on Vulkan (integer-dot off) where
        // only the weight is rounded. The cast is a gallocr-reused temp.
        ggml_tensor* w32 = w_;
        if (w_->type == GGML_TYPE_F16 && be.name == "CPU") {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        } else if (opts.f32_accuracy && legacy_quant(w_->type) &&
                   (be.name == "CPU" ||
                    ggml_common::to_lower(be.name).rfind("cuda", 0) == 0)) {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        }
        // flatten B to 2D before mul_mat (the f16-weight x 3D-f32 path
        // computes wrong values on the CPU backend)
        const int64_t kn = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2 = ggml_reshape_2d(ctx, x, x->ne[0], kn);
        // NOTE: an F16-activation variant (cast x2 to F16 for f16xf16 tensor
        // cores) measured SLOWER on RTX 4090 (176 -> 189 ms): the per-call
        // activation casts outweigh the matmul gain at these shapes. Kept
        // F32 activations; only the weights stay F16 on GPU backends.
        ggml_tensor* r = ggml_common::mul_mat(
                ctx, w32, x2,
                opts.f32_accuracy && ggml_common::to_lower(be.name).rfind(
                                             "vulkan", 0) == 0);  // {Cout, kn}
        const std::string be_lower = ggml_common::to_lower(be.name);
        const bool is_vulkan = be_lower.rfind("vulkan", 0) == 0;
        const bool is_cuda = be_lower.rfind("cuda", 0) == 0;
        if (parity_op_names()) {
            ggml_set_name(r, kMatmulName);
        } else if (vk_f16_acc32() && w32->type == GGML_TYPE_F16 && is_vulkan) {
            ggml_prec_set_acc(r, GGML_PREC_F32);
        }
        if (f16_gemm_acc32() && w32->type == GGML_TYPE_F16 && is_cuda) {
            ggml_set_name(r, kMogeF16AccName);
        }
        ggml_tensor* out = ggml_reshape_4d(ctx, r, w32->ne[1], x->ne[1],
                                           x->ne[2], x->ne[3]);
        if (b) {
            // bias {Cout} broadcasts over token/batch axes via {Cout,1,1,1}
            out = ggml_add(ctx, out,
                           ggml_reshape_4d(ctx, b, w32->ne[1], 1, 1, 1));
        }
        return out;
    }

    // conv outputs keep channels in ne2, so 1-D biases must become
    // {1, 1, oc, 1} for ggml's broadcast rule
    ggml_tensor* bias4(ggml_context* ctx, ggml_tensor* b, int64_t oc) const {
        return ggml_reshape_4d(ctx, b, 1, 1, oc, 1);
    }

    // rope half-rotation on strided 2-D views (upstream lev17 rope_half):
    // out rows [x1*c1 - x2*s1 | x2*c1 + x1*s1]; the table rows are tiled
    // halves by construction ([a|a]), so c1/s1 serve both output halves.
    ggml_tensor* rope_half(ggml_context* ctx,
                           ggml_tensor* x2d,
                           int dh,
                           ggml_tensor* c2d,
                           ggml_tensor* s2d) const {
        const int64_t half = dh / 2;
        const int64_t R = x2d->ne[1];
        ggml_tensor* x1 = ggml_view_2d(ctx, x2d, half, R, x2d->nb[1], 0);
        ggml_tensor* x2 = ggml_view_2d(ctx, x2d, half, R, x2d->nb[1],
                                       half * ggml_type_size(x2d->type));
        ggml_tensor* c1 = ggml_view_2d(ctx, c2d, half, R, c2d->nb[1], 0);
        ggml_tensor* s1 = ggml_view_2d(ctx, s2d, half, R, s2d->nb[1], 0);
        ggml_tensor* a =
                ggml_sub(ctx, ggml_mul(ctx, x1, c1), ggml_mul(ctx, x2, s1));
        ggml_tensor* b =
                ggml_add(ctx, ggml_mul(ctx, x2, c1), ggml_mul(ctx, x1, s1));
        return ggml_concat(ctx, a, b, 0);  // {dh, R} contiguous
    }

    // 2D rope on {dh, nh, T, B} with per-token rows {dh, 1, T, 1}:
    // out = x*cos + rotate_half(x)*sin, pairs (i, i+dh/2), rows already
    // carry the axial [Ah|Aw|Ah|Aw] layout (identity rows for special tokens).
    // Keep the reference graph's contiguous half views: materialized halves
    // feed the elementwise ops (and the trailing cont materializes the
    // rotation result), so CUDA/Vulkan round per op exactly like the
    // upstream MultiViewRecon graph. The lean view-only variant drifts on
    // Vulkan once the row count grows with S.
    ggml_tensor* rope_apply(ggml_context* ctx,
                            ggml_tensor* x,
                            int dh_l,
                            ggml_tensor* cos_rows,
                            ggml_tensor* sin_rows) const {
        if (ggml_tensor* fused =
                    rope_fused_metal(ctx, x, dh_l, cos_rows, sin_rows, 0)) {
            return fused;
        }
        // 2D rope, fully flattened to 2D: ggml {dh, nh*T*S} rows.
        // cos_rows/sin_rows inputs are {dh, nh, T, S} (same trailing dims).
        // per-row layout in the flattened tail: row = (s*nh + t)*nh + h,
        // row content = [Ah(half/2)|Aw(half/2)] x2  (identity for specials).
        const int64_t half = dh_l / 2;
        const int64_t R = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2d = ggml_reshape_2d(ctx, x, dh_l, R);
        ggml_tensor* c2d = ggml_reshape_2d(ctx, cos_rows, dh_l, R);
        ggml_tensor* s2d = ggml_reshape_2d(ctx, sin_rows, dh_l, R);
        ggml_tensor* x1 =
                ggml_cont(ctx, ggml_view_2d(ctx, x2d, half, R, x2d->nb[1], 0));
        ggml_tensor* x2 =
                ggml_cont(ctx, ggml_view_2d(ctx, x2d, half, R, x2d->nb[1],
                                            half * ggml_type_size(x->type)));
        ggml_tensor* c1 =
                ggml_cont(ctx, ggml_view_2d(ctx, c2d, half, R, c2d->nb[1], 0));
        ggml_tensor* s1 =
                ggml_cont(ctx, ggml_view_2d(ctx, s2d, half, R, s2d->nb[1], 0));
        // out rows: [x1*c1 - x2*s1 | x2*c1 + x1*s1]
        ggml_tensor* a =
                ggml_sub(ctx, ggml_mul(ctx, x1, c1), ggml_mul(ctx, x2, s1));
        ggml_tensor* b =
                ggml_add(ctx, ggml_mul(ctx, x2, c1), ggml_mul(ctx, x1, s1));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            const char* st = MAP_DUMP_DIR();
            auto dumpn = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(st) + "/" + nm + ".bin");
            };
            dumpn(x, "cpp_rope_x");
            dumpn(x1, "cpp_x1c");
            dumpn(x2, "cpp_x2c");
            dumpn(c1, "cpp_c1c");
            dumpn(s1, "cpp_s1c");
            dumpn(a, "cpp_a2d");
            dumpn(b, "cpp_b2d");
        }
#endif
        ggml_tensor* o = ggml_concat(ctx, a, b, 0);  // {dh, R}
        return ggml_cont(ctx, ggml_reshape_4d(ctx, o, dh_l, x->ne[1], x->ne[2],
                                              x->ne[3]));
    }

    // Attention core: x {C, T, B} -> proj out {C, T, B}.
    ggml_tensor* attention(ggml_context* ctx,
                           ggml_tensor* x,
                           int dim,
                           ggml_tensor* wq,
                           ggml_tensor* bq,
                           ggml_tensor* wk,
                           ggml_tensor* bk,
                           ggml_tensor* wv,
                           ggml_tensor* bv,
                           ggml_tensor* wq_n,
                           ggml_tensor* bq_n,
                           ggml_tensor* wk_n,
                           ggml_tensor* bk_n,
                           ggml_tensor* wproj,
                           ggml_tensor* bproj,
                           ggml_tensor* cos_rows,
                           ggml_tensor* sin_rows,
                           int T,
                           int B) const {
        const int dh_l =
                dim /
                nh;  // per-block head dim (64 backbone/agg, 128 cam trunk)
        ggml_tensor* q_raw = lin(ctx, x, wq, bq);
        ggml_tensor* v_raw = lin(ctx, x, wv, bv);
        ggml_tensor* q = ggml_reshape_4d(ctx, q_raw, dh_l, nh, T, B);
        ggml_tensor* k =
                ggml_reshape_4d(ctx, lin(ctx, x, wk, bk), dh_l, nh, T, B);
        ggml_tensor* v = ggml_reshape_4d(ctx, v_raw, dh_l, nh, T, B);
        if (wq_n) {  // per-head LayerNorm(dh), eps 1e-5, before rope
            q = ln(ctx, q, wq_n, bq_n);
            k = ln(ctx, k, wk_n, bk_n);
        }
        if (cos_rows) {  // rope rows match this block's head dim
            q = rope_apply(ctx, q, dh_l, cos_rows, sin_rows);
            k = rope_apply(ctx, k, dh_l, cos_rows, sin_rows);
        }
        const bool strided = fa_strided(dh_l)
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
                             && !MAP_DUMP_ACTIVE()
#endif
                ;
        if (strided) {
            q = ggml_permute(ctx, q, 0, 2, 1, 3);  // {dh, T, nh, B}
            if (kv_metal_f16()) {
                // Cast the contiguous {dh, nh, T, B} view BEFORE the permute
                // so the cast kernel reads/writes coalesced memory; the
                // permuted F16 view keeps the 16-byte-aligned strides the
                // steel kernel accepts.
                k = ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1,
                                 3);
                v = ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1,
                                 3);
            } else {
                k = ggml_permute(ctx, k, 0, 2, 1, 3);
                v = ggml_permute(ctx, v, 0, 2, 1, 3);
            }
        } else {
            q = ggml_cont(ctx,
                          ggml_permute(ctx, q, 0, 2, 1, 3));  // {dh, T, nh, B}
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        ggml_tensor* v_p = v;
        ggml_tensor* q_p = q;
        ggml_tensor* k_p = k;
#endif
        ggml_tensor* o = flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l),
                                    f32_attn(), parity_op_names());
        // FA result ne is {dh, nh, T, B} (ggml returns it "permuted":
        // ne1=n_head, ne2=n_tokens, see ggml.c). Reshaping straight to {dim, T,
        // B} yields the head-major token vector (c = h*dh + d) — no extra
        // permute needed.
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        ggml_tensor* attn_core [[maybe_unused]] = o;
        o = lin(ctx, o, wproj, bproj);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && !dbg_attn_done) {
            dbg_attn_done = true;
            const char* st = MAP_DUMP_DIR();
            auto dumpa = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(st) + "/" + nm + ".bin");
            };
            dumpa(v_p, "cpp_b0_vperm");
            dumpa(v_raw, "cpp_b0_vraw");
            dumpa(q_raw, "cpp_b0_qraw");
            dumpa(q_p, "cpp_b0_qperm");
            dumpa(k_p, "cpp_b0_kperm");
            dumpa(attn_core, "cpp_b0_fattn");
            dumpa(o, "cpp_b0_proj");
        }
#endif
        return o;
    }

    // Pre-norm residual block (SelfAttentionBlock). x {C, T, B}.
    ggml_tensor* block(ggml_context* ctx,
                       ggml_tensor* x,
                       const std::string& p,
                       int dim,
                       bool with_qk,
                       ggml_tensor* cos_rows,
                       ggml_tensor* sin_rows,
                       int T,
                       int B,
                       const char* dbg_prefix = nullptr) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(h);
            dbg_nodes.push_back(h);
            dbg_names.push_back(std::string(dbg_prefix) + "_norm1.bin");
        }
#endif
        h = attention(
                ctx, h, dim, w((p + ".attn.q.weight").c_str()),
                w((p + ".attn.q.bias").c_str()),
                w((p + ".attn.k.weight").c_str()),
                w((p + ".attn.k.bias").c_str()),
                w((p + ".attn.v.weight").c_str()),
                w((p + ".attn.v.bias").c_str()),
                with_qk ? w((p + ".attn.q_norm.weight").c_str()) : nullptr,
                with_qk ? w((p + ".attn.q_norm.bias").c_str()) : nullptr,
                with_qk ? w((p + ".attn.k_norm.weight").c_str()) : nullptr,
                with_qk ? w((p + ".attn.k_norm.bias").c_str()) : nullptr,
                w((p + ".attn.proj.weight").c_str()),
                w((p + ".attn.proj.bias").c_str()), cos_rows, sin_rows, T, B);
        h = ggml_mul(ctx, h, w((p + ".ls1.gamma").c_str()));
        h = ggml_add(ctx, x, h);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(h);
            dbg_nodes.push_back(h);
            dbg_names.push_back(std::string(dbg_prefix) + "_mid.bin");
        }
#endif

        ggml_tensor* f = ln(ctx, h, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_n2.bin");
        }
#endif
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_f1.bin");
        }
#endif
        f = ggml_gelu_erf(ctx, f);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_ge.bin");
        }
#endif
        f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        f = ggml_mul(ctx, f, w((p + ".ls2.gamma").c_str()));
        return ggml_add(ctx, h, f);
    }

    // ---------- backbone (DinoVisionTransformer) ----------
    // Returns patch tokens {C, P, S} (x_norm_patchtokens).
    ggml_tensor* backbone(ggml_context* ctx, ggml_tensor* img) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = parity_conv_2d(
                ctx, w("bb.patch_embed.proj.weight"), img, ps, ps, 0, 0, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) ==
                                0);  // {Wp, Hp, C, S}
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // {C, Wp, Hp, S}
        x = ggml_reshape_3d(ctx, x, C, P, S);

        ggml_tensor* cls =
                ggml_repeat(ctx, w("bb.cls_token"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S));
        ggml_tensor* stor =
                ggml_repeat(ctx, w("bb.storage_tokens"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 4, S));
        ggml_tensor* tokens = ggml_concat(ctx, ggml_concat(ctx, cls, stor, 1),
                                          x, 1);  // {C,Nbb,S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        const bool dbg = MAP_DUMP_ACTIVE();
        if (dbg) {
            ggml_set_output(x);
            dbg_nodes.push_back(x);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/cpp_conv4.bin");
            ggml_set_output(tokens);
            dbg_nodes.push_back(tokens);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) +
                                "/cpp_tokens0.bin");
        }
#else
        [[maybe_unused]] const bool dbg = false;
#endif
        for (int i = 0; i < m->meta.depth; i++) {
            tokens = block(
                    ctx, tokens, "bb.blocks." + std::to_string(i), C, false,
                    in_cos_bb, in_sin_bb, Nbb, S,
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
                    (dbg && i == 0)
                            ? (std::string(MAP_DUMP_DIR()) + "/cpp_b0").c_str()
                            : nullptr
#else
                    nullptr
#endif
            );
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (dbg && (i == 0 || i == 1 || i == 3 || i == 7 || i == 11 ||
                        i == 15 || i == 19 || i == 23)) {
                char f[256];
                snprintf(f, sizeof(f), "%s/cpp_blk%d.bin", MAP_DUMP_DIR(), i);
                ggml_set_output(tokens);  // gallocr never reuses outputs
                dbg_nodes.push_back(tokens);
                dbg_names.push_back(f);
            }
#endif
        }
        tokens = ln(ctx, tokens, w("bb.norm.weight"), w("bb.norm.bias"));
        // slice patch rows [5, Nbb). ggml_cont materializes the slice as a
        // dense {C, P, S} tensor: run() reads it with
        // ggml_backend_tensor_get, which memcpy's linearly and would
        // mis-align frames >= 1 on the raw strided view (frame s starts at
        // s * Nbb * C, not s * P * C).
        return ggml_cont(
                ctx,
                ggml_view_3d(ctx, tokens, C, P, S, tokens->nb[1], tokens->nb[2],
                             (size_t)kPrefixBB * C * sizeof(float)));
    }

    // ---------- aggregator (frame + inter-frame[global|register]) ----------
    // Fills `inter` with the cached-layer outputs {2C, Nagg, S} (4 items).
    void aggregator(ggml_context* ctx,
                    ggml_tensor* patches,
                    std::vector<ggml_tensor*>& inter) {
        ggml_tensor* cam = w("agg.cam_token");  // {C, 1, 2, 1}
        ggml_tensor* reg = w("agg.reg_token");  // {C, nreg, 2, 1}
        const int nreg = m->meta.num_register_tokens;
        auto pick = [&](ggml_tensor* t, int idx) {
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], 1, t->nb[1],
                                t->nb[2], idx * t->nb[2]);
        };
        ggml_tensor* cam_all;
        ggml_tensor* reg_all;
        if (S > 1) {
            // frame 0 uses token slice 0, frames 1..S-1 use slice 1
            // (official slice_expand_and_flatten). Build both parts with
            // matching ne3 (=1) and concat along the FRAME axis (dim 2):
            // concat on dim 1 would require equal ne3, which only holds for
            // S=2 (S-1 == 1) and crashes for S>=3.
            cam_all = ggml_concat(
                    ctx, pick(cam, 0),
                    ggml_repeat(ctx, pick(cam, 1),
                                ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1,
                                                   S - 1)),
                    2);
            reg_all = ggml_concat(
                    ctx, pick(reg, 0),
                    ggml_repeat(ctx, pick(reg, 1),
                                ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, nreg,
                                                   S - 1)),
                    2);
        } else {
            cam_all = pick(cam, 0);
            reg_all = pick(reg, 0);
        }
        cam_all = ggml_reshape_3d(ctx, cam_all, C, 1, S);
        reg_all = ggml_reshape_3d(ctx, reg_all, C, nreg, S);
        ggml_tensor* tokens = ggml_concat(
                ctx, ggml_concat(ctx, cam_all, reg_all, 1), patches, 1);

        auto is_register_block = [&](int i) {
            for (int r : m->meta.register_attn_block_idx)
                if (r == i) return true;
            return false;
        };
        auto is_cached = [&](int i) {
            for (int r : m->meta.cached_layer_idx)
                if (r == i) return true;
            return false;
        };

        for (int i = 0; i < m->meta.aa_depth; i++) {
            // frame-level attention within each view (with rope)
            ggml_tensor* f =
                    block(ctx, tokens, "agg.frame." + std::to_string(i), C,
                          true, in_cos_agg, in_sin_agg, Nagg, S);
            // inter-frame attention across views (no rope)
            if (is_register_block(i)) {
                // only camera+register tokens attend across frames
                ggml_tensor* camreg = ggml_cont(
                        ctx,
                        ggml_view_3d(ctx, f, C, Ncr, S, f->nb[1], f->nb[2], 0));
                camreg = ggml_reshape_3d(ctx, camreg, C, Ncr * S, 1);
                camreg = block(ctx, camreg, "agg.inter." + std::to_string(i), C,
                               true, nullptr, nullptr, Ncr * S, 1);
                camreg = ggml_reshape_3d(ctx, camreg, C, Ncr, S);
                ggml_tensor* pat = ggml_cont(
                        ctx, ggml_view_3d(ctx, f, C, P, S, f->nb[1], f->nb[2],
                                          (size_t)Ncr * C * sizeof(float)));
                tokens = ggml_concat(ctx, camreg, pat, 1);
            } else {
                ggml_tensor* g_in = ggml_reshape_3d(ctx, f, C, Nagg * S, 1);
                tokens = block(ctx, g_in, "agg.inter." + std::to_string(i), C,
                               true, nullptr, nullptr, Nagg * S, 1);
                tokens = ggml_reshape_3d(ctx, tokens, C, Nagg, S);
            }
            if (is_cached(i)) {
                inter.push_back(ggml_concat(ctx, f, tokens, 0));  // {2C,Nagg,S}
            }
        }
    }

    // ---------- text alignment head (vggt-omega enable_alignment) ----------
    // Reads the language-aligned embedding out of the FINAL cached
    // aggregator layer: camera+register tokens (Ncr per view) get LayerNorm'd,
    // flattened frame-major (B, S*Ncr, 2C), joined by one learnable language
    // token, run through 4 rope-free SelfAttentionBlocks (same weight layout
    // as the aggregator blocks, so block() is reused with with_qk=false),
    // and the language slot goes through the projector (Linear-GELU-LN-Linear).
    // The trailing L2 normalize happens on the host in run().
    ggml_tensor* text_head(ggml_context* ctx, ggml_tensor* last) {
        const int C2 = (int)last->ne[0];  // 2 * embed_dim
        ggml_tensor* x = ggml_view_3d(ctx, last, C2, Ncr, S, last->nb[1],
                                      last->nb[2], 0);
        x = ln(ctx, x, w("text_alignment_head.token_norm.weight"),
               w("text_alignment_head.token_norm.bias"));
        // torch (B, S*Ncr, C) is frame-major: {C,Ncr,S} -> permute -> {C,S,Ncr}
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        x = ggml_reshape_3d(ctx, x, C2, S * Ncr, 1);
        x = ggml_concat(ctx, w("text_alignment_head.language_token"), x, 1);
        const int T = S * Ncr + 1;
        for (int i = 0; i < 4; i++)
            x = block(ctx, x,
                      "text_alignment_head.readout_blocks." + std::to_string(i),
                      C2, false, nullptr, nullptr, T, 1);
        x = ggml_view_3d(ctx, x, C2, 1, 1, x->nb[1], x->nb[2], 0);
        x = ln(ctx, x, w("text_alignment_head.language_token_norm.weight"),
               w("text_alignment_head.language_token_norm.bias"));
        x = lin(ctx, x, w("text_alignment_head.embedding_projector.0.weight"),
                w("text_alignment_head.embedding_projector.0.bias"));
        x = ggml_gelu_erf(ctx, x);
        x = ln(ctx, x, w("text_alignment_head.embedding_projector.2.weight"),
               w("text_alignment_head.embedding_projector.2.bias"));
        x = lin(ctx, x, w("text_alignment_head.embedding_projector.3.weight"),
                w("text_alignment_head.embedding_projector.3.bias"));
        return x;  // {2048, 1, 1}
    }

    // ---------- camera head (single pass) ----------
    ggml_tensor* camera_head(ggml_context* ctx, ggml_tensor* last) {
        const int D2 = 2 * C;  // 2048
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        auto dump_cam = [&](ggml_tensor* t, const char* nm) {
            if (!MAP_DUMP_ACTIVE()) return;
            ggml_set_output(t);
            dbg_nodes_late.push_back(t);
            dbg_names_late.push_back(std::string(MAP_DUMP_DIR()) + "/" + nm +
                                     ".bin");
        };
#endif
        ggml_tensor* camreg =
                ggml_cont(ctx, ggml_view_3d(ctx, last, D2, Ncr, S, last->nb[1],
                                            last->nb[2], 0));
        camreg = ggml_reshape_3d(ctx, camreg, D2, Ncr * S, 1);
        camreg = ln(ctx, camreg, w("cam.token_norm.weight"),
                    w("cam.token_norm.bias"));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_cam(camreg, "cpp_cam_norm");
#endif
        for (int k = 0; k < m->meta.trunk_depth; k++) {
            camreg = block(ctx, camreg, "cam.trunk." + std::to_string(k), D2,
                           false, nullptr, nullptr, Ncr * S, 1);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            dump_cam(camreg, ("cpp_cam_trunk" + std::to_string(k)).c_str());
#endif
        }
        camreg = ln(ctx, camreg, w("cam.trunk_norm.weight"),
                    w("cam.trunk_norm.bias"));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_cam(camreg, "cpp_cam_trunknorm");
#endif
        camreg = ggml_reshape_3d(ctx, camreg, D2, Ncr, S);
        // camera token is row 0 of each frame
        ggml_tensor* cam_tok = ggml_view_3d(ctx, camreg, D2, 1, S,
                                            camreg->nb[1], camreg->nb[2], 0);
        cam_tok = ggml_cont(ctx, cam_tok);
        cam_tok = ggml_reshape_3d(ctx, cam_tok, D2, S, 1);
        ggml_tensor* raw = lin(ctx, cam_tok, w("cam.camera_branch.0.weight"),
                               w("cam.camera_branch.0.bias"));
        raw = ggml_gelu_erf(ctx, raw);
        raw = lin(ctx, raw, w("cam.camera_branch.2.weight"),
                  w("cam.camera_branch.2.bias"));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_cam(cam_tok, "cpp_cam_tok");
        dump_cam(raw, "cpp_cam_raw");
#endif
        // activate: T linear (rows 0-2), quat linear (3-6), fov relu+0.01 (7-8)
        // ggml_cont: CUDA unary/concat kernels require contiguous inputs
        // (CPU handles strided views; the values are identical either way)
        ggml_tensor* tq =
                ggml_cont(ctx, ggml_view_2d(ctx, raw, 7, S, raw->nb[1], 0));
        ggml_tensor* fov = ggml_cont(
                ctx,
                ggml_view_2d(ctx, raw, 2, S, raw->nb[1], 7 * sizeof(float)));
        return ggml_concat(ctx, tq,
                           ggml_add(ctx, ggml_relu(ctx, fov), in_fov_min), 0);
    }

    // ---------- dense head (DPT + pixel shuffle) ----------
    // ResidualConvUnit. The original VGGT constructs these with
    // nn.ReLU(inplace=True): the first activation(x) overwrites the module
    // input tensor, so the residual add sees relu(x), not x. vggt-omega
    // uses inplace=False and keeps x as the residual base (relu_residual
    // = false, the regression-locked default).
    ggml_tensor* rcu(ggml_context* ctx,
                     const std::string& p,
                     ggml_tensor* x,
                     const char* dump_tag = nullptr,
                     bool relu_residual = false) const {
        ggml_tensor* xr =
                ggml_relu(ctx, x);  // conv-path input AND residual base
        ggml_tensor* a = xr;
        a = ggml_add(
                ctx,
                parity_conv_2d(ctx, w((p + ".conv1.weight").c_str()), a, 1, 1,
                               1, 1, 1, 1,
                               opts.f32_accuracy &&
                                       ggml_common::to_lower(be.name).rfind(
                                               "vulkan", 0) == 0),
                bias4(ctx, w((p + ".conv1.bias").c_str()), a->ne[2]));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dump_tag && MAP_DUMP_ACTIVE()) {
            ggml_set_output(a);
            dbg_nodes.push_back(a);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + dump_tag +
                                "_c1.bin");
        }
#endif
        a = ggml_relu(ctx, a);
        a = ggml_add(
                ctx,
                parity_conv_2d(ctx, w((p + ".conv2.weight").c_str()), a, 1, 1,
                               1, 1, 1, 1,
                               opts.f32_accuracy &&
                                       ggml_common::to_lower(be.name).rfind(
                                               "vulkan", 0) == 0),
                bias4(ctx, w((p + ".conv2.bias").c_str()), a->ne[2]));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dump_tag && MAP_DUMP_ACTIVE()) {
            ggml_set_output(a);
            dbg_nodes.push_back(a);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + dump_tag +
                                "_c2.bin");
        }
#endif
        return ggml_add(ctx, a, relu_residual ? xr : x);
    }

    ggml_tensor* refinenet(ggml_context* ctx,
                           const std::string& p,
                           ggml_tensor* x,
                           ggml_tensor* skip,
                           int64_t tw,
                           int64_t th,
                           const char* dump_tag = nullptr,
                           bool relu_residual = false) const {
        if (skip)
            x = ggml_add(ctx, x,
                         rcu(ctx, p + ".resConfUnit1", skip, nullptr,
                             relu_residual));
        x = rcu(ctx, p + ".resConfUnit2", x,
                p == "dp.scratch.refinenet4" ? "vg_dp_ref4_rcu" : nullptr,
                relu_residual);
        if (tw > 0 && (tw != x->ne[0] || th != x->ne[1])) {
            x = ggml_interpolate(
                    ctx, x, tw, th, x->ne[2], x->ne[3],
                    GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (dump_tag && MAP_DUMP_ACTIVE()) {
                ggml_set_output(x);
                dbg_nodes.push_back(x);
                dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" +
                                    dump_tag + "_interp.bin");
            }
#endif
        }
        return ggml_add(
                ctx,
                parity_conv_2d(ctx, w((p + ".out_conv.weight").c_str()), x, 1,
                               1, 0, 0, 1, 1,
                               opts.f32_accuracy &&
                                       ggml_common::to_lower(be.name).rfind(
                                               "vulkan", 0) == 0),
                bias4(ctx, w((p + ".out_conv.bias").c_str()), x->ne[2]));
    }

    ggml_tensor* conv1x1(ggml_context* ctx,
                         const std::string& p,
                         ggml_tensor* x) const {
        ggml_tensor* kw = w((p + ".weight").c_str());
        ggml_tensor* r = parity_conv_2d(
                ctx, kw, x, 1, 1, 0, 0, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    ggml_tensor* conv3x3(ggml_context* ctx,
                         const std::string& p,
                         ggml_tensor* x,
                         bool has_bias) const {
        ggml_tensor* r = parity_conv_2d(
                ctx, w((p + ".weight").c_str()), x, 1, 1, 1, 1, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
        return has_bias ? ggml_add(ctx, r,
                                   bias4(ctx, w((p + ".bias").c_str()),
                                         r->ne[2]))
                        : r;
    }

    // torch pixel_shuffle(r): {C*r*r, H, W} -> {C, H*r, W*r}.
    // Input {W4, H4, C*r2, N} -> output {W, H, C, N}; r2 = r*r.
    // Channel c = i*r + j splits into output offsets (i on y, j on x).
    ggml_tensor* pixel_shuffle(ggml_context* ctx, ggml_tensor* x, int r) const {
        const int64_t W4 = x->ne[0], H4 = x->ne[1], N = x->ne[3];
        ggml_tensor* a = ggml_cont(
                ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // {c2, W4, H4, N}
        ggml_tensor* b =
                ggml_reshape_4d(ctx, a, r, r, W4, H4 * N);  // j, i, w4, (h4,s)
        ggml_tensor* c = ggml_cont(
                ctx, ggml_permute(ctx, b, 0, 2, 1, 3));  // j, w4, i, (h4,s)
        ggml_tensor* d =
                ggml_reshape_4d(ctx, c, W4 * r, r, H4, N);     // w, i, h4, s
        return ggml_reshape_4d(ctx, d, W4 * r, r * H4, 1, N);  // w, h, 1, s
    }

    void dense_head(ggml_context* ctx,
                    const std::vector<ggml_tensor*>& inter,
                    ggml_tensor** out_depth,
                    ggml_tensor** out_conf) {
        const int D2 = 2 * C;
        const std::string prefix = "dp";
        ggml_tensor* taps[4];
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // gate on the active predicate, not the pointer: an empty dump_dir
        // still yields a non-null c_str(), which would register outputs and
        // force GPU readback + writes to "/<name>.bin"
        auto dmpn = [&](ggml_tensor* t, const char* nm) {
            if (!MAP_DUMP_ACTIVE()) return;
            ggml_set_output(t);
            dbg_nodes_late.push_back(t);
            dbg_names_late.push_back(std::string(MAP_DUMP_DIR()) + "/" + nm +
                                     ".bin");
        };
#else
        auto dmpn = [](ggml_tensor*, const char*) {};
#endif
        for (int i = 0; i < 4; i++) {
            ggml_tensor* x = ggml_cont(
                    ctx, ggml_view_3d(ctx, inter[i], D2, P, S, inter[i]->nb[1],
                                      inter[i]->nb[2],
                                      (size_t)Ncr * D2 * sizeof(float)));
            x = ln(ctx, x, w((prefix + ".norm.weight").c_str()),
                   w((prefix + ".norm.bias").c_str()));
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_ln").c_str());
            // projects is a 1x1 conv == per-pixel GEMM. The token layout
            // {D2, P, S} is already (C_in, N), so a plain mul_mat against the
            // reshaped weight is exact and skips the direct-conv kernel's
            // per-output-thread scalar loop entirely.
            static const int kTapChLocal[4] = {256, 512, 1024, 1024};
            const int oc_tap = kTapChLocal[i];
            ggml_tensor* w2 = ggml_reshape_2d(
                    ctx,
                    w((prefix + ".projects." + std::to_string(i) + ".weight")
                              .c_str()),
                    D2, oc_tap);  // gguf ne {1,1,ic,oc} -> (ic, oc)
            x = ggml_common::mul_mat(
                    ctx, w2, x,
                    opts.f32_accuracy &&
                            ggml_common::to_lower(be.name).rfind("vulkan", 0) ==
                                    0);  // {oc, P, S} (oc on ne[0])
            ggml_set_name(x, kMatmulName);
            x = ggml_add(ctx, x,
                         ggml_reshape_4d(ctx,
                                         w((prefix + ".projects." +
                                            std::to_string(i) + ".bias")
                                                   .c_str()),
                                         oc_tap, 1, 1, 1));
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_proj").c_str());
            // y ne {oc, P, S} has p = h*Wp + w (w fastest). Reshaping it
            // directly to {oc,Hp,Wp,S} would swap h/w (C-order); route via
            // permute {P, oc, S} so the p split lands as {Wp, Hp} w-fast.
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));  // {P, oc, S}
            // {Wp, Hp, oc, S} (w-fast) for the resize conv
            x = ggml_reshape_4d(ctx, x, Wp, Hp, oc_tap, S);
            x = ggml_add(ctx, x, uv_dp[i]);
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_uv").c_str());
            const std::string rl =
                    prefix + ".resize_layers." + std::to_string(i);
            if (i == 0) {
                // NOTE: ggml's conv_transpose_2d_p0 kernel is the single
                // largest GPU cost (~33%). A GEMM+pixel_shuffle equivalent
                // (k==s case) was prototyped in tests/test_convt_gemm.cpp —
                // the math checks out there, but folding it into the graph
                // needs a 6-D intermediate (o,i,j x w,h interleaves) that
                // ggml's 4-D views cannot express; revisit with a conversion-
                // time weight repack + dedicated op (TODO P2).
                x = ggml_add(ctx,
                             parity_conv_transpose_2d_p0(
                                     ctx, w((rl + ".weight").c_str()), x, 4),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 1) {
                x = ggml_add(ctx,
                             parity_conv_transpose_2d_p0(
                                     ctx, w((rl + ".weight").c_str()), x, 2),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 3) {
                x = parity_conv_2d(ctx, w((rl + ".weight").c_str()), x, 2, 2, 1,
                                   1, 1, 1,
                                   opts.f32_accuracy &&
                                           ggml_common::to_lower(be.name).rfind(
                                                   "vulkan", 0) == 0);
                x = ggml_add(ctx, x,
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            }  // i == 2: Identity
            dmpn(x, ("cpp_dpt" + std::to_string(i) + "_resize").c_str());
            // layer_rn convs have no bias
            taps[i] = conv3x3(
                    ctx,
                    prefix + ".scratch.layer" + std::to_string(i + 1) + "_rn",
                    x, false);
            dmpn(taps[i], ("cpp_dpt" + std::to_string(i) + "_rn").c_str());
        }
        ggml_tensor* o = refinenet(ctx, prefix + ".scratch.refinenet4", taps[3],
                                   nullptr, taps[2]->ne[0], taps[2]->ne[1]);
        o = refinenet(ctx, prefix + ".scratch.refinenet3", o, taps[2],
                      taps[1]->ne[0], taps[1]->ne[1]);
        o = refinenet(ctx, prefix + ".scratch.refinenet2", o, taps[1],
                      taps[0]->ne[0], taps[0]->ne[1]);
        // refinenet1 keeps the same size (no-op interpolate)
        o = refinenet(ctx, prefix + ".scratch.refinenet1", o, taps[0],
                      taps[0]->ne[0], taps[0]->ne[1]);
        o = ggml_add(ctx, o, uv_dp[4]);  // fused uv embed at 1/4 resolution
        dmpn(o, "cpp_dpt_fused_uv");
        // prediction heads: 1x1 conv to 16 channels, pixel-shuffle x4
        ggml_tensor* logits = conv1x1(ctx, prefix + ".proj", o);
        dmpn(logits, "cpp_dpt_logits");
        logits = pixel_shuffle(ctx, logits, 4);  // {W, H, 1, S}
        *out_depth = ggml_exp(ctx, logits);
        ggml_tensor* clog = conv1x1(ctx, prefix + ".proj_conf", o);
        clog = pixel_shuffle(ctx, clog, 4);
        *out_conf = ggml_add(ctx, ggml_exp(ctx, clog), in_one);  // 1 + exp(x)
    }

    // ---------- host-side inputs (shape-derived, cached per runtime)
    // ----------
    void prepare_host_inputs() {
        const int D_head = dh;
        const HostTensor* per_bb = m->tensor("bb.rope_embed.periods");
        const HostTensor* per_agg = m->tensor("agg.rope_periods");
        if (!per_bb || !per_agg) {
            log_error("rope periods buffers missing from GGUF");
            return;
        }
        const float* pbb = (const float*)per_bb->data.data();
        const float* pagg = (const float*)per_agg->data.data();
        // backbone rope rows: identity for cls + storage, grid for patches
        std::vector<float> rows_cos_bb, rows_sin_bb, rows_cos_agg, rows_sin_agg;
        build_rope_rows(Hp, Wp, D_head, kPrefixBB, false, pbb, rows_cos_bb);
        build_rope_rows(Hp, Wp, D_head, kPrefixBB, true, pbb, rows_sin_bb);
        build_rope_rows(Hp, Wp, D_head, Ncr, false, pagg, rows_cos_agg);
        build_rope_rows(Hp, Wp, D_head, Ncr, true, pagg, rows_sin_agg);
        // expand to full {dh, nh, T, S}: every (head, view) repeats the row set
        auto expand_rows = [&](const std::vector<float>& rows, int T,
                               std::vector<float>& out) {
            out.resize((size_t)D_head * nh * T * S);
            // ggml {dh, nh, T, S}: linear = d + dh*h + dh*nh*t + dh*nh*T*s
            for (int s = 0; s < S; s++)
                for (int t = 0; t < T; t++)
                    for (int h = 0; h < nh; h++)
                        for (int d = 0; d < D_head; d++)
                            out[((size_t)s * nh * T + (size_t)t * nh + h) *
                                        D_head +
                                d] = rows[(size_t)t * D_head + d];
        };
        expand_rows(rows_cos_bb, Nbb, host_cos_bb);
        expand_rows(rows_sin_bb, Nbb, host_sin_bb);
        expand_rows(rows_cos_agg, Nagg, host_cos_agg);
        expand_rows(rows_sin_agg, Nagg, host_sin_agg);
        // dense-head uv embeddings: 4 taps at patch grid + fused at 1/4 res
        static const int kTapCh[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) {
            build_dpt_uv_embed(Hp, Wp, kTapCh[i], host_uv_dp[i]);
        }
        build_dpt_uv_embed(Hp * 4, Wp * 4, m->meta.dpt_features, host_uv_dp[4]);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            std::string d(MAP_DUMP_DIR());
            auto save = [&](const std::string& f, const std::vector<float>& v) {
                FILE* fp = cloudViewer::utility::filesystem::FOpen(
                        (d + "/" + f).c_str(), "wb");
                if (!fp) return;
                fwrite(v.data(), 4, v.size(), fp);
                fclose(fp);
            };
            save("cpp_rope_cos_bb.bin", host_cos_bb);
            save("cpp_rope_sin_bb.bin", host_sin_bb);
        }
#endif
    }

    // ---------- weights ----------
    // CUDA-parity/accuracy hook (upstream reference 0259dbe): when
    // true, EVERY quantized weight is staged as F32 on a CUDA backend, so
    // the GEMMs run F32 cuBLAS instead of MMQ. Only Pi4Impl opts in (its
    // 18+16-block stack amplifies MMQ's q8_1 activation quantization
    // chaotically on degenerate inputs).
    virtual bool dequant_quant_on_cuda() const { return false; }

    // CPU staging hook (upstream 0259dbe): tensor-name prefixes whose
    // QUANTIZED weights are staged as F32 on the CPU backend. ggml-cpu's
    // quantized matmul quantizes the ACTIVATIONS too (q8_0 per 32 under q8_0
    // weights, Q8_K per 256 under K-quants), which put the CPU quant tiers
    // 1.5-5.6x above the GPU tiers of the same GGUF; the ViT encoder blocks
    // explain the whole excess, so only they are staged (the decoder/head
    // weights keep the native int8 dot and their RAM saving). The default is
    // the shared DINOv2 backbone; Dust3rImpl names its encoder "enc." and
    // Pi4Impl stages "enc.blocks" only (see those overrides).
    virtual std::vector<const char*> cpu_dequant_prefixes() const {
        return {"bb."};
    }

    // F16 staging hooks (upstream MultiViewRecon MoGe-2/MoGe-3): prefixes
    // whose F32 weights are stored as F16 on CUDA (the F16 im2col path),
    // prefixes whose GGUF F16 linear weights stay F16 on CUDA/Vulkan, the
    // Vulkan F16-accumulation override, and whether graph ops keep the
    // parity_* pristine-node names. Defaults preserve every other model.
    virtual std::vector<const char*> f16_weight_prefixes() const { return {}; }
    virtual std::vector<const char*> f16_native_prefixes() const { return {}; }
    virtual bool vk_f16_acc32() const { return false; }
    virtual bool parity_op_names() const { return true; }
    virtual bool vulkan_fa_cm1() const { return false; }
    // MoGe owner-scoped parity hooks: CUDA F16 GEMMs keep F16
    // operands/output and accumulate in F32 (upstream MAPGGML_F16_GEMM_ACC32),
    // and the CPU GELU_ERF uses upstream's AVX2 erf polynomial.
    virtual bool f16_gemm_acc32() const { return false; }
    virtual bool gelu_erf_simd() const { return false; }

    bool stage_weights() {
        const size_t n = m->tensors.size();
        ggml_init_params wp{ggml_tensor_overhead() * n + (1u << 20), nullptr,
                            true};
        wctx = ggml_init(wp);
        if (!wctx) return false;
        // F16-stored weights are exactly representable in F32: staging them
        // as F32 makes the f16 GGUF tier bit-identical to the f32 tier on
        // every backend (upstream a759947 — the CUDA f16-weight GEMM kernels
        // otherwise quantize activations internally; the CPU lin() cast per
        // call already existed). K-quants keep their native type — the quant
        // IS the tier — except for the dequant staging hooks above.
        const std::string be_lower = ggml_common::to_lower(be.name);
        const bool is_cuda = be_lower.rfind("cuda", 0) == 0;
        const bool is_vulkan = be_lower.rfind("vulkan", 0) == 0;
        const bool dq_cuda = dequant_quant_on_cuda() && is_cuda;
        const bool dq_cpu = be.name == "CPU";
        const std::vector<const char*> dq_cpu_prefixes =
                dq_cpu ? cpu_dequant_prefixes() : std::vector<const char*>();
        auto dq_cpu_hit = [&dq_cpu_prefixes](const std::string& name) {
            for (const char* p : dq_cpu_prefixes)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        std::vector<std::string> f16w, f16n;
        if (is_cuda)
            for (const char* p : f16_weight_prefixes()) f16w.emplace_back(p);
        if (is_cuda || is_vulkan)
            for (const char* p : f16_native_prefixes()) f16n.emplace_back(p);
        auto f16n_hit = [&f16n](const std::string& name) {
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            for (const auto& p : f16n)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        auto f16w_hit = [&f16w](const std::string& name) {
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            if (name.find(".resamplers.") != std::string::npos &&
                name.size() >= 10 &&
                name.compare(name.size() - 10, 10, ".0.weight") == 0)
                return false;
            for (const auto& p : f16w)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        size_t n_f16w = 0, n_f16n = 0;
        auto staged_type = [&](const std::string& name, ggml_type t,
                               int64_t ne0) {
            if (t == GGML_TYPE_F16) {
                if (ne0 >= 64 && f16n_hit(name)) {
                    n_f16n++;
                    return GGML_TYPE_F16;
                }
                return GGML_TYPE_F32;
            }
            if (t == GGML_TYPE_F32 && f16w_hit(name)) {
                n_f16w++;
                return GGML_TYPE_F16;
            }
            if (ggml_is_quantized(t) && (dq_cuda || dq_cpu_hit(name)))
                return GGML_TYPE_F32;
            return t;
        };
        for (const auto& [name, ht] : m->tensors) {
            ggml_tensor* t = ggml_new_tensor(
                    wctx, staged_type(name, ht.type, ht.ne[0]), 4, ht.ne);
            ggml_set_name(t, name.c_str());
            wt[name] = t;
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, be.handle);
        if (!wbuf) return false;
        // WEIGHTS usage tag: sched offload routing requires it (sam3d loader
        // precedent); without it ops silently stay on the CPU secondary.
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        size_t n_dq_cpu = 0, n_quant = 0;
        for (const auto& [name, ht] : m->tensors) {
            if (ggml_is_quantized(ht.type)) n_quant++;
            if (ht.type == GGML_TYPE_F16) {
                const int64_t nels = ht.ne[0] * ht.ne[1] * ht.ne[2] * ht.ne[3];
                if (wt[name]->type == GGML_TYPE_F16) {
                    ggml_backend_tensor_set(wt[name], ht.data.data(), 0,
                                            nels * sizeof(ggml_fp16_t));
                    continue;
                }
                std::vector<float> f32((size_t)nels);
                const auto* h16 =
                        reinterpret_cast<const ggml_fp16_t*>(ht.data.data());
                for (int64_t i = 0; i < nels; i++) {
                    f32[(size_t)i] = ggml_fp16_to_fp32(h16[i]);
                }
                ggml_backend_tensor_set(wt[name], f32.data(), 0,
                                        nels * sizeof(float));
            } else if (ht.type == GGML_TYPE_F32 &&
                       wt[name]->type == GGML_TYPE_F16) {
                const int64_t nels = ht.ne[0] * ht.ne[1] * ht.ne[2] * ht.ne[3];
                const float* f32 =
                        reinterpret_cast<const float*>(ht.data.data());
                std::vector<ggml_fp16_t> h16((size_t)nels);
                for (int64_t i = 0; i < nels; i++)
                    h16[(size_t)i] = ggml_fp32_to_fp16(f32[i]);
                ggml_backend_tensor_set(wt[name], h16.data(), 0,
                                        nels * sizeof(ggml_fp16_t));
            } else if (ggml_is_quantized(ht.type) &&
                       wt[name]->type == GGML_TYPE_F32) {
                if (!dq_cuda) n_dq_cpu++;
                // row-wise dequantization via the type traits (the same
                // to_float the CPU backend applies before its f32 dot)
                const int64_t nrows = ht.ne[1] * ht.ne[2] * ht.ne[3];
                const size_t row_bytes = ggml_row_size(ht.type, ht.ne[0]);
                std::vector<float> f32((size_t)(nrows * ht.ne[0]));
                const ggml_to_float_t to_float =
                        ggml_get_type_traits(ht.type)->to_float;
                for (int64_t r = 0; r < nrows; r++)
                    to_float(ht.data.data() + (size_t)r * row_bytes,
                             f32.data() + (size_t)r * ht.ne[0], ht.ne[0]);
                ggml_backend_tensor_set(wt[name], f32.data(), 0,
                                        f32.size() * sizeof(float));
            } else {
                ggml_backend_tensor_set(wt[name], ht.data.data(), 0,
                                        nbytes_of(ht.type, ht.ne));
            }
        }
        if (dq_cpu && n_quant > 0 && n_dq_cpu == 0) {
            // a stale prefix list would silently restore the noisy path
            log_error(
                    "cpu dequant staging: no quantized tensor matches the "
                    "prefix list");
            return false;
        }
        log_info("weights staged: %zu tensors, buffer %.2f GB", n,
                 ggml_backend_buffer_get_size(wbuf) / 1e9);
        if (n_dq_cpu > 0)
            log_info("cpu dequant staging: %zu of %zu quantized tensors -> F32",
                     n_dq_cpu, n_quant);
        if (n_f16w > 0)
            log_info("f16 weight staging: %zu F32 weights -> F16", n_f16w);
        if (n_f16n > 0)
            log_info("f16 native staging: %zu F16 weights kept F16", n_f16n);
        return true;
    }

    // ---------- graph ----------
    // virtual: the original-VGGT builder (VGGTImpl, below) overrides the
    // graph-construction stage while reusing weight staging and run()
    virtual bool build_graph() {
        prepare_host_inputs();
        // single merged graph: backbone (~600 nodes) + aggregator+heads;
        // sized with headroom so both fit in one ggml context
        const size_t kNodes = 20480;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1();
    }

    virtual bool build_stage1() {
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        // ---- graph inputs (in_images is the only per-run input) ----
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_cos_bb = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nbb, S);
        in_sin_bb = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nbb, S);
        ggml_set_input(in_cos_bb);
        ggml_set_input(in_sin_bb);
        in_cos_agg = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nagg, S);
        in_sin_agg = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, Nagg, S);
        ggml_set_input(in_cos_agg);
        ggml_set_input(in_sin_agg);
        in_one = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        in_fov_min = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_one);
        ggml_set_input(in_fov_min);
        static const int kTapChDpt[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) {
            uv_dp[i] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp, Hp,
                                          kTapChDpt[i], 1);
            ggml_set_input(uv_dp[i]);
        }
        uv_dp[4] =
                ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp * 4, Hp * 4, 256, 1);
        ggml_set_input(uv_dp[4]);

        // ---- backbone -> patch tokens ----
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        out_patches = backbone(gctx, img);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // dump point; set_output pins the buffer against pool reuse, which
        // would otherwise cost ~51 MB of live working set in production
        ggml_set_output(out_patches);
#endif

        // ---- aggregator + heads in the SAME graph: the backbone output
        // feeds the aggregator in-graph, so there is no host bridge and one
        // backend synchronization covers the whole model
        std::vector<ggml_tensor*> inter;
        aggregator(gctx, out_patches, inter);
        if (inter.size() != 4) {
            log_error("expected 4 cached layers, got %zu", inter.size());
            return false;
        }
        for (int i = 0; i < 4; i++) {
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            ggml_set_output(inter[i]);  // keep alive (dump reads)
#endif
            if (opts.expose_tokens)
                ggml_set_output(inter[i]);  // keep alive (token export reads)
            inter_nodes.push_back(inter[i]);
        }
        out_last = inter.back();
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        ggml_set_output(out_last);
#endif
        if (m->meta.enable_text_alignment) {
            out_text = text_head(gctx, out_last);
            ggml_set_output(out_text);
        }
        out_pose = camera_head(gctx, inter[3]);
        dense_head(gctx, inter, &out_depth, &out_depthc);
        ggml_set_output(out_pose);
        ggml_set_output(out_depth);
        ggml_set_output(out_depthc);

        graph = ggml_new_graph_custom(gctx, 20480, false);
        ggml_build_forward_expand(graph, out_patches);
        for (int i = 0; i < 4; i++)
            ggml_build_forward_expand(graph, inter_nodes[i]);
        ggml_build_forward_expand(graph, out_last);
        if (out_text) ggml_build_forward_expand(graph, out_text);
        ggml_build_forward_expand(graph, out_pose);
        ggml_build_forward_expand(graph, out_depth);
        ggml_build_forward_expand(graph, out_depthc);
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("vggt_omega")) return false;

        // static inputs are uploaded ONCE here (the gallocr-assigned device
        // addresses are reused every run); only in_images changes per run
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_bb, host_cos_bb.data(), 0,
                                host_cos_bb.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_bb, host_sin_bb.data(), 0,
                                host_sin_bb.size() * sizeof(float));
        ggml_backend_tensor_set(in_cos_agg, host_cos_agg.data(), 0,
                                host_cos_agg.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_agg, host_sin_agg.data(), 0,
                                host_sin_agg.size() * sizeof(float));
        const float one = 1.0f, fov_min = kFovMin;
        ggml_backend_tensor_set(in_one, &one, 0, sizeof(float));
        ggml_backend_tensor_set(in_fov_min, &fov_min, 0, sizeof(float));
        for (int i = 0; i < 5; i++) {
            ggml_backend_tensor_set(uv_dp[i], host_uv_dp[i].data(), 0,
                                    host_uv_dp[i].size() * sizeof(float));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE()) {
                std::string f = std::string(MAP_DUMP_DIR()) + "/cpp_uv" +
                                std::to_string(i) + ".bin";
                FILE* fp = cloudViewer::utility::filesystem::FOpen(f.c_str(),
                                                                   "wb");
                fwrite(host_uv_dp[i].data(), 4, host_uv_dp[i].size(), fp);
                fclose(fp);
            }
#endif
        }
        log_info("graph built: %d nodes (backbone+aggregator+heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    // ---------- inference ----------
    bool run(const float* imgs, VGGTOutputs& out) {
        if (!graph) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        const auto t0 = now();
        // the only per-run input; every other input is static and was
        // uploaded once at build time. imgs goes straight to the backend:
        // normalization is the graph's first op (GGUF mean/std), so no
        // host-side intermediate buffer is needed.
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        const auto t1 = now();
        if (!be.compute(graph, "vggt forward")) return false;
        const auto t2 = now();
        out.timing_ms["input_upload"] = ms_between(t0, t1);
        out.timing_ms["graph_compute"] = ms_between(t1, t2);
        out.timing_ms["inference_total"] = ms_between(t0, t2);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // all dump reads happen after the single compute; the same active
        // predicate gates registration above and every readback/write here
        if (MAP_DUMP_ACTIVE()) {
            auto write_bin = [](const std::string& path, const float* data,
                                size_t n) {
                FILE* fp = cloudViewer::utility::filesystem::FOpen(path.c_str(),
                                                                   "wb");
                if (!fp) {
                    log_info("dump skipped (cannot open) %s", path.c_str());
                    return;
                }
                fwrite(data, 4, n, fp);
                fclose(fp);
                log_info("dumped %s", path.c_str());
            };
            auto dump_nodes = [&](const std::vector<ggml_tensor*>& nodes,
                                  const std::vector<std::string>& names) {
                for (size_t i = 0; i < nodes.size(); i++) {
                    std::vector<float> tmp(ggml_nelements(nodes[i]));
                    ggml_backend_tensor_get(nodes[i], tmp.data(), 0,
                                            tmp.size() * sizeof(float));
                    write_bin(names[i], tmp.data(), tmp.size());
                }
            };
            dump_nodes(dbg_nodes, dbg_names);
            dump_nodes(dbg_nodes_late, dbg_names_late);
            const std::string dump_dir = MAP_DUMP_DIR();
            std::vector<float> tmpP((size_t)C * P * S);
            ggml_backend_tensor_get(out_patches, tmpP.data(), 0,
                                    tmpP.size() * sizeof(float));
            write_bin(dump_dir + "/cpp_patches.bin", tmpP.data(), tmpP.size());
            for (int i = 0; i < 4; i++) {
                std::vector<float> tmpI((size_t)2 * C * Nagg * S);
                ggml_backend_tensor_get(inter_nodes[i], tmpI.data(), 0,
                                        tmpI.size() * sizeof(float));
                write_bin(dump_dir + "/cpp_inter" +
                                  std::to_string(m->meta.cached_layer_idx[i]) +
                                  ".bin",
                          tmpI.data(), tmpI.size());
            }
        }
#endif

        if (opts.expose_tokens) {
            // cached-layer tokens {2C, Nagg, S} per layer, appended in
            // cached_layer_idx order; per layer torch (S, Nagg, 2C) under
            // the repo's memory-order rules (ne[0] fastest). Ncr = 1 +
            // num_register_tokens rows of camera/register tokens precede
            // the patch rows in every cached layer.
            const int C2 = 2 * C;
            const size_t per_layer = (size_t)C2 * Nagg * S;
            out.cached_tokens.resize(per_layer * inter_nodes.size());
            for (size_t i = 0; i < inter_nodes.size(); i++) {
                ggml_backend_tensor_get(
                        inter_nodes[i],
                        out.cached_tokens.data() + i * per_layer, 0,
                        per_layer * sizeof(float));
            }
            out.cached_layer_idx.assign(m->meta.cached_layer_idx,
                                        m->meta.cached_layer_idx + 4);
            out.patch_token_start = Ncr;
        }

        // pose {9, S} -> torch (S, 9)
        out.pose_enc.resize((size_t)9 * S);
        ggml_backend_tensor_get(out_pose, out.pose_enc.data(), 0,
                                (size_t)9 * S * sizeof(float));

        // {W, H, ch, S} -> torch (S, H, W, ch)
        auto fetch_perm = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)W * H * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            dst.resize((size_t)S * H * W * ch);
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) {
                        const size_t src = (size_t)w + (size_t)W * h +
                                           (size_t)W * H * ch * s;
                        for (int c = 0; c < ch; c++) {
                            dst[(((size_t)s * H + h) * W + w) * ch + c] =
                                    tmp[src + (size_t)W * H * c];
                        }
                    }
                }
            }
        };
        out.out_h = H;  // omega's pixel-shuffle head returns the input res
        out.out_w = W;
        fetch_perm(out_depth, 1, out.depth);
        fetch_perm(out_depthc, 1, out.depth_conf);

        if (out_text) {
            constexpr int kTextDim = 2048;  // 2 * embed_dim(1024)
            std::vector<float> tmp(kTextDim);
            ggml_backend_tensor_get(out_text, tmp.data(), 0,
                                    kTextDim * sizeof(float));
            // official head ends with F.normalize(dim=-1)
            double n2 = 0.0;
            for (float v : tmp) n2 += double(v) * v;
            const float inv = n2 > 0.0 ? float(1.0 / std::sqrt(n2)) : 0.0f;
            for (float& v : tmp) v *= inv;
            out.text_embedding = std::move(tmp);
        }
        return true;
    }

    // ---------- IGraphBuilder ----------
    // Load-time: shapes/derived constants, weight staging, graph build,
    // one-time upload of static inputs.
    bool init(const GGUFModel& model,
              Backend backend,
              int n_views,
              int height,
              int width,
              const RuntimeOptions& runtime_opts) override {
        m = &model;
        be = backend;
        opts = runtime_opts;
        S = n_views;
        H = height;
        W = width;
        C = model.meta.embed_dim;
        nh = model.meta.num_heads;
        dh = C / nh;
        const int ps = model.meta.patch_size;
        if (height < ps || width < ps) {
            log_error("H and W must be at least the patch size %d, got %dx%d",
                      ps, height, width);
            return false;
        }
        // Non-multiple sizes are fine: the patch conv truncates
        // (floor((H-ps)/ps)+1 == H/ps integer division), matching torch.
        Hp = height / ps;
        Wp = width / ps;
        P = Hp * Wp;
        Ncr = 1 + model.meta.num_register_tokens;
        Nbb = kPrefixBB + P;
        Nagg = Ncr + P;
        const auto build_t0 = std::chrono::steady_clock::now();
        if (!stage_weights()) {
            log_error("vggt: weight staging failed");
            return false;
        }
        log_info("vggt: weights staged, building graph");
        if (!build_graph()) {
            log_error("builder init failed");
            return false;
        }
        if (!admit_device_scratch()) return false;
        build_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - build_t0)
                           .count();
        // graph-shape debugging aid, valid in every build for every
        // registered builder (moved here from the pi3 builder so the
        // switch is uniform; unlike the dumps it has no compile-time
        // dependency)
        if (!opts.dot_path.empty())
            ggml_graph_dump_dot(graph, nullptr, opts.dot_path.c_str());
        return true;
    }

    // own backend buffer for the static graph inputs (see build_stage1_vggt)
    ggml_context* ictx = nullptr;
    ggml_backend_buffer_t ibuf = nullptr;

    // Set when init failed because the device cannot hold this geometry
    // (graph buffer allocation or the scratch admission below), so callers
    // can shrink the view batch instead of treating it as a model error.
    bool out_of_memory = false;
    std::string init_error;
    bool failed_out_of_memory() const override { return out_of_memory; }
    const std::string& init_error_text() const override { return init_error; }
    // Op-scratch upper bound of compute that runs outside `graph` after it
    // (the pi4 tracker stages / motion mask, set once their graphs exist).
    // The CUDA pool is shared and caches freed buffers, so its device
    // high-water mark is the max over the sequential computes, not a sum;
    // the main admission below takes max with this bound. Metal stages also
    // guard their own bound against the free reading at reserve time.
    size_t extra_scratch = 0;
    size_t extra_graph_b = 0;  // resident buffer of that compute (logs)

    // Every builder allocates its graph through here: a failed gallocr
    // reservation on a GPU is a capacity fact, not a malformed graph.
    bool alloc_graph(const char* tag) {
        // Keep strict CPU attention rounding local to this session. The
        // shared encoder's default MapAnything graph retains its policy.
        if (opts.f32_accuracy && be.name == "CPU") {
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                ggml_tensor* node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    ggml_prec_set_acc(node, GGML_PREC_F32);
                }
            }
        }
        if (ggml_gallocr_alloc_graph(galloc, graph)) return true;
        out_of_memory = true;
        char buf[192];
        std::snprintf(buf, sizeof buf,
                      "%s: compute graph for %d views at %dx%d does not fit "
                      "in device memory",
                      tag, S, H, W);
        init_error = buf;
        log_error("%s", buf);
        return false;
    }

    // Device memory the CUDA backend takes from its op-scratch pool OUTSIDE
    // the gallocr buffer, upper-bounded per node: an F16/quantized GEMM
    // converts src1 (<= 2 B/elem: F16 or Q8_1), may stage an F16 dst and,
    // on the cuBLAS route, an F16 dequantized src0; flash attention converts
    // F32 Q/K/V to F16 and may keep F32 split-K partials of dst. Pool
    // buffers are released when their op returns, so the requirement is
    // the max over nodes, not the sum. O(nodes).
    static size_t op_scratch_upper_bound(ggml_cgraph* g) {
        size_t peak = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            const ggml_tensor* n = ggml_graph_node(g, i);
            size_t s = 0;
            if (n->op == GGML_OP_MUL_MAT && n->src[0]->type != GGML_TYPE_F32) {
                s = 2 * ggml_nelements(n->src[1]) + 2 * ggml_nelements(n);
                if (ggml_is_quantized(n->src[0]->type))
                    s += 2 * ggml_nelements(n->src[0]);
            } else if (n->op == GGML_OP_FLASH_ATTN_EXT) {
                s = 2 * (ggml_nelements(n->src[0]) + ggml_nelements(n->src[1]) +
                         ggml_nelements(n->src[2])) +
                    8 * ggml_nelements(n);
            }
            peak = std::max(peak, s);
        }
        return peak;
    }

    // Admission for the first compute: the gallocr buffer is already
    // resident, but the backend's scratch pool grows during compute and the
    // CUDA pool aborts the process when a growth fails. Refusing the
    // geometry here turns that abort into a recoverable error. The fixed
    // part covers cuBLAS handle/workspace and lazily loaded kernels.
    static constexpr size_t kGpuSlack = size_t{512} << 20;
    // GPU free/total bytes; false for CPU or backends without memory info.
    bool gpu_memory_bytes(size_t* free_b, size_t* total_b) const {
        ggml_backend_dev_t dev = ggml_backend_get_device(be.handle);
        if (dev == nullptr) return false;
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return false;
        }
        ggml_backend_dev_memory(dev, free_b, total_b);
        return *total_b != 0;
    }
    // Live memory facts of this built geometry: actual backend buffers (wbuf
    // is reallocated by finalize_f16_weights, so query live pointers) and
    // the device's current free/total memory when the backend reports it.
    MemoryInfo memory_info() const override {
        MemoryInfo m;
        m.n_views = S;
        m.weights_bytes = wbuf ? ggml_backend_buffer_get_size(wbuf) : size_t{0};
        m.graph_bytes =
                galloc ? ggml_gallocr_get_buffer_size(galloc, 0) : size_t{0};
        m.tracker_bytes = extra_graph_b;
        size_t scratch = graph ? op_scratch_upper_bound(graph) : size_t{0};
        m.scratch_bound_bytes = std::max(scratch, extra_scratch);
        size_t free_b = 0, total_b = 0;
        if (gpu_memory_bytes(&free_b, &total_b)) {
            m.device_free_bytes = free_b;
            m.device_total_bytes = total_b;
        }
        return m;
    }
    bool admit_device_scratch() {
        size_t free_b = 0, total_b = 0;
        if (!gpu_memory_bytes(&free_b, &total_b)) return true;
        // Only the largest op-scratch bound across the sequential graphs:
        // the shared CUDA pool high-water mark is the max over computes, not
        // a sum (the tracker stages share the main arena on non-Metal).
        const size_t scratch =
                std::max(op_scratch_upper_bound(graph), extra_scratch);
        const size_t need = scratch + kGpuSlack;
        const size_t graph_b = ggml_gallocr_get_buffer_size(galloc, 0);
        if (extra_graph_b != 0) {
            log_info(
                    "device memory: weights %zu MiB, graph %zu MiB, tracker "
                    "%zu MiB, op scratch <= %zu MiB, free %zu MiB",
                    (wbuf ? ggml_backend_buffer_get_size(wbuf) : 0) >> 20,
                    graph_b >> 20, extra_graph_b >> 20, scratch >> 20,
                    free_b >> 20);
        } else {
            log_info(
                    "device memory: weights %zu MiB, graph %zu MiB, op "
                    "scratch <= %zu MiB, free %zu MiB",
                    (wbuf ? ggml_backend_buffer_get_size(wbuf) : 0) >> 20,
                    graph_b >> 20, scratch >> 20, free_b >> 20);
        }
        if (free_b >= need) return true;
        out_of_memory = true;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "%d views at %dx%d need ~%zu MiB of device scratch "
                      "beyond the %zu MiB graph buffer, %zu MiB free",
                      S, H, W, need >> 20, graph_b >> 20, free_b >> 20);
        init_error = buf;
        log_error("%s", buf);
        return false;
    }

    ~Impl() {
        if (galloc) ggml_gallocr_free(galloc);
        if (gctx) ggml_free(gctx);
        if (ibuf) ggml_backend_buffer_free(ibuf);
        if (ictx) ggml_free(ictx);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
    }
};

// -----------------------------------------------------------------
// The original-VGGT builder (facebook/VGGT-1B, general.architecture="vggt").
// Differences vs vggt-omega, grounded in the official sources:
//   * patch_embed is DINOv2: no rope; a learnable pos_embed (1, 1+P0, C)
//     added over [cls | patches] BEFORE the register tokens are inserted
//     (registers carry no positional embedding); identity at the official
//     518x518 resolution — other sizes need bicubic interpolation (TODO);
//   * BOTH frame and global attention apply the formula-based
//     RotaryPositionEmbedding2D (freq 100, patch coords +1, special tokens
//     at 0); omega applies rope only on frame attention via a periods
//     buffer, with a different channel layout;
//   * cross-frame blocks are named global_blocks (internals identical to
//     omega's inter_frame_blocks: qk-norm + LayerScale); frame blocks use a
//     plain qkv bias (no LinearKMaskedBias), and there are no
//     register-attention blocks;
//   * register count 4 (omega 16);
//   * camera head: 4-step adaLN iterative refinement (embed_pose /
//     poseLN_modulation / parameter-free adaln_norm / pose_branch),
//     producing pose_enc = activate(prev + delta) with fov = relu (no
//     +0.01 clamp);
//   * two classic-DPT heads (depth output_dim=2 activation=exp; point
//     output_dim=4 activation=inv_log; conf expp1 -> 1+exp), final
//     upsampling by bilinear interpolate to (Hp*patch, Wp*patch) instead of
//     omega's pixel_shuffle.
struct VGGTRuntime::VGGTImpl : VGGTRuntime::Impl {
    // host-side formula rope rows {dh, nh, Nagg, S} and DPT uv embeddings
    std::vector<float> host_cos_v, host_sin_v;
    std::vector<float> host_pos_embed;  // {1+P, C} rows (cls row first)
    std::vector<float> host_uv_tap[4];
    std::vector<float> host_uv_fused;  // {(Hp*ps), (Wp*ps), 128}
    ggml_tensor* in_cos_v = nullptr;
    ggml_tensor* in_sin_v = nullptr;
    ggml_tensor* in_pos_embed = nullptr;
    ggml_tensor* uv_tap[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* uv_fused = nullptr;

    // RotaryPositionEmbedding2D(frequency=100): per-axis frequency
    // f_j = 100^(-2j/32), j in [0,16), applied to the two dh/2 halves;
    // patch coords are (h+1, w+1) and special tokens sit at 0.
    void build_rope_rows_vggt() {
        const int dh_l = C / nh;
        const int half = dh_l / 4;  // 16: frequency count per axis
        host_cos_v.assign((size_t)dh_l * nh * Nagg * S, 0.0f);
        host_sin_v.assign((size_t)dh_l * nh * Nagg * S, 0.0f);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < nh; h++) {
                for (int t = 0; t < Nagg; t++) {
                    double py = 0.0, px = 0.0;
                    if (t >= Ncr) {
                        const int i = t - Ncr;
                        py = double(i / Wp) + 1.0;
                        px = double(i % Wp) + 1.0;
                    }
                    // ggml {dh_l, nh, Nagg, S} row-major: linear =
                    // d + dh_l*h + dh_l*nh*t + dh_l*nh*Nagg*s (matches the
                    // omega builder's expand_rows indexing)
                    float* crow =
                            &host_cos_v[(((size_t)s * Nagg + t) * nh + h) *
                                        dh_l];
                    float* srow =
                            &host_sin_v[(((size_t)s * Nagg + t) * nh + h) *
                                        dh_l];
                    for (int j = 0; j < half; j++) {
                        const double f =
                                std::pow(100.0, -2.0 * j / (double)(half * 2));
                        const float cy = (float)std::cos(py * f);
                        const float sy = (float)std::sin(py * f);
                        const float cx = (float)std::cos(px * f);
                        const float sx = (float)std::sin(px * f);
                        crow[j] = cy;
                        crow[j + half] = cy;
                        crow[j + 2 * half] = cx;
                        crow[j + 3 * half] = cx;
                        srow[j] = sy;
                        srow[j + half] = sy;
                        srow[j + 2 * half] = sx;
                        srow[j + 3 * half] = sx;
                    }
                }
            }
        }
    }

    // DPT pos-embed tables: one per tap at the PATCH-grid resolution (the
    // official head applies pos_embed right after projects, before resize),
    // plus the fused map at full resolution; same utils as omega (verified
    // identical), so build_dpt_uv_embed is reused verbatim.
    void build_uv_tables_vggt() {
        for (int i = 0; i < 4; i++) {
            build_dpt_uv_embed(Hp, Wp, kTapChV[i], host_uv_tap[i]);
        }
        build_dpt_uv_embed(Hp * m->meta.patch_size, Wp * m->meta.patch_size,
                           128, host_uv_fused);
    }

    static constexpr int kTapChV[4] = {256, 512, 1024, 1024};

#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
    // blocks instrumented for the stage-by-stage parity sweep
    static bool is_dump_block(const std::string& p) {
        return p == "bb.blocks.0" || p == "agg.frame.0" || p == "agg.inter.0" ||
               p == "dec.1" || p == "dec.2";
    }
    static std::string dump_tag(const std::string& p) {
        std::string s = p;
        for (auto& c : s)
            if (c == '.') c = '_';
        return s;
    }
    void dump_node(ggml_tensor* t, const std::string& name) const {
        ggml_set_output(t);
        dbg_nodes.push_back(t);
        dbg_names.push_back(std::string(MAP_DUMP_DIR()) + "/" + name + ".bin");
    }
#endif

    // x (64, R) with rows [y(32) | x(32)]: out = x*cos + rot32(x)*sin where
    // rot32 halves each 32-d segment (pairs (j, j+16)).
    ggml_tensor* rope_apply_vggt(ggml_context* ctx,
                                 ggml_tensor* x,
                                 int dh_l,
                                 ggml_tensor* cos_rows,
                                 ggml_tensor* sin_rows) const {
        if (ggml_tensor* fused =
                    rope_fused_metal(ctx, x, dh_l, cos_rows, sin_rows, 1)) {
            return fused;
        }
        auto seg = [&](ggml_tensor* t2d, int off) {
            // off is a 16-float segment index within each 64-float row
            return ggml_cont(
                    ctx,
                    ggml_view_2d(ctx, t2d, dh_l / 4, t2d->ne[1], t2d->nb[1],
                                 off * (dh_l / 4) * sizeof(float)));
        };
        ggml_tensor* x2d =
                ggml_reshape_2d(ctx, x, dh_l, x->ne[1] * x->ne[2] * x->ne[3]);
        ggml_tensor* c2d = ggml_reshape_2d(
                ctx, cos_rows, dh_l,
                cos_rows->ne[1] * cos_rows->ne[2] * cos_rows->ne[3]);
        ggml_tensor* s2d = ggml_reshape_2d(
                ctx, sin_rows, dh_l,
                sin_rows->ne[1] * sin_rows->ne[2] * sin_rows->ne[3]);
        ggml_tensor *v1 = seg(x2d, 0), *v2 = seg(x2d, 1);
        ggml_tensor *h1 = seg(x2d, 2), *h2 = seg(x2d, 3);
        ggml_tensor *cy1 = seg(c2d, 0), *cy2 = seg(c2d, 1);
        ggml_tensor *sy1 = seg(s2d, 0), *sy2 = seg(s2d, 1);
        ggml_tensor *cx1 = seg(c2d, 2), *cx2 = seg(c2d, 3);
        ggml_tensor *sx1 = seg(s2d, 2), *sx2 = seg(s2d, 3);
        ggml_tensor* o =
                ggml_concat(ctx,
                            ggml_concat(ctx,
                                        ggml_sub(ctx, ggml_mul(ctx, v1, cy1),
                                                 ggml_mul(ctx, v2, sy1)),
                                        ggml_add(ctx, ggml_mul(ctx, v2, cy2),
                                                 ggml_mul(ctx, v1, sy2)),
                                        0),
                            ggml_concat(ctx,
                                        ggml_sub(ctx, ggml_mul(ctx, h1, cx1),
                                                 ggml_mul(ctx, h2, sx1)),
                                        ggml_add(ctx, ggml_mul(ctx, h2, cx2),
                                                 ggml_mul(ctx, h1, sx2)),
                                        0),
                            0);
        return ggml_cont(ctx, ggml_reshape_4d(ctx, o, dh_l, x->ne[1], x->ne[2],
                                              x->ne[3]));
    }

    // Attention with the VGGT rope layout (otherwise identical to
    // Impl::attention).
    ggml_tensor* attention_v(ggml_context* ctx,
                             ggml_tensor* x,
                             int dim,
                             const std::string& p,
                             bool with_qk,
                             ggml_tensor* cos_rows,
                             ggml_tensor* sin_rows,
                             int T,
                             int B) const {
        const int dh_l = dim / nh;
        ggml_tensor* q_raw = lin(ctx, x, w((p + ".attn.q.weight").c_str()),
                                 w((p + ".attn.q.bias").c_str()));
        ggml_tensor* v_raw = lin(ctx, x, w((p + ".attn.v.weight").c_str()),
                                 w((p + ".attn.v.bias").c_str()));
        ggml_tensor* k_raw = lin(ctx, x, w((p + ".attn.k.weight").c_str()),
                                 w((p + ".attn.k.bias").c_str()));
        ggml_tensor* q = ggml_reshape_4d(ctx, q_raw, dh_l, nh, T, B);
        ggml_tensor* k = ggml_reshape_4d(ctx, k_raw, dh_l, nh, T, B);
        ggml_tensor* v = ggml_reshape_4d(ctx, v_raw, dh_l, nh, T, B);
        if (with_qk) {
            q = ln(ctx, q, w((p + ".attn.q_norm.weight").c_str()),
                   w((p + ".attn.q_norm.bias").c_str()));
            k = ln(ctx, k, w((p + ".attn.k_norm.weight").c_str()),
                   w((p + ".attn.k_norm.bias").c_str()));
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(q, "vg_" + dump_tag(p) + "_q_norope");
            dump_node(k, "vg_" + dump_tag(p) + "_k_norope");
        }
        if (MAP_DUMP_ACTIVE() && p == "bb.blocks.0") {
            dump_node(q, "vg_bb0_q_raw");
            dump_node(k, "vg_bb0_k_raw");
            dump_node(v, "vg_bb0_v_raw");
        }
#endif
        if (cos_rows) {
            q = rope_apply_vggt(ctx, q, dh_l, cos_rows, sin_rows);
            k = rope_apply_vggt(ctx, k, dh_l, cos_rows, sin_rows);
        }
        const bool strided = fa_strided(dh_l)
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
                             && !MAP_DUMP_ACTIVE()
#endif
                ;
        if (strided) {
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            if (kv_metal_f16()) {
                k = ggml_permute(ctx, ggml_cast(ctx, k, GGML_TYPE_F16), 0, 2, 1,
                                 3);
                v = ggml_permute(ctx, ggml_cast(ctx, v, GGML_TYPE_F16), 0, 2, 1,
                                 3);
            } else {
                k = ggml_permute(ctx, k, 0, 2, 1, 3);
                v = ggml_permute(ctx, v, 0, 2, 1, 3);
            }
        } else {
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // dump AFTER the permute-cont: these are main-chain nodes, and the
        // {dh,T,nh,B} layout equals numpy (B,nh,T,dh) directly
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(q, "vg_" + dump_tag(p) + "_q_rope");
            dump_node(k, "vg_" + dump_tag(p) + "_k_rope");
        }
#endif
        // Keep the pristine parity_ FA dispatch: a non-parity F32 K/V node is
        // demoted to the slow scalar FMHA path by the RMBG override. MoGe
        // additionally pins its FMHA node to coopmat1 (upstream runs with
        // coopmat2 disabled) while its GEMMs stay on coopmat2.
        ggml_tensor* o =
                flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l),
                           f32_attn(), parity_op_names(), vulkan_fa_cm1());
        o = ggml_reshape_3d(ctx, o, dim, T, B);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(o, "vg_" + dump_tag(p) + "_sdpa");
        }
#endif
        return lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
                   w((p + ".attn.proj.bias").c_str()));
    }

    // Pre-norm block with LayerScale and the VGGT rope (no bias-mask).
    // eps: LayerNorm epsilon — the DINOv2 backbone uses 1e-6 (see
    // vision_transformer.py norm_layer), the aggregator blocks 1e-5.
    // mlp_swiglu: MapAnything's DINOv2-G/AAT blocks use SwiGLUFFNFused
    // (w12 2*hidden + w3) instead of the GELU fc1/fc2 pair.
    ggml_tensor* block_v(ggml_context* ctx,
                         ggml_tensor* x,
                         const std::string& p,
                         int dim,
                         bool with_qk,
                         ggml_tensor* cos_rows,
                         ggml_tensor* sin_rows,
                         int T,
                         int B,
                         float eps = kEpsLN,
                         bool with_ls = true,
                         bool mlp_swiglu = false) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), eps);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "agg.frame.0") {
            dump_node(h, "vg_agg_frame_0_norm1");
        }
#endif
        h = attention_v(ctx, h, dim, p, with_qk, cos_rows, sin_rows, T, B);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(h, "vg_" + dump_tag(p) + "_attn");
        }
#endif
        if (with_ls) h = ggml_mul(ctx, h, w((p + ".ls1.gamma").c_str()));
        h = ggml_add(ctx, x, h);
        ggml_tensor* f = ln(ctx, h, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()), eps);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(f, "vg_" + dump_tag(p) + "_mlpin");
        }
#endif
        if (mlp_swiglu) {
            // SwiGLUFFNFused: w12 (dim -> 2*hidden), silu(x1)*x2, w3.
            f = lin(ctx, f, w((p + ".mlp.w12.weight").c_str()),
                    w((p + ".mlp.w12.bias").c_str()));  // {2*Hid, T, B}
            const int64_t hid = f->ne[0] / 2;
            ggml_tensor* x1 =
                    ggml_cont(ctx, ggml_view_3d(ctx, f, hid, f->ne[1], f->ne[2],
                                                f->nb[1], f->nb[2], 0));
            ggml_tensor* x2 = ggml_cont(
                    ctx, ggml_view_3d(ctx, f, hid, f->ne[1], f->ne[2], f->nb[1],
                                      f->nb[2], hid * sizeof(float)));
            f = ggml_mul(ctx, silu(ctx, x1), x2);
            f = lin(ctx, f, w((p + ".mlp.w3.weight").c_str()),
                    w((p + ".mlp.w3.bias").c_str()));
        } else {
            f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                    w((p + ".mlp.fc1.bias").c_str()));
            f = ggml_gelu_erf(ctx, f);
            if (gelu_erf_simd()) ggml_set_name(f, kMogeGeluErfName);
            f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                    w((p + ".mlp.fc2.bias").c_str()));
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(f, "vg_" + dump_tag(p) + "_mlpout");
        }
#endif
        if (with_ls) f = ggml_mul(ctx, f, w((p + ".ls2.gamma").c_str()));
        ggml_tensor* out = ggml_add(ctx, h, f);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && is_dump_block(p)) {
            dump_node(out, "vg_" + dump_tag(p) + "_blk");
        }
#endif
        return out;
    }

    // DINOv2 patch embed: conv proj -> [cls | patches] + pos_embed ->
    // insert registers -> 24 blocks (no rope, no qk-norm) -> final norm ->
    // slice patch tokens {C, P, S}.
    ggml_tensor* backbone_vggt(ggml_context* ctx, ggml_tensor* img) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = parity_conv_2d(
                ctx, w("bb.patch_embed.proj.weight"), img, ps, ps, 0, 0, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(ctx, x, C, P, S);
        ggml_tensor* cls =
                ggml_repeat(ctx, w("bb.cls_token"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S));
        ggml_tensor* pc = ggml_concat(ctx, cls, x, 1);  // {C, 1+P, S}
        pc = ggml_add(ctx, pc, in_pos_embed);
        ggml_tensor* regs =
                ggml_repeat(ctx, w("bb.register_tokens"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 4, S));
        ggml_tensor* cls_row = ggml_cont(
                ctx, ggml_view_3d(ctx, pc, C, 1, S, pc->nb[1], pc->nb[2], 0));
        ggml_tensor* pat =
                ggml_cont(ctx, ggml_view_3d(ctx, pc, C, P, S, pc->nb[1],
                                            pc->nb[2], C * sizeof(float)));
        ggml_tensor* tokens =
                ggml_concat(ctx, ggml_concat(ctx, cls_row, regs, 1), pat,
                            1);  // {C, Nbb, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            ggml_set_output(tokens);
            dbg_nodes.push_back(tokens);
            dbg_names.push_back(std::string(MAP_DUMP_DIR()) +
                                "/vg_tokens0.bin");
        }
#endif
        for (int i = 0; i < m->meta.depth; i++) {
            tokens = block_v(ctx, tokens, "bb.blocks." + std::to_string(i), C,
                             false, nullptr, nullptr, Nbb, S, 1e-6f);
        }
        tokens = ln(ctx, tokens, w("bb.norm.weight"), w("bb.norm.bias"), 1e-6f);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            // a cont COPY as an independent output; it must also be reachable
            // from the graph outputs (expanded explicitly in build), since
            // isolated tensors are never computed/allocated by the gallocr
            dbg_all_tok = ggml_cont(ctx, tokens);
            ggml_set_output(dbg_all_tok);
        }
#endif
        return ggml_cont(ctx, ggml_view_3d(ctx, tokens, C, P, S, tokens->nb[1],
                                           tokens->nb[2],
                                           (size_t)Ncr * C * sizeof(float)));
    }

    // Aggregator: same cam/register expansion and alternating frame/global
    // pattern as omega; BOTH attentions carry the formula rope; no
    // register-attention blocks.
    void aggregator_vggt(ggml_context* ctx,
                         ggml_tensor* patches,
                         std::vector<ggml_tensor*>& inter) {
        ggml_tensor* cam = w("agg.cam_token");
        ggml_tensor* reg = w("agg.reg_token");
        const int nreg = m->meta.num_register_tokens;
        auto pick = [&](ggml_tensor* t, int idx) {
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], 1, t->nb[1],
                                t->nb[2], idx * t->nb[2]);
        };
        ggml_tensor* cam_all;
        ggml_tensor* reg_all;
        if (S > 1) {
            cam_all = ggml_concat(
                    ctx, pick(cam, 0),
                    ggml_repeat(ctx, pick(cam, 1),
                                ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1,
                                                   S - 1)),
                    2);
            reg_all = ggml_concat(
                    ctx, pick(reg, 0),
                    ggml_repeat(ctx, pick(reg, 1),
                                ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, nreg,
                                                   S - 1)),
                    2);
        } else {
            cam_all = pick(cam, 0);
            reg_all = pick(reg, 0);
        }
        cam_all = ggml_reshape_3d(ctx, cam_all, C, 1, S);
        reg_all = ggml_reshape_3d(ctx, reg_all, C, nreg, S);
        ggml_tensor* tokens = ggml_concat(
                ctx, ggml_concat(ctx, cam_all, reg_all, 1), patches, 1);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(tokens, "vg_agg_in");
        }
#endif
        auto is_cached = [&](int i) {
            for (int r : m->meta.cached_layer_idx)
                if (r == i) return true;
            return false;
        };
        for (int i = 0; i < m->meta.aa_depth; i++) {
            // NOTE: the official Aggregator defaults qk_norm=True, so BOTH
            // the frame and the global blocks apply q_norm/k_norm.
            ggml_tensor* f =
                    block_v(ctx, tokens, "agg.frame." + std::to_string(i), C,
                            true, in_cos_v, in_sin_v, Nagg, S);
            ggml_tensor* g_in = ggml_reshape_3d(ctx, f, C, Nagg * S, 1);
            tokens = block_v(ctx, g_in, "agg.inter." + std::to_string(i), C,
                             true, in_cos_v, in_sin_v, Nagg * S, 1);
            tokens = ggml_reshape_3d(ctx, tokens, C, Nagg, S);
            if (is_cached(i)) {
                inter.push_back(ggml_concat(ctx, f, tokens, 0));
            }
        }
    }

    // Camera head: 4-step adaLN iterative refinement on the camera token
    // (index 0 of the last cached layer).
    ggml_tensor* camera_head_vggt(ggml_context* ctx, ggml_tensor* last) {
        const int D2 = 2 * C;
        ggml_tensor* pose_tokens = ggml_cont(
                ctx,
                ggml_view_3d(ctx, last, D2, 1, S, last->nb[1], last->nb[2], 0));
        pose_tokens = ggml_reshape_3d(ctx, pose_tokens, D2, S, 1);
        pose_tokens = ln(ctx, pose_tokens, w("cam.token_norm.weight"),
                         w("cam.token_norm.bias"));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(pose_tokens, "vg_cam_in");
        }
#endif
        ggml_tensor* pred = nullptr;
        for (int k = 0; k < 4; k++) {
            ggml_tensor* module_input;
            if (k == 0) {
                ggml_tensor* empty = ggml_repeat(
                        ctx, w("cam.empty_pose_tokens"),
                        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 9, S, 1));
                module_input = lin(ctx, empty, w("cam.embed_pose.weight"),
                                   w("cam.embed_pose.bias"));
            } else {
                module_input = lin(ctx, pred, w("cam.embed_pose.weight"),
                                   w("cam.embed_pose.bias"));
            }
            // poseLN_modulation = Sequential(SiLU, Linear): the modulation
            // input passes through SiLU before the Linear (index 1)
            ggml_tensor* mod3 = lin(ctx, silu(ctx, module_input),
                                    w("cam.poseLN_modulation.1.weight"),
                                    w("cam.poseLN_modulation.1.bias"));
            // chunk(3) on ne[0]: each of shift/scale/gate is {D2, S}
            ggml_tensor* shift =
                    ggml_cont(ctx, ggml_view_3d(ctx, mod3, D2, S, 1,
                                                mod3->nb[1], mod3->nb[2], 0));
            ggml_tensor* scale = ggml_cont(
                    ctx, ggml_view_3d(ctx, mod3, D2, S, 1, mod3->nb[1],
                                      mod3->nb[2], D2 * sizeof(float)));
            ggml_tensor* gate = ggml_cont(
                    ctx, ggml_view_3d(ctx, mod3, D2, S, 1, mod3->nb[1],
                                      mod3->nb[2], 2 * D2 * sizeof(float)));
            // adaln_norm: parameter-free LayerNorm eps 1e-6; modulate:
            // x * (1 + scale) + shift (in_one {1,1,1,1} broadcasts)
            ggml_tensor* nrm = ggml_norm(ctx, pose_tokens, 1e-6f);
            nrm = ggml_add(ctx,
                           ggml_mul(ctx, nrm, ggml_add(ctx, scale, in_one)),
                           shift);
            ggml_tensor* modulated =
                    ggml_add(ctx, ggml_mul(ctx, gate, nrm), pose_tokens);
            ggml_tensor* h = modulated;
            for (int b = 0; b < 4; b++) {
                h = block_v(ctx, h, "cam.trunk." + std::to_string(b), D2, false,
                            nullptr, nullptr, S, 1);
            }
            h = ln(ctx, h, w("cam.trunk_norm.weight"),
                   w("cam.trunk_norm.bias"));
            ggml_tensor* delta = lin(ctx, h, w("cam.pose_branch.fc1.weight"),
                                     w("cam.pose_branch.fc1.bias"));
            delta = ggml_gelu_erf(ctx, delta);
            delta = lin(ctx, delta, w("cam.pose_branch.fc2.weight"),
                        w("cam.pose_branch.fc2.bias"));
            pred = (k == 0) ? delta : ggml_add(ctx, pred, delta);
        }
        // activate: T linear, quat linear, fov relu (VGGT has no +0.01 clamp)
        ggml_tensor* tq =
                ggml_cont(ctx, ggml_view_2d(ctx, pred, 7, S, pred->nb[1], 0));
        ggml_tensor* fov = ggml_cont(
                ctx,
                ggml_view_2d(ctx, pred, 2, S, pred->nb[1], 7 * sizeof(float)));
        return ggml_concat(ctx, tq, ggml_relu(ctx, fov), 0);
    }

    // Classic DPT head (depth: output_dim 2, activation exp; point:
    // output_dim 4, activation inv_log). Returns the raw activated outputs
    // {W, H, (dim-1), S} and {W, H, 1, S} confidence.
    void dpt_vggt(ggml_context* ctx,
                  const std::vector<ggml_tensor*>& inter,
                  const std::string& prefix,
                  int output_dim,
                  ggml_tensor** out_main,
                  ggml_tensor** out_conf) {
        const int D2 = 2 * C;
        ggml_tensor* taps[4];
        for (int i = 0; i < 4; i++) {
            ggml_tensor* x = ggml_cont(
                    ctx, ggml_view_3d(ctx, inter[i], D2, P, S, inter[i]->nb[1],
                                      inter[i]->nb[2],
                                      (size_t)Ncr * D2 * sizeof(float)));
            x = ln(ctx, x, w((prefix + ".norm.weight").c_str()),
                   w((prefix + ".norm.bias").c_str()));
            // tokens are row-major over the (Hp, Wp) grid; the conv input
            // needs ne {Wp, Hp, D2, S} (permute: old axis 0 -> new 2, etc.)
            x = ggml_reshape_4d(ctx, x, D2, Wp, Hp, S);
            x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
            x = conv1x1(ctx, prefix + ".projects." + std::to_string(i), x);
            x = ggml_add(ctx, x, uv_tap[i]);
            const std::string rl =
                    prefix + ".resize_layers." + std::to_string(i);
            if (i == 0) {
                x = ggml_add(ctx,
                             parity_conv_transpose_2d_p0(
                                     ctx, w((rl + ".weight").c_str()), x, 4),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 1) {
                x = ggml_add(ctx,
                             parity_conv_transpose_2d_p0(
                                     ctx, w((rl + ".weight").c_str()), x, 2),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 3) {
                x = parity_conv_2d(ctx, w((rl + ".weight").c_str()), x, 2, 2, 1,
                                   1, 1, 1,
                                   opts.f32_accuracy &&
                                           ggml_common::to_lower(be.name).rfind(
                                                   "vulkan", 0) == 0);
                x = ggml_add(ctx, x,
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            }  // i == 2: Identity
            taps[i] = x;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && prefix == "dp") {
                dump_node(x, "vg_dp_tap" + std::to_string(i));
            }
#endif
        }
        ggml_tensor* rn[4];
        for (int i = 0; i < 4; i++) {
            rn[i] = conv3x3(
                    ctx,
                    prefix + ".scratch.layer" + std::to_string(i + 1) + "_rn",
                    taps[i], false);
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") {
            for (int i = 0; i < 4; i++) {
                dump_node(rn[i], "vg_dp_rn_in" + std::to_string(i + 1));
            }
        }
#endif
        // refinenet chain: 4 (upsampled to tap2 size) -> 3 (tap1) -> 2 (tap0)
        // -> 1 (2x upsample, see below)
        ggml_tensor* o =
                refinenet(ctx, prefix + ".scratch.refinenet4", rn[3], nullptr,
                          rn[2]->ne[0], rn[2]->ne[1],
                          prefix == "dp" ? "vg_dp_ref4" : nullptr, true);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref4");
#endif
        o = refinenet(ctx, prefix + ".scratch.refinenet3", o, rn[2],
                      rn[1]->ne[0], rn[1]->ne[1], nullptr, true);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref3");
#endif
        o = refinenet(ctx, prefix + ".scratch.refinenet2", o, rn[1],
                      rn[0]->ne[0], rn[0]->ne[1], nullptr, true);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref2");
#endif
        // The official head calls refinenet1 WITHOUT a size argument, and
        // FeatureFusionBlock then defaults to scale_factor=2 (bilinear,
        // align_corners=True) — NOT a no-op: the fused map must reach 2x the
        // finest tap grid (296 for 518 input) before the full-res
        // interpolate. (vggt-omega passes size= explicitly, so the shared
        // refinenet() no-ops there — same helper, different call convention.)
        o = refinenet(ctx, prefix + ".scratch.refinenet1", o, rn[0],
                      2 * rn[0]->ne[0], 2 * rn[0]->ne[1], nullptr, true);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && prefix == "dp") dump_node(o, "vg_dp_ref1");
#endif
        o = conv3x3(ctx, prefix + ".scratch.output_conv1", o,
                    true);  // 256->128
        // upsample to the full image resolution and add the pos embed
        o = ggml_interpolate(
                ctx, o, Wp * m->meta.patch_size, Hp * m->meta.patch_size,
                o->ne[2], o->ne[3],
                GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        o = ggml_add(ctx, o, uv_fused);
        o = conv3x3(ctx, prefix + ".scratch.output_conv2.0", o,
                    true);  // 128->32
        o = ggml_relu(ctx, o);
        o = conv1x1(ctx, prefix + ".scratch.output_conv2.2", o);  // 32->dim
        // split channels: main = [0, output_dim-1), conf = last channel.
        // o is {W, H, output_dim, S} (conv layout, channels on ne[2]); the
        // view strides are the DIM-1/2/3 strides, so h steps by o->nb[1],
        // the (size-1) channel dim by o->nb[2], frames by o->nb[3].
        ggml_tensor* main_c = ggml_cont(
                ctx, ggml_view_4d(ctx, o, o->ne[0], o->ne[1], output_dim - 1,
                                  o->ne[3], o->nb[1], o->nb[2], o->nb[3], 0));
        ggml_tensor* conf_c = ggml_cont(
                ctx,
                ggml_view_4d(ctx, o, o->ne[0], o->ne[1], 1, o->ne[3], o->nb[1],
                             o->nb[2], o->nb[3], (output_dim - 1) * o->nb[2]));
        *out_main = main_c;
        *out_conf = conf_c;
    }

    bool build_graph() override {
        prepare_host_inputs_vggt();
        const size_t kNodes = 45000;  // backbone + agg + camera + two DPT heads
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_vggt();
    }

    // Host-side tables: formula rope rows, DINOv2 pos-embed rows, DPT uv
    // embeddings. The pos-embed rows support any resolution via the official
    // interpolate_pos_encoding (antialias bicubic at 518 identity).

    // Pillow-style cubic kernel (A=-0.5). torch's ANTIALIAS bicubic
    // evaluates THIS kernel at distance/scale — not the A=-0.75 Keys kernel
    // used by the non-antialias path (verified against F.interpolate on the
    // real pos-embed to 2e-7, CPU and CUDA consistent).
    static float cubic_w_aa(float t) {
        const float at = std::fabs(t);
        if (at <= 1.0f) return (1.5f * at - 2.5f) * at * at + 1.0f;
        if (at < 2.0f) return ((2.5f - 0.5f * at) * at - 4.0f) * at + 2.0f;
        return 0.0f;
    }

    // Keys cubic kernel (A=-0.75): torch's NON-antialias bicubic (cubic
    // convolution). Fixed 4-tap support regardless of the scale, tap indices
    // clamped (replicate borders), and NO renormalization — verified against
    // F.interpolate(antialias=False) on the real pi3 pos-embed to 2.4e-7 at
    // both down- and up-scaled non-square targets.
    static float cubic_w_nonaa(float t) {
        const float at = std::fabs(t);
        if (at <= 1.0f) return (1.25f * at - 2.25f) * at * at + 1.0f;
        if (at < 2.0f) return ((-0.75f * at + 3.75f) * at - 6.0f) * at + 3.0f;
        return 0.0f;
    }

    // DINOv2 interpolate_pos_encoding (official vision_transformer.py).
    // antialias=true / offset=0 (default): the VGGT aggregator's settings.
    // antialias=false / offset=0.1: the pi3 + mapanything encoder defaults
    // (both DINOv2 copies keep the torch-hub defaults).
    // NOTE: the official code reads "B, nc, w, h = x.shape" on a (B,C,H,W)
    // tensor, so its w/h names are swapped; the net effect is the NATURAL
    // alignment: the (M,M) patch grid is resized to (Hp, Wp) (h axis -> Hp,
    // w axis -> Wp), and row 1 + h*Wp + w is added to patch token (h, w).
    // Verified numerically against the executed model (implied-pos match
    // 0.0) at 392x518.
    bool build_pos_embed_rows(std::vector<float>& pe_rows,
                              bool antialias = true,
                              float offset = 0.0f) {
        const HostTensor& pe = m->tensors.at("bb.pos_embed");
        const int64_t Psrc = pe.ne[1] - 1;  // stored patch rows (1369)
        const int M = (int)std::lround(std::sqrt((double)Psrc));
        if (M * M != Psrc) {
            log_error("pos_embed patch rows %lld are not a square grid",
                      (long long)Psrc);
            return false;
        }
        const size_t nsrc = (size_t)(1 + Psrc) * C;
        std::vector<float> pef(nsrc);
        if (pe.type == GGML_TYPE_F32) {
            std::memcpy(pef.data(), pe.data.data(), nsrc * sizeof(float));
        } else if (pe.type == GGML_TYPE_F16) {
            for (size_t i = 0; i < nsrc; i++) {
                ggml_fp16_t h16;
                std::memcpy(&h16, pe.data.data() + i * 2, 2);
                pef[i] = ggml_fp16_to_fp32(h16);
            }
        } else {
            log_error("unsupported pos_embed type %d", (int)pe.type);
            return false;
        }
        pe_rows.assign((size_t)(1 + P) * C, 0.0f);
        // cls row is carried over unchanged
        std::copy(pef.begin(), pef.begin() + C, pe_rows.begin());
        if (P == Psrc) {
            // identity at the trained square grid (official early return)
            std::copy(pef.begin() + C, pef.end(), pe_rows.begin() + C);
            return true;
        }
        const int Ho = Hp, Wo = Wp;  // h axis -> Hp rows, w axis -> Wp cols
        if (!antialias) {
            // torch non-antialias bicubic with the interpolate_offset
            // kludge: the scale_factor path makes rheight = 1/scales_h =
            // M / (Ho + offset) (the offset only shifts the sampling grid,
            // the output size stays floor(M * scales_h) = Ho); the source
            // index max(src, 0) clamp does NOT apply to cubic (negative
            // indices are floored and the TAP indices are clamped instead,
            // replicate); weights are NOT renormalized.
            const float shy = (float)M / (Ho + offset);
            const float shx = (float)M / (Wo + offset);
            for (int a = 0; a < Ho; a++) {
                const float cy = shy * (a + 0.5f) - 0.5f;
                const int iy = (int)std::floor(cy);
                const float ty = cy - (float)iy;
                const float wy[4] = {
                        cubic_w_nonaa(ty + 1.0f), cubic_w_nonaa(ty),
                        cubic_w_nonaa(1.0f - ty), cubic_w_nonaa(2.0f - ty)};
                for (int b = 0; b < Wo; b++) {
                    const float cx = shx * (b + 0.5f) - 0.5f;
                    const int ix = (int)std::floor(cx);
                    const float tx = cx - (float)ix;
                    const float wx[4] = {
                            cubic_w_nonaa(tx + 1.0f), cubic_w_nonaa(tx),
                            cubic_w_nonaa(1.0f - tx), cubic_w_nonaa(2.0f - tx)};
                    // row 1 + h*Wp + w aligns with patch token (h, w)
                    float* dst = &pe_rows[(size_t)(1 + (a * Wo + b)) * C];
                    for (int i = 0; i < 4; i++) {
                        const float wv = wy[i];
                        if (wv == 0.0f) continue;
                        const int sy = std::min(std::max(iy - 1 + i, 0), M - 1);
                        for (int j = 0; j < 4; j++) {
                            const float wgt = wv * wx[j];
                            if (wgt == 0.0f) continue;
                            const int sx =
                                    std::min(std::max(ix - 1 + j, 0), M - 1);
                            const float* src_row =
                                    &pef[(size_t)(1 + sy * M + sx) * C];
                            for (int c = 0; c < C; c++)
                                dst[c] += wgt * src_row[c];
                        }
                    }
                }
            }
            return true;
        }
        const float sh = (float)M / Ho, sw = (float)M / Wo;
        std::vector<float> wy, wx;
        for (int a = 0; a < Ho; a++) {
            const float cy = sh * (a + 0.5f) - 0.5f;
            const float supy = sh > 1.0f ? 2.0f * sh : 2.0f;
            const int sy0 = std::max(0, (int)std::ceil(cy - supy));
            const int sy1 = std::min(M - 1, (int)std::floor(cy + supy));
            const float invy = sh > 1.0f ? 1.0f / sh : 1.0f;
            wy.assign(sy1 - sy0 + 1, 0.0f);
            for (int sy = sy0; sy <= sy1; sy++)
                wy[sy - sy0] = cubic_w_aa((float)(sy - cy) * invy);
            for (int b = 0; b < Wo; b++) {
                const float cx = sw * (b + 0.5f) - 0.5f;
                const float supx = sw > 1.0f ? 2.0f * sw : 2.0f;
                const int sx0 = std::max(0, (int)std::ceil(cx - supx));
                const int sx1 = std::min(M - 1, (int)std::floor(cx + supx));
                const float invx = sw > 1.0f ? 1.0f / sw : 1.0f;
                wx.assign(sx1 - sx0 + 1, 0.0f);
                for (int sx = sx0; sx <= sx1; sx++)
                    wx[sx - sx0] = cubic_w_aa((float)(sx - cx) * invx);
                float wy_sum = 0.0f, wx_sum = 0.0f;
                for (float v : wy) wy_sum += v;
                for (float v : wx) wx_sum += v;
                const float wsum = wy_sum * wx_sum;  // joint 2D normalization
                // row 1 + h*Wp + w aligns with patch token (h, w)
                float* dst = &pe_rows[(size_t)(1 + (a * Wo + b)) * C];
                for (int sy = sy0; sy <= sy1; sy++) {
                    const float wv = wy[sy - sy0];
                    for (int sx = sx0; sx <= sx1; sx++) {
                        const float w = wv * wx[sx - sx0];
                        if (w == 0.0f) continue;
                        const float* src_row =
                                &pef[(size_t)(1 + sy * M + sx) * C];
                        for (int c = 0; c < C; c++) dst[c] += w * src_row[c];
                    }
                }
                for (int c = 0; c < C; c++) dst[c] /= wsum;
            }
        }
        return true;
    }

    bool prepare_host_inputs_vggt(bool pe_antialias = true,
                                  float pe_offset = 0.0f) {
        build_rope_rows_vggt();
        build_uv_tables_vggt();
        // pos-embed rows: row 0 = cls, rows 1..P = the (Hp, Wp) grid via the
        // official interpolation (identity at 518x518); registers carry no
        // positional embedding and get zero rows in the tensor (they are
        // inserted AFTER the pos-embed add in the graph).
        if (!build_pos_embed_rows(host_pos_embed, pe_antialias, pe_offset))
            return false;
        return true;
    }

    bool build_stage1_vggt() {
        log_info("vggt: creating graph inputs");
        // Static inputs get their OWN backend buffer, not the gallocr compute
        // pool: the pool recycles memory across ops and a stray out-of-range
        // write from a later op clobbered a static table that the NEXT
        // run() would read (measured: in_cos_v drifted 47.8 after one
        // compute). ggml_gallocr skips tensors that already carry a buffer,
        // so pre-allocating them here removes them from the pool.
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        // ---- graph inputs (in_images is the only per-run input) ----
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        const int dh_l = C / nh;
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);
        in_one = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_one);
        for (int i = 0; i < 4; i++) {
            uv_tap[i] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp, Hp,
                                           kTapChV[i], 1);
            ggml_set_input(uv_tap[i]);
        }
        uv_fused =
                ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp * m->meta.patch_size,
                                   Hp * m->meta.patch_size, 128, 1);
        ggml_set_input(uv_fused);

        // ---- backbone (DINOv2) -> patch tokens ----
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        out_patches = backbone_vggt(gctx, img);
        ggml_set_output(out_patches);

        // ---- aggregator + camera/depth/point heads in ONE graph ----
        std::vector<ggml_tensor*> inter;
        aggregator_vggt(gctx, out_patches, inter);
        if (inter.size() != 4) {
            log_error("expected 4 cached layers, got %zu", inter.size());
            return false;
        }
        for (int i = 0; i < 4; i++) {
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            ggml_set_output(inter[i]);
            if (MAP_DUMP_ACTIVE()) {
                dump_node(inter[i],
                          "vg_inter" +
                                  std::to_string(m->meta.cached_layer_idx[i]));
            }
#endif
            inter_nodes.push_back(inter[i]);
        }
        out_last = inter.back();
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        ggml_set_output(out_last);
#endif
        out_pose = camera_head_vggt(gctx, inter[3]);
        ggml_tensor *pts = nullptr, *ptsc = nullptr;
        dpt_vggt(gctx, inter, "dp", 2, &out_depth, &out_depthc);
        dpt_vggt(gctx, inter, "pt", 4, &pts, &ptsc);
        // activations: depth = exp(raw), conf = 1 + exp(raw); points =
        // sign(y)*(expm1(|y|)), conf = 1 + exp(raw)
        out_depth = ggml_exp(gctx, out_depth);
        out_depthc = ggml_add(gctx, ggml_exp(gctx, out_depthc), in_one);
        out_pts = ggml_mul(gctx, ggml_sgn(gctx, pts),
                           ggml_expm1(gctx, ggml_abs(gctx, pts)));
        out_ptsc = ggml_add(gctx, ggml_exp(gctx, ptsc), in_one);
        ggml_set_output(out_pose);
        ggml_set_output(out_depth);
        ggml_set_output(out_depthc);
        ggml_set_output(out_pts);
        ggml_set_output(out_ptsc);

        const size_t kNodesV = 45000;  // matches the build_graph() budget
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_all_tok) ggml_build_forward_expand(graph, dbg_all_tok);
#endif
        ggml_build_forward_expand(graph, out_patches);
        for (int i = 0; i < 4; i++)
            ggml_build_forward_expand(graph, inter_nodes[i]);
        ggml_build_forward_expand(graph, out_last);
        ggml_build_forward_expand(graph, out_pose);
        ggml_build_forward_expand(graph, out_depth);
        ggml_build_forward_expand(graph, out_depthc);
        ggml_build_forward_expand(graph, out_pts);
        ggml_build_forward_expand(graph, out_ptsc);
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("vggt")) return false;
        log_info("vggt: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        const float one = 1.0f;
        ggml_backend_tensor_set(in_one, &one, 0, sizeof(float));
        for (int i = 0; i < 4; i++) {
            ggml_backend_tensor_set(uv_tap[i], host_uv_tap[i].data(), 0,
                                    host_uv_tap[i].size() * sizeof(float));
        }
        ggml_backend_tensor_set(uv_fused, host_uv_fused.data(), 0,
                                host_uv_fused.size() * sizeof(float));
        log_info("graph built: %d nodes (vggt: backbone+aggregator+3 heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        const auto t0 = now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        if (!be.compute(graph, "forward")) return false;
        const auto t2 = now();
        out.timing_ms["inference_total"] = ms_between(t0, t2);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
        for (size_t i = 0; i < dbg_nodes_late.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes_late[i]));
            ggml_backend_tensor_get(dbg_nodes_late[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names_late[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
        if (dbg_all_tok) {
            std::vector<float> tmp(ggml_nelements(dbg_all_tok));
            ggml_backend_tensor_get(dbg_all_tok, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    (std::string(MAP_DUMP_DIR()) + "/vg_all_tokens.bin")
                            .c_str(),
                    "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
#endif
        out.pose_enc.resize((size_t)9 * S);
        ggml_backend_tensor_get(out_pose, out.pose_enc.data(), 0,
                                (size_t)9 * S * sizeof(float));
        auto fetch_perm = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            // dense outputs live at the PATCH-ALIGNED resolution
            // (Hp*ps, Wp*ps), not the input resolution
            const int Ho = Hp * m->meta.patch_size;
            const int Wo = Wp * m->meta.patch_size;
            out.out_h = Ho;
            out.out_w = Wo;
            std::vector<float> tmp((size_t)Wo * Ho * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            dst.resize((size_t)S * Ho * Wo * ch);
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < Ho; h++) {
                    for (int w = 0; w < Wo; w++) {
                        const size_t src = (size_t)w + (size_t)Wo * h +
                                           (size_t)Wo * Ho * ch * s;
                        for (int c = 0; c < ch; c++) {
                            dst[(((size_t)s * Ho + h) * Wo + w) * ch + c] =
                                    tmp[src + (size_t)Wo * Ho * c];
                        }
                    }
                }
            }
        };
        fetch_perm(out_depth, 1, out.depth);
        fetch_perm(out_depthc, 1, out.depth_conf);
        fetch_perm(out_pts, 3, out.world_points);
        fetch_perm(out_ptsc, 1, out.world_points_conf);
        return true;
    }
};

// -----------------------------------------------------------------
// The Pi3 builder (yyfz233/Pi3, general.architecture="pi3").
// Reuses the VGGT builder's DINOv2 encoder path (backbone_vggt: identical
// architecture — cls + 4 registers + patches, no rope, no qk-norm, eps
// 1e-6, LayerScale) and its rope machinery (rope100, (y+1, x+1) patches,
// 0 for specials). Differences, grounded in the official sources:
//   * no camera token: 5 register tokens are prepended at the DECODER
//     entry (dec.reg_token); the 36 decoder blocks alternate per-frame
//     (even) and global (odd) attention, all with qk-norm + LayerScale;
//   * three parallel TransformerDecoder heads (project + 5 blocks, no
//     qk-norm, no LayerScale) reading the concat of the LAST TWO decoder
//     outputs: local points (LinearPts3d: linear + pixel-shuffle 14,
//     z = exp(z), local = [xy*z, z]), conf (raw logits; sigmoid gives
//     probabilities), camera (fc_t/fc_rot; the host does the marepo-style
//     SVD orthogonalization and the global-point unprojection);
//   * ImageNet mean/std normalization (buffers, applied first).
static void pi3_svd_pose(const float* raw12, float* pose16) {
    // marepo svd_orthogonalize: rows of the 3x3 are L2-normalized,
    // transposed, SVD'd; R = V diag(1, 1, det(V U^T)) U^T.
    // The SVD uses one-sided (Hestenes) Jacobi on the columns of A = m_t:
    // numerically robust and matches torch.svd to fp precision.
    double a[3][3];  // A = m_t: a[r][c], rows r = 0..2
    for (int i = 0; i < 3; i++) {
        double n = 0.0;
        for (int j = 0; j < 3; j++)
            n += (double)raw12[3 + i * 3 + j] * raw12[3 + i * 3 + j];
        n = std::sqrt(n);
        for (int j = 0; j < 3; j++) a[j][i] = raw12[3 + i * 3 + j] / n;
    }
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 3; p++) {
            for (int q = p + 1; q < 3; q++) {
                const double ap = a[0][p] * a[0][p] + a[1][p] * a[1][p] +
                                  a[2][p] * a[2][p];
                const double aq = a[0][q] * a[0][q] + a[1][q] * a[1][q] +
                                  a[2][q] * a[2][q];
                const double alpha = a[0][p] * a[0][q] + a[1][p] * a[1][q] +
                                     a[2][p] * a[2][q];
                if (ap == 0.0 || aq == 0.0) continue;
                off = std::max(off, std::fabs(alpha) / std::sqrt(ap * aq));
                if (std::fabs(alpha) <= 1e-15 * std::sqrt(ap * aq)) continue;
                const double zeta = (aq - ap) / (2.0 * alpha);
                const double t =
                        (zeta >= 0 ? 1.0 : -1.0) /
                        (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = c * t;
                for (int i = 0; i < 3; i++) {
                    const double acp = a[i][p], acq = a[i][q];
                    a[i][p] = c * acp - sn * acq;
                    a[i][q] = sn * acp + c * acq;
                    const double vp = v[i][p], vq = v[i][q];
                    v[i][p] = c * vp - sn * vq;
                    v[i][q] = sn * vp + c * vq;
                }
            }
        }
        if (off < 1e-14) break;
    }
    // sigma = column norms of a; sort descending (v columns follow)
    double sig[3];
    for (int j = 0; j < 3; j++)
        sig[j] = std::sqrt(a[0][j] * a[0][j] + a[1][j] * a[1][j] +
                           a[2][j] * a[2][j]);
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            if (sig[j] > sig[i]) {
                std::swap(sig[i], sig[j]);
                for (int k = 0; k < 3; k++) std::swap(a[k][i], a[k][j]);
                for (int k = 0; k < 3; k++) std::swap(v[k][i], v[k][j]);
            }
    // U = (A V) Sigma^-1: after the sweeps the rotated a already IS A*V,
    // so u is just the normalized columns of a (no extra V factor).
    double u[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) u[i][j] = a[i][j] / std::max(sig[j], 1e-30);
    // M = V U^T; det via cofactors
    auto mm = [&](int i, int j) {
        double s2 = 0.0;
        for (int k = 0; k < 3; k++) s2 += v[k][i] * u[j][k];
        return s2;
    };
    const double det = mm(0, 0) * (mm(1, 1) * mm(2, 2) - mm(1, 2) * mm(2, 1)) -
                       mm(0, 1) * (mm(1, 0) * mm(2, 2) - mm(1, 2) * mm(2, 0)) +
                       mm(0, 2) * (mm(1, 0) * mm(2, 1) - mm(1, 1) * mm(2, 0));
    // R = V' U^T with the det-corrected last column of V:
    // R[i][j] = sum_k V'[i][k] * U[j][k]
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s2 = 0.0;
            for (int k = 0; k < 3; k++) {
                const double vik = v[i][k] * (k == 2 ? det : 1.0);
                s2 += vik * u[j][k];
            }
            pose16[i * 4 + j] = (float)s2;
        }
    pose16[0 * 4 + 3] = raw12[0];
    pose16[1 * 4 + 3] = raw12[1];
    pose16[2 * 4 + 3] = raw12[2];
    pose16[3 * 4 + 0] = pose16[3 * 4 + 1] = pose16[3 * 4 + 2] = 0.0f;
    pose16[3 * 4 + 3] = 1.0f;
}

// -----------------------------------------------------------------
// The Pi3 builder (yyfz233/Pi3, general.architecture="pi3").
// Reuses the VGGT builder's DINOv2 encoder path (backbone_vggt: identical
// architecture — cls + 4 registers + patches, no rope, no qk-norm, eps
// 1e-6, LayerScale) and its rope machinery (rope100, (y+1, x+1) patches,
// 0 for specials). Differences, grounded in the official sources:
//   * no camera token: 5 register tokens are prepended at the DECODER
//     entry (dec.reg_token); the 36 decoder blocks alternate per-frame
//     (even) and global (odd) attention, all with qk-norm + LayerScale;
//   * three parallel TransformerDecoder heads (project + 5 blocks, no
//     qk-norm, no LayerScale) reading the concat of the LAST TWO decoder
//     outputs: local points (LinearPts3d: linear + pixel-shuffle 14,
//     z = exp(z), local = [xy*z, z]), conf (raw logits; sigmoid gives
//     probabilities), camera (fc_t/fc_rot; the host does the marepo-style
//     SVD orthogonalization and the global-point unprojection);
//   * ImageNet mean/std normalization (buffers, applied first).
static void pi3_svd_pose(const float* raw12, float* pose16);
struct VGGTRuntime::Pi3Impl : VGGTRuntime::VGGTImpl {
    ggml_tensor* out_local = nullptr;     // {W, H, 3, S} local point map
    ggml_tensor* out_confp = nullptr;     // {W, H, 1, S} raw conf logits
    ggml_tensor* out_pose_raw = nullptr;  // {12, 1, S} fc_t | fc_rot

    // TransformerDecoder: Linear project + head_depth BlockRope + Linear out.
    // Per-frame layout ({D, N, S}, T = N, B = S).
    ggml_tensor* transformer_decoder(ggml_context* ctx,
                                     ggml_tensor* x,
                                     const std::string& p,
                                     int out_dim) const {
        x = lin(ctx, x, w((p + ".projects.weight").c_str()),
                w((p + ".projects.bias").c_str()));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_" + p + "_proj");
#endif
        for (int i = 0; i < m->meta.head_depth; i++) {
            x = block_v(ctx, x, p + ".blocks." + std::to_string(i),
                        m->meta.embed_dim, false, in_cos_v, in_sin_v, Nagg, S,
                        kEpsLN, false);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && p == "pdec" && i == 0)
                dump_node(x, "vg_pdec_blk0");
            if (MAP_DUMP_ACTIVE() && p == "pdec" && i == 4)
                dump_node(x, "vg_pdec_blk4");
#endif
        }
        return lin(ctx, x, w((p + ".linear_out.weight").c_str()),
                   w((p + ".linear_out.bias").c_str()));
    }

    // LinearPts3d: slice the patch tokens (skip the 5 registers), linear
    // proj, pixel-shuffle 14. x {D, N, S} -> {W, H, output_dim, S}.
    ggml_tensor* linear_pts3d(ggml_context* ctx,
                              ggml_tensor* x,
                              const std::string& p,
                              int output_dim) const {
        const int D = m->meta.embed_dim;
        // slice the 5 DECODER register tokens (Ncr = 1 + encoder regs = 5,
        // which equals the decoder register count for this architecture)
        x = ggml_cont(gctx, ggml_view_3d(gctx, x, D, P, S, x->nb[1], x->nb[2],
                                         (size_t)Ncr * D * sizeof(float)));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && output_dim == 3) dump_node(x, "vg_pts3d_view");
#endif
        x = lin(ctx, x, w((p + ".proj.weight").c_str()),
                w((p + ".proj.bias").c_str()));  // {od*196, P, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && output_dim == 3) dump_node(x, "vg_pts3d_lin");
#endif
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));  // {P, od*196, S}
        // p = h*Wp + w is the fastest axis, so the reshape splits it as
        // (w, h) — matching torch's view(B, od*196, Hp, Wp) before the
        // shuffle (channel slowest per pixel).
        x = ggml_reshape_4d(ctx, x, Wp, Hp, output_dim * 196, S);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && output_dim == 3)
            dump_node(x, "vg_pts3d_reshaped");
#endif
        // pixel_shuffle handles a single output channel (c2 == r*r); split
        // the od output channels and shuffle each independently. x is
        // {Wp, Hp, od*196, S}, so the {Wp, Hp, 196, S} view takes the
        // (nb1, nb2, nb3) stride slots from x's nb[1..3] (ne[0] strides are
        // always 4B and ne[2] steps one pixel-block).
        ggml_tensor* out = nullptr;
        for (int ch = 0; ch < output_dim; ch++) {
            ggml_tensor* g =
                    ggml_view_4d(ctx, x, Wp, Hp, 196, S, x->nb[1], x->nb[2],
                                 x->nb[3], ch * 196 * x->nb[2]);
            g = pixel_shuffle(ctx, ggml_cont(ctx, g), 14);  // {W, H, 1, S}
            out = (ch == 0) ? g : ggml_concat(ctx, out, g, 2);
        }
        return out;  // {W, H, od, S}
    }

    // CameraHead: 2 ResConvBlocks (linear relu x3 + skip), spatial average
    // pool, 2-layer MLP, then the raw fc_t (3) | fc_rot (9) stack. The
    // official call site slices the register tokens off BEFORE the head, so
    // the average pool covers the patch grid only.
    ggml_tensor* camera_head_pi3(ggml_context* ctx, ggml_tensor* x) {
        x = ggml_cont(gctx,
                      ggml_view_3d(gctx, x, x->ne[0], P, S, x->nb[1], x->nb[2],
                                   (size_t)Ncr * x->ne[0] * sizeof(float)));
        for (int i = 0; i < 2; i++) {
            const std::string p =
                    "mhead.res_conv." + std::to_string(i) + ".res_conv";
            ggml_tensor* res = x;
            ggml_tensor* a =
                    ggml_relu(ctx, lin(ctx, x, w((p + "1.weight").c_str()),
                                       w((p + "1.bias").c_str())));
            a = ggml_relu(ctx, lin(ctx, a, w((p + "2.weight").c_str()),
                                   w((p + "2.bias").c_str())));
            a = ggml_relu(ctx, lin(ctx, a, w((p + "3.weight").c_str()),
                                   w((p + "3.bias").c_str())));
            x = ggml_add(ctx, res, a);
        }
        // AdaptiveAvgPool2d(1) over the (Hp, Wp) grid. {512, N, S} already
        // has n = h*Wp + w as the fastest axis, so the reshape splits it
        // as (w, h); the pool needs (w, h) on ne0/ne1 -> permute.
        x = ggml_reshape_4d(ctx, x, 512, Wp, Hp, S);
        // ggml permute axes = DESTINATION positions: old0 (512) -> ne2,
        // old1 (Wp) -> ne0, old2 (Hp) -> ne1
        x = ggml_cont(ctx,
                      ggml_permute(ctx, x, 2, 0, 1, 3));  // {Wp, Hp, 512, S}
        x = ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, Wp, Hp, Wp, Hp, 0.0f, 0.0f);
        x = ggml_reshape_3d(ctx, x, 512, 1, S);
        x = ggml_relu(ctx, lin(ctx, x, w("mhead.more_mlps.0.weight"),
                               w("mhead.more_mlps.0.bias")));
        x = ggml_relu(ctx, lin(ctx, x, w("mhead.more_mlps.2.weight"),
                               w("mhead.more_mlps.2.bias")));
        ggml_tensor* t = lin(ctx, x, w("mhead.fc_t.weight"),
                             w("mhead.fc_t.bias"));  // {3, 1, S}
        ggml_tensor* r = lin(ctx, x, w("mhead.fc_rot.weight"),
                             w("mhead.fc_rot.bias"));  // {9, 1, S}
        return ggml_concat(ctx, t, r, 0);              // {12, 1, S}
    }

    bool build_graph() override {
        // rope rows (y+1, x+1) reused verbatim; pi3's DINOv2 keeps the
        // torch-hub interpolation defaults (antialias=false, offset=0.1)
        prepare_host_inputs_vggt(false, 0.1f);
        const size_t kNodes = 60000;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_pi3();
    }

    bool build_stage1_pi3() {
        log_info("pi3: creating graph inputs");
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        const int dh_l = C / nh;
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);
        // (no in_one: pi3's conf head outputs raw logits, nothing adds 1)

        // ---- encoder (DINOv2, reused from the VGGT builder) ----
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        out_patches = backbone_vggt(gctx, img);  // {C, P, S}
        ggml_set_output(out_patches);

        // ---- decoder entry: [reg(5) | patches] ----
        ggml_tensor* reg = w("dec.reg_token");  // {C, 5, 1, 1}
        ggml_tensor* reg_all = ggml_repeat(
                gctx,
                ggml_view_3d(gctx, reg, C, 5, 1, reg->nb[1], reg->nb[2], 0),
                ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, 5, S));
        ggml_tensor* tokens = ggml_concat(gctx, reg_all, out_patches, 1);

        // ---- 36 alternating blocks (even per-frame, odd global) ----
        ggml_tensor* h_penult = nullptr;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            ggml_tensor* x;
            int T, B;
            if (i % 2 == 0) {
                x = tokens;
                T = Nagg;
                B = S;
            } else {
                x = ggml_reshape_3d(gctx, tokens, C, Nagg * S, 1);
                T = Nagg * S;
                B = 1;
            }
            x = block_v(gctx, x, "dec." + std::to_string(i), C, true, in_cos_v,
                        in_sin_v, T, B);
            if (i % 2 == 1) x = ggml_reshape_3d(gctx, x, C, Nagg, S);
            tokens = x;
            if (i == m->meta.aa_depth - 2) h_penult = tokens;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i <= 4)
                dump_node(tokens, ("vg_dec" + std::to_string(i)).c_str());
#endif
        }
        ggml_tensor* hidden2 = ggml_concat(gctx, h_penult, tokens, 0);
        ggml_set_output(hidden2);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(hidden2, "vg_hidden2");
#endif

        // ---- three parallel heads ----
        ggml_tensor* pt = transformer_decoder(gctx, hidden2, "pdec", 1024);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(pt, "vg_pdec_out");
            dump_node(pt, "vg_pdec_out2");
        }
#endif
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(pt, "vg_pdec_out");
            dump_node(pt, "vg_pdec_out2");
        }
#endif
        ggml_tensor* local_raw = linear_pts3d(gctx, pt, "phead", 3);
        // z = exp(z); local_points = [x*z, y*z, z]. local_raw is
        // {W, H, 3, S}; the {W, H, 1, S} channel views take their stride
        // slots from nb[1..3] (nb[0] is the 4B inner stride).
        ggml_tensor* zc = ggml_cont(
                gctx, ggml_view_4d(gctx, local_raw, local_raw->ne[0],
                                   local_raw->ne[1], 1, S, local_raw->nb[1],
                                   local_raw->nb[2], local_raw->nb[3],
                                   2 * local_raw->nb[2]));
        zc = ggml_exp(gctx, zc);
        ggml_tensor* xc = ggml_cont(
                gctx, ggml_view_4d(gctx, local_raw, local_raw->ne[0],
                                   local_raw->ne[1], 1, S, local_raw->nb[1],
                                   local_raw->nb[2], local_raw->nb[3], 0));
        ggml_tensor* yc = ggml_cont(
                gctx, ggml_view_4d(gctx, local_raw, local_raw->ne[0],
                                   local_raw->ne[1], 1, S, local_raw->nb[1],
                                   local_raw->nb[2], local_raw->nb[3],
                                   local_raw->nb[2]));
        out_local = ggml_concat(gctx,
                                ggml_concat(gctx, ggml_mul(gctx, xc, zc),
                                            ggml_mul(gctx, yc, zc), 2),
                                zc, 2);  // {W, H, 3, S}

        ggml_tensor* cf = transformer_decoder(gctx, hidden2, "cdec", 1024);
        out_confp = linear_pts3d(gctx, cf, "chead", 1);  // {W, H, 1, S}

        ggml_tensor* cm = transformer_decoder(gctx, hidden2, "mdec", 512);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(cm, "pi3x_mdec_out");
#endif
        out_pose_raw = camera_head_pi3(gctx, cm);  // {12, 1, S}

        ggml_set_output(out_local);
        ggml_set_output(out_confp);
        ggml_set_output(out_pose_raw);

        const size_t kNodesV = 60000;
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
        ggml_build_forward_expand(graph, out_patches);
        ggml_build_forward_expand(graph, hidden2);
        ggml_build_forward_expand(graph, out_local);
        ggml_build_forward_expand(graph, out_confp);
        ggml_build_forward_expand(graph, out_pose_raw);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // keep the parity-dump tensors alive: without an expand the gallocr
        // treats them as reusable intermediates and the dumps read garbage
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("pi3")) return false;
        log_info("pi3: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        log_info("graph built: %d nodes (pi3: encoder+decoder+3 heads)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        const auto t0 = now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        if (!be.compute(graph, "forward")) return false;
        const auto t2 = now();
        out.timing_ms["inference_total"] = ms_between(t0, t2);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
#endif
        // dense outputs are patch-aligned (Wp*14, Hp*14)
        const int Wo = Wp * m->meta.patch_size;
        const int Ho = Hp * m->meta.patch_size;
        out.out_h = Ho;
        out.out_w = Wo;
        auto fetch_perm = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)Wo * Ho * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            dst.resize((size_t)S * Ho * Wo * ch);
            for (int s = 0; s < S; s++) {
                for (int h = 0; h < Ho; h++) {
                    for (int w = 0; w < Wo; w++) {
                        const size_t src = (size_t)w + (size_t)Wo * h +
                                           (size_t)Wo * Ho * ch * s;
                        for (int c = 0; c < ch; c++) {
                            dst[(((size_t)s * Ho + h) * Wo + w) * ch + c] =
                                    tmp[src + (size_t)Wo * Ho * c];
                        }
                    }
                }
            }
        };
        fetch_perm(out_local, 3, out.local_points);
        fetch_perm(out_confp, 1, out.conf);

        // pi3 has no dedicated depth head: the C API contract (result_depth,
        // aicore/multi_view_recon_capi.h) defines the dense depth as the
        // camera-frame z of the local pointmap. Synthesize it so every
        // architecture surfaces the same typed output shape.
        out.depth.resize((size_t)S * Ho * Wo);
        for (size_t i = 0; i < out.depth.size(); ++i)
            out.depth[i] = out.local_points[3 * i + 2];

        // raw camera params -> host SVD orthogonalization + 4x4 poses
        out.pose_raw.resize((size_t)12 * S);
        ggml_backend_tensor_get(out_pose_raw, out.pose_raw.data(), 0,
                                (size_t)12 * S * sizeof(float));
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            float pose16[16];
            pi3_svd_pose(&out.pose_raw[(size_t)12 * s], pose16);
            for (int i = 0; i < 16; i++)
                out.camera_poses[(size_t)16 * s + i] = pose16[i];
        }
        // global points: camera_poses @ homogenize(local_points)
        out.world_points.assign((size_t)S * Ho * Wo * 3, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int h = 0; h < Ho; h++) {
                for (int w = 0; w < Wo; w++) {
                    const size_t o = (((size_t)s * Ho + h) * Wo + w) * 3;
                    const float x = out.local_points[o];
                    const float y = out.local_points[o + 1];
                    const float z = out.local_points[o + 2];
                    for (int r = 0; r < 3; r++) {
                        out.world_points[o + r] =
                                R[r * 4 + 0] * x + R[r * 4 + 1] * y +
                                R[r * 4 + 2] * z + R[r * 4 + 3];
                    }
                }
            }
        }
        return true;
    }
};

static RegisterBuilder g_reg_pi3("pi3", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Pi3Impl());
});

// -----------------------------------------------------------------
// The MapAnything builder (facebook/map-anything,
// general.architecture="mapanything"). Grounded in the official sources:
//   * encoder: DINOv2 ViT-G/14 (1536, 24 heads), FIRST 24 blocks, swiglu
//     FFN, LayerScale 1e-5, LN eps 1e-6, NO final norm (the model sets
//     norm_returned_features=false -> norm=Identity), registers=None ->
//     the CLS token (1 per view) becomes the per-view additional token;
//   * AAT: 16 SelfAttentionBlocks (swiglu, ls 1e-5, qk_norm=False, NO
//     rope), EVEN = global attention over [view-major tokens | scale
//     token], ODD = frame attention with the scale token REMOVED (it only
//     participates in global); reference view (idx 0) tokens (incl. cls)
//     get is_view_pe row 0 added (a deterministic sin/cos buffer);
//   * IFR at blocks 7/11 (post-block, through the final LN) + final LN:
//     DPT consumes [enc_final, IFR0, IFR1, final]; pose head consumes
//     final; scale head consumes the final scale-token feature;
//   * DPT: dust3r-style input_process (1x1 conv + ConvTranspose 4x/2x +
//     stride-2 conv + 3x3 rn), refinenet chain with a FIXED 2x bilinear
//     (align_corners) after every stage, regressor conv3x3 -> bilinear
//     resize to (W,H) -> conv3x3+relu+conv1x1 -> 6 channels
//     [raydirs(3) | depth(1) | conf(1) | mask(1)];
//   * activations: raydirs / ||v||.clip(1e-8) (unit sphere), depth = exp,
//     conf = 1 + exp (vmin=1), mask = sigmoid; pose head: proj 1x1 -> 2
//     ResConvBlocks (1x1, residual base = input) -> spatial avgpool ->
//     more_mlps -> fc_t(3) + fc_rot(4 quaternion, L2-normalized on host);
//     scale head: MLPHead(1536->196->196->196->1) -> exp (host).
struct VGGTRuntime::MultiViewReconImpl final : VGGTRuntime::VGGTImpl {
    int Nv = 0;  // tokens per view = P + 1 (the cls register)

    ggml_tensor* out_rays = nullptr;  // {W, H, 3, S} raw (unit-sphere on host)
    ggml_tensor* out_dense =
            nullptr;  // {W, H, 3, S} [depth_log, conf_log, mask_log]
    ggml_tensor* out_pose_raw = nullptr;   // {7, 1, S} t(3) | quat(4)
    ggml_tensor* out_scale_raw = nullptr;  // {1, 1, 1}

    // DINOv2 encoder: [cls | patches] + pos_embed -> 24 swiglu blocks ->
    // (no final norm). Returns the full {C, 1+P, S} sequence.
    ggml_tensor* backbone_ma(ggml_context* ctx, ggml_tensor* img) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = parity_conv_2d(
                ctx, w("bb.patch_embed.proj.weight"), img, ps, ps, 0, 0, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(ctx, x, C, P, S);
        ggml_tensor* cls =
                ggml_repeat(ctx, w("bb.cls_token"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S));
        ggml_tensor* pc = ggml_concat(ctx, cls, x, 1);  // {C, 1+P, S}
        pc = ggml_add(ctx, pc, in_pos_embed);
        const int Tbb = 1 + P;  // no encoder registers (unlike vggt's Nbb)
        for (int i = 0; i < m->meta.depth; i++) {
            pc = block_v(ctx, pc, "bb.blocks." + std::to_string(i), C, false,
                         nullptr, nullptr, Tbb, S, 1e-6f, true, true);
        }
        return pc;  // {C, 1+P, S} — cls row 0, patches rows 1..P
    }

    // DPT input_process chain for one hook (torch key indices differ per
    // branch: 0=[conv1x1,convT4,rn3x3] 1=[conv1x1,convT2,rn3x3]
    // 2=[conv1x1,rn3x3] 3=[conv1x1,conv_s2,rn3x3]).
    ggml_tensor* dpt_input_process(ggml_context* ctx,
                                   int branch,
                                   ggml_tensor* x) const {
        const std::string p =
                "dp.input_process." + std::to_string(branch) + ".";
        if (branch == 0 || branch == 1) {
            x = conv1x1(ctx, p + "0.0", x);
            x = ggml_add(ctx,
                         parity_conv_transpose_2d_p0(
                                 ctx, w((p + "0.1.weight").c_str()), x,
                                 branch == 0 ? 4 : 2),
                         bias4(ctx, w((p + "0.1.bias").c_str()), x->ne[2]));
        } else if (branch == 2) {
            // act_3 is a single-element Sequential -> key 2.0.0
            x = conv1x1(ctx, p + "0.0", x);
        } else {
            // act_4 = Sequential(Conv2d, Conv2d) -> keys 3.0.0 / 3.0.1
            x = conv1x1(ctx, p + "0.0", x);
            x = parity_conv_2d(
                    ctx, w((p + "0.1.weight").c_str()), x, 2, 2, 1, 1, 1, 1,
                    opts.f32_accuracy && ggml_common::to_lower(be.name).rfind(
                                                 "vulkan", 0) == 0);
            x = ggml_add(ctx, x,
                         bias4(ctx, w((p + "0.1.bias").c_str()), x->ne[2]));
        }
        // layer_rn: 3x3 conv, no bias (rn is always the LAST index:
        // 0.1 / 1.1 / 2.1 / 3.1)
        return conv3x3(ctx, p + "1", x, false);
    }

    // tokens {C, P, S} (token-major, p = w + Wp*h) -> conv grid
    // {Wp, Hp, C, S}.
    ggml_tensor* tokens_to_grid(ggml_context* ctx, ggml_tensor* x) const {
        ggml_tensor* g = ggml_reshape_4d(ctx, x, C, Wp, Hp, S);
        return ggml_cont(ctx, ggml_permute(ctx, g, 2, 0, 1, 3));
    }

    bool build_graph() override {
        // pos-embed rows only (no rope, no uv tables); mapanything's DINOv2
        // keeps the torch-hub interpolation defaults (antialias=false,
        // offset=0.1)
        if (!build_pos_embed_rows(host_pos_embed, false, 0.1f)) return false;
        Nv = Ncr + P;       // P + 1 tokens per view (cls register)
        Nagg = S * Nv + 1;  // + the global scale token
        const size_t kNodes = 120000;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_mapanything();
    }

    bool build_stage1_mapanything() {
        log_info("mapanything: creating graph inputs");
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);

        // ---- encoder (DINOv2 ViT-G, first 24 blocks, no final norm) ----
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        ggml_tensor* enc = backbone_ma(gctx, img);  // {C, 1+P, S}
        ggml_set_output(enc);

        // ---- AAT input assembly (view-major) ----
        // per-view [patch | cls] {C, P+1, S}; torch concatenates the
        // per-view register AFTER the flattened spatial tokens.
        ggml_tensor* cls_row = ggml_cont(
                gctx,
                ggml_view_3d(gctx, enc, C, 1, S, enc->nb[1], enc->nb[2], 0));
        ggml_tensor* pat =
                ggml_cont(gctx, ggml_view_3d(gctx, enc, C, P, S, enc->nb[1],
                                             enc->nb[2], C * sizeof(float)));
        // The official forward runs fusion_norm_layer on the encoder features
        // UNCONDITIONALLY (channel-last LN over C), even with images_only
        // inputs and before the cls registers are attached.  pat is {C,P,S}
        // with C on ne0, so ggml_norm normalises exactly that axis.
        pat = ln(gctx, pat, w("fusion_norm_layer.weight"),
                 w("fusion_norm_layer.bias"), 1e-6f);
        ggml_tensor* per_view =
                ggml_concat(gctx, pat, cls_row, 1);  // {C,P+1,S}
        // view-major flatten: {C, S*(P+1), 1} (ne2 is the slow axis)
        ggml_tensor* tokens = ggml_reshape_3d(gctx, per_view, C, S * Nv, 1);
        // reference-view PE: add is_view_pos_table row 0 (the buffer holds
        // only the reference row, torch (1, C) -> ggml ne {C, 1})
        ggml_tensor* ref_seg =
                ggml_cont(gctx, ggml_view_3d(gctx, tokens, C, Nv, 1,
                                             tokens->nb[1], tokens->nb[2], 0));
        ref_seg = ggml_add(gctx, ref_seg,
                           ggml_reshape_3d(gctx, w("is_view_pos_table"), C, 1,
                                           1));  // broadcast over Nv
        ggml_tensor* nonref_seg =
                ggml_cont(gctx, ggml_view_3d(gctx, tokens, C, (S - 1) * Nv, 1,
                                             tokens->nb[1], tokens->nb[2],
                                             (size_t)Nv * C * sizeof(float)));
        ggml_tensor* scale_tok =
                ggml_reshape_3d(gctx, w("is_scale_token"), C, 1, 1);
        tokens = ggml_concat(gctx, ggml_concat(gctx, ref_seg, nonref_seg, 1),
                             scale_tok, 1);  // {C, Nagg, 1}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(tokens, "vg_ma_assembled");
#endif
        // NOTE: AAT block order is the REVERSE of vggt: even = global.
        ggml_tensor* h_penult0 = nullptr;
        ggml_tensor* h_penult1 = nullptr;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            if (i % 2 == 0) {
                tokens = block_v(gctx, tokens, "is." + std::to_string(i), C,
                                 false, nullptr, nullptr, Nagg, 1, 1e-6f, true,
                                 true);
            } else {
                ggml_tensor* scale_now = ggml_view_3d(
                        gctx, tokens, C, 1, 1, tokens->nb[1], tokens->nb[2],
                        (size_t)S * Nv * C * sizeof(float));
                ggml_tensor* f =
                        ggml_view_3d(gctx, tokens, C, S * Nv, 1, tokens->nb[1],
                                     (size_t)S * Nv * C * sizeof(float),
                                     0);  // contiguous prefix
                f = ggml_reshape_3d(gctx, f, C, Nv, S);
                f = block_v(gctx, f, "is." + std::to_string(i), C, false,
                            nullptr, nullptr, Nv, S, 1e-6f, true, true);
                tokens = ggml_reshape_3d(gctx, f, C, S * Nv, 1);
                tokens = ggml_concat(gctx, tokens, scale_now, 1);
            }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && (i <= 1 || i == 15))
                dump_node(tokens, "vg_ma_is" + std::to_string(i));
#endif
            if (i == m->meta.cached_layer_idx[0]) h_penult0 = tokens;
            if (i == m->meta.cached_layer_idx[1]) h_penult1 = tokens;
        }
        // IFR/final features: LN over the full sequence, then slice the
        // spatial part and drop each view's cls register -> {C, P, S}.
        // Fully-physical implementation: every slice is materialized with
        // cont() so no implicit stride survives across view/reshape chains.
        auto spatial_feat = [&](ggml_tensor* t) {
            t = ln(gctx, t, w("is_norm.weight"), w("is_norm.bias"), 1e-6f);
            // drop the scale token (last of the S*Nv+1 sequence)
            t = ggml_cont(gctx, ggml_view_3d(gctx, t, C, S * Nv, 1, t->nb[1],
                                             t->nb[2], 0));
            // per view: take the first P tokens (drop the cls register)
            std::vector<ggml_tensor*> parts;
            for (int s = 0; s < S; s++) {
                ggml_tensor* vs = ggml_cont(
                        gctx,
                        ggml_view_3d(gctx, t, C, Nv, 1, t->nb[1], t->nb[2],
                                     (size_t)s * Nv * C * sizeof(float)));
                parts.push_back(
                        ggml_cont(gctx, ggml_view_3d(gctx, vs, C, P, 1,
                                                     vs->nb[1], vs->nb[2], 0)));
            }
            ggml_tensor* acc = parts[0];
            for (int s = 1; s < S; s++)
                acc = ggml_concat(gctx, acc, parts[s], 1);  // {C, S*P, 1}
            // cont: the reshape is a VIEW of acc's buffer; without an
            // independent buffer the gallocr overwrites it during the DPT
            // and every downstream consumer (and the parity dump) reads
            // clobbered values.
            return ggml_cont(gctx, ggml_reshape_3d(gctx, acc, C, P, S));
        };
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(tokens, "vg_ma_ln_in");
#endif
        // one shared is_norm LayerNorm: the full map feeds the parity dump,
        // the tail view is the final scale-token feature
        ggml_tensor* ln_final =
                ln(gctx, tokens, w("is_norm.weight"), w("is_norm.bias"), 1e-6f);
        // final scale-token feature {C, 1, 1}
        ggml_tensor* scale_feat = ggml_cont(
                gctx, ggml_view_3d(gctx, ln_final, C, 1, 1, C * sizeof(float),
                                   C * sizeof(float),
                                   (size_t)S * Nv * C * sizeof(float)));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ln_final, "vg_ma_ln_out");
#endif
        ggml_tensor* f_ifr0 = spatial_feat(h_penult0);
        ggml_tensor* f_ifr1 = spatial_feat(h_penult1);
        ggml_tensor* f_final = spatial_feat(tokens);
        ggml_tensor* enc_final = ggml_cont(gctx, pat);  // no norm
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(enc, "vg_ma_enc");
            dump_node(f_final, "vg_ma_final");
        }
#endif

        // ---- DPT: [enc_final, ifr0, ifr1, final] (hooks 0..3) ----
        ggml_tensor* taps[4];
        const ggml_tensor* feats[4] = {enc_final, f_ifr0, f_ifr1, f_final};
        for (int i = 0; i < 4; i++) {
            ggml_tensor* x =
                    tokens_to_grid(gctx, const_cast<ggml_tensor*>(feats[i]));
            x = dpt_input_process(gctx, i, x);
            taps[i] = x;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(taps[i], "vg_ma_tap" + std::to_string(i));
#endif
        }
        // refinenet chain: fixed 2x bilinear (align_corners) after every
        // stage; rn4 output is cropped to the tap2 grid first (torch slice).
        ggml_tensor* o = refinenet(gctx, "dp.scratch.refinenet4", taps[3],
                                   nullptr, 2 * taps[3]->ne[0],
                                   2 * taps[3]->ne[1], nullptr, false);
        o = ggml_cont(gctx, ggml_view_4d(gctx, o, taps[2]->ne[0],
                                         taps[2]->ne[1], o->ne[2], o->ne[3],
                                         o->nb[1], o->nb[2], o->nb[3], 0));
        o = refinenet(gctx, "dp.scratch.refinenet3", o, taps[2], 2 * o->ne[0],
                      2 * o->ne[1], nullptr, false);
        o = refinenet(gctx, "dp.scratch.refinenet2", o, taps[1], 2 * o->ne[0],
                      2 * o->ne[1], nullptr, false);
        o = refinenet(gctx, "dp.scratch.refinenet1", o, taps[0], 2 * o->ne[0],
                      2 * o->ne[1], nullptr, false);
        // regressor: conv3x3 -> bilinear (W,H) -> conv3x3+relu+conv1x1
        o = conv3x3(gctx, "dr.conv1", o, true);
        o = ggml_interpolate(
                gctx, o, W, H, o->ne[2], o->ne[3],
                GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        o = conv3x3(gctx, "dr.conv2.0", o, true);
        o = ggml_relu(gctx, o);
        o = conv1x1(gctx, "dr.conv2.2", o);  // {W, H, 6, S}
        ggml_set_output(o);
        // channel split: rays(3) | depth_log(1) | conf_log(1) | mask_log(1)
        out_rays =
                ggml_cont(gctx, ggml_view_4d(gctx, o, o->ne[0], o->ne[1], 3, S,
                                             o->nb[1], o->nb[2], o->nb[3], 0));
        out_dense = ggml_cont(
                gctx, ggml_view_4d(gctx, o, o->ne[0], o->ne[1], 3, S, o->nb[1],
                                   o->nb[2], o->nb[3], 3 * o->nb[2]));

        // ---- pose head: proj 1x1 -> 2 ResConv -> avgpool -> MLPs ----
        ggml_tensor* ph = tokens_to_grid(gctx, f_final);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_pgin");
#endif
        ph = conv1x1(gctx, "cam.proj", ph);  // {Wp, Hp, 784, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_pj");
#endif
        for (int i = 0; i < 2; i++) {
            const std::string p = "cam.res_conv." + std::to_string(i);
            ggml_tensor* res = ph;
            ggml_tensor* a =
                    ggml_relu(gctx, conv1x1(gctx, p + ".res_conv1", ph));
            a = ggml_relu(gctx, conv1x1(gctx, p + ".res_conv2", a));
            a = ggml_relu(gctx, conv1x1(gctx, p + ".res_conv3", a));
            ph = ggml_add(gctx, res, a);
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_rc");
#endif
        ph = ggml_pool_2d(gctx, ph, GGML_OP_POOL_AVG, Wp, Hp, Wp, Hp, 0.0f,
                          0.0f);  // {1, 1, 784, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(ph, "vg_ma_pl");
#endif
        ph = ggml_reshape_3d(gctx, ph, 784, 1, S);
        ph = ggml_relu(gctx, lin(gctx, ph, w("cam.more_mlps.0.weight"),
                                 w("cam.more_mlps.0.bias")));
        ph = ggml_relu(gctx, lin(gctx, ph, w("cam.more_mlps.2.weight"),
                                 w("cam.more_mlps.2.bias")));
        ggml_tensor* ft = lin(gctx, ph, w("cam.fc_t.weight"),
                              w("cam.fc_t.bias"));  // {3, 1, S}
        ggml_tensor* fr = lin(gctx, ph, w("cam.fc_rot.weight"),
                              w("cam.fc_rot.bias"));  // {4, 1, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(ft, "vg_ma_ft");
            dump_node(fr, "vg_ma_fr");
            dump_node(ph, "vg_ma_mlpout2");
        }
#endif
        out_pose_raw = ggml_concat(gctx, ft, fr, 0);  // {7, 1, S}
        ggml_set_output(out_pose_raw);

        // ---- scale head (MLPHead on the scale token) ----
        ggml_tensor* sc = scale_feat;
        sc = lin(gctx, sc, w("scl.proj.weight"), w("scl.proj.bias"));
        sc = ggml_relu(gctx, lin(gctx, sc, w("scl.mlp.0.0.weight"),
                                 w("scl.mlp.0.0.bias")));
        sc = ggml_relu(gctx, lin(gctx, sc, w("scl.mlp.1.0.weight"),
                                 w("scl.mlp.1.0.bias")));
        out_scale_raw = lin(gctx, sc, w("scl.output_proj.weight"),
                            w("scl.output_proj.bias"));  // {1, 1, 1}
        ggml_set_output(out_scale_raw);

        ggml_set_output(out_rays);
        ggml_set_output(out_dense);

        const size_t kNodesV = 120000;
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
        ggml_build_forward_expand(graph, out_rays);
        ggml_build_forward_expand(graph, out_dense);
        ggml_build_forward_expand(graph, out_pose_raw);
        ggml_build_forward_expand(graph, out_scale_raw);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("mapanything")) return false;
        log_info("mapanything: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        log_info("graph built: %d nodes (mapanything)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        if (!be.compute(graph, "forward")) return false;
        out.timing_ms["inference_total"] =
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
#endif
        // dense outputs {W, H, ch, S} -> (S, H, W, ch) row-major
        auto fetch = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)W * H * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            dst.resize((size_t)S * H * W * ch);
            for (int s = 0; s < S; s++)
                for (int hh = 0; hh < H; hh++)
                    for (int ww = 0; ww < W; ww++)
                        for (int c = 0; c < ch; c++)
                            dst[(((size_t)s * H + hh) * W + ww) * ch + c] =
                                    tmp[(size_t)ww + (size_t)W * hh +
                                        (size_t)W * H * c +
                                        (size_t)W * H * ch * s];
        };
        // rays: unit-sphere normalize on the fly
        std::vector<float> rays;
        fetch(out_rays, 3, rays);
        out.local_points.assign(rays.size(), 0.0f);  // reused as ray dirs
        for (size_t i = 0; i < rays.size() / 3; i++) {
            float nx = rays[3 * i], ny = rays[3 * i + 1], nz = rays[3 * i + 2];
            float n = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (n < 1e-8f) n = 1e-8f;
            out.local_points[3 * i] = nx / n;
            out.local_points[3 * i + 1] = ny / n;
            out.local_points[3 * i + 2] = nz / n;
        }
        std::vector<float> dense;
        fetch(out_dense, 3, dense);  // [depth_log, conf_log, mask_log]
        const size_t npix = (size_t)S * H * W;
        out.conf.resize(npix);   // official "conf" = 1 + exp (vmin=1):
                                 // the single dense-head confidence channel
        out.depth.resize(npix);  // depth = exp(log)
        out.depth_conf.resize(npix);  // same channel under the vggt key name
        out.mask.resize(npix);        // mask = sigmoid(log)
        for (size_t i = 0; i < npix; i++) {
            out.depth[i] = std::exp(dense[3 * i]);
            out.depth_conf[i] = 1.0f + std::exp(dense[3 * i + 1]);
            out.conf[i] = out.depth_conf[i];
            out.mask[i] = 1.0f / (1.0f + std::exp(-dense[3 * i + 2]));
        }
        // scale = exp(raw); the official forward multiplies cam_trans,
        // depth_along_ray and both pointmaps by it (rays and quats unscaled)
        float sraw = 0.0f;
        ggml_backend_tensor_get(out_scale_raw, &sraw, 0, sizeof(float));
        out.metric_scale = std::exp(sraw);
        // pose: t | quat(xyzw, scalar-last) -> 4x4 c2w with L2-normalized quat
        out.pose_raw.resize((size_t)7 * S);
        ggml_backend_tensor_get(out_pose_raw, out.pose_raw.data(), 0,
                                (size_t)7 * S * sizeof(float));
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* p = &out.pose_raw[(size_t)7 * s];
            float qx = p[3], qy = p[4], qz = p[5], qw = p[6];
            float qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
            if (qn < 1e-8f) qn = 1e-8f;
            qx /= qn;
            qy /= qn;
            qz /= qn;
            qw /= qn;
            float* R = &out.camera_poses[(size_t)16 * s];
            R[0] = 1 - 2 * (qy * qy + qz * qz);
            R[1] = 2 * (qx * qy - qz * qw);
            R[2] = 2 * (qx * qz + qy * qw);
            R[4] = 2 * (qx * qy + qz * qw);
            R[5] = 1 - 2 * (qx * qx + qz * qz);
            R[6] = 2 * (qy * qz - qx * qw);
            R[8] = 2 * (qx * qz - qy * qw);
            R[9] = 2 * (qy * qz + qx * qw);
            R[10] = 1 - 2 * (qx * qx + qy * qy);
            // ROW-MAJOR camera-to-world: translation in the LAST COLUMN
            // (indices 3/7/11), matching pi3_svd_pose and the evaluator
            // convention (ext[..., :3, 3]).  The world_points unprojection
            // below reads exactly these slots.
            R[3] = p[0] * out.metric_scale;
            R[7] = p[1] * out.metric_scale;
            R[11] = p[2] * out.metric_scale;
            R[15] = 1.0f;
        }
        for (size_t i = 0; i < npix; i++) out.depth[i] *= out.metric_scale;
        // camera-frame points (world = c2w @ p, host side)
        out.world_points.assign(npix * 3, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int hh = 0; hh < H; hh++) {
                for (int ww = 0; ww < W; ww++) {
                    const size_t o3 = (((size_t)s * H + hh) * W + ww) * 3;
                    const float dx = out.local_points[o3];
                    const float dy = out.local_points[o3 + 1];
                    const float dz = out.local_points[o3 + 2];
                    const float d = out.depth[o3 / 3];
                    const float px = dx * d, py = dy * d, pz = dz * d;
                    for (int r = 0; r < 3; r++)
                        out.world_points[o3 + r] =
                                R[r * 4] * px + R[r * 4 + 1] * py +
                                R[r * 4 + 2] * pz + R[r * 4 + 3];
                }
            }
        }
        return true;
    }
};

static RegisterBuilder g_reg_mapanything("mapanything", [] {
    return std::unique_ptr<IGraphBuilder>(
            new VGGTRuntime::MultiViewReconImpl());
});

// -----------------------------------------------------------------
// The DUSt3R builder (naver/dust3r, general.architecture="dust3r") — M5,
// the pair-wise third branch. Grounded in third_party/dust3r-src:
//   * siamese CroCo ViT-L/16 encoder (both views of the pair batched — the
//     official _encode_image_pairs behaviour for same-shape pairs):
//     patch conv k16 s16 (PatchEmbed norm is Identity), fused qkv split by
//     the converter, RoPE2D(freq 100) on q AND k with 0-based (y, x)
//     positions, no LayerScale, no qk-norm, LN eps 1e-6, GELU-erf MLP;
//   * decoder_embed Linear(1024->768) per view; 12 block PAIRS with
//     separate weights per side (dec_blocks -> dec.0.N, dec_blocks2 ->
//     dec.1.N); each side: self-attn + cross-attn into the OTHER side's
//     PREVIOUS output + MLP (both sides read the previous-pair state —
//     model.py _decoder). Cross-attn: projq/projk/projv, rope on q (qpos)
//     and k (kpos), norm_y on the memory;
//   * same-size pairs make pos1 == pos2 elementwise, so ONE (y, x) table
//     per side serves every q/k (only the head count differs: enc 16,
//     dec 12 -> two tables, same row content);
//   * DPT taps per view (dpt_head.py hooks [0, 6, 9, 12] into the
//     post-del decout list): [encoder feature (pre-projection, 1024-dim),
//     dec block 5, 8, 11 (768-dim; the last one dec-normed)];
//   * dust3r DPT head: act_{1,2,3,4}_postprocess (same four-branch
//     structure as mapanything's input_process), scratch.layer{1..4}_rn
//     (3x3, no bias), refinenet chain (refinenet4 takes ONE argument —
//     no skip, no crop), regression head conv3x3(256->128) -> bilinear 2x
//     (align_corners) -> conv3x3(128->32) -> ReLU -> conv1x1(32->4);
//     FULL input-resolution output, 4ch = xyz | conf_log;
//   * host postprocess: pts3d = unit(v) * expm1(|v|) (depth_mode
//     ('exp', -inf, inf); the norm clip 1e-8 guards only the divisor),
//     conf = 1 + exp(log) (conf_mode ('exp', 1, inf)).
//   * NO pose head: poses come from the out-of-network global-alignment
//     optimizer (cloud_opt/), which is not part of the network and is
//     not ported here.
struct VGGTRuntime::Dust3rImpl final : VGGTRuntime::VGGTImpl {
    int Cd = 0, nhd = 0, dhd = 0;  // decoder dim / heads / head dim
    std::vector<float> host_cos_dec, host_sin_dec;  // {dhd, nhd, P, S}
    ggml_tensor* in_cos_dec = nullptr;
    ggml_tensor* in_sin_dec = nullptr;
    ggml_tensor* out_raw = nullptr;  // {W, H, 4, S} concat(head1, head2)

    // CPU dequant staging for the encoder: dust3r names it "enc.N", not
    // "bb." (see cpu_dequant_prefixes() in Impl).
    std::vector<const char*> cpu_dequant_prefixes() const override {
        return {"enc."};
    }

    // croco RoPE2D rows (freq 100, 0-based (y, x) grid positions, all
    // tokens, head-independent rows): [cy|cy|cx|cx] segment layout, the
    // same one build_rope_rows_vggt emits, so rope_apply_vggt applies it
    // verbatim.
    void build_rope_rows_dust3r(int heads,
                                int dh_l,
                                std::vector<float>& cos,
                                std::vector<float>& sin) const {
        const int half = dh_l / 4;  // 16 frequencies per axis at dh=64
        cos.assign((size_t)dh_l * heads * P * S, 0.0f);
        sin.assign((size_t)dh_l * heads * P * S, 0.0f);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < heads; h++) {
                for (int t = 0; t < P; t++) {
                    const double py = double(t / Wp);  // 0-based (y, x)
                    const double px = double(t % Wp);
                    float* crow =
                            &cos[(((size_t)s * P + t) * heads + h) * dh_l];
                    float* srow =
                            &sin[(((size_t)s * P + t) * heads + h) * dh_l];
                    for (int j = 0; j < half; j++) {
                        // croco get_cos_sin: inv_freq = base^(-2j/D), D = dh/2
                        const double f =
                                std::pow(100.0, -2.0 * j / (double)(half * 2));
                        crow[j] = crow[j + half] = (float)std::cos(py * f);
                        crow[j + 2 * half] = crow[j + 3 * half] =
                                (float)std::cos(px * f);
                        srow[j] = srow[j + half] = (float)std::sin(py * f);
                        srow[j + 2 * half] = srow[j + 3 * half] =
                                (float)std::sin(px * f);
                    }
                }
            }
        }
    }

    // tokens {Ct, P, 1} (p = h*Wp + w) -> conv grid {Wp, Hp, Ct, 1}
    // (same reshape+permute as MultiViewReconImpl::tokens_to_grid).
    ggml_tensor* tokens_to_grid_d3(ggml_context* ctx, ggml_tensor* x) const {
        ggml_tensor* g = ggml_reshape_4d(ctx, x, x->ne[0], Wp, Hp, x->ne[2]);
        return ggml_cont(ctx, ggml_permute(ctx, g, 2, 0, 1, 3));
    }

    // Self-attention with an explicit head count (attention_v binds the
    // ENCODER's nh member; the dust3r decoder runs 12 heads on Cd=768).
    ggml_tensor* self_attn(ggml_context* ctx,
                           ggml_tensor* x,
                           int dim,
                           int heads,
                           const std::string& p,
                           ggml_tensor* cos_rows,
                           ggml_tensor* sin_rows,
                           int T,
                           int B) const {
        const int dh_l = dim / heads;
        ggml_tensor* q =
                ggml_reshape_4d(ctx,
                                lin(ctx, x, w((p + ".attn.q.weight").c_str()),
                                    w((p + ".attn.q.bias").c_str())),
                                dh_l, heads, T, B);
        ggml_tensor* k =
                ggml_reshape_4d(ctx,
                                lin(ctx, x, w((p + ".attn.k.weight").c_str()),
                                    w((p + ".attn.k.bias").c_str())),
                                dh_l, heads, T, B);
        ggml_tensor* v =
                ggml_reshape_4d(ctx,
                                lin(ctx, x, w((p + ".attn.v.weight").c_str()),
                                    w((p + ".attn.v.bias").c_str())),
                                dh_l, heads, T, B);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") {
            dump_node(q, "vg_d3_b0_qraw");
            dump_node(k, "vg_d3_b0_kraw");
        }
#endif
        q = rope_apply_vggt(ctx, q, dh_l, cos_rows, sin_rows);
        k = rope_apply_vggt(ctx, k, dh_l, cos_rows, sin_rows);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") {
            dump_node(q, "vg_d3_b0_qrope");
            dump_node(k, "vg_d3_b0_krope");
        }
#endif
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor* o = flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l),
                                    f32_attn());
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        return lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
                   w((p + ".attn.proj.bias").c_str()));
    }

    // croco CrossAttention: q = rope(projq(x), qpos); k/v from the
    // (already norm_y'd) memory, k roped by kpos. Both position tables
    // are token-indexed views of the shared (y, x) table.
    ggml_tensor* cross_attention(ggml_context* ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* y_mem,
                                 const std::string& p,
                                 int heads,
                                 ggml_tensor* cos_q,
                                 ggml_tensor* sin_q,
                                 ggml_tensor* cos_k,
                                 ggml_tensor* sin_k,
                                 int Tq,
                                 int Tk,
                                 int B) const {
        const int dh_l = Cd / heads;
        ggml_tensor* q = ggml_reshape_4d(
                ctx,
                lin(ctx, x, w((p + ".cross_attn.projq.weight").c_str()),
                    w((p + ".cross_attn.projq.bias").c_str())),
                dh_l, heads, Tq, B);
        ggml_tensor* k = ggml_reshape_4d(
                ctx,
                lin(ctx, y_mem, w((p + ".cross_attn.projk.weight").c_str()),
                    w((p + ".cross_attn.projk.bias").c_str())),
                dh_l, heads, Tk, B);
        ggml_tensor* v = ggml_reshape_4d(
                ctx,
                lin(ctx, y_mem, w((p + ".cross_attn.projv.weight").c_str()),
                    w((p + ".cross_attn.projv.bias").c_str())),
                dh_l, heads, Tk, B);
        q = rope_apply_vggt(ctx, q, dh_l, cos_q, sin_q);
        k = rope_apply_vggt(ctx, k, dh_l, cos_k, sin_k);
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor* o = flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l),
                                    f32_attn());
        o = ggml_reshape_3d(ctx, o, Cd, Tq, B);
        return lin(ctx, o, w((p + ".cross_attn.proj.weight").c_str()),
                   w((p + ".cross_attn.proj.bias").c_str()));
    }

    // croco DecoderBlock: x = x + self_attn(ln1(x), xpos);
    // x = x + cross_attn(ln2(x), norm_y(y), xpos, ypos);
    // x = x + mlp(ln3(x)).  No LayerScale, no qk-norm, LN eps 1e-6.
    ggml_tensor* dec_block(ggml_context* ctx,
                           ggml_tensor* x,
                           ggml_tensor* y,
                           const std::string& p,
                           ggml_tensor* cos_rows,
                           ggml_tensor* sin_rows,
                           int T,
                           int B) {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), 1e-6f);
        h = self_attn(ctx, h, Cd, nhd, p, cos_rows, sin_rows, T, B);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0")
            dump_node(h, "vg_d3_b0_selfattn");
#endif
        x = ggml_add(ctx, x, h);
        ggml_tensor* ym = ln(ctx, y, w((p + ".norm_y.weight").c_str()),
                             w((p + ".norm_y.bias").c_str()), 1e-6f);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") dump_node(ym, "vg_d3_b0_ymem");
#endif
        h = ln(ctx, x, w((p + ".norm2.weight").c_str()),
               w((p + ".norm2.bias").c_str()), 1e-6f);
        h = cross_attention(ctx, h, ym, p, nhd, cos_rows, sin_rows, cos_rows,
                            sin_rows, T, T, B);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE() && p == "dec.0.0") dump_node(h, "vg_d3_b0_cross");
#endif
        x = ggml_add(ctx, x, h);
        ggml_tensor* f = ln(ctx, x, w((p + ".norm3.weight").c_str()),
                            w((p + ".norm3.bias").c_str()), 1e-6f);
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
        f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        return ggml_add(ctx, x, f);
    }

    // dust3r DPT for one side (pfx = "head1" | "head2"); taps are token
    // tensors {Ct, P, 1}.  Four-branch act_postprocess (identical structure
    // to MapAnything's dpt_input_process, official key names), layer_rn,
    // refinenet chain (refinenet4 single-input), regression head with the
    // 2x bilinear BETWEEN conv1 and conv2 (dust3r's own convention).
    ggml_tensor* dpt_head_d3(ggml_context* ctx,
                             const std::string& pfx,
                             ggml_tensor* const* taps) {
        // act_postprocess is a ModuleList (the act_N_postprocess names are
        // only python aliases): keys are {i}.0 conv1x1 and {i}.1 convT4 /
        // convT2 / conv-s2 per branch (verified against the HF safetensors).
        ggml_tensor* tg[4];
        for (int i = 0; i < 4; i++) {
            const std::string p = pfx + ".act_postprocess." + std::to_string(i);
            ggml_tensor* x = tokens_to_grid_d3(ctx, taps[i]);
            x = conv1x1(ctx, p + ".0", x);
            if (i == 0 || i == 1) {
                x = ggml_add(ctx,
                             parity_conv_transpose_2d_p0(
                                     ctx, w((p + ".1.weight").c_str()), x,
                                     i == 0 ? 4 : 2),
                             bias4(ctx, w((p + ".1.bias").c_str()), x->ne[2]));
            } else if (i == 3) {
                x = ggml_add(
                        ctx,
                        parity_conv_2d(
                                ctx, w((p + ".1.weight").c_str()), x, 2, 2, 1,
                                1, 1, 1,
                                opts.f32_accuracy &&
                                        ggml_common::to_lower(be.name).rfind(
                                                "vulkan", 0) == 0),
                        bias4(ctx, w((p + ".1.bias").c_str()), x->ne[2]));
            }
            x = conv3x3(ctx,
                        pfx + ".scratch.layer" + std::to_string(i + 1) + "_rn",
                        x, false);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, "vg_d3_" + pfx + "_tap" + std::to_string(i));
#endif
            tg[i] = x;
        }
        ggml_tensor* o = refinenet(ctx, pfx + ".scratch.refinenet4", tg[3],
                                   nullptr, 2 * tg[3]->ne[0], 2 * tg[3]->ne[1]);
        // official DPTOutputAdapter_fix crops refinenet4's output to tap2's
        // grid ([:, :, :H2, :W2]) — mandatory when Hp is ODD (336/16 = 21:
        // 2x upsampling gives 22 vs 21; square 512 was an accidental no-op)
        o = ggml_cont(ctx,
                      ggml_view_4d(ctx, o, tg[2]->ne[0], tg[2]->ne[1], o->ne[2],
                                   o->ne[3], o->nb[1], o->nb[2], o->nb[3], 0));
        o = refinenet(ctx, pfx + ".scratch.refinenet3", o, tg[2], 2 * o->ne[0],
                      2 * o->ne[1]);
        o = refinenet(ctx, pfx + ".scratch.refinenet2", o, tg[1], 2 * o->ne[0],
                      2 * o->ne[1]);
        o = refinenet(ctx, pfx + ".scratch.refinenet1", o, tg[0], 2 * o->ne[0],
                      2 * o->ne[1]);
        o = conv3x3(ctx, pfx + ".head.0", o, true);
        o = ggml_interpolate(
                ctx, o, 2 * o->ne[0], 2 * o->ne[1], o->ne[2], o->ne[3],
                GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        o = conv3x3(ctx, pfx + ".head.2", o, true);
        o = ggml_relu(ctx, o);
        return conv1x1(ctx, pfx + ".head.4", o);  // {W, H, 4, 1}
    }

    bool build_graph() override {
        if (S != 2) {
            log_error("dust3r is pair-wise: S must be 2, got %d", S);
            return false;
        }
        // the dec_* dims default to 0 in VGGTMeta; a GGUF without the
        // dust3r.dec_* keys fails here instead of running silent garbage
        if (m->meta.dec_embed_dim <= 0 || m->meta.dec_num_heads <= 0 ||
            m->meta.dec_embed_dim % m->meta.dec_num_heads != 0) {
            log_error(
                    "dust3r GGUF missing/bad dust3r.dec_embed_dim (%d) / "
                    "dust3r.dec_num_heads (%d)",
                    m->meta.dec_embed_dim, m->meta.dec_num_heads);
            return false;
        }
        Cd = m->meta.dec_embed_dim;
        nhd = m->meta.dec_num_heads;
        dhd = Cd / nhd;
        const size_t kNodes = 80000;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        return build_stage1_dust3r();
    }

    bool build_stage1_dust3r() {
        log_info("dust3r: creating graph inputs");
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, P, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh, nh, P, S);
        in_cos_dec = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dhd, nhd, P, S);
        in_sin_dec = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dhd, nhd, P, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        ggml_set_input(in_cos_dec);
        ggml_set_input(in_sin_dec);

        // dust3r ImgNorm: (x - 0.5) / 0.5  (mean/std from the GGUF meta)
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);

        // ---- siamese encoder (pair batched, B = S) ----
        // F16-im2col site: upstream keeps ggml_conv_2d here (see
        // parity_conv_2d_f16).
        ggml_tensor* x = parity_conv_2d_f16(
                gctx, w("bb_patch.proj.weight"), img, m->meta.patch_size,
                m->meta.patch_size, 0, 0, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
        x = ggml_add(gctx, x, bias4(gctx, w("bb_patch.proj.bias"), C));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_d3_conv");
#endif
        x = ggml_cont(gctx, ggml_permute(gctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(gctx, x, C, P, S);  // {C, P, S}
        for (int i = 0; i < m->meta.depth; i++) {
            x = block_v(gctx, x, "enc." + std::to_string(i), C, false, in_cos_v,
                        in_sin_v, P, S, 1e-6f, false);
            if (i == 0) {
                ggml_set_output(x);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
                if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_d3_encblk0");
#endif
            }
        }
        x = ln(gctx, x, w("enc_norm.weight"), w("enc_norm.bias"), 1e-6f);
        ggml_set_output(x);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "vg_d3_enc");
#endif

        // ---- decoder entry: per-view projection to Cd (the checkpoint
        // DOES carry decoder_embed.bias — trained, max |b| ≈ 11.3) ----
        ggml_tensor* fboth = lin(gctx, x, w("decoder_embed.weight"),
                                 w("decoder_embed.bias"));  // {Cd, P, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(fboth, "vg_d3_decproj");
#endif
        ggml_tensor* f1 =
                ggml_cont(gctx, ggml_view_3d(gctx, fboth, Cd, P, 1,
                                             fboth->nb[1], fboth->nb[2], 0));
        ggml_tensor* f2 =
                ggml_cont(gctx, ggml_view_3d(gctx, fboth, Cd, P, 1,
                                             fboth->nb[1], fboth->nb[2],
                                             (size_t)P * Cd * sizeof(float)));
        // per-view rope table views {dh, heads, P, 1} (slices of the
        // S-length tables; nb[3] steps one view)
        ggml_tensor* cos1 = ggml_view_4d(gctx, in_cos_dec, dhd, nhd, P, 1,
                                         in_cos_dec->nb[1], in_cos_dec->nb[2],
                                         in_cos_dec->nb[3], 0);
        ggml_tensor* sin1 = ggml_view_4d(gctx, in_sin_dec, dhd, nhd, P, 1,
                                         in_sin_dec->nb[1], in_sin_dec->nb[2],
                                         in_sin_dec->nb[3], 0);
        ggml_tensor* cos2 = ggml_view_4d(gctx, in_cos_dec, dhd, nhd, P, 1,
                                         in_cos_dec->nb[1], in_cos_dec->nb[2],
                                         in_cos_dec->nb[3],
                                         (size_t)P * nhd * dhd * sizeof(float));
        ggml_tensor* sin2 = ggml_view_4d(gctx, in_sin_dec, dhd, nhd, P, 1,
                                         in_sin_dec->nb[1], in_sin_dec->nb[2],
                                         in_sin_dec->nb[3],
                                         (size_t)P * nhd * dhd * sizeof(float));

        // ---- 12 block pairs (BOTH sides read the previous-pair state) ----
        ggml_tensor* tap1[4];
        ggml_tensor* tap2[4];
        // hook 0 = the pre-projection ENCODER feature, sliced per view like
        // every other tap (head1 consumes view1's, head2 view2's); without
        // the slice the S=2 batch dim would leak into the conv grid.
        tap1[0] = ggml_cont(
                gctx, ggml_view_3d(gctx, x, C, P, 1, x->nb[1], x->nb[2], 0));
        tap2[0] = ggml_cont(gctx,
                            ggml_view_3d(gctx, x, C, P, 1, x->nb[1], x->nb[2],
                                         (size_t)P * C * sizeof(float)));
        int nt = 1;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            ggml_tensor* n1 =
                    dec_block(gctx, f1, f2, "dec.0." + std::to_string(i), cos1,
                              sin1, P, 1);
            ggml_tensor* n2 =
                    dec_block(gctx, f2, f1, "dec.1." + std::to_string(i), cos2,
                              sin2, P, 1);
            f1 = n1;
            f2 = n2;
            if (i == 5 || i == 8) {  // hooks 6/9 of decout
                tap1[nt] = f1;
                tap2[nt] = f2;
                nt++;
            }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i <= 1)
                dump_node(f1, "vg_d3_dec1_" + std::to_string(i));
#endif
        }
        // final norm on both sides (hook 12 tap)
        f1 = ln(gctx, f1, w("dec_norm.weight"), w("dec_norm.bias"), 1e-6f);
        f2 = ln(gctx, f2, w("dec_norm.weight"), w("dec_norm.bias"), 1e-6f);
        tap1[3] = f1;
        tap2[3] = f2;

        // ---- per-side DPT heads -> concat on the view axis ----
        ggml_tensor* raw1 = dpt_head_d3(gctx, "head1", tap1);
        ggml_tensor* raw2 = dpt_head_d3(gctx, "head2", tap2);
        out_raw = ggml_concat(gctx, raw1, raw2, 3);  // {W, H, 4, S}
        ggml_set_output(out_raw);

        graph = ggml_new_graph_custom(gctx, 80000, false);
        ggml_build_forward_expand(graph, out_raw);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("dust3r")) return false;
        log_info("dust3r: graph allocation done, uploading static inputs");
        // static uploads (ggml_set_input only MARKS the tensors — pitfall #2)
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        build_rope_rows_dust3r(nh, dh, host_cos_v, host_sin_v);
        build_rope_rows_dust3r(nhd, dhd, host_cos_dec, host_sin_dec);
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_cos_dec, host_cos_dec.data(), 0,
                                host_cos_dec.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_dec, host_sin_dec.data(), 0,
                                host_sin_dec.size() * sizeof(float));
        log_info("graph built: %d nodes (dust3r: enc+dec+2 DPT)",
                 ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        if (!be.compute(graph, "forward")) return false;
        out.timing_ms["inference_total"] =
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
#endif
        out.out_h = H;  // dust3r DPT emits the FULL input resolution
        out.out_w = W;
        // {W, H, 4, S} -> (S, H, W, 4), then the official postprocess:
        // pts3d = unit(v) * expm1(|v|), conf = 1 + exp(log)
        std::vector<float> raw((size_t)W * H * 4 * S);
        ggml_backend_tensor_get(out_raw, raw.data(), 0,
                                raw.size() * sizeof(float));
        const size_t npix = (size_t)S * H * W;
        out.local_points.assign(npix * 3, 0.0f);
        out.conf.assign(npix, 0.0f);
        out.depth.assign(npix, 0.0f);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < H; h++) {
                for (int w2 = 0; w2 < W; w2++) {
                    const size_t src =
                            (size_t)w2 + (size_t)W * h + (size_t)W * H * 4 * s;
                    const size_t o3 = (((size_t)s * H + h) * W + w2) * 3;
                    const float vx = raw[src];
                    const float vy = raw[src + (size_t)W * H];
                    const float vz = raw[src + 2 * (size_t)W * H];
                    const float cl = raw[src + 3 * (size_t)W * H];
                    const float n = std::sqrt(vx * vx + vy * vy + vz * vz);
                    const float nn = n < 1e-8f ? 1e-8f : n;
                    const float sc = std::expm1(n);
                    out.local_points[o3] = vx / nn * sc;
                    out.local_points[o3 + 1] = vy / nn * sc;
                    out.local_points[o3 + 2] = vz / nn * sc;
                    out.conf[(size_t)s * H * W + (size_t)h * W + w2] =
                            1.0f + std::exp(cl);
                    out.depth[(size_t)s * H * W + (size_t)h * W + w2] =
                            out.local_points[o3 + 2];
                }
            }
        }
        // world frame == view1's camera: s0 = head1 pts3d (view1 frame),
        // s1 = head2 pts3d_in_other_view (view2's points, view1 frame)
        out.world_points = out.local_points;
        return true;
    }
};

static RegisterBuilder g_reg_dust3r("dust3r", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Dust3rImpl());
});

// -----------------------------------------------------------------
// The Pi3X builder (yyfz233/Pi3X, general.architecture="pi3x").
// Images-only build: the multimodal conditioning branch (depth/ray/pose
// injection) is dropped exactly like the official disable_multimodal()
// path — with no conditions the injected embeddings are zero and the
// pose-inject blocks (1,9,17,25,33) are gated off (use_pose_mask.sum()==0).
// Shared with pi3: encoder, freq-100 rope, 36 BlockRope decoder with the
// last-two-concat, TransformerDecoder heads, CameraHead (fc_t/fc_rot(9),
// host SVD orthogonalization).  New per the blueprint: ConvHead (points
// dim_out=[2,1], conf dim_out=[1], per-level uv concat, replicate-pad
// convs, group-norm ResidualConvBlocks) and the metric branch
// (metric_token -> ContextOnlyTransformerDecoder -> exp).
struct VGGTRuntime::Pi3XImpl final : VGGTRuntime::Pi3Impl {
    ggml_tensor* out_metric = nullptr;  // {1,1,1} raw; host applies exp
    ggml_tensor* in_uv[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* in_uv_c[4] = {nullptr, nullptr, nullptr, nullptr};
    std::vector<float> host_uv[4];
    static constexpr int nh_m = 8;  // mtdec dec_num_heads (dh = 64)
    ggml_tensor* in_cos_m = nullptr;
    ggml_tensor* in_sin_m = nullptr;
    std::vector<float> host_cos_m, host_sin_m;

    // metric rope rows: dh=64, nh=8, ONE flattened context row-sequence
    // (token t of view s at row s*Nagg + t); registers keep identity rows.
    void build_rope_rows_metric() {
        const int dh_m = 512 / nh_m;  // 64
        const int half = dh_m / 4;    // 16 frequencies per axis
        host_cos_m.assign((size_t)dh_m * nh_m * Nagg * S, 0.0f);
        host_sin_m.assign((size_t)dh_m * nh_m * Nagg * S, 0.0f);
        for (int s = 0; s < S; s++)
            for (int t = 0; t < Nagg; t++) {
                double py = 0.0, px = 0.0;
                if (t >= Ncr) {
                    const int i = t - Ncr;
                    py = double(i / Wp) + 1.0;
                    px = double(i % Wp) + 1.0;
                }
                float* crow =
                        &host_cos_m[(((size_t)s * Nagg + t) * nh_m) * dh_m];
                float* srow =
                        &host_sin_m[(((size_t)s * Nagg + t) * nh_m) * dh_m];
                // the table is per-(token, head): ALL nh_m head slots must be
                // filled (previously only head 0 was written, leaving heads
                // 1..7 with zero rows -> their rope output was zero)
                for (int h = 0; h < nh_m; h++) {
                    float* ch = crow + (size_t)h * dh_m;
                    float* sh = srow + (size_t)h * dh_m;
                    for (int j = 0; j < half; j++) {
                        const double f =
                                std::pow(100.0, -2.0 * j / (double)(half * 2));
                        ch[j] = ch[j + half] = (float)std::cos(py * f);
                        ch[j + 2 * half] = ch[j + 3 * half] =
                                (float)std::cos(px * f);
                        sh[j] = sh[j + half] = (float)std::sin(py * f);
                        sh[j + 2 * half] = sh[j + 3 * half] =
                                (float)std::sin(px * f);
                    }
                }
            }
    }

    // tokens {D, P, S} -> grid {Wp, Hp, D, S} (same as MultiViewReconImpl's)
    ggml_tensor* tokens_to_grid(ggml_context* ctx, ggml_tensor* x) const {
        ggml_tensor* g = ggml_reshape_4d(ctx, x, x->ne[0], Wp, Hp, S);
        return ggml_cont(ctx, ggml_permute(ctx, g, 2, 0, 1, 3));
    }

    // normalized_view_plane_uv (conv_head.py): u = linspace over width,
    // v over height with spans ar/diag and 1/diag.  Table {W, H, 2, 1}.
    static std::vector<float> uv_table(int w, int h, float ar) {
        const float diag = std::sqrt(ar * ar + 1.0f);
        const float sx = ar / diag, sy = 1.0f / diag;
        std::vector<float> t((size_t)w * h * 2);
        // output layout must match the {W,H,2,1} tensor (x fastest, channel
        // slowest): flat = x + W*y + W*H*ch.  The previous (ch-fastest) order
        // scrambled the u/v channels with the pixel coordinates.
        for (int ch = 0; ch < 2; ch++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    t[(size_t)ch * w * h + (size_t)y * w + x] =
                            (ch == 0 ? sx * (2.0f * x - (w - 1)) / w
                                     : sy * (2.0f * y - (h - 1)) / h);
        return t;
    }

    // replicate padding (padding_mode='replicate'): pad 1 ring around
    // {W, H, C, S}.  Rows first (they carry the corners), then columns.
    ggml_tensor* rep_pad2(ggml_context* ctx, ggml_tensor* x) const {
        const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2], S = x->ne[3];
        auto row = [&](int64_t y) {
            return ggml_view_4d(ctx, x, W, 1, C, S, x->nb[1], x->nb[2],
                                x->nb[3], y * x->nb[1]);
        };
        ggml_tensor* v = ggml_concat(ctx, ggml_concat(ctx, row(0), x, 1),
                                     row(H - 1), 1);  // {W, H+2}
        auto col = [&](ggml_tensor* t, int64_t xx) {
            // x=xx column of t {W,H,C,S}: view_4d has NO nb0 (innermost dim
            // is implicitly contiguous), so the strides are h/c/s = nb1/nb2/nb3
            // and the byte offset xx*nb0 goes LAST.  The previous version
            // passed (nb2, nb3, offset) as (nb1, nb2, nb3) — garbage columns.
            return ggml_view_4d(ctx, t, 1, t->ne[1], t->ne[2], t->ne[3],
                                t->nb[1], t->nb[2], t->nb[3],
                                (size_t)xx * t->nb[0]);
        };
        return ggml_concat(ctx, ggml_concat(ctx, col(v, 0), v, 0),
                           col(v, W - 1), 0);  // {W+2, H+2}
    }

    // 3x3 conv with replicate padding + bias
    ggml_tensor* conv3x3_rep(ggml_context* ctx,
                             ggml_tensor* x,
                             const std::string& p) {
        ggml_tensor* xp = ggml_cont(ctx, rep_pad2(ctx, x));
        ggml_tensor* o = parity_conv_2d(
                ctx, w((p + ".weight").c_str()), xp, 1, 1, 0, 0, 1, 1,
                opts.f32_accuracy &&
                        ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0);
        return ggml_add(ctx, o, bias4(ctx, w((p + ".bias").c_str()), o->ne[2]));
    }

    // ResidualConvBlock (conv_head.py): GN(1,C) -> ReLU -> Conv3x3(C->2C) ->
    // GN(2C/32, 2C) -> ReLU -> Conv3x3(2C->C); residual = skip(x) + layers(x),
    // skip = Identity (in == out for every use here).
    ggml_tensor* res_block_conv(ggml_context* ctx,
                                const std::string& p,
                                ggml_tensor* x,
                                int C) {
        // torch GroupNorm has affine params (weight/bias) — they were
        // silently dropped before, which corrupted every ResConvBlock.
        // Both are per-channel (C,) vectors: reshape to {1,1,C,1} so ggml's
        // ne[0]==1 broadcast applies across W/H/S (same trick as bias4).
        ggml_tensor* a = ggml_group_norm(ctx, x, 1, 1e-5f);
        a = ggml_mul(ctx, a,
                     ggml_reshape_4d(ctx, w((p + ".layers.0.weight").c_str()),
                                     1, 1, C, 1));
        a = ggml_add(ctx, a, bias4(ctx, w((p + ".layers.0.bias").c_str()), C));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.2");
        a = ggml_group_norm(ctx, a, C * 2 / 32, 1e-5f);
        // layers.3 affine lives on the HIDDEN channels
        // (dim_times_res_block_hidden=2 -> 2C)
        a = ggml_mul(ctx, a,
                     ggml_reshape_4d(ctx, w((p + ".layers.3.weight").c_str()),
                                     1, 1, 2 * C, 1));
        a = ggml_add(ctx, a,
                     bias4(ctx, w((p + ".layers.3.bias").c_str()), 2 * C));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.5");
        return ggml_add(ctx, x, a);
    }

    // ConvHead: tokens {D, Nagg, S} -> slice [5:] -> grid -> 3 upsample
    // levels (uv concat before each; ConvT2 + Conv3x3 + 2 ResBlocks) ->
    // bilinear to (H, W) -> uv concat -> per-dim output blocks
    // {Conv3x3(->32), ReLU, Conv1x1(->dim_out)}.  Returns the per-dim maps.
    std::vector<ggml_tensor*> conv_head(ggml_context* ctx,
                                        ggml_tensor* tokens,
                                        const std::string& p,
                                        const int* dim_out,
                                        int n_out) {
        ggml_tensor* x = ggml_cont(
                gctx,
                ggml_view_3d(ctx, tokens, tokens->ne[0], P, S, tokens->nb[1],
                             tokens->nb[2],
                             (size_t)Ncr * tokens->ne[0] * sizeof(float)));
        x = tokens_to_grid(ctx, x);  // {Wp, Hp, D, S}
        const int dims[3] = {Wp, 2 * Wp, 4 * Wp};
        const int dys[3] = {Hp, 2 * Hp, 4 * Hp};
        for (int i = 0; i < 3; i++) {
            x = ggml_concat(
                    ctx, x,
                    ggml_repeat(ctx, in_uv[i],
                                ggml_new_tensor_4d(gctx, GGML_TYPE_F32, dims[i],
                                                   dys[i], 2, S)),
                    2);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE()) dump_node(x, p + "_uv" + std::to_string(i));
#endif
            x = ggml_add(ctx,
                         parity_conv_transpose_2d_p0(
                                 ctx,
                                 w((p + ".upsample_blocks." +
                                    std::to_string(i) + ".0.0.weight")
                                           .c_str()),
                                 x, 2),
                         bias4(ctx,
                               w((p + ".upsample_blocks." + std::to_string(i) +
                                  ".0.0.bias")
                                         .c_str()),
                               w((p + ".upsample_blocks." + std::to_string(i) +
                                  ".0.0.bias")
                                         .c_str())
                                       ->ne[0]));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, p + "_convt" + std::to_string(i));
#endif
            x = conv3x3_rep(
                    ctx, x,
                    p + ".upsample_blocks." + std::to_string(i) + ".0.1");
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE()) dump_node(x, p + "_c3" + std::to_string(i));
#endif
            x = res_block_conv(
                    ctx, p + ".upsample_blocks." + std::to_string(i) + ".1", x,
                    (int)x->ne[2]);
            x = res_block_conv(
                    ctx, p + ".upsample_blocks." + std::to_string(i) + ".2", x,
                    (int)x->ne[2]);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE()) dump_node(x, p + "_lvl" + std::to_string(i));
#endif
        }
        x = ggml_interpolate(ctx, x, W, H, x->ne[2], x->ne[3],
                             GGML_SCALE_MODE_BILINEAR);
        x = ggml_concat(ctx, x,
                        ggml_repeat(ctx, in_uv[3],
                                    ggml_new_tensor_4d(gctx, GGML_TYPE_F32, W,
                                                       H, 2, S)),
                        2);
        std::vector<ggml_tensor*> outs;
        for (int j = 0; j < n_out; j++) {
            ggml_tensor* o = conv3x3_rep(
                    ctx, x, p + ".output_block." + std::to_string(j) + ".0");
            o = ggml_relu(ctx, o);
            // F16-im2col site: upstream keeps ggml_conv_2d here (see
            // parity_conv_2d_f16).
            o = parity_conv_2d_f16(
                    ctx,
                    w((p + ".output_block." + std::to_string(j) + ".2.weight")
                              .c_str()),
                    o, 1, 1, 0, 0, 1, 1,
                    opts.f32_accuracy && ggml_common::to_lower(be.name).rfind(
                                                 "vulkan", 0) == 0);
            o = ggml_add(ctx, o,
                         bias4(ctx,
                               w((p + ".output_block." + std::to_string(j) +
                                  ".2.bias")
                                         .c_str()),
                               o->ne[2]));
            outs.push_back(o);
        }
        return outs;
    }

    // CrossOnlyBlockRope: x = x + cross_attn(ln(x), ln_y(y), xpos, ypos);
    // x = x + mlp(ln3(x)).  x is the single metric token {512,1,1} (its
    // position is the first register slot, pos 0 -> NO rope rotation on
    // q); the k rope uses the same per-view rope tables flattened to
    // {dh, nh, Nagg*S, 1} (flat order identical: t + Nagg*s).
    ggml_tensor* cross_block(ggml_context* ctx,
                             const std::string& p,
                             ggml_tensor* x,
                             ggml_tensor* y) {
        const int dh_l = 512 / nh_m;  // mtdec heads = 8 -> dh = 64
        const int64_t T = y->ne[1];
        ggml_tensor* q = lin(ctx,
                             ln(ctx, x, w((p + ".norm2.weight").c_str()),
                                w((p + ".norm2.bias").c_str())),
                             w((p + ".cross_attn.q_proj.weight").c_str()),
                             w((p + ".cross_attn.q_proj.bias").c_str()));
        ggml_tensor* yn = ln(ctx, y, w((p + ".norm_y.weight").c_str()),
                             w((p + ".norm_y.bias").c_str()));
        ggml_tensor* k =
                lin(ctx, yn, w((p + ".cross_attn.k_proj.weight").c_str()),
                    w((p + ".cross_attn.k_proj.bias").c_str()));
        ggml_tensor* v =
                lin(ctx, yn, w((p + ".cross_attn.v_proj.weight").c_str()),
                    w((p + ".cross_attn.v_proj.bias").c_str()));
        ggml_tensor* qc = ggml_reshape_4d(ctx, q, dh_l, nh_m, 1, 1);
        ggml_tensor* kc = ggml_reshape_4d(ctx, k, dh_l, nh_m, T, 1);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(k, p + "_kn");  // {512,T*S,1}
#endif
        ggml_tensor* vc = ggml_reshape_4d(ctx, v, dh_l, nh_m, T, 1);
        ggml_tensor* cm = ggml_reshape_4d(ctx, in_cos_m, dh_l, nh_m, T, 1);
        ggml_tensor* sm = ggml_reshape_4d(ctx, in_sin_m, dh_l, nh_m, T, 1);
        kc = rope_apply_vggt(ctx, kc, dh_l, cm, sm);
        qc = ggml_cont(ctx,
                       ggml_permute(ctx, qc, 0, 2, 1, 3));  // {dh,1,nh_m,S}
        kc = ggml_cont(ctx, ggml_permute(ctx, kc, 0, 2, 1, 3));
        vc = ggml_cont(ctx, ggml_permute(ctx, vc, 0, 2, 1, 3));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) {
            dump_node(qc, p + "_q");   // {dh,1,nh,1} == (1,nh,1,dh)
            dump_node(kc, p + "_kr");  // {dh,T,nh,1}
        }
#endif
        ggml_tensor* o = flash_attn(ctx, qc, kc, vc,
                                    1.0f / std::sqrt((float)dh_l), f32_attn());
        o = ggml_reshape_3d(ctx, o, 512, 1, 1);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(o, p + "_sdpa");
#endif
        o = lin(ctx, o, w((p + ".cross_attn.proj.weight").c_str()),
                w((p + ".cross_attn.proj.bias").c_str()));
        x = ggml_add(ctx, x, o);
        ggml_tensor* h = ln(ctx, x, w((p + ".norm3.weight").c_str()),
                            w((p + ".norm3.bias").c_str()));
        h = ggml_gelu(ctx, lin(ctx, h, w((p + ".mlp.fc1.weight").c_str()),
                               w((p + ".mlp.fc1.bias").c_str())));
        h = lin(ctx, h, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        return ggml_add(ctx, x, h);
    }

    // metric branch: metric_token -> projects_x -> 5 x CrossOnlyBlockRope
    // (context = the last-two-concat decoder tokens) -> Linear(512,1).
    ggml_tensor* metric_branch(ggml_context* ctx, ggml_tensor* hidden2) {
        ggml_tensor* x = lin(ctx, w("mtok"), w("mtdec.projects_x.weight"),
                             w("mtdec.projects_x.bias"));  // {512,1,1}
        ggml_tensor* y = lin(ctx, hidden2, w("mtdec.projects_y.weight"),
                             w("mtdec.projects_y.bias"));  // {512,T,S}
        // flatten the (token, view) axes to one context sequence (the flat
        // order t + Nagg*s matches the rope tables' layout)
        y = ggml_reshape_3d(gctx, y, y->ne[0], y->ne[1] * y->ne[2], 1);
        for (int i = 0; i < 5; i++) {
            x = cross_block(ctx, "mtdec.blocks." + std::to_string(i), x, y);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, "pi3x_mtblk" + std::to_string(i));
#endif
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(x, "pi3x_mtdec_out");
#endif
        // the ContextOnlyTransformerDecoder ends with its own linear_out
        // (512->512) BEFORE the metric head; omitting it gave metric 3.8x
        x = lin(ctx, x, w("mtdec.linear_out.weight"),
                w("mtdec.linear_out.bias"));
        return lin(ctx, x, w("mth.weight"), w("mth.bias"));  // {1,1,1}
    }

    bool build_graph() override {
        prepare_host_inputs_vggt(false, 0.1f);
        const size_t kNodes = 90000;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        // static inputs get their OWN backend buffer (see build_stage1_vggt
        // for why: the gallocr pool recycles their space mid-graph after the
        // last use, so "upload once" would not survive a second run())
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        // static uv tables for the conv heads: level grids and the full
        // resolution; aspect ratio = image w/h (pi3x conv_head convention)
        const int dims[3] = {Wp, 2 * Wp, 4 * Wp};
        const int dys[3] = {Hp, 2 * Hp, 4 * Hp};
        const float ar = (float)W / (float)H;
        for (int i = 0; i < 3; i++) {
            host_uv[i] = uv_table(dims[i], dys[i], ar);
            in_uv[i] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dims[i], dys[i],
                                          2, 1);
            ggml_set_input(in_uv[i]);
            in_uv_c[i] = in_uv[i];
        }
        host_uv[3] = uv_table(W, H, ar);
        in_uv[3] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 2, 1);
        ggml_set_input(in_uv[3]);
        in_uv_c[3] = in_uv[3];
        build_rope_rows_metric();
        in_cos_m = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 512 / nh_m, nh_m,
                                      Nagg * S, 1);
        in_sin_m = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 512 / nh_m, nh_m,
                                      Nagg * S, 1);
        ggml_set_input(in_cos_m);
        ggml_set_input(in_sin_m);
        return build_stage1_pi3x();
    }

    bool build_stage1_pi3x() {
        log_info("pi3x: creating graph inputs");
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        const int dh_l = C / nh;
        in_cos_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        in_sin_v = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, dh_l, nh, Nagg, S);
        ggml_set_input(in_cos_v);
        ggml_set_input(in_sin_v);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);

        // ---- encoder + decoder: identical to pi3 (register concat, 36
        // alternating blocks, last-two-concat) ----
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        ggml_tensor* patches = backbone_vggt(gctx, img);  // {C, P, S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(patches, "pi3x_patches");
#endif
        ggml_tensor* reg = w("dec.reg_token");
        ggml_tensor* reg_all = ggml_repeat(
                gctx,
                ggml_view_3d(gctx, reg, C, 5, 1, reg->nb[1], reg->nb[2], 0),
                ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, 5, S));
        ggml_tensor* tokens = ggml_concat(gctx, reg_all, patches, 1);
        ggml_tensor* h_penult = nullptr;
        for (int i = 0; i < m->meta.aa_depth; i++) {
            ggml_tensor* x;
            int T, B;
            if (i % 2 == 0) {
                x = tokens;
                T = Nagg;
                B = S;
            } else {
                x = ggml_reshape_3d(gctx, tokens, C, Nagg * S, 1);
                T = Nagg * S;
                B = 1;
            }
            x = block_v(gctx, x, "dec." + std::to_string(i), C, true, in_cos_v,
                        in_sin_v, T, B);
            if (i % 2 == 1) x = ggml_reshape_3d(gctx, x, C, Nagg, S);
            tokens = x;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE() && i <= 4)
                dump_node(tokens, ("pi3x_dec" + std::to_string(i)).c_str());
#endif
            if (i == m->meta.aa_depth - 2) h_penult = tokens;
        }
        ggml_tensor* hidden2 = ggml_concat(gctx, h_penult, tokens, 0);
        ggml_set_output(hidden2);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(hidden2, "pi3x_hidden2");
#endif

        // ---- heads ----
        ggml_tensor* pt = transformer_decoder(gctx, hidden2, "pdec", 1024);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(pt, "pi3x_pdec_out");
#endif
        auto pxy_z = conv_head(gctx, pt, "phead", nullptr, 2);
        ggml_tensor* xy = pxy_z[0];  // {W, H, 2, S}
        ggml_tensor* z = pxy_z[1];   // {W, H, 1, S}
        ggml_tensor* zc = ggml_exp(gctx, ggml_clamp(gctx, z, -1e30f, 15.0f));
        ggml_tensor* xc = ggml_cont(
                gctx, ggml_view_4d(gctx, xy, xy->ne[0], xy->ne[1], 1, S,
                                   xy->nb[1], xy->nb[2], xy->nb[3], 0));
        ggml_tensor* yc = ggml_cont(
                gctx, ggml_view_4d(gctx, xy, xy->ne[0], xy->ne[1], 1, S,
                                   xy->nb[1], xy->nb[2], xy->nb[3], xy->nb[2]));
        out_local = ggml_concat(gctx,
                                ggml_concat(gctx, ggml_mul(gctx, xc, zc),
                                            ggml_mul(gctx, yc, zc), 2),
                                zc, 2);  // {W, H, 3, S}

        ggml_tensor* cf = transformer_decoder(gctx, hidden2, "cdec", 1024);
        auto couts = conv_head(gctx, cf, "chead", nullptr, 1);
        out_confp = couts[0];  // {W, H, 1, S}

        ggml_tensor* cm = transformer_decoder(gctx, hidden2, "mdec", 512);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(cm, "pi3x_mdec_out");
#endif
        out_pose_raw = camera_head_pi3(gctx, cm);  // {12, 1, S}

        out_metric = metric_branch(gctx, hidden2);  // {1,1,1}
        ggml_set_output(out_local);
        ggml_set_output(out_confp);
        ggml_set_output(out_pose_raw);
        ggml_set_output(out_metric);

        const size_t kNodesV = 90000;
        graph = ggml_new_graph_custom(gctx, kNodesV, false);
        ggml_build_forward_expand(graph, out_local);
        ggml_build_forward_expand(graph, out_confp);
        ggml_build_forward_expand(graph, out_pose_raw);
        ggml_build_forward_expand(graph, out_metric);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        // give the static inputs their own buffer BEFORE the graph pool is
        // allocated, so gallocr skips them (they must survive across runs)
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("pi3x")) return false;
        log_info("pi3x: graph allocation done, uploading static inputs");
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        // decoder rope tables: WITHOUT these the decoder attention runs
        // position-free (q_rope all zeros), which silently degrades every
        // block and explodes by hidden2 (the root cause of the pi3x
        // "rot 24.85deg stable" symptom)
        ggml_backend_tensor_set(in_cos_v, host_cos_v.data(), 0,
                                host_cos_v.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_v, host_sin_v.data(), 0,
                                host_sin_v.size() * sizeof(float));
        for (int i = 0; i < 4; i++)
            ggml_backend_tensor_set(in_uv_c[i], host_uv[i].data(), 0,
                                    host_uv[i].size() * sizeof(float));
        ggml_backend_tensor_set(in_cos_m, host_cos_m.data(), 0,
                                host_cos_m.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_m, host_sin_m.data(), 0,
                                host_sin_m.size() * sizeof(float));
        log_info("graph built: %d nodes (pi3x)", ggml_graph_n_nodes(graph));
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        const auto t0 = std::chrono::steady_clock::now();
        if (!be.compute(graph, "forward")) return false;
        out.timing_ms["inference_total"] =
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            std::vector<float> tmp(ggml_nelements(dbg_nodes[i]));
            ggml_backend_tensor_get(dbg_nodes[i], tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
#endif
        const int Ho = H, Wo = W;
        auto fetch = [&](ggml_tensor* t, int ch, std::vector<float>& dst) {
            std::vector<float> tmp((size_t)Wo * Ho * ch * S);
            ggml_backend_tensor_get(t, tmp.data(), 0,
                                    tmp.size() * sizeof(float));
            dst.resize((size_t)S * Ho * Wo * ch);
            for (int s = 0; s < S; s++)
                for (int hh = 0; hh < Ho; hh++)
                    for (int ww = 0; ww < Wo; ww++)
                        for (int c = 0; c < ch; c++)
                            dst[(((size_t)s * Ho + hh) * Wo + ww) * ch + c] =
                                    tmp[(size_t)ww + (size_t)Wo * hh +
                                        (size_t)Wo * Ho * c +
                                        (size_t)Wo * Ho * ch * s];
        };
        // metric scale = exp(raw)
        float mraw = 0.0f;
        ggml_backend_tensor_get(out_metric, &mraw, 0, sizeof(float));
        out.metric_scale = std::exp(mraw);

        fetch(out_local, 3, out.local_points);
        for (size_t i = 0; i < out.local_points.size(); i++)
            out.local_points[i] *=
                    out.metric_scale;  // official: local x metric

        // pi3x depth: z of the (metric) local pointmap — same contract as
        // pi3, result_depth = camera-frame z (aicore/multi_view_recon_capi.h).
        out.depth.resize((size_t)S * Ho * Wo);
        for (size_t i = 0; i < out.depth.size(); ++i)
            out.depth[i] = out.local_points[3 * i + 2];

        fetch(out_confp, 1, out.conf);  // continuous quality
        // raw camera params -> host SVD orthogonalization + 4x4 poses;
        // translations are converted to metric like the official forward
        out.pose_raw.resize((size_t)12 * S);
        ggml_backend_tensor_get(out_pose_raw, out.pose_raw.data(), 0,
                                (size_t)12 * S * sizeof(float));
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            float pose16[16];
            pi3_svd_pose(&out.pose_raw[(size_t)12 * s], pose16);
            pose16[3] *= out.metric_scale;
            pose16[7] *= out.metric_scale;
            pose16[11] *= out.metric_scale;
            for (int i = 0; i < 16; i++)
                out.camera_poses[(size_t)16 * s + i] = pose16[i];
        }
        // global points: camera_poses @ homogenize(local_points) (metric)
        out.world_points.assign((size_t)S * Ho * Wo * 3, 0.0f);
        for (int s = 0; s < S; s++) {
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int h = 0; h < Ho; h++) {
                for (int w2 = 0; w2 < Wo; w2++) {
                    const size_t o = (((size_t)s * Ho + h) * Wo + w2) * 3;
                    const float x = out.local_points[o];
                    const float y = out.local_points[o + 1];
                    const float z = out.local_points[o + 2];
                    for (int r = 0; r < 3; r++)
                        out.world_points[o + r] =
                                R[r * 4 + 0] * x + R[r * 4 + 1] * y +
                                R[r * 4 + 2] * z + R[r * 4 + 3];
                }
            }
        }
        return true;
    }
};

static RegisterBuilder g_reg_pi3x("pi3x", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Pi3XImpl());
});

// -----------------------------------------------------------------
// The Pi4 builder (yyfz233/Pi4, general.architecture="pi4"): port of the
// upstream MultiViewRecon Pi4Impl generic host path (current upstream main
// 4d95fea5, src/vggt_graph.cpp). Three F32 graphs:
//   main  encoder (18 blocks, periodic rope from the enc.periods buffer, block
//         11/17 taps -> enc.projection) -> geometry decoder (16 steps of a
//         frame block + a global block, TimeGates + grid rope) -> camera
//         head (projects + head_depth Block(768, 12) + res_conv + avgpool +
//         mlps, raw [t | rot]) + metric head (scale token cross-attends all
//         patch tokens, exp). Default 512x512, patch 16;
//   A      per frame: point head conv pyramid (rays_x, rays_y, log_depth),
//         confidence head (logits), refiner condition;
//   B      per frame per iteration: DepthRefiner SparseUNet over the active
//         4D (row, col, zbin) slots. The connectivity is built on the host
//         (build_refiner_slots / fill_refiner_indices); the graph is rebuilt
//         only when an active set exceeds its capacity (gb_caps).
// Output contract: conf = sigmoid probability; local_points = [ray*depth |
// depth] in METRIC units (the metric head's scale multiplies translations
// and points alike); depth = local z.
// Not ported: the tracking head's RAFT stage, the F16 activation islands,
// the Vulkan refiner kernels and every environment switch of the reference.
// The CUDA refiner fast path (device index build, fused submconv/pool) IS
// ported (ggml patch 0038); it is selected by runtime facts only.
namespace {

// Pi4 grid rope (layers.py): freqs 100^(-2j/32), integer positions (+1
// base, prefix rows at 0). Row layout for one head: [a(16) | a(16)]; the
// rotate pairs are (i, i+16) inside each 32-wide half (rope_grid splits the
// 64-wide head into a y half and an x half).
void build_grid_rope_half(int Hp,
                          int Wp,
                          int prefix_rows,
                          int axis,
                          std::vector<float>& cos_out,
                          std::vector<float>& sin_out) {
    const int T = prefix_rows + Hp * Wp;
    cos_out.assign((size_t)T * 32, 0.0f);
    sin_out.assign((size_t)T * 32, 0.0f);
    for (int t = 0; t < T; t++) {
        const int coord = (t < prefix_rows)
                                  ? 0
                                  : ((axis == 0 ? (t - prefix_rows) / Wp
                                                : (t - prefix_rows) % Wp) +
                                     1);
        float* crow = &cos_out[(size_t)t * 32];
        float* srow = &sin_out[(size_t)t * 32];
        for (int j = 0; j < 16; j++) {
            const double a = (double)coord * std::pow(100.0, -(double)j / 16.0);
            crow[j] = crow[j + 16] = (float)std::cos(a);
            srow[j] = srow[j + 16] = (float)std::sin(a);
        }
    }
}

// Replicate per-token rows (h32 wide) to the {h32, heads, T, B} layout
// rope_apply consumes (flat row = (b*T + t)*heads + h).
void spread_heads(int h32,
                  int heads,
                  int T,
                  int B,
                  const std::vector<float>& tok_rows,
                  std::vector<float>& out) {
    out.assign((size_t)h32 * heads * T * B, 0.0f);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int h = 0; h < heads; h++) {
                float* dst = &out[(((size_t)b * T + t) * heads + h) * h32];
                memcpy(dst, &tok_rows[(size_t)t * h32], h32 * sizeof(float));
            }
}

// The official pi4 runs its F32 GEMMs with strict operands (torch
// allow_tf32=false); the CUDA handle default TF32 rounds F32 inputs to a
// 10-bit mantissa and the drift outgrows the parity budget at large S
// (measured S=88 bound_ratio 6.01). Tag every F32xF32 matmul so the cuBLAS
// fallthrough keeps strict F32 (GGML_HINT_F32_NO_TF32, patches 0054/0055);
// kernel routing and the other backends are unchanged.
void tag_f32_no_tf32(ggml_cgraph* graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        ggml_tensor* node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT &&
            node->src[0]->type == GGML_TYPE_F32 &&
            node->src[1]->type == GGML_TYPE_F32) {
            ggml_mul_mat_set_hint(node, GGML_HINT_F32_NO_TF32);
        }
    }
}

}  // namespace

struct VGGTRuntime::Pi4Impl final : VGGTRuntime::Impl {
    static constexpr int kPrefix =
            5;  // encoder prefix / decoder register tokens per frame
    // hard cap of the level-0 bin span (would need a depth range > e^4)
    static constexpr int kRefinerZDomain = 1024;
    // Keys A=-0.75 bicubic kernel (torch F.interpolate antialias=False)
    static float cubic_w_nonaa(float t) {
        const float at = std::fabs(t);
        if (at <= 1.0f) return (1.25f * at - 2.25f) * at * at + 1.0f;
        if (at < 2.0f) return ((-0.75f * at + 3.75f) * at - 6.0f) * at + 3.0f;
        return 0.0f;
    }

    // Opt into CUDA dequant staging (see the hook comment in Impl): pi4's
    // deep stack + massive activations chaotically amplify MMQ's q8_1
    // activation-quantization noise. The CPU side stages the Hiera encoder
    // blocks only ("enc." would also stage the encoder->decoder projection).
    bool dequant_quant_on_cuda() const override { return true; }
    std::vector<const char*> cpu_dequant_prefixes() const override {
        return {"enc.blocks"};
    }

    int Nd = 0;  // decoder tokens per frame (5 + P)
    // Query split for the long-KV global attention on Metal; selected at
    // runtime from the measured FA rate by select_fa_query_chunks().
    int fa_query_chunks = 16;
    int N0 = 0;  // level-0 refiner slots = H*W
    int Hl[5] = {0, 0, 0, 0, 0}, Wl[5] = {0, 0, 0, 0, 0};  // grid dims (H>>l)
    // reachable dims: child coord = parent >> 1, so an odd parent dim leaves
    // child coords one past the Hl grid; the direct-address table is indexed
    // by these (a Wl pitch would alias cells into the next row on odd grids)
    int Rh[5] = {0, 0, 0, 0, 0}, Rw[5] = {0, 0, 0, 0, 0};

    // main-graph inputs (rope tables) and outputs
    ggml_tensor* in_cos_enc = nullptr;  // {dh, nh, Nenc, S} periodic rotary
    ggml_tensor* in_sin_enc = nullptr;
    ggml_tensor* in_cos_fy = nullptr;  // decoder grid rope y {32, nh, Nd, S}
    ggml_tensor* in_sin_fy = nullptr;
    ggml_tensor* in_cos_fx = nullptr;
    ggml_tensor* in_sin_fx = nullptr;
    ggml_tensor* in_cos_my = nullptr;  // camera rope y {32, 12, Nd, S}
    ggml_tensor* in_sin_my = nullptr;
    ggml_tensor* in_cos_mx = nullptr;
    ggml_tensor* in_sin_mx = nullptr;
    ggml_tensor* in_cos_sy = nullptr;  // metric k rope y {32, 12, S*P, 1}
    ggml_tensor* in_sin_sy = nullptr;
    ggml_tensor* in_cos_sx = nullptr;
    ggml_tensor* in_sin_sx = nullptr;
    ggml_tensor* in_cos_qy = nullptr;  // metric q rope y {32, 12, 1, 1}
    ggml_tensor* in_sin_qy = nullptr;
    ggml_tensor* in_cos_qx = nullptr;
    ggml_tensor* in_sin_qx = nullptr;
    ggml_tensor* out_pose_raw4 = nullptr;  // {12, 1, S} raw [t | rot]
    ggml_tensor* out_scale = nullptr;      // {1, 1, 1} exp(scale logits)
    ggml_tensor* out_geom = nullptr;       // {C, P, S} decoder patch tokens
    ggml_tensor* out_motion = nullptr;     // {C, P, S} motion tokens (tracking)
    std::vector<float> host_cos_enc, host_sin_enc;
    std::vector<float> host_cos_fy, host_sin_fy, host_cos_fx, host_sin_fx;
    std::vector<float> host_cos_my, host_sin_my, host_cos_mx, host_sin_mx;
    std::vector<float> host_cos_sy, host_sin_sy, host_cos_sx, host_sin_sx;
    std::vector<float> host_cos_qy, host_sin_qy, host_cos_qx, host_sin_qx;
    std::vector<float> host_uv[5];  // pyramid coords {Wl, Hl, 2}

    // graph A: own context / buffer / galloc; inputs live in actx so the
    // per-frame token upload is a plain tensor_set
    ggml_context* actx = nullptr;
    ggml_backend_buffer_t abuf = nullptr;
    ggml_gallocr_t agalloc = nullptr;
    ggml_cgraph* graph_a = nullptr;
    // Graph A runs a_batch frames per compute (S > 8 -> 8) so the per-frame
    // launch/encoding overhead is amortized and the conv GEMMs keep the
    // device busy; the last chunk pads with copies of its last valid frame.
    int a_batch = 1;
    ggml_tensor* a_tok = nullptr;    // {C, P, a_batch} frame tokens
    ggml_tensor* in_eps4 = nullptr;  // {1,1,1,1} 1e-5f for gn_vk (per graph)
    ggml_tensor* a_uv[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* a_uvb[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* a_rays_ld = nullptr;  // {W, H, 3, a_batch}
    ggml_tensor* a_conf = nullptr;     // {W, H, 1, a_batch} logits
    ggml_tensor* a_cond = nullptr;     // {Wp, Hp, 512, a_batch}
    double build_ms_a = 0.0;

    // ---- tracking head: official chunked schedule ----
    // Official tracking.py keeps features/hidden/flow/tokens on the host and
    // runs the static tracker, every spatial block, the decode and the convex
    // upsampling on 8-frame chunks and the cross-view blocks on 64-patch
    // chunks. Each stage below is ONE static graph over ONE chunk; every stage
    // graph shares a single gallocr (every run re-plans the shared scratch so
    // the device never holds more than one chunk's intermediates). The
    // persistent tracker state lives in device tensors (t1_*) in query-first
    // slot order (slot 0 = query frame) so stage graphs read and write it
    // through re-bindable views and in-graph copies without host round-trips;
    // only the motion tokens / images enter and the per-iteration flow (for
    // the host warp-index build) and final upsampled fields leave the device.
    // Metal batches more frames/patches per stage graph to amortize its
    // dispatch cost; CUDA/Vulkan/CPU keep the upstream small batches so the
    // separate tracker arena and device-resident state fit a 24 GB card.
    static constexpr int kMetalTrkFrameChunk = 32;
    static constexpr int kMetalTrkPatchChunk = 384;
    static constexpr int kTrkFrameChunk = 8;
    static constexpr int kTrkPatchChunk = 64;
    struct TrkStage {
        ggml_context* ictx = nullptr;
        ggml_context* ctx = nullptr;
        ggml_cgraph* graph = nullptr;
        ggml_backend_buffer_t ibuf = nullptr;
        std::vector<ggml_tensor*> in;     // chunk inputs (set_input)
        std::vector<ggml_tensor*> out;    // chunk outputs (set_output)
        std::vector<ggml_tensor*> owned;  // scratch tensors of the last run
        // Views into persistent device state whose byte offset is re-bound
        // to the chunk's first slot (offset = s0 * per_slot) before each run.
        struct View {
            ggml_tensor* t;
            size_t per_slot;
        };
        std::vector<View> views;
        std::string name;  // stage tag (logs)
        int frames = 0;    // frame slots the stage graph covers (diagnostics)
        ggml_gallocr_t arena = nullptr;  // galloc holding the stage compute
    };
    ggml_gallocr_t trk_alloc = nullptr;  // shared by all stage graphs
    ggml_context* t1ictx = nullptr;      // stage-shared persistent state
    ggml_backend_buffer_t t1ibuf = nullptr;
    ggml_tensor* t1_feat = nullptr;    // {64, N+1} features + zero row
    ggml_tensor* t1_pos = nullptr;     // {384, Pt, 1} interpolated pos rows
    ggml_tensor* t1_zero2 = nullptr;   // {2, 1} convex sentinel row
    ggml_tensor* t1_hidden = nullptr;  // {64, Npix, S}
    ggml_tensor* t1_flow = nullptr;    // {2, Npix, S}
    ggml_tensor* t1_tok[2] = {nullptr, nullptr};  // {384, Pt, S}
    ggml_tensor* t1_taps[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* t1_widx[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* t1_wwgt[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* t1_cidx[9] = {};   // chunk-local neighbor rows
    ggml_tensor* t1_img = nullptr;  // {W, H, 3, S} when q != 0
    // small standalone copy graphs (image rotation for q != 0; tap snapshots)
    ggml_context* trk_rot_ctx = nullptr;
    ggml_cgraph* g_trk_rot = nullptr;
    ggml_context* trk_tapctx = nullptr;
    ggml_cgraph* g_trk_tap[2] = {nullptr, nullptr};
    // stage graphs; frame-chunk variant 0 = full 8-frame chunk, 1 = remainder
    TrkStage st_t0[2];     // in: mtok {C,P,Sc} -> cpy into t1_feat chunk view
    TrkStage st_h0[2];     // per-chunk hidden0 -> cpy into t1_hidden chunk view
    TrkStage st_fw[6][2];  // FWk -> token cpy into t1_tok[0] (+ mid tap cpy)
    TrkStage st_tb[6];     // t1_tok[0] -> patch-chunk cpys into t1_tok[1]
    TrkStage st_dec[2];  // final iteration: hidden/flow cpys + convex upsampled
    TrkStage
            st_dec_mid[2];  // iterations 0-3: hidden/flow cpys only (the convex
                            // upsampling outputs are only read on iteration 4)
    int h2 = 0, w2 = 0, Npix = 0, Ntot = 0, Pt = 0;  // tracking grid sizes
    // host-side working state (warp indices, per-iteration flow, final fields)
    std::vector<float> trk_flow, trk_mtok_rot;
    std::vector<int32_t> widx[4];
    std::vector<float> wwgt[4];
    std::vector<int32_t> cidx[9];
    std::vector<float> pos_rows;

    // ---- motion mask head: frame-batched static graph ----
    // MotionMask has no cross-frame coupling, so mm_batch frames run per
    // compute (S > 8 -> 8, last chunk padded with its last valid frame) to
    // amortize the launch/encoding overhead of the 1240-node graph. Window
    // partition/unpartition are STATIC host index tables (get_rows); padded
    // window slots gather the zero row.
    int mm_batch = 1;
    ggml_context* mmictx = nullptr;
    ggml_context* mmctx = nullptr;
    ggml_cgraph* graph_mm = nullptr;
    ggml_backend_buffer_t mmibuf = nullptr;
    ggml_gallocr_t mmalloc = nullptr;
    ggml_tensor* mm_img = nullptr;   // {1024,1024,3,mm_batch} normalized RGB
    ggml_tensor* mm_mtok = nullptr;  // {C,P,mm_batch} motion tokens
    ggml_tensor* mm_pos = nullptr;   // {256,256,96,1} bicubic pos + tile
    // per-dimension zero row {dim,1,mm_batch} (padding sentinel)
    ggml_tensor* mm_zero_d[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* mm_pa = nullptr;   // partition 256/win8  {65536} i32
    ggml_tensor* mm_pb = nullptr;   // partition 128/win4  {16384}
    ggml_tensor* mm_pc = nullptr;   // partition 64/win14  {4900} pad70
    ggml_tensor* mm_pd = nullptr;   // partition 32/win7   {1225} pad35
    ggml_tensor* mm_ua0 = nullptr;  // unpartition 256/win8 {65536}
    ggml_tensor* mm_ua = nullptr;   // unpartition 128/win4 {16384}
    ggml_tensor* mm_ub = nullptr;   // unpartition 64/win2  {4096}
    ggml_tensor* mm_uc = nullptr;   // unpartition 64/win14 {4096} crop
    ggml_tensor* mm_ud = nullptr;   // unpartition 32/win7  {1024} crop
    ggml_tensor* mm_out = nullptr;  // {W,H,1,1} mask logits
    std::vector<float> mm_pos_rows;
    std::vector<int32_t> mm_pidx[4], mm_uidx[5];

    // graph B: rebuilt lazily in run(); widths follow the data-dependent
    // active sets and survive free_graph_b through gb_caps within one run
    // (reset at the start of every run: see run())
    ggml_context* bctx = nullptr;
    ggml_context* bctxg = nullptr;
    ggml_backend_buffer_t bbuf = nullptr;
    ggml_gallocr_t bgalloc = nullptr;
    ggml_cgraph* graph_b = nullptr;
    int gb_caps[5] = {-1, -1, -1, -1, -1};
    ggml_tensor* b_feat = nullptr;       // {3, N0} [dx, dy, log_depth]
    ggml_tensor* b_cond = nullptr;       // {512, Hp*Wp}
    ggml_tensor* b_idx[5] = {};          // submconv neighbors {cap*27}
    ggml_tensor* b_pool_idx[4][8] = {};  // pool member slots
    ggml_tensor* b_pool_inv[4] = {};     // {1, cap} 1/count
    ggml_tensor* b_up_idx[4] = {};       // target -> parent slots
    ggml_tensor* b_cond_idx = nullptr;   // bottleneck condition slots
    ggml_tensor* zero_row_b[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    ggml_tensor* b_residual = nullptr;  // {1, N0}
    double build_ms_b = 0.0;

    // ---- CUDA refiner fast path (ggml patch 0038) ----
    // augcpy: persistent sentinel-padded activation buffers {C, cap+1}; the
    // f32->f16 conversion IS the copy into the padded buffer (no cast+concat).
    // The up path's gather source has the NEXT level's width, so it owns
    // separate buffers (sharing would move the zero row under the other use).
    bool augcpy = false;
    ggml_tensor* aug16_b[5] = {};
    ggml_tensor* aug32_b[4] = {};
    ggml_tensor* aug16u_b[4] = {};
    ggml_tensor* aug32u_b[4] = {};

    // Device-index procs resolved through the CUDA registry: the backend is a
    // dlopen'd module (GGML_BACKEND_DL), so libAICore cannot link its symbols.
    struct RefinerApi {
        bool tried = false, ok = false;
        void* (*stream)(ggml_backend_t) = nullptr;
        void (*bins_raw)(const ggml_cuda_refiner_idx*, void*) = nullptr;
        void (*bins_sub)(const ggml_cuda_refiner_idx*, void*) = nullptr;
        void (*pool_level)(const ggml_cuda_refiner_idx*,
                           int,
                           int,
                           void*) = nullptr;
        void (*fill)(const ggml_cuda_refiner_idx*, void*) = nullptr;
        bool (*bias_foldable)(int64_t, int64_t, int64_t) = nullptr;
        void (*release_temp)(void*) = nullptr;
    } rapi;

    // Device scratch for the index kernels, allocated ONCE at the hard cap
    // (N0 slots / Hl*Wl*1024 cells) as ggml tensors in a dedicated backend
    // buffer: libAICore does not link the CUDA runtime, so uploads/readbacks/
    // clears go through ggml_backend_tensor_set/get/memset and the kernels'
    // stream is fenced with ggml_backend_synchronize. Survives graph-B
    // rebuilds (the slot phase runs before the capacity decision).
    struct GpuIdxScratch {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *ld = nullptr, *rx = nullptr, *ry = nullptr;
        ggml_tensor *bins = nullptr, *pool_cnt = nullptr, *n_alive = nullptr,
                    *bminmax = nullptr, *ft_count = nullptr;
        ggml_tensor *slot_r[5] = {}, *slot_c[5] = {}, *slot_z[5] = {};
        ggml_tensor* da_slot[4] = {};
        ggml_tensor *ft[4] = {}, *ft_keys[4] = {}, *ft_vals[4] = {};
        void* cub_temp = nullptr;   // module-owned (cudaMalloc inside the pool
        size_t cub_temp_bytes = 0;  // launcher); released via release_temp
        bool xy_valid = false;      // rx/ry uploaded for the current view
        bool ensure(ggml_backend_t backend,
                    int N0,
                    const int Hl[5],
                    const int Wl[5]) {
            if (buf) return true;
            ctx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
            if (!ctx) return false;
            ld = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N0);
            rx = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N0);
            ry = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N0);
            bins = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            pool_cnt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            n_alive = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 5);
            bminmax = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
            ft_count = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
            for (int l = 0; l < 5; l++) {
                slot_r[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
                slot_c[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
                slot_z[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            }
            for (int l = 0; l < 4; l++) {
                const int64_t cells =
                        (int64_t)Hl[l + 1] * Wl[l + 1] * kRefinerZDomain;
                da_slot[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cells);
                ft[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
                ft_keys[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
                ft_vals[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            }
            buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) {
                ggml_free(ctx);
                ctx = nullptr;
                return false;
            }
            return true;
        }
        void release(void (*free_temp)(void*)) {
            if (free_temp && cub_temp) free_temp(cub_temp);
            cub_temp = nullptr;
            cub_temp_bytes = 0;
            xy_valid = false;
            if (buf) {
                ggml_backend_buffer_free(buf);
                buf = nullptr;
            }
            if (ctx) {
                ggml_free(ctx);
                ctx = nullptr;
            }
            ld = rx = ry = nullptr;
            bins = pool_cnt = n_alive = bminmax = ft_count = nullptr;
            for (int l = 0; l < 5; l++)
                slot_r[l] = slot_c[l] = slot_z[l] = nullptr;
            for (int l = 0; l < 4; l++) {
                da_slot[l] = nullptr;
                ft[l] = ft_keys[l] = ft_vals[l] = nullptr;
            }
        }
    } gidx;
    // The device da_slot addresses cells with the Wl[l] grid stride; the host
    // table uses the reachable Rw[l] stride. They agree only when every pool
    // parent grid is even (H/2^l exact for l=0..3), i.e. H,W multiples of 16
    // (pi4's patch size — every production input satisfies this). Odd grids
    // keep the host index path.
    //
    // Every backend gate in this file compares the lease device name through
    // ggml_common::to_lower: aicore::runtime::canonical_device_id normalizes
    // the lease identity to a lowercase family id ("cuda", "vulkan", "cpu"),
    // so a raw `be.name.rfind("CUDA", 0)` silently matches nothing and turns
    // the whole CUDA/Vulkan tier off.
    bool cuda_refiner() const {
        return ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 &&
               H % 16 == 0 && W % 16 == 0;
    }

    // ---- Vulkan refiner fast path (ACV 0043-0049) ----
    // Procs resolved through the Vulkan registry: the backend is a dlopen'd
    // module (GGML_BACKEND_DL), so libAICore cannot link its symbols. The
    // fused entry points fold the reducer init / bminmax / n_all transfers
    // into the kernels' own submits (2 fences for the slots phase, 1 for
    // the fill, against the host path's fill + full index upload).
    struct VkRefinerApi {
        bool tried = false, ok = false;
        void (*bins_fused)(ggml_backend_t,
                           const ggml_tensor*,
                           ggml_tensor*,
                           ggml_tensor*,
                           void*) = nullptr;
        void (*chain_fused)(ggml_backend_t,
                            const ggml_tensor*,
                            ggml_vk_refiner_chain_level*,
                            const ggml_vk_refiner_chain_params*,
                            const ggml_tensor*,
                            void*,
                            size_t) = nullptr;
        void (*fill)(ggml_backend_t, const ggml_vk_refiner_fill_io*) = nullptr;
        ggml_custom_op_t submconv_tc = nullptr;
    } vapi;

    // Device scratch for the Vulkan index kernels, allocated ONCE at the
    // hard cap (Rh[l]*Rw[l]*1024 cells per level) in a dedicated backend
    // buffer: survives graph-B rebuilds (the slots phase runs before the
    // capacity decision). An alloc failure latches the host path.
    struct VkIdxScratch {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *ld = nullptr, *bins = nullptr, *bminmax = nullptr,
                    *pcnt = nullptr, *bsum = nullptr, *boff = nullptr,
                    *flags = nullptr, *n_all = nullptr;
        ggml_tensor *da[4] = {}, *xyz[4] = {}, *cnt[4] = {}, *pidx[4] = {},
                    *n[4] = {};
        bool failed = false;
        bool ensure(ggml_backend_t backend, int N0, const int64_t cells[4]) {
            if (buf) return true;
            if (failed) return false;
            ctx = ggml_init({ggml_tensor_overhead() * 40, nullptr, true});
            if (!ctx) {
                failed = true;
                return false;
            }
            ld = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N0);
            bins = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            bminmax = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
            for (int l = 0; l < 4; l++) {
                da[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cells[l]);
                xyz[l] =
                        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)3 * N0);
                cnt[l] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
                pidx[l] =
                        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)8 * N0);
            }
            // ONE readback block: n[l] is a 1-element window at byte 16*l
            // (16-byte slots keep every out_n storage-buffer aligned; the
            // chain binds each as a storage buffer). The host reads n_alive
            // at int index 4*l of the fused readback.
            n_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16);
            for (int l = 0; l < 4; l++)
                n[l] = ggml_view_1d(ctx, n_all, 1, (size_t)l * 16);
            const int nb = (N0 + 255) / 256;
            bsum = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb);
            boff = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb + 1);
            flags = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            pcnt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N0);
            buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) {
                ggml_free(ctx);
                ctx = nullptr;
                failed = true;
                return false;
            }
            return true;
        }
        void release() {
            if (buf) {
                ggml_backend_buffer_free(buf);
                buf = nullptr;
            }
            if (ctx) {
                ggml_free(ctx);
                ctx = nullptr;
            }
            ld = bins = bminmax = pcnt = nullptr;
            bsum = boff = flags = n_all = nullptr;
            for (int l = 0; l < 4; l++)
                da[l] = xyz[l] = cnt[l] = pidx[l] = n[l] = nullptr;
        }
    } vidx;
    // The chain carries the reachable dims Rh/Rw (ceil-compounded), so odd
    // grids are native here — no CUDA-style 16-alignment constraint.
    bool vk_refiner() const {
        return ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0;
    }

    // host refiner state (rebuilt per frame per iteration)
    struct DACell {
        uint32_t gen;
        int slot;
    };
    // direct-address (r, c, z) -> slot tables for levels 1-4 (the official
    // FlexGEMM neighbour cache is a hashmap; the z domain is bounded so a
    // dense table + generation stamp replaces hashing and clearing).
    // Indexed with the zcap[l] stride (the largest zdom[l] seen so far), so
    // the table only grows when a wider depth span appears; a shrinking
    // span reuses the allocation unchanged.
    std::vector<DACell> da_table[5];
    int zdom[5] = {0, 0, 0, 0, 0};
    int zcap[5] = {0, 0, 0, 0, 0};
    uint32_t da_gen = 0;
    struct SlotRCZ {
        int r, c, z;
    };
    struct PoolMember {
        int p[8];
    };
    std::vector<int> slot_z0;                 // level-0 dense pixel z
    std::vector<SlotRCZ> slot14[5];           // levels 1-4 packed coords
    std::vector<PoolMember> pool_members[4];  // child slot -> 8 parents
    std::vector<int> up_map[4];               // parent slot -> child slot
    std::vector<int> pool_cnt;  // member count per slot (shared across levels)
    std::vector<int> bins_scratch, blk_min, blk_max;
    int n_alive[5] = {0, 0, 0, 0, 0};
    std::vector<int> ref_pidx[4][8];  // pool members (sentinel = gb_caps[l])
    std::vector<float> ref_pinv[4];   // 1/count per pooled slot
    std::vector<int> ref_conv[5];     // submconv im2col indices [t*27+k]
    std::vector<int> ref_up[4];       // nearest-upsample parent slots
    std::vector<int> ref_cond;        // bottleneck condition gather
    std::vector<float> ref_feat;      // {3, N0} [rays_x | rays_y | log_depth]
    // Metal unified-memory buffers are host-writable: fill the graph-B index
    // tensors in place instead of staging host vectors and uploading them.
    bool direct_refiner_fill = false;
    bool ref_direct_active = false;

    int find_slot(int l, int r, int c, int z) const {
        if (r < 0 || r >= Hl[l] || c < 0 || c >= Wl[l] || z < 0 || z >= zdom[l])
            return -1;
        if (l == 0) {
            // dense pixel grid: slot = pixel index iff its bin matches
            const int p = r * W + c;
            return slot_z0[p] == z ? p : -1;
        }
        const DACell& cell = da_table[l][((size_t)r * Rw[l] + c) * zcap[l] + z];
        return cell.gen == da_gen ? cell.slot : -1;
    }

    // Metal F16 fused rotary custom op helpers (periodic and grid).  The
    // decomposed rope graph issues 7-15 small elementwise nodes with
    // 16/32-wide rows per head-token and costs ~15% of the backbone graph;
    // the custom kernel keeps the exact per-op half rounding.
    bool rope_metal_f16() const {
        return ggml_common::to_lower(be.name).rfind("metal", 0) == 0;
    }
    // Non-Metal sequential graphs (main backbone, point head, motion mask and
    // tracker stages) can reuse the main graph's resident galloc buffer when
    // their plan fits inside it; this avoids several extra resident arenas on
    // 24 GB CUDA/Vulkan cards. Metal keeps separate arenas because its
    // host-mapped main outputs stay live across the tracker/motion-mask pass.
    size_t graph_plan_bytes(ggml_cgraph* g) const {
        if (g == nullptr) return SIZE_MAX;
        ggml_gallocr_t probe = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        if (probe == nullptr) return SIZE_MAX;
        size_t need = 0;
        ggml_gallocr_reserve_n_size(probe, g, nullptr, nullptr, &need);
        ggml_gallocr_free(probe);
        return need;
    }
    bool graph_fits_main_arena(ggml_cgraph* g,
                               size_t* plan_bytes = nullptr) const {
        if (rope_metal_f16() || galloc == nullptr) return false;
        const size_t main_bytes = ggml_gallocr_get_buffer_size(galloc, 0);
        if (main_bytes == 0) return false;
        const size_t need = graph_plan_bytes(g);
        if (need > main_bytes) return false;
        if (plan_bytes != nullptr) *plan_bytes = need;
        return true;
    }
    ggml_tensor* rope_periodic_f16(ggml_context* ctx,
                                   ggml_tensor* x,
                                   int dh_l,
                                   ggml_tensor* cos_rows,
                                   ggml_tensor* sin_rows) const {
        if (rope_metal_f16() && x->type == GGML_TYPE_F16 &&
            cos_rows->type == GGML_TYPE_F16 &&
            sin_rows->type == GGML_TYPE_F16 && ggml_is_contiguous(x) &&
            ggml_is_contiguous(cos_rows) && ggml_is_contiguous(sin_rows) &&
            cos_rows->ne[0] == x->ne[0] && cos_rows->ne[1] == x->ne[1] &&
            cos_rows->ne[2] == x->ne[2] && cos_rows->ne[3] == x->ne[3] &&
            sin_rows->ne[0] == x->ne[0] && sin_rows->ne[1] == x->ne[1] &&
            sin_rows->ne[2] == x->ne[2] && sin_rows->ne[3] == x->ne[3] &&
            (x->ne[0] % 2) == 0) {
            ggml_tensor* args[3] = {x, cos_rows, sin_rows};
            ggml_tensor* r = ggml_custom_4d(
                    ctx, GGML_TYPE_F16, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                    args, 3, nullptr, GGML_N_TASKS_MAX, nullptr);
            ggml_set_name(r, "acv_pi4_rope");
            if (ggml_backend_supports_op(be.handle, r)) return r;
        }
        return rope_apply(ctx, x, dh_l, cos_rows, sin_rows);
    }

    // grid rope over a {64, nh, T, B} tensor: two rope_apply(32) half
    // rotations (y half dims 0..31, x half dims 32..63) concatenated back.
    ggml_tensor* rope_grid(ggml_context* ctx,
                           ggml_tensor* x,
                           ggml_tensor* cos_y,
                           ggml_tensor* sin_y,
                           ggml_tensor* cos_x,
                           ggml_tensor* sin_x) const {
        if (rope_metal_f16() && x->type == GGML_TYPE_F16 &&
            cos_y->type == GGML_TYPE_F16 && sin_y->type == GGML_TYPE_F16 &&
            cos_x->type == GGML_TYPE_F16 && sin_x->type == GGML_TYPE_F16 &&
            ggml_is_contiguous(x) && ggml_is_contiguous(cos_y) &&
            ggml_is_contiguous(sin_y) && ggml_is_contiguous(cos_x) &&
            ggml_is_contiguous(sin_x) && x->ne[0] == 64 && cos_y->ne[0] == 32 &&
            sin_y->ne[0] == 32 && cos_x->ne[0] == 32 && sin_x->ne[0] == 32 &&
            cos_y->ne[1] == x->ne[1] && cos_y->ne[2] == x->ne[2] &&
            cos_y->ne[3] == x->ne[3] && sin_y->ne[1] == x->ne[1] &&
            sin_y->ne[2] == x->ne[2] && sin_y->ne[3] == x->ne[3] &&
            cos_x->ne[1] == x->ne[1] && cos_x->ne[2] == x->ne[2] &&
            cos_x->ne[3] == x->ne[3] && sin_x->ne[1] == x->ne[1] &&
            sin_x->ne[2] == x->ne[2] && sin_x->ne[3] == x->ne[3]) {
            ggml_tensor* args[5] = {x, cos_y, sin_y, cos_x, sin_x};
            ggml_tensor* r = ggml_custom_4d(
                    ctx, GGML_TYPE_F16, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                    args, 5, nullptr, GGML_N_TASKS_MAX, nullptr);
            ggml_set_name(r, "acv_pi4_rope");
            if (ggml_backend_supports_op(be.handle, r)) return r;
        }
        const int64_t R = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2d = ggml_reshape_2d(ctx, x, x->ne[0], R);
        // lean path (upstream lev17, the reference DEFAULT): no cont on the
        // half views and none after the concat — same per-op F16 rounding
        // contract as rope_apply above.
        ggml_tensor* cy2 = ggml_reshape_2d(ctx, cos_y, 32, R);
        ggml_tensor* sy2 = ggml_reshape_2d(ctx, sin_y, 32, R);
        ggml_tensor* cx2 = ggml_reshape_2d(ctx, cos_x, 32, R);
        ggml_tensor* sx2 = ggml_reshape_2d(ctx, sin_x, 32, R);
        ggml_tensor* h1 = ggml_view_2d(ctx, x2d, 32, R, x2d->nb[1], 0);
        ggml_tensor* h2 = ggml_view_2d(ctx, x2d, 32, R, x2d->nb[1],
                                       32 * ggml_type_size(x->type));
        ggml_tensor* ry = rope_half(ctx, h1, 32, cy2, sy2);
        ggml_tensor* rx = rope_half(ctx, h2, 32, cx2, sx2);
        return ggml_reshape_4d(ctx, ggml_concat(ctx, ry, rx, 0), x->ne[0],
                               x->ne[1], x->ne[2], x->ne[3]);
    }

    // Pi4 conv on Metal: pass the F16-im2col flag to parity_conv_2d for the
    // quantized / F16 weights the mul_mm kernel narrows to half anyway.
    ggml_tensor* pconv(ggml_context* ctx,
                       ggml_tensor* a,
                       ggml_tensor* b,
                       int s0,
                       int s1,
                       int p0,
                       int p1,
                       int d0 = 1,
                       int d1 = 1,
                       bool strict_f32 = false) const {
        const bool im2col_f16 =
                ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
                !opts.f32_accuracy;
        return parity_conv_2d(ctx, a, b, s0, s1, p0, p1, d0, d1, strict_f32,
                              im2col_f16);
    }
    // Metal's flash-attention steel kernel (dk == dv == 64 for F32/F16
    // operands, dk == dv == 96 for F32 ones, maskless) reads the permuted
    // q/k/v views directly: the head dim stays contiguous and the
    // row/head/batch strides are 16-byte aligned, so the three permute+cont
    // copies per attention (and, in the F16 island, the F16->F32 query cast)
    // can be skipped there. K/V that still need an F16 cast take it straight
    // from the strided view (the cast is a strided copy into a contiguous
    // destination). Not for f32_accuracy, whose exact-attention path keeps
    // the contiguous operands. Shared with the base Impl (vggt_omega).

    // Measure the device's sustained F16 flash-attention rate on a small
    // synthetic graph built through the same permuted/strided operand layout
    // the pi4 global blocks use. Returns milliseconds per
    // (head * query_token * key_token) work unit, or 0 if probing is
    // unavailable. n_kv stays at 8192 so the probe graph is not classified
    // as a long-KV graph by the Metal scheduler.
    double probe_fa_ms_per_work() const {
        constexpr int64_t kPdh = 64;
        constexpr int64_t kPhc = 4;
        constexpr int64_t kPq = 2048;
        constexpr int64_t kPkv = 8192;
        const ggml_init_params cp{
                ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr,
                true};
        ggml_context* c = ggml_init(cp);
        if (c == nullptr) return 0.0;
        ggml_tensor* q0 =
                ggml_new_tensor_4d(c, GGML_TYPE_F16, kPdh, kPhc, kPq, 1);
        ggml_tensor* k0 =
                ggml_new_tensor_4d(c, GGML_TYPE_F16, kPdh, kPhc, kPkv, 1);
        ggml_tensor* v0 =
                ggml_new_tensor_4d(c, GGML_TYPE_F16, kPdh, kPhc, kPkv, 1);
        if (q0 == nullptr || k0 == nullptr || v0 == nullptr) {
            ggml_free(c);
            return 0.0;
        }
        ggml_tensor* q = ggml_permute(c, q0, 0, 2, 1, 3);
        ggml_tensor* k = ggml_permute(c, k0, 0, 2, 1, 3);
        ggml_tensor* v = ggml_permute(c, v0, 0, 2, 1, 3);
        ggml_tensor* o = ggml_flash_attn_ext(
                c, q, k, v, nullptr, 1.0f / std::sqrt((float)kPdh), 0.0f, 0.0f);
        if (o == nullptr || !ggml_backend_supports_op(be.handle, o)) {
            ggml_free(c);
            return 0.0;
        }
        ggml_set_name(o, kFlashAttnName);
        ggml_cgraph* gf = ggml_new_graph(c);
        if (gf == nullptr) {
            ggml_free(c);
            return 0.0;
        }
        ggml_build_forward_expand(gf, o);
        ggml_backend_buffer_t buf =
                ggml_backend_alloc_ctx_tensors(c, be.handle);
        if (buf == nullptr) {
            ggml_free(c);
            return 0.0;
        }
        // Zero operands give uniform softmax weights and no NaN/denormal
        // noise in the timing.
        const size_t nbytes = std::max(
                ggml_nbytes(q0), std::max(ggml_nbytes(k0), ggml_nbytes(v0)));
        std::vector<unsigned char> zeros(nbytes, 0);
        ggml_backend_tensor_set(q0, zeros.data(), 0, ggml_nbytes(q0));
        ggml_backend_tensor_set(k0, zeros.data(), 0, ggml_nbytes(k0));
        ggml_backend_tensor_set(v0, zeros.data(), 0, ggml_nbytes(v0));
        double tms[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        bool ok = true;
        for (int it = 0; it < 7; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            const enum ggml_status st =
                    ggml_backend_graph_compute(be.handle, gf);
            ggml_backend_synchronize(be.handle);
            const double dt = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
            if (st != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (it >= 2) tms[it - 2] = dt;
        }
        double ms_per_work = 0.0;
        if (ok) {
            std::sort(tms, tms + 5);
            const double work = (double)kPhc * (double)kPq * (double)kPkv;
            ms_per_work = tms[2] / work;  // median of five timed runs
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c);
        return ms_per_work;
    }

    // Pick the query chunk count for the long-KV global attention from the
    // measured FA rate and the actual token count. The single-node guard is
    // a universal fraction of the display-watchdog scale, not a per-GPU
    // tuned timing; the number of chunks adapts to the machine itself, so
    // fast GPUs keep the coarse 8-way split and slow/throttled GPUs refine
    // to 16, 32 or 64.
    void select_fa_query_chunks() {
        fa_query_chunks = 16;  // conservative fallback if probing is skipped
        if (!fa_strided(dh)) return;
        const int64_t T = (int64_t)Nd * (int64_t)S;
        if (T <= 8192 || nh < 8 || (nh % 4) != 0) return;
        const double ms_per_work = probe_fa_ms_per_work();
        if (!(ms_per_work > 0.0)) {
            log_info("pi4: fa split probe unavailable; using %d query chunks",
                     fa_query_chunks);
            return;
        }
        constexpr double kNodeGuardMs = 250.0;
        const int hc = nh / 4;
        int qk = 8;
        double est_ms = ms_per_work * (double)hc * ((double)T / qk) * (double)T;
        while (qk < 64 && est_ms > kNodeGuardMs) {
            qk *= 2;
            est_ms = ms_per_work * (double)hc * ((double)T / qk) * (double)T;
        }
        fa_query_chunks = qk;
        log_info(
                "pi4: fa split 4 x %d query chunks (probe %.5f ms/Mwork, "
                "T=%lld, est %.1f ms/node)",
                qk, ms_per_work * 1e6, (long long)T, est_ms);
    }
    // Pi4 Attention: q/k/v (converter splits the fused qkv), optional qk-norm
    // (LayerNorm(dh) eps 1e-5), rope, sdpa, proj. cos64 = encoder periodic
    // rotary (one rope_apply(dh)); cos_y = grid rope (rope_grid).
    // kv16 narrows the F16 treatment to the flash-attention K/V only: Q and
    // the rest of the block stay F32, so no island entry/exit cast and no
    // change to the modulation math. It exists for blocks whose whole
    // activation stream must stay F32 but whose attention is the O(S^2)
    // global kind, where the Metal FA kernel reads K/V at half the bytes.
    ggml_tensor* attention4(ggml_context* ctx,
                            ggml_tensor* x,
                            int dim,
                            int heads,
                            const std::string& p,
                            bool qk_norm,
                            ggml_tensor* cos64,
                            ggml_tensor* sin64,
                            ggml_tensor* cos_y,
                            ggml_tensor* sin_y,
                            ggml_tensor* cos_x,
                            ggml_tensor* sin_x,
                            int T,
                            int B,
                            bool kv16 = false) const {
        const int dh_l = dim / heads;
        ggml_tensor* q = lin(ctx, x, w((p + ".attn.q.weight").c_str()),
                             w((p + ".attn.q.bias").c_str()));
        ggml_tensor* k = lin(ctx, x, w((p + ".attn.k.weight").c_str()),
                             w((p + ".attn.k.bias").c_str()));
        ggml_tensor* v = lin(ctx, x, w((p + ".attn.v.weight").c_str()),
                             w((p + ".attn.v.bias").c_str()));
        q = ggml_reshape_4d(ctx, q, dh_l, heads, T, B);
        k = ggml_reshape_4d(ctx, k, dh_l, heads, T, B);
        v = ggml_reshape_4d(ctx, v, dh_l, heads, T, B);
        if (qk_norm) {
            q = ln(ctx, q, w((p + ".attn.q_norm.weight").c_str()),
                   w((p + ".attn.q_norm.bias").c_str()), 1e-5f);
            k = ln(ctx, k, w((p + ".attn.k_norm.weight").c_str()),
                   w((p + ".attn.k_norm.bias").c_str()), 1e-5f);
        }
        if (cos64) {
            q = rope_periodic_f16(ctx, q, dh_l, cos64, sin64);
            k = rope_periodic_f16(ctx, k, dh_l, cos64, sin64);
        } else if (cos_y) {
            q = rope_grid(ctx, q, cos_y, sin_y, cos_x, sin_x);
            k = rope_grid(ctx, k, cos_y, sin_y, cos_x, sin_x);
        }
        if (fa_strided(dh_l)) {
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
        } else {
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        }
        if (kv16) {
            k = ggml_cast(ctx, k, GGML_TYPE_F16);
            v = ggml_cast(ctx, v, GGML_TYPE_F16);
        }
        ggml_tensor* o = flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l),
                                    f32_attn());
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        return lin(ctx, o, w((p + ".attn.proj.weight").c_str()),
                   w((p + ".attn.proj.bias").c_str()));
    }

    // Pi4 Block: norm1 -> attn -> [*residual_scales[0]] -> [*gate] -> +;
    // norm2 -> mlp(GELU 4x) -> [*residual_scales[1]] -> [*gate] -> + ->
    // [*output gate]. gates = {3*dim, 1, 1} TimeGates output (+1), nullptr
    // for gate-free calls; with_scales=false for the camera-head blocks.
    ggml_tensor* block4(ggml_context* ctx,
                        ggml_tensor* x,
                        const std::string& p,
                        int dim,
                        int heads,
                        bool qk_norm,
                        ggml_tensor* cos64,
                        ggml_tensor* sin64,
                        ggml_tensor* cos_y,
                        ggml_tensor* sin_y,
                        ggml_tensor* cos_x,
                        ggml_tensor* sin_x,
                        int T,
                        int B,
                        ggml_tensor* gates,
                        bool with_scales,
                        ggml_tensor* const* mod = nullptr,
                        float eps = 1e-5f,
                        bool kv16 = false) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), eps);
        // official Block modulation (pi4 MotionDecoder): per-token affine
        // on the normed inputs, (1+m0)*ln1+m1 / (1+m2)*ln2+m3; mod[0]/[2]
        // arrive pre-added with 1 (spatial_condition). Same-shape mul/add.
        if (mod) h = ggml_add(ctx, ggml_mul(ctx, h, mod[0]), mod[1]);
        h = attention4(ctx, h, dim, heads, p, qk_norm, cos64, sin64, cos_y,
                       sin_y, cos_x, sin_x, T, B, kv16);
        if (with_scales) {
            ggml_tensor* scw = w((p + ".residual_scales").c_str());
            h = ggml_mul(ctx, h,
                         ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1],
                                      scw->nb[2], 0));
        }
        // the gate scales the RESIDUAL TERM, not the running sum
        if (gates)
            h = ggml_mul(ctx, h,
                         ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                      gates->nb[2], 0));
        ggml_tensor* x1 = ggml_add(ctx, x, h);
        ggml_tensor* f = ln(ctx, x1, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()), eps);
        if (mod) f = ggml_add(ctx, ggml_mul(ctx, f, mod[2]), mod[3]);
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
        f = lin(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                w((p + ".mlp.fc2.bias").c_str()));
        if (with_scales) {
            ggml_tensor* scw = w((p + ".residual_scales").c_str());
            f = ggml_mul(ctx, f,
                         ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1],
                                      scw->nb[2], dim * sizeof(float)));
        }
        if (gates)
            f = ggml_mul(ctx, f,
                         ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                      gates->nb[2], dim * sizeof(float)));
        ggml_tensor* x2 = ggml_add(ctx, x1, f);
        // output gate wraps the WHOLE block output (outside the residual)
        if (gates)
            x2 = ggml_mul(ctx, x2,
                          ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                       gates->nb[2], 2 * dim * sizeof(float)));
        return x2;
    }

    // TimeGates: encoding[step] -> Linear(128->64) -> SiLU -> Linear(64->3*dim)
    // -> +1 -> {3*dim, 1, 1}. All frames share one step's gates.
    ggml_tensor* time_gates(ggml_context* ctx,
                            const std::string& p,
                            int step) const {
        ggml_tensor* enc = w((p + ".encoding").c_str());  // {128, steps}
        ggml_tensor* row =
                ggml_view_3d(ctx, enc, 128, 1, 1, enc->nb[1], enc->nb[2],
                             (size_t)step * 128 * sizeof(float));
        ggml_tensor* g = lin(ctx, row, w((p + ".proj.0.weight").c_str()),
                             w((p + ".proj.0.bias").c_str()));
        g = silu(ctx, g);
        g = lin(ctx, g, w((p + ".proj.2.weight").c_str()),
                w((p + ".proj.2.bias").c_str()));
        return ggml_add(ctx, g, in_one);
    }

    // ---- geometry-decoder F16 island (CUDA, non-f32 tiers) ----
    // Upstream lev8 (reference dec16): the decoder residual stream
    // is tame (all-16-step probe: per-channel max p50 <= 0.99, global max
    // 5.74 — the ~1 time gates and residual_scales bound it), so the whole
    // frame/global/readout loop runs F16 with NO highway scaling: one
    // entry cast F32->F16, one exit cast F16->F32. Halves the elementwise
    // traffic and moves the GEMMs to f16 tensor cores. The f32 WEIGHT tier
    // keeps the F32 decoder (fp32-faithful tier, tightest tracks_3d floor);
    // f32_accuracy keeps F32 for the same reason. CPU/Vulkan keep the
    // existing path (upstream's vkdec16 is an opt-in experiment, default
    // OFF with no gate verdict — deliberately not ported).
    bool dec16() const {
        // Metal runs the decoder island in F16 for the same reason CUDA does:
        // the joint forward's global attention is the dominant cost and its
        // K/V dtype decides it. Measured on the pi4 150-frame joint forward,
        // F16 K/V nearly halves the flash-attention time (24 x 11.0 s ->
        // 24 x 6.1 s) because the Metal FA kernel reads K/V at half the bytes,
        // and it also puts Metal on the same arithmetic CUDA already uses.
        return (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 ||
                ggml_common::to_lower(be.name).rfind("metal", 0) == 0) &&
               !opts.f32_accuracy && m->meta.dtype != "f32" &&
               !island_disabled(0);
    }
    // Motion-decoder global attention: F16 K/V only, NOT a whole island. The
    // motion stream stays F32 end-to-end (SpatialCondition modulations, the
    // geometry readout it is conditioned on and the tracking consumers all
    // read F32), so only the O(S^2) global block's K/V is narrowed. That is
    // exactly the K/V dtype dec16() already gives the geometry decoder, so
    // this adds no arithmetic the model does not already run on CUDA: the
    // motion decoder's 8 global steps are 8 of the 24 global attentions in a
    // 150-frame joint forward and were the only ones still paying the F32-K/V
    // Metal FA cost. Gated off for f32_accuracy / the f32 weight tier and
    // for CPU, where there is no half-rate K/V win.
    bool mdec_kv16() const {
        return (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 ||
                ggml_common::to_lower(be.name).rfind("metal", 0) == 0) &&
               !opts.f32_accuracy && m->meta.dtype != "f32" &&
               !island_disabled(2);
    }
    // Whole MotionDecoder F16 island (Metal, non-f32 tiers): the 8 global
    // steps are 16 more F16 GEMM blocks and half-width elementwise traffic;
    // the F32 SpatialCondition modulations are cast to F16 per step.
    bool mdec16() const {
        return ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
               !opts.f32_accuracy && m->meta.dtype != "f32" &&
               !island_disabled(2);
    }
    // Point-head F16 island (upstream lev9 ph16, CUDA non-f32 tiers): the
    // WHOLE graph A stream (points pyramid + confidence head + feature
    // projector) runs F16 — GN/affine/ReLU, the pad_replicate concat/view
    // chains, pixel_shuffle2's full-tensor copies and the conv output
    // permute+cont all halve their traffic; the 3x3/1x1 GEMMs move to f16
    // tensor cores. Outlier probe: all 17 pyramid taps measured per-channel
    // max p50 <= 3.75 / global max 11.55 — tame, so s=1 like dec16 (plain
    // w16, no highway folding). CUDA im2col reads F16 src directly (patch
    // 0040), so the island exits only at the three graph outputs (host
    // reads F32). Vulkan joins (upstream lev13 vk-2: patch 0042 im2col
    // F16 src + gn_vk F16 support); its outlier profile is the same
    // graph/weights as CUDA's probe. The f32 WEIGHT tier and f32_accuracy
    // keep F32 (same guard as dec16); CPU keeps the existing path.
    // SCOPE: CUDA/Vulkan/CPU tracking graphs (t0/t1/mmask) reuse these conv
    // helpers on F32 streams (a_ph16 stays false); Metal opts the tracker
    // T0/DEC graphs into the island, while motion-mask uses mmask16().
    bool a_ph16 = false;
    // Debug-only island A/B (RuntimeOptions::island_off, DUMP builds): the
    // candidate mirror of the reference's MAPGGML_NO_* same-binary knobs.
    bool island_disabled(int bit) const {
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        return (opts.island_off & (1 << bit)) != 0;
#else
        (void)bit;
        return false;
#endif
    }
    bool ph16() const {
        return a_ph16 &&
               (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 ||
                ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0 ||
                ggml_common::to_lower(be.name).rfind("metal", 0) == 0) &&
               !opts.f32_accuracy && m->meta.dtype != "f32" &&
               !island_disabled(1);
    }
    // Cached per-weight F16 casts keyed by the target graph context: the
    // cast node is part of the graph that owns it, so two graphs (main /
    // graph A / tracking stages / mmask) must not share one node.
    mutable std::map<std::pair<ggml_context*, const ggml_tensor*>, ggml_tensor*>
            w16cache;
    // Concatenated F16 QKV weight/bias per (graph ctx, block prefix): one
    // GEMM with 3x rows replaces the three small-M q/k/v GEMMs.
    mutable std::map<std::pair<ggml_context*, std::string>,
                     std::pair<ggml_tensor*, ggml_tensor*>>
            qkv_wcache;
    ggml_tensor* w16(ggml_context* ctx, ggml_tensor* t) const {
        if (t->type == GGML_TYPE_F16 && !f16_hw.count(t)) return t;
        if (t->type == GGML_TYPE_F32 && stage16_ok() &&
            is_island_weight(t->name)) {
            stage_f16(t, false);
            return t;
        }
        const auto key = std::make_pair(ctx, t);
        auto it = w16cache.find(key);
        if (it != w16cache.end()) return it->second;
        ggml_tensor* c = ggml_cast(ctx, t, GGML_TYPE_F16);
        w16cache.emplace(key, c);
        return c;
    }
    // Encoder F16 island (upstream enc16, CUDA non-f32 tiers). The encoder
    // residual stream's outlier probe measured per-channel max p50 1.3 /
    // p99 4030 / global max 129739, so unlike the s=1 islands the whole
    // stream runs in a 1/4 domain (kF16ActScale = 2^2, exact): one entry
    // scale+cast, and the attention proj / mlp fc2 weights+biases carry
    // 1/s (w16s) so branch outputs stay in that domain. LN is
    // scale-invariant, so the enc.norm taps and the projected encoder
    // output are already in the true domain — no exit rescale. Upstream
    // same-load 5-round A/B: geo p50 214.9 -> 203.0 ms. CPU/Vulkan keep
    // their paths; f32_accuracy and the f32 WEIGHT tier keep F32 (same
    // guard as dec16).
    static constexpr float kF16ActScale = 4.0f;
    bool enc16() const {
        return (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 ||
                ggml_common::to_lower(be.name).rfind("metal", 0) == 0) &&
               !opts.f32_accuracy && m->meta.dtype != "f32" &&
               !island_disabled(2);
    }
    // ACV 0052 (upstream lev22): island-only weights are staged F16 at LOAD
    // time instead of being re-cast by in-graph nodes on every inference.
    // Before: w16/w16s built one CAST (w16s: SCALE + CAST) node per weight
    // into the once-built graph, so each inference re-converted the whole
    // encoder + geometry-decoder stack (the dominant share of the CUDA
    // cast/copy bucket, ~15-20 ms per iteration). Now the first
    // w16()/w16s() call on such a weight retypes the tensor itself to F16
    // (same ne) and returns it — zero graph nodes. finalize_f16_weights
    // (end of init, after every graph is built) uploads the F16 data ONCE
    // via a device cast graph built from the SAME cpy / scale+cpy ops over
    // the old F32 bytes: bit-identical by construction, on every backend.
    // SCOPE (is_island_weight): only weights whose every consumer is an
    // island helper. Excluded: enc.projection / enc.patch_embed
    // / enc.prefix_tokens / gdec.register_tokens / the gate MLPs (F32
    // consumers), phead conv weights (the tracking graphs reuse them on F32
    // streams — an F16 weight would change the F32 GEMM's numerics), and
    // the rope tables (static inputs, not weights). CUDA only: CPU has no
    // island, and Vulkan keeps the in-graph cast.
    bool weights_final = false;
    mutable std::set<const ggml_tensor*> f16_staged;
    mutable std::set<const ggml_tensor*> f16_hw;
    bool stage16_ok() const {
        return !weights_final &&
               ggml_common::to_lower(be.name).rfind("cuda", 0) == 0;
    }
    // retype t to F16 in place. buffer/data MUST stay set (pointing at the
    // old F32 bytes): the graphs' ggml_gallocr_alloc_graph at build time
    // only allocates leaves with data==NULL into its pool, and the weight
    // would end up with a pool buffer but a wbuf address. No compute runs
    // before finalize, so the mismatched type is never read.
    static void retype_f16(ggml_tensor* t) {
        t->type = GGML_TYPE_F16;
        t->nb[0] = sizeof(ggml_fp16_t);
        t->nb[1] = t->nb[0] * t->ne[0];
        t->nb[2] = t->nb[1] * t->ne[1];
        t->nb[3] = t->nb[2] * t->ne[2];
    }
    static bool starts_with(const char* s, const char* p) {
        return strncmp(s, p, strlen(p)) == 0;
    }
    // encoder blocks (incl. their highway proj/fc2), the enc.norm taps,
    // and the geometry decoder blocks — all consumed through
    // block4_16 / ln16 / lin16 only, and only while their island is
    // on (enc16 / dec16). enc.projection is NOT here (see below).
    // SCOPE (is_island_weight): only weights whose every consumer is an
    // island helper. phead conv weights stay on the in-graph cast — the
    // tracking graphs reuse them on F32 streams, where an F16 weight would
    // change the F32 GEMM's numerics. CUDA only: CPU has no island, and on
    // Vulkan the default path has no island either, so it keeps the in-graph
    // cast.
    //
    // The name list is upstream's EXACT list. An earlier revision also staged
    // enc.projection.* ("verified sole consumer: the island lin16"), which made
    // the candidate stage 373 weights where the pinned reference stages 371;
    // that two-tensor surplus is a parity deviation, not a free win, so it is
    // gone.
    static bool is_island_weight(const char* name) {
        return starts_with(name, "enc.blocks.") ||
               starts_with(name, "enc.norm.") ||
               starts_with(name, "gdec.frame_block.") ||
               starts_with(name, "gdec.global_block.") ||
               starts_with(name, "gdec.readout.");
    }
    void stage_f16(ggml_tensor* t, bool hw) const {
        if (f16_staged.insert(t).second) {
            retype_f16(t);
            if (hw) f16_hw.insert(t);
            return;
        }
        // a tensor fetched both plain and pre-divided cannot be served from
        // one F16 copy — must never happen (lin16 picks one per tensor)
        if (hw != (f16_hw.count(t) != 0)) {
            log_error("pi4: weight %s used both plain and highway", t->name);
        }
    }
    // Highway-flavored w16: F16 cast of t PRE-DIVIDED by kF16ActScale
    // (power of two, exact). Scaling in F32 first — CUDA scale.cu asserts
    // an F32 src0, which every w() tensor satisfies after staging — so the
    // F16 rounding sees the divided value and branch outputs land in the
    // scaled residual domain. Cache is separate from w16: a weight serves
    // one flavor per build (enc proj/fc2 names never appear in the s=1
    // islands).
    mutable std::map<std::pair<ggml_context*, const ggml_tensor*>, ggml_tensor*>
            w16scache;
    ggml_tensor* w16s(ggml_context* ctx, ggml_tensor* t) const {
        if (t->type == GGML_TYPE_F16 && f16_hw.count(t)) return t;
        if (t->type == GGML_TYPE_F32 && stage16_ok() &&
            is_island_weight(t->name)) {
            stage_f16(t, true);
            return t;
        }
        // non-island consumers keep the in-graph scale+cast. A quantized
        // source is dequantized to F32 first (Metal keeps q8_0 weights packed
        // and has no scale kernel for them).
        const auto key = std::make_pair(ctx, t);
        auto it = w16scache.find(key);
        if (it != w16scache.end()) return it->second;
        ggml_tensor* tf = t;
        if (tf->type != GGML_TYPE_F32) {
            tf = ggml_cast(ctx, tf, GGML_TYPE_F32);
        }
        ggml_tensor* c = ggml_cast(
                ctx, ggml_scale(ctx, tf, 1.0f / kF16ActScale), GGML_TYPE_F16);
        w16scache.emplace(key, c);
        return c;
    }
    ggml_tensor* ln16(ggml_context* ctx,
                      ggml_tensor* x,
                      ggml_tensor* nw,
                      ggml_tensor* nb,
                      float eps = kEpsLN) const {
        return ggml_add(ctx,
                        ggml_mul(ctx, ggml_norm(ctx, x, eps), w16(ctx, nw)),
                        w16(ctx, nb));
    }
    // F16-result GEMM for the islands. CUDA writes the F16 dst directly
    // (ggml_mul_mat_cast, compute type == dst type). Vulkan matmul shaders
    // only write F32 (D_TYPE=float; supports_op has no dst-type check, so an
    // F16 dst would silently corrupt), so Vulkan keeps the F32 GEMM + one
    // cast — same rounding fp16(f32 result), upstream mm16 semantics.
    ggml_tensor* mul_mat_f16(ggml_context* ctx,
                             ggml_tensor* a,
                             ggml_tensor* b) const {
        // CUDA writes the F16 dst in the epilogue; Metal does the same on the
        // non-tensor mul_mm store path (ggml_mul_mat_cast), removing the
        // output-sized F32 temp and its cast pass for every island GEMM.
        const std::string bname = ggml_common::to_lower(be.name);
        if (bname.rfind("cuda", 0) == 0) {
            return ggml_mul_mat_cast(ctx, a, b, GGML_TYPE_F16);
        }
        if (bname.rfind("metal", 0) == 0) {
            // direct F16 store exists only on the mul_mm tile path (same
            // predicate as ggml_metal_op_mul_mat_use_mm for F16 operands)
            const bool mm = a->ne[0] >= 64 ||
                            (a->ne[0] >= 16 && a->type == GGML_TYPE_F16 &&
                             b->type == GGML_TYPE_F16);
            if (mm && b->ne[1] > 8 && !ggml_is_transposed(a) &&
                !ggml_is_transposed(b)) {
                return ggml_mul_mat_cast(ctx, a, b, GGML_TYPE_F16);
            }
        }
        return ggml_cast(ctx, ggml_mul_mat(ctx, a, b), GGML_TYPE_F16);
    }
    // F16-activation linear: f16xf16 mul_mat with an F16 result through
    // mul_mat_f16 (CUDA: cuBLAS writes the F16 dst directly — compute type
    // == dst type), so no output-sized F32 temp + cast round trip. Unlike
    // the failed per-call INPUT cast experiment (see lin()), the island
    // keeps activations F16 end-to-end: no per-call activation cast here.
    ggml_tensor* lin16(ggml_context* ctx,
                       ggml_tensor* x,
                       ggml_tensor* w_,
                       ggml_tensor* b,
                       bool highway = false) const {
        ggml_tensor* w16_ = highway ? w16s(ctx, w_) : w16(ctx, w_);
        const int64_t kn = x->ne[1] * x->ne[2] * x->ne[3];
        ggml_tensor* x2 = ggml_reshape_2d(ctx, x, x->ne[0], kn);
        ggml_tensor* b16 = b ? (highway ? w16s(ctx, b) : w16(ctx, b)) : nullptr;
        if (b16 && rope_metal_f16() && w16_->type == GGML_TYPE_F16 &&
            x2->type == GGML_TYPE_F16 && b16->type == GGML_TYPE_F16 &&
            ggml_is_contiguous(w16_) && ggml_is_contiguous(x2) &&
            ggml_is_contiguous(b16) && (w16_->ne[0] % 32) == 0 &&
            w16_->ne[0] >= 64 && kn > 8 && b16->ne[0] == w16_->ne[1] &&
            b16->ne[1] == 1 && b16->ne[2] == 1 && b16->ne[3] == 1) {
            ggml_tensor* args[3] = {w16_, x2, b16};
            ggml_tensor* r =
                    ggml_custom_4d(ctx, GGML_TYPE_F16, w16_->ne[1], kn, 1, 1,
                                   args, 3, nullptr, GGML_N_TASKS_MAX, nullptr);
            ggml_set_name(r, "acv_linear_f16");
            if (ggml_backend_supports_op(be.handle, r)) {
                return ggml_reshape_4d(ctx, r, w16_->ne[1], x->ne[1], x->ne[2],
                                       x->ne[3]);
            }
        }
        ggml_tensor* r = mul_mat_f16(ctx, w16_, x2);
        ggml_tensor* out = ggml_reshape_4d(ctx, r, w16_->ne[1], x->ne[1],
                                           x->ne[2], x->ne[3]);
        if (b16) {
            out = ggml_add(ctx, out,
                           ggml_reshape_4d(ctx, b16, w16_->ne[1], 1, 1, 1));
        }
        return out;
    }
    // attention4 island flavor with F16 activations. flash_attn takes F32 Q
    // + native F16 K/V (the F32 path converts K/V internally anyway, so the
    // island saves that conversion); its F32 output is cast back once — the
    // only island-internal activation cast. The flash_attn helper keeps the
    // parity_fa name (pristine twin kernel routing). qk_norm=false + cos64
    // is the encoder flavor (upstream enc16); highway folds 1/kF16ActScale
    // into the proj weight+bias so the branch output stays in the scaled
    // residual domain. The decoder flavor is qk_norm=true, grid rope,
    // highway=false (s=1).
    ggml_tensor* attention4_16(ggml_context* ctx,
                               ggml_tensor* x,
                               int dim,
                               int heads,
                               const std::string& p,
                               bool qk_norm,
                               ggml_tensor* cos64,
                               ggml_tensor* sin64,
                               ggml_tensor* cos_y,
                               ggml_tensor* sin_y,
                               ggml_tensor* cos_x,
                               ggml_tensor* sin_x,
                               int T,
                               int B,
                               bool highway) const {
        const int dh_l = dim / heads;
        ggml_tensor* q = lin16(ctx, x, w((p + ".attn.q.weight").c_str()),
                               w((p + ".attn.q.bias").c_str()));
        ggml_tensor* k = lin16(ctx, x, w((p + ".attn.k.weight").c_str()),
                               w((p + ".attn.k.bias").c_str()));
        ggml_tensor* v = lin16(ctx, x, w((p + ".attn.v.weight").c_str()),
                               w((p + ".attn.v.bias").c_str()));
        q = ggml_reshape_4d(ctx, q, dh_l, heads, T, B);
        k = ggml_reshape_4d(ctx, k, dh_l, heads, T, B);
        v = ggml_reshape_4d(ctx, v, dh_l, heads, T, B);
        if (qk_norm) {
            q = ln16(ctx, q, w((p + ".attn.q_norm.weight").c_str()),
                     w((p + ".attn.q_norm.bias").c_str()), 1e-5f);
            k = ln16(ctx, k, w((p + ".attn.k_norm.weight").c_str()),
                     w((p + ".attn.k_norm.bias").c_str()), 1e-5f);
        }
        if (cos64) {
            q = rope_periodic_f16(ctx, q, dh_l, cos64, sin64);
            k = rope_periodic_f16(ctx, k, dh_l, cos64, sin64);
        } else if (cos_y) {
            q = rope_grid(ctx, q, cos_y, sin_y, cos_x, sin_x);
            k = rope_grid(ctx, k, cos_y, sin_y, cos_x, sin_x);
        }
        if (fa_strided(dh_l)) {
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
        } else {
            q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
            q = ggml_cast(ctx, q, GGML_TYPE_F32);
        }
        ggml_tensor* o = nullptr;
        // Long-KV global attention over all frames/patches is the only
        // single node that can exceed the macOS display watchdog budget on
        // its own. Split each attention into fixed head chunks and a
        // runtime-selected query-chunk count (see select_fa_query_chunks):
        // 8 on fast GPUs, refined to 16 or 32 when the measured FA rate
        // predicts a node over the universal guard. Per-head and per-query
        // arithmetic and the F16 rounding are unchanged (finer head splits
        // were measured slower because the FA kernel dispatches by
        // heads x query tiles).
        constexpr int kFaHeadChunks = 4;
        constexpr int kFaQueryChunksMax = 64;
        int q_chunks = fa_query_chunks;
        if (q_chunks < 8) q_chunks = 8;
        if (q_chunks > kFaQueryChunksMax) q_chunks = kFaQueryChunksMax;
        if (fa_strided(dh_l) && B == 1 && T > 8192 && heads >= 8 &&
            (heads % kFaHeadChunks) == 0) {
            const int hc = heads / kFaHeadChunks;
            ggml_tensor* head_parts[kFaHeadChunks] = {nullptr};
            for (int c = 0; c < kFaHeadChunks; c++) {
                const size_t off = (size_t)c * hc * q->nb[2];
                ggml_tensor* qc = ggml_view_4d(ctx, q, dh_l, T, hc, B, q->nb[1],
                                               q->nb[2], q->nb[3], off);
                ggml_tensor* kc = ggml_view_4d(ctx, k, dh_l, T, hc, B, k->nb[1],
                                               k->nb[2], k->nb[3], off);
                ggml_tensor* vc = ggml_view_4d(ctx, v, dh_l, T, hc, B, v->nb[1],
                                               v->nb[2], v->nb[3], off);
                ggml_tensor* q_parts[kFaQueryChunksMax] = {nullptr};
                for (int p = 0; p < q_chunks; p++) {
                    const int64_t t0 = (int64_t)T * p / q_chunks;
                    const int64_t t1 = (int64_t)T * (p + 1) / q_chunks;
                    const int64_t tlen = t1 - t0;
                    ggml_tensor* qp = ggml_view_4d(
                            ctx, qc, dh_l, tlen, hc, B, qc->nb[1], qc->nb[2],
                            qc->nb[3], (size_t)t0 * qc->nb[1]);
                    ggml_tensor* oc = flash_attn(ctx, qp, kc, vc,
                                                 1.0f / std::sqrt((float)dh_l));
                    q_parts[p] = ggml_cast(ctx, oc, GGML_TYPE_F16);
                }
                int nq = q_chunks;
                while (nq > 1) {
                    const int nq2 = (nq + 1) / 2;
                    for (int i = 0; i < nq2; i++) {
                        if (2 * i + 1 < nq) {
                            q_parts[i] = ggml_concat(ctx, q_parts[2 * i],
                                                     q_parts[2 * i + 1], 2);
                        } else {
                            q_parts[i] = q_parts[2 * i];
                        }
                    }
                    nq = nq2;
                }
                head_parts[c] = q_parts[0];
            }
            int nh = kFaHeadChunks;
            while (nh > 1) {
                const int nh2 = (nh + 1) / 2;
                for (int i = 0; i < nh2; i++) {
                    if (2 * i + 1 < nh) {
                        head_parts[i] = ggml_concat(ctx, head_parts[2 * i],
                                                    head_parts[2 * i + 1], 1);
                    } else {
                        head_parts[i] = head_parts[2 * i];
                    }
                }
                nh = nh2;
            }
            o = head_parts[0];
        } else {
            o = flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l));
            o = ggml_cast(ctx, o, GGML_TYPE_F16);
        }
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        return lin16(ctx, o, w((p + ".attn.proj.weight").c_str()),
                     w((p + ".attn.proj.bias").c_str()), highway);
    }
    // block4 island flavor with F16 activations: residual_scales on both
    // branches (every gdec block and every enc block has them), optional
    // F16 gates (decoder; dimensionless, so they commute with the highway
    // scale). View offsets use ggml_type_size — F16 halves the byte stride.
    ggml_tensor* block4_16(ggml_context* ctx,
                           ggml_tensor* x,
                           const std::string& p,
                           int dim,
                           int heads,
                           bool qk_norm,
                           ggml_tensor* cos64,
                           ggml_tensor* sin64,
                           ggml_tensor* cos_y,
                           ggml_tensor* sin_y,
                           ggml_tensor* cos_x,
                           ggml_tensor* sin_x,
                           int T,
                           int B,
                           ggml_tensor* gates,
                           bool highway,
                           ggml_tensor* const* mod = nullptr,
                           float eps = kEpsLN) const {
        ggml_tensor* h = ln16(ctx, x, w((p + ".norm1.weight").c_str()),
                              w((p + ".norm1.bias").c_str()), eps);
        // MotionDecoder modulation: per-token affine on the normed inputs
        // (1+m0)*ln1+m1 / (1+m2)*ln2+m3, mods arriving pre-added with 1
        if (mod) h = ggml_add(ctx, ggml_mul(ctx, h, mod[0]), mod[1]);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // drift-attribution taps (enc block 0 and gdec step-12 frame block;
        // names mirror the reference's p4_* stage dumps)
        const bool dbg_blk0 = MAP_DUMP_ACTIVE() &&
                              (p == "enc.blocks.0" ||
                               (p == "gdec.frame_block" && dbg_step == 12));
        const std::string dbg_pfx =
                p == "enc.blocks.0" ? "p4_enc_blk0_" : "p4_gdec12_";
        if (dbg_blk0) dump_node(h, dbg_pfx + "norm1");
#endif
        h = attention4_16(ctx, h, dim, heads, p, qk_norm, cos64, sin64, cos_y,
                          sin_y, cos_x, sin_x, T, B, highway);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_blk0) dump_node(h, dbg_pfx + "attn");
#endif
        ggml_tensor* scw = w16(ctx, w((p + ".residual_scales").c_str()));
        h = ggml_mul(
                ctx, h,
                ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1], scw->nb[2], 0));
        // the gate scales the RESIDUAL TERM, not the running sum
        if (gates)
            h = ggml_mul(ctx, h,
                         ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                      gates->nb[2], 0));
        ggml_tensor* x1 = ggml_add(ctx, x, h);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_blk0) {
            dump_node(x1, dbg_pfx + "x1");
            dump_node(h, dbg_pfx + "h_scaled");
            if (gates) dump_node(gates, dbg_pfx + "gates");
        }
#endif
        ggml_tensor* f = ln16(ctx, x1, w((p + ".norm2.weight").c_str()),
                              w((p + ".norm2.bias").c_str()), eps);
        if (mod) f = ggml_add(ctx, ggml_mul(ctx, f, mod[2]), mod[3]);
        f = lin16(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                  w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_blk0) dump_node(f, dbg_pfx + "gelu");
#endif
        // fc2 weight/bias carry 1/s when highway (encoder); decoder s=1
        f = lin16(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                  w((p + ".mlp.fc2.bias").c_str()), highway);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_blk0) dump_node(f, dbg_pfx + "mlp");
#endif
        f = ggml_mul(ctx, f,
                     ggml_view_3d(ctx, scw, dim, 1, 1, scw->nb[1], scw->nb[2],
                                  dim * ggml_type_size(scw->type)));
        if (gates)
            f = ggml_mul(ctx, f,
                         ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                      gates->nb[2],
                                      dim * ggml_type_size(gates->type)));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_blk0) dump_node(f, dbg_pfx + "f_scaled");
#endif
        ggml_tensor* x2 = ggml_add(ctx, x1, f);
        // output gate wraps the WHOLE block output (outside the residual)
        if (gates)
            x2 = ggml_mul(ctx, x2,
                          ggml_view_3d(ctx, gates, dim, 1, 1, gates->nb[1],
                                       gates->nb[2],
                                       2 * dim * ggml_type_size(gates->type)));
        return x2;
    }

    // F16 tracking block (Metal): the tracker's 384-dim spatial blocks and
    // cross-view blocks carry no residual scales, gates, rope or qk-norm, so
    // they run F16 end-to-end (ln16 + lin16 + steel F16 attention). F32 token
    // views stay at the graph boundaries only; the weight casts land in the
    // cached w16 nodes.
    bool trk16() const {
        return ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
               !opts.f32_accuracy && m->meta.dtype != "f32" &&
               !island_disabled(3);
    }
    ggml_tensor* block4_trk16(ggml_context* ctx,
                              ggml_tensor* x,
                              const std::string& p,
                              int dim,
                              int heads,
                              int T,
                              int B,
                              float eps) const {
        const int dh_l = dim / heads;
        ggml_tensor* h = ln16(ctx, x, w((p + ".norm1.weight").c_str()),
                              w((p + ".norm1.bias").c_str()), eps);
        ggml_tensor* q = nullptr;
        ggml_tensor* k = nullptr;
        ggml_tensor* v = nullptr;
        if (fa_strided(dh_l) && (dim % 32) == 0 && x->ne[3] == 1) {
            const auto key = std::make_pair(ctx, p);
            auto it = qkv_wcache.find(key);
            ggml_tensor *wc, *bc;
            if (it != qkv_wcache.end()) {
                wc = it->second.first;
                bc = it->second.second;
            } else {
                ggml_tensor* wq = w16(ctx, w((p + ".attn.q.weight").c_str()));
                ggml_tensor* wk = w16(ctx, w((p + ".attn.k.weight").c_str()));
                ggml_tensor* wv = w16(ctx, w((p + ".attn.v.weight").c_str()));
                ggml_tensor* bq = w16(ctx, w((p + ".attn.q.bias").c_str()));
                ggml_tensor* bk = w16(ctx, w((p + ".attn.k.bias").c_str()));
                ggml_tensor* bv = w16(ctx, w((p + ".attn.v.bias").c_str()));
                wc = ggml_concat(ctx, ggml_concat(ctx, wq, wk, 1), wv, 1);
                bc = ggml_concat(ctx, ggml_concat(ctx, bq, bk, 0), bv, 0);
                qkv_wcache.emplace(key, std::make_pair(wc, bc));
            }
            ggml_tensor* qkv = lin16(ctx, h, wc, bc);
            if (qkv->type == GGML_TYPE_F16 && ggml_is_contiguous(qkv) &&
                qkv->ne[0] == 3 * (int64_t)dim && qkv->ne[1] == T &&
                qkv->ne[2] == B) {
                const size_t es = ggml_type_size(GGML_TYPE_F16);
                q = ggml_view_4d(ctx, qkv, dh_l, T, heads, B, qkv->nb[1],
                                 dh_l * es, qkv->nb[2], 0);
                k = ggml_view_4d(ctx, qkv, dh_l, T, heads, B, qkv->nb[1],
                                 dh_l * es, qkv->nb[2], (size_t)dim * es);
                v = ggml_view_4d(ctx, qkv, dh_l, T, heads, B, qkv->nb[1],
                                 dh_l * es, qkv->nb[2], (size_t)2 * dim * es);
            }
        }
        if (!q) {
            q = lin16(ctx, h, w((p + ".attn.q.weight").c_str()),
                      w((p + ".attn.q.bias").c_str()));
            k = lin16(ctx, h, w((p + ".attn.k.weight").c_str()),
                      w((p + ".attn.k.bias").c_str()));
            v = lin16(ctx, h, w((p + ".attn.v.weight").c_str()),
                      w((p + ".attn.v.bias").c_str()));
            q = ggml_reshape_4d(ctx, q, dh_l, heads, T, B);
            k = ggml_reshape_4d(ctx, k, dh_l, heads, T, B);
            v = ggml_reshape_4d(ctx, v, dh_l, heads, T, B);
            if (fa_strided(dh_l)) {
                q = ggml_permute(ctx, q, 0, 2, 1, 3);
                k = ggml_permute(ctx, k, 0, 2, 1, 3);
                v = ggml_permute(ctx, v, 0, 2, 1, 3);
            } else {
                q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
                k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
                v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
                q = ggml_cast(ctx, q, GGML_TYPE_F32);
            }
        }
        ggml_tensor* o =
                flash_attn(ctx, q, k, v, 1.0f / std::sqrt((float)dh_l));
        o = ggml_cast(ctx, o, GGML_TYPE_F16);
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        h = lin16(ctx, o, w((p + ".attn.proj.weight").c_str()),
                  w((p + ".attn.proj.bias").c_str()));
        ggml_tensor* x1 = ggml_add(ctx, x, h);
        ggml_tensor* f = ln16(ctx, x1, w((p + ".norm2.weight").c_str()),
                              w((p + ".norm2.bias").c_str()), eps);
        f = lin16(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                  w((p + ".mlp.fc1.bias").c_str()));
        f = ggml_gelu_erf(ctx, f);
        f = lin16(ctx, f, w((p + ".mlp.fc2.weight").c_str()),
                  w((p + ".mlp.fc2.bias").c_str()));
        return ggml_add(ctx, x1, f);
    }
    // SpatialCondition (official pi4 MotionDecoder): geometry tokens ->
    // LN + Linear(C->256) + SiLU(+ Linear(64->256)(time_encoding[step]))
    // -> Linear(256->4C); the four C-wide slices are the per-token Block
    // modulation (scale, shift) pairs, scales pre-added with 1.
    void spatial_condition(ggml_context* ctx,
                           ggml_tensor* geometry,
                           const std::string& p,
                           int step,
                           ggml_tensor* mod[4]) const {
        const int64_t T = geometry->ne[1], B = geometry->ne[2];
        const int64_t Cc = geometry->ne[0];
        ggml_tensor* g =
                ln(ctx, geometry, w((p + ".geometry.0.weight").c_str()),
                   w((p + ".geometry.0.bias").c_str()), 1e-5f);
        g = lin(ctx, g, w((p + ".geometry.1.weight").c_str()),
                w((p + ".geometry.1.bias").c_str()));          // {256,T,B}
        ggml_tensor* enc = w((p + ".time_encoding").c_str());  // {64, steps}
        ggml_tensor* row =
                ggml_view_3d(ctx, enc, 64, 1, 1, enc->nb[1], enc->nb[2],
                             (size_t)step * 64 * sizeof(float));
        ggml_tensor* t = lin(ctx, row, w((p + ".time.weight").c_str()),
                             w((p + ".time.bias").c_str()));  // {256,1,1}
        g = silu(ctx, ggml_add(ctx, g, t));
        g = lin(ctx, g, w((p + ".output.1.weight").c_str()),
                w((p + ".output.1.bias").c_str()));  // {4C,T,B}
        for (int i = 0; i < 4; i++)
            mod[i] = ggml_view_3d(ctx, g, Cc, T, B, g->nb[1], g->nb[2],
                                  (size_t)i * Cc * sizeof(float));
        mod[0] = ggml_add(ctx, mod[0], in_one);
        mod[2] = ggml_add(ctx, mod[2], in_one);
    }

    // ACV 0052: materialize the staged island weights' F16 bytes ONCE at the
    // end of init, after every static graph is built. The device cast graph
    // runs the SAME cpy / scale+cpy ops the removed in-graph casts used, over
    // the OLD F32 bytes, so the stored F16 is bit-identical to what the
    // in-graph cast path produced. (1) Shadow every weight over its old
    // bytes: a staged weight's shadow is F32 over its pre-retype location —
    // plain contiguous ggml_new_tensor products with the same ne reproduce
    // the old byte layout. The shadow keeps the weight's OWN buffer instead
    // of wbuf, since a backend may cap one buffer's size and make wbuf a
    // multi-buffer whose outer context is not a backend buffer context.
    // (2) Drop the buffer/data pointers and allocate wbuf again honoring the
    // final types (ggml_backend_alloc_ctx_tensors only touches data==NULL
    // tensors). (3) One cast graph over the shadows, then device copies move
    // the other weights and the cast results into their new slots. (4) Graph
    // nodes reference weights by pointer, so only view nodes — which captured
    // the old wbuf address at ggml_gallocr_alloc_graph time, and which
    // gallocr only re-inits when their buffer is NULL — are rebound to the
    // new addresses. graph_b is not built yet (dynamic, per run) and never
    // consumes island weights; the tracker stages are listed for the same
    // generic safety as the main graphs.
    bool finalize_f16_weights() {
        weights_final = true;
        if (f16_staged.empty() || !wbuf) return true;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_buffer_t old = wbuf;
        ggml_context* sctx =
                ggml_init({ggml_tensor_overhead() * wt.size() + (1u << 10),
                           nullptr, true});
        if (!sctx) return false;
        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> plan;
        plan.reserve(wt.size());
        for (const auto& [name, t] : wt) {
            const bool staged = f16_staged.count(t) != 0;
            ggml_tensor* s = ggml_new_tensor(
                    sctx, staged ? GGML_TYPE_F32 : t->type, 4, t->ne);
            s->buffer = t->buffer;
            s->data = t->data;
            plan.emplace_back(s, t);
        }
        for (const auto& [name, t] : wt) {
            t->buffer = nullptr;
            t->data = nullptr;
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, be.handle);
        if (!wbuf) {
            for (const auto& [s, t] : plan) {
                t->buffer = s->buffer;
                t->data = s->data;
            }
            wbuf = old;
            ggml_free(sctx);
            return false;
        }
        ggml_context* cctx = nullptr;
        ggml_gallocr_t cg = nullptr;
        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> casts;
        size_t bytes16 = 0;
        const size_t kN = f16_staged.size() * 2 + 8;
        cctx = ggml_init({ggml_tensor_overhead() * kN +
                                  ggml_graph_overhead_custom(kN, false),
                          nullptr, true});
        bool ok = cctx != nullptr;
        if (ok) {
            for (const auto& [s, t] : plan) {
                if (!f16_staged.count(t)) continue;
                ggml_tensor* x =
                        f16_hw.count(t)
                                ? ggml_scale(cctx, s, 1.0f / kF16ActScale)
                                : s;
                ggml_tensor* c = ggml_cast(cctx, x, GGML_TYPE_F16);
                ggml_set_output(c);
                casts.emplace_back(c, t);
                bytes16 += ggml_nbytes(c);
            }
            ggml_cgraph* cast_graph = ggml_new_graph_custom(cctx, kN, false);
            for (const auto& [c, t] : casts)
                ggml_build_forward_expand(cast_graph, c);
            cg = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(be.handle));
            ok = ggml_gallocr_alloc_graph(cg, cast_graph);
            for (int i = 0; ok && i < ggml_graph_n_nodes(cast_graph); i++) {
                ggml_tensor* n = ggml_graph_node(cast_graph, i);
                ok = n->buffer != nullptr &&
                     (n->src[0] == nullptr || n->src[0]->buffer != nullptr);
                if (!ok)
                    log_error(
                            "pi4: cast graph node %d (%s) has an "
                            "unallocated buffer",
                            i, ggml_op_desc(n));
            }
            if (ok) {
                ok = be.compute(cast_graph, "pi4 F16 staging cast");
                ggml_backend_synchronize(be.handle);
            }
        }
        if (!ok) {
            log_error("pi4: F16 weight staging cast graph failed");
        } else {
            for (const auto& [s, t] : plan) {
                if (!f16_staged.count(t)) ggml_backend_tensor_copy(s, t);
            }
            for (const auto& [c, t] : casts) ggml_backend_tensor_copy(c, t);
            ggml_cgraph* static_graphs[] = {
                    graph,
                    graph_a,
                    graph_mm,
                    st_t0[0].graph,
                    st_t0[1].graph,
                    st_h0[0].graph,
                    st_h0[1].graph,
                    st_fw[0][0].graph,
                    st_fw[0][1].graph,
                    st_fw[1][0].graph,
                    st_fw[1][1].graph,
                    st_fw[2][0].graph,
                    st_fw[2][1].graph,
                    st_fw[3][0].graph,
                    st_fw[3][1].graph,
                    st_fw[4][0].graph,
                    st_fw[4][1].graph,
                    st_fw[5][0].graph,
                    st_fw[5][1].graph,
                    st_tb[0].graph,
                    st_tb[1].graph,
                    st_tb[2].graph,
                    st_tb[3].graph,
                    st_tb[4].graph,
                    st_tb[5].graph,
                    st_dec[0].graph,
                    st_dec[1].graph,
                    st_dec_mid[0].graph,
                    st_dec_mid[1].graph,
            };
            for (ggml_cgraph* g : static_graphs) {
                if (!g) continue;
                for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
                    ggml_tensor* n = ggml_graph_node(g, i);
                    if (n->view_src && n->buffer) {
                        n->buffer = nullptr;
                        ggml_backend_view_init(n);
                    }
                }
            }
            log_info("pi4: %zu island weights staged F16 (%.0f MB) in %.0f ms",
                     casts.size(), bytes16 / 1e6,
                     std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count());
        }
        if (cg) ggml_gallocr_free(cg);
        if (cctx) ggml_free(cctx);
        ggml_free(sctx);
        ggml_backend_buffer_free(old);
        return ok;
    }

    bool init(const GGUFModel& model,
              Backend backend,
              int n_views,
              int height,
              int width,
              const RuntimeOptions& runtime_opts) override {
        m = &model;
        be = backend;
        opts = runtime_opts;
        S = n_views;
        H = height;
        W = width;
        C = model.meta.embed_dim;
        nh = model.meta.num_heads;
        dh = C / nh;
        const int ps = model.meta.patch_size;
        // the point head ends in four pixel-shuffle x2 stages, so its output
        // is (Wp*16, Hp*16) while the refiner's level 0 is the H*W grid:
        // both must coincide.
        if (ps <= 0 || H % ps != 0 || W % ps != 0 || H < 16 || W < 16) {
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "pi4: H and W must be multiples of the patch size "
                          "%d and at least 16 pixels, got %dx%d",
                          ps, H, W);
            init_error = buf;
            log_error("%s", buf);
            return false;
        }
        Hp = H / ps;
        Wp = W / ps;
        P = Hp * Wp;
        Nd = kPrefix + P;
        N0 = H * W;
        for (int l = 0; l < 5; l++) {
            Hl[l] = H >> l;
            Wl[l] = W >> l;
            Rh[l] = l == 0 ? H : (Rh[l - 1] + 1) / 2;
            Rw[l] = l == 0 ? W : (Rw[l - 1] + 1) / 2;
        }
        log_info(
                "pi4: S=%d %dx%d patches %dx%d dec_tokens=%d (refiner slots "
                "are data-dependent, rebuilt per iteration)",
                S, W, H, Wp, Hp, Nd);
        slot_z0.resize(N0);
        for (int l = 1; l < 5; l++) slot14[l].reserve(N0);
        for (int l = 0; l < 4; l++) pool_members[l].reserve(N0);
        pool_cnt.resize(N0);
        bins_scratch.resize(N0);

        const auto build_t0 = std::chrono::steady_clock::now();
        if (!stage_weights()) return false;

        // ---- host rope tables ----
        // encoder periodic rotary: checkpoint periods buffer (f32)
        const HostTensor* periods_ht = m->tensor("enc.periods");
        if (!periods_ht || periods_ht->data.size() < 16 * sizeof(float)) {
            init_error = "pi4: enc.periods buffer missing from GGUF";
            log_error("%s", init_error.c_str());
            return false;
        }
        std::vector<float> periods(16);
        memcpy(periods.data(), periods_ht->data.data(), 16 * sizeof(float));
        const int Nenc = kPrefix + P;
        std::vector<float> enc_cos, enc_sin;
        build_rope_rows(Hp, Wp, dh, kPrefix, false, periods.data(), enc_cos);
        build_rope_rows(Hp, Wp, dh, kPrefix, true, periods.data(), enc_sin);
        spread_heads(dh, nh, Nenc, S, enc_cos, host_cos_enc);
        spread_heads(dh, nh, Nenc, S, enc_sin, host_sin_enc);
        // decoder / camera grid rope (y and x halves)
        std::vector<float> fy, fy_s, fx, fx_s;
        build_grid_rope_half(Hp, Wp, kPrefix, 0, fy, fy_s);
        build_grid_rope_half(Hp, Wp, kPrefix, 1, fx, fx_s);
        spread_heads(32, nh, Nd, S, fy, host_cos_fy);
        spread_heads(32, nh, Nd, S, fy_s, host_sin_fy);
        spread_heads(32, nh, Nd, S, fx, host_cos_fx);
        spread_heads(32, nh, Nd, S, fx_s, host_sin_fx);
        spread_heads(32, 12, Nd, S, fy, host_cos_my);
        spread_heads(32, 12, Nd, S, fy_s, host_sin_my);
        spread_heads(32, 12, Nd, S, fx, host_cos_mx);
        spread_heads(32, 12, Nd, S, fx_s, host_sin_mx);
        // metric head: k rows = the patch rows of the same table flattened
        // (s, p); q roped at the frame-0 patch-0 position (row 1, col 1),
        // which is exactly table row kPrefix.
        {
            std::vector<float> ky((size_t)S * P * 32), ky_s((size_t)S * P * 32);
            std::vector<float> kx((size_t)S * P * 32), kx_s((size_t)S * P * 32);
            for (int s2 = 0; s2 < S; s2++)
                for (int p2 = 0; p2 < P; p2++) {
                    const size_t src = (size_t)(kPrefix + p2) * 32;
                    const size_t dst = ((size_t)s2 * P + p2) * 32;
                    memcpy(&ky[dst], &fy[src], 32 * sizeof(float));
                    memcpy(&ky_s[dst], &fy_s[src], 32 * sizeof(float));
                    memcpy(&kx[dst], &fx[src], 32 * sizeof(float));
                    memcpy(&kx_s[dst], &fx_s[src], 32 * sizeof(float));
                }
            spread_heads(32, 12, S * P, 1, ky, host_cos_sy);
            spread_heads(32, 12, S * P, 1, ky_s, host_sin_sy);
            spread_heads(32, 12, S * P, 1, kx, host_cos_sx);
            spread_heads(32, 12, S * P, 1, kx_s, host_sin_sx);
            std::vector<float> qy(fy.begin() + (size_t)kPrefix * 32,
                                  fy.begin() + (size_t)(kPrefix + 1) * 32);
            std::vector<float> qy_s(fy_s.begin() + (size_t)kPrefix * 32,
                                    fy_s.begin() + (size_t)(kPrefix + 1) * 32);
            std::vector<float> qx(fx.begin() + (size_t)kPrefix * 32,
                                  fx.begin() + (size_t)(kPrefix + 1) * 32);
            std::vector<float> qx_s(fx_s.begin() + (size_t)kPrefix * 32,
                                    fx_s.begin() + (size_t)(kPrefix + 1) * 32);
            spread_heads(32, 12, 1, 1, qy, host_cos_qy);
            spread_heads(32, 12, 1, 1, qy_s, host_sin_qy);
            spread_heads(32, 12, 1, 1, qx, host_cos_qx);
            spread_heads(32, 12, 1, 1, qx_s, host_sin_qx);
        }
        // pyramid coordinate tables (aspect-ratio spans, channels slowest:
        // torch (2, Hl, Wl) -> ne {Wl, Hl, 2})
        {
            const double ar = (double)Wp / (double)Hp;
            const double den = std::sqrt(ar * ar + 1.0);
            const double span_h = ar / den, span_v = 1.0 / den;
            for (int l = 0; l < 5; l++) {
                const int wl = Wp << l, hl = Hp << l;
                host_uv[l].assign((size_t)wl * hl * 2, 0.0f);
                for (int yy = 0; yy < hl; yy++)
                    for (int xx = 0; xx < wl; xx++) {
                        // linspace(-span*(N-1)/N, +span*(N-1)/N, N)
                        const double ux =
                                -span_h * (wl - 1) / wl +
                                2.0 * span_h * (wl - 1) / wl *
                                        ((double)xx / (double)(wl - 1));
                        const double uy =
                                -span_v * (hl - 1) / hl +
                                2.0 * span_v * (hl - 1) / hl *
                                        ((double)yy / (double)(hl - 1));
                        host_uv[l][(size_t)xx + (size_t)wl * yy] = (float)ux;
                        host_uv[l][(size_t)xx + (size_t)wl * yy +
                                   (size_t)wl * hl] = (float)uy;
                    }
            }
        }
        select_fa_query_chunks();
        if (!build_main()) return false;
        // Tracking grids are FIXED by the input resolution: the static T0/H0/
        // FW/TB/DEC graphs are built (and their shared scratch buffer sized)
        // BEFORE the scratch admission, so the free-memory reading and the
        // op-scratch bound both include the tracker and a device that cannot
        // hold it is refused before the backbone runs. T0 reads graph A's
        // coordinate tables (a_uv), so graph A is built first.
        const auto build_ta = std::chrono::steady_clock::now();
        if (!build_graph_a()) return false;
        build_ms_a = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - build_ta)
                             .count();
        if (opts.tracking) {
            h2 = H / 2;
            w2 = W / 2;
            Npix = h2 * w2;
            Ntot = S * Npix;
            Pt = (h2 / 4) * (w2 / 4);
            build_trk_static_tables();
            if (!build_trk_stages()) return false;
        }
        if (opts.tracking) {
            build_mm_static_tables();
            if (!build_graph_mm()) return false;
            if (graph_mm != nullptr)
                extra_scratch = std::max(extra_scratch,
                                         op_scratch_upper_bound(graph_mm));
        }
        if (!admit_device_scratch()) return false;
        build_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - build_t0)
                           .count();
        if (!opts.dot_path.empty())
            ggml_graph_dump_dot(graph, nullptr, opts.dot_path.c_str());
        return finalize_f16_weights();
    }

    // {W, H, C, N} -> {W+2, H+2, C, N}, edges and corners replicated.
    ggml_tensor* pad_replicate(ggml_context* ctx, ggml_tensor* x) const {
        const int64_t W4 = x->ne[0], H4 = x->ne[1];
        if (ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
            (x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_F32) &&
            ggml_is_contiguous(x)) {
            ggml_tensor* args[1] = {x};
            ggml_tensor* r = ggml_custom_4d(ctx, x->type, W4 + 2, H4 + 2,
                                            x->ne[2], x->ne[3], args, 1,
                                            nullptr, GGML_N_TASKS_MAX, nullptr);
            ggml_set_name(r, "acv_pad_replicate_2d");
            if (ggml_backend_supports_op(be.handle, r)) return r;
        }
        ggml_tensor* left =
                ggml_cont(ctx, ggml_view_4d(ctx, x, 1, H4, x->ne[2], x->ne[3],
                                            x->nb[1], x->nb[2], x->nb[3], 0));
        ggml_tensor* right = ggml_cont(
                ctx, ggml_view_4d(ctx, x, 1, H4, x->ne[2], x->ne[3], x->nb[1],
                                  x->nb[2], x->nb[3], (W4 - 1) * x->nb[0]));
        ggml_tensor* mid = ggml_concat(ctx, ggml_concat(ctx, left, x, 0), right,
                                       0);  // {W+2, H, C, N}
        ggml_tensor* top = ggml_cont(
                ctx, ggml_view_4d(ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3],
                                  mid->nb[1], mid->nb[2], mid->nb[3], 0));
        ggml_tensor* bot = ggml_cont(
                ctx, ggml_view_4d(ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3],
                                  mid->nb[1], mid->nb[2], mid->nb[3],
                                  (size_t)(H4 - 1) * mid->nb[1]));
        return ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
    }

    // F16-activation conv for the ph16 island: im2col gathers straight into
    // F16 (CUDA reads F16 src directly, patch 0040; Vulkan patch 0042) and
    // mul_mat_f16 yields the F16 GEMM result (CUDA direct write, Vulkan F32
    // GEMM + cast), so the permute+cont copy runs F16 too. Inside the
    // island the output is ALWAYS F16; the exit casts live at the three
    // graph A outputs only.
    // Conv GEMM result {W,H,N,C} -> {W,H,C,N} with the F16 bias added in
    // one Metal pass, replacing the permute+cont copy and broadcast ADD.
    ggml_tensor* conv_out_p16(ggml_context* ctx,
                              ggml_tensor* r,
                              ggml_tensor* bias) const {
        if (bias && rope_metal_f16() && r->type == GGML_TYPE_F16 &&
            bias->type == GGML_TYPE_F16 && ggml_is_contiguous(r) &&
            ggml_is_contiguous(bias) && r->ne[3] >= 1 &&
            ggml_nelements(bias) == r->ne[3]) {
            ggml_tensor* args[2] = {r, bias};
            ggml_tensor* out = ggml_custom_4d(
                    ctx, GGML_TYPE_F16, r->ne[0], r->ne[1], r->ne[3], r->ne[2],
                    args, 2, nullptr, GGML_N_TASKS_MAX, nullptr);
            ggml_set_name(out, "acv_conv_add_f16");
            if (ggml_backend_supports_op(be.handle, out)) return out;
        }
        ggml_tensor* out = ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
        return bias ? ggml_add(ctx, out, bias4(ctx, bias, out->ne[2])) : out;
    }

    ggml_tensor* conv2d_implicit_f16(ggml_context* ctx,
                                     ggml_tensor* w_,
                                     ggml_tensor* in,
                                     int s0,
                                     int s1,
                                     int p0,
                                     int p1,
                                     int d0,
                                     int d1,
                                     ggml_tensor* bias,
                                     bool replicate = false) const {
        if (!rope_metal_f16() || in->type != GGML_TYPE_F16 ||
            w_->type != GGML_TYPE_F16 || !ggml_is_contiguous(in) ||
            !ggml_is_contiguous(w_) || s0 <= 0 || s1 <= 0 || d0 <= 0 ||
            d1 <= 0 || p0 < 0 || p1 < 0) {
            return nullptr;
        }
        const int64_t KW = w_->ne[0], KH = w_->ne[1], Cin = w_->ne[2];
        const int64_t Cout = w_->ne[3];
        const int64_t OW = (in->ne[0] + 2 * p0 - d0 * (KW - 1) - 1) / s0 + 1;
        const int64_t OH = (in->ne[1] + 2 * p1 - d1 * (KH - 1) - 1) / s1 + 1;
        const int64_t K = KW * KH * Cin;
        if (Cin != in->ne[2] || OW <= 0 || OH <= 0 || (Cout % 32) != 0 ||
            ((OW * OH) % 64) != 0 || (OW % 8) != 0 ||
            (bias != nullptr &&
             (bias->type != GGML_TYPE_F16 || !ggml_is_contiguous(bias) ||
              ggml_nelements(bias) != Cout))) {
            return nullptr;
        }
        ggml_tensor* args[3] = {in, w_, bias ? bias : in};
        ggml_tensor* out = ggml_custom_4d(ctx, GGML_TYPE_F16, OW, OH, Cout,
                                          in->ne[3], args, bias ? 3 : 2,
                                          nullptr, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(out, "acv_conv2d_f16");
        if (bias == nullptr) out->src[2] = nullptr;
        int32_t* cp = (int32_t*)out->op_params;
        cp[0] = s0;
        cp[1] = s1;
        cp[2] = p0;
        cp[3] = p1;
        cp[4] = d0;
        cp[5] = d1;
        cp[6] = replicate ? 1 : 0;
        if (ggml_backend_supports_op(be.handle, out)) return out;
        return nullptr;
    }
    // Metal k == s conv_transpose_2d: F16 activation/result with F32
    // weights (same float accumulation order and single half rounding as
    // the F32 op followed by a cast).
    ggml_tensor* conv_transpose2d_f16(ggml_context* ctx,
                                      ggml_tensor* wt,
                                      ggml_tensor* x,
                                      int stride) const {
        if (!rope_metal_f16() || x->type != GGML_TYPE_F16 ||
            wt->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(wt) ||
            (stride != 1 && stride != 2 && stride != 4) ||
            wt->ne[0] != stride || wt->ne[1] != stride ||
            x->ne[2] != wt->ne[3]) {
            return nullptr;
        }
        ggml_tensor* args[2] = {wt, x};
        ggml_tensor* out =
                ggml_custom_4d(ctx, GGML_TYPE_F16, x->ne[0] * stride,
                               x->ne[1] * stride, wt->ne[2], x->ne[3], args, 2,
                               nullptr, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(out, "acv_conv_transpose2d_f16");
        ((int32_t*)out->op_params)[0] = stride;
        if (ggml_backend_supports_op(be.handle, out)) return out;
        return nullptr;
    }

    // Metal F16 bilinear interpolation (non-AA): float arithmetic, one
    // half rounding, same result as F16->F32 cast + F32 upscale + F32->F16.
    ggml_tensor* interp_bilinear_f16(ggml_context* ctx,
                                     ggml_tensor* x,
                                     int64_t tw,
                                     int64_t th,
                                     int32_t mode_flags) const {
        if (!rope_metal_f16() || x->type != GGML_TYPE_F16 ||
            !ggml_is_contiguous(x) ||
            (mode_flags & 0xFF) != GGML_SCALE_MODE_BILINEAR ||
            (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
            return nullptr;
        }
        ggml_tensor* args[1] = {x};
        ggml_tensor* out =
                ggml_custom_4d(ctx, GGML_TYPE_F16, tw, th, x->ne[2], x->ne[3],
                               args, 1, nullptr, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(out, "acv_upscale_bilinear_f16");
        ((int32_t*)out->op_params)[0] = mode_flags;
        if (ggml_backend_supports_op(be.handle, out)) return out;
        return nullptr;
    }
    ggml_tensor* conv_2d_p16(ggml_context* ctx,
                             ggml_tensor* w_,
                             ggml_tensor* in,
                             int s0,
                             int s1,
                             int p0,
                             int p1,
                             int d0 = 1,
                             int d1 = 1,
                             ggml_tensor* bias = nullptr) const {
        if (ggml_tensor* fast = conv2d_implicit_f16(ctx, w_, in, s0, s1, p0, p1,
                                                    d0, d1, bias)) {
            return fast;
        }
        ggml_tensor* im2col = ggml_im2col(ctx, w_, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F16);
        ggml_tensor* r = mul_mat_f16(
                ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                                im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                ggml_reshape_2d(ctx, w_, w_->ne[0] * w_->ne[1] * w_->ne[2],
                                w_->ne[3]));
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], im2col->ne[3],
                            w_->ne[3]);
        return conv_out_p16(ctx, r, bias);
    }

    ggml_tensor* conv3x3_rep(ggml_context* ctx,
                             ggml_tensor* x,
                             const std::string& p) const {
        ggml_tensor* wt = w((p + ".weight").c_str());
        if (ph16()) {
            ggml_tensor* w16_ = w16(ctx, wt);
            ggml_tensor* b16 = w16(ctx, w((p + ".bias").c_str()));
            if (ggml_tensor* fast = conv2d_implicit_f16(ctx, w16_, x, 1, 1, 1,
                                                        1, 1, 1, b16, true)) {
                return fast;
            }
            ggml_tensor* xp = pad_replicate(ctx, x);
            return conv_2d_p16(ctx, w16_, xp, 1, 1, 0, 0, 1, 1, b16);
        }
        ggml_tensor* xp = pad_replicate(ctx, x);
        ggml_tensor* r = pconv(ctx, wt, xp, 1, 1, 0, 0, 1, 1);
        ggml_tensor* b = w((p + ".bias").c_str());
        if (r->type == GGML_TYPE_F16) b = w16(ctx, b);
        return ggml_add(ctx, r, bias4(ctx, b, r->ne[2]));
    }

    ggml_tensor* conv1x1_p(ggml_context* ctx,
                           ggml_tensor* x,
                           const std::string& p) const {
        ggml_tensor* wt = w((p + ".weight").c_str());
        if (ph16()) {
            return conv_2d_p16(ctx, w16(ctx, wt), x, 1, 1, 0, 0, 1, 1,
                               w16(ctx, w((p + ".bias").c_str())));
        }
        ggml_tensor* r = pconv(ctx, wt, x, 1, 1, 0, 0, 1, 1);
        ggml_tensor* b = w((p + ".bias").c_str());
        if (r->type == GGML_TYPE_F16) b = w16(ctx, b);
        return ggml_add(ctx, r, bias4(ctx, b, r->ne[2]));
    }

    // Motion-mask F16 island (Metal, non-f32 tiers): the Hiera encoder and
    // FPN are memory-traffic bound on 1024x1024 feature maps (96..768 ch x
    // mm_batch frames), so the whole stream runs F16 between one entry cast
    // on the input image and one exit cast on the logits.
    bool mmask16() const {
        return ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
               !opts.f32_accuracy && m->meta.dtype != "f32";
    }
    // F16-activity conv for the motion-mask island: F16 weights/activation
    // and an F16 result through mul_mat_f16 (Metal F16 GEMM store).
    ggml_tensor* conv_p16(ggml_context* ctx,
                          ggml_tensor* w_,
                          ggml_tensor* in,
                          int s0,
                          int s1,
                          int p0,
                          int p1,
                          int d0,
                          int d1,
                          ggml_tensor* bias = nullptr) const {
        if (ggml_tensor* fast = conv2d_implicit_f16(ctx, w_, in, s0, s1, p0, p1,
                                                    d0, d1, bias)) {
            return fast;
        }
        ggml_tensor* im2col = ggml_im2col(ctx, w_, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F16);
        ggml_tensor* r = mul_mat_f16(
                ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                                im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                ggml_reshape_2d(ctx, w_, w_->ne[0] * w_->ne[1] * w_->ne[2],
                                w_->ne[3]));
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], im2col->ne[3],
                            w_->ne[3]);
        return conv_out_p16(ctx, r, bias);
    }
    ggml_tensor* conv1x1_p16(ggml_context* ctx,
                             ggml_tensor* x,
                             const std::string& p) const {
        ggml_tensor* wt = w16(ctx, w((p + ".weight").c_str()));
        ggml_tensor* b = w16(ctx, w((p + ".bias").c_str()));
        return conv_p16(ctx, wt, x, 1, 1, 0, 0, 1, 1, b);
    }

    // Vulkan GN(1,C) decomposition (upstream lev13 gn_vk): the Vulkan
    // group_norm shader launches ONE workgroup per group, so the phead's
    // groups=1 norm serializes the whole tensor on 512 threads. Builder-side
    // decomposition, NO ggml patch: reshape each frame to {B, R} rows (B =
    // power-of-two chunk count) and tree-reduce with log2 parallel ADDs
    // (view_3d halves), then mean/var via E[x^2]-mean^2 (f32 accumulation,
    // same single-pass formula as the CUDA mb kernel) and broadcast
    // normalize. Every ADD is a full-grid elementwise kernel -> occupancy
    // instead of one block. pi4-only (conv_residual); the halving tree needs
    // n/S to be a power of two, other shapes fall back to ggml_group_norm.
    ggml_tensor* gn_vk(ggml_context* ctx,
                       ggml_tensor* x,
                       int n_groups,
                       float eps) const {
        const int64_t n = ggml_nelements(x);
        const int64_t npf = n / (x->ne[3] > 0 ? x->ne[3] : 1);
        if (ggml_common::to_lower(be.name).rfind("vulkan", 0) != 0 ||
            n_groups != 1 || n < 8192 || eps != 1e-5f ||
            (npf & (npf - 1)) != 0 ||
            (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16))
            return ggml_group_norm(ctx, x, n_groups, eps);
        // F16 island input: the tree ALWAYS reduces in F32; the stats cast
        // back to the input type for the final normalize (f32 accumulation,
        // half store — patches 0039/0041 semantics).
        const bool h = x->type == GGML_TYPE_F16;
        ggml_tensor* xc = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
        if (h) xc = ggml_cast(ctx, xc, GGML_TYPE_F32);
        // power-of-two chunk count B <= 4096; the S axis is carried through
        // every view so the stats stay {1,1,S} (GN(1,C) normalizes each
        // frame independently; collapsing S would mix the frames).
        const int64_t S = x->ne[3];
        int64_t B = 1;
        while (B * 2 <= n / S && B < 4096) B *= 2;
        const int64_t R = n / (B * S);
        auto tree_sum = [&](ggml_tensor* t) {
            ggml_tensor* s = ggml_reshape_3d(ctx, t, B, R, S);
            for (int64_t r = R; r > 1; r /= 2) {
                ggml_tensor* v = ggml_view_3d(ctx, s, B, r / 2, S, s->nb[1],
                                              s->nb[2], 0);
                ggml_tensor* u = ggml_view_3d(ctx, s, B, r / 2, S, s->nb[1],
                                              s->nb[2], (r / 2) * s->nb[1]);
                s = ggml_add(ctx, v, u);
            }
            // s = {B,1,S} chunk partials -> reduce B to ONE row/frame
            s = ggml_reshape_3d(ctx, s, 1, B, S);
            for (int64_t b = B; b > 1; b /= 2) {
                ggml_tensor* v = ggml_view_3d(ctx, s, 1, b / 2, S, s->nb[1],
                                              s->nb[2], 0);
                ggml_tensor* u = ggml_view_3d(ctx, s, 1, b / 2, S, s->nb[1],
                                              s->nb[2], (b / 2) * s->nb[1]);
                s = ggml_add(ctx, v, u);
            }
            return s;  // {1,1,S}: per-frame total sum, f32
        };
        ggml_tensor* sum = tree_sum(xc);
        ggml_tensor* sq = ggml_mul(ctx, xc, xc);
        ggml_tensor* sumsq = tree_sum(sq);
        ggml_tensor* mean = ggml_scale(ctx, sum, 1.0f / (float)(n / S));
        // var = E[x^2] - mean^2 (f32; the CUDA mb kernel's formula)
        ggml_tensor* var =
                ggml_sub(ctx, ggml_scale(ctx, sumsq, 1.0f / (float)(n / S)),
                         ggml_mul(ctx, mean, mean));
        // 1/sqrt(var+eps) from the per-graph in_eps4 constant input; the
        // 1.0 numerator is eps*1e5 (cross-graph constant refs are forbidden).
        ggml_tensor* one = ggml_scale(ctx, in_eps4, 1.0e5f);
        // ggml_div requires can_repeat(denom, numer): broadcast the scalar
        // numerator to the stats' {1,1,1,S} with REPEAT (t0's motion branch
        // is S>1); shape the denominator 4D too so can_repeat holds.
        ggml_tensor* denom = ggml_reshape_4d(
                ctx, ggml_sqrt(ctx, ggml_add(ctx, var, in_eps4)), 1, 1, 1, S);
        ggml_tensor* scale = ggml_div(ctx, ggml_repeat(ctx, one, denom), denom);
        // {1,1,S} per-frame stats -> {1,1,1,S} broadcast over {W,H,C,S}
        mean = ggml_reshape_4d(ctx, mean, 1, 1, 1, S);
        scale = ggml_reshape_4d(ctx, scale, 1, 1, 1, S);
        if (h) {
            mean = ggml_cast(ctx, mean, GGML_TYPE_F16);
            scale = ggml_cast(ctx, scale, GGML_TYPE_F16);
        }
        return ggml_mul(ctx, ggml_sub(ctx, x, mean), scale);
    }

    // Pi4 ConvResidual (layers.py): GN(1,C)+affine -> ReLU -> conv3x3(rep)
    // -> GN(C/32,C)+affine -> ReLU -> conv3x3(rep); residual add.
    // Under ph16 the GN/affine/ReLU/pad chain runs F16 (f32 accumulation
    // inside the GN kernels, patches 0039/0040 on CUDA, 0041/0042 + gn_vk
    // on Vulkan) and the residual HIGHWAY stays F16 too — x arrives F16
    // and no exit cast is needed (probe: global max 11.55, s=1). Tracking
    // callers (a_ph16=false) keep the F32 stream; gn_vk still decomposes
    // their groups=1 norms on Vulkan.
    ggml_tensor* conv_residual(ggml_context* ctx,
                               ggml_tensor* x,
                               const std::string& p) const {
        const int64_t Cc = x->ne[2];
        const bool isl = ph16();
        ggml_tensor* xi = (isl && x->type != GGML_TYPE_F16)
                                  ? ggml_cast(ctx, x, GGML_TYPE_F16)
                                  : x;
        auto gnw = [&](const char* n) {
            ggml_tensor* t = w(n);
            return isl ? w16(ctx, t) : t;
        };
        ggml_tensor* a = gn_vk(ctx, xi, 1, 1e-5f);
        a = ggml_mul(ctx, a,
                     ggml_reshape_4d(ctx, gnw((p + ".layers.0.weight").c_str()),
                                     1, 1, Cc, 1));
        a = ggml_add(ctx, a,
                     bias4(ctx, gnw((p + ".layers.0.bias").c_str()), Cc));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.2");
        a = gn_vk(ctx, a, Cc / 32, 1e-5f);
        a = ggml_mul(ctx, a,
                     ggml_reshape_4d(ctx, gnw((p + ".layers.3.weight").c_str()),
                                     1, 1, Cc, 1));
        a = ggml_add(ctx, a,
                     bias4(ctx, gnw((p + ".layers.3.bias").c_str()), Cc));
        a = ggml_relu(ctx, a);
        a = conv3x3_rep(ctx, a, p + ".layers.5");
        return ggml_add(ctx, x, a);
    }

    // Multi-channel PixelShuffle(2): {W, H, 4*Co, N} -> {2W, 2H, Co, N}.
    // torch out[c, y, x] = in[c*4 + (y%2)*2 + x%2, y/2, x/2], i.e. a
    // stride-4 view over ne2 per phase plane (i = y phase, j = x phase).
    ggml_tensor* pixel_shuffle2(ggml_context* ctx, ggml_tensor* a) const {
        const int64_t W4 = a->ne[0], H4 = a->ne[1];
        const int64_t Co = a->ne[2] / 4;
        const int64_t N = a->ne[3];
        ggml_tensor* g[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                g[i][j] = ggml_cont(
                        ctx, ggml_view_4d(ctx, a, W4, H4, Co, N, a->nb[1],
                                          a->nb[2] * 4, a->nb[3],
                                          (size_t)(i * 2 + j) * a->nb[2]));
        ggml_tensor* xc[2];
        for (int i = 0; i < 2; i++) {
            ggml_tensor* u = ggml_reshape_4d(
                    ctx, ggml_concat(ctx, g[i][0], g[i][1], 0), W4, 2, H4, Co);
            xc[i] = ggml_cont(
                    ctx, ggml_reshape_4d(ctx,
                                         ggml_cont(ctx, ggml_permute(ctx, u, 1,
                                                                     0, 2, 3)),
                                         2 * W4, H4, Co, N));
        }
        ggml_tensor* v = ggml_reshape_4d(ctx, ggml_concat(ctx, xc[0], xc[1], 1),
                                         2 * W4, H4, 2, Co);
        return ggml_cont(
                ctx,
                ggml_reshape_4d(
                        ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)),
                        2 * W4, 2 * H4, Co, N));
    }

    // upsample_block: conv3x3(in->4*out, rep) -> PixelShuffle(2) ->
    // conv3x3(out->out, rep)
    ggml_tensor* resampler(ggml_context* ctx,
                           ggml_tensor* x,
                           const std::string& p) const {
        ggml_tensor* a = conv3x3_rep(ctx, x, p + ".0");
        a = pixel_shuffle2n(ctx, a);
        return conv3x3_rep(ctx, a, p + ".2");
    }

    // Release only the main graph's contexts/buffers so the graph can be
    // rebuilt with a finer query split while the staged weights (wctx/wbuf)
    // and backend stay alive.
    void free_main_graph() {
        auto purge = [&](auto& cache) {
            for (auto it = cache.begin(); it != cache.end();) {
                if (it->first.first == gctx) {
                    it = cache.erase(it);
                } else {
                    ++it;
                }
            }
        };
        if (gctx != nullptr) {
            purge(w16cache);
            purge(w16scache);
            purge(qkv_wcache);
        }
        if (galloc) {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        if (gctx) {
            ggml_free(gctx);
            gctx = nullptr;
        }
        if (ibuf) {
            ggml_backend_buffer_free(ibuf);
            ibuf = nullptr;
        }
        if (ictx) {
            ggml_free(ictx);
            ictx = nullptr;
        }
        graph = nullptr;
        in_images = nullptr;
        out_pose_raw4 = nullptr;
        out_scale = nullptr;
        out_geom = nullptr;
        out_motion = nullptr;
    }

    bool build_main() {
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;
        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_one = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_one);
        const int Nenc = kPrefix + P;
        auto rope_in = [&](int64_t w, int64_t h, int64_t t, int64_t b) {
            ggml_tensor* x =
                    ggml_new_tensor_4d(ictx, GGML_TYPE_F32, w, h, t, b);
            ggml_set_input(x);
            return x;
        };
        in_cos_enc = rope_in(dh, nh, Nenc, S);
        in_sin_enc = rope_in(dh, nh, Nenc, S);
        in_cos_fy = rope_in(32, nh, Nd, S);
        in_sin_fy = rope_in(32, nh, Nd, S);
        in_cos_fx = rope_in(32, nh, Nd, S);
        in_sin_fx = rope_in(32, nh, Nd, S);
        in_cos_my = rope_in(32, 12, Nd, S);
        in_sin_my = rope_in(32, 12, Nd, S);
        in_cos_mx = rope_in(32, 12, Nd, S);
        in_sin_mx = rope_in(32, 12, Nd, S);
        in_cos_sy = rope_in(32, 12, (int64_t)S * P, 1);
        in_sin_sy = rope_in(32, 12, (int64_t)S * P, 1);
        in_cos_sx = rope_in(32, 12, (int64_t)S * P, 1);
        in_sin_sx = rope_in(32, 12, (int64_t)S * P, 1);
        in_cos_qy = rope_in(32, 12, 1, 1);
        in_sin_qy = rope_in(32, 12, 1, 1);
        in_cos_qx = rope_in(32, 12, 1, 1);
        in_sin_qx = rope_in(32, 12, 1, 1);

        const size_t kNodes = 40000;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;

        // ---- encoder ----
        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        ggml_tensor* x =
                pconv(gctx, w("enc.patch_embed.weight"), img,
                      m->meta.patch_size, m->meta.patch_size, 0, 0, 1, 1);
        x = ggml_add(gctx, x, bias4(gctx, w("enc.patch_embed.bias"), C));
        x = ggml_cont(gctx,
                      ggml_permute(gctx, x, 1, 2, 0, 3));  // {C, Wp, Hp, S}
        x = ggml_reshape_3d(gctx, x, C, P, S);             // {C, P, S}
        ggml_tensor* pre = ggml_repeat(
                gctx, w("enc.prefix_tokens"),
                ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, kPrefix, S));
        // Encoder island entry: the residual stream runs in the
        // 1/kF16ActScale domain (outlier 129739 -> 32434, inside F16);
        // prefix tokens are scaled the same way so the concat is
        // domain-consistent. The periodic rope tables get F16 copies
        // (cached, shared by all 24 blocks).
        const bool e16 = enc16();
        ggml_tensor *cos_enc = in_cos_enc, *sin_enc = in_sin_enc;
        if (e16) {
            x = ggml_cast(gctx, ggml_scale(gctx, x, 1.0f / kF16ActScale),
                          GGML_TYPE_F16);
            pre = ggml_cast(gctx, ggml_scale(gctx, pre, 1.0f / kF16ActScale),
                            GGML_TYPE_F16);
            cos_enc = w16(gctx, in_cos_enc);
            sin_enc = w16(gctx, in_sin_enc);
        }
        x = ggml_concat(gctx, pre, x, 1);  // {C, Nenc, S}
        ggml_tensor *inter1 = nullptr, *inter2 = nullptr;
        for (int i = 0; i < m->meta.depth; i++) {
            x = e16 ? block4_16(gctx, x, "enc.blocks." + std::to_string(i), C,
                                nh, false, cos_enc, sin_enc, nullptr, nullptr,
                                nullptr, nullptr, Nenc, S, nullptr, true)
                    : block4(gctx, x, "enc.blocks." + std::to_string(i), C, nh,
                             false, in_cos_enc, in_sin_enc, nullptr, nullptr,
                             nullptr, nullptr, Nenc, S, nullptr, true);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(x, "p4_enc_blk" + std::to_string(i));
#endif
            if (i == 11 || i == 17) {
                // intermediate tap: final norm over ALL tokens, patch slice
                // (LN is scale-invariant, so the tap leaves the scaled
                // highway domain — no exit rescale downstream)
                ggml_tensor* t = e16 ? ln16(gctx, x, w("enc.norm.weight"),
                                            w("enc.norm.bias"), 1e-5f)
                                     : ln(gctx, x, w("enc.norm.weight"),
                                          w("enc.norm.bias"), 1e-5f);
                t = ggml_cont(gctx,
                              ggml_view_3d(gctx, t, C, P, S, t->nb[1], t->nb[2],
                                           (size_t)kPrefix * C *
                                                   ggml_type_size(t->type)));
                if (i == 11)
                    inter1 = t;
                else
                    inter2 = t;
            }
        }
        ggml_tensor* enc_cat = ggml_concat(gctx, inter1, inter2, 0);
        ggml_tensor* enc_out =
                e16 ? lin16(gctx, enc_cat, w("enc.projection.weight"),
                            w("enc.projection.bias"))
                    : lin(gctx, enc_cat, w("enc.projection.weight"),
                          w("enc.projection.bias"));
        // island exit: the tap LN already left the scaled highway domain
        // (scale-invariant) and the projection weight is plain, so enc_out
        // is in the true domain; only the type needs casting back.
        if (e16) enc_out = ggml_cast(gctx, enc_out, GGML_TYPE_F32);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(enc_out, "p4_enc_out");
#endif

        // ---- geometry decoder ----
        ggml_tensor* reg = w("gdec.register_tokens");  // {C, 5, 1, 1}
        ggml_tensor* reg_all = ggml_repeat(
                gctx,
                ggml_view_3d(gctx, reg, C, kPrefix, 1, reg->nb[1], reg->nb[2],
                             0),
                ggml_new_tensor_3d(gctx, GGML_TYPE_F32, C, kPrefix, S));
        ggml_tensor* features =
                ggml_concat(gctx, reg_all, enc_out, 1);  // {C, Nd, S}
        // torch also returns `initial` (the pre-decoder tokens) for the
        // motion decoder; the geometry path never reads it back.
        ggml_tensor* initial = features;
        // F16 island entry: the F32 concat stays `initial` (the motion
        // decoder reads F32); the geometry loop runs on its own F16 copy.
        // s=1 — see dec16().
        const bool d16 = dec16();
        ggml_tensor *cos_fy = in_cos_fy, *sin_fy = in_sin_fy,
                    *cos_fx = in_cos_fx, *sin_fx = in_sin_fx;
        if (d16) {
            features = ggml_cast(gctx, features, GGML_TYPE_F16);
            cos_fy = w16(gctx, in_cos_fy);
            sin_fy = w16(gctx, in_sin_fy);
            cos_fx = w16(gctx, in_cos_fx);
            sin_fx = w16(gctx, in_sin_fx);
        }
        for (int step = 0; step < m->meta.aa_depth; step++) {
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            dbg_step = step;
#endif
            ggml_tensor* fg = time_gates(gctx, "gdec.frame_gates", step);
            if (d16) {
                features = block4_16(gctx, features, "gdec.frame_block", C, nh,
                                     true, nullptr, nullptr, cos_fy, sin_fy,
                                     cos_fx, sin_fx, Nd, S,
                                     ggml_cast(gctx, fg, GGML_TYPE_F16), false);
            } else {
                features = block4(gctx, features, "gdec.frame_block", C, nh,
                                  true, nullptr, nullptr, in_cos_fy, in_sin_fy,
                                  in_cos_fx, in_sin_fx, Nd, S, fg, true);
            }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(features,
                          "p4_dec_step" + std::to_string(step) + "_frame");
#endif
            ggml_tensor* xg = ggml_reshape_3d(gctx, features, C, Nd * S, 1);
            ggml_tensor* gg = time_gates(gctx, "gdec.global_gates", step);
            if (d16) {
                xg = block4_16(gctx, xg, "gdec.global_block", C, nh, true,
                               nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, Nd * S, 1,
                               ggml_cast(gctx, gg, GGML_TYPE_F16), false);
            } else {
                xg = block4(gctx, xg, "gdec.global_block", C, nh, true, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, Nd * S,
                            1, gg, true);
            }
            features = ggml_cont(gctx, ggml_reshape_3d(gctx, xg, C, Nd, S));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (MAP_DUMP_ACTIVE())
                dump_node(features,
                          "p4_dec_step" + std::to_string(step) + "_global");
#endif
        }
        if (d16) {
            features = block4_16(gctx, features, "gdec.readout", C, nh, true,
                                 nullptr, nullptr, cos_fy, sin_fy, cos_fx,
                                 sin_fx, Nd, S, nullptr, false);
            // island exit: the readout output is the raw residual stream —
            // cast back for the F32 consumers (out_geom / camera head /
            // motion spatial_condition); s=1, no rescale needed.
            features = ggml_cast(gctx, features, GGML_TYPE_F32);
        } else {
            features = block4(gctx, features, "gdec.readout", C, nh, true,
                              nullptr, nullptr, in_cos_fy, in_sin_fy, in_cos_fx,
                              in_sin_fx, Nd, S, nullptr, true);
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (MAP_DUMP_ACTIVE()) dump_node(features, "p4_readout_out");
#endif
        out_geom = ggml_cont(
                gctx, ggml_view_3d(gctx, features, C, P, S, features->nb[1],
                                   features->nb[2],
                                   (size_t)kPrefix * C *
                                           sizeof(float)));  // {C, P, S}
        ggml_set_output(out_geom);

        // ---- motion decoder (tracking only; official MotionDecoder) ----
        // Starts from the geometry decoder's INITIAL tokens (register+encoder
        // concat, `initial` above), runs motion_steps frame/global steps where
        // each block is conditioned on the geometry READOUT features via
        // SpatialCondition, then a rope readout. The geometry path is
        // untouched when opts.tracking is off.
        if (opts.tracking) {
            const bool m16 = mdec16();
            ggml_tensor *cos_fy16 = in_cos_fy, *sin_fy16 = in_sin_fy,
                        *cos_fx16 = in_cos_fx, *sin_fx16 = in_sin_fx;
            ggml_tensor* mf = initial;
            if (m16) {
                mf = ggml_cast(gctx, mf, GGML_TYPE_F16);
                cos_fy16 = w16(gctx, in_cos_fy);
                sin_fy16 = w16(gctx, in_sin_fy);
                cos_fx16 = w16(gctx, in_cos_fx);
                sin_fx16 = w16(gctx, in_sin_fx);
            }
            for (int step = 0; step < m->meta.motion_steps; step++) {
                ggml_tensor* fmod[4];
                spatial_condition(gctx, features, "mdec.frame_condition", step,
                                  fmod);
                ggml_tensor* fg = time_gates(gctx, "mdec.frame_gates", step);
                if (m16) {
                    ggml_tensor* fmod16[4];
                    for (int i = 0; i < 4; i++)
                        fmod16[i] = ggml_cast(gctx, fmod[i], GGML_TYPE_F16);
                    mf = block4_16(gctx, mf, "mdec.frame_block", C, nh, true,
                                   nullptr, nullptr, cos_fy16, sin_fy16,
                                   cos_fx16, sin_fx16, Nd, S,
                                   ggml_cast(gctx, fg, GGML_TYPE_F16), false,
                                   fmod16);
                } else {
                    mf = block4(gctx, mf, "mdec.frame_block", C, nh, true,
                                nullptr, nullptr, in_cos_fy, in_sin_fy,
                                in_cos_fx, in_sin_fx, Nd, S, fg, true, fmod);
                }
                ggml_tensor* xg = ggml_reshape_3d(gctx, mf, C, Nd * S, 1);
                ggml_tensor* ggeom =
                        ggml_reshape_3d(gctx, features, C, Nd * S, 1);
                ggml_tensor* gmod[4];
                spatial_condition(gctx, ggeom, "mdec.global_condition", step,
                                  gmod);
                ggml_tensor* gg = time_gates(gctx, "mdec.global_gates", step);
                if (m16) {
                    ggml_tensor* gmod16[4];
                    for (int i = 0; i < 4; i++)
                        gmod16[i] = ggml_cast(gctx, gmod[i], GGML_TYPE_F16);
                    xg = block4_16(gctx, xg, "mdec.global_block", C, nh, true,
                                   nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, Nd * S, 1,
                                   ggml_cast(gctx, gg, GGML_TYPE_F16), false,
                                   gmod16, 1e-5f);
                } else {
                    xg = block4(gctx, xg, "mdec.global_block", C, nh, true,
                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                nullptr, Nd * S, 1, gg, true, gmod, 1e-5f,
                                mdec_kv16());
                }
                mf = ggml_cont(gctx, ggml_reshape_3d(gctx, xg, C, Nd, S));
            }
            if (m16) {
                mf = block4_16(gctx, mf, "mdec.readout", C, nh, true, nullptr,
                               nullptr, cos_fy16, sin_fy16, cos_fx16, sin_fx16,
                               Nd, S, nullptr, false);
                mf = ggml_cast(gctx, mf, GGML_TYPE_F32);
            } else {
                mf = block4(gctx, mf, "mdec.readout", C, nh, true, nullptr,
                            nullptr, in_cos_fy, in_sin_fy, in_cos_fx, in_sin_fx,
                            Nd, S, nullptr, true);
            }
            // official downstream takes motion[:, 5:] (drop the 5 registers)
            ggml_tensor* mp =
                    ggml_view_3d(gctx, mf, C, P, S, mf->nb[1], mf->nb[2],
                                 (size_t)kPrefix * C * sizeof(float));
            out_motion = ggml_cont(gctx, mp);  // {C, P, S}
            ggml_set_output(out_motion);
        }

        // ---- camera head (B = S, frame-decomposed) ----
        ggml_tensor* f = lin(gctx, features, w("mhead.projects.weight"),
                             w("mhead.projects.bias"));  // {768, Nd, S}
        for (int b = 0; b < m->meta.head_depth; b++) {
            f = block4(gctx, f, "mhead.blocks." + std::to_string(b), 768, 12,
                       false, nullptr, nullptr, in_cos_my, in_sin_my, in_cos_mx,
                       in_sin_mx, Nd, S, nullptr, false);
        }
        f = lin(gctx, f, w("mhead.linear_out.weight"),
                w("mhead.linear_out.bias"));  // {512, Nd, S}
        f = ggml_cont(gctx,
                      ggml_view_3d(gctx, f, 512, P, S, f->nb[1], f->nb[2],
                                   (size_t)kPrefix * 512 * sizeof(float)));
        for (int b = 0; b < 2; b++) {
            const std::string p =
                    "mhead.res_conv." + std::to_string(b) + ".res_conv";
            ggml_tensor* r =
                    ggml_relu(gctx, lin(gctx, f, w((p + "1.weight").c_str()),
                                        w((p + "1.bias").c_str())));
            r = ggml_relu(gctx, lin(gctx, r, w((p + "2.weight").c_str()),
                                    w((p + "2.bias").c_str())));
            r = ggml_relu(gctx, lin(gctx, r, w((p + "3.weight").c_str()),
                                    w((p + "3.bias").c_str())));
            f = ggml_add(gctx, f, r);
        }
        // token mean over the (Wp, Hp) grid
        f = ggml_reshape_4d(gctx, f, 512, Wp, Hp, S);
        f = ggml_cont(gctx,
                      ggml_permute(gctx, f, 2, 0, 1, 3));  // {Wp, Hp, 512, S}
        f = ggml_pool_2d(gctx, f, GGML_OP_POOL_AVG, Wp, Hp, Wp, Hp, 0.0f, 0.0f);
        f = ggml_reshape_3d(gctx, f, 512, 1, S);
        f = ggml_relu(gctx, lin(gctx, f, w("mhead.more_mlps.0.weight"),
                                w("mhead.more_mlps.0.bias")));
        f = ggml_relu(gctx, lin(gctx, f, w("mhead.more_mlps.2.weight"),
                                w("mhead.more_mlps.2.bias")));
        out_pose_raw4 = lin(gctx, f, w("mhead.pose.weight"),
                            w("mhead.pose.bias"));  // {12, 1, S}
        ggml_set_output(out_pose_raw4);

        // ---- metric head (scale token cross-attends ALL patch tokens) ----
        ggml_tensor* ctx_all =
                ggml_reshape_3d(gctx, out_geom, C, (int64_t)P * S, 1);
        ggml_tensor* context = lin(gctx, ctx_all, w("shead.projects_y.weight"),
                                   w("shead.projects_y.bias"));
        ggml_tensor* q =
                lin(gctx, w("shead.token"), w("shead.projects_x.weight"),
                    w("shead.projects_x.bias"));  // {768, 1, 1}
        for (int b = 0; b < 2; b++) {
            const std::string p = "shead.blocks." + std::to_string(b);
            ggml_tensor* qn = ln(gctx, q, w((p + ".norm2.weight").c_str()),
                                 w((p + ".norm2.bias").c_str()), 1e-6f);
            ggml_tensor* cn =
                    ln(gctx, context, w((p + ".norm_y.weight").c_str()),
                       w((p + ".norm_y.bias").c_str()), 1e-6f);
            ggml_tensor* qq =
                    lin(gctx, qn, w((p + ".cross_attn.q_proj.weight").c_str()),
                        w((p + ".cross_attn.q_proj.bias").c_str()));
            ggml_tensor* kk =
                    lin(gctx, cn, w((p + ".cross_attn.k_proj.weight").c_str()),
                        w((p + ".cross_attn.k_proj.bias").c_str()));
            ggml_tensor* vv =
                    lin(gctx, cn, w((p + ".cross_attn.v_proj.weight").c_str()),
                        w((p + ".cross_attn.v_proj.bias").c_str()));
            qq = ggml_reshape_4d(gctx, qq, 64, 12, 1, 1);
            kk = ggml_reshape_4d(gctx, kk, 64, 12, (int64_t)S * P, 1);
            vv = ggml_reshape_4d(gctx, vv, 64, 12, (int64_t)S * P, 1);
            qq = rope_grid(gctx, qq, in_cos_qy, in_sin_qy, in_cos_qx,
                           in_sin_qx);
            kk = rope_grid(gctx, kk, in_cos_sy, in_sin_sy, in_cos_sx,
                           in_sin_sx);
            qq = ggml_cont(gctx, ggml_permute(gctx, qq, 0, 2, 1, 3));
            kk = ggml_cont(gctx, ggml_permute(gctx, kk, 0, 2, 1, 3));
            vv = ggml_cont(gctx, ggml_permute(gctx, vv, 0, 2, 1, 3));
            ggml_tensor* att =
                    flash_attn(gctx, qq, kk, vv, 1.0f / 8.0f, f32_attn());
            att = ggml_reshape_3d(gctx, att, 768, 1, 1);
            att = lin(gctx, att, w((p + ".cross_attn.proj.weight").c_str()),
                      w((p + ".cross_attn.proj.bias").c_str()));
            q = ggml_add(gctx, q, att);
            ggml_tensor* m = ln(gctx, q, w((p + ".norm3.weight").c_str()),
                                w((p + ".norm3.bias").c_str()), 1e-6f);
            m = lin(gctx, m, w((p + ".mlp.fc1.weight").c_str()),
                    w((p + ".mlp.fc1.bias").c_str()));
            m = ggml_gelu_erf(gctx, m);
            m = lin(gctx, m, w((p + ".mlp.fc2.weight").c_str()),
                    w((p + ".mlp.fc2.bias").c_str()));
            q = ggml_add(gctx, q, m);
        }
        out_scale = ggml_exp(gctx, lin(gctx, q, w("shead.output.weight"),
                                       w("shead.output.bias")));
        ggml_set_output(out_scale);

        graph = ggml_new_graph_custom(gctx, kNodes, false);
        ggml_build_forward_expand(graph, out_geom);
        if (out_motion) ggml_build_forward_expand(graph, out_motion);
        ggml_build_forward_expand(graph, out_pose_raw4);
        ggml_build_forward_expand(graph, out_scale);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // keep the parity-dump tensors alive: without an expand the gallocr
        // treats them as reusable intermediates and the dumps read garbage
        for (size_t i = 0; i < dbg_nodes.size(); i++)
            ggml_build_forward_expand(graph, dbg_nodes[i]);
#endif
        tag_f32_no_tf32(graph);
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph("pi4")) return false;
        // static inputs are uploaded once; only in_images changes per run
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        const float one = 1.0f;
        ggml_backend_tensor_set(in_one, &one, 0, sizeof(float));
        auto upl = [&](ggml_tensor* t, const std::vector<float>& v) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        };
        upl(in_cos_enc, host_cos_enc);
        upl(in_sin_enc, host_sin_enc);
        upl(in_cos_fy, host_cos_fy);
        upl(in_sin_fy, host_sin_fy);
        upl(in_cos_fx, host_cos_fx);
        upl(in_sin_fx, host_sin_fx);
        upl(in_cos_my, host_cos_my);
        upl(in_sin_my, host_sin_my);
        upl(in_cos_mx, host_cos_mx);
        upl(in_sin_mx, host_sin_mx);
        upl(in_cos_sy, host_cos_sy);
        upl(in_sin_sy, host_sin_sy);
        upl(in_cos_sx, host_cos_sx);
        upl(in_sin_sx, host_sin_sx);
        upl(in_cos_qy, host_cos_qy);
        upl(in_sin_qy, host_sin_qy);
        upl(in_cos_qx, host_cos_qx);
        upl(in_sin_qx, host_sin_qx);
        log_info("pi4: main graph built (%d nodes)", ggml_graph_n_nodes(graph));
        return true;
    }

    // Graph A (per frame): point head conv pyramid + confidence head +
    // refiner condition from the frame's decoder patch tokens; static inputs
    // are the five coordinate-channel tables.
    bool build_graph_a() {
        a_batch = 1;
        if (S > 8) {
            for (int d = 8; d <= 16; d++)
                if (S % d == 0) a_batch = d;
            if (a_batch == 1) a_batch = 16;
        }
        actx = ggml_init({ggml_tensor_overhead() * 96, nullptr, true});
        if (!actx) return false;
        a_tok = ggml_new_tensor_3d(actx, GGML_TYPE_F32, C, P, a_batch);
        ggml_set_input(a_tok);
        // gn_vk constant (Vulkan only; other backends never reference it)
        if (ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0) {
            in_eps4 = ggml_new_tensor_4d(actx, GGML_TYPE_F32, 1, 1, 1, 1);
            ggml_set_input(in_eps4);
        }
        for (int l = 0; l < 5; l++) {
            a_uv[l] = ggml_new_tensor_4d(actx, GGML_TYPE_F32, Wp << l, Hp << l,
                                         2, 1);
            ggml_set_input(a_uv[l]);
            if (a_batch > 1) {
                a_uvb[l] = ggml_new_tensor_4d(actx, GGML_TYPE_F32, Wp << l,
                                              Hp << l, 2, a_batch);
                ggml_set_input(a_uvb[l]);
            } else {
                a_uvb[l] = a_uv[l];
            }
        }
        const size_t kNodesA = 4096;
        ggml_init_params gp{ggml_tensor_overhead() * kNodesA +
                                    ggml_graph_overhead_custom(kNodesA, false),
                            nullptr, true};
        ggml_context* gc = ggml_init(gp);
        if (!gc) return false;
        a_ph16 = true;  // ph16 island scope: graph A construction only

        // base token grid: {C, P, B} -> {Wp, Hp, C, B} (p = y*Wp + x)
        // ph16: the whole graph A stream runs F16 — cast the tokens at
        // entry (before the permute+cont, halving that copy too) and the
        // static uv tables once (w16 cache); the three outputs cast back
        // to F32 for the host reads.
        const bool p16 = ph16();
        ggml_tensor* tok = p16 ? ggml_cast(gc, a_tok, GGML_TYPE_F16) : a_tok;
        auto uv = [&](int l) { return p16 ? w16(gc, a_uvb[l]) : a_uvb[l]; };
        ggml_tensor* base = ggml_cont(gc, ggml_permute(gc, tok, 1, 0, 2, 3));
        base = ggml_reshape_4d(gc, base, Wp, Hp, C, a_batch);
        ggml_tensor* l0 = ggml_concat(gc, base, uv(0), 2);  // {Wp, Hp, C+2, B}

        // ConvPyramid(points). res_blocks are ModuleList(Sequential(...)), so
        // the keys carry the extra ".0".
        ggml_tensor* x = conv1x1_p(gc, l0, "phead.points.input_blocks.0");
        x = conv_residual(gc, x, "phead.points.res_blocks.0.0");
        ggml_tensor* prefix512 = x;
        for (int l = 1; l < 5; l++) {
            x = resampler(gc, x,
                          "phead.points.resamplers." + std::to_string(l - 1));
            x = ggml_add(gc, x,
                         conv1x1_p(gc, uv(l),
                                   "phead.points.input_blocks." +
                                           std::to_string(l)));
            x = conv_residual(
                    gc, x,
                    "phead.points.res_blocks." + std::to_string(l) + ".0");
        }
        a_rays_ld = conv1x1_p(gc, x, "phead.points.output");  // {W,H,3,B}
        if (p16) a_rays_ld = ggml_cast(gc, a_rays_ld, GGML_TYPE_F32);
        ggml_set_output(a_rays_ld);

        // ConfidenceHead: prefix(512) + pyramid[1..4] skip connections
        ggml_tensor* c = prefix512;
        for (int l = 0; l < 4; l++) {
            c = resampler(gc, c,
                          "phead.confidence.resamplers." + std::to_string(l));
            c = ggml_add(gc, c,
                         conv1x1_p(gc, uv(l + 1),
                                   "phead.confidence.input_blocks." +
                                           std::to_string(l)));
            c = conv_residual(
                    gc, c,
                    "phead.confidence.res_blocks." + std::to_string(l) + ".0");
        }
        a_conf = conv1x1_p(gc, c, "phead.confidence.output");  // {W,H,1,B}
        if (p16) a_conf = ggml_cast(gc, a_conf, GGML_TYPE_F32);
        ggml_set_output(a_conf);

        // DepthRefiner feature_projector (conv1x1 -> GELU -> conv1x1)
        ggml_tensor* cd = conv1x1_p(gc, l0, "ref.feature_projector.0");
        cd = ggml_gelu_erf(gc, cd);
        a_cond = conv1x1_p(gc, cd,
                           "ref.feature_projector.2");  // {Wp, Hp, 512, B}
        if (p16) a_cond = ggml_cast(gc, a_cond, GGML_TYPE_F32);
        ggml_set_output(a_cond);

        graph_a = ggml_new_graph_custom(gc, kNodesA, false);
        ggml_build_forward_expand(graph_a, a_rays_ld);
        ggml_build_forward_expand(graph_a, a_conf);
        ggml_build_forward_expand(graph_a, a_cond);
        tag_f32_no_tf32(graph_a);
        a_ph16 = false;
        abuf = ggml_backend_alloc_ctx_tensors(actx, be.handle);
        if (!abuf) {
            out_of_memory = true;
            init_error = "pi4: point head input buffer allocation failed";
            log_error("%s", init_error.c_str());
            return false;
        }
        size_t plan_a = 0;
        if (graph_fits_main_arena(graph_a, &plan_a)) {
            if (!ggml_gallocr_reserve(galloc, graph_a) ||
                !ggml_gallocr_alloc_graph(galloc, graph_a)) {
                out_of_memory = true;
                init_error =
                        "pi4: point head graph for the requested resolution "
                        "does not fit in device memory";
                log_error("%s", init_error.c_str());
                return false;
            }
            log_info(
                    "pi4: graph A shares the main graph arena (%zu MiB <= "
                    "%zu MiB)",
                    plan_a >> 20,
                    ggml_gallocr_get_buffer_size(galloc, 0) >> 20);
        } else {
            agalloc = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(be.handle));
            if (!ggml_gallocr_alloc_graph(agalloc, graph_a)) {
                out_of_memory = true;
                init_error =
                        "pi4: point head graph for the requested resolution "
                        "does not fit in device memory";
                log_error("%s", init_error.c_str());
                return false;
            }
        }
        for (int l = 0; l < 5; l++) {
            ggml_backend_tensor_set(a_uv[l], host_uv[l].data(), 0,
                                    host_uv[l].size() * sizeof(float));
            if (a_batch > 1) {
                std::vector<float> uvb(host_uv[l].size() * a_batch);
                for (int b = 0; b < a_batch; b++)
                    std::memcpy(uvb.data() + (size_t)b * host_uv[l].size(),
                                host_uv[l].data(),
                                host_uv[l].size() * sizeof(float));
                ggml_backend_tensor_set(a_uvb[l], uvb.data(), 0,
                                        uvb.size() * sizeof(float));
            }
        }
        if (ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0) {
            const float epsv = 1e-5f;
            ggml_backend_tensor_set(in_eps4, &epsv, 0, sizeof(float));
        }
        log_info("pi4: graph A built (%d nodes)", ggml_graph_n_nodes(graph_a));
        return true;
    }

    void free_graph_b() {
        if (bgalloc) {
            ggml_gallocr_free(bgalloc);
            bgalloc = nullptr;
        }
        if (bbuf) {
            ggml_backend_buffer_free(bbuf);
            bbuf = nullptr;
        }
        if (bctxg) {
            ggml_free(bctxg);
            bctxg = nullptr;
        }
        if (bctx) {
            ggml_free(bctx);
            bctx = nullptr;
        }
        graph_b = nullptr;
        b_residual = nullptr;
        b_feat = b_cond = b_cond_idx = nullptr;
        for (int l = 0; l < 5; l++) {
            b_idx[l] = zero_row_b[l] = nullptr;
        }
        for (int l = 0; l < 4; l++) {
            b_pool_inv[l] = b_up_idx[l] = nullptr;
            for (int k = 0; k < 8; k++) b_pool_idx[l][k] = nullptr;
        }
        // aug buffers live in bctx; drop them with the graph
        augcpy = false;
        bw16.clear();
        for (int l = 0; l < 5; l++) aug16_b[l] = nullptr;
        for (int l = 0; l < 4; l++)
            aug32_b[l] = aug16u_b[l] = aug32u_b[l] = nullptr;
    }

    // Graph B (per frame per iteration): SparseUNet over the 4D (row, col,
    // zbin) grid. All connectivity arrives as fixed-capacity I32 index inputs
    // with a sentinel zero row appended to every gathered feature. Widths are
    // the persistent gb_caps (n_alive[] was computed by build_refiner_slots
    // right before this call); level 0 is always dense (H*W slots).
    bool build_graph_b() {
        static const int kCh[5] = {32, 64, 128, 256, 512};
        auto al = [&](int l) {
            return l == 0 ? (int64_t)N0 : (int64_t)gb_caps[l];
        };
        bctx = ggml_init({ggml_tensor_overhead() * 256, nullptr, true});
        if (!bctx) return false;
        b_feat = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 3, N0);
        ggml_set_input(b_feat);
        b_cond = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 512, (int64_t)Hp * Wp);
        ggml_set_input(b_cond);
        for (int l = 0; l < 5; l++) {
            b_idx[l] = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(l) * 27);
            ggml_set_input(b_idx[l]);
        }
        for (int l = 0; l < 4; l++) {
            for (int k = 0; k < 8; k++) {
                b_pool_idx[l][k] =
                        ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(l + 1));
                ggml_set_input(b_pool_idx[l][k]);
            }
            b_pool_inv[l] =
                    ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 1, al(l + 1));
            ggml_set_input(b_pool_inv[l]);
            // up-path index i targets level lt = 3 - i
            b_up_idx[l] = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(3 - l));
            ggml_set_input(b_up_idx[l]);
        }
        b_cond_idx = ggml_new_tensor_1d(bctx, GGML_TYPE_I32, al(4));
        ggml_set_input(b_cond_idx);
        // sentinel zero rows live in bctx (the ctx buffer is external to the
        // gallocr): a graph-context tensor would be freed after its last
        // consumer and its block reused, so the "zero" row would go stale.
        ggml_tensor* zbuf[5];
        for (int l = 0; l < 5; l++) {
            zbuf[l] = ggml_new_tensor_3d(bctx, GGML_TYPE_F32, kCh[l], 1, 1);
            ggml_set_input(zbuf[l]);
            zero_row_b[l] = zbuf[l];
        }

        const size_t kNodesB = 8192;
        ggml_init_params gp{ggml_tensor_overhead() * kNodesB +
                                    ggml_graph_overhead_custom(kNodesB, false),
                            nullptr, true};
        ggml_context* gc = ggml_init(gp);
        if (!gc) return false;
        bctxg = gc;
        graph_b = ggml_new_graph_custom(gc, kNodesB, false);
        // CUDA and Metal: the f32->f16 conversion IS the copy into a persistent
        // sentinel-padded buffer (no cast+concat). graph_b exists from here
        // because aug_cpy appends its cpy nodes to it directly — the gather
        // reads `full`, an input leaf, so nothing on the b_residual chain
        // would otherwise keep the cpy on the main chain.
        const bool name_metal =
                ggml_common::to_lower(be.name).rfind("metal", 0) == 0;
        augcpy = (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 ||
                  name_metal) &&
                 !opts.f32_accuracy;
        // pool/up gather source: x padded with the zero row, in x's own type.
        // `full` is the level's persistent buffer, created on first use.
        auto pad = [&](ggml_tensor* x, int l,
                       ggml_tensor** full) -> ggml_tensor* {
            if (!augcpy) return ggml_concat(gc, x, zero_row_b[l], 1);
            if (!*full) {
                *full = ggml_new_tensor_2d(bctx, x->type, x->ne[0],
                                           x->ne[1] + 1);
                ggml_set_input(*full);
            }
            return aug_cpy(gc, x, *full);
        };

        // level 0 features: input_proj on ALL slots (every pixel is active)
        ggml_tensor* h[5];
        h[0] = lin(gc, b_feat, w("ref.network.input_proj.weight"),
                   w("ref.network.input_proj.bias"));  // {32, N0}

        // down path: 4 stages of residual + pool + linear
        ggml_tensor* skip[4];
        for (int l = 0; l < 4; l++) {
            h[l] = residual_body(
                    gc, h[l], l,
                    "ref.network.down_stages." + std::to_string(l) + ".0");
            skip[l] = h[l];
            // sparse pool (2,2,mean): sum of 8 gathered members x 1/count
            ggml_tensor* aug = pad(
                    h[l], l,
                    h[l]->type == GGML_TYPE_F16 ? &aug16_b[l] : &aug32_b[l]);
            ggml_tensor* psum = nullptr;
            // CUDA: one fused kernel over (aug, the 8 index inputs) — the
            // same strictly left-to-right f32 sum, bit-identical, without
            // materializing 8 x {C, cap} F32 temporaries per pool.
            if (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0) {
                ggml_tensor* args[9] = {aug,
                                        b_pool_idx[l][0],
                                        b_pool_idx[l][1],
                                        b_pool_idx[l][2],
                                        b_pool_idx[l][3],
                                        b_pool_idx[l][4],
                                        b_pool_idx[l][5],
                                        b_pool_idx[l][6],
                                        b_pool_idx[l][7]};
                psum = ggml_custom_4d(gc, GGML_TYPE_F32, aug->ne[0],
                                      b_pool_idx[l][0]->ne[0], 1, 1, args, 9,
                                      nullptr, GGML_N_TASKS_MAX, nullptr);
                ggml_set_name(psum, "parity_refiner_pool");
                if (!ggml_backend_supports_op(be.handle, psum)) psum = nullptr;
            }
            if (!psum) {
                for (int k = 0; k < 8; k++) {
                    ggml_tensor* g = ggml_get_rows(gc, aug, b_pool_idx[l][k]);
                    psum = (k == 0) ? g : ggml_add(gc, psum, g);
                }
            }
            ggml_tensor* pmean = ggml_mul(gc, psum, b_pool_inv[l]);
            h[l + 1] = lin(gc, pmean,
                           w(("ref.network.downsample_blocks." +
                              std::to_string(l) + ".linear.weight")
                                     .c_str()),
                           w(("ref.network.downsample_blocks." +
                              std::to_string(l) + ".linear.bias")
                                     .c_str()));
        }
        h[4] = residual_body(gc, h[4], 4, "ref.network.down_stages.4.0");

        // bottleneck: condition gather + fuse + residual
        ggml_tensor* cond_g =
                ggml_get_rows(gc, b_cond, b_cond_idx);          // {512, cap4}
        ggml_tensor* fused = ggml_concat(gc, h[4], cond_g, 0);  // {1024, cap4}
        fused = lin(gc, fused, w("ref.network.fuse_proj.0.weight"),
                    w("ref.network.fuse_proj.0.bias"));
        fused = silu(gc, fused);
        fused = lin(gc, fused, w("ref.network.fuse_proj.2.weight"),
                    w("ref.network.fuse_proj.2.bias"));  // {512, cap4}
        h[4] = residual_body(gc, fused, 4, "ref.network.bottleneck_stage.0");

        // up path: linear -> nearest upsample to skip coords -> + skip ->
        // residual
        for (int i = 0; i < 4; i++) {
            const int lt = 3 - i, ls = lt + 1;
            ggml_tensor* hu = lin(gc, h[ls],
                                  w(("ref.network.upsample_blocks." +
                                     std::to_string(i) + ".linear.weight")
                                            .c_str()),
                                  w(("ref.network.upsample_blocks." +
                                     std::to_string(i) + ".linear.bias")
                                            .c_str()));  // {C_lt, cap_ls}
            ggml_tensor* aug = pad(
                    hu, lt,
                    hu->type == GGML_TYPE_F16 ? &aug16u_b[lt] : &aug32u_b[lt]);
            ggml_tensor* hg =
                    ggml_get_rows(gc, aug, b_up_idx[i]);  // {C_lt, cap_lt}
            ggml_tensor* hh = ggml_add(gc, skip[lt], hg);
            h[lt] = residual_body(
                    gc, hh, lt,
                    "ref.network.up_stages." + std::to_string(i) + ".0");
        }
        b_residual = lin(gc, h[0], w("ref.network.out_proj.weight"),
                         w("ref.network.out_proj.bias"));  // {1, N0}
        ggml_set_output(b_residual);
        ggml_build_forward_expand(graph_b, b_residual);
        tag_f32_no_tf32(graph_b);

        bgalloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        bbuf = ggml_backend_alloc_ctx_tensors(bctx, be.handle);
        if (!bbuf) return false;
        if (!ggml_gallocr_alloc_graph(bgalloc, graph_b)) {
            log_error("pi4: refiner graph allocation failed");
            return false;
        }
        for (int l = 0; l < 5; l++) {
            std::vector<float> z(kCh[l], 0.0f);
            ggml_backend_tensor_set(zbuf[l], z.data(), 0,
                                    kCh[l] * sizeof(float));
        }
        // only the sentinel row (the last one) needs zeroing — every other
        // row is overwritten by its cpy before the first gather reads it.
        if (augcpy) {
            auto zrow = [](ggml_tensor* t) {
                if (!t) return;
                const size_t es = ggml_element_size(t);
                ggml_backend_tensor_memset(
                        t, 0, (size_t)(t->ne[1] - 1) * t->ne[0] * es,
                        (size_t)t->ne[0] * es);
            };
            for (int l = 0; l < 5; l++) {
                zrow(aug16_b[l]);
                if (l < 4) {
                    zrow(aug32_b[l]);
                    zrow(aug16u_b[l]);
                    zrow(aug32u_b[l]);
                }
            }
        }
        log_info("pi4: graph B built (%d nodes, caps %d/%d/%d/%d)",
                 ggml_graph_n_nodes(graph_b), gb_caps[1], gb_caps[2],
                 gb_caps[3], gb_caps[4]);
        return true;
    }

    // Submanifold conv3x3x3 as one im2col GEMM: the 27 neighbor gathers are
    // one get_rows over the slot-major index vector [t*27 + k] (reshape to
    // {27*C, cap}); the converter stores the FlexGEMM weight as {27*C, C} in
    // the same k order. Missing neighbors address the sentinel zero row.
    ggml_tensor* submconv(ggml_context* ctx,
                          ggml_tensor* x,
                          int level,
                          const std::string& p) {
        const int64_t Cc = x->ne[0];
        const int64_t cap = x->ne[1];
        ggml_tensor* wgt = w((p + ".weight").c_str());  // {27*C, C}
        ggml_tensor* bias = w((p + ".bias").c_str());
        // Vulkan coopmat2 fused gather+GEMM (ACV 0048): the B operand is
        // decoded by an inline row gather inside the tensor-core K loop —
        // no materialized im2col and no sentinel zero row (any idx >= N
        // decodes to zero in-shader). Co <= 64 routes; deeper levels keep
        // the im2col GEMM below. f32_accuracy keeps F32 like the CUDA tier.
        if (ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0 &&
            !opts.f32_accuracy && Cc <= 64) {
            ensure_vk_refiner_api();
            if (vapi.submconv_tc) {
                ggml_tensor* x16 = ggml_cast(ctx, x, GGML_TYPE_F16);
                ggml_tensor* w16 = ggml_cast(ctx, wgt, GGML_TYPE_F16);
                ggml_tensor* args[3] = {x16, b_idx[level], w16};
                ggml_tensor* mk =
                        ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1, args,
                                       3, vapi.submconv_tc, 1, nullptr);
                ggml_set_name(mk, "parity_submconv_tc");
                // graph_compute errors on an unsupported node instead of
                // falling back, so a non-coopmat2 device keeps im2col
                if (ggml_backend_supports_op(be.handle, mk))
                    return ggml_add(ctx, mk,
                                    ggml_reshape_3d(ctx, bias, Cc, 1, 1));
            }
        }
        // CUDA fused gather+GEMM tiers (patch 0038). The level-0 im2col is
        // 27*C*cap*4 B written by get_rows and re-read by mul_mat — the
        // refiner's dominant traffic. tc (Co<=128, Ampere+) gathers inside
        // the mma K loop; the scalar fused kernel (Co<=64) stages the static
        // weights in smem once per block; deeper levels keep the cuBLAS
        // im2col-f16 GEMM. Activations pick up ~5e-4 rel f16 rounding; the
        // gate floors decide whether it stays. CPU/Vulkan and f32_accuracy
        // keep the F32 im2col below. augcpy is true throughout this branch
        // (CUDA && !f32_accuracy), so the padded source is always aug_cpy.
        if (ggml_common::to_lower(be.name).rfind("cuda", 0) == 0 &&
            !opts.f32_accuracy && ensure_refiner_api()) {
            if (Cc <= 128) {
                ggml_tensor* aug = aug_cpy(ctx, x, aug16(level));
                ggml_tensor* w16 = ggml_cast(ctx, wgt, GGML_TYPE_F16);
                // the bias add folds into the kernel epilogue only where the
                // launch is not split-K (the atomicAdd order of a split
                // launch is not reproducible); same single f32 rounding.
                if (rapi.bias_foldable(cap, x->ne[0], Cc)) {
                    ggml_tensor* args4[4] = {aug, b_idx[level], w16, bias};
                    ggml_tensor* mk = ggml_custom_4d(
                            ctx, GGML_TYPE_F32, Cc, cap, 1, 1, args4, 4,
                            nullptr, GGML_N_TASKS_MAX, nullptr);
                    ggml_set_name(mk, "parity_submconv_tc");
                    if (ggml_backend_supports_op(be.handle, mk)) return mk;
                }
                ggml_tensor* args[3] = {aug, b_idx[level], w16};
                ggml_tensor* mk =
                        ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1, args,
                                       3, nullptr, GGML_N_TASKS_MAX, nullptr);
                ggml_set_name(mk, "parity_submconv_tc");
                if (ggml_backend_supports_op(be.handle, mk))
                    return ggml_add(ctx, mk,
                                    ggml_reshape_3d(ctx, bias, Cc, 1, 1));
            }
            if (Cc <= 64) {
                // sentinel idx value cap addresses a virtual zero row inside
                // the kernel — no concat/zero-row upload; weights stay F32.
                ggml_tensor* x16 = ggml_cast(ctx, x, GGML_TYPE_F16);
                ggml_tensor* args[3] = {x16, b_idx[level], wgt};
                ggml_tensor* mk =
                        ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1, args,
                                       3, nullptr, GGML_N_TASKS_MAX, nullptr);
                ggml_set_name(mk, "parity_submconv");
                if (ggml_backend_supports_op(be.handle, mk))
                    return ggml_add(ctx, mk,
                                    ggml_reshape_3d(ctx, bias, Cc, 1, 1));
            }
            // deep levels (Co>=256): im2col-f16 GEMM. The typed F16 gather
            // (ACV 0053) feeds mul_mat directly — the default F32 result
            // forces a lossless F16->F32->F16 round trip (get_rows writes 4
            // B/elem and mul_mat converts the whole im2col back to f16 for
            // the tensor-core GEMM); the round trip is exact, so values are
            // bit-identical (upstream profiled 6.9 ms/pass of convert_unary
            // plus 2x gather write traffic on the deep levels).
            ggml_tensor* aug = aug_cpy(ctx, x, aug16(level));
            ggml_tensor* w16 = ggml_cast(ctx, wgt, GGML_TYPE_F16);
            ggml_tensor* g =
                    ggml_get_rows_typed(ctx, aug, b_idx[level], GGML_TYPE_F16);
            ggml_tensor* im2col = ggml_reshape_2d(ctx, g, Cc * 27, cap);
            ggml_tensor* mk = ggml_mul_mat(ctx, w16, im2col);
            ggml_set_name(mk, kMatmulName);
            return ggml_add(ctx, mk, ggml_reshape_3d(ctx, bias, Cc, 1, 1));
        }
        // Metal: same im2col-f16 GEMM as the CUDA deep levels, for every
        // level. The 27*C*cap gather buffer is the refiner's dominant traffic;
        // F16 halves it and feeds the f16 mul_mm kernel (same rounding tier
        // the CUDA rows already run).
        if (ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
            !opts.f32_accuracy) {
            ggml_tensor* aug = aug_cpy(ctx, x, aug16(level));
            ggml_tensor* w16 = refiner_w16(ctx, wgt);
            // Fused gather + F16 GEMM (Metal custom op): same tiling and
            // arithmetic as mul_mat(im2col, w16) but the im2col A tile is
            // gathered on the fly from aug, avoiding the {27*C, cap} F16
            // tensor write/read per submconv.
            if (Cc % 32 == 0 && cap % 64 == 0 && bias->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(bias)) {
                ggml_tensor* oargs[4] = {aug, b_idx[level], w16, bias};
                ggml_tensor* gm =
                        ggml_custom_4d(ctx, GGML_TYPE_F32, Cc, cap, 1, 1, oargs,
                                       4, nullptr, GGML_N_TASKS_MAX, nullptr);
                ggml_set_name(gm, "acv_refiner_gather_mm");
                if (ggml_backend_supports_op(be.handle, gm)) return gm;
            }
            ggml_tensor* g =
                    ggml_get_rows_typed(ctx, aug, b_idx[level], GGML_TYPE_F16);
            ggml_tensor* im2col = ggml_reshape_2d(ctx, g, Cc * 27, cap);
            // ACV: put the large dimension (cap) on the src0 rows so the
            // 64x32 mul_mm tiles are filled; the M=32 orientation left half
            // of every NR0=64 tile idle on the refiner's level 0.
            ggml_tensor* mk = ggml_mul_mat(ctx, im2col, w16);
            mk = ggml_cont(ctx, ggml_permute(ctx, mk, 1, 0, 2, 3));
            ggml_set_name(mk, kMatmulName);
            return ggml_add(ctx, mk, ggml_reshape_3d(ctx, bias, Cc, 1, 1));
        }
        ggml_tensor* aug =
                ggml_concat(ctx, x, zero_row_b[level], 1);       // {C, cap+1}
        ggml_tensor* g = ggml_get_rows(ctx, aug, b_idx[level]);  // {C, cap*27}
        ggml_tensor* im2col = ggml_reshape_2d(ctx, g, Cc * 27, cap);
        ggml_tensor* mk = ggml_mul_mat(ctx, wgt, im2col);
        ggml_set_name(mk, kMatmulName);
        return ggml_add(ctx, mk, ggml_reshape_3d(ctx, bias, Cc, 1, 1));
    }

    // Refiner weights are shared by several submconvs per level (down path,
    // bottleneck, up path); cast each once per graph build instead of once
    // per submconv call.
    std::map<const ggml_tensor*, ggml_tensor*> bw16;
    ggml_tensor* refiner_w16(ggml_context* ctx, ggml_tensor* wgt) {
        auto it = bw16.find(wgt);
        if (it != bw16.end()) return it->second;
        ggml_tensor* c = ggml_cast(ctx, wgt, GGML_TYPE_F16);
        bw16.emplace(wgt, c);
        return c;
    }

    // Persistent sentinel-padded F16 activation buffer for a level {C, cap+1}
    // (cap = gb_caps, level 0 = N0). Created on first use in bctx so it
    // survives the gallocr plan; the f32->f16 cpy writes rows [0, cap).
    ggml_tensor* aug16(int level) {
        if (!aug16_b[level]) {
            static const int kCh[5] = {32, 64, 128, 256, 512};
            const int64_t rows =
                    (level == 0 ? (int64_t)N0 : (int64_t)gb_caps[level]) + 1;
            aug16_b[level] =
                    ggml_new_tensor_2d(bctx, GGML_TYPE_F16, kCh[level], rows);
            ggml_set_input(aug16_b[level]);
        }
        return aug16_b[level];
    }

    ggml_tensor* aug_cpy(ggml_context* ctx, ggml_tensor* x, ggml_tensor* full) {
        // x {C, cap} -> full {C, cap+1}, same C; the zero row is column cap
        if (full->ne[0] != x->ne[0] || full->ne[1] != x->ne[1] + 1) {
            log_error("pi4: aug buffer shape mismatch (%lldx%lld vs %lldx%lld)",
                      (long long)x->ne[0], (long long)x->ne[1],
                      (long long)full->ne[0], (long long)full->ne[1]);
            return nullptr;
        }
        ggml_tensor* dst =
                ggml_view_2d(ctx, full, x->ne[0], x->ne[1],
                             x->ne[0] * (int64_t)ggml_element_size(full), 0);
        ggml_build_forward_expand(graph_b, ggml_cpy(ctx, x, dst));
        return full;
    }

    ggml_tensor* residual_body(ggml_context* ctx,
                               ggml_tensor* x,
                               int level,
                               const std::string& p) {
        ggml_tensor* r = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), 1e-6f);
        r = silu(ctx, r);
        r = submconv(ctx, r, level, p + ".conv1");
        r = silu(ctx, r);
        r = submconv(ctx, r, level, p + ".conv2");
        return ggml_add(ctx, x, r);
    }

    // Host phase 1: active-set allocation from the current log-depth field.
    // level-0 slot = one per pixel at z = round(log_depth*256) - amin (half to
    // even); pooled levels allocate (r>>1, c>>1, z>>1) buckets in first-touch
    // order. Serial on purpose: a parallel first-touch measured slower than
    // this single L3-resident probe chain (upstream reference).
    bool build_refiner_slots(const std::vector<float>& log_depth) {
        // block-wise min/max reduction so the bin pass and the slot fill run
        // on all cores (the shared-memory-style single-thread passes made
        // this ~1 s of the 150-frame run)
        constexpr int kBlk = 256;
        const int nblk = (N0 + kBlk - 1) / kBlk;
        if ((int)blk_min.size() < nblk) {
            blk_min.resize(nblk);
            blk_max.resize(nblk);
        }
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int b = 0; b < nblk; b++) {
            int lo = INT_MAX, hi = INT_MIN;
            const int e = std::min(N0, (b + 1) * kBlk);
            for (int n = b * kBlk; n < e; n++) {
                const int v = (int)std::nearbyintf(log_depth[n] * 256.0f);
                bins_scratch[n] = v;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            blk_min[b] = lo;
            blk_max[b] = hi;
        }
        int bmin = INT_MAX, bmax = INT_MIN;
        for (int b = 0; b < nblk; b++) {
            bmin = std::min(bmin, blk_min[b]);
            bmax = std::max(bmax, blk_max[b]);
        }
        da_gen++;
        // level-l z = level-0 bin >> l, so (span >> l) + 1 covers every
        // reachable cell; zdom[0] keeps the hard-cap semantics.
        const int span = bmax - bmin;
        zdom[0] = std::min(kRefinerZDomain, span + 1);
        for (int l = 1; l < 5; l++) {
            zdom[l] = std::min(kRefinerZDomain, (span >> l) + 1);
            if (zdom[l] > zcap[l]) {
                zcap[l] = zdom[l];
                da_table[l].assign((size_t)Rh[l] * Rw[l] * zcap[l],
                                   DACell{0u, -1});
            }
        }
        n_alive[0] = N0;
        int* const z0buf = slot_z0.data();
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int n = 0; n < N0; n++) {
            const int z = bins_scratch[n] - bmin;
            bins_scratch[n] = z;
            z0buf[n] = z;
        }
        for (int l = 0; l < 4; l++) {
            n_alive[l + 1] = 0;
            slot14[l + 1].clear();
            pool_members[l].clear();
            up_map[l].resize(n_alive[l]);
            std::fill(up_map[l].begin(), up_map[l].end(), -1);
            const int Hl_l = Hl[l], Wl_l = Wl[l];
            const int zdom_l1 = zdom[l + 1], zcap_l1 = zcap[l + 1];
            const int rw_l1 = Rw[l + 1];
            DACell* const tab = da_table[l + 1].data();
            auto push = [&](int r2, int c2, int z2, int pt, int k) {
                DACell& cell = tab[((size_t)r2 * rw_l1 + c2) * zcap_l1 + z2];
                int slot;
                if (cell.gen != da_gen) {
                    slot = n_alive[l + 1]++;
                    cell.gen = da_gen;
                    cell.slot = slot;
                    slot14[l + 1].push_back({r2, c2, z2});
                    pool_members[l].push_back(
                            {{-1, -1, -1, -1, -1, -1, -1, -1}});
                    pool_cnt[slot] = 1;
                } else {
                    slot = cell.slot;
                    pool_cnt[slot]++;
                }
                pool_members[l][slot].p[k] = pt;
                up_map[l][pt] = slot;
            };
            if (l == 0) {
                int t = 0;
                for (int r = 0; r < Hl_l; r++) {
                    const int r2 = r >> 1;
                    for (int c = 0; c < Wl_l; c++, t++) {
                        const int z = z0buf[t];
                        const int z2 = z >> 1;
                        if (z2 >= zdom_l1) continue;
                        const int k = ((r & 1) << 2) | ((c & 1) << 1) | (z & 1);
                        push(r2, c >> 1, z2, t, k);
                    }
                }
            } else {
                const SlotRCZ* const src = slot14[l].data();
                const int na = n_alive[l];
                for (int t = 0; t < na; t++) {
                    const int r = src[t].r, c = src[t].c, z = src[t].z;
                    const int z2 = z >> 1;
                    if (z2 >= zdom_l1) continue;
                    const int k = ((r & 1) << 2) | ((c & 1) << 1) | (z & 1);
                    push(r >> 1, c >> 1, z2, t, k);
                }
            }
        }
        return true;
    }

    // Host phase 2 (after the capacity decision, so sentinels address the
    // final capacity's zero row): pool / conv / upsample / condition index
    // buffers, sized to capacity and sentinel-padded so each upload is one
    // tensor_set. Element-wise independent per slot -> OpenMP-safe.
    bool fill_refiner_indices(const std::vector<float>& log_depth,
                              const std::vector<float>& rays_x,
                              const std::vector<float>& rays_y) {
        const bool direct = direct_refiner_fill && graph_b && b_idx[0] &&
                            b_idx[0]->data && b_idx[4] && b_idx[4]->data &&
                            b_pool_idx[0][0] && b_pool_idx[0][0]->data &&
                            b_pool_inv[0] && b_pool_inv[0]->data &&
                            b_up_idx[0] && b_up_idx[0]->data && b_cond_idx &&
                            b_cond_idx->data && b_feat && b_feat->data &&
                            b_cond && b_cond->data;
        ref_direct_active = direct;
        int32_t* pidxp[4][8];
        float* pinvp[4];
        int32_t* convp[5];
        int32_t* upp[4];
        int32_t* condp = nullptr;
        float* featp = nullptr;
        if (direct) {
            for (int l = 0; l < 4; l++) {
                for (int k = 0; k < 8; k++)
                    pidxp[l][k] = (int32_t*)b_pool_idx[l][k]->data;
                pinvp[l] = (float*)b_pool_inv[l]->data;
            }
            for (int l = 0; l < 5; l++) convp[l] = (int32_t*)b_idx[l]->data;
            for (int i = 0; i < 4; i++) upp[i] = (int32_t*)b_up_idx[i]->data;
            condp = (int32_t*)b_cond_idx->data;
            featp = (float*)b_feat->data;
        } else {
            for (int l = 0; l < 4; l++) {
                const size_t capc = (size_t)gb_caps[l + 1];
                for (int k = 0; k < 8; k++) {
                    ref_pidx[l][k].resize(capc);
                    pidxp[l][k] = ref_pidx[l][k].data();
                }
                ref_pinv[l].resize(capc);
                pinvp[l] = ref_pinv[l].data();
            }
            for (int l = 0; l < 5; l++) {
                ref_conv[l].resize((size_t)(l == 0 ? N0 : gb_caps[l]) * 27);
                convp[l] = ref_conv[l].data();
            }
            for (int i = 0; i < 4; i++) {
                ref_up[i].resize((size_t)gb_caps[3 - i]);
                upp[i] = ref_up[i].data();
            }
            ref_cond.resize((size_t)gb_caps[4]);
            condp = ref_cond.data();
            ref_feat.resize((size_t)3 * N0);
            featp = ref_feat.data();
        }
        for (int l = 0; l < 4; l++) {
            const size_t capc = (size_t)gb_caps[l + 1];
            const int na = n_alive[l + 1];
            for (int k = 0; k < 8; k++) {
                std::fill(pidxp[l][k] + na, pidxp[l][k] + capc, gb_caps[l]);
            }
            std::fill(pinvp[l] + na, pinvp[l] + capc, 0.0f);
            CV_OMP_PARALLEL_FOR(schedule(static))
            for (int t = 0; t < na; t++) {
                const PoolMember& pm = pool_members[l][t];
                for (int k = 0; k < 8; k++) {
                    const int hit = pm.p[k];
                    // sentinel = the zero row at gb_caps[l] (NOT n_alive: a
                    // padding slot carries bias-propagated garbage)
                    pidxp[l][k][t] = hit >= 0 ? hit : gb_caps[l];
                }
                pinvp[l][t] = 1.0f / (float)pool_cnt[t];
            }
        }
        // level 0: dense grid, slot t = pixel (r, c) at z = bins[t]; the
        // neighbor (r+k0, c+k1, z+k2) exists iff in-bounds and the target
        // pixel's bin equals z+k2 (direct array probe)
        int32_t* const conv0 = convp[0];
        const int32_t* const z0 = slot_z0.data();
        auto fill_border = [&](int r, int c) {
            const int t = r * W + c;
            const int z = z0[t];
            int32_t* out = conv0 + (size_t)t * 27;
            for (int k0 = -1; k0 <= 1; k0++) {
                const int r2 = r + k0;
                const bool okr = (unsigned)r2 < (unsigned)H;
                const int rbase = r2 * W;
                for (int k1 = -1; k1 <= 1; k1++) {
                    const int c2 = c + k1;
                    const bool in = okr && (unsigned)c2 < (unsigned)W;
                    const int p2 = in ? rbase + c2 : 0;
                    const int z2b = in ? z0[p2] : INT_MIN;
                    int32_t* o = out + ((k0 + 1) * 3 + (k1 + 1)) * 3;
                    o[0] = in && z > 0 && z2b == z - 1 ? p2 : N0;
                    o[1] = in && z2b == z ? p2 : N0;
                    o[2] = in && z2b == z + 1 ? p2 : N0;
                }
            }
        };
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int r = 0; r < H; r++) {
            const int32_t* const zcur = z0 + (size_t)r * W;
            if (r > 0 && r + 1 < H) {
                const int32_t* const zp = z0 + (size_t)(r - 1) * W;
                const int32_t* const zn = z0 + (size_t)(r + 1) * W;
                fill_border(r, 0);
                for (int c = 1; c + 1 < W; c++) {
                    const int z = zcur[c];
                    int32_t* o = conv0 + ((size_t)r * W + c) * 27;
                    const int p0 = (r - 1) * W + c - 1;
                    const int p1 = r * W + c - 1;
                    const int p2 = (r + 1) * W + c - 1;
                    const int zm = z - 1, zpl = z + 1;
#define ACV_EMIT3(oo, zz, pp)                    \
    (oo)[0] = (z > 0 && (zz) == zm) ? (pp) : N0; \
    (oo)[1] = ((zz) == z) ? (pp) : N0;           \
    (oo)[2] = ((zz) == zpl) ? (pp) : N0;
                    ACV_EMIT3(o + 0, zp[c - 1], p0);
                    ACV_EMIT3(o + 3, zp[c], p0 + 1);
                    ACV_EMIT3(o + 6, zp[c + 1], p0 + 2);
                    ACV_EMIT3(o + 9, zcur[c - 1], p1);
                    ACV_EMIT3(o + 12, z, p1 + 1);
                    ACV_EMIT3(o + 15, zcur[c + 1], p1 + 2);
                    ACV_EMIT3(o + 18, zn[c - 1], p2);
                    ACV_EMIT3(o + 21, zn[c], p2 + 1);
                    ACV_EMIT3(o + 24, zn[c + 1], p2 + 2);
#undef ACV_EMIT3
                }
                fill_border(r, W - 1);
            } else {
                for (int c = 0; c < W; c++) fill_border(r, c);
            }
        }
        for (int l = 1; l < 5; l++) {
            std::fill(convp[l] + (size_t)n_alive[l] * 27,
                      convp[l] + (size_t)gb_caps[l] * 27, gb_caps[l]);
            const int Hl_l = Hl[l], Wl_l = Wl[l], zd_l = zdom[l];
            const int zc_l = zcap[l], rw_l = Rw[l];
            const DACell* tab = da_table[l].data();
            const int sent = gb_caps[l];
            CV_OMP_PARALLEL_FOR(schedule(static))
            for (int t = 0; t < n_alive[l]; t++) {
                const SlotRCZ sp = slot14[l][t];
                const int r = sp.r, c = sp.c, z = sp.z;
                int32_t* out = convp[l] + (size_t)t * 27;
                if (r > 0 && r + 1 < Hl_l && c > 0 && c + 1 < Wl_l && z > 0 &&
                    z + 1 < zd_l) {
                    const size_t rowstride = (size_t)rw_l * zc_l;
                    const DACell* row0 = tab + (size_t)(r - 1) * rowstride +
                                         (size_t)(c - 1) * zc_l + z;
                    int32_t* o = out;
                    for (int k0 = 0; k0 < 3; k0++) {
                        const DACell* base = row0 + (size_t)k0 * rowstride;
                        for (int k1 = 0; k1 < 3; k1++) {
                            const DACell* col = base + (size_t)k1 * zc_l;
                            const DACell& c0 = col[-1];
                            const DACell& c1 = col[0];
                            const DACell& c2 = col[1];
                            o[0] = c0.gen == da_gen ? c0.slot : sent;
                            o[1] = c1.gen == da_gen ? c1.slot : sent;
                            o[2] = c2.gen == da_gen ? c2.slot : sent;
                            o += 3;
                        }
                    }
                    continue;
                }
                for (int k0 = -1; k0 <= 1; k0++) {
                    const int r2 = r + k0;
                    const bool okr = (unsigned)r2 < (unsigned)Hl_l;
                    for (int k1 = -1; k1 <= 1; k1++) {
                        const int c2 = c + k1;
                        const bool ok = okr && (unsigned)c2 < (unsigned)Wl_l;
                        const DACell* col =
                                ok ? tab + ((size_t)r2 * rw_l + c2) * zc_l
                                   : nullptr;
                        int32_t* o = out + ((k0 + 1) * 3 + (k1 + 1)) * 3;
                        for (int k2 = 0; k2 < 3; k2++) {
                            const int z2 = z + k2 - 1;
                            int hit = -1;
                            if (ok && (unsigned)z2 < (unsigned)zd_l) {
                                const DACell& cd = col[z2];
                                if (cd.gen == da_gen) hit = cd.slot;
                            }
                            o[k2] = hit >= 0 ? hit : sent;
                        }
                    }
                }
            }
        }
        // nearest upsample: each skip-coordinate slot copies its parent
        for (int i = 0; i < 4; i++) {
            const int lt = 3 - i, ls = lt + 1;
            std::fill(upp[i] + n_alive[lt], upp[i] + gb_caps[lt], gb_caps[ls]);
            CV_OMP_PARALLEL_FOR(schedule(static))
            for (int t = 0; t < n_alive[lt]; t++) {
                const int hit = up_map[lt][t];
                upp[i][t] = hit >= 0 ? hit : gb_caps[ls];
            }
        }
        // bottleneck condition gather: (row4, col4) addresses the (Hp, Wp)
        // grid; tail addresses row 0 (condition is frame-invariant data)
        std::fill(condp + n_alive[4], condp + gb_caps[4], 0);
        for (int t = 0; t < n_alive[4]; t++)
            condp[t] = slot14[4][t].c + Wp * slot14[4][t].r;

        // feature matrix {3, N0} in ne0-fast layout: per-pixel interleaved
        // [rays_x, rays_y, log_depth]
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int n = 0; n < N0; n++) {
            featp[(size_t)3 * n + 0] = rays_x[n];
            featp[(size_t)3 * n + 1] = rays_y[n];
            featp[(size_t)3 * n + 2] = log_depth[n];
        }
        return true;
    }

    // the condition {Wp, Hp, 512, 1} readback becomes {512, Hp*Wp} row-major
    // (row t = y*Wp + x carries its 512 channels contiguously) for the gather
    void upload_cond(const float* src) {
        const bool direct = direct_refiner_fill && graph_b && b_cond &&
                            b_cond->data && b_cond->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(b_cond);
        float* dst = nullptr;
        std::vector<float> c2;
        if (direct) {
            dst = (float*)b_cond->data;
        } else {
            c2.resize((size_t)512 * Hp * Wp);
            dst = c2.data();
        }
        // OpenMP loop indices must be signed integral types (MSVC C3016).
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int t = 0; t < Hp * Wp; t++)
            for (int ch = 0; ch < 512; ch++)
                dst[(size_t)t * 512 + ch] =
                        src[(size_t)ch * Hp * Wp + (size_t)t];
        if (!direct)
            ggml_backend_tensor_set(b_cond, c2.data(), 0,
                                    c2.size() * sizeof(float));
    }

    void upload_refiner_indices() {
        if (ref_direct_active) return;
        for (int l = 0; l < 4; l++) {
            const size_t capc = (size_t)gb_caps[l + 1];
            for (int k = 0; k < 8; k++)
                ggml_backend_tensor_set(b_pool_idx[l][k], ref_pidx[l][k].data(),
                                        0, capc * sizeof(int));
            ggml_backend_tensor_set(b_pool_inv[l], ref_pinv[l].data(), 0,
                                    capc * sizeof(float));
        }
        for (int l = 0; l < 5; l++) {
            const size_t capc = (l == 0 ? (size_t)N0 : (size_t)gb_caps[l]);
            ggml_backend_tensor_set(b_idx[l], ref_conv[l].data(), 0,
                                    capc * 27 * sizeof(int));
        }
        for (int i = 0; i < 4; i++)
            ggml_backend_tensor_set(b_up_idx[i], ref_up[i].data(), 0,
                                    (size_t)gb_caps[3 - i] * sizeof(int));
        ggml_backend_tensor_set(b_cond_idx, ref_cond.data(), 0,
                                (size_t)gb_caps[4] * sizeof(int));
        ggml_backend_tensor_set(b_feat, ref_feat.data(), 0,
                                (size_t)3 * N0 * sizeof(float));
    }

    // Resolve the device-index procs through the CUDA registry (the backend
    // is a dlopen'd module; libAICore cannot link its symbols). Cached: the
    // registry is stable for the backend's lifetime.
    bool ensure_refiner_api() {
        if (rapi.tried) return rapi.ok;
        rapi.tried = true;
        ggml_backend_dev_t dev = ggml_backend_get_device(be.handle);
        ggml_backend_reg_t reg =
                dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (!reg) return false;
        auto proc = [&](const char* name) {
            return ggml_backend_reg_get_proc_address(reg, name);
        };
        rapi.stream = reinterpret_cast<void* (*)(ggml_backend_t)>(
                proc("ggml_cuda_refiner_stream"));
        rapi.bins_raw =
                reinterpret_cast<void (*)(const ggml_cuda_refiner_idx*, void*)>(
                        proc("ggml_cuda_refiner_bins_raw"));
        rapi.bins_sub =
                reinterpret_cast<void (*)(const ggml_cuda_refiner_idx*, void*)>(
                        proc("ggml_cuda_refiner_bins_sub"));
        rapi.pool_level = reinterpret_cast<void (*)(
                const ggml_cuda_refiner_idx*, int, int, void*)>(
                proc("ggml_cuda_refiner_pool_level"));
        rapi.fill =
                reinterpret_cast<void (*)(const ggml_cuda_refiner_idx*, void*)>(
                        proc("ggml_cuda_refiner_fill"));
        rapi.bias_foldable =
                reinterpret_cast<bool (*)(int64_t, int64_t, int64_t)>(
                        proc("ggml_cuda_submconv_tc_bias_foldable"));
        rapi.release_temp = reinterpret_cast<void (*)(void*)>(
                proc("ggml_cuda_refiner_release_temp"));
        rapi.ok = rapi.stream && rapi.bins_raw && rapi.bins_sub &&
                  rapi.pool_level && rapi.fill && rapi.bias_foldable &&
                  rapi.release_temp;
        return rapi.ok;
    }

    // Fill the stable scratch/dims fields of a params struct (zdom/caps/out
    // are set by the caller per phase). All pointers are device addresses.
    void gpu_idx_params(ggml_cuda_refiner_idx& p) const {
        p.H = H;
        p.W = W;
        p.N0 = N0;
        p.Wp = Wl[4];
        for (int l = 0; l < 5; l++) {
            p.Hl[l] = Hl[l];
            p.Wl[l] = Wl[l];
        }
        p.ld = (const float*)gidx.ld->data;
        p.rx = (const float*)gidx.rx->data;
        p.ry = (const float*)gidx.ry->data;
        p.bins = (int*)gidx.bins->data;
        for (int l = 0; l < 5; l++) {
            p.slot_r[l] = (int*)gidx.slot_r[l]->data;
            p.slot_c[l] = (int*)gidx.slot_c[l]->data;
            p.slot_z[l] = (int*)gidx.slot_z[l]->data;
        }
        p.pool_cnt = (int*)gidx.pool_cnt->data;
        p.n_alive = (int*)gidx.n_alive->data;
        p.bminmax = (int*)gidx.bminmax->data;
        for (int l = 0; l < 4; l++) {
            p.da_slot[l] = (int*)gidx.da_slot[l]->data;
            p.ft[l] = (int*)gidx.ft[l]->data;
            p.ft_keys[l] = (int*)gidx.ft_keys[l]->data;
            p.ft_vals[l] = (int*)gidx.ft_vals[l]->data;
        }
        p.ft_count = (int*)gidx.ft_count->data;
    }

    // Device phase 1+2: bins reduction + deterministic first-touch pool.
    // rx/ry are per-view constants (only ld accumulates the residual across
    // a view's iterations), so they upload once per view. The CUDA buffer
    // set/get/memset run on cudaStreamPerThread and sync it per call (the
    // host blocks until the transfer completes), so uploads/clears ordered
    // before a kernel launch are race-free; the kernels run on the backend
    // stream, so every host READBACK is fenced with ggml_backend_synchronize.
    bool gpu_refiner_slots(const std::vector<float>& ld,
                           const std::vector<float>& rx,
                           const std::vector<float>& ry) {
        void* stream = rapi.stream(be.handle);
        if (!gidx.xy_valid) {
            ggml_backend_tensor_set(gidx.rx, rx.data(), 0,
                                    (size_t)N0 * sizeof(float));
            ggml_backend_tensor_set(gidx.ry, ry.data(), 0,
                                    (size_t)N0 * sizeof(float));
            gidx.xy_valid = true;
        }
        ggml_backend_tensor_set(gidx.ld, ld.data(), 0,
                                (size_t)N0 * sizeof(float));
        ggml_cuda_refiner_idx p{};
        gpu_idx_params(p);
        // raw bins + {bmin,bmax} reduction (init the reducers first)
        int mm[2] = {INT_MAX, INT_MIN};
        ggml_backend_tensor_set(gidx.bminmax, mm, 0, 2 * sizeof(int));
        rapi.bins_raw(&p, stream);
        ggml_backend_synchronize(be.handle);
        int bminmax[2];
        ggml_backend_tensor_get(gidx.bminmax, bminmax, 0, 2 * sizeof(int));
        const int span = bminmax[1] - bminmax[0];
        zdom[0] = std::min(kRefinerZDomain, span + 1);
        p.zdom[0] = zdom[0];
        for (int l = 1; l < 5; l++) {
            zdom[l] = std::min(kRefinerZDomain, (span >> l) + 1);
            p.zdom[l] = zdom[l];
        }
        rapi.bins_sub(&p, stream);
        // clear the addressed da_slot prefix to -1 (claim-phase empty marker;
        // memset is BYTE-wise: 0xFF = -1, NOT 0x7F), the shared pool_cnt and
        // the per-level claimed counts
        for (int l = 0; l < 4; l++) {
            const size_t cells = (size_t)Hl[l + 1] * Wl[l + 1] * zdom[l + 1];
            ggml_backend_tensor_memset(gidx.da_slot[l], 0xFF, 0,
                                       cells * sizeof(int));
        }
        ggml_backend_tensor_memset(gidx.pool_cnt, 0, 0,
                                   (size_t)N0 * sizeof(int));
        ggml_backend_tensor_memset(gidx.ft_count, 0, 0, 4 * sizeof(int));
        // deterministic first-touch pool, one level at a time (the host reads
        // each level's claimed count to size the next level's parent grid)
        n_alive[0] = N0;
        for (int l = 0; l < 4; l++) {
            p.cub_temp = gidx.cub_temp;
            p.cub_temp_bytes = gidx.cub_temp_bytes;
            rapi.pool_level(&p, l, n_alive[l], stream);
            // the launcher may have grown the CUB temp storage: persist it
            gidx.cub_temp = p.cub_temp;
            gidx.cub_temp_bytes = p.cub_temp_bytes;
            ggml_backend_synchronize(be.handle);
            ggml_backend_tensor_get(gidx.ft_count, &n_alive[l + 1],
                                    (size_t)l * sizeof(int), sizeof(int));
        }
        // the fill phase reads n_alive on device for the sentinel tails
        ggml_backend_tensor_set(gidx.n_alive, n_alive, 0, 5 * sizeof(int));
        return true;
    }

    // Device phase 3: fill all index/feature outputs against the finalized
    // caps, writing the graph-B input tensors in place (no host upload).
    void gpu_refiner_fill() {
        void* stream = rapi.stream(be.handle);
        ggml_cuda_refiner_idx p{};
        gpu_idx_params(p);
        for (int l = 0; l < 5; l++) {
            p.zdom[l] = zdom[l];
            p.caps[l] = gb_caps[l];
        }
        for (int l = 0; l < 5; l++) p.out_conv[l] = (int*)b_idx[l]->data;
        for (int l = 0; l < 4; l++) {
            for (int k = 0; k < 8; k++)
                p.out_pool[l][k] = (int*)b_pool_idx[l][k]->data;
            p.out_pinv[l] = (float*)b_pool_inv[l]->data;
            p.out_up[l] = (int*)b_up_idx[l]->data;
        }
        p.out_cond = (int*)b_cond_idx->data;
        p.out_feat = (float*)b_feat->data;
        rapi.fill(&p, stream);
        // sync before graph compute: guarantee the index writes are visible
        ggml_backend_synchronize(be.handle);
    }

    bool ensure_vk_refiner_api() {
        if (vapi.tried) return vapi.ok;
        vapi.tried = true;
        ggml_backend_dev_t dev = ggml_backend_get_device(be.handle);
        ggml_backend_reg_t reg =
                dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (!reg) return false;
        auto proc = [&](const char* name) {
            return ggml_backend_reg_get_proc_address(reg, name);
        };
        vapi.bins_fused =
                reinterpret_cast<void (*)(ggml_backend_t, const ggml_tensor*,
                                          ggml_tensor*, ggml_tensor*, void*)>(
                        proc("ggml_vk_refiner_bins_fused"));
        vapi.chain_fused =
                reinterpret_cast<void (*)(ggml_backend_t, const ggml_tensor*,
                                          ggml_vk_refiner_chain_level*,
                                          const ggml_vk_refiner_chain_params*,
                                          const ggml_tensor*, void*, size_t)>(
                        proc("ggml_vk_refiner_pool_chain_fused"));
        vapi.fill = reinterpret_cast<void (*)(ggml_backend_t,
                                              const ggml_vk_refiner_fill_io*)>(
                proc("ggml_vk_refiner_fill"));
        vapi.submconv_tc = reinterpret_cast<ggml_custom_op_t>(
                proc("ggml_vk_submconv_tc_fun"));
        vapi.ok = vapi.bins_fused && vapi.chain_fused && vapi.fill;
        return vapi.ok;
    }

    // Chain parameters of the current state. sentinel[l] is the PARENT
    // level's "no member" index == gb_caps[l] at fill time; before the very
    // first graph-B build gb_caps is still -1, so stamp a positive
    // placeholder (the chain asserts sentinel > 0) and restamp after the
    // capacity decision (see run()).
    void vk_chain_params(ggml_vk_refiner_chain_params& cp,
                         ggml_vk_refiner_chain_level (&lv)[4]) const {
        cp = ggml_vk_refiner_chain_params{};
        cp.N0 = N0;
        cp.H = Hl[0];
        cp.W = Wl[0];
        for (int l = 0; l < 5; l++) {
            cp.Hl[l] = Hl[l];
            cp.Wl[l] = Wl[l];
            cp.Rh[l] = Rh[l];
            cp.Rw[l] = Rw[l];
            cp.zdom[l] = zdom[l];
        }
        for (int l = 0; l < 4; l++) {
            cp.sentinel[l] = std::max(gb_caps[l], 1);
            lv[l] = {vidx.da[l], vidx.xyz[l], vidx.cnt[l], vidx.pidx[l],
                     vidx.n[l]};
        }
        cp.bsum = vidx.bsum;
        cp.boff = vidx.boff;
        cp.flags = vidx.flags;
        cp.pcnt = vidx.pcnt;
    }

    // ggml_vk_refiner_fill arguments of the current state (graph-B index
    // inputs sized to the finalized gb_caps; the chain tables of this
    // iteration). rays is the graph-A point-head output read on device.
    void vk_fill_setup(ggml_vk_refiner_fill_io& f) const {
        f = ggml_vk_refiner_fill_io{};
        f.bins = vidx.bins;
        f.pcnt = vidx.pcnt;
        f.rays = a_rays_ld;  // {W, H, 3} planes x | y | log-depth
        f.ld = vidx.ld;
        f.out_cond = b_cond_idx;
        f.out_feat = b_feat;
        f.N0 = N0;
        f.H = Hl[0];
        f.W = Wl[0];
        f.Wp = Wp;
        f.n_alive[0] = N0;
        for (int l = 0; l < 5; l++) {
            f.Hl[l] = Hl[l];
            f.Wl[l] = Wl[l];
            f.Rw[l] = Rw[l];
            f.zdom[l] = zdom[l];
            f.cap[l] = gb_caps[l];
            f.out_conv[l] = b_idx[l];
            if (l > 0) {
                f.n_alive[l] = n_alive[l];
                f.out_pinv[l - 1] = b_pool_inv[l - 1];
                for (int k = 0; k < 8; k++)
                    f.out_pool[l - 1][k] = b_pool_idx[l - 1][k];
            }
        }
        for (int l = 0; l < 4; l++) {
            f.lv[l] = {vidx.da[l], vidx.xyz[l], vidx.cnt[l], vidx.pidx[l],
                       vidx.n[l]};
            f.out_up[l] = b_up_idx[l];
        }
    }

    // Device bins + zdom: the reducer init and the {bmin, bmax} readback
    // ride in the ONE bins submit (ACV 0049); the host only uploads ld.
    bool vk_refiner_bins(const std::vector<float>& ld) {
        ggml_backend_tensor_set(vidx.ld, ld.data(), 0,
                                (size_t)N0 * sizeof(float));
        int mm[2] = {INT_MAX, INT_MIN};
        vapi.bins_fused(be.handle, vidx.ld, vidx.bins, vidx.bminmax, mm);
        // every pixel yields a bin: an untouched reducer means a broken
        // submit; refuse rather than size the z domain from garbage
        if (mm[0] == INT_MAX || mm[1] == INT_MIN) return false;
        const int span = mm[1] - mm[0];
        zdom[0] = std::min(kRefinerZDomain, span + 1);
        for (int l = 1; l < 5; l++)
            zdom[l] = std::min(kRefinerZDomain, (span >> l) + 1);
        return true;
    }

    // Device 4-level pool chain + ONE n_all readback fused into the chain
    // submit (ACV 0049). n[l] lives at int index 4*l of the {16} block.
    bool vk_refiner_chain() {
        ggml_vk_refiner_chain_level lv[4];
        ggml_vk_refiner_chain_params cp;
        vk_chain_params(cp, lv);
        int nbuf[16];
        vapi.chain_fused(be.handle, vidx.bins, lv, &cp, vidx.n_all, nbuf,
                         sizeof(nbuf));
        n_alive[0] = N0;
        for (int l = 0; l < 4; l++) {
            const int dn = nbuf[4 * l];
            // level l+1 has at most ceil(Hl/2)*ceil(Wl/2) <= N0 slots
            if (dn < 0 || dn > N0) return false;
            n_alive[l + 1] = dn;
        }
        return true;
    }

    bool vk_refiner_slots(const std::vector<float>& ld) {
        return vk_refiner_bins(ld) && vk_refiner_chain();
    }

    // Device fill: one submit writes every graph-B index input in place
    // (conv x5 / pool x8 / pinv / up / cond / feat); no host fill, no
    // upload. The call fences before returning, so the graph compute that
    // follows reads finished indices.
    void vk_refiner_fill() {
        ggml_vk_refiner_fill_io f;
        vk_fill_setup(f);
        vapi.fill(be.handle, &f);
    }

    // official RGBResidual: GELU -> conv(k, stride, pad k//2 ZERO) -> GELU
    // -> conv3(pad 1) + skip (1x1 stride when channels/stride change)
    ggml_tensor* rgb_residual(ggml_context* ctx,
                              ggml_tensor* x,
                              const std::string& p,
                              int k,
                              int stride) const {
        if (ph16()) {
            ggml_tensor* x16 = x->type == GGML_TYPE_F16
                                       ? x
                                       : ggml_cast(ctx, x, GGML_TYPE_F16);
            ggml_tensor* a = ggml_gelu_erf(ctx, x16);
            a = conv_2d_p16(ctx, w16(ctx, w((p + ".conv.1.weight").c_str())), a,
                            stride, stride, k / 2, k / 2, 1, 1,
                            w16(ctx, w((p + ".conv.1.bias").c_str())));
            a = ggml_gelu_erf(ctx, a);
            a = conv_2d_p16(ctx, w16(ctx, w((p + ".conv.3.weight").c_str())), a,
                            1, 1, 1, 1, 1, 1,
                            w16(ctx, w((p + ".conv.3.bias").c_str())));
            ggml_tensor* skip = x16;
            if (x->ne[2] != a->ne[2] || stride != 1) {
                skip = conv_2d_p16(
                        ctx, w16(ctx, w((p + ".skip_conv.weight").c_str())),
                        x16, stride, stride, 0, 0, 1, 1,
                        w16(ctx, w((p + ".skip_conv.bias").c_str())));
            }
            return ggml_add(ctx, a, skip);
        }
        ggml_tensor* a = ggml_gelu_erf(ctx, x);
        a = pconv(ctx, w((p + ".conv.1.weight").c_str()), a, stride, stride,
                  k / 2, k / 2, 1, 1);
        a = ggml_add(ctx, a,
                     bias4(ctx, w((p + ".conv.1.bias").c_str()), a->ne[2]));
        a = ggml_gelu_erf(ctx, a);
        a = pconv(ctx, w((p + ".conv.3.weight").c_str()), a, 1, 1, 1, 1, 1, 1);
        a = ggml_add(ctx, a,
                     bias4(ctx, w((p + ".conv.3.bias").c_str()), a->ne[2]));
        ggml_tensor* skip = x;
        if (x->ne[2] != a->ne[2] || stride != 1) {
            skip = pconv(ctx, w((p + ".skip_conv.weight").c_str()), x, stride,
                         stride, 0, 0, 1, 1);
            skip = ggml_add(ctx, skip,
                            bias4(ctx, w((p + ".skip_conv.bias").c_str()),
                                  skip->ne[2]));
        }
        return ggml_add(ctx, a, skip);
    }

    // Static tracking tables (built once): the convex-upsample 3x3 neighbor
    // rows (zero-padded -> sentinel Ntot) and the bicubic-interpolated
    // refine_net pos_embed rows (official non-antialias Keys A=-0.75 kernel,
    // scale_factor = h2/32, 8x8 source grid -> (h2/4)x(w2/4)).
    void build_trk_static_tables() {
        for (int k = 0; k < 9; k++) {
            const int ky = k / 3 - 1, kx = k % 3 - 1;
            cidx[k].resize(Ntot);
            for (int s = 0; s < S; s++)
                for (int y = 0; y < h2; y++)
                    for (int x = 0; x < w2; x++) {
                        const int y2 = y + ky, x2 = x + kx;
                        const bool ok =
                                y2 >= 0 && y2 < h2 && x2 >= 0 && x2 < w2;
                        cidx[k][(size_t)s * Npix + y * w2 + x] =
                                ok ? s * Npix + y2 * w2 + x2 : Ntot;
                    }
        }
        const HostTensor& pe = m->tensors.at("trk.head.refine_net.pos_embed");
        // official interpolate(scale_factor=(height / 32, width / 32)) on the
        // (h2, w2) feature grid -> (Gh, Gw) token grid; both axes scale
        // independently (the identity branch needs a 64-token square grid)
        const int Gh = h2 / 4, Gw = w2 / 4;
        std::vector<float> pef((size_t)384 * 64);
        if (pe.type == GGML_TYPE_F32) {
            std::memcpy(pef.data(), pe.data.data(), pef.size() * sizeof(float));
        } else {
            for (size_t i = 0; i < pef.size(); i++) {
                ggml_fp16_t h16;
                std::memcpy(&h16, pe.data.data() + i * 2, 2);
                pef[i] = ggml_fp16_to_fp32(h16);
            }
        }
        pos_rows.assign((size_t)384 * Pt, 0.0f);
        if (Gh == 8 && Gw == 8) {  // official identity branch
            std::copy(pef.begin(), pef.end(), pos_rows.begin());
            return;
        }
        const float scy = 8.0f / (float)Gh;  // 1/scale_factor (y)
        const float scx = 8.0f / (float)Gw;  // 1/scale_factor (x)
        for (int a = 0; a < Gh; a++) {
            const float cy = scy * (a + 0.5f) - 0.5f;
            const int iy = (int)std::floor(cy);
            const float ty = cy - (float)iy;
            float wy[4];
            int sy[4];
            for (int i = 0; i < 4; i++) {
                wy[i] = cubic_w_nonaa(ty + 1.0f - (float)i);
                sy[i] = std::max(0, std::min(7, iy - 1 + i));
            }
            for (int b = 0; b < Gw; b++) {
                const float cx = scx * (b + 0.5f) - 0.5f;
                const int ix = (int)std::floor(cx);
                const float tx = cx - (float)ix;
                float wx[4];
                int sx[4];
                for (int j = 0; j < 4; j++) {
                    wx[j] = cubic_w_nonaa(tx + 1.0f - (float)j);
                    sx[j] = std::max(0, std::min(7, ix - 1 + j));
                }
                float* dst = pos_rows.data() + (size_t)384 * (a * Gw + b);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) {
                        const float wgt = wy[i] * wx[j];
                        const float* srcp =
                                pef.data() + (size_t)384 * (sy[i] * 8 + sx[j]);
                        for (int c = 0; c < 384; c++) dst[c] += wgt * srcp[c];
                    }
            }
        }
    }

    // Bilinear warp gather indices/weights from the current flow (host, per
    // iteration). Corner i: (x0 + (i&1), y0 + (i>>1)); out-of-bounds corners
    // address the sentinel zero row with weight 0 (grid_sample zeros padding).
    void fill_warp_indices() {
        for (int i = 0; i < 4; i++) {
            widx[i].resize(Ntot);
            wwgt[i].resize(Ntot);
        }
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int s = 0; s < S; s++) {
            const size_t fbase = (size_t)s * Npix;
            const float* flow_s = trk_flow.data() + 2 * fbase;
            int32_t* ix0 = widx[0].data() + fbase;
            int32_t* ix1 = widx[1].data() + fbase;
            int32_t* ix2 = widx[2].data() + fbase;
            int32_t* ix3 = widx[3].data() + fbase;
            float* w0 = wwgt[0].data() + fbase;
            float* w1 = wwgt[1].data() + fbase;
            float* w2p = wwgt[2].data() + fbase;
            float* w3 = wwgt[3].data() + fbase;
            for (int y = 0; y < h2; y++) {
                for (int x = 0; x < w2; x++) {
                    const int p = y * w2 + x;
                    // trk_flow mirrors the ggml {2,Ntot} byte order: ne0=2
                    // fastest => INTERLEAVED (x,y) per pixel
                    const float sx = (float)x + flow_s[2 * p];
                    const float sy = (float)y + flow_s[2 * p + 1];
                    const int x0 = (int)std::floor(sx),
                              y0 = (int)std::floor(sy);
                    const float tx = sx - (float)x0, ty = sy - (float)y0;
                    const float ax = 1.0f - tx, ay = 1.0f - ty;
                    const int base = (int)fbase;
                    const bool okx0 = x0 >= 0 && x0 < w2;
                    const bool okx1 = (x0 + 1) >= 0 && (x0 + 1) < w2;
                    const bool oky0 = y0 >= 0 && y0 < h2;
                    const bool oky1 = (y0 + 1) >= 0 && (y0 + 1) < h2;
                    const int r0 = y0 * w2, r1 = (y0 + 1) * w2;
                    const bool k00 = okx0 && oky0, k10 = okx1 && oky0;
                    const bool k01 = okx0 && oky1, k11 = okx1 && oky1;
                    ix0[p] = k00 ? base + r0 + x0 : Ntot;
                    ix1[p] = k10 ? base + r0 + x0 + 1 : Ntot;
                    ix2[p] = k01 ? base + r1 + x0 : Ntot;
                    ix3[p] = k11 ? base + r1 + x0 + 1 : Ntot;
                    w0[p] = k00 ? ay * ax : 0.0f;
                    w1[p] = k10 ? ay * tx : 0.0f;
                    w2p[p] = k01 ? ty * ax : 0.0f;
                    w3[p] = k11 ? ty * tx : 0.0f;
                }
            }
        }
    }

    // N-aware PixelShuffle(2): identical phase math to pixel_shuffle2, but
    // the intermediate reshapes carry Co*N in ne3 so the batch axis survives.
    ggml_tensor* pixel_shuffle2n(ggml_context* ctx, ggml_tensor* a) const {
        const int64_t W4 = a->ne[0], H4 = a->ne[1];
        const int64_t Co = a->ne[2] / 4, N = a->ne[3];
        ggml_tensor* g[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                g[i][j] = ggml_cont(
                        ctx, ggml_view_4d(ctx, a, W4, H4, Co, N, a->nb[1],
                                          a->nb[2] * 4, a->nb[3],
                                          (size_t)(i * 2 + j) * a->nb[2]));
        ggml_tensor* xc[2];
        for (int i = 0; i < 2; i++) {
            ggml_tensor* u =
                    ggml_reshape_4d(ctx, ggml_concat(ctx, g[i][0], g[i][1], 0),
                                    W4, 2, H4, Co * N);
            xc[i] = ggml_cont(
                    ctx, ggml_reshape_4d(ctx,
                                         ggml_cont(ctx, ggml_permute(ctx, u, 1,
                                                                     0, 2, 3)),
                                         2 * W4, H4, Co, N));
        }
        ggml_tensor* v = ggml_reshape_4d(ctx, ggml_concat(ctx, xc[0], xc[1], 1),
                                         2 * W4, H4, 2, Co * N);
        return ggml_cont(
                ctx,
                ggml_reshape_4d(
                        ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)),
                        2 * W4, 2 * H4, Co, N));
    }

    // ---- tracker stage plumbing ----
    // Frame chunks run over the query-first SLOT order (slot(frame) =
    // (frame - q + S) % S); variant 0 is the full 8-frame chunk, variant 1 the
    // remainder (absent when S % 8 == 0).
    int trk_frame_chunk() const {
        return ggml_common::to_lower(be.name).rfind("metal", 0) == 0
                       ? kMetalTrkFrameChunk
                       : kTrkFrameChunk;
    }
    int trk_patch_chunk() const {
        return ggml_common::to_lower(be.name).rfind("metal", 0) == 0
                       ? kMetalTrkPatchChunk
                       : kTrkPatchChunk;
    }
    int trk_chunk_frames(int v) const {
        const int chunk = trk_frame_chunk();
        return v == 0 ? (S < chunk ? S : chunk) : S % chunk;
    }
    int trk_chunk_count() const {
        return (S + trk_frame_chunk() - 1) / trk_frame_chunk();
    }
    int trk_chunk_variant(int c) const {
        return (c + 1) * trk_frame_chunk() <= S ? 0 : 1;
    }
    int trk_chunk_start(int c) const { return c * trk_frame_chunk(); }
    // Register a view (already created with offset 0) over persistent device
    // state; run_tracker re-binds it to the chunk's slot offset before each
    // stage compute. per_slot is the byte stride of one slot/frame.
    ggml_tensor* trk_view(TrkStage& st, ggml_tensor* v, size_t per_slot) {
        st.views.push_back({v, per_slot});
        return v;
    }
    static void trk_bind_views(TrkStage& st, int s0) {
        for (auto& vw : st.views) {
            const size_t off = (size_t)s0 * vw.per_slot;
            vw.t->view_offs = off;
            vw.t->data = vw.t->view_src && vw.t->view_src->data
                                 ? (char*)vw.t->view_src->data + off
                                 : nullptr;
        }
    }

    bool trk_stage_begin(TrkStage& st, size_t nodes) {
        st.ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        st.ctx = ggml_init({ggml_tensor_overhead() * nodes +
                                    ggml_graph_overhead_custom(nodes, false),
                            nullptr, true});
        return st.ictx && st.ctx;
    }
    ggml_tensor* trk_in(TrkStage& st,
                        ggml_type type,
                        int64_t ne0,
                        int64_t ne1,
                        int64_t ne2 = 1,
                        int64_t ne3 = 1) {
        ggml_tensor* t = nullptr;
        if (ne1 == 1 && ne2 == 1 && ne3 == 1)
            t = ggml_new_tensor_1d(st.ictx, type, ne0);
        else if (ne2 == 1 && ne3 == 1)
            t = ggml_new_tensor_2d(st.ictx, type, ne0, ne1);
        else if (ne3 == 1)
            t = ggml_new_tensor_3d(st.ictx, type, ne0, ne1, ne2);
        else
            t = ggml_new_tensor_4d(st.ictx, type, ne0, ne1, ne2, ne3);
        ggml_set_input(t);
        st.in.push_back(t);
        return t;
    }
    bool trk_stage_end(TrkStage& st, size_t nodes, const std::string& name) {
        st.name = name;
        for (ggml_tensor* t : st.out) ggml_set_output(t);
        st.graph = ggml_new_graph_custom(st.ctx, nodes, false);
        for (ggml_tensor* t : st.out) ggml_build_forward_expand(st.graph, t);
        tag_f32_no_tf32(st.graph);
        // stages that only read the shared t1* inputs own no input buffer
        if (!st.in.empty()) {
            st.ibuf = ggml_backend_alloc_ctx_tensors(st.ictx, be.handle);
            if (!st.ibuf) {
                out_of_memory = true;
                char buf[256];
                std::snprintf(
                        buf, sizeof buf,
                        "pi4: dense motion tracking stage %s for %d frames at "
                        "%dx%d does not fit in device memory; lower the "
                        "maximum "
                        "sampled frames",
                        name.c_str(), S, W, H);
                init_error = buf;
                log_error("%s", buf);
                return false;
            }
        }
        log_info("pi4: tracking stage %s built (%d nodes)", name.c_str(),
                 ggml_graph_n_nodes(st.graph));
        return true;
    }
    // Size the shared buffer for one stage WITHOUT binding tensor pointers
    // (alloc_graph does that per run). Called once per stage at init so the
    // device-capacity verdict precedes every compute, like the main graph:
    // the plan is measured first (no allocation) and refused against the free
    // memory reading, so the user sees the stage and the sizes involved.
    bool trk_stage_reserve(TrkStage& st) {
        if (!trk_alloc)
            trk_alloc = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(be.handle));
        st.arena = trk_alloc;
        size_t need = 0;
        ggml_gallocr_reserve_n_size(trk_alloc, st.graph, nullptr, nullptr,
                                    &need);
        // reserve_n_size frees the shared buffer when the plan outgrows it
        // (ggml-alloc frees before allocating), so a buffer that survives
        // the measurement means this stage fits entirely in what is already
        // resident: only the op-scratch pool and the fixed slack are then
        // additional device memory. Counting the full plan size here would
        // double-count the resident buffer and refuse geometries that fit.
        const size_t extra =
                ggml_gallocr_get_buffer_size(trk_alloc, 0) != 0 ? 0 : need;
        const size_t scratch = op_scratch_upper_bound(st.graph);
        size_t free_b = 0, total_b = 0;
        const bool know = gpu_memory_bytes(&free_b, &total_b);
        const int stage_frames = st.frames > 0 ? st.frames : S;
        if (know && extra + scratch + kGpuSlack > free_b) {
            out_of_memory = true;
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "pi4: dense motion tracking stage %s for %d frames "
                          "at %dx%d needs ~%zu MiB of device memory beyond "
                          "what is resident, %zu MiB free; lower the maximum "
                          "sampled frames",
                          st.name.c_str(), stage_frames, W, H,
                          (extra + scratch) >> 20, free_b >> 20);
            init_error = buf;
            log_error("%s", buf);
            return false;
        }
        if (ggml_gallocr_reserve(trk_alloc, st.graph)) {
            log_info("pi4: tracking stage %s scratch %zu MiB", st.name.c_str(),
                     need >> 20);
            return true;
        }
        out_of_memory = true;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "pi4: dense motion tracking stage %s for %d frames at "
                      "%dx%d does not fit in device memory; lower the "
                      "maximum sampled frames",
                      st.name.c_str(), stage_frames, W, H);
        init_error = buf;
        log_error("%s", buf);
        return false;
    }
    bool trk_reserve_all() {
        extra_scratch = 0;
        extra_graph_b = 0;
        std::vector<TrkStage*> stages;
        for (int v = 0; v < 2; v++) {
            if (st_t0[v].graph) stages.push_back(&st_t0[v]);
            if (st_dec[v].graph) stages.push_back(&st_dec[v]);
            if (st_dec_mid[v].graph) stages.push_back(&st_dec_mid[v]);
            if (st_h0[v].graph) stages.push_back(&st_h0[v]);
        }
        for (int k = 0; k < 6; k++) {
            if (st_fw[k][0].graph) stages.push_back(&st_fw[k][0]);
            if (st_fw[k][1].graph) stages.push_back(&st_fw[k][1]);
            if (st_tb[k].graph) stages.push_back(&st_tb[k]);
        }
        for (TrkStage* sp : stages) {
            extra_scratch =
                    std::max(extra_scratch, op_scratch_upper_bound(sp->graph));
        }
        // Non-Metal runs sequentially with the main graph: when every tracker
        // stage plan fits inside the already-resident main galloc buffer, reuse
        // that arena instead of allocating a second resident tracker buffer
        // (the main graph tensor pointers stay valid because the buffer is
        // never reallocated). Metal keeps its dedicated arena because its
        // host-mapped main outputs stay live while the tracker runs.
        bool share_main = false;
        if (!rope_metal_f16() && galloc != nullptr &&
            ggml_gallocr_get_buffer_size(galloc, 0) > 0) {
            const size_t main_bytes = ggml_gallocr_get_buffer_size(galloc, 0);
            ggml_gallocr_t measure = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(be.handle));
            if (measure != nullptr) {
                share_main = true;
                size_t max_plan = 0;
                for (TrkStage* sp : stages) {
                    size_t need = 0;
                    ggml_gallocr_reserve_n_size(measure, sp->graph, nullptr,
                                                nullptr, &need);
                    max_plan = std::max(max_plan, need);
                    if (need > main_bytes) {
                        share_main = false;
                        break;
                    }
                }
                ggml_gallocr_free(measure);
                if (share_main) {
                    log_info(
                            "pi4: %zu tracking stages share the main graph "
                            "arena (max plan %zu MiB <= %zu MiB)",
                            stages.size(), max_plan >> 20, main_bytes >> 20);
                }
            }
        }
        if (share_main) {
            for (TrkStage* sp : stages) sp->arena = galloc;
            return true;
        }
        for (TrkStage* sp : stages) {
            if (!trk_stage_reserve(*sp)) return false;
        }
        extra_graph_b = ggml_gallocr_get_buffer_size(trk_alloc, 0);
        return true;
    }
    // All stage graphs share one gallocr so the device only holds the largest
    // stage's scratch. The gallocr treats tensors that still carry a data
    // pointer as pre-allocated and skips them in its plan, and it frees and
    // re-creates the shared buffer whenever a larger stage shows up; static
    // graphs therefore end up with dangling pointers unless every run re-plans
    // the stage from scratch (explicit reserve over <= 3.6k nodes, negligible)
    // and the caller releases the stage's tensors again after fetching its
    // outputs (trk_stage_release).
    bool trk_stage_run(TrkStage& st, const char* name) {
        ggml_gallocr_t arena = st.arena;
        if (arena == nullptr) {
            if (!trk_alloc)
                trk_alloc = ggml_gallocr_new(
                        ggml_backend_get_default_buffer_type(be.handle));
            arena = trk_alloc;
            st.arena = arena;
        }
        st.owned.clear();
        auto take = [&](ggml_tensor* t) {
            if (t && !t->data && !t->view_src) st.owned.push_back(t);
        };
        for (int i = 0; i < ggml_graph_n_nodes(st.graph); i++) {
            ggml_tensor* node = ggml_graph_node(st.graph, i);
            // EVERY node is allocator-derived: either owned scratch or a view
            // whose data is a cached view_src->data + view_offs that
            // init_tensor only re-derives while buffer == NULL. A view that is
            // not released keeps its stale address once the shared buffer is
            // re-created.
            st.owned.push_back(node);
            for (int j = 0; j < GGML_MAX_SRC; j++) take(node->src[j]);
        }
        if (!ggml_gallocr_reserve(arena, st.graph) ||
            !ggml_gallocr_alloc_graph(arena, st.graph)) {
            log_error("pi4: tracking stage %s allocation failed", name);
            return false;
        }
        if (!be.compute(st.graph, name)) return false;
        return true;
    }
    // drop the gallocr-owned pointers once the outputs have been read
    void trk_stage_release(TrkStage& st) {
        for (ggml_tensor* t : st.owned) {
            t->data = nullptr;
            t->buffer = nullptr;
        }
        st.owned.clear();
    }
    void trk_stage_free(TrkStage& st) {
        if (st.ibuf) ggml_backend_buffer_free(st.ibuf);
        if (st.ctx) ggml_free(st.ctx);
        if (st.ictx) ggml_free(st.ictx);
        st = TrkStage();
    }

    // T0 static features for ONE 8-frame chunk (official Tracker.forward):
    // motion tokens -> proj(LN+Linear) -> ConvPyramid((512,256,128,128),128)
    // [same structure as graph A's point pyramid, 4 levels]; normalized
    // images -> denorm clamp -> RGBEncoder -> 128; fmap_conv(cat) -> 64 @ H/2,
    // flattened to {64, Sc*Npix} (column = s_local*Npix + p). run_tracker
    // rotates the chunk into the query-first slot order on the host.
    bool build_trk_t0(int v) {
        const int Sc = trk_chunk_frames(v);
        if (Sc <= 0) return true;
        TrkStage& st = st_t0[v];
        st.frames = Sc;
        const size_t kN = 2048;
        if (!trk_stage_begin(st, kN)) return false;
        ggml_tensor* t0_mtok = trk_in(st, GGML_TYPE_F32, C, P, Sc);
        // gn_vk constant (Vulkan only; the motion branch's groups=1 norms
        // decompose on pow2 grids just like graph A's)
        if (ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0) {
            in_eps4 = ggml_new_tensor_4d(st.ictx, GGML_TYPE_F32, 1, 1, 1, 1);
            ggml_set_input(in_eps4);
        }
        ggml_context* gc = st.ctx;
        // slot-ordered images: in_images directly when query_frame == 0,
        // otherwise the rotated copy built by g_trk_rot in run_tracker
        const bool rot = ((opts.query_frame % S) + S) % S != 0;
        ggml_tensor* img_base = rot ? t1_img : in_images;
        ggml_tensor* t0_images = trk_view(
                st,
                ggml_view_4d(gc, img_base, W, H, 3, Sc, img_base->nb[1],
                             img_base->nb[2], img_base->nb[3], 0),
                (size_t)W * H * 3 * sizeof(float));
        // motion branch (official Tracker.proj + motion_features, f32)
        ggml_tensor* pj = ln(gc, t0_mtok, w("trk.proj.0.weight"),
                             w("trk.proj.0.bias"), 1e-5f);
        pj = lin(gc, pj, w("trk.proj.1.weight"), w("trk.proj.1.bias"));
        ggml_tensor* base = ggml_cont(gc, ggml_permute(gc, pj, 1, 0, 2, 3));
        base = ggml_reshape_4d(gc, base, Wp, Hp, C, Sc);
        ggml_tensor* uv[4];
        for (int l = 0; l < 4; l++)
            uv[l] = ggml_repeat(gc, a_uv[l],
                                ggml_new_tensor_4d(gc, GGML_TYPE_F32, Wp << l,
                                                   Hp << l, 2, Sc));
        ggml_tensor* l0 = ggml_concat(gc, base, uv[0], 2);  // {Wp,Hp,1026,Sc}
        ggml_tensor* mo =
                conv1x1_p(gc, l0, "trk.motion_features.input_blocks.0");
        mo = conv_residual(gc, mo, "trk.motion_features.res_blocks.0.0");
        // batched resampler (the shared pixel_shuffle2 is N=1-only)
        auto trk_resampler = [&](ggml_tensor* x, const std::string& p) {
            ggml_tensor* a = conv3x3_rep(gc, x, p + ".0");
            a = pixel_shuffle2n(gc, ggml_cont(gc, a));
            return conv3x3_rep(gc, a, p + ".2");
        };
        for (int l = 1; l < 4; l++) {
            mo = trk_resampler(mo, "trk.motion_features.resamplers." +
                                           std::to_string(l - 1));
            mo = ggml_add(gc, mo,
                          conv1x1_p(gc, uv[l],
                                    "trk.motion_features.input_blocks." +
                                            std::to_string(l)));
            mo = conv_residual(gc, mo,
                               "trk.motion_features.res_blocks." +
                                       std::to_string(l) + ".0");
        }
        mo = conv1x1_p(gc, mo, "trk.motion_features.output");  // {w2,h2,128,Sc}
        // RGB branch: pi4.forward passes the NORMALIZED images to Tracker,
        // which denormalizes them back ((images*std+mean).clamp(0,1)).
        // in_images here is RAW [0,1], so replicate the normalize->denorm
        // round trip.
        ggml_tensor* nrm =
                ggml_div(gc, ggml_sub(gc, t0_images, in_mean), in_std);
        ggml_tensor* rgb =
                ggml_clamp(gc, ggml_add(gc, ggml_mul(gc, nrm, in_std), in_mean),
                           0.0f, 1.0f);
        const std::string rp = "trk.rgb_encoder.";
        // F16 island: the conv-transpose op only takes F32 input/weights
        // and writes F32, so it is wrapped with cast entry/exit (same pattern
        // as the motion-mask island).
        auto up16 = [&](const char* base, ggml_tensor* x, int stride) {
            if (!ph16())
                return parity_conv_transpose_2d_p0(gc, w(base), x, stride);
            if (ggml_tensor* fast =
                        conv_transpose2d_f16(gc, w(base), x, stride)) {
                return fast;
            }
            ggml_tensor* f = ggml_cast(gc, x, GGML_TYPE_F32);
            f = parity_conv_transpose_2d_p0(gc, w(base), f, stride);
            return ggml_cast(gc, f, GGML_TYPE_F16);
        };
        auto b16 = [&](const char* nm, int ch) {
            ggml_tensor* b = w(nm);
            if (ph16()) b = w16(gc, b);
            return bias4(gc, b, ch);
        };
        ggml_tensor* first =
                rgb_residual(gc, rgb_residual(gc, rgb, rp + "ds1", 7, 2),
                             rp + "conv1", 3, 1);
        ggml_tensor* second = rgb_residual(gc, first, rp + "conv2", 3, 2);
        ggml_tensor* third = rgb_residual(gc, second, rp + "conv3", 3, 2);
        ggml_tensor* fourth = rgb_residual(gc, third, rp + "conv4", 3, 2);
        ggml_tensor* up =
                ggml_add(gc, up16((rp + "up_4.weight").c_str(), fourth, 2),
                         b16((rp + "up_4.bias").c_str(), 256));
        third = rgb_residual(gc, ggml_add(gc, third, up), rp + "proj_3", 3, 1);
        up = ggml_add(gc, up16((rp + "up_3.weight").c_str(), third, 2),
                      b16((rp + "up_3.bias").c_str(), 128));
        second =
                rgb_residual(gc, ggml_add(gc, second, up), rp + "proj_2", 3, 1);
        up = ggml_add(gc, up16((rp + "up_2.weight").c_str(), second, 2),
                      b16((rp + "up_2.bias").c_str(), 64));
        ggml_tensor* rgbf =
                rgb_residual(gc, ggml_add(gc, first, up), rp + "proj_1", 3,
                             1);  // {w2,h2,128,Sc}
        ggml_tensor* feat = conv1x1_p(gc, ggml_concat(gc, mo, rgbf, 2),
                                      "trk.head.fmap_conv");  // {w2,h2,64,Sc}
        // flatten to {64, Sc*Npix} (frame-major flat, p = y*w2+x)
        ggml_tensor* fr = ggml_cont(gc, ggml_permute(gc, feat, 1, 2, 0, 3));
        fr = ggml_reshape_2d(gc, fr, (int64_t)64 * Npix, Sc);
        ggml_tensor* fr2 = ggml_reshape_2d(gc, fr, 64, (int64_t)Sc * Npix);
        ggml_tensor* dst = ggml_view_2d(gc, t1_feat, 64, (int64_t)Sc * Npix,
                                        t1_feat->nb[1], 0);
        st.out.push_back(trk_view(st, ggml_cpy(gc, fr2, dst),
                                  (size_t)Npix * t1_feat->nb[1]));
        if (!trk_stage_end(st, kN, v == 0 ? "T0" : "T0r")) return false;
        if (ggml_common::to_lower(be.name).rfind("vulkan", 0) == 0) {
            const float epsv = 1e-5f;
            ggml_backend_tensor_set(in_eps4, &epsv, 0, sizeof(float));
        }
        return true;
    }

    // hidden0 = hidden_conv(cat(ref, features)) per 8-frame chunk — the
    // official Tracker.forward schedule verbatim (tracking.py L300-306 runs
    // the hidden_conv loop in 8-frame batches). Batch-independent 1x1 conv;
    // chunking keeps the concat {128, Sc*Npix} bounded instead of an O(S)
    // all-frame GEMM (the all-frame variant OOMs large S at 512).
    bool build_trk_h0(int v) {
        const int Sc = trk_chunk_frames(v);
        if (Sc <= 0) return true;
        const int64_t Nc = (int64_t)Sc * Npix;
        const size_t kN = 64;
        TrkStage& st = st_h0[v];
        st.frames = Sc;
        if (!trk_stage_begin(st, kN)) return false;
        ggml_context* gc = st.ctx;
        // slot 0 (the query frame) is the reference feature block of t1_feat
        ggml_tensor* ref =
                ggml_view_2d(gc, t1_feat, 64, Npix, t1_feat->nb[1], 0);
        ggml_tensor* ref_rep = ggml_repeat(
                gc, ref, ggml_new_tensor_2d(gc, GGML_TYPE_F32, 64, Nc));
        ggml_tensor* feats = trk_view(
                st, ggml_view_2d(gc, t1_feat, 64, Nc, t1_feat->nb[1], 0),
                (size_t)Npix * t1_feat->nb[1]);
        ggml_tensor* h0 = ggml_mul_mat(
                gc,
                ggml_reshape_2d(gc, w("trk.head.hidden_conv.weight"), 128, 64),
                ggml_concat(gc, ref_rep, feats, 0));
        ggml_tensor* hout = ggml_add(
                gc, h0,
                ggml_reshape_3d(gc, w("trk.head.hidden_conv.bias"), 64, 1, 1));
        ggml_tensor* dst =
                ggml_view_2d(gc, t1_hidden, 64, Nc, t1_hidden->nb[1], 0);
        st.out.push_back(trk_view(st, ggml_cpy(gc, hout, dst),
                                  (size_t)Npix * t1_hidden->nb[1]));
        return trk_stage_end(st, kN, v == 0 ? "H0" : "H0r");
    }

    // One spatial block pair (blks 2k, 2k+1) for ONE 8-frame chunk (attention
    // over Pt tokens per frame). The official encode embeds the warp output
    // ONCE per iteration and then runs the 12 blocks on the token stream:
    // FW0 = bilinear warp gather (host indices; the sentinel row is the zero
    // row appended to t1_feat) -> warp_linear(cat(ref, sampled, hidden, flow))
    // 194 -> 64 -> patch_embed conv4s4 -> tokens {384, Pt, Sc} + interpolated
    // pos rows -> blks 0, 1; FWk (k >= 1) = blks 2k, 2k+1 on the token chunk
    // produced by the preceding cross-view block (no warp/embed input).
    // out[0] is the pair's final state, out[1] the state after the FIRST
    // block: the official pyramid taps at index 2 and 8 sit between the
    // pair's blocks.
    bool build_trk_fw(int k, int v) {
        const int Sc = trk_chunk_frames(v);
        if (Sc <= 0) return true;
        TrkStage& st = st_fw[k][v];
        st.frames = Sc;
        const int64_t Nc = (int64_t)Sc * Npix;
        const size_t kN = 1024;
        if (!trk_stage_begin(st, kN)) return false;
        ggml_context* gc = st.ctx;
        ggml_tensor* x;
        if (k == 0) {
            ggml_tensor* hidden = trk_view(
                    st,
                    ggml_view_2d(gc, t1_hidden, 64, Nc, t1_hidden->nb[1], 0),
                    (size_t)Npix * t1_hidden->nb[1]);
            ggml_tensor* flow = trk_view(
                    st, ggml_view_2d(gc, t1_flow, 2, Nc, t1_flow->nb[1], 0),
                    (size_t)Npix * t1_flow->nb[1]);
            ggml_tensor *widx[4], *wwgt[4];
            for (int i = 0; i < 4; i++) {
                widx[i] = trk_view(st, ggml_view_1d(gc, t1_widx[i], Nc, 0),
                                   (size_t)Npix * sizeof(int32_t));
                wwgt[i] =
                        trk_view(st,
                                 ggml_view_2d(gc, t1_wwgt[i], 1, Nc,
                                              ggml_type_size(GGML_TYPE_F32), 0),
                                 (size_t)Npix * sizeof(float));
            }
            ggml_tensor* proj = nullptr;
            if (ggml_common::to_lower(be.name).rfind("metal", 0) == 0 &&
                !opts.f32_accuracy && (Nc % 32) == 0 &&
                t1_feat->type == GGML_TYPE_F32 &&
                t1_hidden->type == GGML_TYPE_F32 &&
                t1_flow->type == GGML_TYPE_F32 &&
                t1_widx[0]->type == GGML_TYPE_I32 &&
                t1_wwgt[0]->type == GGML_TYPE_F32) {
                ggml_tensor* ww = w("trk.head.warp_linear.weight");
                if (ww->type == GGML_TYPE_F32 && ggml_is_contiguous(ww) &&
                    ggml_nelements(ww) == 194 * 64) {
                    ggml_tensor* wsh = ggml_reshape_2d(gc, ww, 194, 64);
                    ggml_tensor* wargs[12] = {t1_feat, widx[0], widx[1],
                                              widx[2], widx[3], wwgt[0],
                                              wwgt[1], wwgt[2], wwgt[3],
                                              hidden,  flow,    wsh};
                    ggml_tensor* r = ggml_custom_4d(gc, GGML_TYPE_F32, 64, Nc,
                                                    1, 1, wargs, 12, nullptr,
                                                    GGML_N_TASKS_MAX, nullptr);
                    ggml_set_name(r, "acv_warp_linear_f32");
                    ((int32_t*)r->op_params)[0] = Npix;
                    if (ggml_backend_supports_op(be.handle, r)) proj = r;
                }
            }
            if (!proj) {
                ggml_tensor* sampled = nullptr;
                for (int i = 0; i < 4; i++) {
                    ggml_tensor* g = ggml_get_rows(gc, t1_feat, widx[i]);
                    ggml_tensor* t = ggml_mul(gc, g, wwgt[i]);
                    sampled = sampled ? ggml_add(gc, sampled, t) : t;
                }
                ggml_tensor* ref =
                        ggml_view_2d(gc, t1_feat, 64, Npix, t1_feat->nb[1], 0);
                ggml_tensor* ref_rep = ggml_repeat(
                        gc, ref, ggml_new_tensor_2d(gc, GGML_TYPE_F32, 64, Nc));
                ggml_tensor* cat = ggml_concat(
                        gc, ggml_concat(gc, ref_rep, sampled, 0),
                        ggml_concat(gc, hidden, flow, 0), 0);  // {194, Nc}
                proj = ggml_mul_mat(
                        gc,
                        ggml_reshape_2d(gc, w("trk.head.warp_linear.weight"),
                                        194, 64),
                        cat);
            }
            proj = ggml_add(gc, proj,
                            ggml_reshape_3d(gc, w("trk.head.warp_linear.bias"),
                                            64, 1, 1));
            // patch_embed conv4s4 -> tokens {384, Pt, Sc} + pos rows
            x = ggml_cont(
                    gc,
                    ggml_permute(gc, ggml_reshape_4d(gc, proj, 64, w2, h2, Sc),
                                 2, 0, 1, 3));
            x = pconv(gc, w("trk.head.refine_net.patch_embed.weight"), x, 4, 4,
                      0, 0, 1, 1);
            x = ggml_add(
                    gc, x,
                    bias4(gc, w("trk.head.refine_net.patch_embed.bias"), 384));
            x = ggml_cont(gc, ggml_permute(gc, x, 1, 2, 0, 3));  // {384,G,G,Sc}
            x = ggml_reshape_3d(gc, x, 384, Pt, Sc);
            x = ggml_add(gc, x,
                         ggml_repeat(gc, t1_pos,
                                     ggml_new_tensor_3d(gc, GGML_TYPE_F32, 384,
                                                        Pt, Sc)));
        } else {
            // TB writes the next token stream (frame-major {384, Pt, S}) to
            // t1_tok[1]; the chunk read is its contiguous frame range
            x = trk_view(st,
                         ggml_view_3d(gc, t1_tok[1], 384, Pt, Sc,
                                      t1_tok[1]->nb[1], t1_tok[1]->nb[2], 0),
                         (size_t)Pt * t1_tok[1]->nb[1]);
        }
        // spatial Block(384, 6) uses the pi4 default epsilon 1e-6; only the
        // cross-view blocks override it with 1e-5
        ggml_tensor* mid = nullptr;
        if (trk16()) {
            ggml_tensor* x16 = ggml_cast(gc, x, GGML_TYPE_F16);
            x16 = block4_trk16(
                    gc, x16,
                    "trk.head.refine_net.blks." + std::to_string(2 * k), 384, 6,
                    Pt, Sc, 1e-6f);
            ggml_tensor* mid16 = x16;
            x16 = block4_trk16(
                    gc, x16,
                    "trk.head.refine_net.blks." + std::to_string(2 * k + 1),
                    384, 6, Pt, Sc, 1e-6f);
            x = ggml_cast(gc, x16, GGML_TYPE_F32);
            if (k == 1 || k == 4) mid = ggml_cast(gc, mid16, GGML_TYPE_F32);
        } else {
            x = block4(gc, x,
                       "trk.head.refine_net.blks." + std::to_string(2 * k), 384,
                       6, false, nullptr, nullptr, nullptr, nullptr, nullptr,
                       nullptr, Pt, Sc, nullptr, false, nullptr, 1e-6f);
            mid = x;
            x = block4(gc, x,
                       "trk.head.refine_net.blks." + std::to_string(2 * k + 1),
                       384, 6, false, nullptr, nullptr, nullptr, nullptr,
                       nullptr, nullptr, Pt, Sc, nullptr, false, nullptr,
                       1e-6f);
        }
        // FW always lands in t1_tok[0]; TB consumes it and fills t1_tok[1]
        ggml_tensor* dst = ggml_view_3d(gc, t1_tok[0], 384, Pt, Sc,
                                        t1_tok[0]->nb[1], t1_tok[0]->nb[2], 0);
        st.out.push_back(trk_view(st, ggml_cpy(gc, x, dst),
                                  (size_t)Pt * t1_tok[0]->nb[1]));
        if (k == 1 || k == 4) {
            // official tap after block 2 (FW1 mid) / block 8 (FW4 mid)
            ggml_tensor* tap = t1_taps[k / 2];
            ggml_tensor* tdst = ggml_view_3d(gc, tap, 384, Pt, Sc, tap->nb[1],
                                             tap->nb[2], 0);
            st.out.push_back(trk_view(st, ggml_cpy(gc, mid, tdst),
                                      (size_t)Pt * tap->nb[1]));
        }
        return trk_stage_end(st, kN, "FW" + std::to_string(k) + (v ? "r" : ""));
    }

    // Convex upsampling (official tracking.py convex_upsample) for ONE frame
    // chunk: per-pixel 9-way softmax mask over the 3x3 neighborhood, then 2x2
    // phase interleave. weights {w2,h2,36,Sc} channel c = 4*k + ph (torch
    // reshape (9,2,2)); field {2, Nc} (the caller pre-scales flow by 2,
    // information stays unscaled); cidx[k] {Nc} i32 chunk-local neighbor rows
    // (sentinel Nc = zero row).
    // Shared per-pixel 9-way softmax mask of the convex upsampler: depends
    // only on the upsample weights, so the flow and information fields reuse
    // one mask instead of building it twice.
    ggml_tensor* convex_mask(ggml_context* ctx, ggml_tensor* weights, int Sc) {
        const int64_t Nc = (int64_t)Sc * Npix;
        ggml_tensor* m = ggml_cont(ctx, ggml_permute(ctx, weights, 1, 2, 0, 3));
        m = ggml_reshape_3d(ctx, m, 36, Npix, Sc);  // channel-fastest
        m = ggml_view_4d(ctx, m, 4, 9, Npix, Sc, 4 * sizeof(float),
                         36 * sizeof(float), (size_t)36 * Npix * sizeof(float),
                         0);
        m = ggml_cont(ctx, ggml_permute(ctx, m, 1, 0, 2, 3));  // {9,4,Npix,Sc}
        // flatten the batch axes into ne1: the CUDA softmax grid is
        // (ne1,ne2,ne3) and ne2 = Npix exceeds the 65535 grid-y limit
        m = ggml_reshape_2d(ctx, m, 9, (int64_t)4 * Nc);
        m = ggml_soft_max(ctx, m);  // softmax over k
        // the mr row views below address mask row r = k+9*ph as a CONTIGUOUS
        // Nc block, so the layout must be {Nc,36} (n fastest). Softmax
        // output {9,4*Nc} is k-fastest -> permute n to ne0 first.
        // NOTE ggml_permute axis_i is the DESTINATION of source axis i.
        m = ggml_reshape_3d(ctx, m, 9, 4, Nc);
        m = ggml_cont(ctx, ggml_permute(ctx, m, 1, 2, 0, 3));  // {Nc,9,4}
        return ggml_reshape_2d(ctx, m, Nc, 36);  // flat = n + Nc*r
    }
    ggml_tensor* convex_upsample(ggml_context* ctx,
                                 ggml_tensor* field,
                                 ggml_tensor* m,
                                 ggml_tensor* const* cidx,
                                 int Sc) {
        const int64_t Nc = (int64_t)Sc * Npix;
        ggml_tensor* aug = ggml_concat(ctx, field, t1_zero2, 1);  // {2,Nc+1}
        ggml_tensor* phases[4];
        for (int ph = 0; ph < 4; ph++) {
            ggml_tensor* acc = nullptr;
            for (int k = 0; k < 9; k++) {
                ggml_tensor* gk = ggml_get_rows(ctx, aug, cidx[k]);  // {2,Nc}
                // view_1d + reshape: a view_2d here would synthesize
                // nb2 = nb1*ne1 > uint32 max, tripping the CUDA bcast assert
                ggml_tensor* mr = ggml_reshape_2d(
                        ctx,
                        ggml_view_1d(ctx, m, Nc,
                                     (size_t)(k + 9 * ph) * Nc * sizeof(float)),
                        1, Nc);
                ggml_tensor* t = ggml_mul(ctx, gk, mr);
                acc = acc ? ggml_add(ctx, acc, t) : t;
            }
            // acc is {2,Nc} INTERLEAVED (c fastest); the concat below needs
            // {Npix,2,1,Sc} (pixel fastest): reorder via permute+cont first
            ggml_tensor* a3 = ggml_reshape_3d(ctx, acc, 2, Npix, Sc);
            phases[ph] = ggml_reshape_4d(
                    ctx, ggml_cont(ctx, ggml_permute(ctx, a3, 1, 0, 2, 3)),
                    Npix, 2, 1, Sc);
        }
        ggml_tensor* cat = ggml_concat(
                ctx, ggml_concat(ctx, phases[0], phases[1], 2),
                ggml_concat(ctx, phases[2], phases[3], 2), 2);  // {Npix,2,4,Sc}
        cat = ggml_cont(ctx,
                        ggml_permute(ctx, cat, 0, 2, 1, 3));  // {Npix,4,2,Sc}
        cat = ggml_reshape_4d(ctx, cat, w2, h2, 8, Sc);       // channel c*4+ph
        return pixel_shuffle2n(ctx, cat);                     // {W,H,2,Sc}
    }

    // One cross-view block (official CrossViewBlock): {S, Pt, 384} -> {Pt, S,
    // 384}, self_attn_block framewise with chunk_size=64 patches, i.e. the
    // attention runs over ALL frames per patch. Every 64-patch chunk is
    // inlined in this ONE graph so the shared gallocr recycles each chunk's
    // scratch before the next one starts (device peak = one chunk); the
    // chunk outputs are separate graph outputs scattered on the host.
    bool build_trk_tb(int k) {
        TrkStage& st = st_tb[k];
        st.frames = S;
        const int patch_chunk = trk_patch_chunk();
        const int nchunks = (Pt + patch_chunk - 1) / patch_chunk;
        const size_t kN = (size_t)nchunks * 128 + 64;
        if (!trk_stage_begin(st, kN)) return false;
        ggml_context* gc = st.ctx;
        ggml_tensor* tok = t1_tok[0];
        for (int p0 = 0; p0 < Pt; p0 += patch_chunk) {
            const int64_t Pc = Pt - p0 < patch_chunk ? Pt - p0 : patch_chunk;
            ggml_tensor* cv =
                    ggml_view_3d(gc, tok, 384, Pc, S, tok->nb[1], tok->nb[2],
                                 (size_t)p0 * 384 * sizeof(float));
            // one transpose copy instead of materialising the slice first
            ggml_tensor* c = ggml_cont(gc, ggml_permute(gc, cv, 0, 2, 1, 3));
            if (trk16()) {
                ggml_tensor* c16 = ggml_cast(gc, c, GGML_TYPE_F16);
                c16 = block4_trk16(gc, c16,
                                   "trk.head.tblk." + std::to_string(k) +
                                           ".self_attn_block",
                                   384, 6, S, Pc, 1e-5f);
                c = ggml_cast(gc, c16, GGML_TYPE_F32);
            } else {
                c = block4(gc, c,
                           "trk.head.tblk." + std::to_string(k) +
                                   ".self_attn_block",
                           384, 6, false, nullptr, nullptr, nullptr, nullptr,
                           nullptr, nullptr, S, Pc, nullptr, false, nullptr,
                           1e-5f);
            }
            ggml_tensor* o = ggml_permute(gc, c, 0, 2, 1, 3);
            ggml_tensor* dst = ggml_view_3d(gc, t1_tok[1], 384, Pc, S,
                                            t1_tok[1]->nb[1], t1_tok[1]->nb[2],
                                            (size_t)p0 * t1_tok[1]->nb[1]);
            st.out.push_back(ggml_cpy(gc, o, dst));
        }
        return trk_stage_end(st, kN, "TB" + std::to_string(k));
    }

    // Decode for ONE 8-frame chunk: TrackingPyramid (projects 1x1 -> resize ->
    // layerN_rn (conv3, NO bias) -> refinenet4..1 fusion chain -> output_conv1
    // -> bilinear back to {w2,h2}) -> refine_transform(cat(refined, hidden))
    // 96 -> 64 = updated hidden -> flow_head -> next_flow = flow + update[:2]
    // -> upsample_weight*0.25 -> convex upsampling of (2*next_flow, update[2:])
    // (official iter4-only; computed every iteration here because the host
    // simply keeps the last one).
    bool build_trk_dec(int v, bool final_up) {
        const int Sc = trk_chunk_frames(v);
        if (Sc <= 0) return true;
        TrkStage& st = final_up ? st_dec[v] : st_dec_mid[v];
        st.frames = Sc;
        const int64_t Nc = (int64_t)Sc * Npix;
        const size_t kN = 4096;
        if (!trk_stage_begin(st, kN)) return false;
        ggml_context* gc = st.ctx;
        ggml_tensor* taps[4];
        for (int j = 0; j < 4; j++)
            taps[j] = trk_view(
                    st,
                    ggml_view_3d(gc, t1_taps[j], 384, Pt, Sc, t1_taps[j]->nb[1],
                                 t1_taps[j]->nb[2], 0),
                    (size_t)Pt * t1_taps[j]->nb[1]);
        ggml_tensor* hidden = trk_view(
                st, ggml_view_2d(gc, t1_hidden, 64, Nc, t1_hidden->nb[1], 0),
                (size_t)Npix * t1_hidden->nb[1]);
        ggml_tensor* flow = trk_view(
                st, ggml_view_2d(gc, t1_flow, 2, Nc, t1_flow->nb[1], 0),
                (size_t)Npix * t1_flow->nb[1]);
        ggml_tensor* cidx_t[9];
        for (int k = 0; k < 9; k++)
            cidx_t[k] = trk_view(st, ggml_view_1d(gc, t1_cidx[k], Nc, 0),
                                 (size_t)Npix * sizeof(int32_t));
        // F16 island conv helper: weight + optional bias; F16 activations
        // and output through conv_2d_p16 when ph16() is active for DEC.
        auto convB = [&](ggml_tensor* x, ggml_tensor* wt, ggml_tensor* bias,
                         int s0, int s1, int p0, int p1) {
            if (ph16()) {
                return conv_2d_p16(gc, w16(gc, wt), x, s0, s1, p0, p1, 1, 1,
                                   bias ? w16(gc, bias) : nullptr);
            }
            ggml_tensor* r = pconv(gc, wt, x, s0, s1, p0, p1, 1, 1);
            if (bias) r = ggml_add(gc, r, bias4(gc, bias, r->ne[2]));
            return r;
        };
        // conv-transpose only accepts F32 input and writes F32: cast round
        // trip for the island (same wrapper as the motion-mask island).
        auto ct = [&](ggml_tensor* wt, ggml_tensor* x, int stride) {
            if (!ph16()) return parity_conv_transpose_2d_p0(gc, wt, x, stride);
            if (ggml_tensor* fast = conv_transpose2d_f16(gc, wt, x, stride)) {
                return fast;
            }
            ggml_tensor* f32 = ggml_cast(gc, x, GGML_TYPE_F32);
            f32 = parity_conv_transpose_2d_p0(gc, wt, f32, stride);
            return ggml_cast(gc, f32, GGML_TYPE_F16);
        };
        // bilinear interpolate is F32-only on Metal: wrap inside the island.
        auto interp16 = [&](ggml_tensor* x, int64_t tw, int64_t th) {
            if (!ph16() || x->type == GGML_TYPE_F32) {
                return ggml_interpolate(gc, x, tw, th, x->ne[2], x->ne[3],
                                        GGML_SCALE_MODE_BILINEAR |
                                                GGML_SCALE_FLAG_ALIGN_CORNERS);
            }
            if (ggml_tensor* fast = interp_bilinear_f16(
                        gc, x, tw, th,
                        GGML_SCALE_MODE_BILINEAR |
                                GGML_SCALE_FLAG_ALIGN_CORNERS)) {
                return fast;
            }
            ggml_tensor* f32 = ggml_cast(gc, x, GGML_TYPE_F32);
            f32 = ggml_interpolate(
                    gc, f32, tw, th, x->ne[2], x->ne[3],
                    GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
            return ggml_cast(gc, f32, GGML_TYPE_F16);
        };
        // official FusionResidual: x + conv2(relu(conv1(relu(x))))
        auto fusion_rcu = [&](ggml_tensor* x, const std::string& p) {
            ggml_tensor* a = ggml_relu(gc, x);
            a = convB(a, w((p + ".conv1.weight").c_str()),
                      w((p + ".conv1.bias").c_str()), 1, 1, 1, 1);
            a = ggml_relu(gc, a);
            a = convB(a, w((p + ".conv2.weight").c_str()),
                      w((p + ".conv2.bias").c_str()), 1, 1, 1, 1);
            return ggml_add(gc, a, x);
        };
        auto fusion_block = [&](ggml_tensor* x, ggml_tensor* skip,
                                const std::string& p, int64_t tw, int64_t th) {
            if (skip)
                x = ggml_add(gc, x, fusion_rcu(skip, p + ".resConfUnit1"));
            x = fusion_rcu(x, p + ".resConfUnit2");
            x = interp16(x, tw, th);
            return conv1x1_p(gc, x, p + ".out_conv");
        };
        // TrackingPyramid decode: projects 1x1 -> resize -> layerN_rn
        // (conv3, NO bias) -> refinenet4..1 fusion chain -> output_conv1 ->
        // bilinear back to {w2,h2}
        ggml_tensor* pyr[4];
        const std::string dp = "trk.head.refine_net.dpt_head.";
        const std::string sc = "trk.head.dpt.";
        const int ch[4] = {48, 96, 192, 384};
        // official TrackingPyramid.reshape(B, 384, height // 4, width // 4):
        // the refinement grid is NOT square for non-square frames
        const int Gh = h2 / 4, Gw = w2 / 4;
        for (int j = 0; j < 4; j++) {
            // ggml_view_tensor flattens a view over a view to the root tensor
            // with a frozen offset, so the derived reshape/permute nodes must
            // be re-bound with the chunk offset as well.
            const size_t tap_slot = (size_t)Pt * t1_taps[j]->nb[1];
            ggml_tensor* tr =
                    trk_view(st, ggml_reshape_4d(gc, taps[j], 384, Gw, Gh, Sc),
                             tap_slot);
            ggml_tensor* f = ggml_cont(
                    gc,
                    trk_view(st, ggml_permute(gc, tr, 2, 0, 1, 3), tap_slot));
            if (ph16()) f = ggml_cast(gc, f, GGML_TYPE_F16);
            f = conv1x1_p(gc, f, dp + "projects." + std::to_string(j));
            const std::string rl = dp + "resize_layers." + std::to_string(j);
            if (j == 0 || j == 1) {
                ggml_tensor* upv =
                        ct(w((rl + ".weight").c_str()), f, j == 0 ? 4 : 2);
                ggml_tensor* bv = w((rl + ".bias").c_str());
                if (ph16()) bv = w16(gc, bv);
                f = ggml_add(gc, upv, bias4(gc, bv, ch[j]));
            } else if (j == 3) {
                f = convB(f, w((rl + ".weight").c_str()),
                          w((rl + ".bias").c_str()), 2, 2, 1, 1);
            }
            pyr[j] = convB(
                    f,
                    w((sc + "layer" + std::to_string(j + 1) + "_rn.weight")
                              .c_str()),
                    nullptr, 1, 1, 1, 1);  // bias=False
        }
        ggml_tensor* f =
                fusion_block(pyr[3], nullptr, sc + "refinenet4", Gw, Gh);
        f = fusion_block(f, pyr[2], sc + "refinenet3", 2 * Gw, 2 * Gh);
        f = fusion_block(f, pyr[1], sc + "refinenet2", 4 * Gw, 4 * Gh);
        f = fusion_block(f, pyr[0], sc + "refinenet1", W, H);
        ggml_tensor* refined =
                convB(f, w((sc + "output_conv1.weight").c_str()),
                      w((sc + "output_conv1.bias").c_str()), 1, 1, 1, 1);
        // Exit the island before the bilinear resize to the F32 refine
        // transform path (interpolate is F32-only on Metal anyway).
        if (refined->type == GGML_TYPE_F16)
            refined = ggml_cast(gc, refined, GGML_TYPE_F32);
        refined = ggml_interpolate(
                gc, refined, w2, h2, 32, Sc,
                GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
        ggml_tensor* rf = ggml_cont(gc, ggml_permute(gc, refined, 1, 2, 0, 3));
        rf = ggml_reshape_2d(gc, rf, 32, Nc);
        // refine_transform(cat(refined, hidden)) 96 -> 64 = updated hidden
        ggml_tensor* upd = ggml_mul_mat(
                gc,
                ggml_reshape_2d(gc, w("trk.head.refine_transform.weight"), 96,
                                64),
                ggml_concat(gc, rf, hidden, 0));
        upd = ggml_add(gc, upd,
                       ggml_reshape_3d(gc, w("trk.head.refine_transform.bias"),
                                       64, 1, 1));
        // outputs [0]/[1] copy back into the persistent hidden/flow slots;
        // [2]/[3] stay graph outputs (read by the host on the last iteration)
        ggml_tensor* hdst =
                ggml_view_2d(gc, t1_hidden, 64, Nc, t1_hidden->nb[1], 0);
        st.out.push_back(trk_view(st, ggml_cpy(gc, upd, hdst),
                                  (size_t)Npix * t1_hidden->nb[1]));
        // flow_head / upsample_weight: conv3 64->128 + relu + conv1x1
        ggml_tensor* u = ggml_cont(
                gc, ggml_permute(gc, ggml_reshape_4d(gc, upd, 64, w2, h2, Sc),
                                 2, 0, 1, 3));
        // flow_head / upsample_weight stay F32 (convex_upsample reads F32
        // masks); conv1x1_p would take the F16 island branch here.
        auto head_conv = [&](ggml_tensor* xin, const std::string& p) {
            ggml_tensor* a = nullptr;
            if (rope_metal_f16() && !opts.f32_accuracy &&
                xin->type == GGML_TYPE_F32 && ggml_is_contiguous(xin)) {
                ggml_tensor* w0 = w((p + ".0.weight").c_str());
                ggml_tensor* b0 = w((p + ".0.bias").c_str());
                if (w0->type == GGML_TYPE_F32 && b0->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(w0) && ggml_is_contiguous(b0) &&
                    w0->ne[0] == 3 && w0->ne[1] == 3 && w0->ne[2] == 64 &&
                    w0->ne[3] == 128 && ggml_nelements(b0) == 128) {
                    ggml_tensor* args[3] = {xin, w0, b0};
                    ggml_tensor* r =
                            ggml_custom_4d(gc, GGML_TYPE_F16, xin->ne[0],
                                           xin->ne[1], 128, xin->ne[3], args, 3,
                                           nullptr, GGML_N_TASKS_MAX, nullptr);
                    ggml_set_name(r, "acv_conv2d_f32_relu_f16");
                    int32_t* cp = (int32_t*)r->op_params;
                    cp[0] = 1;
                    cp[1] = 1;
                    cp[2] = 1;
                    cp[3] = 1;
                    cp[4] = 1;
                    cp[5] = 1;
                    cp[6] = 0;
                    if (ggml_backend_supports_op(be.handle, r)) a = r;
                }
            }
            if (!a) {
                a = pconv(gc, w((p + ".0.weight").c_str()), xin, 1, 1, 1, 1, 1,
                          1);
                a = ggml_relu(gc, ggml_add(gc, a,
                                           bias4(gc, w((p + ".0.bias").c_str()),
                                                 128)));
            }
            ggml_tensor* r = pconv(gc, w((p + ".2.weight").c_str()), a, 1, 1, 0,
                                   0, 1, 1);
            return ggml_add(gc, r,
                            bias4(gc, w((p + ".2.bias").c_str()), r->ne[2]));
        };
        ggml_tensor* update =
                head_conv(u, "trk.head.flow_head");  // {w2,h2,4,Sc}
        update = ggml_cont(gc, ggml_permute(gc, update, 1, 2, 0, 3));
        update = ggml_reshape_2d(gc, update, 4, Nc);
        ggml_tensor* fnew = ggml_add(
                gc, flow, ggml_view_2d(gc, update, 2, Nc, update->nb[1], 0));
        ggml_tensor* fdst = ggml_view_2d(gc, t1_flow, 2, Nc, t1_flow->nb[1], 0);
        st.out.push_back(trk_view(st, ggml_cpy(gc, fnew, fdst),
                                  (size_t)Npix * t1_flow->nb[1]));
        if (final_up) {
            ggml_tensor* wgt = ggml_scale(
                    gc, head_conv(u, "trk.head.upsample_weight"), 0.25f);
            ggml_tensor* umask = convex_mask(gc, wgt, Sc);
            // update is {4,Nc} INTERLEAVED (ne0=4 fastest): channels 2:3
            // start at byte offset 2*sizeof(float)
            ggml_tensor* info = ggml_view_2d(gc, update, 2, Nc, update->nb[1],
                                             2 * sizeof(float));
            ggml_tensor* flow2 = ggml_scale(gc, fnew, 2.0f);
            st.out.push_back(convex_upsample(gc, flow2, umask, cidx_t, Sc));
            st.out.push_back(convex_upsample(gc, info, umask, cidx_t, Sc));
        }
        return trk_stage_end(st, kN,
                             (final_up ? (v == 0 ? "DEC" : "DECr")
                                       : (v == 0 ? "DECm" : "DECmr")));
    }

    // Shared persistent device state + every stage graph for the current
    // geometry. All tracker state stays on the device in t1ibuf (single
    // shared buffer): stage graphs access it through re-bindable views and
    // in-graph copies, so only the motion tokens/images enter and the flow /
    // final upsampled fields leave the device.
    bool build_trk_stages() {
        t1ictx = ggml_init({ggml_tensor_overhead() * 128, nullptr, true});
        if (!t1ictx) return false;
        auto mk = [&](ggml_type ty, int64_t ne0, int64_t ne1 = 1,
                      int64_t ne2 = 1, int64_t ne3 = 1) {
            ggml_tensor* t = nullptr;
            if (ne3 > 1)
                t = ggml_new_tensor_4d(t1ictx, ty, ne0, ne1, ne2, ne3);
            else if (ne2 > 1)
                t = ggml_new_tensor_3d(t1ictx, ty, ne0, ne1, ne2);
            else if (ne1 > 1)
                t = ggml_new_tensor_2d(t1ictx, ty, ne0, ne1);
            else
                t = ggml_new_tensor_1d(t1ictx, ty, ne0);
            ggml_set_input(t);
            return t;
        };
        // the warp gather sentinel row (index Ntot) is the zero row appended
        // to the feature matrix, so no per-chunk concat of the full matrix
        t1_feat = mk(GGML_TYPE_F32, 64, (int64_t)Ntot + 1);
        t1_pos = mk(GGML_TYPE_F32, 384, Pt, 1);
        t1_zero2 = mk(GGML_TYPE_F32, 2, 1);
        t1_hidden = mk(GGML_TYPE_F32, 64, Npix, S);
        t1_flow = mk(GGML_TYPE_F32, 2, Npix, S);
        for (int b = 0; b < 2; b++) t1_tok[b] = mk(GGML_TYPE_F32, 384, Pt, S);
        for (int j = 0; j < 4; j++) t1_taps[j] = mk(GGML_TYPE_F32, 384, Pt, S);
        for (int i = 0; i < 4; i++) {
            t1_widx[i] = mk(GGML_TYPE_I32, Ntot);
            t1_wwgt[i] = mk(GGML_TYPE_F32, Ntot);
        }
        for (int k = 0; k < 9; k++) t1_cidx[k] = mk(GGML_TYPE_I32, Ntot);
        const int q = ((opts.query_frame % S) + S) % S;
        const bool rot = q != 0;
        if (rot) t1_img = mk(GGML_TYPE_F32, W, H, 3, S);
        t1ibuf = ggml_backend_alloc_ctx_tensors(t1ictx, be.handle);
        if (!t1ibuf) {
            out_of_memory = true;
            init_error =
                    "pi4: dense motion tracking state for the requested frames "
                    "does not fit in device memory; lower the maximum sampled "
                    "frames";
            log_error("%s", init_error.c_str());
            return false;
        }
        {
            std::vector<float> z64(64, 0.0f), z2(2, 0.0f);
            ggml_backend_tensor_set(t1_feat, z64.data(),
                                    (size_t)Ntot * 64 * sizeof(float),
                                    z64.size() * 4);
            ggml_backend_tensor_set(t1_zero2, z2.data(), 0, z2.size() * 4);
            ggml_backend_tensor_set(t1_pos, pos_rows.data(), 0,
                                    pos_rows.size() * 4);
            ggml_backend_tensor_memset(t1_flow, 0, 0, ggml_nbytes(t1_flow));
        }
        // chunk-localized convex-upsample neighbor tables: the sentinel is
        // the chunk's own element count Nc = Sc * Npix, so each frame slice
        // is directly addressable from its chunk's {2, Nc} field
        {
            const int nch = trk_chunk_count();
            std::vector<int32_t> tmp((size_t)Ntot);
            for (int k = 0; k < 9; k++) {
                for (int c = 0; c < nch; c++) {
                    const int s0 = trk_chunk_start(c);
                    const int Sc = trk_chunk_frames(trk_chunk_variant(c));
                    const int Nc = Sc * Npix;
                    const size_t base = (size_t)s0 * Npix;
                    for (int n = 0; n < Nc; n++) {
                        const int32_t v = cidx[k][base + n];
                        tmp[base + n] = v == Ntot ? (int32_t)Nc : v - s0 * Npix;
                    }
                }
                ggml_backend_tensor_set(t1_cidx[k], tmp.data(), 0,
                                        tmp.size() * sizeof(int32_t));
            }
        }
        // rotated input images (query_frame != 0): slot s holds (s+q)%S
        if (rot) {
            trk_rot_ctx = ggml_init(
                    {ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
                     nullptr, true});
            if (!trk_rot_ctx) return false;
            const size_t fbytes = (size_t)W * H * 3 * sizeof(float);
            ggml_tensor* s1 = ggml_view_4d(
                    trk_rot_ctx, in_images, W, H, 3, S - q, in_images->nb[1],
                    in_images->nb[2], in_images->nb[3], (size_t)q * fbytes);
            ggml_tensor* d1 = ggml_view_4d(trk_rot_ctx, t1_img, W, H, 3, S - q,
                                           t1_img->nb[1], t1_img->nb[2],
                                           t1_img->nb[3], 0);
            ggml_tensor* c1 = ggml_cpy(trk_rot_ctx, s1, d1);
            ggml_tensor* s2 = ggml_view_4d(trk_rot_ctx, in_images, W, H, 3, q,
                                           in_images->nb[1], in_images->nb[2],
                                           in_images->nb[3], 0);
            ggml_tensor* d2 = ggml_view_4d(
                    trk_rot_ctx, t1_img, W, H, 3, q, t1_img->nb[1],
                    t1_img->nb[2], t1_img->nb[3], (size_t)(S - q) * fbytes);
            ggml_tensor* c2 = ggml_cpy(trk_rot_ctx, s2, d2);
            c1->buffer = t1_img->buffer;
            c1->data = t1_img->data;
            c2->buffer = t1_img->buffer;
            c2->data = (char*)t1_img->data + (size_t)(S - q) * fbytes;
            g_trk_rot = ggml_new_graph_custom(trk_rot_ctx, 16, false);
            ggml_build_forward_expand(g_trk_rot, c1);
            ggml_build_forward_expand(g_trk_rot, c2);
        }
        // tap snapshots of the token stream: after the cross-view block of
        // k = 2 (taps[1]) and k = 5 (taps[3]); taps[0]/[2] are the FW mid
        // snapshots copied inside FW1/FW4
        {
            trk_tapctx = ggml_init(
                    {ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
                     nullptr, true});
            if (!trk_tapctx) return false;
            for (int i = 0; i < 2; i++) {
                ggml_tensor* dst = i == 0 ? t1_taps[1] : t1_taps[3];
                ggml_tensor* cp = ggml_cpy(trk_tapctx, t1_tok[1], dst);
                cp->buffer = dst->buffer;
                cp->data = dst->data;
                g_trk_tap[i] = ggml_new_graph_custom(trk_tapctx, 16, false);
                ggml_build_forward_expand(g_trk_tap[i], cp);
            }
        }
        // T0 runs the F16 island on Metal only (CUDA/Vulkan/CPU keep their
        // F32 tracking streams): its RGB encoder / motion pyramid convs are
        // memory-bound there.
        const bool metal_island = rope_metal_f16();
        a_ph16 = metal_island;
        for (int v = 0; v < 2; v++)
            if (!build_trk_t0(v)) return false;
        a_ph16 = false;
        for (int v = 0; v < 2; v++)
            if (!build_trk_h0(v)) return false;
        for (int k = 0; k < 6; k++) {
            for (int v = 0; v < 2; v++)
                if (!build_trk_fw(k, v)) return false;
            if (!build_trk_tb(k)) return false;
        }
        a_ph16 = metal_island;
        for (int v = 0; v < 2; v++)
            if (!build_trk_dec(v, false) || !build_trk_dec(v, true))
                return false;
        a_ph16 = false;
        return trk_reserve_all();
    }

    // Drive the official chunked RAFT loop and assemble the track output
    // contract: tracks {S,H,W,2} full-res pixel coords relative to the QUERY
    // frame, visibility / track_conf {S,H,W} sigmoid probabilities. Every
    // persistent tensor lives on the host in query-first slot order
    // (slot(frame) = (frame - q + S) % S); each stage graph receives one
    // 8-frame chunk of it.
    bool run_tracker(VGGTOutputs& out, const float* motion_dev = nullptr) {
        if (S < 2) {
            log_error("pi4: tracking requires at least 2 views");
            return false;
        }
        const int q = ((opts.query_frame % S) + S) % S;
        const int nch = trk_chunk_count();
        const size_t plane = (size_t)W * H;
        const size_t r2 = (size_t)2 * Npix;  // flow floats per frame
        const size_t rup = plane * 2;        // upsampled floats per frame
        auto slot_of = [&](int frame) { return (frame - q + S) % S; };
        // host-side working buffers: per-iteration flow (for the warp-index
        // build) and the final upsampled fields; the intermediate state lives
        // in the persistent device tensors t1_*
        trk_flow.assign(r2 * S, 0.0f);
        std::vector<float> uf(rup * S), ui(rup * S);

        // slot-ordered images for query_frame != 0 (g_trk_rot copies
        // in_images into t1_img once per run)
        if (q != 0) {
            if (!g_trk_rot) return false;
            if (!be.compute(g_trk_rot, "pi4 tracker image rot")) return false;
        }
        // slot-ordered motion tokens: frame (s + q) % S at slot s
        const float* mtok_src =
                motion_dev ? motion_dev : out.motion_tokens.data();
        if (q != 0) {
            trk_mtok_rot.resize((size_t)C * P * S);
            for (int s = 0; s < S; s++) {
                const int f = (s + q) % S;
                std::memcpy(trk_mtok_rot.data() + (size_t)s * C * P,
                            mtok_src + (size_t)f * C * P,
                            (size_t)C * P * sizeof(float));
            }
            mtok_src = trk_mtok_rot.data();
        }

        auto trk_now = []() { return std::chrono::steady_clock::now(); };
        auto trk_ms = [](std::chrono::steady_clock::time_point a,
                         std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        double tm_t0 = 0, tm_h0 = 0, tm_fw = 0, tm_tb = 0, tm_dec = 0,
               tm_host = 0, tm_tap = 0;
        // T0: static features per frame chunk, written into t1_feat by the
        // graph's output copy
        for (int c = 0; c < nch; c++) {
            const int s0 = trk_chunk_start(c), v = trk_chunk_variant(c);
            const int Sc = trk_chunk_frames(v);
            TrkStage& st = st_t0[v];
            trk_bind_views(st, s0);
            ggml_backend_tensor_set(st.in[0], mtok_src + (size_t)s0 * C * P, 0,
                                    (size_t)C * P * Sc * sizeof(float));
            auto _a = trk_now();
            if (!trk_stage_run(st, "T0")) return false;
            tm_t0 += trk_ms(_a, trk_now());
            trk_stage_release(st);
        }
        // hidden0 per chunk (official 8-frame hidden_conv schedule)
        for (int c = 0; c < nch; c++) {
            const int s0 = trk_chunk_start(c), v = trk_chunk_variant(c);
            TrkStage& st = st_h0[v];
            trk_bind_views(st, s0);
            auto _a = trk_now();
            if (!trk_stage_run(st, "H0")) return false;
            tm_h0 += trk_ms(_a, trk_now());
            trk_stage_release(st);
        }

        for (int it = 0; it < 5; it++) {
            // current flow to host for the warp-index build; the warp indices
            // / weights go back up as one contiguous upload per corner
            auto _h0 = trk_now();
            ggml_backend_tensor_get(t1_flow, trk_flow.data(), 0,
                                    trk_flow.size() * sizeof(float));
            fill_warp_indices();
            for (int i = 0; i < 4; i++) {
                ggml_backend_tensor_set(t1_widx[i], widx[i].data(), 0,
                                        (size_t)Ntot * sizeof(int32_t));
                ggml_backend_tensor_set(t1_wwgt[i], wwgt[i].data(), 0,
                                        (size_t)Ntot * sizeof(float));
            }
            tm_host += trk_ms(_h0, trk_now());
            for (int k = 0; k < 6; k++) {
                // spatial block pair 2k / 2k+1 per frame chunk -> t1_tok[0]
                for (int c = 0; c < nch; c++) {
                    const int s0 = trk_chunk_start(c), v = trk_chunk_variant(c);
                    TrkStage& st = st_fw[k][v];
                    trk_bind_views(st, s0);
                    auto _a = trk_now();
                    if (!trk_stage_run(st, "FW")) return false;
                    tm_fw += trk_ms(_a, trk_now());
                    trk_stage_release(st);
                }
                // cross-view block over the full token stream: t1_tok[0] ->
                // t1_tok[1] (the patch-chunk output copies land in the
                // frame-major destination views inside the graph)
                TrkStage& tb = st_tb[k];
                auto _b = trk_now();
                if (!trk_stage_run(tb, "TB")) return false;
                tm_tb += trk_ms(_b, trk_now());
                trk_stage_release(tb);
                if (k == 2 || k == 5) {
                    // official tap after block 5 -> taps[1], block 11 ->
                    // taps[3] (taps[0]/[2] are copied inside FW1/FW4)
                    auto _t = trk_now();
                    if (!be.compute(g_trk_tap[k == 2 ? 0 : 1],
                                    "pi4 tracker tap"))
                        return false;
                    tm_tap += trk_ms(_t, trk_now());
                }
            }
            // decode per frame chunk: hidden/flow copy back into the
            // persistent slots inside the graph; the upsampled fields are only
            // read on the last iteration
            const bool final_dec = (it == 4);
            for (int c = 0; c < nch; c++) {
                const int s0 = trk_chunk_start(c), v = trk_chunk_variant(c);
                const int Sc = trk_chunk_frames(v);
                TrkStage& st = final_dec ? st_dec[v] : st_dec_mid[v];
                trk_bind_views(st, s0);
                auto _d = trk_now();
                if (!trk_stage_run(st, "DEC")) return false;
                tm_dec += trk_ms(_d, trk_now());
                if (it == 4) {
                    ggml_backend_tensor_get(st.out[2],
                                            uf.data() + (size_t)s0 * rup, 0,
                                            (size_t)Sc * rup * sizeof(float));
                    ggml_backend_tensor_get(st.out[3],
                                            ui.data() + (size_t)s0 * rup, 0,
                                            (size_t)Sc * rup * sizeof(float));
                }
                trk_stage_release(st);
            }
        }
        // official assembly: up_flow -= up_flow[rotated frame0] (slot 0 = query
        // frame), += coordinate grid; the result is restored to frame order
        // through slot(frame) = (frame - q + S) % S.
        out.tracks.resize((size_t)S * plane * 2);
        out.visibility.resize((size_t)S * plane);
        out.track_conf.resize((size_t)S * plane);
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int sh = 0; sh < S * H; sh++) {
            const int s = sh / H, y = sh % H;
            const int src = (s - q + S) % S;  // = slot_of(frame s)
            const size_t base = (size_t)src * 2 * plane;
            const size_t qbase = 0;  // slot of the query frame
            for (int x = 0; x < W; x++) {
                const size_t p = (size_t)y * W + x;
                for (int c = 0; c < 2; c++)
                    out.tracks[((size_t)s * plane + p) * 2 + c] =
                            uf[base + c * plane + p] -
                            uf[qbase + c * plane + p] + (float)(c == 0 ? x : y);
                // official return order: information[:, :, 0] = visibility,
                // information[:, :, 1] = track_confidence
                out.visibility[(size_t)s * plane + p] =
                        1.0f / (1.0f + std::exp(-ui[base + p]));
                out.track_conf[(size_t)s * plane + p] =
                        1.0f / (1.0f + std::exp(-ui[base + plane + p]));
            }
        }
        log_info(
                "pi4 tracker: T0=%.1f H0=%.1f FW=%.1f TB=%.1f DEC=%.1f "
                "host=%.1f tap=%.1f ms",
                tm_t0, tm_h0, tm_fw, tm_tb, tm_dec, tm_host, tm_tap);
        return true;
    }

    // ---- motion mask ----
    // Static index tables for the Hiera window partition/unpartition and the
    // bicubic-interpolated pos_embed. The encoder input is ALWAYS 1024x1024
    // (official resize), so every grid/window shape is fixed.
    void build_mm_static_tables() {
        auto part = [&](int Hg, int win, std::vector<int32_t>& o) {
            // floor-mod pad: C++ `-Hg % win` keeps the sign
            const int pH = Hg + (win - Hg % win) % win, nw = pH / win;
            o.resize((size_t)nw * nw * win * win);
            for (int wy = 0; wy < nw; wy++)
                for (int wx = 0; wx < nw; wx++)
                    for (int iy = 0; iy < win; iy++)
                        for (int ix = 0; ix < win; ix++) {
                            const int y = wy * win + iy, x = wx * win + ix;
                            o[((size_t)(wy * nw + wx) * win + iy) * win + ix] =
                                    (y < Hg && x < Hg) ? y * Hg + x : Hg * Hg;
                        }
        };
        auto unpart = [&](int Ho, int win, std::vector<int32_t>& o) {
            const int pH = Ho + (win - Ho % win) % win, nw = pH / win;
            o.resize((size_t)Ho * Ho);
            for (int y = 0; y < Ho; y++)
                for (int x = 0; x < Ho; x++)
                    o[(size_t)y * Ho + x] =
                            ((y / win) * nw + x / win) * win * win +
                            (y % win) * win + (x % win);
        };
        part(256, 8, mm_pidx[0]);    // blocks 0,1
        part(128, 4, mm_pidx[1]);    // blocks 2,3
        part(64, 14, mm_pidx[2]);    // blocks 4..14 (pad 70)
        part(32, 7, mm_pidx[3]);     // block 15 (pad 35)
        unpart(256, 8, mm_uidx[0]);  // block 0
        unpart(128, 4, mm_uidx[1]);  // block 1 (ds, win'=4) + block 2
        unpart(64, 2, mm_uidx[2]);   // block 3 (ds, win'=2)
        unpart(64, 14, mm_uidx[3]);  // blocks 4..13 (crop 70->64)
        unpart(32, 7, mm_uidx[4]);   // block 14 (ds, win'=7) + block 15
        // pos_embed: bicubic 7x7 -> 256x256 (align_corners=False, Keys
        // A=-0.75, border-clamped) + pos_embed_window tiled every 8 pixels.
        // Stored in the spatial conv layout {256,256,96,1}.
        const HostTensor& pe = m->tensors.at("mmask.encoder.pos_embed");
        const HostTensor& pw = m->tensors.at("mmask.encoder.pos_embed_window");
        auto rd = [&](const HostTensor& t, size_t i) {
            if (t.type == GGML_TYPE_F32) {
                float v;
                std::memcpy(&v, t.data.data() + i * 4, 4);
                return v;
            }
            ggml_fp16_t h;
            std::memcpy(&h, t.data.data() + i * 2, 2);
            return ggml_fp16_to_fp32(h);
        };
        mm_pos_rows.resize((size_t)256 * 256 * 96);
        for (int y = 0; y < 256; y++) {
            const float sy = (y + 0.5f) * 7.0f / 256.0f - 0.5f;
            const int y0 = (int)std::floor(sy);
            float wy[4];
            int yi[4];
            for (int j = -1; j <= 2; j++) {
                wy[j + 1] = cubic_w_nonaa(sy - (y0 + j));
                yi[j + 1] = std::min(6, std::max(0, y0 + j));
            }
            for (int x = 0; x < 256; x++) {
                const float sx = (x + 0.5f) * 7.0f / 256.0f - 0.5f;
                const int x0 = (int)std::floor(sx);
                float wx[4];
                int xi[4];
                for (int i = -1; i <= 2; i++) {
                    wx[i + 1] = cubic_w_nonaa(sx - (x0 + i));
                    xi[i + 1] = std::min(6, std::max(0, x0 + i));
                }
                for (int c = 0; c < 96; c++) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; j++)
                        for (int i = 0; i < 4; i++)
                            v += wy[j] * wx[i] *
                                 rd(pe, (size_t)c * 49 + yi[j] * 7 + xi[i]);
                    v += rd(pw, (size_t)c * 64 + (y % 8) * 8 + (x % 8));
                    mm_pos_rows[(size_t)x + 256 * (y + 256 * c)] = v;
                }
            }
        }
    }

    // Metal F16 2x2 max pool directly on the channel-fastest token layout
    // {C, W*W, B} -> {C, (W/2)*(W/2), B}; square grids only (all Hiera
    // downsample shortcuts and window query pools are square).
    ggml_tensor* maxpool2_token_f16(ggml_context* ctx, ggml_tensor* x) const {
        if (!rope_metal_f16() || x->type != GGML_TYPE_F16 ||
            !ggml_is_contiguous(x) || x->ne[3] != 1 || x->ne[1] < 4 ||
            (x->ne[1] % 4) != 0) {
            return nullptr;
        }
        const int64_t w = (int64_t)std::llround(std::sqrt((double)x->ne[1]));
        if (w * w != x->ne[1] || (w & 1) != 0) return nullptr;
        ggml_tensor* args[1] = {x};
        ggml_tensor* r = ggml_custom_4d(ctx, GGML_TYPE_F16, x->ne[0],
                                        x->ne[1] / 4, x->ne[2], 1, args, 1,
                                        nullptr, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(r, "acv_maxpool2_token_f16");
        if (ggml_backend_supports_op(be.handle, r)) return r;
        return nullptr;
    }
    // {W,H,C,B} spatial -> {C, W*H, B} channel-fastest token layout.
    ggml_tensor* mm_spatial_to_token(ggml_context* ctx,
                                     ggml_tensor* x,
                                     int C,
                                     int W,
                                     int H,
                                     int B) const {
        ggml_tensor* t = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        return ggml_reshape_3d(ctx, t, C, (int64_t)W * H, B);
    }
    ggml_tensor* mm_token_to_spatial(ggml_context* ctx,
                                     ggml_tensor* x,
                                     int C,
                                     int W,
                                     int H,
                                     int B) const {
        ggml_tensor* r = ggml_reshape_4d(ctx, x, C, W, H, B);
        return ggml_cont(ctx, ggml_permute(ctx, r, 2, 0, 1, 3));
    }
    // One Hiera block on channel-fastest tokens xt {dim, Wb*Hb, B} (square
    // grids only). Window attention runs with the window count as the
    // flash-attn batch axis; downsample blocks max-pool the QUERY 2x2 per
    // window (K/V stay full-window) and the shortcut is pool(proj(norm1(x))).
    // The block returns token layout so consecutive blocks never round-trip
    // through {W,H,C,B} copies; only the pool path and FPN taps transpose.
    // eps=1e-6.
    ggml_tensor* hiera_block(ggml_context* ctx,
                             ggml_tensor* xt,
                             int idx,
                             int dim,
                             int odim,
                             int nheads,
                             int win,
                             bool ds,
                             ggml_tensor* pidx,
                             ggml_tensor* uidx,
                             int Ho,
                             int Wb,
                             int Hb) {
        const int B = (int)xt->ne[2];
        const std::string p = "mmask.encoder.blocks." + std::to_string(idx);
        const bool h16 = mmask16();
        auto ln4 = [&](ggml_tensor* a, const std::string& nm) {
            return h16 ? ln16(ctx, a, w((nm + ".weight").c_str()),
                              w((nm + ".bias").c_str()), 1e-6f)
                       : ln(ctx, a, w((nm + ".weight").c_str()),
                            w((nm + ".bias").c_str()), 1e-6f);
        };
        auto lin4 = [&](ggml_tensor* a, const std::string& nm) {
            return h16 ? lin16(ctx, a, w((nm + ".weight").c_str()),
                               w((nm + ".bias").c_str()))
                       : lin(ctx, a, w((nm + ".weight").c_str()),
                             w((nm + ".bias").c_str()));
        };
        auto pool4 = [&](ggml_tensor* a) {
            if (!h16)
                return ggml_pool_2d(ctx, a, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
            ggml_tensor* f = ggml_cast(ctx, a, GGML_TYPE_F32);
            f = ggml_pool_2d(ctx, f, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
            return ggml_cast(ctx, f, GGML_TYPE_F16);
        };
        ggml_tensor* h = ln4(xt, p + ".norm1");
        ggml_tensor* sc = xt;
        if (ds) {
            ggml_tensor* pr = lin4(h, p + ".proj");
            ggml_tensor* pf = maxpool2_token_f16(ctx, pr);
            if (pf) {
                sc = pf;
            } else {
                pr = mm_token_to_spatial(ctx, pr, odim, Wb, Hb, B);
                pr = pool4(pr);
                sc = mm_spatial_to_token(ctx, pr, odim, Wb / 2, Hb / 2, B);
            }
        }
        ggml_tensor* part;
        int T, nwin;
        if (win) {
            T = win * win;
            nwin = (int)(pidx->ne[0] / T);
            ggml_tensor* aug = ggml_concat(ctx, h, mm_zero_for(dim),
                                           1);  // {dim, Hb*Wb+1, B}
            // get_rows returns {dim, T*nwin, B, 1}: fold the window and
            // frame-batch axes into one attention batch
            ggml_tensor* pg =
                    h16 ? ggml_get_rows_typed(ctx, aug, pidx, GGML_TYPE_F16)
                        : ggml_get_rows(ctx, aug, pidx);
            part = ggml_reshape_3d(ctx, pg, dim, T, nwin * B);
        } else {
            T = Hb * Wb;
            nwin = 1;
            part = h;  // {dim, T, B}
        }
        const int ng = nwin * B;
        const int dh = odim / nheads;
        auto qkv = [&](const char* nm) {
            return lin4(part, p + ".attn." + nm);
        };
        ggml_tensor *q = qkv("q"), *k = qkv("k"), *v = qkv("v");
        int Tq = T;
        if (ds) {
            Tq = (win / 2) * (win / 2);
            ggml_tensor* qf = maxpool2_token_f16(ctx, q);
            if (qf) {
                q = qf;
            } else {
                // q {odim,T,ng} is channel-fastest; pool needs spatial layout
                q = ggml_reshape_4d(ctx, q, odim, win, win, ng);
                q = ggml_cont(ctx, ggml_permute(ctx, q, 2, 0, 1, 3));
                q = pool4(q);
                q = ggml_reshape_3d(ctx, q, Tq, odim, ng);
                q = ggml_cont(
                        ctx, ggml_permute(ctx, q, 1, 0, 2, 3));  // {odim,Tq,ng}
            }
        }
        auto heads4 = [&](ggml_tensor* t, int Tt) {
            t = ggml_reshape_4d(ctx, t, dh, nheads, Tt, ng);
            ggml_tensor* p = ggml_permute(ctx, t, 0, 2, 1, 3);
            // the Metal steel kernel reads the permuted view directly whenever
            // the query block takes the blk/steel path (Tq >= 20; smaller
            // queries use the vec kernel and keep the contiguous operands)
            if (fa_strided(dh) && Tq >= 20) {
                return p;
            }
            return ggml_cont(ctx, p);
        };
        ggml_tensor* o =
                flash_attn(ctx, heads4(q, Tq), heads4(k, T), heads4(v, T),
                           1.0f / std::sqrt((float)dh), f32_attn());
        // FA result is {dh, Tq, nh, ng} - the head merge is a plain reshape
        o = ggml_reshape_3d(ctx, o, odim, Tq, ng);
        if (h16) o = ggml_cast(ctx, o, GGML_TYPE_F16);
        o = lin4(o, p + ".attn.proj");
        ggml_tensor* y;
        if (win) {
            ggml_tensor* of = ggml_reshape_3d(ctx, o, odim, Tq * nwin, B);
            ggml_tensor* g =
                    h16 ? ggml_get_rows_typed(ctx, of, uidx, GGML_TYPE_F16)
                        : ggml_get_rows(ctx, of, uidx);
            y = ggml_reshape_3d(ctx, g, odim, (int64_t)Ho * Ho, B);
        } else {
            y = o;
        }
        y = ggml_add(ctx, sc, y);
        ggml_tensor* f = ln4(y, p + ".norm2");
        f = lin4(f, p + ".mlp.layers.0");
        f = ggml_gelu(ctx, f);
        f = lin4(f, p + ".mlp.layers.1");
        return ggml_add(ctx, y, f);
    }

    ggml_tensor* mm_zero_for(int dim) const {
        static const int kDims[4] = {96, 192, 384, 768};
        for (int i = 0; i < 4; i++)
            if (kDims[i] == dim) return mm_zero_d[i];
        return mm_zero_d[3];
    }
    bool build_graph_mm() {
        mm_batch = S > 8 ? 8 : 1;
        const bool mm16 = mmask16();
        mmictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!mmictx) return false;
        mm_img =
                ggml_new_tensor_4d(mmictx, mm16 ? GGML_TYPE_F16 : GGML_TYPE_F32,
                                   1024, 1024, 3, mm_batch);
        mm_mtok = ggml_new_tensor_3d(mmictx, GGML_TYPE_F32, C, P, mm_batch);
        mm_pos = ggml_new_tensor_4d(mmictx, GGML_TYPE_F32, 256, 256, 96, 1);
        // sentinel zero rows cover the widest block dim (768 at stage 3)
        {
            static const int kDims[4] = {96, 192, 384, 768};
            for (int i = 0; i < 4; i++) {
                mm_zero_d[i] = ggml_new_tensor_3d(
                        mmictx, mm16 ? GGML_TYPE_F16 : GGML_TYPE_F32, kDims[i],
                        1, mm_batch);
                ggml_set_input(mm_zero_d[i]);
            }
        }
        ggml_tensor* ptab[4] = {mm_pa, mm_pb, mm_pc, mm_pd};
        ggml_tensor* utab[5] = {mm_ua0, mm_ua, mm_ub, mm_uc, mm_ud};
        auto mkidx = [&](const std::vector<int32_t>& v) {
            ggml_tensor* t =
                    mm_batch > 1
                            ? ggml_new_tensor_2d(mmictx, GGML_TYPE_I32,
                                                 (int64_t)v.size(), mm_batch)
                            : ggml_new_tensor_1d(mmictx, GGML_TYPE_I32,
                                                 v.size());
            ggml_set_input(t);
            return t;
        };
        for (int i = 0; i < 4; i++) ptab[i] = mkidx(mm_pidx[i]);
        for (int i = 0; i < 5; i++) utab[i] = mkidx(mm_uidx[i]);
        mm_pa = ptab[0];
        mm_pb = ptab[1];
        mm_pc = ptab[2];
        mm_pd = ptab[3];
        mm_ua0 = utab[0];
        mm_ua = utab[1];
        mm_ub = utab[2];
        mm_uc = utab[3];
        mm_ud = utab[4];
        ggml_set_input(mm_img);
        ggml_set_input(mm_mtok);
        ggml_set_input(mm_pos);

        mmctx = ggml_init({ggml_tensor_overhead() * 2048, nullptr, true});
        if (!mmctx) return false;
        ggml_context* ctx = mmctx;
        // patch embed conv7 s4 p3 + static pos (bicubic + window tile)
        ggml_tensor* x;
        if (mm16) {
            ggml_tensor* img16 = mm_img;
            x = conv_p16(ctx, w16(ctx, w("mmask.encoder.patch_embed.weight")),
                         img16, 4, 4, 3, 3, 1, 1,
                         w16(ctx, w("mmask.encoder.patch_embed.bias")));
            x = ggml_add(ctx, x, ggml_cast(ctx, mm_pos, GGML_TYPE_F16));
        } else {
            x = pconv(ctx, w("mmask.encoder.patch_embed.weight"), mm_img, 4, 4,
                      3, 3, 1, 1);
            x = ggml_add(ctx, x,
                         bias4(ctx, w("mmask.encoder.patch_embed.bias"), 96));
            x = ggml_add(ctx, x, mm_pos);  // {256,256,96,mm_batch}
        }
        // 16 Hiera blocks; window = (8,4,14,7)[stage] picked BEFORE the stage
        // increment. Globals at 7/10/13; downsamples at 1/3/14. The block loop
        // runs in channel-fastest token layout; only the FPN taps transpose
        // back to the spatial {W,H,C,B} conv layout.
        ggml_tensor* pyr[4] = {};
        int dim = 96, nheads = 1, Hg = 256;
        ggml_tensor* xt = mm_spatial_to_token(ctx, x, dim, Hg, Hg, mm_batch);
        for (int i = 0; i < 16; i++) {
            int win = i <= 1 ? 8 : i <= 3 ? 4 : i <= 14 ? 14 : 7;
            if (i == 7 || i == 10 || i == 13) win = 0;
            const bool ds = i == 1 || i == 3 || i == 14;
            const int odim = ds ? dim * 2 : dim;
            if (ds) nheads *= 2;
            ggml_tensor* pidx = i <= 1    ? mm_pa
                                : i <= 3  ? mm_pb
                                : i <= 14 ? mm_pc
                                          : mm_pd;
            ggml_tensor* uidx = i == 0               ? mm_ua0
                                : (i == 1 || i == 2) ? mm_ua
                                : i == 3             ? mm_ub
                                : i <= 13            ? mm_uc
                                                     : mm_ud;
            const int Ho = ds ? Hg / 2 : Hg;
            xt = hiera_block(ctx, xt, i, dim, odim, nheads, win, ds, pidx, uidx,
                             Ho, Hg, Hg);
            if (i == 0)
                pyr[0] = mm_token_to_spatial(ctx, xt, odim, Ho, Ho,
                                             mm_batch);  // {256,256,96}
            if (i == 2)
                pyr[1] = mm_token_to_spatial(ctx, xt, odim, Ho, Ho,
                                             mm_batch);  // {128,128,192}
            if (i == 13)
                pyr[2] = mm_token_to_spatial(ctx, xt, odim, Ho, Ho,
                                             mm_batch);  // {64,64,384}
            if (i == 15)
                pyr[3] = mm_token_to_spatial(ctx, xt, odim, Ho, Ho,
                                             mm_batch);  // {32,32,768}
            dim = odim;
            Hg = Ho;
        }
        // FPN: lateral 1x1 to 256ch; official merges top-down ONLY at index 2
        ggml_tensor* fpn[4] = {};
        ggml_tensor* prev = nullptr;
        for (int i = 3; i >= 0; i--) {
            const std::string lp = "mmask.encoder.fpn." + std::to_string(3 - i);
            ggml_tensor* lat = mm16 ? conv1x1_p16(ctx, pyr[i], lp)
                                    : conv1x1_p(ctx, pyr[i], lp);
            if (prev && i == 2) {
                if (mm16) {
                    ggml_tensor* pf = ggml_cast(ctx, prev, GGML_TYPE_F32);
                    pf = ggml_interpolate(ctx, pf, lat->ne[0], lat->ne[1],
                                          lat->ne[2], mm_batch,
                                          GGML_SCALE_MODE_NEAREST);
                    prev = ggml_cast(ctx, pf, GGML_TYPE_F16);
                } else {
                    prev = ggml_interpolate(ctx, prev, lat->ne[0], lat->ne[1],
                                            lat->ne[2], mm_batch,
                                            GGML_SCALE_MODE_NEAREST);
                }
                lat = ggml_add(ctx, lat, prev);
            }
            fpn[i] = lat;
            prev = lat;
        }
        ggml_tensor* fine = fpn[0];    // {256,256,256,B}
        ggml_tensor* middle = fpn[1];  // {128,128,256,B}
        ggml_tensor* coarse = fpn[2];  // {64,64,256,B}
        // motion projection: LN(1024, eps 1e-5) + Linear -> 256, token grid
        // {Wp,Hp} bilinear-upsampled to the coarse FPN size
        ggml_tensor* mt;
        if (mm16) {
            mt = ln16(ctx, ggml_cast(ctx, mm_mtok, GGML_TYPE_F16),
                      w("mmask.motion_projection.0.weight"),
                      w("mmask.motion_projection.0.bias"), 1e-5f);
            mt = lin16(ctx, mt, w("mmask.motion_projection.1.weight"),
                       w("mmask.motion_projection.1.bias"));
        } else {
            mt = ln(ctx, mm_mtok, w("mmask.motion_projection.0.weight"),
                    w("mmask.motion_projection.0.bias"), 1e-5f);
            mt = lin(ctx, mt, w("mmask.motion_projection.1.weight"),
                     w("mmask.motion_projection.1.bias"));
        }
        mt = ggml_reshape_4d(ctx, mt, 256, Wp, Hp, mm_batch);
        mt = ggml_cont(ctx, ggml_permute(ctx, mt, 2, 0, 1, 3));
        if (mm16) {
            ggml_tensor* mf = ggml_cast(ctx, mt, GGML_TYPE_F32);
            mf = ggml_interpolate(ctx, mf, coarse->ne[0], coarse->ne[1], 256,
                                  mm_batch, GGML_SCALE_MODE_BILINEAR);
            mt = ggml_cast(ctx, mf, GGML_TYPE_F16);
        } else {
            mt = ggml_interpolate(ctx, mt, coarse->ne[0], coarse->ne[1], 256,
                                  mm_batch, GGML_SCALE_MODE_BILINEAR);
        }
        ggml_tensor* feat =
                mm16 ? conv1x1_p16(ctx, ggml_concat(ctx, mt, coarse, 2),
                                   "mmask.fusion")
                     : conv1x1_p(ctx, ggml_concat(ctx, mt, coarse, 2),
                                 "mmask.fusion");
        // residual: GN(32,256,eps 1e-5)+affine -> GELU -> conv3x3, twice, +x
        auto gnc = [&](ggml_tensor* a, const char* gn, const char* cv) {
            a = ggml_group_norm(ctx, a, 32, 1e-5f);
            ggml_tensor* gw = w((std::string(gn) + ".weight").c_str());
            ggml_tensor* gb = w((std::string(gn) + ".bias").c_str());
            if (mm16) {
                gw = w16(ctx, gw);
                gb = w16(ctx, gb);
            }
            a = ggml_mul(ctx, a, ggml_reshape_4d(ctx, gw, 1, 1, 256, 1));
            a = ggml_add(ctx, a, bias4(ctx, gb, 256));
            a = ggml_gelu(ctx, a);
            if (mm16) {
                return conv_p16(
                        ctx, w16(ctx, w((std::string(cv) + ".weight").c_str())),
                        a, 1, 1, 1, 1, 1, 1,
                        w16(ctx, w((std::string(cv) + ".bias").c_str())));
            }
            a = pconv(ctx, w((std::string(cv) + ".weight").c_str()), a, 1, 1, 1,
                      1, 1, 1);
            return ggml_add(
                    ctx, a,
                    bias4(ctx, w((std::string(cv) + ".bias").c_str()), 256));
        };
        auto ct_p = [&](ggml_tensor* wt, ggml_tensor* a, int stride) {
            if (!mm16) return parity_conv_transpose_2d_p0(ctx, wt, a, stride);
            if (ggml_tensor* fast = conv_transpose2d_f16(ctx, wt, a, stride)) {
                return fast;
            }
            ggml_tensor* f = ggml_cast(ctx, a, GGML_TYPE_F32);
            f = parity_conv_transpose_2d_p0(ctx, wt, f, stride);
            return ggml_cast(ctx, f, GGML_TYPE_F16);
        };
        auto bias_p = [&](const char* nm, int ch) {
            ggml_tensor* b = w(nm);
            if (mm16) b = w16(ctx, b);
            return bias4(ctx, b, ch);
        };
        auto c1_p = [&](ggml_tensor* a, const char* nm) {
            return mm16 ? conv1x1_p16(ctx, a, nm) : conv1x1_p(ctx, a, nm);
        };
        ggml_tensor* r = gnc(feat, "mmask.residual.0", "mmask.residual.2");
        r = gnc(r, "mmask.residual.3", "mmask.residual.5");
        feat = ggml_add(ctx, feat, r);
        // upscaling (official order): skip add BEFORE the norm/activation
        feat = ggml_add(ctx,
                        ct_p(w("mmask.output_upscaling.0.weight"), feat, 2),
                        bias_p("mmask.output_upscaling.0.bias", 64));
        ggml_tensor* s1 = c1_p(middle, "mmask.conv_s1");
        feat = ggml_add(ctx, feat, s1);
        const int64_t u1 = feat->ne[0];
        feat = ggml_reshape_3d(
                ctx, ggml_cont(ctx, ggml_permute(ctx, feat, 1, 2, 0, 3)), 64,
                u1 * u1, mm_batch);
        feat = mm16 ? ln16(ctx, feat, w("mmask.output_upscaling.1.weight"),
                           w("mmask.output_upscaling.1.bias"), 1e-6f)
                    : ln(ctx, feat, w("mmask.output_upscaling.1.weight"),
                         w("mmask.output_upscaling.1.bias"), 1e-6f);
        feat = ggml_reshape_4d(ctx, feat, 64, u1, u1, mm_batch);
        feat = ggml_cont(ctx, ggml_permute(ctx, feat, 2, 0, 1, 3));
        feat = ggml_gelu(ctx, feat);
        feat = ggml_add(ctx,
                        ct_p(w("mmask.output_upscaling.3.weight"), feat, 2),
                        bias_p("mmask.output_upscaling.3.bias", 32));
        ggml_tensor* s0 = c1_p(fine, "mmask.conv_s0");
        feat = ggml_add(ctx, feat, s0);
        feat = ggml_gelu(ctx, feat);
        ggml_tensor* logits = c1_p(feat, "mmask.output");  // {256,256,1,B}
        if (mm16) logits = ggml_cast(ctx, logits, GGML_TYPE_F32);
        // official: bilinear align_corners=False to the ORIGINAL (H,W)
        mm_out = ggml_interpolate(ctx, logits, W, H, 1, mm_batch,
                                  GGML_SCALE_MODE_BILINEAR);
        ggml_set_output(mm_out);
        graph_mm = ggml_new_graph_custom(ctx, 2048, false);
        ggml_build_forward_expand(graph_mm, mm_out);
        tag_f32_no_tf32(graph_mm);
        mmibuf = ggml_backend_alloc_ctx_tensors(mmictx, be.handle);
        if (!mmibuf) return false;
        {
            for (int i = 0; i < 4; i++)
                ggml_backend_tensor_memset(mm_zero_d[i], 0, 0,
                                           ggml_nbytes(mm_zero_d[i]));
            ggml_backend_tensor_set(mm_pos, mm_pos_rows.data(), 0,
                                    mm_pos_rows.size() * 4);
            auto upidx = [&](ggml_tensor* t, const std::vector<int32_t>& v) {
                if (mm_batch == 1) {
                    ggml_backend_tensor_set(t, v.data(), 0,
                                            v.size() * sizeof(int32_t));
                    return;
                }
                std::vector<int32_t> rep;
                rep.reserve(v.size() * mm_batch);
                for (int b = 0; b < mm_batch; b++)
                    rep.insert(rep.end(), v.begin(), v.end());
                ggml_backend_tensor_set(t, rep.data(), 0,
                                        rep.size() * sizeof(int32_t));
            };
            for (int i = 0; i < 4; i++) upidx(ptab[i], mm_pidx[i]);
            for (int i = 0; i < 5; i++) upidx(utab[i], mm_uidx[i]);
        }
        size_t plan_mm = 0;
        if (graph_fits_main_arena(graph_mm, &plan_mm)) {
            if (!ggml_gallocr_reserve(galloc, graph_mm) ||
                !ggml_gallocr_alloc_graph(galloc, graph_mm)) {
                log_error("pi4: motion-mask graph allocation failed");
                return false;
            }
            log_info(
                    "pi4: motion-mask graph shares the main graph arena "
                    "(%zu MiB <= %zu MiB)",
                    plan_mm >> 20,
                    ggml_gallocr_get_buffer_size(galloc, 0) >> 20);
        } else {
            mmalloc = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(be.handle));
            if (!ggml_gallocr_alloc_graph(mmalloc, graph_mm)) {
                log_error("pi4: motion-mask graph allocation failed");
                return false;
            }
        }
        log_info("pi4: motion-mask graph built (%d nodes)",
                 ggml_graph_n_nodes(graph_mm));
        return true;
    }

    // Per-frame driver: host bilinear resize to 1024 (upsample only),
    // upload, compute, read the logits and sigmoid into the prediction
    // contract; then the official lift_tracks as host post-processing
    // (bilinear-sample the METRIC world points at the track coords; NaN
    // outside the frame).
    bool run_mmask(const float* imgs,
                   VGGTOutputs& out,
                   const float* motion_dev = nullptr) {
        if (H > 1024 || W > 1024) {
            log_error(
                    "pi4: motion mask needs H,W <= 1024 (antialias downsample "
                    "not ported); got %dx%d",
                    W, H);
            return false;
        }
        const int R = 1024;
        const float mean[3] = {m->meta.img_mean[0], m->meta.img_mean[1],
                               m->meta.img_mean[2]};
        const float dev[3] = {m->meta.img_std[0], m->meta.img_std[1],
                              m->meta.img_std[2]};
        const int mb = mm_batch;
        const int nmc = (S + mb - 1) / mb;
        const bool img_f16 = mm_img && mm_img->type == GGML_TYPE_F16;
        std::vector<float> rgb;
        std::vector<ggml_fp16_t> rgb16;
        if (img_f16)
            rgb16.resize((size_t)R * R * 3 * mb);
        else
            rgb.resize((size_t)R * R * 3 * mb);
        std::vector<float> mtok_b((size_t)C * P * mb);
        std::vector<float> logits((size_t)W * H * mb);
        out.dynamic_mask.resize((size_t)S * H * W);
        const auto mm_now = []() { return std::chrono::steady_clock::now(); };
        double mm_prep = 0, mm_comp = 0, mm_read = 0;
        // hoisted bilinear coordinate tables (same float arithmetic as the
        // inline form) and one-time source clamp per channel
        std::vector<int> tx0(R), tx1(R), ty0(R), ty1(R);
        std::vector<float> tfx(R), tfy(R);
        for (int i = 0; i < R; i++) {
            const float sx = (i + 0.5f) * W / R - 0.5f;
            int x0 = (int)std::floor(sx);
            tfx[i] = sx - x0;
            x0 = std::min(W - 1, std::max(0, x0));
            tx0[i] = x0;
            tx1[i] = std::min(W - 1, x0 + 1);
            const float sy = (i + 0.5f) * H / R - 0.5f;
            int y0 = (int)std::floor(sy);
            tfy[i] = sy - y0;
            y0 = std::min(H - 1, std::max(0, y0));
            ty0[i] = y0;
            ty1[i] = std::min(H - 1, y0 + 1);
        }
        for (int mc = 0; mc < nmc; mc++) {
            const int s0 = mc * mb;
            const int nb = S - s0 < mb ? S - s0 : mb;
            const auto mmp0 = mm_now();
            // imgs {W,H,3,S}: flat = x + W*(y + H*(c + 3*s)); official clamps
            // the un-normalized rgb to [0,1] before the resize. Batch layout
            // of mm_img {R,R,3,mb}: flat = x + R*(y + R*(c + 3*j)).
            CV_OMP_PARALLEL_FOR(schedule(static))
            for (int ci = 0; ci < 3 * mb; ci++) {
                const int j = ci / 3, c = ci % 3;
                const int sj = s0 + (j < nb ? j : nb - 1);
                const float* src =
                        imgs + ((size_t)c * H * W + (size_t)sj * 3 * H * W);
                std::vector<float> clamped((size_t)H * W);
                for (int i = 0; i < H * W; i++)
                    clamped[i] = std::min(1.0f, std::max(0.0f, src[i]));
                const float* cs = clamped.data();
                const float mc0 = mean[c], dc0 = dev[c];
                if (img_f16) {
                    ggml_fp16_t* dst = rgb16.data() + (size_t)ci * R * R;
                    for (int y = 0; y < R; y++) {
                        const int y0 = ty0[y], y1 = ty1[y];
                        const float fy = tfy[y];
                        const float* r0 = cs + (size_t)y0 * W;
                        const float* r1 = cs + (size_t)y1 * W;
                        ggml_fp16_t* drow = dst + (size_t)R * y;
                        for (int x = 0; x < R; x++) {
                            const int x0 = tx0[x], x1 = tx1[x];
                            const float fx = tfx[x];
                            const float v =
                                    (1 - fy) *
                                            ((1 - fx) * r0[x0] + fx * r0[x1]) +
                                    fy * ((1 - fx) * r1[x0] + fx * r1[x1]);
                            drow[x] = acv_f32_to_f16_bits((v - mc0) / dc0);
                        }
                    }
                } else {
                    float* dst = rgb.data() + (size_t)ci * R * R;
                    for (int y = 0; y < R; y++) {
                        const int y0 = ty0[y], y1 = ty1[y];
                        const float fy = tfy[y];
                        const float* r0 = cs + (size_t)y0 * W;
                        const float* r1 = cs + (size_t)y1 * W;
                        float* drow = dst + (size_t)R * y;
                        for (int x = 0; x < R; x++) {
                            const int x0 = tx0[x], x1 = tx1[x];
                            const float fx = tfx[x];
                            const float v =
                                    (1 - fy) *
                                            ((1 - fx) * r0[x0] + fx * r0[x1]) +
                                    fy * ((1 - fx) * r1[x0] + fx * r1[x1]);
                            drow[x] = (v - mc0) / dc0;
                        }
                    }
                }
            }
            if (img_f16)
                ggml_backend_tensor_set(mm_img, rgb16.data(), 0,
                                        rgb16.size() * sizeof(ggml_fp16_t));
            else
                ggml_backend_tensor_set(mm_img, rgb.data(), 0, rgb.size() * 4);
            if (motion_dev) {
                ggml_backend_tensor_set(mm_mtok,
                                        motion_dev + (size_t)s0 * C * P, 0,
                                        (size_t)C * P * nb * sizeof(float));
                for (int j = nb; j < mb; j++) {
                    ggml_backend_tensor_set(
                            mm_mtok, motion_dev + (size_t)(s0 + nb - 1) * C * P,
                            (size_t)j * C * P * sizeof(float),
                            (size_t)C * P * sizeof(float));
                }
            } else {
                for (int j = 0; j < mb; j++) {
                    const int sj = s0 + (j < nb ? j : nb - 1);
                    std::memcpy(mtok_b.data() + (size_t)j * C * P,
                                out.motion_tokens.data() + (size_t)sj * C * P,
                                (size_t)C * P * sizeof(float));
                }
                ggml_backend_tensor_set(mm_mtok, mtok_b.data(), 0,
                                        mtok_b.size() * 4);
            }
            const auto mmc0 = mm_now();
            mm_prep += std::chrono::duration<double, std::milli>(mmc0 - mmp0)
                               .count();
            if (!be.compute(graph_mm, "pi4 motion mask")) return false;
            const auto mmr0 = mm_now();
            mm_comp += std::chrono::duration<double, std::milli>(mmr0 - mmc0)
                               .count();
            ggml_backend_tensor_get(mm_out, logits.data(), 0,
                                    (size_t)W * H * nb * 4);
            // OpenMP loop indices must be signed integral types (MSVC C3016).
            CV_OMP_PARALLEL_FOR(schedule(static))
            for (int i = 0; i < nb * W * H; i++) {
                const int j = i / (W * H);
                const int p = i - j * W * H;
                out.dynamic_mask[(size_t)(s0 + j) * H * W + (size_t)p] =
                        1.0f / (1.0f + std::exp(-logits[i]));
            }
            mm_read +=
                    std::chrono::duration<double, std::milli>(mm_now() - mmr0)
                            .count();
        }
        // lift_tracks: grid_sample(local_points, ...) unnormalizes to
        // src = tracks EXACTLY; world = the already-assembled metric
        // world_points (bilinear is linear).
        out.tracks_3d.assign((size_t)S * H * W * 3,
                             std::numeric_limits<float>::quiet_NaN());
        const size_t plane = (size_t)H * W;
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int sy2 = 0; sy2 < S * H; sy2++) {
            const int s = sy2 / H, y = sy2 % H;
            const float* wp = out.world_points.data() + (size_t)s * plane * 3;
            for (int x = 0; x < W; x++) {
                const size_t p = (size_t)y * W + x;
                const float tx = out.tracks[((size_t)s * plane + p) * 2];
                const float ty = out.tracks[((size_t)s * plane + p) * 2 + 1];
                if (tx < 0 || tx > W - 1 || ty < 0 || ty > H - 1) continue;
                int x0 = (int)std::floor(tx), y0 = (int)std::floor(ty);
                const float fx = tx - x0, fy = ty - y0;
                x0 = std::min(W - 1, std::max(0, x0));
                y0 = std::min(H - 1, std::max(0, y0));
                const int x1 = std::min(W - 1, x0 + 1);
                const int y1 = std::min(H - 1, y0 + 1);
                for (int c = 0; c < 3; c++) {
                    const float v =
                            (1 - fy) *
                                    ((1 - fx) *
                                             wp[((size_t)y0 * W + x0) * 3 + c] +
                                     fx * wp[((size_t)y0 * W + x1) * 3 + c]) +
                            fy * ((1 - fx) * wp[((size_t)y1 * W + x0) * 3 + c] +
                                  fx * wp[((size_t)y1 * W + x1) * 3 + c]);
                    out.tracks_3d[((size_t)s * plane + p) * 3 + c] = v;
                }
            }
        }
        log_info("pi4 mmask: prep=%.1f comp=%.1f read=%.1f ms", mm_prep,
                 mm_comp, mm_read);
        return true;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph || !graph_a) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        // per-run: the init-time / previous-run rebuilds are not part of this
        // sample
        build_ms_b = 0.0;
        out.timing_ms["build_graphs"] = build_ms + build_ms_a;
        // The refiner capacities are part of the numerics: a GEMM picks its
        // kernel/tiles from its column count and the iterative refiner
        // amplifies the rounding differences, so capacities that only grow
        // across runs would make the output depend on the context's history
        // (measured: first run != later runs on CUDA and Vulkan). Every run
        // starts from the same capacity state; the rebuild below re-derives
        // the caps from this run's own data.
        free_graph_b();
        for (int l = 0; l < 5; l++) gb_caps[l] = -1;
        const auto t0 = now();
        const size_t img_bytes = (size_t)S * 3 * H * W * sizeof(float);
        ggml_backend_tensor_set(in_images, imgs, 0, img_bytes);
        if (!be.compute(graph, "pi4 backbone")) {
            // A persistent single-node watchdog rejection leaves the Metal
            // backend healthy (the driver kill is advisory). Rebuild only
            // the main graph with a finer query split, keeping the staged
            // weights and backend alive, then rerun the backbone.
            if (!fa_strided(dh) || !be.healthy()) return false;
            bool recovered = false;
            while (fa_query_chunks < 64) {
                fa_query_chunks *= 2;
                if (fa_query_chunks > 64) fa_query_chunks = 64;
                log_info(
                        "pi4: watchdog-recoverable failure; retrying backbone "
                        "with 4 x %d query chunks",
                        fa_query_chunks);
                free_main_graph();
                if (!build_main()) return false;
                ggml_backend_tensor_set(in_images, imgs, 0, img_bytes);
                if (be.compute(graph, "pi4 backbone")) {
                    recovered = true;
                    break;
                }
                if (!be.healthy()) return false;
            }
            if (!recovered) return false;
        }
        const auto t1 = now();
        out.timing_ms["stage1_backbone"] = ms_between(t0, t1);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        // Type-aware read: under the F16 islands the taps are F16 nodes —
        // reading nelements*4 bytes from an F16 tensor trips the nbytes
        // assert (same fix as the reference's lev8 dump readback).
        for (size_t i = 0; i < dbg_nodes.size(); i++) {
            ggml_tensor* t = dbg_nodes[i];
            const size_t ne = (size_t)ggml_nelements(t);
            std::vector<float> tmp(ne);
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, tmp.data(), 0, ne * sizeof(float));
            } else {
                GGML_ASSERT(t->type == GGML_TYPE_F16 && ggml_is_contiguous(t));
                std::vector<ggml_fp16_t> h(ne);
                ggml_backend_tensor_get(t, h.data(), 0,
                                        ne * sizeof(ggml_fp16_t));
                for (size_t j = 0; j < ne; j++)
                    tmp[j] = ggml_fp16_to_fp32(h[j]);
            }
            FILE* fp = cloudViewer::utility::filesystem::FOpen(
                    dbg_names[i].c_str(), "wb");
            if (fp) {
                fwrite(tmp.data(), 4, tmp.size(), fp);
                fclose(fp);
            }
        }
#endif

        // main-graph outputs
        out.pose_raw.resize((size_t)12 * S);
        ggml_backend_tensor_get(out_pose_raw4, out.pose_raw.data(), 0,
                                (size_t)12 * S * sizeof(float));
        float scale = 0.0f;
        ggml_backend_tensor_get(out_scale, &scale, 0, sizeof(float));
        out.metric_scale = scale;
        // Metal unified-memory buffers are host-mapped: consume the main
        // graph's token outputs in place instead of a host download/upload
        // round trip (the public motion_tokens vector stays for other
        // backends; no caller reads it on Metal).
        const bool metal_devmem = rope_metal_f16() && be.host_mapped_buffers();
        direct_refiner_fill = metal_devmem;
        const float* geom_dev = nullptr;
        const float* motion_dev = nullptr;
        if (metal_devmem && out_geom->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(out_geom) && out_geom->data) {
            geom_dev = (const float*)out_geom->data;
            if (out_motion && out_motion->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(out_motion) && out_motion->data) {
                motion_dev = (const float*)out_motion->data;
            }
        }
        std::vector<float> tok;
        if (!geom_dev) {
            tok.resize((size_t)C * P * S);
            ggml_backend_tensor_get(out_geom, tok.data(), 0,
                                    tok.size() * sizeof(float));
        }
        if (out_motion && !motion_dev) {
            out.motion_tokens.resize((size_t)C * P * S);
            ggml_backend_tensor_get(out_motion, out.motion_tokens.data(), 0,
                                    out.motion_tokens.size() * sizeof(float));
        }
        if (opts.tracking && out_motion) {
            const auto tt = now();
            if (!run_tracker(out, motion_dev)) return false;
            out.timing_ms["stage4_tracking"] = ms_between(tt, now());
        }
        // metric contract (mapanything precedent): translations and points
        // are emitted METRIC; metric_scale keeps the factor
        out.camera_poses.assign((size_t)16 * S, 0.0f);
        for (int s = 0; s < S; s++) {
            float pose16[16];
            pi3_svd_pose(&out.pose_raw[(size_t)12 * s], pose16);
            pose16[3] *= scale;
            pose16[7] *= scale;
            pose16[11] *= scale;
            for (int i = 0; i < 16; i++)
                out.camera_poses[(size_t)16 * s + i] = pose16[i];
        }

        out.local_points.assign((size_t)S * H * W * 3, 0.0f);
        out.conf.assign((size_t)S * H * W, 0.0f);
        std::vector<float> raysld((size_t)W * H * 3), confp((size_t)W * H);
        std::vector<float> ld(N0), rx(N0), ry(N0), res(N0);
        double ms_a = 0.0, ms_b = 0.0, ms_up = 0.0, ms_idx = 0.0;
        // CUDA device-index path: the kernels write the graph-B inputs in
        // place (no host fill, no index upload). Selected by runtime facts
        // only (CUDA backend + 16-aligned grid + resolvable procs + scratch).
        const bool gpu_idx = cuda_refiner() && ensure_refiner_api() &&
                             gidx.ensure(be.handle, N0, Hl, Wl);
        // Vulkan device-index path: same runtime-fact gating; the chain's
        // reachable dims handle odd grids (no 16-alignment constraint).
        int64_t vk_cells[4];
        for (int l = 1; l < 5; l++)
            vk_cells[l - 1] = (int64_t)Rh[l] * Rw[l] * kRefinerZDomain;
        const bool vk_idx = !gpu_idx && vk_refiner() &&
                            ensure_vk_refiner_api() &&
                            vidx.ensure(be.handle, N0, vk_cells);
        const int ab = a_batch;
        const int nsv = (S + ab - 1) / ab;
        out.depth.resize((size_t)S * H * W);
        std::vector<float> tok_b((size_t)C * P * ab);
        std::vector<float> rays_b((size_t)W * H * 3 * ab);
        std::vector<float> conf_b((size_t)W * H * ab);
        std::vector<float> cond_b((size_t)Wp * Hp * 512 * ab);
        const float* rays_dev = nullptr;
        const float* conf_dev = nullptr;
        const float* cond_dev = nullptr;
        if (metal_devmem && a_rays_ld->type == GGML_TYPE_F32 &&
            a_conf->type == GGML_TYPE_F32 && a_cond->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(a_rays_ld) && ggml_is_contiguous(a_conf) &&
            ggml_is_contiguous(a_cond) && a_rays_ld->data && a_conf->data &&
            a_cond->data) {
            rays_dev = (const float*)a_rays_ld->data;
            conf_dev = (const float*)a_conf->data;
            cond_dev = (const float*)a_cond->data;
        }
        for (int sc = 0; sc < nsv; sc++) {
            const int s0 = sc * ab;
            const int nb = S - s0 < ab ? S - s0 : ab;
            // graph A runs a chunk of frames: the batch tail of the last
            // chunk duplicates its last valid frame and its outputs are
            // ignored
            if (geom_dev) {
                ggml_backend_tensor_set(a_tok, geom_dev + (size_t)s0 * C * P, 0,
                                        (size_t)C * P * nb * sizeof(float));
                for (int j = nb; j < ab; j++) {
                    ggml_backend_tensor_set(
                            a_tok, geom_dev + (size_t)(s0 + nb - 1) * C * P,
                            (size_t)j * C * P * sizeof(float),
                            (size_t)C * P * sizeof(float));
                }
            } else {
                for (int j = 0; j < ab; j++) {
                    const int sj = s0 + (j < nb ? j : nb - 1);
                    std::memcpy(tok_b.data() + (size_t)j * C * P,
                                tok.data() + (size_t)sj * C * P,
                                (size_t)C * P * sizeof(float));
                }
                ggml_backend_tensor_set(a_tok, tok_b.data(), 0,
                                        tok_b.size() * sizeof(float));
            }
            const auto ta = now();
            if (!be.compute(graph_a, "pi4 point head")) return false;
            ms_a += ms_between(ta, now());
            if (!rays_dev) {
                ggml_backend_tensor_get(a_rays_ld, rays_b.data(), 0,
                                        (size_t)W * H * 3 * nb * sizeof(float));
                ggml_backend_tensor_get(a_conf, conf_b.data(), 0,
                                        (size_t)W * H * nb * sizeof(float));
                ggml_backend_tensor_get(
                        a_cond, cond_b.data(), 0,
                        (size_t)Wp * Hp * 512 * nb * sizeof(float));
            }
            for (int j = 0; j < nb; j++) {
                const int s = s0 + j;
                const float* raysld =
                        rays_dev ? rays_dev + (size_t)j * W * H * 3
                                 : rays_b.data() + (size_t)j * W * H * 3;
                const float* confp =
                        conf_dev ? conf_dev + (size_t)j * W * H
                                 : conf_b.data() + (size_t)j * W * H;
                const float* condf =
                        cond_dev ? cond_dev + (size_t)j * Wp * Hp * 512
                                 : cond_b.data() + (size_t)j * Wp * Hp * 512;
                CV_OMP_PARALLEL_FOR(schedule(static))
                for (int n = 0; n < N0; n++) {
                    const int h = n / W, w2 = n % W;
                    rx[n] = raysld[(size_t)w2 + (size_t)W * h];
                    ry[n] = raysld[(size_t)w2 + (size_t)W * h + (size_t)W * H];
                    const float ldv = raysld[(size_t)w2 + (size_t)W * h +
                                             (size_t)2 * W * H];
                    // coarse depth (official: exp -> clamp_min(1e-6) -> log)
                    float d = std::exp(ldv);
                    if (d < 1e-6f) d = 1e-6f;
                    ld[n] = std::log(d);
                    // conf probabilities live at the pixel grid (sigmoid of
                    // logits)
                    out.conf[(size_t)s * H * W + n] =
                            1.0f /
                            (1.0f +
                             std::exp(-confp[(size_t)w2 + (size_t)W * h]));
                }
                gidx.xy_valid = false;  // rx/ry are per-view constants
                // 3 refiner iterations, each with freshly built connectivity
                for (int iter = 0; iter < 3; iter++) {
                    const auto ti = now();
                    bool vkdev = vk_idx;
                    if (gpu_idx)
                        gpu_refiner_slots(ld, rx, ry);
                    else if (vkdev)
                        vkdev = vk_refiner_slots(ld);  // false -> host fallback
                    if (!gpu_idx && !vkdev) build_refiner_slots(ld);
                    // rebuild only when an active set EXCEEDS capacity: the
                    // active sets shrink across iterations, so one static graph
                    // with the active count rounded up to 128 is reused for the
                    // rest of this run.
                    bool need = !graph_b;
                    for (int l = 1; l < 5 && !need; l++)
                        need = n_alive[l] > gb_caps[l];
                    if (need) {
                        const auto tb0 = now();
                        for (int l = 1; l < 5; l++) {
                            int cap = ((n_alive[l] + 127) / 128) * 128;
                            gb_caps[l] = std::max(gb_caps[l], cap);
                        }
                        gb_caps[0] = N0;
                        free_graph_b();
                        if (!build_graph_b()) {
                            log_error("pi4: refiner graph build failed");
                            return false;
                        }
                        build_ms_b += ms_between(tb0, now());
                        // the chain stamped pool sentinels with the PRE-rebuild
                        // caps; restamp against the finalized capacities (bins
                        // and zdom are capacity-independent, n_alive unchanged)
                        if (vkdev && !vk_refiner_chain()) {
                            vkdev = false;
                            build_refiner_slots(ld);
                        }
                    }
                    // the condition is frame-invariant: upload at iter 0 or
                    // after a rebuild (fresh tensor needs fresh data)
                    const auto tu0 = now();
                    if (iter == 0 || need) upload_cond(condf);
                    ms_up += ms_between(tu0, now());
                    const auto tf = now();
                    if (gpu_idx)
                        gpu_refiner_fill();
                    else if (vkdev)
                        vk_refiner_fill();
                    else
                        fill_refiner_indices(ld, rx, ry);
                    ms_idx += ms_between(tf, now());
                    if (!gpu_idx && !vkdev) {
                        const auto tu = now();
                        upload_refiner_indices();
                        ms_up += ms_between(tu, now());
                    }
                    const auto tb = now();
                    if (!be.compute(graph_b, "pi4 refiner")) return false;
                    ms_b += ms_between(tb, now());
                    ggml_backend_tensor_get(b_residual, res.data(), 0,
                                            res.size() * sizeof(float));
                    for (int n = 0; n < N0; n++) ld[n] += res[n];
                }
                // local points = [rays*depth | depth] (camera z = depth),
                // metric
                CV_OMP_PARALLEL_FOR(schedule(static))
                for (int n = 0; n < N0; n++) {
                    const float dpt = std::exp(ld[n]);
                    const size_t o = ((size_t)s * H * W + n) * 3;
                    out.local_points[o + 0] = rx[n] * dpt * scale;
                    out.local_points[o + 1] = ry[n] * dpt * scale;
                    out.local_points[o + 2] = dpt * scale;
                    out.depth[(size_t)s * H * W + n] = dpt * scale;
                }
            }
        }
        out.timing_ms["stage2_point_head"] = ms_a;
        out.timing_ms["stage3_refiner"] = ms_b;
        out.timing_ms["refiner_build_b"] = build_ms_b;
        out.timing_ms["refiner_host_idx"] = ms_idx;
        out.timing_ms["refiner_upload"] = ms_up;

        // global points: camera_poses @ homogenize(local_points)
        out.world_points.assign((size_t)S * H * W * 3, 0.0f);
        CV_OMP_PARALLEL_FOR(schedule(static))
        for (int sh = 0; sh < S * H; sh++) {
            const int s = sh / H, h = sh % H;
            const float* R = &out.camera_poses[(size_t)16 * s];
            for (int w2 = 0; w2 < W; w2++) {
                const size_t o = (((size_t)s * H + h) * W + w2) * 3;
                const float x = out.local_points[o];
                const float y = out.local_points[o + 1];
                const float z = out.local_points[o + 2];
                for (int r = 0; r < 3; r++)
                    out.world_points[o + r] = R[r * 4 + 0] * x +
                                              R[r * 4 + 1] * y +
                                              R[r * 4 + 2] * z + R[r * 4 + 3];
            }
        }
        // motion mask + lift_tracks need the FINAL metric world points, so
        // they run after the geometry assembly (tracking-only)
        if (opts.tracking && graph_mm) {
            const auto tm = now();
            if (!run_mmask(imgs, out, motion_dev)) return false;
            out.timing_ms["stage5_mmask"] = ms_between(tm, now());
        }
        out.timing_ms["inference_total"] = ms_between(t0, now());
        // Per-stage wall clock for the same-host A/B gate: stage3_refiner is
        // the graph-B compute, refiner_host_idx the device/host index build,
        // refiner_upload the condition + index transfer (zero on the CUDA
        // device-index path). Logged at Info so a probe run records it.
        log_info(
                "pi4 stages: backbone=%.1f point_head=%.1f refiner=%.1f "
                "(build_b=%.1f idx=%.1f upload=%.1f) tracking=%.1f mmask=%.1f "
                "total=%.1f ms",
                out.timing_ms["stage1_backbone"],
                out.timing_ms["stage2_point_head"],
                out.timing_ms["stage3_refiner"],
                out.timing_ms["refiner_build_b"],
                out.timing_ms["refiner_host_idx"],
                out.timing_ms["refiner_upload"],
                out.timing_ms["stage4_tracking"],
                (opts.tracking && graph_mm) ? out.timing_ms["stage5_mmask"]
                                            : 0.0,
                out.timing_ms["inference_total"]);
        out.out_h = H;
        out.out_w = W;
        return true;
    }

    ~Pi4Impl() override {
        gidx.release(rapi.release_temp);
        vidx.release();
        free_graph_b();
        if (agalloc) ggml_gallocr_free(agalloc);
        if (abuf) ggml_backend_buffer_free(abuf);
        if (actx) ggml_free(actx);
        if (trk_rot_ctx) ggml_free(trk_rot_ctx);
        if (trk_tapctx) ggml_free(trk_tapctx);
        if (trk_alloc) ggml_gallocr_free(trk_alloc);
        for (int v = 0; v < 2; v++) {
            trk_stage_free(st_t0[v]);
            trk_stage_free(st_dec[v]);
            trk_stage_free(st_dec_mid[v]);
            trk_stage_free(st_h0[v]);
        }
        for (int k = 0; k < 6; k++) {
            trk_stage_free(st_fw[k][0]);
            trk_stage_free(st_fw[k][1]);
            trk_stage_free(st_tb[k]);
        }
        if (t1ibuf) ggml_backend_buffer_free(t1ibuf);
        if (t1ictx) ggml_free(t1ictx);
        if (mmalloc) ggml_gallocr_free(mmalloc);
        if (mmibuf) ggml_backend_buffer_free(mmibuf);
        if (mmctx) ggml_free(mmctx);
        if (mmictx) ggml_free(mmictx);
    }
};

// -----------------------------------------------------------------
// MoGe-2 (general.architecture="moge2") and MoGe-3 ("moge3"): monocular
// (S == 1) DINOv2 ViT-L/14 encoder plus ConvStack neck/heads. MoGe-3 differs
// from MoGe-2 only by the metadata-driven normal head (and refuses GGUFs that
// request a Sparse3DUNet refiner, which is not implemented). Both produce a
// metric camera-frame pointmap (force_projection), metric depth, a binary
// validity mask, normalized 3x3 intrinsics, the exp(scale-head) metric factor
// and (MoGe-3) L2-normalized normals. Host-side remap, LM focal/shift solve
// and mask gates follow the upstream MultiViewRecon reference.
struct VGGTRuntime::MoGe2Impl : VGGTRuntime::VGGTImpl {
    ggml_tensor* in_uv[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    std::vector<float> host_uv[5];
    ggml_tensor* out_points_raw = nullptr;  // {Wo, Ho, 3, 1} pre-remap
    ggml_tensor* out_mask_raw = nullptr;    // {Wo, Ho, 1, 1} logits
    ggml_tensor* out_normal_raw =
            nullptr;                   // {Wo, Ho, 3, 1} raw, host normalizes
    ggml_tensor* out_scale = nullptr;  // {1} raw, host applies exp
    int Ho = 0, Wo = 0;
    double ar_out = 1.0;  // Wo / Ho

    virtual const char* arch_name() const { return "moge2"; }

    // MoGe-3 folds the official `points[...,2] > 0` gate into the binary mask
    // before deriving depth/mask/normal; MoGe-2 keeps its shipped sigmoid
    // > 0.5 mask.
    virtual bool strict_mask_gate() const { return false; }

    // normalized_view_plane_uv: u varies along W (ggml ne0), v along H (ne1),
    // on separate channel planes (flat index = x + w*(y + h*c)).
    static void fill_uv(std::vector<float>& dst, int w, int h, double ar) {
        const double span_x = ar / std::sqrt(1.0 + ar * ar);
        const double span_y = 1.0 / std::sqrt(1.0 + ar * ar);
        const size_t plane = (size_t)w * h;
        dst.assign(plane * 2, 0.0f);
        for (int y = 0; y < h; y++) {
            const double v = h > 1 ? -span_y * (double)(h - 1) / h +
                                             2.0 * span_y * (double)y / h
                                   : 0.0;
            for (int x = 0; x < w; x++) {
                const double u = w > 1 ? -span_x * (double)(w - 1) / w +
                                                 2.0 * span_x * (double)x / w
                                       : 0.0;
                const size_t i = (size_t)x + (size_t)w * y;
                dst[i] = (float)u;
                dst[plane + i] = (float)v;
            }
        }
    }

    bool has_pad_replicate() const {
        const std::string lower = ggml_common::to_lower(be.name);
        return be.name == "CPU" || lower.rfind("cuda", 0) == 0 ||
               lower.rfind("vulkan", 0) == 0;
    }

    std::vector<const char*> f16_weight_prefixes() const override {
        std::vector<const char*> p{"neck.", "phead.", "mhead."};
        if (m != nullptr && m->meta.moge_has_normal_head) p.push_back("nhead.");
        return p;
    }
    std::vector<const char*> f16_native_prefixes() const override {
        return {"bb.", "shead."};
    }
    bool vk_f16_acc32() const override { return true; }
    bool parity_op_names() const override { return false; }
    bool vulkan_fa_cm1() const override { return true; }
    bool f16_gemm_acc32() const override { return true; }
    bool gelu_erf_simd() const override { return true; }

    ggml_tensor* conv_2d_f32_moge(ggml_context* ctx,
                                  ggml_tensor* k_,
                                  ggml_tensor* in,
                                  int s0,
                                  int s1,
                                  int p0,
                                  int p1,
                                  int d0 = 1,
                                  int d1 = 1,
                                  bool tail_reshape = false) const {
        ggml_tensor* im2col = ggml_im2col(ctx, k_, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F32);
        ggml_tensor* r = ggml_mul_mat(
                ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                                im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                ggml_reshape_2d(ctx, k_, k_->ne[0] * k_->ne[1] * k_->ne[2],
                                k_->ne[3]));
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], im2col->ne[3],
                            k_->ne[3]);
        if (tail_reshape && im2col->ne[3] == 1) {
            return ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2],
                                   k_->ne[3], 1);
        }
        return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
    }

    ggml_tensor* conv_2d_moge(ggml_context* ctx,
                              ggml_tensor* k_,
                              ggml_tensor* in,
                              int s0,
                              int s1,
                              int p0,
                              int p1,
                              int d0 = 1,
                              int d1 = 1) const {
        const std::string lower = ggml_common::to_lower(be.name);
        const bool vk_f16 = lower.rfind("vulkan", 0) == 0;
        if (k_->type != GGML_TYPE_F16 && !vk_f16) {
            return conv_2d_f32_moge(ctx, k_, in, s0, s1, p0, p1, d0, d1,
                                    be.name == "CPU");
        }
        ggml_tensor* im2col = ggml_im2col(ctx, k_, in, s0, s1, p0, p1, d0, d1,
                                          true, GGML_TYPE_F16);
        ggml_tensor* r = ggml_mul_mat(
                ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                                im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                ggml_reshape_2d(ctx, k_, k_->ne[0] * k_->ne[1] * k_->ne[2],
                                k_->ne[3]));
        if (f16_gemm_acc32() && k_->type == GGML_TYPE_F16 &&
            lower.rfind("cuda", 0) == 0) {
            ggml_set_name(r, kMogeF16AccName);
        }
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], im2col->ne[3],
                            k_->ne[3]);
        if (im2col->ne[3] == 1) {
            return ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2],
                                   k_->ne[3], 1);
        }
        return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
    }

    ggml_tensor* conv_transpose_moge(ggml_context* ctx,
                                     ggml_tensor* k_,
                                     ggml_tensor* in,
                                     int stride) const {
        // Upstream truth: CUDA stages the resampler conv_transpose weight F16
        // (inside the neck/phead/mhead prefix set) and runs upstream's F16
        // k==s==2 phase-GEMM path while CPU/Vulkan run the generic
        // conv_transpose kernels. The MoGe-only parity name (still parity_* for
        // Vulkan pristine routing) selects our owner-scoped CUDA F16 GEMM /
        // CPU tinyBLAS routes and keeps CPU/Vulkan off the AICore-only 2x2
        // fast paths without touching other models' parity_convT nodes.
        ggml_tensor* r = ggml_conv_transpose_2d_p0(ctx, k_, in, stride);
        ggml_set_name(r, kMogeConvTransposeName);
        return r;
    }

    // Replicate (padding_mode='replicate') 1-pixel ring. Single kernel on
    // CPU/CUDA/Vulkan (ggml_pad_ext_replicate); other backends fall back to
    // views + concat (bit-identical values).
    ggml_tensor* pad_replicate_moge(ggml_context* ctx, ggml_tensor* x) const {
        const int64_t W4 = x->ne[0], H4 = x->ne[1];
        if (has_pad_replicate())
            return ggml_pad_ext_replicate(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
        ggml_tensor* left =
                ggml_cont(ctx, ggml_view_4d(ctx, x, 1, H4, x->ne[2], x->ne[3],
                                            x->nb[1], x->nb[2], x->nb[3], 0));
        ggml_tensor* right = ggml_cont(
                ctx, ggml_view_4d(ctx, x, 1, H4, x->ne[2], x->ne[3], x->nb[1],
                                  x->nb[2], x->nb[3], (W4 - 1) * x->nb[0]));
        ggml_tensor* mid =
                ggml_concat(ctx, ggml_concat(ctx, left, x, 0), right, 0);
        ggml_tensor* top = ggml_cont(
                ctx, ggml_view_4d(ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3],
                                  mid->nb[1], mid->nb[2], mid->nb[3], 0));
        ggml_tensor* bot = ggml_cont(
                ctx, ggml_view_4d(ctx, mid, W4 + 2, 1, x->ne[2], x->ne[3],
                                  mid->nb[1], mid->nb[2], mid->nb[3],
                                  (size_t)(H4 - 1) * mid->nb[1]));
        return ggml_concat(ctx, ggml_concat(ctx, top, mid, 1), bot, 1);
    }

    ggml_tensor* conv1x1_moge(ggml_context* ctx,
                              const std::string& p,
                              ggml_tensor* x) const {
        ggml_tensor* r = conv_2d_moge(ctx, w((p + ".weight").c_str()), x, 1, 1,
                                      0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    // Upstream base conv1x1(): F32 im2col + mul_mat on every backend (the
    // encoder output projections are not part of the F16 conv island).
    ggml_tensor* conv1x1_f32_moge(ggml_context* ctx,
                                  const std::string& p,
                                  ggml_tensor* x) const {
        ggml_tensor* r = conv_2d_f32_moge(ctx, w((p + ".weight").c_str()), x, 1,
                                          1, 0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    ggml_tensor* conv3x3_rep_moge(ggml_context* ctx,
                                  const std::string& p,
                                  ggml_tensor* x) const {
        if (be.name == "CPU") {
            ggml_tensor* r = ggml_conv_2d_direct(
                    ctx, w((p + ".weight").c_str()), x, 1, 1, 1, 1, 1, 1);
            r->op_params[6] = 1;  // fused replicate padding
            r->src[2] = w((p + ".bias").c_str());
            r->op_params[7] = 1;  // fused 1-D bias
            return r;
        }
        ggml_tensor* xp = pad_replicate_moge(ctx, x);
        ggml_tensor* r = conv_2d_moge(ctx, w((p + ".weight").c_str()), xp, 1, 1,
                                      0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    // ResidualConvBlock norm slot: 0 none, 1 GroupNorm(1, C),
    // 2 GroupNorm(C / 32, C), 3 instance_norm (unsupported).
    ggml_tensor* norm_moge(ggml_context* ctx,
                           const std::string& p,
                           ggml_tensor* x,
                           int kind,
                           int Cc) const {
        if (kind == 0) return x;
        if (kind == 3) {
            log_error("%s: instance_norm is not implemented", arch_name());
            return nullptr;
        }
        const int groups = (kind == 1) ? 1 : (Cc / 32);
        ggml_tensor* n = ggml_group_norm(ctx, x, groups, 1e-5f);
        n = ggml_mul(
                ctx, n,
                ggml_reshape_4d(ctx, w((p + ".weight").c_str()), 1, 1, Cc, 1));
        return ggml_add(ctx, n, bias4(ctx, w((p + ".bias").c_str()), Cc));
    }

    static ggml_tensor* act_moge(ggml_context* ctx,
                                 ggml_tensor* x,
                                 const std::string& act) {
        if (act == "relu") return ggml_relu(ctx, x);
        if (act == "silu") return silu(ctx, x);
        if (act == "elu") return ggml_elu(ctx, x);
        if (act == "leaky_relu") return ggml_leaky_relu(ctx, x, 0.2f, false);
        return ggml_relu(ctx, x);
    }

    ggml_tensor* res_block_moge(ggml_context* ctx,
                                const std::string& p,
                                ggml_tensor* x,
                                const VGGTMeta::MoGeStack& st) const {
        const int Cc = (int)x->ne[2];
        const int hid = st.dim_times_hidden * Cc;
        ggml_tensor* h = norm_moge(ctx, p + ".layers.0", x, st.in_norm, Cc);
        if (!h) return nullptr;
        h = act_moge(ctx, h, st.activation);
        h = conv3x3_rep_moge(ctx, p + ".layers.2", h);
        h = norm_moge(ctx, p + ".layers.3", h, st.hidden_norm, hid);
        if (!h) return nullptr;
        h = act_moge(ctx, h, st.activation);
        h = conv3x3_rep_moge(ctx, p + ".layers.5", h);
        return ggml_add(ctx, x, h);
    }

    // Resampler: 0 conv_transpose + 3x3 replicate conv, 1 bilinear + 3x3,
    // 2 nearest + 3x3.
    ggml_tensor* resampler_moge(ggml_context* ctx,
                                const std::string& p,
                                ggml_tensor* x,
                                int kind) const {
        if (kind == 0) {
            ggml_tensor* r = conv_transpose_moge(
                    ctx, w((p + ".0.weight").c_str()), x, 2);
            r = ggml_add(ctx, r,
                         bias4(ctx, w((p + ".0.bias").c_str()), r->ne[2]));
            return conv3x3_rep_moge(ctx, p + ".1", r);
        }
        if (kind == 1 || kind == 2) {
            ggml_tensor* up = ggml_interpolate(
                    ctx, x, x->ne[0] * 2, x->ne[1] * 2, x->ne[2], x->ne[3],
                    kind == 1 ? GGML_SCALE_MODE_BILINEAR
                              : GGML_SCALE_MODE_NEAREST);
            return conv3x3_rep_moge(ctx, p + ".1", up);
        }
        log_error("%s: resampler kind %d is not implemented", arch_name(),
                  kind);
        return nullptr;
    }

    bool conv_stack(ggml_context* ctx,
                    const std::string& p,
                    const VGGTMeta::MoGeStack& st,
                    const std::vector<ggml_tensor*>& in,
                    std::vector<ggml_tensor*>& out) {
        const int n = (int)st.dim_res_blocks.size();
        ggml_tensor* x = nullptr;
        for (int i = 0; i < n; i++) {
            ggml_tensor* f = in[i] ? conv1x1_moge(ctx,
                                                  p + ".input_blocks." +
                                                          std::to_string(i),
                                                  in[i])
                                   : nullptr;
            if (i == 0) {
                x = f;
            } else if (f) {
                x = ggml_add(ctx, x, f);
            }
            for (int j = 0; j < st.num_res_blocks[i]; j++) {
                x = res_block_moge(ctx,
                                   p + ".res_blocks." + std::to_string(i) +
                                           "." + std::to_string(j),
                                   x, st);
                if (!x) return false;
            }
            if (st.dim_out[i] > 0) {
                out.push_back(conv1x1_moge(
                        ctx, p + ".output_blocks." + std::to_string(i), x));
            } else {
                out.push_back(x);
            }
            if (i < n - 1) {
                x = resampler_moge(ctx, p + ".resamplers." + std::to_string(i),
                                   x, st.resamplers[i]);
                if (!x) return false;
            }
        }
        return true;
    }

    // MLP head: Linear/ReLU pairs at indices 0,2,4,...
    ggml_tensor* mlp_moge(ggml_context* ctx,
                          const std::string& p,
                          ggml_tensor* x,
                          const std::vector<int>& dims) const {
        ggml_tensor* h = x;
        for (size_t i = 0; i + 1 < dims.size(); i++) {
            const std::string lp = p + "." + std::to_string(2 * i);
            h = lin(ctx, h, w((lp + ".weight").c_str()),
                    w((lp + ".bias").c_str()));
            if (i + 2 < dims.size()) h = ggml_relu(ctx, h);
        }
        return h;
    }

    // DINOv2 encoder with taps: each tap passes bb.norm and keeps the patch
    // rows; the last tap's cls row is returned separately for shead.
    bool encoder_moge(ggml_context* ctx,
                      ggml_tensor* img,
                      std::vector<ggml_tensor*>& taps,
                      ggml_tensor** cls_out) {
        const int ps = m->meta.patch_size;
        ggml_tensor* x = conv_2d_f32_moge(ctx, w("bb.patch_embed.proj.weight"),
                                          img, ps, ps, 0, 0, 1, 1);
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_3d(ctx, x, C, P, S);
        ggml_tensor* cls =
                ggml_repeat(ctx, w("bb.cls_token"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, S));
        ggml_tensor* pc = ggml_concat(ctx, cls, x, 1);  // {C, 1+P, S}
        pc = ggml_add(ctx, pc, in_pos_embed);
        const int Tbb = 1 + P;  // no encoder registers (dinov2_vitl14)
        const auto& tap_idx = m->meta.moge_intermediate_layers;
        const int last_tap = tap_idx.back();
        for (int i = 0; i < m->meta.depth; i++) {
            pc = block_v(ctx, pc, "bb.blocks." + std::to_string(i), C, false,
                         nullptr, nullptr, Tbb, S, 1e-6f, true, false);
            bool is_tap = false;
            for (int t : tap_idx) is_tap = is_tap || (t == i);
            if (!is_tap) continue;
            ggml_tensor* n =
                    ln(ctx, pc, w("bb.norm.weight"), w("bb.norm.bias"), 1e-6f);
            ggml_tensor* pat =
                    ggml_cont(ctx, ggml_view_3d(ctx, n, C, P, S, n->nb[1],
                                                n->nb[2], C * sizeof(float)));
            taps.push_back(pat);
            if (i == last_tap) {
                *cls_out = ggml_cont(ctx, ggml_view_3d(ctx, n, C, 1, S,
                                                       n->nb[1], n->nb[2], 0));
            }
        }
        return taps.size() == tap_idx.size();
    }

    bool build_graph() override {
        if (S != 1) {
            log_error("%s is monocular: S must be 1, got %d", arch_name(), S);
            return false;
        }
        if (H % m->meta.patch_size != 0 || W % m->meta.patch_size != 0) {
            log_error("%s needs patch-multiple H/W, got %dx%d", arch_name(), H,
                      W);
            return false;
        }
        // DINOv2 torch-hub interpolation defaults (antialias=false, offset
        // 0.1); identity at the trained 37x37 grid (518x518 input).
        if (!build_pos_embed_rows(host_pos_embed, false, 0.1f)) return false;
        // Output geometry + the official aspect_ratio. forward() derives the
        // uv pyramid from `aspect_ratio = img_w / img_h` of the ORIGINAL
        // image, and run() reuses the same value for fx/fy — so both come
        // from the OUTPUT size, not from the patch-grid input.
        Ho = opts.out_height > 0 ? opts.out_height : H;
        Wo = opts.out_width > 0 ? opts.out_width : W;
        ar_out = (double)Wo / (double)Ho;
        const double ar = ar_out;
        for (int l = 0; l < 5; l++) fill_uv(host_uv[l], Wp << l, Hp << l, ar);

        const size_t kNodes = 60000;
        ggml_init_params gp{ggml_tensor_overhead() * kNodes +
                                    ggml_graph_overhead_custom(kNodes, false),
                            nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return false;
        ictx = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
        if (!ictx) return false;

        in_images = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, 1, 1, 3, 1);
        in_pos_embed = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, C, 1 + P, 1);
        ggml_set_input(in_pos_embed);
        for (int l = 0; l < 5; l++) {
            in_uv[l] = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, Wp << l, Hp << l,
                                          2, 1);
            ggml_set_input(in_uv[l]);
        }

        ggml_tensor* img =
                ggml_div(gctx, ggml_sub(gctx, in_images, in_mean), in_std);
        std::vector<ggml_tensor*> taps;
        ggml_tensor* cls = nullptr;
        if (!encoder_moge(gctx, img, taps, &cls)) {
            log_error("%s: encoder taps mismatch", arch_name());
            return false;
        }
        // output_projections: 1x1 per tap, SUMMED.
        ggml_tensor* feat = nullptr;
        for (size_t i = 0; i < taps.size(); i++) {
            ggml_tensor* g = ggml_cont(
                    gctx,
                    ggml_permute(gctx,
                                 ggml_reshape_4d(gctx, taps[i], C, Wp, Hp, 1),
                                 2, 0, 1, 3));  // {Wp, Hp, C, 1}
            ggml_tensor* pr =
                    conv1x1_f32_moge(gctx, "encproj." + std::to_string(i), g);
            feat = (i == 0) ? pr : ggml_add(gctx, feat, pr);
        }
        // pyramid: level 0 = [feat | uv0], levels 1..4 = uv only
        std::vector<ggml_tensor*> neck_in(5);
        neck_in[0] = ggml_concat(gctx, feat, in_uv[0], 2);
        for (int l = 1; l < 5; l++) neck_in[l] = in_uv[l];

        std::vector<ggml_tensor*> neck_out;
        if (!conv_stack(gctx, "neck", m->meta.moge_neck, neck_in, neck_out))
            return false;
        std::vector<ggml_tensor*> phead_out, mhead_out, nhead_out;
        if (!conv_stack(gctx, "phead", m->meta.moge_points_head, neck_out,
                        phead_out))
            return false;
        if (!conv_stack(gctx, "mhead", m->meta.moge_mask_head, neck_out,
                        mhead_out))
            return false;
        if (m->meta.moge_has_normal_head &&
            !conv_stack(gctx, "nhead", m->meta.moge_normal_head, neck_out,
                        nhead_out))
            return false;
        // The heads live at base*16; resize to the output grid (the input
        // resolution here; upstream's optional --out-size targets the
        // original image).
        out_points_raw = ggml_interpolate(gctx, phead_out.back(), Wo, Ho,
                                          phead_out.back()->ne[2], S,
                                          GGML_SCALE_MODE_BILINEAR);
        out_mask_raw = ggml_interpolate(gctx, mhead_out.back(), Wo, Ho,
                                        mhead_out.back()->ne[2], S,
                                        GGML_SCALE_MODE_BILINEAR);
        if (m->meta.moge_has_normal_head)
            out_normal_raw = ggml_interpolate(gctx, nhead_out.back(), Wo, Ho,
                                              nhead_out.back()->ne[2], S,
                                              GGML_SCALE_MODE_BILINEAR);
        out_scale = mlp_moge(gctx, "shead", cls, m->meta.moge_scale_dims);
        ggml_set_output(out_points_raw);
        ggml_set_output(out_mask_raw);
        if (out_normal_raw) ggml_set_output(out_normal_raw);
        ggml_set_output(out_scale);

        graph = ggml_new_graph_custom(gctx, kNodes, false);
        ggml_build_forward_expand(graph, out_points_raw);
        ggml_build_forward_expand(graph, out_mask_raw);
        if (out_normal_raw) ggml_build_forward_expand(graph, out_normal_raw);
        ggml_build_forward_expand(graph, out_scale);
        tag_f32_no_tf32(graph);
        galloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        ibuf = ggml_backend_alloc_ctx_tensors(ictx, be.handle);
        if (!ibuf) return false;
        if (!alloc_graph(arch_name())) return false;
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_pos_embed, host_pos_embed.data(), 0,
                                host_pos_embed.size() * sizeof(float));
        for (int l = 0; l < 5; l++)
            ggml_backend_tensor_set(in_uv[l], host_uv[l].data(), 0,
                                    host_uv[l].size() * sizeof(float));
        log_info("graph built: %d nodes (%s: encoder + neck + %d heads)",
                 ggml_graph_n_nodes(graph), arch_name(),
                 m->meta.moge_has_normal_head ? 3 : 2);
        return true;
    }

    // {W, H, ch, S} -> torch (S, H, W, ch)
    static void fetch_perm(ggml_tensor* t,
                           int ch,
                           int S_,
                           int H_,
                           int W_,
                           std::vector<float>& dst) {
        std::vector<float> tmp((size_t)W_ * H_ * ch * S_);
        ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
        dst.resize((size_t)S_ * H_ * W_ * ch);
        for (int s = 0; s < S_; s++)
            for (int h = 0; h < H_; h++)
                for (int w = 0; w < W_; w++) {
                    const size_t src = (size_t)w + (size_t)W_ * h +
                                       (size_t)W_ * H_ * ch * s;
                    for (int c = 0; c < ch; c++)
                        dst[(((size_t)s * H_ + h) * W_ + w) * ch + c] =
                                tmp[src + (size_t)W_ * H_ * c];
                }
    }

    // solve_optimal_focal_shift: damped LM over shift with the closed-form
    // focal (minimize |f * xy/(z+shift) - uv|). Analytic gradient/Hessian as
    // in the upstream MultiViewRecon reference.
    static double lm_shift(const std::vector<double>& u,
                           const std::vector<double>& v,
                           const std::vector<double>& x,
                           const std::vector<double>& y,
                           const std::vector<double>& z) {
        const size_t n = z.size();
        if (n < 2) return 0.0;
        auto cost = [&](double sh) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double px = x[i] / d, py = y[i] / d;
                num += px * u[i] + py * v[i];
                den += px * px + py * py;
            }
            const double f = den > 0.0 ? num / den : 0.0;
            double c = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double ex = f * x[i] / d - u[i];
                const double ey = f * y[i] / d - v[i];
                c += ex * ex + ey * ey;
            }
            return 0.5 * c;
        };
        double sh = 0.0;
        double c = cost(sh);
        double lambda = 1e-3;
        for (int it = 0; it < 200; it++) {
            double num = 0.0, den = 0.0, dnum = 0.0, dden = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double px = x[i] / d, py = y[i] / d;
                const double pu = px * u[i] + py * v[i];
                const double pp = px * px + py * py;
                num += pu;
                den += pp;
                dnum -= pu / d;
                dden -= 2.0 * pp / d;
            }
            if (!(den > 0.0)) break;
            const double f = num / den;
            const double fp = (dnum * den - num * dden) / (den * den);
            double g = 0.0, Hd = 0.0;
            for (size_t i = 0; i < n; i++) {
                const double d = z[i] + sh;
                const double px = x[i] / d, py = y[i] / d;
                const double k = fp - f / d;
                const double rx = f * px - u[i];
                const double ry = f * py - v[i];
                g += k * (px * rx + py * ry);
                Hd += (px * px + py * py) * k * k;
            }
            if (!(Hd > 0.0)) break;
            const double step = -g / (Hd + lambda * Hd);
            if (std::fabs(step) < 1e-14 * (1.0 + std::fabs(sh))) break;
            const double cn = cost(sh + step);
            if (cn < c) {
                const double rel = (c - cn) / std::max(c, 1e-30);
                sh += step;
                c = cn;
                lambda = std::max(lambda * 0.1, 1e-12);
                if (rel < 1e-14) break;
            } else {
                lambda *= 10.0;
                if (lambda > 1e12) break;
            }
        }
        return sh;
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        if (!graph) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(in_images, imgs, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        const auto t1 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be.handle, graph);
        const auto t2 = std::chrono::steady_clock::now();
        out.timing_ms["build_graphs"] = build_ms;
        out.timing_ms["input_upload"] =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.timing_ms["graph_compute"] =
                std::chrono::duration<double, std::milli>(t2 - t1).count();
        out.timing_ms["inference_total"] =
                std::chrono::duration<double, std::milli>(t2 - t0).count();
        std::vector<float> pts, msk, nrm;
        fetch_perm(out_points_raw, 3, S, Ho, Wo, pts);  // (S,Ho,Wo,3) raw
        fetch_perm(out_mask_raw, 1, S, Ho, Wo, msk);    // (S,Ho,Wo) logits
        if (out_normal_raw) fetch_perm(out_normal_raw, 3, S, Ho, Wo, nrm);
        float sc = 0.0f;
        ggml_backend_tensor_get(out_scale, &sc, 0, sizeof(float));

        const size_t np = (size_t)Ho * Wo;
        std::vector<float> points(pts.size());
        const std::string& remap = m->meta.moge_remap_output;
        for (size_t i = 0; i < np; i++) {
            const float rx = pts[3 * i + 0], ry = pts[3 * i + 1],
                        rz = pts[3 * i + 2];
            if (remap == "linear") {
                points[3 * i + 0] = rx;
                points[3 * i + 1] = ry;
                points[3 * i + 2] = rz;
            } else if (remap == "sinh") {
                points[3 * i + 0] = std::sinh(rx);
                points[3 * i + 1] = std::sinh(ry);
                points[3 * i + 2] = std::sinh(rz);
            } else if (remap == "exp") {
                const float ez = std::exp(rz);
                points[3 * i + 0] = rx * ez;
                points[3 * i + 1] = ry * ez;
                points[3 * i + 2] = ez;
            } else {  // sinh_exp
                const float ez = std::exp(rz);
                points[3 * i + 0] = std::sinh(rx);
                points[3 * i + 1] = std::sinh(ry);
                points[3 * i + 2] = ez;
            }
        }
        std::vector<uint8_t> mask_bin(np, 0);
        for (size_t i = 0; i < np; i++) {
            const float p = 1.0f / (1.0f + std::exp(-msk[i]));
            mask_bin[i] = p > 0.5f ? 1 : 0;
        }

        // recover_focal_shift on a 64x64 nearest downsample (torch nearest:
        // src = min(floor(dst * in/out), in-1)).
        const int LW = 64, LH = 64;
        const double ar = ar_out;
        const double span_x = ar / std::sqrt(1.0 + ar * ar);
        const double span_y = 1.0 / std::sqrt(1.0 + ar * ar);
        std::vector<double> u, v, px, py, pz;
        for (int dy = 0; dy < LH; dy++) {
            const int sy =
                    std::min((int)std::floor(dy * (double)Ho / LH), Ho - 1);
            for (int dx = 0; dx < LW; dx++) {
                const int sx =
                        std::min((int)std::floor(dx * (double)Wo / LW), Wo - 1);
                const size_t i = (size_t)sy * Wo + sx;
                if (!mask_bin[i]) continue;
                const double uu = -span_x * (double)(Wo - 1) / Wo +
                                  2.0 * span_x * (double)sx / Wo;
                const double vv = -span_y * (double)(Ho - 1) / Ho +
                                  2.0 * span_y * (double)sy / Ho;
                u.push_back(uu);
                v.push_back(vv);
                px.push_back(points[3 * i + 0]);
                py.push_back(points[3 * i + 1]);
                pz.push_back(points[3 * i + 2]);
            }
        }
        double focal = 1.0, shift = 0.0;
        if (u.size() >= 2) {
            shift = lm_shift(u, v, px, py, pz);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < u.size(); i++) {
                const double d = pz[i] + shift;
                const double qx = px[i] / d, qy = py[i] / d;
                num += qx * u[i] + qy * v[i];
                den += qx * qx + qy * qy;
            }
            focal = den > 0.0 ? num / den : 1.0;
        }
        const double fx = focal / 2.0 * std::sqrt(1.0 + ar * ar) / ar;
        const double fy = focal / 2.0 * std::sqrt(1.0 + ar * ar);
        const double cx = 0.5, cy = 0.5;

        if (strict_mask_gate()) {
            for (size_t i = 0; i < np; i++)
                if (mask_bin[i] && !(points[3 * i + 2] + shift > 0.0f))
                    mask_bin[i] = 0;
        }

        std::vector<float> depth(np);
        for (size_t i = 0; i < np; i++)
            depth[i] = (float)(points[3 * i + 2] + shift);
        const float metric = std::exp(sc);
        out.local_points.resize((size_t)S * np * 3);
        out.depth.resize((size_t)S * np);
        out.mask.resize((size_t)S * np);
        for (int s = 0; s < S; s++) {
            for (int y = 0; y < Ho; y++) {
                const double vcoord = ((double)y + 0.5) / (double)Ho;
                for (int x = 0; x < Wo; x++) {
                    const double ucoord = ((double)x + 0.5) / (double)Wo;
                    const size_t i = (size_t)s * np + (size_t)y * Wo + x;
                    const double d = depth[i];
                    const size_t o = i * 3;
                    out.local_points[o + 0] =
                            (float)((ucoord - cx) / fx * d * metric);
                    out.local_points[o + 1] =
                            (float)((vcoord - cy) / fy * d * metric);
                    out.local_points[o + 2] = (float)(d * metric);
                    out.depth[i] = (float)(d * metric);
                    out.mask[i] = mask_bin[i] ? 1.0f : 0.0f;
                }
            }
        }
        out.intrinsics.assign(9, 0.0f);
        out.intrinsics[0] = (float)fx;
        out.intrinsics[4] = (float)fy;
        out.intrinsics[2] = (float)cx;
        out.intrinsics[5] = (float)cy;
        out.intrinsics[8] = 1.0f;
        out.metric_scale = metric;
        if (out_normal_raw) {
            out.normal.resize((size_t)S * np * 3);
            for (size_t i = 0; i < (size_t)S * np; i++) {
                const float nx = nrm[3 * i + 0], ny = nrm[3 * i + 1],
                            nz = nrm[3 * i + 2];
                const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (!mask_bin[i] || !(len > 1e-12f)) {
                    out.normal[3 * i + 0] = 0.0f;
                    out.normal[3 * i + 1] = 0.0f;
                    out.normal[3 * i + 2] = 0.0f;
                } else {
                    out.normal[3 * i + 0] = nx / len;
                    out.normal[3 * i + 1] = ny / len;
                    out.normal[3 * i + 2] = nz / len;
                }
            }
        }
        out.out_h = Ho;
        out.out_w = Wo;
        return true;
    }
};

// MoGe-3 shares MoGe-2's graph at refine_steps=0 and adds the normal head
// through the GGUF metadata. A GGUF that asks for refine_steps > 0 needs the
// Sparse3DUNet refiner (not implemented), so refuse it instead of silently
// emitting the unrefined point map under refined metadata.
struct VGGTRuntime::MoGe3Impl final : VGGTRuntime::MoGe2Impl {
    const char* arch_name() const override { return "moge3"; }
    bool strict_mask_gate() const override { return true; }

    bool init(const GGUFModel& model,
              Backend backend,
              int n_views,
              int height,
              int width,
              const RuntimeOptions& runtime_opts) override {
        if (model.meta.moge_refine_steps > 0) {
            log_error(
                    "moge3: this GGUF asks for refine_steps=%d, but the "
                    "Sparse3DUNet refiner is not implemented (Stage A only). "
                    "Re-convert with --no-refiner, or run the refine_steps=0 "
                    "tier.",
                    model.meta.moge_refine_steps);
            return false;
        }
        return MoGe2Impl::init(model, backend, n_views, height, width,
                               runtime_opts);
    }
};

static RegisterBuilder g_reg_moge2("moge2", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::MoGe2Impl());
});

static RegisterBuilder g_reg_moge3("moge3", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::MoGe3Impl());
});

static RegisterBuilder g_reg_pi4("pi4", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Pi4Impl());
});

static RegisterBuilder g_reg_vggt("vggt", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::VGGTImpl());
});

static RegisterBuilder g_reg_vggt_omega("vggt_omega", [] {
    return std::unique_ptr<IGraphBuilder>(new VGGTRuntime::Impl());
});

std::unique_ptr<IGraphBuilder> create_builder(const std::string& arch) {
    auto& reg = builder_registry();
    auto it = reg.find(arch);
    if (it == reg.end()) {
        std::string known;
        for (const auto& [k, _] : reg) known += (known.empty() ? "" : ", ") + k;
        log_error("unknown architecture '%s' (registered: %s)", arch.c_str(),
                  known.c_str());
        return nullptr;
    }
    return it->second();
}

VGGTRuntime::VGGTRuntime(const GGUFModel& model,
                         Backend backend,
                         int n_views,
                         int height,
                         int width,
                         const RuntimeOptions& opts)
    : s_(n_views), h_(height), w_(width) {
    impl_ = create_builder(model.meta.architecture);
    if (!impl_) {
        // create_builder already logs unknown architectures.
        return;
    }
    if (!impl_->init(model, backend, n_views, height, width, opts)) {
        out_of_memory_ = impl_->failed_out_of_memory();
        error_ = impl_->init_error_text();
        impl_.reset();
    }
}

bool VGGTRuntime::run(const float* images_f32, VGGTOutputs& out) {
    if (!impl_) return false;
    return impl_->run(images_f32, out);
}

bool VGGTRuntime::supports_loop() const {
    return impl_ && impl_->loop_supported();
}

bool VGGTRuntime::run_loop(const float* images_f32,
                           LoopMapState* state,
                           VGGTOutputs& out) {
    if (!impl_ || !impl_->loop_supported()) return false;
    return impl_->run_loop_state(images_f32, state, out);
}

void VGGTRuntime::set_loop_max_steps(int max_steps) {
    if (impl_) impl_->set_loop_max_steps(max_steps);
}

void VGGTRuntime::set_loop_decode_steps(const std::vector<int>& decode_steps) {
    if (impl_) impl_->set_loop_decode_steps(decode_steps);
}

void VGGTRuntime::set_loop_progress_callback(LoopProgressCallback callback,
                                             void* user_data) {
    if (impl_) impl_->set_loop_progress_callback(callback, user_data);
}

MemoryInfo VGGTRuntime::memory_info() const {
    if (!impl_) return MemoryInfo{};
    return impl_->memory_info();
}

// Out-of-line so translation units holding only the hpp (e.g. the test
// binary) can destroy the runtime; ~Impl does the actual cleanup.
VGGTRuntime::~VGGTRuntime() = default;

}  // namespace multi_view_recon
