// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// LoopMap compute graph for ggml. See loopmap_graph.hpp for the layout
// contract and the output contract.
//
// LoopMap = a looped VGGT-Omega: the images are encoded ONCE into x_0, then
// the aggregator (24 frame + 24 inter-frame blocks) is re-run K times over
// token_fusion([x_0 || z_{k-1}]), and the camera / depth heads decode the
// cached layers of the pass the stopping rule selects. Mirrors the official
// python package in this repository (loopmap/models/*.py).
//
// Three ggml graphs, because K is data dependent:
//   ENCODE  images -> x_0                                    (run once)
//   REFINE  [x_0, z] -> {4 cached taps, z', stopping signal} (run K times)
//   DECODE  4 cached taps -> {pose_enc, depth}               (run on demand)
// The state tensors (x_0, the latent, the four taps) live in their own
// backend buffer and are written by an in-graph ggml_cpy, so no host bridge
// and no gallocr pool aliasing is involved (the pool never owns them).
//
// Dimension conventions:
//   - GGUF tensors store ggml ne[] = reverse(torch shape) (done by gguf-py).
//   - Conv2d kernels ne {KW, KH, IC, OC}; ConvTranspose2d {KW, KH, OC, IC}.
//   - Conv2d output {OW, OH, OC, N}.
//   - Tokens {C, T, B}; attention {dh, nh, T, B} -> FA {dh, T, nh, B}.
//   - Rope rows: per-token cos/sin vectors of length dh (axial layout
//     [Ah|Aw|Ah|Aw], rotate pairs (i, i+dh/2)), identity rows for the
//     camera/register/cls/storage prefix, fed as {dh, 1, T, 1} inputs.

#include "tasks/multi_view_recon/multi_view_recon_loopmap.hpp"

#include "aicore/runtime_capi.h"

#include <string.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/ggml_backend_utils.hpp"
#include "common/loopmap_ab_flags.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "tasks/multi_view_recon/multi_view_recon_backend.hpp"
#include "tasks/multi_view_recon/multi_view_recon_common.hpp"
#include "tasks/multi_view_recon/multi_view_recon_gguf_loader.hpp"
#include "tasks/multi_view_recon/multi_view_recon_graph.hpp"
#include "tasks/multi_view_recon/multi_view_recon_graph_builder.hpp"
#include "tasks/multi_view_recon/multi_view_recon_loopmap_camera.hpp"
#include "tasks/multi_view_recon/multi_view_recon_loopmap_sparse.hpp"

namespace multi_view_recon {

// Parity stage-dump hooks are compiled only when requested at configure
// time (cmake -DMULTI_VIEW_RECON_ENABLE_DUMP=ON); production builds drop them
// to save binary size and compile time. At runtime they are driven by
// RuntimeOptions::dump_dir (explicitly passed through the LoopMapRuntime
// constructor — no environment variables).
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
#define LOOPMAP_DUMP_ACTIVE() (!opts.dump_dir.empty())
#define LOOPMAP_DUMP_DIR() (opts.dump_dir.c_str())
#else
#define LOOPMAP_DUMP_ACTIVE() false
#define LOOPMAP_DUMP_DIR() ""
#endif

namespace {

// The full 1..max_steps decode list is the UI's "Decode all passes" mode:
// it decodes every pass the adaptive loop actually executes (1..K_stop) and
// must stop when the stopping rule fires instead of refining to max_steps.
bool loopmap_decode_all_passes(const std::vector<int>& decode, int max_steps) {
    return max_steps >= 1 && (int)decode.size() == max_steps &&
           !decode.empty() && decode.front() == 1 &&
           decode.back() == max_steps;
}

// Metal only: lets Cancel abort an in-flight long-attention graph at the next
// command-buffer boundary (ACV metal patch 0059's acv_wave_run) instead of
// waiting for the whole monolithic refine pass to finish. The abort callback
// is only armed around graphs that take that scheduler: the standard Metal
// encode path assumes n_cb <= 2 when an abort callback is installed, and the
// long-graph scheduler leaves the backend with n_cb > 2. The callback reads
// the thread-bound AICore cancel token, so it is inert outside a cancelable
// run.
void set_metal_abort_callback(ggml_backend_t backend, bool enable) {
    if (backend == nullptr) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg =
            dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) return;
    using Setter = void (*)(ggml_backend_t, ggml_abort_callback, void*);
    auto setter = reinterpret_cast<Setter>(
            ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_metal_set_abort_callback"));
    if (setter == nullptr) return;
    static const auto kAbortCallback = [](void*) -> bool {
        return aicore_cancel_requested() != 0;
    };
    setter(backend, enable ? kAbortCallback : nullptr, nullptr);
}

// Mirror of the Metal backend's acv_node_fa_work gate (src[1] KV length >
// 8192, src[0] query length > 8): only such graphs take the abortable
// acv_run_gui_long_graph scheduler.
bool graph_has_long_fa(ggml_cgraph* gf) {
    if (gf == nullptr) return false;
    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) {
        ggml_tensor* node = ggml_graph_node(gf, i);
        if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) continue;
        if (node->src[0] != nullptr && node->src[1] != nullptr &&
            node->src[1]->ne[1] > 8192 && node->src[0]->ne[1] > 8)
            return true;
    }
    return false;
}

constexpr float kEpsLN = 1e-5f;   // torch nn.LayerNorm default (all LNs here)
constexpr float kFovMin = 0.01f;  // camera activation fov = relu(x) + 0.01

#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
// Every stage dump goes through this helper. The old sites called fopen()
// directly, which made a missing dump directory indistinguishable from a
// real result: fopen returns NULL, most sites logged "dumped" anyway and two
// of them dereferenced the NULL FILE*. The directory is created here and
// only a write that actually landed on disk is reported as dumped.
bool dump_write(const std::string& path, const void* data, size_t nbytes) {
    std::error_code ec;
    const std::filesystem::path parent =
            std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    FILE* fp = fopen(path.c_str(), "wb");
    if (!fp) {
        log_error("dump: cannot open %s: %s", path.c_str(), strerror(errno));
        return false;
    }
    const size_t nw = fwrite(data, 1, nbytes, fp);
    const bool ok = nw == nbytes && fclose(fp) == 0;
    if (!ok) {
        log_error("dump: short write on %s (%zu of %zu bytes)", path.c_str(),
                  nw, nbytes);
    }
    return ok;
}
#endif

// Exact (non-flash) attention over contiguous {dh, T, nh, B} q/k/v: identical
// math to ggml_flash_attn_ext (scale -> softmax over keys -> weighted V sum)
// but F32 softmax/matmul throughout. The CUDA flash kernels convert F32 K/V
// to F16 (~5e-4 relative per call), which deep stacks amplify;
// RuntimeOptions::f32_accuracy routes here instead (CUDA parity mode).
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
    ggml_tensor* scores = ggml_mul_mat(ctx, kf, qf);  // {Tq, Tk, nh*B}
    // Explicit FP32 accumulation/compute: ggml-cuda honors GGML_PREC_F32
    // over the env-wide GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16 override (merged
    // patch), so these two GEMMs run the F32 cuBLAS path on the fast profile.
    ggml_prec_set_acc(scores, GGML_PREC_F32);
    // Fold the attention scale into the softmax op (no separate F32 scale
    // pass over the Tq*Tk*heads score tensor). The softmax kernel multiplies
    // x[col] by scale in the same FP32 multiply before max/exp, so the result
    // stays bit-identical to scale-then-softmax. LOOPMAP_NO_SM_FUSE is the
    // same-binary A/B control arm.
    if (aicore::loopmap_ab_control_enabled("LOOPMAP_NO_SM_FUSE")) {
        scores = ggml_scale(ctx, scores, scale);
        scores = ggml_soft_max(ctx, scores);
    } else {
        scores = ggml_soft_max_ext(ctx, scores, nullptr, scale, 0.0f);
    }
    ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, vf));  // {Tk, dh, m}
    ggml_tensor* o = ggml_mul_mat(ctx, vt, scores);  // {dh, Tq, nh*B}
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_reshape_4d(ctx, o, dh, T, nh, B);
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));  // {dh, nh, T, B}
    return ggml_reshape_3d(ctx, o, dh * nh, T, B);
}

// Dispatch: flash by default (exact on CPU/Vulkan already); exact F32
// attention under RuntimeOptions::f32_accuracy (CUDA parity mode).
ggml_tensor* attention_out(ggml_context* ctx,
                           ggml_tensor* q,
                           ggml_tensor* k,
                           ggml_tensor* v,
                           float scale,
                           bool f32_accuracy) {
    if (f32_accuracy) return exact_attention_core(ctx, q, k, v, scale);
    ggml_tensor* o =
            ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
    // Owner marker read by the CUDA F32-VKQ flash-attention selector; no
    // other task sets it, so the LoopMap-only kernel path stays isolated.
    ggml_set_name(o, "loopmap.attn");
    return o;
}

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

// ggml_rope_multi(VISION) position ids. Four int32 per token in [t, h, w, e]
// order; the y axis goes into the `t` slot and the x axis into the `h` slot
// because sections[0] is the first section the VISION shader reads from
// rope_data_pos[i2] and sections[1] from rope_data_pos[i2 + ne02].
// ggml rope takes int32 positions, so the angle 2*pi*c is carried pre-scaled
// by 2^kRopePosShift and freq_scale divides the scale back out. The prefix
// rows (cls / storage / camera+register) keep 0, i.e. theta = 0 -> identity.
static constexpr int kRopePosShift = 20;

void build_rope_pos(int Hp,
                    int Wp,
                    int prefix_rows,
                    std::vector<int32_t>& out) {
    const int T = prefix_rows + Hp * Wp;
    const double max_hw = std::max(Hp, Wp);
    const double scale = (double)(1 << kRopePosShift);
    out.assign((size_t)4 * T, 0);
    for (int h = 0; h < Hp; h++) {
        for (int w = 0; w < Wp; w++) {
            const double ch = 2.0 * ((h + 0.5) / max_hw) - 1.0;
            const double cw = 2.0 * ((w + 0.5) / max_hw) - 1.0;
            const int i = prefix_rows + h * Wp + w;
            out[(size_t)i] = (int32_t)std::llround(2.0 * M_PI * ch * scale);
            out[(size_t)i + T] = (int32_t)std::llround(2.0 * M_PI * cw * scale);
        }
    }
}

// ggml rope computes theta = pos * base^(-2j/n_dims) / ff[j], i.e. an exact
// geometric series; build_rope_rows divides by the checkpoint's own periods,
// which are F16-rounded. ff carries the ratio so both agree.
void build_rope_ff(int D_head,
                   const float* periods_ckpt,
                   std::vector<float>& out) {
    const int D4 = D_head / 4;
    out.assign((size_t)(D_head / 2), 1.0f);
    for (int j = 0; j < D4; j++) {
        const double exact = std::pow(100.0, (double)j / (double)D4);
        const float ff = (float)((double)periods_ckpt[j] / exact);
        out[(size_t)j] = ff;
        out[(size_t)j + D4] = ff;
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

// W8A16 trunk weight filter (loopmap.models.weight_quantization):
// per-channel symmetric int8 storage for the nn.Linear weights inside
// image_encoder (bb.blocks.*) and aggregator (agg.frame.*, agg.inter.*),
// keeping patch_embed, token_fusion, camera_head, dense_head, norms and
// special tokens in full precision. The converter splits qkv into q/k/v and
// folds LinearKMaskedBias masks, so the exact linear weight suffixes are
// q/k/v/proj/fc1/fc2; qkv is accepted too for an unsplit export.
bool is_w8a16_weight_name(const std::string& name) {
    static const char* kPrefixes[] = {"bb.blocks.", "agg.frame.", "agg.inter."};
    bool prefix = false;
    for (const char* p : kPrefixes) {
        if (name.rfind(p, 0) == 0) {
            prefix = true;
            break;
        }
    }
    if (!prefix) return false;
    static const char* kSuffixes[] = {".attn.q.weight",    ".attn.k.weight",
                                      ".attn.v.weight",    ".attn.qkv.weight",
                                      ".attn.proj.weight", ".mlp.fc1.weight",
                                      ".mlp.fc2.weight"};
    for (const char* s : kSuffixes) {
        const size_t n = strlen(s);
        if (name.size() > n && name.compare(name.size() - n, n, s) == 0)
            return true;
    }
    return false;
}

// Quantize one row of `n` weights to per-channel symmetric INT8 (scale in
// fp32). Mirrors quantize_linear_module_w8a16:
//   absmax = max(|w|).clamp_min(1e-8)
//   scale  = absmax / 127
//   q      = round(w * (127 / absmax)).clamp(-127, 127)
// std::nearbyintf uses the default round-to-nearest-even mode, matching
// torch.round.
void w8a16_quant_row(const float* src, int64_t n, int8_t* q, float* scale) {
    float absmax = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        const float a = std::fabs(src[i]);
        if (a > absmax) absmax = a;
    }
    absmax = std::max(absmax, 1e-8f);
    *scale = absmax / 127.0f;
    const float inv = 127.0f / absmax;
    for (int64_t i = 0; i < n; i++) {
        float v = std::nearbyintf(src[i] * inv);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        q[i] = (int8_t)v;
    }
}

// Dequantized form used by the staging-time fallback: q * scale, matching
// upstream _dequantize_int8_rows.
void w8a16_dequant_row(const float* src, int64_t n, float* dst) {
    std::vector<int8_t> q((size_t)n);
    float scale = 0.0f;
    w8a16_quant_row(src, n, q.data(), &scale);
    for (int64_t i = 0; i < n; i++) dst[i] = (float)q[(size_t)i] * scale;
}

}  // namespace

// One decoded refinement pass.
struct LoopMapPass {
    std::vector<float> pose_enc;         // {S, 9}
    std::vector<float> camera_to_world;  // {S, 4, 4} row-major, rel. to view 0
    std::vector<float> intrinsics;       // {S, 3, 3} row-major (pixels)
    std::vector<float> depth;            // {S, H, W}
    std::vector<float> points;           // {S, H, W, 3}
};

struct LoopMapOutputs {
    std::map<int, LoopMapPass> passes;
    int stop_step = 0;
    bool stopped = false;
    int executed_steps = 0;
    std::vector<float> signals;
    // Wall-clock ms of every executed refinement pass (execution order),
    // aligned with pass_timing_steps. Includes the stopping-rule readback and
    // any decode performed on that pass; the aggregate timing_ms keys keep
    // the upstream meta.json contract.
    std::vector<int> pass_timing_steps;
    std::vector<double> pass_ms;
    int out_h = 0;
    int out_w = 0;
    std::map<std::string, double> timing_ms;
    // Resident weight accounting: total staged backend buffer, the W8A16
    // trunk bytes actually staged as INT8, and the F16-equivalent size of
    // those weights so hosts can quantify the saving.
    size_t weights_buffer_bytes = 0;
    size_t w8a16_resident_bytes = 0;
    size_t w8a16_f16_bytes = 0;
    // Device free/total memory sampled after graph construction (0/0 when
    // the backend does not report it).
    size_t device_free_bytes = 0;
    size_t device_total_bytes = 0;

    const LoopMapPass* primary() const {
        auto it = passes.find(stop_step);
        return it == passes.end() ? nullptr : &it->second;
    }
};

// The vggt-omega builder: one implementation of the IGraphBuilder registry
// interface (see src/graph_builder.hpp). New architectures (vggt original,
// pi3, ...) add their own Impl + RegisterBuilder in a sibling file.
struct LoopMapImpl final : IGraphBuilder {
    static constexpr int kPrefixBB = 5;  // 1 cls + 4 storage tokens

    const GGUFModel* m = nullptr;
    Backend be;
    int S = 0, H = 0, W = 0;
    int Hp = 0, Wp = 0;
    int C = 0;
    // Head counts are PER MODULE, not global: the DINOv3 encoder hardcodes 16
    // heads, the aggregator takes the checkpoint's `num_heads`, and the camera
    // trunk hardcodes 16 heads over 2C channels. They only coincide on the
    // released checkpoint (1024/16/16); the tiny test model has 16 / 4 / 16.
    int nh_bb = 0, dh_bb = 0;    // image encoder
    int nh_agg = 0, dh_agg = 0;  // aggregator frame + inter-frame blocks
    int nh_cam = 0, dh_cam = 0;  // camera-head trunk (dim = 2C)
    int P = 0;                   // patch tokens per view
    int Nbb = 0;                 // backbone tokens per view (5 + P)
    int Nagg = 0;                // aggregator tokens per view (1 + nreg + P)
    int Ncr = 0;                 // camera+register tokens per view (1 + nreg)

    // staged weights (single backend buffer)
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::map<std::string, ggml_tensor*> wt;
    // Graph-build bookkeeping for CUDA F16 linear inputs: the base MUL_MAT
    // output of the most recent lin() and the previous block's fc2 raw output
    // (attached as a non-semantic CPY src[2] dependency so gallocr keeps the
    // raw buffer alive until the fused F16 write, preventing unsafe aliasing).
    mutable ggml_tensor* last_lin_raw_ = nullptr;
    mutable ggml_tensor* pending_fc2_raw_ = nullptr;
    // W8A16 resident Q8_0 weights store only the exact int8 payload (block
    // d = 1); the per-output-channel F32 scale lives in a side tensor attached
    // through ggml_mul_mat_ext so dequantization matches the upstream F32
    // scale instead of Q8_0's fp16 block scale.
    std::map<std::string, ggml_tensor*> w8_scale_wt;
    // Staging/quantization accounting (reported in LoopMapOutputs and logs).
    size_t weights_buffer_bytes_ = 0;
    size_t w8a16_resident_bytes_ = 0;
    size_t w8a16_f16_bytes_ = 0;
    // non-null: wt points into this runtime's buffer (shared-weights
    // constructor); wctx/wbuf stay null so only the owner frees them
    const LoopMapImpl* weights_from = nullptr;

    // ---- three graphs (see the file header) ----
    // ENCODE: images -> x_0 (patch tokens + camera/register tokens)
    ggml_context* gctx_enc = nullptr;
    ggml_gallocr_t galloc_enc = nullptr;
    ggml_cgraph* graph_enc = nullptr;
    ggml_context* ictx_enc = nullptr;  // static inputs (own buffer)
    ggml_backend_buffer_t ibuf_enc = nullptr;
    // REFINE: [x_0, z] -> taps + z' + signal
    ggml_context* gctx_ref = nullptr;
    ggml_gallocr_t galloc_ref = nullptr;
    ggml_cgraph* graph_ref = nullptr;
    ggml_context* ictx_ref = nullptr;
    ggml_backend_buffer_t ibuf_ref = nullptr;
    // DECODE: taps -> pose_enc + depth
    ggml_context* gctx_dec = nullptr;
    ggml_gallocr_t galloc_dec = nullptr;
    ggml_cgraph* graph_dec = nullptr;
    ggml_context* ictx_dec = nullptr;
    ggml_backend_buffer_t ibuf_dec = nullptr;
    // Persistent state (own buffer, never owned by a gallocr pool): written
    // in-graph by ggml_cpy and read as a leaf by the next graph.
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    ggml_tensor* st_x0 = nullptr;      // {C, Nagg, S}
    ggml_tensor* st_latent = nullptr;  // {C, Nagg, S}
    ggml_tensor* st_tap[4] = {nullptr, nullptr, nullptr,
                              nullptr};  // {2C, Nagg, S}

    ggml_tensor* in_images = nullptr;  // {W, H, 3, S}   (encode)
    ggml_tensor* in_mean = nullptr;    // {1,1,3,1}
    ggml_tensor* in_std = nullptr;     // {1,1,3,1}
    ggml_tensor* in_cos_bb = nullptr;  // {dh, nh, Nbb, S}
    ggml_tensor* in_sin_bb = nullptr;
    ggml_tensor* in_cos_agg = nullptr;  // {dh, nh, Nagg, S} (refine)
    ggml_tensor* in_sin_agg = nullptr;
    // ggml_rope_multi(VISION) operands: 4 int32 position ids per token
    // ([t, h, w, e]) and the per-pair theta divisors that turn ggml's
    // base^(-2i/n_dims) series into the checkpoint's F16-rounded periods.
    ggml_tensor* in_rope_pos_bb = nullptr;   // {4*Nbb}
    ggml_tensor* in_rope_pos_agg = nullptr;  // {4*Nagg}
    ggml_tensor* in_rope_ff_bb = nullptr;    // {dh_bb/2}
    ggml_tensor* in_rope_ff_agg = nullptr;   // {dh_agg/2}
    ggml_tensor* in_gate =
            nullptr;  // {1,1,1,1} 0 = pass 1 (no fusion), 1 = fused
    ggml_tensor* in_gate_x0 =
            nullptr;                // {1,1,1,1} 1 = pass 1, 0 = later passes
    ggml_tensor* in_one = nullptr;  // {1,1,1,1}     (decode)
    ggml_tensor* in_fov_min = nullptr;  // {1,1,1,1}
    ggml_tensor* uv_dp[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    ggml_tensor* out_patches = nullptr;  // encoder patch tokens (dump point)
    ggml_tensor* out_signal =
            nullptr;                   // {1,1,1,1} stopping signal of this pass
    ggml_tensor* out_pose = nullptr;   // {9, S}
    ggml_tensor* out_depth = nullptr;  // {W, H, 1, S}

    // host caches for the shape-derived graph inputs
    std::vector<float> host_cos_bb, host_sin_bb, host_cos_agg, host_sin_agg;
    // half-width copies of the aggregator rope tables: rope_apply needs only
    // the first dh/2 columns of each row, and staging them directly removes
    // two of the four cont() calls of every rope call (2 calls per frame
    // block, 24 frame blocks, 11 passes = 1056 cont()s per inference).
    std::vector<float> host_cos_agg_h, host_sin_agg_h;
    std::vector<int32_t> host_rope_pos_bb, host_rope_pos_agg;
    std::vector<float> host_rope_ff_bb, host_rope_ff_agg;
    std::vector<float> host_uv_dp[5];
    double build_ms = 0.0;  // weights staging + graph build (set by ctor)
    // explicit runtime switches (dump_dir / dot_path — see RuntimeOptions);
    // read by the LOOPMAP_DUMP_ACTIVE/LOOPMAP_DUMP_DIR macros below, so every
    // dump site must stay inside an Impl member function
    RuntimeOptions opts;
    bool oom = false;
    std::string io_error;
    // Set when a chunked-schedule graph compute failed or was aborted; the
    // run loops bail out before reading tensors left by a failed submission.
    bool me_failed = false;
    bool me_aborted = false;
    LoopProgressCallback loop_progress_cb = nullptr;
    void* loop_progress_user = nullptr;

    // Exact-F32 attention is only needed where the flash kernels are not
    // F32-exact: CUDA converts F32 K/V to F16 inside the flash kernels.
    // CPU flash is F32 math; Vulkan flash under the f32-accuracy env knobs
    // is F32-exact too. Backend identity comes from the shared capability
    // predicates so every staging/op decision matches the canonical lease
    // device names ("cuda", "vulkan", "metal", "CPU").
    bool backend_is_cuda() const { return be.is_cuda(); }
    bool backend_is_vulkan() const { return be.is_vulkan(); }
    bool f32_attn() const { return opts.f32_accuracy && backend_is_cuda(); }

    // Metal staging/attention alignment. The Metal patch manifest carries
    // acv_linear_f16 / acv_linear_f32, the F16 norm kernels and the F16/F32
    // fa_steel paths, so the F32-accuracy profile (official default) keeps
    // F32 activations with F32-staged legacy-quant weights, while the W8A16
    // trunk weights are staged F16 in BOTH profiles (the non-tensor mul_mm
    // f32_f32 kernel rounds its operands to half for simdgroup MMA anyway,
    // so F16 weight storage only halves the weight reads; measured
    // bit-identical: same PLY sha256, weights buffer 4.58 -> 2.77 GB). The
    // fast profile (f32_accuracy=0) also casts flash-attention K/V to F16
    // and runs the aggregator blocks as a native F16 island.
    bool metal_fast() const { return be.is_metal() && !opts.f32_accuracy; }
    // Metal fast-profile F16 activation island (plain single-tile refine
    // graph only). Every op has a native F16 Metal kernel in the patch chain
    // (acv_linear_f16, F16 norm + fused norm*mul*add, F16 rope_vision,
    // fa_steel F16/F16/F16, F16 gelu_erf), so unlike the CUDA F16 island
    // there is no per-block cast: the CUDA lesson (mul_mat dst always F32 +
    // F32-only norm) does not apply on Metal. LOOPMAP_NO_METAL_F16_ACT is the
    // same-binary A/B control arm.
    bool metal_f16_act() const {
        if (!metal_fast() || uses_chunked_schedule() ||
            opts.sequence_parallel > 1)
            return false;
        return !aicore::loopmap_ab_control_enabled(
                "LOOPMAP_NO_METAL_F16_ACT");
    }
    // F16 storage target for fast-profile staging (CUDA/Vulkan F16 GEMM or
    // Metal fast path). W8A16 resident Q8_0 stays gated on f16_gemm() because
    // the consumer is the CUDA/Vulkan ggml_mul_mat_ext kernel.
    bool f16_fast_storage() const { return f16_gemm() || metal_fast(); }

    // The chunked memory-efficient graph inventory is used by both the
    // memory-efficient schedule and the accelerated path (upstream's
    // accelerated path runs through its own chunked schedule even when
    // memory_efficient="off", using unchunked_memory_for_tokens).
    //
    // When the resolved geometry fits in ONE frame chunk and ONE query chunk
    // and no host offload/sparse/sequence-parallel path is active, the
    // chunked inventory is mathematically identical to the plain three-graph
    // schedule but pays a per-layer graph-dispatch tax. Use the plain
    // inventory for that single-tile case: it keeps the default auto schedule
    // (balanced dense) while removing the dispatch tax.
    // LOOPMAP_NO_SINGLE_TILE is the same-binary A/B control.
    bool single_tile_plain() const {
        if (S <= 0 || Nagg <= 0 || P < 0) return false;
        if (opts.sequence_parallel > 1 || sp_rank >= 0 || sp_size > 1)
            return false;
        if (!opts.memory_efficient && !opts.accelerated) return false;
        if (aicore::loopmap_ab_control_enabled("LOOPMAP_NO_SINGLE_TILE"))
            return false;
        // Explicit camera/none retention only exists in the chunked inventory.
        if (opts.retained_outputs == 1 || opts.retained_outputs == 2)
            return false;
        const long long global_tokens = (long long)S * (long long)Nagg;
        // The plain inventory's exact-F32 CUDA attention materializes the
        // full global score tensor ((S*Nagg)^2 * nh_agg * 4 bytes). At long
        // sequences that alone exceeds the chunked inventory's flash path
        // (e.g. S=24 at 512x336 needs ~17 GiB and OOMs a 24 GiB card with the
        // staged weights resident). Keep the plain fast path for the
        // geometries it fits and fall back to the chunked inventory beyond
        // a 10 GiB score budget.
        if (f32_attn()) {
            const double n = (double)global_tokens;
            const double score_bytes =
                    n * n * (double)nh_agg * (double)sizeof(float);
            if (score_bytes > 10.0 * 1024.0 * 1024.0 * 1024.0) return false;
        }
        if (opts.accelerated &&
            (opts.dense_token_threshold == 0 ||
             global_tokens > (long long)opts.dense_token_threshold))
            return false;  // sampled global attention needs the ME inventory
        if (opts.memory_efficient) {
            if (opts.chunk_tokens > 0) {
                const int fc = std::max(1, opts.chunk_tokens / Nagg);
                if (fc < S) return false;  // >1 frame chunk
                if (global_tokens > opts.chunk_tokens)
                    return false;  // >1 query chunk
            }
            if (opts.host_offload_above_patches >= 0 &&
                (long long)S * P > opts.host_offload_above_patches)
                return false;  // host-offloaded state needs the ME inventory
        }
        return true;
    }

    bool uses_chunked_schedule() const {
        return (opts.memory_efficient || opts.accelerated) &&
               !single_tile_plain();
    }

    // CUDA fast single-tile can feed GEMMs from F16 activations directly
    // (norm/gelu outputs are already rounded to F16 by cuBLAS's src1
    // conversion) and let the fused CUDA kernels write the F16 copy in the
    // same pass. This removes ~2000 standalone F32->F16 conversion kernels
    // per inference while keeping the exact same F16 bits entering the GEMMs.
    // LOOPMAP_NO_CUDA_F16_LINEAR is the same-binary A/B control arm.
    bool cuda_f16_linear() const {
        if (!backend_is_cuda() || opts.f32_accuracy) return false;
        if (aicore::loopmap_ab_control_enabled("LOOPMAP_NO_CUDA_F16_LINEAR"))
            return false;
        return single_tile_plain();
    }

    // CUDA fast F16-accumulate linears (the agg./cam. skip set) can have the
    // GEMM write its F16 result straight into the graph tensor and leave the
    // F16->F32 conversion to an explicit CPY node. The fused post-GEMM
    // consumers absorb that CPY and read the F16 values directly (converting
    // in-register), which removes both the cuBLAS dst_temp conversion kernel
    // and the F32 intermediate traffic. If a fusion does not match, the CPY
    // node executes normally. LOOPMAP_NO_CUDA_F16_RAW is the A/B control.
    bool cuda_f16_raw_linear() const {
        if (!backend_is_cuda() || opts.f32_accuracy) return false;
        if (!f16_gemm() || f16_act()) return false;
        if (!single_tile_plain()) return false;
        if (aicore::loopmap_ab_control_enabled("LOOPMAP_NO_CUDA_F16_RAW"))
            return false;
        // The pinned ggml 0.27 F16 cuBLAS path already writes F32 directly on
        // Ampere+ (prefer_f32_output), so a raw F16 output only adds a
        // conversion/rounding pass. Keep it as an explicit A/B opt-in.
        if (!aicore::loopmap_ab_control_enabled("LOOPMAP_CUDA_F16_RAW"))
            return false;
        return true;
    }

    // Exact (mul_mat/softmax) attention for the encoder blocks on the CUDA
    // fast profile. The flash kernel (mma-f16) rounds Q, K and V to F16,
    // which is the dominant encoder error in the fast profile (dump: b0
    // attention output 2.4e-3 relative vs 1.3e-4 in the parity profile).
    // The encoder's 24 blocks run ONCE per inference over S frames, so the
    // exact path costs ~13 ms total; exact attention in the recurrent
    // aggregator costs ~10x that and is not used.
    //   LOOPMAP_NO_CUDA_EXACT_ATTN           OFF control arm
    //   LOOPMAP_CUDA_EXACT_ATTN_PREFIXES     override the {"bb."} prefix set
    //                                        (comma separated, "none" = none)
    bool exact_attn_here(ggml_tensor* w) const {
        if (!backend_is_cuda() || opts.f32_accuracy) return false;
        if (!w || !w->name[0]) return false;
        return std::string(w->name).rfind("bb.", 0) == 0;
    }

    // Exact-F32 cublas compute for the camera-head linears on the CUDA fast
    // profile. The global GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16 knob applies to
    // every cublas call, including the camera head; a mul_mat marked with
    // GGML_PREC_F32 is exempt (patch 0005) and runs the F32 path even when the
    // weight is F16. Leaving the camera head on F16 moved the official ETH3D
    // pose_auc_5 from 89.846 (torch f32/TF32-off) to 86.615 (a 3.2-point
    // threshold gap); marking it restores 89.69 at ~1 ms cost.
    //   LOOPMAP_CUDA_F32_GEMM_PREFIXES  override the prefix list ("none" off)
    //   LOOPMAP_NO_CUDA_F32_HEAD        same-binary OFF control arm
    bool cuda_f32_gemm_hit(ggml_tensor* w) const {
        if (!backend_is_cuda() || opts.f32_accuracy) return false;
        return w && w->name[0] && std::string(w->name).rfind("cam.", 0) == 0;
    }

    // FP32 accumulation for the Vulkan flash-attention softmax/score path on
    // the fast profile. ggml-vulkan picks the f16-accumulate flash shader
    // whenever the dst's prec is DEFAULT (ggml_vk_flash_attn: f32acc = ... ||
    // !prec_allows_f16acc); ggml_prec_set_acc(dst, GGML_PREC_F32) selects the
    // f32acc variant, which makes ACC_TYPE float for the score/softmax math.
    // The output accumulator O_TYPE stays FLOAT_TYPE (float16_t in the fp16
    // shaders); only the parity profile's GGML_VK_DISABLE_F16 switches the
    // whole shader to float. Costs ~1 ms over 11 passes. LOOPMAP_NO_FA_ACC32
    // is the same-binary OFF control arm.
    bool fa_acc32() const {
        if (opts.f32_accuracy) return false;  // exact_attention_core already
        return backend_is_vulkan();
    }

    // ---- fast-profile F16 GEMM island (CUDA + Vulkan) ----
    // ggml 1.2.0 pins every cuBLAS handle to TF32 (patch 0001 restores the
    // knob) AND derives the cuBLAS compute type from src0's type, so an F16
    // GGUF tier whose weights are widened to F32 at staging (the default, kept
    // so the f16 tier stays bit-identical to f32) runs s1688gemm at a 10-bit
    // mantissa while the official torch arm runs bf16 on tensor cores. On
    // Vulkan the same widening costs the coopmat F16 path outright.
    //
    // Two knobs close that gap, and BOTH are needed on CUDA (S=2 @ 336x512,
    // 11 passes, RTX 4090, same binary):
    //   base                                   970.8 ms
    //   GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16      460.8 ms   (GEMM only)
    //   + F16-native weight staging            406.5 ms   (src0 already F16, so
    //                                                     no per-call convert)
    //   F16-native staging alone              1016.8 ms   (compute type is
    //   still
    //                                                     derived from src0,
    //                                                     and this path is
    //                                                     slower)
    // i.e. 2.39x, and the f16 tier moves from 0.40x to 0.96x of the official
    // torch CUDA bf16 arm. On Vulkan the staging alone is the lever (691.0 ->
    // 567.0 ms). LOOPMAP_F16_GEMM_ACC32 (patch 0005) is NOT used: FP32
    // accumulation costs 460.7 vs 406.5 ms, because on GeForce silicon
    // FP16-with-FP32-accumulate runs at the TF32 rate.
    //
    // LOOPMAP_NO_F16_GEMM (set, even empty) is the same-binary A/B control arm.
    bool f16_gemm() const {
        if (opts.f32_accuracy) return false;
        // Metal is intentionally excluded: the metal patch manifest carries
        // no LoopMap W8A16 / F16-GEMM kernels (0029/0032/0033 are CUDA and
        // Vulkan only), so Metal keeps the generic F32 staging path.
        return backend_is_cuda() || backend_is_vulkan();
    }

    // Pre-halved rope tables (GPU fast path only). The memory-efficient
    // schedule indexes in_cos_agg with a full-width view, so it keeps the
    // full table. LOOPMAP_NO_ROPE_HALF is the same-binary A/B control arm.
    bool rope_half() const {
        if (opts.f32_accuracy || uses_chunked_schedule() ||
            opts.sequence_parallel > 1)
            return false;
        return backend_is_cuda() || backend_is_vulkan();
    }

    // ggml_rope_multi(VISION) instead of the nine-node rotate-half chain.
    // LoopMap's 2-D axial rope IS ggml's VISION rope with sections
    // {D/4, D/4, 0, 0}: the row layout [Ah|Aw|Ah|Aw] is exactly the NEOX pair
    // order the VISION shader applies, theta_j = pos * base^(-2j/n_dims) with
    // base = 100 reproduces periods_j = 100^(2j/(D/2)), and the prefix rows are
    // identity because their position id is 0. The position ids have to be
    // int32, so they carry 2^kRopePosShift * 2*pi*c and freq_scale divides the
    // 2^kRopePosShift back out.
    //   9 dispatches -> 1 per rope call (2 per frame block, 24 frame blocks,
    //   11 passes + the 24-block encoder).
    // LOOPMAP_NO_ROPE_NATIVE is the same-binary A/B control arm.
    bool rope_native() const {
        if (uses_chunked_schedule() || opts.sequence_parallel > 1) return false;
        return true;
    }

    // LayerScale folded into the projection weights (see stage_weights).
    // LOOPMAP_NO_LS_FOLD is the same-binary A/B control arm.
    //
    // VULKAN ONLY. On CUDA the fold is numerically unsafe, and the reason is
    // NOT the accumulator. ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16> routes
    // the GEMM result through an F16 temporary (dst_temp, cu_data_type =
    // CUDA_R_16F) unless prefer_f32_output is set, and on cc 8.9 it is not
    // (only Volta / RDNA4 / CDNA take that branch). So every F16-compute GEMM
    // output is capped at 65504. Folding multiplies the projection output by
    // gamma, and this checkpoint's LayerScale gammas reach 51.3x
    // (bb.blocks.22.mlp.fc2), so the folded GEMM overflows to inf where the
    // unfolded one — whose GEMM output is the UNSCALED W.x, scaled by gamma
    // afterwards in F32 — never does. Measured 2026-12-13, f16 GGUF, CUDA,
    // --max-steps 1 --no-f32-accuracy:
    //   GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16 + fold -> "camera decode: non-finite
    //                                              depth", pass 1, exit 1
    //   GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 + fold -> exit 0
    //   LOOPMAP_F16_GEMM_ACC32=1        + fold   -> exit 1 (FP32 accumulation
    //                                              does NOT help: the OUTPUT is
    //                                              still the F16 temp)
    //   LOOPMAP_NO_LS_FOLD=1            + f16     -> exit 0
    // Vulkan has no such ceiling — ggml_prec_set_acc(r, GGML_PREC_F32) makes
    // f16acc false and the shader writes the F32 dst directly — so it keeps
    // the fold. LOOPMAP_CUDA_LS_FOLD re-enables the broken CUDA path purely so
    // the A/B record can be reproduced from this binary.
    bool ls_fold() const {
        if (opts.f32_accuracy) return false;
        // W8A16 quantizes the trunk weights per output channel; keep the
        // upstream (unfolded) algebra so quantized weights are not rescaled
        // and rounded a second time.
        if (opts.quantize_weights) return false;
        return backend_is_vulkan();
    }

    // Fused q/k/v staging: three GEMMs of width C become one of width 3C (see
    // stage_weights). LOOPMAP_NO_QKV_FUSION is the same-binary A/B control arm.
    bool qkv_fusion() const {
        if (opts.f32_accuracy) return false;
        // The chunked inventory's global block projects K/V and Q in separate
        // phases and therefore needs the three split tensors anyway. Building
        // the fused copy there would stage the W8A16 trunk twice (the fused
        // QKV copy alone is huge on the f16 tier), with no GEMM reuse.
        if (uses_chunked_schedule()) return false;
        return backend_is_cuda() || backend_is_vulkan();
    }

    // ---- F16 activation island (plain refine graph, CUDA) ----
    // MEASURED AND REJECTED as a default (kept as an opt-in experiment, and
    // kept here because the reason it loses is the same reason a naive "cast
    // the activation" trick loses):
    //   F32 activations + F16 GEMM   419.9 ms
    //   F16 activations + F16 GEMM   506.7 ms   (q8_0: 410.2 -> 529.9 ms)
    // The estimate from the profile said the island should win ~88 ms, because
    // every elementwise op of a block would move half the bytes. It does not,
    // for two reasons that are structural in ggml, not tunable:
    //   * ggml_mul_mat's dst is ALWAYS F32, so each of the 6 linears of a block
    //     pays a cast OUT (3168 per inference) instead of the cuBLAS path's
    //     cast IN, which it folds into the GEMM;
    //   * ggml_norm is F32-only, so each of the 2 LayerNorms pays a cast IN and
    //     a cast OUT (2112 per inference).
    // 5808 casts against 3168, i.e. the island ADDS 2640 memory passes of
    // 8.3 MB. The bandwidth it saves on add/mul/gelu is smaller than that.
    //
    // LOOPMAP_F16_ACT (set, even empty) turns it on for the A/B.
    bool f16_act() const { return false; }
    ggml_type act_type() const {
        // The chunked / sequence-parallel schedules build their own graphs and
        // their own state, so the island is restricted to the plain refine
        // graph (their frame/global/register layers index views in F32 bytes).
        if (!(f16_act() || metal_f16_act()) || uses_chunked_schedule() ||
            opts.sequence_parallel > 1)
            return GGML_TYPE_F32;
        return GGML_TYPE_F16;
    }

    // Upload a host f32 vector into a tensor that may be staged in the
    // activation dtype. The rope tables are read by EVERY aggregator block, so
    // casting them inside rope_apply would cost more than the island saves.
    static void upload_as(ggml_tensor* t, const std::vector<float>& v) {
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(v.size());
            for (size_t i = 0; i < v.size(); i++)
                h[i] = ggml_fp32_to_fp16(v[i]);
            ggml_backend_tensor_set(t, h.data(), 0,
                                    h.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        }
    }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
    mutable std::vector<ggml_tensor*> dbg_nodes;  // dumped after stage 1
    mutable std::vector<std::string> dbg_names;
    mutable std::vector<ggml_tensor*> dbg_nodes_late;  // dumped after stage 3
    mutable std::vector<std::string> dbg_names_late;
    // only the FIRST rope call of a graph dumps, so `cpp_rope_x` is the
    // encoder block 0 rope and `cpp_agg_rope_x` the aggregator frame block 0
    // rope instead of whichever block happened to run last
    mutable int dbg_rope_calls = 0;
    mutable std::string dbg_rope_tag = "cpp";
    // The build-time queues above are shared by all three graphs, so each
    // graph harvests its own into a private list as soon as it is built:
    // otherwise the decode build (last) would overwrite the encoder's and the
    // refiner's nodes before run() ever flushes anything.
    enum DumpStage{DUMP_ENC = 0, DUMP_REF = 1, DUMP_DEC = 2};
    std::vector<ggml_tensor*> dbg_enc_nodes, dbg_ref_nodes, dbg_dec_nodes;
    std::vector<std::string> dbg_enc_names, dbg_ref_names, dbg_dec_names;
    void dump_harvest(DumpStage st) {
        std::vector<ggml_tensor*>& n = st == DUMP_ENC   ? dbg_enc_nodes
                                       : st == DUMP_REF ? dbg_ref_nodes
                                                        : dbg_dec_nodes;
        std::vector<std::string>& s = st == DUMP_ENC   ? dbg_enc_names
                                      : st == DUMP_REF ? dbg_ref_names
                                                       : dbg_dec_names;
        n = std::move(dbg_nodes);
        s = std::move(dbg_names);
        n.insert(n.end(), dbg_nodes_late.begin(), dbg_nodes_late.end());
        s.insert(s.end(), dbg_names_late.begin(), dbg_names_late.end());
        dbg_nodes.clear();
        dbg_names.clear();
        dbg_nodes_late.clear();
        dbg_names_late.clear();
    }
    // Write one stage's tensors under dump_dir/<sub>/ (the encoder, each
    // refine pass and each decode pass stay apart; the file names are
    // unchanged). The same graph runs once per pass, so every pass is dumped.
    void dump_flush(const char* sub, DumpStage st) {
        if (!LOOPMAP_DUMP_ACTIVE()) return;
        const std::string root = std::string(LOOPMAP_DUMP_DIR()) + "/" + sub;
        std::vector<ggml_tensor*>& nodes = st == DUMP_ENC   ? dbg_enc_nodes
                                           : st == DUMP_REF ? dbg_ref_nodes
                                                            : dbg_dec_nodes;
        std::vector<std::string>& names = st == DUMP_ENC   ? dbg_enc_names
                                          : st == DUMP_REF ? dbg_ref_names
                                                           : dbg_dec_names;
        for (size_t i = 0; i < nodes.size() && i < names.size(); i++) {
            ggml_tensor* t = nodes[i];
            if (!t || !t->data) {
                log_error("dump: %s has no data (not part of this graph)",
                          names[i].c_str());
                continue;
            }
            const size_t nb = ggml_nbytes(t);
            std::vector<uint8_t> buf(nb);
            ggml_backend_tensor_get(t, buf.data(), 0, nb);
            const std::string base =
                    std::filesystem::path(names[i]).filename().string();
            dump_write(root + "/" + base, buf.data(), nb);
        }
    }
    // Each graph collects only its own nodes, so call this before building one.
    void dump_reset(const char* rope_tag) {
        dbg_nodes.clear();
        dbg_names.clear();
        dbg_nodes_late.clear();
        dbg_names_late.clear();
        dbg_rope_calls = 0;
        dbg_rope_tag = rope_tag;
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

    // Optional lookup (the fused q/k/v weight exists only when staging built
    // it): no error when absent.
    ggml_tensor* find_opt(const std::string& name) const {
        auto it = wt.find(name);
        return it == wt.end() ? nullptr : it->second;
    }

    // Cast helper for the activation island: a no-op when the tensor already
    // has the requested dtype, so every F32 path stays byte-identical.
    static ggml_tensor* to_dt(ggml_context* ctx, ggml_tensor* t, ggml_type dt) {
        return t->type == dt ? t : ggml_cast(ctx, t, dt);
    }

    // LayerNorm. ggml_norm is F32-only, so inside the F16 island this pays one
    // cast in and one cast out; the island still wins because every OTHER
    // elementwise op of the block then runs at half the bandwidth.
    ggml_tensor* ln(ggml_context* ctx,
                    ggml_tensor* x,
                    ggml_tensor* nw,
                    ggml_tensor* nb,
                    float eps = kEpsLN,
                    ggml_type dt = GGML_TYPE_F32) const {
        // Metal F16 island: native F16 norm + F16 affine (the Metal fusion
        // pass collapses this norm*mul*add chain with the same half rounding
        // as the unfused ops). The F32 path below is unchanged.
        if (metal_f16_act() && dt == GGML_TYPE_F16 &&
            x->type == GGML_TYPE_F16 && nw->type == GGML_TYPE_F16 &&
            nb->type == GGML_TYPE_F16) {
            ggml_tensor* norm = ggml_norm(ctx, x, eps);
            ggml_set_name(norm, "loopmap.norm");
            return ggml_add(ctx, ggml_mul(ctx, norm, nw), nb);
        }
        ggml_tensor* norm = ggml_norm(ctx, to_dt(ctx, x, GGML_TYPE_F32), eps);
        // Owner marker read by the Vulkan NORM+MUL+ADD fusion matcher.
        ggml_set_name(norm, "loopmap.norm");
        ggml_tensor* r = ggml_add(ctx, ggml_mul(ctx, norm, nw), nb);
        return to_dt(ctx, r, dt);
    }

    // Select which F16-weight linears take the FP32-accumulating Vulkan
    // pipeline. LOOPMAP_VK_ACC32_PREFIXES=<p1,p2,...> restricts by GGUF weight
    // name prefix ("none" = none); unset/empty = the caller's default set
    // (see vk_acc32_default_hit).
    static bool vk_acc32_default_hit(ggml_tensor* w) {
        if (!w || !w->name[0]) return false;
        const std::string nm(w->name);
        // bb. = encoder linears; cam. = camera head (the F16 accumulator on
        // the camera head cost ~3.2 pose-AUC points on the official ETH3D
        // 2-view protocol; f32acc restores it at ~1 ms cost).
        return nm.rfind("bb.", 0) == 0 || nm.rfind("cam.", 0) == 0;
    }

    // block quants every backend's cpy kernel can dequantize (not K-quants)
    static bool legacy_quant(ggml_type t) {
        return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 ||
               t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 ||
               t == GGML_TYPE_Q5_1;
    }

    // Aggregator parameters consumed by the Metal F16 island blocks (norm and
    // qk-norm affine weights/biases and the LayerScale gammas). Linear weights
    // are staged by the W8A16 / legacy-quant rules instead.
    static bool metal_island_param_hit(const std::string& name) {
        if (name.rfind("agg.frame.", 0) != 0 &&
            name.rfind("agg.inter.", 0) != 0)
            return false;
        if (name.find(".gamma") != std::string::npos) return true;
        if (name.find(".bias") != std::string::npos) return true;
        return name.find("norm") != std::string::npos &&
               name.size() >= 7 &&
               name.compare(name.size() - 7, 7, ".weight") == 0;
    }

    // Metal F32 bias-fused linear on a 2D activation {K, N}: returns the
    // acv_linear_f32 node {M, N} when the Metal custom-op contract holds,
    // otherwise nullptr and the caller keeps its generic mul_mat + bias path.
    ggml_tensor* metal_linear_f32(ggml_context* ctx,
                                  ggml_tensor* w2,
                                  ggml_tensor* x2,
                                  ggml_tensor* b) const {
        if (!be.is_metal() || uses_chunked_schedule() ||
            opts.sequence_parallel > 1 || w2 == nullptr || x2 == nullptr ||
            b == nullptr)
            return nullptr;
        if (x2->type != GGML_TYPE_F32 ||
            (w2->type != GGML_TYPE_F16 && w2->type != GGML_TYPE_F32) ||
            b->type != GGML_TYPE_F32)
            return nullptr;
        const int64_t K = w2->ne[0], M = w2->ne[1], N = x2->ne[1];
        if (x2->ne[0] != K || b->ne[0] != M || b->ne[1] != 1 ||
            b->ne[2] != 1 || b->ne[3] != 1 || K < 64 || (K % 32) != 0 ||
            N <= 8 || (M % 4) != 0)
            return nullptr;
        ggml_tensor* args[3] = {w2, x2, b};
        ggml_tensor* r = ggml_custom_4d(ctx, GGML_TYPE_F32, M, N, 1, 1, args,
                                        3, nullptr, GGML_N_TASKS_MAX, nullptr);
        ggml_set_name(r, "acv_linear_f32");
        if (!ggml_backend_supports_op(be.handle, r)) return nullptr;
        return r;
    }

    ggml_tensor* lin(ggml_context* ctx,
                     ggml_tensor* x,
                     ggml_tensor* w_,
                     ggml_tensor* b,
                     ggml_type dt = GGML_TYPE_F32) const {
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
        // querysplat q8_0 tier, vs none on Vulkan (integer-dot off) where only
        // the weight is rounded. The cast is a gallocr-reused graph temp.
        ggml_tensor* w32 = w_;
        const ggml_tensor* prev_lin_raw = last_lin_raw_;
        const bool w8a16_q8 = opts.quantize_weights &&
                              w_->type == GGML_TYPE_Q8_0 &&
                              is_w8a16_weight_name(w_->name);
        // ---- Metal bias-fused linears ----
        // acv_linear_f32 writes the same non-tensor mul_mm accumulator bits
        // as ggml_mul_mat and adds the F32 bias in the epilogue (one F32
        // addition, bit-identical to MUL_MAT + ADD). acv_linear_f16 (F16
        // island) also fuses the double-rounded F16 bias epilogue. Both
        // reuse the stock 64x32 mul_mm tile.
        if (be.is_metal() && !uses_chunked_schedule() &&
            opts.sequence_parallel <= 1 && !w8a16_q8) {
            const int64_t kn = x->ne[1] * x->ne[2] * x->ne[3];
            const int64_t M = w_->ne[1];
            const int64_t K = w_->ne[0];
            if (metal_f16_act() && dt == GGML_TYPE_F16 && b != nullptr &&
                w_->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16 &&
                x->ne[0] == K && b->ne[0] == M && K >= 64 &&
                (K % 32) == 0 && kn > 8) {
                // F32 inputs (flash-attention output) take the one island
                // cast; every other island linear input is already F16.
                ggml_tensor* xa = to_dt(ctx, x, GGML_TYPE_F16);
                ggml_tensor* x2 = ggml_reshape_2d(ctx, xa, K, kn);
                ggml_tensor* args[3] = {w_, x2, b};
                ggml_tensor* r = ggml_custom_4d(
                        ctx, GGML_TYPE_F16, M, kn, 1, 1, args, 3, nullptr,
                        GGML_N_TASKS_MAX, nullptr);
                ggml_set_name(r, "acv_linear_f16");
                if (ggml_backend_supports_op(be.handle, r))
                    return ggml_reshape_4d(ctx, r, M, x->ne[1], x->ne[2],
                                           x->ne[3]);
            } else if (dt == GGML_TYPE_F32 && b != nullptr &&
                       x->type == GGML_TYPE_F32 && x->ne[0] == K &&
                       b->ne[0] == M) {
                ggml_tensor* x2 = ggml_reshape_2d(ctx, x, K, kn);
                ggml_tensor* r = metal_linear_f32(ctx, w_, x2, b);
                if (r != nullptr)
                    return ggml_reshape_4d(ctx, r, M, x->ne[1], x->ne[2],
                                           x->ne[3]);
            }
        }
        if (w_->type == GGML_TYPE_F16 && be.is_cpu()) {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        } else if (opts.f32_accuracy && legacy_quant(w_->type) &&
                   (be.is_cpu() || backend_is_cuda())) {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        }
        // flatten B to 2D before mul_mat (the f16-weight x 3D-f32 path
        // computes wrong values on the CPU backend)
        const bool f16_src1 = cuda_f16_linear() && x->type == GGML_TYPE_F16;
        ggml_tensor* xa = f16_src1 ? x : to_dt(ctx, x, dt);
        const int64_t kn = xa->ne[1] * xa->ne[2] * xa->ne[3];
        ggml_tensor* x2 = ggml_reshape_2d(ctx, xa, xa->ne[0], kn);
        // NOTE: casting ONLY this activation to F16 (an F32 residual stream
        // with F16 GEMM operands) measured SLOWER on RTX 4090 — the cast costs
        // as much as the GEMM gains. The F16 island is different: the whole
        // block runs in F16, so there is no per-call cast at all, only the
        // one ggml_mul_mat forces on its dst below.
        ggml_tensor* r;
        auto w8s = w8_scale_wt.find(w_->name);
        if (w8a16_q8 && w8s != w8_scale_wt.end()) {
            // Attach the exact F32 per-row scale to the matmul: the CUDA
            // W8A16 dequant kernel consumes it in ggml_mul_mat_ext src[2],
            // keeping the resident path bit-identical to the staged W8A16
            // reference instead of using Q8_0's fp16 block scale.
            r = ggml_mul_mat_ext(ctx, w32, x2, w8s->second, nullptr);
        } else {
            r = ggml_mul_mat(ctx, w32, x2);  // {Cout, kn}
        }
        last_lin_raw_ = r;
        // Owner marker read by the CUDA LoopMap fusion matchers. Other tasks
        // (VLX/DA3/shared multi-view graph) reuse bb./agg./cam. weight names,
        // so marker gating is what keeps LoopMap kernels isolated.
        ggml_set_name(r, "loopmap.mm");
        // CUDA fast profile: linears on the skip list (default "agg.,cam.",
        // overridable with LOOPMAP_CUDA_ACC32_SKIP, "none" = none) drop back
        // to FP16 accumulation — see patch 0005 and configure_backend_env().
        if (cuda_f32_gemm_hit(w_)) {
            ggml_prec_set_acc(r, GGML_PREC_F32);
        }
        bool cuda_skip_marked = false;
        if (backend_is_cuda() && (w32->type == GGML_TYPE_F16 || w8a16_q8) &&
            !opts.f32_accuracy) {
            const bool skip = (std::string(w_->name).rfind("agg.", 0) == 0 ||
                               std::string(w_->name).rfind("cam.", 0) == 0);
            // The resident W8A16 Q8_0 path must use the same accumulate
            // policy as the staged-F16 W8A16 reference. The MMQ speed arm
            // has its own kernel and is left untouched by this cublas
            // marker.
            cuda_skip_marked =
                    skip && (!w8a16_q8 || !aicore::loopmap_ab_control_enabled(
                                                  "LOOPMAP_W8A16_MMQ"));
            if (cuda_skip_marked) ggml_prec_set_src(r, GGML_PREC_F32, 1);
        }
        if (backend_is_vulkan() && (w32->type == GGML_TYPE_F16 || w8a16_q8) &&
            !opts.f32_accuracy) {
            const bool on = vk_f16_acc32() || vk_acc32_default_hit(w32);
            if (on) ggml_prec_set_acc(r, GGML_PREC_F32);
        }
        // CUDA raw-F16 GEMM output: write the half result straight into the
        // graph tensor and leave the F16->F32 conversion to an explicit CPY
        // node (absorbed by the fused consumers, or executed as the same
        // conversion the cuBLAS path used to do).
        bool f16_raw = false;
        if (cuda_f16_raw_linear() && cuda_skip_marked &&
            !cuda_f32_gemm_hit(w_) && dt == GGML_TYPE_F32 &&
            r->op == GGML_OP_MUL_MAT && r->type == GGML_TYPE_F32) {
            const bool cublas_weight = w32->type == GGML_TYPE_F16 || w8a16_q8;
            if (cublas_weight) {
                r->type = GGML_TYPE_F16;
                r->nb[0] = ggml_type_size(GGML_TYPE_F16);
                r->nb[1] = r->nb[0] * (size_t)r->ne[0];
                r->nb[2] = r->nb[1] * (size_t)r->ne[1];
                r->nb[3] = r->nb[2] * (size_t)r->ne[2];
                f16_raw = true;
            }
        }
        // ggml_mul_mat's dst is always F32, so an F16 island casts here (and
        // the bias has to follow the island dtype for binbcast).
        ggml_tensor* out = ggml_reshape_4d(ctx, r, w32->ne[1], xa->ne[1],
                                           xa->ne[2], xa->ne[3]);
        if (f16_raw) {
            // Explicit F32 cast node: fused consumers absorb it; otherwise it
            // runs as the same F16->F32 conversion the cuBLAS path used to do.
            out = ggml_cast(ctx, out, GGML_TYPE_F32);
        }
        out = to_dt(ctx, out, dt);
        if (f16_src1 && prev_lin_raw && prev_lin_raw != r) {
            // Keep the previous linear's raw GEMM buffer alive until this
            // GEMM node's output (a non-semantic src[4] dependency, ignored
            // by the CUDA mul_mat backend) so gallocr cannot alias it with
            // the fused F16 activation output written from it.
            r->src[4] = const_cast<ggml_tensor*>(prev_lin_raw);
        }
        if (b) {
            // Bias broadcast over the token/batch axes via {Cout,1,1,1}. The
            // zero-stride same-shape view of ggml 1.2.0 (for Vulkan's
            // MULTI_ADD fusion) is rejected by the pinned ggml 0.27 view
            // size check; the reshape broadcast is the shared 0.27 idiom.
            out = ggml_add(ctx, out,
                           ggml_reshape_4d(ctx, to_dt(ctx, b, dt), w32->ne[1],
                                           1, 1, 1));
        }
        return out;
    }

    // conv outputs keep channels in ne2, so 1-D biases must become
    // {1, 1, oc, 1} for ggml's broadcast rule
    ggml_tensor* bias4(ggml_context* ctx, ggml_tensor* b, int64_t oc) const {
        return ggml_reshape_4d(ctx, b, 1, 1, oc, 1);
    }

    // 2D rope on {dh, nh, T, B} with per-token rows {dh, 1, T, 1}:
    // out = x*cos + rotate_half(x)*sin, pairs (i, i+dh/2), rows already
    // carry the axial [Ah|Aw|Ah|Aw] layout (identity rows for special tokens).
    // The VISION rope is the same function with the tables replaced by
    // position ids, so the two tables map to one (pos, ff) pair each.
    ggml_tensor* rope_pos_of(const ggml_tensor* cos_rows) const {
        if (cos_rows == in_cos_bb) return in_rope_pos_bb;
        if (cos_rows == in_cos_agg) return in_rope_pos_agg;
        return nullptr;
    }
    ggml_tensor* rope_ff_of(const ggml_tensor* cos_rows) const {
        if (cos_rows == in_cos_bb) return in_rope_ff_bb;
        if (cos_rows == in_cos_agg) return in_rope_ff_agg;
        return nullptr;
    }

    // ggml_rope_multi(GGML_ROPE_TYPE_VISION): sections {D/4, D/4, 0, 0} put
    // the height axis in the first half of the pairs and the width axis in the
    // second, which is the [Ah|Aw] half-row build_rope_rows lays out. One
    // dispatch replaces the nine-node rotate-half chain.
    ggml_tensor* rope_native_apply(ggml_context* ctx,
                                   ggml_tensor* x,
                                   int dh_l,
                                   ggml_tensor* pos,
                                   ggml_tensor* ff) const {
        int sections[GGML_MROPE_SECTIONS] = {dh_l / 4, dh_l / 4, 0, 0};
        return ggml_rope_multi(ctx, x, pos, ff, dh_l / 2, sections,
                               GGML_ROPE_TYPE_VISION, 2048, 100.0f,
                               1.0f / (float)(1 << kRopePosShift), 0.0f, 1.0f,
                               0.0f, 0.0f);
    }

    ggml_tensor* rope_apply(ggml_context* ctx,
                            ggml_tensor* x,
                            int dh_l,
                            ggml_tensor* cos_rows,
                            ggml_tensor* sin_rows) const {
        // 2D rope, fully flattened to 2D: ggml {dh, nh*T*S} rows.
        // cos_rows/sin_rows inputs are {dh, nh, T, S} (same trailing dims).
        // per-row layout in the flattened tail: row = (s*nh + t)*nh + h,
        // row content = [Ah(half/2)|Aw(half/2)] x2  (identity for specials).
        // cos/sin rows are staged in the activation dtype (build_inputs), so
        // this is normally a no-op; the cast only guards a mixed call site.
        cos_rows = to_dt(ctx, cos_rows, x->type);
        sin_rows = to_dt(ctx, sin_rows, x->type);
        const int64_t half = dh_l / 2;
        const bool pre_halved = (cos_rows->ne[0] == half);
        // flatten x to {dh, R} where R = nh*T*S (same memory order)
        ggml_tensor* x2d =
                ggml_reshape_2d(ctx, x, dh_l, x->ne[1] * x->ne[2] * x->ne[3]);
        // per-row halves (contiguous views over ne0)
        ggml_tensor* x1 = ggml_cont(
                ctx, ggml_view_2d(ctx, x2d, half, x2d->ne[1], x2d->nb[1], 0));
        ggml_tensor* x2 = ggml_cont(
                ctx, ggml_view_2d(ctx, x2d, half, x2d->ne[1], x2d->nb[1],
                                  half * ggml_type_size(x->type)));
        ggml_tensor *c1 = nullptr, *s1 = nullptr;
        if (pre_halved) {
            // already {half, nh, T, S} and contiguous: no cont at all
            const int64_t R =
                    cos_rows->ne[1] * cos_rows->ne[2] * cos_rows->ne[3];
            c1 = ggml_reshape_2d(ctx, cos_rows, half, R);
            s1 = ggml_reshape_2d(ctx, sin_rows, half, R);
        } else {
            ggml_tensor* c2d = ggml_reshape_2d(
                    ctx, cos_rows, dh_l,
                    cos_rows->ne[1] * cos_rows->ne[2] * cos_rows->ne[3]);
            ggml_tensor* s2d = ggml_reshape_2d(
                    ctx, sin_rows, dh_l,
                    sin_rows->ne[1] * sin_rows->ne[2] * sin_rows->ne[3]);
            c1 = ggml_cont(ctx, ggml_view_2d(ctx, c2d, half, c2d->ne[1],
                                             c2d->nb[1], 0));
            s1 = ggml_cont(ctx, ggml_view_2d(ctx, s2d, half, s2d->ne[1],
                                             s2d->nb[1], 0));
        }
        // out rows: [x1*c1 - x2*s1 | x2*c1 + x1*s1]
        ggml_tensor* a =
                ggml_sub(ctx, ggml_mul(ctx, x1, c1), ggml_mul(ctx, x2, s1));
        ggml_tensor* b =
                ggml_add(ctx, ggml_mul(ctx, x2, c1), ggml_mul(ctx, x1, s1));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (LOOPMAP_DUMP_ACTIVE() && dbg_rope_calls++ == 0) {
            const char* st = LOOPMAP_DUMP_DIR();
            const std::string tg = dbg_rope_tag;
            auto dumpn = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(st) + "/" + tg + nm + ".bin");
            };
            dumpn(x, "_rope_x");
            dumpn(x1, "_x1c");
            dumpn(x2, "_x2c");
            dumpn(c1, "_c1c");
            dumpn(s1, "_s1c");
            dumpn(a, "_a2d");
            dumpn(b, "_b2d");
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
                           int B,
                           int nh_l,
                           ggml_type dt = GGML_TYPE_F32,
                           ggml_tensor* wqkv = nullptr,
                           ggml_tensor* bqkv = nullptr) const {
        const int dh_l = dim / nh_l;  // this block's head dim
        const bool kv16 = false;
        // ggml_flash_attn_ext reads Q/K/V through nb strides — it asserts only
        // nb[0] == type_size plus nb[1..3] % 16 == 0 — so the permute+cont
        // that materialized {dh, T, nh, B} was a copy the shader never asked
        // for (llama.cpp hands flash_attn_ext the permuted view directly). The
        // exact F32 attention path does need contiguity, and so does the F16
        // island's cast, so both keep the copy.
        const bool exact_here = f32_attn() || exact_attn_here(wqkv ? wqkv : wq);
        // The F16 island enters fa_steel with F16 Q/K/V through the same
        // strided permuted views (head stride 16-byte aligned for dh=64).
        const bool fa_strided =
                !exact_here && !kv16 &&
                (dt == GGML_TYPE_F32 ||
                 (metal_f16_act() && dt == GGML_TYPE_F16));
        // Metal fast profile: cast K/V to F16 before the permute (coalesced
        // cast, 16-byte aligned F16 views) so the Metal flash-attention
        // F16-KV steel kernel reads half the KV bytes; Q stays F32.
        const bool metal_kv16 =
                metal_fast() && !exact_here && dt == GGML_TYPE_F32 &&
                (dh_l * (int)ggml_type_size(GGML_TYPE_F16)) % 16 == 0;
        // Aggregator flash-attention blocks on CUDA fast: write K/V directly as
        // F16 via the same fused normalize+rope kernel (the flash kernel only
        // consumes F16 K/V and converts F32 K/V internally every call). The
        // q/k/v natural tensors stay {dh, nh, T, B}; permutes are views.
        const bool f16_kv = cuda_f16_linear() && wqkv != nullptr &&
                            !exact_here && wq_n != nullptr &&
                            dt == GGML_TYPE_F32;
        // V never sees q_norm or rope, so with a fused qkv GEMM both of its
        // copies collapse to none: one strided view of the GEMM output already
        // has the FA layout. LOOPMAP_NO_V_STRIDED is the control arm.
        const bool v_strided =
                fa_strided && wqkv && !f16_kv && !metal_kv16 &&
                !aicore::loopmap_ab_control_enabled("LOOPMAP_NO_V_STRIDED");
        ggml_tensor *q_raw = nullptr, *k_raw = nullptr, *v_raw = nullptr;
        ggml_tensor* v_fa = nullptr;  // V already in the FA layout, no copy
        ggml_tensor* qkv_out = nullptr;
        if (wqkv) {
            // One GEMM of 3x the output width instead of three of 1x: the
            // fused shape is 24 x 11 tiles against 8 x 11, so on a 128-core
            // GPU it fills a wave that the three separate calls never do, and
            // it saves two bias adds and two activation converts.
            ggml_tensor* qkv = lin(ctx, x, wqkv, bqkv, dt);  // {3*dim, T, B}
            qkv_out = qkv;
            const size_t off = (size_t)dim * ggml_type_size(qkv->type);
            auto slice = [&](size_t o) {
                return ggml_cont(
                        ctx, ggml_view_4d(ctx, qkv, dim, T, B, 1, qkv->nb[1],
                                          qkv->nb[2], qkv->nb[3], o));
            };
            q_raw = slice(0);
            k_raw = slice(off);
            if (v_strided) {
                // {dh, nh, T, B} over the V third: head stride dh, token stride
                // 3*dim, batch stride T*3*dim. Permuting to {dh, T, nh, B}
                // leaves nb1 = 3*dim*4 and nb2 = dh*4, both multiples of 16.
                ggml_tensor* vv =
                        ggml_view_4d(ctx, qkv, dh_l, nh_l, T, B,
                                     (size_t)dh_l * ggml_type_size(qkv->type),
                                     qkv->nb[1], qkv->nb[2], 2 * off);
                v_fa = ggml_permute(ctx, vv, 0, 2, 1, 3);
            } else if (!f16_kv) {
                v_raw = slice(2 * off);
            }
        } else {
            q_raw = lin(ctx, x, wq, bq, dt);
            k_raw = lin(ctx, x, wk, bk, dt);
            v_raw = lin(ctx, x, wv, bv, dt);
        }
        ggml_tensor* q = ggml_reshape_4d(ctx, q_raw, dh_l, nh_l, T, B);
        ggml_tensor* k = ggml_reshape_4d(ctx, k_raw, dh_l, nh_l, T, B);
        ggml_tensor* v =
                v_raw ? ggml_reshape_4d(ctx, v_raw, dh_l, nh_l, T, B) : nullptr;
        if (wq_n) {  // per-head LayerNorm(dh), eps 1e-5, before rope
            q = ln(ctx, q, wq_n, bq_n, kEpsLN, dt);
            k = ln(ctx, k, wk_n, bk_n, kEpsLN, dt);
        }
        if (cos_rows) {  // rope rows match this block's head dim
            ggml_tensor* pos = rope_native() ? rope_pos_of(cos_rows) : nullptr;
            if (pos) {
                q = rope_native_apply(ctx, q, dh_l, pos, rope_ff_of(cos_rows));
                k = rope_native_apply(ctx, k, dh_l, pos, rope_ff_of(cos_rows));
            } else {
                q = rope_apply(ctx, q, dh_l, cos_rows, sin_rows);
                k = rope_apply(ctx, k, dh_l, cos_rows, sin_rows);
            }
        }
        if (metal_kv16 && v != nullptr) {
            k = ggml_cast(ctx, k, GGML_TYPE_F16);
            v = ggml_cast(ctx, v, GGML_TYPE_F16);
        }
        q = ggml_permute(ctx, q, 0, 2, 1, 3);  // {dh, T, nh, B}
        if (f16_kv) {
            const size_t off = (size_t)dim * ggml_type_size(qkv_out->type);
            ggml_tensor* k_cast = ggml_cast(ctx, k, GGML_TYPE_F16);
            ggml_tensor* v_nat =
                    ggml_view_4d(ctx, qkv_out, dh_l, nh_l, T, B,
                                 (size_t)dh_l * ggml_type_size(qkv_out->type),
                                 qkv_out->nb[1], qkv_out->nb[2], 2 * off);
            ggml_tensor* v_cast = ggml_cast(ctx, v_nat, GGML_TYPE_F16);
            k = ggml_permute(ctx, k_cast, 0, 2, 1, 3);
            v = ggml_permute(ctx, v_cast, 0, 2, 1, 3);
        } else {
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = v_fa ? v_fa : ggml_permute(ctx, v, 0, 2, 1, 3);
        }
        if (!fa_strided) {
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            v = ggml_cont(ctx, v);
        }
        // NOTE (2026-12-10b, FALSIFIED, not shipped): casting K/V to F16 here
        // on Vulkan was measured three ways and the three disagree, which is
        // the point of the record. tests/vk_ops_bench.cpp section J (5 rounds,
        // PRODUCTION KHR_coopmat, the whole cast+flash chain) gave 1.173-1.194x
        // = 0.713-0.797 ms over the 24 real nodes, bit-identical output; the
        // GGML_VK_PERF_LOGGER profile agreed (FLASH_ATTN_EXT 24 x 225.724 ->
        // 24 x 189.952 us = -858.5 us). The 5-round alternating end-to-end A/B
        // then gave median delta +0.040 ms (ALLON minus F16N, per-round
        // +0.07/-0.03/+0.04/+0.07/-0.11), i.e. NOTHING outside the 0.1 ms
        // round-to-round noise.
        //
        // Why the two per-op views over-predict: GGML_VK_PERF_LOGGER times
        // every node with its own sync, which destroys the command-buffer
        // overlap the production path has, so a change that removes 858 us of
        // GPU-busy time can still free no wall-clock time at all. A microbench
        // that puts N independent copies in one graph has the same blind spot
        // from the other side. The end-to-end A/B is the only measurement that
        // sees the real schedule, so it is the one that decides. AGENTS.md
        // pitfall #59.
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        static bool dbg_attn = !LOOPMAP_DUMP_ACTIVE();
        ggml_tensor* v_p = v;
        ggml_tensor* q_p = q;
        ggml_tensor* k_p = k;
#endif
        // The CUDA flash kernels take an F32 Q (`const float2 * Q`), K/V may
        // be F16 — which is exactly what the island wants, since K/V are
        // already F16 there and the cast is one 8.3 MB pass per block.
        // LOOPMAP_KV_F16 rounds K/V to F16 before the call, which is what the
        // kernels do internally anyway; it only pays off if the backend's
        // in-shader conversion is the expensive half. (kv16 is decided at the
        // top of the function: the strided path has to exclude it.)
        // Metal F16 island: flash attention consumes the F16 query directly
        // (fa_steel supports F16/F16/F16 dk=64), so no F16->F32 query cast.
        ggml_tensor* q_fa =
                (be.is_metal() && !exact_here && q->type == GGML_TYPE_F16)
                        ? q
                        : to_dt(ctx, q, GGML_TYPE_F32);
        ggml_tensor* o =
                attention_out(ctx, q_fa,
                              kv16 ? to_dt(ctx, k, GGML_TYPE_F16) : k,
                              kv16 ? to_dt(ctx, v, GGML_TYPE_F16) : v,
                              1.0f / std::sqrt((float)dh_l), exact_here);
        if (f16_kv && qkv_out) {
            // Non-semantic dependency (unused src[8], ignored by the flash op)
            // keeps the QKV GEMM output live until after the fused
            // normalize+rope kernel writes Q/K/V, so gallocr cannot alias the
            // QKV output buffers onto the GEMM result it reads.
            ggml_tensor* keep = qkv_out;
            if (qkv_out->op == GGML_OP_ADD && qkv_out->src[0]) {
                keep = qkv_out->src[0];
                if (keep->op == GGML_OP_CPY && keep->src[0])
                    keep = keep->src[0];
            }
            o->src[8] = keep;
        }
        if (fa_acc32() && backend_is_vulkan())
            ggml_prec_set_acc(o, GGML_PREC_F32);
        // FA result ne is {dh, nh, T, B} (ggml returns it "permuted":
        // ne1=n_head, ne2=n_tokens, see ggml.c). Reshaping straight to {dim, T,
        // B} yields the head-major token vector (c = h*dh + d) — no extra
        // permute needed.
        o = ggml_reshape_3d(ctx, o, dim, T, B);
        ggml_tensor* attn_core [[maybe_unused]] = o;
        o = lin(ctx, o, wproj, bproj, dt);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (!dbg_attn) {
            dbg_attn = true;
            const char* st = LOOPMAP_DUMP_DIR();
            auto dumpa = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(st) + "/" + nm + ".bin");
            };
            dumpa(v_p, "cpp_b0_vperm");
            if (v_raw) dumpa(v_raw, "cpp_b0_vraw");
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
                       int nh_l,
                       bool with_qk,
                       ggml_tensor* cos_rows,
                       ggml_tensor* sin_rows,
                       int T,
                       int B,
                       const char* dbg_prefix = nullptr,
                       ggml_type dt = GGML_TYPE_F32) const {
        ggml_tensor* h = ln(ctx, x, w((p + ".norm1.weight").c_str()),
                            w((p + ".norm1.bias").c_str()), kEpsLN, dt);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(h);
            dbg_nodes.push_back(h);
            dbg_names.push_back(std::string(dbg_prefix) + "_norm1.bin");
        }
#endif
        ggml_tensor* h_attn = h;
        const bool f16_here = cuda_f16_linear() && p.rfind("cam.", 0) != 0;
        if (f16_here) h_attn = ggml_cast(ctx, h, GGML_TYPE_F16);
        h = attention(
                ctx, h_attn, dim, w((p + ".attn.q.weight").c_str()),
                w((p + ".attn.q.bias").c_str()),
                w((p + ".attn.k.weight").c_str()),
                w((p + ".attn.k.bias").c_str()),
                w((p + ".attn.v.weight").c_str()),
                w((p + ".attn.v.bias").c_str()),
                with_qk ? w((p + ".attn.q_norm.weight").c_str()) : nullptr,
                with_qk ? w((p + ".attn.q_norm.bias").c_str()) : nullptr,
                with_qk ? w((p + ".attn.k_norm.weight").c_str()) : nullptr,
                with_qk ? w((p + ".attn.k_norm.bias").c_str()) : nullptr,
                find_opt(p + ".attn.proj.weight.ls")
                        ? find_opt(p + ".attn.proj.weight.ls")
                        : w((p + ".attn.proj.weight").c_str()),
                find_opt(p + ".attn.proj.bias.ls")
                        ? find_opt(p + ".attn.proj.bias.ls")
                        : w((p + ".attn.proj.bias").c_str()),
                cos_rows, sin_rows, T, B, nh_l, dt,
                find_opt(p + ".attn.qkv.weight"),
                find_opt(p + ".attn.qkv.bias"));
        // With ls1 folded into the projection the multiply is gone, and the
        // bias add and the residual add become one MULTI_ADD.
        if (!find_opt(p + ".attn.proj.weight.ls"))
            h = ggml_mul(ctx, h, to_dt(ctx, w((p + ".ls1.gamma").c_str()), dt));
        h = ggml_add(ctx, x, h);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(h);
            dbg_nodes.push_back(h);
            dbg_names.push_back(std::string(dbg_prefix) + "_mid.bin");
        }
#endif

        ggml_tensor* f = ln(ctx, h, w((p + ".norm2.weight").c_str()),
                            w((p + ".norm2.bias").c_str()), kEpsLN, dt);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dbg_prefix) {
            ggml_set_output(f);
            dbg_nodes.push_back(f);
            dbg_names.push_back(std::string(dbg_prefix) + "_n2.bin");
        }
#endif
        if (f16_here) f = ggml_cast(ctx, f, GGML_TYPE_F16);
        f = lin(ctx, f, w((p + ".mlp.fc1.weight").c_str()),
                w((p + ".mlp.fc1.bias").c_str()), dt);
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
        if (f16_here) f = ggml_cast(ctx, f, GGML_TYPE_F16);
        f = lin(ctx, f,
                find_opt(p + ".mlp.fc2.weight.ls")
                        ? find_opt(p + ".mlp.fc2.weight.ls")
                        : w((p + ".mlp.fc2.weight").c_str()),
                find_opt(p + ".mlp.fc2.bias.ls")
                        ? find_opt(p + ".mlp.fc2.bias.ls")
                        : w((p + ".mlp.fc2.bias").c_str()),
                dt);
        if (!find_opt(p + ".mlp.fc2.weight.ls"))
            f = ggml_mul(ctx, f, to_dt(ctx, w((p + ".ls2.gamma").c_str()), dt));
        return ggml_add(ctx, h, f);
    }

    // Metal F32->F16 im2col: the non-tensor mul_mm kernel converts F32
    // operands to half for simdgroup MMA, so an F16 im2col buffer feeds the
    // same half operand magnitude while halving the im2col write and GEMM
    // read traffic. Measured NOT bit-identical against the F32 im2col (the
    // F32->F16 conversion point differs from mul_mm's vector cast; rel drift
    // ~1e-5, same class as the vggt_omega im2col-F16 prototype), so it is
    // restricted to the fast profile and gated by the fast accuracy gate.
    // LOOPMAP_NO_METAL_IM2COL_F16 is the same-binary A/B control arm.
    bool metal_im2col_f16() const {
        return metal_fast() &&
               !aicore::loopmap_ab_control_enabled(
                       "LOOPMAP_NO_METAL_IM2COL_F16");
    }

    // ggml_conv_2d hardwires its im2col activations to F16, which injects
    // f16-quantization noise into every conv output (the patch_embed input
    // IS the image). This variant keeps im2col in F32 — identical math,
    // identical output layout, no f16 rounding. Same rationale as the
    // querysplat decoder's conv_2d_f32: the cached-layer token noise is
    // amplified ~200x by near-cancellations in the downstream layer fusion
    // (measured 2026-10-17: tokens median|d| 4.7e-3 -> 1e-5 vs torch).
    ggml_tensor* conv_2d_f32(ggml_context* ctx,
                             ggml_tensor* w_,
                             ggml_tensor* in,
                             int s0,
                             int s1,
                             int p0,
                             int p1,
                             int d0 = 1,
                             int d1 = 1,
                             bool tail_reshape = false) const {
        ggml_tensor* w32 = w_;
        if (w_->type == GGML_TYPE_F16 && be.is_cpu()) {
            w32 = ggml_cast(ctx, w_, GGML_TYPE_F32);
        }
        const ggml_type im2col_type =
                metal_im2col_f16() ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor* im2col = ggml_im2col(ctx, w32, in, s0, s1, p0, p1, d0, d1,
                                          true, im2col_type);
        ggml_tensor* r = ggml_mul_mat(
                ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                                im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                ggml_reshape_2d(ctx, w32, w32->ne[0] * w32->ne[1] * w32->ne[2],
                                w32->ne[3]));
        r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], im2col->ne[3],
                            w32->ne[3]);
        // Opt-in (moge's CPU path only, 2026-12-11): the S == 1 flat layout of
        // the permuted view already IS the cont's output, so the cont is a pure
        // copy. tests/cpu_ops_bench.cpp section E4 measures the 62 conv-output
        // tails at 14.4-15.1 ms weighted on this box with the dst bytes
        // IDENTICAL on all five shapes. The default stays the cont so every
        // other model's graph is literally unchanged.
        if (tail_reshape && im2col->ne[3] == 1) {
            return ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2],
                                   w32->ne[3], 1);
        }
        return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
    }

    // ---------- backbone (DinoVisionTransformer) ----------
    // Returns patch tokens {C, P, S} (x_norm_patchtokens).
    // cos_rows/sin_rows/n_frames let the memory-efficient schedule run the
    // encoder on a chunk of frames; the defaults are the plain path.
    ggml_tensor* backbone(ggml_context* ctx,
                          ggml_tensor* img,
                          ggml_tensor* cos_rows = nullptr,
                          ggml_tensor* sin_rows = nullptr,
                          int n_frames = -1) {
        const int ps = m->meta.patch_size;
        const int Sf = n_frames > 0 ? n_frames : S;
        ggml_tensor* cosv = cos_rows ? cos_rows : in_cos_bb;
        ggml_tensor* sinv = sin_rows ? sin_rows : in_sin_bb;
        ggml_tensor* x = conv_2d_f32(ctx, w("bb.patch_embed.proj.weight"), img,
                                     ps, ps, 0, 0);  // {Wp, Hp, C, S}
        x = ggml_add(ctx, x, bias4(ctx, w("bb.patch_embed.proj.bias"), C));
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // {C, Wp, Hp, S}
        x = ggml_reshape_3d(ctx, x, C, P, Sf);

        ggml_tensor* cls =
                ggml_repeat(ctx, w("bb.cls_token"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 1, Sf));
        ggml_tensor* stor =
                ggml_repeat(ctx, w("bb.storage_tokens"),
                            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 4, Sf));
        ggml_tensor* tokens = ggml_concat(ctx, ggml_concat(ctx, cls, stor, 1),
                                          x, 1);  // {C,Nbb,S}
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        const bool dbg = LOOPMAP_DUMP_ACTIVE();
        if (dbg) {
            ggml_set_output(x);
            dbg_nodes.push_back(x);
            dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) +
                                "/cpp_conv4.bin");
            ggml_set_output(tokens);
            dbg_nodes.push_back(tokens);
            dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) +
                                "/cpp_tokens0.bin");
        }
#else
        [[maybe_unused]] const bool dbg = false;
#endif
        for (int i = 0; i < m->meta.depth; i++) {
            tokens = block(
                    ctx, tokens, "bb.blocks." + std::to_string(i), C, nh_bb,
                    false, cosv, sinv, Nbb, Sf,
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
                    (dbg && i == 0)
                            ? (std::string(LOOPMAP_DUMP_DIR()) + "/cpp_b0")
                                      .c_str()
                            : nullptr
#else
                    nullptr
#endif
            );
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            if (dbg && (i == 0 || i == 1 || i == 3 || i == 7 || i == 11 ||
                        i == 15 || i == 19 || i == 23)) {
                char f[256];
                snprintf(f, sizeof(f), "%s/cpp_blk%d.bin", LOOPMAP_DUMP_DIR(),
                         i);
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
        return ggml_cont(ctx,
                         ggml_view_3d(ctx, tokens, C, P, Sf, tokens->nb[1],
                                      tokens->nb[2],
                                      (size_t)kPrefixBB * C * sizeof(float)));
    }

    // ---------- special tokens (camera + register, per view) ----------
    // LoopMap.special_tokens: view 0 takes variant 0 of the camera / register
    // token, every other view variant 1. Returns {C, Ncr, S}.
    // Frames [f0, f0+Fc) of the sequence: view 0 of the sequence uses the
    // first-view variant of the camera/register tokens, every other view the
    // second one (LoopMap prepends its special tokens per view).
    ggml_tensor* special_tokens_range(ggml_context* ctx, int f0, int Fc) {
        ggml_tensor* cam = w("agg.cam_token");
        ggml_tensor* reg = w("agg.reg_token");
        const int nreg = m->meta.num_register_tokens;
        auto pick = [&](ggml_tensor* t, int idx) {
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], 1, t->nb[1],
                                t->nb[2], (size_t)idx * t->nb[2]);
        };
        std::vector<ggml_tensor*> cams, regs;
        for (int f = 0; f < Fc; f++) {
            const int variant = (f0 + f) == 0 ? 0 : 1;
            cams.push_back(pick(cam, variant));
            regs.push_back(pick(reg, variant));
        }
        ggml_tensor* cam_all =
                Fc == 1 ? cams[0] : ggml_concat(ctx, cams[0], cams[1], 2);
        ggml_tensor* reg_all =
                Fc == 1 ? regs[0] : ggml_concat(ctx, regs[0], regs[1], 2);
        for (int f = 2; f < Fc; f++) {
            cam_all = ggml_concat(ctx, cam_all, cams[f], 2);
            reg_all = ggml_concat(ctx, reg_all, regs[f], 2);
        }
        cam_all = ggml_reshape_3d(ctx, cam_all, C, 1, Fc);
        reg_all = ggml_reshape_3d(ctx, reg_all, C, nreg, Fc);
        return ggml_concat(ctx, cam_all, reg_all, 1);  // {C, Ncr, Fc}
    }

    ggml_tensor* special_tokens(ggml_context* ctx) {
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
            // Build both parts with matching ne3 (=1) and concat along the
            // FRAME axis (dim 2): concat on dim 1 would require equal ne3,
            // which only holds for S=2 and crashes for S>=3.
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
        return ggml_concat(ctx, cam_all, reg_all, 1);  // {C, Ncr, S}
    }

    // ---------- token fusion ([x_0 || z] -> aggregator input) ----------
    // LoopMap._fuse_tokens: one Linear(2C -> C) over the channel concat.
    // Runs in FP32 (the python side disables autocast for it).
    ggml_tensor* fusion(ggml_context* ctx, ggml_tensor* x0, ggml_tensor* z) {
        ggml_tensor* cat = ggml_concat(ctx, x0, z, 0);  // {2C, Nagg, S}
        return lin(ctx, cat, w("fusion.weight"), w("fusion.bias"));
    }

    // ---------- latent-token RMSE stopping signal ----------
    // adaptive_stopping.latent_stopping_signal for B = 1:
    //   token_rmse = sqrt(mean_c (z_k - z_{k-1})^2)
    //   signal     = mean_frames(rmse[cam]) + mean_frames*patch(rmse[patch])
    // Register tokens are excluded. Computed IN-GRAPH so the host reads one
    // float per pass instead of the whole latent state (which is GB-sized on
    // long sequences).
    // The two SUMS of the stopping signal, before the division by the token
    // counts: sequence-parallel ranks each reduce their own views and the
    // driver adds the sums and divides by the GLOBAL counts (the python
    // gathers the per-token RMSEs so every rank computes the exact P=1 means).
    void stopping_signal_parts(ggml_context* ctx,
                               ggml_tensor* z_new,
                               ggml_tensor* z_prev,
                               ggml_tensor** cam_sum,
                               ggml_tensor** pat_sum) {
        ggml_tensor* d = ggml_sub(ctx, z_new, z_prev);  // {C, Nagg, S}
        ggml_tensor* sq = ggml_sqr(ctx, d);
        // sum over the channel axis -> {1, Nagg, S}
        ggml_tensor* rows = ggml_sum_rows(ctx, sq);
        // token rmse: sqrt(sum / C)
        ggml_tensor* rmse = ggml_sqrt(ctx, ggml_scale(ctx, rows, 1.0f / C));
        // camera term: row 0 of every frame
        ggml_tensor* cam = ggml_cont(
                ctx,
                ggml_view_3d(ctx, rmse, 1, 1, S, rmse->nb[1], rmse->nb[2], 0));
        // patch term: rows [Ncr, Nagg) of every frame, mean over patches per
        // frame (ggml_mean reduces ne0), then sum over frames.
        const int P_rows = Nagg - Ncr;
        ggml_tensor* pat = ggml_cont(
                ctx, ggml_view_3d(ctx, rmse, 1, P_rows, S, rmse->nb[1],
                                  rmse->nb[2], (size_t)Ncr * rmse->nb[1]));
        *cam_sum = ggml_sum(ctx, cam);
        ggml_tensor* pat2d = ggml_reshape_2d(ctx, pat, P_rows, S);
        ggml_tensor* pat_frame_mean = ggml_mean(ctx, pat2d);  // {1, S}
        *pat_sum = ggml_sum(ctx, pat_frame_mean);
    }

    // adaptive_stopping.latent_stopping_signal for B = 1:
    //   token_rmse = sqrt(mean_c (z_k - z_{k-1})^2)
    //   signal     = mean_frames(rmse[cam]) + mean_frames*patch(rmse[patch])
    // Register tokens are excluded. Computed IN-GRAPH so the host reads one
    // float per pass instead of the whole latent state (which is GB-sized on
    // long sequences).
    ggml_tensor* stopping_signal(ggml_context* ctx,
                                 ggml_tensor* z_new,
                                 ggml_tensor* z_prev) {
        ggml_tensor *cam_sum = nullptr, *pat_sum = nullptr;
        stopping_signal_parts(ctx, z_new, z_prev, &cam_sum, &pat_sum);
        // ggml_mean() reduces ONLY ne[0], so the frame means are spelled out:
        // sum everything to a scalar and divide by the frame count.
        // pat_sum is already the sum of per-frame patch means.
        ggml_tensor* cam_mean = ggml_scale(ctx, cam_sum, 1.0f / (float)S);
        ggml_tensor* pat_mean = ggml_scale(ctx, pat_sum, 1.0f / (float)S);
        return ggml_add(ctx, cam_mean, pat_mean);  // {1,1,1,1}
    }

    // ---------- aggregator (frame + inter-frame[global|register]) ----------
    // `tokens` is the FULL per-view sequence {C, Nagg, S} (camera, registers,
    // patches): unlike vggt-omega the camera/register tokens are already part
    // of x_0 here. Fills `inter` with the cached-layer outputs {2C, Nagg, S}.
    void aggregator(ggml_context* ctx,
                    ggml_tensor* tokens,
                    std::vector<ggml_tensor*>& inter,
                    ggml_type dt = GGML_TYPE_F32) {
        // Every byte offset below is in ELEMENTS of `dt`, so the island must
        // be entered with its tokens already cast.
        const size_t tsz = ggml_type_size(dt);
        tokens = to_dt(ctx, tokens, dt);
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
            ggml_tensor* f = block(
                    ctx, tokens, "agg.frame." + std::to_string(i), C, nh_agg,
                    true, in_cos_agg, in_sin_agg, Nagg, S, nullptr, dt);
            // inter-frame attention across views (no rope)
            if (is_register_block(i)) {
                // only camera+register tokens attend across frames
                ggml_tensor* camreg = ggml_cont(
                        ctx,
                        ggml_view_3d(ctx, f, C, Ncr, S, f->nb[1], f->nb[2], 0));
                camreg = ggml_reshape_3d(ctx, camreg, C, Ncr * S, 1);
                camreg = block(ctx, camreg, "agg.inter." + std::to_string(i), C,
                               nh_agg, true, nullptr, nullptr, Ncr * S, 1,
                               nullptr, dt);
                camreg = ggml_reshape_3d(ctx, camreg, C, Ncr, S);
                ggml_tensor* pat = ggml_cont(
                        ctx, ggml_view_3d(ctx, f, C, P, S, f->nb[1], f->nb[2],
                                          (size_t)Ncr * C * tsz));
                tokens = ggml_concat(ctx, camreg, pat, 1);
            } else {
                ggml_tensor* g_in = ggml_reshape_3d(ctx, f, C, Nagg * S, 1);
                tokens = block(ctx, g_in, "agg.inter." + std::to_string(i), C,
                               nh_agg, true, nullptr, nullptr, Nagg * S, 1,
                               nullptr, dt);
                tokens = ggml_reshape_3d(ctx, tokens, C, Nagg, S);
            }
            if (is_cached(i)) {
                inter.push_back(ggml_concat(ctx, f, tokens, 0));  // {2C,Nagg,S}
            }
        }
    }

    // ---------- camera head (single pass) ----------
    ggml_tensor* camera_head(ggml_context* ctx, ggml_tensor* last) {
        const int D2 = 2 * C;  // 2048
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        auto dump_cam = [&](ggml_tensor* t, const char* nm) {
            if (!LOOPMAP_DUMP_ACTIVE()) return;
            ggml_set_output(t);
            dbg_nodes_late.push_back(t);
            dbg_names_late.push_back(std::string(LOOPMAP_DUMP_DIR()) + "/" +
                                     nm + ".bin");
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
                           nh_cam, false, nullptr, nullptr, Ncr * S, 1);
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
        a = ggml_add(ctx,
                     conv_2d_f32(ctx, w((p + ".conv1.weight").c_str()), a, 1, 1,
                                 1, 1, 1, 1),
                     bias4(ctx, w((p + ".conv1.bias").c_str()), a->ne[2]));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dump_tag && LOOPMAP_DUMP_ACTIVE()) {
            ggml_set_output(a);
            dbg_nodes.push_back(a);
            dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) + "/" +
                                dump_tag + "_c1.bin");
        }
#endif
        a = ggml_relu(ctx, a);
        a = ggml_add(ctx,
                     conv_2d_f32(ctx, w((p + ".conv2.weight").c_str()), a, 1, 1,
                                 1, 1, 1, 1),
                     bias4(ctx, w((p + ".conv2.bias").c_str()), a->ne[2]));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (dump_tag && LOOPMAP_DUMP_ACTIVE()) {
            ggml_set_output(a);
            dbg_nodes.push_back(a);
            dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) + "/" +
                                dump_tag + "_c2.bin");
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
            if (dump_tag && LOOPMAP_DUMP_ACTIVE()) {
                ggml_set_output(x);
                dbg_nodes.push_back(x);
                dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) + "/" +
                                    dump_tag + "_interp.bin");
            }
#endif
        }
        return ggml_add(
                ctx,
                conv_2d_f32(ctx, w((p + ".out_conv.weight").c_str()), x, 1, 1,
                            0, 0, 1, 1),
                bias4(ctx, w((p + ".out_conv.bias").c_str()), x->ne[2]));
    }

    ggml_tensor* conv1x1(ggml_context* ctx,
                         const std::string& p,
                         ggml_tensor* x) const {
        ggml_tensor* kw = w((p + ".weight").c_str());
        ggml_tensor* r = conv_2d_f32(ctx, kw, x, 1, 1, 0, 0, 1, 1);
        return ggml_add(ctx, r, bias4(ctx, w((p + ".bias").c_str()), r->ne[2]));
    }

    ggml_tensor* conv3x3(ggml_context* ctx,
                         const std::string& p,
                         ggml_tensor* x,
                         bool has_bias) const {
        ggml_tensor* r = conv_2d_f32(ctx, w((p + ".weight").c_str()), x, 1, 1,
                                     1, 1, 1, 1);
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

    // LoopMap's DenseHead has NO confidence branch (from_checkpoint drops
    // dense_head.proj_conf.*), so only the depth logits are built here.
    void dense_head(ggml_context* ctx,
                    const std::vector<ggml_tensor*>& inter,
                    ggml_tensor** out_depth) {
        const int D2 = 2 * C;
        const std::string prefix = "dp";
        ggml_tensor* taps[4];
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        const char* dmp = LOOPMAP_DUMP_DIR();
        auto dmpn = [&](ggml_tensor* t, const char* nm) {
            if (!dmp) return;
            ggml_set_output(t);
            dbg_nodes_late.push_back(t);
            dbg_names_late.push_back(std::string(dmp) + "/" + nm + ".bin");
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
                    D2, oc_tap);           // gguf ne {1,1,ic,oc} -> (ic, oc)
            ggml_tensor* proj_b =
                    w((prefix + ".projects." + std::to_string(i) + ".bias")
                              .c_str());
            ggml_tensor* x_proj = metal_linear_f32(
                    ctx, w2, ggml_reshape_2d(ctx, x, D2, P * S), proj_b);
            if (x_proj != nullptr) {
                x = ggml_reshape_4d(ctx, x_proj, oc_tap, P, S, 1);
            } else {
                x = ggml_mul_mat(ctx, w2, x);  // {oc, P, S} (oc on ne[0])
                x = ggml_add(ctx, x,
                             ggml_reshape_4d(ctx, proj_b, oc_tap, 1, 1, 1));
            }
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
                             ggml_conv_transpose_2d_p0(
                                     ctx, w((rl + ".weight").c_str()), x, 4),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 1) {
                x = ggml_add(ctx,
                             ggml_conv_transpose_2d_p0(
                                     ctx, w((rl + ".weight").c_str()), x, 2),
                             bias4(ctx, w((rl + ".bias").c_str()), x->ne[2]));
            } else if (i == 3) {
                x = conv_2d_f32(ctx, w((rl + ".weight").c_str()), x, 2, 2, 1, 1,
                                1, 1);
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
        // prediction head: 1x1 conv to 16 channels, pixel-shuffle x4
        ggml_tensor* logits = conv1x1(ctx, prefix + ".proj", o);
        dmpn(logits, "cpp_dpt_logits");
        logits = pixel_shuffle(ctx, logits, 4);  // {W, H, 1, S}
        *out_depth = ggml_exp(ctx, logits);
    }

    // ---------- host-side inputs (shape-derived, cached per runtime)
    // ----------
    void prepare_host_inputs() {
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
        build_rope_rows(Hp, Wp, dh_bb, kPrefixBB, false, pbb, rows_cos_bb);
        build_rope_rows(Hp, Wp, dh_bb, kPrefixBB, true, pbb, rows_sin_bb);
        build_rope_rows(Hp, Wp, dh_agg, Ncr, false, pagg, rows_cos_agg);
        build_rope_rows(Hp, Wp, dh_agg, Ncr, true, pagg, rows_sin_agg);
        if (rope_native()) {
            build_rope_pos(Hp, Wp, kPrefixBB, host_rope_pos_bb);
            build_rope_pos(Hp, Wp, Ncr, host_rope_pos_agg);
            build_rope_ff(dh_bb, pbb, host_rope_ff_bb);
            build_rope_ff(dh_agg, pagg, host_rope_ff_agg);
        }
        // expand to full {dh, nh, T, S}: every (head, view) repeats the row set
        auto expand_rows = [&](const std::vector<float>& rows, int T,
                               int D_head, int nh, std::vector<float>& out) {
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
        expand_rows(rows_cos_bb, Nbb, dh_bb, nh_bb, host_cos_bb);
        expand_rows(rows_sin_bb, Nbb, dh_bb, nh_bb, host_sin_bb);
        expand_rows(rows_cos_agg, Nagg, dh_agg, nh_agg, host_cos_agg);
        expand_rows(rows_sin_agg, Nagg, dh_agg, nh_agg, host_sin_agg);
        {
            const int half_agg = dh_agg / 2;
            const size_t nrows = (size_t)nh_agg * Nagg * S;
            host_cos_agg_h.resize(nrows * (size_t)half_agg);
            host_sin_agg_h.resize(nrows * (size_t)half_agg);
            for (size_t i = 0; i < nrows; i++) {
                std::copy(host_cos_agg.begin() + i * (size_t)dh_agg,
                          host_cos_agg.begin() + i * (size_t)dh_agg + half_agg,
                          host_cos_agg_h.begin() + i * (size_t)half_agg);
                std::copy(host_sin_agg.begin() + i * (size_t)dh_agg,
                          host_sin_agg.begin() + i * (size_t)dh_agg + half_agg,
                          host_sin_agg_h.begin() + i * (size_t)half_agg);
            }
        }
        // dense-head uv embeddings: 4 taps at patch grid + fused at 1/4 res
        static const int kTapCh[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) {
            build_dpt_uv_embed(Hp, Wp, kTapCh[i], host_uv_dp[i]);
        }
        build_dpt_uv_embed(Hp * 4, Wp * 4, m->meta.dpt_features, host_uv_dp[4]);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (LOOPMAP_DUMP_ACTIVE()) {
            std::string d(LOOPMAP_DUMP_DIR());
            auto save = [&](const std::string& f, const std::vector<float>& v) {
                dump_write(d + "/" + f, v.data(), v.size() * sizeof(float));
            };
            save("cpp_rope_cos_bb.bin", host_cos_bb);
            save("cpp_rope_sin_bb.bin", host_sin_bb);
        }
#endif
    }

    // ---------- weights ----------
    // CUDA-parity hook (default off, so every existing model keeps its
    // native quantized GEMM path). Pi4Impl overrides it: CUDA's MMQ
    // kernels quantize ACTIVATIONS to q8_1 online (block scale = max/127),
    // whose noise floor (med rel 0.0054, p99 0.39 — measured vs a numpy
    // q8_1 simulation matching MMQ to 1.1e-6) is ~33x the weight-quant
    // noise. pi4's 18+16-block stack with massive activations amplifies
    // that chaotically on degenerate inputs (teaser identical-frame pair:
    // scale drifted 21%). Staging the quantized weights as F32 on CUDA
    // restores the GPU floor of the staged CPU path (CPU keeps f32
    // activations for f32 weights). Cost: VRAM grows to the
    // f32 tier and GEMMs run f32 cuBLAS — acceptable because pi4's
    // bottleneck is the sparse refiner's gather bandwidth, not GEMM
    // throughput.
    virtual bool dequant_quant_on_cuda() const { return false; }

    // Finer-grained CUDA staging: tensor-name prefixes whose QUANTIZED
    // weights are staged as F32 on a CUDA backend. NON-EMPTY overrides the
    // all-or-nothing hook above (default empty = every model that does not
    // override it keeps its existing behaviour byte-for-byte). Pi4Impl uses
    // this to EXCLUDE its scale head: prefix attribution on the kart gate
    // frames (2026-12-08) showed `shead.` is the ONLY prefix whose staging
    // makes the recovered metric scale WORSE — see Pi4Impl's comment.
    virtual std::vector<const char*> cuda_dequant_prefixes() const {
        return {};
    }

    // F16-weight staging hook: prefixes whose F32 weights are STORED as F16
    // on a CUDA backend (default empty). The point is the F16 im2col path:
    // the im2col kernel's dst type drives its write traffic, so an F16 dst
    // halves it and drops the f16->f32->f16 round trip. The caller MUST route
    // those convs through an F16 mul_mat helper (both operands F16) and MUST
    // keep biases / conv_transpose weights out of the list — a F16 bias added
    // to a F32 activation trips the binbcast type assert, and
    // ggml_conv_transpose_2d is F32-only. CUDA only; CPU/Vulkan keep F32 and
    // their conv helper falls back. MoGe2Impl uses this for its ConvStack
    // (im2col was 31.3% of its CUDA kernel time).
    virtual std::vector<const char*> f16_weight_prefixes() const { return {}; }

    // F16-NATIVE staging hook: prefixes whose GGUF-F16 weights are KEPT F16
    // on a CUDA backend instead of being widened to F32 (default empty, so
    // every model that does not override it keeps the widening).
    //
    // Why the widening exists: an F16 GGUF tensor is exactly representable
    // in F32, so staging it F32 makes the f16 tier bit-identical to the f32
    // tier. On CUDA that costs the F16 tensor-core path — the GEMM falls to
    // s1688gemm (TF32) and the activation is rounded to 10 mantissa bits.
    //
    // What keeping F16 buys (moge2 f16 tier, nsys 2026-12-08, 518x518 S=1):
    // 17.88 ms of 56.4 ms (31.7%, 159 instances) was cutlass s1688gemm TF32.
    // An F16-weight mul_mat runs h16816gemm instead, and the activation's
    // mantissa gets WIDER (F16 11 bit vs TF32 10 bit) — the precision risk
    // is the exponent range (5 vs 8 bit), not the mantissa, so it has to be
    // probed per model. MoGe2Impl lists its 144 encoder linears + 3 scale
    // head linears and keeps the default on every other arch.
    //
    // The prefix MUST only match LINEAR weights: a F16 conv weight would
    // reach conv_2d_f32's F32 im2col. MoGe2Impl's F16 tensors are exactly
    // {q,k,v,proj,fc1,fc2}.weight x 24 blocks + shead.{0,2,4}.weight (all
    // verified from the GGUF, no conv among them).
    virtual std::vector<const char*> f16_native_prefixes() const {
        // LoopMap fast profile: every LINEAR weight of the three hot modules
        // (see f16_gemm() above for the measurement). A conv weight can never
        // match — f16n_hit also requires ne0 >= 64, and the dense head keeps
        // its F32 im2col path.
        if (!f16_gemm()) return {};
        return {"bb.", "agg.", "cam.", "fusion."};
    }

    // Vulkan: FP32 accumulation on F16-weight mul_mats.
    //
    // ROOT CAUSE of the 2026-12-10b gate failure, found by reading
    // ggml_vk_get_mul_mat_mat_f16acc():
    //     if (src0_type == GGML_TYPE_F16)
    //         return prec == GGML_PREC_DEFAULT && device->fp16 &&
    //                !(device->coopmat_support &&
    //                !device->coopmat_acc_f16_support);
    // On this box fp16=1 and coopmat_acc_f16_support=1, so the F16-weight GEMM
    // is dispatched to the **f16acc** pipeline variant — FP16 accumulation over
    // a 1024/4096-wide inner product. The shader generator emits ACC_TYPE=float
    // by DEFAULT, but that is the OTHER variant; assuming the default from the
    // generator alone is exactly the mistake that shipped a 2-cell gate FAIL.
    //
    // ggml_prec_set_acc(r, GGML_PREC_F32) is the public-API equivalent on
    // Vulkan: it writes op_params[0], which
    // ggml_vk_get_mul_mat_mat_pipeline_map() reads as `prec`, and
    // `prec == GGML_PREC_DEFAULT` then fails, so f16acc becomes false.
    //
    // Cost/accuracy (S=2 @ 336x512, fast profile, 11 passes): turning the
    // f32acc pipeline on for EVERY F16 linear costs ~+67 ms (285.5 -> ~353 ms,
    // 0.87x torch) while turning it on only for the encoder ("bb.", which
    // runs once) plus the f32acc flash shader (fa_acc32) costs +5 ms and
    // clears all three vulkan-f16 fast gate cells with 1.5-6x headroom.
    // The aggregator's linears keep f16acc: its per-pass error is dominated
    // by the encoder state it consumes, not by its own GEMMs.
    // LOOPMAP_NO_VK_F16_ACC32 is the same-binary A/B control arm
    // (set-but-empty also disables, pitfall #30c).
    virtual bool vk_f16_acc32() const { return false; }

    // CPU-parity hook: tensor-name prefixes whose QUANTIZED weights are
    // staged as F32 on the CPU backend (default = the shared DINOv2
    // backbone; Dust3rImpl names its encoder "enc."). The prefix must cover
    // the encoder BLOCKS only: in every fleet GGUF the quantized tensors
    // under the prefix are exactly the backbone blocks (the other bb.* /
    // enc.* tensors are F32), and pi4's "enc." would additionally catch
    // the encoder->decoder projection (see Pi4Impl). Why the
    // backbone only: ggml-cpu's quantized matmul quantizes the ACTIVATIONS
    // too — Q8_0 per 32 elements under q8_0 weights, Q8_K per 256 under
    // K-quants (one fp16 scale for the whole 256-wide block;
    // ggml_compute_forward_mul_mat). The GPU backends keep the activation
    // rounding far coarser-grained (CUDA MMQ: q8_1 per 32, the hook above;
    // cuBLAS/Vulkan paths: f16 weights x f16/f32 activations), which is why
    // the same GGUF gates clean on CUDA/Vulkan. ViT token streams
    // carry per-channel outliers that make one 256-wide block scale crush
    // every small element of the block, so the CPU quant tiers used to
    // sit 1.5-5.6x above the GPU tiers on the same GGUF. Attribution by
    // staging subsets (teaser/kart gate frames, 2026-11-28; "all" = every
    // quantized tensor, encoder = this hook only):
    //   omega q8_0   depth  native 0.01707  encoder 0.00544  all 0.00513
    //   pi3   q5_K   lp     native 0.07286  encoder 0.05739  all 0.06089
    //   pi3x  q6_K   lp     native 0.08182  encoder 0.01886  all 0.01886
    //   mapanything q6_K depth native 0.02551 encoder 0.00509  all 0.00248
    //   vggt-1b q5_K depth  native 0.05879  encoder 0.04980  all 0.05008
    //   dust3r q6_K  lp     native 0.03234  encoder 0.01314  all 0.01263
    // (pi4 q8_0 kart CPU cell, three variants: native lp 0.00645 / scale rel
    // 0.01556; enc.blocks staged 0.00665 / 0.00501; enc.projection staged too
    // 0.01306 / 0.02242 -> pi4 stages the blocks only.)
    // The encoder explains the whole excess on every model, so the decoder
    // / head weights keep the native int8 dot and their RAM saving; the
    // staged part costs F32 RAM (302M params = 1.2 GB on the 518-family
    // backbones) and no measurable CPU time (pi3x q6_K P50 12.4-12.8 s
    // either way). LOOPMAP_CPU_NATIVE_QUANT=<non-empty> restores the
    // pre-2026-11-28 behaviour (not gate-covered; its floors are the
    // "native" column above and in benchmarks/results/gate_matrix.md).
    //
    // LoopMap is RECURRENT: the aggregator runs K times, so the CPU quantized
    // GEMM's activation rounding (q8_0 per 32 elements, q8_K per 256 under
    // K-quants) compounds pass over pass. Measured on the gate frames
    // (S=2, 336x512, CPU): with only "bb." staged the q8_0 stopping signals
    // drift 6.6e-2 relative at K=4 and 1.3e-1 at K=8 — enough to flip K_stop
    // when a signal sits near the cutoff — and the point cloud moves by 0.48
    // of its own scale. Staging the aggregator as well removes the compounding
    // (the tier then differs from f16 only by the weight rounding); the cost
    // is F32 RAM for those tensors and no measurable CPU time.
    // LOOPMAP_CPU_NATIVE_QUANT=<non-empty> restores the native int8 path (the
    // same-binary A/B control arm).
    virtual std::vector<const char*> cpu_dequant_prefixes() const {
        return {"bb.", "agg."};
    }

    // Fast-profile ggml-level knobs are not set from task code (AICore keeps
    // ggml-side configuration in the shared backend layer); the parity
    // profile this task defaults to does not need them.
    virtual void configure_backend_env() const {}

    bool stage_weights() {
        configure_backend_env();
        const size_t n = m->tensors.size();
        ggml_init_params wp{ggml_tensor_overhead() * n + (4u << 20), nullptr,
                            true};
        wctx = ggml_init(wp);
        if (!wctx) return false;
        w8_scale_wt.clear();
        // F16-stored weights are exactly representable in F32: staging them
        // as F32 makes the f16 GGUF tier bit-identical to the f32 tier on
        // every backend (the CUDA f16-weight GEMM kernels otherwise quantize
        // activations internally; the CPU backend already cast per call).
        // K-quants keep their native type — the quant IS the tier — unless
        // the model opts into CUDA dequant staging (hook above).
        const bool dq_cuda = dequant_quant_on_cuda() && backend_is_cuda();
        // Priority: (1) the LOOPMAP_CUDA_DEQUANT_PREFIXES env override (an
        // A/B probe, "none" = native int8), (2) the model's own
        // cuda_dequant_prefixes() hook, (3) the all-or-nothing
        // dequant_quant_on_cuda() hook.
        std::vector<std::string> dq_cuda_prefixes;
        bool dq_cuda_prefix_mode = false;
        if (backend_is_cuda()) {
            for (const char* p : cuda_dequant_prefixes())
                dq_cuda_prefixes.emplace_back(p);
            if (!dq_cuda_prefixes.empty()) dq_cuda_prefix_mode = true;
            if (!dq_cuda_prefix_mode && dq_cuda) {
                dq_cuda_prefixes.emplace_back("");
                dq_cuda_prefix_mode = true;
            }
            for (const auto& p : dq_cuda_prefixes)
                log_info("cuda dequant staging:   prefix '%s'",
                         p.empty() ? "<ALL>" : p.c_str());
        }
        std::vector<std::string> dq_cpu;
        if (be.is_cpu())
            for (const char* p : cpu_dequant_prefixes()) dq_cpu.emplace_back(p);
        auto dq_cpu_hit = [&dq_cpu](const std::string& name) {
            for (const auto& p : dq_cpu)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        size_t n_dq_cuda = 0, n_f16w = 0, n_f16n = 0;
        std::vector<std::string> f16w;
        // LOOPMAP_NO_F16CONV is the same-binary A/B control arm for the F16
        // im2col island (moge2: 2026-12-08). Unset = the island, which is the
        // shipped default; SET-BUT-EMPTY also disables, so an A/B "on" run must
        // UNSET the variable rather than clear it.
        if (backend_is_cuda())
            for (const char* p : f16_weight_prefixes()) f16w.emplace_back(p);
        // LOOPMAP_NO_F16NATIVE is the control arm for the F16-NATIVE linear
        // staging (same unset-is-on semantics as above).
        //
        // 2026-12-10b: the CUDA-only gate was the ROOT CAUSE of the moge2/moge3
        // Vulkan/CUDA gap. f16_native_prefixes() lists the 147 GGUF-F16 encoder
        // linears, but Vulkan never reached this branch, so every one of them
        // was widened to F32 and ran mul_mat_f32_f32, while CUDA ran
        // h16816gemm. tests/vk_ops_bench.cpp section F, 5 rounds under the
        // PRODUCTION backend options (KHR_coopmat): 12.490-12.561 ms weighted
        // for the F32 weights against 9.109-9.149 ms for F16 weights
        // = 1.37-1.38x, win 3.347-3.451 ms over the real 96/24/24/4/1 node
        // counts. The profile rows those cover are 16835.9 us of the 52902.8 us
        // total (31.8%).
        //
        // Precision is not a guess here: ggml-vulkan's shader generator emits
        // ACC_TYPE=float by default (vulkan-shaders-gen.cpp
        // base_dict["ACC_TYPE"] = f16acc ? "float16_t" : "float", and f16acc is
        // a SEPARATE opt-in variant), so the F16 operands still accumulate in
        // FP32 — the same property ggml patch 0005 buys on CUDA. What changes
        // is that src0 is read as F16 and src1 is rounded to F16 for the
        // coopmat path, which is exactly what CUDA's h16816gemm already does;
        // the gate is the arbiter and is re-run in full with the thresholds
        // untouched.
        std::vector<std::string> f16n;
        if (backend_is_cuda() || backend_is_vulkan()) {
            for (const char* p : f16_native_prefixes()) f16n.emplace_back(p);
        }
        auto f16n_hit = [&f16n](const std::string& name) {
            // LINEAR weights only: a F16 conv weight would reach conv_2d_f32's
            // F32 im2col and silently undo the F16 conv island. A linear's
            // ne[0] is its input width (>= 64 everywhere in the fleet); a
            // conv kernel is <= 7. The caller passes the name only, so the
            // shape check happens in staged_type.
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            for (const auto& p : f16n)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        auto f16w_hit = [&f16w](const std::string& name) {
            // weights only: a F16 bias under a F32 activation asserts in
            // binbcast (ggml_add does not type-check). Of the resampler
            // weights only the conv_transpose one (".0.weight") must stay
            // F32 — ggml_conv_transpose_2d is F32-only. Its ".1.weight" is an
            // ordinary 3x3 conv and is the LARGEST im2col in the graph (592x592
            // at ConvStack level 4), so excluding it here cost 17 F32 im2cols
            // of 10.4 ms.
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
        // Vulkan quantized tiers: ggml-vulkan's quantized mul_mat runs an
        // integer dot product, which on this GPU is 2.8x slower than the F16
        // coopmat path the f16 tier gets (measured per refine pass: q8_0
        // 26176 us of MUL_MAT against 23483 us for the same shapes as F16,
        // and the elementwise/flash rows move with it). Dequantizing the
        // weight ONCE at staging buys the coopmat path at the price of F16
        // RAM. LOOPMAP_VK_DEQUANT_PREFIXES is the attribution probe
        // ("none" = the native integer path).
        std::vector<std::string> dq_vk;
        size_t n_dq_vk = 0;
        if (backend_is_vulkan()) dq_vk = {"bb.", "agg.", "cam.", "fusion."};
        auto dq_vk_hit = [&dq_vk](const std::string& name) {
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            for (const auto& p : dq_vk)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        // CUDA quantized tiers: the same accuracy argument, one level deeper.
        // ggml-cuda's MMQ path quantizes the ACTIVATION to q8_1 as well as the
        // weight, so the q8_0 tier takes a second rounding the parity profile
        // (which dequantizes per call) does not. Measured on the official
        // ETH3D bench, 130 sets: the fast profile's `pose_auc_5` drops 5.69
        // points (86.46 -> 80.77) and `ray_dirs_err_deg` moves 1.5e-2, while
        // the parity profile stays at 0.15 points. Staging the weight as F16
        // once routes the GEMM to the same cuBLAS F16 path the f16 tier uses,
        // with no activation quantization.
        // LOOPMAP_NO_CUDA_DEQUANT / LOOPMAP_CUDA_F16_DEQUANT_PREFIXES are the
        // A/B arms ("none" = the native int8 MMQ path). The F16 list has its
        // OWN variable: LOOPMAP_CUDA_DEQUANT_PREFIXES drives the F32 dequant
        // staging above, and sharing one name made the two probes silently
        // confound each other (a prefix probe for the F16 path also switched
        // every non-matching quantized tensor back to native int8).
        std::vector<std::string> dq_cu16;
        size_t n_dq_cu16 = 0;
        if (backend_is_cuda() && f16_gemm())
            dq_cu16 = {"bb.", "agg.", "cam.", "fusion."};
        auto dq_cu16_hit = [&dq_cu16](const std::string& name) {
            if (name.size() < 7 ||
                name.compare(name.size() - 7, 7, ".weight") != 0)
                return false;
            for (const auto& p : dq_cu16)
                if (name.rfind(p, 0) == 0) return true;
            return false;
        };
        // W8A16 trunk quantization applies only when the resolved schedule
        // asked for it. The fast CUDA profile keeps the INT8 values resident
        // as ggml Q8_0 blocks (block d = 1, exact int8 payload) plus an F32
        // per-row scale side tensor consumed through ggml_mul_mat_ext src[2],
        // so the memory saving is real; f32_accuracy / CPU keep the staging-
        // time dequantization as the exact numeric reference.
        // LOOPMAP_W8A16_DEQUANT_STAGE=1 is the same-binary A/B arm.
        const bool w8a16 = opts.quantize_weights;
        const bool w8a16_resident = w8a16 && f16_gemm() &&
                                    !aicore::loopmap_ab_control_enabled(
                                            "LOOPMAP_W8A16_DEQUANT_STAGE");
        size_t n_w8a16 = 0;
        size_t w8a16_staged_bytes = 0, w8a16_f16_bytes = 0;
        // Metal staging counters (F32-accuracy dequant / fast F16 staging).
        size_t n_dq_metal32 = 0, n_dq_metal16 = 0, n_f16_island = 0;
        auto staged_type =
                [&dq_cuda_prefixes, dq_cuda_prefix_mode, dq_cuda, &dq_cpu_hit,
                 &n_dq_cuda, &f16w_hit, &f16n_hit, &n_f16w, &n_f16n, &dq_vk_hit,
                 &n_dq_vk, &dq_cu16_hit, &n_dq_cu16, w8a16, w8a16_resident,
                 &n_dq_metal32, &n_dq_metal16, &n_f16_island, this](
                        const std::string& name, ggml_type t, int64_t ne0) {
                    // W8A16 takes precedence over the generic F16/F32 staging
                    // rules: its source weights are ordinary F16/F32 tensors in
                    // the f16 GGUF.
                    if (w8a16 && is_w8a16_weight_name(name)) {
                        if (w8a16_resident &&
                            ne0 % (int64_t)ggml_blck_size(GGML_TYPE_Q8_0) == 0)
                            return GGML_TYPE_Q8_0;
                        // Dequantized at staging. Metal stages the W8A16
                        // trunk weights F16 in BOTH profiles: the non-tensor
                        // mul_mm f32_f32 kernel rounds its operands to half
                        // for simdgroup MMA anyway, so F16 storage is
                        // bit-identical (same PLY sha256) and halves the
                        // weight reads (buffer 4.58 -> 2.77 GB). CUDA/Vulkan
                        // keep F16 on the fast profile, F32 on f32_accuracy;
                        // CPU stays F32.
                        if (ggml_is_quantized(t))
                            return (f16_fast_storage() || be.is_metal())
                                           ? GGML_TYPE_F16
                                           : GGML_TYPE_F32;
                        if (t == GGML_TYPE_F16)
                            return (f16_fast_storage() || be.is_metal())
                                           ? GGML_TYPE_F16
                                           : GGML_TYPE_F32;
                        if (t == GGML_TYPE_F32) return GGML_TYPE_F32;
                    }
                    // Metal fast-profile F16 activation island: the aggregator
                    // norm / bias / LayerScale parameters are staged F16 so the
                    // island blocks keep their dtype end to end (F16 norm
                    // affine, F16 linear bias, F16 LayerScale).
                    if (metal_f16_act() && metal_island_param_hit(name) &&
                        (t == GGML_TYPE_F32 || t == GGML_TYPE_F16)) {
                        if (t == GGML_TYPE_F32) n_f16_island++;
                        return GGML_TYPE_F16;
                    }
                    if (t == GGML_TYPE_F16) {
                        // keep the GGUF's F16 where the model asks for it (CUDA
                        // and Vulkan: f16n is empty elsewhere, so CPU keeps
                        // widening).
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
                    if (!ggml_is_quantized(t)) return t;
                    // Metal: the F32-accuracy profile dequantizes the
                    // remaining quantized tensors at staging (F32 matmul,
                    // matching the CPU/CUDA reference); the fast profile
                    // stages quantized linear weights as F16 for the
                    // simdgroup F16 matrix path.
                    if (be.is_metal() && legacy_quant(t)) {
                        if (opts.f32_accuracy) {
                            n_dq_metal32++;
                            return GGML_TYPE_F32;
                        }
                        if (ne0 >= 64 && name.size() >= 7 &&
                            name.compare(name.size() - 7, 7, ".weight") == 0) {
                            n_dq_metal16++;
                            return GGML_TYPE_F16;
                        }
                    }
                    if (dq_vk_hit(name) && ne0 >= 64) {
                        n_dq_vk++;
                        return GGML_TYPE_F16;
                    }
                    if (dq_cu16_hit(name) && ne0 >= 64) {
                        n_dq_cu16++;
                        return GGML_TYPE_F16;
                    }
                    if (dq_cuda_prefix_mode) {
                        for (const auto& p : dq_cuda_prefixes)
                            if (name.rfind(p, 0) == 0) {
                                n_dq_cuda++;
                                return GGML_TYPE_F32;
                            }
                        return t;
                    }
                    if (dq_cuda) {
                        n_dq_cuda++;
                        return GGML_TYPE_F32;
                    }
                    if (dq_cpu_hit(name)) return GGML_TYPE_F32;
                    return t;
                };
        for (const auto& [name, ht] : m->tensors) {
            ggml_tensor* t = ggml_new_tensor(
                    wctx, staged_type(name, ht.type, ht.ne[0]), 4, ht.ne);
            ggml_set_name(t, name.c_str());
            wt[name] = t;
            if (w8a16_resident && t->type == GGML_TYPE_Q8_0 &&
                is_w8a16_weight_name(name) && ht.ne[2] == 1 && ht.ne[3] == 1) {
                ggml_tensor* sc =
                        ggml_new_tensor_1d(wctx, GGML_TYPE_F32, ht.ne[1]);
                ggml_set_name(sc, (name + ".w8scale").c_str());
                w8_scale_wt[name] = sc;
            }
        }
        // ---- fused q/k/v weights ----
        // Three GEMMs of width C become one of width 3C. On a 128-core GPU the
        // fused shape is 24 x 11 tiles against 8 x 11, i.e. it fills a wave
        // the three separate calls never do, and it removes two bias adds and
        // two activation converts per block. Built ONCE here (never inside a
        // graph, where the concat would re-run every pass).
        struct QkvGroup {
            ggml_tensor *out_w = nullptr, *out_b = nullptr;
            ggml_tensor* out_scale = nullptr;
            ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
            ggml_tensor *qb = nullptr, *kb = nullptr, *vb = nullptr;
        };
        std::vector<QkvGroup> qkv_groups;
        if (qkv_fusion()) {
            static const std::string sfx = ".attn.q.weight";
            for (const auto& [name, ht] : m->tensors) {
                if (name.size() <= sfx.size() ||
                    name.compare(name.size() - sfx.size(), sfx.size(), sfx) !=
                            0)
                    continue;
                const std::string base =
                        name.substr(0, name.size() - sfx.size());
                ggml_tensor* tq = find_opt(base + ".attn.q.weight");
                ggml_tensor* tk = find_opt(base + ".attn.k.weight");
                ggml_tensor* tv = find_opt(base + ".attn.v.weight");
                if (!tq || !tk || !tv) continue;
                if (tq->type != tk->type || tq->type != tv->type) continue;
                if (tq->ne[0] != tk->ne[0] || tq->ne[0] != tv->ne[0]) continue;
                if (tq->ne[1] != tk->ne[1] || tq->ne[1] != tv->ne[1]) continue;
                if (tq->ne[0] < 64) continue;  // conv / tiny, never a linear
                QkvGroup g;
                g.q = tq;
                g.k = tk;
                g.v = tv;
                g.out_w = ggml_new_tensor_2d(wctx, tq->type, tq->ne[0],
                                             tq->ne[1] * 3);
                ggml_set_name(g.out_w, (base + ".attn.qkv.weight").c_str());
                wt[base + ".attn.qkv.weight"] = g.out_w;
                if (w8a16_resident && g.out_w->type == GGML_TYPE_Q8_0) {
                    g.out_scale = ggml_new_tensor_1d(wctx, GGML_TYPE_F32,
                                                     g.out_w->ne[1]);
                    ggml_set_name(g.out_scale,
                                  (base + ".attn.qkv.weight.w8scale").c_str());
                    w8_scale_wt[base + ".attn.qkv.weight"] = g.out_scale;
                }
                g.qb = find_opt(base + ".attn.q.bias");
                g.kb = find_opt(base + ".attn.k.bias");
                g.vb = find_opt(base + ".attn.v.bias");
                if (g.qb && g.kb && g.vb) {
                    g.out_b = ggml_new_tensor_1d(wctx, g.qb->type,
                                                 g.qb->ne[0] * 3);
                    ggml_set_name(g.out_b, (base + ".attn.qkv.bias").c_str());
                    wt[base + ".attn.qkv.bias"] = g.out_b;
                }
                qkv_groups.push_back(g);
            }
            log_info("qkv fusion: %zu fused attention weights",
                     qkv_groups.size());
        }
        // ---- LayerScale folded into the projection ----
        // block(): x + ls1 * (proj(attn) + b) and h + ls2 * (fc2(mlp) + b).
        // The gamma is a per-OUTPUT-channel vector, so it is a pure rescale of
        // the weight rows and the bias: W'[i,j] = W[i,j]*g[j], b'[j] =
        // b[j]*g[j]. That removes one full-tensor multiply per block half AND
        // makes the bias add and the residual add two consecutive same-shape
        // ADDs, which ggml-vulkan's MULTI_ADD fusion collapses into one
        // dispatch.
        struct LsGroup {
            ggml_tensor *gamma = nullptr, *w = nullptr, *b = nullptr;
            ggml_tensor *out_w = nullptr, *out_b = nullptr;
        };
        std::vector<LsGroup> ls_groups;
        if (ls_fold()) {
            static const struct {
                const char* g;
                const char* lin;
            } kMap[2] = {{".ls1.gamma", ".attn.proj"},
                         {".ls2.gamma", ".mlp.fc2"}};
            for (const auto& [name, ht] : m->tensors) {
                for (const auto& mp : kMap) {
                    const std::string sfx = mp.g;
                    if (name.size() <= sfx.size() ||
                        name.compare(name.size() - sfx.size(), sfx.size(),
                                     sfx) != 0)
                        continue;
                    const std::string base =
                            name.substr(0, name.size() - sfx.size());
                    ggml_tensor* g = find_opt(name);
                    ggml_tensor* wv = find_opt(base + mp.lin + ".weight");
                    ggml_tensor* bv = find_opt(base + mp.lin + ".bias");
                    if (!g || !wv || !bv) continue;
                    if (wv->type != GGML_TYPE_F32 && wv->type != GGML_TYPE_F16)
                        continue;
                    if (bv->type != GGML_TYPE_F32 && bv->type != GGML_TYPE_F16)
                        continue;
                    if (wv->ne[1] != g->ne[0]) continue;  // gamma is per-output
                    if (bv->ne[0] != g->ne[0]) continue;
                    LsGroup lg;
                    lg.gamma = g;
                    lg.w = wv;
                    lg.b = bv;
                    lg.out_w = ggml_new_tensor_2d(wctx, wv->type, wv->ne[0],
                                                  wv->ne[1]);
                    ggml_set_name(lg.out_w,
                                  (base + mp.lin + ".weight.ls").c_str());
                    wt[base + mp.lin + ".weight.ls"] = lg.out_w;
                    lg.out_b = ggml_new_tensor_1d(wctx, bv->type, bv->ne[0]);
                    ggml_set_name(lg.out_b,
                                  (base + mp.lin + ".bias.ls").c_str());
                    wt[base + mp.lin + ".bias.ls"] = lg.out_b;
                    ls_groups.push_back(lg);
                }
            }
            log_info("layerscale fold: %zu folded projections",
                     ls_groups.size());
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, be.handle);
        if (!wbuf) {
            oom = true;
            io_error = "weight buffer allocation failed";
            return false;
        }
        weights_buffer_bytes_ = ggml_backend_buffer_get_size(wbuf);
        size_t n_dq_cpu = 0, n_quant = 0, n_f16_gguf = 0;
        std::map<std::string, std::vector<float>> w8_scale_host;
        for (const auto& [name, ht] : m->tensors) {
            if (ggml_is_quantized(ht.type)) n_quant++;
            if (ht.type == GGML_TYPE_F16) n_f16_gguf++;
            if (w8a16 && is_w8a16_weight_name(name) && ht.ne[2] == 1 &&
                ht.ne[3] == 1 && ht.ne[0] > 0 && ht.ne[1] > 0 &&
                (wt[name]->type == GGML_TYPE_Q8_0 ||
                 wt[name]->type == GGML_TYPE_F32 ||
                 wt[name]->type == GGML_TYPE_F16)) {
                // Per-output-channel INT8 quantization (W8A16Linear
                // semantics): resident Q8_0 keeps the exact int8 payload
                // (block d = 1) and the F32 per-row scale in the side tensor;
                // the staging arm dequantizes once into the fast-profile
                // storage dtype as the exact numeric reference.
                const int64_t ncols = ht.ne[0], nrows = ht.ne[1];
                const ggml_type src_t = ht.type;
                const ggml_to_float_t to_float =
                        ggml_get_type_traits(src_t)->to_float;
                const size_t row_bytes = ggml_row_size(src_t, ncols);
                std::vector<float> row((size_t)ncols);
                std::vector<int8_t> q((size_t)ncols);
                std::vector<float> deq((size_t)ncols);
                const bool dst_q8 = wt[name]->type == GGML_TYPE_Q8_0;
                const bool dst_f16 = wt[name]->type == GGML_TYPE_F16;
                const auto scale_it = w8_scale_wt.find(name);
                const bool dst_q8_scaled =
                        dst_q8 && scale_it != w8_scale_wt.end();
                const size_t q8_row_bytes =
                        dst_q8 ? ggml_row_size(GGML_TYPE_Q8_0, ncols) : 0;
                std::vector<uint8_t> outbuf(
                        dst_q8 ? (size_t)nrows * q8_row_bytes
                               : (size_t)nrows * ncols *
                                         (dst_f16 ? sizeof(ggml_fp16_t)
                                                  : sizeof(float)));
                std::vector<float> scale_host;
                if (dst_q8_scaled) scale_host.resize((size_t)nrows);
                for (int64_t r = 0; r < nrows; r++) {
                    const uint8_t* src_row =
                            ht.data.data() + (size_t)r * row_bytes;
                    if (src_t == GGML_TYPE_F32) {
                        memcpy(row.data(), src_row,
                               (size_t)ncols * sizeof(float));
                    } else if (src_t == GGML_TYPE_F16) {
                        const auto* h16 =
                                reinterpret_cast<const ggml_fp16_t*>(src_row);
                        for (int64_t i = 0; i < ncols; i++)
                            row[(size_t)i] = ggml_fp16_to_fp32(h16[i]);
                    } else if (to_float) {
                        to_float(src_row, row.data(), ncols);
                    } else {
                        log_error("w8a16: unsupported source type for %s",
                                  name.c_str());
                        return false;
                    }
                    if (dst_q8) {
                        float scale = 0.0f;
                        w8a16_quant_row(row.data(), ncols, q.data(), &scale);
                        // Block d = 1 (exact in fp16); the F32 per-row scale
                        // is carried by the side tensor and consumed by the
                        // backend W8A16 dequant kernel.
                        const ggml_fp16_t d = ggml_fp32_to_fp16(1.0f);
                        if (dst_q8_scaled) scale_host[(size_t)r] = scale;
                        uint8_t* dst_row =
                                outbuf.data() + (size_t)r * q8_row_bytes;
                        for (size_t b = 0; b < q8_row_bytes / 34; b++) {
                            uint8_t* blk = dst_row + b * 34;
                            memcpy(blk, &d, sizeof(d));
                            memcpy(blk + sizeof(d), q.data() + b * 32, 32);
                        }
                    } else {
                        w8a16_dequant_row(row.data(), ncols, deq.data());
                        if (dst_f16) {
                            auto* dst = reinterpret_cast<ggml_fp16_t*>(
                                                outbuf.data()) +
                                        (size_t)r * ncols;
                            for (int64_t i = 0; i < ncols; i++)
                                dst[i] = ggml_fp32_to_fp16(deq[(size_t)i]);
                        } else {
                            float* dst =
                                    reinterpret_cast<float*>(outbuf.data()) +
                                    (size_t)r * ncols;
                            memcpy(dst, deq.data(),
                                   (size_t)ncols * sizeof(float));
                        }
                    }
                }
                ggml_backend_tensor_set(wt[name], outbuf.data(), 0,
                                        outbuf.size());
                if (dst_q8_scaled) {
                    ggml_backend_tensor_set(scale_it->second, scale_host.data(),
                                            0,
                                            scale_host.size() * sizeof(float));
                    w8_scale_host[name] = scale_host;
                }
                w8a16_staged_bytes += outbuf.size();
                if (dst_q8_scaled)
                    w8a16_staged_bytes += (size_t)nrows * sizeof(float);
                w8a16_f16_bytes += (size_t)nrows * ncols * sizeof(ggml_fp16_t);
                n_w8a16++;
                continue;
            }
            if (ht.type == GGML_TYPE_F16) {
                const int64_t nels = ht.ne[0] * ht.ne[1] * ht.ne[2] * ht.ne[3];
                if (wt[name]->type == GGML_TYPE_F16) {
                    // kept F16 (f16_native_prefixes): the GGUF bytes are
                    // already exactly what the backend wants.
                    ggml_backend_tensor_set(wt[name], ht.data.data(), 0,
                                            nels * sizeof(ggml_fp16_t));
                    continue;
                }
                std::vector<float> f32((size_t)nels);
                const auto* h16 =
                        reinterpret_cast<const ggml_fp16_t*>(ht.data.data());
                for (int64_t i = 0; i < nels; i++)
                    f32[(size_t)i] = ggml_fp16_to_fp32(h16[i]);
                ggml_backend_tensor_set(wt[name], f32.data(), 0,
                                        nels * sizeof(float));
            } else if (ggml_is_quantized(ht.type) &&
                       wt[name]->type == GGML_TYPE_F32) {
                if (be.is_cpu()) n_dq_cpu++;
                // row-wise dequantization via the type traits (same code
                // path the CPU backend uses before its f32 dot products)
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
            } else if (ggml_is_quantized(ht.type) &&
                       wt[name]->type == GGML_TYPE_F16) {
                // Vulkan quantized tier staged as F16: dequantize row-wise and
                // narrow once, so the mul_mat reaches the coopmat F16 pipeline
                // instead of ggml-vulkan's integer dot product.
                const int64_t nrows = ht.ne[1] * ht.ne[2] * ht.ne[3];
                const size_t row_bytes = ggml_row_size(ht.type, ht.ne[0]);
                std::vector<float> f32((size_t)ht.ne[0]);
                std::vector<ggml_fp16_t> h16((size_t)(nrows * ht.ne[0]));
                const ggml_to_float_t to_float =
                        ggml_get_type_traits(ht.type)->to_float;
                for (int64_t r = 0; r < nrows; r++) {
                    to_float(ht.data.data() + (size_t)r * row_bytes, f32.data(),
                             ht.ne[0]);
                    ggml_fp16_t* dst_row = h16.data() + (size_t)r * ht.ne[0];
                    for (int64_t i = 0; i < ht.ne[0]; i++)
                        dst_row[i] = ggml_fp32_to_fp16(f32[(size_t)i]);
                }
                ggml_backend_tensor_set(wt[name], h16.data(), 0,
                                        h16.size() * sizeof(ggml_fp16_t));
            } else if (ht.type == GGML_TYPE_F32 &&
                       wt[name]->type == GGML_TYPE_F16) {
                const int64_t nels = ht.ne[0] * ht.ne[1] * ht.ne[2] * ht.ne[3];
                std::vector<ggml_fp16_t> h16((size_t)nels);
                const float* f32 =
                        reinterpret_cast<const float*>(ht.data.data());
                for (int64_t i = 0; i < nels; i++)
                    h16[(size_t)i] = ggml_fp32_to_fp16(f32[i]);
                ggml_backend_tensor_set(wt[name], h16.data(), 0,
                                        nels * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(wt[name], ht.data.data(), 0,
                                        nbytes_of(ht.type, ht.ne));
            }
        }
        for (auto& g : qkv_groups) {
            const size_t rb = ggml_row_size(g.out_w->type, g.out_w->ne[0]);
            const size_t chunk = rb * (size_t)g.q->ne[1];
            std::vector<uint8_t> buf(chunk * 3);
            ggml_backend_tensor_get(g.q, buf.data(), 0, chunk);
            ggml_backend_tensor_get(g.k, buf.data() + chunk, 0, chunk);
            ggml_backend_tensor_get(g.v, buf.data() + 2 * chunk, 0, chunk);
            ggml_backend_tensor_set(g.out_w, buf.data(), 0, buf.size());
            if (g.out_scale) {
                std::vector<float> sc;
                sc.reserve((size_t)g.q->ne[1] * 3);
                // Reconstruct the fused per-row scales from the q/k/v scale
                // entries already filled by the staging loop.
                const std::string qn(g.q->name);
                const std::string base = qn.substr(
                        0, qn.size() - std::string(".attn.q.weight").size());
                for (const std::string suffix :
                     {".attn.q.weight", ".attn.k.weight", ".attn.v.weight"}) {
                    const auto it = w8_scale_host.find(base + suffix);
                    if (it == w8_scale_host.end()) {
                        log_error("w8a16: missing qkv scale for %s",
                                  (base + suffix).c_str());
                        return false;
                    }
                    sc.insert(sc.end(), it->second.begin(), it->second.end());
                }
                ggml_backend_tensor_set(g.out_scale, sc.data(), 0,
                                        sc.size() * sizeof(float));
            }
            if (g.out_b) {
                const size_t bs = ggml_nbytes(g.qb);
                std::vector<uint8_t> bb(bs * 3);
                ggml_backend_tensor_get(g.qb, bb.data(), 0, bs);
                ggml_backend_tensor_get(g.kb, bb.data() + bs, 0, bs);
                ggml_backend_tensor_get(g.vb, bb.data() + 2 * bs, 0, bs);
                ggml_backend_tensor_set(g.out_b, bb.data(), 0, bb.size());
            }
        }
        if (!ls_groups.empty()) {
            auto read_f32 = [](ggml_tensor* t, std::vector<float>& out) {
                const int64_t n = ggml_nelements(t);
                out.resize((size_t)n);
                if (t->type == GGML_TYPE_F32) {
                    ggml_backend_tensor_get(t, out.data(), 0,
                                            (size_t)n * sizeof(float));
                } else {
                    std::vector<ggml_fp16_t> h((size_t)n);
                    ggml_backend_tensor_get(t, h.data(), 0,
                                            (size_t)n * sizeof(ggml_fp16_t));
                    for (int64_t i = 0; i < n; i++)
                        out[(size_t)i] = ggml_fp16_to_fp32(h[(size_t)i]);
                }
            };
            auto write_f32 = [](ggml_tensor* t, const std::vector<float>& v) {
                const int64_t n = ggml_nelements(t);
                if (t->type == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(t, v.data(), 0,
                                            (size_t)n * sizeof(float));
                } else {
                    std::vector<ggml_fp16_t> h((size_t)n);
                    for (int64_t i = 0; i < n; i++)
                        h[(size_t)i] = ggml_fp32_to_fp16(v[(size_t)i]);
                    ggml_backend_tensor_set(t, h.data(), 0,
                                            (size_t)n * sizeof(ggml_fp16_t));
                }
            };
            for (auto& lg : ls_groups) {
                const int64_t C = lg.gamma->ne[0];
                const int64_t K = lg.w->ne[0];
                std::vector<float> gam, w32, b32;
                read_f32(lg.gamma, gam);
                read_f32(lg.w, w32);
                read_f32(lg.b, b32);
                for (int64_t j = 0; j < C; j++) {
                    const float gj = gam[(size_t)j];
                    for (int64_t i = 0; i < K; i++)
                        w32[(size_t)j * K + i] *= gj;
                    b32[(size_t)j] *= gj;
                }
                write_f32(lg.out_w, w32);
                write_f32(lg.out_b, b32);
            }
        }
        if (!dq_cpu.empty() && n_quant > 0 && n_dq_cpu == 0) {
            // a stale prefix list would silently restore the noisy path
            log_error(
                    "cpu dequant staging: no quantized tensor matches the "
                    "prefix list");
            return false;
        }
        if (dq_cuda_prefix_mode && !dq_cuda_prefixes.empty() && n_quant > 0 &&
            n_dq_cuda == 0) {
            // same guard for the CUDA prefix list: a stale prefix would
            // silently restore the native int8 MMQ path
            log_error(
                    "cuda dequant staging: no quantized tensor matches the "
                    "prefix list");
            return false;
        }
        log_info("weights staged: %zu tensors, buffer %.2f GB", n,
                 ggml_backend_buffer_get_size(wbuf) / 1e9);
        if (n_dq_cpu > 0)
            log_info("cpu dequant staging: %zu of %zu quantized tensors -> F32",
                     n_dq_cpu, n_quant);
        if (n_dq_cuda > 0 || dq_cuda_prefix_mode)
            log_info(
                    "cuda dequant staging: %zu of %zu quantized tensors -> F32",
                    n_dq_cuda, n_quant);
        if (n_dq_vk > 0)
            log_info(
                    "vulkan dequant staging: %zu of %zu quantized tensors -> "
                    "F16",
                    n_dq_vk, n_quant);
        if (n_dq_cu16 > 0)
            log_info(
                    "cuda dequant staging: %zu of %zu quantized tensors -> F16",
                    n_dq_cu16, n_quant);
        if (n_dq_metal32 > 0)
            log_info(
                    "metal dequant staging: %zu of %zu quantized tensors -> "
                    "F32",
                    n_dq_metal32, n_quant);
        if (n_dq_metal16 > 0)
            log_info(
                    "metal fast staging: %zu of %zu quantized tensors -> F16",
                    n_dq_metal16, n_quant);
        if (n_f16_island > 0)
            log_info(
                    "metal f16 island staging: %zu aggregator parameters -> "
                    "F16",
                    n_f16_island);
        if (n_f16w > 0)
            log_info("f16 weight staging: %zu F32 weights -> F16", n_f16w);
        if (!f16n.empty() && n_f16_gguf > 0 && n_f16n == 0) {
            // a stale prefix would silently leave the TF32 path in place. Only
            // an error when the GGUF actually HAS F16 tensors: a quantized
            // tier carries none, and the hook is a no-op there by design.
            log_error(
                    "f16 native staging: no F16 tensor matches the prefix "
                    "list");
            return false;
        }
        if (n_f16n > 0)
            log_info("f16 native staging: %zu F16 weights kept F16", n_f16n);
        if (w8a16) {
            const double staged_gb = (double)w8a16_staged_bytes / 1e9;
            const double f16_gb = (double)w8a16_f16_bytes / 1e9;
            w8a16_resident_bytes_ =
                    w8a16_resident && w8a16_staged_bytes < w8a16_f16_bytes
                            ? w8a16_staged_bytes
                            : 0;
            w8a16_f16_bytes_ = w8a16_f16_bytes;
            if (w8a16_resident_bytes_ > 0) {
                log_info(
                        "w8a16 quantization: %zu trunk linear weights -> "
                        "INT8 Q8_0 resident (per-row scale, %.3f GB vs "
                        "%.3f GB F16, saved %.3f GB)",
                        n_w8a16, staged_gb, f16_gb, f16_gb - staged_gb);
            } else {
                log_info(
                        "w8a16 quantization: %zu trunk linear weights -> "
                        "INT8 dequantized on staging (%.3f GB, F16 "
                        "reference %.3f GB)",
                        n_w8a16, staged_gb, f16_gb);
            }
        }
        return true;
    }

    // ---------- graphs ----------
    // ENCODE / REFINE / DECODE (see the file header). Each graph has its own
    // context, gallocr and static-input buffer; the state tensors live in a
    // fourth buffer shared by all three, so no graph depends on another
    // graph's pool.
    bool build_graphs() {
        prepare_host_inputs();
        if (!build_inputs()) return false;
        // The memory-efficient schedule owns its own (chunked) state and never
        // builds the three plain graphs: on a long sequence the plain refine
        // pool alone is exactly what the schedule exists to avoid.
        if (uses_chunked_schedule()) return build_me_graphs();
        if (!build_state()) return false;
        return build_encode_graph() && build_refine_graph() &&
               build_decode_graph();
    }

    // The static inputs of EVERY graph, in one context and one buffer: the
    // plain schedule and the memory-efficient inventory read the same tensors,
    // and no gallocr pool owns them (they must survive across runs).
    bool build_inputs() {
        ictx_enc = ggml_init({ggml_tensor_overhead() * 32, nullptr, true});
        if (!ictx_enc) return false;
        in_images = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, W, H, 3, S);
        ggml_set_input(in_images);
        in_mean = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, 1, 1, 3, 1);
        in_std = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, 1, 1, 3, 1);
        in_cos_bb = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, dh_bb, nh_bb,
                                       Nbb, S);
        in_sin_bb = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, dh_bb, nh_bb,
                                       Nbb, S);
        ggml_set_input(in_cos_bb);
        ggml_set_input(in_sin_bb);
        // the fusion gate (pass 1 runs the fusion branch behind a 0 gate)
        in_gate = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, 1, 1, 1, 1);
        in_gate_x0 = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_gate);
        ggml_set_input(in_gate_x0);
        const int rope_w = rope_half() ? dh_agg / 2 : dh_agg;
        in_cos_agg = ggml_new_tensor_4d(ictx_enc, act_type(), rope_w, nh_agg,
                                        Nagg, S);
        in_sin_agg = ggml_new_tensor_4d(ictx_enc, act_type(), rope_w, nh_agg,
                                        Nagg, S);
        ggml_set_input(in_cos_agg);
        ggml_set_input(in_sin_agg);
        if (rope_native()) {
            in_rope_pos_bb =
                    ggml_new_tensor_1d(ictx_enc, GGML_TYPE_I32, 4 * Nbb);
            in_rope_pos_agg =
                    ggml_new_tensor_1d(ictx_enc, GGML_TYPE_I32, 4 * Nagg);
            in_rope_ff_bb =
                    ggml_new_tensor_1d(ictx_enc, GGML_TYPE_F32, dh_bb / 2);
            in_rope_ff_agg =
                    ggml_new_tensor_1d(ictx_enc, GGML_TYPE_F32, dh_agg / 2);
            ggml_set_input(in_rope_pos_bb);
            ggml_set_input(in_rope_pos_agg);
            ggml_set_input(in_rope_ff_bb);
            ggml_set_input(in_rope_ff_agg);
        }
        // the dense head's pixel grid + the camera head's FoV clamp
        in_fov_min = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_set_input(in_fov_min);
        static const int kTapChDpt[4] = {256, 512, 1024, 1024};
        for (int i = 0; i < 4; i++) {
            uv_dp[i] = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, Wp, Hp,
                                          kTapChDpt[i], 1);
            ggml_set_input(uv_dp[i]);
        }
        uv_dp[4] = ggml_new_tensor_4d(ictx_enc, GGML_TYPE_F32, Wp * 4, Hp * 4,
                                      m->meta.dpt_features, 1);
        ggml_set_input(uv_dp[4]);

        ibuf_enc = ggml_backend_alloc_ctx_tensors(ictx_enc, be.handle);
        if (!ibuf_enc) {
            log_error("input buffer allocation failed");
            return false;
        }
        ggml_backend_tensor_set(in_mean, m->meta.img_mean, 0,
                                3 * sizeof(float));
        ggml_backend_tensor_set(in_std, m->meta.img_std, 0, 3 * sizeof(float));
        ggml_backend_tensor_set(in_cos_bb, host_cos_bb.data(), 0,
                                host_cos_bb.size() * sizeof(float));
        ggml_backend_tensor_set(in_sin_bb, host_sin_bb.data(), 0,
                                host_sin_bb.size() * sizeof(float));
        upload_as(in_cos_agg, rope_half() ? host_cos_agg_h : host_cos_agg);
        upload_as(in_sin_agg, rope_half() ? host_sin_agg_h : host_sin_agg);
        if (rope_native()) {
            ggml_backend_tensor_set(in_rope_pos_bb, host_rope_pos_bb.data(), 0,
                                    host_rope_pos_bb.size() * sizeof(int32_t));
            ggml_backend_tensor_set(in_rope_pos_agg, host_rope_pos_agg.data(),
                                    0,
                                    host_rope_pos_agg.size() * sizeof(int32_t));
            ggml_backend_tensor_set(in_rope_ff_bb, host_rope_ff_bb.data(), 0,
                                    host_rope_ff_bb.size() * sizeof(float));
            ggml_backend_tensor_set(in_rope_ff_agg, host_rope_ff_agg.data(), 0,
                                    host_rope_ff_agg.size() * sizeof(float));
        }
        const float fov_min = kFovMin;
        ggml_backend_tensor_set(in_fov_min, &fov_min, 0, sizeof(float));
        for (int i = 0; i < 5; i++) {
            ggml_backend_tensor_set(uv_dp[i], host_uv_dp[i].data(), 0,
                                    host_uv_dp[i].size() * sizeof(float));
        }
        return true;
    }

    // The plain schedule's persistent state: x_0, the latent and the four
    // cached taps, in one buffer no gallocr pool owns.
    bool build_state() {
        sctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
        if (!sctx) return false;
        st_x0 = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, C, Nagg, S);
        st_latent = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, C, Nagg, S);
        for (int i = 0; i < 4; i++)
            st_tap[i] = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 2 * C, Nagg, S);
        sbuf = ggml_backend_alloc_ctx_tensors(sctx, be.handle);
        if (!sbuf) {
            log_error("state buffer allocation failed");
            return false;
        }
        // Pass 1 runs the fusion branch behind a 0 gate, i.e. it multiplies
        // the latent by zero: an uninitialised buffer would turn that into
        // NaN. Zero the state buffer once (the taps are always overwritten
        // before they are read).
        ggml_backend_buffer_clear(sbuf, 0);
        return true;
    }

    // ENCODE: images -> x_0, persisted into st_x0 by an in-graph ggml_cpy.
    bool build_encode_graph() {
        const size_t kNodes = 4096;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_reset("cpp");
#endif
        gctx_enc = ggml_init({ggml_tensor_overhead() * kNodes +
                                      ggml_graph_overhead_custom(kNodes, false),
                              nullptr, true});
        if (!gctx_enc) return false;

        ggml_tensor* img = ggml_div(
                gctx_enc, ggml_sub(gctx_enc, in_images, in_mean), in_std);
        out_patches = backbone(gctx_enc, img);
        ggml_tensor* x0 =
                ggml_concat(gctx_enc, special_tokens(gctx_enc), out_patches, 1);
        ggml_tensor* w0 = ggml_cpy(gctx_enc, x0, st_x0);

        graph_enc = ggml_new_graph_custom(gctx_enc, kNodes, false);
        ggml_build_forward_expand(graph_enc, w0);
        galloc_enc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        if (!ggml_gallocr_alloc_graph(galloc_enc, graph_enc)) {
            oom = true;
            io_error = "encode graph allocation failed";
            log_error("encode graph allocation failed");
            return false;
        }
        log_info("encode graph built: %d nodes", ggml_graph_n_nodes(graph_enc));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_harvest(DUMP_ENC);
#endif
        return true;
    }

    // REFINE: [x_0, z] -> 4 taps (persisted) + z' (persisted) + this pass's
    // stopping signal. ONE graph covers pass 1 (gate 0, no fusion) and every
    // later pass (gate 1): the aggregator input is
    //     x_0 * g_x0 + fusion([x_0 || z]) * g_fuse
    // with (g_x0, g_fuse) = (1, 0) on pass 1 and (0, 1) afterwards. Both
    // products are exact for 0/1 gates in f32, so neither branch rounds.
    bool build_refine_graph() {
        const size_t kNodes = 20480;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_reset("cpp_agg");
#endif
        gctx_ref = ggml_init({ggml_tensor_overhead() * kNodes +
                                      ggml_graph_overhead_custom(kNodes, false),
                              nullptr, true});
        if (!gctx_ref) return false;

        ggml_tensor* fused = fusion(gctx_ref, st_x0, st_latent);
        ggml_tensor* agg_in =
                ggml_add(gctx_ref, ggml_mul(gctx_ref, st_x0, in_gate_x0),
                         ggml_mul(gctx_ref, fused, in_gate));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (LOOPMAP_DUMP_ACTIVE()) {
            auto dumpn = [&](ggml_tensor* t, const char* nm) {
                ggml_set_output(t);
                dbg_nodes.push_back(t);
                dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) + "/" + nm +
                                    ".bin");
            };
            dumpn(fused, "cpp_fused");
            dumpn(agg_in, "cpp_agg_in");
        }
#endif

        std::vector<ggml_tensor*> inter;
        aggregator(gctx_ref, agg_in, inter, act_type());
        if (inter.size() != 4) {
            log_error("expected 4 cached layers, got %zu", inter.size());
            return false;
        }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (LOOPMAP_DUMP_ACTIVE()) {
            for (int i = 0; i < 4; i++) {
                ggml_set_output(inter[i]);
                dbg_nodes.push_back(inter[i]);
                dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) +
                                    "/cpp_tap" + std::to_string(i) + ".bin");
            }
        }
#endif
        // z' = the inter-frame half of the final cached layer
        // (LoopMap: next_latent_state = final_features[..., embed_dim:])
        // The offset is in bytes of the tap's OWN dtype (F16 inside the
        // island).
        ggml_tensor* z_new = ggml_cont(
                gctx_ref,
                ggml_view_3d(gctx_ref, inter[3], C, Nagg, S, inter[3]->nb[1],
                             inter[3]->nb[2],
                             (size_t)C * ggml_type_size(inter[3]->type)));
        // The stopping rule is a difference of two nearly-equal latents, so it
        // is evaluated in F32 even inside the island (ggml_sqr / sum_rows are
        // F32-only anyway).
        // One F16->F32 cast serves both the stopping signal and the state
        // write-back (the plain F32 graph has no cast here).
        ggml_tensor* z32 = to_dt(gctx_ref, z_new, GGML_TYPE_F32);
        out_signal = stopping_signal(gctx_ref, z32, st_latent);
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        if (LOOPMAP_DUMP_ACTIVE()) {
            ggml_set_output(z_new);
            dbg_nodes.push_back(z_new);
            dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) +
                                "/cpp_znew.bin");
            dbg_nodes.push_back(out_signal);
            dbg_names.push_back(std::string(LOOPMAP_DUMP_DIR()) +
                                "/cpp_signal.bin");
        }
#endif
        ggml_tensor* w_lat = ggml_cpy(gctx_ref, z32, st_latent);
        ggml_tensor* w_tap[4];
        for (int i = 0; i < 4; i++)
            w_tap[i] = ggml_cpy(gctx_ref, inter[i], st_tap[i]);

        graph_ref = ggml_new_graph_custom(gctx_ref, kNodes, false);
        // The signal subtree reads st_latent, the write-back overwrites it:
        // expanding the signal FIRST puts the CPY last in the node order.
        ggml_build_forward_expand(graph_ref, out_signal);
        ggml_build_forward_expand(graph_ref, w_lat);
        for (int i = 0; i < 4; i++)
            ggml_build_forward_expand(graph_ref, w_tap[i]);
        galloc_ref = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        if (!ggml_gallocr_alloc_graph(galloc_ref, graph_ref)) {
            oom = true;
            io_error = "refine graph allocation failed";
            log_error("refine graph allocation failed");
            return false;
        }
        log_info("refine graph built: %d nodes", ggml_graph_n_nodes(graph_ref));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_harvest(DUMP_REF);
#endif
        return true;
    }

    // DECODE: the four persisted taps -> pose_enc + depth.
    bool build_decode_graph() {
        const size_t kNodes = 8192;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_reset("cpp_dec");
#endif
        gctx_dec = ggml_init({ggml_tensor_overhead() * kNodes +
                                      ggml_graph_overhead_custom(kNodes, false),
                              nullptr, true});
        if (!gctx_dec) return false;

        std::vector<ggml_tensor*> inter(st_tap, st_tap + 4);
        out_pose = camera_head(gctx_dec, inter[3]);
        dense_head(gctx_dec, inter, &out_depth);
        ggml_set_output(out_pose);
        ggml_set_output(out_depth);

        graph_dec = ggml_new_graph_custom(gctx_dec, kNodes, false);
        ggml_build_forward_expand(graph_dec, out_pose);
        ggml_build_forward_expand(graph_dec, out_depth);
        galloc_dec = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        if (!ggml_gallocr_alloc_graph(galloc_dec, graph_dec)) {
            oom = true;
            io_error = "decode graph allocation failed";
            log_error("decode graph allocation failed");
            return false;
        }
        log_info("decode graph built: %d nodes", ggml_graph_n_nodes(graph_dec));
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_harvest(DUMP_DEC);
#endif
        return true;
    }

    // ===================== memory-efficient schedule (P2)
    // ===================== loopmap.models.memory_efficient_inference: the same
    // arithmetic in a chunked schedule. The whole inventory is built ONCE and
    // every graph shares ONE gallocr (`reserve_n` sizes the pool to the largest
    // chunk graph, so the inventory costs max(chunk) activations, not their
    // sum).
    //
    //   fuse[c]     frame chunk c: x_0 (pass 1) or fusion([x_0 || z]) -> st_tok
    //   frame[i][c] layer i, frame chunk c: the frame block, in place
    //   kv[i]       layer i: the normalized K/V of EVERY token -> st_k/st_v
    //   q[i][c]     layer i, query chunk c: attention over all K/V, then proj,
    //               ls1, residual, mlp, ls2 — in place on st_tok
    //   reg[i]      register layer i: every camera/register token at once
    //   tapA[t]/tapB[t]  the frame / inter half of st_tok into cached tap t
    //   sig         the stopping signal + the latent write-back
    //   dec[c]      frame chunk c: the dense head into me_depth
    //   cam         the camera head over every frame's camera/register tokens
    struct MEGraph {
        ggml_context* ctx = nullptr;
        ggml_cgraph* graph = nullptr;
    };
    std::vector<MEGraph> me;
    ggml_gallocr_t galloc_me = nullptr;
    ggml_context* me_sctx = nullptr;
    ggml_backend_buffer_t me_sbuf = nullptr;
    ggml_tensor* st_tok = nullptr;    // {C, Nagg, S} the residual stream
    ggml_tensor* st_k = nullptr;      // {dh, N, nh, 1} every token's key
    ggml_tensor* st_v = nullptr;      // {dh, N, nh, 1} every token's value
    ggml_tensor* me_pose = nullptr;   // {9, S}
    ggml_tensor* me_depth = nullptr;  // {W, H, 1, S}
    ggml_tensor* me_sig_out = nullptr;
    std::vector<int> me_fchunk_off, me_fchunk_len;
    std::vector<int> me_qchunk_off, me_qchunk_len;
    std::vector<int> me_enc, me_fuse, me_dec;
    std::vector<std::vector<int>> me_frame, me_q;
    std::vector<int> me_kv, me_reg;
    std::vector<std::vector<int>> me_tapA, me_tapB;  // [tap][frame chunk]
    // ---- accelerated hybrid dense/sparse global attention ----
    // sparse_active is fixed at graph-build time from the global token count
    // and dense_token_threshold; sparse layers reuse me_kv and replace the
    // dense me_q graph with q-projection + host sparse attention + finish
    // graphs.
    bool sparse_active = false;
    bool sparse_failed = false;
    std::vector<bool> me_sparse_layer;
    std::vector<std::vector<int>> me_sp_qproj, me_sp_qfinish;
    ggml_tensor* st_q_sp = nullptr;     // {dh_agg, Nlocal, nh_agg, 1}
    ggml_tensor* st_attn_sp = nullptr;  // {C, Nlocal} token-major channels
    int sparse_step = 0;
    std::vector<std::vector<float>> sparse_centroids;  // per global layer
    std::vector<float> sp_q_host, sp_k_host, sp_v_host, sp_attn_host;
    int me_sig = -1, me_cam = -1, me_camload = -1;
    bool me_built = false;
    // ---- retained outputs (loopmap RetainedOutputs) ----
    int me_ntaps = 0;               // 4 (dense), 1 (camera) or 0 (none)
    int me_tap_rows = 0;            // Nagg (dense) or Ncr (camera)
    int me_cam_tap = -1;            // which retained tap feeds the camera head
    std::vector<int> me_tap_layer;  // aggregator layer feeding ME tap t
    // Per-pass retained-outputs switch: for retained_outputs == -1 (upstream
    // automatic schedule) the tap-capture graphs are skipped on passes that
    // cannot be the endpoint and are not decoded.
    bool me_retain_now = true;
    // ---- host offload (x_0, the latent and the dense taps) ----
    bool me_offload = false;
    ggml_tensor* me_x0 = nullptr;  // device {C, Nagg, S} when !me_offload
    ggml_tensor* me_lat = nullptr;
    std::vector<ggml_tensor*> me_tap;                     // device taps
    std::vector<ggml_tensor*> me_x0_stage, me_lat_stage;  // per frame chunk
    std::vector<std::vector<ggml_tensor*>> me_tap_stage;  // [tap][frame chunk]
    ggml_tensor* me_cam_in = nullptr;                     // {2C, Ncr, S}
    std::vector<float> me_x0_host, me_lat_host, me_lat_new;
    std::vector<std::vector<float>> me_tap_host;
    // ---- sequence-parallel (P3): one Impl per rank ----
    // Each rank owns a contiguous slice of the views, its own backend, its own
    // weights and its own graph inventory; the rank-0 Impl drives them in
    // lockstep and performs the exchanges. `sp_rank < 0` means "not a rank".
    int sp_rank = -1;
    int sp_size = 1;
    int sp_offset = 0;  // global index of this rank's first view
    int sp_global = 0;  // views across ALL ranks
    std::vector<int> sp_counts;
    std::vector<LoopMapImpl*> sp_peers;  // every rank, index == rank
    std::vector<std::unique_ptr<LoopMapImpl>>
            sp_owned;             // the ranks this one drives
    ggml_tensor* sp_k = nullptr;  // {dh, N_global, nh, 1}
    ggml_tensor* sp_v = nullptr;
    ggml_tensor* sp_reg = nullptr;                     // {C, Ncr, S_global}
    ggml_tensor* sp_cam_in = nullptr;                  // {2C, Ncr, S_global}
    ggml_tensor* sp_pose = nullptr;                    // {9, S_global}
    std::vector<ggml_tensor*> sp_k_dst, sp_v_dst;      // [owner] slice of mine
    std::vector<ggml_tensor*> sp_reg_dst, sp_cam_dst;  // [owner] slice of mine
    // [owner][head] CONTIGUOUS slices of the K/V: the token axis sits in the
    // middle of {dh, N, nh, 1}, so a token range is only contiguous per head,
    // and ggml_backend_tensor_copy copies a view's whole SPAN (gaps included).
    std::vector<std::vector<ggml_tensor*>> sp_k_h, sp_v_h;
    std::vector<int> sp_reg_gather, sp_reg_apply;  // per register layer
    int sp_cam_gather = -1;
    ggml_tensor *sp_sig_cam = nullptr, *sp_sig_pat = nullptr;

    template <typename F>
    int me_add(size_t n_nodes, F build) {
        ggml_context* ctx =
                ggml_init({ggml_tensor_overhead() * n_nodes +
                                   ggml_graph_overhead_custom(n_nodes, false),
                           nullptr, true});
        if (!ctx) return -1;
        ggml_cgraph* g = ggml_new_graph_custom(ctx, n_nodes, false);
        std::vector<ggml_tensor*> outs = build(ctx);
        for (ggml_tensor* t : outs) {
            if (!t) {
                ggml_free(ctx);
                return -1;
            }
            ggml_build_forward_expand(g, t);
        }
        me.push_back({ctx, g});
        return (int)me.size() - 1;
    }

    // The chunked global block's attention must be flash: an explicit F32
    // softmax would materialize nh x chunk x N scores, which is exactly the
    // memory this schedule exists to avoid (the python uses
    // F.scaled_dot_product_attention for the same reason).
    bool me_flash() const { return true; }

    bool build_me_graphs() {
        const int N = Nagg * S;
        const int Fc = std::max(1, opts.chunk_tokens / Nagg);
        for (int f = 0; f < S; f += Fc) {
            me_fchunk_off.push_back(f);
            me_fchunk_len.push_back(std::min(Fc, S - f));
        }
        for (int t = 0; t < N; t += opts.chunk_tokens) {
            me_qchunk_off.push_back(t);
            me_qchunk_len.push_back(std::min(opts.chunk_tokens, N - t));
        }
        log_info(
                "memory-efficient: %zu frame chunk(s) of <=%d frames, "
                "%zu query chunk(s) of <=%d tokens",
                me_fchunk_off.size(), Fc, me_qchunk_off.size(),
                opts.chunk_tokens);

        // ---- accelerated hybrid dense/sparse global attention ----
        // Dense while the global token count stays within
        // dense_token_threshold (or the threshold is 0 for the "sparse"
        // preset), otherwise ASAP3R-style clustered importance-sampled
        // attention. The threshold is a property of the fixed runtime
        // geometry, so the layer inventory is chosen once.
        const int global_views = sp_size > 1 ? sp_global : S;
        const long long global_tokens =
                (long long)global_views * (long long)Nagg;
        sparse_active = opts.accelerated &&
                        (opts.dense_token_threshold == 0 ||
                         global_tokens > (long long)opts.dense_token_threshold);
        if (opts.accelerated) {
            log_info(
                    "accelerated: preset=%s dense_threshold=%d "
                    "global_tokens=%lld -> %s global attention "
                    "(budget=%.4g min_keys=%d warm_start=%s seed=%d)",
                    opts.accelerate_preset.c_str(), opts.dense_token_threshold,
                    global_tokens, sparse_active ? "sampled" : "dense",
                    (double)opts.sparse_budget, opts.min_sampled_keys,
                    opts.warm_start_kmeans ? "on" : "off",
                    opts.accelerate_seed);
        }

        // ---- retained outputs: which cached layers a step keeps ----
        // "dense" keeps all four (the dense head reads them), "camera" keeps
        // only the final layer's camera/register rows (the camera head reads
        // them), "none" keeps nothing and the step only advances the latent.
        // -1 (upstream automatic) builds the dense inventory and skips the
        // tap-capture work on passes that cannot be an endpoint / are not
        // decoded (me_retain_now in the run loops).
        if (opts.retained_outputs < 0)
            me_ntaps = 4;
        else
            me_ntaps = opts.retained_outputs == 0
                               ? 4
                               : (opts.retained_outputs == 1 ? 1 : 0);
        me_tap_rows = (opts.retained_outputs == 1) ? Ncr : Nagg;
        me_cam_tap = me_ntaps == 4 ? 3 : 0;
        me_tap_layer.assign(me_ntaps, -1);
        if (me_ntaps == 4) {
            for (int t = 0; t < 4; t++)
                me_tap_layer[t] = m->meta.cached_layer_idx[t];
        } else if (me_ntaps == 1) {
            // "camera" keeps the FINAL cached layer, the one the camera head
            // reads (the python keeps layer_index == depth - 1).
            me_tap_layer[0] = m->meta.cached_layer_idx[3];
        }
        me_offload = opts.host_offload_above_patches >= 0 &&
                     (long long)S * P > opts.host_offload_above_patches;
        if (opts.chunk_tokens < 8192) {
            log_info(
                    "memory-efficient: chunk_tokens=%d is below the python "
                    "MIN_CHUNK_TOKENS (8192); chunk shapes this small are a "
                    "stress test, not a shipped configuration",
                    opts.chunk_tokens);
        }

        const size_t n_state =
                8 + 2 * me_fchunk_off.size() +
                (size_t)me_ntaps * (1 + me_fchunk_off.size()) +
                (sparse_active ? 2 : 0) +
                (sp_rank >= 0 ? (size_t)5 + 4 * (size_t)sp_size +
                                        2 * (size_t)sp_size * (size_t)nh_agg
                              : 0);
        me_sctx = ggml_init({ggml_tensor_overhead() * n_state, nullptr, true});
        if (!me_sctx) return false;
        st_tok = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, C, Nagg, S);
        if (sparse_active) {
            st_q_sp = ggml_new_tensor_4d(me_sctx, GGML_TYPE_F32, dh_agg, N,
                                         nh_agg, 1);
            st_attn_sp = ggml_new_tensor_2d(me_sctx, GGML_TYPE_F32, C, N);
        }
        if (sp_rank < 0) {
            st_k = ggml_new_tensor_4d(me_sctx, GGML_TYPE_F32, dh_agg, N, nh_agg,
                                      1);
            st_v = ggml_new_tensor_4d(me_sctx, GGML_TYPE_F32, dh_agg, N, nh_agg,
                                      1);
        }
        me_pose = ggml_new_tensor_2d(me_sctx, GGML_TYPE_F32, 9, S);
        me_depth = ggml_new_tensor_4d(me_sctx, GGML_TYPE_F32, W, H, 1, S);
        if (sp_rank >= 0) {
            // the FULL (all-rank) buffers this rank attends / gathers over
            const int Ng = Nagg * sp_global;
            sp_k = ggml_new_tensor_4d(me_sctx, GGML_TYPE_F32, dh_agg, Ng,
                                      nh_agg, 1);
            sp_v = ggml_new_tensor_4d(me_sctx, GGML_TYPE_F32, dh_agg, Ng,
                                      nh_agg, 1);
            sp_reg = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, C, Ncr,
                                        sp_global);
            if (me_ntaps > 0)
                sp_cam_in = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, 2 * C,
                                               Ncr, sp_global);
            sp_pose = ggml_new_tensor_2d(me_sctx, GGML_TYPE_F32, 9, sp_global);
            // one view per owner: the exchange copies owner o's slice of its
            // own buffer into every other rank's slice at the same offset.
            sp_k_dst.resize(sp_size);
            sp_v_dst.resize(sp_size);
            sp_reg_dst.resize(sp_size);
            sp_cam_dst.assign(sp_size, nullptr);
            int voff = 0;
            for (int o = 0; o < sp_size; o++) {
                const int cnt = sp_counts[o];
                sp_k_dst[o] =
                        ggml_view_4d(me_sctx, sp_k, dh_agg, cnt * Nagg, nh_agg,
                                     1, sp_k->nb[1], sp_k->nb[2], sp_k->nb[3],
                                     (size_t)voff * Nagg * sp_k->nb[1]);
                sp_v_dst[o] =
                        ggml_view_4d(me_sctx, sp_v, dh_agg, cnt * Nagg, nh_agg,
                                     1, sp_v->nb[1], sp_v->nb[2], sp_v->nb[3],
                                     (size_t)voff * Nagg * sp_v->nb[1]);
                sp_reg_dst[o] = ggml_view_3d(me_sctx, sp_reg, C, Ncr, cnt,
                                             sp_reg->nb[1], sp_reg->nb[2],
                                             (size_t)voff * sp_reg->nb[2]);
                if (sp_cam_in)
                    sp_cam_dst[o] =
                            ggml_view_3d(me_sctx, sp_cam_in, 2 * C, Ncr, cnt,
                                         sp_cam_in->nb[1], sp_cam_in->nb[2],
                                         (size_t)voff * sp_cam_in->nb[2]);
                sp_k_h.resize(sp_size);
                sp_v_h.resize(sp_size);
                sp_k_h[o].resize(nh_agg);
                sp_v_h[o].resize(nh_agg);
                for (int h = 0; h < nh_agg; h++) {
                    sp_k_h[o][h] = ggml_view_4d(
                            me_sctx, sp_k, dh_agg, cnt * Nagg, 1, 1,
                            sp_k->nb[1], sp_k->nb[2], sp_k->nb[3],
                            (size_t)voff * Nagg * sp_k->nb[1] +
                                    (size_t)h * sp_k->nb[2]);
                    sp_v_h[o][h] = ggml_view_4d(
                            me_sctx, sp_v, dh_agg, cnt * Nagg, 1, 1,
                            sp_v->nb[1], sp_v->nb[2], sp_v->nb[3],
                            (size_t)voff * Nagg * sp_v->nb[1] +
                                    (size_t)h * sp_v->nb[2]);
                }
                voff += cnt;
            }
            sp_reg_gather.assign(m->meta.aa_depth, -1);
            sp_reg_apply.assign(m->meta.aa_depth, -1);
        }
        if (me_ntaps > 0)
            me_cam_in =
                    ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, 2 * C, Ncr, S);
        if (!me_offload) {
            me_x0 = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, C, Nagg, S);
            me_lat = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, C, Nagg, S);
            me_tap.resize(me_ntaps);
            for (int t = 0; t < me_ntaps; t++)
                me_tap[t] = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, 2 * C,
                                               me_tap_rows, S);
        } else {
            // one chunk-sized staging tensor per frame chunk; the full tensors
            // live in host memory and are uploaded/downloaded around the
            // chunk that reads or writes them.
            me_x0_stage.resize(me_fchunk_off.size());
            me_lat_stage.resize(me_fchunk_off.size());
            me_tap_stage.assign(
                    me_ntaps, std::vector<ggml_tensor*>(me_fchunk_off.size()));
            for (size_t c = 0; c < me_fchunk_off.size(); c++) {
                const int Fc_ = me_fchunk_len[c];
                me_x0_stage[c] = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, C,
                                                    Nagg, Fc_);
                me_lat_stage[c] = ggml_new_tensor_3d(me_sctx, GGML_TYPE_F32, C,
                                                     Nagg, Fc_);
                for (int t = 0; t < me_ntaps; t++)
                    me_tap_stage[t][c] = ggml_new_tensor_3d(
                            me_sctx, GGML_TYPE_F32, 2 * C, me_tap_rows, Fc_);
            }
            me_x0_host.assign((size_t)C * Nagg * S, 0.0f);
            me_lat_host.assign((size_t)C * Nagg * S, 0.0f);
            me_lat_new.assign((size_t)C * Nagg * S, 0.0f);
            me_tap_host.assign(
                    me_ntaps,
                    std::vector<float>((size_t)2 * C * me_tap_rows * S, 0.0f));
        }
        me_sbuf = ggml_backend_alloc_ctx_tensors(me_sctx, be.handle);
        if (!me_sbuf) {
            log_error("memory-efficient state buffer allocation failed");
            return false;
        }
        ggml_backend_buffer_clear(me_sbuf, 0);
        log_info("memory-efficient: retained=%s taps=%d rows=%d offload=%s",
                 opts.retained_outputs < 0    ? "auto"
                 : opts.retained_outputs == 0 ? "dense"
                 : opts.retained_outputs == 1 ? "camera"
                                              : "none",
                 me_ntaps, me_tap_rows, me_offload ? "host" : "device");

        const int nL = m->meta.aa_depth;
        me_fuse.resize(me_fchunk_off.size(), -1);
        me_dec.resize(me_fchunk_off.size(), -1);
        me_frame.assign(nL, std::vector<int>(me_fchunk_off.size(), -1));
        me_q.assign(nL, std::vector<int>(me_qchunk_off.size(), -1));
        me_kv.assign(nL, -1);
        me_reg.assign(nL, -1);
        me_sparse_layer.assign(nL, false);
        me_sp_qproj.assign(nL, {});
        me_sp_qfinish.assign(nL, {});
        sparse_centroids.assign(nL, {});
        if (sparse_active) {
            for (int i = 0; i < nL; i++)
                me_sparse_layer[i] = !is_register_layer(i);
        }

        // ---- the encoder per frame chunk: only one chunk's activations are
        // alive at a time (encode_images_memory_efficient) ----
        me_enc.assign(me_fchunk_off.size(), -1);
        for (size_t c = 0; c < me_fchunk_off.size(); c++) {
            const int f0 = me_fchunk_off[c], Fc_ = me_fchunk_len[c];
            me_enc[c] = me_add(8192, [&](ggml_context* ctx) {
                ggml_tensor* img = ggml_view_4d(
                        ctx, in_images, W, H, 3, Fc_, in_images->nb[1],
                        in_images->nb[2], in_images->nb[3],
                        (size_t)f0 * in_images->nb[3]);
                ggml_tensor* norm =
                        ggml_div(ctx, ggml_sub(ctx, img, in_mean), in_std);
                ggml_tensor* cosv = ggml_view_4d(
                        ctx, in_cos_bb, dh_bb, nh_bb, Nbb, Fc_,
                        in_cos_bb->nb[1], in_cos_bb->nb[2], in_cos_bb->nb[3],
                        (size_t)f0 * in_cos_bb->nb[3]);
                ggml_tensor* sinv = ggml_view_4d(
                        ctx, in_sin_bb, dh_bb, nh_bb, Nbb, Fc_,
                        in_sin_bb->nb[1], in_sin_bb->nb[2], in_sin_bb->nb[3],
                        (size_t)f0 * in_sin_bb->nb[3]);
                ggml_tensor* patches = backbone(ctx, norm, cosv, sinv, Fc_);
                ggml_tensor* x0 = ggml_concat(
                        ctx, special_tokens_range(ctx, f0 + sp_offset, Fc_),
                        patches, 1);
                ggml_tensor* dst =
                        me_offload ? me_x0_stage[c]
                                   : ggml_view_3d(ctx, me_x0, C, Nagg, Fc_,
                                                  me_x0->nb[1], me_x0->nb[2],
                                                  (size_t)f0 * me_x0->nb[2]);
                return std::vector<ggml_tensor*>{ggml_cpy(ctx, x0, dst)};
            });
            if (me_enc[c] < 0) return false;
        }

        // ---- fusion per frame chunk (one gated graph covers pass 1) ----
        for (size_t c = 0; c < me_fchunk_off.size(); c++) {
            const int f0 = me_fchunk_off[c], Fc_ = me_fchunk_len[c];
            me_fuse[c] = me_add(512, [&](ggml_context* ctx) {
                ggml_tensor* x0 =
                        me_offload ? me_x0_stage[c]
                                   : ggml_view_3d(ctx, me_x0, C, Nagg, Fc_,
                                                  me_x0->nb[1], me_x0->nb[2],
                                                  (size_t)f0 * me_x0->nb[2]);
                ggml_tensor* z =
                        me_offload ? me_lat_stage[c]
                                   : ggml_view_3d(ctx, me_lat, C, Nagg, Fc_,
                                                  me_lat->nb[1], me_lat->nb[2],
                                                  (size_t)f0 * me_lat->nb[2]);
                ggml_tensor* fused = fusion(ctx, x0, z);
                ggml_tensor* agg = ggml_add(ctx, ggml_mul(ctx, x0, in_gate_x0),
                                            ggml_mul(ctx, fused, in_gate));
                ggml_tensor* dst =
                        ggml_view_3d(ctx, st_tok, C, Nagg, Fc_, st_tok->nb[1],
                                     st_tok->nb[2], (size_t)f0 * st_tok->nb[2]);
                return std::vector<ggml_tensor*>{ggml_cpy(ctx, agg, dst)};
            });
            if (me_fuse[c] < 0) return false;
        }

        for (int i = 0; i < nL; i++) {
            const std::string pf = "agg.frame." + std::to_string(i);
            const std::string pi = "agg.inter." + std::to_string(i);
            // ---- frame block, per frame chunk ----
            for (size_t c = 0; c < me_fchunk_off.size(); c++) {
                const int f0 = me_fchunk_off[c], Fc_ = me_fchunk_len[c];
                me_frame[i][c] = me_add(2048, [&](ggml_context* ctx) {
                    ggml_tensor* x = ggml_view_3d(ctx, st_tok, C, Nagg, Fc_,
                                                  st_tok->nb[1], st_tok->nb[2],
                                                  (size_t)f0 * st_tok->nb[2]);
                    ggml_tensor* cosv = ggml_view_4d(
                            ctx, in_cos_agg, dh_agg, nh_agg, Nagg, Fc_,
                            in_cos_agg->nb[1], in_cos_agg->nb[2],
                            in_cos_agg->nb[3], (size_t)f0 * in_cos_agg->nb[3]);
                    ggml_tensor* sinv = ggml_view_4d(
                            ctx, in_sin_agg, dh_agg, nh_agg, Nagg, Fc_,
                            in_sin_agg->nb[1], in_sin_agg->nb[2],
                            in_sin_agg->nb[3], (size_t)f0 * in_sin_agg->nb[3]);
                    ggml_tensor* o = block(ctx, x, pf, C, nh_agg, true, cosv,
                                           sinv, Nagg, Fc_);
                    return std::vector<ggml_tensor*>{ggml_cpy(ctx, o, x)};
                });
                if (me_frame[i][c] < 0) return false;
            }

            const bool is_reg = [&] {
                for (int r : m->meta.register_attn_block_idx)
                    if (r == i) return true;
                return false;
            }();

            if (is_reg) {
                if (sp_rank >= 0) {
                    // ---- register block, sequence-parallel: gather EVERY
                    // view's camera/register tokens, run the P=1 block, write
                    // back only this rank's slice ----
                    sp_reg_gather[i] = me_add(64, [&](ggml_context* ctx) {
                        ggml_tensor* src =
                                ggml_cont(ctx, ggml_view_3d(ctx, st_tok, C, Ncr,
                                                            S, st_tok->nb[1],
                                                            st_tok->nb[2], 0));
                        return std::vector<ggml_tensor*>{
                                ggml_cpy(ctx, src, sp_reg_dst[sp_rank])};
                    });
                    sp_reg_apply[i] = me_add(4096, [&](ggml_context* ctx) {
                        ggml_tensor* all = ggml_reshape_3d(ctx, sp_reg, C,
                                                           Ncr * sp_global, 1);
                        ggml_tensor* o =
                                block(ctx, all, pi, C, nh_agg, true, nullptr,
                                      nullptr, Ncr * sp_global, 1);
                        o = ggml_reshape_3d(ctx, o, C, Ncr, sp_global);
                        ggml_tensor* mine = ggml_cont(
                                ctx,
                                ggml_view_3d(ctx, o, C, Ncr, S, o->nb[1],
                                             o->nb[2],
                                             (size_t)sp_offset * o->nb[2]));
                        ggml_tensor* dst =
                                ggml_view_3d(ctx, st_tok, C, Ncr, S,
                                             st_tok->nb[1], st_tok->nb[2], 0);
                        return std::vector<ggml_tensor*>{
                                ggml_cpy(ctx, mine, dst)};
                    });
                    if (sp_reg_gather[i] < 0 || sp_reg_apply[i] < 0)
                        return false;
                    continue;
                }
                // ---- register block: every camera/register token at once ----
                me_reg[i] = me_add(4096, [&](ggml_context* ctx) {
                    ggml_tensor* cr = ggml_cont(
                            ctx, ggml_view_3d(ctx, st_tok, C, Ncr, S,
                                              st_tok->nb[1], st_tok->nb[2], 0));
                    cr = ggml_reshape_3d(ctx, cr, C, Ncr * S, 1);
                    cr = block(ctx, cr, pi, C, nh_agg, true, nullptr, nullptr,
                               Ncr * S, 1);
                    cr = ggml_reshape_3d(ctx, cr, C, Ncr, S);
                    ggml_tensor* pat = ggml_cont(
                            ctx, ggml_view_3d(ctx, st_tok, C, P, S,
                                              st_tok->nb[1], st_tok->nb[2],
                                              (size_t)Ncr * st_tok->nb[1]));
                    ggml_tensor* full = ggml_concat(ctx, cr, pat, 1);
                    return std::vector<ggml_tensor*>{
                            ggml_cpy(ctx, full, st_tok)};
                });
                if (me_reg[i] < 0) return false;
                continue;
            }

            // ---- global block, phase 1: every token's normalized K/V ----
            me_kv[i] = me_add(2048, [&](ggml_context* ctx) {
                ggml_tensor* x = ggml_reshape_3d(ctx, st_tok, C, N, 1);
                ggml_tensor* h = ln(ctx, x, w((pi + ".norm1.weight").c_str()),
                                    w((pi + ".norm1.bias").c_str()));
                ggml_tensor* k = ggml_reshape_4d(
                        ctx,
                        lin(ctx, h, w((pi + ".attn.k.weight").c_str()),
                            w((pi + ".attn.k.bias").c_str())),
                        dh_agg, nh_agg, N, 1);
                ggml_tensor* v = ggml_reshape_4d(
                        ctx,
                        lin(ctx, h, w((pi + ".attn.v.weight").c_str()),
                            w((pi + ".attn.v.bias").c_str())),
                        dh_agg, nh_agg, N, 1);
                k = ln(ctx, k, w((pi + ".attn.k_norm.weight").c_str()),
                       w((pi + ".attn.k_norm.bias").c_str()));
                // store token-major {dh, N, nh, 1}: the layout flash attention
                // reads, so the query phase needs no transpose of the K/V
                if (sp_rank >= 0) {
                    // one contiguous destination per head (a token range of
                    // {dh, N, nh, 1} is only contiguous inside a head, and the
                    // exchange copies exactly those ranges)
                    ggml_tensor* kp = ggml_permute(ctx, k, 0, 2, 1, 3);
                    ggml_tensor* vp = ggml_permute(ctx, v, 0, 2, 1, 3);
                    std::vector<ggml_tensor*> outs;
                    outs.reserve((size_t)2 * nh_agg);
                    for (int h = 0; h < nh_agg; h++) {
                        ggml_tensor* ks = ggml_view_4d(
                                ctx, kp, dh_agg, N, 1, 1, kp->nb[1], kp->nb[2],
                                kp->nb[3], (size_t)h * kp->nb[2]);
                        ggml_tensor* vs = ggml_view_4d(
                                ctx, vp, dh_agg, N, 1, 1, vp->nb[1], vp->nb[2],
                                vp->nb[3], (size_t)h * vp->nb[2]);
                        outs.push_back(ggml_cpy(ctx, ks, sp_k_h[sp_rank][h]));
                        outs.push_back(ggml_cpy(ctx, vs, sp_v_h[sp_rank][h]));
                    }
                    return outs;
                }
                ggml_tensor* wk =
                        ggml_cpy(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), st_k);
                ggml_tensor* wv =
                        ggml_cpy(ctx, ggml_permute(ctx, v, 0, 2, 1, 3), st_v);
                return std::vector<ggml_tensor*>{wk, wv};
            });
            if (me_kv[i] < 0) return false;

            if (me_sparse_layer[i]) {
                // ---- accelerated sampled attention: q projection (writes
                // st_q_sp), host plan + attention, then the block finish
                // (proj/ls1/norm2/mlp/ls2) per query chunk ----
                me_sp_qproj[i].resize(me_qchunk_off.size(), -1);
                me_sp_qfinish[i].resize(me_qchunk_off.size(), -1);
                for (size_t c = 0; c < me_qchunk_off.size(); c++) {
                    const int t0 = me_qchunk_off[c], Tq = me_qchunk_len[c];
                    me_sp_qproj[i][c] = me_add(1024, [&](ggml_context* ctx) {
                        ggml_tensor* x = ggml_view_2d(
                                ctx, st_tok, C, Tq, C * sizeof(float),
                                (size_t)t0 * C * sizeof(float));
                        ggml_tensor* h =
                                ln(ctx, x, w((pi + ".norm1.weight").c_str()),
                                   w((pi + ".norm1.bias").c_str()));
                        ggml_tensor* q = ggml_reshape_4d(
                                ctx,
                                lin(ctx, h, w((pi + ".attn.q.weight").c_str()),
                                    w((pi + ".attn.q.bias").c_str())),
                                dh_agg, nh_agg, Tq, 1);
                        q = ln(ctx, q, w((pi + ".attn.q_norm.weight").c_str()),
                               w((pi + ".attn.q_norm.bias").c_str()));
                        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
                        ggml_tensor* dst = ggml_view_4d(
                                ctx, st_q_sp, dh_agg, Tq, nh_agg, 1,
                                st_q_sp->nb[1], st_q_sp->nb[2], st_q_sp->nb[3],
                                (size_t)t0 * st_q_sp->nb[1]);
                        return std::vector<ggml_tensor*>{ggml_cpy(ctx, q, dst)};
                    });
                    if (me_sp_qproj[i][c] < 0) return false;
                    me_sp_qfinish[i][c] = me_add(4096, [&](ggml_context* ctx) {
                        ggml_tensor* x = ggml_view_2d(
                                ctx, st_tok, C, Tq, C * sizeof(float),
                                (size_t)t0 * C * sizeof(float));
                        ggml_tensor* o = ggml_view_2d(
                                ctx, st_attn_sp, C, Tq, C * sizeof(float),
                                (size_t)t0 * C * sizeof(float));
                        o = lin(ctx, o, w((pi + ".attn.proj.weight").c_str()),
                                w((pi + ".attn.proj.bias").c_str()));
                        o = ggml_mul(ctx, o, w((pi + ".ls1.gamma").c_str()));
                        ggml_tensor* xa = ggml_add(ctx, x, o);
                        ggml_tensor* f =
                                ln(ctx, xa, w((pi + ".norm2.weight").c_str()),
                                   w((pi + ".norm2.bias").c_str()));
                        f = lin(ctx, f, w((pi + ".mlp.fc1.weight").c_str()),
                                w((pi + ".mlp.fc1.bias").c_str()));
                        f = ggml_gelu_erf(ctx, f);
                        f = lin(ctx, f, w((pi + ".mlp.fc2.weight").c_str()),
                                w((pi + ".mlp.fc2.bias").c_str()));
                        f = ggml_mul(ctx, f, w((pi + ".ls2.gamma").c_str()));
                        ggml_tensor* out = ggml_add(ctx, xa, f);
                        return std::vector<ggml_tensor*>{ggml_cpy(ctx, out, x)};
                    });
                    if (me_sp_qfinish[i][c] < 0) return false;
                }
                continue;
            }

            // ---- global block, phase 2: chunk_tokens queries at a time ----
            for (size_t c = 0; c < me_qchunk_off.size(); c++) {
                const int t0 = me_qchunk_off[c], Tq = me_qchunk_len[c];
                me_q[i][c] = me_add(4096, [&](ggml_context* ctx) {
                    ggml_tensor* x =
                            ggml_view_2d(ctx, st_tok, C, Tq, C * sizeof(float),
                                         (size_t)t0 * C * sizeof(float));
                    ggml_tensor* h =
                            ln(ctx, x, w((pi + ".norm1.weight").c_str()),
                               w((pi + ".norm1.bias").c_str()));
                    ggml_tensor* q = ggml_reshape_4d(
                            ctx,
                            lin(ctx, h, w((pi + ".attn.q.weight").c_str()),
                                w((pi + ".attn.q.bias").c_str())),
                            dh_agg, nh_agg, Tq, 1);
                    q = ln(ctx, q, w((pi + ".attn.q_norm.weight").c_str()),
                           w((pi + ".attn.q_norm.bias").c_str()));
                    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
                    ggml_tensor* o = attention_out(
                            ctx, q, sp_rank >= 0 ? sp_k : st_k,
                            sp_rank >= 0 ? sp_v : st_v,
                            1.0f / std::sqrt((float)dh_agg), !me_flash());
                    // Long-sequence ME global attention:
                    //  - CUDA: the upstream MMA kernel accumulates
                    //    softmax-weighted V in FP16, which drifts over the
                    //    global key axis. GGML_PREC_F32 selects the
                    //    fa-f32acc variant (F32 VKQ accumulator);
                    //    LOOPMAP_NO_CUDA_ME_FA_F32ACC is its same-binary OFF
                    //    arm.
                    //  - Vulkan fast profile: follow fa_acc32() (F32 score
                    //    and softmax ACC_TYPE; the fp16 shader's output
                    //    accumulator stays FLOAT_TYPE). Parity already forces
                    //    the all-float shader through GGML_VK_DISABLE_F16.
                    //    LOOPMAP_NO_FA_ACC32 (inside fa_acc32()) and
                    //    LOOPMAP_NO_VK_ME_FA_ACC32 are the OFF arms.
                    if (backend_is_cuda()) {
                        if (!aicore::loopmap_ab_control_enabled(
                                    "LOOPMAP_NO_CUDA_ME_FA_F32ACC")) {
                            ggml_prec_set_acc(o, GGML_PREC_F32);
                        }
                    } else if (fa_acc32() &&
                               !aicore::loopmap_ab_control_enabled(
                                       "LOOPMAP_NO_VK_ME_FA_ACC32")) {
                        ggml_prec_set_acc(o, GGML_PREC_F32);
                    }
                    o = ggml_reshape_3d(ctx, o, C, Tq, 1);
                    o = lin(ctx, o, w((pi + ".attn.proj.weight").c_str()),
                            w((pi + ".attn.proj.bias").c_str()));
                    o = ggml_mul(ctx, o, w((pi + ".ls1.gamma").c_str()));
                    ggml_tensor* xa = ggml_add(ctx, x, o);
                    ggml_tensor* f =
                            ln(ctx, xa, w((pi + ".norm2.weight").c_str()),
                               w((pi + ".norm2.bias").c_str()));
                    f = lin(ctx, f, w((pi + ".mlp.fc1.weight").c_str()),
                            w((pi + ".mlp.fc1.bias").c_str()));
                    f = ggml_gelu_erf(ctx, f);
                    f = lin(ctx, f, w((pi + ".mlp.fc2.weight").c_str()),
                            w((pi + ".mlp.fc2.bias").c_str()));
                    f = ggml_mul(ctx, f, w((pi + ".ls2.gamma").c_str()));
                    ggml_tensor* out = ggml_add(ctx, xa, f);
                    return std::vector<ggml_tensor*>{ggml_cpy(ctx, out, x)};
                });
                if (me_q[i][c] < 0) return false;
            }
        }

        // ---- tap capture: the frame half before the inter block, the inter
        // half after it (the tap is [frame || inter] over 2C channels). One
        // graph per (tap, frame chunk): under offload it writes the
        // chunk-sized staging tensor that the host copy then drains. ----
        me_tapA.assign(me_ntaps, std::vector<int>(me_fchunk_off.size(), -1));
        me_tapB.assign(me_ntaps, std::vector<int>(me_fchunk_off.size(), -1));
        for (int t = 0; t < me_ntaps; t++) {
            ggml_tensor* tap = me_offload ? nullptr : me_tap[t];
            for (size_t c = 0; c < me_fchunk_off.size(); c++) {
                const int f0 = me_fchunk_off[c], Fc_ = me_fchunk_len[c];
                ggml_tensor* stage = me_offload ? me_tap_stage[t][c] : tap;
                auto half_view = [&](ggml_context* ctx, size_t half) {
                    return me_offload
                                   ? ggml_view_3d(ctx, stage, C, me_tap_rows,
                                                  Fc_, stage->nb[1],
                                                  stage->nb[2],
                                                  half * C * sizeof(float))
                                   : ggml_view_3d(
                                             ctx, stage, C, me_tap_rows, Fc_,
                                             stage->nb[1], stage->nb[2],
                                             (size_t)f0 * stage->nb[2] +
                                                     half * C * sizeof(float));
                };
                auto src_view = [&](ggml_context* ctx) {
                    return ggml_view_3d(ctx, st_tok, C, me_tap_rows, Fc_,
                                        st_tok->nb[1], st_tok->nb[2],
                                        (size_t)f0 * st_tok->nb[2]);
                };
                me_tapA[t][c] = me_add(64, [&](ggml_context* ctx) {
                    return std::vector<ggml_tensor*>{
                            ggml_cpy(ctx, src_view(ctx), half_view(ctx, 0))};
                });
                me_tapB[t][c] = me_add(64, [&](ggml_context* ctx) {
                    return std::vector<ggml_tensor*>{
                            ggml_cpy(ctx, src_view(ctx), half_view(ctx, 1))};
                });
                if (me_tapA[t][c] < 0 || me_tapB[t][c] < 0) return false;
            }
        }

        // ---- the stopping signal + the latent write-back ----
        // The graph returns the two SUMS (camera / patch); the caller divides
        // by the token counts, which for a sequence-parallel run are the
        // GLOBAL ones (the python gathers the per-token RMSEs for the same
        // reason: every rank must compute the exact P=1 means).
        if (!me_offload) {
            me_sig = me_add(256, [&](ggml_context* ctx) {
                stopping_signal_parts(ctx, st_tok, me_lat, &sp_sig_cam,
                                      &sp_sig_pat);
                // expand the signal FIRST: it reads the previous latent, which
                // the write-back overwrites (node order == execution order)
                return std::vector<ggml_tensor*>{sp_sig_cam, sp_sig_pat,
                                                 ggml_cpy(ctx, st_tok, me_lat)};
            });
            if (me_sig < 0) return false;
        }
        // (offloaded: the previous latent only exists on the host, so the
        // signal is reduced there — me_host_signal_parts)

        // ---- decode: the camera head over all frames, the dense head per
        // frame chunk (the python DenseHead chunks its decode the same way)
        // ----
        if (me_ntaps > 0) {
            if (sp_rank >= 0) {
                // gather every view's camera/register rows of the final tap,
                // then run the trunk on the whole sequence
                if (!me_offload) {
                    ggml_tensor* last = me_tap[me_cam_tap];
                    sp_cam_gather = me_add(64, [&](ggml_context* ctx) {
                        ggml_tensor* src = ggml_cont(
                                ctx, ggml_view_3d(ctx, last, 2 * C, Ncr, S,
                                                  last->nb[1], last->nb[2], 0));
                        return std::vector<ggml_tensor*>{
                                ggml_cpy(ctx, src, sp_cam_dst[sp_rank])};
                    });
                    if (sp_cam_gather < 0) return false;
                }
                // the camera trunk runs on the WHOLE sequence, so the builder
                // must see the global view count here (camera_head reads the
                // member S)
                const int saved_S = S;
                S = sp_global;
                me_cam = me_add(8192, [&](ggml_context* ctx) {
                    ggml_tensor* pose = camera_head(ctx, sp_cam_in);
                    return std::vector<ggml_tensor*>{
                            ggml_cpy(ctx, pose, sp_pose)};
                });
                S = saved_S;
                if (me_cam < 0) return false;
            } else {
                if (!me_offload) {
                    // the camera head reads the first Ncr rows of the final tap
                    ggml_tensor* last = me_tap[me_cam_tap];
                    me_camload = me_add(64, [&](ggml_context* ctx) {
                        ggml_tensor* src =
                                ggml_view_3d(ctx, last, 2 * C, Ncr, S,
                                             last->nb[1], last->nb[2], 0);
                        return std::vector<ggml_tensor*>{
                                ggml_cpy(ctx, src, me_cam_in)};
                    });
                    if (me_camload < 0) return false;
                }
                me_cam = me_add(8192, [&](ggml_context* ctx) {
                    ggml_tensor* pose = camera_head(ctx, me_cam_in);
                    return std::vector<ggml_tensor*>{
                            ggml_cpy(ctx, pose, me_pose)};
                });
                if (me_cam < 0) return false;
            }
        }
        if (me_ntaps == 4) {
            for (size_t c = 0; c < me_fchunk_off.size(); c++) {
                const int f0 = me_fchunk_off[c], Fc_ = me_fchunk_len[c];
                const int saved_S = S;
                S = Fc_;  // dense_head reads the member S
                me_dec[c] = me_add(8192, [&](ggml_context* ctx) {
                    std::vector<ggml_tensor*> taps(4);
                    for (int t = 0; t < 4; t++) {
                        taps[t] = me_offload
                                          ? me_tap_stage[t][c]
                                          : ggml_view_3d(
                                                    ctx, me_tap[t], 2 * C, Nagg,
                                                    Fc_, me_tap[t]->nb[1],
                                                    me_tap[t]->nb[2],
                                                    (size_t)f0 *
                                                            me_tap[t]->nb[2]);
                    }
                    ggml_tensor* depth = nullptr;
                    dense_head(ctx, taps, &depth);
                    ggml_tensor* dst = ggml_view_4d(
                            ctx, me_depth, W, H, 1, Fc_, me_depth->nb[1],
                            me_depth->nb[2], me_depth->nb[3],
                            (size_t)f0 * me_depth->nb[3]);
                    return std::vector<ggml_tensor*>{ggml_cpy(ctx, depth, dst)};
                });
                S = saved_S;
                if (me_dec[c] < 0) return false;
            }
        }

        // ---- one gallocr for the whole inventory ----
        // ggml's gallocr FREES its pool whenever a reserve needs a bigger
        // chunk, which would dangle every graph already allocated in it.
        // Backends with a chunk cap (Vulkan's 1 GB suballocation block size)
        // also lay out the same graphs differently per chunk, so the largest
        // single graph does not dominate every chunk. Measure all graphs first
        // (`reserve_n_size` does not allocate), take the per-chunk maxima,
        // reserve one pool from those sizes, then give every graph its own
        // fresh layout (reserve) and allocate it only if it fits the pool
        // without reallocating.
        constexpr int kMaxChunks = 16;
        galloc_me = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(be.handle));
        if (!galloc_me) return false;
        std::vector<size_t> pool_chunks(kMaxChunks, 0);
        int pool_nchunks = 0;
        for (size_t i = 0; i < me.size(); i++) {
            size_t sz = 0;
            ggml_gallocr_reserve_n_size(galloc_me, me[i].graph, nullptr,
                                        nullptr, &sz);
            size_t chunks[kMaxChunks] = {0};
            const int nc = ggml_gallocr_get_chunk_sizes(galloc_me, 0, chunks,
                                                        kMaxChunks);
            if (nc > kMaxChunks) {
                log_error("memory-efficient graph uses %d chunks (> %d)", nc,
                          kMaxChunks);
                return false;
            }
            pool_nchunks = std::max(pool_nchunks, nc);
            for (int c = 0; c < nc; c++) {
                pool_chunks[c] = std::max(pool_chunks[c], chunks[c]);
            }
        }
        if (!ggml_gallocr_reserve_chunks(galloc_me, 0, pool_chunks.data(),
                                         pool_nchunks)) {
            log_error("memory-efficient gallocr reserve failed");
            return false;
        }
        const size_t pool0 = ggml_gallocr_get_buffer_size(galloc_me, 0);
        for (size_t i = 0; i < me.size(); i++) {
            if (!ggml_gallocr_reserve(galloc_me, me[i].graph) ||
                !ggml_gallocr_alloc_graph(galloc_me, me[i].graph)) {
                log_error("memory-efficient graph allocation failed");
                return false;
            }
            if (ggml_gallocr_get_buffer_size(galloc_me, 0) != pool0) {
                log_error("memory-efficient pool changed after reservation");
                return false;
            }
        }
        log_info("memory-efficient: %zu graphs, pool %.2f GB", me.size(),
                 (double)ggml_gallocr_get_buffer_size(galloc_me, 0) /
                         (1024.0 * 1024.0 * 1024.0));
        me_built = true;
        return true;
    }

    void me_compute(int idx) {
        if (idx < 0 || me_failed) return;
        if (!be.compute(me[idx].graph, "loopmap me graph")) {
            me_failed = true;
            me_aborted = aicore_cancel_requested() != 0;
        }
    }

    void me_upload(ggml_tensor* stage, const float* src, size_t n) {
        ggml_backend_tensor_set(stage, src, 0, n * sizeof(float));
    }
    void me_download(ggml_tensor* stage, float* dst, size_t n) {
        ggml_backend_tensor_get(stage, dst, 0, n * sizeof(float));
    }

    // adaptive_stopping.latent_stopping_signal reduced on the HOST: the
    // offloaded schedule keeps the previous latent in host memory, so the
    // reduction cannot run in a graph. Same formula, different summation
    // order (so it matches the in-graph sums to rounding, not bit-exactly).
    void me_host_signal_parts(const std::vector<float>& z_new,
                              const std::vector<float>& z_prev,
                              float* cam_sum,
                              float* pat_sum) const {
        const int P_rows = Nagg - Ncr;
        double cam = 0.0, pat = 0.0;
        for (int s = 0; s < S; s++) {
            const float* a = z_new.data() + (size_t)s * Nagg * C;
            const float* b = z_prev.data() + (size_t)s * Nagg * C;
            double pat_frame = 0.0;
            for (int t = 0; t < Nagg; t++) {
                const float* pa = a + (size_t)t * C;
                const float* pb = b + (size_t)t * C;
                double acc = 0.0;
                for (int c = 0; c < C; c++) {
                    const double d = (double)pa[c] - (double)pb[c];
                    acc += d * d;
                }
                const double rmse = std::sqrt(acc / (double)C);
                if (t == 0) {
                    cam += rmse;
                } else if (t >= Ncr) {
                    pat_frame += rmse;
                }
            }
            // Upstream per-frame patch mean, then frame mean is taken by the
            // caller (pat_sum holds the sum of per-frame means).
            pat += pat_frame / (double)P_rows;
        }
        *cam_sum = (float)cam;
        *pat_sum = (float)pat;
    }

    bool is_register_layer(int i) const {
        for (int r : m->meta.register_attn_block_idx)
            if (r == i) return true;
        return false;
    }

    // ---- phase API: one refinement pass, split exactly where a
    // sequence-parallel run has to synchronize (after the K/V projection, and
    // around the register block). The P = 1 schedule calls the same phases
    // back to back. ----
    void me_pass_begin(int step) {
        const float g_fuse = step == 1 ? 0.0f : 1.0f;
        const float g_x0 = 1.0f - g_fuse;
        ggml_backend_tensor_set(in_gate, &g_fuse, 0, sizeof(float));
        ggml_backend_tensor_set(in_gate_x0, &g_x0, 0, sizeof(float));
        for (size_t c = 0; c < me_fchunk_off.size(); c++) {
            if (me_offload) {
                const size_t off = (size_t)me_fchunk_off[c] * C * Nagg;
                const size_t n = (size_t)C * Nagg * me_fchunk_len[c];
                me_upload(me_x0_stage[c], me_x0_host.data() + off, n);
                me_upload(me_lat_stage[c], me_lat_host.data() + off, n);
            }
            me_compute(me_fuse[c]);
        }
    }

    // frame blocks over this rank's views, then the frame half of any tap
    // this layer caches
    void me_layer_frame(int i) {
        for (size_t c = 0; c < me_fchunk_off.size(); c++)
            me_compute(me_frame[i][c]);
        if (!me_retain_now) return;
        for (int t = 0; t < me_ntaps; t++)
            if (me_tap_layer[t] == i)
                for (size_t c = 0; c < me_fchunk_off.size(); c++)
                    me_compute(me_tapA[t][c]);
    }

    void me_layer_kv(int i) { me_compute(me_kv[i]); }

    // Multiprocessor count for the sampler splits (upstream uses the CUDA
    // device SM count when available; 128 is the planner default).
    int sparse_sm_count() const { return 128; }

    void reset_sparse_session() {
        sparse_step = 0;
        for (auto& c : sparse_centroids) c.clear();
    }

    LoopMapSparseSessionState local_sparse_session() const {
        LoopMapSparseSessionState s;
        s.step = sparse_step;
        s.centroids = sparse_centroids;
        s.centroids.resize((size_t)m->meta.aa_depth);
        return s;
    }

    void set_local_sparse_session(const LoopMapSparseSessionState& s) {
        sparse_step = s.step;
        sparse_centroids = s.centroids;
        sparse_centroids.resize((size_t)m->meta.aa_depth);
    }

    // Run the host sparse global-attention engine for one global block on
    // this rank: Q is local, K/V are all ranks' tokens in original view/token
    // order; the result is written back to st_attn_sp for the finish graphs.
    void compute_sparse_attention(int layer) {
        if (!sparse_active || !st_q_sp || !st_attn_sp) return;
        const int global_views = sp_size > 1 ? sp_global : S;
        const int n_local = Nagg * S;
        const int n_global = Nagg * global_views;
        const size_t q_n = (size_t)nh_agg * (size_t)n_local * (size_t)dh_agg;
        const size_t kv_n = (size_t)nh_agg * (size_t)n_global * (size_t)dh_agg;
        const size_t attn_n = (size_t)C * (size_t)n_local;
        sp_q_host.resize(q_n);
        sp_k_host.resize(kv_n);
        sp_v_host.resize(kv_n);
        sp_attn_host.resize(attn_n);
        ggml_backend_tensor_get(st_q_sp, sp_q_host.data(), 0,
                                q_n * sizeof(float));
        ggml_tensor* k_src = sp_rank >= 0 ? sp_k : st_k;
        ggml_tensor* v_src = sp_rank >= 0 ? sp_v : st_v;
        ggml_backend_tensor_get(k_src, sp_k_host.data(), 0,
                                kv_n * sizeof(float));
        ggml_backend_tensor_get(v_src, sp_v_host.data(), 0,
                                kv_n * sizeof(float));
        // Upstream stores Q/K/V in bfloat16 on the accelerated path.
        sparse_bf16_round_inplace(sp_q_host.data(), q_n);
        sparse_bf16_round_inplace(sp_k_host.data(), kv_n);
        sparse_bf16_round_inplace(sp_v_host.data(), kv_n);
        LoopMapSparseAttentionConfig cfg;
        cfg.num_heads = nh_agg;
        cfg.head_dim = dh_agg;
        cfg.local_tokens = n_local;
        cfg.tokens_per_view = Nagg;
        cfg.patch_token_start = Ncr;
        cfg.global_views = global_views;
        cfg.num_candidates = global_views * (Nagg - Ncr);
        cfg.exact_end = n_global;
        cfg.budget = opts.sparse_budget;
        cfg.min_sampled_keys = opts.min_sampled_keys;
        cfg.warm_start_kmeans = opts.warm_start_kmeans;
        cfg.step = sparse_step > 0 ? sparse_step : 1;
        cfg.seed = opts.accelerate_seed + layer +
                   (sp_size > 1 ? 1009 * sp_rank : 0);
        cfg.sm_count = sparse_sm_count();
        if (layer >= (int)sparse_centroids.size())
            sparse_centroids.resize((size_t)layer + 1);
        LoopMapSparseAttentionStats st;
        const bool ok = sparse_global_attention(
                sp_q_host.data(), sp_k_host.data(), sp_v_host.data(),
                sp_attn_host.data(), cfg, &sparse_centroids[(size_t)layer],
                &st);
        if (!ok) {
            log_error("sparse global attention failed at layer %d", layer);
            sparse_failed = true;
            return;
        }
        // Upstream attend_with_plan returns queries.dtype (bfloat16) and
        // finish_block_inplace reads that BF16 attended tensor.
        sparse_bf16_round_inplace(sp_attn_host.data(), attn_n);
        if (layer == 0 || layer == m->meta.aa_depth - 1) {
            log_info(
                    "sparse attn layer %d: clusters=%d budget=%d splits=%d "
                    "max_keys=%d sampled=%d",
                    layer, st.num_clusters, st.budget, st.num_splits,
                    st.max_keys, st.sampled_keys_total);
        }
        ggml_backend_tensor_set(st_attn_sp, sp_attn_host.data(), 0,
                                attn_n * sizeof(float));
        for (size_t c = 0; c < me_qchunk_off.size(); c++)
            me_compute(me_sp_qfinish[(size_t)layer][c]);
    }

    void me_layer_query(int i) {
        if (i < (int)me_sparse_layer.size() && me_sparse_layer[(size_t)i]) {
            for (size_t c = 0; c < me_qchunk_off.size(); c++)
                me_compute(me_sp_qproj[(size_t)i][c]);
            compute_sparse_attention(i);
            return;
        }
        for (size_t c = 0; c < me_qchunk_off.size(); c++)
            me_compute(me_q[i][c]);
    }

    void me_layer_reg(int i) { me_compute(me_reg[i]); }

    // the inter-frame half of any tap this layer caches
    void me_layer_tapB(int i) {
        if (!me_retain_now) return;
        for (int t = 0; t < me_ntaps; t++) {
            if (me_tap_layer[t] != i) continue;
            for (size_t c = 0; c < me_fchunk_off.size(); c++) {
                me_compute(me_tapB[t][c]);
                if (me_offload) {
                    const size_t off =
                            (size_t)me_fchunk_off[c] * 2 * C * me_tap_rows;
                    const size_t n =
                            (size_t)2 * C * me_tap_rows * me_fchunk_len[c];
                    me_download(me_tap_stage[t][c], me_tap_host[t].data() + off,
                                n);
                }
            }
        }
    }

    // the latent write-back and this rank's two signal SUMS
    void me_pass_end(bool want_signal, float* cam_sum, float* pat_sum) {
        if (me_offload) {
            // z_k -> host; the signal needs z_{k-1}, which lives there too
            ggml_backend_tensor_get(st_tok, me_lat_new.data(), 0,
                                    me_lat_new.size() * sizeof(float));
            if (want_signal)
                me_host_signal_parts(me_lat_new, me_lat_host, cam_sum, pat_sum);
            me_lat_host.swap(me_lat_new);
        } else {
            me_compute(me_sig);
            if (want_signal) {
                ggml_backend_tensor_get(sp_sig_cam, cam_sum, 0, sizeof(float));
                ggml_backend_tensor_get(sp_sig_pat, pat_sum, 0, sizeof(float));
            }
        }
    }

    // One refinement pass of the P = 1 chunked schedule.
    bool me_refine_pass(int step,
                        bool want_signal,
                        float* cam_sum,
                        float* pat_sum) {
        if (aicore_cancel_requested()) return false;
        me_pass_begin(step);
        if (me_failed) return false;
        const int nL = m->meta.aa_depth;
        for (int i = 0; i < nL; i++) {
            if (aicore_cancel_requested()) return false;
            me_layer_frame(i);
            if (is_register_layer(i)) {
                me_layer_reg(i);
            } else {
                me_layer_kv(i);
                me_layer_query(i);
            }
            me_layer_tapB(i);
            if (me_failed) return false;
        }
        if (aicore_cancel_requested()) return false;
        me_pass_end(want_signal, cam_sum, pat_sum);
        return !me_failed;
    }

    void me_decode_dense() {
        for (size_t c = 0; c < me_fchunk_off.size(); c++) {
            if (me_offload) {
                for (int t = 0; t < 4; t++) {
                    const size_t off =
                            (size_t)me_fchunk_off[c] * 2 * C * me_tap_rows;
                    const size_t n =
                            (size_t)2 * C * me_tap_rows * me_fchunk_len[c];
                    me_upload(me_tap_stage[t][c], me_tap_host[t].data() + off,
                              n);
                }
            }
            me_compute(me_dec[c]);
        }
    }

    // copy the local depth {W,H,1,S} into a torch-order {S,H,W} slice
    void me_read_depth(std::vector<float>& dst, size_t view_off) const {
        std::vector<float> tmp((size_t)W * H * S);
        ggml_backend_tensor_get(me_depth, tmp.data(), 0,
                                tmp.size() * sizeof(float));
        for (int s = 0; s < S; s++)
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++)
                    dst[((size_t)(view_off + s) * H + h) * W + w] =
                            tmp[(size_t)w + (size_t)W * h + (size_t)W * H * s];
    }

    bool me_decode_pass(int step, LoopMapOutputs& out) {
        if (aicore_cancel_requested()) return false;
        if (me_ntaps == 0) return true;  // nothing retained to decode
        if (me_offload) {
            // the camera head reads the first Ncr rows of every frame's tap
            std::vector<float> cam_in((size_t)2 * C * Ncr * S);
            for (int s = 0; s < S; s++) {
                const float* src = me_tap_host[me_cam_tap].data() +
                                   (size_t)s * 2 * C * me_tap_rows;
                std::copy(src, src + (size_t)2 * C * Ncr,
                          cam_in.data() + (size_t)s * 2 * C * Ncr);
            }
            ggml_backend_tensor_set(me_cam_in, cam_in.data(), 0,
                                    cam_in.size() * sizeof(float));
        } else {
            me_compute(me_camload);
        }
        me_compute(me_cam);
        if (me_failed) return false;
        LoopMapPass pass;
        pass.pose_enc.resize((size_t)9 * S);
        ggml_backend_tensor_get(me_pose, pass.pose_enc.data(), 0,
                                (size_t)9 * S * sizeof(float));
        if (me_ntaps == 4) {
            me_decode_dense();
            if (me_failed) return false;
            pass.depth.resize((size_t)S * H * W);
            me_read_depth(pass.depth, 0);
            if (!decode_cameras_and_points(pass.pose_enc, S, H, W, pass.depth,
                                           pass.camera_to_world,
                                           pass.intrinsics, pass.points)) {
                log_error("camera decode failed at pass %d", step);
                return false;
            }
        } else if (!decode_cameras_only(pass.pose_enc, S, H, W,
                                        pass.camera_to_world,
                                        pass.intrinsics)) {
            log_error("camera decode failed at pass %d", step);
            return false;
        }
        out.passes[step] = std::move(pass);
        return true;
    }

    bool me_encode(const float* imgs_local) {
        ggml_backend_tensor_set(in_images, imgs_local, 0,
                                (size_t)S * 3 * H * W * sizeof(float));
        for (size_t c = 0; c < me_fchunk_off.size(); c++) {
            me_compute(me_enc[c]);
            if (me_failed) return false;
            if (me_offload) {
                const size_t off = (size_t)me_fchunk_off[c] * C * Nagg;
                const size_t n = (size_t)C * Nagg * me_fchunk_len[c];
                me_download(me_x0_stage[c], me_x0_host.data() + off, n);
            }
        }
        return true;
    }

    // ===================== sequence-parallel (P3) =====================
    // loopmap.models.sequence_parallel_inference: every per-view operation runs
    // on the views a rank owns; the ranks synchronize only where views mix.

    // this rank's camera/register rows of the final tap into the gathered
    // buffer (the driver then fills the other ranks' ranges)
    void sp_cam_prepare() {
        if (!me_offload) {
            me_compute(sp_cam_gather);
            return;
        }
        std::vector<float> tmp((size_t)2 * C * Ncr * S);
        for (int s = 0; s < S; s++) {
            const float* src = me_tap_host[me_cam_tap].data() +
                               (size_t)s * 2 * C * me_tap_rows;
            std::copy(src, src + (size_t)2 * C * Ncr,
                      tmp.data() + (size_t)s * 2 * C * Ncr);
        }
        ggml_backend_tensor_set(sp_cam_dst[sp_rank], tmp.data(), 0,
                                tmp.size() * sizeof(float));
    }

    void sp_cam_run() { me_compute(me_cam); }

    // owner o's slice -> every other rank's slice at the same offset. The
    // copies go through ggml_backend_tensor_copy, i.e. device-to-device when
    // the backends support it and host staging otherwise.
    void sp_exchange_kv() {
        for (int r = 0; r < sp_size; r++)
            for (int o = 0; o < sp_size; o++) {
                if (o == r) continue;
                // per head: a token range of {dh, N, nh, 1} is only contiguous
                // inside one head, and a strided view copy would clobber the
                // neighbouring owners' slices
                for (int h = 0; h < nh_agg; h++) {
                    ggml_backend_tensor_copy(sp_peers[o]->sp_k_h[o][h],
                                             sp_peers[r]->sp_k_h[o][h]);
                    ggml_backend_tensor_copy(sp_peers[o]->sp_v_h[o][h],
                                             sp_peers[r]->sp_v_h[o][h]);
                }
            }
    }
    void sp_exchange_reg() {
        for (int r = 0; r < sp_size; r++)
            for (int o = 0; o < sp_size; o++) {
                if (o == r) continue;
                ggml_backend_tensor_copy(sp_peers[o]->sp_reg_dst[o],
                                         sp_peers[r]->sp_reg_dst[o]);
            }
    }
    void sp_exchange_cam() {
        for (int r = 0; r < sp_size; r++)
            for (int o = 0; o < sp_size; o++) {
                if (o == r) continue;
                ggml_backend_tensor_copy(sp_peers[o]->sp_cam_dst[o],
                                         sp_peers[r]->sp_cam_dst[o]);
            }
    }

    bool sp_decode(int step, LoopMapOutputs& out) {
        if (me_ntaps == 0) return true;
        for (int r = 0; r < sp_size; r++) sp_peers[r]->sp_cam_prepare();
        for (int r = 0; r < sp_size; r++)
            if (sp_peers[r]->me_failed) return false;
        sp_exchange_cam();
        for (int r = 0; r < sp_size; r++) sp_peers[r]->sp_cam_run();
        for (int r = 0; r < sp_size; r++)
            if (sp_peers[r]->me_failed) return false;
        LoopMapPass pass;
        pass.pose_enc.resize((size_t)9 * sp_global);
        ggml_backend_tensor_get(sp_peers[0]->sp_pose, pass.pose_enc.data(), 0,
                                (size_t)9 * sp_global * sizeof(float));
        if (me_ntaps == 4) {
            // dense decoding stays local; only the decoded maps are gathered
            for (int r = 0; r < sp_size; r++) sp_peers[r]->me_decode_dense();
            for (int r = 0; r < sp_size; r++)
                if (sp_peers[r]->me_failed) return false;
            pass.depth.resize((size_t)sp_global * H * W);
            for (int r = 0; r < sp_size; r++)
                sp_peers[r]->me_read_depth(pass.depth,
                                           (size_t)sp_peers[r]->sp_offset);
            if (!decode_cameras_and_points(pass.pose_enc, sp_global, H, W,
                                           pass.depth, pass.camera_to_world,
                                           pass.intrinsics, pass.points)) {
                log_error("camera decode failed at pass %d", step);
                return false;
            }
        } else if (!decode_cameras_only(pass.pose_enc, sp_global, H, W,
                                        pass.camera_to_world,
                                        pass.intrinsics)) {
            log_error("camera decode failed at pass %d", step);
            return false;
        }
        out.passes[step] = std::move(pass);
        return true;
    }

    // ---------- loop continuation state (LoopMapper.loop return_state/resume)
    // ----------
    int global_views() const {
        return (sp_rank == 0 && sp_size > 1) ? sp_global : S;
    }

    // Host copies of this rank's x_0 and latent tensors ([C, Nagg, S] order).
    bool export_local_state(std::vector<float>& x0,
                            std::vector<float>& latent) {
        const size_t n = (size_t)C * (size_t)Nagg * (size_t)S;
        if (uses_chunked_schedule()) {
            if (!me_built) return false;
            if (me_offload) {
                x0 = me_x0_host;
                latent = me_lat_host;
            } else {
                x0.resize(n);
                latent.resize(n);
                ggml_backend_tensor_get(me_x0, x0.data(), 0, n * sizeof(float));
                ggml_backend_tensor_get(me_lat, latent.data(), 0,
                                        n * sizeof(float));
            }
        } else {
            if (!st_x0 || !st_latent) return false;
            x0.resize(n);
            latent.resize(n);
            ggml_backend_tensor_get(st_x0, x0.data(), 0, n * sizeof(float));
            ggml_backend_tensor_get(st_latent, latent.data(), 0,
                                    n * sizeof(float));
        }
        return x0.size() == n && latent.size() == n;
    }

    bool import_local_state(const float* x0, const float* latent) {
        const size_t n = (size_t)C * (size_t)Nagg * (size_t)S;
        if (uses_chunked_schedule()) {
            if (!me_built) return false;
            if (me_offload) {
                std::copy(x0, x0 + n, me_x0_host.begin());
                std::copy(latent, latent + n, me_lat_host.begin());
            } else {
                ggml_backend_tensor_set(me_x0, x0, 0, n * sizeof(float));
                ggml_backend_tensor_set(me_lat, latent, 0, n * sizeof(float));
            }
        } else {
            if (!st_x0 || !st_latent) return false;
            ggml_backend_tensor_set(st_x0, x0, 0, n * sizeof(float));
            ggml_backend_tensor_set(st_latent, latent, 0, n * sizeof(float));
        }
        return true;
    }

    // Driver-level export/import: sequence-parallel concatenates the ranks'
    // slices in view order, giving one [C, Nagg, global_views] vector.
    bool export_state_vectors(std::vector<float>& x0,
                              std::vector<float>& latent) {
        if (sp_rank == 0 && sp_size > 1) {
            x0.clear();
            latent.clear();
            for (int r = 0; r < sp_size; r++) {
                std::vector<float> rx, rl;
                if (!sp_peers[r]->export_local_state(rx, rl)) return false;
                x0.insert(x0.end(), rx.begin(), rx.end());
                latent.insert(latent.end(), rl.begin(), rl.end());
            }
            return true;
        }
        return export_local_state(x0, latent);
    }

    bool import_state_vectors(const float* x0, const float* latent) {
        if (sp_rank == 0 && sp_size > 1) {
            size_t off = 0;
            for (int r = 0; r < sp_size; r++) {
                const size_t n =
                        (size_t)C * (size_t)Nagg * (size_t)sp_counts[r];
                if (!sp_peers[r]->import_local_state(x0 + off, latent + off))
                    return false;
                off += n;
            }
            return true;
        }
        return import_local_state(x0, latent);
    }

    // LoopMapper._state_settings equivalent for the C++ schedule fields: a
    // resumed loop must keep the exact same model/schedule configuration
    // (including W8A16 quantization and the accelerated preset/fields).
    bool state_schedule_matches(const LoopMapState& state) const {
        return state.f32_accuracy == opts.f32_accuracy &&
               state.memory_efficient == opts.memory_efficient &&
               state.accelerated == opts.accelerated &&
               state.accelerate_preset == opts.accelerate_preset &&
               state.sparse_budget == opts.sparse_budget &&
               state.dense_token_threshold == opts.dense_token_threshold &&
               state.min_sampled_keys == opts.min_sampled_keys &&
               state.warm_start_kmeans == opts.warm_start_kmeans &&
               state.accelerate_seed == opts.accelerate_seed &&
               state.memory_preset == opts.memory_preset &&
               state.quantize_weights == opts.quantize_weights &&
               state.chunk_tokens == opts.chunk_tokens &&
               state.host_offload_above_patches ==
                       opts.host_offload_above_patches &&
               state.retained_outputs == opts.retained_outputs;
    }

    // Export this runtime's (or every in-process rank's) sparse session into
    // the loop state (upstream LoopState._accelerated_session).
    void export_sparse_sessions(LoopMapState* state) const {
        if (!state) return;
        const int nL = m->meta.aa_depth;
        auto fill = [nL](const LoopMapImpl* src,
                         LoopMapSparseSessionState& dst) {
            dst.step = src->sparse_step;
            dst.centroids = src->sparse_centroids;
            dst.centroids.resize((size_t)nL);
        };
        if (sp_size > 1 && sp_rank == 0 && (int)sp_peers.size() == sp_size) {
            state->sparse_sessions.resize((size_t)sp_size);
            for (int r = 0; r < sp_size; r++)
                fill(sp_peers[(size_t)r], state->sparse_sessions[(size_t)r]);
        } else {
            state->sparse_sessions.resize(1);
            fill(this, state->sparse_sessions[0]);
        }
    }

    void import_sparse_sessions(const LoopMapState* state) {
        const int nL = m->meta.aa_depth;
        if (!state || state->sparse_sessions.empty()) {
            if (sp_size > 1 && (int)sp_peers.size() == sp_size) {
                for (int r = 0; r < sp_size; r++)
                    sp_peers[(size_t)r]->reset_sparse_session();
            } else {
                reset_sparse_session();
            }
            return;
        }
        if (sp_size > 1 && sp_rank == 0 && (int)sp_peers.size() == sp_size) {
            for (int r = 0; r < sp_size; r++) {
                LoopMapImpl* p = sp_peers[(size_t)r];
                if (r < (int)state->sparse_sessions.size()) {
                    const auto& s = state->sparse_sessions[(size_t)r];
                    if (s.step < 0) {
                        p->reset_sparse_session();
                    } else {
                        p->sparse_step = s.step;
                        p->sparse_centroids = s.centroids;
                        p->sparse_centroids.resize((size_t)nL);
                    }
                } else {
                    p->reset_sparse_session();
                }
            }
        } else {
            const auto& s = state->sparse_sessions[0];
            if (s.step < 0) {
                reset_sparse_session();
            } else {
                sparse_step = s.step;
                sparse_centroids = s.centroids;
                sparse_centroids.resize((size_t)nL);
            }
        }
    }

    void fill_weight_stats(LoopMapOutputs& out) const {
        out.weights_buffer_bytes = weights_buffer_bytes_;
        out.w8a16_resident_bytes = w8a16_resident_bytes_;
        out.w8a16_f16_bytes = w8a16_f16_bytes_;
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_t dev = ggml_backend_get_device(be.handle);
        if (dev) ggml_backend_dev_memory(dev, &free_b, &total_b);
        out.device_free_bytes = free_b;
        out.device_total_bytes = total_b;
    }

    // Live memory facts of this built LoopMap geometry for the shared C API
    // result query: staged weights, the gallocr compute buffer(s) and the
    // device's current free/total memory when the backend reports it.
    MemoryInfo memory_info() const override {
        MemoryInfo info;
        info.n_views = global_views();
        if (weights_from != nullptr) {
            info.weights_bytes = weights_from->weights_buffer_bytes_;
        } else {
            info.weights_bytes =
                    wbuf ? ggml_backend_buffer_get_size(wbuf) : size_t{0};
        }
        if (galloc_me) {
            info.graph_bytes = ggml_gallocr_get_buffer_size(galloc_me, 0);
        } else {
            if (galloc_enc)
                info.graph_bytes += ggml_gallocr_get_buffer_size(galloc_enc, 0);
            if (galloc_ref)
                info.graph_bytes += ggml_gallocr_get_buffer_size(galloc_ref, 0);
            if (galloc_dec)
                info.graph_bytes += ggml_gallocr_get_buffer_size(galloc_dec, 0);
        }
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_t dev =
                be.handle ? ggml_backend_get_device(be.handle) : nullptr;
        if (dev != nullptr) {
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
                type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                ggml_backend_dev_memory(dev, &free_b, &total_b);
            }
        }
        info.device_free_bytes = free_b;
        info.device_total_bytes = total_b;
        return info;
    }

    bool finish_state(LoopMapState* state,
                      int executed,
                      int stop_step,
                      bool stopped,
                      int consecutive,
                      const LoopMapOutputs& out) {
        if (!state) return true;
        state->n_views = global_views();
        state->height = H;
        state->width = W;
        state->steps_done = executed;
        state->stop_step = stop_step;
        state->stopped = stopped;
        state->consecutive_hits = consecutive;
        state->cutoff = opts.cutoff;
        state->patience = opts.patience;
        state->signal_history = out.signals;
        state->embed_dim = C;
        state->patch_size = m->meta.patch_size;
        state->f32_accuracy = opts.f32_accuracy;
        state->memory_efficient = opts.memory_efficient;
        state->parallel_ranks = sp_size > 1 ? sp_size : opts.sequence_parallel;
        state->chunk_tokens = opts.chunk_tokens;
        state->host_offload_above_patches = opts.host_offload_above_patches;
        state->retained_outputs = opts.retained_outputs;
        state->accelerated = opts.accelerated;
        state->accelerate_preset = opts.accelerate_preset;
        state->sparse_budget = opts.sparse_budget;
        state->dense_token_threshold = opts.dense_token_threshold;
        state->min_sampled_keys = opts.min_sampled_keys;
        state->warm_start_kmeans = opts.warm_start_kmeans;
        state->accelerate_seed = opts.accelerate_seed;
        state->memory_preset = opts.memory_preset;
        state->quantize_weights = opts.quantize_weights;
        state->backend = be.name;
        export_sparse_sessions(state);
        return export_state_vectors(state->x0, state->latent);
    }

    // adaptive_stopping.AdaptiveStopping.can_be_endpoint for B = 1: whether
    // the current pass could be selected as an endpoint before its signal is
    // evaluated. Used by the upstream automatic retained-outputs schedule.
    bool step_can_be_endpoint(int step,
                              int max_steps,
                              int consecutive,
                              bool stopped) const {
        if (stopped) return false;
        if (step == max_steps) return true;
        return step >= 2 && opts.cutoff > 0.0f &&
               (opts.patience == 1 || consecutive + 1 >= opts.patience);
    }

    bool step_should_retain(int step,
                            int max_steps,
                            int consecutive,
                            bool stopped,
                            bool resuming,
                            const std::vector<int>& decode) const {
        if (opts.retained_outputs >= 0) return true;  // explicit mode
        if (!uses_chunked_schedule()) return true;
        const bool in_decode =
                std::binary_search(decode.begin(), decode.end(), step);
        const bool last_of_resumed = resuming && step == max_steps;
        return step_can_be_endpoint(step, max_steps, consecutive, stopped) ||
               in_decode || last_of_resumed;
    }

    bool run_sp(const float* imgs,
                LoopMapState* state,
                bool resuming,
                LoopMapOutputs& out) {
        if (sp_size < 2 || (int)sp_peers.size() != sp_size) return false;
        // The rank-0 C API caller already holds its root lease; recursive
        // locking keeps this safe there and also protects direct runtime use.
        std::vector<aicore::runtime::BackendLease> leases;
        leases.reserve((size_t)sp_size);
        for (int r = 0; r < sp_size; ++r)
            leases.push_back(sp_peers[(size_t)r]->be.lease);
        auto lease_lock = aicore::runtime::lock_backend_leases(leases);
        (void)lease_lock;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        out.passes.clear();
        out.signals.clear();
        out.pass_timing_steps.clear();
        out.pass_ms.clear();
        int consecutive = 0;
        bool stopped = false;
        int stop_step = opts.max_steps, executed = 0;
        int first_step = 1;
        const auto t0 = now();
        if (resuming) {
            first_step = state->steps_done + 1;
            consecutive = state->consecutive_hits;
            stopped = state->stopped;
            stop_step = stopped ? state->stop_step : opts.max_steps;
            out.signals = state->signal_history;
            if (!import_state_vectors(state->x0.data(), state->latent.data()))
                return false;
            import_sparse_sessions(state);
            out.timing_ms["encode"] = 0.0;
        } else {
            for (int r = 0; r < sp_size; r++) {
                LoopMapImpl* p = sp_peers[r];
                p->me_failed = false;
                p->me_aborted = false;
                p->reset_sparse_session();
                if (!p->me_encode(imgs + (size_t)p->sp_offset * 3 * H * W))
                    return false;
            }
            const auto t1 = now();
            out.timing_ms["encode"] = ms_between(t0, t1);
        }

        const int max_steps = opts.max_steps;
        std::vector<int> decode = opts.decode_steps;
        std::sort(decode.begin(), decode.end());
        decode.erase(std::unique(decode.begin(), decode.end()), decode.end());

        double refine_ms = 0.0, decode_ms = 0.0;
        const bool decode_all = loopmap_decode_all_passes(decode, max_steps);
        const int nL = m->meta.aa_depth;
        for (int step = first_step; step <= max_steps; step++) {
            if (aicore_cancel_requested()) {
                log_info("LoopMap cancelled at pass %d", step);
                return false;
            }
            executed = step;
            const auto tp0 = now();
            const bool retain_now = step_should_retain(
                    step, max_steps, consecutive, stopped, resuming, decode);
            for (int r = 0; r < sp_size; r++) {
                sp_peers[r]->me_retain_now = retain_now;
                sp_peers[r]->sparse_step = step;
            }
            const bool want_signal = step >= 2 && !stopped;
            const auto tr0 = now();
            for (int r = 0; r < sp_size; r++) sp_peers[r]->me_pass_begin(step);
            for (int i = 0; i < nL; i++) {
                if (aicore_cancel_requested()) {
                    log_info("LoopMap cancelled at pass %d layer %d", step, i);
                    return false;
                }
                for (int r = 0; r < sp_size; r++)
                    sp_peers[r]->me_layer_frame(i);
                if (is_register_layer(i)) {
                    for (int r = 0; r < sp_size; r++)
                        sp_peers[r]->me_compute(sp_peers[r]->sp_reg_gather[i]);
                    sp_exchange_reg();
                    for (int r = 0; r < sp_size; r++)
                        sp_peers[r]->me_compute(sp_peers[r]->sp_reg_apply[i]);
                } else {
                    for (int r = 0; r < sp_size; r++)
                        sp_peers[r]->me_layer_kv(i);
                    sp_exchange_kv();
                    for (int r = 0; r < sp_size; r++)
                        sp_peers[r]->me_layer_query(i);
                }
                for (int r = 0; r < sp_size; r++) sp_peers[r]->me_layer_tapB(i);
                for (int r = 0; r < sp_size; r++)
                    if (sp_peers[r]->me_failed) return false;
            }
            for (int r = 0; r < sp_size; r++)
                if (sp_peers[r]->sparse_failed) return false;
            // every rank reduces its own views; the P = 1 means need the
            // GLOBAL sums, so the driver adds them up (the python gathers the
            // per-frame RMSE means for the same reason)
            float cam_sum = 0.0f, pat_sum = 0.0f;
            for (int r = 0; r < sp_size; r++) {
                float c = 0.0f, pt = 0.0f;
                sp_peers[r]->me_pass_end(want_signal, &c, &pt);
                if (sp_peers[r]->me_failed) return false;
                cam_sum += c;
                pat_sum += pt;
            }
            const float signal =
                    cam_sum / (float)sp_global + pat_sum / (float)sp_global;
            refine_ms += ms_between(tr0, now());

            bool is_endpoint = false;
            float cb_signal = -1.0f;
            if (want_signal) {
                cb_signal = signal;
                out.signals.push_back(signal);
                consecutive = signal < opts.cutoff ? consecutive + 1 : 0;
                if (consecutive >= opts.patience) {
                    stopped = true;
                    stop_step = step;
                    is_endpoint = true;
                }
            }
            if (!stopped && step == max_steps) {
                stop_step = step;
                is_endpoint = true;
            }
            if (is_endpoint ||
                std::binary_search(decode.begin(), decode.end(), step) ||
                (resuming && step == max_steps)) {
                if (aicore_cancel_requested()) return false;
                const auto td0 = now();
                if (!sp_decode(step, out)) return false;
                decode_ms += ms_between(td0, now());
            }
            const double pass_ms = ms_between(tp0, now());
            out.pass_timing_steps.push_back(step);
            out.pass_ms.push_back(pass_ms);
            emit_loop_progress(step, cb_signal, want_signal, is_endpoint,
                               pass_ms, ms_between(t0, now()));
            if (!resuming && stopped &&
                (decode_all || decode.empty() || step >= decode.back()))
                break;
        }
        out.executed_steps = executed;
        out.stop_step = stop_step;
        out.stopped = stopped;
        out.out_h = H;
        out.out_w = W;
        out.timing_ms["refine_total"] = refine_ms;
        out.timing_ms["decode_total"] = decode_ms;
        out.timing_ms["inference_total"] = ms_between(t0, now());
        return finish_state(state, executed, stop_step, stopped, consecutive,
                            out);
    }

    bool run_me(const float* imgs,
                LoopMapState* state,
                bool resuming,
                LoopMapOutputs& out) {
        if (!me_built) return false;
        me_failed = false;
        me_aborted = false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        out.passes.clear();
        out.signals.clear();
        out.pass_timing_steps.clear();
        out.pass_ms.clear();
        int consecutive = 0;
        bool stopped = false;
        int stop_step = opts.max_steps, executed = 0;
        int first_step = 1;
        const auto t0 = now();
        if (resuming) {
            first_step = state->steps_done + 1;
            consecutive = state->consecutive_hits;
            stopped = state->stopped;
            stop_step = stopped ? state->stop_step : opts.max_steps;
            out.signals = state->signal_history;
            if (!import_state_vectors(state->x0.data(), state->latent.data()))
                return false;
            import_sparse_sessions(state);
            out.timing_ms["encode"] = 0.0;
        } else {
            reset_sparse_session();
            if (!me_encode(imgs)) return false;
            const auto t1 = now();
            out.timing_ms["encode"] = ms_between(t0, t1);
        }

        const int max_steps = opts.max_steps;
        std::vector<int> decode = opts.decode_steps;
        std::sort(decode.begin(), decode.end());
        decode.erase(std::unique(decode.begin(), decode.end()), decode.end());

        double refine_ms = 0.0, decode_ms = 0.0;
        const bool decode_all = loopmap_decode_all_passes(decode, max_steps);
        for (int step = first_step; step <= max_steps; step++) {
            executed = step;
            const auto tp0 = now();
            // Upstream automatic retained outputs: capture the cached taps
            // only on passes that can be an endpoint or are decoded; the
            // explicit retained_outputs modes keep their fixed layout.
            me_retain_now = step_should_retain(step, max_steps, consecutive,
                                               stopped, resuming, decode);
            sparse_step = step;
            const bool want_signal = step >= 2 && !stopped;
            float cam_sum = 0.0f, pat_sum = 0.0f;
            const auto tr0 = now();
            if (!me_refine_pass(step, want_signal, &cam_sum, &pat_sum)) {
                if (aicore_cancel_requested() || me_aborted)
                    log_info("LoopMap cancelled at pass %d", step);
                return false;
            }
            if (sparse_failed) return false;
            refine_ms += ms_between(tr0, now());
            const float signal = cam_sum / (float)S + pat_sum / (float)S;

            bool is_endpoint = false;
            float cb_signal = -1.0f;
            if (want_signal) {
                cb_signal = signal;
                out.signals.push_back(signal);
                consecutive = signal < opts.cutoff ? consecutive + 1 : 0;
                if (consecutive >= opts.patience) {
                    stopped = true;
                    stop_step = step;
                    is_endpoint = true;
                }
            }
            if (!stopped && step == max_steps) {
                stop_step = step;
                is_endpoint = true;
            }
            if (is_endpoint ||
                std::binary_search(decode.begin(), decode.end(), step) ||
                (resuming && step == max_steps)) {
                if (aicore_cancel_requested()) return false;
                const auto td0 = now();
                if (!me_decode_pass(step, out)) {
                    if (aicore_cancel_requested() || me_aborted)
                        log_info("LoopMap cancelled at pass %d", step);
                    return false;
                }
                decode_ms += ms_between(td0, now());
            }
            const double pass_ms = ms_between(tp0, now());
            out.pass_timing_steps.push_back(step);
            out.pass_ms.push_back(pass_ms);
            emit_loop_progress(step, cb_signal, want_signal, is_endpoint,
                               pass_ms, ms_between(t0, now()));
            if (!resuming && stopped &&
                (decode_all || decode.empty() || step >= decode.back()))
                break;
        }
        out.executed_steps = executed;
        out.stop_step = stop_step;
        out.stopped = stopped;
        out.out_h = H;
        out.out_w = W;
        out.timing_ms["refine_total"] = refine_ms;
        out.timing_ms["decode_total"] = decode_ms;
        out.timing_ms["inference_total"] = ms_between(t0, now());
        return finish_state(state, executed, stop_step, stopped, consecutive,
                            out);
    }

    // ---------- inference ----------
    // One adaptive refinement loop (LoopMap.forward with B = 1): encode once,
    // then for k in 1..max_steps refine + apply the stopping rule, decoding
    // only the passes the caller asked for (K_stop and decode_steps).
    bool run_plain(const float* imgs,
                   LoopMapState* state,
                   bool resuming,
                   LoopMapOutputs& out) {
        if (!graph_enc || !graph_ref || !graph_dec) return false;
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_between = [](std::chrono::steady_clock::time_point a,
                             std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        out.timing_ms["build_graphs"] = build_ms;
        out.passes.clear();
        out.signals.clear();
        out.pass_timing_steps.clear();
        out.pass_ms.clear();

        int consecutive = 0;  // transitions below the cutoff, in a row
        bool stopped = false;
        int stop_step = opts.max_steps;
        int executed = 0;
        int first_step = 1;
        const auto t0 = now();
        if (resuming) {
            first_step = state->steps_done + 1;
            consecutive = state->consecutive_hits;
            stopped = state->stopped;
            stop_step = stopped ? state->stop_step : opts.max_steps;
            out.signals = state->signal_history;
            if (!import_state_vectors(state->x0.data(), state->latent.data()))
                return false;
            out.timing_ms["encode"] = 0.0;
        } else {
            // the only per-run input; normalization is the graph's first op
            // (GGUF mean/std), so no host-side intermediate buffer is needed
            ggml_backend_tensor_set(in_images, imgs, 0,
                                    (size_t)S * 3 * H * W * sizeof(float));
            if (!be.compute(graph_enc, "loopmap encode")) {
                if (aicore_cancel_requested())
                    log_info("LoopMap cancelled at encode");
                return false;
            }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            dump_flush("encode", DUMP_ENC);
#endif
            const auto t1 = now();
            out.timing_ms["encode"] = ms_between(t0, t1);
        }

        const int max_steps = opts.max_steps;
        std::vector<int> decode = opts.decode_steps;
        std::sort(decode.begin(), decode.end());
        decode.erase(std::unique(decode.begin(), decode.end()), decode.end());

        double refine_ms = 0.0, decode_ms = 0.0;
        const bool decode_all = loopmap_decode_all_passes(decode, max_steps);

        for (int step = first_step; step <= max_steps; step++) {
            if (aicore_cancel_requested()) {
                log_info("LoopMap cancelled at pass %d", step);
                return false;
            }
            executed = step;
            const auto tp0 = now();
            const float g_fuse = step == 1 ? 0.0f : 1.0f;
            const float g_x0 = 1.0f - g_fuse;
            ggml_backend_tensor_set(in_gate, &g_fuse, 0, sizeof(float));
            ggml_backend_tensor_set(in_gate_x0, &g_x0, 0, sizeof(float));
            const auto tr0 = now();
            const bool abortable = be.is_metal() && graph_has_long_fa(graph_ref);
            if (abortable) set_metal_abort_callback(be.handle, true);
            const bool refined = be.compute(graph_ref, "loopmap refine");
            if (abortable) set_metal_abort_callback(be.handle, false);
            if (!refined) {
                if (aicore_cancel_requested())
                    log_info("LoopMap cancelled at pass %d", step);
                return false;
            }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
            // pass 1 is the no-fusion branch and pass 2 the fusion branch:
            // those two cover every refine code path, so they are the only
            // passes dumped (the queue is emptied after each flush anyway)
            if (step <= 2) {
                dump_flush(step == 1 ? "refine1" : "refine2", DUMP_REF);
            }
#endif
            refine_ms += ms_between(tr0, now());
            if (aicore_cancel_requested()) {
                log_info("LoopMap cancelled at pass %d", step);
                return false;
            }

            // ONE host read per pass — the same deliberate device-to-host sync
            // the python loop performs to decide whether to decode and exit.
            bool is_endpoint = false;
            float cb_signal = -1.0f;
            const bool has_signal = step >= 2 && !stopped;
            if (has_signal) {
                float signal = 0.0f;
                ggml_backend_tensor_get(out_signal, &signal, 0, sizeof(float));
                cb_signal = signal;
                out.signals.push_back(signal);
                consecutive = signal < opts.cutoff ? consecutive + 1 : 0;
                if (consecutive >= opts.patience) {
                    stopped = true;
                    stop_step = step;
                    is_endpoint = true;
                }
            }
            if (!stopped && step == max_steps) {
                stop_step = step;
                is_endpoint = true;
            }
            if (is_endpoint ||
                std::binary_search(decode.begin(), decode.end(), step) ||
                (resuming && step == max_steps)) {
                if (aicore_cancel_requested()) return false;
                const auto td0 = now();
                if (!decode_pass(step, out)) return false;
                decode_ms += ms_between(td0, now());
            }
            const double pass_ms = ms_between(tp0, now());
            out.pass_timing_steps.push_back(step);
            out.pass_ms.push_back(pass_ms);
            emit_loop_progress(step, cb_signal, has_signal, is_endpoint,
                               pass_ms, ms_between(t0, now()));
            if (!resuming && stopped &&
                (decode_all || decode.empty() || step >= decode.back()))
                break;
        }

        out.executed_steps = executed;
        out.stop_step = stop_step;
        out.stopped = stopped;
        out.out_h = H;  // the pixel-shuffle head returns the input resolution
        out.out_w = W;
        out.timing_ms["refine_total"] = refine_ms;
        out.timing_ms["decode_total"] = decode_ms;
        out.timing_ms["inference_total"] = ms_between(t0, now());
        return finish_state(state, executed, stop_step, stopped, consecutive,
                            out);
    }

    bool run_state(const float* imgs,
                   LoopMapState* state,
                   LoopMapOutputs& out) {
        const bool resuming = state && state->steps_done > 0;
        if (state) {
            if (resuming) {
                if (imgs) {
                    log_error("pass either frames or a loop state, not both");
                    return false;
                }
                const int gv = global_views();
                if (state->n_views != gv || state->height != H ||
                    state->width != W) {
                    log_error(
                            "loop state geometry %dx%dx%d does not match "
                            "runtime %dx%dx%d",
                            state->n_views, state->height, state->width, gv, H,
                            W);
                    return false;
                }
                if (state->embed_dim != C ||
                    state->patch_size != m->meta.patch_size) {
                    log_error(
                            "loop state model shape does not match this "
                            "checkpoint");
                    return false;
                }
                const int ranks =
                        sp_size > 1 ? sp_size : opts.sequence_parallel;
                if (state->backend != be.name ||
                    !state_schedule_matches(*state) ||
                    state->parallel_ranks != ranks) {
                    log_error("a resumed loop keeps its inference settings");
                    return false;
                }
                if (state->cutoff != opts.cutoff ||
                    state->patience != opts.patience) {
                    log_error("a resumed loop keeps its stopping rule");
                    return false;
                }
                if (opts.max_steps <= state->steps_done) {
                    log_error(
                            "max_steps (%d) must exceed the passes already "
                            "run (%d)",
                            opts.max_steps, state->steps_done);
                    return false;
                }
                const size_t n = (size_t)C * (size_t)Nagg * (size_t)gv;
                if (state->x0.size() != n || state->latent.size() != n) {
                    log_error("loop state tensors have the wrong size");
                    return false;
                }
            } else if (!imgs) {
                log_error("a fresh loop needs frames");
                return false;
            }
        } else if (!imgs) {
            log_error("run: NULL frames and no loop state");
            return false;
        }
        // decode_steps are absolute passes; a continuation only accepts
        // entries in [steps_done + 1, max_steps] (validated_decode_steps).
        const int first_step = resuming ? state->steps_done + 1 : 1;
        for (int s : opts.decode_steps) {
            if (s < first_step || s > opts.max_steps) {
                log_error("decode_steps entry %d outside [%d, max_steps=%d]", s,
                          first_step, opts.max_steps);
                return false;
            }
        }
        fill_weight_stats(out);
        if (sp_size > 1) return run_sp(imgs, state, resuming, out);
        if (uses_chunked_schedule()) return run_me(imgs, state, resuming, out);
        return run_plain(imgs, state, resuming, out);
    }

    bool run(const float* imgs, LoopMapOutputs& out) {
        fill_weight_stats(out);
        return run_state(imgs, nullptr, out);
    }

    void set_max_steps(int max_steps) { opts.max_steps = max_steps; }
    void set_decode_steps(const std::vector<int>& steps) {
        opts.decode_steps = steps;
    }
    void set_loop_progress_callback(LoopProgressCallback cb,
                                    void* user_data) override {
        loop_progress_cb = cb;
        loop_progress_user = user_data;
    }
    void emit_loop_progress(int step,
                            float signal,
                            bool has_signal,
                            bool endpoint,
                            double pass_ms,
                            double elapsed_ms) {
        if (!loop_progress_cb) return;
        loop_progress_cb(loop_progress_user, step, opts.max_steps,
                         has_signal ? (double)signal : -1.0, endpoint ? 1 : 0,
                         pass_ms, elapsed_ms);
    }

    // DECODE on the taps of the pass just refined, plus the host-side camera
    // and point decode (mirrors loopmap.inference.decode_cameras_and_points).
    bool decode_pass(int step, LoopMapOutputs& out) {
        if (aicore_cancel_requested()) return false;
        if (!be.compute(graph_dec, "loopmap decode")) return false;
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
        dump_flush(("decode" + std::to_string(step)).c_str(), DUMP_DEC);
#endif
        LoopMapPass pass;
        // pose {9, S} -> torch (S, 9)
        pass.pose_enc.resize((size_t)9 * S);
        ggml_backend_tensor_get(out_pose, pass.pose_enc.data(), 0,
                                (size_t)9 * S * sizeof(float));
        // depth {W, H, 1, S} -> torch (S, H, W)
        std::vector<float> tmp((size_t)W * H * S);
        ggml_backend_tensor_get(out_depth, tmp.data(), 0,
                                tmp.size() * sizeof(float));
        pass.depth.resize((size_t)S * H * W);
        for (int s = 0; s < S; s++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    pass.depth[((size_t)s * H + h) * W + w] =
                            tmp[(size_t)w + (size_t)W * h + (size_t)W * H * s];
                }
            }
        }
        if (!decode_cameras_and_points(pass.pose_enc, S, H, W, pass.depth,
                                       pass.camera_to_world, pass.intrinsics,
                                       pass.points)) {
            log_error("camera decode failed at pass %d", step);
            return false;
        }
        out.passes[step] = std::move(pass);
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
        nh_bb = model.meta.bb_num_heads;
        nh_agg = model.meta.num_heads;
        nh_cam = model.meta.cam_num_heads;
        dh_bb = C / nh_bb;
        dh_agg = C / nh_agg;
        dh_cam = (2 * C) / nh_cam;
        if (nh_bb <= 0 || nh_agg <= 0 || nh_cam <= 0 || C % nh_bb ||
            C % nh_agg || (2 * C) % nh_cam) {
            log_error("invalid head counts (bb=%d agg=%d cam=%d, C=%d)", nh_bb,
                      nh_agg, nh_cam, C);
            return false;
        }
        const int ps = model.meta.patch_size;
        if (height < ps || width < ps) {
            log_error("H and W must be at least the patch size %d, got %dx%d",
                      ps, height, width);
            return false;
        }
        // Non-multiple sizes are fine for the patch conv (it truncates), but
        // the dense head decodes at the input size and LoopMap requires
        // multiples of the patch size: fail loudly instead of silently
        // producing a depth map at a different resolution than the images.
        if (height % ps || width % ps) {
            log_error(
                    "H and W must be multiples of the patch size %d, got "
                    "%dx%d",
                    ps, height, width);
            return false;
        }
        Hp = height / ps;
        Wp = width / ps;
        P = Hp * Wp;
        Ncr = 1 + model.meta.num_register_tokens;
        Nbb = kPrefixBB + P;
        Nagg = Ncr + P;
        if (opts.max_steps < 1 || opts.patience < 1 ||
            !std::isfinite(opts.cutoff) || opts.cutoff < 0.0f) {
            log_error(
                    "invalid stopping rule (max_steps=%d patience=%d "
                    "cutoff=%g)",
                    opts.max_steps, opts.patience, (double)opts.cutoff);
            return false;
        }
        if (opts.accelerated) {
            if (!std::isfinite(opts.sparse_budget) ||
                opts.sparse_budget <= 0.0f || opts.sparse_budget > 1.0f) {
                log_error(
                        "accelerate.budget must be a finite float in (0, 1], "
                        "got %g",
                        (double)opts.sparse_budget);
                return false;
            }
            if (opts.dense_token_threshold < 0) {
                log_error(
                        "accelerate.dense_token_threshold must be >= 0, "
                        "got %d",
                        opts.dense_token_threshold);
                return false;
            }
            if (opts.min_sampled_keys < 2) {
                log_error("accelerate.min_sampled_keys must be >= 2, got %d",
                          opts.min_sampled_keys);
                return false;
            }
        }
        if ((uses_chunked_schedule() || opts.sequence_parallel > 1) &&
            opts.chunk_tokens <= 0) {
            // Upstream unchunked_memory_for_tokens: one tile covering every
            // local token, at least MIN_CHUNK_TOKENS (8192).
            const long long tokens = (long long)Nagg * (long long)S;
            opts.chunk_tokens = (int)std::min<long long>(
                    std::max<long long>(8192, tokens), 1000000000LL);
        }
        for (int s : opts.decode_steps) {
            if (s < 1 || s > opts.max_steps) {
                log_error("decode_steps entry %d outside [1, max_steps=%d]", s,
                          opts.max_steps);
                return false;
            }
        }
        // ---- sequence-parallel: this instance becomes rank 0 and builds the
        // other ranks. Each rank owns a contiguous slice of the views (the
        // upstream split_views: earlier ranks take the remainder), its own
        // backend + weights and its own graph inventory; the schedule rides
        // on the chunked one because upstream forces memory-efficient
        // inference when sequence-parallel is enabled. ----
        if (opts.sequence_parallel > 1 && sp_rank < 0) {
            const int P = opts.sequence_parallel;
            if (S < P) {
                // ParallelLoopMapper falls back to rank 0 when there are
                // fewer views than ranks instead of splitting an empty rank.
                log_info(
                        "sequence-parallel: %d rank(s) requested but only %d "
                        "view(s); running on rank 0 only",
                        P, S);
                opts.sequence_parallel = 1;
            } else {
                const int global_view_count = S;
                sp_size = P;
                sp_global = global_view_count;
                sp_counts.assign((size_t)P, 0);
                const int base = global_view_count / P;
                const int rem = global_view_count % P;
                for (int r = 0; r < P; ++r)
                    sp_counts[(size_t)r] = base + (r < rem ? 1 : 0);
                sp_rank = 0;
                sp_offset = 0;
                S = sp_counts[0];
                opts.memory_efficient = true;
                sp_peers.assign((size_t)P, nullptr);
                sp_peers[0] = this;
                sp_owned.resize((size_t)P);
                const std::string root_dev = ggml_common::to_lower(
                        be.is_cpu() ? std::string("cpu") : be.name);
                const int peer_threads = opts.sequence_threads > 0
                                                 ? opts.sequence_threads
                                                 : be.n_threads;
                int off = sp_counts[0];
                for (int r = 1; r < P; ++r) {
                    RuntimeOptions ro = opts;
                    ro.sequence_parallel = 1;  // a rank never builds ranks
                    std::string peer_dev;
                    if (r < (int)opts.sequence_devices.size() &&
                        !opts.sequence_devices[(size_t)r].empty()) {
                        peer_dev = opts.sequence_devices[(size_t)r];
                    } else if (root_dev == "cpu") {
                        peer_dev = "cpu";
                    } else {
                        const std::string family =
                                root_dev.substr(0, root_dev.find(':'));
                        peer_dev = family == "metal"
                                           ? std::string("metal")
                                           : family + ":" + std::to_string(r);
                    }
                    std::string backend_error;
                    Backend peer_backend = init_backend(peer_dev, peer_threads,
                                                        &backend_error);
                    if (!peer_backend.valid()) {
                        log_error(
                                "sequence-parallel rank %d: backend '%s' "
                                "unavailable%s%s",
                                r, peer_dev.c_str(),
                                backend_error.empty() ? "" : ": ",
                                backend_error.c_str());
                        if (io_error.empty())
                            io_error = "sequence-parallel rank " +
                                       std::to_string(r) +
                                       " backend unavailable";
                        return false;
                    }
                    std::unique_ptr<LoopMapImpl> p(new LoopMapImpl());
                    p->sp_rank = r;
                    p->sp_size = P;
                    p->sp_global = sp_global;
                    p->sp_counts = sp_counts;
                    p->sp_offset = off;
                    off += sp_counts[(size_t)r];
                    auto peer_lock = peer_backend.lease.lock();
                    if (!p->init(*m, std::move(peer_backend),
                                 sp_counts[(size_t)r], height, width, ro)) {
                        log_error(
                                "sequence-parallel rank %d (%s) failed to "
                                "build",
                                r, peer_dev.c_str());
                        if (p->failed_out_of_memory()) oom = true;
                        if (io_error.empty())
                            io_error = p->init_error_text().empty()
                                               ? "sequence-parallel rank " +
                                                         std::to_string(r) +
                                                         " init failed"
                                               : p->init_error_text();
                        return false;
                    }
                    sp_owned[(size_t)r] = std::move(p);
                    sp_peers[(size_t)r] = sp_owned[(size_t)r].get();
                }
                for (int r = 0; r < P; ++r)
                    sp_peers[(size_t)r]->sp_peers = sp_peers;
                log_info(
                        "sequence-parallel: %d ranks over %d views (root %s, "
                        "rank 0 views %d)",
                        P, sp_global, be.name.c_str(), S);
            }
        }
        const auto build_t0 = std::chrono::steady_clock::now();
        if (weights_from) {
            wt = weights_from->wt;
            w8_scale_wt = weights_from->w8_scale_wt;
            weights_buffer_bytes_ = weights_from->weights_buffer_bytes_;
            w8a16_resident_bytes_ = weights_from->w8a16_resident_bytes_;
            w8a16_f16_bytes_ = weights_from->w8a16_f16_bytes_;
        } else if (!stage_weights()) {
            log_error("loopmap: weight staging failed");
            return false;
        }
        log_info("loopmap: weights staged, building graphs");
        if (!build_graphs()) {
            log_error("builder init failed");
            if (io_error.empty()) io_error = "builder init failed";
            return false;
        }
        build_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - build_t0)
                           .count();
        if (!opts.dot_path.empty() && graph_enc) {
            ggml_graph_dump_dot(graph_enc, nullptr,
                                (opts.dot_path + ".encode").c_str());
            ggml_graph_dump_dot(graph_ref, nullptr,
                                (opts.dot_path + ".refine").c_str());
            ggml_graph_dump_dot(graph_dec, nullptr,
                                (opts.dot_path + ".decode").c_str());
        }
        return true;
    }

    // ---------- IGraphBuilder extension: LoopMap outputs and loop state
    // ----------
    void fill_vggt_outputs(const LoopMapOutputs& o, VGGTOutputs& out) const {
        out.out_h = o.out_h;
        out.out_w = o.out_w;
        out.loop_stop_step = o.stop_step;
        out.loop_stopped = o.stopped;
        out.loop_executed_steps = o.executed_steps;
        out.loop_signals = o.signals;
        out.loop_timing_steps = o.pass_timing_steps;
        out.loop_pass_ms = o.pass_ms;
        out.loop_max_steps = opts.max_steps;
        out.loop_cutoff = opts.cutoff;
        out.loop_patience = opts.patience;
        out.loop_weights_buffer_bytes = o.weights_buffer_bytes;
        out.loop_w8a16_resident_bytes = o.w8a16_resident_bytes;
        out.loop_w8a16_f16_bytes = o.w8a16_f16_bytes;
        out.loop_device_free_bytes = o.device_free_bytes;
        out.loop_device_total_bytes = o.device_total_bytes;
        out.timing_ms = o.timing_ms;
        out.loop_passes.clear();
        out.loop_passes.reserve(o.passes.size());
        const int gv = global_views();
        for (const auto& [step, pass] : o.passes) {
            LoopMapPassOutput p;
            p.step = step;
            p.pose_enc = pass.pose_enc;
            p.camera_to_world = pass.camera_to_world;
            p.depth = pass.depth;
            p.points = pass.points;
            p.intrinsics_px.resize((size_t)gv * 4);
            for (int s = 0; s < gv; ++s) {
                const float* K = pass.intrinsics.data() + (size_t)s * 9;
                float* d = p.intrinsics_px.data() + (size_t)s * 4;
                d[0] = K[0];
                d[1] = K[4];
                d[2] = K[2];
                d[3] = K[5];
            }
            out.loop_passes.push_back(std::move(p));
        }
        const LoopMapPass* prim = o.primary();
        if (!prim && !o.passes.empty()) prim = &o.passes.rbegin()->second;
        if (!prim) return;
        out.pose_enc = prim->pose_enc;
        out.camera_poses = prim->camera_to_world;
        out.depth = prim->depth;
        out.world_points = prim->points;
        out.pixel_intrinsics.assign((size_t)gv * 4, 0.0f);
        out.intrinsics.assign((size_t)gv * 9, 0.0f);
        for (int s = 0; s < gv; ++s) {
            const float* K = prim->intrinsics.data() + (size_t)s * 9;
            float* d = out.pixel_intrinsics.data() + (size_t)s * 4;
            d[0] = K[0];
            d[1] = K[4];
            d[2] = K[2];
            d[3] = K[5];
            float* n = out.intrinsics.data() + (size_t)s * 9;
            n[0] = K[0] / (float)W;
            n[4] = K[4] / (float)H;
            n[2] = K[2] / (float)W;
            n[5] = K[5] / (float)H;
            n[8] = 1.0f;
        }
    }

    bool run(const float* imgs, VGGTOutputs& out) override {
        LoopMapOutputs o;
        if (!run_state(imgs, nullptr, o)) return false;
        fill_vggt_outputs(o, out);
        return true;
    }

    bool loop_supported() const override { return true; }

    bool run_loop_state(const float* imgs,
                        LoopMapState* state,
                        VGGTOutputs& out) override {
        LoopMapOutputs o;
        if (!run_state(imgs, state, o)) return false;
        fill_vggt_outputs(o, out);
        return true;
    }

    void set_loop_max_steps(int max_steps) override {
        set_max_steps(max_steps);
    }
    void set_loop_decode_steps(const std::vector<int>& steps) override {
        set_decode_steps(steps);
    }

    bool failed_out_of_memory() const override { return oom; }
    const std::string& init_error_text() const override { return io_error; }

    virtual ~LoopMapImpl() {
        for (auto& g : me) {
            if (g.ctx) ggml_free(g.ctx);
        }
        if (galloc_me) ggml_gallocr_free(galloc_me);
        if (me_sbuf) ggml_backend_buffer_free(me_sbuf);
        if (me_sctx) ggml_free(me_sctx);
        if (galloc_enc) ggml_gallocr_free(galloc_enc);
        if (galloc_ref) ggml_gallocr_free(galloc_ref);
        if (galloc_dec) ggml_gallocr_free(galloc_dec);
        if (ibuf_enc) ggml_backend_buffer_free(ibuf_enc);
        if (ibuf_ref) ggml_backend_buffer_free(ibuf_ref);
        if (ibuf_dec) ggml_backend_buffer_free(ibuf_dec);
        if (sbuf) ggml_backend_buffer_free(sbuf);
        if (ictx_enc) ggml_free(ictx_enc);
        if (ictx_ref) ggml_free(ictx_ref);
        if (ictx_dec) ggml_free(ictx_dec);
        if (sctx) ggml_free(sctx);
        if (gctx_enc) ggml_free(gctx_enc);
        if (gctx_ref) ggml_free(gctx_ref);
        if (gctx_dec) ggml_free(gctx_dec);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
    }
};

static RegisterBuilder g_reg_loopmap("loopmap", [] {
    return std::unique_ptr<IGraphBuilder>(new LoopMapImpl());
});

// ---- loop-state file serialization (little-endian binary, version 2) ----
// v2 adds the accelerated / W8A16 schedule settings and the accelerated
// sparse-attention session(s); v1 files remain readable.
namespace {

constexpr char kLoopStateMagicV1[8] = {'L', 'M', 'A', 'P', 'S', 'T', '0', '1'};
constexpr char kLoopStateMagicV2[8] = {'L', 'M', 'A', 'P', 'S', 'T', '0', '2'};

bool w_bytes(FILE* f, const void* p, size_t n) {
    return n == 0 || fwrite(p, 1, n, f) == n;
}
bool r_bytes(FILE* f, void* p, size_t n) {
    return n == 0 || fread(p, 1, n, f) == n;
}
bool w_i32(FILE* f, int32_t v) { return w_bytes(f, &v, sizeof(v)); }
bool r_i32(FILE* f, int32_t& v) { return r_bytes(f, &v, sizeof(v)); }
bool w_u32(FILE* f, uint32_t v) { return w_bytes(f, &v, sizeof(v)); }
bool r_u32(FILE* f, uint32_t& v) { return r_bytes(f, &v, sizeof(v)); }
bool w_u64(FILE* f, uint64_t v) { return w_bytes(f, &v, sizeof(v)); }
bool r_u64(FILE* f, uint64_t& v) { return r_bytes(f, &v, sizeof(v)); }
bool w_f32(FILE* f, float v) { return w_bytes(f, &v, sizeof(v)); }
bool r_f32(FILE* f, float& v) { return r_bytes(f, &v, sizeof(v)); }
bool w_str(FILE* f, const std::string& s) {
    return w_u32(f, (uint32_t)s.size()) && w_bytes(f, s.data(), s.size());
}
bool r_str(FILE* f, std::string& s, uint32_t max_len = 1024) {
    uint32_t n = 0;
    if (!r_u32(f, n) || n > max_len) return false;
    s.resize(n);
    return r_bytes(f, s.data(), s.size());
}

}  // namespace

bool save_loopmap_state(const LoopMapState& state, const std::string& path) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        log_error("cannot write loop state %s", path.c_str());
        return false;
    }
    bool ok = w_bytes(f, kLoopStateMagicV2, sizeof(kLoopStateMagicV2)) &&
              w_u32(f, 2u) && w_i32(f, state.n_views) &&
              w_i32(f, state.height) && w_i32(f, state.width) &&
              w_i32(f, state.steps_done) && w_i32(f, state.stop_step) &&
              w_i32(f, state.stopped ? 1 : 0) &&
              w_i32(f, state.consecutive_hits) && w_f32(f, state.cutoff) &&
              w_i32(f, state.patience) && w_i32(f, state.embed_dim) &&
              w_i32(f, state.patch_size) &&
              w_i32(f, state.f32_accuracy ? 1 : 0) &&
              w_i32(f, state.memory_efficient ? 1 : 0) &&
              w_i32(f, state.parallel_ranks) && w_i32(f, state.chunk_tokens) &&
              w_i32(f, state.host_offload_above_patches) &&
              w_i32(f, state.retained_outputs) &&
              w_i32(f, state.accelerated ? 1 : 0) &&
              w_i32(f, state.accelerate_seed) &&
              w_i32(f, state.dense_token_threshold) &&
              w_i32(f, state.min_sampled_keys) &&
              w_i32(f, state.warm_start_kmeans ? 1 : 0) &&
              w_i32(f, state.quantize_weights ? 1 : 0) &&
              w_f32(f, state.sparse_budget) &&
              w_str(f, state.accelerate_preset) &&
              w_str(f, state.memory_preset) && w_str(f, state.backend) &&
              w_u64(f, state.signal_history.size()) &&
              w_u64(f, state.x0.size()) && w_u64(f, state.latent.size()) &&
              w_bytes(f, state.signal_history.data(),
                      state.signal_history.size() * sizeof(float)) &&
              w_bytes(f, state.x0.data(), state.x0.size() * sizeof(float)) &&
              w_bytes(f, state.latent.data(),
                      state.latent.size() * sizeof(float));
    if (ok) {
        ok = w_u32(f, (uint32_t)state.sparse_sessions.size());
        for (const auto& sess : state.sparse_sessions) {
            if (!ok) break;
            ok = w_i32(f, sess.step) &&
                 w_u32(f, (uint32_t)sess.centroids.size());
            for (const auto& c : sess.centroids) {
                if (!ok) break;
                ok = w_u64(f, c.size()) &&
                     w_bytes(f, c.data(), c.size() * sizeof(float));
            }
        }
    }
    if (fclose(f) != 0) ok = false;
    if (!ok) log_error("short write on loop state %s", path.c_str());
    return ok;
}

bool load_loopmap_state(const std::string& path, LoopMapState& state) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        log_error("cannot open loop state %s", path.c_str());
        return false;
    }
    long fsize = -1;
    if (fseek(f, 0, SEEK_END) == 0) {
        fsize = ftell(f);
        rewind(f);
    }
    char magic[8];
    uint32_t version = 0;
    int32_t iv[16] = {0};
    float cutoff = 0.2f;
    uint64_t counts[3] = {0, 0, 0};
    bool ok = r_bytes(f, magic, sizeof(magic));
    const bool is_v2 = ok && memcmp(magic, kLoopStateMagicV2, 8) == 0;
    const bool is_v1 = ok && memcmp(magic, kLoopStateMagicV1, 8) == 0;
    ok = ok && (is_v1 || is_v2);
    if (!ok) {
        fclose(f);
        log_error("invalid loop state file %s", path.c_str());
        return false;
    }
    ok = r_u32(f, version) && version == (is_v2 ? 2u : 1u) && r_i32(f, iv[0]) &&
         r_i32(f, iv[1]) && r_i32(f, iv[2]) && r_i32(f, iv[3]) &&
         r_i32(f, iv[4]) && r_i32(f, iv[5]) && r_i32(f, iv[6]) &&
         r_f32(f, cutoff) && r_i32(f, iv[7]) && r_i32(f, iv[8]) &&
         r_i32(f, iv[9]) && r_i32(f, iv[10]) && r_i32(f, iv[11]) &&
         r_i32(f, iv[12]) && r_i32(f, iv[13]) && r_i32(f, iv[14]) &&
         r_i32(f, iv[15]);
    // v2 extras
    bool accelerated = false, warm_start = true, quantize = false;
    int32_t accel_seed = 31, dense_thr = 53248, min_keys = 2560;
    float budget = 0.01f;
    std::string accel_preset = "off", mem_preset = "off";
    if (ok && is_v2) {
        int32_t a = 0, ws = 1, q = 0;
        ok = r_i32(f, a) && r_i32(f, accel_seed) && r_i32(f, dense_thr) &&
             r_i32(f, min_keys) && r_i32(f, ws) && r_i32(f, q);
        if (ok) {
            accelerated = a != 0;
            warm_start = ws != 0;
            quantize = q != 0;
        }
        if (ok) ok = r_f32(f, budget);
        if (ok) ok = r_str(f, accel_preset) && r_str(f, mem_preset);
    }
    std::string backend;
    if (ok) ok = r_str(f, backend, 1024);
    if (ok) {
        ok = r_u64(f, counts[0]) && r_u64(f, counts[1]) && r_u64(f, counts[2]);
    }
    const uint64_t total = counts[0] + counts[1] + counts[2];
    if (ok && (counts[0] > (1ull << 32) || counts[1] > (1ull << 32) ||
               counts[2] > (1ull << 32) || total > (1ull << 33) ||
               (fsize >= 0 && total * sizeof(float) > (uint64_t)fsize))) {
        ok = false;
    }
    if (ok) {
        state = LoopMapState();
        state.n_views = iv[0];
        state.height = iv[1];
        state.width = iv[2];
        state.steps_done = iv[3];
        state.stop_step = iv[4];
        state.stopped = iv[5] != 0;
        state.consecutive_hits = iv[6];
        state.cutoff = cutoff;
        state.patience = iv[7];
        state.embed_dim = iv[8];
        state.patch_size = iv[9];
        state.f32_accuracy = iv[10] != 0;
        state.memory_efficient = iv[11] != 0;
        state.parallel_ranks = iv[12];
        state.chunk_tokens = iv[13];
        state.host_offload_above_patches = iv[14];
        state.retained_outputs = iv[15];
        state.accelerated = accelerated;
        state.accelerate_seed = accel_seed;
        state.dense_token_threshold = dense_thr;
        state.min_sampled_keys = min_keys;
        state.warm_start_kmeans = warm_start;
        state.quantize_weights = quantize;
        state.sparse_budget = budget;
        state.accelerate_preset = accel_preset;
        state.memory_preset = mem_preset;
        state.backend = std::move(backend);
        state.signal_history.resize((size_t)counts[0]);
        state.x0.resize((size_t)counts[1]);
        state.latent.resize((size_t)counts[2]);
        ok = r_bytes(f, state.signal_history.data(),
                     state.signal_history.size() * sizeof(float)) &&
             r_bytes(f, state.x0.data(), state.x0.size() * sizeof(float)) &&
             r_bytes(f, state.latent.data(),
                     state.latent.size() * sizeof(float));
        if (ok && is_v2) {
            uint32_t n_sessions = 0;
            ok = r_u32(f, n_sessions) && n_sessions <= 4096;
            for (uint32_t s = 0; ok && s < n_sessions; s++) {
                LoopMapSparseSessionState sess;
                int32_t step = 0;
                uint32_t n_layers = 0;
                ok = r_i32(f, step) && r_u32(f, n_layers) && n_layers <= 4096;
                sess.step = step;
                sess.centroids.resize(n_layers);
                for (uint32_t l = 0; ok && l < n_layers; l++) {
                    uint64_t cnt = 0;
                    ok = r_u64(f, cnt) && cnt <= (1ull << 28);
                    if (ok) {
                        sess.centroids[l].resize((size_t)cnt);
                        ok = r_bytes(f, sess.centroids[l].data(),
                                     (size_t)cnt * sizeof(float));
                    }
                }
                if (ok) state.sparse_sessions.push_back(std::move(sess));
            }
        }
        if (ok && (state.n_views < 1 || state.height < 1 || state.width < 1 ||
                   state.steps_done < 0 || state.consecutive_hits < 0 ||
                   state.patience < 1 || !std::isfinite(state.cutoff) ||
                   state.cutoff < 0.0f || state.embed_dim < 1 ||
                   state.patch_size < 1 || state.parallel_ranks < 1 ||
                   state.x0.size() != state.latent.size())) {
            ok = false;
        }
    }
    fclose(f);
    if (!ok) log_error("invalid loop state file %s", path.c_str());
    return ok;
}

}  // namespace multi_view_recon
