// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/gaussian/model.h"

#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "common/ggml_backend_utils.hpp"
#include "tasks/gaussian/common.hpp"

// Parallel-for over [0,n): splits into contiguous chunks, one per hardware
// thread, and joins. body(begin,end) must own disjoint output ranges (the
// post-processing loops below write one output row per index -> race-free).
template <class F>
static void parallel_for(int64_t n, F &&body) {
    if (n <= 0) return;
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    nt = (unsigned)std::min<int64_t>(nt, n);
    if (nt <= 1) {
        body(int64_t{0}, n);
        return;
    }
    const int64_t chunk = (n + nt - 1) / nt;
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int64_t a = 0; a < n; a += chunk)
        ths.emplace_back(
                [&body, a, b = std::min(n, a + chunk)] { body(a, b); });
    for (auto &t : ths) t.join();
}

namespace aicore {
namespace gaussian {

bool model::load(const std::string &gguf_path,
                 const std::string &device,
                 int n_threads) {
    release();

    if (!file.open(gguf_path, /*with_data =*/true)) {
        error = file.error;
        return false;
    }
    if (!be.init(device, n_threads)) {
        error = be.error;
        return false;
    }
    const auto backend_lock = be.lock();
    if (!map_tensors() || !realize_weights()) {
        return false;
    }
    return true;
}

void model::release() {
    // Drop tensor pointers before freeing backing storage (matches depth
    // ModelLoader).
    patch_embed = pos_embed = view_ref = view_src = nullptr;
    output_norm = unpatch_w = unpatch_b = nullptr;
    layers.clear();

    if (weights_buf) {
        ggml_backend_buffer_free(weights_buf);
        weights_buf = nullptr;
    }
    if (device_ctx) {
        ggml_free(device_ctx);
        device_ctx = nullptr;
    }
    be.release();
    file.close();
    error.clear();
}

bool model::map_tensors() {
    auto t = [&](const std::string &name) {
        return file.require(name.c_str());
    };

    patch_embed = t("patch_embed.weight");
    pos_embed = t("pos_embed");
    view_ref = t("view_embed.ref");
    view_src = t("view_embed.src");
    output_norm = t("output_norm.weight");
    unpatch_w = t("unpatch.weight");
    unpatch_b = t("unpatch.bias");

    layers.resize(file.hp.n_layer);
    for (int i = 0; i < file.hp.n_layer; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        layer_weights &l = layers[i];
        l.attn_norm = t(p + "attn_norm.weight");
        l.wq = t(p + "attn_q.weight");
        l.wk = t(p + "attn_k.weight");
        l.wv = t(p + "attn_v.weight");
        l.wo = t(p + "attn_out.weight");
        l.ffn_norm = t(p + "ffn_norm.weight");
        l.ffn_up = t(p + "ffn_up.weight");
        l.ffn_down = t(p + "ffn_down.weight");
    }
    if (!file.error.empty()) {
        error = file.error;
        return false;
    }
    return true;
}

bool model::realize_weights() {
    if (be.is_cpu()) {
        // Zero-copy: the GGUF loaded with no_alloc=false, so all tensor data
        // lives in one contiguous ctx buffer. Wrap it as a CPU backend buffer
        // so graphs can reference loader tensors directly as leaves.
        void *base = ggml_get_mem_buffer(file.ctx);
        size_t size = ggml_get_mem_size(file.ctx);
        weights_buf = ggml_backend_cpu_buffer_from_ptr(base, size);
        if (!weights_buf) {
            error = "cpu weight buffer wrap failed";
            return false;
        }
        for (ggml_tensor *t = ggml_get_first_tensor(file.ctx); t;
             t = ggml_get_next_tensor(file.ctx, t)) {
            t->buffer = weights_buf;
        }
        return true;
    }

    // Device path: mirror weights into a no_alloc ctx, allocate on the backend,
    // upload, and repoint the weight pointers at the device tensors.
    size_t n_tensors = 0;
    for (ggml_tensor *t = ggml_get_first_tensor(file.ctx); t;
         t = ggml_get_next_tensor(file.ctx, t)) {
        n_tensors++;
    }
    ggml_init_params dp = {ggml_tensor_overhead() * (n_tensors + 8), nullptr,
                           /*no_alloc =*/true};
    device_ctx = ggml_init(dp);
    if (!device_ctx) {
        error = "device ctx init failed";
        return false;
    }
    for (ggml_tensor *s = ggml_get_first_tensor(file.ctx); s;
         s = ggml_get_next_tensor(file.ctx, s)) {
        ggml_tensor *d =
                ggml_new_tensor(device_ctx, s->type, GGML_MAX_DIMS, s->ne);
        ggml_set_name(d, ggml_get_name(s));
    }
    weights_buf = ggml_backend_alloc_ctx_tensors(device_ctx, be.be);
    if (!weights_buf) {
        error = "device weight alloc failed (out of device memory?)";
        return false;
    }
    // WEIGHTS usage tag: without it the sched keeps every op on the CPU
    // secondary even when the CUDA/Vulkan backend is active.
    ggml_backend_buffer_set_usage(weights_buf,
                                  GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (ggml_tensor *s = ggml_get_first_tensor(file.ctx); s;
         s = ggml_get_next_tensor(file.ctx, s)) {
        ggml_tensor *d = ggml_get_tensor(device_ctx, ggml_get_name(s));
        ggml_backend_tensor_set(d, s->data, 0, ggml_nbytes(s));
    }
    auto remap = [&](ggml_tensor *&tref) {
        if (tref) tref = ggml_get_tensor(device_ctx, ggml_get_name(tref));
    };
    remap(patch_embed);
    remap(pos_embed);
    remap(view_ref);
    remap(view_src);
    remap(output_norm);
    remap(unpatch_w);
    remap(unpatch_b);
    for (auto &l : layers) {
        remap(l.attn_norm);
        remap(l.wq);
        remap(l.wk);
        remap(l.wv);
        remap(l.wo);
        remap(l.ffn_norm);
        remap(l.ffn_up);
        remap(l.ffn_down);
    }
    return true;
}

bool model::forward(const float *images,
                    int32_t n_views,
                    std::vector<float> &out,
                    const tap_sink &sink) {
    const auto backend_lock = be.lock();
    const hparams &h = file.hp;
    int64_t N = n_views;
    const int64_t D = h.n_embd;                       // 1024
    const int64_t P = h.patch_size;                   // 8
    const int64_t IMG = h.image_size;                 // 512
    const int64_t C = h.in_channels;                  // 3
    const int64_t G = IMG / P;                        // 64 patches per side
    const int64_t TPV = G * G;                        // 4096 tokens / view
    int64_t S = N * TPV;                              // global sequence length
    const int64_t nh = h.n_head;                      // 16
    const int64_t dh = h.head_dim;                    // 64
    const float scale = 1.0f / std::sqrt((float)dh);  // 1/8
    const float eps = h.ln_eps;

    // Keep the attention kernel's limit with shared backend capabilities.
    const int64_t kMaxFASeq =
            ggml_common::flash_attention_sequence_limit(be.be);
    std::vector<float> subsampled_buf;
    if (S > kMaxFASeq) {
        const int64_t limit_N = kMaxFASeq / TPV;
        if (N > limit_N) {
            const int64_t vf = C * IMG * IMG;
            subsampled_buf.resize((size_t)limit_N * vf);
            for (int64_t i = 0; i < limit_N; ++i) {
                int64_t src = i * N / limit_N;
                std::memcpy(subsampled_buf.data() + i * vf, images + src * vf,
                            vf * sizeof(float));
            }
            FS_WARN("Subsampled %lld -> %lld views "
                    "(GPU FA sequence limit)",
                    (long long)N, (long long)limit_N);
            images = subsampled_buf.data();
            N = limit_N;
            S = N * TPV;
        }
    }

    // The historical FREE_SPLATTER_PROFILE timing hook was development
    // scaffolding and is removed.

    const char *backend_name = ggml_backend_reg_name(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(be.be)));
    const std::string backend_id =
            ggml_common::registry_backend_id(backend_name);
    const bool bounded_f32_attention = backend_id == "cpu" ||
                                       backend_id == "cuda" ||
                                       backend_id == "vulkan";
    // The 2DGS rotation head amplifies long F32 reductions across 24 blocks.
    const bool stable_2dgs_reductions =
            h.use_2dgs && (backend_id == "cuda" || backend_id == "vulkan");
    constexpr int64_t query_chunk = 512;
    const size_t graph_nodes =
            (stable_2dgs_reductions ? 32768 : 8192) +
            (bounded_f32_attention
                     ? layers.size() * ((S + query_chunk - 1) / query_chunk) *
                               12
                     : 0);
    ggml_init_params gp = {
            ggml_tensor_overhead() * graph_nodes +
                    ggml_graph_overhead_custom(graph_nodes, false),
            nullptr,
            /*no_alloc =*/true,
    };
    ggml_context *ctx = ggml_init(gp);
    if (!ctx) {
        error = "graph ctx init failed";
        return false;
    }

    std::vector<ggml_tensor *> tap_list;
    auto tap = [&](ggml_tensor *t, const std::string &name) {
        ggml_set_name(t, name.c_str());
        if (sink) {
            ggml_set_output(t);
            if (t->view_src) ggml_set_output(t->view_src);
            tap_list.push_back(t);
        }
        return t;
    };
    auto layernorm = [&](ggml_tensor *x, ggml_tensor *w) {
        ggml_tensor *normalized = ggml_norm(ctx, x, eps);
        if (stable_2dgs_reductions && backend_id == "cuda")
            ggml_norm_set_hint(normalized, GGML_HINT_STRICT_F32);
        return ggml_mul(ctx, normalized, w);
    };
    auto linear = [&](ggml_tensor *w, ggml_tensor *x) {
        // Quantization belongs to the stored weights, not the activations.
        // The transformer amplifies Q8 activation rounding across its blocks;
        // dequantize weights and retain F32 operands on every backend.
        if (!stable_2dgs_reductions)
            return ggml_common::mul_mat(ctx, w, x, true);

        // Short dot products and a balanced sum bound accumulation error.
        // Cast before slicing: quantized tensor strides count whole blocks.
        if (w->type != GGML_TYPE_F32) w = ggml_cast(ctx, w, GGML_TYPE_F32);
        constexpr int64_t reduction_chunk = 128;
        std::vector<ggml_tensor *> partials;
        for (int64_t k = 0; k < w->ne[0]; k += reduction_chunk) {
            const int64_t count = std::min(reduction_chunk, w->ne[0] - k);
            ggml_tensor *wk =
                    ggml_cont(ctx, ggml_view_2d(ctx, w, count, w->ne[1],
                                                w->nb[1], k * w->nb[0]));
            ggml_tensor *xk = ggml_cont(
                    ctx,
                    ggml_view_4d(ctx, x, count, x->ne[1], x->ne[2], x->ne[3],
                                 x->nb[1], x->nb[2], x->nb[3], k * x->nb[0]));
            partials.push_back(ggml_common::mul_mat(ctx, wk, xk, true));
        }
        while (partials.size() > 1) {
            std::vector<ggml_tensor *> next;
            for (size_t i = 0; i < partials.size(); i += 2)
                next.push_back(
                        i + 1 < partials.size()
                                ? ggml_add(ctx, partials[i], partials[i + 1])
                                : partials[i]);
            partials.swap(next);
        }
        return partials.front();
    };

    // input image, view-major NCHW -> ne=[W,H,C,N] (w fastest), data set after
    // alloc
    ggml_tensor *img = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IMG, IMG, C, N);
    ggml_set_input(img);

    // --- Piece 1: patch tokenizer ---
    // im2col (F32, stride==kernel) -> [IC*KH*KW, OW, OH, N]; matmul with the
    // conv kernel reshaped to [IC*KH*KW, OC]; reshape to tokens [D, TPV, N].
    ggml_tensor *cols = ggml_im2col(ctx, patch_embed, img, P, P, 0, 0, 1, 1,
                                    true, GGML_TYPE_F32);
    ggml_tensor *wflat = ggml_reshape_2d(ctx, patch_embed, C * P * P, D);
    ggml_tensor *conv = linear(wflat, cols);  // [D, OW, OH, N]
    ggml_tensor *toks =
            ggml_reshape_3d(ctx, conv, D, TPV, N);  // [D, t=oh*G+ow, N]
    tap(ggml_reshape_2d(ctx, toks, D, S), "patch_embed");

    // + positional embedding (shared across views): pos_embed ne=[D,TPV]
    // broadcast over N
    toks = ggml_add(ctx, toks, pos_embed);
    tap(ggml_reshape_2d(ctx, toks, D, S), "tokens_pos");

    // + view embedding: ref to view 0, src to views 1..N-1. Build [D,1,N] bias.
    ggml_tensor *vbias = ggml_reshape_3d(ctx, view_ref, D, 1, 1);
    for (int64_t v = 1; v < N; v++) {
        vbias = ggml_concat(ctx, vbias, ggml_reshape_3d(ctx, view_src, D, 1, 1),
                            2);
    }
    toks = ggml_add(ctx, toks, vbias);  // broadcast over t
    ggml_tensor *x = tap(ggml_reshape_2d(ctx, toks, D, S), "tokens_in");

    // --- Piece 2: transformer blocks ---
    // All blocks run; the historical FREE_SPLATTER_MAX_BLOCKS cap was a
    // debug/parity iteration override and is removed.
    const size_t n_blocks = layers.size();
    for (size_t il = 0; il < n_blocks; il++) {
        const layer_weights &l = layers[il];
        const std::string L = "l" + std::to_string(il);

        ggml_tensor *an = tap(layernorm(x, l.attn_norm), L + ".attn_norm");
        ggml_tensor *q = tap(linear(l.wq, an), L + ".q");  // [D, S]
        ggml_tensor *k = tap(linear(l.wk, an), L + ".k");
        ggml_tensor *v = tap(linear(l.wv, an), L + ".v");

        // self-attention (global, no mask). Flash attn keeps memory O(S) — the
        // explicit [S,S] scores would be ~4GB at S=8192.
        ggml_tensor *q3 = ggml_reshape_3d(ctx, q, dh, nh, S);
        ggml_tensor *k3 = ggml_reshape_3d(ctx, k, dh, nh, S);
        ggml_tensor *v3 = ggml_reshape_3d(ctx, v, dh, nh, S);
        ggml_tensor *qp =
                ggml_permute(ctx, q3, 0, 2, 1,
                             3);  // [dh, S, nh] (f32 query, required by FA)
        ggml_tensor *kp = ggml_permute(ctx, k3, 0, 2, 1, 3);
        ggml_tensor *vp = ggml_permute(ctx, v3, 0, 2, 1, 3);
        ggml_tensor *attn = nullptr;
        if (bounded_f32_attention) {
            // Retain F32 operands and bounded score storage. Contiguous
            // head batches are required by Vulkan's batched matrix multiply.
            kp = ggml_cont(ctx, kp);
            ggml_tensor *vt = ggml_cont(ctx, ggml_transpose(ctx, vp));
            for (int64_t start = 0; start < S; start += query_chunk) {
                const int64_t count = std::min(query_chunk, S - start);
                ggml_tensor *queries =
                        ggml_view_3d(ctx, qp, dh, count, nh, qp->nb[1],
                                     qp->nb[2], start * qp->nb[1]);
                ggml_tensor *scores = ggml_common::mul_mat(
                        ctx, kp, ggml_cont(ctx, queries), true);
                ggml_tensor *probabilities =
                        ggml_soft_max_ext(ctx, scores, nullptr, scale, 0.0f);
                ggml_tensor *chunk =
                        ggml_common::mul_mat(ctx, vt, probabilities, true);
                attn = attn ? ggml_concat(ctx, attn, chunk, 1) : chunk;
            }
            attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3));
            attn = ggml_reshape_2d(ctx, attn, nh * dh, S);
        } else {
            // K/V are F32 activations, including models with F16 weights.
            vp = ggml_cont(ctx, vp);  // FA requires V contiguous
            ggml_tensor *fa = ggml_flash_attn_ext(ctx, qp, kp, vp, nullptr,
                                                  scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
            attn = ggml_reshape_2d(ctx, fa, nh * dh, S);  // [D, S]
        }

        ggml_tensor *ao = tap(linear(l.wo, attn), L + ".attn_out");
        x = tap(ggml_add(ctx, x, ao), L + ".attn_resid");

        ggml_tensor *fn = tap(layernorm(x, l.ffn_norm), L + ".ffn_norm");
        ggml_tensor *up = tap(linear(l.ffn_up, fn), L + ".ffn_up");  // [4D, S]
        ggml_tensor *ge = tap(ggml_gelu_erf(ctx, up), L + ".gelu");
        ggml_tensor *dn =
                tap(linear(l.ffn_down, ge), L + ".ffn_down");  // [D, S]
        x = tap(ggml_add(ctx, x, dn), L + ".l_out");
    }

    ggml_tensor *rn = tap(layernorm(x, output_norm), "result_norm");

    // --- Piece 3: head (unpatchify) ---
    // Linear(D -> P*P*Gc) + bias -> [U, S]. The (p,q,c) pixel-unshuffle, SH
    // residual and per-channel activations run on the host (no clean ggml
    // primitive for the 6-D reshuffle; the rasterizer is downstream anyway).
    const int64_t Gc = h.gaussian_channels;  // 23
    const int64_t U = P * P * Gc;            // 1472
    ggml_tensor *logits = tap(ggml_add(ctx, linear(unpatch_w, rn), unpatch_b),
                              "head_logits");  // [U,S]
    ggml_set_output(logits);

    ggml_cgraph *gf = ggml_new_graph_custom(ctx, graph_nodes, false);
    ggml_build_forward_expand(gf, logits);
    for (ggml_tensor *t : tap_list) ggml_build_forward_expand(gf, t);

    if (!be.alloc_graph(gf, graph_nodes)) {
        error = "graph alloc failed";
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(img, images, 0,
                            (size_t)N * C * IMG * IMG * sizeof(float));

    if (be.compute_graph(gf) != GGML_STATUS_SUCCESS) {
        error = "graph compute failed";
        ggml_free(ctx);
        return false;
    }

    // Read head logits [U,S] (memory j + U*s) and unshuffle on the host.
    std::vector<float> hl((size_t)U * S);
    ggml_backend_tensor_get(logits, hl.data(), 0, hl.size() * sizeof(float));

    // out: render-ready gaussians, row-major [N*IMG*IMG, Gc], row =
    // ((n*IMG + hh)*IMG + ww). gaussians_raw is the same but pre-activation.
    const int64_t PIX = N * IMG * IMG;
    std::vector<float> raw((size_t)PIX * Gc);
    auto img_at = [&](int64_t n, int64_t ch, int64_t hh, int64_t ww) {
        return images[(((n * C) + ch) * IMG + hh) * IMG + ww];
    };
    const float C0 = 0.28209479177387814f;
    parallel_for(S, [&](int64_t s0, int64_t s1) {
        for (int64_t s = s0; s < s1; s++) {
            const int64_t n = s / TPV, t = s % TPV, hp = t / G, wp = t % G;
            for (int64_t j = 0; j < U; j++) {
                const int64_t p = j / (P * Gc), q = (j / Gc) % P, c = j % Gc;
                const int64_t hh = hp * P + p, ww = wp * P + q;
                float val = hl[(size_t)j + (size_t)U * s];
                if (h.sh_residual && c >= 3 &&
                    c < 6) {  // RGB2SH into SH-DC term
                    val += (img_at(n, c - 3, hh, ww) - 0.5f) / C0;
                }
                raw[(size_t)((n * IMG + hh) * IMG + ww) * Gc + c] = val;
            }
        }
    });

    // gaussians_raw tap (pre-activation), emitted before we mutate `raw`; then
    // activate in place and move into `out` (no 48 MB copy).
    if (sink) sink("gaussians_raw", raw.data(), PIX, Gc);
    const float smin = h.scale_min_act, smax = h.scale_max_act;
    auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    const int n_scale = h.use_2dgs ? 2 : 3;
    const int scale_end = 16 + n_scale;
    const int rot_start = scale_end;
    const int rot_end = rot_start + 4;
    parallel_for(PIX, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            float *g = raw.data() + (size_t)r * Gc;
            g[15] = sigmoid(g[15]);
            for (int c = 16; c < scale_end; c++)
                g[c] = smin + (smax - smin) * sigmoid(g[c]);
            float nrm = 0.0f;
            for (int c = rot_start; c < rot_end; c++) nrm += g[c] * g[c];
            nrm = std::sqrt(nrm) + 1e-12f;
            for (int c = rot_start; c < rot_end; c++) g[c] /= nrm;
        }
    });
    if (sink) sink("gaussians", raw.data(), PIX, Gc);
    out = std::move(raw);

    // Stream graph taps to the sink one at a time (read into a reused temp,
    // emit, free) so host memory never holds all activations at once.
    if (sink) {
        std::vector<float> tmp;
        for (ggml_tensor *t : tap_list) {
            const int64_t rows = t->ne[ggml_n_dims(t) - 1];
            const int64_t cols = ggml_nelements(t) / rows;
            tmp.resize(ggml_nelements(t));
            if (ggml_is_contiguous(t)) {
                ggml_backend_tensor_get(t, tmp.data(), 0,
                                        ggml_nelements(t) * sizeof(float));
            } else {
                for (int64_t r = 0; r < t->ne[1]; r++) {
                    ggml_backend_tensor_get(t, tmp.data() + r * t->ne[0],
                                            r * t->nb[1],
                                            t->ne[0] * sizeof(float));
                }
            }
            sink(ggml_get_name(t), tmp.data(), rows, cols);
        }
    }

    ggml_free(ctx);
    return true;
}

}  // namespace gaussian
}  // namespace aicore
