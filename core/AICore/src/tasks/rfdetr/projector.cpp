// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/rfdetr/projector.hpp"

#include <string>

#include "ggml.h"
#include "tasks/rfdetr/common.hpp"
#include "tasks/rfdetr/trace.hpp"
#include "tasks/rfdetr/transformer_ops.hpp"

namespace rfdetr {

namespace {

/* Channel-axis LayerNorm for a spatial tensor.
 *
 * Input  ne = (W, H, C, B)  (ggml dim-fastest order — channels at axis 2)
 * Output ne = (W, H, C, B), same layout.
 *
 * Mirrors rfdetr's `LayerNorm` in projector.py: permute(0,2,3,1) to put C last
 * (or first in ggml), F.layer_norm over C with weight + bias (C,), then permute
 * back. ggml_norm normalizes along ne[0], so we bring C to ne[0] for the norm
 * call and restore the original axis order after. */
constexpr float kLnEps = 1e-6f;

ggml_tensor* channel_layer_norm(ggml_context* ctx,
                                ggml_tensor* x,
                                ggml_tensor* weight,
                                ggml_tensor* bias,
                                bool fused_norm) {
    /* (W, H, C, B) → (C, W, H, B). Input axis 0 (W) → out pos 1, axis 1 (H)
     * → out pos 2, axis 2 (C) → out pos 0, axis 3 (B) → out pos 3. */
    ggml_tensor* y = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    y = ops::norm(ctx, y, kLnEps, fused_norm);
    y = ggml_mul(ctx, y, weight);
    y = ggml_add(ctx, y, bias);
    /* (C, W, H, B) → (W, H, C, B). Inverse permute: input axis 0 (C) → out
     * pos 2, axis 1 (W) → out pos 0, axis 2 (H) → out pos 1. */
    y = ggml_cont(ctx, ggml_permute(ctx, y, 2, 0, 1, 3));
    return y;
}

/* ConvX = Conv2d (bias-free) → ChannelLN → SiLU.
 *
 *   x      ne = (W, H, IC, B)
 *   kernel ne = (KW, KH, IC, OC)
 *   norm_w/b ne = (OC,)
 *
 * stride 1, padding = kernel/2 (so output spatial = input spatial when k is
 * 1 or 3, which is all the ConvX uses we need for the projector). */
ggml_tensor* convx(ggml_context* ctx,
                   ggml_tensor* x,
                   ggml_tensor* kernel,
                   ggml_tensor* norm_w,
                   ggml_tensor* norm_b,
                   bool full_precision,
                   bool fused_norm,
                   bool source_math) {
    const int kw = (int)kernel->ne[0];
    const int kh = (int)kernel->ne[1];
    const int p0 = kw / 2;
    const int p1 = kh / 2;
    ggml_tensor* y =
            ops::conv_2d(ctx, kernel, x,
                         /*s0*/ 1, /*s1*/ 1,
                         /*p0*/ p0, /*p1*/ p1,
                         /*d0*/ 1, /*d1*/ 1, full_precision, source_math);
    y = channel_layer_norm(ctx, y, norm_w, norm_b, fused_norm);
    y = ops::silu(ctx, y, source_math);
    return y;
}

/* Bottleneck: x → cv1 → cv2 (no residual).
 *
 * Real rfdetr instantiates C2f WITHOUT passing `shortcut=True`, so C2f's
 * default `shortcut=False` propagates into each Bottleneck. `Bottleneck.add`
 * is `shortcut and c1 == c2` = False, so forward returns plain cv2(cv1(x)). */
ggml_tensor* bottleneck(ggml_context* ctx,
                        ggml_tensor* x,
                        ggml_tensor* cv1_k,
                        ggml_tensor* cv1_nw,
                        ggml_tensor* cv1_nb,
                        ggml_tensor* cv2_k,
                        ggml_tensor* cv2_nw,
                        ggml_tensor* cv2_nb,
                        bool full_precision,
                        bool fused_norm,
                        bool source_math) {
    ggml_tensor* y = convx(ctx, x, cv1_k, cv1_nw, cv1_nb, full_precision,
                           fused_norm, source_math);
    y = convx(ctx, y, cv2_k, cv2_nw, cv2_nb, full_precision, fused_norm,
              source_math);
    return y;
}

ggml_tensor* fetch(const Model& m, const std::string& name) {
    auto it = m.tensors.find(name);
    if (it == m.tensors.end()) {
        rfdetr_logf(RFDETR_LOG_ERROR, "projector: missing tensor '%s'",
                    name.c_str());
        return nullptr;
    }
    return it->second;
}

ggml_tensor* upsample_stage(ggml_context* ctx,
                            ggml_tensor* x,
                            ggml_tensor* kernel,
                            ggml_tensor* bias) {
    const int64_t w = x->ne[0], h = x->ne[1];
    const int64_t channels = kernel->ne[2];
    auto* tokens = ggml_reshape_2d(
            ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)), x->ne[2],
            w * h);
    ggml_tensor* rows[2];
    for (int y = 0; y < 2; ++y) {
        ggml_tensor* columns[2];
        for (int dx = 0; dx < 2; ++dx) {
            // Channel rows have a four-element stride in the kernel.
            auto* weight = ggml_cont(
                    ctx, ggml_permute(ctx,
                                      ggml_view_4d(ctx, kernel, 1, 1, channels,
                                                   x->ne[2], kernel->nb[1],
                                                   kernel->nb[2], kernel->nb[3],
                                                   dx * kernel->nb[0] +
                                                           y * kernel->nb[1]),
                                      2, 3, 1, 0));
            weight = ggml_reshape_2d(ctx, weight, x->ne[2], channels);
            auto* result = ggml_mul_mat(ctx, weight, tokens);
            ggml_mul_mat_set_hint(result, GGML_HINT_STRICT_F32);
            columns[dx] = ggml_reshape_3d(ctx, result, channels, 1, w * h);
        }
        rows[y] = ggml_reshape_4d(ctx,
                                  ggml_concat(ctx, columns[0], columns[1], 1),
                                  channels, 2 * w, 1, h);
    }
    auto* result = ggml_reshape_3d(ctx, ggml_concat(ctx, rows[0], rows[1], 2),
                                   channels, 2 * w, 2 * h);
    result = ggml_add(ctx, result, bias);
    return ggml_cont(ctx, ggml_permute(ctx, result, 2, 0, 1, 3));
}

ggml_tensor* c2f(ggml_context* ctx,
                 const Model& m,
                 ggml_tensor* x,
                 const std::string& prefix) {
    const auto& pcfg = m.config.projector;
    const bool full_precision =
            m.config.postprocess_mode == RfDetrPostprocessMode::XAnyLabeling;
    /* 2. C2f.cv1: ConvX(1536, 2*c, k=1). 2*c = out_dim (since c = out_dim/2).
     */
    ggml_tensor* cv1_k = fetch(m, prefix + "cv1.conv.weight");
    ggml_tensor* cv1_nw = fetch(m, prefix + "cv1.norm.weight");
    ggml_tensor* cv1_nb = fetch(m, prefix + "cv1.norm.bias");
    if (!cv1_k || !cv1_nw || !cv1_nb) return nullptr;

    ggml_tensor* h = convx(ctx, x, cv1_k, cv1_nw, cv1_nb, full_precision,
                           m.config.projector.fused_norm,
                           m.config.uses_fused_source_math());
    /* h ne = (W, H, 2c, 1) where c = out_dim/2. */
    publish(prefix + "cv1.output", h);

    /* 3. Split h channel-wise into y0, y1 (each (W, H, c, 1)). The C2f code:
     *     y = list(self.cv1(x).split((self.c, self.c), 1))
     *
     * For ggml: views along ne[2] with the right byte offset. nb[2] is the
     * per-channel stride (bytes per channel slice in W*H). */
    const int c = (int)(pcfg.out_dim / 2);  // bottleneck_dim = out_dim/2 = 128
    if ((int)h->ne[2] != 2 * c) {
        rfdetr_logf(RFDETR_LOG_ERROR,
                    "projector: cv1 output channels %d != 2*c %d",
                    (int)h->ne[2], 2 * c);
        return nullptr;
    }
    const int64_t W = h->ne[0];
    const int64_t H = h->ne[1];
    ggml_tensor* y0 = ggml_cont(
            ctx, ggml_view_4d(ctx, h, W, H, c, 1, h->nb[1], h->nb[2], h->nb[3],
                              /*offset bytes*/ 0));
    ggml_tensor* y1 = ggml_cont(
            ctx, ggml_view_4d(ctx, h, W, H, c, 1, h->nb[1], h->nb[2], h->nb[3],
                              /*offset bytes*/ (size_t)c * h->nb[2]));

    /* 4. Three bottlenecks applied sequentially to y1 (the C2f extends y with
     * `[y0, y1, m_0(y1), m_1(m_0(y1)), m_2(m_1(m_0(y1)))]`). */
    ggml_tensor* m_out[3] = {nullptr, nullptr, nullptr};
    ggml_tensor* cur = y1;
    for (uint32_t j = 0; j < pcfg.n_bottlenecks; ++j) {
        const std::string p = prefix + "bottleneck." + std::to_string(j) + ".";
        ggml_tensor* b_cv1_k = fetch(m, p + "cv1.conv.weight");
        ggml_tensor* b_cv1_nw = fetch(m, p + "cv1.norm.weight");
        ggml_tensor* b_cv1_nb = fetch(m, p + "cv1.norm.bias");
        ggml_tensor* b_cv2_k = fetch(m, p + "cv2.conv.weight");
        ggml_tensor* b_cv2_nw = fetch(m, p + "cv2.norm.weight");
        ggml_tensor* b_cv2_nb = fetch(m, p + "cv2.norm.bias");
        if (!b_cv1_k || !b_cv1_nw || !b_cv1_nb || !b_cv2_k || !b_cv2_nw ||
            !b_cv2_nb) {
            return nullptr;
        }
        cur = bottleneck(ctx, cur, b_cv1_k, b_cv1_nw, b_cv1_nb, b_cv2_k,
                         b_cv2_nw, b_cv2_nb, full_precision,
                         m.config.projector.fused_norm,
                         m.config.uses_fused_source_math());
        if ((int)j < 3) m_out[j] = cur;
        publish(prefix + "bottleneck." + std::to_string(j) + ".output", cur);
    }

    /* 5. Concat [y0, y1, m_out...] along channel axis → (W, H, (2+n)*c, 1). */
    ggml_tensor* cat = ggml_concat(ctx, y0, y1, /*dim*/ 2);
    for (uint32_t j = 0; j < pcfg.n_bottlenecks; ++j) {
        cat = ggml_concat(ctx, cat, m_out[j], /*dim*/ 2);
    }
    /* cat ne = (W, H, (2 + n_bottlenecks) * c, 1) = (40, 40, 640, 1). */

    /* 6. C2f.cv2: ConvX((2+n)*c, out_dim, k=1). */
    ggml_tensor* cv2_k = fetch(m, prefix + "cv2.conv.weight");
    ggml_tensor* cv2_nw = fetch(m, prefix + "cv2.norm.weight");
    ggml_tensor* cv2_nb = fetch(m, prefix + "cv2.norm.bias");
    if (!cv2_k || !cv2_nw || !cv2_nb) return nullptr;

    ggml_tensor* out = convx(ctx, cat, cv2_k, cv2_nw, cv2_nb, full_precision,
                             m.config.projector.fused_norm,
                             m.config.uses_fused_source_math());
    /* out ne = (W, H, out_dim, 1) = (40, 40, 256, 1). */
    publish(prefix + "cv2.output", out);

    /* 7. Final LayerNorm over channel dim. */
    ggml_tensor* fn_w = fetch(m, prefix + "final_norm.weight");
    ggml_tensor* fn_b = fetch(m, prefix + "final_norm.bias");
    if (!fn_w || !fn_b) return nullptr;

    out = channel_layer_norm(ctx, out, fn_w, fn_b,
                             m.config.projector.fused_norm);
    publish(prefix + "final_norm.output", out);
    publish(prefix + "output", out);

    return out;
}

}  // namespace

std::vector<int> projector_sides(const Config& config) {
    const int side = static_cast<int>(config.image_size / config.patch_size);
    std::vector<int> sides;
    for (uint32_t scale : config.projector.scales) {
        sides.push_back(scale == 3 ? side * 2 : scale == 5 ? side / 2 : side);
    }
    return sides;
}

std::vector<ggml_tensor*> projector_forward(ggml_context* ctx,
                                            const Model& m,
                                            const BackboneOutput& bb) {
    const size_t taps = m.config.backbone.out_feature_indices.size();
    if (taps == 0 || taps > bb.multi_scale.size()) return {};
    const bool single = m.config.projector.scales == std::vector<uint32_t>{4};
    std::vector<ggml_tensor*> outputs;
    for (size_t level = 0; level < m.config.projector.scales.size(); ++level) {
        const uint32_t scale = m.config.projector.scales[level];
        ggml_tensor* cat = nullptr;
        for (size_t tap = 0; tap < taps; ++tap) {
            auto* x = bb.multi_scale[tap];
            if (!x) return {};
            if (scale != 4) {
                const std::string p = "projector.sampling." +
                                      std::to_string(level) + "." +
                                      std::to_string(tap) + ".";
                auto* weight = fetch(m, p + "weight");
                auto* bias = fetch(m, p + "bias");
                if (!weight || !bias) return {};
                if (scale == 3) {
                    x = upsample_stage(ctx, x, weight, bias);
                } else {
                    auto* norm = fetch(m, p + "norm.weight");
                    if (!norm) return {};
                    x = ops::conv_2d(ctx, weight, x, 2, 2, 1, 1, 1, 1, true,
                                     m.config.uses_fused_source_math());
                    x = ggml_relu(ctx, channel_layer_norm(
                                               ctx, x, norm, bias,
                                               m.config.projector.fused_norm));
                }
            }
            cat = cat ? ggml_concat(ctx, cat, x, 2) : x;
        }
        const std::string prefix =
                single ? "projector."
                       : "projector.stage." + std::to_string(level) + ".";
        auto* result = c2f(ctx, m, cat, prefix);
        if (!result) return {};
        outputs.push_back(result);
    }
    return outputs;
}

}  // namespace rfdetr
