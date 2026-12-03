// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/rfdetr/heads.hpp"

#include <string>

#include "ggml.h"
#include "tasks/rfdetr/common.hpp"
#include "tasks/rfdetr/trace.hpp"
#include "tasks/rfdetr/transformer_ops.hpp"

namespace rfdetr {

namespace {

ggml_tensor* fetch(const Model& m, const std::string& name) {
    auto it = m.tensors.find(name);
    if (it == m.tensors.end()) {
        rfdetr_logf(RFDETR_LOG_ERROR, "heads: missing tensor '%s'",
                    name.c_str());
        return nullptr;
    }
    return it->second;
}

}  // namespace

ggml_tensor* class_head_forward(ggml_context* ctx,
                                const Model& m,
                                ggml_tensor* decoder_out) {
    ggml_tensor* W = fetch(m, "heads.class_embed.weight");
    ggml_tensor* b = fetch(m, "heads.class_embed.bias");
    if (!W || !b) return nullptr;

    ggml_tensor* logits = ops::linear(
            ctx, W, decoder_out, b,
            m.config.postprocess_mode == RfDetrPostprocessMode::XAnyLabeling);
    publish("heads.class_logits", logits);
    return logits;
}

ggml_tensor* bbox_head_forward(ggml_context* ctx,
                               const Model& m,
                               ggml_tensor* decoder_out) {
    ggml_tensor* W0 = fetch(m, "heads.bbox_embed.layers.0.weight");
    ggml_tensor* b0 = fetch(m, "heads.bbox_embed.layers.0.bias");
    ggml_tensor* W1 = fetch(m, "heads.bbox_embed.layers.1.weight");
    ggml_tensor* b1 = fetch(m, "heads.bbox_embed.layers.1.bias");
    ggml_tensor* W2 = fetch(m, "heads.bbox_embed.layers.2.weight");
    ggml_tensor* b2 = fetch(m, "heads.bbox_embed.layers.2.bias");
    if (!W0 || !b0 || !W1 || !b1 || !W2 || !b2) return nullptr;

    ggml_tensor* h = ops::linear(
            ctx, W0, decoder_out, b0,
            m.config.postprocess_mode == RfDetrPostprocessMode::XAnyLabeling);
    h = ggml_relu(ctx, h);
    h = ops::linear(
            ctx, W1, h, b1,
            m.config.postprocess_mode == RfDetrPostprocessMode::XAnyLabeling);
    h = ggml_relu(ctx, h);
    ggml_tensor* delta = ops::linear(
            ctx, W2, h, b2,
            m.config.postprocess_mode == RfDetrPostprocessMode::XAnyLabeling);
    publish("heads.bbox_pred", delta);
    return delta;
}

}  // namespace rfdetr
