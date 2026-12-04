// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/rfdetr/transformer_ops.hpp"

#include "common/ggml_extend.hpp"
#include "ggml.h"

namespace rfdetr::ops {

namespace {
struct NormParameters {
    float epsilon;
    bool residual;
};
void source_norm(ggml_tensor* dst,
                 const ggml_tensor* src,
                 int ith,
                 int nth,
                 void* parameters) {
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    const int columns = int(src->ne[0]);
    const int64_t rows = ggml_nelements(src) / columns;
    const auto& p = *static_cast<const NormParameters*>(parameters);
    const auto normalize = p.residual ? aicore::source_math::residual_normalize
                                      : aicore::source_math::welford_normalize;
    for (int64_t row = ith; row < rows; row += nth)
        normalize(input + row * columns, output + row * columns, columns,
                  p.epsilon);
}

void source_silu(
        ggml_tensor* dst, const ggml_tensor* src, int ith, int nth, void*) {
    const int64_t count = ggml_nelements(src), first = count * ith / nth;
    const int64_t length = count * (ith + 1) / nth - first;
    const auto* input = static_cast<const float*>(src->data) + first;
    auto* output = static_cast<float*>(dst->data) + first;
    aicore::source_math::logistic(input, output, length);
    for (int64_t i = 0; i < length; ++i) output[i] *= input[i];
}

void source_spatial_convolution(ggml_tensor* dst, int ith, int nth, void*) {
    const auto* patches = static_cast<const float*>(dst->src[0]->data);
    const auto* kernel = dst->src[1];
    const auto* weights = static_cast<const float*>(kernel->data);
    auto* output = static_cast<float*>(dst->data);
    const int64_t taps = kernel->ne[0] * kernel->ne[1];
    const int64_t channels = kernel->ne[2], inner = taps * channels;
    // Source NCHWc spatial convolution accumulates each eight-channel block
    // over its spatial taps, then reduces the blocks in channel order.
    // O(output_pixels * output_channels * kernel_elements), as for im2col.
    for (int64_t row = ith; row < dst->ne[1]; row += nth) {
        const float* weight = weights + row * inner;
        for (int64_t pixel = 0; pixel < dst->ne[0]; ++pixel) {
            const float* patch = patches + pixel * inner;
            float total = 0.f;
            for (int64_t channel = 0; channel < channels; channel += 8) {
                float sum = 0.f;
                for (int64_t tap = 0; tap < taps; ++tap)
                    for (int lane = 0; lane < 8; ++lane) {
                        const int64_t index = (channel + lane) * taps + tap;
                        sum = std::fma(weight[index], patch[index], sum);
                    }
                total += sum;
            }
            output[row * dst->ne[0] + pixel] = total;
        }
    }
}
}  // namespace

ggml_tensor* norm(ggml_context* ctx,
                  ggml_tensor* x,
                  float epsilon,
                  bool source_math,
                  bool residual) {
    if (!source_math) return ggml_norm(ctx, x, epsilon);
    GGML_ASSERT(epsilon == 1e-6f || epsilon == 1e-5f);
    static NormParameters parameters[2][2] = {{{1e-6f, false}, {1e-6f, true}},
                                              {{1e-5f, false}, {1e-5f, true}}};
    return ggml_map_custom1(ctx, ggml_cont(ctx, x), source_norm,
                            GGML_N_TASKS_MAX,
                            &parameters[epsilon == 1e-5f][residual]);
}

ggml_tensor* gelu(ggml_context* ctx, ggml_tensor* x, bool source_math) {
    if (!source_math) return ggml_gelu_erf(ctx, x);
    return ggml_map_custom1(ctx, ggml_cont(ctx, x), ggml_common::source_gelu,
                            GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* softmax(ggml_context* ctx, ggml_tensor* x, bool source_math) {
    if (!source_math) return ggml_soft_max(ctx, x);
    return ggml_map_custom1(ctx, ggml_cont(ctx, x), ggml_common::source_softmax,
                            GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* silu(ggml_context* ctx, ggml_tensor* x, bool source_math) {
    if (!source_math) return ggml_silu(ctx, x);
    return ggml_map_custom1(ctx, ggml_cont(ctx, x), source_silu,
                            GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* mul_mat(ggml_context* ctx,
                     ggml_tensor* weight,
                     ggml_tensor* input,
                     bool source_math,
                     bool packed) {
    if (!source_math || weight->type != GGML_TYPE_F32 ||
        input->type != GGML_TYPE_F32)
        return ggml_mul_mat(ctx, weight, input);
    return ggml_common::source_mul_mat(ctx, weight, input, packed);
}

ggml_tensor* linear(ggml_context* ctx,
                    ggml_tensor* weight,
                    ggml_tensor* input,
                    ggml_tensor* bias,
                    bool source_math) {
    if (source_math && weight->type == GGML_TYPE_F32 &&
        input->type == GGML_TYPE_F32)
        return ggml_common::source_mul_mat(ctx, weight, input, true, bias);
    return ggml_add(ctx, ggml_mul_mat(ctx, weight, input), bias);
}

ggml_tensor* conv_2d(ggml_context* ctx,
                     ggml_tensor* kernel,
                     ggml_tensor* input,
                     int s0,
                     int s1,
                     int p0,
                     int p1,
                     int d0,
                     int d1,
                     bool full_precision,
                     bool source_math) {
    if (!full_precision || kernel->type != GGML_TYPE_F32) {
        return ggml_conv_2d(ctx, kernel, input, s0, s1, p0, p1, d0, d1);
    }
    auto* col = ggml_im2col(ctx, kernel, input, s0, s1, p0, p1, d0, d1, true,
                            GGML_TYPE_F32);
    auto* patches = ggml_reshape_2d(ctx, col, col->ne[0],
                                    col->ne[1] * col->ne[2] * col->ne[3]);
    auto* weights = ggml_reshape_2d(ctx, kernel, col->ne[0], kernel->ne[3]);
    ggml_tensor* result = nullptr;
    if (!source_math) {
        result = ggml_mul_mat(ctx, patches, weights);
        ggml_mul_mat_set_hint(result, GGML_HINT_STRICT_F32);
    } else if (kernel->ne[2] == 3) {
        // The source NCHWc RGB kernel accumulates each channel's spatial
        // taps separately, then adds the three channels before the bias.
        const int64_t taps = kernel->ne[0] * kernel->ne[1];
        for (int channel = 0; channel < 3; ++channel) {
            auto* x = ggml_view_2d(ctx, patches, taps, patches->ne[1],
                                   patches->nb[1],
                                   channel * taps * sizeof(float));
            auto* w = ggml_view_2d(ctx, weights, taps, weights->ne[1],
                                   weights->nb[1],
                                   channel * taps * sizeof(float));
            auto* value = mul_mat(ctx, x, w, true);
            result = result ? ggml_add(ctx, result, value) : value;
        }
    } else if (kernel->ne[0] * kernel->ne[1] > 1 && kernel->ne[2] % 8 == 0) {
        ggml_tensor* args[]{patches, kernel};
        result = ggml_custom_4d(
                ctx, GGML_TYPE_F32, patches->ne[1], kernel->ne[3], 1, 1, args,
                2, source_spatial_convolution, GGML_N_TASKS_MAX, nullptr);
    } else {
        // Source convolution reduces unpacked spatial columns in K blocks,
        // unlike constant-weight dense projections.
        result = mul_mat(ctx, patches, weights, true, false);
    }
    result = ggml_reshape_4d(ctx, result, col->ne[1], col->ne[2], col->ne[3],
                             kernel->ne[3]);
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
}

/* LayerNorm: x_normalized = (x - mean) / sqrt(var + eps) * weight + bias.
 *
 * ggml_norm normalizes along ne[0] (the contiguous / "row" axis), which is
 * exactly the channel/feature dim for our (dim, N, 1, 1) layout. The weight
 * and bias are 1-D tensors of size `dim` (ne = (dim, 1, 1, 1)) and broadcast
 * over the token axis via ggml_can_repeat.
 *
 * eps = 1e-5 matches PyTorch's default torch.nn.LayerNorm. */
ggml_tensor* layer_norm(ggml_context* ctx,
                        ggml_tensor* x,
                        ggml_tensor* weight,
                        ggml_tensor* bias,
                        bool source_math,
                        bool residual) {
    constexpr float eps = 1e-5f;
    ggml_tensor* y = norm(ctx, x, eps, source_math, residual);
    y = ggml_mul(ctx, y, weight);
    y = ggml_add(ctx, y, bias);
    return y;
}

}  // namespace rfdetr::ops
