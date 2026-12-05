// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Private ggml graph-level utility ops for all ggml-based inference modules
// (DA3, FreeSplatter, etc.). Extracted from core/DA3/src/ggml_extend.hpp.
#pragma once
#include "ggml.h"
#include "common/source_math.hpp"

#include <algorithm>
#include <cmath>

namespace ggml_common {

// y = W x (+ bias). W is [in, out] as stored by ggml (row-major torch Linear weight).
inline ggml_tensor* linear(ggml_context* ctx, ggml_tensor* W, ggml_tensor* x, ggml_tensor* bias = nullptr) {
    ggml_tensor* y = ggml_mul_mat(ctx, W, x);
    if (bias) y = ggml_add(ctx, y, bias);
    return y;
}

// LayerNorm over dim-0 with affine (w,b); eps from config.
inline ggml_tensor* layernorm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    ggml_tensor* n = ggml_norm(ctx, x, eps);
    n = ggml_mul(ctx, n, w);
    if (b) n = ggml_add(ctx, n, b);
    return n;
}

// LayerNorm without bias (gamma-only, used by free-splatter pre-norm blocks).
inline ggml_tensor* layernorm_gamma_only(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(ctx, ggml_norm(ctx, x, eps), w);
}

// LayerScale: elementwise multiply by gamma vector (broadcast over tokens).
inline ggml_tensor* layerscale(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma) {
    return ggml_mul(ctx, x, gamma);
}

// Exact (erf) GELU - matches torch nn.GELU() default.
inline ggml_tensor* gelu_erf(ggml_context* ctx, ggml_tensor* x) {
    return ggml_gelu_erf(ctx, x);
}

// SiLU / swish - matches torch F.silu (SwiGLU FFN gate activation).
inline ggml_tensor* silu(ggml_context* ctx, ggml_tensor* x) {
    return ggml_silu(ctx, x);
}

// Sigmoid activation (used for opacity and scale activation in free-splatter).
inline ggml_tensor* sigmoid(ggml_context* ctx, ggml_tensor* x) {
    return ggml_sigmoid(ctx, x);
}

// DynamicQuantizeLinear uses one scale and unsigned zero point for the whole
// activation, including zero in its range. This CPU fallback preserves the
// quantized source model while the scheduler can place matrix ops elsewhere.
inline void quantization_parameters(const float* values,
                                    int64_t length,
                                    float* result) {
    float low = 0.f, high = 0.f;
    for (int64_t i = 0; i < length; ++i) {
        low = std::min(low, values[i]);
        high = std::max(high, values[i]);
    }
    const float scale = high == low ? 1.f : (high - low) / 255.f;
    result[0] = scale;
    result[1] = std::clamp(std::nearbyint(-low / scale), 0.f, 255.f);
}

inline void quantization_parameters(ggml_tensor* dst,
                                    const ggml_tensor*,
                                    const ggml_tensor* source,
                                    int ith,
                                    int,
                                    void*) {
    if (ith) return;
    quantization_parameters(static_cast<const float*>(source->data),
                            ggml_nelements(source),
                            static_cast<float*>(dst->data));
}

inline void quantize_activation(float* output,
                                const float* input,
                                const float* params,
                                int64_t begin,
                                int64_t end) {
    for (int64_t i = begin; i < end; ++i)
        output[i] = std::clamp(std::nearbyint(input[i] / params[0]) + params[1],
                               0.f, 255.f) -
                    params[1];
}

inline void quantize_activation(ggml_tensor* dst,
                                const ggml_tensor* source,
                                const ggml_tensor* parameters,
                                int ith,
                                int nth,
                                void*) {
    const float* input = static_cast<const float*>(source->data);
    const float* params = static_cast<const float*>(parameters->data);
    float* output = static_cast<float*>(dst->data);
    const int64_t length = ggml_nelements(source);
    const int64_t begin = length * ith / nth, end = length * (ith + 1) / nth;
    quantize_activation(output, input, params, begin, end);
}

// Preserve the fused source LayerNormalization reduction before dynamic
// activation quantization; changing its summation order can change a byte.
using aicore::source_math::welford_normalize;

// Preserve the source FMA and K-block reduction order before dynamic
// quantization. Cost is O(rows * columns * inner), as for dense MatMul.
inline void source_product(ggml_tensor* dst, int ith, int nth, void* packed) {
    const ggml_tensor* a = dst->src[0];
    const ggml_tensor* b = dst->src[1];
    const int64_t rows = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const auto* x = static_cast<const float*>(a->data);
    const auto* y = static_cast<const float*>(b->data);
    auto* output = static_cast<float*>(dst->data);
    for (int64_t row = ith; row < rows; row += nth) {
        const int64_t i1 = row % dst->ne[1];
        const int64_t i2 = row / dst->ne[1] % dst->ne[2];
        const int64_t i3 = row / (dst->ne[1] * dst->ne[2]);
        const auto* right =
                y +
                (i1 + b->ne[1] * (i2 % b->ne[2] + b->ne[2] * (i3 % b->ne[3]))) *
                        b->ne[0];
        for (int64_t col = 0; col < dst->ne[0]; ++col) {
            const auto* left =
                    x + (col + a->ne[1] * (i2 % a->ne[2] +
                                           a->ne[2] * (i3 % a->ne[3]))) *
                                a->ne[0];
            int stride_n = 128, stride_k = packed ? 256 : 128;
            if (!packed && dst->ne[0] < a->ne[0])
                while (stride_n > 16 && stride_n / 2 >= dst->ne[0]) {
                    stride_n /= 2;
                    stride_k *= 2;
                }
            // Fused Gemm adds its bias before subsequent K blocks. Keeping
            // it outside the reduction changes rounding when inner > 256.
            float total =
                    dst->src[2]
                            ? static_cast<const float*>(dst->src[2]->data)[col]
                            : 0.f;
            for (int64_t start = 0; start < a->ne[0]; start += stride_k) {
                float sum = 0.f;
                for (int64_t k = start;
                     k < std::min(a->ne[0], start + stride_k); ++k)
                    sum = std::fma(left[k], right[k], sum);
                total += sum;
            }
            output[row * dst->ne[0] + col] = total;
        }
    }
}

inline ggml_tensor* source_mul_mat(ggml_context* ctx,
                                   ggml_tensor* a,
                                   ggml_tensor* b,
                                   bool packed = false,
                                   ggml_tensor* bias = nullptr) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32);
    ggml_tensor* args[]{ggml_cont(ctx, a), ggml_cont(ctx, b), bias};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, a->ne[1], b->ne[1], b->ne[2],
                          b->ne[3], args, bias ? 3 : 2, source_product,
                          GGML_N_TASKS_MAX,
                          packed ? reinterpret_cast<void*>(1) : nullptr);
}

inline void source_softmax(
        ggml_tensor* dst, const ggml_tensor* src, int ith, int nth, void*) {
    const int columns = int(src->ne[0]);
    const int64_t rows = ggml_nelements(src) / columns;
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    for (int64_t row = ith; row < rows; row += nth)
        aicore::source_math::softmax_rows(input + row * columns,
                                          output + row * columns, 1, columns);
}

inline void source_gelu(
        ggml_tensor* dst, const ggml_tensor* src, int ith, int nth, void*) {
    const int64_t count = ggml_nelements(src), first = count * ith / nth;
    const auto* input = static_cast<const float*>(src->data);
    auto* output = static_cast<float*>(dst->data);
    aicore::source_math::gelu_rows(input + first, output + first,
                                   count * (ith + 1) / nth - first);
}

}  // namespace ggml_common

// Backward-compatible alias: DA3 code uses `aicore::depth::` namespace.
// New code should use `ggml_common::` directly.
namespace aicore {
namespace depth {
using ggml_common::gelu_erf;
using ggml_common::layernorm;
using ggml_common::layerscale;
using ggml_common::linear;
using ggml_common::silu;
}  // namespace depth
}  // namespace aicore
