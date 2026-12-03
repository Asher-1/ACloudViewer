// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common/ggml_extend.hpp"
#include "tasks/depth/backend.hpp"

TEST(DepthGgmlExtend, QuantizedSourceMatMulBroadcastAndReduction) {
    // Independent CPU ONNX Runtime 1.28 MatMul outputs: relative-position
    // broadcasting, attention-value products, and multiple K blocks.
    struct Case {
        int k, n, m, b2, b3;
        uint64_t hash;
    };
    const Case cases[] = {{64, 14, 7, 2, 3, 0xf859dbf4dd9f2cbfull},
                          {196, 64, 3, 1, 2, 0x464f3f5a8fe8b47dull},
                          {513, 129, 3, 1, 2, 0x0a103d40288d8954ull}};
    for (const auto& item : cases) {
        std::vector<float> a(item.k * item.n * item.b2);
        std::vector<float> b(item.k * item.m * item.b2 * item.b3), output;
        uint32_t state = 139;
        for (auto* input : {&a, &b})
            for (float& value : *input) {
                state = 1664525u * state + 1013904223u;
                const uint32_t bits = (state & 0x807fffffu) | 0x3f000000u;
                std::memcpy(&value, &bits, sizeof(value));
            }
        aicore::depth::Backend backend("cpu", 3);
        aicore::depth::GraphInputPool pool;
        const int64_t left[] = {item.k, item.n, item.b2, 1};
        const int64_t right[] = {item.k, item.m, item.b2, item.b3};
        ASSERT_TRUE(backend.compute(
                [&](ggml_context* ctx) {
                    return ggml_common::source_mul_mat(
                            ctx,
                            backend.add_graph_input_nd(ctx, pool, a.data(),
                                                       left, 4),
                            backend.add_graph_input_nd(ctx, pool, b.data(),
                                                       right, 4));
                },
                output));
        ASSERT_EQ(output.size(), item.n * item.m * item.b2 * item.b3);
        uint64_t hash = 14695981039346656037ull;
        for (float value : output) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            hash = (hash ^ bits) * 1099511628211ull;
        }
        EXPECT_EQ(hash, item.hash) << item.k;
    }
}

TEST(DepthGgmlExtend, LayerNormMatchesKnownMeanAndVariance) {
    aicore::depth::Backend be;
    aicore::depth::GraphInputPool pool;
    // [1,2,3,4] has mean=2.5 and variance=1.25; w=1,b=0.
    std::vector<float> x = {1, 2, 3, 4}, w = {1, 1, 1, 1}, b = {0, 0, 0, 0},
                       out;
    ASSERT_TRUE(be.compute(
            [&](ggml_context* ctx) -> ggml_tensor* {
                ggml_tensor* tx = be.add_graph_input(ctx, pool, x.data(), 4);
                ggml_tensor* tw = be.add_graph_input(ctx, pool, w.data(), 4);
                ggml_tensor* tb = be.add_graph_input(ctx, pool, b.data(), 4);
                return ggml_common::layernorm(ctx, tx, tw, tb, 1e-6f);
            },
            out));
    ASSERT_EQ(out.size(), x.size());
    const float sd = std::sqrt(1.25f);
    EXPECT_LT(std::fabs(out[0] - (-1.5f / sd)), 1e-3f);
    EXPECT_LT(std::fabs(out[3] - (1.5f / sd)), 1e-3f);
}

TEST(DepthGgmlExtend, GeluUsesExactErfRatherThanTanhApproximation) {
    aicore::depth::Backend be;
    aicore::depth::GraphInputPool pool;
    std::vector<float> x = {1.0f, -1.0f, 0.5f, 2.0f}, out;
    ASSERT_TRUE(be.compute(
            [&](ggml_context* ctx) -> ggml_tensor* {
                ggml_tensor* t =
                        be.add_graph_input(ctx, pool, x.data(), x.size());
                return ggml_common::gelu_erf(ctx, t);
            },
            out));
    ASSERT_EQ(out.size(), x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float ref =
                x[i] * 0.5f * (1.0f + std::erf(x[i] / std::sqrt(2.0f)));
        EXPECT_LT(std::fabs(out[i] - ref), 1e-3f) << "element " << i;
    }
}
