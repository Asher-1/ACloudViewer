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
#include <limits>
#include <memory>
#include <vector>

#include "aicore/backend_capi.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace {

TEST(QuerySplatAttention, ExplicitF32UsesFusedOnlineSumLocally) {
    ASSERT_GT(aicore_device_count(), 0);
    auto* device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ASSERT_NE(device, nullptr);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    ASSERT_NE(backend, nullptr);
    auto* registry = ggml_backend_dev_backend_reg(device);
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(registry,
                                              "ggml_backend_set_n_threads"));
    ASSERT_NE(set_threads, nullptr);
    set_threads(backend.get(), 4);

    // Seventeen register tokens exercise online attention, below the tile
    // threshold. A single nonzero Q/K component makes their dot product exact.
    constexpr int d = 64, tokens = 17;
    std::vector<float> qv(d * tokens, 0), kv(qv.size(), 0), vv(qv.size());
    uint32_t random = 0x31415926u;
    for (int i = 0; i < tokens; ++i) {
        qv[i * d] = (i - 8) * 0.125f;
        kv[i * d] = ((i * 7) % tokens - 8) * 0.125f;
    }
    for (float& value : vv) {
        random = random * 1664525u + 1013904223u;
        // Exact power-of-two products isolate sum rounding even on CPUs
        // whose value-vector accumulation does not use hardware FMA.
        value = (static_cast<int>(random >> 30) - 1) * 0.5f;
    }
    const ggml_init_params params{2u << 20, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
            ggml_init(params), ggml_free);
    ASSERT_NE(context, nullptr);
    auto* q = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, d, tokens, 1);
    auto* k = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, d, tokens, 1);
    auto* v = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, d, tokens, 1);
    auto* output =
            ggml_flash_attn_ext(context.get(), q, k, v, nullptr, 1, 0, 0);
    auto* graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
            buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend.get()),
                   ggml_backend_buffer_free);
    ASSERT_NE(buffer, nullptr);
    ggml_backend_tensor_set(q, qv.data(), 0, qv.size() * sizeof(float));
    ggml_backend_tensor_set(k, kv.data(), 0, kv.size() * sizeof(float));
    ggml_backend_tensor_set(v, vv.data(), 0, vv.size() * sizeof(float));
    std::vector<float> before(qv.size()), strict(qv.size()), after(qv.size()),
            expected(qv.size(), 0);
    const auto compute = [&](ggml_prec precision, std::vector<float>& values) {
        ggml_flash_attn_ext_set_prec(output, precision);
        ASSERT_EQ(ggml_backend_graph_compute(backend.get(), graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, values.data(), 0,
                                values.size() * sizeof(float));
    };
    compute(GGML_PREC_DEFAULT, before);
    compute(GGML_PREC_F32, strict);
    compute(GGML_PREC_DEFAULT, after);
    EXPECT_EQ(std::memcmp(before.data(), after.data(),
                          before.size() * sizeof(float)),
              0);
    // Independent scalar online softmax: std::fma explicitly fixes the single
    // rounding of both value accumulation and the normalization sum.
    for (int row = 0; row < tokens; ++row) {
        float maximum = -std::numeric_limits<float>::infinity(), sum = 0;
        for (int col = 0; col < tokens; ++col) {
            const float score = qv[row * d] * kv[col * d];
            float scale = 1, weight = 1;
            if (score > maximum) {
                scale = std::exp(maximum - score);
                maximum = score;
                for (int x = 0; x < d; ++x) expected[row * d + x] *= scale;
            } else {
                weight = std::exp(score - maximum);
            }
            for (int x = 0; x < d; ++x) {
                expected[row * d + x] = std::fma(vv[col * d + x], weight,
                                                 expected[row * d + x]);
            }
            sum = std::fma(sum, scale, weight);
        }
        const float inverse = 1 / sum;
        for (int x = 0; x < d; ++x) expected[row * d + x] *= inverse;
    }
    EXPECT_EQ(std::memcmp(strict.data(), expected.data(),
                          strict.size() * sizeof(float)),
              0);
}

}  // namespace
