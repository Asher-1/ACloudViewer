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
#include <memory>
#include <vector>

#include "aicore/backend_capi.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace {

void CheckReduction(int k, bool broadcast, bool strided) {
    SCOPED_TRACE(testing::Message() << "K=" << k << ", broadcast=" << broadcast
                                    << ", strided=" << strided);
    // Use normal AICore discovery, then create a private test backend. No
    // process-shared BackendLease or live task context changes its policy.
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
    const auto set_reference = reinterpret_cast<void (*)(ggml_backend_t, bool)>(
            ggml_backend_reg_get_proc_address(registry,
                                              "ggml_backend_cpu_set_use_ref"));
    ASSERT_NE(set_threads, nullptr);
    ASSERT_NE(set_reference, nullptr);
    set_threads(backend.get(), 4);

    constexpr int m = 17, n = 19, batches = 2;
    const int a_batches = broadcast ? 1 : batches;
    const int b_rows = strided ? n * 2 : n;
    const ggml_init_params params{2u << 20, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
            ggml_init(params), ggml_free);
    ASSERT_NE(context, nullptr);
    auto* a = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, k, m, a_batches);
    auto* storage = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, k, b_rows,
                                       batches);
    auto* b = strided ? ggml_view_3d(context.get(), storage, k, n, batches,
                                     2 * storage->nb[1], storage->nb[2], 0)
                      : storage;
    auto* output = ggml_mul_mat(context.get(), a, b);
    auto* graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>
            buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend.get()),
                   ggml_backend_buffer_free);
    ASSERT_NE(buffer, nullptr);

    uint32_t random = 0x31415926u;
    const auto fill = [&](std::vector<float>& values) {
        for (float& value : values) {
            random = random * 1664525u + 1013904223u;
            value = static_cast<float>(random >> 8) / (1u << 24) - 0.5f;
        }
    };
    std::vector<float> av(k * m * a_batches), bv(k * b_rows * batches);
    fill(av);
    fill(bv);
    ggml_backend_tensor_set(a, av.data(), 0, av.size() * sizeof(float));
    ggml_backend_tensor_set(storage, bv.data(), 0, bv.size() * sizeof(float));
    std::vector<float> before(m * n * batches), reference(before.size()),
            hinted(before.size()), after(before.size());
    const auto compute = [&](ggml_op_hint hint, bool use_reference,
                             std::vector<float>& result) {
        ggml_mul_mat_set_hint(output, hint);
        set_reference(backend.get(), use_reference);
        ASSERT_EQ(ggml_backend_graph_compute(backend.get(), graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, result.data(), 0,
                                result.size() * sizeof(float));
    };
    compute(GGML_HINT_NONE, false, before);
    compute(GGML_HINT_NONE, true, reference);
    compute(GGML_HINT_CPU_F32_VEC_DOT, false, hinted);
    EXPECT_EQ(ggml_mul_mat_get_hint(output), GGML_HINT_CPU_F32_VEC_DOT);
    compute(GGML_HINT_NONE, false, after);
    EXPECT_EQ(std::memcmp(reference.data(), hinted.data(),
                          hinted.size() * sizeof(float)),
              0);
    EXPECT_EQ(std::memcmp(before.data(), after.data(),
                          before.size() * sizeof(float)),
              0)
            << "A graph hint must not change subsequent unannotated dispatch";
    // Independent double-precision products catch layout/broadcast errors;
    // bitwise equality above checks the selected F32 reduction contract.
    for (int batch = 0; batch < batches; ++batch) {
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < m; ++row) {
                double expected = 0.0;
                for (int x = 0; x < k; ++x) {
                    expected +=
                            static_cast<double>(
                                    av[((broadcast ? 0 : batch) * m + row) * k +
                                       x]) *
                            bv[(batch * b_rows + col * (strided ? 2 : 1)) * k +
                               x];
                }
                const float actual = hinted[(batch * n + col) * m + row];
                ASSERT_TRUE(std::isfinite(actual));
                EXPECT_NEAR(actual, expected, 5e-5);
            }
        }
    }
}

TEST(QuerySplatTtoMatmul, KeepsVectorDotRoundingAndNodeLocalDispatch) {
    CheckReduction(1041, false, false);  // One-view encoder memory.
    CheckReduction(8193, false, false);  // Gaussian tokens plus eye token.
    CheckReduction(67, true, true);      // Broadcasted reduction with a tail.
    CheckReduction(64, true, true);      // Aligned reductions remain valid.
}

}  // namespace
