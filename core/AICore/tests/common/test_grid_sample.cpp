// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common/ggml_backend_registry.hpp"
#include "ggml.h"

namespace {

class GridSampleGpu : public testing::TestWithParam<const char *> {};

const char *device_request(const char *device_name) {
    if (std::strcmp(device_name, "CUDA0") == 0) return "cuda";
    if (std::strcmp(device_name, "Vulkan0") == 0) return "vulkan";
    return "metal";
}

TEST_P(GridSampleGpu, BilinearZeroPaddingAndOffsetViews) {
    std::string error;
    auto lease = aicore::runtime::acquire_backend_lease(
            device_request(GetParam()), 4, &error);
    ASSERT_TRUE(lease) << error;
    ASSERT_FALSE(lease.is_cpu());
    auto *backend = lease.handle();
    ASSERT_STREQ(ggml_backend_name(backend), GetParam());
    const auto lock = lease.lock();

    // Hand-computed values for [1, 2; 3, 4] and a singleton [1]. The two
    // batches rotate the grid independently, and every channel has a distinct
    // constant offset. No production interpolation code computes the truth.
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<std::array<float, 2>, 16> samples = {{
            {{-1, -1}},
            {{1, -1}},
            {{-1, 1}},
            {{1, 1}},
            {{0, 0}},
            {{-0.5f, -0.5f}},
            {{0.5f, 0.5f}},
            {{-1.5f, 0}},
            {{1.5f, 0}},
            {{0, -1.5f}},
            {{0, 1.5f}},
            {{inf, 0}},
            {{0, -inf}},
            {{nan, 0}},
            {{0, nan}},
            {{1e10f, -1e10f}},
    }};
    const std::array<float, 16> values = {0.25f, 0.5f, 0.75f, 1, 2.5f, 1, 4, 0,
                                          0,     0,    0,     0, 0,    0, 0, 0};
    const std::array<float, 16> offsets = {
            0.25f, 0.25f, 0.25f, 0.25f, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const std::array<float, 16> singleton_weights = {
            0.25f, 0.25f, 0.25f, 0.25f, 1, 0.5625f, 0.5625f, 0.25f,
            0.25f, 0.25f, 0.25f, 0,     0, 0,       0,       0};

    constexpr int batches = 2, channels = 3, out_width = 8, out_height = 2;
    for (const int size : {2, 1}) {
        SCOPED_TRACE(size);
        const int input_count = batches * channels * size * size;
        const int grid_count = batches * out_width * out_height * 2;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
                ggml_init({1024 * 1024, nullptr, true}), ggml_free);
        ASSERT_TRUE(context);
        auto *input_storage = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32,
                                                 input_count + 3);
        auto *grid_storage = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32,
                                                grid_count + 5);
        auto *input = ggml_view_4d(
                context.get(), input_storage, size, size, channels, batches,
                size * sizeof(float), size * size * sizeof(float),
                channels * size * size * sizeof(float), 3 * sizeof(float));
        auto *grid = ggml_view_4d(
                context.get(), grid_storage, 2, out_width, out_height, batches,
                2 * sizeof(float), 2 * out_width * sizeof(float),
                2 * out_width * out_height * sizeof(float), 5 * sizeof(float));
        auto *output = ggml_grid_sample(context.get(), input, grid);
        ASSERT_TRUE(ggml_backend_supports_op(backend, output));

        auto *strided_input = ggml_transpose(context.get(), input);
        auto *strided_grid = ggml_permute(context.get(), grid, 0, 2, 1, 3);
        if (size > 1) {
            ASSERT_FALSE(ggml_is_contiguous(strided_input));
            EXPECT_FALSE(ggml_backend_supports_op(
                    backend,
                    ggml_grid_sample(context.get(), strided_input, grid)));
        }
        ASSERT_FALSE(ggml_is_contiguous(strided_grid));
        EXPECT_FALSE(ggml_backend_supports_op(
                backend, ggml_grid_sample(context.get(), input, strided_grid)));

        auto *graph = ggml_new_graph(context.get());
        ggml_build_forward_expand(graph, output);
        std::unique_ptr<ggml_backend_buffer,
                        decltype(&ggml_backend_buffer_free)>
                buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend),
                       ggml_backend_buffer_free);
        ASSERT_TRUE(buffer);
        std::vector<float> pixels(input_count), coordinates(grid_count);
        std::vector<float> expected(batches * channels * out_width *
                                    out_height);
        for (int n = 0; n < batches; ++n) {
            for (int c = 0; c < channels; ++c) {
                const float offset = float(64 * n + 16 * c);
                for (int p = 0; p < size * size; ++p)
                    pixels[(n * channels + c) * size * size + p] =
                            offset + p + 1;
                for (int p = 0; p < out_width * out_height; ++p) {
                    const int sample = (p + n * 3) % samples.size();
                    const int index = (n * out_width * out_height + p) * 2;
                    coordinates[index] = samples[sample][0];
                    coordinates[index + 1] = samples[sample][1];
                    expected[(n * channels + c) * out_width * out_height + p] =
                            size == 1
                                    ? (offset + 1) * singleton_weights[sample]
                                    : offset * offsets[sample] + values[sample];
                }
            }
        }
        ggml_backend_tensor_set(input, pixels.data(), 0,
                                pixels.size() * sizeof(float));
        ggml_backend_tensor_set(grid, coordinates.data(), 0,
                                coordinates.size() * sizeof(float));
        std::vector<float> actual(expected.size()), repeated(expected.size());
        ASSERT_EQ(ggml_backend_graph_compute(backend, graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, actual.data(), 0,
                                actual.size() * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, repeated.data(), 0,
                                repeated.size() * sizeof(float));
        EXPECT_EQ(std::memcmp(actual.data(), repeated.data(),
                              actual.size() * sizeof(float)),
                  0);
        for (size_t i = 0; i < actual.size(); ++i) {
            ASSERT_TRUE(std::isfinite(actual[i])) << i;
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(PhysicalDevice,
                         GridSampleGpu,
                         testing::Values("CUDA0", "Vulkan0", "MTL0"),
                         [](const testing::TestParamInfo<const char *> &info) {
                             const std::string device(info.param);
                             if (device == "CUDA0") return "Cuda";
                             if (device == "Vulkan0") return "Vulkan";
                             return "Metal";
                         });

}  // namespace
