// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QTemporaryDir>
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "tasks/querysplat/querysplat_lpips_graph.hpp"

namespace {

// Full VGG shapes with center-only filters propagate distinct RGB channels.
// Changing only the learned linear weights gives an exact zero-loss oracle.
bool WriteLpips(const std::string& path, float linear_weight) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({64u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(),
                                                             gguf_free);
    if (!ctx || !gguf) return false;
    const int channels[] = {64,  64,  128, 128, 256, 256, 256,
                            512, 512, 512, 512, 512, 512};
    int input = 3;
    for (int i = 0; i < 13; ++i) {
        const auto prefix = "conv" + std::to_string(i);
        auto* weights = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 3, 3,
                                           input, channels[i]);
        ggml_set_zero(weights);
        for (int output = 0; output < channels[i]; ++output) {
            static_cast<float*>(
                    weights->data)[(output * input + output % input) * 9 + 4] =
                    1.0f;
        }
        ggml_set_name(weights, (prefix + ".weight").c_str());
        gguf_add_tensor(gguf.get(), weights);
        auto* bias = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, channels[i]);
        ggml_set_zero(bias);
        ggml_set_name(bias, (prefix + ".bias").c_str());
        gguf_add_tensor(gguf.get(), bias);
        input = channels[i];
    }
    const int taps[] = {64, 128, 256, 512, 512};
    for (int i = 0; i < 5; ++i) {
        auto* weights = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, taps[i]);
        std::fill_n(static_cast<float*>(weights->data), taps[i], linear_weight);
        ggml_set_name(weights, ("lin" + std::to_string(i) + ".weight").c_str());
        gguf_add_tensor(gguf.get(), weights);
    }
    return gguf_write_to_file(gguf.get(), path.c_str(), false);
}

TEST(QuerySplatLpips, HostWeightsBelongToTheirSession) {
    QTemporaryDir directory;
    ASSERT_TRUE(directory.isValid());
    const auto normal_path = directory.filePath("normal.gguf").toStdString();
    const auto zero_path = directory.filePath("zero.gguf").toStdString();
    ASSERT_TRUE(WriteLpips(normal_path, 1.0f));
    ASSERT_TRUE(WriteLpips(zero_path, 0.0f));

    std::string error;
    auto backend = multi_view_recon::init_backend("cpu", 4, &error);
    ASSERT_TRUE(backend.valid()) << error;
    const auto lock = backend.lease.lock();
    const int side = 16;
    std::vector<float> prediction(3 * side * side, 0.2f);
    std::vector<float> target(prediction.size(), 0.4f);
    std::fill_n(prediction.data(), side * side, 0.8f);
    std::vector<float> normal_loss, normal_gradient, loss, gradient;
    qs::LpipsVgg normal(normal_path, backend);
    ASSERT_TRUE(normal.valid());
    ASSERT_TRUE(normal.value_and_grad(prediction.data(), target.data(), 1, side,
                                      side, &normal_loss, &normal_gradient));
    ASSERT_EQ(normal_loss.size(), 1u);
    ASSERT_GT(normal_loss[0], 0.0f);
    ASSERT_TRUE(std::all_of(normal_gradient.begin(), normal_gradient.end(),
                            [](float x) { return std::isfinite(x); }));
    ASSERT_TRUE(std::any_of(normal_gradient.begin(), normal_gradient.end(),
                            [](float x) { return x != 0.0f; }));
    {
        qs::LpipsVgg zero(zero_path, backend);
        ASSERT_TRUE(zero.valid());
        ASSERT_TRUE(zero.value_and_grad(prediction.data(), target.data(), 1,
                                        side, side, &loss, &gradient));
        EXPECT_EQ(loss, std::vector<float>({0.0f}));
        EXPECT_EQ(gradient, std::vector<float>(prediction.size(), 0.0f));
    }
    // A different session's destruction must not change the live model.
    ASSERT_TRUE(normal.value_and_grad(prediction.data(), target.data(), 1, side,
                                      side, &loss, &gradient));
    EXPECT_EQ(loss, normal_loss);
    EXPECT_EQ(gradient, normal_gradient);
    qs::LpipsVgg reloaded(zero_path, backend);
    ASSERT_TRUE(reloaded.valid());
    ASSERT_TRUE(reloaded.value_and_grad(prediction.data(), target.data(), 1,
                                        side, side, &loss, &gradient));
    EXPECT_EQ(loss, std::vector<float>({0.0f}));
    EXPECT_EQ(gradient, std::vector<float>(prediction.size(), 0.0f));
}

}  // namespace
