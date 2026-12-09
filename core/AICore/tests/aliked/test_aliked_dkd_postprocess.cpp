// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Whitebox DKD decoder test (no GGUF required). The score-map NMS and
// candidate selection owner (tasks/aliked/postprocess.cpp) is compiled into
// the test directly, the same convention as test_host_parallel.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "tasks/aliked/postprocess.hpp"

namespace {

// Two isolated Gaussian peaks of different amplitude on a flat map. Every
// cell around a peak is suppressed by the NMS, so exactly the two peak cells
// may survive; cells whose whole neighborhood is already suppressed must not
// be revived as maxima (upstream simple_nms: max_mask |= new_max & ~supp).
std::vector<float> TwoPeakScoreMap(int32_t h, int32_t w) {
    const float peaks[2][3] = {{16.0f, 16.0f, 1.0f}, {48.0f, 44.0f, 0.9f}};
    std::vector<float> scores(static_cast<size_t>(h) * w, 0.0f);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            float value = 0.0f;
            for (const auto& peak : peaks) {
                const float dx = static_cast<float>(x) - peak[0];
                const float dy = static_cast<float>(y) - peak[1];
                value = std::max(
                        value, peak[2] * std::exp(-(dx * dx + dy * dy) / 2.0f));
            }
            scores[static_cast<size_t>(y) * w + x] = value;
        }
    }
    return scores;
}

}  // namespace

TEST(AlikedDkdPostprocess, SuppressedCellsAreNotRevived) {
    const int32_t h = 64;
    const int32_t w = 64;
    lightglue::aliked_internal::DkdOptions options;
    options.radius = 2;
    options.top_k = 0;
    options.scores_th = 0.1f;

    const auto out = lightglue::aliked_internal::RunDkd(TwoPeakScoreMap(h, w),
                                                        h, w, options, w, h);

    ASSERT_EQ(out.scores.size(), 2u);
    ASSERT_EQ(out.keypoints_norm.size(), 4u);
    const float expected[2][3] = {{16.0f, 16.0f, 1.0f}, {48.0f, 44.0f, 0.9f}};
    for (size_t i = 0; i < 2; ++i) {
        // Threshold mode ranks by score; symmetric peaks keep the sub-pixel
        // residual at the cell center.
        EXPECT_NEAR(out.scores[i], expected[i][2], 1e-5) << "peak " << i;
        EXPECT_NEAR((out.keypoints_norm[2 * i] + 1.0f) * 0.5f * (w - 1),
                    expected[i][0], 1e-3)
                << "peak " << i;
        EXPECT_NEAR((out.keypoints_norm[2 * i + 1] + 1.0f) * 0.5f * (h - 1),
                    expected[i][1], 1e-3)
                << "peak " << i;
    }
}

TEST(AlikedSddhPostprocess, PatchOriginsMatchOriginalIntegerTruncation) {
    using namespace lightglue::aliked_internal;
    constexpr int32_t size = 8;
    std::vector<float> features(size * size);
    for (int32_t i = 0; i < size * size; ++i) {
        features[i] = static_cast<float>(i);
    }
    // Original SDDH uses Tensor.long(), then get_patches() clamps the
    // origin to width - 1 - kernel_size. Fractional coordinates must not
    // round into the adjacent patch, including the right/bottom boundary.
    for (const auto& sample : {std::vector<float>{3.75f, 4.75f, 2, 3},
                               std::vector<float>{6.75f, 6.75f, 4, 4}}) {
        const std::vector<float> points = {2 * sample[0] / (size - 1) - 1,
                                           2 * sample[1] / (size - 1) - 1};
        for (const int32_t kernel : {1, 3}) {
            SddhStageDump output;
            ASSERT_TRUE(RunSddhStages(
                    features, 1, size, size, points, 0, kernel, 16,
                    std::vector<float>(32 * kernel * kernel),
                    std::vector<float>(32), std::vector<float>(32 * 32),
                    std::vector<float>(32), std::vector<float>(1, 1),
                    std::vector<float>(16, 1), &output));
            ASSERT_EQ(output.patch.size(), kernel * kernel);
            const int32_t x = static_cast<int32_t>(sample[kernel == 1 ? 0 : 2]);
            const int32_t y = static_cast<int32_t>(sample[kernel == 1 ? 1 : 3]);
            for (int32_t row = 0; row < kernel; ++row) {
                for (int32_t col = 0; col < kernel; ++col) {
                    EXPECT_FLOAT_EQ(output.patch[row * kernel + col],
                                    features[(y + row) * size + x + col]);
                }
            }
        }
    }
}
