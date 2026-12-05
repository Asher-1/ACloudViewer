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
            for (const auto &peak : peaks) {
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
