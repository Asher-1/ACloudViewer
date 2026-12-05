// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <vector>

#include "tasks/querysplat/querysplat_preprocess.hpp"

TEST(QuerySplatPreprocess, ConvertsPaddedColorRowsToPackedRgb) {
    struct Input {
        int channels;
        bool bgr;
        int stride;
        std::vector<uint8_t> bytes;
    };
    const Input inputs[] = {
            {3,
             false,
             8,
             {10, 20, 30, 40, 50, 60, 250, 250, 70, 80, 90, 100, 110, 120, 250,
              250}},
            {3,
             true,
             8,
             {30, 20, 10, 60, 50, 40, 250, 250, 90, 80, 70, 120, 110, 100, 250,
              250}},
            {4, false, 10, {10, 20, 30, 77, 40,  50,  60,  88,  250, 250,
                            70, 80, 90, 99, 100, 110, 120, 111, 250, 250}},
            {4, true, 10, {30, 20, 10, 77, 60,  50,  40,  88,  250, 250,
                           90, 80, 70, 99, 120, 110, 100, 111, 250, 250}},
    };
    const uint8_t expected[] = {10, 40,  70, 100, 20, 50,
                                80, 110, 30, 60,  90, 120};
    for (const auto& input : inputs) {
        SCOPED_TRACE(testing::Message()
                     << input.channels << " channels, bgr=" << input.bgr);
        std::vector<float> actual;
        ASSERT_TRUE(qs::preprocess_view_bytes(input.bytes.data(), 2, 2,
                                              input.stride, input.channels,
                                              input.bgr, 2, 2, &actual));
        ASSERT_EQ(actual.size(), 12u);
        for (size_t i = 0; i < actual.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], expected[i] / 255.f);
    }
}

TEST(QuerySplatPreprocess, ReplicatesPaddedGrayRowsAcrossRgbPlanes) {
    const uint8_t pixels[] = {10, 40, 250, 250, 70, 100, 250, 250};
    const uint8_t expected[] = {10, 40, 70, 100};
    std::vector<float> actual;
    ASSERT_TRUE(qs::preprocess_view_bytes(pixels, 2, 2, 4, 1, false, 2, 2,
                                          &actual));
    ASSERT_EQ(actual.size(), 12u);
    for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_FLOAT_EQ(actual[i], expected[i % 4] / 255.f);
}
