// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <cstdint>

#include "aicore/image_view.h"
#include "common/image_utils.hpp"

static_assert(AICORE_IMAGE_RGB8 == 1);
static_assert(AICORE_IMAGE_RGBA8 == 2);
static_assert(AICORE_IMAGE_GRAY8 == 3);
static_assert(AICORE_IMAGE_BGR8 == 4);
static_assert(AICORE_IMAGE_BGRA8 == 5);

TEST(ImageViewContract, BorrowsPaddedRgbRowsWithoutCopying) {
    const uint8_t pixels[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  99, 99, 99,
                              10, 11, 12, 13, 14, 15, 16, 17, 18, 88, 88, 88};
    aicore_image_view view{pixels, 3, 2, 12, AICORE_IMAGE_RGB8};
    aicore::img::Image out;
    ASSERT_TRUE(aicore::img::image_from_view(view, out));
    EXPECT_EQ(out.width, 3);
    EXPECT_EQ(out.height, 2);
    EXPECT_TRUE(out.rgb.empty());
    EXPECT_EQ(out.borrowed_data, pixels);
    EXPECT_EQ(out.stride(), 12);
    EXPECT_EQ(out.channels, 3);
    EXPECT_FALSE(out.bgr);
    EXPECT_EQ(out.channel(0, 1, 0), 10);
    EXPECT_EQ(out.channel(2, 1, 2), 18);
}

TEST(ImageViewContract, BorrowsBgrAndExposesRgbChannelOrder) {
    const uint8_t pixels[] = {3, 2, 1, 6, 5, 4};
    aicore_image_view view{pixels, 2, 1, 6, AICORE_IMAGE_BGR8};
    aicore::img::Image out;
    ASSERT_TRUE(aicore::img::image_from_view(view, out));
    EXPECT_TRUE(out.rgb.empty());
    EXPECT_EQ(out.borrowed_data, pixels);
    EXPECT_EQ(out.channels, 3);
    EXPECT_TRUE(out.bgr);
    EXPECT_EQ(out.channel(0, 0, 0), 1);
    EXPECT_EQ(out.channel(1, 0, 2), 6);
}

TEST(ImageViewContract, RejectsShortRowsAndUnknownFormats) {
    const uint8_t pixels[24] = {};
    aicore_image_view view{pixels, 3, 2, 8, AICORE_IMAGE_RGB8};
    aicore::img::Image out;
    EXPECT_FALSE(aicore::img::image_from_view(view, out));
    view.row_stride_bytes = 12;
    view.format = static_cast<aicore_image_format>(99);
    EXPECT_FALSE(aicore::img::image_from_view(view, out));
}

TEST(ImageViewContract, Pillow13SelectsThePortraitResizePassOrder) {
    aicore::img::Image image;
    image.width = 4;
    image.height = 11;
    image.rgb.resize(4 * 11 * 3);
    for (size_t i = 0; i < image.rgb.size(); ++i)
        image.rgb[i] = uint8_t((i * 73 + 19) % 256);
    // Pillow 13.0.0 Image.resize RGB output. Integer rounding makes the
    // vertical-first portrait path observably different from older Pillow.
    const std::vector<uint8_t> bilinear{128, 114, 130, 124, 120, 123,
                                        125, 128, 112, 114, 120, 116,
                                        115, 108, 126, 111, 116, 111};
    const std::vector<uint8_t> bicubic{128, 114, 131, 124, 121, 124,
                                       125, 128, 113, 114, 120, 115,
                                       115, 107, 125, 111, 117, 109};
    using namespace aicore::img;
    EXPECT_EQ(resize_u8_antialias(image, 3, 2, ResampleFilter::Bilinear,
                                  ResampleImpl::kPil13)
                      .rgb,
              bilinear);
    EXPECT_EQ(resize_u8_antialias(image, 3, 2, ResampleFilter::Bicubic,
                                  ResampleImpl::kPil13)
                      .rgb,
              bicubic);
    EXPECT_NE(resize_u8_antialias(image, 3, 2, ResampleFilter::Bilinear,
                                  ResampleImpl::kPil)
                      .rgb,
              bilinear);
}

TEST(ImageViewContract, FloatPillowResizePreservesBilinearAndBicubicPasses) {
    std::vector<float> pixels(44);
    for (size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = float((i * 73 + 19) % 256) / 16.0f - 8.0f;
    // Pillow 13 mode-F 4x11 -> 3x2; each pass stores a float intermediate.
    const float bilinear[] = {-0.471108526f, 0.535966992f,  -0.570165098f,
                              -0.927712262f, 0.0642688572f, -0.211674511f};
    const float bicubic[] = {-0.513713956f, 0.593699753f,  -0.655438602f,
                             -0.897979438f, 0.0364899859f, -0.149889603f};
    using namespace aicore::img;
    const auto linear = resize_f32_pil(pixels.data(), 4, 11, 1, 3, 2);
    const auto cubic = resize_f32_pil(pixels.data(), 4, 11, 1, 3, 2,
                                      ResampleFilter::Bicubic);
    ASSERT_EQ(linear.size(), 6u);
    ASSERT_EQ(cubic.size(), 6u);
    for (size_t i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(linear[i], bilinear[i]);
        EXPECT_FLOAT_EQ(cubic[i], bicubic[i]);
    }
}
