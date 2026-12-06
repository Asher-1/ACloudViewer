// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// rfdetr_preprocess white-box tests (no GGUF, no image files required).
//
// Pins the RF-DETR 1.9 antialias-free bilinear resize convention
// (rfdetr.preprocess.resize_mode = "bilinear_no_antialias"): plain bilinear
// with align_corners=false (half-pixel source centers), edge clamping, planar
// channel layout, and no intermediate uint8 rounding. Expected values are
// hand-derived from the half-pixel formula, never read back from the
// implementation. Ported from the upstream rf-detr.cpp test suite (commit
// 828cb17, "pin the 1.9 resize convention and the legacy default in tests").
//
// The legacy path (Qt SmoothTransformation) has no hand-derivable output, so
// it is only sanity-checked (shape + non-degenerate values).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "common/ggml_extend.hpp"
#include "tasks/rfdetr/image_io.hpp"
#include "tasks/rfdetr/postprocess.hpp"

TEST(RfDetrSourceMath, FusedGemmBiasAcrossKBlocks) {
    // Independent ONNX Runtime 1.28.0 Gemm outputs, constant F32 weights,
    // one CPU thread. Cover both sides of the packed K=256 boundary.
    struct Case {
        int inner;
        uint32_t expected[6];
    };
    const Case cases[] = {{255,
                           {0x4165ad0cu, 0x40eefc85u, 0x40bcef18u, 0xc138d1f0u,
                            0x3eca7d56u, 0xc167f430u}},
                          {256,
                           {0x40faf686u, 0xc0e662b3u, 0x3df051d4u, 0x40d8b624u,
                            0x3eb8b614u, 0xbf03dc4eu}},
                          {257,
                           {0x40586324u, 0xc09939a2u, 0x41755afeu, 0x415843fau,
                            0x402b4a46u, 0xc02a8afdu}},
                          {384,
                           {0xc10b566bu, 0xc14c7bbcu, 0x4035f15au, 0xc0e88d4au,
                            0xc0584e90u, 0x4013de3bu}},
                          {1536,
                           {0xc0b37e7au, 0xc16f7637u, 0xbf9e4d76u, 0x41143550u,
                            0xc114ebb5u, 0xbf43b420u}}};
    for (const auto& item : cases) {
        std::vector<float> data(5 * item.inner + 3);
        uint32_t state = 139;
        for (float& value : data) {
            state = 1664525u * state + 1013904223u;
            const uint32_t raw = (state & 0x807fffffu) | 0x3f000000u;
            std::memcpy(&value, &raw, sizeof(value));
        }
        float output[6];
        ggml_tensor weight{}, input{}, bias{}, result{};
        for (auto* tensor : {&weight, &input, &bias, &result})
            for (auto& extent : tensor->ne) extent = 1;
        weight.ne[0] = input.ne[0] = item.inner;
        weight.ne[1] = result.ne[0] = 3;
        input.ne[1] = result.ne[1] = 2;
        input.data = data.data();
        weight.data = data.data() + 2 * item.inner;
        bias.data = data.data() + 5 * item.inner;
        result.data = output;
        result.src[0] = &weight;
        result.src[1] = &input;
        result.src[2] = &bias;
        ggml_common::source_product(&result, 0, 1, reinterpret_cast<void*>(1));
        for (int i = 0; i < 6; ++i) {
            uint32_t raw;
            std::memcpy(&raw, output + i, sizeof(raw));
            EXPECT_EQ(raw, item.expected[i]) << item.inner << '/' << i;
        }
    }
}

TEST(RfDetrSourceMath, FusedResidualNormalization) {
    // Independent CPU ONNX Runtime 1.28.0 SkipLayerNormalization with zero
    // skip, unit gamma, zero beta and epsilon 1e-5. Hash every output bit.
    for (int columns : {256, 384}) {
        std::vector<float> input(2 * columns), output(input.size());
        uint32_t state = 139;
        for (float& value : input) {
            state = 1664525u * state + 1013904223u;
            const uint32_t raw = (state & 0x807fffffu) | 0x3f000000u;
            std::memcpy(&value, &raw, sizeof(value));
        }
        for (int row = 0; row < 2; ++row)
            aicore::source_math::residual_normalize(
                    input.data() + row * columns, output.data() + row * columns,
                    columns, 1e-5f);
        uint64_t hash = 14695981039346656037ull;
        for (float value : output) {
            uint32_t raw;
            std::memcpy(&raw, &value, sizeof(raw));
            hash = (hash ^ raw) * 1099511628211ull;
        }
        EXPECT_EQ(hash, columns == 256 ? 0x90782da15b15a22dull
                                       : 0xd4fb394b1a2b15e3ull);
    }
}

class RfDetrPreprocess : public ::testing::Test {
protected:
    void SetUp() override {
        rfdetr_status status = RFDETR_ERR_IO;
        image = rfdetr_image_from_rgb_buffer(rgb, 2, 2, &status);
        ASSERT_NE(image, nullptr);
        ASSERT_EQ(status, RFDETR_OK);
    }

    void TearDown() override {
        std::free(data);
        rfdetr_image_free(image);
    }

    const uint8_t rgb[12] = {0,   10,  20,  100, 110, 120,
                             200, 210, 220, 255, 250, 245};
    rfdetr_image* image = nullptr;
    float* data = nullptr;
    int w = 0;
    int h = 0;
};

/* RF-DETR 1.9 preprocessing: float bilinear, align_corners=false,
 * antialias=false, and no intermediate uint8 rounding.
 *
 * This 2x2 -> 3x3 case pins the half-pixel offset, the edge clamping and
 * the planar channel layout, but it does NOT distinguish
 * align_corners=false from align_corners=true: at 2 -> 3 both conventions
 * map the three output columns to source x = 0, 0.5, 1, so every value
 * below is the same either way. The 2x2 -> 4x4 case that follows is the
 * one that separates them. */
TEST_F(RfDetrPreprocess, BilinearThreeByThreePinsPlanarCentersAndClamping) {
    const float mean0[3] = {0.0f, 0.0f, 0.0f};
    const float std1[3] = {1.0f, 1.0f, 1.0f};
    rfdetr_status pp_st = rfdetr_preprocess(
            image, 3, 3, mean0, std1, RfDetrResizeMode::BilinearNoAntialias,
            &data, &w, &h);
    ASSERT_EQ(pp_st, RFDETR_OK);
    ASSERT_NE(data, nullptr);
    ASSERT_EQ(w, 3);
    ASSERT_EQ(h, 3);

    /* Upscaling 2x2 -> 3x3 with half-pixel centers puts the output
     * center exactly between all four source pixels, so it is their
     * unweighted mean. Corners land outside the source centers and clamp
     * to the nearest source pixel. Channels are planar (3x3 = 9 floats
     * each), so the centers are at offsets 4, 13, 22. */
    EXPECT_LE(std::fabs(data[4] - (138.75f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[13] - (145.00f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[22] - (151.25f / 255.0f)), 1e-6f);
    /* Top-middle: mean of the two top pixels, red channel. */
    EXPECT_LE(std::fabs(data[1] - (50.00f / 255.0f)), 1e-6f);
    /* Bottom-right corner clamps to source (1,1), red channel = 255. */
    EXPECT_LE(std::fabs(data[8] - (255.00f / 255.0f)), 1e-6f);
}

/* 2x2 -> 4x4: the case where align_corners=false and align_corners=true
 * actually diverge, so a mix-up cannot pass unnoticed.
 *
 * Correct (align_corners=false, half-pixel centers): scale = 2/4 = 0.5 and
 * src = (i + 0.5) * 0.5 - 0.5, giving src = -0.25, 0.25, 0.75, 1.25 for
 * i = 0..3. The outer two land outside the source pixel centers and clamp,
 * so the sampled positions are effectively 0, 0.25, 0.75, 1.
 * Wrong (align_corners=true): src = i * (2-1)/(4-1) = 0, 1/3, 2/3, 1.
 *
 * Source pixels, (x, y) -> (R, G, B):
 *   (0,0)=(0,10,20)     (1,0)=(100,110,120)
 *   (0,1)=(200,210,220) (1,1)=(255,250,245)
 * Red row 0 is [0, 100], red row 1 is [200, 255]. Along x the weights are
 * clamp / 0.25 / 0.75 / clamp, so red resolves to:
 *   src row 0:            [  0,  25.0000,  75.0000, 100  ]
 *   0.75*row0+0.25*row1:  [ 50,  72.1875, 116.5625, 138.75]
 *   0.25*row0+0.75*row1:  [150, 166.5625, 199.6875, 216.25]
 *   src row 1:            [200, 213.7500, 241.2500, 255  ]
 * Channels are planar with a 4x4 = 16 float stride, so the index of
 * (c, y, x) is c*16 + y*4 + x. */
TEST_F(RfDetrPreprocess, BilinearFourByFourUsesHalfPixelCenters) {
    const float mean0[3] = {0.0f, 0.0f, 0.0f};
    const float std1[3] = {1.0f, 1.0f, 1.0f};
    rfdetr_status pp_st = rfdetr_preprocess(
            image, 4, 4, mean0, std1, RfDetrResizeMode::BilinearNoAntialias,
            &data, &w, &h);
    ASSERT_EQ(pp_st, RFDETR_OK);
    ASSERT_NE(data, nullptr);
    ASSERT_EQ(w, 4);
    ASSERT_EQ(h, 4);

    /* The four discriminating values. Each differs substantially under
     * align_corners=true, so this is what makes the convention testable:
     *   (0,1) red: 25.0000 here vs 33.3333 if align_corners were true
     *   (0,2) red: 75.0000 here vs 66.6667
     *   (1,0) red: 50.0000 here vs 66.6667
     *   (1,1) red: 72.1875 here vs 95.0000 */
    EXPECT_LE(std::fabs(data[1] - (25.0000f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[2] - (75.0000f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[4] - (50.0000f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[5] - (72.1875f / 255.0f)), 1e-6f);
    /* Third row, second column: exercises the other vertical weight. */
    EXPECT_LE(std::fabs(data[9] - (166.5625f / 255.0f)), 1e-6f);
    /* Opposite corners clamp to the nearest source pixel (same under
     * either convention, so these guard clamping, not the convention). */
    EXPECT_LE(std::fabs(data[0] - (0.0000f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[15] - (255.0000f / 255.0f)), 1e-6f);
    /* Green plane (c=1) and blue plane (c=2) confirm the 16-float stride
     * rather than an interleaved or transposed layout. */
    EXPECT_LE(std::fabs(data[17] - (35.0000f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[37] - (90.3125f / 255.0f)), 1e-6f);
}

/* The borrowed-buffer fast path (rfdetr_image_borrow_rgb, no pixel copy)
 * must produce byte-identical output to the owning path above: the
 * bilinear branch reads through rfdetr_image_rgb_data, which is the only
 * accessor that knows about borrowed_rgb. */
TEST_F(RfDetrPreprocess, BorrowedRgbPreservesBilinearValues) {
    rfdetr_image_free(image);
    rfdetr_status status = RFDETR_ERR_IO;
    image = rfdetr_image_borrow_rgb(rgb, 2, 2, &status);
    ASSERT_NE(image, nullptr);
    ASSERT_EQ(status, RFDETR_OK);

    const float mean0[3] = {0.0f, 0.0f, 0.0f};
    const float std1[3] = {1.0f, 1.0f, 1.0f};
    rfdetr_status pp_st = rfdetr_preprocess(
            image, 4, 4, mean0, std1, RfDetrResizeMode::BilinearNoAntialias,
            &data, &w, &h);
    ASSERT_EQ(pp_st, RFDETR_OK);
    ASSERT_NE(data, nullptr);
    ASSERT_EQ(w, 4);
    ASSERT_EQ(h, 4);
    EXPECT_LE(std::fabs(data[5] - (72.1875f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[9] - (166.5625f / 255.0f)), 1e-6f);
    EXPECT_LE(std::fabs(data[37] - (90.3125f / 255.0f)), 1e-6f);
}

/* Legacy path (GGUFs without the resize_mode key): Qt SmoothTransformation
 * has no hand-derivable output, so only sanity-check shape and that the
 * normalization did not kill the signal. */
TEST_F(RfDetrPreprocess, LegacyResizePreservesShapeAndNonzeroSignal) {
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_[3] = {0.229f, 0.224f, 0.225f};
    rfdetr_status pp_st = rfdetr_preprocess(
            image, 56, 56, mean, std_, RfDetrResizeMode::Legacy, &data, &w, &h);
    ASSERT_EQ(pp_st, RFDETR_OK);
    ASSERT_NE(data, nullptr);
    ASSERT_EQ(w, 56);
    ASSERT_EQ(h, 56);

    bool all_zero = true;
    for (int i = 0; i < 56 * 56 * 3 && all_zero; ++i) {
        if (data[i] != 0.0f) all_zero = false;
    }
    EXPECT_FALSE(all_zero);
}

TEST_F(RfDetrPreprocess, PillowResizeRoundsEachUint8Pass) {
    // Pillow 13 Image.resize(BILINEAR), RGB 2x2 -> 3x3. The centre is
    // (139,145,152), distinct from unrounded float bilinear interpolation.
    const uint8_t expected[27] = {0,   10,  20,  50,  60,  70,  100, 110, 120,
                                  100, 110, 120, 139, 145, 152, 178, 180, 183,
                                  200, 210, 220, 228, 230, 233, 255, 250, 245};
    const float mean[3] = {0, 0, 0};
    const float stddev[3] = {1, 1, 1};
    ASSERT_EQ(rfdetr_preprocess(image, 3, 3, mean, stddev,
                                RfDetrResizeMode::PilBilinear, &data, &w, &h),
              RFDETR_OK);
    ASSERT_NE(data, nullptr);
    for (int c = 0; c < 3; ++c)
        for (int p = 0; p < 9; ++p)
            EXPECT_FLOAT_EQ(data[c * 9 + p], expected[p * 3 + c] / 255.0f);
}

TEST(RfDetrPostprocess, SourceTopkRetainsMultipleClassesAndUnclippedBoxes) {
    const float logits[4] = {3, 2, 1, 0};
    const float boxes[8] = {.05f, .5f, .2f, .2f, .7f, .5f, .2f, .2f};
    rfdetr_detection* detections = nullptr;
    size_t count = 0;
    rfdetr_select_detections(logits, boxes, 2, 2, .1f, 3, nullptr, 0, 100, 100,
                             &detections, &count,
                             RfDetrPostprocessMode::XAnyLabeling);
    ASSERT_EQ(count, 3u);
    EXPECT_EQ(detections[0].class_id, 0u);
    EXPECT_EQ(detections[1].class_id, 1u);
    EXPECT_FLOAT_EQ(detections[0].x1, -5.0f);
    EXPECT_FLOAT_EQ(detections[1].x1, -5.0f);
    rfdetr_detections_free(detections, count);
    // Filtering follows the unfiltered top-k, as in the source adapter.
    const uint32_t filter[] = {1};
    rfdetr_select_detections(logits, boxes, 2, 2, .1f, 3, filter, 1, 100, 100,
                             &detections, &count,
                             RfDetrPostprocessMode::XAnyLabeling);
    ASSERT_EQ(count, 1u);
    EXPECT_EQ(detections[0].class_id, 1u);
    rfdetr_detections_free(detections, count);
    rfdetr_select_detections(logits, boxes, 2, 2, .1f, 3, nullptr, 0, 100, 100,
                             &detections, &count);
    ASSERT_EQ(count, 2u);
    EXPECT_FLOAT_EQ(detections[0].x1, 0.0f);
    rfdetr_detections_free(detections, count);
}

TEST(RfDetrPostprocess,
     SourceMasksKeepQueryIdentityAndResizeFloatBeforeThreshold) {
    const float logits[] = {3, 2, 1, 0};
    const float boxes[] = {.5f, .5f, .2f, .2f, .7f, .5f, .2f, .2f};
    const float masks[] = {-4, 2, 3, -1, -1, -1, -1, -1};
    // Pillow 13 Image.fromarray(mode-F 2x2).resize((5,3)) > 0.
    const uint8_t expected[] = {0,   0,   0,   255, 255, 0, 0, 0,
                                255, 255, 255, 255, 255, 0, 0};
    rfdetr_detection* detections = nullptr;
    size_t count = 0;
    rfdetr_select_detections_with_masks(
            logits, boxes, masks, 2, 2, .5f, 2, 2, .1f, 3, nullptr, 0, 5, 3,
            &detections, &count, RfDetrPostprocessMode::XAnyLabeling);
    ASSERT_EQ(count, 3u);
    for (size_t i = 0; i < count; ++i) {
        ASSERT_NE(detections[i].mask, nullptr);
        EXPECT_EQ(detections[i].mask_width, 5);
        EXPECT_EQ(detections[i].mask_height, 3);
        for (size_t p = 0; p < 15; ++p)
            EXPECT_EQ(detections[i].mask[p], i < 2 ? expected[p] : 0);
    }
    rfdetr_detections_free(detections, count);
}
