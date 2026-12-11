// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QTemporaryDir>
#include <cstring>
#include <memory>
#include <utility>

#include "gguf.h"
#include "tasks/rmbg/rmbg_preprocess.hpp"
#include "tasks/rmbg/swin_backbone.hpp"

TEST(RmbgPreprocess, BiRefNetUsesPillowInputWithBorrowedPaddedRows) {
    std::vector<uint8_t> pixels(11 * 17, 211);
    for (int y = 0; y < 11; ++y)
        for (int x = 0; x < 12; ++x)
            pixels[y * 17 + x] = ((y * 12 + x) * 73 + 19) % 256;
    const auto original = pixels;
    const aicore_image_view view{pixels.data(), 4, 11, 17, AICORE_IMAGE_RGB8};
    const float mean[] = {0.f, 0.f, 0.f}, std[] = {1.f, 1.f, 1.f};
    std::vector<float> input;
    std::vector<uint8_t> rgba;
    std::string error;
    int width = 0, height = 0;
    ASSERT_TRUE(rmbg::decode_preprocess_view(view, 3, mean, std, rgba, width,
                                             height, input, error, true));
    EXPECT_EQ(width, 4);
    EXPECT_EQ(height, 11);
    EXPECT_EQ(pixels, original);
    ASSERT_EQ(input.size(), 27u);
    // Pillow 13.0.0 RGB bilinear 4x11 -> 3x3 (uint8 intermediate).
    const uint8_t expected[] = {136, 113, 128, 128, 117, 135, 114, 141, 105,
                                108, 124, 124, 120, 121, 113, 131, 104, 128,
                                125, 112, 117, 112, 104, 130, 103, 127, 96};
    for (int i = 0; i < 9; ++i)
        for (int c = 0; c < 3; ++c)
            EXPECT_FLOAT_EQ(input[c * 9 + i], expected[i * 3 + c] / 255.f);
}

TEST(RmbgPreprocess, BiRefNetQuantizesBeforePillowBicubicAlphaResize) {
    std::vector<float> alpha(44);
    for (size_t i = 0; i < alpha.size(); ++i)
        alpha[i] = ((i * 73 + 19) % 256) / 255.f;
    std::vector<uint8_t> actual;
    std::string error;
    ASSERT_TRUE(rmbg::upsample_alpha(alpha, 4, 11, 7, 5, actual, error, false,
                                     true));
    // Pillow 13.0.0 ToPILImage(float alpha).resize((7, 5)), default bicubic.
    const std::vector<uint8_t> expected{
            36,  61,  109, 168, 199, 141, 104, 113, 147, 198, 157, 98,
            78,  71,  211, 167, 91,  69,  83,  144, 179, 72,  74,  86,
            136, 179, 161, 147, 87,  118, 170, 167, 135, 77,  44};
    EXPECT_EQ(actual, expected);
    // The explicit BRIA normalization option retains precedence over the
    // model's default output policy, including its constant-matte behavior.
    ASSERT_TRUE(rmbg::upsample_alpha(std::vector<float>(44, .5f), 4, 11, 7, 5,
                                     actual, error, true, true));
    EXPECT_EQ(actual, std::vector<uint8_t>(35, 0));
}

TEST(RmbgWeights, ResidualFormatReconstructsBeforeBackendUpload) {
    QTemporaryDir directory;
    ASSERT_TRUE(directory.isValid());
    const auto path = directory.filePath("residual.gguf").toStdString();
    // Independent block values: Q8 d=1/8, signed lanes -16..15;
    // Q4 d=1/1024, first 16 lanes +1 and last 16 lanes -1.
    auto write = [&](bool metadata, int residual_rows) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
                ggml_init({4096, nullptr, false}), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
                gguf_init_empty(), gguf_free);
        auto *base = ggml_new_tensor_2d(context.get(), GGML_TYPE_Q8_0, 32, 1);
        ggml_set_name(base, "test_weight");
        auto *bytes = static_cast<uint8_t *>(base->data);
        const auto scale = ggml_fp32_to_fp16(.125f);
        std::memcpy(bytes, &scale, 2);
        for (int i = 0; i < 32; ++i) bytes[2 + i] = uint8_t(i - 16);
        gguf_add_tensor(file.get(), base);
        if (metadata)
            gguf_set_val_str(file.get(), "rmbg.weight_format",
                             "q8_0+q4_0-residual-v1");
        if (residual_rows) {
            auto *residual = ggml_new_tensor_2d(context.get(), GGML_TYPE_Q4_0,
                                                32, residual_rows);
            ggml_set_name(residual, "test_weight.residual");
            std::memset(residual->data, 0, ggml_nbytes(residual));
            bytes = static_cast<uint8_t *>(residual->data);
            const auto delta_scale = ggml_fp32_to_fp16(1.f / 1024);
            std::memcpy(bytes, &delta_scale, 2);
            std::memset(bytes + 2, 0x79, 16);
            gguf_add_tensor(file.get(), residual);
        }
        return gguf_write_to_file(file.get(), path.c_str(), false);
    };
    ASSERT_TRUE(write(true, 1));
    rmbg::WeightMap weights;
    std::string error;
    ASSERT_TRUE(weights.load_gguf(path.c_str(), error)) << error;
    ASSERT_EQ(weights.get_tensor("test_weight")->type, GGML_TYPE_F32);
    EXPECT_EQ(weights.get_tensor("test_weight.residual"), nullptr);
    const auto *values = weights.get_f32("test_weight");
    ASSERT_NE(values, nullptr);
    ASSERT_EQ(values->size(), 32u);
    for (int i = 0; i < 32; ++i)
        EXPECT_FLOAT_EQ((*values)[i],
                        (i - 16) * .125f + (i < 16 ? 1.f : -1.f) / 1024);
    for (const auto &invalid :
         {std::make_pair(true, 0), std::make_pair(true, 2),
          std::make_pair(false, 1)}) {
        ASSERT_TRUE(write(invalid.first, invalid.second));
        EXPECT_FALSE(weights.load_gguf(path.c_str(), error));
        EXPECT_NE(error.find("residual"), std::string::npos);
    }
    // Legacy Q8 files retain their original, uncorrected semantics.
    ASSERT_TRUE(write(false, 0));
    ASSERT_TRUE(weights.load_gguf(path.c_str(), error)) << error;
    EXPECT_EQ(weights.get_tensor("test_weight")->type, GGML_TYPE_Q8_0);
    EXPECT_FLOAT_EQ(weights.get_f32("test_weight")->at(0), -2.f);
}
