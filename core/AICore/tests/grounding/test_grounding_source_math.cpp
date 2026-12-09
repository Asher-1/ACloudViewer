// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common/source_math.hpp"

namespace {
using namespace aicore;
uint32_t bits(float value) {
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

// Golden values captured after full source-graph optimization, with unchanged
// final outputs, from upstream revision
// 52017c623014d5c8f23bce90761d9f1df9a8a9e1. Source ONNX SHA-256: SwinT:
// e31ff941eab79c26b038d35e6cf3fb948242bfeabec8533f421c3edfa58c3430 SwinB:
// 52395262ad790d15e83c8073c332332063b3e0b5e63fa82825e1fdbaaf113061. These
// packets expose rounding differences amplified by dynamic quantization.

TEST(GroundingSourceMath, QuantizedSourceLayerNormReduction) {
    // Independent CPU ONNX Runtime 1.28 LayerNormalization outputs, captured
    // with unit scale and zero bias. Cover both SAM-HQ and Grounding widths.
    struct Case {
        int columns;
        float epsilon;
        uint64_t hash;
    };
    const Case cases[] = {{64, 1e-6f, 0xb47423421c6f7998ull},
                          {256, 1e-6f, 0x459f82492e88b4c0ull},
                          {768, 1e-5f, 0xe8346a150d2e2923ull},
                          {1024, 1e-6f, 0x8c2b85ea132ee894ull}};
    for (const auto& item : cases) {
        std::vector<float> input(item.columns * 2), output(input.size());
        uint32_t state = 139;
        for (float& value : input) {
            state = 1664525u * state + 1013904223u;
            const uint32_t bits = (state & 0x807fffffu) | 0x3f000000u;
            std::memcpy(&value, &bits, sizeof(value));
        }
        for (int row = 0; row < 2; ++row)
            source_math::welford_normalize(input.data() + row * item.columns,
                                           output.data() + row * item.columns,
                                           item.columns, item.epsilon);
        uint64_t hash = 14695981039346656037ull;
        for (float value : output) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            hash = (hash ^ bits) * 1099511628211ull;
        }
        EXPECT_EQ(hash, item.hash) << item.columns;
    }
}

TEST(GroundingSourceMath, FusedAffineLayerNormReduction) {
    // Independent CPU ONNX Runtime 1.32.0 LayerNormalization outputs,
    // optimization disabled, with non-unit scale and nonzero bias. These
    // widths/epsilons cover the original RMBG and ViT-H source encoders.
    struct Case {
        int columns;
        float epsilon;
        uint64_t hash;
    };
    const Case cases[] = {{64, 1e-5f, 0xa4d4d3de1a3cb76dull},
                          {1024, 1e-5f, 0x9f9cafae25e8b479ull},
                          {1280, 1e-6f, 0xcf9d7a9b64adf6b9ull}};
    for (const auto& item : cases) {
        std::vector<float> input(item.columns * 2), output(input.size()),
                scale(item.columns), bias(item.columns);
        uint32_t state = 139;
        for (auto* values : {&input, &scale, &bias})
            for (float& value : *values) {
                state = 1664525u * state + 1013904223u;
                const uint32_t raw = (state & 0x807fffffu) | 0x3f000000u;
                std::memcpy(&value, &raw, sizeof(value));
            }
        for (int row = 0; row < 2; ++row)
            source_math::affine_normalize(input.data() + row * item.columns,
                                          output.data() + row * item.columns,
                                          scale.data(), bias.data(),
                                          item.columns, item.epsilon);
        uint64_t hash = 14695981039346656037ull;
        for (float value : output)
            hash = (hash ^ bits(value)) * 1099511628211ull;
        EXPECT_EQ(hash, item.hash) << item.columns;
    }
}

TEST(GroundingSourceMath, DecoderLogisticPacket) {
    const float input[] = {-0x1.1b02b60000000p+0f, -0x1.b4a00a0000000p+0f,
                           -0x1.41213a0000000p+1f, -0x1.2e34040000000p+1f,
                           -0x1.df90540000000p+1f, -0x1.b367720000000p+0f,
                           -0x1.b7ad860000000p+0f, -0x1.0dd8440000000p+1f,
                           -0x1.01a3dc0000000p+2f, -0x1.c21afe0000000p+1f,
                           -0x1.3a51be0000000p+1f, -0x1.fa1f420000000p+1f,
                           -0x1.15139e0000000p+1f, -0x1.aa998e0000000p+1f,
                           -0x1.7659bc0000000p+0f, -0x1.122d340000000p+1f};
    const uint32_t expected[] = {
            0x3e7ead8cu, 0x3e1d6de8u, 0x3d9a1854u, 0x3db088bcu,
            0x3cbcdbc0u, 0x3e1e10dau, 0x3e1bd8e2u, 0x3dddcf88u,
            0x3c8fae30u, 0x3cec5250u, 0x3da1d9b8u, 0x3c9a2300u,
            0x3dd2e178u, 0x3d0d28a8u, 0x3e40a12au, 0x3dd73494u};
    float output[16];
    source_math::logistic(input, output, 16);
    for (int i = 0; i < 16; ++i) EXPECT_EQ(bits(output[i]), expected[i]) << i;

    // Independent ONNX Runtime 1.28.0 Sigmoid outputs. Saturated scores tie
    // at zero, which makes SAM2's first-mask selection observable.
    float saturated[] = {-80.f, -25.f, -20.f, -18.f, -17.f,
                         -16.f, -15.f, -14.f, -13.f, -10.f};
    const uint32_t saturated_expected[] = {
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x33c00000u,
            0x33800000u, 0x34c00000u, 0x35500000u, 0x36160000u, 0x383e6000u};
    source_math::logistic(saturated, saturated, 10);
    for (int i = 0; i < 10; ++i)
        EXPECT_EQ(bits(saturated[i]), saturated_expected[i]) << i;
}

TEST(GroundingSourceMath, ProposalLogPacketBoundaries) {
    // Independent CPU ONNX Runtime 1.28.0 Log outputs with optimizations
    // disabled. The logical block lengths are for 1, 4, and 16 threads.
    // Packed results have fixed bits; partial packets use the host's logf.
    struct Case {
        int count;
        int block[3];
        uint64_t packet_hash[3];
    };
    const Case cases[] = {
            {5,
             {5, 5, 5},
             {0x197278eab272a173, 0x197278eab272a173, 0x197278eab272a173}},
            {30001,
             {30001, 2501, 2442},
             {0x5203b010f79f1e1d, 0x3ac3c6b8627a8ecf, 0xdd6e243febe44265}},
            {79788,
             {79788, 4987, 2494},
             {0xf6532251ed600176, 0x6d0af385ada8945e, 0xd038587c3da0df25}},
    };
    const int threads[] = {1, 4, 16};
    for (const auto& item : cases) {
        std::vector<float> input(item.count), output(item.count);
        uint32_t state = 139;
        for (float& value : input) {
            state = 1664525u * state + 1013904223u;
            const uint32_t raw = 0x3f000000u | (state >> 9);
            std::memcpy(&value, &raw, sizeof(value));
        }
        for (int i = 0; i < 3; ++i) {
            SCOPED_TRACE(::testing::Message()
                         << item.count << '/' << threads[i]);
            source_math::log_rows(input.data(), output.data(), item.count,
                                  threads[i]);
            uint64_t hash = 14695981039346656037ull;
            const int block = item.block[i];
            for (int j = 0; j < item.count; ++j) {
                const int first = j / block * block;
                const int last = std::min(first + block, item.count);
                const int packet = j / 4 * 4;
                if (packet < first || packet + 4 > last) {
                    EXPECT_EQ(bits(output[j]), bits(std::log(input[j]))) << j;
                } else {
                    hash = (hash ^ bits(output[j])) * 1099511628211ull;
                }
            }
            EXPECT_EQ(hash, item.packet_hash[i]);
            // Proposal initialization uses the same buffer for input/output.
            auto inplace = input;
            source_math::log_rows(inplace.data(), inplace.data(), item.count,
                                  threads[i]);
            EXPECT_EQ(0, std::memcmp(inplace.data(), output.data(),
                                     output.size() * sizeof(float)));
        }
    }
}

TEST(GroundingSourceMath, DeformableAllLevelsReduction) {
    const float input[] = {0x1.061e6e0000000p-6f,
                           0x0.0p+0f,
                           0x1.d47f7c0000000p-12f,
                           0x1.7a3d240000000p-11f,
                           -0x1.a650a40000000p-19f,
                           0x1.aca2820000000p-14f,
                           0x1.be9d440000000p-13f,
                           0x0.0p+0f,
                           0x1.59ba840000000p-9f,
                           -0x1.132dae0000000p-8f,
                           0x1.9f7c3c0000000p-7f,
                           -0x1.b3fe560000000p-10f,
                           0x0.0p+0f,
                           -0x1.8bda160000000p-5f,
                           -0x1.5fd4ac0000000p-4f,
                           -0x1.ac62140000000p-4f,
                           0x1.fa49960000000p-9f,
                           0x0.0p+0f,
                           0x0.0p+0f,
                           0x1.41e16c0000000p-9f,
                           -0x1.800ecc0000000p-19f,
                           0x1.a6060a0000000p-8f,
                           -0x1.5d00140000000p-17f,
                           0x0.0p+0f,
                           0x1.18f6a60000000p-6f,
                           0x1.f58f860000000p-8f,
                           0x1.c124240000000p-8f,
                           0x1.56839a0000000p-9f,
                           0x0.0p+0f,
                           -0x1.ec08520000000p-5f,
                           -0x1.f53f420000000p-5f,
                           0x0.0p+0f,
                           0x1.bf55f40000000p-6f,
                           0x1.173a4e0000000p-7f,
                           0x1.3f0f960000000p-11f,
                           0x1.0e50e80000000p-8f,
                           0x1.9e18fc0000000p-14f,
                           0x1.17dc880000000p-8f,
                           0x1.dc49a80000000p-15f,
                           0x1.10ce780000000p-14f,
                           0x1.f92dda0000000p-11f,
                           -0x1.2df2fc0000000p-7f,
                           0x1.9f46da0000000p-6f,
                           0x1.b35af20000000p-6f,
                           0x0.0p+0f,
                           0x0.0p+0f,
                           -0x1.0de84a0000000p-4f,
                           0x0.0p+0f,
                           0x1.0ab83e0000000p-17f,
                           0x1.12b6a80000000p-19f,
                           0x1.9ce59e0000000p-20f,
                           0x0.0p+0f,
                           0x0.0p+0f,
                           -0x1.73502a0000000p-19f,
                           0x0.0p+0f,
                           0x0.0p+0f,
                           0x1.b93ae00000000p-19f,
                           0x1.95437c0000000p-18f,
                           0x0.0p+0f,
                           0x1.dda93e0000000p-20f,
                           -0x1.0ad4720000000p-11f,
                           0x0.0p+0f,
                           -0x1.4337320000000p-12f,
                           0x0.0p+0f};
    const uint32_t expected[] = {0xbe58f461u, 0xbd98097cu, 0x3cbaf24bu,
                                 0xba51025du};
    float output[4];
    source_math::reduce_rows(input, output, 4, 16);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(bits(output[i]), expected[i]) << i;
}

TEST(GroundingSourceMath, SwinBManualBilinearOrder) {
    struct Sample {
        int x, y;
        float pixels[4], grid[2];
        uint32_t expected;
    };
    const Sample samples[] = {
            {16,
             0,
             {0x1.4740380000000p-1f, 0x1.9ec9580000000p+0f,
              0x1.06ddf00000000p-2f, 0x1.2e7c8a0000000p+1f},
             {-0x1.8d57e60000000p-1f, -0x1.f67ffe0000000p-1f},
             0x3f6857ecu},
            {40,
             0,
             {0x1.b671a20000000p-1f, 0x1.1112500000000p-2f,
              0x1.6039e00000000p+0f, 0x1.6313680000000p-2f},
             {-0x1.ca23400000000p-2f, -0x1.f9c10a0000000p-1f},
             0x3e9f032eu},
            {53,
             1,
             {0x1.d518900000000p+0f, 0x1.0bf24c0000000p+0f,
              -0x1.fdfbd60000000p-3f, 0x1.0c96100000000p+1f},
             {-0x1.2065e00000000p-2f, -0x1.f061d20000000p-1f},
             0x3fc1b853u},
            {55,
             0,
             {0x1.cfbd9c0000000p-2f, 0x1.3900360000000p-3f,
              0x1.a65eec0000000p-2f, 0x1.1fdb880000000p-1f},
             {-0x1.feccc80000000p-3f, -0x1.f4afe40000000p-1f},
             0x3ecff8c9u},
    };
    for (const auto& sample : samples) {
        std::vector<float> image(150 * 100);
        const int offset = sample.y * 150 + sample.x;
        image[offset] = sample.pixels[0];
        image[offset + 1] = sample.pixels[1];
        image[offset + 150] = sample.pixels[2];
        image[offset + 151] = sample.pixels[3];
        float output;
        source_math::grid(image.data(), sample.grid, &output, 150, 100, 1, 1, 1,
                          1, 0, 1, true);
        EXPECT_EQ(bits(output), sample.expected);
    }
}

}  // namespace
