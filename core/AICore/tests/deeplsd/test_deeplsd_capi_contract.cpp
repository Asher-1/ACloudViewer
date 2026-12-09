// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "aicore/deeplsd_capi.h"

TEST(DeeplsdCApiContract, AbiAndNullReleaseLoadQueries) {
    EXPECT_GE(aicore_deeplsd_abi_version(), 1);

    aicore_deeplsd_free(nullptr);
    aicore_deeplsd_options_free(nullptr);
    aicore_deeplsd_free_buffer(nullptr);

    EXPECT_EQ(aicore_deeplsd_load_opts(nullptr, nullptr), nullptr);
    EXPECT_EQ(aicore_deeplsd_is_ready(nullptr), 0);
    EXPECT_NE(aicore_deeplsd_info_json(nullptr), nullptr);
}

TEST(DeeplsdCApiContract, OptionsLifecycle) {
    aicore_deeplsd_options* opts = aicore_deeplsd_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_deeplsd_options_set_device(opts, "cpu");
    aicore_deeplsd_options_set_threads(opts, 1);
    aicore_deeplsd_options_free(opts);
}

TEST(DeeplsdCApiContract, NullGrayAndImageViewExtractionFails) {
    float* df = nullptr;
    float* ang = nullptr;
    int32_t w = 0;
    int32_t h = 0;
    EXPECT_NE(aicore_deeplsd_extract_gray(nullptr, nullptr, 0, 0, 0, &df, &ang,
                                          &w, &h),
              0);
    /* F-01 batch A: image_view entry is NULL-safe. */
    EXPECT_NE(aicore_deeplsd_extract_image_view(nullptr, nullptr, &df, &ang, &w,
                                                &h),
              0);
}

TEST(DeeplsdCApiContract, NullQuantizationAndCpuWarmup) {
    EXPECT_NE(aicore_deeplsd_quantize(nullptr, nullptr, nullptr), 0);
    EXPECT_EQ(aicore_deeplsd_warmup_backend("cpu"), 0);
}

TEST(DeeplsdCApiContract, OwnedModelCacheDirectory) {
    char* dir = aicore_deeplsd_model_cache_dir();
    EXPECT_TRUE(dir != nullptr && std::strlen(dir) > 0);
    aicore_deeplsd_free_buffer(dir);
}

TEST(DeeplsdCApiContract, Q8PreservesSensitiveBlockWithoutChangingF16) {
    const auto stem = std::filesystem::temp_directory_path() /
                      ("aicore-deeplsd-quantize-" +
                       std::to_string(std::chrono::steady_clock::now()
                                              .time_since_epoch()
                                              .count()));
    struct Files {
        std::filesystem::path input, output;
        ~Files() {
            std::error_code error;
            std::filesystem::remove(input, error);
            std::filesystem::remove(output, error);
        }
    } files{stem, stem};
    files.input += ".input";
    files.output += ".output";
    const std::array<std::string, 3> names = {
            "backbone_block1_conv1_0_weight", "backbone_block2_conv1_0_weight",
            "backbone_block10_conv1_0_weight"};
    std::array<float, 32> weights;
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = 0.1f + static_cast<float>(i) * 0.03f;
    }
    {
        std::ofstream input(files.input, std::ios::binary);
        const auto write = [&](auto value) {
            input.write(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        write(uint32_t{0x46554747});
        write(uint32_t{1});
        write(uint64_t{names.size()});
        write(uint64_t{0});
        for (const auto& name : names) {
            write(uint64_t{name.size()});
            input.write(name.data(), name.size());
            write(uint32_t{0});
            write(uint32_t{2});
            write(uint64_t{32});
            write(uint64_t{1});
            input.write(reinterpret_cast<const char*>(weights.data()),
                        sizeof(weights));
        }
        ASSERT_TRUE(input.good());
    }
    for (const char* type : {"q8_0", "Q8_0", "f16"}) {
        SCOPED_TRACE(type);
        ASSERT_EQ(
                aicore_deeplsd_quantize(files.input.u8string().c_str(),
                                        files.output.u8string().c_str(), type),
                0);
        std::ifstream output(files.output, std::ios::binary);
        output.seekg(24);
        const auto read = [&](auto* value) {
            output.read(reinterpret_cast<char*>(value), sizeof(*value));
        };
        for (size_t index = 0; index < names.size(); ++index) {
            uint64_t length = 0, row = 0, columns = 0;
            uint32_t dtype = 0, dimensions = 0;
            read(&length);
            ASSERT_EQ(length, names[index].size());
            std::string name(length, '\0');
            output.read(name.data(), length);
            EXPECT_EQ(name, names[index]);
            read(&dtype);
            read(&dimensions);
            read(&row);
            read(&columns);
            ASSERT_EQ(dimensions, 2u);
            ASSERT_EQ(row, 32u);
            ASSERT_EQ(columns, 1u);
            const uint32_t expected = type[0] == 'f' ? 1 : (index == 0 ? 0 : 2);
            ASSERT_EQ(dtype, expected);
            std::vector<char> bytes(dtype == 0 ? 128 : (dtype == 1 ? 64 : 34));
            output.read(bytes.data(), bytes.size());
            ASSERT_TRUE(output.good());
            if (dtype == 0) {
                EXPECT_EQ(std::memcmp(bytes.data(), weights.data(),
                                      sizeof(weights)),
                          0);
            }
        }
        EXPECT_EQ(output.peek(), std::char_traits<char>::eof());
    }
}
