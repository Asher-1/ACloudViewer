// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Shared SkySeg C ABI contract test: versions, NULL safety, error contexts,
// argument validation, and catalog/cache helpers. Model inference is covered
// by the asset-driven GUI/helper tests, not this hermetic contract.

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "aicore/skyseg_capi.h"

TEST(SkysegCApiContract, AbiVersionAndNullSafety) {
    EXPECT_EQ(aicore_skyseg_abi_version(), AICORE_SKYSEG_ABI_VERSION);
    aicore_skyseg_free(nullptr);
    aicore_skyseg_free_string(nullptr);
    EXPECT_EQ(aicore_skyseg_is_ready(nullptr), 0);
    EXPECT_NE(aicore_skyseg_last_error(nullptr), nullptr);
    std::vector<unsigned char> mask(4, 0);
    const unsigned char rgb[12] = {0};
    EXPECT_EQ(aicore_skyseg_non_sky_mask(nullptr, rgb, 2, 2, 6, mask.data()),
              -1);
}

TEST(SkysegCApiContract, MissingModelKeepsErrorContext) {
    aicore_skyseg_ctx* ctx = aicore_skyseg_load("missing_skyseg_contract.gguf");
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(aicore_skyseg_is_ready(ctx), 0);
    EXPECT_GT(std::strlen(aicore_skyseg_last_error(ctx)), 0u);
    std::vector<unsigned char> mask(4, 0);
    const unsigned char rgb[12] = {255, 255, 255, 255, 255, 255,
                                   255, 255, 255, 255, 255, 255};
    EXPECT_EQ(aicore_skyseg_non_sky_mask(ctx, rgb, 2, 2, 6, mask.data()), -1);
    aicore_skyseg_free(ctx);
}

TEST(SkysegCApiContract, NullPathReturnsErrorContext) {
    aicore_skyseg_ctx* ctx = aicore_skyseg_load(nullptr);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(aicore_skyseg_is_ready(ctx), 0);
    EXPECT_GT(std::strlen(aicore_skyseg_last_error(ctx)), 0u);
    aicore_skyseg_free(ctx);
}

TEST(SkysegCApiContract, CatalogAndCacheHelpers) {
    const char* filename = aicore_skyseg_default_filename();
    ASSERT_NE(filename, nullptr);
    EXPECT_GT(std::strlen(filename), 0u);
    const char* url = aicore_skyseg_model_url(filename);
    ASSERT_NE(url, nullptr);
    EXPECT_NE(std::strstr(url, "skyseg"), nullptr);
    EXPECT_GT(aicore_skyseg_model_size_bytes(filename), 0u);
    const char* sha = aicore_skyseg_model_sha256(filename);
    ASSERT_NE(sha, nullptr);
    EXPECT_EQ(std::strlen(sha), 64u);
    // A non-skyseg published file is rejected by the role check.
    EXPECT_EQ(aicore_skyseg_model_url("lingbot-map-f16.gguf"), nullptr);
    EXPECT_EQ(aicore_skyseg_model_size_bytes("missing.gguf"), 0u);
    char* dir = aicore_skyseg_model_cache_dir();
    ASSERT_NE(dir, nullptr);
    EXPECT_GT(std::strlen(dir), 0u);
    aicore_skyseg_free_string(dir);
}
