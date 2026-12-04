// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// RMBG-2.0 C API contract test — fast, no GGUF assets required. Covers ABI,
// options lifecycle, error paths, model catalog and device enumeration.

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "aicore/rmbg_capi.h"

namespace {
// The math profile must reach ggml through graph-level marks, never through
// process environment variables: the former RMBG_VK_* bridge leaked into
// unrelated tasks in the same process (e.g. qTrellis DINO on coopmat2).
const char* const kProfileEnvKeys[] = {
        "RMBG_VK_COOPMAT_MATMUL", "RMBG_VK_SCALAR_DIRECT_CONV",
        "RMBG_CUDA_CONV_TF32", "GGML_VK_DISABLE_F16"};

std::string profile_env_snapshot() {
    std::string snapshot;
    for (const char* key : kProfileEnvKeys) {
        const char* value = std::getenv(key);
        snapshot += key;
        snapshot += value ? std::string("=") + value : "=<unset>";
        snapshot += ";";
    }
    return snapshot;
}
}  // namespace

class RmbgCApiContract : public ::testing::Test {
protected:
    void SetUp() override { env_before_ = profile_env_snapshot(); }
    void TearDown() override {
        // Options must reach the graph without changing process-wide settings.
        EXPECT_EQ(profile_env_snapshot(), env_before_);
    }

private:
    std::string env_before_;
};

TEST_F(RmbgCApiContract, AbiAndNullReleaseQueries) {
    EXPECT_GE(aicore_rmbg_abi_version(), 3);

    // Null-safe teardown / lifecycle.
    aicore_rmbg_free(nullptr);
    aicore_rmbg_options_free(nullptr);
    aicore_rmbg_free_buffer(nullptr);
    aicore_rmbg_free_buffer(nullptr);

    EXPECT_EQ(aicore_rmbg_load_opts(nullptr, nullptr), nullptr);
    EXPECT_EQ(aicore_rmbg_is_ready(nullptr), 0);
    EXPECT_EQ(aicore_rmbg_last_error(nullptr), nullptr);
    aicore_rmbg_timings timings{};
    EXPECT_EQ(aicore_rmbg_last_timings(nullptr, &timings), -1);
    EXPECT_EQ(aicore_rmbg_last_timings(nullptr, nullptr), -1);
}

TEST_F(RmbgCApiContract, OptionsFailedLoadAndInferenceOutputOwnership) {
    aicore_rmbg_timings timings{};
    // Options lifecycle.
    aicore_rmbg_options* opts = aicore_rmbg_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_rmbg_options_set_device(opts, "cpu");
    aicore_rmbg_options_set_threads(opts, 1);
    aicore_rmbg_options_set_normalized_linear_matting(opts, 1);
    aicore_rmbg_options_set_normalized_linear_matting(nullptr, 1);
    // Fine-tuning switches must be no-ops on NULL and accept valid values.
    aicore_rmbg_options_set_math_profile(opts, "fast");
    aicore_rmbg_options_set_cuda_f16_gemm(opts, 1);
    aicore_rmbg_options_set_cuda_f16_min_stage(opts, 2);
    aicore_rmbg_options_set_cuda_nn_gemm(opts, 1);
    aicore_rmbg_options_set_vulkan_qkv_layout(opts, 1);
    aicore_rmbg_options_set_vulkan_deform_project(opts, "on");
    aicore_rmbg_options_set_vulkan_flash_attn(opts, "scalar");
    aicore_rmbg_options_set_math_profile(nullptr, "fast");
    aicore_rmbg_options_set_cuda_f16_gemm(nullptr, 1);
    aicore_rmbg_options_set_cuda_f16_min_stage(nullptr, 2);
    aicore_rmbg_options_set_cuda_nn_gemm(nullptr, 1);
    aicore_rmbg_options_set_vulkan_qkv_layout(nullptr, 1);
    aicore_rmbg_options_set_vulkan_deform_project(nullptr, "on");
    aicore_rmbg_options_set_vulkan_flash_attn(nullptr, "scalar");

    // Loading a nonexistent file must fail cleanly and report an error.
    aicore_rmbg_ctx* ctx =
            aicore_rmbg_load_opts("/nonexistent/rmbg.gguf", opts);
    EXPECT_NE(ctx, nullptr);  // ctx is allocated; model inside is null
    EXPECT_EQ(aicore_rmbg_is_ready(ctx), 0);
    EXPECT_NE(aicore_rmbg_last_error(ctx), nullptr);
    EXPECT_EQ(aicore_rmbg_last_timings(ctx, &timings), -1);

    uint8_t* png = nullptr;
    int png_len = 0;
    EXPECT_EQ(aicore_rmbg_remove_background_path(ctx, "/nonexistent/image.png",
                                                 &png, &png_len),
              -1);
    EXPECT_TRUE(png == nullptr && png_len == 0);

    static const uint8_t kRgb[3 * 3 * 3] = {
            255, 0,   0, 0,   255, 0,   0,   0,  255, 255, 255, 0,  0, 255,
            255, 255, 0, 255, 128, 128, 128, 64, 64,  64,  32,  32, 32};
    EXPECT_EQ(
            aicore_rmbg_remove_background_rgb(ctx, kRgb, 3, 3, &png, &png_len),
            -1);
    const aicore_image_view padded_rgb{kRgb, 2, 3, 9, AICORE_IMAGE_RGB8};
    EXPECT_EQ(aicore_rmbg_remove_background_image_view(ctx, &padded_rgb, &png,
                                                       &png_len),
              -1);

    uint8_t* alpha = nullptr;
    int32_t aw = 0;
    int32_t ah = 0;
    EXPECT_EQ(aicore_rmbg_alpha_mat_rgb(ctx, kRgb, 3, 3, &alpha, &aw, &ah), -1);
    EXPECT_EQ(aicore_rmbg_alpha_mat_image_view(ctx, &padded_rgb, &alpha, &aw,
                                               &ah),
              -1);

    // Raw-RGBA variant: same failure contract as the PNG path, plus output
    // pointers must be zeroed on failure.
    uint8_t* rgba = nullptr;
    int32_t rw = 0, rh = 0;
    int rlen = 0;
    EXPECT_EQ(aicore_rmbg_remove_background_rgba(ctx, kRgb, 3, 3, &rgba, &rw,
                                                 &rh, &rlen),
              -1);
    EXPECT_EQ(aicore_rmbg_remove_background_rgba_image_view(
                      ctx, &padded_rgb, &rgba, &rw, &rh, &rlen),
              -1);
    EXPECT_TRUE(rgba == nullptr && rw == 0 && rh == 0 && rlen == 0);
    aicore_rmbg_free(ctx);
    ctx = nullptr;
    aicore_rmbg_options_free(opts);

    // Null guards on inference entry points.
    EXPECT_EQ(aicore_rmbg_remove_background_rgb(nullptr, kRgb, 3, 3, &png,
                                                &png_len),
              -1);
    EXPECT_EQ(aicore_rmbg_remove_background_rgb(ctx, nullptr, 0, 0, &png,
                                                &png_len),
              -1);
    EXPECT_EQ(aicore_rmbg_alpha_mat_rgb(nullptr, kRgb, 3, 3, &alpha, &aw, &ah),
              -1);
    EXPECT_EQ(aicore_rmbg_remove_background_rgba(nullptr, kRgb, 3, 3, &rgba,
                                                 &rw, &rh, &rlen),
              -1);
    // Both pointers null: the parameter guard fires on rgb before any ctx
    // dereference (pass nullptr explicitly — the ctx above is already freed).
    EXPECT_EQ(aicore_rmbg_remove_background_rgba(nullptr, nullptr, 0, 0, &rgba,
                                                 &rw, &rh, &rlen),
              -1);
    EXPECT_EQ(aicore_rmbg_remove_background_image_view(nullptr, &padded_rgb,
                                                       &png, &png_len),
              -1);
    EXPECT_EQ(aicore_rmbg_remove_background_rgba_image_view(
                      nullptr, &padded_rgb, &rgba, &rw, &rh, &rlen),
              -1);
    EXPECT_EQ(aicore_rmbg_alpha_mat_image_view(nullptr, &padded_rgb, &alpha,
                                               &aw, &ah),
              -1);
}

TEST_F(RmbgCApiContract, PublishedCatalogHasThreeQuantizations) {
    // Model catalog contract.
    // 3 quantized variants: f32, f16, q8 (must match the trellis2-ggml
    // release assets; rmbg_q8_0.gguf / rmbg_q4_K.gguf do not exist).
    EXPECT_EQ(aicore_rmbg_model_count(), 6);
    static const char* kExpectedFilenames[] = {"rmbg_f32.gguf", "rmbg_f16.gguf",
                                               "rmbg_q8.gguf"};
    for (int i = 0; i < 3; ++i) {
        const aicore_rmbg_model_entry* e = aicore_rmbg_model_at(i);
        EXPECT_TRUE(e != nullptr && e->filename != nullptr &&
                    std::strcmp(e->filename, kExpectedFilenames[i]) == 0 &&
                    e->download_url != nullptr && e->display_name != nullptr &&
                    e->quant_note != nullptr && e->license_note != nullptr);
    }
    EXPECT_EQ(aicore_rmbg_model_at(-1), nullptr);
    static const char* kSourceFilenames[] = {
            "bria-rmbg-1.4-source-f32.gguf", "bria-rmbg-2.0-source-f32.gguf",
            "bria-rmbg-2.0-source-dynamic-u8.gguf"};
    for (int i = 0; i < 3; ++i) {
        const auto* source = aicore_rmbg_model_at(3 + i);
        ASSERT_NE(source, nullptr);
        EXPECT_STREQ(source->filename, kSourceFilenames[i]);
        if (i == 0) {
            EXPECT_EQ(source->download_url, nullptr);
        } else {
            ASSERT_NE(source->download_url, nullptr);
            EXPECT_NE(std::strstr(source->download_url,
                                  "https://huggingface.co/Asher-1/"
                                  "RMBG-2.0-GGUF/resolve/"),
                      nullptr);
            EXPECT_NE(std::strstr(source->download_url, kSourceFilenames[i]),
                      nullptr);
        }
        EXPECT_NE(aicore_rmbg_model_by_filename(kSourceFilenames[i]), nullptr);
    }
    EXPECT_EQ(aicore_rmbg_model_at(6), nullptr);
    EXPECT_NE(aicore_rmbg_model_by_filename("rmbg_f16.gguf"), nullptr);
    EXPECT_NE(aicore_rmbg_model_by_filename("rmbg_f32.gguf"), nullptr);
    EXPECT_NE(aicore_rmbg_model_by_filename("rmbg_q8.gguf"), nullptr);
    EXPECT_EQ(aicore_rmbg_model_by_filename("nope.gguf"), nullptr);
    EXPECT_TRUE(aicore_rmbg_model_download_base() != nullptr &&
                std::strstr(aicore_rmbg_model_download_base(),
                            "trellis2-ggml") != nullptr);
}

TEST_F(RmbgCApiContract, CpuWarmupAndOwnedCacheDirectory) {
    // Device enumeration / warmup.
    EXPECT_EQ(aicore_rmbg_warmup_backend("cpu"), 0);

    char* dir = aicore_rmbg_model_cache_dir();
    EXPECT_TRUE(dir != nullptr && std::strlen(dir) > 0);
    aicore_rmbg_free_buffer(dir);
}

TEST_F(RmbgCApiContract, ShutdownIsIdempotent) {
    // Shutdown is idempotent and must not disturb later warmups.
    aicore_rmbg_shutdown();
    aicore_rmbg_shutdown();
}
