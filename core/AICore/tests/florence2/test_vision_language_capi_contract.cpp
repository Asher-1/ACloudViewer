// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <cstring>
#include <set>
#include <string>

#include "aicore/vision_language_capi.h"

TEST(VisionLanguageCApi, DefaultsAndNullQueries) {
    const auto options = aicore_vision_language_default_options();
    EXPECT_EQ(options.struct_size, sizeof(options));
    EXPECT_EQ(options.abi_version, AICORE_VISION_LANGUAGE_ABI_VERSION);
    EXPECT_STREQ(options.device, "auto");
    EXPECT_EQ(options.model_path, nullptr);
    const auto request = aicore_vision_language_default_request();
    EXPECT_EQ(request.struct_size, sizeof(request));
    EXPECT_EQ(request.abi_version, AICORE_VISION_LANGUAGE_ABI_VERSION);
    EXPECT_STREQ(request.task, "<CAPTION>");
    EXPECT_EQ(request.max_new_tokens, 1024);
    EXPECT_EQ(request.num_beams, 3);
    EXPECT_EQ(request.has_region, 0);
    EXPECT_FALSE(aicore_vision_language_ready(nullptr));
    EXPECT_STREQ(aicore_vision_language_context_device(nullptr), "");
    EXPECT_GT(std::strlen(aicore_vision_language_last_error(nullptr)), 0u);
    aicore_pipeline_timings timings{};
    EXPECT_EQ(aicore_vision_language_last_pipeline_timings(nullptr, &timings),
              -1);
    aicore_vision_language_free(nullptr);
    aicore_vision_language_result_free(nullptr);
}

TEST(VisionLanguageCApi, InvalidOptionsProduceErrorContexts) {
    for (int mode = 0; mode < 6; ++mode) {
        auto options = aicore_vision_language_default_options();
        options.model_path = "/nonexistent/aicore-florence2-model.gguf";
        options.device = "cpu";
        if (mode == 2) options.struct_size = sizeof(options) - 1;
        if (mode == 3) options.abi_version += 1;
        if (mode == 4) options.model_path = nullptr;
        if (mode == 5) options.model_path = "";
        auto* ctx = aicore_vision_language_create(mode ? &options : nullptr);
        ASSERT_NE(ctx, nullptr);
        EXPECT_FALSE(aicore_vision_language_ready(ctx));
        EXPECT_STREQ(aicore_vision_language_context_device(ctx), "");
        EXPECT_GT(std::strlen(aicore_vision_language_last_error(ctx)), 0u);
        auto* result = reinterpret_cast<aicore_vision_language_result*>(1);
        const auto request = aicore_vision_language_default_request();
        EXPECT_EQ(aicore_vision_language_infer_image(ctx, nullptr, &request,
                                                     &result),
                  -1);
        EXPECT_EQ(result, nullptr);
        aicore_pipeline_timings timings{};
        EXPECT_EQ(aicore_vision_language_last_pipeline_timings(ctx, &timings),
                  -1);
        aicore_vision_language_free(ctx);
    }
}

TEST(VisionLanguageCApi, NullInferenceClearsOutput) {
    auto* result = reinterpret_cast<aicore_vision_language_result*>(1);
    EXPECT_EQ(aicore_vision_language_infer_image(nullptr, nullptr, nullptr,
                                                 &result),
              -1);
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(aicore_vision_language_infer_image(nullptr, nullptr, nullptr,
                                                 nullptr),
              -1);
}

TEST(VisionLanguageCApi, ShutdownIsIdempotent) {
    aicore_vision_language_shutdown();
    aicore_vision_language_shutdown();
}

TEST(VisionLanguageCApi, CatalogIdentitiesAndBounds) {
    std::set<std::string> ids, tokens, filenames;
    ASSERT_EQ(aicore_vision_language_task_count(), 14);
    for (int index = 0; index < aicore_vision_language_task_count(); ++index) {
        const auto* task = aicore_vision_language_task_at(index);
        ASSERT_NE(task, nullptr);
        EXPECT_TRUE(ids.insert(task->id).second);
        EXPECT_TRUE(tokens.insert(task->token).second);
        EXPECT_EQ(aicore_vision_language_task_by_id(task->id), task);
        EXPECT_GT(std::strlen(task->display_name), 0u);
        EXPECT_LE(task->input_kind, AICORE_VISION_LANGUAGE_REGION);
        EXPECT_LE(task->output_kind, AICORE_VISION_LANGUAGE_REGION_DESCRIPTION);
    }
    EXPECT_EQ(aicore_vision_language_task_at(-1), nullptr);
    EXPECT_EQ(
            aicore_vision_language_task_at(aicore_vision_language_task_count()),
            nullptr);
    EXPECT_EQ(aicore_vision_language_task_by_id(nullptr), nullptr);
    EXPECT_EQ(aicore_vision_language_task_by_id("invalid"), nullptr);
    ASSERT_GT(aicore_vision_language_preset_count(), 0);
    for (int index = 0; index < aicore_vision_language_preset_count();
         ++index) {
        const auto* preset = aicore_vision_language_preset_at(index);
        ASSERT_NE(preset, nullptr);
        EXPECT_TRUE(filenames.insert(preset->filename).second);
        EXPECT_EQ(std::strlen(preset->sha256), 64u);
        EXPECT_GT(preset->size_bytes, 1024u);
    }
    EXPECT_EQ(aicore_vision_language_preset_at(-1), nullptr);
    EXPECT_EQ(aicore_vision_language_preset_at(
                      aicore_vision_language_preset_count()),
              nullptr);
    char* cache = aicore_vision_language_model_cache_dir();
    ASSERT_NE(cache, nullptr);
    EXPECT_NE(std::string(cache).find("florence2_models"), std::string::npos);
    aicore_vision_language_free_buffer(cache);
    aicore_vision_language_free_buffer(nullptr);
}
