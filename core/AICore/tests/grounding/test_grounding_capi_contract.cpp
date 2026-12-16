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

#include "aicore/grounding_capi.h"

TEST(GroundingCApi, DefaultsAndNullQueries) {
    const auto options = aicore_grounding_default_options();
    EXPECT_EQ(options.struct_size, sizeof(options));
    EXPECT_EQ(options.abi_version, AICORE_GROUNDING_ABI_VERSION);
    EXPECT_STREQ(options.device, "auto");
    EXPECT_EQ(options.model_path, nullptr);
    const auto request = aicore_grounding_default_request();
    EXPECT_EQ(request.struct_size, sizeof(request));
    EXPECT_EQ(request.abi_version, AICORE_GROUNDING_ABI_VERSION);
    EXPECT_FLOAT_EQ(request.box_threshold, .3f);
    EXPECT_FLOAT_EQ(request.text_threshold, .25f);
    EXPECT_EQ(request.exemplars, nullptr);
    EXPECT_EQ(request.exemplar_count, 0u);
    const auto proposal = aicore_grounding_default_proposal_request();
    EXPECT_EQ(proposal.struct_size, sizeof(proposal));
    EXPECT_EQ(proposal.abi_version, AICORE_GROUNDING_ABI_VERSION);
    EXPECT_EQ(proposal.mode, AICORE_GROUNDING_PROPOSAL_COARSE);
    EXPECT_FLOAT_EQ(proposal.score_threshold, .45f);
    EXPECT_FLOAT_EQ(proposal.iou_threshold, .25f);
    EXPECT_FALSE(aicore_grounding_ready(nullptr));
    EXPECT_STREQ(aicore_grounding_context_device(nullptr), "");
    EXPECT_STREQ(aicore_grounding_context_family(nullptr), "");
    EXPECT_GT(std::strlen(aicore_grounding_last_error(nullptr)), 0u);
    aicore_pipeline_timings timings{};
    EXPECT_EQ(aicore_grounding_last_pipeline_timings(nullptr, &timings), -1);
    aicore_grounding_free(nullptr);
    aicore_grounding_result_free(nullptr);
}

TEST(GroundingCApi, InvalidOptionsProduceErrorContexts) {
    for (int mode = 0; mode < 6; ++mode) {
        auto options = aicore_grounding_default_options();
        options.model_path = "/nonexistent/aicore-grounding-model.gguf";
        options.device = "cpu";
        if (mode == 2) options.struct_size -= 1;
        if (mode == 3) options.abi_version += 1;
        if (mode == 4) options.model_path = nullptr;
        if (mode == 5) options.model_path = "";
        auto* ctx = aicore_grounding_create(mode ? &options : nullptr);
        ASSERT_NE(ctx, nullptr);
        EXPECT_FALSE(aicore_grounding_ready(ctx));
        EXPECT_STREQ(aicore_grounding_context_device(ctx), "");
        EXPECT_GT(std::strlen(aicore_grounding_last_error(ctx)), 0u);
        auto* result = reinterpret_cast<aicore_grounding_result*>(1);
        const auto request = aicore_grounding_default_request();
        EXPECT_EQ(aicore_grounding_infer_image(ctx, nullptr, &request, &result),
                  -1);
        EXPECT_EQ(result, nullptr);
        const auto proposal = aicore_grounding_default_proposal_request();
        result = reinterpret_cast<aicore_grounding_result*>(1);
        EXPECT_EQ(aicore_grounding_propose_image(ctx, nullptr, &proposal,
                                                 &result),
                  -1);
        EXPECT_EQ(result, nullptr);
        aicore_pipeline_timings timings{};
        EXPECT_EQ(aicore_grounding_last_pipeline_timings(ctx, &timings), -1);
        aicore_grounding_free(ctx);
    }
}

TEST(GroundingCApi, NullInferenceClearsOutput) {
    auto* result = reinterpret_cast<aicore_grounding_result*>(1);
    EXPECT_EQ(aicore_grounding_infer_image(nullptr, nullptr, nullptr, &result),
              -1);
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(aicore_grounding_infer_image(nullptr, nullptr, nullptr, nullptr),
              -1);
    result = reinterpret_cast<aicore_grounding_result*>(1);
    EXPECT_EQ(
            aicore_grounding_propose_image(nullptr, nullptr, nullptr, &result),
            -1);
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(
            aicore_grounding_propose_image(nullptr, nullptr, nullptr, nullptr),
            -1);
    auto* segments = reinterpret_cast<aicore_grounding_segment_result*>(1);
    EXPECT_EQ(aicore_grounding_segment_image(nullptr, nullptr, nullptr, nullptr,
                                             &segments),
              -1);
    EXPECT_EQ(segments, nullptr);
    EXPECT_EQ(aicore_grounding_segment_image(nullptr, nullptr, nullptr, nullptr,
                                             nullptr),
              -1);
    aicore_grounding_segment_result_free(nullptr);
}

TEST(GroundingCApi, ShutdownIsIdempotent) {
    aicore_grounding_shutdown();
    aicore_grounding_shutdown();
}

TEST(GroundingCApi, CatalogIdentitiesAndBounds) {
    std::set<std::string> filenames;
    ASSERT_GT(aicore_grounding_preset_count(), 0);
    for (int i = 0; i < aicore_grounding_preset_count(); ++i) {
        const auto* preset = aicore_grounding_preset_at(i);
        ASSERT_NE(preset, nullptr);
        EXPECT_TRUE(filenames.insert(preset->filename).second);
        EXPECT_GT(std::strlen(preset->family), 0u);
        EXPECT_EQ(std::strlen(preset->sha256), 64u);
        EXPECT_GT(preset->size_bytes, 1024u);
    }
    EXPECT_EQ(aicore_grounding_preset_at(-1), nullptr);
    EXPECT_EQ(aicore_grounding_preset_at(aicore_grounding_preset_count()),
              nullptr);
    char* cache = aicore_grounding_model_cache_dir();
    ASSERT_NE(cache, nullptr);
    EXPECT_NE(std::string(cache).find("grounding_models"), std::string::npos);
    aicore_grounding_free_buffer(cache);
    aicore_grounding_free_buffer(nullptr);

    std::set<std::string> pipelines;
    for (int i = 0; i < aicore_grounding_pipeline_count(); ++i) {
        const auto* entry = aicore_grounding_pipeline_at(i);
        ASSERT_NE(entry, nullptr);
        EXPECT_TRUE(pipelines.insert(entry->id).second);
        EXPECT_EQ(aicore_grounding_pipeline_by_id(entry->id), entry);
        EXPECT_EQ(filenames.count(entry->detector_filename), 1u);
        EXPECT_NE(aicore_sam3_model_by_filename(entry->segmenter_filename),
                  nullptr);
        EXPECT_GT(std::strlen(entry->default_output_mode), 0u);
    }
    EXPECT_EQ(aicore_grounding_pipeline_at(-1), nullptr);
    EXPECT_EQ(aicore_grounding_pipeline_at(aicore_grounding_pipeline_count()),
              nullptr);
    EXPECT_EQ(aicore_grounding_pipeline_by_id(nullptr), nullptr);
    EXPECT_EQ(aicore_grounding_pipeline_by_id("unknown"), nullptr);
}
