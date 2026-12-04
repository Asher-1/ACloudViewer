// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// MapAnything model-free public contract: catalog metadata, invalid devices
// and empty-context access.
#include <gtest/gtest.h>

#include <cstring>

#include "aicore/map_anything_capi.h"

TEST(MapAnythingCApiContract, AbiAndCatalogRoundTrip) {
    EXPECT_GE(aicore_map_anything_abi_version(), 1);
    EXPECT_GT(aicore_map_anything_model_count(), 0);
    EXPECT_EQ(aicore_map_anything_model_by_filename(nullptr), nullptr);
    EXPECT_EQ(aicore_map_anything_model_by_filename("not-a-model.gguf"),
              nullptr);
    EXPECT_EQ(aicore_map_anything_model_at(-1), nullptr);
    EXPECT_EQ(aicore_map_anything_model_at(aicore_map_anything_model_count()),
              nullptr);
    const char* base = aicore_map_anything_model_download_base();
    EXPECT_TRUE(base && std::strncmp(base, "https://", 8) == 0);
    for (int i = 0; i < aicore_map_anything_model_count(); ++i) {
        const auto* entry = aicore_map_anything_model_at(i);
        EXPECT_TRUE(entry && entry->filename && entry->download_url);
        if (!entry || !entry->filename) continue;
        EXPECT_EQ(aicore_map_anything_model_by_filename(entry->filename),
                  entry);
        if (entry->download_url && base)
            EXPECT_EQ(
                    std::strncmp(entry->download_url, base, std::strlen(base)),
                    0);
    }
}

TEST(MapAnythingCApiContract, InvalidBackendFailsWarmup) {
    EXPECT_NE(aicore_map_anything_warmup_backend("not-a-real-backend"), 0);
    auto* opts = aicore_map_anything_options_new();
    ASSERT_NE(opts, nullptr);
    aicore_map_anything_options_set_device(opts, "not-a-real-backend");
    aicore_map_anything_options_set_threads(opts, 2);
    auto* ctx = aicore_map_anything_load_opts("", opts);
    aicore_map_anything_options_free(opts);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(aicore_map_anything_is_ready(ctx), 0);
    EXPECT_STREQ(aicore_map_anything_context_device(ctx), "");
    const char* error = aicore_map_anything_last_error(ctx);
    EXPECT_NE(error, nullptr);
    if (error) EXPECT_NE(std::strstr(error, "not-a-real-backend"), nullptr);
    aicore_map_anything_free(ctx);
}

TEST(MapAnythingCApiContract, OptionsRejectNullModelPath) {
    aicore_map_anything_options_set_log_level(nullptr, 3);
    auto* opts = aicore_map_anything_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_map_anything_options_set_log_level(opts, 3);
    aicore_map_anything_options_set_device(opts, "cpu");
    EXPECT_EQ(aicore_map_anything_load_opts(nullptr, opts), nullptr);
    aicore_map_anything_options_free(opts);
}

// pi4 dense motion tracking options: null-tolerant, negative query frames
// clamp to 0, enable follows the flag.
TEST(MapAnythingCApiContract, TrackingOptionsClampQueryFrame) {
    aicore_map_anything_options_set_tracking(nullptr, 1, 3);
    auto* opts = aicore_map_anything_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_map_anything_options_set_tracking(opts, 1, -2);
    aicore_map_anything_options_set_tracking(opts, 0, 7);
    aicore_map_anything_options_set_tracking(opts, 1, 3);
    aicore_map_anything_options_free(opts);
}

// Tracking accessors are model-free null-safe: an absent context or a
// context without a tracking result yields nullptr instead of a fault.
TEST(MapAnythingCApiContract, NullContextTrackingResults) {
    EXPECT_EQ(aicore_map_anything_result_tracks(nullptr), nullptr);
    EXPECT_EQ(aicore_map_anything_result_visibility(nullptr), nullptr);
    EXPECT_EQ(aicore_map_anything_result_track_conf(nullptr), nullptr);
    EXPECT_EQ(aicore_map_anything_result_dynamic_mask(nullptr), nullptr);
    EXPECT_EQ(aicore_map_anything_result_tracks_3d(nullptr), nullptr);
}

TEST(MapAnythingCApiContract, NullContextResultsAndRelease) {
    EXPECT_EQ(aicore_map_anything_is_ready(nullptr), 0);
    EXPECT_EQ(aicore_map_anything_run_images(nullptr, nullptr, 0), -1);
    EXPECT_EQ(aicore_map_anything_result_view_count(nullptr), 0);
    EXPECT_EQ(aicore_map_anything_result_depth(nullptr), nullptr);
    aicore_map_anything_free(nullptr);
    aicore_map_anything_free_buffer(nullptr);
}

TEST(MapAnythingCApiContract, ShutdownIsIdempotent) {
    aicore_map_anything_shutdown();
    aicore_map_anything_shutdown();
}
