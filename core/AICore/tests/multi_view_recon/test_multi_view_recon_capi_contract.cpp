// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// MultiViewRecon model-free public contract: catalog metadata, invalid devices
// and empty-context access.
#include <gtest/gtest.h>

#include <cstring>

#include "aicore/multi_view_recon_capi.h"

TEST(MultiViewReconCApiContract, AbiAndCatalogRoundTrip) {
    EXPECT_GE(aicore_multi_view_recon_abi_version(), 1);
    EXPECT_GT(aicore_multi_view_recon_model_count(), 0);
    EXPECT_EQ(aicore_multi_view_recon_model_by_filename(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_model_by_filename("not-a-model.gguf"),
              nullptr);
    EXPECT_EQ(aicore_multi_view_recon_model_at(-1), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_model_at(
                      aicore_multi_view_recon_model_count()),
              nullptr);
    const char* base = aicore_multi_view_recon_model_download_base();
    EXPECT_TRUE(base && std::strncmp(base, "https://", 8) == 0);
    for (int i = 0; i < aicore_multi_view_recon_model_count(); ++i) {
        const auto* entry = aicore_multi_view_recon_model_at(i);
        EXPECT_TRUE(entry && entry->filename && entry->download_url);
        if (!entry || !entry->filename) continue;
        EXPECT_EQ(aicore_multi_view_recon_model_by_filename(entry->filename),
                  entry);
        if (entry->download_url && base)
            EXPECT_EQ(
                    std::strncmp(entry->download_url, base, std::strlen(base)),
                    0);
    }
}

TEST(MultiViewReconCApiContract, InvalidBackendFailsWarmup) {
    EXPECT_NE(aicore_multi_view_recon_warmup_backend("not-a-real-backend"), 0);
    auto* opts = aicore_multi_view_recon_options_new();
    ASSERT_NE(opts, nullptr);
    aicore_multi_view_recon_options_set_device(opts, "not-a-real-backend");
    aicore_multi_view_recon_options_set_threads(opts, 2);
    auto* ctx = aicore_multi_view_recon_load_opts("", opts);
    aicore_multi_view_recon_options_free(opts);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(aicore_multi_view_recon_is_ready(ctx), 0);
    EXPECT_STREQ(aicore_multi_view_recon_context_device(ctx), "");
    const char* error = aicore_multi_view_recon_last_error(ctx);
    EXPECT_NE(error, nullptr);
    if (error) EXPECT_NE(std::strstr(error, "not-a-real-backend"), nullptr);
    aicore_multi_view_recon_free(ctx);
}

TEST(MultiViewReconCApiContract, OptionsRejectNullModelPath) {
    aicore_multi_view_recon_options_set_log_level(nullptr, 3);
    auto* opts = aicore_multi_view_recon_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_multi_view_recon_options_set_log_level(opts, 3);
    aicore_multi_view_recon_options_set_device(opts, "cpu");
    EXPECT_EQ(aicore_multi_view_recon_load_opts(nullptr, opts), nullptr);
    aicore_multi_view_recon_options_free(opts);
}

// pi4 dense motion tracking options: null-tolerant, negative query frames
// clamp to 0, enable follows the flag.
TEST(MultiViewReconCApiContract, TrackingOptionsClampQueryFrame) {
    aicore_multi_view_recon_options_set_tracking(nullptr, 1, 3);
    auto* opts = aicore_multi_view_recon_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_multi_view_recon_options_set_tracking(opts, 1, -2);
    aicore_multi_view_recon_options_set_tracking(opts, 0, 7);
    aicore_multi_view_recon_options_set_tracking(opts, 1, 3);
    aicore_multi_view_recon_options_free(opts);
}

// MoGe out-size option: null-tolerant; a non-positive pair resets to the
// default (preprocessing grid) instead of leaving a half-set target.
TEST(MultiViewReconCApiContract, OutSizeOptionsAreNullSafe) {
    aicore_multi_view_recon_options_set_out_size(nullptr, 364, 518);
    auto* opts = aicore_multi_view_recon_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_multi_view_recon_options_set_out_size(opts, 0, 0);
    aicore_multi_view_recon_options_set_out_size(opts, -4, 100);
    aicore_multi_view_recon_options_set_out_size(opts, 100, 0);
    aicore_multi_view_recon_options_set_out_size(opts, 364, 518);
    aicore_multi_view_recon_options_free(opts);
}

// Tracking accessors are model-free null-safe: an absent context or a
// context without a tracking result yields nullptr instead of a fault.
TEST(MultiViewReconCApiContract, NullContextTrackingResults) {
    EXPECT_EQ(aicore_multi_view_recon_result_tracks(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_visibility(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_track_conf(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_dynamic_mask(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_tracks_3d(nullptr), nullptr);
}

TEST(MultiViewReconCApiContract, NullContextResultsAndRelease) {
    EXPECT_EQ(aicore_multi_view_recon_is_ready(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_run_images(nullptr, nullptr, 0), -1);
    EXPECT_EQ(aicore_multi_view_recon_result_view_count(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_result_depth(nullptr), nullptr);
    aicore_multi_view_recon_free(nullptr);
    aicore_multi_view_recon_free_buffer(nullptr);
}

TEST(MultiViewReconCApiContract, ShutdownIsIdempotent) {
    aicore_multi_view_recon_shutdown();
    aicore_multi_view_recon_shutdown();
}
