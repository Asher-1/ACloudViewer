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
        if (entry->download_url && base) {
            EXPECT_EQ(
                    std::strncmp(entry->download_url, base, std::strlen(base)),
                    0);
        }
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
    if (error) {
        EXPECT_NE(std::strstr(error, "not-a-real-backend"), nullptr);
    }
    int32_t processedH = 11;
    int32_t processedW = 13;
    EXPECT_EQ(aicore_multi_view_recon_result_processed_rgb(ctx, 0, &processedH,
                                                           &processedW),
              nullptr);
    EXPECT_EQ(processedH, 0);
    EXPECT_EQ(processedW, 0);
    EXPECT_EQ(aicore_multi_view_recon_result_processed_rgb(nullptr, -1, nullptr,
                                                           nullptr),
              nullptr);
    aicore_multi_view_recon_memory_info memory{};
    EXPECT_EQ(aicore_multi_view_recon_last_memory_info(ctx, &memory), -1);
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
// LoopMap loop options are null-tolerant and ignore invalid values.
TEST(MultiViewReconCApiContract, LoopOptionsAreNullSafe) {
    aicore_multi_view_recon_options_set_f32_accuracy(nullptr, 1);
    aicore_multi_view_recon_options_set_max_steps(nullptr, 8);
    aicore_multi_view_recon_options_set_cutoff(nullptr, 0.1);
    aicore_multi_view_recon_options_set_patience(nullptr, 2);
    const int steps[] = {1, 4, 8};
    aicore_multi_view_recon_options_set_decode_steps(nullptr, steps, 3);
    aicore_multi_view_recon_options_set_decode_all(nullptr, 1);
    auto* opts = aicore_multi_view_recon_options_new();
    ASSERT_NE(opts, nullptr);
    aicore_multi_view_recon_options_set_f32_accuracy(opts, 0);
    aicore_multi_view_recon_options_set_f32_accuracy(opts, 1);
    aicore_multi_view_recon_options_set_max_steps(opts, 0);
    aicore_multi_view_recon_options_set_max_steps(opts, 8);
    aicore_multi_view_recon_options_set_cutoff(opts, -1.0);
    aicore_multi_view_recon_options_set_cutoff(opts, 0.0);
    aicore_multi_view_recon_options_set_patience(opts, 0);
    aicore_multi_view_recon_options_set_patience(opts, 2);
    aicore_multi_view_recon_options_set_decode_steps(opts, nullptr, 0);
    aicore_multi_view_recon_options_set_decode_steps(opts, steps, 3);
    aicore_multi_view_recon_options_set_decode_all(opts, 0);
    aicore_multi_view_recon_options_set_decode_all(opts, 1);
    aicore_multi_view_recon_options_set_memory_mode(nullptr, 2);
    aicore_multi_view_recon_options_set_memory_efficient(nullptr, 1);
    aicore_multi_view_recon_options_set_chunk_tokens(nullptr, 8192);
    aicore_multi_view_recon_options_set_host_offload_above_patches(nullptr,
                                                                   512);
    aicore_multi_view_recon_options_set_retained_outputs(nullptr, 1);
    aicore_multi_view_recon_options_set_num_gpus(nullptr, 2);
    aicore_multi_view_recon_options_set_accelerate(nullptr, "auto");
    aicore_multi_view_recon_options_set_accelerate_backend(nullptr, "pytorch");
    aicore_multi_view_recon_options_set_memory_preset(nullptr, "auto");
    aicore_multi_view_recon_options_set_quantize_weights(nullptr, 1);
    aicore_multi_view_recon_options_set_accelerate_budget(nullptr, 0.01);
    aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(
            nullptr, 1024);
    aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(nullptr,
                                                                    64);
    aicore_multi_view_recon_options_set_accelerate_warm_start_kmeans(nullptr,
                                                                     1);
    aicore_multi_view_recon_options_set_accelerate_seed(nullptr, 7);
    aicore_multi_view_recon_options_set_memory_mode(opts, -1);
    aicore_multi_view_recon_options_set_memory_mode(opts, 3);
    aicore_multi_view_recon_options_set_memory_mode(opts, 0);
    aicore_multi_view_recon_options_set_memory_mode(opts, 1);
    aicore_multi_view_recon_options_set_memory_mode(opts, 2);
    aicore_multi_view_recon_options_set_memory_efficient(opts, 1);
    aicore_multi_view_recon_options_set_memory_efficient(opts, 0);
    aicore_multi_view_recon_options_set_chunk_tokens(opts, 0);
    aicore_multi_view_recon_options_set_chunk_tokens(opts, 16384);
    aicore_multi_view_recon_options_set_host_offload_above_patches(opts, -2);
    aicore_multi_view_recon_options_set_host_offload_above_patches(opts, 256);
    aicore_multi_view_recon_options_set_retained_outputs(opts, -1);
    aicore_multi_view_recon_options_set_retained_outputs(opts, 3);
    aicore_multi_view_recon_options_set_retained_outputs(opts, 2);
    aicore_multi_view_recon_options_set_num_gpus(opts, 0);
    aicore_multi_view_recon_options_set_num_gpus(opts, 2);
    aicore_multi_view_recon_options_set_num_gpus(opts, 1);
    aicore_multi_view_recon_options_set_accelerate(opts, nullptr);
    aicore_multi_view_recon_options_set_accelerate(opts, "bogus");
    aicore_multi_view_recon_options_set_accelerate(opts, "balanced");
    aicore_multi_view_recon_options_set_accelerate_backend(opts, nullptr);
    aicore_multi_view_recon_options_set_accelerate_backend(opts, "");
    aicore_multi_view_recon_options_set_accelerate_backend(opts, "bogus");
    aicore_multi_view_recon_options_set_accelerate_backend(opts, "pytorch");
    aicore_multi_view_recon_options_set_accelerate_backend(opts, "triton");
    aicore_multi_view_recon_options_set_accelerate_backend(opts, "auto");
    aicore_multi_view_recon_options_set_memory_preset(opts, nullptr);
    aicore_multi_view_recon_options_set_memory_preset(opts, "bogus");
    aicore_multi_view_recon_options_set_memory_preset(opts, "low_vram");
    aicore_multi_view_recon_options_set_quantize_weights(opts, 0);
    aicore_multi_view_recon_options_set_quantize_weights(opts, 1);
    aicore_multi_view_recon_options_set_accelerate_budget(opts, -1.0);
    aicore_multi_view_recon_options_set_accelerate_budget(opts, 0.5);
    aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(opts,
                                                                         -1);
    aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(opts,
                                                                         0);
    aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(opts, 1);
    aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(opts, 2);
    aicore_multi_view_recon_options_set_accelerate_warm_start_kmeans(opts, 0);
    aicore_multi_view_recon_options_set_accelerate_seed(opts, 31);
    aicore_multi_view_recon_options_free(opts);
    aicore_multi_view_recon_ctx_set_loop_progress_callback(nullptr, nullptr,
                                                           nullptr);
}

TEST(MultiViewReconCApiContract, LoopStateLoadRejectsMissingPath) {
    EXPECT_EQ(aicore_multi_view_recon_loop_state_load(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_load(""), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_load(
                      "/nonexistent/loopmap-state.bin"),
              nullptr);
}

// LoopMap loop-state accessors are model-free null-safe.
TEST(MultiViewReconCApiContract, NullContextLoopResults) {
    EXPECT_EQ(aicore_multi_view_recon_result_camera_to_world(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_stop_step(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_result_stopped(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_result_executed_steps(nullptr), 0);
    int32_t n = -1;
    EXPECT_EQ(aicore_multi_view_recon_result_signals(nullptr, &n), nullptr);
    EXPECT_EQ(n, 0);
    EXPECT_EQ(aicore_multi_view_recon_result_loop_pass_count(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_result_loop_pass_step(nullptr, 0), 0);
    EXPECT_EQ(aicore_multi_view_recon_result_select_loop_pass(nullptr, 0), -1);
    int32_t passTimingCount = -1;
    EXPECT_EQ(aicore_multi_view_recon_result_loop_pass_ms(nullptr,
                                                          &passTimingCount),
              nullptr);
    EXPECT_EQ(passTimingCount, 0);
    EXPECT_EQ(aicore_multi_view_recon_result_loop_pass_timing_step(nullptr, 0),
              0);
    EXPECT_EQ(aicore_multi_view_recon_context_num_gpus(nullptr), 0);
    aicore_multi_view_recon_loop_timings loopTiming{};
    loopTiming.struct_size = sizeof(loopTiming);
    loopTiming.abi_version = AICORE_MULTI_VIEW_RECON_LOOP_TIMINGS_ABI_VERSION;
    EXPECT_EQ(aicore_multi_view_recon_result_loop_timings(nullptr, &loopTiming),
              -1);
    EXPECT_EQ(aicore_multi_view_recon_result_loop_timings(nullptr, nullptr),
              -1);
    EXPECT_EQ(aicore_multi_view_recon_run_images_state(nullptr, nullptr, 0,
                                                       nullptr),
              -1);
    EXPECT_EQ(aicore_multi_view_recon_resume_state(nullptr, nullptr), -1);
    aicore_multi_view_recon_ctx_set_max_steps(nullptr, 4);
    const int steps[] = {1, 2};
    aicore_multi_view_recon_ctx_set_decode_steps(nullptr, steps, 2);
    aicore_multi_view_recon_ctx_set_decode_all(nullptr, 1);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_steps_done(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_stop_step(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_stopped(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_save(nullptr, nullptr), -1);
    EXPECT_EQ(aicore_multi_view_recon_loop_state_load(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_weights_buffer_bytes(nullptr), 0u);
    EXPECT_EQ(aicore_multi_view_recon_result_w8a16_resident_bytes(nullptr), 0u);
    EXPECT_EQ(aicore_multi_view_recon_result_w8a16_f16_bytes(nullptr), 0u);
    EXPECT_EQ(aicore_multi_view_recon_result_device_free_bytes(nullptr), 0u);
    EXPECT_EQ(aicore_multi_view_recon_result_device_total_bytes(nullptr), 0u);
    EXPECT_STREQ(aicore_multi_view_recon_context_accelerate_preset(nullptr),
                 "");
    EXPECT_STREQ(aicore_multi_view_recon_context_accelerate_backend(nullptr),
                 "");
    EXPECT_STREQ(aicore_multi_view_recon_context_memory_preset(nullptr), "");
    EXPECT_EQ(aicore_multi_view_recon_context_accelerated(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_context_quantize_weights(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_context_retained_outputs(nullptr), 0);
    EXPECT_EQ(aicore_multi_view_recon_context_chunk_tokens(nullptr), 0);
    EXPECT_EQ(
            aicore_multi_view_recon_context_host_offload_above_patches(nullptr),
            0);
    aicore_multi_view_recon_loop_state_free(nullptr);
}

TEST(MultiViewReconCApiContract, NullContextTrackingResults) {
    EXPECT_EQ(aicore_multi_view_recon_result_tracks(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_visibility(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_track_conf(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_dynamic_mask(nullptr), nullptr);
    EXPECT_EQ(aicore_multi_view_recon_result_tracks_3d(nullptr), nullptr);
    EXPECT_EQ(std::string(aicore_multi_view_recon_result_resize_mode(nullptr)),
              std::string());
    EXPECT_EQ(aicore_multi_view_recon_result_image_size(nullptr), 0);
}

TEST(MultiViewReconCApiContract, EvaluationNullSafety) {
    aicore_multi_view_recon_eval_options options;
    aicore_multi_view_recon_eval_options_init(&options);
    EXPECT_EQ(options.struct_size, sizeof(options));
    EXPECT_EQ(options.abi_version, AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION);
    EXPECT_EQ(options.gt_path, nullptr);
    aicore_multi_view_recon_eval_options_init(nullptr);
    aicore_multi_view_recon_eval_result result{};
    result.struct_size = sizeof(result);
    result.abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    EXPECT_EQ(aicore_multi_view_recon_evaluate_against_gt(nullptr, &options,
                                                          &result),
              -1);
    EXPECT_EQ(aicore_multi_view_recon_evaluate_input_against_gt(
                      nullptr, &options, &result),
              -1);
    options.gt_path = "";
    EXPECT_EQ(aicore_multi_view_recon_evaluate_against_gt(nullptr, &options,
                                                          &result),
              -1);
    aicore_multi_view_recon_eval_result_free(nullptr);
    aicore_multi_view_recon_eval_result_free(&result);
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

TEST(MultiViewReconCApiContract, MemoryInfoRejectsInvalidContext) {
    aicore_multi_view_recon_memory_info memory{};
    EXPECT_EQ(aicore_multi_view_recon_last_memory_info(nullptr, &memory), -1);
    EXPECT_EQ(aicore_multi_view_recon_last_memory_info(nullptr, nullptr), -1);
}
