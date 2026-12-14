// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// YOLO C API contract test — fast, no GGUF assets required. Covers ABI,
// options lifecycle (setters/getters), catalog queries, null guards and the
// model-free introspection/error paths. Inference itself is exercised by
// bench_yolo_capi_performance (needs AICORE_TEST_YOLO_* assets).

#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "aicore/assets_capi.h"
#include "aicore/dfine_capi.h"
#include "aicore/rfdetr_capi.h"
#include "aicore/yolo_capi.h"

TEST(YoloCApiContract,
     HeaderVocabularyPreservesOrderAndRejectsInvalidMetadata) {
    struct VocabularyReader {
        const char* key;
        decltype(&aicore_yolo_model_class_names) read;
    };
    for (const auto& reader :
         {VocabularyReader{"yolo.class_names", aicore_yolo_model_class_names},
          VocabularyReader{"dfine.class_names", aicore_dfine_model_class_names},
          VocabularyReader{"rfdetr.class_names",
                           aicore_rfdetr_model_class_names}}) {
        SCOPED_TRACE(reader.key);
        std::vector<std::string> names;
        const auto receive = [](void* user, int32_t index, const char* name) {
            auto& values = *static_cast<std::vector<std::string>*>(user);
            EXPECT_EQ(index, values.size());
            values.emplace_back(name);
        };
        for (const char* path : std::initializer_list<const char*>{
                     nullptr, "", "/nonexistent/yolo.gguf"})
            EXPECT_EQ(reader.read(path, receive, &names), -1);
        EXPECT_EQ(reader.read("unused", nullptr, nullptr), -1);
        EXPECT_TRUE(names.empty());

        const auto path = std::filesystem::path(testing::TempDir()) /
                          ("yolo-vocabulary-" +
                           std::to_string(std::chrono::steady_clock::now()
                                                  .time_since_epoch()
                                                  .count()) +
                           ".gguf");
        struct RemoveFixture {
            std::filesystem::path path;
            ~RemoveFixture() { std::filesystem::remove(path); }
        } cleanup{path};
        // A tensor-free GGUF v3 header isolates metadata from
        // inference/backends.
        for (uint32_t type : {9u, 8u, 4u}) {
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            const auto integer = [&file](uint64_t value, int bytes) {
                for (int i = 0; i < bytes; ++i)
                    file.put(static_cast<char>((value >> (8 * i)) & 255));
            };
            const auto string = [&](const std::string& value) {
                integer(value.size(), 8);
                file.write(value.data(), value.size());
            };
            file.write("GGUF", 4);
            integer(3, 4);
            integer(0, 8);
            integer(1, 8);
            string(reader.key);
            integer(type, 4);
            if (type == 9) {
                integer(8, 4);
                integer(4, 8);
                for (const auto* name : {"person", "", "bus", "traffic light"})
                    string(name);
            } else if (type == 8)
                string("not an array");
            else
                integer(3, 4);
            file.close();
            ASSERT_TRUE(file);
            names.clear();
            EXPECT_EQ(reader.read(path.u8string().c_str(), receive, &names),
                      type == 9 ? 4 : -1);
            EXPECT_EQ(names,
                      type == 9 ? (std::vector<std::string>{"person", "", "bus",
                                                            "traffic light"})
                                : std::vector<std::string>{});
        }
    }
}

TEST(YoloCApiContract, SharedCatalogPreservesTaskIntegrityMetadata) {
    int yolo_count = 0;
    int reid_count = 0;
    int face_count = 0;
    for (int i = 0; i < aicore_asset_catalog_count(); ++i) {
        const auto* asset = aicore_asset_catalog_at(i);
        ASSERT_NE(asset, nullptr);
        const bool reid = std::strcmp(asset->task, "reid") == 0;
        if (!reid && std::strcmp(asset->task, "yolo") != 0) continue;
        const char* filename = std::strrchr(asset->relative_path, '/');
        ASSERT_NE(filename, nullptr);
        const auto* model = aicore_yolo_model_by_filename(filename + 1);
        ASSERT_NE(model, nullptr);
        EXPECT_EQ(asset->size_bytes, model->size_bytes);
        if (model->sha256) EXPECT_STREQ(asset->sha256, model->sha256);
        EXPECT_STREQ(asset->download_url, model->download_url);
        if (reid) {
            ++reid_count;
            EXPECT_STREQ(model->task, "classify");
        } else {
            ++yolo_count;
        }
        if (std::strstr(filename, "-face-source-f32.gguf")) {
            ++face_count;
            EXPECT_GT(asset->size_bytes, 0u);
            ASSERT_NE(model->sha256, nullptr);
            EXPECT_EQ(std::strlen(model->sha256), 64u);
        }
    }
    EXPECT_EQ(yolo_count, aicore_yolo_model_count(AICORE_YOLO_ROLE_ANY));
    EXPECT_EQ(reid_count, aicore_yolo_model_count(AICORE_YOLO_ROLE_CLASSIFY));
    EXPECT_EQ(face_count, 3);
}

TEST(YoloCApiContract, AbiAndNullReleaseQueries) {
    EXPECT_GE(aicore_yolo_abi_version(), 5);

    // Null-safe teardown / lifecycle.
    aicore_yolo_free(nullptr);
    aicore_yolo_options_free(nullptr);
    aicore_yolo_free_buffer(nullptr);
    aicore_yolo_free_buffer(nullptr);
    aicore_yolo_seg_result_free(nullptr);
    aicore_yolo_pose_result_free(nullptr);
    aicore_yolo_obb_result_free(nullptr);
    aicore_yolo_semantic_result_free(nullptr);
    aicore_yolo_classify_result_free(nullptr);

    EXPECT_EQ(aicore_yolo_load_opts(nullptr, nullptr), nullptr);
    EXPECT_EQ(aicore_yolo_is_ready(nullptr), 0);
    EXPECT_EQ(aicore_yolo_sam2_segment_image(nullptr, nullptr, nullptr),
              nullptr);
    EXPECT_EQ(aicore_yolo_set_class_filter(nullptr, nullptr, 0), -1);
    EXPECT_EQ(aicore_yolo_last_error(nullptr), nullptr);
    aicore_yolo_obb_polygon polygon{{1, 2, 3, 4, 5, 6, 7, 8}};
    EXPECT_EQ(aicore_yolo_obb_polygon_at(nullptr, 0, &polygon), -1);
    for (double coordinate : polygon.xy) EXPECT_DOUBLE_EQ(coordinate, 0);
    EXPECT_EQ(aicore_yolo_obb_polygon_at(nullptr, -1, nullptr), -1);
}

TEST(YoloCApiContract, DetectClassifyResultAndRecipeBoundaries) {
    EXPECT_EQ(aicore_yolo_detect_classify_image(nullptr, nullptr, nullptr),
              nullptr);
    EXPECT_EQ(aicore_yolo_detect_classify_count(nullptr), 0);
    EXPECT_EQ(aicore_yolo_detect_classify_class_name(nullptr, 0), nullptr);
    const auto row = aicore_yolo_detect_classify_at(nullptr, -1);
    EXPECT_FLOAT_EQ(row.probability, 0);
    EXPECT_FLOAT_EQ(row.detection.x2, 0);
    aicore_yolo_detect_classify_result_free(nullptr);
    ASSERT_EQ(aicore_yolo_detect_classify_pipeline_count(), 2);
    EXPECT_EQ(aicore_yolo_detect_classify_pipeline_at(-1), nullptr);
    EXPECT_EQ(aicore_yolo_detect_classify_pipeline_at(2), nullptr);
    EXPECT_EQ(aicore_yolo_detect_classify_pipeline_by_id(nullptr), nullptr);
    EXPECT_EQ(aicore_yolo_detect_classify_pipeline_by_id("unknown"), nullptr);
    for (int i = 0; i < aicore_yolo_detect_classify_pipeline_count(); ++i) {
        const auto* recipe = aicore_yolo_detect_classify_pipeline_at(i);
        ASSERT_NE(recipe, nullptr);
        EXPECT_EQ(aicore_yolo_detect_classify_pipeline_by_id(recipe->id),
                  recipe);
        EXPECT_NE(aicore_yolo_model_by_filename(recipe->detector_filename),
                  nullptr);
        EXPECT_NE(aicore_yolo_model_by_filename(recipe->classifier_filename),
                  nullptr);
        EXPECT_FLOAT_EQ(recipe->confidence_threshold, .45f);
        EXPECT_FLOAT_EQ(recipe->iou_threshold, .45f);
    }
}

TEST(YoloCApiContract, OriginalObbTrackingRecipes) {
    ASSERT_EQ(aicore_yolo_tracking_pipeline_count(), 2);
    EXPECT_EQ(aicore_yolo_tracking_pipeline_at(-1), nullptr);
    EXPECT_EQ(aicore_yolo_tracking_pipeline_at(2), nullptr);
    EXPECT_EQ(aicore_yolo_tracking_pipeline_by_id(nullptr), nullptr);
    EXPECT_EQ(aicore_yolo_tracking_pipeline_by_id("unknown"), nullptr);
    for (int i = 0; i < aicore_yolo_tracking_pipeline_count(); ++i) {
        const auto* recipe = aicore_yolo_tracking_pipeline_at(i);
        ASSERT_NE(recipe, nullptr);
        EXPECT_EQ(aicore_yolo_tracking_pipeline_by_id(recipe->id), recipe);
        const auto* model =
                aicore_yolo_model_by_filename(recipe->detector_filename);
        ASSERT_NE(model, nullptr);
        EXPECT_STREQ(model->task, "obb");
        EXPECT_FLOAT_EQ(model->confidence_threshold, .1f);
        EXPECT_FLOAT_EQ(model->iou_threshold, .5f);
        EXPECT_STREQ(recipe->tracker_type, "botsort");
        EXPECT_STREQ(recipe->gmc_method, "sparseOptFlow");
        EXPECT_FLOAT_EQ(recipe->track_high_threshold, .5f);
        EXPECT_FLOAT_EQ(recipe->track_low_threshold, .1f);
        EXPECT_FLOAT_EQ(recipe->new_track_threshold, .6f);
        EXPECT_EQ(recipe->track_buffer, 30);
        EXPECT_FLOAT_EQ(recipe->match_threshold, .8f);
        EXPECT_EQ(recipe->fuse_score, 1);
        EXPECT_FLOAT_EQ(recipe->proximity_threshold, .5f);
        EXPECT_FLOAT_EQ(recipe->appearance_threshold, .25f);
    }
}

TEST(YoloCApiContract, Sam2PipelinesReferenceExistingModelCatalogs) {
    ASSERT_EQ(aicore_yolo_sam2_pipeline_count(), 2);
    EXPECT_EQ(aicore_yolo_sam2_pipeline_at(-1), nullptr);
    EXPECT_EQ(aicore_yolo_sam2_pipeline_at(2), nullptr);
    EXPECT_EQ(aicore_yolo_sam2_pipeline_by_id(nullptr), nullptr);
    EXPECT_EQ(aicore_yolo_sam2_pipeline_by_id("unknown"), nullptr);
    for (int i = 0; i < aicore_yolo_sam2_pipeline_count(); ++i) {
        const auto* recipe = aicore_yolo_sam2_pipeline_at(i);
        ASSERT_NE(recipe, nullptr);
        EXPECT_EQ(aicore_yolo_sam2_pipeline_by_id(recipe->id), recipe);
        EXPECT_NE(aicore_yolo_model_by_filename(recipe->detector_filename),
                  nullptr);
        EXPECT_NE(aicore_sam3_model_by_filename(recipe->segmenter_filename),
                  nullptr);
        EXPECT_FLOAT_EQ(recipe->confidence_threshold, .25f);
        EXPECT_FLOAT_EQ(recipe->iou_threshold, .45f);
    }
}

TEST(YoloCApiContract, AttentionAccumulationValidatesModes) {
    aicore_yolo_options* opts = aicore_yolo_options_new();
    EXPECT_NE(opts, nullptr);
    EXPECT_EQ(aicore_yolo_options_get_attention_accumulation(opts),
              AICORE_YOLO_ATTENTION_UPSTREAM);
    for (int mode : {AICORE_YOLO_ATTENTION_F32, AICORE_YOLO_ATTENTION_UPSTREAM,
                     AICORE_YOLO_ATTENTION_F32}) {
        EXPECT_EQ(aicore_yolo_options_set_attention_accumulation(opts, mode),
                  0);
        EXPECT_EQ(aicore_yolo_options_get_attention_accumulation(opts), mode);
    }
    for (int invalid : {-1, 2, std::numeric_limits<int>::max()}) {
        EXPECT_EQ(aicore_yolo_options_set_attention_accumulation(opts, invalid),
                  -1);
        EXPECT_EQ(aicore_yolo_options_get_attention_accumulation(opts),
                  AICORE_YOLO_ATTENTION_F32);
    }
    EXPECT_EQ(aicore_yolo_options_set_attention_accumulation(
                      nullptr, AICORE_YOLO_ATTENTION_F32),
              -1);
    EXPECT_EQ(aicore_yolo_options_get_attention_accumulation(nullptr), -1);
    EXPECT_EQ(aicore_yolo_context_attention_accumulation(nullptr), -1);
    aicore_yolo_options_free(opts);
}

TEST(YoloCApiContract, ProbabilityThresholdsAcceptEndpointsAndRejectNonFinite) {
    aicore_yolo_options* opts = aicore_yolo_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_yolo_options_set_device(opts, "cpu");
    aicore_yolo_options_set_threads(opts, 4);
    aicore_yolo_options_set_conf_thres(opts, 0.5f);
    aicore_yolo_options_set_iou_thres(opts, 0.6f);
    aicore_yolo_options_set_top_k(opts, 42);
    aicore_yolo_options_set_input_size(opts, 640, 480);
    aicore_yolo_options_set_letterbox_auto(opts, 0);
    aicore_yolo_options_set_letterbox_auto(opts, 1);
    aicore_yolo_options_set_log_level(opts, 1);
    aicore_yolo_options_set_keep_all_ops(opts, 1);
    aicore_yolo_options_set_profile_ops(opts, 1);
    aicore_yolo_options_set_profile_gaps(opts, 1);

    EXPECT_EQ(aicore_yolo_options_get_conf_thres(opts), 0.5f);
    EXPECT_EQ(aicore_yolo_options_get_iou_thres(opts), 0.6f);

    // Both ends of the UI/source [0,1] range are valid probabilities.
    // Invalid values, including NaN, must preserve the last accepted value.
    for (float endpoint : {0.0f, 1.0f}) {
        aicore_yolo_options_set_conf_thres(opts, endpoint);
        aicore_yolo_options_set_iou_thres(opts, endpoint);
        EXPECT_EQ(aicore_yolo_options_get_conf_thres(opts), endpoint);
        EXPECT_EQ(aicore_yolo_options_get_iou_thres(opts), endpoint);
    }
    for (float invalid :
         {-0.01f, 1.01f, std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity()}) {
        aicore_yolo_options_set_conf_thres(opts, invalid);
        aicore_yolo_options_set_iou_thres(opts, invalid);
        EXPECT_EQ(aicore_yolo_options_get_conf_thres(opts), 1.0f);
        EXPECT_EQ(aicore_yolo_options_get_iou_thres(opts), 1.0f);
    }
    aicore_yolo_options_set_conf_thres(opts, 0.5f);
    aicore_yolo_options_set_iou_thres(opts, 0.6f);
    aicore_yolo_options_free(opts);
}

TEST(YoloCApiContract, NullSettersOpenVocabularyAndDefaultThresholds) {
    aicore_yolo_options* opts = aicore_yolo_options_new();
    EXPECT_NE(opts, nullptr);
    // Null guards on every setter (must be safe no-ops).
    aicore_yolo_options_set_device(nullptr, "cpu");
    aicore_yolo_options_set_threads(nullptr, 4);
    aicore_yolo_options_set_conf_thres(nullptr, 0.5f);
    aicore_yolo_options_set_iou_thres(nullptr, 0.6f);
    aicore_yolo_options_set_top_k(nullptr, 42);
    aicore_yolo_options_set_input_size(nullptr, 640, 480);
    aicore_yolo_options_set_letterbox_auto(nullptr, 0);
    aicore_yolo_options_set_log_level(nullptr, 1);
    aicore_yolo_options_set_keep_all_ops(nullptr, 1);
    aicore_yolo_options_set_profile_ops(nullptr, 1);
    aicore_yolo_options_set_profile_gaps(nullptr, 1);
    // Open-vocabulary setters: NULL options / NULL array must be safe no-ops;
    // an empty entry inside the array is preserved (background prompt).
    aicore_yolo_options_set_classes(nullptr, nullptr, 0);
    const char* kClasses[] = {"person", "", "bus"};
    aicore_yolo_options_set_classes(opts, kClasses, 3);
    aicore_yolo_options_set_classes(opts, nullptr, 3);    // clears
    aicore_yolo_options_set_classes(opts, kClasses, -1);  // clears
    aicore_yolo_options_set_text_model(nullptr, "x.gguf");
    aicore_yolo_options_set_text_model(opts, nullptr);  // clears
    // NULL options expose the documented defaults (not zero).
    EXPECT_EQ(aicore_yolo_options_get_conf_thres(nullptr), 0.25f);
    EXPECT_EQ(aicore_yolo_options_get_iou_thres(nullptr), 0.7f);
    aicore_yolo_options_free(opts);
}

TEST(YoloCApiContract, FailedLoadIntrospectionInferenceAndRecovery) {
    aicore_yolo_options* opts = aicore_yolo_options_new();
    EXPECT_NE(opts, nullptr);
    aicore_yolo_options_set_device(opts, "cpu");
    // Loading a nonexistent file must fail cleanly and report an error.
    aicore_yolo_ctx* ctx =
            aicore_yolo_load_opts("/nonexistent/yolo.gguf", opts);
    EXPECT_NE(ctx, nullptr);  // ctx is allocated; model inside is null
    EXPECT_EQ(aicore_yolo_is_ready(ctx), 0);
    EXPECT_NE(aicore_yolo_last_error(ctx), nullptr);
    EXPECT_EQ(std::strcmp(aicore_yolo_context_task(ctx), ""), 0);
    EXPECT_NE(aicore_yolo_context_model_name(ctx), nullptr);
    EXPECT_EQ(aicore_yolo_context_image_size(ctx), 0);
    EXPECT_EQ(aicore_yolo_context_num_classes(ctx), 0);
    EXPECT_EQ(aicore_yolo_context_end2end(ctx), 0);
    EXPECT_NE(aicore_yolo_context_device(ctx), nullptr);
    // No model loaded -> no engine -> threads must read as 0.
    EXPECT_EQ(aicore_yolo_context_threads(ctx), 0);
    EXPECT_EQ(aicore_yolo_context_attention_accumulation(ctx), -1);

    aicore_yolo_timings timings{};
    EXPECT_EQ(aicore_yolo_last_timings(ctx, &timings), -1);
    EXPECT_EQ(aicore_yolo_last_timings(ctx, nullptr), -1);
    aicore_pipeline_timings pipeline_timings{};
    EXPECT_EQ(aicore_yolo_last_pipeline_timings(ctx, &pipeline_timings), -1);
    EXPECT_EQ(aicore_yolo_last_pipeline_timings(ctx, nullptr), -1);
    aicore_yolo_depth_stats depth_stats{};
    EXPECT_EQ(aicore_yolo_last_depth_stats(ctx, &depth_stats), -1);
    EXPECT_EQ(aicore_yolo_last_depth_stats(ctx, nullptr), -1);

    // Inference entry points must reject a ctx with no loaded model.
    static const uint8_t kRgb[3 * 3 * 3] = {
            255, 0,   0, 0,   255, 0,   0,   0,  255, 255, 255, 0,  0, 255,
            255, 255, 0, 255, 128, 128, 128, 64, 64,  64,  32,  32, 32};
    const aicore_image_view image{kRgb, 3, 3, 9, AICORE_IMAGE_RGB8};
    char* json = aicore_yolo_detect_rgb_json(ctx, kRgb, 3, 3);
    EXPECT_EQ(json, nullptr);
    char* json_path = aicore_yolo_detect_path_json(ctx, "/nonexistent/x.png");
    EXPECT_EQ(json_path, nullptr);

    int32_t dw = 0, dh = 0;
    float* depth = aicore_yolo_depth_rgb(ctx, kRgb, 3, 3, &dw, &dh);
    EXPECT_EQ(depth, nullptr);
    float* depth_path =
            aicore_yolo_depth_path(ctx, "/nonexistent/x.png", &dw, &dh);
    EXPECT_EQ(depth_path, nullptr);
    EXPECT_EQ(aicore_yolo_last_depth_json(ctx), nullptr);
    EXPECT_EQ(aicore_yolo_depth_image(ctx, &image, &dw, &dh), nullptr);
    EXPECT_EQ(aicore_yolo_depth_image(ctx, nullptr, &dw, &dh), nullptr);

    aicore_yolo_segment_result* seg = aicore_yolo_seg_rgb(ctx, kRgb, 3, 3);
    EXPECT_EQ(seg, nullptr);
    EXPECT_EQ(aicore_yolo_seg_image(ctx, &image), nullptr);
    EXPECT_EQ(aicore_yolo_seg_det_count(nullptr), 0);
    EXPECT_EQ(aicore_yolo_seg_det_at(nullptr, 0).score, 0.0f);
    EXPECT_EQ(aicore_yolo_seg_det_class_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_seg_mask_at(nullptr, 0).data, nullptr);

    // Detect typed accessors: NULL ctx and model-less ctx are null-safe
    // (no engine -> no detections -> no names).
    EXPECT_EQ(aicore_yolo_detection_count(nullptr), -1);
    EXPECT_EQ(aicore_yolo_detection_count(ctx), 0);
    EXPECT_EQ(aicore_yolo_detection_at(nullptr, 0).score, 0.0f);
    EXPECT_EQ(aicore_yolo_detection_class_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_detection_class_name(ctx, 0), nullptr);

    // New-task inference entry points must reject a ctx with no loaded
    // model, and their accessors must be null-safe.
    EXPECT_EQ(aicore_yolo_pose_rgb(ctx, kRgb, 3, 3), nullptr);
    EXPECT_EQ(aicore_yolo_obb_rgb(ctx, kRgb, 3, 3), nullptr);
    EXPECT_EQ(aicore_yolo_semantic_rgb(ctx, kRgb, 3, 3), nullptr);
    EXPECT_EQ(aicore_yolo_classify_rgb(ctx, kRgb, 3, 3), nullptr);
    EXPECT_EQ(aicore_yolo_pose_image(ctx, &image), nullptr);
    EXPECT_EQ(aicore_yolo_obb_image(ctx, &image), nullptr);
    EXPECT_EQ(aicore_yolo_semantic_image(ctx, &image), nullptr);
    EXPECT_EQ(aicore_yolo_classify_image(ctx, &image), nullptr);
    EXPECT_EQ(aicore_yolo_pose_det_count(nullptr), 0);
    EXPECT_EQ(aicore_yolo_pose_det_at(nullptr, 0).score, 0.0f);
    EXPECT_EQ(aicore_yolo_pose_kpt_count(nullptr), 0);
    EXPECT_EQ(aicore_yolo_pose_kpt_name(nullptr, -1), nullptr);
    EXPECT_EQ(aicore_yolo_pose_kpt_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_pose_annotation_style(nullptr), nullptr);
    EXPECT_EQ(aicore_yolo_pose_kpt_at(nullptr, 0, 0).x, 0.0f);
    EXPECT_EQ(aicore_yolo_pose_det_class_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_obb_count(nullptr), 0);
    EXPECT_EQ(aicore_yolo_obb_at(nullptr, 0).score, 0.0f);
    EXPECT_EQ(aicore_yolo_obb_class_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_semantic_class_map(nullptr).data, nullptr);
    EXPECT_EQ(aicore_yolo_semantic_num_classes(nullptr), 0);
    EXPECT_EQ(aicore_yolo_semantic_class_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_classify_count(nullptr), 0);
    EXPECT_EQ(aicore_yolo_classify_prob_at(nullptr, 0), 0.0f);
    EXPECT_EQ(aicore_yolo_classify_class_name(nullptr, 0), nullptr);
    EXPECT_EQ(aicore_yolo_context_has_text_input(nullptr), 0);
    EXPECT_EQ(aicore_yolo_context_has_text_input(ctx), 0);

    // Host-weight memory management: no engine loaded -> both must fail
    // cleanly (release/ensure need a live session).
    EXPECT_EQ(aicore_yolo_release_host_weights(nullptr), -1);
    EXPECT_EQ(aicore_yolo_ensure_host_weights(nullptr), -1);
    EXPECT_EQ(aicore_yolo_release_host_weights(ctx), -1);
    EXPECT_EQ(aicore_yolo_ensure_host_weights(ctx), -1);

    // set_detect_thresholds no-ops on NULL and accepts normal values.
    aicore_yolo_set_detect_thresholds(nullptr, 0.5f, 0.6f, 100);  // no-op
    aicore_yolo_set_detect_thresholds(ctx, 0.5f, 0.6f, 100);  // no ctx->engine

    // Loose-NMS recovery (TrackTrack track mode): NULL-safe no-op setter,
    // -1 count on null ctx, 0 rows on a context that never ran, and safe
    // zeroed rows for any index. Recovery rows only appear after a real
    // inference (model tier covers the numeric path).
    aicore_yolo_set_track_recovery(nullptr, 1);  // no-op
    EXPECT_EQ(aicore_yolo_recovery_count(nullptr), -1);
    aicore_yolo_set_track_recovery(ctx, 1);
    EXPECT_EQ(aicore_yolo_recovery_count(ctx), 0);
    const aicore_yolo_detection rec = aicore_yolo_recovery_at(ctx, 0);
    EXPECT_TRUE(rec.score == 0.0f && rec.class_id == 0);
    aicore_yolo_set_track_recovery(ctx, 0);
    EXPECT_EQ(aicore_yolo_recovery_count(ctx), 0);

    aicore_yolo_free(ctx);
    aicore_yolo_options_free(opts);
}

TEST(YoloCApiContract, NullIntrospection) {
    // Introspection on null ctx must not crash and return empty values.
    EXPECT_TRUE(aicore_yolo_context_task(nullptr) == nullptr ||
                std::strcmp(aicore_yolo_context_task(nullptr), "") == 0);
    EXPECT_NE(aicore_yolo_context_device(nullptr), nullptr);
    EXPECT_EQ(aicore_yolo_context_threads(nullptr), 0);
}

TEST(YoloCApiContract, MissingImageLoaderClearsOutputs) {
    // Image loader: nonexistent path must fail and zero the outputs.
    uint8_t* rgb = nullptr;
    int32_t iw = 0, ih = 0;
    EXPECT_EQ(aicore_yolo_load_path_rgb("/nonexistent/x.png", &rgb, &iw, &ih),
              -1);
    EXPECT_TRUE(rgb == nullptr && iw == 0 && ih == 0);
    EXPECT_EQ(aicore_yolo_load_path_rgb(nullptr, &rgb, &iw, &ih), -1);
}

TEST(YoloCApiContract, CatalogRolePartitionAndTextConditioning) {
    // Model catalog contract: task-tagged entries over the full published
    // release (230 = 3 quant x 77 variants minus the bridge's unpublished
    // f32; the 77 include the 5 native reid encoders published 2026-09-19;
    // counts must be stable), plus pinned source conversion recipes
    // (including four original YOLOE segmenters and their BLT text tower).
    const int n_total = aicore_yolo_model_count(AICORE_YOLO_ROLE_ANY);
    EXPECT_EQ(n_total, 377);
    EXPECT_EQ(aicore_yolo_model_at(-1, AICORE_YOLO_ROLE_ANY), nullptr);
    EXPECT_EQ(aicore_yolo_model_at(n_total, AICORE_YOLO_ROLE_ANY), nullptr);
    for (int i = 0; i < n_total; ++i) {
        const aicore_yolo_model_entry* e =
                aicore_yolo_model_at(i, AICORE_YOLO_ROLE_ANY);
        EXPECT_TRUE(e != nullptr && e->filename != nullptr &&
                    e->download_url != nullptr && e->display_name != nullptr &&
                    e->license_note != nullptr && e->task != nullptr);
    }
    // Per-role counts include the published variants and source conversions.
    struct RoleCount {
        enum aicore_yolo_model_role role;
        int expected;
    };
    const RoleCount kRoleCounts[] = {
            {AICORE_YOLO_ROLE_DETECTION,
             122},  // Includes Hyper-YOLO and frozen-vocabulary CC3M source F32
            {AICORE_YOLO_ROLE_DEPTH, 15},    // 5 depth x 3
            {AICORE_YOLO_ROLE_SEGMENT, 34},  // Includes Hyper-YOLO source F32
            {AICORE_YOLO_ROLE_POSE,
             27},  // 5 published + 3 local x 3 + 3 face F32
            {AICORE_YOLO_ROLE_OBB,
             42},  // 10 published + 2 local x 3 + 2 Car/Bus + 4 CSL source F32
            {AICORE_YOLO_ROLE_CLASSIFY,
             40},  // Includes YOLOv5s and ResNet50 source F32/F16
            {AICORE_YOLO_ROLE_SEMANTIC, 30},  // 10 sem (640 + 1024) x 3
            {AICORE_YOLO_ROLE_WORLD, 24},     // 4 published + 4 source x 3
            {AICORE_YOLO_ROLE_YOLOE,
             34},  // 10 YOLOE26 (incl. -pf) x 3 + 4 original YOLOE F32
            {AICORE_YOLO_ROLE_TEXT,
             9},  // 2 towers x 3 + mclip f16/q8_0 + BLT F32
    };
    int role_sum = 0;
    for (const RoleCount& rc : kRoleCounts) {
        const int n = aicore_yolo_model_count(rc.role);
        EXPECT_EQ(n, rc.expected);
        role_sum += n;
        EXPECT_NE(aicore_yolo_model_at(0, rc.role), nullptr);
        EXPECT_EQ(aicore_yolo_model_at(n, rc.role), nullptr);
    }
    // The roles partition the catalog.
    EXPECT_EQ(role_sum, n_total);
    for (const char* filename :
         {"yolov6lite-l-face-source-f32.gguf",
          "yolov6lite-m-face-source-f32.gguf",
          "yolov6lite-s-face-source-f32.gguf",
          "yolo11s-source-f32.gguf",
          "yolo11s-source-f16.gguf",
          "yolo11s-source-q8_0.gguf",
          "yolo11s-seg-source-f32.gguf",
          "yolo11s-seg-source-f16.gguf",
          "yolo11s-seg-source-q8_0.gguf",
          "yolo11s-pose-source-f32.gguf",
          "yolo11s-pose-source-f16.gguf",
          "yolo11s-pose-source-q8_0.gguf",
          "yolo11s-obb-source-f32.gguf",
          "yolo11s-obb-source-f16.gguf",
          "yolo11s-obb-source-q8_0.gguf",
          "yolov5s-cls-source-f32.gguf",
          "yolov5s-cls-source-f16.gguf",
          "yolo11s-cls-source-f32.gguf",
          "yolo11s-cls-source-f16.gguf",
          "yolo11s-cls-source-attention-f16-q8_0.gguf",
          "yolov8s-cls-source-f32.gguf",
          "yolov8s-cls-source-f16.gguf",
          "yolov8s-cls-source-q8_0.gguf",
          "yolov8n-pose-source-f32.gguf",
          "yolov8n-pose-source-f16.gguf",
          "yolov8n-pose-source-q8_0.gguf",
          "yolov8s-obb-source-f32.gguf",
          "yolov8s-obb-source-f16.gguf",
          "yolov8s-obb-source-q8_0.gguf",
          "yolov8s-worldv2-source-f32.gguf",
          "yolov8s-worldv2-source-f16.gguf",
          "yolov8s-worldv2-source-q8_0.gguf",
          "yolov8m-worldv2-source-f32.gguf",
          "yolov8m-worldv2-source-f16.gguf",
          "yolov8m-worldv2-source-q8_0.gguf",
          "yolov8l-worldv2-source-f32.gguf",
          "yolov8l-worldv2-source-f16.gguf",
          "yolov8l-worldv2-source-q8_0.gguf",
          "yolov8x-worldv2-source-f32.gguf",
          "yolov8x-worldv2-source-f16.gguf",
          "yolov8x-worldv2-source-q8_0.gguf",
          "yolov8n-oiv7-source-f32.gguf",
          "yolov8n-oiv7-source-f16.gguf",
          "yolov8n-oiv7-source-q8_0.gguf",
          "yolov8s-oiv7-source-f32.gguf",
          "yolov8s-oiv7-source-f16.gguf",
          "yolov8s-oiv7-source-q8_0.gguf",
          "yolov8m-oiv7-source-f32.gguf",
          "yolov8m-oiv7-source-f16.gguf",
          "yolov8m-oiv7-source-q8_0.gguf",
          "yolov8l-oiv7-source-f32.gguf",
          "yolov8l-oiv7-source-f16.gguf",
          "yolov8l-oiv7-source-q8_0.gguf",
          "yolov8x-oiv7-source-f32.gguf",
          "yolov8x-oiv7-source-f16.gguf",
          "yolov8x-oiv7-source-q8_0.gguf",
          "yolov8x6-oiv7-source-f32.gguf",
          "yolov8x6-oiv7-source-f16.gguf",
          "yolov8x6-oiv7-source-q8_0.gguf",
          "yolov8x-pose-p6-source-f32.gguf",
          "yolov8x-pose-p6-source-f16.gguf",
          "yolov8x-pose-p6-source-q8_0.gguf",
          "yolov10n-source-f32.gguf",
          "yolov10n-source-f16.gguf",
          "yolov10n-source-q8_0.gguf",
          "yolov10s-source-f32.gguf",
          "yolov10s-source-f16.gguf",
          "yolov10s-source-q8_0.gguf",
          "yolov10m-source-f32.gguf",
          "yolov10m-source-f16.gguf",
          "yolov10m-source-q8_0.gguf",
          "yolov10b-source-f32.gguf",
          "yolov10b-source-f16.gguf",
          "yolov10b-source-q8_0.gguf",
          "yolov10l-source-f32.gguf",
          "yolov10l-source-f16.gguf",
          "yolov10l-source-q8_0.gguf",
          "yolov10x-source-f32.gguf",
          "yolov10x-source-f16.gguf",
          "yolov10x-source-q8_0.gguf",
          "yolov9c-source-f32.gguf",
          "yolov9c-source-f16.gguf",
          "yolov9c-source-q8_0.gguf",
          "yolov9e-source-f32.gguf",
          "yolov9e-source-f16.gguf",
          "yolov9e-source-q8_0.gguf",
          "gelan-c-source-f32.gguf",
          "gelan-c-source-f16.gguf",
          "gelan-c-source-f16-feature-regression-q8_0.gguf",
          "gelan-e-source-f32.gguf",
          "gelan-e-source-f16.gguf",
          "gelan-e-source-q8_0.gguf",
          "yolo12n-source-f32.gguf",
          "yolo12n-source-backbone-f32-f16.gguf",
          "yolo12n-source-backbone-f32-last-mlp-q8_0.gguf",
          "yolo12s-source-f32.gguf",
          "yolo12s-source-f16.gguf",
          "yolo12s-source-mlp-q8_0.gguf",
          "yolo12m-source-f32.gguf",
          "yolo12m-source-f16.gguf",
          "yolo12m-source-q8_0.gguf",
          "yolo12l-source-f32.gguf",
          "yolo12l-source-f16.gguf",
          "yolo12l-source-q8_0.gguf",
          "yolo12x-source-f32.gguf",
          "yolo12x-source-backbone-head-f32-f16.gguf",
          "yolo12x-source-q8_0.gguf",
          "yolov7-source-f32.gguf",
          "yolov7-source-f16.gguf",
          "yolov7-source-small-path-f16-q8_0.gguf",
          "yolov5n-source-f32.gguf",
          "yolov5n-source-f16.gguf",
          "yolov5s-source-f32.gguf",
          "yolov5s-source-backbone-f32-f16.gguf",
          "yolov5m-source-f32.gguf",
          "yolov5m-source-f16.gguf",
          "yolov5l-source-f32.gguf",
          "yolov5l-source-f16.gguf",
          "yolov5x-source-f32.gguf",
          "yolov5x-source-f16.gguf",
          "yolov6s-source-f32.gguf",
          "yolov6s6-source-f32.gguf",
          "yolov6s_mbla-source-f32.gguf",
          "yolov6m_mbla-source-f32.gguf",
          "yolov6l_mbla-source-f32.gguf",
          "yolov6x_mbla-source-f32.gguf",
          "gold_yolo_n-source-f32.gguf",
          "gold_yolo_s-source-f32.gguf",
          "gold_yolo_m-source-f32.gguf",
          "gold_yolo_l-source-f32.gguf",
          "doclayout_yolo-source-f32.gguf"}) {
        const auto* entry = aicore_yolo_model_by_filename(filename);
        ASSERT_NE(entry, nullptr);
        const bool supplement =
                std::strncmp(filename, "yolov5s-cls-", 12) == 0 ||
                std::strncmp(filename, "yolov7-", 7) == 0 ||
                std::strcmp(
                        filename,
                        "gelan-c-source-f16-feature-regression-q8_0.gguf") == 0;
        const bool face =
                std::strstr(filename, "-face-source-f32.gguf") != nullptr;
        const std::string expectedUrl =
                face ? std::string(
                               "https://huggingface.co/Asher-1/YOLOv6Face-GGUF/"
                               "resolve/"
                               "cf23001e6d98efd3c715dbb11631086a07f10b5e/") +
                                filename
                     : std::string(
                               "https://huggingface.co/Asher-1/"
                               "AnyLabeling-GGUF/"
                               "resolve/") +
                                (supplement ? "832d14445627a223324666ff8431b974"
                                              "28ff2e8f"
                                            : "7d5471e6ce4781d4c21a116ec999e184"
                                              "f9b2e6fa") +
                                "/yolo_models/" + filename;
        EXPECT_EQ(std::string(entry->download_url), expectedUrl);
        const bool pose = face || std::strstr(filename, "-pose-") != nullptr;
        const bool classify = std::strstr(filename, "-cls-") != nullptr;
        EXPECT_STREQ(entry->task, classify                         ? "classify"
                                  : pose                           ? "pose"
                                  : std::strstr(filename, "-obb-") ? "obb"
                                  : std::strstr(filename, "-seg-") ? "segment"
                                                                   : "detect");
        EXPECT_EQ(entry->end2end,
                  (std::strncmp(filename, "yolov10", 7) == 0 ||
                   std::strncmp(filename, "doclayout_yolo", 14) == 0)
                          ? 1
                          : 0);
        const bool world = std::strstr(filename, "-worldv2-") != nullptr;
        const bool sourceWorldMedium =
                std::strstr(filename, "yolov8m-worldv2-") == filename;
        EXPECT_EQ(entry->text_input, world ? 1 : 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, world && !sourceWorldMedium
                                                             ? 0.1f
                                                     : pose ? 0.5f
                                                            : 0.25f);
        EXPECT_FLOAT_EQ(entry->iou_threshold, world && !sourceWorldMedium ? 0.3f
                                              : entry->end2end            ? 0.7f
                                              : classify ? -1.0f
                                              : pose     ? 0.6f
                                              : std::strstr(filename, "-obb-")
                                                      ? 0.7f
                                                      : 0.45f);
    }
    for (const char* filename :
         {"hyper-yolos-source-f32.gguf", "hyper-yolos-seg-source-f32.gguf",
          "yolov8l-worldv2-cc3m-source-f32.gguf"}) {
        const auto* entry = aicore_yolo_model_by_filename(filename);
        ASSERT_NE(entry, nullptr);
        const bool cc3m = std::strstr(filename, "cc3m") != nullptr;
        EXPECT_STREQ(entry->task,
                     std::strstr(filename, "-seg-") ? "segment" : "detect");
        EXPECT_STREQ(entry->download_url, "");
        EXPECT_EQ(entry->text_input, 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, cc3m ? .1f : .25f);
        EXPECT_FLOAT_EQ(entry->iou_threshold, cc3m ? .3f : .45f);
    }
    for (const char* filename : {"yolov8n-car-bus-obb-source-f32.gguf",
                                 "yolo11s-car-bus-obb-source-f32.gguf",
                                 "yolov5m-obb-csl-dotav15-source-f32.gguf",
                                 "yolov5m-obb-csl-dotav20-source-f32.gguf",
                                 "yolov5n-obb-drone-vehicle-source-f32.gguf",
                                 "yolov5s-obb-csl-dotav10-source-f32.gguf"}) {
        const auto* entry = aicore_yolo_model_by_filename(filename);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->task, "obb");
        EXPECT_STREQ(entry->download_url, "");
        const bool csl = std::strncmp(filename, "yolov5", 6) == 0;
        EXPECT_FLOAT_EQ(entry->confidence_threshold, csl ? .25f : .1f);
        EXPECT_FLOAT_EQ(entry->iou_threshold, csl ? .2f : .5f);
        EXPECT_GT(entry->size_bytes, 0u);
        ASSERT_NE(entry->sha256, nullptr);
        EXPECT_EQ(std::strlen(entry->sha256), 64u);
    }
    // World entries are text-conditioned detectors; YOLOE entries are
    // text-conditioned segmenters; text towers are their own task.
    const aicore_yolo_model_entry* world =
            aicore_yolo_model_by_filename("yolov8s-world-f16.gguf");
    EXPECT_TRUE(world != nullptr && world->text_input == 1 &&
                std::strcmp(world->task, "detect") == 0);
    const aicore_yolo_model_entry* yoloe =
            aicore_yolo_model_by_filename("yoloe-26n-seg-f16.gguf");
    EXPECT_TRUE(yoloe != nullptr && yoloe->text_input == 1 &&
                std::strcmp(yoloe->task, "segment") == 0);
    for (const char* filename :
         {"yoloe-11s-seg-source-f32.gguf", "yoloe-11s-seg-pf-source-f32.gguf",
          "yoloe-v8l-seg-source-f32.gguf",
          "yoloe-v8l-seg-pf-source-f32.gguf"}) {
        const auto* entry = aicore_yolo_model_by_filename(filename);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, filename);
        EXPECT_STREQ(entry->task, "segment");
        EXPECT_EQ(entry->text_input, 1);
        bool in_yoloe_role = false;
        for (int i = 0; i < aicore_yolo_model_count(AICORE_YOLO_ROLE_YOLOE);
             ++i)
            in_yoloe_role |=
                    aicore_yolo_model_at(i, AICORE_YOLO_ROLE_YOLOE) == entry;
        EXPECT_TRUE(in_yoloe_role) << filename;
    }
    const auto* blt =
            aicore_yolo_model_by_filename("mobileclip-blt-source-f32.gguf");
    ASSERT_NE(blt, nullptr);
    EXPECT_STREQ(blt->task, "text");
    EXPECT_EQ(blt->text_input, 1);
    const aicore_yolo_model_entry* clip =
            aicore_yolo_model_by_filename("clip-ViT-B-32-f16.gguf");
    EXPECT_TRUE(clip != nullptr && std::strcmp(clip->task, "text") == 0);
    const aicore_yolo_model_entry* mclip =
            aicore_yolo_model_by_filename("mobileclip2_b-q8_0.gguf");
    EXPECT_TRUE(mclip != nullptr && std::strcmp(mclip->task, "text") == 0);
    const aicore_yolo_model_entry* bridge =
            aicore_yolo_model_by_filename("mclip-labse-vitb32-f16.gguf");
    EXPECT_TRUE(bridge != nullptr && bridge->text_input == 1 &&
                std::strcmp(bridge->task, "text") == 0);
    // The multilingual bridge is published in F16 + Q8_0 (no F32), with
    // Q8_0 listed first (default quant).
    EXPECT_EQ(aicore_yolo_model_by_filename("mclip-labse-vitb32-f32.gguf"),
              nullptr);
    EXPECT_NE(aicore_yolo_model_by_filename("mclip-labse-vitb32-q8_0.gguf"),
              nullptr);
    {
        // The first mclip entry is the Q8_0 default.
        bool saw_q8_first = false;
        for (int i = 0; i < aicore_yolo_model_count(AICORE_YOLO_ROLE_TEXT);
             ++i) {
            const aicore_yolo_model_entry* e =
                    aicore_yolo_model_at(i, AICORE_YOLO_ROLE_TEXT);
            EXPECT_NE(e, nullptr);
            if (std::strncmp(e->filename, "mclip-labse", 11) == 0) {
                EXPECT_EQ(std::strcmp(e->filename,
                                      "mclip-labse-vitb32-q8_0.gguf"),
                          0);
                saw_q8_first = true;
                break;
            }
        }
        EXPECT_TRUE(saw_q8_first);
    }

    const aicore_yolo_model_entry* first =
            aicore_yolo_model_at(0, AICORE_YOLO_ROLE_ANY);
    EXPECT_EQ(aicore_yolo_model_by_filename(first->filename), first);
    EXPECT_EQ(aicore_yolo_model_by_filename("nope.gguf"), nullptr);
    EXPECT_TRUE(aicore_yolo_model_download_base() != nullptr &&
                std::strstr(aicore_yolo_model_download_base(),
                            "yolo_gguf_models") != nullptr);
}

TEST(YoloCApiContract,
     ModelVerificationDistinguishesUnknownNameAndMissingFile) {
    // verify_model contract (no model assets needed): NULL safety, unknown
    // basename and open failure layers.
    aicore_yolo_verify_report vr{};
    EXPECT_EQ(aicore_yolo_verify_model(nullptr, &vr), -1);
    EXPECT_EQ(aicore_yolo_verify_model("", &vr), -1);
    EXPECT_EQ(aicore_yolo_verify_model(nullptr, nullptr), -1);
    EXPECT_EQ(aicore_yolo_verify_model("/nonexistent/model.gguf", &vr), -1);
    EXPECT_EQ(vr.filename_ok, 0);  // basename not in the catalog

    // Catalog-named file that does not exist: basename matches, open fails
    // before the size layer runs.
    aicore_yolo_verify_report vr2{};
    EXPECT_EQ(
            aicore_yolo_verify_model("/nonexistent-dir/yolov8n-f16.gguf", &vr2),
            -1);
    EXPECT_EQ(vr2.filename_ok, 1);
    EXPECT_EQ(vr2.size_ok, 0);
    EXPECT_EQ(vr2.hash_ok, 0);
    EXPECT_EQ(vr2.magic_ok, 0);
    EXPECT_EQ(vr2.task_ok, 0);
}

TEST(YoloCApiContract, ModelVerificationChecksPinnedSourceConversionSize) {
    const auto* entry =
            aicore_yolo_model_by_filename("mobileclip-blt-source-f32.gguf");
    ASSERT_NE(entry, nullptr);
    ASSERT_GT(entry->size_bytes, 1u);
    ASSERT_NE(entry->sha256, nullptr);
    ASSERT_NE(entry->sha256[0], '\0');
    const auto directory = std::filesystem::path(testing::TempDir()) /
                           ("yolo-source-integrity-" +
                            std::to_string(std::chrono::steady_clock::now()
                                                   .time_since_epoch()
                                                   .count()));
    struct RemoveFixture {
        std::filesystem::path path;
        ~RemoveFixture() { std::filesystem::remove_all(path); }
    } cleanup{directory};
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    const auto file = directory / entry->filename;
    std::ofstream stream(file, std::ios::binary);
    stream.put('G');
    stream.close();
    ASSERT_TRUE(stream);

    aicore_yolo_verify_report report{};
    EXPECT_EQ(aicore_yolo_verify_model(file.u8string().c_str(), &report), -1);
    EXPECT_EQ(report.filename_ok, 1);
    EXPECT_EQ(report.size_ok, 0);
    EXPECT_EQ(report.hash_ok, 0);
    EXPECT_EQ(report.magic_ok, 0);
    EXPECT_EQ(report.task_ok, 0);
}

TEST(YoloCApiContract, OwnedCacheAndEmptyContextInfoRelease) {
    // Cache dir / info json.
    char* dir = aicore_yolo_model_cache_dir();
    EXPECT_TRUE(dir != nullptr && std::strlen(dir) > 0);
    aicore_yolo_free_buffer(dir);

    // info_json on a ctx with no model must not crash (returns NULL because
    // there is no model metadata to serialize).
    aicore_yolo_ctx* empty =
            aicore_yolo_load_opts("/nonexistent/y.gguf", nullptr);
    EXPECT_NE(empty, nullptr);
    char* info = aicore_yolo_info_json(empty);
    aicore_yolo_free_buffer(info);  // NULL is a valid no-op input
    aicore_yolo_free(empty);
}

TEST(YoloCApiContract, VisualPromptsClearAndDropDegenerateBoxes) {
    // ---- YOLOE visual prompts (SAVPE) contract ----
    // Null guards first: every new entry point must tolerate NULL.
    aicore_yolo_options_set_visual_prompts(nullptr, nullptr, 0);
    EXPECT_EQ(
            aicore_yolo_options_set_visual_prompt_classes(nullptr, nullptr, 0),
            0);
    EXPECT_EQ(aicore_yolo_options_get_visual_prompt_count(nullptr), 0);
    // A dedicated options struct: the shared one above was already freed.
    aicore_yolo_options* vopts = aicore_yolo_options_new();
    EXPECT_NE(vopts, nullptr);
    EXPECT_EQ(aicore_yolo_gguf_has_savpe(nullptr), 0);
    EXPECT_EQ(aicore_yolo_gguf_has_savpe(""), 0);
    EXPECT_EQ(aicore_yolo_gguf_has_savpe("/nonexistent/y.gguf"), 0);
    EXPECT_EQ(aicore_yolo_context_has_visual_prompts(nullptr), 0);
    // Clearing (NULL array / count <= 0) must reset the count to 0.
    const float kBoxes[] = {10.f,  20.f,  110.f, 220.f,
                            300.f, 400.f, 500.f, 600.f};
    aicore_yolo_options_set_visual_prompts(vopts, kBoxes, 2);
    EXPECT_EQ(aicore_yolo_options_get_visual_prompt_count(vopts), 2);
    const int32_t kUnion[] = {0, 0};
    const int32_t kSeparate[] = {1, 0};
    const int32_t kMissingClass[] = {0, 2};
    const int32_t kNegative[] = {-1, 0};
    EXPECT_EQ(aicore_yolo_options_set_visual_prompt_classes(vopts, kUnion, 2),
              1);
    EXPECT_EQ(
            aicore_yolo_options_set_visual_prompt_classes(vopts, kSeparate, 2),
            1);
    EXPECT_EQ(aicore_yolo_options_set_visual_prompt_classes(vopts, kUnion, 1),
              0);
    EXPECT_EQ(aicore_yolo_options_set_visual_prompt_classes(vopts,
                                                            kMissingClass, 2),
              0);
    EXPECT_EQ(
            aicore_yolo_options_set_visual_prompt_classes(vopts, kNegative, 2),
            0);
    EXPECT_EQ(aicore_yolo_options_set_visual_prompt_classes(vopts, nullptr, 2),
              0);
    EXPECT_EQ(aicore_yolo_options_set_visual_prompt_classes(vopts, nullptr, 0),
              1);
    aicore_yolo_options_set_visual_prompts(vopts, nullptr, 2);
    EXPECT_EQ(aicore_yolo_options_get_visual_prompt_count(vopts), 0);
    aicore_yolo_options_set_visual_prompts(vopts, kBoxes, 2);
    aicore_yolo_options_set_visual_prompts(vopts, kBoxes, -1);
    EXPECT_EQ(aicore_yolo_options_get_visual_prompt_count(vopts), 0);
    // Degenerate boxes (inverted / zero area / non-finite) are dropped; the
    // count only reflects usable prompts.
    const float kMixed[] = {10.f, 20.f, 110.f, 220.f,  // valid
                            50.f, 60.f, 40.f,  80.f,   // inverted x: dropped
                            5.f,  5.f,  5.f,   5.f,    // zero area: dropped
                            0.f,  0.f,  30.f,  40.f};  // valid
    aicore_yolo_options_set_visual_prompts(vopts, kMixed, 4);
    EXPECT_EQ(aicore_yolo_options_get_visual_prompt_count(vopts), 2);
    aicore_yolo_options_set_visual_prompts(vopts, nullptr, 0);
    EXPECT_EQ(aicore_yolo_options_get_visual_prompt_count(vopts), 0);
    EXPECT_EQ(aicore_yolo_options_set_visual_prompt_classes(vopts, kUnion, 2),
              0);

    aicore_yolo_options_free(vopts);
}

TEST(YoloCApiContract, CpuWarmupAndIdempotentShutdown) {
    // Warmup on cpu must succeed without any model loaded.
    EXPECT_EQ(aicore_yolo_warmup_backend("cpu"), 0);
    aicore_yolo_shutdown();
    aicore_yolo_shutdown();  // idempotent
}
