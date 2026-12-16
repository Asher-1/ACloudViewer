// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE C API contract test — fast, no GGUF assets required. Covers ABI,
// options lifecycle, error paths, the model catalog and warmup/shutdown.
// Exercises every exported aicore_dfine_* declaration.

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "aicore/dfine_capi.h"

TEST(DfineCApiContract, AbiAndNullReleaseQueries) {
    EXPECT_GE(aicore_dfine_abi_version(), 1);

    // Null-safe teardown / lifecycle.
    aicore_dfine_free(nullptr);
    aicore_dfine_options_free(nullptr);
    aicore_dfine_free_buffer(nullptr);

    EXPECT_EQ(aicore_dfine_load_opts(nullptr, nullptr), nullptr);
    EXPECT_EQ(aicore_dfine_is_ready(nullptr), 0);
    EXPECT_EQ(aicore_dfine_last_error(nullptr), nullptr);
    EXPECT_EQ(aicore_dfine_detection_count(nullptr), -1);
    EXPECT_EQ(aicore_dfine_set_class_filter(nullptr, nullptr, 0), -1);
    aicore_dfine_detection det{};
    EXPECT_EQ(aicore_dfine_detection_at(nullptr, 0, &det), -1);
    EXPECT_EQ(aicore_dfine_detection_at(nullptr, 0, nullptr), -1);
    EXPECT_EQ(aicore_dfine_context_has_segmentation(nullptr), 0);
    EXPECT_EQ(aicore_dfine_context_has_oriented_boxes(nullptr), 0);
    aicore_dfine_oriented_box oriented{};
    EXPECT_EQ(aicore_dfine_detection_oriented_box(nullptr, 0, &oriented), -1);
    EXPECT_EQ(aicore_dfine_detection_oriented_box(nullptr, 0, nullptr), -1);
    EXPECT_EQ(aicore_dfine_set_iou_threshold(nullptr, 0.7f), -1);
    int32_t width = 9, height = 9;
    EXPECT_EQ(aicore_dfine_detection_mask(nullptr, 0, nullptr, 0, &width,
                                          &height),
              -1);
    EXPECT_EQ(width, 0);
    EXPECT_EQ(height, 0);
    aicore_pipeline_timings timings{};
    EXPECT_EQ(aicore_dfine_last_pipeline_timings(nullptr, &timings), -1);
    EXPECT_EQ(aicore_dfine_detect_image(nullptr, nullptr, 0.f, 0), -1);
}

TEST(DfineCApiContract, ClassFilterOptionsAndFailedLoadIntrospection) {
    // Options lifecycle.
    aicore_dfine_options* opts = aicore_dfine_options_new();
    ASSERT_NE(opts, nullptr);
    aicore_dfine_options_set_device(opts, "cpu");
    aicore_dfine_options_set_threads(opts, 1);

    // Class-filter allowlist: null-safe, copies the array, and must not
    // break loading (the filter is applied at post-process time only).
    aicore_dfine_options_set_class_filter(nullptr, nullptr, 0);
    aicore_dfine_options_set_class_filter(opts, nullptr, 0);
    const uint32_t some_ids[] = {0u, 62u, 63u};
    aicore_dfine_options_set_class_filter(opts, some_ids, 3);
    aicore_dfine_options_set_class_filter(opts, some_ids, 0);  // reset
    aicore_dfine_options_set_class_filter(opts, some_ids, 3);

    // Class names: no model loaded -> NULL and count 0 (NULL ctx and failed
    // load).
    uint32_t n_names = 99u;
    EXPECT_EQ(aicore_dfine_context_class_names(nullptr, &n_names), nullptr);
    EXPECT_EQ(n_names, 0u);
    EXPECT_EQ(aicore_dfine_context_class_names(nullptr, nullptr), nullptr);

    // Loading a nonexistent file must fail cleanly and report an error.
    aicore_dfine_ctx* ctx =
            aicore_dfine_load_opts("/nonexistent/dfine-model.gguf", opts);
    ASSERT_NE(ctx, nullptr);  // ctx is allocated; the model inside failed
    EXPECT_EQ(aicore_dfine_is_ready(ctx), 0);
    EXPECT_EQ(aicore_dfine_set_class_filter(ctx, nullptr, 0), -1);
    EXPECT_NE(aicore_dfine_last_error(ctx), nullptr);

    // Introspection on a failed-load ctx: empty device/variant, zero sizes.
    EXPECT_STREQ(aicore_dfine_context_variant(ctx), "");
    EXPECT_EQ(aicore_dfine_context_image_size(ctx), 0u);
    EXPECT_EQ(aicore_dfine_context_num_classes(ctx), 0u);
    EXPECT_EQ(aicore_dfine_context_has_oriented_boxes(ctx), 0);
    aicore_dfine_oriented_box oriented{};
    EXPECT_EQ(aicore_dfine_detection_oriented_box(ctx, 0, &oriented), -1);
    n_names = 99u;
    EXPECT_EQ(aicore_dfine_context_class_names(ctx, &n_names), nullptr);
    EXPECT_EQ(n_names, 0u);
    EXPECT_NE(aicore_dfine_context_device(ctx), nullptr);
    EXPECT_EQ(aicore_dfine_context_threads(ctx), 0);

    // Detect on a failed-load ctx and with an invalid view both fail.
    EXPECT_EQ(aicore_dfine_detect_image(ctx, nullptr, 0.f, 0), -1);
    aicore_image_view view{};
    EXPECT_EQ(aicore_dfine_detect_image(ctx, &view, 0.f, 0), -1);
    // Timings without a detect: the ctx has none recorded yet.
    aicore_pipeline_timings timings{};
    EXPECT_EQ(aicore_dfine_last_pipeline_timings(ctx, &timings), -1);

    aicore_dfine_free(ctx);
    aicore_dfine_options_free(opts);
}

TEST(DfineCApiContract, CatalogPublishedAndLocalModels) {
    EXPECT_EQ(aicore_dfine_model_count(), 46);
    EXPECT_EQ(aicore_dfine_model_at(-1), nullptr);
    EXPECT_EQ(aicore_dfine_model_at(aicore_dfine_model_count()), nullptr);
    EXPECT_EQ(aicore_dfine_model_default_index(), 0);

    const aicore_dfine_model_entry* first = aicore_dfine_model_at(0);
    ASSERT_TRUE(first != nullptr && first->filename != nullptr &&
                first->download_url != nullptr &&
                first->display_name != nullptr &&
                first->quant_note != nullptr && first->license_note != nullptr);
    EXPECT_STREQ(first->filename, "dfine_s_obj2coco.gguf");
    EXPECT_TRUE(std::strstr(first->download_url, "D-FINE-GGUF") != nullptr);
    EXPECT_TRUE(first->confidence_threshold > 0.f &&
                first->confidence_threshold < 1.f);

    const aicore_dfine_model_entry* by_name =
            aicore_dfine_model_by_filename(first->filename);
    EXPECT_TRUE(by_name != nullptr &&
                std::strcmp(by_name->download_url, first->download_url) == 0);
    const std::string publishedBase =
            "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
            "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/dfine_models/";
    const char* local[] = {"dfine_m_obj2coco.gguf", "dfine_l_obj2coco.gguf",
                           "dfine_x_obj2coco.gguf"};
    for (int i = 0; i < 3; ++i) {
        const auto* entry = aicore_dfine_model_at(i + 1);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, local[i]);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::string(entry->download_url),
                  publishedBase + entry->filename);
        EXPECT_EQ(aicore_dfine_model_by_filename(local[i]), entry);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.4f);
        EXPECT_EQ(entry->segmentation_capable, 0);
    }
    const char* segments[] = {"dfine_seg_n_coco.gguf", "dfine_seg_s_coco.gguf",
                              "dfine_seg_m_coco.gguf", "dfine_seg_l_coco.gguf",
                              "dfine_seg_x_coco.gguf"};
    for (int i = 0; i < 5; ++i) {
        const auto* entry = aicore_dfine_model_at(i + 4);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, segments[i]);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::string(entry->download_url),
                  publishedBase + entry->filename);
        EXPECT_EQ(entry->segmentation_capable, 1);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.5f);
    }
    const char* rtdetr[] = {
            "rtdetrv2s-source-f32.gguf", "rtdetrv2m-source-f32.gguf",
            "rtdetrv2m7x-source-f32.gguf", "rtdetrv2l-source-f32.gguf",
            "rtdetrv2x-source-f32.gguf"};
    for (int i = 0; i < 5; ++i) {
        const auto* entry = aicore_dfine_model_at(i + 9);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, rtdetr[i]);
        EXPECT_EQ(aicore_dfine_model_by_filename(rtdetr[i]), entry);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::string(entry->download_url),
                  publishedBase + entry->filename);
        EXPECT_EQ(entry->segmentation_capable, 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.45f);
    }
    const char* deim[] = {"deimv2_hgnetv2_n_coco-source-f32.gguf",
                          "deimv2_dinov3_s_coco-source-f32.gguf",
                          "deimv2_dinov3_m_coco-source-f32.gguf"};
    for (int i = 0; i < 3; ++i) {
        const auto* entry = aicore_dfine_model_at(i + 14);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, deim[i]);
        EXPECT_EQ(aicore_dfine_model_by_filename(deim[i]), entry);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::string(entry->download_url),
                  publishedBase + entry->filename);
        EXPECT_EQ(entry->segmentation_capable, 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.40f);
    }
    const char* damo[] = {
            "damo_yolo_t-source-f32.gguf", "damo_yolo_s-source-f32.gguf",
            "damo_yolo_m-source-f32.gguf", "damo_yolo_l-source-f32.gguf"};
    for (int i = 0; i < 4; ++i) {
        const auto* entry = aicore_dfine_model_at(i + 17);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, damo[i]);
        EXPECT_EQ(aicore_dfine_model_by_filename(damo[i]), entry);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::string(entry->download_url),
                  publishedBase + entry->filename);
        EXPECT_EQ(entry->segmentation_capable, 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.25f);
    }
    const char* ultralytics[] = {"rtdetr_l-source-f32.gguf",
                                 "rtdetr_x-source-f32.gguf"};
    for (int i = 0; i < 2; ++i) {
        const auto* entry = aicore_dfine_model_at(i + 21);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, ultralytics[i]);
        EXPECT_EQ(aicore_dfine_model_by_filename(ultralytics[i]), entry);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(std::string(entry->download_url),
                  publishedBase + entry->filename);
        EXPECT_EQ(entry->segmentation_capable, 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.45f);
    }
    const auto* paddle = aicore_dfine_model_at(23);
    ASSERT_NE(paddle, nullptr);
    EXPECT_STREQ(paddle->filename, "rtdetr_r50-source-f32.gguf");
    ASSERT_NE(paddle->download_url, nullptr);
    EXPECT_EQ(std::string(paddle->download_url),
              std::string("https://huggingface.co/Asher-1/AnyLabeling-GGUF/"
                          "resolve/832d14445627a223324666ff8431b97428ff2e8f/"
                          "dfine_models/") +
                      paddle->filename);
    EXPECT_EQ(paddle->segmentation_capable, 0);
    EXPECT_FLOAT_EQ(paddle->confidence_threshold, 0.25f);
    const auto* yolox = aicore_dfine_model_at(24);
    ASSERT_NE(yolox, nullptr);
    EXPECT_STREQ(yolox->filename, "yolox_s-source-f32.gguf");
    EXPECT_EQ(aicore_dfine_model_by_filename(yolox->filename), yolox);
    ASSERT_NE(yolox->download_url, nullptr);
    EXPECT_EQ(std::string(yolox->download_url),
              std::string("https://huggingface.co/Asher-1/AnyLabeling-GGUF/"
                          "resolve/832d14445627a223324666ff8431b97428ff2e8f/"
                          "dfine_models/") +
                      yolox->filename);
    EXPECT_EQ(yolox->segmentation_capable, 0);
    EXPECT_FLOAT_EQ(yolox->confidence_threshold, 0.25f);
    for (int i = 0; i < 3; ++i) {
        const char* names[] = {"yolo_nas_s-source-f32.gguf",
                               "yolo_nas_m-source-f32.gguf",
                               "yolo_nas_l-source-f32.gguf"};
        const auto* entry = aicore_dfine_model_at(25 + i);
        ASSERT_NE(entry, nullptr);
        EXPECT_STREQ(entry->filename, names[i]);
        EXPECT_EQ(aicore_dfine_model_by_filename(names[i]), entry);
        ASSERT_NE(entry->download_url, nullptr);
        EXPECT_EQ(
                std::string(entry->download_url),
                std::string("https://huggingface.co/Asher-1/AnyLabeling-GGUF/"
                            "resolve/cdbd61af50552f67923c11dd4924c73a92915b25/"
                            "dfine_models/") +
                        names[i]);
        EXPECT_EQ(entry->segmentation_capable, 0);
        EXPECT_FLOAT_EQ(entry->confidence_threshold, 0.25f);
    }
    EXPECT_EQ(aicore_dfine_model_by_filename("nope.gguf"), nullptr);
    EXPECT_EQ(aicore_dfine_model_by_filename(nullptr), nullptr);
    for (const char* name : {"rio_detr_l_diorr-source-f32.gguf",
                             "rio_detr_l_dota_1_ss-source-f32.gguf",
                             "rio_detr_m_diorr-source-f32.gguf",
                             "rio_detr_m_dota_1_ss-source-f32.gguf",
                             "rio_detr_n_diorr-source-f32.gguf",
                             "rio_detr_n_dota_1_ss-source-f32.gguf",
                             "rio_detr_s_diorr-source-f32.gguf",
                             "rio_detr_s_dota_1_ss-source-f32.gguf",
                             "rio_detr_x_diorr-source-f32.gguf",
                             "rio_detr_x_dota_1_ss-source-f32.gguf"}) {
        const auto* oriented = aicore_dfine_model_by_filename(name);
        ASSERT_NE(oriented, nullptr);
        ASSERT_NE(oriented->download_url, nullptr);
        EXPECT_EQ(
                std::string(oriented->download_url),
                std::string("https://huggingface.co/Asher-1/AnyLabeling-GGUF/"
                            "resolve/2f7bb3ea52f9e58b1bb5ff812a10bc27a2eec009/"
                            "dfine_models/") +
                        name);
        EXPECT_EQ(oriented->segmentation_capable, 0);
        EXPECT_EQ(aicore_dfine_model_has_oriented_boxes(name), 1);
    }
    EXPECT_EQ(aicore_dfine_model_has_oriented_boxes(first->filename), 0);
    EXPECT_EQ(aicore_dfine_model_has_oriented_boxes("rio_detr_unknown.gguf"),
              0);
    EXPECT_EQ(aicore_dfine_model_has_oriented_boxes(nullptr), 0);
    EXPECT_TRUE(aicore_dfine_model_download_base() != nullptr &&
                std::strstr(aicore_dfine_model_download_base(),
                            "D-FINE-GGUF") != nullptr);
}

TEST(DfineCApiContract, CpuWarmupAndIdempotentShutdown) {
    // Device enumeration / warmup.
    EXPECT_EQ(aicore_dfine_warmup_backend("cpu"), 0);
    aicore_dfine_shutdown();
    aicore_dfine_shutdown();  // idempotent
}

TEST(DfineCApiContract, OwnedModelCacheDirectory) {
    char* dir = aicore_dfine_model_cache_dir();
    EXPECT_TRUE(dir != nullptr && std::strlen(dir) > 0);
    aicore_dfine_free_buffer(dir);
}

TEST(DfineCApiContract, WholeBodyPoseAdditiveContract) {
    EXPECT_EQ(aicore_dfine_pose_pipeline_by_detector(nullptr), nullptr);
    EXPECT_EQ(aicore_dfine_pose_pipeline_by_detector("yolox_s-source-f32.gguf"),
              nullptr);
    const auto* pipeline =
            aicore_dfine_pose_pipeline_by_detector("yolox_l-source-f32.gguf");
    ASSERT_NE(pipeline, nullptr);
    EXPECT_STREQ(pipeline->id, "yolox_l_dwpose_ucoco-r20230820");
    for (const char* filename :
         {pipeline->detector_filename, pipeline->pose_filename}) {
        const auto* entry = aicore_dfine_model_by_filename(filename);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->download_url, nullptr);
    }
    EXPECT_EQ(aicore_dfine_model_is_pose(pipeline->pose_filename), 1);
    EXPECT_EQ(aicore_dfine_model_is_pose(pipeline->detector_filename), 0);
    EXPECT_EQ(aicore_dfine_context_has_pose(nullptr), 0);
    EXPECT_EQ(aicore_dfine_load_pose_pipeline_opts(nullptr, nullptr), nullptr);
    EXPECT_EQ(aicore_dfine_pose_image(nullptr, nullptr, nullptr), -1);
    EXPECT_EQ(aicore_dfine_detection_keypoint_count(nullptr, 0), -1);
    EXPECT_EQ(aicore_dfine_detection_keypoint_name(nullptr, 0, 0), nullptr);
    aicore_dfine_keypoint point{};
    EXPECT_EQ(aicore_dfine_detection_keypoint_at(nullptr, 0, 0, &point), -1);
    EXPECT_EQ(aicore_dfine_detection_simcc(nullptr, 0, 0, nullptr, 0), -1);
}

TEST(DfineCApiContract, RTMDetRTMOAdditiveContract) {
    const auto* pipeline = aicore_dfine_pose_pipeline_by_detector(
            "rtmdet_m_coco_person-source-f32.gguf");
    ASSERT_NE(pipeline, nullptr);
    EXPECT_STREQ(pipeline->id, "rtmdet_m_coco_person_rtmo_m-r20240112");
    EXPECT_STREQ(pipeline->pose_filename, "rtmo_m-source-f32.gguf");
    for (const char* filename :
         {pipeline->detector_filename, pipeline->pose_filename}) {
        const auto* entry = aicore_dfine_model_by_filename(filename);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->download_url, nullptr);
    }
    EXPECT_EQ(aicore_dfine_model_is_pose(pipeline->pose_filename), 1);
    EXPECT_EQ(aicore_dfine_model_is_pose(pipeline->detector_filename), 0);
    EXPECT_EQ(aicore_dfine_detection_pose_raw(nullptr, 0, 0, nullptr, 0), -1);
}

TEST(DfineCApiContract, TypedLanes) {
    const auto* entry = aicore_dfine_model_by_filename(
            "clrnet_tusimple_r18-source-f32.gguf");
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->download_url, nullptr);
    EXPECT_FLOAT_EQ(entry->confidence_threshold, .4f);
    EXPECT_EQ(aicore_dfine_model_is_lane(entry->filename), 1);
    EXPECT_EQ(aicore_dfine_model_is_pose(entry->filename), 0);
    EXPECT_EQ(aicore_dfine_model_is_lane(nullptr), 0);
    EXPECT_EQ(aicore_dfine_model_is_lane("rtmo_m-source-f32.gguf"), 0);
    EXPECT_EQ(aicore_dfine_context_has_lanes(nullptr), 0);
    EXPECT_EQ(aicore_dfine_detect_lanes_image(nullptr, nullptr), -1);
    EXPECT_EQ(aicore_dfine_lane_count(nullptr), -1);
    EXPECT_EQ(aicore_dfine_lane_score(nullptr, 0), -1.f);
    EXPECT_EQ(aicore_dfine_lane_point_count(nullptr, 0), -1);
    EXPECT_EQ(aicore_dfine_lane_spline_point_count(nullptr, 0), -1);
    aicore_dfine_lane_point point{};
    EXPECT_EQ(aicore_dfine_lane_point_at(nullptr, 0, 0, &point), -1);
    EXPECT_EQ(aicore_dfine_lane_spline_point_at(nullptr, 0, 0, &point), -1);
    EXPECT_EQ(aicore_dfine_lane_raw(nullptr, nullptr, 0), -1);
}

TEST(DfineCApiContract, TypedClassification) {
    const auto* entry = aicore_dfine_model_by_filename(
            "internimage_l_22kto1k_384-source-f32.gguf");
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->download_url, nullptr);
    EXPECT_EQ(entry->segmentation_capable, 0);
    EXPECT_EQ(aicore_dfine_model_is_classification(entry->filename), 1);
    EXPECT_EQ(aicore_dfine_model_is_classification(nullptr), 0);
    EXPECT_EQ(aicore_dfine_model_is_classification("dfine_s_obj2coco.gguf"), 0);
    EXPECT_EQ(aicore_dfine_model_is_lane(entry->filename), 0);
    EXPECT_EQ(aicore_dfine_model_is_pose(entry->filename), 0);
    EXPECT_EQ(aicore_dfine_context_has_classification(nullptr), 0);
    EXPECT_EQ(aicore_dfine_classify_image(nullptr, nullptr), -1);
    EXPECT_EQ(aicore_dfine_classification_count(nullptr), -1);
    aicore_dfine_classification item{};
    EXPECT_EQ(aicore_dfine_classification_at(nullptr, 0, &item), -1);
    EXPECT_EQ(aicore_dfine_classification_logits(nullptr, nullptr, 0), -1);
    auto* options = aicore_dfine_options_new();
    aicore_dfine_options_set_device(options, "cpu");
    auto* context =
            aicore_dfine_load_opts("/nonexistent/classifier.gguf", options);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(aicore_dfine_context_has_classification(context), 0);
    EXPECT_EQ(aicore_dfine_classify_image(context, nullptr), -1);
    EXPECT_EQ(aicore_dfine_classification_count(context), -1);
    EXPECT_EQ(aicore_dfine_classification_at(context, 0, &item), -1);
    EXPECT_EQ(aicore_dfine_classification_logits(context, nullptr, 0), -1);
    aicore_pipeline_timings timings{};
    EXPECT_EQ(aicore_dfine_last_pipeline_timings(context, &timings), -1);
    aicore_dfine_free(context);
    aicore_dfine_options_free(options);
}

TEST(DfineCApiContract, ChineseClipRolesAndInvalidInputs) {
    EXPECT_EQ(aicore_dfine_model_clip_role(nullptr), 0);
    EXPECT_EQ(aicore_dfine_model_clip_role("edge-sam-source-f32.gguf"), 0);
    const char* names[] = {"chinese_clip_vit_b16_image-source-f32.gguf",
                           "chinese_clip_vit_b16_text-source-f32.gguf"};
    for (int i = 0; i < 2; ++i) {
        const auto* entry = aicore_dfine_model_by_filename(names[i]);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->download_url, nullptr);
        EXPECT_EQ(aicore_dfine_model_clip_role(names[i]), i + 1);
        EXPECT_EQ(aicore_dfine_model_is_classification(names[i]), 0);
    }
    EXPECT_EQ(aicore_dfine_load_clip_opts(nullptr, nullptr, nullptr), nullptr);
    EXPECT_EQ(aicore_dfine_context_has_clip(nullptr), 0);
    EXPECT_EQ(aicore_dfine_clip_encode_text(nullptr, ""), -1);
    EXPECT_EQ(aicore_dfine_clip_encode_image(nullptr, nullptr), -1);
    EXPECT_EQ(aicore_dfine_clip_tokens(nullptr, nullptr, 0), -1);
    EXPECT_EQ(aicore_dfine_clip_set_classes(nullptr, nullptr, 0), -1);
    EXPECT_EQ(aicore_dfine_clip_classify_image(nullptr, nullptr), -1);
    size_t count = 123;
    EXPECT_EQ(aicore_dfine_clip_embedding(nullptr, 0, 0, &count), nullptr);
    EXPECT_EQ(count, 0u);
    count = 123;
    EXPECT_EQ(aicore_dfine_clip_probabilities(nullptr, &count), nullptr);
    EXPECT_EQ(count, 0u);
    auto* options = aicore_dfine_options_new();
    ASSERT_NE(options, nullptr);
    aicore_dfine_options_set_device(options, "cuda:0");
    auto* ctx = aicore_dfine_load_clip_opts("/nonexistent/image.gguf",
                                            "/nonexistent/text.gguf", options);
    aicore_dfine_options_free(options);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(aicore_dfine_is_ready(ctx), 0);
    EXPECT_EQ(aicore_dfine_context_has_clip(ctx), 0);
    EXPECT_NE(aicore_dfine_last_error(ctx), nullptr);
    EXPECT_EQ(aicore_dfine_clip_encode_text(ctx, nullptr), -1);
    EXPECT_EQ(aicore_dfine_clip_encode_image(ctx, nullptr), -1);
    EXPECT_EQ(aicore_dfine_clip_tokens(ctx, nullptr, 0), -1);
    EXPECT_EQ(aicore_dfine_clip_set_classes(ctx, names, 2), -1);
    EXPECT_EQ(aicore_dfine_clip_classify_image(ctx, nullptr), -1);
    EXPECT_EQ(aicore_dfine_clip_embedding(ctx, 1, 1, &count), nullptr);
    EXPECT_EQ(count, 0u);
    EXPECT_EQ(aicore_dfine_clip_probabilities(ctx, &count), nullptr);
    EXPECT_EQ(count, 0u);
    aicore_dfine_free(ctx);
}
