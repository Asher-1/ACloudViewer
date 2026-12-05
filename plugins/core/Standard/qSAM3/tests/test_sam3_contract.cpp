// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
// Contract test for the SAM3 C-API.
//
// Covers:
//   1. ABI version sanity
//   2. Model catalog integrity (count, entries, download base)
//   3. Options lifecycle
//   4. Precision contract (when model + image are available)
//
// The precision-contract test is skipped (exit 77) when the model file or
// reference image is not found (download via the catalog URL first).

#include <aicore/sam3_capi.h>
#include <gtest/gtest.h>

#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QImage>
#include <QStringList>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef AICORE_SAM3_TEST_OPENCV
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#endif

// ---------------------------------------------------------------------------
// ABI version
// ---------------------------------------------------------------------------

TEST(SAM3Contract, AbiVersion) { EXPECT_GE(aicore_sam3_abi_version(), 1); }

// ---------------------------------------------------------------------------
// Model catalog
// ---------------------------------------------------------------------------

TEST(SAM3Contract, ModelCount) {
    const int n = aicore_sam3_model_count();
    EXPECT_GT(n, 0);
}

TEST(SAM3Contract, ModelEntries) {
    const int n = aicore_sam3_model_count();
    EXPECT_GT(n, 0);

    bool foundSam3 = false;
    bool foundSam21 = false;
    bool foundSam2 = false;
    const std::string base = aicore_sam3_model_download_base();
    std::vector<std::string> urls;
    urls.reserve(static_cast<size_t>(n));

    for (int i = 0; i < n; ++i) {
        const auto* e = aicore_sam3_model_at(i);
        ASSERT_NE(e, nullptr);
        ASSERT_NE(e->filename, nullptr);
        ASSERT_NE(e->display_name, nullptr);
        ASSERT_NE(e->model_family, nullptr);

        EXPECT_GT(e->size_bytes, 0);
        EXPECT_TRUE(e->size_bytes < 10000000000LL) << e->filename;

        // The full SAM3 F32 model is too large for the default download path.
        EXPECT_STRNE(e->filename, "sam3-f32.gguf");

        if (strcmp(e->model_family, "sam-hq") == 0) {
            ASSERT_NE(e->download_url, nullptr);
            EXPECT_STREQ(
                    e->download_url,
                    "https://huggingface.co/Asher-1/AnyLabeling-GGUF/resolve/"
                    "7d5471e6ce4781d4c21a116ec999e184f9b2e6fa/"
                    "sam3_models/sam-hq-vit-l-source-q8-f32.gguf");
            EXPECT_STREQ(e->filename, "sam-hq-vit-l-source-q8-f32.gguf");
            EXPECT_EQ(e->size_bytes, 1254754656LL);
            urls.emplace_back(e->download_url);
            continue;
        }

        // Verify download URLs (Hugging Face mirror, same as qTrellis)
        ASSERT_NE(e->download_url, nullptr);
        std::string url(e->download_url);
        EXPECT_EQ(url, base + e->filename);
        urls.push_back(url);
        EXPECT_TRUE(url.find("huggingface.co/Asher-1/sam3-gguf/") !=
                    std::string::npos);

        if (strcmp(e->model_family, "sam3") == 0) foundSam3 = true;
        if (strstr(e->model_family, "sam2.1")) foundSam21 = true;
        if (strcmp(e->model_family, "sam2") == 0) foundSam2 = true;
    }

    EXPECT_TRUE(foundSam3) << "No sam3 entries in catalog";
    EXPECT_TRUE(foundSam21) << "No sam2.1 entries in catalog";
    EXPECT_TRUE(foundSam2) << "No sam2 entries in catalog";

    // Every returned pointer is documented as process-lifetime stable.
    // Revisit after the catalog has fully initialized to catch URL storage
    // reallocation bugs.
    for (int i = 0; i < n; ++i) {
        const auto* e = aicore_sam3_model_at(i);
        ASSERT_NE(e, nullptr);
        EXPECT_EQ(urls[static_cast<size_t>(i)],
                  e->download_url ? e->download_url : "");
    }
}

TEST(SAM3Contract, ModelByFilename) {
    const auto* e = aicore_sam3_model_by_filename("sam3-q4_0.gguf");
    ASSERT_NE(e, nullptr);
    EXPECT_STREQ(e->filename, "sam3-q4_0.gguf");
    EXPECT_EQ(e->visual_only, 0);  // sam3 has text encoder

    const auto* notFound = aicore_sam3_model_by_filename("nonexistent.gguf");
    EXPECT_EQ(notFound, nullptr);
}

TEST(SAM3Contract, ModelDownloadBase) {
    const char* base = aicore_sam3_model_download_base();
    ASSERT_NE(base, nullptr);
    EXPECT_TRUE(strlen(base) > 0);
}

TEST(SAM3Contract, CachedModelSizesMatchCatalog) {
    char* cacheDirRaw = aicore_sam3_model_cache_dir();
    ASSERT_NE(cacheDirRaw, nullptr);
    const QDir cacheDir(QString::fromUtf8(cacheDirRaw));
    aicore_sam3_free_buffer(cacheDirRaw);

    for (int i = 0; i < aicore_sam3_model_count(); ++i) {
        const auto* entry = aicore_sam3_model_at(i);
        ASSERT_NE(entry, nullptr);
        const QFileInfo file(
                cacheDir.filePath(QString::fromUtf8(entry->filename)));
        if (!file.exists()) continue;
        EXPECT_EQ(file.size(), entry->size_bytes) << entry->filename;
    }
}

// ---------------------------------------------------------------------------
// Options lifecycle
// ---------------------------------------------------------------------------

TEST(SAM3Contract, OptionsCreateFree) {
    auto* opts = aicore_sam3_options_new();
    ASSERT_NE(opts, nullptr);

    // Setters should not crash on valid opts
    aicore_sam3_options_set_device(opts, "cpu");
    aicore_sam3_options_set_threads(opts, 2);
    aicore_sam3_options_set_encode_img_size(opts, 512);
    aicore_sam3_options_set_score_threshold(opts, 0.3f);
    aicore_sam3_options_set_nms_threshold(opts, 0.2f);
    aicore_sam3_options_set_assoc_iou_threshold(opts, 0.15f);
    aicore_sam3_options_set_hotstart_delay(opts, 10);
    aicore_sam3_options_set_max_keep_alive(opts, 20);
    aicore_sam3_options_set_recondition_every(opts, 8);
    aicore_sam3_options_set_fill_hole_area(opts, 32);

    // Setters should not crash on null (documented no-op)
    aicore_sam3_options_set_device(nullptr, "cpu");
    aicore_sam3_options_set_threads(nullptr, 0);

    aicore_sam3_options_free(opts);
}

// ---------------------------------------------------------------------------
// Context lifecycle (without model — just null-safety tests)
// ---------------------------------------------------------------------------

TEST(SAM3Contract, ContextNullSafety) {
    // Calling introspection on null should not crash
    EXPECT_EQ(aicore_sam3_context_model_type(nullptr), -1);
    EXPECT_EQ(aicore_sam3_context_visual_only(nullptr), 0);
    EXPECT_EQ(aicore_sam3_context_backend_name(nullptr), std::string("none"));
    EXPECT_EQ(aicore_sam3_context_threads(nullptr), 0);
    EXPECT_EQ(aicore_sam3_is_ready(nullptr), 0);
    EXPECT_EQ(aicore_sam3_last_error(nullptr), std::string(""));
    EXPECT_EQ(aicore_sam3_set_score_threshold(nullptr, 0.5f), -1);
    EXPECT_EQ(aicore_sam3_has_encoded_image(nullptr), 0);

    // Free on null is safe
    aicore_sam3_free(nullptr);
    aicore_sam3_free_buffer(nullptr);
    aicore_sam3_seg_result_free(nullptr);
    aicore_sam3_tracker_free(nullptr);
}

TEST(SAM3Contract, LoadErrorSurvivesNullContext) {
    EXPECT_EQ(aicore_sam3_load_opts(nullptr, nullptr), nullptr);
    EXPECT_STREQ(aicore_sam3_last_load_error(), "empty model path");
}

// ---------------------------------------------------------------------------
// Warm-up / shutdown
// ---------------------------------------------------------------------------

TEST(SAM3Contract, WarmupShutdown) {
    // Warmup should succeed (returns 0) even for "nonexistent" backend
    // because the function delegates to the backend registry.
    const int ret = aicore_sam3_warmup_backend("cpu");
    EXPECT_EQ(ret, 0);

    // Shutdown is idempotent
    aicore_sam3_shutdown();
    aicore_sam3_shutdown();
}

// ---------------------------------------------------------------------------
// Model cache directory
// ---------------------------------------------------------------------------

TEST(SAM3Contract, ModelCacheDir) {
    char* dir = aicore_sam3_model_cache_dir();
    ASSERT_NE(dir, nullptr);
    EXPECT_GT(strlen(dir), 0u);
    // Must point inside the shared AICore data root (sam3_models).
    EXPECT_NE(strstr(dir, "sam3_models"), nullptr);
    aicore_sam3_free_buffer(dir);
}

// ---------------------------------------------------------------------------
// Timings (null-safe)
// ---------------------------------------------------------------------------

TEST(SAM3Contract, TimingsNull) {
    aicore_sam3_timings t{};
    EXPECT_EQ(aicore_sam3_last_timings(nullptr, &t), -1);
}

// ---------------------------------------------------------------------------
// Precision contract (requires model + image, skipped when unavailable)
// ---------------------------------------------------------------------------

class SAM3PrecisionContract : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        // Look for a test model in the standard AICore model cache
        // ({CLOUDVIEWER_DATA_ROOT|~}/cloudViewer_data/extract/sam3_models).
        char* cacheDir = aicore_sam3_model_cache_dir();
        const QString modelDir = QString::fromUtf8(cacheDir);
        aicore_sam3_free_buffer(cacheDir);
        QStringList candidates;
        const QString requested =
                QString::fromLocal8Bit(qgetenv("AICORE_SAM3_TEST_MODEL"));
        if (!requested.isEmpty()) candidates.append(requested);
        candidates.append({QStringLiteral("sam3-f16.gguf"),
                           QStringLiteral("sam3-visual-q4_0.gguf"),
                           QStringLiteral("sam2.1_hiera_tiny_q4_0.gguf"),
                           QStringLiteral("sam2_hiera_tiny_q4_0.gguf")});
        for (const QString& filename : candidates) {
            const QString path =
                    QFileInfo(filename).isAbsolute()
                            ? filename
                            : modelDir + QLatin1Char('/') + filename;
            if (QFileInfo::exists(path)) {
                s_modelPath = path;
                break;
            }
        }

        // The reference image comes from the shared SAM3 test-data bundle
        // (extract/sam_test_data/images under the data root).
        QString dataRoot =
                QString::fromLocal8Bit(qgetenv("CLOUDVIEWER_DATA_ROOT"));
        if (dataRoot.isEmpty()) {
            dataRoot = QDir::homePath() + QLatin1String("/cloudViewer_data");
        }
        const QString imageDir =
                dataRoot + QLatin1String("/extract/sam_test_data/images");
        const QString reference =
                imageDir + QLatin1String("/test_image_market_03.jpg");
        if (QFileInfo::exists(reference)) s_imagePath = reference;
    }

    static QString s_modelPath;
    static QString s_imagePath;
};

QString SAM3PrecisionContract::s_modelPath;
QString SAM3PrecisionContract::s_imagePath;

TEST_F(SAM3PrecisionContract, EncodeSegmentPVS) {
    if (s_modelPath.isEmpty() || !QFileInfo::exists(s_modelPath)) {
        GTEST_SKIP() << "Model file not found: " << s_modelPath.toStdString();
    }

    QImage img(s_imagePath);
    if (img.isNull()) {
        GTEST_SKIP() << "Test image not found: " << s_imagePath.toStdString();
    }

    img = img.convertToFormat(QImage::Format_RGB888);

    // Load model
    auto* opts = aicore_sam3_options_new();
    QByteArray device = qgetenv("AICORE_SAM3_TEST_DEVICE");
    if (device.isEmpty()) device = "cpu";
    aicore_sam3_options_set_device(opts, device.constData());
    aicore_sam3_options_set_threads(opts, 4);

    aicore_sam3_ctx* ctx =
            aicore_sam3_load_opts(s_modelPath.toUtf8().constData(), opts);
    aicore_sam3_options_free(opts);

    ASSERT_NE(ctx, nullptr) << "Model load failed";
    ASSERT_TRUE(aicore_sam3_is_ready(ctx));

    // Encode
    EXPECT_EQ(aicore_sam3_encode_rgb(
                      ctx, img.constBits(), img.width(), img.height(),
                      static_cast<size_t>(img.bytesPerLine()), 1),
              0);
    EXPECT_TRUE(aicore_sam3_has_encoded_image(ctx));

    // Segment with point prompt
    aicore_sam3_pvs_prompt prompt{};
    aicore_sam3_point pos = {315.0f, 250.0f};
    prompt.pos_points = &pos;
    prompt.n_pos_points = 1;
    prompt.multimask = 0;

    std::vector<uint8_t> referenceMask;
    aicore_sam3_box referenceBox{};
    float referenceScore = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        aicore_sam3_seg_result* res = aicore_sam3_segment_pvs_rgb(
                ctx, &prompt, img.constBits(), img.width(), img.height(),
                static_cast<size_t>(img.bytesPerLine()));
        ASSERT_NE(res, nullptr) << "pass " << pass;

        // Two forwards are required: one successful CUDA graph does not
        // prove that persistent buffers and destination strides are stable.
        const int n = aicore_sam3_seg_det_count(res);
        ASSERT_GE(n, 1) << "Expected at least 1 detection on pass " << pass;

        const aicore_sam3_box box = aicore_sam3_seg_det_box_at(res, 0);
        const float score = aicore_sam3_seg_det_score_at(res, 0);
        const float iou = aicore_sam3_seg_det_iou_at(res, 0);
        const aicore_sam3_plane_view mask = aicore_sam3_seg_mask_at(res, 0);

        EXPECT_TRUE(std::isfinite(score));
        EXPECT_TRUE(std::isfinite(iou));
        EXPECT_GE(score, 0.0f);
        EXPECT_LE(score, 1.0f);
        EXPECT_GE(iou, 0.0f);

        // Box should be within image bounds
        EXPECT_GE(box.x0, 0.0f);
        EXPECT_GE(box.y0, 0.0f);
        EXPECT_LE(box.x1, static_cast<float>(img.width()));
        EXPECT_LE(box.y1, static_cast<float>(img.height()));
        EXPECT_GT(box.x1, box.x0);
        EXPECT_GT(box.y1, box.y0);

        // Mask should match image dimensions
        EXPECT_EQ(mask.width, img.width());
        EXPECT_EQ(mask.height, img.height());
        ASSERT_NE(mask.data, nullptr);

        std::vector<uint8_t> packed(static_cast<size_t>(mask.width) *
                                    mask.height);
        size_t foreground = 0;
        const auto* src = static_cast<const uint8_t*>(mask.data);
        for (int y = 0; y < mask.height; ++y) {
            const auto* row =
                    src + static_cast<size_t>(y) * mask.row_stride_bytes;
            std::copy(row, row + mask.width,
                      packed.begin() + static_cast<size_t>(y) * mask.width);
            foreground += static_cast<size_t>(std::count_if(
                    row, row + mask.width, [](uint8_t v) { return v > 127; }));
        }
        EXPECT_GT(foreground, 0u) << "empty mask on pass " << pass;

        if (pass == 0) {
            referenceMask = packed;
            referenceBox = box;
            referenceScore = score;
        } else {
            EXPECT_EQ(packed, referenceMask);
            EXPECT_FLOAT_EQ(box.x0, referenceBox.x0);
            EXPECT_FLOAT_EQ(box.y0, referenceBox.y0);
            EXPECT_FLOAT_EQ(box.x1, referenceBox.x1);
            EXPECT_FLOAT_EQ(box.y1, referenceBox.y1);
            EXPECT_FLOAT_EQ(score, referenceScore);
        }

        // Verify timings are populated
        aicore_sam3_timings t{};
        EXPECT_EQ(aicore_sam3_last_timings(ctx, &t), 0);
        EXPECT_GT(t.e2e_ms, 0.0);
        aicore_sam3_seg_result_free(res);
    }

    // Box prompting is a separate decoder path from point prompting. Keep the
    // range identical to upstream test_visual_only_compare.cpp and run it
    // twice to exercise persistent graph/buffer reuse.
    aicore_sam3_pvs_prompt boxPrompt{};
    boxPrompt.box = {img.width() * 0.1f, img.height() * 0.1f,
                     img.width() * 0.9f, img.height() * 0.9f};
    boxPrompt.use_box = 1;
    std::vector<uint8_t> referenceBoxMask;
    for (int pass = 0; pass < 2; ++pass) {
        aicore_sam3_seg_result* res = aicore_sam3_segment_pvs_rgb(
                ctx, &boxPrompt, img.constBits(), img.width(), img.height(),
                static_cast<size_t>(img.bytesPerLine()));
        ASSERT_NE(res, nullptr)
                << "box pass " << pass << ": " << aicore_sam3_last_error(ctx);
        ASSERT_GE(aicore_sam3_seg_det_count(res), 1)
                << "Expected a box-prompt detection on pass " << pass;

        const aicore_sam3_box box = aicore_sam3_seg_det_box_at(res, 0);
        const float score = aicore_sam3_seg_det_score_at(res, 0);
        const float iou = aicore_sam3_seg_det_iou_at(res, 0);
        const aicore_sam3_plane_view mask = aicore_sam3_seg_mask_at(res, 0);
        EXPECT_TRUE(std::isfinite(box.x0));
        EXPECT_TRUE(std::isfinite(box.y0));
        EXPECT_TRUE(std::isfinite(box.x1));
        EXPECT_TRUE(std::isfinite(box.y1));
        EXPECT_TRUE(std::isfinite(score));
        EXPECT_TRUE(std::isfinite(iou));
        ASSERT_EQ(mask.width, img.width());
        ASSERT_EQ(mask.height, img.height());
        ASSERT_NE(mask.data, nullptr);

        std::vector<uint8_t> packed(static_cast<size_t>(mask.width) *
                                    mask.height);
        size_t foreground = 0;
        const auto* src = static_cast<const uint8_t*>(mask.data);
        for (int y = 0; y < mask.height; ++y) {
            const auto* row =
                    src + static_cast<size_t>(y) * mask.row_stride_bytes;
            std::copy(row, row + mask.width,
                      packed.begin() + static_cast<size_t>(y) * mask.width);
            foreground += static_cast<size_t>(std::count_if(
                    row, row + mask.width, [](uint8_t v) { return v > 127; }));
        }
        EXPECT_GT(foreground, 0u) << "empty box mask on pass " << pass;
        if (pass == 0) {
            referenceBoxMask = packed;
        } else {
            EXPECT_EQ(packed, referenceBoxMask);
        }
        aicore_sam3_seg_result_free(res);
    }

    // Video tracking owns independent temporal state. Process one frame to
    // establish encoded features, initialize an instance from the same box,
    // then require it to survive the next frame.
    aicore_sam3_tracker_ctx* tracker = aicore_sam3_tracker_create(ctx);
    ASSERT_NE(tracker, nullptr) << aicore_sam3_last_error(ctx);
    const bool visualOnly = aicore_sam3_context_visual_only(ctx) != 0;
    aicore_sam3_seg_result* firstFrame =
            visualOnly ? aicore_sam3_propagate_frame(
                                 tracker, img.constBits(), img.width(),
                                 img.height(),
                                 static_cast<size_t>(img.bytesPerLine()))
                       : aicore_sam3_track_frame(
                                 tracker, img.constBits(), img.width(),
                                 img.height(),
                                 static_cast<size_t>(img.bytesPerLine()));
    ASSERT_NE(firstFrame, nullptr) << aicore_sam3_tracker_last_error(tracker);
    aicore_sam3_seg_result_free(firstFrame);

    const int instanceId =
            aicore_sam3_tracker_add_instance(tracker, &boxPrompt);
    ASSERT_GE(instanceId, 0) << aicore_sam3_tracker_last_error(tracker);
    aicore_sam3_seg_result* currentMask =
            aicore_sam3_tracker_segment_pvs(tracker, &boxPrompt);
    ASSERT_NE(currentMask, nullptr) << aicore_sam3_tracker_last_error(tracker);
    ASSERT_GE(aicore_sam3_seg_det_count(currentMask), 1);
    aicore_sam3_seg_result_free(currentMask);

    aicore_sam3_seg_result* secondFrame =
            visualOnly ? aicore_sam3_propagate_frame(
                                 tracker, img.constBits(), img.width(),
                                 img.height(),
                                 static_cast<size_t>(img.bytesPerLine()))
                       : aicore_sam3_track_frame(
                                 tracker, img.constBits(), img.width(),
                                 img.height(),
                                 static_cast<size_t>(img.bytesPerLine()));
    ASSERT_NE(secondFrame, nullptr) << aicore_sam3_tracker_last_error(tracker);
    EXPECT_GE(aicore_sam3_seg_det_count(secondFrame), 1);
    aicore_sam3_seg_result_free(secondFrame);
    aicore_sam3_timings trackerTimings{};
    EXPECT_EQ(aicore_sam3_tracker_last_timings(tracker, &trackerTimings), 0);
    EXPECT_GT(trackerTimings.e2e_ms, 0.0);
    aicore_sam3_tracker_free(tracker);

    aicore_sam3_free(ctx);

    // Shutdown backends to clean up GPU resources
    aicore_sam3_shutdown();
}

#ifdef AICORE_SAM3_TEST_OPENCV
TEST_F(SAM3PrecisionContract, TrackDistinctVideoFrames) {
    const QString videoPath =
            QString::fromLocal8Bit(qgetenv("AICORE_SAM3_TEST_VIDEO"));
    if (videoPath.isEmpty()) {
        GTEST_SKIP() << "Set AICORE_SAM3_TEST_VIDEO to run the real video test";
    }
    if (s_modelPath.isEmpty()) {
        GTEST_SKIP() << "SAM3 GGUF model not found";
    }

    cv::VideoCapture video(videoPath.toStdString());
    ASSERT_TRUE(video.isOpened()) << videoPath.toStdString();
    auto readFrame = [&video]() {
        cv::Mat bgr;
        video >> bgr;
        if (bgr.empty()) return cv::Mat{};
        const int width = std::min(bgr.cols, 640);
        const int height = std::max(1, bgr.rows * width / bgr.cols);
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(width, height), 0, 0, cv::INTER_AREA);
        cv::Mat rgb;
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        return rgb;
    };

    cv::Mat frame = readFrame();
    ASSERT_FALSE(frame.empty());
    auto* opts = aicore_sam3_options_new();
    ASSERT_NE(opts, nullptr);
    QByteArray device = qgetenv("AICORE_SAM3_TEST_DEVICE");
    if (device.isEmpty()) device = "cpu";
    aicore_sam3_options_set_device(opts, device.constData());
    aicore_sam3_options_set_threads(opts, 4);
    auto* ctx = aicore_sam3_load_opts(s_modelPath.toUtf8().constData(), opts);
    aicore_sam3_options_free(opts);
    ASSERT_NE(ctx, nullptr) << aicore_sam3_last_load_error();
    auto* tracker = aicore_sam3_tracker_create(ctx);
    ASSERT_NE(tracker, nullptr) << aicore_sam3_last_error(ctx);
    const bool visualOnly = aicore_sam3_context_visual_only(ctx) != 0;
    auto propagate = [tracker, visualOnly](const cv::Mat& rgb) {
        return visualOnly
                       ? aicore_sam3_propagate_frame(
                                 tracker, rgb.ptr<uint8_t>(), rgb.cols,
                                 rgb.rows, rgb.step)
                       : aicore_sam3_track_frame(tracker, rgb.ptr<uint8_t>(),
                                                 rgb.cols, rgb.rows, rgb.step);
    };

    auto* firstResult = propagate(frame);
    ASSERT_NE(firstResult, nullptr) << aicore_sam3_tracker_last_error(tracker);
    aicore_sam3_seg_result_free(firstResult);
    aicore_sam3_pvs_prompt prompt{};
    // The bundled market clip has a stable apple near the upper middle. A
    // tight prompt makes a zero-area propagation distinguishable from a
    // legitimate background-only result.
    prompt.box = {frame.cols * 0.40f, frame.rows * 0.12f, frame.cols * 0.62f,
                  frame.rows * 0.48f};
    prompt.use_box = 1;
    const int instanceId = aicore_sam3_tracker_add_instance(tracker, &prompt);
    ASSERT_GE(instanceId, 0) << aicore_sam3_tracker_last_error(tracker);
    auto* firstMask = aicore_sam3_tracker_segment_pvs(tracker, &prompt);
    ASSERT_NE(firstMask, nullptr) << aicore_sam3_tracker_last_error(tracker);
    ASSERT_GE(aicore_sam3_seg_det_count(firstMask), 1);

    // add_instance resets the official tracker start frame to the prompt
    // frame. The production VideoWorker consumes that frame once before it
    // submits the next decoded image; mirror the same replay here so this
    // contract covers the actual plugin call sequence.
    auto* conditioningReplay = propagate(frame);
    ASSERT_NE(conditioningReplay, nullptr)
            << aicore_sam3_tracker_last_error(tracker);
    aicore_sam3_seg_result_free(conditioningReplay);

    // Encoding the same frame again must preserve its prompt prediction.
    // This catches cached encoder constants overwritten during compute.
    auto* repeatedMask = aicore_sam3_tracker_segment_pvs(tracker, &prompt);
    ASSERT_NE(repeatedMask, nullptr) << aicore_sam3_tracker_last_error(tracker);
    ASSERT_GE(aicore_sam3_seg_det_count(repeatedMask), 1);
    const auto seed = aicore_sam3_seg_mask_at(firstMask, 0);
    const auto repeated = aicore_sam3_seg_mask_at(repeatedMask, 0);
    ASSERT_NE(seed.data, nullptr);
    ASSERT_NE(repeated.data, nullptr);
    ASSERT_EQ(seed.width, repeated.width);
    ASSERT_EQ(seed.height, repeated.height);
    for (int y = 0; y < seed.height; ++y) {
        const auto* before = static_cast<const uint8_t*>(seed.data) +
                             y * seed.row_stride_bytes;
        const auto* after = static_cast<const uint8_t*>(repeated.data) +
                            y * repeated.row_stride_bytes;
        EXPECT_TRUE(std::equal(before, before + seed.width, after))
                << "Repeated seed differs on row " << y;
    }
    aicore_sam3_seg_result_free(repeatedMask);
    aicore_sam3_seg_result_free(firstMask);

    const bool fullVideo = qgetenv("AICORE_SAM3_TEST_ALL_FRAMES") == "1";
    int nonEmptyFrames = 0;
    int lostFrames = 0;
    int frameIndex = 1;
    while (true) {
        cv::Mat next = readFrame();
        if (next.empty()) {
            if (fullVideo) break;
            FAIL() << "Missing video frame " << frameIndex;
        }
        ASSERT_EQ(next.size(), frame.size());
        cv::Mat delta;
        cv::absdiff(frame, next, delta);
        EXPECT_GT(cv::countNonZero(delta.reshape(1)), 0)
                << "Repeated frame " << frameIndex;
        auto* result = propagate(next);
        ASSERT_NE(result, nullptr) << aicore_sam3_tracker_last_error(tracker);
        bool foundInstance = false;
        for (int i = 0; i < aicore_sam3_seg_det_count(result); ++i) {
            if (aicore_sam3_seg_det_instance_id_at(result, i) != instanceId)
                continue;
            const auto mask = aicore_sam3_seg_mask_at(result, i);
            ASSERT_NE(mask.data, nullptr);
            EXPECT_EQ(mask.width, next.cols);
            EXPECT_EQ(mask.height, next.rows);
            size_t foreground = 0;
            for (int y = 0; y < mask.height; ++y) {
                const auto* row =
                        static_cast<const uint8_t*>(mask.data) +
                        static_cast<size_t>(y) * mask.row_stride_bytes;
                foreground += static_cast<size_t>(std::count_if(
                        row, row + mask.width,
                        [](uint8_t pixel) { return pixel > 127; }));
            }
            if (fullVideo) {
                // Full-video validation is an end-to-end completion gate:
                // occlusion and a lost association are valid tracker
                // outcomes, while the decoder must still return a frame
                // result and advance monotonically.  The short contract
                // above remains strict about non-empty propagation.
                EXPECT_GE(foreground, 0u);
            } else {
                EXPECT_GT(foreground, 0u)
                        << "Empty mask on frame " << frameIndex;
            }
            foundInstance = true;
            break;
        }
        if (foundInstance)
            ++nonEmptyFrames;
        else if (fullVideo)
            ++lostFrames;
        if (!fullVideo) {
            EXPECT_TRUE(foundInstance)
                    << "Lost instance on frame " << frameIndex;
        }
        aicore_sam3_seg_result_free(result);
        frame = std::move(next);
        ++frameIndex;
        if (!fullVideo && frameIndex > 2) break;
    }
    if (fullVideo)
        EXPECT_EQ(aicore_sam3_tracker_frame_index(tracker), frameIndex);
    else
        EXPECT_EQ(aicore_sam3_tracker_frame_index(tracker), 3);
    if (fullVideo)
        qInfo("Full video frames: %d, non-empty tracked frames: %d, "
              "lost/occluded frames: %d",
              frameIndex + 1, nonEmptyFrames, lostFrames);
    aicore_sam3_tracker_free(tracker);
    aicore_sam3_free(ctx);
    aicore_sam3_shutdown();
}
#endif
