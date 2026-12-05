// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QImage>
#include <QThreadPool>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "aicore/deeplsd_capi.h"
#include "tests/common/test_macros.hpp"
#include "tests/common/validation_probe.hpp"

static int failures = 0;

int main() {
    const char* gguf = std::getenv("AICORE_TEST_DEEPLSD_GGUF");
    if (!gguf || gguf[0] == '\0') return 77;
    const char* image_path = std::getenv("AICORE_TEST_DEEPLSD_IMAGE");
    if (!image_path || image_path[0] == '\0') return 77;
    const char* device = std::getenv("AICORE_TEST_DEVICE");
    if (!device || device[0] == '\0') device = "cpu";
    const char* thread_text = std::getenv("AICORE_TEST_THREADS");
    const int threads = thread_text ? std::atoi(thread_text) : 4;
    if (threads <= 0) return 1;
    QThreadPool::globalInstance()->setMaxThreadCount(1);

    QImage img(QString::fromUtf8(image_path));
    if (img.isNull()) {
        std::fprintf(stderr, "failed to load image: %s\n", image_path);
        return 1;
    }
    QImage gray = img.convertToFormat(QImage::Format_Grayscale8);
    QThreadPool::globalInstance()->waitForDone();

    aicore_deeplsd_options* opts = aicore_deeplsd_options_new();
    AICORE_CHECK(opts != nullptr);
    aicore_deeplsd_options_set_device(opts, device);
    aicore_deeplsd_options_set_threads(opts, threads);
    aicore_deeplsd_ctx* ctx = aicore_deeplsd_load_opts(gguf, opts);
    aicore_deeplsd_options_free(opts);
    AICORE_CHECK(ctx != nullptr);
    if (!ctx) return 1;

    float* df = nullptr;
    float* ang = nullptr;
    int32_t ow = 0;
    int32_t oh = 0;
    AICORE_CHECK(aicore_deeplsd_extract_gray(
                         ctx, gray.constBits(), gray.width(), gray.height(),
                         static_cast<int32_t>(gray.bytesPerLine()), &df, &ang,
                         &ow, &oh) == 0);
    AICORE_CHECK(df != nullptr && ang != nullptr && ow > 0 && oh > 0);

    uint64_t output_hash = 1469598103934665603ULL;
    if (df && ang && ow > 0 && oh > 0) {
        const size_t bytes = static_cast<size_t>(ow) * oh * sizeof(float);
        output_hash = aicore::test::fnv1aAppend(output_hash, df, bytes);
        output_hash = aicore::test::fnv1aAppend(output_hash, ang, bytes);
    }
    aicore_pipeline_timings timings{};
    AICORE_CHECK(aicore_deeplsd_last_pipeline_timings(ctx, &timings) == 0);

    // The public color-view path must preserve the plugin's Qt grayscale
    // preprocessing, including padded rows, rather than implement another
    // luminance formula in Python.
    const QImage rgb = img.convertToFormat(QImage::Format_RGB888);
    aicore_image_view view{rgb.constBits(), rgb.width(), rgb.height(),
                           static_cast<size_t>(rgb.bytesPerLine()),
                           AICORE_IMAGE_RGB8};
    float* color_df = nullptr;
    float* color_ang = nullptr;
    aicore_deeplsd_segment* segments = nullptr;
    int32_t count = 0, color_w = 0, color_h = 0;
    AICORE_CHECK(aicore_deeplsd_extract_segments_image_view(
                         ctx, &view, &segments, &count, &color_df, &color_ang,
                         &color_w, &color_h) == 0);
    AICORE_CHECK(color_w == ow && color_h == oh && color_df && color_ang);
    if (df && ang && color_df && color_ang && color_w == ow && color_h == oh) {
        const size_t bytes = static_cast<size_t>(ow) * oh * sizeof(float);
        AICORE_CHECK(std::memcmp(df, color_df, bytes) == 0);
        AICORE_CHECK(std::memcmp(ang, color_ang, bytes) == 0);
    }
    std::free(segments);
    std::free(color_df);
    std::free(color_ang);

    view.row_stride_bytes = 1;
    AICORE_CHECK(aicore_deeplsd_extract_segments_image_view(
                         ctx, &view, &segments, &count, &color_df, &color_ang,
                         &color_w, &color_h) != 0);
    AICORE_CHECK(!segments && !color_df && !color_ang && count == 0 &&
                 color_w == 0 && color_h == 0);

    char* json = aicore_deeplsd_info_json(ctx);
    AICORE_CHECK(json != nullptr && std::strstr(json, "deeplsd") != nullptr);
    aicore_deeplsd_free_buffer(json);

    aicore::test::printValidationResult("deeplsd", device, output_hash,
                                        &timings);

    // Preserve the exact decoded input and both unmodified native fields for
    // the independent PyTorch comparator. No reference inference runs here.
    const char* dump = std::getenv("AICORE_TEST_DEEPLSD_DUMP");
    if (dump && dump[0] && df && ang && ow == gray.width() &&
        oh == gray.height()) {
        std::ofstream stream(std::filesystem::u8path(dump), std::ios::binary);
        const uint32_t header[] = {1, static_cast<uint32_t>(ow),
                                   static_cast<uint32_t>(oh)};
        stream.write("DLSDREF1", 8);
        stream.write(reinterpret_cast<const char*>(header), sizeof(header));
        for (int y = 0; y < oh; ++y)
            stream.write(reinterpret_cast<const char*>(gray.constScanLine(y)),
                         ow);
        const size_t bytes = static_cast<size_t>(ow) * oh * sizeof(float);
        stream.write(reinterpret_cast<const char*>(df), bytes);
        stream.write(reinterpret_cast<const char*>(ang), bytes);
        stream.close();
        AICORE_CHECK(!stream.fail());
    }

    std::free(df);
    std::free(ang);
    aicore_deeplsd_free(ctx);
    std::fprintf(stderr, "deeplsd load ok: %s device=%s %dx%d\n", gguf, device,
                 ow, oh);
    return failures == 0 ? 0 : 1;
}
