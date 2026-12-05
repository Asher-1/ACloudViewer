// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QImage>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "aicore/backend_capi.h"
#include "aicore/deeplsd_capi.h"
#include "aicore/image_view.h"
#include "aicore/runtime_capi.h"
#include "common/capi_utils.hpp"
#include "common/ggml_backend_utils.hpp"
#include "common/image_utils.hpp"
#include "common/model_cache.hpp"
#include "common/simple_gguf_io.hpp"
#include "tasks/deeplsd/deeplsd.hpp"

namespace {

std::string normalize_device(const char* device) {
    if (device == nullptr || device[0] == '\0') {
        return "cpu";
    }
    return ggml_common::resolve_device_request(device);
}

}  // namespace

using aicore::capi::dup_cstr;

struct aicore_deeplsd_options {
    std::string device = "cpu";
    int32_t threads = 0;
};

struct aicore_deeplsd_ctx {
    std::unique_ptr<deeplsd::DeepLSDExtractor> extractor;
    std::string model_path;
    std::string device;
    std::string last_error;
    aicore_pipeline_timings pipeline_timings{};
};

AICORE_CAPI int aicore_deeplsd_abi_version(void) { return 2; }

AICORE_CAPI aicore_deeplsd_options* aicore_deeplsd_options_new(void) {
    return new aicore_deeplsd_options();
}

AICORE_CAPI void aicore_deeplsd_options_free(aicore_deeplsd_options* opts) {
    delete opts;
}

AICORE_CAPI void aicore_deeplsd_options_set_device(aicore_deeplsd_options* opts,
                                                   const char* device) {
    if (opts != nullptr && device != nullptr) {
        opts->device = device;
    }
}

AICORE_CAPI void aicore_deeplsd_options_set_threads(
        aicore_deeplsd_options* opts, int n_threads) {
    if (opts != nullptr) {
        opts->threads = n_threads;
    }
}

AICORE_CAPI aicore_deeplsd_ctx* aicore_deeplsd_load_opts(
        const char* gguf_path, const aicore_deeplsd_options* opts) {
    if (gguf_path == nullptr) {
        return nullptr;
    }
    auto* ctx = new (std::nothrow) aicore_deeplsd_ctx();
    if (ctx == nullptr) {
        return nullptr;
    }
    ctx->model_path = gguf_path;
    ctx->device =
            opts != nullptr ? normalize_device(opts->device.c_str()) : "cpu";

    deeplsd::DeepLSDOptions o;
    o.model_path = ctx->model_path;
    o.device = ctx->device;
    o.num_threads = opts != nullptr ? opts->threads : 4;
    o.use_ggml_cnn = true;

    std::string err;
    ctx->extractor = deeplsd::CreateDeepLSDExtractor(o, &err);
    if (!ctx->extractor) {
        ctx->last_error =
                err.empty() ? "failed to create DeepLSD extractor" : err;
    } else if (!ctx->extractor->Error().empty()) {
        ctx->last_error = ctx->extractor->Error();
    }
    return ctx;
}

AICORE_CAPI void aicore_deeplsd_free(aicore_deeplsd_ctx* ctx) { delete ctx; }
AICORE_CAPI void aicore_deeplsd_shutdown(void) { aicore_runtime_shutdown(); }

AICORE_CAPI int aicore_deeplsd_is_ready(const aicore_deeplsd_ctx* ctx) {
    return ctx != nullptr && ctx->extractor != nullptr ? 1 : 0;
}

AICORE_CAPI int aicore_deeplsd_extract_image_view(
        aicore_deeplsd_ctx* ctx,
        const aicore_image_view* image,
        float** out_distance,
        float** out_angle,
        int32_t* out_width,
        int32_t* out_height) {
    if (ctx == nullptr || image == nullptr) return -1;
    if (image->format != AICORE_IMAGE_GRAY8) {
        ctx->last_error = "deeplsd image_view must be AICORE_IMAGE_GRAY8";
        return -1;
    }
    return aicore_deeplsd_extract_gray(
            ctx, image->data, image->width, image->height,
            static_cast<int32_t>(image->row_stride_bytes), out_distance,
            out_angle, out_width, out_height);
}

AICORE_CAPI const char* aicore_deeplsd_last_error(
        const aicore_deeplsd_ctx* ctx) {
    return ctx != nullptr && !ctx->last_error.empty() ? ctx->last_error.c_str()
                                                      : nullptr;
}

AICORE_CAPI int aicore_deeplsd_extract_gray(aicore_deeplsd_ctx* ctx,
                                            const uint8_t* gray,
                                            int32_t width,
                                            int32_t height,
                                            int32_t row_stride,
                                            float** out_distance,
                                            float** out_angle,
                                            int32_t* out_width,
                                            int32_t* out_height) {
    const auto started = aicore::capi::PipelineClock::now();
    if (ctx == nullptr || ctx->extractor == nullptr || gray == nullptr ||
        out_distance == nullptr || out_angle == nullptr ||
        out_width == nullptr || out_height == nullptr || width <= 0 ||
        height <= 0) {
        return -1;
    }
    *out_distance = nullptr;
    *out_angle = nullptr;

    deeplsd::DeepLSDResult result;
    if (!ctx->extractor->ExtractFromGray(gray, width, height, row_stride,
                                         &result)) {
        ctx->last_error = ctx->extractor->Error();
        return -1;
    }

    const size_t plane = static_cast<size_t>(result.width) * result.height;
    auto* df = static_cast<float*>(std::malloc(plane * sizeof(float)));
    auto* ang = static_cast<float*>(std::malloc(plane * sizeof(float)));
    if (df == nullptr || ang == nullptr) {
        std::free(df);
        std::free(ang);
        ctx->last_error = "out of memory";
        return -1;
    }
    std::memcpy(df, result.distance_field.data(), plane * sizeof(float));
    std::memcpy(ang, result.angle_field.data(), plane * sizeof(float));
    *out_distance = df;
    *out_angle = ang;
    *out_width = result.width;
    *out_height = result.height;
    aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
    return 0;
}

AICORE_CAPI int aicore_deeplsd_extract_segments(
        aicore_deeplsd_ctx* ctx,
        const uint8_t* gray,
        int32_t width,
        int32_t height,
        int32_t row_stride,
        aicore_deeplsd_segment** out_segments,
        int32_t* out_segment_count,
        float** out_distance,
        float** out_angle,
        int32_t* out_width,
        int32_t* out_height) {
    const auto started = aicore::capi::PipelineClock::now();
    if (ctx == nullptr || ctx->extractor == nullptr || gray == nullptr ||
        out_distance == nullptr || out_angle == nullptr ||
        out_width == nullptr || out_height == nullptr || width <= 0 ||
        height <= 0) {
        return -1;
    }
    *out_distance = nullptr;
    *out_angle = nullptr;
    if (out_segments != nullptr) {
        *out_segments = nullptr;
    }
    if (out_segment_count != nullptr) {
        *out_segment_count = 0;
    }

    deeplsd::DeepLSDResult result;
    if (!ctx->extractor->ExtractFromGray(gray, width, height, row_stride,
                                         &result)) {
        ctx->last_error = ctx->extractor->Error();
        return -1;
    }

    const size_t plane = static_cast<size_t>(result.width) * result.height;
    auto* df = static_cast<float*>(std::malloc(plane * sizeof(float)));
    auto* ang = static_cast<float*>(std::malloc(plane * sizeof(float)));
    if (df == nullptr || ang == nullptr) {
        std::free(df);
        std::free(ang);
        ctx->last_error = "out of memory";
        return -1;
    }
    std::memcpy(df, result.distance_field.data(), plane * sizeof(float));
    std::memcpy(ang, result.angle_field.data(), plane * sizeof(float));
    *out_distance = df;
    *out_angle = ang;
    *out_width = result.width;
    *out_height = result.height;

    if (out_segments == nullptr || out_segment_count == nullptr) {
        aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
        return 0;
    }

    const int32_t count = static_cast<int32_t>(result.segments.size());
    if (count == 0) {
        aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
        return 0;
    }

    auto* segs = static_cast<aicore_deeplsd_segment*>(std::malloc(
            static_cast<size_t>(count) * sizeof(aicore_deeplsd_segment)));
    if (segs == nullptr) {
        ctx->last_error = "out of memory";
        return -1;
    }
    for (int32_t i = 0; i < count; ++i) {
        segs[i].x1 = result.segments[static_cast<size_t>(i)].x1;
        segs[i].y1 = result.segments[static_cast<size_t>(i)].y1;
        segs[i].x2 = result.segments[static_cast<size_t>(i)].x2;
        segs[i].y2 = result.segments[static_cast<size_t>(i)].y2;
        segs[i].score = result.segments[static_cast<size_t>(i)].score;
    }
    *out_segments = segs;
    *out_segment_count = count;
    aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
    return 0;
}

AICORE_CAPI int aicore_deeplsd_extract_segments_image_view(
        aicore_deeplsd_ctx* ctx,
        const aicore_image_view* image,
        aicore_deeplsd_segment** out_segments,
        int32_t* out_segment_count,
        float** out_distance,
        float** out_angle,
        int32_t* out_width,
        int32_t* out_height) {
    const auto started = aicore::capi::PipelineClock::now();
    if (out_segments) *out_segments = nullptr;
    if (out_segment_count) *out_segment_count = 0;
    if (out_distance) *out_distance = nullptr;
    if (out_angle) *out_angle = nullptr;
    if (out_width) *out_width = 0;
    if (out_height) *out_height = 0;
    if (!ctx) return -1;
    const auto clear_outputs = [&] {
        if (out_segments) {
            std::free(*out_segments);
            *out_segments = nullptr;
        }
        if (out_segment_count) *out_segment_count = 0;
        if (out_distance) {
            std::free(*out_distance);
            *out_distance = nullptr;
        }
        if (out_angle) {
            std::free(*out_angle);
            *out_angle = nullptr;
        }
        if (out_width) *out_width = 0;
        if (out_height) *out_height = 0;
    };
    try {
        aicore::img::Image view;
        if (!image || !aicore::img::image_from_view(*image, view) ||
            image->row_stride_bytes > INT_MAX || !out_distance || !out_angle ||
            !out_width || !out_height) {
            ctx->last_error = "invalid DeepLSD image view or output slots";
            return -1;
        }
        QImage gray;
        std::vector<uint8_t> rgb;
        const uint8_t* pixels = image->data;
        int stride = static_cast<int>(image->row_stride_bytes);
        if (image->format != AICORE_IMAGE_GRAY8) {
            if (image->width > INT_MAX / 3 ||
                !aicore::capi::image_view_to_packed_rgb(*image, rgb)) {
                ctx->last_error = "invalid DeepLSD color image";
                return -1;
            }
            gray = QImage(rgb.data(), image->width, image->height,
                          image->width * 3, QImage::Format_RGB888)
                           // Qt6's RGB888 grayscale kernel rounds differently
                           // from the RGB32 path used by decoded plugin images.
                           .convertToFormat(QImage::Format_RGB32)
                           .convertToFormat(QImage::Format_Grayscale8);
            if (gray.isNull()) {
                ctx->last_error = "DeepLSD grayscale conversion failed";
                return -1;
            }
            pixels = gray.constBits();
            stride = gray.bytesPerLine();
        }
        const int status = aicore_deeplsd_extract_segments(
                ctx, pixels, image->width, image->height, stride, out_segments,
                out_segment_count, out_distance, out_angle, out_width,
                out_height);
        if (status == 0)
            aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
        else
            clear_outputs();
        return status;
    } catch (const std::exception& error) {
        clear_outputs();
        ctx->last_error = error.what();
        return -1;
    }
}

AICORE_CAPI int aicore_deeplsd_last_pipeline_timings(
        const aicore_deeplsd_ctx* ctx, aicore_pipeline_timings* out) {
    return ctx ? aicore::capi::copy_pipeline_timings(ctx->pipeline_timings, out)
               : -1;
}

AICORE_CAPI char* aicore_deeplsd_info_json(aicore_deeplsd_ctx* ctx) {
    if (ctx == nullptr || ctx->extractor == nullptr) {
        return dup_cstr("{}");
    }
    const std::string json =
            std::string(
                    "{\n  \"architecture\": \"deeplsd\",\n  \"device\": \"") +
            ctx->extractor->Device() + "\",\n  \"model\": \"" +
            ctx->model_path + "\"\n}";
    return dup_cstr(json);
}

AICORE_CAPI void aicore_deeplsd_free_buffer(void* p) { std::free(p); }

AICORE_CAPI int aicore_deeplsd_warmup_backend(const char* device) {
    return aicore_warmup_backend(device);
}

AICORE_CAPI char* aicore_deeplsd_model_cache_dir(void) {
    return dup_cstr(aicore::deeplsd_model_cache_dir());
}

AICORE_CAPI int aicore_deeplsd_quantize(const char* input_gguf,
                                        const char* output_gguf,
                                        const char* type) {
    if (input_gguf == nullptr || output_gguf == nullptr || type == nullptr) {
        return -1;
    }
    std::string err;
    // Q8 error in the first encoder block propagates into both dense heads.
    // Keep this block in F32; other weights retain the quantization policy.
    if (!aicore::common::quantize_simple_gguf_weights(
                input_gguf, output_gguf, type, &err, {"backbone_block1_"})) {
        return -1;
    }
    return 0;
}
