// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "aicore/skyseg_capi.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "aicore/lingbot_capi.h"
#include "common/ggml_backend_utils.hpp"
#include "skyseg/skyseg_model.h"

struct aicore_skyseg_ctx {
    ggml_backend_t backend = nullptr;
    std::unique_ptr<aicore::skyseg::model> seg;
    std::string error;
    bool ready = false;
};

namespace {

bool skyseg_role_entry(const char* filename,
                       const aicore_lingbot_model_entry** out) {
    if (out != nullptr) *out = nullptr;
    if (filename == nullptr || filename[0] == '\0') return false;
    const aicore_lingbot_model_entry* entry =
            aicore_lingbot_model_by_filename(filename);
    if (entry == nullptr || entry->role == nullptr ||
        std::strcmp(entry->role, "skyseg") != 0) {
        return false;
    }
    if (out != nullptr) *out = entry;
    return true;
}

}  // namespace

AICORE_CAPI int aicore_skyseg_abi_version(void) {
    return AICORE_SKYSEG_ABI_VERSION;
}

AICORE_CAPI aicore_skyseg_ctx* aicore_skyseg_load(const char* gguf_path) {
    auto* ctx = new (std::nothrow) aicore_skyseg_ctx();
    if (ctx == nullptr) return nullptr;
    if (gguf_path == nullptr || gguf_path[0] == '\0') {
        ctx->error = "skyseg: model path is required";
        return ctx;
    }
    ggml_common::load_backends_once();
    ctx->backend =
            ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (ctx->backend == nullptr) {
        ctx->error = "skyseg: CPU backend unavailable";
        return ctx;
    }
    // Sky masks are a background viewer filter running alongside live
    // auto-play and VTK rendering: leave headroom for the GUI thread.
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned threads = hw > 2 ? std::max(1u, hw / 2) : 1u;
    if (hw > 0) ggml_common::set_cpu_threads(ctx->backend, int(threads));
    ctx->seg = std::make_unique<aicore::skyseg::model>();
    if (!ctx->seg->load(gguf_path, ctx->backend)) {
        ctx->error = ctx->seg->error().empty() ? "skyseg: load failed"
                                               : ctx->seg->error();
        ctx->seg.reset();
        ggml_backend_free(ctx->backend);
        ctx->backend = nullptr;
        return ctx;
    }
    ctx->ready = true;
    return ctx;
}

AICORE_CAPI void aicore_skyseg_free(aicore_skyseg_ctx* ctx) {
    if (ctx == nullptr) return;
    if (ctx->seg) {
        ctx->seg.reset();
    }
    if (ctx->backend != nullptr) {
        ggml_backend_free(ctx->backend);
        ctx->backend = nullptr;
    }
    delete ctx;
}

AICORE_CAPI int aicore_skyseg_is_ready(const aicore_skyseg_ctx* ctx) {
    return ctx != nullptr && ctx->ready ? 1 : 0;
}

AICORE_CAPI const char* aicore_skyseg_last_error(const aicore_skyseg_ctx* ctx) {
    return ctx != nullptr ? ctx->error.c_str() : "skyseg: null context";
}

AICORE_CAPI int aicore_skyseg_non_sky_mask(aicore_skyseg_ctx* ctx,
                                           const uint8_t* rgb,
                                           int width,
                                           int height,
                                           int stride_bytes,
                                           uint8_t* mask_out) {
    if (ctx == nullptr || !ctx->ready || !ctx->seg || rgb == nullptr ||
        mask_out == nullptr || width <= 0 || height <= 0 ||
        stride_bytes < width * 3) {
        return -1;
    }
    // The native skyseg model takes RGB float [0,1] HWC; the RGB8 round trip
    // matches the upstream Python path (uint8 image -> model preprocessing).
    std::vector<float> hwc(static_cast<size_t>(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * stride_bytes;
        for (int x = 0; x < width; ++x) {
            const size_t dst = (static_cast<size_t>(y) * width + x) * 3;
            hwc[dst + 0] = static_cast<float>(row[x * 3 + 0]) / 255.0f;
            hwc[dst + 1] = static_cast<float>(row[x * 3 + 1]) / 255.0f;
            hwc[dst + 2] = static_cast<float>(row[x * 3 + 2]) / 255.0f;
        }
    }
    std::vector<float> sky_map;
    if (!ctx->seg->infer(hwc.data(), height, width, sky_map) ||
        sky_map.size() != static_cast<size_t>(320) * 320) {
        ctx->error = ctx->seg->error().empty() ? "skyseg: inference failed"
                                               : ctx->seg->error();
        return -1;
    }
    // Upstream loopmap/utils/sky.py run_skyseg: min-max normalize the model
    // response to [0, 255] uint8 (truncating); a constant response becomes
    // all zeros (keeps every pixel).
    double low = sky_map[0];
    double high = sky_map[0];
    for (float v : sky_map) {
        low = std::min(low, static_cast<double>(v));
        high = std::max(high, static_cast<double>(v));
    }
    std::vector<unsigned char> response(static_cast<size_t>(320) * 320, 0);
    if (high > low) {
        const double span = high - low;
        for (size_t i = 0; i < response.size(); ++i) {
            const double normalized =
                    (static_cast<double>(sky_map[i]) - low) / span;
            const long value = static_cast<long>(normalized * 255.0);
            response[i] = static_cast<unsigned char>(
                    std::max(0L, std::min(255L, value)));
        }
    }
    // Upstream non_sky_mask_from_response: resize the uint8 response back to
    // the image size with the bit-exact cv2 u8 INTER_LINEAR semantics and keep
    // pixels below 32 as non-sky.
    std::vector<unsigned char> resized(static_cast<size_t>(width) * height);
    aicore::skyseg::resize_mask_u8(response.data(), 320, 320, resized.data(),
                                   width, height);
    for (size_t i = 0; i < resized.size(); ++i) {
        mask_out[i] = resized[i] < 32 ? 255 : 0;
    }
    return 0;
}

AICORE_CAPI const char* aicore_skyseg_default_filename(void) {
    const int index = aicore_lingbot_skyseg_model_default_index();
    const aicore_lingbot_model_entry* entry = aicore_lingbot_model_at(index);
    if (entry == nullptr || entry->filename == nullptr) return "";
    return entry->filename;
}

AICORE_CAPI const char* aicore_skyseg_model_url(const char* filename) {
    const aicore_lingbot_model_entry* entry = nullptr;
    if (!skyseg_role_entry(filename, &entry)) return nullptr;
    return entry->download_url;
}

AICORE_CAPI uint64_t aicore_skyseg_model_size_bytes(const char* filename) {
    const aicore_lingbot_model_entry* entry = nullptr;
    if (!skyseg_role_entry(filename, &entry)) return 0;
    return entry->size_bytes;
}

AICORE_CAPI const char* aicore_skyseg_model_sha256(const char* filename) {
    const aicore_lingbot_model_entry* entry = nullptr;
    if (!skyseg_role_entry(filename, &entry)) return nullptr;
    return entry->sha256;
}

AICORE_CAPI char* aicore_skyseg_model_cache_dir(void) {
    return aicore_lingbot_model_cache_dir();
}

AICORE_CAPI void aicore_skyseg_free_string(char* text) {
    aicore_lingbot_free_buffer(text);
}
