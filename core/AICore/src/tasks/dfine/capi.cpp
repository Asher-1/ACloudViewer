// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE C API implementation. The ctx is a mechanical projection of
// dfine::Session — the session already owns the model, the backend bundle,
// the realized weights and the three segment graphs, so there is no
// intermediate engine layer here (unlike rfdetr, whose ctx wraps a separate
// C-facing engine). The class-name pointer array is built once at load so
// aicore_dfine_context_class_names hands out stable const char* storage.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "aicore/backend_capi.h"
#include "aicore/dfine_capi.h"
#include "aicore/runtime_capi.h"
#include "common/capi_utils.hpp"
#include "common/model_cache.hpp"
#include "tasks/dfine/backend.hpp"
#include "tasks/dfine/dfine.hpp"
#include "tasks/dfine/session.hpp"

using aicore::capi::dup_cstr;

struct aicore_dfine_options {
    aicore::capi::CommonOptions common;
    /* Class allowlist copied from the caller; empty = detect every class.
     * The session applies it at post-processing time (see Session::detect). */
    std::vector<uint32_t> class_filter;
};

struct aicore_dfine_ctx {
    dfine::Session session;
    std::string last_error;

    /* Stable const char* storage for aicore_dfine_context_class_names; the
     * pointed-to strings live in session.model.class_names (owned by the
     * session, valid until the ctx is freed). */
    std::vector<const char*> class_name_ptrs;
};

AICORE_CAPI int aicore_dfine_abi_version(void) { return 1; }

AICORE_CAPI aicore_dfine_options* aicore_dfine_options_new(void) {
    return new (std::nothrow) aicore_dfine_options();
}

AICORE_CAPI void aicore_dfine_options_free(aicore_dfine_options* opts) {
    delete opts;
}

AICORE_CAPI void aicore_dfine_options_set_device(aicore_dfine_options* opts,
                                                 const char* device) {
    if (opts != nullptr) aicore::capi::set_device(opts->common, device);
}

AICORE_CAPI void aicore_dfine_options_set_threads(aicore_dfine_options* opts,
                                                  int n_threads) {
    if (opts != nullptr) aicore::capi::set_threads(opts->common, n_threads);
}

AICORE_CAPI void aicore_dfine_options_set_class_filter(
        aicore_dfine_options* opts, const uint32_t* class_ids, size_t n) {
    if (opts == nullptr) return;
    opts->class_filter.clear();
    if (class_ids != nullptr && n > 0) {
        opts->class_filter.assign(class_ids, class_ids + n);
    }
}

AICORE_CAPI int aicore_dfine_set_class_filter(aicore_dfine_ctx* ctx,
                                              const uint32_t* class_ids,
                                              size_t n) {
    if (!ctx || !ctx->session.ready || (n && !class_ids)) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (class_ids[i] >= ctx->session.model.num_classes) {
            ctx->last_error = "Class filter id is out of range";
            return -1;
        }
    }
    try {
        std::vector<uint32_t> selected;
        if (n) selected.assign(class_ids, class_ids + n);
        ctx->session.class_filter = std::move(selected);
    } catch (const std::exception& error) {
        ctx->last_error = error.what();
        return -1;
    }
    return 0;
}

AICORE_CAPI aicore_dfine_ctx* aicore_dfine_load_opts(
        const char* gguf_path, const aicore_dfine_options* opts) {
    if (gguf_path == nullptr) return nullptr;
    aicore_dfine_ctx* ctx = new (std::nothrow) aicore_dfine_ctx();
    if (ctx == nullptr) return nullptr;

    const char* device = nullptr;
    int threads = 0;
    if (opts != nullptr) {
        device = opts->common.device.c_str();
        threads = opts->common.threads;
        ctx->session.class_filter = opts->class_filter;
    }
    if (!ctx->session.load(gguf_path, device != nullptr ? device : "auto",
                           threads)) {
        ctx->last_error = ctx->session.error;
        return ctx;  // ctx is valid; is_ready() == 0 and last_error set
    }
    ctx->class_name_ptrs.reserve(ctx->session.model.class_names.size());
    for (const std::string& name : ctx->session.model.class_names) {
        ctx->class_name_ptrs.push_back(name.c_str());
    }
    return ctx;
}

AICORE_CAPI void aicore_dfine_free(aicore_dfine_ctx* ctx) { delete ctx; }

AICORE_CAPI int aicore_dfine_is_ready(const aicore_dfine_ctx* ctx) {
    return ctx != nullptr && ctx->session.ready ? 1 : 0;
}

AICORE_CAPI const char* aicore_dfine_last_error(const aicore_dfine_ctx* ctx) {
    if (ctx == nullptr) return nullptr;
    return ctx->last_error.c_str();
}

AICORE_CAPI void aicore_dfine_free_buffer(void* p) { std::free(p); }

AICORE_CAPI int aicore_dfine_detect_image(aicore_dfine_ctx* ctx,
                                          const aicore_image_view* image,
                                          float threshold,
                                          uint32_t top_k) {
    if (ctx == nullptr || !ctx->session.ready || image == nullptr ||
        image->data == nullptr) {
        return -1;
    }
    dfine::Status st = dfine::ERR_INFERENCE;
    try {
        st = ctx->session.detect(*image, threshold, top_k);
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
        return -1;
    } catch (...) {
        ctx->last_error = "unknown detection failure";
        return -1;
    }
    if (st != dfine::Status::OK) {
        ctx->last_error = ctx->session.error.empty() ? dfine::status_str(st)
                                                     : ctx->session.error;
        return -1;
    }
    return 0;
}

AICORE_CAPI int aicore_dfine_detection_count(const aicore_dfine_ctx* ctx) {
    if (ctx == nullptr || !ctx->session.ready) return -1;
    return static_cast<int>(ctx->session.detections.size());
}

AICORE_CAPI int aicore_dfine_detection_at(const aicore_dfine_ctx* ctx,
                                          int index,
                                          aicore_dfine_detection* out) {
    if (ctx == nullptr || out == nullptr || !ctx->session.ready) return -1;
    if (index < 0 ||
        static_cast<size_t>(index) >= ctx->session.detections.size()) {
        return -1;
    }
    const dfine::Detection& d = ctx->session.detections[index];
    out->class_id = d.class_id;
    const std::vector<std::string>& names = ctx->session.model.class_names;
    out->class_name =
            d.class_id < names.size() ? names[d.class_id].c_str() : "";
    out->score = d.score;
    out->x1 = d.x1;
    out->y1 = d.y1;
    out->x2 = d.x2;
    out->y2 = d.y2;
    return 0;
}

AICORE_CAPI int aicore_dfine_last_pipeline_timings(
        const aicore_dfine_ctx* ctx, aicore_pipeline_timings* out) {
    if (ctx == nullptr) return -1;
    return aicore::capi::copy_pipeline_timings(ctx->session.timings, out);
}

AICORE_CAPI int aicore_dfine_context_has_segmentation(
        const aicore_dfine_ctx* ctx) {
    return ctx && ctx->session.ready && ctx->session.model.segmentation ? 1 : 0;
}

AICORE_CAPI int aicore_dfine_context_has_oriented_boxes(
        const aicore_dfine_ctx* ctx) {
    return ctx && ctx->session.ready && ctx->session.model.oriented_boxes ? 1
                                                                          : 0;
}

AICORE_CAPI int aicore_dfine_detection_oriented_box(
        const aicore_dfine_ctx* ctx,
        int index,
        aicore_dfine_oriented_box* out) {
    if (!out || !aicore_dfine_context_has_oriented_boxes(ctx) || index < 0 ||
        size_t(index) >= ctx->session.detections.size())
        return -1;
    const auto& b = ctx->session.detections[index].oriented_box;
    *out = {b[0], b[1], b[2], b[3], b[4]};
    return 0;
}

AICORE_CAPI int aicore_dfine_set_iou_threshold(aicore_dfine_ctx* ctx,
                                               float iou) {
    if (!ctx || !ctx->session.ready || !std::isfinite(iou) || iou > 1.f)
        return -1;
    ctx->session.iou_threshold = iou;
    return 0;
}

AICORE_CAPI int aicore_dfine_detection_mask(const aicore_dfine_ctx* ctx,
                                            int index,
                                            unsigned char* buf,
                                            int buf_size,
                                            int32_t* width,
                                            int32_t* height) {
    if (width) *width = 0;
    if (height) *height = 0;
    if (!ctx || !ctx->session.ready || index < 0 || buf_size < 0 ||
        size_t(index) >= ctx->session.detections.size())
        return -1;
    const auto& mask = ctx->session.detections[index].mask;
    if (mask.empty()) return 0;
    if (mask.size() > size_t(std::numeric_limits<int>::max())) return -1;
    if (width) *width = ctx->session.mask_width;
    if (height) *height = ctx->session.mask_height;
    if (!buf) return buf_size == 0 ? int(mask.size()) : -1;
    if (size_t(buf_size) < mask.size()) return -1;
    std::memcpy(buf, mask.data(), mask.size());
    return int(mask.size());
}

AICORE_CAPI const char* aicore_dfine_context_variant(
        const aicore_dfine_ctx* ctx) {
    static const char kEmpty[] = "";
    if (ctx == nullptr || !ctx->session.ready) return kEmpty;
    return ctx->session.model.variant.c_str();
}

AICORE_CAPI uint32_t
aicore_dfine_context_image_size(const aicore_dfine_ctx* ctx) {
    if (ctx == nullptr || !ctx->session.ready) return 0;
    return static_cast<uint32_t>(ctx->session.model.image_size);
}

AICORE_CAPI uint32_t
aicore_dfine_context_num_classes(const aicore_dfine_ctx* ctx) {
    if (ctx == nullptr || !ctx->session.ready) return 0;
    return static_cast<uint32_t>(ctx->session.model.num_classes);
}

AICORE_CAPI const char* const* aicore_dfine_context_class_names(
        aicore_dfine_ctx* ctx, uint32_t* out_count) {
    if (out_count != nullptr) *out_count = 0;
    if (ctx == nullptr || !ctx->session.ready) return nullptr;
    if (out_count != nullptr) {
        *out_count = static_cast<uint32_t>(ctx->class_name_ptrs.size());
    }
    return ctx->class_name_ptrs.data();
}

AICORE_CAPI int aicore_dfine_model_class_names(
        const char* path, aicore_model_class_name_fn receive, void* user) {
    return aicore::capi::model_class_names(path, "dfine.class_names", receive,
                                           user);
}

AICORE_CAPI const char* aicore_dfine_context_device(aicore_dfine_ctx* ctx) {
    static const char kEmpty[] = "";
    if (ctx == nullptr || !ctx->session.ready) return kEmpty;
    return ctx->session.be.device_name.c_str();
}

AICORE_CAPI int aicore_dfine_context_threads(aicore_dfine_ctx* ctx) {
    if (ctx == nullptr || !ctx->session.ready) return 0;
    return ctx->session.be.n_threads;
}

AICORE_CAPI int aicore_dfine_warmup_backend(const char* device) {
    return aicore_warmup_backend(device != nullptr ? device : "auto");
}

AICORE_CAPI void aicore_dfine_shutdown(void) { aicore_runtime_shutdown(); }

AICORE_CAPI char* aicore_dfine_model_cache_dir(void) {
    return dup_cstr(aicore::dfine_model_cache_dir());
}
