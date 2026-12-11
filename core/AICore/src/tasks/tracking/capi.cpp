// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "aicore/tracking_capi.h"
#include "common/image_utils.hpp"
#include "tracker.hpp"

namespace tr = aicore::tracking;
struct aicore_tracking_ctx {
    std::unique_ptr<tr::Tracker> engine;
    std::atomic<bool> cancelled{false};
    std::string error;
    size_t embedding_dim = 0;
    int image_width = 0, image_height = 0;
    void reset() {
        engine->reset();
        embedding_dim = 0;
        image_width = image_height = 0;
    }
};

namespace {
thread_local std::string last_error;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
void export_config(const tr::TrackConfig& source, aicore_tracking_config& out) {
    out = {};
    out.struct_size = sizeof(out);
    out.abi_version = AICORE_TRACKING_ABI_VERSION;
    auto copy = [](auto& dest, const std::string& value) {
        if (value.size() >= sizeof(dest))
            throw std::invalid_argument("tracking config string is too long");
        std::memcpy(dest, value.c_str(), value.size() + 1);
    };
    copy(out.tracker_type, source.tracker_type);
    copy(out.gmc_method, source.gmc_method);
    copy(out.model, source.model);
    out.track_high_thresh = source.track_high_thresh;
    out.track_low_thresh = source.track_low_thresh;
    out.new_track_thresh = source.new_track_thresh;
    out.track_buffer = source.track_buffer;
    out.match_thresh = source.match_thresh;
    out.fuse_score = source.fuse_score;
    out.delta_t = source.delta_t;
    out.inertia = source.inertia;
    out.use_byte = source.use_byte;
    out.proximity_thresh = source.proximity_thresh;
    out.appearance_thresh = source.appearance_thresh;
    out.with_reid = source.with_reid;
    out.alpha_fixed_emb = source.alpha_fixed_emb;
    out.reset_velocity_offset_occ = source.reset_velocity_offset_occ;
    out.reset_pos_offset_occ = source.reset_pos_offset_occ;
    out.enlarge_bbox_occ = source.enlarge_bbox_occ;
    out.dampen_motion_occ = source.dampen_motion_occ;
    out.active_occ_to_lost_thresh = source.active_occ_to_lost_thresh;
    out.occ_cover_thresh = source.occ_cover_thresh;
    out.occ_reappear_window = source.occ_reappear_window;
    out.init_iou_suppress = source.init_iou_suppress;
    out.lost_match_thr = source.lost_match_thr;
    out.penalty_p = source.penalty_p;
    out.penalty_q = source.penalty_q;
    out.reduce_step = source.reduce_step;
    out.iou_weight = source.iou_weight;
    out.reid_weight = source.reid_weight;
    out.conf_weight = source.conf_weight;
    out.angle_weight = source.angle_weight;
    out.tai_thr = source.tai_thr;
    out.min_track_len = source.min_track_len;
}
tr::TrackConfig import_config(const aicore_tracking_config& config) {
    if (config.struct_size < sizeof(config) ||
        config.abi_version != AICORE_TRACKING_ABI_VERSION)
        throw std::invalid_argument("incompatible tracking config ABI");
    auto string = [](const auto& value) {
        const char* end =
                static_cast<const char*>(std::memchr(value, 0, sizeof(value)));
        if (!end)
            throw std::invalid_argument("unterminated tracking config string");
        return std::string(value, end);
    };
    tr::TrackConfig out;
    out.tracker_type = string(config.tracker_type);
    out.gmc_method = string(config.gmc_method);
    out.model = string(config.model);
    out.track_high_thresh = config.track_high_thresh;
    out.track_low_thresh = config.track_low_thresh;
    out.new_track_thresh = config.new_track_thresh;
    out.track_buffer = config.track_buffer;
    out.match_thresh = config.match_thresh;
    out.fuse_score = config.fuse_score;
    out.delta_t = config.delta_t;
    out.inertia = config.inertia;
    out.use_byte = config.use_byte;
    out.proximity_thresh = config.proximity_thresh;
    out.appearance_thresh = config.appearance_thresh;
    out.with_reid = config.with_reid;
    out.alpha_fixed_emb = config.alpha_fixed_emb;
    out.reset_velocity_offset_occ = config.reset_velocity_offset_occ;
    out.reset_pos_offset_occ = config.reset_pos_offset_occ;
    out.enlarge_bbox_occ = config.enlarge_bbox_occ;
    out.dampen_motion_occ = config.dampen_motion_occ;
    out.active_occ_to_lost_thresh = config.active_occ_to_lost_thresh;
    out.occ_cover_thresh = config.occ_cover_thresh;
    out.occ_reappear_window = config.occ_reappear_window;
    out.init_iou_suppress = config.init_iou_suppress;
    out.lost_match_thr = config.lost_match_thr;
    out.penalty_p = config.penalty_p;
    out.penalty_q = config.penalty_q;
    out.reduce_step = config.reduce_step;
    out.iou_weight = config.iou_weight;
    out.reid_weight = config.reid_weight;
    out.conf_weight = config.conf_weight;
    out.angle_weight = config.angle_weight;
    out.tai_thr = config.tai_thr;
    out.min_track_len = config.min_track_len;
    if (!std::isfinite(config.track_high_thresh))
        throw std::invalid_argument("non-finite track_high_thresh");
    if (!std::isfinite(config.track_low_thresh))
        throw std::invalid_argument("non-finite track_low_thresh");
    if (!std::isfinite(config.new_track_thresh))
        throw std::invalid_argument("non-finite new_track_thresh");
    if (!std::isfinite(config.match_thresh))
        throw std::invalid_argument("non-finite match_thresh");
    if (!std::isfinite(config.inertia))
        throw std::invalid_argument("non-finite inertia");
    if (!std::isfinite(config.proximity_thresh))
        throw std::invalid_argument("non-finite proximity_thresh");
    if (!std::isfinite(config.appearance_thresh))
        throw std::invalid_argument("non-finite appearance_thresh");
    if (!std::isfinite(config.alpha_fixed_emb))
        throw std::invalid_argument("non-finite alpha_fixed_emb");
    if (!std::isfinite(config.enlarge_bbox_occ))
        throw std::invalid_argument("non-finite enlarge_bbox_occ");
    if (!std::isfinite(config.dampen_motion_occ))
        throw std::invalid_argument("non-finite dampen_motion_occ");
    if (!std::isfinite(config.occ_cover_thresh))
        throw std::invalid_argument("non-finite occ_cover_thresh");
    if (!std::isfinite(config.init_iou_suppress))
        throw std::invalid_argument("non-finite init_iou_suppress");
    if (!std::isfinite(config.lost_match_thr))
        throw std::invalid_argument("non-finite lost_match_thr");
    if (!std::isfinite(config.penalty_p))
        throw std::invalid_argument("non-finite penalty_p");
    if (!std::isfinite(config.penalty_q))
        throw std::invalid_argument("non-finite penalty_q");
    if (!std::isfinite(config.reduce_step))
        throw std::invalid_argument("non-finite reduce_step");
    if (!std::isfinite(config.iou_weight))
        throw std::invalid_argument("non-finite iou_weight");
    if (!std::isfinite(config.reid_weight))
        throw std::invalid_argument("non-finite reid_weight");
    if (!std::isfinite(config.conf_weight))
        throw std::invalid_argument("non-finite conf_weight");
    if (!std::isfinite(config.angle_weight))
        throw std::invalid_argument("non-finite angle_weight");
    if (!std::isfinite(config.tai_thr))
        throw std::invalid_argument("non-finite tai_thr");

    if (out.track_buffer < 0 || out.delta_t < 1 || out.min_track_len < 1 ||
        out.reduce_step <= 0 || out.occ_reappear_window < 0 ||
        out.reset_velocity_offset_occ < 1 || out.reset_pos_offset_occ < 1)
        throw std::invalid_argument(
                "invalid tracking lifetime or association step");
    return out;
}
tr::TrackDet detection(const aicore_tracking_detection& d) {
    if (!std::isfinite(d.cx) || !std::isfinite(d.cy) || !std::isfinite(d.w) ||
        !std::isfinite(d.h) || !std::isfinite(d.angle) ||
        !std::isfinite(d.score) || d.w <= 0 || d.h <= 0)
        throw std::invalid_argument(
                "invalid tracking detection geometry/score");
    return {d.cx, d.cy, d.w, d.h, d.angle, d.score, d.class_id, d.idx};
}
void copy_detections(const aicore_tracking_detection* data,
                     size_t count,
                     std::vector<tr::TrackDet>& out) {
    if ((count && !data) || count > static_cast<size_t>(INT32_MAX) ||
        count > SIZE_MAX / sizeof(*data))
        throw std::invalid_argument("invalid tracking detection span");
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) out.push_back(detection(data[i]));
}
}  // namespace

extern "C" {
int aicore_tracking_abi_version(void) { return AICORE_TRACKING_ABI_VERSION; }
int aicore_tracking_config_init(const char* type, aicore_tracking_config* out) {
    try {
        if (!type || !out) throw std::invalid_argument("null tracking config");
        tr::TrackConfig config;
        if (!tr::default_tracker_config(type, config))
            throw std::invalid_argument("unknown tracker type");
        export_config(config, *out);
        last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    } catch (...) {
        last_error = "tracking config failed";
        return -1;
    }
}
int aicore_tracking_config_from_yaml(const char* path,
                                     aicore_tracking_config* out) {
    try {
        if (!path || !out)
            throw std::invalid_argument("null tracking YAML path/config");
        tr::TrackConfig config;
        if (!tr::load_tracker_config_yaml(path, config))
            throw std::invalid_argument("cannot read tracking YAML");
        export_config(config, *out);
        last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    } catch (...) {
        last_error = "tracking YAML load failed";
        return -1;
    }
}
aicore_tracking_ctx* aicore_tracking_create(
        const aicore_tracking_config* config) {
    try {
        if (!config) throw std::invalid_argument("null tracking config");
        auto ctx = std::make_unique<aicore_tracking_ctx>();
        ctx->engine = tr::create_tracker(import_config(*config));
        if (!ctx->engine)
            throw std::invalid_argument("unsupported tracker or GMC method");
        last_error.clear();
        return ctx.release();
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    } catch (...) {
        last_error = "tracking create failed";
        return nullptr;
    }
}
void aicore_tracking_free(aicore_tracking_ctx* ctx) { delete ctx; }
int aicore_tracking_is_ready(const aicore_tracking_ctx* ctx) {
    return ctx && ctx->engine;
}
const char* aicore_tracking_last_error(const aicore_tracking_ctx* ctx) {
    return ctx ? ctx->error.c_str() : last_error.c_str();
}
int aicore_tracking_reset(aicore_tracking_ctx* ctx) {
    if (!ctx || !ctx->engine) {
        last_error = "null tracking context";
        return -1;
    }
    try {
        ctx->reset();
        ctx->cancelled = false;
        ctx->error.clear();
        return 0;
    } catch (...) {
        ctx->error = "tracking reset failed";
        return -1;
    }
}
void aicore_tracking_cancel(aicore_tracking_ctx* ctx) {
    if (ctx) ctx->cancelled = true;
}
void aicore_tracking_result_free(aicore_tracking_result* out) {
    if (out) {
        std::free(out->boxes);
        *out = {};
    }
}
int aicore_tracking_update(aicore_tracking_ctx* ctx,
                           const aicore_tracking_input* input,
                           aicore_tracking_result* result) {
    const auto start = Clock::now();
    if (!ctx || !ctx->engine) {
        last_error = "null tracking context";
        return -1;
    }
    bool advanced = false;
    try {
        if (!input || !result || result->boxes || result->count)
            throw std::invalid_argument(
                    "null input or nonempty tracking result");
        if (input->struct_size < sizeof(*input) ||
            input->abi_version != AICORE_TRACKING_ABI_VERSION)
            throw std::invalid_argument("incompatible tracking input ABI");
        tr::FrameInput frame;
        copy_detections(input->detections, input->detection_count, frame.dets);
        copy_detections(input->recoveries, input->recovery_count,
                        frame.dets_del);
        const size_t n = input->detection_count, dim = input->embedding_dim;
        if ((input->embeddings && !dim) || (!input->embeddings && dim) ||
            dim > SIZE_MAX / sizeof(float))
            throw std::invalid_argument("invalid tracking embeddings");
        if (n && dim && ctx->embedding_dim && dim != ctx->embedding_dim)
            throw std::invalid_argument(
                    "tracking embedding dimension changed; reset first");
        if (input->embeddings) {
            const size_t stride = input->embedding_stride_bytes
                                          ? input->embedding_stride_bytes
                                          : dim * sizeof(float);
            if (stride < dim * sizeof(float) || stride % alignof(float) ||
                (n && (n - 1) > (SIZE_MAX - dim * sizeof(float)) / stride))
                throw std::invalid_argument(
                        "invalid tracking embedding stride/span");
            frame.feats.resize(n);
            for (size_t i = 0; i < n; ++i) {
                const float* row = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(input->embeddings) +
                        i * stride);
                for (size_t j = 0; j < dim; ++j) {
                    if (!std::isfinite(row[j]))
                        throw std::invalid_argument(
                                "non-finite tracking embedding");
                }
                frame.feats[i].assign(row, row + dim);
            }
        }
        aicore::img::Image image;
        std::vector<uint8_t> rgb;
        tr::RgbFrame view;
        if (input->image) {
            if (!aicore::img::image_from_view(*input->image, image) ||
                static_cast<size_t>(image.height - 1) >
                        (SIZE_MAX -
                         static_cast<size_t>(image.width) * image.channels) /
                                image.stride())
                throw std::invalid_argument("invalid tracking image view");
            view = {image.width, image.height, image.data(), image.stride()};
            if (image.channels != 3 || image.bgr) {
                if (static_cast<size_t>(image.width) >
                    SIZE_MAX / 3 / image.height)
                    throw std::invalid_argument("tracking image span overflow");
                rgb.resize(static_cast<size_t>(image.width) * image.height * 3);
                for (int y = 0; y < image.height; ++y)
                    for (int x = 0; x < image.width; ++x)
                        for (int c = 0; c < 3; ++c)
                            rgb[(static_cast<size_t>(y) * image.width + x) * 3 +
                                c] = image.channel(x, y, c);
                view.rgb = rgb.data();
                view.row_stride_bytes = static_cast<size_t>(image.width) * 3;
            }
            frame.frame = &view;
        }
        if (input->image && ctx->image_width &&
            (view.w != ctx->image_width || view.h != ctx->image_height))
            throw std::invalid_argument(
                    "tracking image dimensions changed; reset first");
        const auto prepared = Clock::now();
        if (ctx->cancelled) {
            ctx->reset();
            ctx->error = "tracking cancelled";
            return -2;
        }
        advanced = true;
        auto tracks = ctx->engine->update(frame);
        if (n && dim) ctx->embedding_dim = dim;
        if (input->image) {
            ctx->image_width = view.w;
            ctx->image_height = view.h;
        }
        if (ctx->cancelled) {
            ctx->reset();
            ctx->error = "tracking cancelled";
            return -2;
        }
        if (tracks.size() > SIZE_MAX / sizeof(aicore_tracking_box))
            throw std::bad_alloc();
        using Buffer =
                std::unique_ptr<aicore_tracking_box, decltype(&std::free)>;
        Buffer boxes(
                tracks.empty()
                        ? nullptr
                        : static_cast<aicore_tracking_box*>(std::malloc(
                                  tracks.size() * sizeof(aicore_tracking_box))),
                std::free);
        if (!tracks.empty() && !boxes) throw std::bad_alloc();
        for (size_t i = 0; i < tracks.size(); ++i) {
            const auto& d = tracks[i].det;
            boxes.get()[i] = {
                    {d.cx, d.cy, d.w, d.h, d.angle, d.score, d.class_id, d.idx},
                    tracks[i].track_id};
        }
        const auto end = Clock::now();
        *result = {boxes.release(),
                   tracks.size(),
                   input->source_id,
                   input->generation,
                   {AICORE_PIPELINE_TIMINGS_ABI_VERSION,
                    AICORE_TIMING_PREPROCESS | AICORE_TIMING_POSTPROCESS |
                            AICORE_TIMING_E2E,
                    elapsed(start, prepared), 0, elapsed(prepared, end), 0,
                    elapsed(start, end)}};
        ctx->error.clear();
        return 0;
    } catch (const std::exception& e) {
        ctx->error = e.what();
    } catch (...) {
        ctx->error = "tracking update failed";
    }
    if (advanced) ctx->reset();
    return -1;
}
}
