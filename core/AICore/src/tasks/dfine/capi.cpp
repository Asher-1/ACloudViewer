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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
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
    std::unique_ptr<dfine::Session> pose;
    std::unique_ptr<dfine::Session> clip_text;
    std::vector<std::string> clip_classes;
    std::vector<float> clip_class_embeddings, clip_probabilities;
    std::vector<dfine::PoseResult> poses;
    dfine::LaneResult lanes;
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
    return ctx != nullptr && ctx->session.ready &&
                           (!ctx->pose || ctx->pose->ready) &&
                           (!ctx->clip_text || ctx->clip_text->ready)
                   ? 1
                   : 0;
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
    if (!ctx) return -1;
    ctx->session.classification_logits.clear();
    ctx->session.classification_probabilities.clear();
    ctx->poses.clear();
    ctx->lanes = {};
    ctx->session.detections.clear();
    ctx->session.timings = {};
    if (!aicore_dfine_is_ready(ctx) || ctx->session.model.lane ||
        ctx->session.model.classification || !image || !image->data) {
        ctx->last_error = "Invalid detection context or image";
        return -1;
    }
    const auto begin = std::chrono::steady_clock::now();
    try {
        if (ctx->pose) {
            ctx->session.class_filter = {0};
            ctx->session.iou_threshold = .45f;
        }
        const auto st = ctx->session.detect(*image, threshold, top_k);
        if (st != dfine::OK) {
            ctx->last_error = ctx->session.error;
            return -1;
        }
        if (ctx->pose) {
            for (const auto& d : ctx->session.detections) {
                dfine::PoseResult result;
                if (dfine::infer_pose(*ctx->pose, *image,
                                      {d.x1, d.y1, d.x2, d.y2},
                                      result) != dfine::OK) {
                    ctx->last_error = ctx->pose->error;
                    ctx->session.classification_logits.clear();
                    ctx->session.classification_probabilities.clear();
                    ctx->poses.clear();
                    ctx->lanes = {};
                    ctx->session.detections.clear();
                    return -1;
                }
                auto& t = ctx->session.timings;
                t.preprocess_ms += result.timings.preprocess_ms;
                t.inference_ms += result.timings.inference_ms;
                t.postprocess_ms += result.timings.postprocess_ms;
                ctx->poses.push_back(std::move(result));
            }
            ctx->session.timings.e2e_ms =
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
        }
        ctx->last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
    } catch (...) {
        ctx->last_error = "Unknown detection failure";
    }
    ctx->session.classification_logits.clear();
    ctx->session.classification_probabilities.clear();
    ctx->poses.clear();
    ctx->lanes = {};
    ctx->session.detections.clear();
    return -1;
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

AICORE_CAPI aicore_dfine_ctx* aicore_dfine_load_pose_pipeline_opts(
        const char* detector_path, const aicore_dfine_options* opts) {
    auto* ctx = aicore_dfine_load_opts(detector_path, opts);
    if (!ctx || !ctx->session.ready) return ctx;
    try {
        const auto path = std::filesystem::u8path(detector_path);
        const auto* recipe = aicore_dfine_pose_pipeline_by_detector(
                path.filename().u8string().c_str());
        if (!recipe || (ctx->session.model.variant != "yolox_l" &&
                        ctx->session.model.variant != "rtmdet_m_coco_person")) {
            ctx->session.ready = false;
            ctx->last_error = "An exact catalog pose detector is required";
            return ctx;
        }
        ctx->pose = std::make_unique<dfine::Session>();
        const auto pose_path =
                (path.parent_path() / recipe->pose_filename).u8string();
        if (!ctx->pose->load(pose_path, opts ? opts->common.device : "auto",
                             opts ? opts->common.threads : 0) ||
            !ctx->pose->model.pose ||
            ctx->pose->model.variant != (ctx->session.model.embedded_nms
                                                 ? "rtmo_m"
                                                 : "dwpose_ll_ucoco_384") ||
            ctx->pose->be.device_name != ctx->session.be.device_name) {
            ctx->session.ready = false;
            ctx->last_error =
                    "Cannot load matching pose stage: " + ctx->pose->error;
        }
    } catch (const std::exception& e) {
        ctx->session.ready = false;
        ctx->last_error = e.what();
    }
    return ctx;
}

AICORE_CAPI int aicore_dfine_context_has_pose(const aicore_dfine_ctx* ctx) {
    return aicore_dfine_is_ready(ctx) && (ctx->pose || ctx->session.model.pose);
}

AICORE_CAPI const char* aicore_dfine_context_stage_backend(
        const aicore_dfine_ctx* ctx, int stage) {
    if (!aicore_dfine_is_ready(ctx) || stage < 0 || stage > 1 ||
        (stage == 1 && !ctx->pose && !ctx->clip_text))
        return "";
    const auto& be = stage == 0
                             ? ctx->session.be
                             : (ctx->pose ? ctx->pose->be : ctx->clip_text->be);
    return ggml_backend_name(be.gpu ? be.gpu : be.cpu);
}

AICORE_CAPI int aicore_dfine_pose_image(aicore_dfine_ctx* ctx,
                                        const aicore_image_view* image,
                                        const float* box) {
    if (!ctx) return -1;
    ctx->session.classification_logits.clear();
    ctx->session.classification_probabilities.clear();
    ctx->poses.clear();
    ctx->lanes = {};
    ctx->session.detections.clear();
    ctx->session.timings = {};
    if (!aicore_dfine_is_ready(ctx) || !ctx->session.model.pose || !image ||
        !box) {
        ctx->last_error = "Standalone pose needs a model, image and person box";
        return -1;
    }
    try {
        dfine::PoseResult result;
        if (dfine::infer_pose(ctx->session, *image,
                              {box[0], box[1], box[2], box[3]},
                              result) != dfine::OK) {
            ctx->last_error = ctx->session.error;
            return -1;
        }
        dfine::Detection d;
        d.x1 = box[0];
        d.y1 = box[1];
        d.x2 = box[2];
        d.y2 = box[3];
        d.score = 1.f;
        ctx->session.detections.push_back(d);
        ctx->session.timings = result.timings;
        ctx->poses.push_back(std::move(result));
        ctx->last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
    } catch (...) {
        ctx->last_error = "Unknown pose failure";
    }
    return -1;
}

AICORE_CAPI int aicore_dfine_detection_keypoint_count(
        const aicore_dfine_ctx* ctx, int detection) {
    if (!ctx || detection < 0 || size_t(detection) >= ctx->poses.size())
        return -1;
    return int(ctx->poses[detection].keypoints.size());
}

AICORE_CAPI const char* aicore_dfine_detection_keypoint_name(
        const aicore_dfine_ctx* ctx, int detection, int point) {
    const int n = aicore_dfine_detection_keypoint_count(ctx, detection);
    if (point < 0 || point >= n) return nullptr;
    if ((ctx->pose ? ctx->pose->model.embedded_nms
                   : ctx->session.model.embedded_nms)) {
        static const char* names[] = {
                "nose",        "left_eye",      "right_eye",      "left_ear",
                "right_ear",   "left_shoulder", "right_shoulder", "left_elbow",
                "right_elbow", "left_wrist",    "right_wrist",    "left_hip",
                "right_hip",   "left_knee",     "right_knee",     "left_ankle",
                "right_ankle"};
        return point < 17 ? names[point] : nullptr;
    }
    static const std::vector<std::string> names = [] {
        std::vector<std::string> result;
        for (int i = 0; i < 134; ++i) result.push_back(std::to_string(i));
        return result;
    }();
    return names[point].c_str();
}

AICORE_CAPI int aicore_dfine_detection_keypoint_at(const aicore_dfine_ctx* ctx,
                                                   int detection,
                                                   int point,
                                                   aicore_dfine_keypoint* out) {
    const int n = aicore_dfine_detection_keypoint_count(ctx, detection);
    if (!out || point < 0 || point >= n) return -1;
    const auto& k = ctx->poses[detection].keypoints[point];
    *out = {k[0], k[1], k[2]};
    return 0;
}

AICORE_CAPI int aicore_dfine_detection_simcc(const aicore_dfine_ctx* ctx,
                                             int detection,
                                             int axis,
                                             float* out,
                                             int capacity) {
    if (!ctx || detection < 0 || size_t(detection) >= ctx->poses.size() ||
        (axis != 0 && axis != 1) || capacity < 0)
        return -1;
    const auto& p = ctx->poses[detection];
    const auto& data = axis ? p.simcc_y : p.simcc_x;
    if (!out) return capacity == 0 ? int(data.size()) : -1;
    if (size_t(capacity) < data.size()) return -1;
    std::memcpy(out, data.data(), data.size() * sizeof(float));
    return int(data.size());
}

AICORE_CAPI int aicore_dfine_detection_pose_raw(const aicore_dfine_ctx* ctx,
                                                int detection,
                                                int output,
                                                float* out,
                                                int capacity) {
    if (!ctx || detection < 0 || size_t(detection) >= ctx->poses.size() ||
        (output != 0 && output != 1) || capacity < 0)
        return -1;
    const auto& p = ctx->poses[detection];
    const auto& data = output ? p.raw_keypoints : p.raw_dets;
    if (!out) return capacity == 0 ? int(data.size()) : -1;
    if (size_t(capacity) < data.size()) return -1;
    if (!data.empty())
        std::memcpy(out, data.data(), data.size() * sizeof(float));
    return int(data.size());
}

AICORE_CAPI int aicore_dfine_context_has_lanes(const aicore_dfine_ctx* ctx) {
    return ctx && ctx->session.ready && ctx->session.model.lane;
}
AICORE_CAPI int aicore_dfine_detect_lanes_image(
        aicore_dfine_ctx* ctx, const aicore_image_view* image) {
    if (!ctx) return -1;
    ctx->lanes = {};
    ctx->session.classification_logits.clear();
    ctx->session.classification_probabilities.clear();
    ctx->poses.clear();
    ctx->session.detections.clear();
    ctx->session.timings = {};
    if (!aicore_dfine_context_has_lanes(ctx) || !image || !image->data) {
        ctx->last_error = "Lane inference needs a ready lane model and image";
        return -1;
    }
    try {
        if (dfine::infer_lanes(ctx->session, *image, ctx->lanes) == dfine::OK) {
            ctx->last_error.clear();
            return 0;
        }
        ctx->last_error = ctx->session.error;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
    } catch (...) {
        ctx->last_error = "Unknown lane inference failure";
    }
    ctx->lanes = {};
    ctx->session.timings = {};
    return -1;
}
AICORE_CAPI int aicore_dfine_lane_count(const aicore_dfine_ctx* ctx) {
    return aicore_dfine_context_has_lanes(ctx) ? int(ctx->lanes.lanes.size())
                                               : -1;
}
AICORE_CAPI float aicore_dfine_lane_score(const aicore_dfine_ctx* ctx,
                                          int lane) {
    return lane >= 0 && lane < aicore_dfine_lane_count(ctx)
                   ? ctx->lanes.lanes[lane].score
                   : -1.f;
}
AICORE_CAPI int aicore_dfine_lane_point_count(const aicore_dfine_ctx* ctx,
                                              int lane) {
    return lane >= 0 && lane < aicore_dfine_lane_count(ctx)
                   ? int(ctx->lanes.lanes[lane].points.size())
                   : -1;
}
AICORE_CAPI int aicore_dfine_lane_point_at(const aicore_dfine_ctx* ctx,
                                           int lane,
                                           int point,
                                           aicore_dfine_lane_point* out) {
    if (!out || point < 0 || point >= aicore_dfine_lane_point_count(ctx, lane))
        return -1;
    const auto& p = ctx->lanes.lanes[lane].points[point];
    *out = {p[0], p[1]};
    return 0;
}
AICORE_CAPI int aicore_dfine_lane_spline_point_count(
        const aicore_dfine_ctx* ctx, int lane) {
    return lane >= 0 && lane < aicore_dfine_lane_count(ctx)
                   ? int(ctx->lanes.lanes[lane].spline.size())
                   : -1;
}
AICORE_CAPI int aicore_dfine_lane_spline_point_at(
        const aicore_dfine_ctx* ctx,
        int lane,
        int point,
        aicore_dfine_lane_point* out) {
    if (!out || point < 0 ||
        point >= aicore_dfine_lane_spline_point_count(ctx, lane))
        return -1;
    const auto& p = ctx->lanes.lanes[lane].spline[point];
    *out = {p[0], p[1]};
    return 0;
}
AICORE_CAPI int aicore_dfine_lane_raw(const aicore_dfine_ctx* ctx,
                                      float* out,
                                      int capacity) {
    if (!aicore_dfine_context_has_lanes(ctx) || capacity < 0) return -1;
    const int n = int(ctx->lanes.raw.size());
    if (!out && capacity == 0) return n;
    if (!out || capacity < n) return -1;
    std::copy(ctx->lanes.raw.begin(), ctx->lanes.raw.end(), out);
    return n;
}

AICORE_CAPI int aicore_dfine_context_has_classification(
        const aicore_dfine_ctx* ctx) {
    return ctx && ctx->session.ready && ctx->session.model.classification;
}
AICORE_CAPI int aicore_dfine_classify_image(aicore_dfine_ctx* ctx,
                                            const aicore_image_view* image) {
    if (!ctx) return -1;
    auto& s = ctx->session;
    s.classification_logits.clear();
    s.classification_probabilities.clear();
    ctx->poses.clear();
    ctx->lanes = {};
    s.detections.clear();
    s.timings = {};
    if (!aicore_dfine_context_has_classification(ctx) || !image ||
        !image->data) {
        ctx->last_error =
                "Classification needs a ready classification model and image";
        return -1;
    }
    try {
        if (s.classify(*image) == dfine::OK) {
            ctx->last_error.clear();
            return 0;
        }
        ctx->last_error = s.error;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
    } catch (...) {
        ctx->last_error = "Unknown classification failure";
    }
    s.classification_logits.clear();
    s.classification_probabilities.clear();
    s.timings = {};
    return -1;
}
AICORE_CAPI int aicore_dfine_classification_count(const aicore_dfine_ctx* ctx) {
    return aicore_dfine_context_has_classification(ctx)
                   ? int(ctx->session.classification_logits.size())
                   : -1;
}
AICORE_CAPI int aicore_dfine_classification_at(
        const aicore_dfine_ctx* ctx,
        int index,
        aicore_dfine_classification* out) {
    if (!out || index < 0 || index >= aicore_dfine_classification_count(ctx))
        return -1;
    const auto& s = ctx->session;
    *out = {uint32_t(index), s.model.class_names[index].c_str(),
            s.classification_probabilities[index],
            s.classification_logits[index]};
    return 0;
}
AICORE_CAPI int aicore_dfine_classification_logits(const aicore_dfine_ctx* ctx,
                                                   float* out,
                                                   int capacity) {
    const int count = aicore_dfine_classification_count(ctx);
    if (count < 0 || capacity < 0) return -1;
    if (!out) return capacity == 0 ? count : -1;
    if (capacity < count) return -1;
    const auto& values = ctx->session.classification_logits;
    std::copy(values.begin(), values.end(), out);
    return count;
}

AICORE_CAPI aicore_dfine_ctx* aicore_dfine_load_clip_opts(
        const char* image_gguf,
        const char* text_gguf,
        const aicore_dfine_options* opts) {
    if (!image_gguf || !text_gguf) return nullptr;
    auto* ctx = new (std::nothrow) aicore_dfine_ctx;
    if (!ctx) return nullptr;
    try {
        const std::string device = opts ? opts->common.device : "auto";
        const int threads = opts ? opts->common.threads : 0;
        if (!ctx->session.load(image_gguf, device, threads) ||
            !ctx->session.model.clip_image)
            throw std::runtime_error("Chinese-CLIP image tower: " +
                                     ctx->session.error);
        ctx->clip_text = std::make_unique<dfine::Session>();
        if (!ctx->clip_text->load(text_gguf, device, threads) ||
            !ctx->clip_text->model.clip_text)
            throw std::runtime_error("Chinese-CLIP text tower: " +
                                     ctx->clip_text->error);
    } catch (const std::exception& e) {
        ctx->session.ready = false;
        ctx->last_error = e.what();
    }
    return ctx;
}

AICORE_CAPI int aicore_dfine_context_has_clip(const aicore_dfine_ctx* ctx) {
    return aicore_dfine_is_ready(ctx) && ctx->session.model.clip_image &&
           ctx->clip_text && ctx->clip_text->model.clip_text;
}

AICORE_CAPI int aicore_dfine_clip_encode_text(aicore_dfine_ctx* ctx,
                                              const char* text) {
    if (!aicore_dfine_context_has_clip(ctx)) return -1;
    ctx->clip_probabilities.clear();
    ctx->last_error.clear();
    try {
        if (ctx->clip_text->embed_text(text) == dfine::OK) return 0;
        ctx->last_error = ctx->clip_text->error;
    } catch (const std::exception& e) {
        ctx->clip_text->embedding.clear();
        ctx->clip_text->normalized_embedding.clear();
        ctx->last_error = e.what();
    }
    return -1;
}

AICORE_CAPI int aicore_dfine_clip_tokens(const aicore_dfine_ctx* ctx,
                                         int32_t* out,
                                         int capacity) {
    if (!aicore_dfine_context_has_clip(ctx) ||
        ctx->clip_text->embedding.empty() || capacity < 0)
        return -1;
    if (!out) return capacity == 0 ? 52 : -1;
    if (capacity < 52) return -1;
    std::copy(ctx->clip_text->clip_tokens.begin(),
              ctx->clip_text->clip_tokens.end(), out);
    return 52;
}

AICORE_CAPI int aicore_dfine_clip_encode_image(aicore_dfine_ctx* ctx,
                                               const aicore_image_view* image) {
    if (!aicore_dfine_context_has_clip(ctx)) return -1;
    ctx->clip_probabilities.clear();
    ctx->last_error.clear();
    ctx->session.embedding.clear();
    ctx->session.normalized_embedding.clear();
    ctx->session.timings = {};
    try {
        if (image && ctx->session.embed_image(*image) == dfine::OK) return 0;
        ctx->last_error = image ? ctx->session.error : "image view is NULL";
    } catch (const std::exception& e) {
        ctx->session.embedding.clear();
        ctx->session.normalized_embedding.clear();
        ctx->last_error = e.what();
    }
    return -1;
}

AICORE_CAPI const float* aicore_dfine_clip_embedding(
        const aicore_dfine_ctx* ctx, int text, int normalized, size_t* count) {
    if (count) *count = 0;
    if (!aicore_dfine_context_has_clip(ctx) || (text != 0 && text != 1) ||
        (normalized != 0 && normalized != 1))
        return nullptr;
    const auto& session = text ? *ctx->clip_text : ctx->session;
    const auto& values =
            normalized ? session.normalized_embedding : session.embedding;
    if (count) *count = values.size();
    return values.empty() ? nullptr : values.data();
}

AICORE_CAPI int aicore_dfine_clip_set_classes(aicore_dfine_ctx* ctx,
                                              const char* const* labels,
                                              size_t count) {
    if (!aicore_dfine_context_has_clip(ctx)) return -1;
    ctx->clip_classes.clear();
    ctx->clip_class_embeddings.clear();
    ctx->clip_probabilities.clear();
    ctx->last_error.clear();
    try {
        if (count && !labels) throw std::invalid_argument("labels are NULL");
        std::vector<std::string> classes;
        std::vector<float> embeddings;
        for (size_t i = 0; i < count; ++i) {
            if (!labels[i] || aicore_dfine_clip_encode_text(ctx, labels[i]))
                throw std::invalid_argument(labels[i] ? ctx->last_error
                                                      : "label is NULL");
            classes.emplace_back(labels[i]);
            const auto& values = ctx->clip_text->normalized_embedding;
            embeddings.insert(embeddings.end(), values.begin(), values.end());
        }
        ctx->clip_classes = std::move(classes);
        ctx->clip_class_embeddings = std::move(embeddings);
        return 0;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
        return -1;
    }
}

AICORE_CAPI int aicore_dfine_clip_classify_image(
        aicore_dfine_ctx* ctx, const aicore_image_view* image) {
    const auto begin = std::chrono::steady_clock::now();
    if (aicore_dfine_clip_encode_image(ctx, image)) return -1;
    try {
        if (ctx->clip_classes.empty())
            throw std::invalid_argument("Chinese-CLIP labels are empty");
        const auto post = std::chrono::steady_clock::now();
        const auto& embedding = ctx->session.normalized_embedding;
        std::vector<float> probabilities(ctx->clip_classes.size());
        float total = 0;
        for (size_t i = 0; i < probabilities.size(); ++i) {
            float dot = 0;
            for (size_t j = 0; j < embedding.size(); ++j)
                dot += embedding[j] * ctx->clip_class_embeddings[i * 512 + j];
            probabilities[i] = std::exp(100.f * dot);
            total += probabilities[i];
        }
        if (!(total > 0) || !std::isfinite(total))
            throw std::runtime_error(
                    "Chinese-CLIP source softmax is non-finite");
        for (float& value : probabilities) value /= total;
        ctx->clip_probabilities = std::move(probabilities);
        ctx->session.timings.postprocess_ms +=
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - post)
                        .count();
        ctx->session.timings.e2e_ms =
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - begin)
                        .count();
        return 0;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
        return -1;
    }
}

AICORE_CAPI const float* aicore_dfine_clip_probabilities(
        const aicore_dfine_ctx* ctx, size_t* count) {
    if (count) *count = 0;
    if (!aicore_dfine_context_has_clip(ctx)) return nullptr;
    if (count) *count = ctx->clip_probabilities.size();
    return ctx->clip_probabilities.empty() ? nullptr
                                           : ctx->clip_probabilities.data();
}
