// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// C API implementation for FreeSplatterCore.
// Adapted from free-splatter.cpp/src/free_splatter.cpp to use the project's
// ggml_common, Qt image I/O, and PLY export modules.

#include <FileSystem.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "aicore/backend_capi.h"
#include "aicore/gaussian_capi.h"
#include "aicore/image_view.h"
#include "aicore/runtime_capi.h"
#include "common/capi_utils.hpp"
#include "common/ggml_backend_utils.hpp"
#include "tasks/gaussian/backend.hpp"
#include "tasks/gaussian/image.h"
#include "tasks/gaussian/image_io.hpp"
#include "tasks/gaussian/model.h"
#include "tasks/gaussian/options.h"
#include "tasks/gaussian/path_util.hpp"
#include "tasks/gaussian/ply_export.hpp"
#include "tasks/gaussian/pose.h"
#include "tasks/gaussian/splat.h"

#if defined(AICORE_CUDA_STATIC_LINKED)
#include <cuda_runtime.h>
#endif

// ---- opaque types ----

struct aicore_gaussian_options {
    aicore::gaussian::options o;
};

struct aicore_gaussian_ctx {
    aicore::gaussian::model m;
    aicore::gaussian::options opts;
    std::string error;
    bool ready = false;
    aicore_pipeline_timings pipeline_timings{};
};

// ---- ABI ----

extern "C" {

AICORE_CAPI int aicore_gaussian_abi_version(void) { return 3; }

// ---- options builder ----

AICORE_CAPI aicore_gaussian_options* aicore_gaussian_options_new(void) {
    return new aicore_gaussian_options();
}
AICORE_CAPI void aicore_gaussian_options_free(aicore_gaussian_options* opts) {
    delete opts;
}

AICORE_CAPI void aicore_gaussian_options_set_device(
        aicore_gaussian_options* opts, const char* device) {
    if (opts) opts->o.device = device ? device : "";
}
AICORE_CAPI void aicore_gaussian_options_set_threads(
        aicore_gaussian_options* opts, int n_threads) {
    if (opts) opts->o.n_threads = n_threads;
}
AICORE_CAPI void aicore_gaussian_options_set_dump_taps_dir(
        aicore_gaussian_options* opts, const char* dir) {
    if (opts) opts->o.dump_taps_dir = dir ? dir : "";
}

// ---- lifecycle ----

AICORE_CAPI aicore_gaussian_ctx* aicore_gaussian_load(const char* gguf_path,
                                                      int n_threads) {
    if (!gguf_path) return nullptr;
    auto* ctx = new (std::nothrow) aicore_gaussian_ctx();
    if (!ctx) return nullptr;
    ctx->opts.n_threads = n_threads;
    if (ctx->opts.device.empty()) ctx->opts.device = "auto";
    if (!ctx->m.load(gguf_path, ctx->opts.device, ctx->opts.n_threads)) {
        ctx->error = ctx->m.error;
    } else {
        ctx->ready = true;
    }
    return ctx;
}

AICORE_CAPI aicore_gaussian_ctx* aicore_gaussian_load_opts(
        const char* gguf_path, const aicore_gaussian_options* opts) {
    if (!gguf_path) return nullptr;
    auto* ctx = new (std::nothrow) aicore_gaussian_ctx();
    if (!ctx) return nullptr;
    if (opts) ctx->opts = opts->o;
    if (ctx->opts.device.empty()) ctx->opts.device = "auto";
    if (!ctx->m.load(gguf_path, ctx->opts.device, ctx->opts.n_threads)) {
        ctx->error = ctx->m.error;
    } else {
        ctx->ready = true;
    }
    return ctx;
}

AICORE_CAPI void aicore_gaussian_free(aicore_gaussian_ctx* ctx) { delete ctx; }
AICORE_CAPI void aicore_gaussian_shutdown(void) { aicore_runtime_shutdown(); }

AICORE_CAPI int aicore_gaussian_is_ready(const aicore_gaussian_ctx* ctx) {
    return ctx != nullptr && ctx->ready ? 1 : 0;
}

AICORE_CAPI const char* aicore_gaussian_last_error(
        const aicore_gaussian_ctx* ctx) {
    if (!ctx) return "NULL context";
    return ctx->error.empty() ? nullptr : ctx->error.c_str();
}

// ---- model geometry ----

AICORE_CAPI int aicore_gaussian_geometry_of(const aicore_gaussian_ctx* ctx,
                                            aicore_gaussian_geometry* out) {
    if (!ctx || !out || !ctx->error.empty()) return -1;
    const aicore::gaussian::hparams& hp = ctx->m.hp();
    out->in_channels = hp.in_channels;
    out->image_height = hp.image_size;
    out->image_width = hp.image_size;
    out->gaussian_channels = hp.gaussian_channels;
    out->sh_degree = hp.sh_degree;
    return 0;
}

// ---- inference from raw float images ----

AICORE_CAPI int aicore_gaussian_run(aicore_gaussian_ctx* ctx,
                                    const float* images,
                                    int32_t n_views,
                                    int32_t height,
                                    int32_t width,
                                    float** out,
                                    size_t* n_out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (out) *out = nullptr;
    if (n_out) *n_out = 0;
    if (!ctx || !images || !out || !n_out) return -1;
    if (!ctx->error.empty()) return -1;

    std::vector<float> clean;
    if (!aicore::gaussian::ingest_images(ctx->m.hp(), images, n_views, height,
                                         width, clean, ctx->error)) {
        return -1;
    }

    std::vector<float> result;
    if (!ctx->m.forward(clean.data(), n_views, result)) {
        ctx->error = ctx->m.error;
        return -1;
    }

    *out = (float*)malloc(result.size() * sizeof(float));
    if (!*out) {
        ctx->error = "output allocation failed";
        return -1;
    }
    std::memcpy(*out, result.data(), result.size() * sizeof(float));
    *n_out = result.size();
    aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
    return 0;
}

AICORE_CAPI int aicore_gaussian_last_pipeline_timings(
        const aicore_gaussian_ctx* ctx, aicore_pipeline_timings* out) {
    return ctx ? aicore::capi::copy_pipeline_timings(ctx->pipeline_timings, out)
               : -1;
}

AICORE_CAPI void aicore_gaussian_free_buffer(void* p) { free(p); }

// ---- inference from image files ----

AICORE_CAPI int aicore_gaussian_run_paths(aicore_gaussian_ctx* ctx,
                                          const char** image_paths,
                                          int32_t n_images,
                                          float** out,
                                          size_t* n_out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (out) *out = nullptr;
    if (n_out) *n_out = 0;
    if (!ctx || !image_paths || n_images < 1 || !out || !n_out) return -1;
    if (!ctx->error.empty()) return -1;

    const int size = ctx->m.hp().image_size;
    std::vector<std::string> paths(n_images);
    for (int i = 0; i < n_images; i++) paths[i] = image_paths[i];

    std::vector<float> images;
    std::string err;
    if (!aicore::gaussian::load_images_chw(paths, size, images, err)) {
        ctx->error = err;
        return -1;
    }

    const int rc = aicore_gaussian_run(ctx, images.data(), n_images, size, size,
                                       out, n_out);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
    return rc;
}

/* F-01 batch C: decoded-pixel entry — the views must be AICORE_IMAGE_RGB8;
 * pixels are borrowed for the duration of the call. Preprocessing
 * (center-crop, resize to the model resolution, [0,1] normalization) matches
 * the file-loading path. */
AICORE_CAPI int aicore_gaussian_run_image_views(aicore_gaussian_ctx* ctx,
                                                const aicore_image_view* views,
                                                int32_t n_views,
                                                float** out,
                                                size_t* n_out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (out) *out = nullptr;
    if (n_out) *n_out = 0;
    if (!ctx || !views || n_views < 1 || !out || !n_out) return -1;
    if (!ctx->error.empty()) return -1;

    const int size = ctx->m.hp().image_size;
    std::vector<float> images;
    std::string err;
    if (!aicore::gaussian::append_image_views_chw(views, n_views, size, images,
                                                  err)) {
        ctx->error = err;
        return -1;
    }

    const int rc = aicore_gaussian_run(ctx, images.data(), n_views, size, size,
                                       out, n_out);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(ctx->pipeline_timings, started);
    return rc;
}

// ---- pose recovery ----

AICORE_CAPI int aicore_gaussian_estimate_poses(
        const aicore_gaussian_geometry* geom,
        const float* gaussians,
        int32_t n_views,
        float opacity_threshold,
        float* cam2world_out,
        float* focal_out) {
    if (!geom || !gaussians || !cam2world_out || n_views < 1 ||
        geom->image_height < 1 || geom->image_width < 1 ||
        geom->gaussian_channels < 16)
        return -1;
    const int height = geom->image_height;
    const int width = geom->image_width;
    const int gaussian_channels = geom->gaussian_channels;
    const int P = height * width;
    std::vector<std::vector<float>> pts, ops;
    std::vector<const float*> pptr, optr;

    // De-interleave per-view
    pts.assign(n_views, {});
    ops.assign(n_views, {});
    pptr.resize(n_views);
    optr.resize(n_views);
    for (int v = 0; v < n_views; v++) {
        pts[v].resize((size_t)3 * P);
        ops[v].resize(P);
        for (int i = 0; i < P; i++) {
            const float* a =
                    &gaussians[(size_t)(v * P + i) * gaussian_channels];
            pts[v][3 * i] = a[0];
            pts[v][3 * i + 1] = a[1];
            pts[v][3 * i + 2] = a[2];
            ops[v][i] = a[15];
        }
        pptr[v] = pts[v].data();
        optr[v] = ops[v].data();
    }

    aicore::gaussian::pose::PoseResult pr =
            aicore::gaussian::pose::estimate_poses(pptr, optr, height, width,
                                                   opacity_threshold);

    for (int v = 0; v < n_views; v++)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                cam2world_out[v * 16 + i * 4 + j] =
                        (float)pr.cam2world[v](i, j);
    if (focal_out) *focal_out = (float)pr.focal;
    return 0;
}

// ---- PLY export ----

AICORE_CAPI int aicore_gaussian_export_ply(const aicore_gaussian_geometry* geom,
                                           const float* gaussians,
                                           int32_t n_views,
                                           float opacity_threshold,
                                           const char* out_ply) {
    if (!geom || !gaussians || !out_ply) return -1;
    std::string err;
    if (!aicore::gaussian::export_ply_sibr(
                gaussians, n_views, geom->image_height, geom->image_width,
                geom->gaussian_channels, geom->sh_degree, opacity_threshold,
                out_ply, err)) {
        return -1;
    }
    return 0;
}

AICORE_CAPI int aicore_gaussian_export_ply_bytes(
        const aicore_gaussian_geometry* geom,
        const float* gaussians,
        int32_t n_views,
        float opacity_threshold,
        unsigned char** out_bytes,
        size_t* out_size) {
    if (!geom || !gaussians || !out_bytes || !out_size) return -1;
    *out_bytes = nullptr;
    *out_size = 0;
    std::vector<uint8_t> buf;
    std::string err;
    if (!aicore::gaussian::export_ply_sibr_to_buffer(
                gaussians, n_views, geom->image_height, geom->image_width,
                geom->gaussian_channels, geom->sh_degree, opacity_threshold,
                buf, err)) {
        return -1;
    }
    if (buf.empty()) return -1;
    auto* mem = static_cast<unsigned char*>(std::malloc(buf.size()));
    if (!mem) return -1;
    std::memcpy(mem, buf.data(), buf.size());
    *out_bytes = mem;
    *out_size = buf.size();
    return 0;
}

AICORE_CAPI int aicore_gaussian_run_and_export_ply(aicore_gaussian_ctx* ctx,
                                                   const char** image_paths,
                                                   int32_t n_images,
                                                   float opacity_threshold,
                                                   const char* out_ply) {
    if (!ctx || !image_paths || !out_ply) return -1;
    if (!ctx->error.empty()) return -1;

    float* gaussians = nullptr;
    size_t n_out = 0;
    if (aicore_gaussian_run_paths(ctx, image_paths, n_images, &gaussians,
                                  &n_out) != 0) {
        return -1;
    }

    aicore_gaussian_geometry geom{};
    geom.image_height = ctx->m.hp().image_size;
    geom.image_width = ctx->m.hp().image_size;
    geom.gaussian_channels = ctx->m.hp().gaussian_channels;
    geom.sh_degree = ctx->m.hp().sh_degree;
    int ret = aicore_gaussian_export_ply(&geom, gaussians, n_images,
                                         opacity_threshold, out_ply);
    aicore_gaussian_free_buffer(gaussians);
    return ret;
}

// ---- backend warmup (main-thread CUDA init) ----

AICORE_CAPI int aicore_gaussian_warmup_backend(const char* device) {
    // Lightweight probe on the UI thread: register ggml backends and clear any
    // sticky CUDA errors from BEV/SIBR/COLMAP. Do NOT keep a backend alive here
    // — a persistent warmup backend plus the worker's backend was implicated in
    // ggml/CUDA teardown crashes when the worker freed the model context.
    return aicore_warmup_backend(device);
}

// ---- model cache directory ----

AICORE_CAPI char* aicore_gaussian_model_cache_dir(void) {
    return aicore::capi::dup_cstr(aicore::gaussian::default_model_cache_dir());
}

AICORE_CAPI char* aicore_gaussian_info_json(aicore_gaussian_ctx* ctx) {
    if (!ctx) return nullptr;
    const auto& hp = ctx->m.hp();
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "{\n"
                  "  \"architecture\": \"free-splatter\",\n"
                  "  \"n_layer\": %d,\n"
                  "  \"n_embd\": %d,\n"
                  "  \"n_head\": %d,\n"
                  "  \"head_dim\": %d,\n"
                  "  \"patch_size\": %d,\n"
                  "  \"image_size\": %d,\n"
                  "  \"in_channels\": %d,\n"
                  "  \"gaussian_channels\": %d,\n"
                  "  \"sh_degree\": %d,\n"
                  "  \"sh_residual\": %s,\n"
                  "  \"use_2dgs\": %s,\n"
                  "  \"device\": \"%s\"\n"
                  "}\n",
                  hp.n_layer, hp.n_embd, hp.n_head, hp.head_dim, hp.patch_size,
                  hp.image_size, hp.in_channels, hp.gaussian_channels,
                  hp.sh_degree, hp.sh_residual ? "true" : "false",
                  hp.use_2dgs ? "true" : "false", ctx->m.be.device.c_str());
    return aicore::capi::dup_cstr(buf);
}

// ---- CLI helpers (accumulate / parallax) ------------------------------------

}  // extern "C"  — pause C-linkage for C++ helper types and functions

struct aicore_gaussian_accumulator {
    aicore::gaussian::pose::Accumulator acc;
};

namespace {

void deinterleave_gaussian_views(const float* gaussians,
                                 int n_views,
                                 int P,
                                 int gc,
                                 std::vector<std::vector<float>>& pts,
                                 std::vector<std::vector<float>>& ops,
                                 std::vector<const float*>& pptr,
                                 std::vector<const float*>& optr) {
    pts.assign(n_views, {});
    ops.assign(n_views, {});
    pptr.resize(n_views);
    optr.resize(n_views);
    for (int v = 0; v < n_views; v++) {
        pts[v].resize((size_t)3 * P);
        ops[v].resize(P);
        for (int i = 0; i < P; i++) {
            const float* a = &gaussians[(size_t)(v * P + i) * gc];
            pts[v][3 * i] = a[0];
            pts[v][3 * i + 1] = a[1];
            pts[v][3 * i + 2] = a[2];
            ops[v][i] = a[15];
        }
        pptr[v] = pts[v].data();
        optr[v] = ops[v].data();
    }
}

void copy_accum_points(
        const std::vector<aicore::gaussian::pose::AccumPoint>& src,
        aicore_gaussian_point** out,
        size_t* n_out) {
    if (n_out) *n_out = 0;
    if (out) *out = nullptr;
    if (!out || !n_out || src.empty()) return;
    auto* buf = static_cast<aicore_gaussian_point*>(
            std::malloc(src.size() * sizeof(aicore_gaussian_point)));
    if (!buf) return;
    for (size_t i = 0; i < src.size(); ++i) {
        buf[i].x = src[i].x;
        buf[i].y = src[i].y;
        buf[i].z = src[i].z;
        buf[i].r = src[i].r;
        buf[i].g = src[i].g;
        buf[i].b = src[i].b;
        buf[i].opacity = src[i].opacity;
        buf[i].sx = src[i].sx;
        buf[i].sy = src[i].sy;
        buf[i].sz = src[i].sz;
        buf[i].qw = src[i].qw;
        buf[i].qx = src[i].qx;
        buf[i].qy = src[i].qy;
        buf[i].qz = src[i].qz;
        buf[i].frame = src[i].frame;
    }
    *out = buf;
    *n_out = src.size();
}

std::vector<aicore::gaussian::pose::AccumPoint> fs_points_to_accum(
        const aicore_gaussian_point* cloud, size_t n) {
    std::vector<aicore::gaussian::pose::AccumPoint> pts(n);
    for (size_t i = 0; i < n; ++i) {
        pts[i].x = cloud[i].x;
        pts[i].y = cloud[i].y;
        pts[i].z = cloud[i].z;
        pts[i].r = cloud[i].r;
        pts[i].g = cloud[i].g;
        pts[i].b = cloud[i].b;
        pts[i].opacity = cloud[i].opacity;
        pts[i].sx = cloud[i].sx;
        pts[i].sy = cloud[i].sy;
        pts[i].sz = cloud[i].sz;
        pts[i].qw = cloud[i].qw;
        pts[i].qx = cloud[i].qx;
        pts[i].qy = cloud[i].qy;
        pts[i].qz = cloud[i].qz;
        pts[i].frame = cloud[i].frame;
    }
    return pts;
}

}  // namespace

extern "C" {  // resume C-linkage for remaining AICORE_CAPI functions

AICORE_CAPI int aicore_gaussian_export_splat(const float* gaussians,
                                             size_t count,
                                             int32_t gaussian_channels,
                                             float opacity_threshold,
                                             size_t max_splats,
                                             const char* output_path) {
    if (!gaussians || gaussian_channels < 22 || !output_path ||
        output_path[0] == '\0') {
        return -1;
    }

    const bool is_2dgs = (gaussian_channels == 22);
    const int rot_start = is_2dgs ? 18 : 19;
    std::vector<std::pair<float, size_t>> keep;
    keep.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const float* record = gaussians + i * gaussian_channels;
        const float opacity = record[15];
        if (opacity <= opacity_threshold) continue;
        const float volume = std::max(record[16], 1e-9f) *
                             std::max(record[17], 1e-9f) *
                             std::max(is_2dgs ? 1e-4f : record[18], 1e-9f);
        keep.emplace_back(opacity * volume, i);
    }
    std::sort(keep.begin(), keep.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first;
    });
    if (max_splats > 0 && keep.size() > max_splats) {
        keep.resize(max_splats);
    }

    std::ofstream stream = cloudViewer::utility::filesystem::OpenOutputStream(
            output_path, std::ios::binary);
    if (!stream) return -1;
    constexpr float kShC0 = 0.28209479177387814f;
    for (const auto& item : keep) {
        const float* value = gaussians + item.second * gaussian_channels;
        const float position[3] = {value[0], value[1], value[2]};
        const float scale[3] = {value[16], value[17],
                                is_2dgs ? 1e-4f : value[18]};
        const float quaternion[4] = {value[rot_start], value[rot_start + 1],
                                     value[rot_start + 2],
                                     value[rot_start + 3]};
        const float rgb[3] = {0.5f + kShC0 * value[3], 0.5f + kShC0 * value[4],
                              0.5f + kShC0 * value[5]};
        unsigned char encoded[32];
        aicore::gaussian::encode_splat_record(encoded, position, scale,
                                              quaternion, rgb, value[15]);
        stream.write(reinterpret_cast<const char*>(encoded), sizeof(encoded));
    }
    return stream ? 0 : -1;
}

AICORE_CAPI int aicore_gaussian_export_cloud_splat(
        const aicore_gaussian_point* cloud,
        size_t count,
        size_t max_splats,
        float scale_multiplier,
        const char* output_path) {
    if (!cloud || !output_path || output_path[0] == '\0' ||
        scale_multiplier < 0.0f) {
        return -1;
    }

    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i) order[i] = i;
    const auto importance = [&](size_t i) {
        const aicore_gaussian_point& point = cloud[i];
        return static_cast<double>(std::max(point.opacity, 0.0f)) *
               std::max(point.sx, 1e-9f) * std::max(point.sy, 1e-9f) *
               std::max(point.sz, 1e-9f);
    };
    if (max_splats > 0 && order.size() > max_splats) {
        std::partial_sort(order.begin(), order.begin() + max_splats,
                          order.end(), [&](size_t lhs, size_t rhs) {
                              return importance(lhs) > importance(rhs);
                          });
        order.resize(max_splats);
    }

    std::ofstream stream = cloudViewer::utility::filesystem::OpenOutputStream(
            output_path, std::ios::binary);
    if (!stream) return -1;
    for (size_t i : order) {
        const aicore_gaussian_point& point = cloud[i];
        const float position[3] = {point.x, point.y, point.z};
        const float scale[3] = {scale_multiplier * point.sx,
                                scale_multiplier * point.sy,
                                scale_multiplier * point.sz};
        const float quaternion[4] = {point.qw, point.qx, point.qy, point.qz};
        const float rgb[3] = {point.r, point.g, point.b};
        unsigned char encoded[32];
        aicore::gaussian::encode_splat_record(encoded, position, scale,
                                              quaternion, rgb, point.opacity);
        stream.write(reinterpret_cast<const char*>(encoded), sizeof(encoded));
    }
    return stream ? 0 : -1;
}

AICORE_CAPI int aicore_gaussian_pair_parallax(
        const aicore_gaussian_geometry* geom,
        const float* gaussians,
        int32_t n_views,
        float opacity_threshold,
        aicore_gaussian_parallax* out) {
    if (!geom || !gaussians || !out || n_views < 2) return -1;
    const int height = geom->image_height;
    const int width = geom->image_width;
    const int gc = geom->gaussian_channels;
    const int P = height * width;
    std::vector<std::vector<float>> pts, ops;
    std::vector<const float*> pptr, optr;
    deinterleave_gaussian_views(gaussians, n_views, P, gc, pts, ops, pptr,
                                optr);
    const aicore::gaussian::pose::Parallax px =
            aicore::gaussian::pose::pair_parallax(pptr, optr, height, width,
                                                  opacity_threshold);
    out->tri_angle_deg = px.tri_angle_deg;
    out->lateral_angle_deg = px.lateral_angle_deg;
    out->baseline_over_depth = px.baseline_over_depth;
    out->baseline = px.baseline;
    out->median_depth = px.median_depth;
    out->focal = px.focal;
    out->n_points = px.n_points;
    return 0;
}

AICORE_CAPI aicore_gaussian_accumulator* aicore_gaussian_accumulator_new(
        const aicore_gaussian_geometry* geom, float opacity_threshold) {
    if (!geom) return nullptr;
    try {
        return new aicore_gaussian_accumulator{
                aicore::gaussian::pose::Accumulator(geom->image_height,
                                                    geom->image_width,
                                                    opacity_threshold)};
    } catch (...) {
        return nullptr;
    }
}

AICORE_CAPI void aicore_gaussian_accumulator_free(
        aicore_gaussian_accumulator* acc) {
    delete acc;
}

AICORE_CAPI void aicore_gaussian_accumulator_add_pair(
        aicore_gaussian_accumulator* acc, const float* gaussians, int gc) {
    if (acc && gaussians) acc->acc.add_pair(gaussians, gc);
}

AICORE_CAPI int aicore_gaussian_accumulator_frame_count(
        aicore_gaussian_accumulator* acc) {
    return acc ? acc->acc.frame_count() : 0;
}

AICORE_CAPI void aicore_gaussian_accumulator_cloud(
        aicore_gaussian_accumulator* acc,
        aicore_gaussian_point** out,
        size_t* n_out) {
    if (!acc) {
        if (out) *out = nullptr;
        if (n_out) *n_out = 0;
        return;
    }
    copy_accum_points(acc->acc.cloud(), out, n_out);
}

AICORE_CAPI void aicore_gaussian_accumulator_refine(
        aicore_gaussian_accumulator* acc,
        float voxel_frac,
        int iters,
        float alpha) {
    if (acc) acc->acc.refine(voxel_frac, iters, alpha);
}

AICORE_CAPI int aicore_gaussian_accumulator_fuse(
        aicore_gaussian_accumulator* acc,
        float voxel_frac,
        int fuse_k,
        int fuse_mode,
        aicore_gaussian_point** out,
        size_t* n_out) {
    if (!acc || !out || !n_out) return -1;
    std::vector<aicore::gaussian::pose::AccumPoint> fused;
    aicore::gaussian::pose::consensus_fuse(acc->acc.cloud(), voxel_frac, fuse_k,
                                           fused, fuse_mode);
    copy_accum_points(fused, out, n_out);
    return (*out && *n_out > 0) ? 0 : -1;
}

AICORE_CAPI int aicore_gaussian_tree_overlap(
        const float** pairs,
        int n_pairs,
        const aicore_gaussian_geometry* geom,
        float opacity_threshold,
        const aicore_gaussian_merge_options* merge_opts,
        aicore_gaussian_point** out,
        size_t* n_out,
        int* n_nodes_out) {
    if (!pairs || n_pairs < 1 || !geom || !out || !n_out) return -1;
    const aicore_gaussian_merge_options def{};
    if (merge_opts == nullptr) merge_opts = &def;
    std::vector<aicore::gaussian::pose::AccumPoint> cloud =
            aicore::gaussian::pose::tree_accumulate_overlap(
                    std::vector<const float*>(pairs, pairs + n_pairs),
                    geom->image_height, geom->image_width,
                    geom->gaussian_channels, opacity_threshold,
                    merge_opts->block, merge_opts->overlap, 0.02, 300, 0,
                    nullptr, merge_opts->max_levels, merge_opts->layout_spacing,
                    n_nodes_out, merge_opts->per_node_cap);
    copy_accum_points(cloud, out, n_out);
    return (*out && *n_out > 0) ? 0 : -1;
}

AICORE_CAPI int aicore_gaussian_fuse_cloud(const aicore_gaussian_point* cloud,
                                           size_t n,
                                           float voxel_frac,
                                           int fuse_k,
                                           int fuse_mode,
                                           aicore_gaussian_point** out,
                                           size_t* n_out) {
    if (!cloud || n == 0 || !out || !n_out) return -1;
    std::vector<aicore::gaussian::pose::AccumPoint> fused;
    aicore::gaussian::pose::consensus_fuse(
            fs_points_to_accum(cloud, n), voxel_frac, fuse_k, fused, fuse_mode);
    copy_accum_points(fused, out, n_out);
    return (*out && *n_out > 0) ? 0 : -1;
}

AICORE_CAPI double aicore_gaussian_refine_cloud(aicore_gaussian_point* cloud,
                                                size_t n,
                                                float voxel_frac,
                                                int iters,
                                                float alpha) {
    if (!cloud || n == 0) return -1.0;
    auto pts = fs_points_to_accum(cloud, n);
    const double rms = aicore::gaussian::pose::consensus_refine(pts, voxel_frac,
                                                                iters, alpha);
    for (size_t i = 0; i < n; ++i) {
        cloud[i].x = pts[i].x;
        cloud[i].y = pts[i].y;
        cloud[i].z = pts[i].z;
        cloud[i].r = pts[i].r;
        cloud[i].g = pts[i].g;
        cloud[i].b = pts[i].b;
        cloud[i].opacity = pts[i].opacity;
        cloud[i].sx = pts[i].sx;
        cloud[i].sy = pts[i].sy;
        cloud[i].sz = pts[i].sz;
        cloud[i].qw = pts[i].qw;
        cloud[i].qx = pts[i].qx;
        cloud[i].qy = pts[i].qy;
        cloud[i].qz = pts[i].qz;
        cloud[i].frame = pts[i].frame;
    }
    return rms;
}
}  // extern "C"
