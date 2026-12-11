// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "aicore/backend_capi.h"
#include "aicore/depth_capi.h"
#include "aicore/runtime_capi.h"
#include "common/capi_utils.hpp"
#include "common/ggml_backend_utils.hpp"
#include "tasks/depth/colmap_export.hpp"
#include "tasks/depth/engine.hpp"
#include "tasks/depth/glb_export.hpp"
#include "tasks/depth/image_io.hpp"
#include "tasks/depth/path_util.hpp"
#include "tasks/depth/preprocess.hpp"
#include "tasks/depth/quantize.hpp"
#include "tasks/depth/reconstruct.hpp"

#if defined(AICORE_CUDA_STATIC_LINKED)
#include <cuda_runtime.h>
#endif

struct aicore_depth_ctx {
    std::unique_ptr<aicore::depth::Engine> engine;
    std::string last_error;
    aicore_pipeline_timings pipeline_timings{};
};

struct aicore_depth_options {
    aicore::capi::CommonOptions common;
    bool use_fused_graph = true;
    bool force_joint_multiview = false;
    bool profile_logging = false;
    bool keep_graph_buffers = false;

    aicore::depth::EngineOptions to_engine_options() const {
        aicore::depth::EngineOptions e;
        e.device = common.device;
        e.n_threads = common.threads;
        e.use_fused_graph = use_fused_graph;
        e.force_joint_multiview = force_joint_multiview;
        e.profile_logging = profile_logging;
        e.keep_graph_buffers = keep_graph_buffers;
        return e;
    }
};

using aicore::capi::dup_cstr;
using aicore::capi::json_escape;
// Best-effort metric detection from the checkpoint name: metric/nested/mono
// variants produce metric-scale depth; relative DualDPT
// (base/giant/large/small) do not. Unknown -> 0.
static bool capi_is_metric(const aicore::depth::Config& cfg) {
    // DA2 metric models carry a positive head_max_depth (20/80); authoritative.
    if (cfg.head_max_depth > 0.f) return true;
    std::string n = cfg.checkpoint_name;
    for (char& ch : n) ch = (char)std::tolower((unsigned char)ch);
    return n.find("metric") != std::string::npos ||
           n.find("nested") != std::string::npos ||
           n.find("mono") != std::string::npos;
}

static bool capi_borrow_image_view(aicore_depth_ctx* c,
                                   const aicore_image_view* view,
                                   aicore::depth::Image& image,
                                   const char* operation) {
    if (!c || !c->engine || !view || !view->data || view->width <= 0 ||
        view->height <= 0) {
        if (c) c->last_error = std::string(operation) + ": bad args";
        return false;
    }
    int channels = 0;
    bool bgr = false;
    switch (view->format) {
        case AICORE_IMAGE_RGB8:
            channels = 3;
            break;
        case AICORE_IMAGE_RGBA8:
            channels = 4;
            break;
        case AICORE_IMAGE_GRAY8:
            channels = 1;
            break;
        case AICORE_IMAGE_BGR8:
            channels = 3;
            bgr = true;
            break;
        case AICORE_IMAGE_BGRA8:
            channels = 4;
            bgr = true;
            break;
        default:
            c->last_error =
                    std::string(operation) + ": unsupported image format";
            return false;
    }
    if (!aicore::depth::borrow_image_view(view->data, view->width, view->height,
                                          channels, bgr, view->row_stride_bytes,
                                          image)) {
        c->last_error = std::string(operation) + ": invalid view";
        return false;
    }
    return true;
}

// Run the nested metric pipeline (anyview GIANT + metric ViT-L branches ->
// alignment) for a single image. Fills depth + scaled ext/intr + processed
// dims. Returns false with c->last_error set on failure.
static bool capi_run_nested(aicore_depth_ctx* c,
                            const char* image_path,
                            std::vector<float>& depth,
                            std::array<float, 12>& ext,
                            std::array<float, 9>& intr,
                            int& H,
                            int& W) {
    aicore::depth::NestedOut out;
    if (!c->engine->depth_metric_path(image_path, out, H, W)) {
        c->last_error = "nested: depth_metric failed";
        return false;
    }
    depth = std::move(out.depth);
    ext = out.extrinsics;
    intr = out.intrinsics;
    return true;
}

extern "C" {
AICORE_CAPI int aicore_depth_abi_version(void) { return 8; }
AICORE_CAPI aicore_depth_options* aicore_depth_options_new(void) {
    return new (std::nothrow) aicore_depth_options();
}
AICORE_CAPI void aicore_depth_options_free(aicore_depth_options* opts) {
    delete opts;
}
AICORE_CAPI void aicore_depth_options_set_device(aicore_depth_options* opts,
                                                 const char* device) {
    if (opts) aicore::capi::set_device(opts->common, device);
}
AICORE_CAPI void aicore_depth_options_set_threads(aicore_depth_options* opts,
                                                  int n_threads) {
    if (opts) aicore::capi::set_threads(opts->common, n_threads);
}
AICORE_CAPI void aicore_depth_options_set_fused_graph(
        aicore_depth_options* opts, int enabled) {
    if (opts && enabled >= 0) opts->use_fused_graph = enabled != 0;
}
AICORE_CAPI void aicore_depth_options_set_force_joint_multiview(
        aicore_depth_options* opts, int enabled) {
    if (opts && enabled >= 0) opts->force_joint_multiview = enabled != 0;
}
AICORE_CAPI void aicore_depth_options_set_profile_logging(
        aicore_depth_options* opts, int enabled) {
    if (opts && enabled >= 0) opts->profile_logging = enabled != 0;
}
AICORE_CAPI void aicore_depth_options_set_keep_graph_buffers(
        aicore_depth_options* opts, int enabled) {
    if (opts && enabled >= 0) opts->keep_graph_buffers = enabled != 0;
}
AICORE_CAPI aicore_depth_ctx* aicore_depth_load_opts(
        const char* path, const aicore_depth_options* opts) {
    if (!path) return nullptr;
    aicore::depth::EngineOptions eo;
    if (opts) eo = opts->to_engine_options();
    auto e = aicore::depth::Engine::load(path, eo);
    if (!e) return nullptr;
    auto* c = new aicore_depth_ctx();
    c->engine = std::move(e);
    return c;
}
AICORE_CAPI aicore_depth_ctx* aicore_depth_load_nested_opts(
        const char* anyview,
        const char* metric,
        const aicore_depth_options* opts) {
    if (!anyview || !metric) return nullptr;
    aicore::depth::EngineOptions eo;
    if (opts) eo = opts->to_engine_options();
    auto e = aicore::depth::Engine::load_nested(anyview, metric, eo);
    if (!e) return nullptr;
    auto* c = new aicore_depth_ctx();
    c->engine = std::move(e);
    return c;
}
AICORE_CAPI void aicore_depth_free(aicore_depth_ctx* c) {
    if (c && c->engine) {
        c->engine->release_gpu_working_memory();
    }
    delete c;
}
AICORE_CAPI void aicore_depth_shutdown(void) { aicore_runtime_shutdown(); }
AICORE_CAPI int aicore_depth_is_ready(const aicore_depth_ctx* c) {
    return c != nullptr && c->engine != nullptr ? 1 : 0;
}
AICORE_CAPI char* aicore_depth_info_json(aicore_depth_ctx* c) {
    if (!c || !c->engine) return nullptr;
    const auto& cfg = c->engine->config();
    std::string j = "{\"checkpoint\":\"" + json_escape(cfg.checkpoint_name) +
                    "\",\"embed_dim\":" + std::to_string(cfg.embed_dim) +
                    ",\"depth\":" + std::to_string(cfg.depth) +
                    ",\"num_heads\":" + std::to_string(cfg.num_heads) + "}";
    return dup_cstr(j);
}
AICORE_CAPI void aicore_depth_free_buffer(void* p) { std::free(p); }
AICORE_CAPI const char* aicore_depth_last_error(aicore_depth_ctx* c) {
    return c ? c->last_error.c_str() : "";
}
AICORE_CAPI const char* aicore_depth_device_name(aicore_depth_ctx* c) {
    if (!c || !c->engine) return "";
    return c->engine->device_name().c_str();
}
AICORE_CAPI int aicore_depth_last_pipeline_timings(
        const aicore_depth_ctx* c, aicore_pipeline_timings* out) {
    return c ? aicore::capi::copy_pipeline_timings(c->pipeline_timings, out)
             : -1;
}
AICORE_CAPI float* aicore_depth_depth_path(aicore_depth_ctx* c,
                                           const char* image_path,
                                           int* out_h,
                                           int* out_w) {
    // Record an end-to-end timing for the single-image depth path so that
    // every entry point reports a truthful pipeline timing (the validation
    // probes query aicore_depth_last_pipeline_timings after every run).
    const auto started = aicore::capi::PipelineClock::now();
    if (!c || !c->engine || !image_path) {
        if (c) c->last_error = "depth: bad args";
        return nullptr;
    }
    std::vector<float> depth, conf;
    int H = 0, W = 0;
    if (c->engine->is_nested()) {
        std::array<float, 12> ext;
        std::array<float, 9> intr;
        if (!capi_run_nested(c, image_path, depth, ext, intr, H, W))
            return nullptr;
    } else if (c->engine->is_da2()) {
        if (!c->engine->depth_relative_path(image_path, depth, H, W)) {
            c->last_error = "depth: da2 failed";
            return nullptr;
        }
    } else if (c->engine->is_mono()) {
        // Mono (metric) models expose a depth+sky head instead of the
        // DualDPT depth+conf head; the generic depth_native graph would
        // misread it and yield an empty result.
        std::vector<float> sky;
        if (!c->engine->depth_mono_path(image_path, depth, sky, H, W)) {
            c->last_error = "depth: mono failed";
            return nullptr;
        }
    } else if (!c->engine->depth_native(image_path, depth, conf, H, W)) {
        c->last_error = "depth: failed";
        return nullptr;
    }
    float* p = (float*)std::malloc(depth.size() * sizeof(float));
    if (!p) {
        c->last_error = "depth: oom";
        return nullptr;
    }
    std::memcpy(p, depth.data(), depth.size() * sizeof(float));
    if (out_h) *out_h = H;
    if (out_w) *out_w = W;
    aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return p;
}
AICORE_CAPI int aicore_depth_pose_path(aicore_depth_ctx* c,
                                       const char* image_path,
                                       float out_ext[12],
                                       float out_intr[9]) {
    const auto started = aicore::capi::PipelineClock::now();
    if (!c || !c->engine || !image_path) {
        if (c) c->last_error = "pose: bad args";
        return -1;
    }
    if (c->engine->is_da2()) {
        c->last_error = "pose: da2 model has no camera pose";
        return -1;
    }
    std::vector<float> depth, conf;
    std::array<float, 12> ext;
    std::array<float, 9> intr;
    int H = 0, W = 0;
    if (c->engine->is_nested()) {
        if (!capi_run_nested(c, image_path, depth, ext, intr, H, W)) return -1;
    } else if (!c->engine->depth_pose_native_path(image_path, depth, conf, ext,
                                                  intr, H, W)) {
        c->last_error = "pose: failed";
        return -1;
    }
    if (out_ext) std::memcpy(out_ext, ext.data(), 12 * sizeof(float));
    if (out_intr) std::memcpy(out_intr, intr.data(), 9 * sizeof(float));
    aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return 0;
}

// Shared single-image export prep: run native depth+pose, capture processed
// RGB, build N=1 exporter inputs. Returns false (with c->last_error set) on
// failure.
static bool capi_export_prep(aicore_depth_ctx* c,
                             const char* image_path,
                             const aicore::depth::Image* image_view,
                             std::vector<float>& depth,
                             std::vector<float>& conf,
                             std::vector<std::array<float, 9>>& K,
                             std::vector<std::array<float, 16>>& E,
                             std::vector<uint8_t>& rgb_u8,
                             aicore::depth::Image& img,
                             int& H,
                             int& W) {
    if (image_view) {
        img = *image_view;
    } else if (!image_path || !aicore::depth::load_image_rgb(image_path, img)) {
        c->last_error = "export: load image failed";
        return false;
    }
    std::array<float, 12> ext;
    std::array<float, 9> intr;
    if (!c->engine->depth_pose_native(img, depth, conf, ext, intr, H, W)) {
        c->last_error = "export: depth+pose failed";
        return false;
    }
    aicore::depth::Preprocessed pp;
    if (!aicore::depth::preprocess_real(img, c->engine->config(), pp,
                                        &rgb_u8) ||
        pp.H != H || pp.W != W) {
        c->last_error = "export: capture processed colors failed";
        return false;
    }
    std::array<float, 16> ext4{};
    for (int i = 0; i < 12; ++i) ext4[i] = ext[i];
    ext4[12] = 0.f;
    ext4[13] = 0.f;
    ext4[14] = 0.f;
    ext4[15] = 1.f;
    K = {intr};
    E = {ext4};
    return true;
}
AICORE_CAPI int aicore_depth_export_glb(aicore_depth_ctx* c,
                                        const char* image_path,
                                        const char* out_glb) {
    if (!c || !c->engine || !image_path || !out_glb) {
        if (c) c->last_error = "export_glb: bad args";
        return -1;
    }
    std::vector<float> depth, conf;
    std::vector<std::array<float, 9>> K;
    std::vector<std::array<float, 16>> E;
    std::vector<uint8_t> rgb_u8;
    aicore::depth::Image img;
    int H = 0, W = 0;
    if (!capi_export_prep(c, image_path, nullptr, depth, conf, K, E, rgb_u8,
                          img, H, W))
        return -1;
    std::vector<const uint8_t*> imgs_u8{rgb_u8.data()};
    if (!aicore::depth::write_glb(out_glb, depth, conf, K, E, imgs_u8, H, W, 1,
                                  aicore::depth::GlbOptions{})) {
        c->last_error = "export_glb: write failed";
        return -1;
    }
    return 0;
}
AICORE_CAPI int aicore_depth_export_glb_image(aicore_depth_ctx* c,
                                              const aicore_image_view* view,
                                              const char* out_glb) {
    aicore::depth::Image image;
    if (!out_glb || !capi_borrow_image_view(c, view, image, "export_glb_image"))
        return -1;
    std::vector<float> depth, conf;
    std::vector<std::array<float, 9>> K;
    std::vector<std::array<float, 16>> E;
    std::vector<uint8_t> rgb_u8;
    aicore::depth::Image prepared_image;
    int H = 0, W = 0;
    if (!capi_export_prep(c, nullptr, &image, depth, conf, K, E, rgb_u8,
                          prepared_image, H, W))
        return -1;
    std::vector<const uint8_t*> imgs_u8{rgb_u8.data()};
    if (!aicore::depth::write_glb(out_glb, depth, conf, K, E, imgs_u8, H, W, 1,
                                  aicore::depth::GlbOptions{})) {
        c->last_error = "export_glb_image: write failed";
        return -1;
    }
    return 0;
}
AICORE_CAPI int aicore_depth_export_colmap(aicore_depth_ctx* c,
                                           const char* image_path,
                                           const char* out_dir,
                                           int binary) {
    if (!c || !c->engine || !image_path || !out_dir) {
        if (c) c->last_error = "export_colmap: bad args";
        return -1;
    }
    std::vector<float> depth, conf;
    std::vector<std::array<float, 9>> K;
    std::vector<std::array<float, 16>> E;
    std::vector<uint8_t> rgb_u8;
    aicore::depth::Image img;
    int H = 0, W = 0;
    if (!capi_export_prep(c, image_path, nullptr, depth, conf, K, E, rgb_u8,
                          img, H, W))
        return -1;
    std::vector<const uint8_t*> imgs_u8{rgb_u8.data()};
    std::string path(image_path);
    size_t s = path.find_last_of("/\\");
    std::vector<std::string> names{s == std::string::npos ? path
                                                          : path.substr(s + 1)};
    std::vector<std::pair<int, int>> orig_wh{{img.w, img.h}};
    if (!aicore::depth::write_colmap(out_dir, depth, conf, K, E, imgs_u8, names,
                                     orig_wh, H, W, 1, binary != 0)) {
        c->last_error = "export_colmap: write failed";
        return -1;
    }
    return 0;
}
AICORE_CAPI int aicore_depth_export_colmap_image(aicore_depth_ctx* c,
                                                 const aicore_image_view* view,
                                                 const char* image_name,
                                                 const char* out_dir,
                                                 int binary) {
    aicore::depth::Image image;
    if (!out_dir ||
        !capi_borrow_image_view(c, view, image, "export_colmap_image"))
        return -1;
    std::vector<float> depth, conf;
    std::vector<std::array<float, 9>> K;
    std::vector<std::array<float, 16>> E;
    std::vector<uint8_t> rgb_u8;
    aicore::depth::Image prepared_image;
    int H = 0, W = 0;
    if (!capi_export_prep(c, nullptr, &image, depth, conf, K, E, rgb_u8,
                          prepared_image, H, W))
        return -1;
    std::vector<const uint8_t*> imgs_u8{rgb_u8.data()};
    std::vector<std::string> names{image_name && image_name[0] ? image_name
                                                               : "image.png"};
    std::vector<std::pair<int, int>> orig_wh{{image.w, image.h}};
    if (!aicore::depth::write_colmap(out_dir, depth, conf, K, E, imgs_u8, names,
                                     orig_wh, H, W, 1, binary != 0)) {
        c->last_error = "export_colmap_image: write failed";
        return -1;
    }
    return 0;
}
AICORE_CAPI int aicore_depth_export_colmap_multi(aicore_depth_ctx* c,
                                                 const char** image_paths,
                                                 int n_images,
                                                 const char* out_dir,
                                                 int binary) {
    return aicore_depth_export_colmap_multi_named(c, image_paths, nullptr,
                                                  n_images, out_dir, binary);
}
AICORE_CAPI int aicore_depth_export_colmap_multi_named(aicore_depth_ctx* c,
                                                       const char** image_paths,
                                                       const char** image_names,
                                                       int n_images,
                                                       const char* out_dir,
                                                       int binary) {
    if (!c || !c->engine || !image_paths || n_images <= 0 || !out_dir) {
        if (c) c->last_error = "export_colmap_multi: bad args";
        return -1;
    }
    std::vector<aicore::depth::Image> imgs(static_cast<size_t>(n_images));
    std::vector<std::string> names(static_cast<size_t>(n_images));
    for (int i = 0; i < n_images; ++i) {
        if (!image_paths[i] ||
            !aicore::depth::load_image_rgb(image_paths[i],
                                           imgs[static_cast<size_t>(i)])) {
            c->last_error =
                    std::string("export_colmap_multi: load image failed: ") +
                    (image_paths[i] ? image_paths[i] : "");
            return -1;
        }
        if (image_names && image_names[i] && image_names[i][0] != '\0') {
            names[static_cast<size_t>(i)] = image_names[i];
        } else {
            std::string path(image_paths[i]);
            const size_t s = path.find_last_of("/\\");
            names[static_cast<size_t>(i)] =
                    s == std::string::npos ? path : path.substr(s + 1);
        }
    }
    if (!c->engine->export_colmap_multi(imgs, names, out_dir, binary != 0)) {
        if (c->last_error.empty())
            c->last_error = "export_colmap_multi: failed";
        return -1;
    }
    return 0;
}
AICORE_CAPI int aicore_depth_write_colmap_from_multiview(
        aicore_depth_ctx* c,
        const char** image_paths,
        const char** image_names,
        const aicore_depth_multiview_data* data,
        const char* out_dir,
        int binary) {
    if (!c || !c->engine || !image_paths || !data || !data->depth ||
        !data->ext || !data->intr || data->n_views <= 0 || data->height <= 0 ||
        data->width <= 0 || !out_dir) {
        if (c) c->last_error = "write_colmap_from_multiview: bad args";
        return -1;
    }
    const int n_images = data->n_views;
    const int h = data->height;
    const int w = data->width;
    const float* depth = data->depth;
    const float* ext = data->ext;
    const float* intr = data->intr;
    std::vector<aicore::depth::Image> imgs(static_cast<size_t>(n_images));
    std::vector<std::string> names(static_cast<size_t>(n_images));
    for (int i = 0; i < n_images; ++i) {
        if (!image_paths[i] ||
            !aicore::depth::load_image_rgb(image_paths[i],
                                           imgs[static_cast<size_t>(i)])) {
            c->last_error =
                    std::string("write_colmap_from_multiview: load failed: ") +
                    (image_paths[i] ? image_paths[i] : "");
            return -1;
        }
        if (image_names && image_names[i] && image_names[i][0] != '\0') {
            names[static_cast<size_t>(i)] = image_names[i];
        } else {
            std::string path(image_paths[i]);
            const size_t s = path.find_last_of("/\\");
            names[static_cast<size_t>(i)] =
                    s == std::string::npos ? path : path.substr(s + 1);
        }
    }

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> depth_all(depth,
                                 depth + static_cast<size_t>(n_images) * plane);
    std::vector<float> conf_all;
    std::vector<std::array<float, 9>> K(static_cast<size_t>(n_images));
    std::vector<std::array<float, 16>> E(static_cast<size_t>(n_images));
    for (int i = 0; i < n_images; ++i) {
        std::memcpy(K[static_cast<size_t>(i)].data(),
                    intr + static_cast<size_t>(i) * 9, 9 * sizeof(float));
        std::array<float, 12> ext12{};
        std::memcpy(ext12.data(), ext + static_cast<size_t>(i) * 12,
                    12 * sizeof(float));
        std::array<float, 16> ext4{};
        for (int j = 0; j < 12; ++j) ext4[j] = ext12[j];
        ext4[12] = 0.f;
        ext4[13] = 0.f;
        ext4[14] = 0.f;
        ext4[15] = 1.f;
        E[static_cast<size_t>(i)] = ext4;
    }

    std::vector<std::vector<uint8_t>> rgb_bufs(static_cast<size_t>(n_images));
    std::vector<const uint8_t*> rgb_ptrs(static_cast<size_t>(n_images));
    std::vector<std::pair<int, int>> orig_wh(static_cast<size_t>(n_images));
    for (int v = 0; v < n_images; ++v) {
        aicore::depth::Preprocessed pp;
        if (!aicore::depth::preprocess_real(
                    imgs[static_cast<size_t>(v)], c->engine->config(), pp,
                    &rgb_bufs[static_cast<size_t>(v)]) ||
            pp.H != h || pp.W != w) {
            c->last_error =
                    "write_colmap_from_multiview: capture processed colors "
                    "failed";
            return -1;
        }
        rgb_ptrs[static_cast<size_t>(v)] =
                rgb_bufs[static_cast<size_t>(v)].data();
        orig_wh[static_cast<size_t>(v)] = {imgs[static_cast<size_t>(v)].w,
                                           imgs[static_cast<size_t>(v)].h};
    }

    if (!aicore::depth::write_colmap(out_dir, depth_all, conf_all, K, E,
                                     rgb_ptrs, names, orig_wh, h, w, n_images,
                                     binary != 0)) {
        c->last_error = "write_colmap_from_multiview: write_colmap failed";
        return -1;
    }
    return 0;
}
static int run_dense_impl(aicore_depth_ctx* c,
                          const char* image_path,
                          const aicore::depth::Image* image_view,
                          int* out_h,
                          int* out_w,
                          float** out_depth,
                          float** out_conf,
                          float** out_sky,
                          float out_ext[12],
                          float out_intr[9],
                          int* out_is_metric) {
    if (!c || !c->engine || (!image_path && !image_view)) {
        if (c) c->last_error = "depth_dense: bad args";
        return -1;
    }
    // Default outputs to a clean state.
    if (out_depth) *out_depth = nullptr;
    if (out_conf) *out_conf = nullptr;
    if (out_sky) *out_sky = nullptr;
    if (out_ext) std::memset(out_ext, 0, 12 * sizeof(float));
    if (out_intr) std::memset(out_intr, 0, 9 * sizeof(float));
    int H = 0, W = 0;
    // Nested metric model: run both branches + alignment -> metric-scale depth
    // + scaled pose. No conf/sky surface (sky is already folded into depth).
    if (c->engine->is_nested()) {
        std::vector<float> ndepth;
        std::array<float, 12> next;
        std::array<float, 9> nintr;
        if (image_view) {
            aicore::depth::NestedOut nested;
            if (!c->engine->depth_metric(*image_view, nested, H, W)) {
                c->last_error = "depth_dense: nested failed";
                return -1;
            }
            ndepth = std::move(nested.depth);
            next = nested.extrinsics;
            nintr = nested.intrinsics;
        } else if (!capi_run_nested(c, image_path, ndepth, next, nintr, H, W)) {
            return -1;
        }
        const size_t hw = (size_t)H * W;
        if (hw == 0 || ndepth.size() != hw) {
            c->last_error = "depth_dense: nested empty/size mismatch";
            return -1;
        }
        if (out_depth) {
            float* dptr = (float*)std::malloc(hw * sizeof(float));
            if (!dptr) {
                c->last_error = "depth_dense: oom";
                return -1;
            }
            std::memcpy(dptr, ndepth.data(), hw * sizeof(float));
            *out_depth = dptr;
        }
        if (out_ext) std::memcpy(out_ext, next.data(), 12 * sizeof(float));
        if (out_intr) std::memcpy(out_intr, nintr.data(), 9 * sizeof(float));
        if (out_h) *out_h = H;
        if (out_w) *out_w = W;
        if (out_is_metric) *out_is_metric = 1;
        return 0;
    }
    // Depth Anything V2: depth only. No conf/sky surface, no camera pose.
    // ext/intr stay zeroed (memset above); metric iff head_max_depth > 0
    // (sigmoid x max_depth).
    if (c->engine->is_da2()) {
        std::vector<float> d2;
        const bool ok =
                image_view
                        ? c->engine->depth_relative(*image_view, d2, H, W)
                        : c->engine->depth_relative_path(image_path, d2, H, W);
        if (!ok) {
            c->last_error = "depth_dense: da2 failed";
            return -1;
        }
        const size_t hw = (size_t)H * W;
        if (hw == 0 || d2.size() != hw) {
            c->last_error = "depth_dense: da2 empty/size mismatch";
            return -1;
        }
        if (out_depth) {
            float* dptr = (float*)std::malloc(hw * sizeof(float));
            if (!dptr) {
                c->last_error = "depth_dense: oom";
                return -1;
            }
            std::memcpy(dptr, d2.data(), hw * sizeof(float));
            *out_depth = dptr;
        }
        if (out_h) *out_h = H;
        if (out_w) *out_w = W;
        if (out_is_metric)
            *out_is_metric = (c->engine->config().head_max_depth > 0.f) ? 1 : 0;
        return 0;
    }
    aicore::depth::Image img;
    if (image_view) {
        img = *image_view;
    } else if (!aicore::depth::load_image_rgb(image_path, img)) {
        c->last_error = "depth_dense: load image failed";
        return -1;
    }
    const bool mono = c->engine->is_mono();
    std::vector<float> depth, second;  // second = conf (DualDPT) or sky (mono)
    if (mono) {
        if (!c->engine->depth_mono(img, depth, second, H, W)) {
            c->last_error = "depth_dense: depth_mono failed";
            return -1;
        }
    } else {
        std::array<float, 12> ext;
        std::array<float, 9> intr;
        if (!c->engine->depth_pose_native(img, depth, second, ext, intr, H,
                                          W)) {
            c->last_error = "depth_dense: depth+pose failed";
            return -1;
        }
        if (out_ext) std::memcpy(out_ext, ext.data(), 12 * sizeof(float));
        if (out_intr) std::memcpy(out_intr, intr.data(), 9 * sizeof(float));
    }
    const size_t hw = (size_t)H * W;
    if (hw == 0 || depth.size() != hw) {
        c->last_error = "depth_dense: empty/size mismatch";
        return -1;
    }
    float* dptr = (float*)std::malloc(hw * sizeof(float));
    float* sptr = (float*)std::calloc(hw, sizeof(float));
    if (!dptr || !sptr) {
        std::free(dptr);
        std::free(sptr);
        c->last_error = "depth_dense: oom";
        return -1;
    }
    std::memcpy(dptr, depth.data(), hw * sizeof(float));
    std::memcpy(sptr, second.data(),
                std::min(second.size(), hw) * sizeof(float));
    if (out_depth)
        *out_depth = dptr;
    else
        std::free(dptr);
    if (mono) {
        if (out_sky)
            *out_sky = sptr;
        else
            std::free(sptr);
    } else {
        if (out_conf)
            *out_conf = sptr;
        else
            std::free(sptr);
    }
    if (out_h) *out_h = H;
    if (out_w) *out_w = W;
    if (out_is_metric)
        *out_is_metric = capi_is_metric(c->engine->config()) ? 1 : 0;
    return 0;
}

AICORE_CAPI int aicore_depth_depth_dense(aicore_depth_ctx* c,
                                         const char* image_path,
                                         aicore_depth_dense_result* out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    const int rc = run_dense_impl(
            c, image_path, nullptr, &out->height, &out->width, &out->depth,
            &out->conf, &out->sky, out->ext, out->intr, &out->is_metric);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return rc;
}

AICORE_CAPI int aicore_depth_depth_image(aicore_depth_ctx* c,
                                         const aicore_image_view* view,
                                         aicore_depth_dense_result* out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!c || !c->engine || !view || !view->data || view->width <= 0 ||
        view->height <= 0) {
        if (c) c->last_error = "depth_image: bad args";
        return -1;
    }
    aicore::depth::Image image;
    if (!capi_borrow_image_view(c, view, image, "depth_image")) return -1;
    const int rc = run_dense_impl(c, nullptr, &image, &out->height, &out->width,
                                  &out->depth, &out->conf, &out->sky, out->ext,
                                  out->intr, &out->is_metric);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return rc;
}

AICORE_CAPI void aicore_depth_dense_result_free(aicore_depth_dense_result* r) {
    if (!r) return;
    std::free(r->depth);
    std::free(r->conf);
    std::free(r->sky);
    r->depth = r->conf = r->sky = nullptr;
    r->width = r->height = 0;
}

static int run_multiview_impl(aicore_depth_ctx* c,
                              const std::vector<aicore::depth::Image>& imgs,
                              aicore_depth_multiview_result* out) {
    int H = 0, W = 0;
    const int n = static_cast<int>(imgs.size());
    if (c->engine->is_nested()) {
        std::vector<aicore::depth::NestedOut> nested;
        if (!c->engine->depth_metric_multi(imgs, nested, H, W)) {
            c->last_error = "depth_multi: nested failed";
            return -1;
        }
        if ((int)nested.size() != n) {
            c->last_error = "depth_multi: view count mismatch";
            return -1;
        }
        const size_t per_view = (size_t)H * W;
        float* p = (float*)std::malloc((size_t)n * per_view * sizeof(float));
        float* ext = (float*)std::malloc((size_t)n * 12 * sizeof(float));
        float* intr = (float*)std::malloc((size_t)n * 9 * sizeof(float));
        if (!p || !ext || !intr) {
            std::free(p);
            std::free(ext);
            std::free(intr);
            c->last_error = "depth_multi: oom";
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            std::memcpy(p + (size_t)i * per_view, nested[i].depth.data(),
                        per_view * sizeof(float));
            std::memcpy(ext + (size_t)i * 12, nested[i].extrinsics.data(),
                        12 * sizeof(float));
            std::memcpy(intr + (size_t)i * 9, nested[i].intrinsics.data(),
                        9 * sizeof(float));
        }
        out->depth = p;
        out->ext = ext;
        out->intr = intr;
        out->width = W;
        out->height = H;
        out->n_views = n;
        return 0;
    }

    std::vector<aicore::depth::ViewResult> views;
    if (!c->engine->depth_pose_multi(imgs, views, H, W)) {
        c->last_error = "depth_multi: failed";
        return -1;
    }
    const int n_views = (int)views.size();
    const size_t per_pixels = (size_t)H * W;
    float* p =
            (float*)std::malloc((size_t)n_views * per_pixels * sizeof(float));
    float* ext = (float*)std::malloc((size_t)n_views * 12 * sizeof(float));
    float* intr = (float*)std::malloc((size_t)n_views * 9 * sizeof(float));
    if (!p || !ext || !intr) {
        std::free(p);
        std::free(ext);
        std::free(intr);
        c->last_error = "depth_multi: oom";
        return -1;
    }
    for (int i = 0; i < n_views; ++i) {
        std::memcpy(p + (size_t)i * per_pixels, views[i].depth.data(),
                    per_pixels * sizeof(float));
        std::memcpy(ext + (size_t)i * 12, views[i].ext.data(),
                    12 * sizeof(float));
        std::memcpy(intr + (size_t)i * 9, views[i].intr.data(),
                    9 * sizeof(float));
    }
    out->depth = p;
    out->ext = ext;
    out->intr = intr;
    out->width = W;
    out->height = H;
    out->n_views = n_views;
    return 0;
}

AICORE_CAPI int aicore_depth_depth_pose_multi(
        aicore_depth_ctx* c,
        const char** image_paths,
        int n_images,
        aicore_depth_multiview_result* out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!c || !c->engine || !image_paths || n_images <= 0) {
        if (c) c->last_error = "depth_multi: bad args";
        return -1;
    }
    std::vector<aicore::depth::Image> images(n_images);
    for (int i = 0; i < n_images; ++i) {
        if (!image_paths[i] ||
            !aicore::depth::load_image_rgb(image_paths[i], images[i])) {
            c->last_error = "depth_multi: load image failed";
            return -1;
        }
    }
    const int rc = run_multiview_impl(c, images, out);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return rc;
}

AICORE_CAPI int aicore_depth_depth_pose_images(
        aicore_depth_ctx* c,
        const aicore_image_view* views,
        int n_images,
        aicore_depth_multiview_result* out) {
    const auto started = aicore::capi::PipelineClock::now();
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!c || !c->engine || !views || n_images <= 0) {
        if (c) c->last_error = "depth_images: bad args";
        return -1;
    }
    std::vector<aicore::depth::Image> images(n_images);
    for (int i = 0; i < n_images; ++i)
        if (!capi_borrow_image_view(c, &views[i], images[i], "depth_images"))
            return -1;
    const int rc = run_multiview_impl(c, images, out);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return rc;
}

AICORE_CAPI void aicore_depth_multiview_result_free(
        aicore_depth_multiview_result* r) {
    if (!r) return;
    std::free(r->depth);
    std::free(r->ext);
    std::free(r->intr);
    r->depth = r->ext = r->intr = nullptr;
    r->width = r->height = r->n_views = 0;
}

AICORE_CAPI int aicore_depth_points(aicore_depth_ctx* c,
                                    const char* image_path,
                                    float conf_thresh,
                                    int* out_n,
                                    float** out_xyz,
                                    unsigned char** out_rgb) {
    if (!c || !c->engine || !image_path) {
        if (c) c->last_error = "points: bad args";
        return -1;
    }
    if (out_xyz) *out_xyz = nullptr;
    if (out_rgb) *out_rgb = nullptr;
    if (c->engine->is_mono() || c->engine->is_da2()) {
        c->last_error =
                "points: this model has no camera pose; use a DualDPT model";
        return -1;
    }
    std::vector<float> depth, conf;
    std::vector<std::array<float, 9>> K;
    std::vector<std::array<float, 16>> E;
    std::vector<uint8_t> rgb_u8;
    aicore::depth::Image img;
    int H = 0, W = 0;
    if (!capi_export_prep(c, image_path, nullptr, depth, conf, K, E, rgb_u8,
                          img, H, W))
        return -1;
    // back_project expects world-to-camera extrinsics; capi_export_prep yields
    // the same 4x4 ext used by glb/colmap export (mirrors examples/cli
    // cmd_depth_export).
    std::vector<const uint8_t*> imgs_u8{rgb_u8.data()};
    aicore::depth::WorldPoints wp = aicore::depth::back_project(
            depth, conf, K, E, imgs_u8, H, W, 1, conf_thresh);
    const size_t n = wp.xyz.size() / 3;
    float* xyz = (float*)std::malloc(wp.xyz.size() * sizeof(float));
    unsigned char* rgb =
            (unsigned char*)std::malloc(wp.rgb.size() * sizeof(unsigned char));
    if ((wp.xyz.size() && !xyz) || (wp.rgb.size() && !rgb)) {
        std::free(xyz);
        std::free(rgb);
        c->last_error = "points: oom";
        return -1;
    }
    if (wp.xyz.size())
        std::memcpy(xyz, wp.xyz.data(), wp.xyz.size() * sizeof(float));
    if (wp.rgb.size())
        std::memcpy(rgb, wp.rgb.data(), wp.rgb.size() * sizeof(unsigned char));
    if (out_xyz)
        *out_xyz = xyz;
    else
        std::free(xyz);
    if (out_rgb)
        *out_rgb = rgb;
    else
        std::free(rgb);
    if (out_n) *out_n = (int)n;
    return 0;
}
AICORE_CAPI char* aicore_depth_model_cache_dir(void) {
    return dup_cstr(aicore::depth::default_model_cache_dir());
}

AICORE_CAPI void aicore_depth_set_img_resize_target(aicore_depth_ctx* ctx,
                                                    int target) {
    if (!ctx || !ctx->engine || target <= 0) {
        return;
    }
    ctx->engine->set_img_resize_target(static_cast<uint32_t>(target));
}

AICORE_CAPI void aicore_depth_release_gpu_working_memory(
        aicore_depth_ctx* ctx) {
    if (!ctx || !ctx->engine) {
        return;
    }
    ctx->engine->release_gpu_working_memory();
}

AICORE_CAPI int aicore_depth_cap_img_resize_target(aicore_depth_ctx* ctx,
                                                   int requested) {
    if (!ctx || !ctx->engine || requested <= 0) {
        return requested;
    }
    return ctx->engine->cap_img_resize_target(requested);
}

static float* dup_floats(const std::vector<float>& v) {
    if (v.empty()) {
        return nullptr;
    }
    float* p = (float*)std::malloc(v.size() * sizeof(float));
    if (p) {
        std::memcpy(p, v.data(), v.size() * sizeof(float));
    }
    return p;
}

static bool validate_reconstruct_outputs(int* out_h,
                                         int* out_w,
                                         int* out_n,
                                         float** out_means,
                                         float** out_scales,
                                         float** out_harmonics,
                                         float** out_opacities) {
    if (!out_h || !out_w || !out_n || !out_means || !out_scales ||
        !out_harmonics || !out_opacities)
        return false;
    *out_h = 0;
    *out_w = 0;
    *out_n = 0;
    *out_means = nullptr;
    *out_scales = nullptr;
    *out_harmonics = nullptr;
    *out_opacities = nullptr;
    return true;
}

static int copy_reconstruct_outputs(const aicore::depth::Gaussians& g,
                                    int H,
                                    int W,
                                    int* out_h,
                                    int* out_w,
                                    int* out_n,
                                    float** out_means,
                                    float** out_scales,
                                    float** out_harmonics,
                                    float** out_opacities) {
    *out_h = H;
    *out_w = W;
    *out_n = g.N;
    if (g.N <= 0) return 0;

    *out_means = dup_floats(g.means);
    *out_scales = dup_floats(g.scales);
    *out_harmonics = dup_floats(g.harmonics);
    *out_opacities = dup_floats(g.opacities);
    if (*out_means && *out_scales && *out_harmonics && *out_opacities) return 0;

    std::free(*out_means);
    std::free(*out_scales);
    std::free(*out_harmonics);
    std::free(*out_opacities);
    *out_means = nullptr;
    *out_scales = nullptr;
    *out_harmonics = nullptr;
    *out_opacities = nullptr;
    *out_h = 0;
    *out_w = 0;
    *out_n = 0;
    return -1;
}

AICORE_CAPI int aicore_depth_reconstruct_path(const char* gguf_path,
                                              int n_threads,
                                              const char* image_path,
                                              int* out_h,
                                              int* out_w,
                                              int* out_n,
                                              float** out_means,
                                              float** out_scales,
                                              float** out_harmonics,
                                              float** out_opacities) {
    if (!gguf_path || !image_path ||
        !validate_reconstruct_outputs(out_h, out_w, out_n, out_means,
                                      out_scales, out_harmonics,
                                      out_opacities)) {
        return -1;
    }

    aicore::depth::EngineOptions eo;
    eo.n_threads = n_threads;
    auto eng = aicore::depth::Engine::load(gguf_path, eo);
    if (!eng) {
        return -1;
    }

    aicore::depth::Gaussians g;
    int H = 0;
    int W = 0;
    if (!eng->reconstruct_path(image_path, g, H, W)) {
        return -1;
    }

    return copy_reconstruct_outputs(g, H, W, out_h, out_w, out_n, out_means,
                                    out_scales, out_harmonics, out_opacities);
}

AICORE_CAPI int aicore_depth_reconstruct_image(aicore_depth_ctx* c,
                                               const aicore_image_view* view,
                                               int* out_h,
                                               int* out_w,
                                               int* out_n,
                                               float** out_means,
                                               float** out_scales,
                                               float** out_harmonics,
                                               float** out_opacities) {
    const auto started = aicore::capi::PipelineClock::now();
    if (!validate_reconstruct_outputs(out_h, out_w, out_n, out_means,
                                      out_scales, out_harmonics, out_opacities))
        return -1;
    aicore::depth::Image image;
    if (!capi_borrow_image_view(c, view, image, "reconstruct_image")) return -1;

    aicore::depth::Gaussians g;
    int H = 0;
    int W = 0;
    if (!c->engine->reconstruct(image, g, H, W)) {
        c->last_error = "reconstruct_image: failed";
        return -1;
    }
    const int rc =
            copy_reconstruct_outputs(g, H, W, out_h, out_w, out_n, out_means,
                                     out_scales, out_harmonics, out_opacities);
    if (rc == 0)
        aicore::capi::record_pipeline_e2e(c->pipeline_timings, started);
    return rc;
}

AICORE_CAPI int aicore_depth_quantize_gguf(const char* in_gguf,
                                           const char* out_gguf,
                                           const char* type) {
    if (!in_gguf || !out_gguf || !type) {
        return -1;
    }
    return aicore::depth::quantize_gguf(in_gguf, out_gguf, type) ? 0 : -1;
}

AICORE_CAPI int aicore_depth_warmup_backend(const char* device) {
    return aicore_warmup_backend(device);
}
}
