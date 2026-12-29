// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MultiViewRecon C API implementation over the in-tree ggml port
// (tasks/multi_view_recon/: gguf loader + VGGTRuntime + official image
// preprocessing). The typed hot path is aicore_multi_view_recon_run_images with
// borrowed aicore_image_view values; the frames and packed-RGB entry points
// are parity/compatibility wrappers around the same session.

#include "aicore/multi_view_recon_capi.h"

#include <QImage>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "aicore/backend_capi.h"
#include "aicore/runtime_capi.h"
#include "common/capi_utils.hpp"
#include "common/ggml_backend_utils.hpp"
#include "common/image_utils.hpp"
#include "common/model_cache.hpp"
#include "tasks/multi_view_recon/multi_view_recon_backend.hpp"
#include "tasks/multi_view_recon/multi_view_recon_gguf_loader.hpp"
#include "tasks/multi_view_recon/multi_view_recon_graph.hpp"
#include "tasks/multi_view_recon/multi_view_recon_graph_builder.hpp"
#include "tasks/multi_view_recon/multi_view_recon_image_io.hpp"
#include "tasks/multi_view_recon/multi_view_recon_loopmap.hpp"
#include "tasks/multi_view_recon/multi_view_recon_loopmap_schedule.hpp"
#include "tasks/multi_view_recon/multi_view_recon_metrics.hpp"

namespace {

using aicore::capi::dup_cstr;
using aicore::capi::json_escape;

double steady_ms() {
    return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
}

multi_view_recon::LogLevel log_level_from_int(int level) {
    if (level <= 0) return multi_view_recon::LogLevel::Debug;
    if (level == 1) return multi_view_recon::LogLevel::Info;
    if (level == 2) return multi_view_recon::LogLevel::Warn;
    return multi_view_recon::LogLevel::Error;
}

int32_t pose_stride_for(const std::string& architecture) {
    // Layout contract (see aicore/multi_view_recon_capi.h):
    //   vggt_omega / vggt      -> pose_enc [n*9]
    //   pi3 / pi3x / pi4 / mapanything -> camera-to-world 4x4 [n*16]
    //   dust3r / moge2 / moge3 -> no pose head
    if (architecture == "pi3" || architecture == "pi3x" ||
        architecture == "pi4" || architecture == "mapanything") {
        return 16;
    }
    if (architecture == "dust3r" || architecture == "moge2" ||
        architecture == "moge3")
        return 0;
    // vggt_omega / vggt / loopmap: pose_enc [n*9].
    return 9;
}

}  // namespace

// Options/context layouts matching the opaque typedefs in
// aicore/multi_view_recon_capi.h. Global scope (not anonymous) — the C header
// already declares the tags.
struct aicore_multi_view_recon_options {
    aicore::capi::CommonOptions common;
    int image_size = 0;  // 0 = checkpoint's nominal resolution
    std::string resize_mode = "balanced";
    int log_level = 1;
    std::string dump_dir;
    int tracking = 0;     // pi4 dense motion tracking head
    int query_frame = 0;  // tracked (reference) sampled-frame index
    int island_off = 0;   // debug F16 island A/B mask (DUMP builds only)
    int out_height = 0;   // MoGe head-output resize target (0 = input grid)
    int out_width = 0;
    // LoopMap refinement loop / profile (ignored by other architectures).
    int f32_accuracy = -1;  // -1 = unset (LoopMap defaults to 1)
    int max_steps = 32;
    double cutoff = 0.2;
    int patience = 1;
    std::vector<int> decode_steps;
    int decode_all = 0;
    // Unified LoopMap schedule options (upstream loopmap 08f4522): resolved
    // once at load_opts. Explicit overrides use sentinels = follow preset.
    std::string accelerate = "auto";
    std::string accelerate_backend = "auto";
    std::string memory_preset = "auto";
    int quantize_weights = -1;  // -1 auto, 0 off, 1 on
    double accel_budget = -1.0;
    int accel_dense_token_threshold = std::numeric_limits<int>::min();
    int accel_min_sampled_keys = std::numeric_limits<int>::min();
    int accel_warm_start_kmeans = -1;  // -1 unset, 0/1
    int accel_seed = std::numeric_limits<int>::min();
    int chunk_tokens = -1;
    int host_offload_above_patches = std::numeric_limits<int>::min();
    int retained_outputs = std::numeric_limits<int>::min();
    int num_gpus = 1;  // LoopMap sequence-parallel rank/device count
};

struct aicore_multi_view_recon_ctx {
    std::unique_ptr<multi_view_recon::GGUFModel> model;
    multi_view_recon::Backend backend;
    std::unique_ptr<multi_view_recon::VGGTRuntime> runtime;
    int cur_s = 0, cur_h = 0, cur_w = 0;

    std::string model_path;
    std::string device_request;
    std::string resolved_device;
    int32_t threads = 0;
    int num_gpus = 1;
    std::vector<std::string> sequence_devices;
    std::vector<aicore::runtime::BackendLease> sequence_leases;
    int image_size = 0;       // resolved option snapshot
    int prep_image_size = 0;  // effective preprocessing resolution
    std::string resize_mode = "balanced";
    std::string dump_dir;
    int tracking = 0;
    int query_frame = 0;
    int island_off = 0;
    int out_height = 0;
    int out_width = 0;
    int f32_accuracy_opt = -1;
    int f32_accuracy = 0;
    int max_steps = 32;
    float cutoff = 0.2f;
    int patience = 1;
    std::vector<int> decode_steps;
    int decode_all = 0;
    int memory_efficient = 1;
    int chunk_tokens = 65536;
    int host_offload_above_patches = 0;
    int retained_outputs = 0;
    // Resolved LoopMap schedule (filled at load_opts from the unified
    // resolver).
    int accelerated = 0;
    std::string accelerate_preset = "off";
    std::string accelerate_backend = "off";
    std::string memory_preset = "off";
    float sparse_budget = 0.01f;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    int warm_start_kmeans = 1;
    int accelerate_seed = 31;
    int quantize_weights = 0;
    int32_t selected_loop_pass = -1;
    aicore_multi_view_recon_loop_progress_fn loop_progress_cb = nullptr;
    void* loop_progress_user = nullptr;
    std::string last_error;

    // Context-owned result store of the most recent successful run. The
    // public accessors return borrowed views into these members; they stay
    // valid until the next run call or aicore_multi_view_recon_free.
    bool has_result = false;
    int32_t r_views = 0, r_height = 0, r_width = 0;
    int32_t r_pose_stride = 0;
    // MoGe pixel intrinsics [n*4] (fx, fy, cx, cy), converted from the
    // runtime's normalized 3x3 using the result grid dimensions.
    std::vector<float> r_intrinsics;
    std::string architecture;
    // Per-view RESIZED content size before the centered white pad (the
    // frames path fills the full grid: no pad there).
    std::vector<std::pair<int, int>> r_valid;
    // Preprocessed model-input RGB8 grid (s * h * w * 3) and its size, kept
    // so consumers can reuse the exact resized frames (upstream load_images).
    std::vector<unsigned char> r_processed_rgb;
    int32_t r_processed_h = 0;
    int32_t r_processed_w = 0;
    multi_view_recon::VGGTOutputs out;
    aicore_pipeline_timings pipeline{};
    bool has_pipeline = false;
};

// Opaque loop-state handle declared in aicore/multi_view_recon_capi.h.
struct aicore_multi_view_recon_loop_state {
    multi_view_recon::LoopMapState st;
};

namespace {

constexpr int kRunOutOfMemory = -3;  // see aicore_multi_view_recon_run_images

int32_t default_image_size(const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->model) return 0;
    const multi_view_recon::VGGTMeta& meta = ctx->model->meta;
    if (meta.image_resolution > 0) return meta.image_resolution;
    if (meta.architecture == "dust3r" || meta.architecture == "vggt_omega" ||
        meta.architecture == "pi4")
        return 512;
    return 518;
}

// Ensures a runtime exists for (S, H, W); returns 0, -2 or kRunOutOfMemory.
// The rebuild re-stages the weights, so resolution sweeps pay the staging
// cost per new geometry. The backend lease lock must be held by the caller.
int ensure_runtime(aicore_multi_view_recon_ctx* ctx, int s, int h, int w) {
    if (ctx->runtime && ctx->cur_s == s && ctx->cur_h == h && ctx->cur_w == w) {
        return 0;
    }
    ctx->runtime.reset();
    ctx->cur_s = ctx->cur_h = ctx->cur_w = 0;
    multi_view_recon::RuntimeOptions opts;
    opts.dump_dir = ctx->dump_dir;
    opts.tracking = ctx->tracking != 0 && s >= 2;
    opts.query_frame = ctx->query_frame;
    opts.island_off = ctx->island_off;
    opts.out_height = ctx->out_height;
    opts.out_width = ctx->out_width;
    if (ctx->model->meta.architecture == "loopmap") {
        opts.f32_accuracy = ctx->f32_accuracy != 0;
        opts.max_steps = ctx->max_steps;
        opts.cutoff = ctx->cutoff;
        opts.patience = ctx->patience;
        opts.decode_steps = ctx->decode_steps;
        opts.decode_all = ctx->decode_all != 0;
        opts.memory_efficient = ctx->memory_efficient != 0;
        opts.chunk_tokens = ctx->chunk_tokens;
        opts.host_offload_above_patches = ctx->host_offload_above_patches;
        opts.retained_outputs = ctx->retained_outputs;
        opts.accelerated = ctx->accelerated != 0;
        opts.accelerate_preset = ctx->accelerate_preset;
        opts.sparse_budget = ctx->sparse_budget;
        opts.dense_token_threshold = ctx->dense_token_threshold;
        opts.min_sampled_keys = ctx->min_sampled_keys;
        opts.warm_start_kmeans = ctx->warm_start_kmeans != 0;
        opts.accelerate_seed = ctx->accelerate_seed;
        opts.memory_preset = ctx->memory_preset;
        opts.quantize_weights = ctx->quantize_weights != 0;
        opts.sequence_parallel = ctx->num_gpus;
        opts.sequence_devices = ctx->sequence_devices;
        opts.sequence_threads = ctx->threads;
    }
    ctx->runtime.reset(new multi_view_recon::VGGTRuntime(
            *ctx->model, ctx->backend, s, h, w, opts));
    if (ctx->runtime->valid()) {
        ctx->runtime->set_loop_progress_callback(ctx->loop_progress_cb,
                                                 ctx->loop_progress_user);
    }
    if (!ctx->runtime->valid()) {
        const bool oom = ctx->runtime->out_of_memory();
        ctx->last_error =
                !ctx->runtime->error().empty()
                        ? ctx->runtime->error()
                        : std::string(
                                  "runtime build failed for the requested "
                                  "geometry (see the [MultiViewRecon] log "
                                  "lines)");
        ctx->runtime.reset();
        return oom ? kRunOutOfMemory : -2;
    }
    ctx->cur_s = s;
    ctx->cur_h = h;
    ctx->cur_w = w;
    return 0;
}

#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
// Debug-only preprocessing boundary: the external CLI consumes this exact
// (S, 3, H, W) f32 payload through --bin, isolating graph parity from decode
// and resize parity without extending the public C ABI.
bool dump_preprocessed_frames(aicore_multi_view_recon_ctx* ctx,
                              const std::vector<float>& frames) {
    if (ctx->dump_dir.empty()) return true;
    const std::filesystem::path path =
            std::filesystem::u8path(ctx->dump_dir) / "cpp_frames_f32.bin";
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        ctx->last_error = "cannot open preprocessing dump: " + path.u8string();
        return false;
    }
    file.write(reinterpret_cast<const char*>(frames.data()),
               static_cast<std::streamsize>(frames.size() * sizeof(float)));
    if (!file) {
        ctx->last_error = "cannot write preprocessing dump: " + path.u8string();
        return false;
    }
    return true;
}
#endif

int commit_result(aicore_multi_view_recon_ctx* ctx,
                  multi_view_recon::VGGTOutputs&& out,
                  int s,
                  int h,
                  int w,
                  double preprocess_ms,
                  double t_inf0,
                  double t_entry) {
    const double inference_ms = steady_ms() - t_inf0;
    ctx->out = std::move(out);
    ctx->architecture = ctx->model->meta.architecture;
    ctx->r_views = s;
    ctx->r_height = ctx->out.out_h > 0 ? ctx->out.out_h : h;
    ctx->r_width = ctx->out.out_w > 0 ? ctx->out.out_w : w;
    ctx->r_pose_stride = pose_stride_for(ctx->architecture);
    ctx->r_intrinsics.clear();
    if (ctx->out.pixel_intrinsics.size() == (size_t)s * 4) {
        ctx->r_intrinsics = ctx->out.pixel_intrinsics;
    } else if (ctx->out.intrinsics.size() == (size_t)s * 9) {
        ctx->r_intrinsics.resize((size_t)s * 4);
        for (int v = 0; v < s; ++v) {
            const float* k = &ctx->out.intrinsics[(size_t)v * 9];
            float* d = &ctx->r_intrinsics[(size_t)v * 4];
            d[0] = k[0] * (float)ctx->r_width;
            d[1] = k[4] * (float)ctx->r_height;
            d[2] = k[2] * (float)ctx->r_width;
            d[3] = k[5] * (float)ctx->r_height;
        }
    }
    ctx->selected_loop_pass = -1;
    if (!ctx->out.loop_passes.empty()) {
        int32_t pick = 0;
        for (int32_t i = 0; i < (int32_t)ctx->out.loop_passes.size(); ++i) {
            if (ctx->out.loop_passes[(size_t)i].step ==
                ctx->out.loop_stop_step) {
                pick = i;
                break;
            }
        }
        ctx->selected_loop_pass = pick;
    }
    // Single choke point: keep per-view valid sizes consistent with the
    // result grid (run_images filled the pre-pad sizes; the frames/packed
    // paths have no pad, so the valid rect is the full grid). When the MoGe
    // out-size option changes the result grid, the content rect scales
    // proportionally with it.
    if ((int)ctx->r_valid.size() != s) {
        ctx->r_valid.assign(s, {ctx->r_width, ctx->r_height});
    } else if (ctx->r_height != h || ctx->r_width != w) {
        for (auto& valid : ctx->r_valid) {
            const int vw = (int)std::lround((double)valid.first *
                                            (double)ctx->r_width / (double)w);
            const int vh = (int)std::lround((double)valid.second *
                                            (double)ctx->r_height / (double)h);
            valid.first = std::max(1, std::min(ctx->r_width, vw));
            valid.second = std::max(1, std::min(ctx->r_height, vh));
        }
    }
    ctx->has_result = true;

    const double e2e_ms = steady_ms() - t_entry;
    ctx->pipeline.abi_version = AICORE_PIPELINE_TIMINGS_ABI_VERSION;
    ctx->pipeline.valid_fields = AICORE_TIMING_PREPROCESS |
                                 AICORE_TIMING_INFERENCE |
                                 AICORE_TIMING_POSTPROCESS | AICORE_TIMING_E2E;
    ctx->pipeline.preprocess_ms = preprocess_ms;
    ctx->pipeline.inference_ms = inference_ms;
    ctx->pipeline.postprocess_ms =
            std::max(0.0, e2e_ms - preprocess_ms - inference_ms);
    ctx->pipeline.e2e_ms = e2e_ms;
    ctx->has_pipeline = true;
    ctx->last_error.clear();
    return 0;
}

// Snapshot the preprocessed RGB8 model input so consumers (viewer colors,
// NPZ images) use the exact resized frames instead of resampling the source.
// Preprocessing stores uint8/255 floats, so rounding recovers the resize
// output exactly (upstream load_images pixels).
void store_processed_rgb(aicore_multi_view_recon_ctx* ctx,
                         const std::vector<float>& frames,
                         int s,
                         int h,
                         int w) {
    ctx->r_processed_rgb.clear();
    ctx->r_processed_h = 0;
    ctx->r_processed_w = 0;
    if (s <= 0 || h <= 0 || w <= 0 ||
        frames.size() != (size_t)s * 3 * (size_t)h * (size_t)w) {
        return;
    }
    const size_t plane = (size_t)h * (size_t)w;
    std::vector<unsigned char> rgb((size_t)s * plane * 3);
    for (int v = 0; v < s; ++v) {
        for (int c = 0; c < 3; ++c) {
            const float* src =
                    frames.data() + ((size_t)v * 3 + (size_t)c) * plane;
            for (size_t q = 0; q < plane; ++q) {
                float value = src[q];
                if (!(value > 0.0f)) value = 0.0f;
                if (value > 1.0f) value = 1.0f;
                rgb[((size_t)v * plane + q) * 3 + (size_t)c] =
                        static_cast<unsigned char>(
                                std::lround(double(value) * 255.0));
            }
        }
    }
    ctx->r_processed_rgb.swap(rgb);
    ctx->r_processed_h = h;
    ctx->r_processed_w = w;
}

// Deadlock-free lease lock over the root backend and every extra
// sequence-parallel rank backend (pointer-sorted by the shared helper).
aicore::runtime::BackendLeaseLock lock_context_backend_leases(
        aicore_multi_view_recon_ctx* ctx) {
    std::vector<aicore::runtime::BackendLease> leases;
    leases.reserve(1 + ctx->sequence_leases.size());
    leases.push_back(ctx->backend.lease);
    for (const auto& lease : ctx->sequence_leases) leases.push_back(lease);
    return aicore::runtime::lock_backend_leases(leases);
}

// Runs the model once and snapshots the result. When loop_state is non-null
// the LoopMap loop runs with state capture/continuation.
int run_common(aicore_multi_view_recon_ctx* ctx,
               std::vector<float>& frames,
               int s,
               int h,
               int w,
               double preprocess_ms,
               double t_entry,
               multi_view_recon::LoopMapState* loop_state = nullptr) {
    const std::string& arch = ctx->model->meta.architecture;
    if ((arch == "moge2" || arch == "moge3") && s != 1) {
        ctx->last_error = arch + " is monocular: n_views must be 1 (got " +
                          std::to_string(s) + ")";
        return -1;
    }
    if (aicore_cancel_requested()) {
        ctx->last_error = "cancelled";
        return -2;
    }
    auto lease_lock = lock_context_backend_leases(ctx);
    if (const int rc = ensure_runtime(ctx, s, h, w); rc != 0) {
        return rc;
    }
    multi_view_recon::VGGTOutputs out;
    const double t_inf0 = steady_ms();
    bool ok = false;
    if (loop_state != nullptr) {
        if (!ctx->runtime->supports_loop()) {
            ctx->last_error = arch + " has no refinement-loop state";
            return -1;
        }
        const float* img = frames.empty() ? nullptr : frames.data();
        ok = ctx->runtime->run_loop(img, loop_state, out);
    } else {
        ok = ctx->runtime->run(frames.data(), out);
    }
    if (!ok) {
        if (aicore_cancel_requested()) {
            ctx->last_error = "cancelled";
            return -2;
        }
        ctx->last_error =
                "inference failed (see the [MultiViewRecon] log lines)";
        return -2;
    }
    // A command buffer the driver killed on the LAST graph of the run has no
    // next submission to report it, so this probe is the last place where that
    // failure can still surface before its all-zero tensors become a result.
    if (!ctx->backend.healthy()) {
        ctx->last_error =
                "device submission failed (see the [MultiViewRecon] log lines)";
        return -2;
    }
    const int rc = commit_result(ctx, std::move(out), s, h, w, preprocess_ms,
                                 t_inf0, t_entry);
    if (rc == 0) store_processed_rgb(ctx, frames, s, h, w);
    return rc;
}

// Shared preprocessing for run_images / run_images_state.
int preprocess_views(aicore_multi_view_recon_ctx* ctx,
                     const aicore_image_view* views,
                     int32_t n_views,
                     std::vector<float>& frames,
                     int& h,
                     int& w) {
    const double t0 = steady_ms();
    for (int32_t i = 0; i < n_views; ++i) {
        aicore::img::Image borrowed;
        if (!aicore::img::image_from_view(views[i], borrowed)) {
            ctx->last_error = "run_images: invalid image view " +
                              std::to_string(i) +
                              " (null data, non-positive size, unknown "
                              "format or row stride < width * channels)";
            return -1;
        }
    }
    const int patch = ctx->model->meta.patch_size;
    int image_size = ctx->image_size;
    if (image_size <= 0) image_size = default_image_size(ctx);
    if (image_size <= 0) image_size = 518;
    if (patch > 0 && image_size % patch != 0) {
        // Keep the official invariant: resolution divisible by patch.
        image_size = (image_size / patch) * patch;
        if (image_size < patch) image_size = patch;
    }
    ctx->prep_image_size = image_size;
    if (!multi_view_recon::load_images_official_views(
                views, n_views, image_size, patch, frames, h, w,
                ctx->resize_mode, &ctx->r_valid)) {
        ctx->last_error = "image preprocessing failed";
        return -1;
    }
#ifdef MULTI_VIEW_RECON_ENABLE_DUMP
    if (!dump_preprocessed_frames(ctx, frames)) return -1;
#endif
    (void)t0;
    return 0;
}

}  // namespace

AICORE_CAPI int aicore_multi_view_recon_abi_version(void) { return 8; }

AICORE_CAPI aicore_multi_view_recon_options*
aicore_multi_view_recon_options_new(void) {
    return new (std::nothrow) aicore_multi_view_recon_options();
}

AICORE_CAPI void aicore_multi_view_recon_options_free(
        aicore_multi_view_recon_options* opts) {
    delete opts;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_device(
        aicore_multi_view_recon_options* opts, const char* device) {
    if (opts != nullptr) aicore::capi::set_device(opts->common, device);
}

AICORE_CAPI void aicore_multi_view_recon_options_set_threads(
        aicore_multi_view_recon_options* opts, int n_threads) {
    if (opts != nullptr) aicore::capi::set_threads(opts->common, n_threads);
}

AICORE_CAPI void aicore_multi_view_recon_options_set_image_size(
        aicore_multi_view_recon_options* opts, int image_size) {
    if (opts == nullptr || image_size < 0) return;
    opts->image_size = image_size;  // 0 = model default
}

AICORE_CAPI void aicore_multi_view_recon_options_set_resize_mode(
        aicore_multi_view_recon_options* opts, const char* mode) {
    if (opts == nullptr || mode == nullptr || mode[0] == '\0') return;
    // Stored verbatim and validated by load_opts: silently dropping an
    // unknown mode here made the catalog's "square" default run as
    // "balanced" with no error anywhere.
    opts->resize_mode = mode;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_log_level(
        aicore_multi_view_recon_options* opts, int log_level) {
    if (opts != nullptr) opts->log_level = log_level;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_dump_dir(
        aicore_multi_view_recon_options* opts, const char* dir) {
    if (opts != nullptr) opts->dump_dir = dir != nullptr ? dir : "";
}

AICORE_CAPI void aicore_multi_view_recon_options_set_tracking(
        aicore_multi_view_recon_options* opts, int enable, int query_frame) {
    if (opts == nullptr) return;
    opts->tracking = enable ? 1 : 0;
    opts->query_frame = query_frame > 0 ? query_frame : 0;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_out_size(
        aicore_multi_view_recon_options* opts, int out_height, int out_width) {
    if (opts == nullptr) return;
    if (out_height <= 0 || out_width <= 0) {
        opts->out_height = 0;
        opts->out_width = 0;
        return;
    }
    opts->out_height = out_height;
    opts->out_width = out_width;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_island_off(
        aicore_multi_view_recon_options* opts, int mask) {
    if (opts == nullptr || mask < 0) return;
    opts->island_off = mask;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_f32_accuracy(
        aicore_multi_view_recon_options* opts, int enable) {
    if (opts == nullptr) return;
    opts->f32_accuracy = enable ? 1 : 0;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_max_steps(
        aicore_multi_view_recon_options* opts, int max_steps) {
    if (opts == nullptr || max_steps < 1) return;
    opts->max_steps = max_steps;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_cutoff(
        aicore_multi_view_recon_options* opts, double cutoff) {
    if (opts == nullptr || !std::isfinite(cutoff) || cutoff < 0.0) return;
    opts->cutoff = cutoff;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_patience(
        aicore_multi_view_recon_options* opts, int patience) {
    if (opts == nullptr || patience < 1) return;
    opts->patience = patience;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_decode_steps(
        aicore_multi_view_recon_options* opts, const int* steps, int n) {
    if (opts == nullptr) return;
    opts->decode_steps.clear();
    if (steps == nullptr || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        if (steps[i] >= 1) opts->decode_steps.push_back(steps[i]);
    }
}

AICORE_CAPI void aicore_multi_view_recon_options_set_decode_all(
        aicore_multi_view_recon_options* opts, int enable) {
    if (opts == nullptr) return;
    opts->decode_all = enable ? 1 : 0;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_memory_mode(
        aicore_multi_view_recon_options* opts, int mode) {
    if (opts == nullptr) return;
    switch (mode) {
        case AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_PLAIN:
            opts->memory_preset = "off";
            opts->host_offload_above_patches = std::numeric_limits<int>::min();
            break;
        case AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_EFFICIENT:
            opts->memory_preset = "on";
            opts->host_offload_above_patches = std::numeric_limits<int>::min();
            break;
        case AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_EFFICIENT_OFFLOAD:
            opts->memory_preset = "offload";
            opts->host_offload_above_patches = std::numeric_limits<int>::min();
            break;
        default:
            break;
    }
}

AICORE_CAPI void aicore_multi_view_recon_options_set_memory_efficient(
        aicore_multi_view_recon_options* opts, int enable) {
    if (opts == nullptr) return;
    opts->memory_preset = enable ? "on" : "off";
    opts->host_offload_above_patches = std::numeric_limits<int>::min();
}

AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate(
        aicore_multi_view_recon_options* opts, const char* preset) {
    if (opts == nullptr || preset == nullptr || !*preset) return;
    const std::string p(preset);
    if (p != "auto" && p != "balanced" && p != "sparse" && p != "low_vram" &&
        p != "off")
        return;
    opts->accelerate = p;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate_backend(
        aicore_multi_view_recon_options* opts, const char* backend) {
    if (opts == nullptr || backend == nullptr || !*backend) return;
    const std::string b(backend);
    if (b != "auto" && b != "triton" && b != "pytorch") return;
    opts->accelerate_backend = b;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_memory_preset(
        aicore_multi_view_recon_options* opts, const char* preset) {
    if (opts == nullptr || preset == nullptr || !*preset) return;
    const std::string p(preset);
    if (p != "auto" && p != "on" && p != "offload" && p != "low_vram" &&
        p != "off")
        return;
    opts->memory_preset = p;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_quantize_weights(
        aicore_multi_view_recon_options* opts, int enable) {
    if (opts == nullptr) return;
    opts->quantize_weights = enable ? 1 : 0;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate_budget(
        aicore_multi_view_recon_options* opts, double budget) {
    if (opts == nullptr || !std::isfinite(budget) || budget <= 0.0 ||
        budget > 1.0)
        return;
    opts->accel_budget = budget;
}

AICORE_CAPI void
aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(
        aicore_multi_view_recon_options* opts, int tokens) {
    if (opts == nullptr || tokens < 0) return;
    opts->accel_dense_token_threshold = tokens;
}

AICORE_CAPI void
aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(
        aicore_multi_view_recon_options* opts, int min_keys) {
    if (opts == nullptr || min_keys < 2) return;
    opts->accel_min_sampled_keys = min_keys;
}

AICORE_CAPI void
aicore_multi_view_recon_options_set_accelerate_warm_start_kmeans(
        aicore_multi_view_recon_options* opts, int enable) {
    if (opts == nullptr) return;
    opts->accel_warm_start_kmeans = enable ? 1 : 0;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate_seed(
        aicore_multi_view_recon_options* opts, int seed) {
    if (opts == nullptr) return;
    opts->accel_seed = seed;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_chunk_tokens(
        aicore_multi_view_recon_options* opts, int chunk_tokens) {
    if (opts == nullptr || chunk_tokens <= 0) return;
    opts->chunk_tokens = chunk_tokens;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_host_offload_above_patches(
        aicore_multi_view_recon_options* opts, int patches) {
    if (opts == nullptr || patches < -1) return;
    opts->host_offload_above_patches = patches;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_retained_outputs(
        aicore_multi_view_recon_options* opts, int mode) {
    if (opts == nullptr || mode < -1 || mode > 2) return;
    opts->retained_outputs = mode;
}

AICORE_CAPI void aicore_multi_view_recon_options_set_num_gpus(
        aicore_multi_view_recon_options* opts, int num_gpus) {
    if (opts == nullptr || num_gpus < 1) return;
    opts->num_gpus = num_gpus;
}

AICORE_CAPI aicore_multi_view_recon_ctx* aicore_multi_view_recon_load_opts(
        const char* gguf_path, const aicore_multi_view_recon_options* opts) {
    if (gguf_path == nullptr) return nullptr;
    auto* ctx = new (std::nothrow) aicore_multi_view_recon_ctx();
    if (ctx == nullptr) return nullptr;

    ctx->model_path = gguf_path;
    ctx->device_request = opts != nullptr && !opts->common.device.empty()
                                  ? opts->common.device
                                  : "auto";
    ctx->threads = opts != nullptr ? opts->common.threads : 0;
    ctx->num_gpus = opts != nullptr && opts->num_gpus >= 1 ? opts->num_gpus : 1;
    ctx->image_size = opts != nullptr ? opts->image_size : 0;
    ctx->resize_mode = opts != nullptr && !opts->resize_mode.empty()
                               ? opts->resize_mode
                               : "balanced";
    ctx->dump_dir = opts != nullptr ? opts->dump_dir : "";
    ctx->tracking = opts != nullptr ? opts->tracking : 0;
    ctx->query_frame = opts != nullptr ? opts->query_frame : 0;
    ctx->island_off = opts != nullptr ? opts->island_off : 0;
    ctx->out_height = opts != nullptr ? opts->out_height : 0;
    ctx->out_width = opts != nullptr ? opts->out_width : 0;
    ctx->f32_accuracy_opt = opts != nullptr ? opts->f32_accuracy : -1;
    ctx->max_steps = opts != nullptr ? opts->max_steps : 32;
    ctx->cutoff = opts != nullptr ? (float)opts->cutoff : 0.2f;
    ctx->patience = opts != nullptr ? opts->patience : 1;
    ctx->decode_steps =
            opts != nullptr ? opts->decode_steps : std::vector<int>();
    ctx->decode_all = opts != nullptr ? opts->decode_all : 0;
    multi_view_recon::set_log_level(
            log_level_from_int(opts != nullptr ? opts->log_level : 1));
    if (ctx->resize_mode != "balanced" && ctx->resize_mode != "max_size" &&
        ctx->resize_mode != "max_size_nocrop" && ctx->resize_mode != "square" &&
        ctx->resize_mode != "strict" && ctx->resize_mode != "stretch" &&
        ctx->resize_mode != "crop_resize") {
        ctx->last_error =
                "unknown resize mode '" + ctx->resize_mode +
                "' (balanced|max_size|max_size_nocrop|square|strict|stretch|"
                "crop_resize)";
        return ctx;  // not ready; last_error carries the reason
    }
    // VRAM admission guard (same contract as gkd/yolo: a fatal backend
    // abort under memory pressure at inference time turns into a clean,
    // actionable load error here).
    {
        std::error_code size_ec;
        const auto model_bytes = std::filesystem::file_size(
                std::filesystem::u8path(gguf_path), size_ec);
        size_t admission_bytes = size_ec ? 0 : static_cast<size_t>(model_bytes);
        if (!size_ec && ctx->num_gpus > 1) {
            // An explicit indexed device (or the single shared Metal device)
            // holds one model copy per rank; an auto/unindexed GPU family
            // places each rank on its own device.
            std::string req_name;
            int req_index = 0;
            ggml_common::parse_device(ctx->device_request, req_name, req_index);
            const bool explicit_index =
                    ctx->device_request.find(':') != std::string::npos;
            if (explicit_index || req_name == "metal")
                admission_bytes *= static_cast<size_t>(ctx->num_gpus);
        }
        if (!size_ec &&
            !ggml_common::gpu_admission_check(
                    ctx->device_request, admission_bytes, &ctx->last_error)) {
            return ctx;  // not ready; last_error carries the reason
        }
    }

    ctx->backend = multi_view_recon::init_backend(
            ctx->device_request, ctx->threads, &ctx->last_error);
    if (!ctx->backend.valid()) {
        if (ctx->last_error.empty()) {
            ctx->last_error = "no compute backend available";
        }
        return ctx;
    }
    ctx->threads = ctx->backend.n_threads;
    ctx->resolved_device =
            ctx->backend.name == "CPU" ? std::string("cpu") : ctx->backend.name;
    if (ctx->num_gpus > 1) {
        std::string device_error;
        if (!multi_view_recon::resolve_sequence_parallel_devices(
                    ctx->device_request, ctx->resolved_device, ctx->num_gpus,
                    &ctx->sequence_devices, &device_error)) {
            ctx->last_error = "num_gpus: " + device_error;
            return ctx;
        }
    }

    ctx->model = multi_view_recon::load_gguf(gguf_path);
    if (!ctx->model) {
        ctx->last_error =
                "failed to load GGUF: " + std::string(gguf_path) +
                " (see the [MultiViewRecon] log lines for the reason)";
        return ctx;
    }
    // Early architecture check: create_builder logs the registered keys when
    // the GGUF's general.architecture is unknown.
    auto probe =
            multi_view_recon::create_builder(ctx->model->meta.architecture);
    if (!probe) {
        ctx->last_error =
                "unknown architecture '" + ctx->model->meta.architecture + "'";
        return ctx;
    }
    if (ctx->model->meta.architecture != "loopmap" && ctx->num_gpus > 1) {
        ctx->last_error =
                "num_gpus > 1 requires the loopmap architecture (loaded '" +
                ctx->model->meta.architecture + "')";
        return ctx;
    }
    if (ctx->model->meta.architecture == "loopmap") {
        // Upstream loopmap_ggml C API defaults to the F32-accuracy profile.
        ctx->f32_accuracy =
                ctx->f32_accuracy_opt < 0 ? 1 : ctx->f32_accuracy_opt;
        if (ctx->max_steps < 1 || ctx->patience < 1 ||
            !std::isfinite(ctx->cutoff) || ctx->cutoff < 0.0f) {
            ctx->last_error = "invalid LoopMap stopping rule";
            return ctx;
        }
        if (!ctx->decode_all) {
            for (int s : ctx->decode_steps) {
                if (s < 1 || s > ctx->max_steps) {
                    ctx->last_error = "decode_steps entry " +
                                      std::to_string(s) +
                                      " outside [1, max_steps=" +
                                      std::to_string(ctx->max_steps) + "]";
                    return ctx;
                }
            }
        }
        multi_view_recon::LoopMapScheduleOptions sched;
        if (opts != nullptr) {
            sched.accelerate = opts->accelerate;
            sched.accelerate_backend = opts->accelerate_backend;
            sched.memory_efficient = opts->memory_preset;
            sched.quantize_weights = opts->quantize_weights;
            sched.budget = opts->accel_budget;
            sched.dense_token_threshold = opts->accel_dense_token_threshold;
            sched.min_sampled_keys = opts->accel_min_sampled_keys;
            sched.warm_start_kmeans = opts->accel_warm_start_kmeans;
            sched.seed = opts->accel_seed;
            sched.chunk_tokens = opts->chunk_tokens;
            sched.host_offload_above_patches = opts->host_offload_above_patches;
            sched.retained_outputs = opts->retained_outputs;
        }
        multi_view_recon::LoopMapResolvedSchedule rs;
        std::string sched_error;
        if (!multi_view_recon::resolve_loopmap_schedule(
                    sched,
                    multi_view_recon::loopmap_backend_profile(
                            ctx->backend.name),
                    ctx->num_gpus > 1, rs, &sched_error)) {
            ctx->last_error =
                    "invalid LoopMap schedule options: " + sched_error;
            return ctx;
        }
        ctx->accelerated = rs.accelerated ? 1 : 0;
        ctx->accelerate_preset = rs.accelerate_preset;
        ctx->accelerate_backend = rs.accelerate_backend;
        ctx->memory_preset = rs.memory_preset;
        ctx->sparse_budget = (float)rs.sparse_budget;
        ctx->dense_token_threshold = rs.dense_token_threshold;
        ctx->min_sampled_keys = rs.min_sampled_keys;
        ctx->warm_start_kmeans = rs.warm_start_kmeans ? 1 : 0;
        ctx->accelerate_seed = rs.accelerate_seed;
        ctx->quantize_weights = rs.quantize_weights ? 1 : 0;
        ctx->memory_efficient = rs.memory_efficient ? 1 : 0;
        ctx->chunk_tokens = rs.chunk_tokens;
        ctx->host_offload_above_patches = rs.host_offload_above_patches;
        ctx->retained_outputs = rs.retained_outputs;
        // Keep the per-rank backend leases alive with the context so a later
        // runtime rebuild shares them and the sorted lease lock covers every
        // rank for the whole run.
        for (int r = 1; r < ctx->num_gpus; ++r) {
            std::string lease_error;
            aicore::runtime::BackendLease lease =
                    aicore::runtime::acquire_backend_lease(
                            ctx->sequence_devices[(size_t)r], ctx->threads,
                            &lease_error);
            if (!lease) {
                ctx->last_error =
                        "num_gpus: cannot acquire rank " + std::to_string(r) +
                        " device '" + ctx->sequence_devices[(size_t)r] + "'" +
                        (lease_error.empty() ? "" : ": " + lease_error);
                ctx->sequence_leases.clear();
                return ctx;
            }
            ctx->sequence_leases.push_back(std::move(lease));
        }
    } else {
        ctx->f32_accuracy = 0;
    }
    ctx->last_error.clear();
    return ctx;
}

AICORE_CAPI void aicore_multi_view_recon_free(
        aicore_multi_view_recon_ctx* ctx) {
    delete ctx;
}

AICORE_CAPI int aicore_multi_view_recon_is_ready(
        const aicore_multi_view_recon_ctx* ctx) {
    // A post-load validation failure (LoopMap schedule resolution, stopping
    // rule, decode steps) keeps the loaded model/backend alive for the error
    // report but must not report the context as ready.
    return ctx != nullptr && ctx->model != nullptr && ctx->backend.valid() &&
                           ctx->last_error.empty()
                   ? 1
                   : 0;
}

AICORE_CAPI const char* aicore_multi_view_recon_last_error(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && !ctx->last_error.empty() ? ctx->last_error.c_str()
                                                      : nullptr;
}

AICORE_CAPI void aicore_multi_view_recon_free_buffer(void* p) { std::free(p); }

AICORE_CAPI int aicore_multi_view_recon_load_path_rgb(const char* image_path,
                                                      uint8_t** out_rgb,
                                                      int32_t* out_width,
                                                      int32_t* out_height) {
    if (image_path == nullptr || out_rgb == nullptr || out_width == nullptr ||
        out_height == nullptr) {
        return -1;
    }
    *out_rgb = nullptr;
    *out_width = 0;
    *out_height = 0;
    // Compatibility file-decode path (the typed hot path takes an
    // aicore_image_view; AICore links Qt::Gui for this wrapper only).
    QImage image(QString::fromUtf8(image_path));
    if (image.isNull()) return -1;
    aicore::capi::PackedRgb packed = aicore::capi::qimage_to_packed_rgb(image);
    if (packed.data == nullptr) return -1;
    *out_rgb = packed.data;
    *out_width = packed.width;
    *out_height = packed.height;
    return 0;
}

AICORE_CAPI int aicore_multi_view_recon_run_images(
        aicore_multi_view_recon_ctx* ctx,
        const aicore_image_view* views,
        int32_t n_views) {
    if (ctx == nullptr) return -1;
    ctx->last_error.clear();
    if (!ctx->model || !ctx->backend.valid()) {
        ctx->last_error = "no loaded model";
        return -1;
    }
    if (views == nullptr || n_views <= 0) {
        ctx->last_error = "run_images: invalid arguments";
        return -1;
    }
    const double t0 = steady_ms();
    std::vector<float> frames;
    int h = 0, w = 0;
    if (const int rc = preprocess_views(ctx, views, n_views, frames, h, w);
        rc != 0) {
        return rc;
    }
    const double preprocess_ms = steady_ms() - t0;
    return run_common(ctx, frames, n_views, h, w, preprocess_ms, t0);
}

AICORE_CAPI int aicore_multi_view_recon_run_images_state(
        aicore_multi_view_recon_ctx* ctx,
        const aicore_image_view* views,
        int32_t n_views,
        aicore_multi_view_recon_loop_state** out_state) {
    if (out_state != nullptr) *out_state = nullptr;
    if (ctx == nullptr) return -1;
    ctx->last_error.clear();
    if (!ctx->model || !ctx->backend.valid()) {
        ctx->last_error = "no loaded model";
        return -1;
    }
    if (ctx->model->meta.architecture != "loopmap") {
        ctx->last_error = "run_images_state requires the loopmap architecture";
        return -1;
    }
    if (out_state == nullptr) {
        return aicore_multi_view_recon_run_images(ctx, views, n_views);
    }
    if (views == nullptr || n_views <= 0) {
        ctx->last_error = "run_images_state: invalid arguments";
        return -1;
    }
    const double t0 = steady_ms();
    std::vector<float> frames;
    int h = 0, w = 0;
    if (const int rc = preprocess_views(ctx, views, n_views, frames, h, w);
        rc != 0) {
        return rc;
    }
    const double preprocess_ms = steady_ms() - t0;
    auto* state = new (std::nothrow) aicore_multi_view_recon_loop_state();
    if (state == nullptr) {
        ctx->last_error = "out of memory (loop state)";
        return -1;
    }
    const int rc = run_common(ctx, frames, n_views, h, w, preprocess_ms, t0,
                              &state->st);
    if (rc != 0) {
        delete state;
        return rc;
    }
    *out_state = state;
    return 0;
}

AICORE_CAPI int aicore_multi_view_recon_resume_state(
        aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_loop_state* state) {
    if (ctx == nullptr || state == nullptr) return -1;
    ctx->last_error.clear();
    if (!ctx->model || !ctx->backend.valid()) {
        ctx->last_error = "no loaded model";
        return -1;
    }
    if (ctx->model->meta.architecture != "loopmap") {
        ctx->last_error = "resume_state requires the loopmap architecture";
        return -1;
    }
    const multi_view_recon::LoopMapState& st = state->st;
    if (st.n_views < 1 || st.height < 1 || st.width < 1 || st.steps_done < 1) {
        ctx->last_error = "resume_state: invalid loop state";
        return -1;
    }
    if (aicore_cancel_requested()) {
        ctx->last_error = "cancelled";
        return -2;
    }
    const double t0 = steady_ms();
    auto lease_lock = lock_context_backend_leases(ctx);
    if (const int rc = ensure_runtime(ctx, st.n_views, st.height, st.width);
        rc != 0) {
        return rc;
    }
    multi_view_recon::VGGTOutputs out;
    const double t_inf0 = steady_ms();
    if (!ctx->runtime->run_loop(nullptr, &state->st, out)) {
        if (aicore_cancel_requested()) {
            ctx->last_error = "cancelled";
            return -2;
        }
        ctx->last_error = "resume failed (see the [MultiViewRecon] log lines)";
        return -2;
    }
    if (!ctx->backend.healthy()) {
        ctx->last_error =
                "device submission failed (see the [MultiViewRecon] log lines)";
        return -2;
    }
    ctx->r_processed_rgb.clear();
    ctx->r_processed_h = 0;
    ctx->r_processed_w = 0;
    return commit_result(ctx, std::move(out), st.n_views, st.height, st.width,
                         0.0, t_inf0, t0);
}

AICORE_CAPI void aicore_multi_view_recon_ctx_set_max_steps(
        aicore_multi_view_recon_ctx* ctx, int max_steps) {
    if (ctx == nullptr || max_steps < 1) return;
    ctx->max_steps = max_steps;
    if (ctx->runtime) ctx->runtime->set_loop_max_steps(max_steps);
}

AICORE_CAPI void aicore_multi_view_recon_ctx_set_decode_steps(
        aicore_multi_view_recon_ctx* ctx, const int* steps, int n) {
    if (ctx == nullptr) return;
    ctx->decode_steps.clear();
    if (steps != nullptr && n > 0) {
        for (int i = 0; i < n; ++i) {
            if (steps[i] >= 1) ctx->decode_steps.push_back(steps[i]);
        }
    }
    if (ctx->runtime) ctx->runtime->set_loop_decode_steps(ctx->decode_steps);
}

AICORE_CAPI void aicore_multi_view_recon_ctx_set_decode_all(
        aicore_multi_view_recon_ctx* ctx, int enable) {
    if (ctx == nullptr) return;
    ctx->decode_all = enable ? 1 : 0;
    if (ctx->runtime) ctx->runtime->set_loop_decode_all(ctx->decode_all != 0);
}

AICORE_CAPI void aicore_multi_view_recon_ctx_set_loop_progress_callback(
        aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_loop_progress_fn callback,
        void* user_data) {
    if (ctx == nullptr) return;
    ctx->loop_progress_cb = callback;
    ctx->loop_progress_user = user_data;
    if (ctx->runtime) {
        ctx->runtime->set_loop_progress_callback(callback, user_data);
    }
}

AICORE_CAPI int aicore_multi_view_recon_loop_state_steps_done(
        const aicore_multi_view_recon_loop_state* state) {
    return state != nullptr ? state->st.steps_done : 0;
}

AICORE_CAPI int aicore_multi_view_recon_loop_state_stop_step(
        const aicore_multi_view_recon_loop_state* state) {
    return state != nullptr ? state->st.stop_step : 0;
}

AICORE_CAPI int aicore_multi_view_recon_loop_state_stopped(
        const aicore_multi_view_recon_loop_state* state) {
    return state != nullptr && state->st.stopped ? 1 : 0;
}

AICORE_CAPI int aicore_multi_view_recon_loop_state_save(
        const aicore_multi_view_recon_loop_state* state, const char* path) {
    if (state == nullptr || path == nullptr || path[0] == '\0') return -1;
    return multi_view_recon::save_loopmap_state(state->st, path) ? 0 : -1;
}

AICORE_CAPI aicore_multi_view_recon_loop_state*
aicore_multi_view_recon_loop_state_load(const char* path) {
    if (path == nullptr || path[0] == '\0') return nullptr;
    auto* state = new (std::nothrow) aicore_multi_view_recon_loop_state();
    if (state == nullptr) return nullptr;
    if (!multi_view_recon::load_loopmap_state(path, state->st)) {
        delete state;
        return nullptr;
    }
    return state;
}

AICORE_CAPI void aicore_multi_view_recon_loop_state_free(
        aicore_multi_view_recon_loop_state* state) {
    delete state;
}

AICORE_CAPI int aicore_multi_view_recon_run_frames(
        aicore_multi_view_recon_ctx* ctx,
        const float* frames_f32,
        int32_t n_views,
        int32_t height,
        int32_t width) {
    if (ctx == nullptr) return -1;
    ctx->last_error.clear();
    if (!ctx->model || !ctx->backend.valid()) {
        ctx->last_error = "no loaded model";
        return -1;
    }
    if (frames_f32 == nullptr || n_views <= 0 || height <= 0 || width <= 0) {
        ctx->last_error = "run_frames: invalid arguments";
        return -1;
    }
    const double t0 = steady_ms();
    std::vector<float> frames(
            frames_f32,
            frames_f32 + (size_t)n_views * 3 * (size_t)height * (size_t)width);
    // Frames arrive preprocessed; only the input validation is attributable
    // to the preprocess stage (truthful zero would under-report e2e).
    return run_common(ctx, frames, n_views, height, width, steady_ms() - t0,
                      t0);
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_view_count(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result ? ctx->r_views : 0;
}

AICORE_CAPI int32_t
aicore_multi_view_recon_result_height(const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result ? ctx->r_height : 0;
}

AICORE_CAPI int32_t
aicore_multi_view_recon_result_width(const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result ? ctx->r_width : 0;
}

AICORE_CAPI const char* aicore_multi_view_recon_result_architecture(
        const aicore_multi_view_recon_ctx* ctx) {
    // Header contract: the architecture of the LOADED GGUF ("" when not
    // ready), available before the first run so callers can size inputs.
    return ctx != nullptr && ctx->model ? ctx->model->meta.architecture.c_str()
                                        : "";
}

AICORE_CAPI int aicore_multi_view_recon_result_view_valid_size(
        const aicore_multi_view_recon_ctx* ctx,
        int32_t view,
        int32_t* w,
        int32_t* h) {
    if (ctx == nullptr || !ctx->has_result || w == nullptr || h == nullptr ||
        view < 0 || view >= ctx->r_views) {
        return -1;
    }
    if ((int)ctx->r_valid.size() != ctx->r_views) {
        *w = ctx->r_width;
        *h = ctx->r_height;
        return 0;
    }
    *w = ctx->r_valid[view].first;
    *h = ctx->r_valid[view].second;
    return 0;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_depth(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && !ctx->out.depth.empty()
                   ? ctx->out.depth.data()
                   : nullptr;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_conf(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result) return nullptr;
    // vggt family depth_conf vs pi3/dust3r conf — both surface through the
    // same accessor with the semantics documented in the header.
    if (!ctx->out.depth_conf.empty()) return ctx->out.depth_conf.data();
    if (!ctx->out.conf.empty()) return ctx->out.conf.data();
    return nullptr;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_local_points(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && !ctx->out.local_points.empty()
                   ? ctx->out.local_points.data()
                   : nullptr;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_points(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && !ctx->out.world_points.empty()
                   ? ctx->out.world_points.data()
                   : nullptr;
}

AICORE_CAPI const unsigned char* aicore_multi_view_recon_result_processed_rgb(
        const aicore_multi_view_recon_ctx* ctx,
        int32_t view_index,
        int32_t* out_height,
        int32_t* out_width) {
    if (out_height != nullptr) *out_height = 0;
    if (out_width != nullptr) *out_width = 0;
    if (ctx == nullptr || !ctx->has_result || view_index < 0 ||
        view_index >= ctx->r_views || ctx->r_processed_h <= 0 ||
        ctx->r_processed_w <= 0 ||
        ctx->r_processed_rgb.size() != (size_t)ctx->r_views *
                                               (size_t)ctx->r_processed_h *
                                               (size_t)ctx->r_processed_w * 3) {
        return nullptr;
    }
    if (out_height != nullptr) *out_height = ctx->r_processed_h;
    if (out_width != nullptr) *out_width = ctx->r_processed_w;
    const size_t stride =
            (size_t)ctx->r_processed_h * (size_t)ctx->r_processed_w * 3;
    return ctx->r_processed_rgb.data() + (size_t)view_index * stride;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_mask(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && !ctx->out.mask.empty()
                   ? ctx->out.mask.data()
                   : nullptr;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_scale(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && ctx->out.metric_scale > 0.0f
                   ? &ctx->out.metric_scale
                   : nullptr;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_pose(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result) return nullptr;
    if (ctx->r_pose_stride == 16) {
        return ctx->out.camera_poses.empty() ? nullptr
                                             : ctx->out.camera_poses.data();
    }
    if (ctx->r_pose_stride == 9) {
        return ctx->out.pose_enc.empty() ? nullptr : ctx->out.pose_enc.data();
    }
    return nullptr;
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_pose_stride(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result ? ctx->r_pose_stride : 0;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_text_embedding(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_dim) {
    if (out_dim != nullptr) *out_dim = 0;
    if (ctx == nullptr || !ctx->has_result || ctx->out.text_embedding.empty()) {
        return nullptr;
    }
    if (out_dim != nullptr) {
        *out_dim = (int32_t)ctx->out.text_embedding.size();
    }
    return ctx->out.text_embedding.data();
}

AICORE_CAPI const float* aicore_multi_view_recon_result_intrinsics(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && !ctx->r_intrinsics.empty()
                   ? ctx->r_intrinsics.data()
                   : nullptr;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_normal(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && !ctx->out.normal.empty()
                   ? ctx->out.normal.data()
                   : nullptr;
}

// pi4 tracking outputs: NULL unless the last run produced them.
AICORE_CAPI const float* aicore_multi_view_recon_result_tracks(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result || ctx->out.tracks.empty()) {
        return nullptr;
    }
    return ctx->out.tracks.data();
}

AICORE_CAPI const float* aicore_multi_view_recon_result_visibility(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result || ctx->out.visibility.empty()) {
        return nullptr;
    }
    return ctx->out.visibility.data();
}

AICORE_CAPI const float* aicore_multi_view_recon_result_track_conf(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result || ctx->out.track_conf.empty()) {
        return nullptr;
    }
    return ctx->out.track_conf.data();
}

AICORE_CAPI const float* aicore_multi_view_recon_result_dynamic_mask(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result || ctx->out.dynamic_mask.empty()) {
        return nullptr;
    }
    return ctx->out.dynamic_mask.data();
}

AICORE_CAPI const float* aicore_multi_view_recon_result_tracks_3d(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result || ctx->out.tracks_3d.empty()) {
        return nullptr;
    }
    return ctx->out.tracks_3d.data();
}

AICORE_CAPI const float* aicore_multi_view_recon_result_camera_to_world(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || !ctx->has_result || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap" ||
        ctx->out.camera_poses.empty()) {
        return nullptr;
    }
    return ctx->out.camera_poses.data();
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_stop_step(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result ? ctx->out.loop_stop_step : 0;
}

AICORE_CAPI int32_t
aicore_multi_view_recon_result_stopped(const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result && ctx->out.loop_stopped ? 1 : 0;
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_executed_steps(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result ? ctx->out.loop_executed_steps : 0;
}

AICORE_CAPI const float* aicore_multi_view_recon_result_signals(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_count) {
    if (out_count != nullptr) *out_count = 0;
    if (ctx == nullptr || !ctx->has_result || ctx->out.loop_signals.empty()) {
        return nullptr;
    }
    if (out_count != nullptr) {
        *out_count = (int32_t)ctx->out.loop_signals.size();
    }
    return ctx->out.loop_signals.data();
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_loop_pass_count(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result
                   ? (int32_t)ctx->out.loop_passes.size()
                   : 0;
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_loop_pass_step(
        const aicore_multi_view_recon_ctx* ctx, int32_t index) {
    if (ctx == nullptr || !ctx->has_result || index < 0 ||
        index >= (int32_t)ctx->out.loop_passes.size()) {
        return 0;
    }
    return ctx->out.loop_passes[(size_t)index].step;
}

AICORE_CAPI int aicore_multi_view_recon_result_select_loop_pass(
        aicore_multi_view_recon_ctx* ctx, int32_t index) {
    if (ctx == nullptr || !ctx->has_result || index < 0 ||
        index >= (int32_t)ctx->out.loop_passes.size()) {
        return -1;
    }
    const multi_view_recon::LoopMapPassOutput& p =
            ctx->out.loop_passes[(size_t)index];
    ctx->out.pose_enc = p.pose_enc;
    ctx->out.camera_poses = p.camera_to_world;
    ctx->out.depth = p.depth;
    ctx->out.world_points = p.points;
    ctx->out.pixel_intrinsics = p.intrinsics_px;
    ctx->r_intrinsics = p.intrinsics_px;
    ctx->selected_loop_pass = index;
    return 0;
}

AICORE_CAPI const double* aicore_multi_view_recon_result_loop_pass_ms(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_count) {
    if (out_count != nullptr) *out_count = 0;
    if (ctx == nullptr || !ctx->has_result || ctx->out.loop_pass_ms.empty()) {
        return nullptr;
    }
    if (out_count != nullptr) {
        *out_count = (int32_t)ctx->out.loop_pass_ms.size();
    }
    return ctx->out.loop_pass_ms.data();
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_loop_pass_timing_step(
        const aicore_multi_view_recon_ctx* ctx, int32_t index) {
    if (ctx == nullptr || !ctx->has_result || index < 0 ||
        index >= (int32_t)ctx->out.loop_timing_steps.size()) {
        return 0;
    }
    return ctx->out.loop_timing_steps[(size_t)index];
}

AICORE_CAPI int aicore_multi_view_recon_result_loop_timings(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_loop_timings* out) {
    if (ctx == nullptr || out == nullptr || !ctx->has_result ||
        ctx->model == nullptr || ctx->model->meta.architecture != "loopmap" ||
        out->struct_size < sizeof(*out) ||
        out->abi_version != AICORE_MULTI_VIEW_RECON_LOOP_TIMINGS_ABI_VERSION) {
        return -1;
    }
    auto value = [&](const char* key) {
        const auto it = ctx->out.timing_ms.find(key);
        return it != ctx->out.timing_ms.end() ? it->second : 0.0;
    };
    out->build_graphs_ms = value("build_graphs");
    out->encode_ms = value("encode");
    out->refine_total_ms = value("refine_total");
    out->decode_total_ms = value("decode_total");
    out->inference_total_ms = value("inference_total");
    return 0;
}

AICORE_CAPI uint64_t aicore_multi_view_recon_result_weights_buffer_bytes(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result
                   ? (uint64_t)ctx->out.loop_weights_buffer_bytes
                   : 0;
}

AICORE_CAPI uint64_t aicore_multi_view_recon_result_w8a16_resident_bytes(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result
                   ? (uint64_t)ctx->out.loop_w8a16_resident_bytes
                   : 0;
}

AICORE_CAPI uint64_t aicore_multi_view_recon_result_w8a16_f16_bytes(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result
                   ? (uint64_t)ctx->out.loop_w8a16_f16_bytes
                   : 0;
}

AICORE_CAPI uint64_t aicore_multi_view_recon_result_device_free_bytes(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result
                   ? (uint64_t)ctx->out.loop_device_free_bytes
                   : 0;
}

AICORE_CAPI uint64_t aicore_multi_view_recon_result_device_total_bytes(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->has_result
                   ? (uint64_t)ctx->out.loop_device_total_bytes
                   : 0;
}

AICORE_CAPI int aicore_multi_view_recon_last_pipeline_timings(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_pipeline_timings* out_timings) {
    if (ctx == nullptr || out_timings == nullptr || !ctx->has_pipeline) {
        return -1;
    }
    *out_timings = ctx->pipeline;
    return 0;
}

AICORE_CAPI int aicore_multi_view_recon_last_memory_info(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_memory_info* out_info) {
    if (ctx == nullptr || out_info == nullptr || !ctx->runtime ||
        !ctx->runtime->valid() || !ctx->has_result) {
        return -1;
    }
    const multi_view_recon::MemoryInfo m = ctx->runtime->memory_info();
    *out_info = aicore_multi_view_recon_memory_info{};
    out_info->abi_version = AICORE_MULTI_VIEW_RECON_MEMORY_ABI_VERSION;
    out_info->views = m.n_views;
    out_info->weights_bytes = m.weights_bytes;
    out_info->graph_bytes = m.graph_bytes;
    out_info->tracker_bytes = m.tracker_bytes;
    out_info->scratch_bound_bytes = m.scratch_bound_bytes;
    out_info->device_free_bytes = m.device_free_bytes;
    out_info->device_total_bytes = m.device_total_bytes;
    uint32_t fields = 0;
    if (m.weights_bytes > 0) fields |= AICORE_MVR_MEM_WEIGHTS;
    if (m.graph_bytes > 0) fields |= AICORE_MVR_MEM_GRAPH;
    if (m.tracker_bytes > 0) fields |= AICORE_MVR_MEM_TRACKER;
    if (m.scratch_bound_bytes > 0) fields |= AICORE_MVR_MEM_SCRATCH;
    if (m.device_total_bytes > 0) fields |= AICORE_MVR_MEM_DEVICE;
    out_info->valid_fields = fields;
    return 0;
}

AICORE_CAPI int32_t
aicore_multi_view_recon_context_patch_size(aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr && ctx->model ? ctx->model->meta.patch_size : 0;
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_default_image_size(
        aicore_multi_view_recon_ctx* ctx) {
    return default_image_size(ctx);
}

AICORE_CAPI const char* aicore_multi_view_recon_context_device(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr ? ctx->resolved_device.c_str() : "";
}

AICORE_CAPI int aicore_multi_view_recon_context_threads(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr ? ctx->threads : 0;
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_num_gpus(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return 0;
    return ctx->num_gpus;
}

AICORE_CAPI const char* aicore_multi_view_recon_context_accelerate_preset(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return "";
    return ctx->accelerate_preset.c_str();
}

AICORE_CAPI const char* aicore_multi_view_recon_context_accelerate_backend(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return "";
    return ctx->accelerate_backend.c_str();
}

AICORE_CAPI const char* aicore_multi_view_recon_context_memory_preset(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return "";
    return ctx->memory_preset.c_str();
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_accelerated(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return 0;
    return ctx->accelerated;
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_quantize_weights(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return 0;
    return ctx->quantize_weights;
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_retained_outputs(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return 0;
    return ctx->retained_outputs;
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_chunk_tokens(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return 0;
    return ctx->chunk_tokens;
}

AICORE_CAPI int32_t aicore_multi_view_recon_context_host_offload_above_patches(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr ||
        ctx->model->meta.architecture != "loopmap")
        return 0;
    return ctx->host_offload_above_patches;
}

AICORE_CAPI char* aicore_multi_view_recon_info_json(
        aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr) return nullptr;
    std::ostringstream json;
    json << "{\"architecture\":\""
         << json_escape(ctx->model ? ctx->model->meta.architecture
                                   : std::string())
         << "\"";
    json << ",\"device\":\"" << json_escape(ctx->resolved_device) << "\"";
    json << ",\"threads\":" << ctx->threads;
    json << ",\"num_gpus\":" << ctx->num_gpus;
    json << ",\"sequence_devices\":[";
    for (size_t i = 0; i < ctx->sequence_devices.size(); ++i) {
        if (i > 0) json << ",";
        json << "\"" << json_escape(ctx->sequence_devices[i]) << "\"";
    }
    json << "]";
    json << ",\"patch_size\":"
         << (ctx->model ? ctx->model->meta.patch_size : 0);
    json << ",\"default_image_size\":"
         << aicore_multi_view_recon_context_default_image_size(ctx);
    json << ",\"image_size\":" << ctx->image_size;
    json << ",\"resize_mode\":\"" << json_escape(ctx->resize_mode) << "\"";
    json << ",\"out_height\":" << ctx->out_height;
    json << ",\"out_width\":" << ctx->out_width;
    json << ",\"memory_efficient\":"
         << (ctx->memory_efficient != 0 ? "true" : "false");
    const bool loop_arch =
            ctx->model != nullptr && ctx->model->meta.architecture == "loopmap";
    const std::string memory_mode =
            loop_arch ? (ctx->memory_preset == "off"  ? std::string("plain")
                         : ctx->memory_preset == "on" ? std::string("efficient")
                                                      : ctx->memory_preset)
                      : (ctx->memory_efficient == 0
                                 ? std::string("plain")
                                 : (ctx->host_offload_above_patches >= 0
                                            ? std::string("offload")
                                            : std::string("efficient")));
    json << ",\"memory_mode\":\"" << json_escape(memory_mode) << "\"";
    json << ",\"memory_preset\":\"" << json_escape(ctx->memory_preset) << "\"";
    json << ",\"accelerated\":" << (ctx->accelerated != 0 ? "true" : "false");
    json << ",\"accelerate_preset\":\"" << json_escape(ctx->accelerate_preset)
         << "\"";
    json << ",\"accelerate_backend\":\"" << json_escape(ctx->accelerate_backend)
         << "\"";
    json << ",\"quantize_weights\":"
         << (ctx->quantize_weights != 0 ? "true" : "false");
    json << ",\"sparse_budget\":" << ctx->sparse_budget;
    json << ",\"dense_token_threshold\":" << ctx->dense_token_threshold;
    json << ",\"min_sampled_keys\":" << ctx->min_sampled_keys;
    json << ",\"warm_start_kmeans\":"
         << (ctx->warm_start_kmeans != 0 ? "true" : "false");
    json << ",\"accelerate_seed\":" << ctx->accelerate_seed;
    json << ",\"chunk_tokens\":" << ctx->chunk_tokens;
    json << ",\"host_offload_above_patches\":"
         << ctx->host_offload_above_patches;
    json << ",\"retained_outputs\":" << ctx->retained_outputs;
    json << ",\"model_path\":\"" << json_escape(ctx->model_path) << "\"";
    json << ",\"result\":";
    if (ctx->has_result) {
        json << "{\"views\":" << ctx->r_views;
        json << ",\"height\":" << ctx->r_height;
        json << ",\"width\":" << ctx->r_width;
        json << ",\"pose_stride\":" << ctx->r_pose_stride;
        json << ",\"has_points\":"
             << (ctx->out.world_points.empty() ? "false" : "true");
        json << ",\"has_local_points\":"
             << (ctx->out.local_points.empty() ? "false" : "true");
        json << ",\"has_mask\":" << (ctx->out.mask.empty() ? "false" : "true");
        json << ",\"has_intrinsics\":"
             << (ctx->r_intrinsics.empty() ? "false" : "true");
        json << ",\"has_normal\":"
             << (ctx->out.normal.empty() ? "false" : "true");
        if (ctx->model != nullptr &&
            ctx->model->meta.architecture == "loopmap") {
            json << ",\"stop_step\":" << ctx->out.loop_stop_step;
            json << ",\"stopped\":"
                 << (ctx->out.loop_stopped ? "true" : "false");
            json << ",\"executed_steps\":" << ctx->out.loop_executed_steps;
            json << ",\"loop_passes\":" << ctx->out.loop_passes.size();
            json << ",\"max_steps\":" << ctx->out.loop_max_steps;
            json << ",\"cutoff\":" << ctx->out.loop_cutoff;
            json << ",\"patience\":" << ctx->out.loop_patience;
            json << ",\"weights_buffer_bytes\":"
                 << ctx->out.loop_weights_buffer_bytes;
            json << ",\"w8a16_resident_bytes\":"
                 << ctx->out.loop_w8a16_resident_bytes;
            json << ",\"w8a16_f16_bytes\":" << ctx->out.loop_w8a16_f16_bytes;
            json << ",\"device_free_bytes\":"
                 << ctx->out.loop_device_free_bytes;
            json << ",\"device_total_bytes\":"
                 << ctx->out.loop_device_total_bytes;
        }
        json << ",\"e2e_ms\":" << ctx->pipeline.e2e_ms;
        json << "}";
    } else {
        json << "null";
    }
    json << "}";
    return dup_cstr(json.str());
}

AICORE_CAPI int aicore_multi_view_recon_warmup_backend(const char* device) {
    return aicore_warmup_backend(device);
}

AICORE_CAPI void aicore_multi_view_recon_shutdown(void) {
    aicore_runtime_shutdown();
}

AICORE_CAPI char* aicore_multi_view_recon_model_cache_dir(void) {
    return dup_cstr(aicore::multi_view_recon_model_cache_dir());
}

// ---------------------------------------------------------------------------
// Ground-truth evaluation
// ---------------------------------------------------------------------------

namespace {

void poseEncToC2w(const float* p, float* c2w) {
    // pose_enc = [T(3), quat xyzw(4), fov_h, fov_w]; [R|T] is
    // camera-from-world, so c2w is its rigid inverse.
    const float x = p[3], y = p[4], z = p[5], w = p[6];
    const float n2 = x * x + y * y + z * z + w * w;
    const float s = n2 > 0.0f ? 2.0f / n2 : 0.0f;
    const float xx = x * x * s, yy = y * y * s, zz = z * z * s;
    const float xy = x * y * s, xz = x * z * s, yz = y * z * s;
    const float wx = w * x * s, wy = w * y * s, wz = w * z * s;
    const float R[9] = {1.0f - (yy + zz), xy - wz,          xz + wy,
                        xy + wz,          1.0f - (xx + zz), yz - wx,
                        xz - wy,          yz + wx,          1.0f - (xx + yy)};
    const float T[3] = {p[0], p[1], p[2]};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) c2w[r * 4 + c] = R[c * 3 + r];
        c2w[r * 4 + 3] = -(R[0 * 3 + r] * T[0] + R[1 * 3 + r] * T[1] +
                           R[2 * 3 + r] * T[2]);
    }
    c2w[12] = 0.0f;
    c2w[13] = 0.0f;
    c2w[14] = 0.0f;
    c2w[15] = 1.0f;
}

struct ContextEvalData {
    multi_view_recon::EvalSnapshot snap;
    std::vector<float> c2w;
    std::vector<float> intrinsics;
    std::vector<int32_t> valid_sizes;
};

void fillValidSizes(const aicore_multi_view_recon_ctx* ctx,
                    ContextEvalData* data) {
    if ((int)ctx->r_valid.size() != ctx->r_views) {
        data->valid_sizes.clear();
        data->snap.valid_sizes = nullptr;
        return;
    }
    data->valid_sizes.resize((size_t)ctx->r_views * 2);
    for (int i = 0; i < ctx->r_views; ++i) {
        data->valid_sizes[(size_t)i * 2 + 0] = ctx->r_valid[(size_t)i].first;
        data->valid_sizes[(size_t)i * 2 + 1] = ctx->r_valid[(size_t)i].second;
    }
    data->snap.valid_sizes = data->valid_sizes.data();
}

void fillPrimarySnapshot(const aicore_multi_view_recon_ctx* ctx,
                         ContextEvalData* data) {
    data->snap = multi_view_recon::EvalSnapshot();
    multi_view_recon::EvalSnapshot& s = data->snap;
    s.architecture = ctx->architecture.c_str();
    s.n_views = ctx->r_views;
    s.height = ctx->r_height;
    s.width = ctx->r_width;
    s.depth = ctx->out.depth.empty() ? nullptr : ctx->out.depth.data();
    s.local_points = ctx->out.local_points.empty()
                             ? nullptr
                             : ctx->out.local_points.data();
    s.points = ctx->out.world_points.empty() ? nullptr
                                             : ctx->out.world_points.data();
    s.mask = ctx->out.mask.empty() ? nullptr : ctx->out.mask.data();
    s.normal = ctx->out.normal.empty() ? nullptr : ctx->out.normal.data();
    s.tracks_3d =
            ctx->out.tracks_3d.empty() ? nullptr : ctx->out.tracks_3d.data();
    const float* officialC2w =
            aicore_multi_view_recon_result_camera_to_world(ctx);
    if (officialC2w != nullptr) {
        s.camera_to_world = officialC2w;
    } else if (ctx->r_pose_stride == 16 && !ctx->out.camera_poses.empty()) {
        s.camera_to_world = ctx->out.camera_poses.data();
    } else if (ctx->r_pose_stride == 9 && !ctx->out.pose_enc.empty() &&
               (int)ctx->out.pose_enc.size() == ctx->r_views * 9) {
        data->c2w.resize((size_t)ctx->r_views * 16);
        for (int i = 0; i < ctx->r_views; ++i) {
            poseEncToC2w(&ctx->out.pose_enc[(size_t)i * 9],
                         &data->c2w[(size_t)i * 16]);
        }
        s.camera_to_world = data->c2w.data();
    }
    if (!ctx->r_intrinsics.empty()) {
        s.intrinsics = ctx->r_intrinsics.data();
    } else if (ctx->r_pose_stride == 9 && !ctx->out.pose_enc.empty() &&
               (int)ctx->out.pose_enc.size() == ctx->r_views * 9) {
        data->intrinsics.resize((size_t)ctx->r_views * 4);
        for (int i = 0; i < ctx->r_views; ++i) {
            const float* row = &ctx->out.pose_enc[(size_t)i * 9];
            float* k = &data->intrinsics[(size_t)i * 4];
            const float fov_h = std::max(row[7], 1e-4f);
            const float fov_w = std::max(row[8], 1e-4f);
            k[0] = (ctx->r_width / 2.0f) / std::tan(fov_w / 2.0f);
            k[1] = (ctx->r_height / 2.0f) / std::tan(fov_h / 2.0f);
            k[2] = ctx->r_width / 2.0f;
            k[3] = ctx->r_height / 2.0f;
        }
        s.intrinsics = data->intrinsics.data();
    }
    fillValidSizes(ctx, data);
    s.resize_mode = ctx->resize_mode;
    s.image_size = ctx->prep_image_size > 0
                           ? ctx->prep_image_size
                           : (ctx->image_size > 0 ? ctx->image_size
                                                  : default_image_size(ctx));
    s.patch_size = ctx->model != nullptr ? ctx->model->meta.patch_size : 0;
}

void fillPassSnapshot(const aicore_multi_view_recon_ctx* ctx,
                      int pass_index,
                      ContextEvalData* data) {
    data->snap = multi_view_recon::EvalSnapshot();
    multi_view_recon::EvalSnapshot& s = data->snap;
    const multi_view_recon::LoopMapPassOutput& pass =
            ctx->out.loop_passes[(size_t)pass_index];
    s.architecture = "loopmap";
    s.n_views = ctx->r_views;
    s.height = ctx->r_height;
    s.width = ctx->r_width;
    s.depth = pass.depth.empty() ? nullptr : pass.depth.data();
    s.points = pass.points.empty() ? nullptr : pass.points.data();
    s.camera_to_world = pass.camera_to_world.empty()
                                ? nullptr
                                : pass.camera_to_world.data();
    s.intrinsics =
            pass.intrinsics_px.empty() ? nullptr : pass.intrinsics_px.data();
    fillValidSizes(ctx, data);
    s.resize_mode = ctx->resize_mode;
    s.image_size = ctx->prep_image_size > 0
                           ? ctx->prep_image_size
                           : (ctx->image_size > 0 ? ctx->image_size
                                                  : default_image_size(ctx));
    s.patch_size = ctx->model != nullptr ? ctx->model->meta.patch_size : 0;
}

bool validEvalOptions(const aicore_multi_view_recon_eval_options* options) {
    return options != nullptr && options->struct_size == sizeof(*options) &&
           options->abi_version == AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION &&
           options->gt_path != nullptr && options->gt_path[0] != '\0' &&
           options->n_view_paths >= 0 &&
           (options->n_view_paths == 0 || options->view_paths != nullptr);
}

bool validEvalOutput(const aicore_multi_view_recon_eval_result* out) {
    return out != nullptr && out->struct_size == sizeof(*out) &&
           out->abi_version == AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
}

aicore_multi_view_recon_metric* copyMetrics(
        const std::vector<multi_view_recon::MetricEntry>& src, int32_t* count) {
    *count = (int32_t)src.size();
    if (src.empty()) return nullptr;
    auto* arr = static_cast<aicore_multi_view_recon_metric*>(
            std::malloc(sizeof(aicore_multi_view_recon_metric) * src.size()));
    if (arr == nullptr) return nullptr;
    for (size_t i = 0; i < src.size(); ++i) {
        arr[i].group = src[i].group;
        arr[i].name = src[i].name;
        arr[i].value = src[i].valid ? src[i].value
                                    : std::numeric_limits<double>::quiet_NaN();
        arr[i].valid = src[i].valid ? 1 : 0;
    }
    return arr;
}

void fillEvalResult(const multi_view_recon::EvalOutcome& outcome,
                    aicore_multi_view_recon_eval_result* out) {
    out->metrics = nullptr;
    out->metric_count = 0;
    out->passes = nullptr;
    out->pass_count = 0;
    out->matched_views = outcome.matched_views;
    out->gt_frames = outcome.gt_frames;
    out->gt_scale_factor = outcome.gt_scale_factor;
    out->pred_scale_factor = outcome.pred_scale_factor;
    out->architecture = dup_cstr(outcome.architecture);
    out->protocol = dup_cstr(outcome.protocol);
    out->metrics = copyMetrics(outcome.metrics, &out->metric_count);
    if (!outcome.passes.empty()) {
        out->passes = static_cast<aicore_multi_view_recon_eval_pass*>(
                std::calloc(outcome.passes.size(),
                            sizeof(aicore_multi_view_recon_eval_pass)));
        if (out->passes != nullptr) {
            out->pass_count = (int32_t)outcome.passes.size();
            for (size_t i = 0; i < outcome.passes.size(); ++i) {
                out->passes[i].step = outcome.passes[i].step;
                out->passes[i].is_kstop = outcome.passes[i].is_kstop ? 1 : 0;
                out->passes[i].signal_rmse = outcome.passes[i].signal_rmse;
                out->passes[i].metrics =
                        copyMetrics(outcome.passes[i].metrics,
                                    &out->passes[i].metric_count);
            }
        }
    }
}

void resetEvalResult(aicore_multi_view_recon_eval_result* out) {
    out->metrics = nullptr;
    out->metric_count = 0;
    out->passes = nullptr;
    out->pass_count = 0;
    out->matched_views = 0;
    out->gt_frames = 0;
    out->gt_scale_factor = 1.0;
    out->pred_scale_factor = 1.0;
    out->architecture = nullptr;
    out->protocol = nullptr;
}

}  // namespace

AICORE_CAPI const char* aicore_multi_view_recon_result_resize_mode(
        const aicore_multi_view_recon_ctx* ctx) {
    return ctx != nullptr ? ctx->resize_mode.c_str() : "";
}

AICORE_CAPI int32_t aicore_multi_view_recon_result_image_size(
        const aicore_multi_view_recon_ctx* ctx) {
    if (ctx == nullptr || ctx->model == nullptr) return 0;
    int image_size = ctx->prep_image_size;
    if (image_size <= 0) {
        image_size =
                ctx->image_size > 0 ? ctx->image_size : default_image_size(ctx);
    }
    if (image_size <= 0) image_size = 518;
    const int patch = ctx->model->meta.patch_size;
    if (patch > 0 && image_size % patch != 0) {
        image_size = (image_size / patch) * patch;
        if (image_size < patch) image_size = patch;
    }
    return image_size;
}

AICORE_CAPI void aicore_multi_view_recon_eval_options_init(
        aicore_multi_view_recon_eval_options* options) {
    if (options == nullptr) return;
    std::memset(options, 0, sizeof(*options));
    options->struct_size = sizeof(*options);
    options->abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
}

AICORE_CAPI void aicore_multi_view_recon_eval_result_free(
        aicore_multi_view_recon_eval_result* result) {
    if (result == nullptr) return;
    if (result->passes != nullptr) {
        for (int32_t i = 0; i < result->pass_count; ++i) {
            std::free(result->passes[i].metrics);
        }
        std::free(result->passes);
    }
    std::free(result->metrics);
    std::free(result->architecture);
    std::free(result->protocol);
    result->metrics = nullptr;
    result->metric_count = 0;
    result->passes = nullptr;
    result->pass_count = 0;
    result->matched_views = 0;
    result->gt_frames = 0;
    result->gt_scale_factor = 1.0;
    result->pred_scale_factor = 1.0;
    result->architecture = nullptr;
    result->protocol = nullptr;
}

AICORE_CAPI int aicore_multi_view_recon_evaluate_input_against_gt(
        const aicore_multi_view_recon_eval_input* input,
        const aicore_multi_view_recon_eval_options* options,
        aicore_multi_view_recon_eval_result* out) {
    if (!validEvalOutput(out) || !validEvalOptions(options) ||
        input == nullptr || input->struct_size != sizeof(*input) ||
        input->abi_version != AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION ||
        input->n_views <= 0 || input->height <= 0 || input->width <= 0) {
        return -1;
    }
    resetEvalResult(out);
    multi_view_recon::EvalSnapshot snap;
    snap.architecture =
            input->architecture != nullptr ? input->architecture : "";
    snap.n_views = input->n_views;
    snap.height = input->height;
    snap.width = input->width;
    snap.depth = input->depth;
    snap.local_points = input->local_points;
    snap.points = input->points;
    snap.mask = input->mask;
    snap.normal = input->normal;
    snap.tracks_3d = input->tracks_3d;
    snap.camera_to_world = input->camera_to_world;
    snap.intrinsics = input->intrinsics;
    snap.valid_sizes = input->valid_sizes;
    snap.resize_mode =
            input->resize_mode != nullptr && input->resize_mode[0] != '\0'
                    ? input->resize_mode
                    : "strict";
    snap.image_size = input->image_size;
    snap.patch_size = input->patch_size;
    std::vector<std::string> view_paths;
    view_paths.reserve((size_t)options->n_view_paths);
    for (int32_t i = 0; i < options->n_view_paths; ++i) {
        const char* p = options->view_paths[i];
        view_paths.emplace_back(p != nullptr ? p : "");
    }
    multi_view_recon::EvalOutcome outcome;
    std::string error;
    if (!multi_view_recon::evaluate_against_gt_scene(
                options->gt_path, snap, {}, view_paths, &outcome, &error)) {
        aicore_multi_view_recon_eval_result_free(out);
        return -1;
    }
    fillEvalResult(outcome, out);
    return 0;
}

AICORE_CAPI int aicore_multi_view_recon_evaluate_against_gt(
        const aicore_multi_view_recon_ctx* ctx,
        const aicore_multi_view_recon_eval_options* options,
        aicore_multi_view_recon_eval_result* out) {
    if (ctx == nullptr || !ctx->has_result || !validEvalOutput(out) ||
        !validEvalOptions(options)) {
        return -1;
    }
    resetEvalResult(out);
    ContextEvalData primary;
    fillPrimarySnapshot(ctx, &primary);
    std::vector<ContextEvalData> pass_data;
    std::vector<multi_view_recon::PassInput> pass_inputs;
    if (options->evaluate_loop_passes != 0 && !ctx->out.loop_passes.empty()) {
        pass_data.resize(ctx->out.loop_passes.size());
        pass_inputs.reserve(ctx->out.loop_passes.size());
        for (size_t i = 0; i < ctx->out.loop_passes.size(); ++i) {
            fillPassSnapshot(ctx, (int)i, &pass_data[i]);
            const int step = ctx->out.loop_passes[i].step;
            multi_view_recon::PassInput input;
            input.step = step;
            input.is_kstop = step == ctx->out.loop_stop_step;
            input.signal_rmse = -1.0;
            if (step >= 2) {
                const size_t signal_index = (size_t)(step - 2);
                if (signal_index < ctx->out.loop_signals.size()) {
                    input.signal_rmse =
                            (double)ctx->out.loop_signals[signal_index];
                }
            }
            input.snapshot = pass_data[i].snap;
            pass_inputs.push_back(std::move(input));
        }
    }
    std::vector<std::string> view_paths;
    view_paths.reserve((size_t)options->n_view_paths);
    for (int32_t i = 0; i < options->n_view_paths; ++i) {
        const char* p = options->view_paths[i];
        view_paths.emplace_back(p != nullptr ? p : "");
    }
    multi_view_recon::EvalOutcome outcome;
    std::string error;
    if (!multi_view_recon::evaluate_against_gt_scene(
                options->gt_path, primary.snap, pass_inputs, view_paths,
                &outcome, &error)) {
        aicore_multi_view_recon_eval_result_free(out);
        return -1;
    }
    fillEvalResult(outcome, out);
    return 0;
}
