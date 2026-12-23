// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Candidate half of the MultiViewRecon upstream "frames" parity gate.
//
// Writes one deterministic f32 (S,3,H,W) feed built from real images, runs it
// through aicore_multi_view_recon_run_frames on the requested backend, and
// exports every public typed output under the upstream vggt-cli file names. The
// reference half (run_multi_view_recon_upstream_parity.py) feeds the SAME bytes
// to the upstream MultiViewRecon CLI
// (https://github.com/Asher-1/MultiViewRecon) through --bin and compares
// bit-for-bit, so the feed content only has to be realistic, not identical to
// any resampler.
//
// Usage: test_multi_view_recon_upstream_frames <model.gguf> <image1> <image2>
//        <backend> <out_dir> [views=3] [iters=1] [warmups=0] [threads=0]
//        [stage_dump_dir] [tracking_query_frame=-1] [island_off=0]
// threads must equal the reference CLI --threads; stage_dump_dir only takes
// effect in MULTI_VIEW_RECON_ENABLE_DUMP builds (diagnosis of a failing row).
// tracking_query_frame >= 0 enables the pi4 dense motion tracking head
// (the reference runs with --tracking --query-frame <n>) and exports
// tracks / visibility / track_conf / dynamic_mask / tracks_3d.
// dust3r is a pair model: views is clamped to 2 there. Monocular MoGe-2/
// MoGe-3 are clamped to 1 view. View 3+ cycles the inputs, mirrored, so every
// view is distinct content.
// island_off is the debug F16 island A/B mask (DUMP builds only; see
// aicore_multi_view_recon_options_set_island_off) for drift attribution.
// out_h/out_w (optional argv 13/14) set the MoGe head-output resize target
// (upstream vggt-cli --out-size H W; 0 keeps the preprocessing grid).
// Missing inputs -> exit 77; backend fallback / any failure -> exit 1.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "aicore/multi_view_recon_capi.h"
#include "tests/common/validation_probe.hpp"

namespace {

struct Rgb {
    std::vector<uint8_t> data;
    int32_t w = 0, h = 0;
};

Rgb decode(const char* path) {
    Rgb img;
    uint8_t* data = nullptr;
    if (aicore_multi_view_recon_load_path_rgb(path, &data, &img.w, &img.h) ==
                0 &&
        data != nullptr) {
        img.data.assign(data, data + (size_t)img.w * img.h * 3);
        aicore_multi_view_recon_free_buffer(data);
    }
    return img;
}

// Directory mode (image1 is a folder): every sorted image file is one view
// (real sampled video frames for the tracking head); image2 and views are
// ignored. Pair mode: two decoded images cycled/mirrored by the caller.
std::vector<Rgb> load_inputs(const char* a, const char* b, bool* folder) {
    std::vector<Rgb> inputs;
    const auto input_path = std::filesystem::u8path(a);
    *folder = std::filesystem::is_directory(input_path);
    if (!*folder) {
        inputs.push_back(decode(a));
        inputs.push_back(decode(b));
        return inputs;
    }
    std::vector<std::filesystem::path> members;
    for (const auto& entry : std::filesystem::directory_iterator(input_path)) {
        if (!entry.is_regular_file()) continue;
        auto ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
            ext == ".webp")
            members.push_back(entry.path());
    }
    std::sort(members.begin(), members.end());
    for (const auto& path : members)
        inputs.push_back(decode(path.u8string().c_str()));
    return inputs;
}

// Half-pixel-centred bilinear resample of one RGB8 image into a CHW f32
// plane set in [0,1]. O(H*W); any deterministic resampler works because the
// reference consumes the written bytes, not this function.
void resample_chw(const Rgb& src, bool mirror, int H, int W, float* dst) {
    const size_t plane = (size_t)H * W;
    for (int y = 0; y < H; ++y) {
        const float fy = std::clamp((y + 0.5f) * src.h / H - 0.5f, 0.0f,
                                    (float)(src.h - 1));
        const int y0 = (int)fy;
        const int y1 = std::min(y0 + 1, src.h - 1);
        const float ay = fy - y0;
        for (int x = 0; x < W; ++x) {
            const int xs = mirror ? W - 1 - x : x;
            const float fx = std::clamp((xs + 0.5f) * src.w / W - 0.5f, 0.0f,
                                        (float)(src.w - 1));
            const int x0 = (int)fx;
            const int x1 = std::min(x0 + 1, src.w - 1);
            const float ax = fx - x0;
            for (int c = 0; c < 3; ++c) {
                auto at = [&](int yy, int xx) {
                    return (float)src.data[((size_t)yy * src.w + xx) * 3 + c];
                };
                const float top = at(y0, x0) * (1 - ax) + at(y0, x1) * ax;
                const float bot = at(y1, x0) * (1 - ax) + at(y1, x1) * ax;
                dst[c * plane + (size_t)y * W + x] =
                        (top * (1 - ay) + bot * ay) / 255.0f;
            }
        }
    }
}

bool write_f32(const std::filesystem::path& path, const float* p, size_t n) {
    FILE* fp = std::fopen(path.string().c_str(), "wb");
    if (fp == nullptr) return false;
    const size_t wrote = std::fwrite(p, sizeof(float), n, fp);
    std::fclose(fp);
    return wrote == n;
}

// Resolved device must be the requested backend family: a silent fallback
// would compare the wrong upstream build and is a failure, not a pass.
bool device_matches(const std::string& want, const std::string& got) {
    std::string w = want, g = got;
    std::transform(w.begin(), w.end(), w.begin(), ::tolower);
    std::transform(g.begin(), g.end(), g.begin(), ::tolower);
    if (w == "auto" || w.empty()) return true;
    // ggml names Metal devices "MTL0", not "Metal0"; accept both spellings
    // of the family so a real Metal run is not misreported as a fallback.
    if (w == "metal") return g.rfind("mtl", 0) == 0 || g.rfind("metal", 0) == 0;
    return g.rfind(w, 0) == 0;
}

uint64_t result_hash(const aicore_multi_view_recon_ctx* ctx, size_t plane) {
    uint64_t hash = 1469598103934665603ULL;
    auto add = [&](const float* p, size_t n) {
        if (p != nullptr) hash = aicore::test::fnv1aAppend(hash, p, n * 4);
    };
    const int32_t views = aicore_multi_view_recon_result_view_count(ctx);
    add(aicore_multi_view_recon_result_depth(ctx), plane);
    add(aicore_multi_view_recon_result_conf(ctx), plane);
    add(aicore_multi_view_recon_result_points(ctx), plane * 3);
    add(aicore_multi_view_recon_result_local_points(ctx), plane * 3);
    add(aicore_multi_view_recon_result_mask(ctx), plane);
    add(aicore_multi_view_recon_result_scale(ctx), 1);
    add(aicore_multi_view_recon_result_intrinsics(ctx), (size_t)views * 4);
    add(aicore_multi_view_recon_result_normal(ctx), plane * 3);
    add(aicore_multi_view_recon_result_pose(ctx),
        (size_t)views * aicore_multi_view_recon_result_pose_stride(ctx));
    int32_t dim = 0;
    const float* text =
            aicore_multi_view_recon_result_text_embedding(ctx, &dim);
    add(text, (size_t)std::max(0, dim));
    return hash;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6 || argv[1][0] == '\0' || argv[2][0] == '\0' ||
        argv[3][0] == '\0' || argv[5][0] == '\0') {
        std::fprintf(stderr,
                     "usage: %s model.gguf image1 image2 backend out_dir "
                     "[views] [iters] [warmups] [threads] [stage_dump_dir]\n",
                     argv[0]);
        return 77;
    }
    const char* gguf = argv[1];
    const char* device = argv[4][0] ? argv[4] : "cpu";
    const std::filesystem::path out_dir = argv[5];
    int views = argc > 6 ? std::atoi(argv[6]) : 3;
    const int iters = argc > 7 ? std::atoi(argv[7]) : 1;
    const int warmups = argc > 8 ? std::atoi(argv[8]) : 0;
    const int threads = argc > 9 ? std::atoi(argv[9]) : 0;
    const char* stage_dump_dir = argc > 10 ? argv[10] : "";
    const int tracking_query = argc > 11 ? std::atoi(argv[11]) : -1;
    const int island_off = argc > 12 ? std::atoi(argv[12]) : 0;
    const int out_h = argc > 13 ? std::atoi(argv[13]) : 0;
    const int out_w = argc > 14 ? std::atoi(argv[14]) : 0;
    if (views < 1 || iters < 1 || warmups < 0 || threads < 0 ||
        tracking_query < -1 || island_off < 0 || out_h < 0 || out_w < 0) {
        std::fprintf(stderr, "invalid views/iters/warmups/threads/tracking\n");
        return 1;
    }
    bool folder = false;
    const std::vector<Rgb> inputs = load_inputs(argv[2], argv[3], &folder);
    bool decoded = inputs.size() >= 2;
    for (const auto& image : inputs) decoded = decoded && !image.data.empty();
    if (!decoded) {
        std::fprintf(stderr, "failed to decode %s / %s\n", argv[2], argv[3]);
        return 1;
    }
    if (folder) views = (int)inputs.size();

    aicore_multi_view_recon_options* opts =
            aicore_multi_view_recon_options_new();
    aicore_multi_view_recon_options_set_device(opts, device);
    aicore_multi_view_recon_options_set_threads(opts, threads);
    if (stage_dump_dir[0] != '\0') {
        aicore_multi_view_recon_options_set_dump_dir(opts, stage_dump_dir);
    }
    if (tracking_query >= 0) {
        aicore_multi_view_recon_options_set_tracking(opts, 1, tracking_query);
    }
    if (island_off > 0) {
        aicore_multi_view_recon_options_set_island_off(opts, island_off);
    }
    if (out_h > 0 && out_w > 0) {
        aicore_multi_view_recon_options_set_out_size(opts, out_h, out_w);
    }
    // Parity feed pins the plain schedule so the frame comparison isolates the
    // F32-accuracy graphs from the auto memory schedule; the shipped production
    // default resolves memory_efficient="auto" (GPU: accelerate=balanced +
    // balanced-auto chunk 65536 + W8A16; CPU: off), which the E2E auto schedule
    // gate covers.
    aicore_multi_view_recon_options_set_memory_mode(
            opts, AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_PLAIN);
    aicore_multi_view_recon_ctx* ctx =
            aicore_multi_view_recon_load_opts(gguf, opts);
    aicore_multi_view_recon_options_free(opts);
    if (ctx == nullptr || aicore_multi_view_recon_is_ready(ctx) != 1) {
        std::fprintf(
                stderr, "load failed: %s\n",
                ctx ? aicore_multi_view_recon_last_error(ctx) : "null ctx");
        aicore_multi_view_recon_free(ctx);
        return 1;
    }
    const std::string resolved = aicore_multi_view_recon_context_device(ctx);
    if (!device_matches(device, resolved)) {
        std::fprintf(stderr, "backend fallback: requested %s, resolved %s\n",
                     device, resolved.c_str());
        aicore_multi_view_recon_free(ctx);
        return 1;
    }
    const std::string arch = aicore_multi_view_recon_result_architecture(ctx);
    if (arch == "dust3r") views = 2;
    if (arch == "moge2" || arch == "moge3") views = 1;
    if (!folder && views < 1) views = 1;

    // Geometry: the checkpoint's nominal long side (patch-floored) and the
    // first input's aspect, patch-rounded -- the shape the images path
    // produces for landscape inputs, without depending on its resampler.
    const int patch = aicore_multi_view_recon_context_patch_size(ctx);
    const int nominal = aicore_multi_view_recon_context_default_image_size(ctx);
    if (patch <= 0 || nominal < patch) {
        std::fprintf(stderr, "invalid model geometry patch=%d size=%d\n", patch,
                     nominal);
        aicore_multi_view_recon_free(ctx);
        return 1;
    }
    const int long_side = nominal / patch * patch;
    const Rgb& ref = inputs[0];
    const double aspect =
            (double)std::min(ref.w, ref.h) / std::max(ref.w, ref.h);
    const int short_side = std::max(
            patch, (int)std::lround(long_side * aspect / patch) * patch);
    const int W = ref.w >= ref.h ? long_side : short_side;
    const int H = ref.w >= ref.h ? short_side : long_side;

    const size_t plane = (size_t)H * W;
    std::vector<float> frames((size_t)views * 3 * plane);
    for (int v = 0; v < views; ++v) {
        resample_chw(inputs[folder ? v : v % 2], /*mirror=*/!folder && v >= 2,
                     H, W, frames.data() + (size_t)v * 3 * plane);
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir / "candidate", ec);
    if (ec ||
        !write_f32(out_dir / "frames.bin", frames.data(), frames.size())) {
        std::fprintf(stderr, "cannot write %s\n",
                     (out_dir / "frames.bin").string().c_str());
        aicore_multi_view_recon_free(ctx);
        return 1;
    }

    uint64_t first_hash = 0;
    int failures = 0;
    int32_t result_h = 0, result_w = 0;
    for (int iter = -warmups; iter < iters; ++iter) {
        if (aicore_multi_view_recon_run_frames(ctx, frames.data(), views, H,
                                               W) != 0) {
            std::fprintf(stderr, "run_frames failed: %s\n",
                         aicore_multi_view_recon_last_error(ctx));
            aicore_multi_view_recon_free(ctx);
            return 1;
        }
        result_h = aicore_multi_view_recon_result_height(ctx);
        result_w = aicore_multi_view_recon_result_width(ctx);
        const size_t out_plane = (size_t)result_h * result_w;
        const uint64_t hash = result_hash(ctx, (size_t)views * out_plane);
        if (tracking_query >= 0 &&
            aicore_multi_view_recon_result_tracks(ctx) == nullptr) {
            std::fprintf(stderr, "tracking requested but no tracks exported\n");
            failures++;
        }
        if (iter == 0) first_hash = hash;
        if (iter > 0 && hash != first_hash) {
            std::fprintf(stderr, "unstable output hash at iter %d\n", iter);
            failures++;
        }
    }
    const bool moge = arch == "moge2" || arch == "moge3";
    const int expected_h = moge && out_h > 0 && out_w > 0 ? out_h : H;
    const int expected_w = moge && out_h > 0 && out_w > 0 ? out_w : W;
    if (aicore_multi_view_recon_result_view_count(ctx) != views ||
        aicore_multi_view_recon_result_height(ctx) != expected_h ||
        aicore_multi_view_recon_result_width(ctx) != expected_w) {
        std::fprintf(stderr, "result geometry mismatch\n");
        failures++;
    }
    const size_t out_plane = (size_t)result_h * result_w;

    // Export under the upstream vggt-cli names (see upstream src/cli.cpp).
    const size_t n = (size_t)views * out_plane;
    const int32_t stride = aicore_multi_view_recon_result_pose_stride(ctx);
    int32_t text_dim = 0;
    const float* text =
            aicore_multi_view_recon_result_text_embedding(ctx, &text_dim);
    int32_t n_signals = 0;
    const float* loop_signals =
            aicore_multi_view_recon_result_signals(ctx, &n_signals);
    const int32_t loop_stop_step =
            aicore_multi_view_recon_result_stop_step(ctx);
    const int32_t loop_stopped = aicore_multi_view_recon_result_stopped(ctx);
    const int32_t loop_executed =
            aicore_multi_view_recon_result_executed_steps(ctx);
    const int32_t loop_pass_count =
            aicore_multi_view_recon_result_loop_pass_count(ctx);
    // MoGe intrinsics are exported in the public C API pixel contract
    // (fx, fy, cx, cy) [S*4]. Upstream vggt-cli writes the normalized 3x3
    // {S, 3, 3}; the parity runner converts the reference to the same pixel
    // layout with the same float32 formula (no lossy pixel->normalized
    // round trip).
    const bool export_c2w = arch == "loopmap";
    const struct {
        const char* name;
        const float* data;
        size_t count;
    } exports[] = {
            {"pose.bin", aicore_multi_view_recon_result_pose(ctx),
             (size_t)views * std::max(0, stride)},
            {"camera_to_world.bin",
             export_c2w ? aicore_multi_view_recon_result_camera_to_world(ctx)
                        : nullptr,
             export_c2w ? (size_t)views * 16 : 0},
            {"depth.bin", aicore_multi_view_recon_result_depth(ctx), n},
            // vggt family exports depth_conf; pi3/mapanything/dust3r conf
            {stride == 9 ? "depth_conf.bin" : "conf.bin",
             aicore_multi_view_recon_result_conf(ctx), n},
            {"local_points.bin",
             aicore_multi_view_recon_result_local_points(ctx), n * 3},
            {"points.bin", aicore_multi_view_recon_result_points(ctx), n * 3},
            {"mask.bin", aicore_multi_view_recon_result_mask(ctx), n},
            {"scale.bin", aicore_multi_view_recon_result_scale(ctx), 1},
            {"intrinsics.bin", aicore_multi_view_recon_result_intrinsics(ctx),
             (size_t)views * 4},
            {"normal.bin", aicore_multi_view_recon_result_normal(ctx), n * 3},
            {"text_embedding.bin", text, (size_t)std::max(0, text_dim)},
            // pi4 tracking head: pixel coords {S,H,W,2}, probabilities
            // {S,H,W}, lifted metric points {S,H,W,3} (NaN padded).
            {"tracks.bin", aicore_multi_view_recon_result_tracks(ctx), n * 2},
            {"visibility.bin", aicore_multi_view_recon_result_visibility(ctx),
             n},
            {"track_conf.bin", aicore_multi_view_recon_result_track_conf(ctx),
             n},
            {"dynamic_mask.bin",
             aicore_multi_view_recon_result_dynamic_mask(ctx), n},
            {"tracks_3d.bin", aicore_multi_view_recon_result_tracks_3d(ctx),
             n * 3},
            {"signals.bin", loop_signals, (size_t)std::max(0, n_signals)},
    };
    for (const auto& e : exports) {
        if (e.data == nullptr || e.count == 0) continue;
        if (!write_f32(out_dir / "candidate" / e.name, e.data, e.count)) {
            std::fprintf(stderr, "cannot write %s\n", e.name);
            failures++;
        }
    }
    FILE* meta = std::fopen((out_dir / "geometry.json").string().c_str(), "w");
    if (meta == nullptr) {
        failures++;
    } else {
        std::fprintf(meta,
                     "{\"architecture\":\"%s\",\"device\":\"%s\",\"S\":%d,"
                     "\"H\":%d,\"W\":%d,\"out_h\":%d,\"out_w\":%d,"
                     "\"pose_stride\":%d,"
                     "\"tracking_query_frame\":%d,"
                     "\"loop_stop_step\":%d,\"loop_stopped\":%d,"
                     "\"loop_executed_steps\":%d,"
                     "\"loop_pass_count\":%d,\"n_signals\":%d}\n",
                     arch.c_str(), resolved.c_str(), views, H, W, result_h,
                     result_w, stride, tracking_query, loop_stop_step,
                     loop_stopped, loop_executed, loop_pass_count, n_signals);
        std::fclose(meta);
    }

    aicore_pipeline_timings timing{};
    const bool has_timing =
            aicore_multi_view_recon_last_pipeline_timings(ctx, &timing) == 0;
    aicore::test::printValidationResult("multi_view_recon", resolved.c_str(),
                                        first_hash,
                                        has_timing ? &timing : nullptr);
    aicore_multi_view_recon_free(ctx);
    aicore_multi_view_recon_shutdown();
    std::fprintf(stderr,
                 "multi_view_recon frames feed: arch=%s device=%s S=%d %dx%d\n",
                 arch.c_str(), resolved.c_str(), views, W, H);
    return failures == 0 ? 0 : 1;
}
