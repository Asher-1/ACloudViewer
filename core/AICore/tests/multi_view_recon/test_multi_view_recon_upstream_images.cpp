// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Candidate half of the MultiViewRecon upstream "images" parity gate.
//
// The frames probe hands the reference a tensor AICore already built, so the
// resamplers never meet. This probe takes the other half of the contract: both
// programs decode and resample the SAME lossless image files, so the only
// difference left is AICore's Qt decode + separable Catmull-Rom against the
// reference's stb_image + stb_image_resize2 (see the "images" profile of
// compare_multi_view_recon_parity.py). It therefore decodes with the public
// path helper and feeds borrowed aicore_image_view values to
// aicore_multi_view_recon_run_images -- the typed hot path, not the
// compatibility path helper -- so the row measures what production runs.
//
// The resize target is part of the contract: the reference CLI defaults to
// --image-size 512 while AICore defaults to the checkpoint's nominal
// resolution, so the effective (patch-floored) size is reported in
// geometry.json and the runner passes exactly that to vggt-cli. Nothing here
// guesses a shape; result_height/result_width are the model's own answer.
//
// Usage: test_multi_view_recon_upstream_images <model.gguf> <image1> <image2>
//        <backend> <out_dir> [views=2] [iters=1] [warmups=0] [threads=0]
//        [stage_dump_dir] [image_size=0]
// views is fixed at 2: the "images" profile is calibrated on a 2-view pair and
// mirroring (the frames probe's view>=3 trick) is not reproducible on this
// path, because the reference resamples real files. image_size 0 keeps the
// checkpoint's nominal resolution. threads must equal the reference CLI
// --threads; stage_dump_dir only takes effect in
// MULTI_VIEW_RECON_ENABLE_DUMP builds (diagnosis of a failing row).
// JPEG inputs are NOT covered by the profile: stb's JPEG decoder and libjpeg
// disagree by up to +-3 LSB, which the model amplifies past the bounds.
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
                     "[views=2] [iters=1] [warmups=0] [threads=0] "
                     "[stage_dump_dir] [image_size=0]\n",
                     argv[0]);
        return 77;
    }
    const char* gguf = argv[1];
    const char* device = argv[4][0] ? argv[4] : "cpu";
    const std::filesystem::path out_dir = argv[5];
    const int views = argc > 6 ? std::atoi(argv[6]) : 2;
    const int iters = argc > 7 ? std::atoi(argv[7]) : 1;
    const int warmups = argc > 8 ? std::atoi(argv[8]) : 0;
    const int threads = argc > 9 ? std::atoi(argv[9]) : 0;
    const char* stage_dump_dir = argc > 10 ? argv[10] : "";
    const int image_size = argc > 11 ? std::atoi(argv[11]) : 0;
    if (views != 2 || iters < 1 || warmups < 0 || threads < 0 ||
        image_size < 0) {
        std::fprintf(stderr,
                     "invalid views/iters/warmups/threads/image_size "
                     "(this row is a 2-view pair)\n");
        return 1;
    }

    std::vector<Rgb> inputs;
    inputs.push_back(decode(argv[2]));
    inputs.push_back(decode(argv[3]));
    bool decoded = true;
    for (const auto& image : inputs) decoded = decoded && !image.data.empty();
    if (!decoded) {
        std::fprintf(stderr, "failed to decode %s / %s\n", argv[2], argv[3]);
        return 1;
    }

    aicore_multi_view_recon_options* opts =
            aicore_multi_view_recon_options_new();
    aicore_multi_view_recon_options_set_device(opts, device);
    aicore_multi_view_recon_options_set_threads(opts, threads);
    // The reference CLI only knows balanced|max_size, so this row never
    // selects an AICore-only mode; "balanced" is both sides' default.
    aicore_multi_view_recon_options_set_resize_mode(opts, "balanced");
    aicore_multi_view_recon_options_set_image_size(opts, image_size);
    if (stage_dump_dir[0] != '\0') {
        aicore_multi_view_recon_options_set_dump_dir(opts, stage_dump_dir);
    }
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

    // Effective preprocessing target, patch-floored exactly like the reference
    // CLI does, so the runner can hand vggt-cli the same number instead of
    // relying on two different defaults.
    const int patch = aicore_multi_view_recon_context_patch_size(ctx);
    const int nominal = aicore_multi_view_recon_context_default_image_size(ctx);
    if (patch <= 0 || nominal < patch) {
        std::fprintf(stderr, "invalid model geometry patch=%d size=%d\n", patch,
                     nominal);
        aicore_multi_view_recon_free(ctx);
        return 1;
    }
    const int effective_size =
            (image_size > 0 ? image_size : nominal) / patch * patch;

    // Borrowed views: AICore never takes ownership of the decoded bytes, so the
    // Rgb buffers must outlive every run call below.
    std::vector<aicore_image_view> borrowed;
    for (const auto& image : inputs) {
        aicore_image_view view{};
        view.data = image.data.data();
        view.width = image.w;
        view.height = image.h;
        view.row_stride_bytes = (size_t)image.w * 3;
        view.format = AICORE_IMAGE_RGB8;
        borrowed.push_back(view);
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir / "candidate", ec);
    if (ec) {
        std::fprintf(stderr, "cannot create %s\n",
                     (out_dir / "candidate").string().c_str());
        aicore_multi_view_recon_free(ctx);
        return 1;
    }

    uint64_t first_hash = 0;
    int failures = 0;
    for (int iter = -warmups; iter < iters; ++iter) {
        const int rc = aicore_multi_view_recon_run_images(
                ctx, borrowed.data(), (int32_t)borrowed.size());
        if (rc != 0) {
            std::fprintf(stderr, "run_images failed (%d): %s\n", rc,
                         aicore_multi_view_recon_last_error(ctx));
            aicore_multi_view_recon_free(ctx);
            return 1;
        }
        const int32_t H = aicore_multi_view_recon_result_height(ctx);
        const int32_t W = aicore_multi_view_recon_result_width(ctx);
        const uint64_t hash = result_hash(ctx, (size_t)views * H * W);
        if (iter == 0) first_hash = hash;
        if (iter > 0 && hash != first_hash) {
            std::fprintf(stderr, "unstable output hash at iter %d\n", iter);
            failures++;
        }
    }
    const int H = aicore_multi_view_recon_result_height(ctx);
    const int W = aicore_multi_view_recon_result_width(ctx);
    if (aicore_multi_view_recon_result_view_count(ctx) != views || H <= 0 ||
        W <= 0) {
        std::fprintf(stderr, "result geometry mismatch\n");
        failures++;
    }

    // Export under the upstream vggt-cli names (see cpp_ggml src/cli.cpp).
    const size_t plane = (size_t)H * W;
    const size_t n = (size_t)views * plane;
    const int32_t stride = aicore_multi_view_recon_result_pose_stride(ctx);
    int32_t text_dim = 0;
    const float* text =
            aicore_multi_view_recon_result_text_embedding(ctx, &text_dim);
    const struct {
        const char* name;
        const float* data;
        size_t count;
    } exports[] = {
            {"pose.bin", aicore_multi_view_recon_result_pose(ctx),
             (size_t)views * std::max(0, stride)},
            {"depth.bin", aicore_multi_view_recon_result_depth(ctx), n},
            // vggt family exports depth_conf; pi3/mapanything/dust3r conf
            {stride == 9 ? "depth_conf.bin" : "conf.bin",
             aicore_multi_view_recon_result_conf(ctx), n},
            {"local_points.bin",
             aicore_multi_view_recon_result_local_points(ctx), n * 3},
            {"points.bin", aicore_multi_view_recon_result_points(ctx), n * 3},
            {"mask.bin", aicore_multi_view_recon_result_mask(ctx), n},
            {"scale.bin", aicore_multi_view_recon_result_scale(ctx), 1},
            {"text_embedding.bin", text, (size_t)std::max(0, text_dim)},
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
                     "{\"input\":\"images\",\"architecture\":\"%s\","
                     "\"device\":\"%s\",\"S\":%d,\"H\":%d,\"W\":%d,"
                     "\"pose_stride\":%d,\"image_size\":%d,"
                     "\"resize_mode\":\"balanced\"}\n",
                     arch.c_str(), resolved.c_str(), views, H, W, stride,
                     effective_size);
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
                 "multi_view_recon images feed: arch=%s device=%s S=%d %dx%d "
                 "image_size=%d\n",
                 arch.c_str(), resolved.c_str(), views, W, H, effective_size);
    return failures == 0 ? 0 : 1;
}
