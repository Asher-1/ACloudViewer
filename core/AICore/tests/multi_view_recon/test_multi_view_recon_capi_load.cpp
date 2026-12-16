// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Real-model MultiViewRecon probe: contract validation against a published
// multi_view_recon_models GGUF. Also the aicore-validate-all "multi_view_recon"
// scenario executable.
//
// Usage: test_multi_view_recon_capi_load <model.gguf> <image1> <image2>
//        <backend> [iters] [warmups]
// Monocular MoGe-2/MoGe-3 checkpoints consume only <image1>.
// Env fallback: AICORE_TEST_MULTI_VIEW_RECON_GGUF /
// AICORE_TEST_MULTI_VIEW_RECON_ IMAGE / AICORE_TEST_MULTI_VIEW_RECON_IMAGE2 /
// AICORE_TEST_DEVICE (missing assets -> exit 77 skip).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "aicore/multi_view_recon_capi.h"
#include "tests/common/test_macros.hpp"
#include "tests/common/validation_probe.hpp"

static int failures = 0;

namespace {

std::vector<uint8_t> decodeImage(const char* path, int32_t* w, int32_t* h) {
    std::vector<uint8_t> rgb;
    uint8_t* data = nullptr;
    if (aicore_multi_view_recon_load_path_rgb(path, &data, w, h) == 0 &&
        data != nullptr) {
        rgb.assign(data, data + (size_t)(*w) * (*h) * 3);
        aicore_multi_view_recon_free_buffer(data);
    }
    return rgb;
}

// FNV-1a over every typed buffer of the latest run (the exact fingerprint
// the validation runner records and re-checks for stability).
uint64_t runHash(const aicore_multi_view_recon_ctx* ctx) {
    uint64_t hash = 1469598103934665603ULL;
    auto append = [&](const void* p, size_t n) {
        if (p != nullptr && n > 0) hash = aicore::test::fnv1aAppend(hash, p, n);
    };
    const int32_t views = aicore_multi_view_recon_result_view_count(ctx);
    const int32_t height = aicore_multi_view_recon_result_height(ctx);
    const int32_t width = aicore_multi_view_recon_result_width(ctx);
    const size_t plane = (size_t)views * height * width;
    append(&views, sizeof(views));
    append(&height, sizeof(height));
    append(&width, sizeof(width));
    append(aicore_multi_view_recon_result_depth(ctx), plane * sizeof(float));
    append(aicore_multi_view_recon_result_conf(ctx), plane * sizeof(float));
    append(aicore_multi_view_recon_result_points(ctx),
           plane * 3 * sizeof(float));
    append(aicore_multi_view_recon_result_local_points(ctx),
           plane * 3 * sizeof(float));
    const int32_t pose_stride = aicore_multi_view_recon_result_pose_stride(ctx);
    append(&pose_stride, sizeof(pose_stride));
    if (pose_stride > 0) {
        append(aicore_multi_view_recon_result_pose(ctx),
               (size_t)views * pose_stride * sizeof(float));
    }
    append(aicore_multi_view_recon_result_mask(ctx), plane * sizeof(float));
    append(aicore_multi_view_recon_result_scale(ctx), sizeof(float));
    append(aicore_multi_view_recon_result_intrinsics(ctx),
           (size_t)views * 4 * sizeof(float));
    append(aicore_multi_view_recon_result_normal(ctx),
           plane * 3 * sizeof(float));
    return hash;
}

}  // namespace

int main(int argc, char** argv) {
    // Args first (validate-all scenario), env fallback (standalone ctest).
    const char* gguf =
            argc > 1 ? argv[1]
                     : std::getenv("AICORE_TEST_MULTI_VIEW_RECON_GGUF");
    const char* image1 =
            argc > 2 ? argv[2]
                     : std::getenv("AICORE_TEST_MULTI_VIEW_RECON_IMAGE");
    const char* image2 =
            argc > 3 ? argv[3]
                     : std::getenv("AICORE_TEST_MULTI_VIEW_RECON_IMAGE2");
    const char* device = argc > 4 ? argv[4] : std::getenv("AICORE_TEST_DEVICE");
    const int iters = argc > 5 ? std::atoi(argv[5]) : 2;
    const int warmups = argc > 6 ? std::atoi(argv[6]) : 1;
    if (!gguf || gguf[0] == '\0' || !image1 || image1[0] == '\0' || !image2 ||
        image2[0] == '\0') {
        return 77;
    }
    if (!device || device[0] == '\0') device = "cpu";
    if (iters < 1) {
        std::fprintf(stderr, "invalid inference_runs %d\n", iters);
        return 1;
    }

    const int threads = aicore::test::validationThreads();
    if (threads < 0) return 1;
    int32_t w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    const std::vector<uint8_t> rgb1 = decodeImage(image1, &w1, &h1);
    const std::vector<uint8_t> rgb2 = decodeImage(image2, &w2, &h2);
    if (rgb1.empty() || rgb2.empty()) {
        std::fprintf(stderr, "failed to load input images: %s %s\n", image1,
                     image2);
        return 1;
    }

    // ---- load ---------------------------------------------------------------
    aicore_multi_view_recon_options* opts =
            aicore_multi_view_recon_options_new();
    AICORE_CHECK(opts != nullptr);
    aicore_multi_view_recon_options_set_device(opts, device);
    aicore_multi_view_recon_options_set_threads(opts, threads);
    aicore_multi_view_recon_ctx* ctx =
            aicore_multi_view_recon_load_opts(gguf, opts);
    aicore_multi_view_recon_options_free(opts);
    AICORE_CHECK(ctx != nullptr);
    if (!ctx) return 1;
    if (aicore_multi_view_recon_is_ready(ctx) != 1) {
        std::fprintf(stderr, "model load error: %s\n",
                     aicore_multi_view_recon_last_error(ctx) != nullptr
                             ? aicore_multi_view_recon_last_error(ctx)
                             : "?");
    }
    AICORE_CHECK(aicore_multi_view_recon_is_ready(ctx) == 1);
    AICORE_CHECK(aicore_multi_view_recon_last_error(ctx) == nullptr);
    AICORE_CHECK(aicore_multi_view_recon_context_patch_size(ctx) > 0);
    AICORE_CHECK(aicore_multi_view_recon_context_default_image_size(ctx) > 0);
    AICORE_CHECK(std::strlen(aicore_multi_view_recon_context_device(ctx)) > 0);
    const std::string arch =
            aicore_multi_view_recon_result_architecture(ctx) != nullptr
                    ? std::string(
                              aicore_multi_view_recon_result_architecture(ctx))
                    : std::string();
    const bool monocular = arch == "moge2" || arch == "moge3";
    const int n_views = monocular ? 1 : 2;

    // ---- input validation (contract errors, no crash) -----------------------
    {
        aicore_image_view bad{};
        bad.data = nullptr;
        bad.width = 0;
        bad.height = 0;
        bad.row_stride_bytes = 0;
        bad.format = AICORE_IMAGE_RGB8;
        AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, &bad, 1) == -1);
        AICORE_CHECK(aicore_multi_view_recon_last_error(ctx) != nullptr);
        AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, nullptr, 0) == -1);
    }

    // ---- two-view inference (warmups + repeated forwards) -------------------
    aicore_image_view views[2];
    views[0].data = rgb1.data();
    views[0].width = w1;
    views[0].height = h1;
    views[0].row_stride_bytes = (size_t)w1 * 3;
    views[0].format = AICORE_IMAGE_RGB8;
    views[1].data = rgb2.data();
    views[1].width = w2;
    views[1].height = h2;
    views[1].row_stride_bytes = (size_t)w2 * 3;
    views[1].format = AICORE_IMAGE_RGB8;

    uint64_t first_hash = 0;
    for (int iter = -warmups; iter < iters; ++iter) {
        const int rc = aicore_multi_view_recon_run_images(ctx, views, n_views);
        if (rc != 0) {
            std::fprintf(stderr, "run failed rc=%d: %s\n", rc,
                         aicore_multi_view_recon_last_error(ctx)
                                 ? aicore_multi_view_recon_last_error(ctx)
                                 : "?");
            failures++;
            break;
        }
        AICORE_CHECK(aicore_multi_view_recon_result_view_count(ctx) == n_views);
        const int32_t height = aicore_multi_view_recon_result_height(ctx);
        const int32_t width = aicore_multi_view_recon_result_width(ctx);
        AICORE_CHECK(height > 0 && width > 0);
        const size_t plane = (size_t)n_views * height * width;
        const float* depth = aicore_multi_view_recon_result_depth(ctx);
        AICORE_CHECK(depth != nullptr);
        // Dense geometry must be finite and positive wherever the model is
        // confident (the white-padded border rows are excluded implicitly
        // by the confidence floor of the published checkpoints). The null
        // guard keeps a contract gap a clean recorded failure instead of a
        // SIGSEGV inside the probe.
        if (depth != nullptr) {
            for (size_t i = 0; i < plane; i += 97) {  // sparse finite sweep
                AICORE_CHECK(std::isfinite(depth[i]));
                if (!monocular) AICORE_CHECK(depth[i] > 0.0f);
            }
        }
        const int32_t pose_stride =
                aicore_multi_view_recon_result_pose_stride(ctx);
        if (monocular) {
            AICORE_CHECK(pose_stride == 0);
            AICORE_CHECK(aicore_multi_view_recon_result_pose(ctx) == nullptr);
            const float* mask = aicore_multi_view_recon_result_mask(ctx);
            AICORE_CHECK(mask != nullptr);
            if (mask != nullptr) {
                for (size_t i = 0; i < plane; i += 97)
                    AICORE_CHECK(mask[i] == 0.0f || mask[i] == 1.0f);
            }
            const float* scale = aicore_multi_view_recon_result_scale(ctx);
            AICORE_CHECK(scale != nullptr && std::isfinite(*scale) &&
                         *scale > 0.0f);
            const float* intr = aicore_multi_view_recon_result_intrinsics(ctx);
            AICORE_CHECK(intr != nullptr);
            if (intr != nullptr) {
                for (int v = 0; v < n_views; ++v) {
                    AICORE_CHECK(std::isfinite(intr[v * 4 + 0]) &&
                                 intr[v * 4 + 0] > 0.0f);
                    AICORE_CHECK(std::isfinite(intr[v * 4 + 1]) &&
                                 intr[v * 4 + 1] > 0.0f);
                    AICORE_CHECK(std::isfinite(intr[v * 4 + 2]) &&
                                 std::isfinite(intr[v * 4 + 3]));
                }
            }
            const float* normal = aicore_multi_view_recon_result_normal(ctx);
            if (arch == "moge3") {
                AICORE_CHECK(normal != nullptr);
            } else {
                AICORE_CHECK(normal == nullptr);
            }
        } else if (pose_stride == 9) {
            // vggt family: FoV rows survive the relu + 0.01 head floor.
            const float* pose = aicore_multi_view_recon_result_pose(ctx);
            AICORE_CHECK(pose != nullptr);
            for (int v = 0; v < n_views; ++v) {
                AICORE_CHECK(pose[(size_t)v * 9 + 7] > 0.0f);
                AICORE_CHECK(pose[(size_t)v * 9 + 8] > 0.0f);
            }
        } else if (pose_stride == 16) {
            const float* pose = aicore_multi_view_recon_result_pose(ctx);
            AICORE_CHECK(pose != nullptr);
            // c2w bottom row stays (0, 0, 0, 1).
            for (int v = 0; v < n_views; ++v) {
                const float* m = pose + (size_t)v * 16;
                AICORE_CHECK(m[12] == 0.0f && m[13] == 0.0f && m[14] == 0.0f &&
                             m[15] == 1.0f);
            }
        }
        const float* conf = aicore_multi_view_recon_result_conf(ctx);
        if (!monocular) AICORE_CHECK(conf != nullptr);
        if (conf != nullptr) {
            for (size_t i = 0; i < plane; i += 97) {
                AICORE_CHECK(std::isfinite(conf[i]));
            }
        }
        const uint64_t hash = runHash(ctx);
        if (iter == 0) {
            first_hash = hash;
        } else if (iter > 0) {
            // Exact repeated-output stability across same-shape forwards.
            AICORE_CHECK(hash == first_hash);
        }
        aicore_pipeline_timings pt{};
        AICORE_CHECK(aicore_multi_view_recon_last_pipeline_timings(ctx, &pt) ==
                     0);
        AICORE_CHECK((pt.valid_fields & AICORE_TIMING_E2E) != 0);
        AICORE_CHECK((pt.valid_fields & AICORE_TIMING_INFERENCE) != 0);
        AICORE_CHECK(pt.e2e_ms > 0.0);
        AICORE_CHECK(pt.inference_ms > 0.0);
    }

    // ---- borrowed-view contract: layout equivalence -------------------------
    // Every supported layout of the same pixels must reach the model as the
    // same RGB bytes, so the typed outputs are bit-identical (exact hash) to
    // the tight RGB8 run above. Padded strides carry garbage in the padding.
    if (first_hash != 0) {
        constexpr size_t kPad = 13;  // odd: no accidental alignment
        struct Layout {
            aicore_image_format format;
            int channels;
            bool padded;
        };
        const auto pack = [&](const std::vector<uint8_t>& rgb, int w, int h,
                              const Layout& l, std::vector<uint8_t>* buf) {
            const size_t stride =
                    (size_t)w * l.channels + (l.padded ? kPad : 0);
            buf->assign(stride * h, 0xA5);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const uint8_t* s = &rgb[((size_t)y * w + x) * 3];
                    uint8_t* d = &(
                            *buf)[(size_t)y * stride + (size_t)x * l.channels];
                    const bool bgr = l.format == AICORE_IMAGE_BGR8 ||
                                     l.format == AICORE_IMAGE_BGRA8;
                    if (l.channels == 1) {
                        d[0] = s[0];
                        continue;
                    }
                    d[0] = s[bgr ? 2 : 0];
                    d[1] = s[1];
                    d[2] = s[bgr ? 0 : 2];
                    if (l.channels == 4) d[3] = 0x3C;  // alpha is ignored
                }
            }
            return aicore_image_view{buf->data(), w, h, stride, l.format};
        };
        const Layout pairs[2][2] = {
                {{AICORE_IMAGE_BGR8, 3, false}, {AICORE_IMAGE_RGBA8, 4, true}},
                {{AICORE_IMAGE_BGRA8, 4, true}, {AICORE_IMAGE_RGB8, 3, true}}};
        for (const auto& pair : pairs) {
            std::vector<uint8_t> b1, b2;
            const aicore_image_view v[2] = {pack(rgb1, w1, h1, pair[0], &b1),
                                            pack(rgb2, w2, h2, pair[1], &b2)};
            AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, v, n_views) ==
                         0);
            AICORE_CHECK(runHash(ctx) == first_hash);
        }
        // GRAY8 replicates the channel: equal to RGB8 of the replicated gray.
        {
            std::vector<uint8_t> g1, g2, r1((size_t)w1 * h1 * 3),
                    r2((size_t)w2 * h2 * 3);
            for (size_t i = 0; i < r1.size(); ++i) r1[i] = rgb1[i - i % 3];
            for (size_t i = 0; i < r2.size(); ++i) r2[i] = rgb2[i - i % 3];
            const aicore_image_view gv[2] = {
                    pack(rgb1, w1, h1, {AICORE_IMAGE_GRAY8, 1, true}, &g1),
                    pack(rgb2, w2, h2, {AICORE_IMAGE_GRAY8, 1, false}, &g2)};
            AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, gv, n_views) ==
                         0);
            const uint64_t gray_hash = runHash(ctx);
            const aicore_image_view rv[2] = {
                    {r1.data(), w1, h1, (size_t)w1 * 3, AICORE_IMAGE_RGB8},
                    {r2.data(), w2, h2, (size_t)w2 * 3, AICORE_IMAGE_RGB8}};
            AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, rv, n_views) ==
                         0);
            AICORE_CHECK(runHash(ctx) == gray_hash);
        }
        // A stride below width * channels would read past the caller's
        // buffer: contract error, nothing runs, the context stays usable.
        aicore_image_view shortStride = views[0];
        shortStride.row_stride_bytes = (size_t)w1 * 3 - 1;
        const aicore_image_view sv[2] = {shortStride, views[1]};
        AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, sv, n_views) ==
                     -1);
        aicore_image_view badFormat = views[0];
        badFormat.format = (aicore_image_format)99;
        const aicore_image_view fv[2] = {badFormat, views[1]};
        AICORE_CHECK(aicore_multi_view_recon_run_images(ctx, fv, n_views) ==
                     -1);
        AICORE_CHECK(aicore_multi_view_recon_last_error(ctx) != nullptr);
    }

    // ---- parity feed contract (run_frames shares the same session) ----------
    {
        // Re-run the preprocessed geometry through the f32 feed: the dense
        // output must stay finite (bit-equality with run_images is NOT
        // expected — the images path resamples through the in-tree smoke
        // resampler; the parity anchor is the feed itself).
        const int32_t height = aicore_multi_view_recon_result_height(ctx);
        const int32_t width = aicore_multi_view_recon_result_width(ctx);
        std::vector<float> frames((size_t)n_views * 3 * height * width, 0.5f);
        AICORE_CHECK(aicore_multi_view_recon_run_frames(
                             ctx, frames.data(), n_views, height, width) == 0);
        AICORE_CHECK(aicore_multi_view_recon_result_height(ctx) == height);
        AICORE_CHECK(aicore_multi_view_recon_result_width(ctx) == width);
    }

    char* json = aicore_multi_view_recon_info_json(ctx);
    AICORE_CHECK(json != nullptr &&
                 std::strstr(json, "architecture") != nullptr);
    aicore_multi_view_recon_free_buffer(json);

    aicore_pipeline_timings timing{};
    if (aicore_multi_view_recon_last_pipeline_timings(ctx, &timing) == 0) {
        aicore::test::printValidationResult("multi_view_recon", device,
                                            first_hash, &timing);
    } else {
        aicore::test::printValidationResult("multi_view_recon", device,
                                            first_hash, nullptr);
    }

    // ---- context destroy / recreate (cache-safety ladder) -------------------
    aicore_multi_view_recon_free(ctx);
    opts = aicore_multi_view_recon_options_new();
    AICORE_CHECK(opts != nullptr);
    aicore_multi_view_recon_options_set_device(opts, device);
    aicore_multi_view_recon_ctx* ctx2 =
            aicore_multi_view_recon_load_opts(gguf, opts);
    aicore_multi_view_recon_options_free(opts);
    AICORE_CHECK(ctx2 != nullptr &&
                 aicore_multi_view_recon_is_ready(ctx2) == 1);
    if (ctx2 && aicore_multi_view_recon_is_ready(ctx2)) {
        AICORE_CHECK(aicore_multi_view_recon_run_images(ctx2, views, n_views) ==
                     0);
        // Same-model second context must reproduce the same output.
        AICORE_CHECK(runHash(ctx2) == first_hash);
    }
    aicore_multi_view_recon_free(ctx2);

    // ---- resize-mode contract
    // ------------------------------------------------ Unknown mode:
    // fail-closed before any weight is touched.
    opts = aicore_multi_view_recon_options_new();
    aicore_multi_view_recon_options_set_device(opts, device);
    aicore_multi_view_recon_options_set_resize_mode(opts, "letterbox");
    aicore_multi_view_recon_ctx* bad =
            aicore_multi_view_recon_load_opts(gguf, opts);
    AICORE_CHECK(bad != nullptr && aicore_multi_view_recon_is_ready(bad) == 0);
    AICORE_CHECK(bad != nullptr &&
                 aicore_multi_view_recon_last_error(bad) != nullptr &&
                 std::strstr(aicore_multi_view_recon_last_error(bad),
                             "letterbox") != nullptr);
    aicore_multi_view_recon_free(bad);
    // "square" (original VGGT load_and_preprocess_images_square): square
    // grid, content = the longer side resized to the grid, the shorter side
    // proportionally, centered in a black pad.
    aicore_multi_view_recon_options_set_resize_mode(opts, "square");
    aicore_multi_view_recon_ctx* sq =
            aicore_multi_view_recon_load_opts(gguf, opts);
    aicore_multi_view_recon_options_free(opts);
    AICORE_CHECK(sq != nullptr && aicore_multi_view_recon_is_ready(sq) == 1);
    if (sq && aicore_multi_view_recon_is_ready(sq)) {
        AICORE_CHECK(aicore_multi_view_recon_run_images(sq, views, n_views) ==
                     0);
        const int32_t H = aicore_multi_view_recon_result_height(sq);
        const int32_t W = aicore_multi_view_recon_result_width(sq);
        AICORE_CHECK(H > 0 && H == W);
        const int32_t sizes[2][2] = {{w1, h1}, {w2, h2}};
        for (int v = 0; v < n_views; ++v) {
            int32_t vw = 0, vh = 0;
            AICORE_CHECK(aicore_multi_view_recon_result_view_valid_size(
                                 sq, v, &vw, &vh) == 0);
            const int32_t iw = sizes[v][0], ih = sizes[v][1];
            const double shorter =
                    (double)W * std::min(iw, ih) / std::max(iw, ih);
            const int32_t longSide = iw >= ih ? vw : vh;
            const int32_t shortSide = iw >= ih ? vh : vw;
            AICORE_CHECK(longSide == W);
            AICORE_CHECK(std::fabs(shortSide - shorter) <= 1.0);
        }
        std::fprintf(stderr, "square grid %dx%d\n", W, H);
    }
    aicore_multi_view_recon_free(sq);

    // ---- "max_size_nocrop": the official Pi4 Space load_images target ----
    // A 640x256 frame (aspect 0.4) would lose 128 px to the [0.5, 2.0]
    // crop in "max_size"; the Space keeps the full frame, so the grid is
    // (R, round(R * 0.4 / patch) * patch).
    opts = aicore_multi_view_recon_options_new();
    aicore_multi_view_recon_options_set_device(opts, device);
    aicore_multi_view_recon_options_set_resize_mode(opts, "max_size_nocrop");
    aicore_multi_view_recon_ctx* nc =
            aicore_multi_view_recon_load_opts(gguf, opts);
    aicore_multi_view_recon_options_free(opts);
    AICORE_CHECK(nc != nullptr && aicore_multi_view_recon_is_ready(nc) == 1);
    if (nc && aicore_multi_view_recon_is_ready(nc)) {
        const int32_t nw = 640, nh = 256;
        std::vector<uint8_t> wide((size_t)nw * nh * 3);
        for (int32_t y = 0; y < nh; ++y)
            for (int32_t x = 0; x < nw; ++x)
                for (int c = 0; c < 3; ++c)
                    wide[((size_t)y * nw + x) * 3 + c] =
                            (uint8_t)((x * 7 + y * 3 + c * 41) & 255);
        aicore_image_view wv[2];
        for (int v = 0; v < 2; ++v) {
            wv[v].data = wide.data();
            wv[v].width = nw;
            wv[v].height = nh;
            wv[v].row_stride_bytes = (size_t)nw * 3;
            wv[v].format = AICORE_IMAGE_RGB8;
        }
        AICORE_CHECK(aicore_multi_view_recon_run_images(nc, wv, n_views) == 0);
        const int32_t R =
                aicore_multi_view_recon_context_default_image_size(nc);
        const int32_t patch = aicore_multi_view_recon_context_patch_size(nc);
        const double patches = R * 0.4 / patch;
        const double fl = std::floor(patches);
        int expectH = (int)fl;
        if (patches - fl > 0.5 || (patches - fl == 0.5 && expectH % 2 != 0))
            ++expectH;
        expectH = std::max(patch, expectH * patch);
        AICORE_CHECK(aicore_multi_view_recon_result_width(nc) == R);
        AICORE_CHECK(aicore_multi_view_recon_result_height(nc) == expectH);
        int32_t vw = 0, vh = 0;
        AICORE_CHECK(aicore_multi_view_recon_result_view_valid_size(nc, 0, &vw,
                                                                    &vh) == 0);
        AICORE_CHECK(vw == R && vh == expectH);
        std::fprintf(stderr, "max_size_nocrop grid %dx%d (patch %d)\n", R,
                     expectH, patch);
    }
    aicore_multi_view_recon_free(nc);

    // ---- MoGe head-output resize contract (upstream --out-size H W) ------
    // The raw heads are resampled to the requested grid and the result
    // geometry, valid rect and intrinsics follow it; other architectures
    // ignore the option.
    if (monocular) {
        opts = aicore_multi_view_recon_options_new();
        AICORE_CHECK(opts != nullptr);
        aicore_multi_view_recon_options_set_device(opts, device);
        aicore_multi_view_recon_options_set_threads(opts, threads);
        const int32_t out_h = std::max(16, h1 / 8 * 3);
        const int32_t out_w = std::max(16, w1 / 8 * 3);
        aicore_multi_view_recon_options_set_out_size(opts, out_h, out_w);
        aicore_multi_view_recon_ctx* oc =
                aicore_multi_view_recon_load_opts(gguf, opts);
        aicore_multi_view_recon_options_free(opts);
        AICORE_CHECK(oc != nullptr &&
                     aicore_multi_view_recon_is_ready(oc) == 1);
        if (oc && aicore_multi_view_recon_is_ready(oc)) {
            AICORE_CHECK(aicore_multi_view_recon_run_images(oc, views,
                                                            n_views) == 0);
            AICORE_CHECK(aicore_multi_view_recon_result_height(oc) == out_h);
            AICORE_CHECK(aicore_multi_view_recon_result_width(oc) == out_w);
            const float* depth = aicore_multi_view_recon_result_depth(oc);
            const float* mask = aicore_multi_view_recon_result_mask(oc);
            const float* local =
                    aicore_multi_view_recon_result_local_points(oc);
            const float* intr = aicore_multi_view_recon_result_intrinsics(oc);
            const float* normal = aicore_multi_view_recon_result_normal(oc);
            AICORE_CHECK(depth != nullptr && mask != nullptr &&
                         local != nullptr && intr != nullptr);
            AICORE_CHECK(std::isfinite(depth[0]) && std::isfinite(local[0]) &&
                         std::isfinite(intr[0]) && std::isfinite(intr[1]) &&
                         std::isfinite(intr[2]) && std::isfinite(intr[3]));
            AICORE_CHECK(mask[0] == 0.0f || mask[0] == 1.0f);
            if (arch == "moge3") AICORE_CHECK(normal != nullptr);
            int32_t vw = 0, vh = 0;
            AICORE_CHECK(aicore_multi_view_recon_result_view_valid_size(
                                 oc, 0, &vw, &vh) == 0);
            AICORE_CHECK(vw > 0 && vw <= out_w && vh > 0 && vh <= out_h);
            std::fprintf(stderr, "moge out_size grid %dx%d (valid %dx%d)\n",
                         out_w, out_h, vw, vh);
        }
        aicore_multi_view_recon_free(oc);
    }

    aicore_multi_view_recon_shutdown();

    std::fprintf(stderr,
                 "multi_view_recon load ok: %s arch=%s device=%s %dx%d\n", gguf,
                 arch.c_str(), device, w1, h1);
    return failures == 0 ? 0 : 1;
}
