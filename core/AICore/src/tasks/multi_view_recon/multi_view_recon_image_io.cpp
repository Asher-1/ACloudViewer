// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Official MultiViewRecon preprocessing over borrowed views. Zero third-party
// image dependencies: the resize is the in-tree separable Catmull-Rom
// resampler below (same Keys a=-0.5 kernel family as the upstream stb
// smoke path; the bit-exact parity anchor stays the --bin f32 feed).

#include "tasks/multi_view_recon/multi_view_recon_image_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "aicore/multi_view_recon_capi.h"
#include "common/capi_utils.hpp"
#include "tasks/multi_view_recon/multi_view_recon_common.hpp"

namespace multi_view_recon {

namespace {

// Python round(): round half to even (the official loader relies on
// builtins.round / np.round for every target-shape decision)
int round_half_even(double v) {
    const double f = std::floor(v);
    const double diff = v - f;
    if (diff > 0.5) return (int)f + 1;
    if (diff < 0.5) return (int)f;
    return ((int)f % 2 == 0) ? (int)f : (int)f + 1;
}

struct ImageBuf {
    int w = 0, h = 0;
    std::vector<unsigned char> px;  // RGB uint8, row-major
};

// official _crop_to_supported_aspect_ratio: center-crop extreme aspect
// ratios (height/width) into [0.5, 2.0]
void crop_to_supported_aspect(ImageBuf& im) {
    const double aspect = (double)im.h / (double)std::max(im.w, 1);
    if (aspect < 0.5) {
        const int crop_w =
                std::min(im.w, std::max(1, round_half_even(im.h / 0.5)));
        const int left = std::max((im.w - crop_w) / 2, 0);
        ImageBuf out;
        out.w = crop_w;
        out.h = im.h;
        out.px.resize((size_t)crop_w * im.h * 3);
        for (int y = 0; y < im.h; y++) {
            memcpy(&out.px[(size_t)y * crop_w * 3],
                   &im.px[((size_t)y * im.w + left) * 3], (size_t)crop_w * 3);
        }
        im = std::move(out);
    } else if (aspect > 2.0) {
        const int crop_h =
                std::min(im.h, std::max(1, round_half_even(im.w * 2.0)));
        const int top = std::max((im.h - crop_h) / 2, 0);
        ImageBuf out;
        out.w = im.w;
        out.h = crop_h;
        out.px.resize((size_t)im.w * crop_h * 3);
        memcpy(out.px.data(), &im.px[(size_t)top * im.w * 3],
               (size_t)im.w * crop_h * 3);
        im = std::move(out);
    }
}

// Catmull-Rom == Keys cubic with a=-0.5 (the PIL "BICUBIC" kernel family;
// B-spline form B=0, C=0.5).
inline float catmullrom_kernel(float x) {
    x = std::fabs(x);
    if (x < 1.0f) return 1.5f * x * x * x - 2.5f * x * x + 1.0f;
    if (x < 2.0f) return -0.5f * x * x * x + 2.5f * x * x - 4.0f * x + 2.0f;
    return 0.0f;
}

// PIL "LANCZOS" (Lanczos-3, support 3): sinc(x) * sinc(x/3).
inline float lanczos3_kernel(float x) {
    x = std::fabs(x);
    if (x < 1e-7f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    const float pix = 3.14159265358979323846f * x;
    const float pix3 = pix / 3.0f;
    return (std::sin(pix) / pix) * (std::sin(pix3) / pix3);
}

// One 1-D resample plan: half-pixel-centered sample mapping, weight
// normalization and EDGE_CLAMP (the stbir default contract). filter_scale
// widens the support when downscaling so every input pixel contributes with
// total weight 1. The taps are computed once per output size and reused for
// every row/column; the previous implementation rebuilt and renormalized the
// full tap table for every source row (4135x for a 6201x4135 courtyard
// image), which dominated preprocessing. Catmull-Rom (radius 2) matches the
// stbir "BICUBIC" contract; Lanczos-3 (radius 3) backs the official
// crop_resize loader.
struct ResampleTap {
    int32_t idx;
    float w;
};

struct ResamplePlan {
    std::vector<int32_t> offsets;  // dst_n + 1
    std::vector<ResampleTap> taps;
};

ResamplePlan make_resample_plan(int src_n, int dst_n, bool lanczos = false) {
    ResamplePlan plan;
    plan.offsets.resize((size_t)dst_n + 1);
    const bool downscaling = dst_n < src_n;
    const float scale = (float)dst_n / (float)src_n;
    const float filter_scale = downscaling ? 1.0f / scale : 1.0f;
    const float radius = lanczos ? 3.0f : 2.0f;
    const float support = radius * filter_scale;

    std::vector<float> weights;
    std::vector<int> indices;
    weights.reserve((size_t)(2 * support + 2));
    indices.reserve((size_t)(2 * support + 2));

    for (int o = 0; o < dst_n; ++o) {
        plan.offsets[(size_t)o] = (int32_t)plan.taps.size();
        const float center = ((float)o + 0.5f) / scale - 0.5f;
        const int first = (int)std::ceil(center - support);
        const int last = (int)std::floor(center + support);

        weights.clear();
        indices.clear();
        float total = 0.0f;
        for (int i = first; i <= last; ++i) {
            const float x = ((float)i - center) / filter_scale;
            const float w = lanczos ? lanczos3_kernel(x) : catmullrom_kernel(x);
            if (w == 0.0f) continue;
            const int clamped = std::min(src_n - 1, std::max(0, i));
            weights.push_back(w);
            indices.push_back(clamped);
            total += w;
        }
        if (total == 0.0f || indices.empty()) {
            const int clamped =
                    std::min(src_n - 1, std::max(0, (int)std::lround(center)));
            plan.taps.push_back({clamped, 1.0f});
            continue;
        }
        const float inv_total = 1.0f / total;
        for (size_t k = 0; k < indices.size(); ++k) {
            plan.taps.push_back({indices[k], weights[k] * inv_total});
        }
    }
    plan.offsets[(size_t)dst_n] = (int32_t)plan.taps.size();
    return plan;
}

// Horizontal pass: uint8 RGB source rows -> float RGB rows (sh, dw, 3).
// The per-element accumulation order (k ascending over the taps) and the
// float multiply/add sequence are identical to resample_1d, so the values
// are bit-identical; only the per-row plan rebuild and the uint8->float row
// staging copy are gone.
void resample_horiz_u8(const unsigned char* src,
                       int sw,
                       int sh,
                       float* tmp,
                       int dw,
                       const ResamplePlan& plan) {
    for (int y = 0; y < sh; ++y) {
        const unsigned char* row = src + (size_t)y * sw * 3;
        float* dstrow = tmp + (size_t)y * dw * 3;
        for (int o = 0; o < dw; ++o) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            const int k0 = plan.offsets[(size_t)o];
            const int k1 = plan.offsets[(size_t)o + 1];
            for (int k = k0; k < k1; ++k) {
                const ResampleTap& t = plan.taps[(size_t)k];
                const unsigned char* p = row + (size_t)t.idx * 3;
                const float w = t.w;
                a0 += w * (float)p[0];
                a1 += w * (float)p[1];
                a2 += w * (float)p[2];
            }
            dstrow[o * 3 + 0] = a0;
            dstrow[o * 3 + 1] = a1;
            dstrow[o * 3 + 2] = a2;
        }
    }
}

inline unsigned char to_uint8(float v) {
    const long rounded = std::lroundf(v);
    return (unsigned char)std::min(255L, std::max(0L, rounded));
}

// Vertical pass: float (sh, dw, 3) -> quantized uint8 (dh, dw, 3). Walking
// one output row at a time keeps every tap row contiguous (vectorizable)
// while preserving the per-element accumulation order (tap k ascending) and
// the lroundf quantization of resample_1d.
void resample_vert_f32(const float* tmp,
                       int dw,
                       int sh,
                       unsigned char* dst,
                       int dh,
                       const ResamplePlan& plan) {
    const int row_n = dw * 3;
    std::vector<float> row((size_t)row_n);
    for (int o = 0; o < dh; ++o) {
        std::fill(row.begin(), row.end(), 0.0f);
        const int k0 = plan.offsets[(size_t)o];
        const int k1 = plan.offsets[(size_t)o + 1];
        for (int k = k0; k < k1; ++k) {
            const ResampleTap& t = plan.taps[(size_t)k];
            const float* srcrow = tmp + (size_t)t.idx * row_n;
            const float w = t.w;
            for (int i = 0; i < row_n; ++i) row[(size_t)i] += w * srcrow[i];
        }
        unsigned char* drow = dst + (size_t)o * row_n;
        for (int i = 0; i < row_n; ++i) drow[i] = to_uint8(row[(size_t)i]);
    }
}

// Generic separable uint8 RGB resampler (stbir_resize replacement). Both
// separable passes reuse one precomputed tap plan; the per-element
// accumulation order (tap k ascending) and lroundf quantization are identical
// to the original 1-D resample, so the output is bit-identical.
void resize_rgb_filtered(const unsigned char* src,
                         int sw,
                         int sh,
                         unsigned char* dst,
                         int dw,
                         int dh,
                         bool lanczos) {
    if (sw == dw && sh == dh) {
        // Identity: only the center tap survives (kernel(0) = 1 and every
        // nonzero integer tap is 0 for Catmull-Rom and Lanczos-3 alike), so
        // the path is an exact byte copy.
        std::memcpy(dst, src, (size_t)sw * (size_t)sh * 3);
        return;
    }
    const ResamplePlan hplan = make_resample_plan(sw, dw, lanczos);
    const ResamplePlan vplan = make_resample_plan(sh, dh, lanczos);
    std::vector<float> tmp((size_t)sh * (size_t)dw * 3);
    resample_horiz_u8(src, sw, sh, tmp.data(), dw, hplan);
    resample_vert_f32(tmp.data(), dw, sh, dst, dh, vplan);
}

// stbir_resize replacement: uint8 RGB -> uint8 RGB, separable Catmull-Rom,
// EDGE_CLAMP.
void resize_rgb_catmullrom(const unsigned char* src,
                           int sw,
                           int sh,
                           unsigned char* dst,
                           int dw,
                           int dh) {
    resize_rgb_filtered(src, sw, sh, dst, dw, dh, false);
}

void resize_rgb_lanczos(const unsigned char* src,
                        int sw,
                        int sh,
                        unsigned char* dst,
                        int dw,
                        int dh) {
    resize_rgb_filtered(src, sw, sh, dst, dw, dh, true);
}
}  // namespace

// Official load_and_preprocess_images(mode="balanced"|"max_size") core
// plus the official Pi4 Space load_images target ("max_size_nocrop": the
// max_size shape without the aspect crop; the Space feeds its frames to the
// model as loaded). Input buffers are already RGB8 row-major.
static bool preprocess_official(std::vector<ImageBuf>& ims,
                                int image_resolution,
                                int patch_size,
                                const std::string& mode,
                                std::vector<float>& out,
                                int& height,
                                int& width,
                                std::vector<std::pair<int, int>>* valid_sizes) {
    if (image_resolution <= 0 || image_resolution % patch_size != 0) {
        log_error(
                "image_resolution (%d) must be positive and divisible by "
                "patch_size (%d)",
                image_resolution, patch_size);
        return false;
    }
    if (mode != "balanced" && mode != "max_size" && mode != "square" &&
        mode != "max_size_nocrop" && mode != "strict" && mode != "stretch" &&
        mode != "crop_resize") {
        log_error(
                "unknown resize mode: %s "
                "(balanced|max_size|max_size_nocrop|square|strict|stretch|"
                "crop_resize)",
                mode.c_str());
        return false;
    }
    if (mode == "strict" || mode == "stretch") {
        // LoopMap upstream loopmap.inference.load_images semantics:
        // long-side grid derived from the FIRST image with each side snapped
        // to the patch multiple (floor(x + 0.5), i.e. Python round); every
        // view is resized to that common grid. "strict" rejects a view whose
        // aspect ratio differs from the first by more than 1%.
        if (ims.empty()) {
            log_error("no input images");
            return false;
        }
        const double scale =
                (double)image_resolution / (double)std::max(ims[0].h, ims[0].w);
        auto target_side = [&](int size) {
            const int snapped = (int)std::floor(
                    (double)size * scale / (double)patch_size + 0.5);
            return std::max(patch_size, snapped * patch_size);
        };
        const int th = target_side(ims[0].h);
        const int tw = target_side(ims[0].w);
        const double first_ratio =
                (double)ims[0].w / (double)std::max(ims[0].h, 1);
        out.clear();
        out.resize((size_t)ims.size() * 3 * (size_t)th * (size_t)tw);
        size_t idx = 0;
        for (size_t s = 0; s < ims.size(); ++s) {
            const ImageBuf& im = ims[s];
            if (mode == "strict") {
                const double ratio = (double)im.w / (double)std::max(im.h, 1);
                if (std::abs(ratio - first_ratio) >
                    0.01 * std::max(std::abs(ratio), std::abs(first_ratio))) {
                    log_error(
                            "image %zu aspect ratio %.6f differs from the "
                            "first image %.6f by more than 1%% (crop or use "
                            "resize_mode=stretch)",
                            s, ratio, first_ratio);
                    return false;
                }
            }
            std::vector<unsigned char> out8((size_t)tw * th * 3);
            resize_rgb_catmullrom(im.px.data(), im.w, im.h, out8.data(), tw,
                                  th);
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < th; ++y) {
                    for (int x = 0; x < tw; ++x) {
                        out[idx++] = (float)out8[((size_t)y * tw + x) * 3 + c] /
                                     255.0f;
                    }
                }
            }
        }
        height = th;
        width = tw;
        if (valid_sizes != nullptr) {
            valid_sizes->clear();
            valid_sizes->assign(ims.size(), {tw, th});
        }
        return true;
    }
    if (mode == "crop_resize") {
        // Official MapAnything BaseDataset._crop_resize_if_necessary with
        // principal_point_centered=False over the official ETH3D benchmark
        // target grid (512x336 at the 512-long-side LoopMap nominal size; the
        // 32:21 patch ratio scales with image_resolution):
        //   1. scale_final = max(target_w / w, target_h / h) + 1e-8;
        //   2. resized = floor((w, h) * scale_final); Lanczos if scale_final
        //      < 1 else bicubic;
        //   3. centered crop to the target grid.
        if (ims.empty()) {
            log_error("no input images");
            return false;
        }
        const int tw = image_resolution;
        int th = (int)std::floor((double)image_resolution * 336.0 / 512.0 /
                                         (double)patch_size +
                                 0.5) *
                 patch_size;
        th = std::max(patch_size, th);
        out.clear();
        out.resize((size_t)ims.size() * 3 * (size_t)th * (size_t)tw);
        size_t idx = 0;
        for (const ImageBuf& im : ims) {
            const double s = std::max((double)tw / (double)std::max(im.w, 1),
                                      (double)th / (double)std::max(im.h, 1)) +
                             1e-8;
            const int rw = std::max(tw, (int)std::floor((double)im.w * s));
            const int rh = std::max(th, (int)std::floor((double)im.h * s));
            std::vector<unsigned char> resized((size_t)rw * rh * 3);
            if (s < 1.0) {
                resize_rgb_lanczos(im.px.data(), im.w, im.h, resized.data(), rw,
                                   rh);
            } else {
                resize_rgb_catmullrom(im.px.data(), im.w, im.h, resized.data(),
                                      rw, rh);
            }
            const int left = (rw - tw) / 2;
            const int top = (rh - th) / 2;
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < th; ++y) {
                    for (int x = 0; x < tw; ++x) {
                        const size_t si =
                                ((size_t)(top + y) * rw + (left + x)) * 3 +
                                (size_t)c;
                        out[idx++] = (float)resized[si] / 255.0f;
                    }
                }
            }
        }
        height = th;
        width = tw;
        if (valid_sizes != nullptr) {
            valid_sizes->clear();
            valid_sizes->assign(ims.size(), {tw, th});
        }
        return true;
    }
    out.clear();
    height = width = 0;
    if (valid_sizes != nullptr) valid_sizes->clear();

    const int token_number =
            (image_resolution / patch_size) * (image_resolution / patch_size);

    struct Target {
        int w = 0, h = 0;
    };
    std::vector<Target> targets(ims.size());
    for (size_t ii = 0; ii < ims.size(); ++ii) {
        ImageBuf& im = ims[ii];
        // load_and_preprocess_images_square pads any aspect to the square
        // and never crops; the aspect crop belongs to the other loaders.
        // The Pi4 Space load_images keeps the full frame as well.
        if (mode != "square" && mode != "max_size_nocrop")
            crop_to_supported_aspect(im);

        const double ar = (double)im.h / (double)std::max(im.w, 1);
        // official _balanced_target_shape: w_patches = round(sqrt(T/ar)),
        // then h_patches = round(T / w_patches_FLOAT) — the float w (NOT the
        // rounded one) feeds the h division, i.e. h = round(sqrt(T*ar)).
        // Using the rounded w here shifts h by one patch for some aspect
        // ratios (e.g. ar=1.24: official 576 vs 560) and desyncs the two
        // runtimes' preprocessing for mixed-size image sets.
        const double w_patches_f = std::sqrt((double)token_number / ar);
        int target_w = 0, target_h = 0;
        if (mode == "balanced") {
            const int w_patches = std::max(1, round_half_even(w_patches_f));
            const int h_patches = std::max(
                    1, round_half_even((double)token_number / w_patches_f));
            target_w = w_patches * patch_size;
            target_h = h_patches * patch_size;
        } else if (mode == "square") {
            // Official VGGT load_and_preprocess_images_square: paste the
            // source centered on a BLACK square canvas (Image.new("RGB",
            // (max_dim, max_dim), (0, 0, 0))), then resize the whole square
            // to (R, R). The valid content rect keeps the original aspect
            // centered in the square. (demo_colmap loads at 1024 and
            // bilinearly re-samples to 518; this resizes once, straight to
            // R.)
            target_w = image_resolution;
            target_h = image_resolution;
        } else {
            // official _max_size_target_shape + _round_to_patch_multiple:
            // longest side = image_resolution, other side rounded to a
            // patch multiple (max(patch, round(v/patch)*patch)). The Space
            // load_images target (scale = max_size / longest, each side
            // round(v*scale/16)*16) is the same shape.
            auto round_to_patch = [&](double v) {
                return std::max(patch_size,
                                round_half_even(v / patch_size) * patch_size);
            };
            if (ar >= 1.0) {
                target_h = image_resolution;
                target_w = round_to_patch(image_resolution / ar);
            } else {
                target_w = image_resolution;
                target_h = round_to_patch(image_resolution * ar);
            }
        }
        targets[ii] = {target_w, target_h};
    }

    // official _pad_images_to_common_size: white padding (value 1.0),
    // centered (pad_top = (maxh-h)//2 etc.). Output layout must match the
    // graph input ggml ne{W,H,3,S} == (S,3,H,W) C-order: channel before
    // height/width per frame. Fill the padded tensor directly instead of
    // growing it one float at a time through push_back and an intermediate
    // (h,w,c) float plane copy.
    int max_h = 0, max_w = 0;
    for (const Target& t : targets) {
        max_h = std::max(max_h, t.h);
        max_w = std::max(max_w, t.w);
    }
    const size_t plane = (size_t)max_w * (size_t)max_h;
    out.assign(ims.size() * 3 * plane, 1.0f);
    if (valid_sizes != nullptr) valid_sizes->resize(ims.size());

    const int n = (int)ims.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int ii = 0; ii < n; ++ii) {
        const ImageBuf& im = ims[(size_t)ii];
        const int tw = targets[(size_t)ii].w;
        const int th = targets[(size_t)ii].h;
        // The resampler writes quantized uint8 (the stb contract this path
        // keeps); the uint8 -> float /255 conversion happens while copying
        // into the padded CHW tensor below.
        std::vector<unsigned char> out8((size_t)tw * (size_t)th * 3);
        if (mode == "square") {
            const int side = std::max(im.w, im.h);
            std::vector<unsigned char> sq((size_t)side * side * 3, 0);
            const int ox = (side - im.w) / 2, oy = (side - im.h) / 2;
            for (int y = 0; y < im.h; ++y) {
                std::memcpy(sq.data() + ((size_t)(oy + y) * side + ox) * 3,
                            im.px.data() + (size_t)y * im.w * 3,
                            (size_t)im.w * 3);
            }
            resize_rgb_catmullrom(sq.data(), side, side, out8.data(), tw, th);
            if (valid_sizes != nullptr) {
                const double ar = (double)im.h / (double)std::max(im.w, 1);
                int cw = image_resolution, ch = image_resolution;
                if (ar >= 1.0) {
                    ch = image_resolution;
                    cw = std::max(1, (int)std::lround(image_resolution / ar));
                } else {
                    cw = image_resolution;
                    ch = std::max(1, (int)std::lround(image_resolution * ar));
                }
                (*valid_sizes)[(size_t)ii] = {cw, ch};
            }
        } else {
            resize_rgb_catmullrom(im.px.data(), im.w, im.h, out8.data(), tw,
                                  th);
            if (valid_sizes != nullptr) {
                (*valid_sizes)[(size_t)ii] = {tw, th};
            }
        }

        const int pad_top = (max_h - th) / 2;
        const int pad_left = (max_w - tw) / 2;
        float* base = out.data() + (size_t)ii * 3 * plane;
        for (int c = 0; c < 3; ++c) {
            float* dstplane = base + (size_t)c * plane;
            for (int y = 0; y < th; ++y) {
                const unsigned char* srow = out8.data() + (size_t)y * tw * 3;
                float* drow =
                        dstplane + (size_t)(pad_top + y) * max_w + pad_left;
                for (int x = 0; x < tw; ++x) {
                    drow[x] = (float)srow[(size_t)x * 3 + c] / 255.0f;
                }
            }
        }
    }

    height = max_h;
    width = max_w;
    // (h, w, c) per image matches (H, W, C) = ggml {W, H, 3, S} rows.
    return true;
}

// Convert one borrowed view (RGB8/RGBA8/GRAY8/BGR8/BGRA8, arbitrary stride)
// into a packed RGB8 ImageBuf through the shared AICore view converter (the
// one owner of format/stride semantics; it rejects a short stride).
static bool view_to_rgb(const aicore_image_view& v, ImageBuf& im) {
    if (!aicore::capi::image_view_to_packed_rgb(v, im.px)) {
        log_error("invalid image view (format %d, %dx%d, stride %zu)",
                  (int)v.format, v.width, v.height, v.row_stride_bytes);
        return false;
    }
    im.w = v.width;
    im.h = v.height;
    return true;
}

bool load_images_official_views(const aicore_image_view* views,
                                int n,
                                int image_resolution,
                                int patch_size,
                                std::vector<float>& out,
                                int& height,
                                int& width,
                                const std::string& mode,
                                std::vector<std::pair<int, int>>* valid_sizes) {
    if (!views || n <= 0) {
        log_error("no input image views");
        return false;
    }
    std::vector<ImageBuf> ims;
    ims.reserve((size_t)n);
    for (int i = 0; i < n; i++) {
        ImageBuf im;
        if (!view_to_rgb(views[i], im)) return false;
        ims.push_back(std::move(im));
    }
    return preprocess_official(ims, image_resolution, patch_size, mode, out,
                               height, width, valid_sizes);
}

}  // namespace multi_view_recon
