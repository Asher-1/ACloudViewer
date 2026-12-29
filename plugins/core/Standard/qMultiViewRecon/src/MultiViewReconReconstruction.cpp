// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconReconstruction.h"

#include <FileSystem.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "MultiViewReconBundleAdjust.h"

namespace MultiViewReconReconstruction {

namespace {

using MultiViewReconGeometry::Sim3;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
// aicore_multi_view_recon_run_images: device cannot hold this pass size.
constexpr int kRunOutOfMemory = -3;
// Correspondence cap for one boundary fit. A Sim3 has 7 DoF; beyond a few
// hundred thousand well-spread pixels the estimate no longer moves, while
// Horn's covariance and the MAD rejection stay O(m) in time and memory.
constexpr size_t kMaxCorrespondences = 262144;

void set_error(std::string* error, const std::string& message) {
    if (error != nullptr) *error = message;
}

struct LoopProgressBridge {
    const Options::LoopProgressHook* hook = nullptr;
    int chunk = 0;
};

void loop_progress_trampoline(void* user_data,
                              int32_t step,
                              int32_t max_steps,
                              double signal_rmse,
                              int32_t is_endpoint,
                              double pass_ms,
                              double elapsed_ms) {
    auto* bridge = static_cast<LoopProgressBridge*>(user_data);
    if (bridge != nullptr && bridge->hook != nullptr && *bridge->hook) {
        (*bridge->hook)(bridge->chunk, (int)step, (int)max_steps, signal_rmse,
                        is_endpoint != 0, pass_ms, elapsed_ms);
    }
}

struct LoopProgressScope {
    aicore_multi_view_recon_ctx* ctx = nullptr;
    ~LoopProgressScope() {
        if (ctx != nullptr) {
            aicore_multi_view_recon_ctx_set_loop_progress_callback(ctx, nullptr,
                                                                   nullptr);
        }
    }
};

std::string ctx_error(const aicore_multi_view_recon_ctx* ctx) {
    const char* e = aicore_multi_view_recon_last_error(ctx);
    return e != nullptr && e[0] != '\0' ? std::string(e)
                                        : std::string("unknown error");
}

struct Rect {
    int x0 = 0, y0 = 0, w = 0, h = 0;
};

// The view's resized content inside the common padded grid; the white
// filler outside it carries no prediction worth keeping.
Rect valid_rect(const aicore_multi_view_recon_ctx* ctx,
                int view,
                int H,
                int W) {
    int32_t vw = W, vh = H;
    if (aicore_multi_view_recon_result_view_valid_size(ctx, view, &vw, &vh) !=
                0 ||
        vw <= 0 || vh <= 0 || vw > W || vh > H) {
        vw = W;
        vh = H;
    }
    return Rect{(W - vw) / 2, (H - vh) / 2, vw, vh};
}

bool finite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

// Chunk-frame world point of every pixel of one view (H*W*3, NaN = not a
// cloud pixel: outside the valid rect, out of the model mask, on a
// depth edge or non-finite). Source per architecture:
//   dust3r                  -> local points (both views in view1's frame)
//   moge2 / moge3           -> metric local points (mask filters invalid px)
//   mapanything / vggt-1b   -> published world points
//   pi3 / pi3x / pi4        -> local points lifted by the c2w pose (pi4
//                              already metric: scale folded in upstream)
//   vggt-omega / vggt       -> depth unprojected via FoV K + pose_enc
// O(H*W) (the edge window is a fixed 3x3).
bool view_points(const aicore_multi_view_recon_ctx* ctx,
                 const std::string& arch,
                 int i,
                 int H,
                 int W,
                 float edgeRtol,
                 std::vector<float>& P,
                 std::string* error) {
    const size_t plane = (size_t)H * W;
    const float* depth = aicore_multi_view_recon_result_depth(ctx);
    const float* world = aicore_multi_view_recon_result_points(ctx);
    const float* local = aicore_multi_view_recon_result_local_points(ctx);
    const float* mask = aicore_multi_view_recon_result_mask(ctx);
    const float* pose = aicore_multi_view_recon_result_pose(ctx);
    const int32_t stride = aicore_multi_view_recon_result_pose_stride(ctx);

    enum { kCopy, kLift, kUnproject } mode;
    const float* src = nullptr;
    if ((arch == "moge2" || arch == "moge3") && local != nullptr) {
        mode = kCopy;
        src = local;
    } else if (arch == "dust3r" && local != nullptr) {
        mode = kCopy;
        src = local;
    } else if (world != nullptr) {
        mode = kCopy;
        src = world;
    } else if (stride == 16 && local != nullptr && pose != nullptr) {
        mode = kLift;
        src = local;
    } else if (stride == 9 && depth != nullptr && pose != nullptr) {
        mode = kUnproject;
    } else {
        set_error(error, "architecture '" + arch +
                                 "' published no usable geometry output");
        return false;
    }

    P.assign(plane * 3, kNaN);
    std::vector<uint8_t> edge;
    if (edgeRtol > 0.0f && depth != nullptr) {
        edge.assign(plane, 0);
        MultiViewReconGeometry::depth_edge_mask(depth + (size_t)i * plane, H, W,
                                                edgeRtol, edge.data());
    }
    float R[9], T[3], K[4];
    if (mode == kUnproject) {
        const float* row = pose + (size_t)i * 9;
        MultiViewReconGeometry::pose_enc_to_w2c(row, R, T);
        MultiViewReconGeometry::fov_to_intrinsics(row[7], row[8], W, H, K);
    }
    const Rect r = valid_rect(ctx, i, H, W);
    for (int y = r.y0; y < r.y0 + r.h; ++y) {
        for (int x = r.x0; x < r.x0 + r.w; ++x) {
            const size_t idx = (size_t)y * W + x;
            const size_t g = (size_t)i * plane + idx;  // view-major offset
            if (mask != nullptr && !(mask[g] >= 0.5f)) continue;
            if (!edge.empty() && edge[idx]) continue;
            float* out = &P[idx * 3];
            if (mode == kUnproject) {
                MultiViewReconGeometry::unproject_depth_pixel(R, T, K, x, y,
                                                              depth[g], out);
            } else if (mode == kLift) {
                MultiViewReconGeometry::transform_by_c2w(pose + (size_t)i * 16,
                                                         src + g * 3, out);
            } else {
                out[0] = src[g * 3 + 0];
                out[1] = src[g * 3 + 1];
                out[2] = src[g * 3 + 2];
            }
            if (!finite3(out)) out[0] = out[1] = out[2] = kNaN;
        }
    }
    return true;
}

void apply_to_finite(const Sim3& s, std::vector<float>& P) {
    const size_t n = P.size() / 3;
    for (size_t k = 0; k < n; ++k) {
        float* p = &P[k * 3];
        if (std::isfinite(p[0])) {
            MultiViewReconGeometry::apply_sim3(s.R, s.t, s.s, p, 1, p);
        }
    }
}

void transform_loop_pass_view(LoopPass& pass,
                              size_t view,
                              size_t plane,
                              const Sim3& s) {
    if (view * 16 + 16 <= pass.cameraToWorld.size()) {
        float* c = &pass.cameraToWorld[view * 16];
        if (std::isfinite(c[0]))
            MultiViewReconGeometry::sim3_apply_c2w(s, c, c);
    }
    if (view * plane + plane <= pass.depth.size()) {
        float* d = &pass.depth[view * plane];
        for (size_t q = 0; q < plane; ++q) {
            if (std::isfinite(d[q])) d[q] *= s.s;
        }
    }
    const size_t base = view * plane * 3;
    if (base + plane * 3 <= pass.points.size()) {
        float* p = &pass.points[base];
        for (size_t q = 0; q < plane; ++q) {
            if (std::isfinite(p[q * 3])) {
                MultiViewReconGeometry::apply_sim3(s.R, s.t, s.s, &p[q * 3], 1,
                                                   &p[q * 3]);
            }
        }
    }
    if (view < pass.previewXyz.size()) {
        apply_to_finite(s, pass.previewXyz[view]);
    }
}

// Nearest source-pixel color through the view's valid rect, honoring the
// borrowed view's real stride and channel order.
void sample_rgb(
        const aicore_image_view& v, const Rect& r, int x, int y, uint8_t* out) {
    const int su =
            std::min(v.width - 1, (x - r.x0) * v.width / std::max(1, r.w));
    const int sv =
            std::min(v.height - 1, (y - r.y0) * v.height / std::max(1, r.h));
    const uint8_t* row = static_cast<const uint8_t*>(v.data) +
                         (size_t)sv * v.row_stride_bytes;
    switch (v.format) {
        case AICORE_IMAGE_RGB8:
            std::memcpy(out, row + (size_t)su * 3, 3);
            return;
        case AICORE_IMAGE_BGR8: {
            const uint8_t* p = row + (size_t)su * 3;
            out[0] = p[2];
            out[1] = p[1];
            out[2] = p[0];
            return;
        }
        case AICORE_IMAGE_RGBA8:
            std::memcpy(out, row + (size_t)su * 4, 3);
            return;
        case AICORE_IMAGE_BGRA8: {
            const uint8_t* p = row + (size_t)su * 4;
            out[0] = p[2];
            out[1] = p[1];
            out[2] = p[0];
            return;
        }
        case AICORE_IMAGE_GRAY8:
        default:
            out[0] = out[1] = out[2] = row[su];
            return;
    }
}

}  // namespace

bool processedRgbGrid(const aicore_image_view& view,
                      const aicore_multi_view_recon_ctx* ctx,
                      int viewIndex,
                      int height,
                      int width,
                      std::vector<uint8_t>* out) {
    if (out == nullptr || ctx == nullptr || height <= 0 || width <= 0 ||
        view.data == nullptr || view.width <= 0 || view.height <= 0) {
        return false;
    }
    // Prefer the exact resized model input retained by AICore (upstream
    // load_images pixels); fall back to nearest sampling only when the
    // preprocessing grid differs from the result grid (e.g. MoGe out_size).
    int32_t processedHeight = 0;
    int32_t processedWidth = 0;
    const unsigned char* processed =
            aicore_multi_view_recon_result_processed_rgb(
                    ctx, viewIndex, &processedHeight, &processedWidth);
    if (processed != nullptr && processedHeight == height &&
        processedWidth == width) {
        out->assign(processed,
                    processed + static_cast<size_t>(height) * width * 3);
        return true;
    }
    const Rect r = valid_rect(ctx, viewIndex, height, width);
    out->assign(static_cast<size_t>(height) * width * 3, 0);
    for (int y = r.y0; y < r.y0 + r.h; ++y) {
        for (int x = r.x0; x < r.x0 + r.w; ++x) {
            sample_rgb(view, r, x, y,
                       &(*out)[(static_cast<size_t>(y) * width + x) * 3]);
        }
    }
    return true;
}

// Re-lift scene-frame points through a refined camera. Each point's pixel is
// recovered from the camera frame it was lifted with (M0 / K0), then
// projected through the refined intrinsics (K1) at the SAME depth and moved
// by the refined pose (M1): the depth never changes, only the ray model and
// the pose do. \p scale carries the BA-frame -> scene-frame Sim3 scale, so
// the result stays in the scene's own unit. M0 / M1 are row-major
// camera-TO-world 4x4, K0 / K1 are fx, fy, cx, cy.
void relift_points(const float* M0,
                   const float* K0,
                   const float* M1,
                   const float* K1,
                   double scale,
                   float* X,
                   size_t count) {
    for (size_t k = 0; k < count; ++k) {
        float* p = &X[k * 3];
        if (!finite3(p)) continue;
        const double dx = double(p[0]) - double(M0[3]);
        const double dy = double(p[1]) - double(M0[7]);
        const double dz = double(p[2]) - double(M0[11]);
        // cam = R0^T * (X - C0)
        const double cx =
                double(M0[0]) * dx + double(M0[4]) * dy + double(M0[8]) * dz;
        const double cy =
                double(M0[1]) * dx + double(M0[5]) * dy + double(M0[9]) * dz;
        const double cz =
                double(M0[2]) * dx + double(M0[6]) * dy + double(M0[10]) * dz;
        if (!(cz > 1e-9) || !std::isfinite(cz)) continue;
        const double u = double(K0[0]) * cx / cz + double(K0[2]);
        const double v = double(K0[1]) * cy / cz + double(K0[3]);
        if (!std::isfinite(u) || !std::isfinite(v)) continue;
        const double nx = scale * cz * (u - double(K1[2])) / double(K1[0]);
        const double ny = scale * cz * (v - double(K1[3])) / double(K1[1]);
        const double nz = scale * cz;
        if (!std::isfinite(nx) || !std::isfinite(ny)) continue;
        p[0] = float(double(M1[0]) * nx + double(M1[1]) * ny +
                     double(M1[2]) * nz + double(M1[3]));
        p[1] = float(double(M1[4]) * nx + double(M1[5]) * ny +
                     double(M1[6]) * nz + double(M1[7]));
        p[2] = float(double(M1[8]) * nx + double(M1[9]) * ny +
                     double(M1[10]) * nz + double(M1[11]));
    }
}

// The optional bundle-adjustment stage of run(). It consumes the assembled
// scene (dense per-frame points, poses, published intrinsics), refines the
// cameras and re-lifts every dense output through them. The result's frame
// and unit are preserved by the stage itself (see MultiViewReconBundleAdjust).
MultiViewReconBundleAdjust::Report run_bundle_adjustment(
        Result& r, const MultiViewReconBundleAdjust::Options& options) {
    using MultiViewReconBundleAdjust::View;
    MultiViewReconBundleAdjust::Report rep;
    rep.attempted = true;
    rep.views = r.views;
    const int n = r.views;
    const int W = r.width;
    const int H = r.height;
    const size_t plane = (size_t)W * H;
    if (n < 2 || W <= 0 || H <= 0 || r.framePoints.size() != (size_t)n ||
        r.c2w.size() != (size_t)n * 16 ||
        r.intrinsics.size() != (size_t)n * 4) {
        rep.message =
                "the scene carries no dense per-frame geometry to "
                "adjust";
        return rep;
    }
    const bool haveTracking = r.tracking &&
                              r.tracks.size() == (size_t)n * plane * 2 &&
                              r.visibility.size() == (size_t)n * plane;
    std::vector<View> views((size_t)n);
    for (int v = 0; v < n; ++v) {
        View& view = views[(size_t)v];
        const std::vector<float>& fp = r.framePoints[(size_t)v];
        const std::vector<float>& fc = r.frameConf.size() == (size_t)n
                                               ? r.frameConf[(size_t)v]
                                               : std::vector<float>();
        view.points = fp.size() == plane * 3 ? fp.data() : nullptr;
        bool finiteConf = false;
        if (fc.size() == plane) {
            for (float c : fc) {
                if (std::isfinite(c)) {
                    finiteConf = true;
                    break;
                }
            }
        }
        view.conf = finiteConf ? fc.data() : nullptr;
        std::memcpy(view.c2w, &r.c2w[(size_t)v * 16], 16 * sizeof(float));
        for (int k = 0; k < 4; ++k) view.K[k] = r.intrinsics[(size_t)v * 4 + k];
        if (haveTracking) {
            view.tracks = r.tracks.data() + (size_t)v * plane * 2;
            view.visibility = r.visibility.data() + (size_t)v * plane;
        }
    }
    std::vector<float> outC2w((size_t)n * 16, kNaN);
    std::vector<float> outK((size_t)n * 4, kNaN);
    std::vector<float> outK0((size_t)n * 4, kNaN);
    std::string error;
    rep = MultiViewReconBundleAdjust::refine(
            n, W, H, views.data(), r.queryFrame, options, outC2w.data(),
            outK.data(), outK0.data(), &error);
    if (!rep.ok) return rep;

    // Dense re-fusion: same depth, refined ray model and pose.
    for (int v = 0; v < n; ++v) {
        const float* M0 = &r.c2w[(size_t)v * 16];
        const float* M1 = &outC2w[(size_t)v * 16];
        const float* K0 = &outK0[(size_t)v * 4];
        const float* K1 = &outK[(size_t)v * 4];
        if (!std::isfinite(M0[0]) || !std::isfinite(M1[0])) continue;
        if (!(K0[0] > 0.0f) || !(K1[0] > 0.0f) || !(K0[1] > 0.0f) ||
            !(K1[1] > 0.0f)) {
            continue;
        }
        std::vector<float>& fp = r.framePoints[(size_t)v];
        if (fp.size() == plane * 3) {
            relift_points(M0, K0, M1, K1, rep.alignScale, fp.data(), plane);
        }
        if (r.tracks3d.size() == (size_t)n * plane * 3) {
            relift_points(M0, K0, M1, K1, rep.alignScale,
                          r.tracks3d.data() + (size_t)v * plane * 3, plane);
        }
    }
    // The merged cloud is grouped by ascending view, so one linear pass
    // re-lifts every point with its own camera.
    {
        size_t begin = 0;
        const size_t total = r.cloud.view.size();
        for (int v = 0; v < n; ++v) {
            size_t end = begin;
            while (end < total && r.cloud.view[end] == v) ++end;
            const float* M0 = &r.c2w[(size_t)v * 16];
            const float* M1 = &outC2w[(size_t)v * 16];
            const float* K0 = &outK0[(size_t)v * 4];
            const float* K1 = &outK[(size_t)v * 4];
            if (end > begin && std::isfinite(M0[0]) && std::isfinite(M1[0]) &&
                K0[0] > 0.0f && K1[0] > 0.0f && K0[1] > 0.0f && K1[1] > 0.0f) {
                relift_points(M0, K0, M1, K1, rep.alignScale,
                              r.cloud.xyz.data() + begin * 3, end - begin);
            }
            begin = end;
        }
    }

    // The primary K_stop pass mirrors the assembled scene: keep its cameras,
    // intrinsics and dense/display geometry in sync with the refined result.
    // The other decoded passes remain their own intermediate reconstructions.
    for (LoopPass& pass : r.loopPasses) {
        if (pass.step != r.loopStopStep ||
            pass.cameraToWorld.size() != (size_t)n * 16 ||
            pass.intrinsics.size() != (size_t)n * 4 ||
            pass.points.size() != (size_t)n * plane * 3) {
            continue;
        }
        for (int v = 0; v < n; ++v) {
            const float* M0 = &r.c2w[(size_t)v * 16];
            const float* M1 = &outC2w[(size_t)v * 16];
            const float* K0 = &outK0[(size_t)v * 4];
            const float* K1 = &outK[(size_t)v * 4];
            if (!std::isfinite(M0[0]) || !std::isfinite(M1[0]) ||
                !(K0[0] > 0.0f) || !(K1[0] > 0.0f) || !(K0[1] > 0.0f) ||
                !(K1[1] > 0.0f)) {
                continue;
            }
            relift_points(M0, K0, M1, K1, rep.alignScale,
                          &pass.points[(size_t)v * plane * 3], plane);
            if ((size_t)v < pass.previewXyz.size()) {
                std::vector<float>& preview = pass.previewXyz[(size_t)v];
                relift_points(M0, K0, M1, K1, rep.alignScale, preview.data(),
                              preview.size() / 3);
            }
            std::memcpy(&pass.cameraToWorld[(size_t)v * 16], M1,
                        16 * sizeof(float));
            std::memcpy(&pass.intrinsics[(size_t)v * 4], K1, 4 * sizeof(float));
        }
    }
    r.c2w = outC2w;
    for (int v = 0; v < n; ++v) {
        r.focalPx[(size_t)v] = outK[(size_t)v * 4];
        for (int k = 0; k < 4; ++k)
            r.intrinsics[(size_t)v * 4 + k] = outK[(size_t)v * 4 + k];
    }
    r.posesRefined = true;
    return rep;
}

int run(aicore_multi_view_recon_ctx* ctx,
        const aicore_image_view* views,
        int n,
        const Options& options,
        Result* out,
        std::string* error,
        const ViewHook& hook,
        const ChunkGate& gate,
        const CancelGate& cancel,
        const MemoryNoteHook& memoryNote) {
    const bool resumingLoop = options.resumeState != nullptr;
    if (ctx == nullptr || (views == nullptr && !resumingLoop) || n < 1 ||
        out == nullptr) {
        set_error(error, "invalid arguments");
        return kError;
    }
    *out = Result();
    LoopProgressBridge progressBridge;
    progressBridge.hook =
            options.loopProgress ? &options.loopProgress : nullptr;
    LoopProgressScope progressScope;
    if (progressBridge.hook != nullptr) {
        progressScope.ctx = ctx;
        aicore_multi_view_recon_ctx_set_loop_progress_callback(
                ctx, loop_progress_trampoline, &progressBridge);
    }
    // Tracking pairs every view with the query frame in one forward: a
    // single pass is the only semantics the head defines (and forbids the
    // OOM re-plan below, which would drop the pairs). A resumed loop state is
    // always one chunk over the state's own geometry.
    int K = resumingLoop ? n
            : options.tracking
                    ? n
                    : std::min(n, std::max(2, options.maxFramesPerPass));
    std::vector<int> starts =
            resumingLoop ? std::vector<int>{0}
                         : MultiViewReconGeometry::plan_chunk_starts(
                                   n, K, options.overlap);
    int nc = resumingLoop ? 1 : (int)starts.size();
    // Smallest pass that still advances the window past the shared frames.
    const int minK = std::min(n, std::max(2, options.overlap + 1));
    out->requestedFramesPerPass = K;
    out->views = n;
    out->tracking = options.tracking && !resumingLoop;
    out->queryFrame = options.queryFrame;
    out->c2w.assign((size_t)n * 16, kNaN);
    out->focalPx.assign((size_t)n, kNaN);
    out->intrinsics.assign((size_t)n * 4, kNaN);
    out->cloud.populationOffset.assign((size_t)n + 1, 0);
    // The bundle-adjustment stage consumes the per-frame dense points, so it
    // retains them on its own even when the scene studio did not ask.
    const bool keepFrames = options.keepFramePoints || options.bundleAdjust;
    if (keepFrames) {
        out->framePoints.resize((size_t)n);
        out->frameConf.resize((size_t)n);
    }

    std::vector<char> covered((size_t)n, 0);
    // Aligned (global-frame) points of the frames the NEXT chunk shares:
    // at most overlap-ish views * H*W*3 floats alive at once.
    std::vector<std::vector<float>> anchors((size_t)n);
    std::vector<float> P;
    Cloud& cloud = out->cloud;

    for (int ci = 0; ci < nc; ++ci) {
        if (gate && !gate(ci, nc)) {
            set_error(error, "cancelled");
            return kCancelled;
        }
        const int st = starts[(size_t)ci];
        const int count = std::min(K, n - st);
        progressBridge.chunk = ci;
        int runRc = 0;
        if (resumingLoop) {
            runRc = aicore_multi_view_recon_resume_state(ctx,
                                                         options.resumeState);
        } else if (options.captureLoopState != nullptr && nc == 1 && ci == 0 &&
                   views != nullptr) {
            runRc = aicore_multi_view_recon_run_images_state(
                    ctx, views + st, count, options.captureLoopState);
        } else {
            runRc = aicore_multi_view_recon_run_images(ctx, views + st, count);
        }
        if (runRc == kRunOutOfMemory && ci == 0 && K > minK &&
            !options.tracking && !resumingLoop) {
            // The device refused this pass size before anything ran and
            // before any hook fired, so re-planning the whole scene with a
            // halved pass is side-effect free. Halving bounds the retries
            // at log2(K) (each re-stages the weights); memory is ~linear in
            // the pass size, so the largest admitted power-of-two fraction
            // is at most 2x below the true fit.
            K = std::max(minK, K / 2);
            starts = MultiViewReconGeometry::plan_chunk_starts(n, K,
                                                               options.overlap);
            nc = (int)starts.size();
            out->memoryNotes.push_back(ctx_error(ctx));
            if (memoryNote) memoryNote(out->memoryNotes.back());
            --ci;
            continue;
        }
        if (runRc != 0) {
            const std::string ctxErr = ctx_error(ctx);
            if (runRc == -2 && ctxErr == "cancelled") {
                set_error(error, "cancelled");
                return kCancelled;
            }
            set_error(error, "chunk " + std::to_string(ci) + " (frames " +
                                     std::to_string(st) + ".." +
                                     std::to_string(st + count - 1) +
                                     "): " + ctxErr);
            return kError;
        }
        out->framesPerPass = K;
        const int H = aicore_multi_view_recon_result_height(ctx);
        const int W = aicore_multi_view_recon_result_width(ctx);
        const char* archC = aicore_multi_view_recon_result_architecture(ctx);
        const std::string arch = archC != nullptr ? archC : "";
        if (ci == 0) {
            out->architecture = arch;
            const char* dev = aicore_multi_view_recon_context_device(ctx);
            out->device = dev != nullptr ? dev : "";
            out->height = H;
            out->width = W;
            out->poseStride = aicore_multi_view_recon_result_pose_stride(ctx);
        } else if (H != out->height || W != out->width) {
            // Mixed grids make dense per-pixel anchors meaningless.
            set_error(error, "chunk " + std::to_string(ci) +
                                     " dense grid differs from chunk 0");
            return kError;
        }
        if (H <= 0 || W <= 0) {
            set_error(error, "empty dense output grid");
            return kError;
        }
        Chunk chunk;
        chunk.start = st;
        chunk.count = count;
        chunk.loopStopStep = aicore_multi_view_recon_result_stop_step(ctx);
        chunk.loopStopped = aicore_multi_view_recon_result_stopped(ctx) != 0;
        chunk.loopExecutedSteps =
                aicore_multi_view_recon_result_executed_steps(ctx);
        chunk.loopPassCount =
                aicore_multi_view_recon_result_loop_pass_count(ctx);
        for (int32_t pi = 0; pi < chunk.loopPassCount; ++pi) {
            chunk.loopPassSteps.push_back(
                    aicore_multi_view_recon_result_loop_pass_step(ctx, pi));
        }
        {
            int32_t nsig = 0;
            const float* sig =
                    aicore_multi_view_recon_result_signals(ctx, &nsig);
            if (sig != nullptr && nsig > 0) {
                chunk.loopSignals.assign(sig, sig + nsig);
            }
        }
        if (chunk.loopPassCount > 0) {
            aicore_multi_view_recon_loop_timings loopTiming{};
            loopTiming.struct_size = sizeof(loopTiming);
            loopTiming.abi_version =
                    AICORE_MULTI_VIEW_RECON_LOOP_TIMINGS_ABI_VERSION;
            if (aicore_multi_view_recon_result_loop_timings(ctx, &loopTiming) ==
                0) {
                chunk.loopTiming.buildGraphsMs = loopTiming.build_graphs_ms;
                chunk.loopTiming.encodeMs = loopTiming.encode_ms;
                chunk.loopTiming.refineTotalMs = loopTiming.refine_total_ms;
                chunk.loopTiming.decodeTotalMs = loopTiming.decode_total_ms;
                chunk.loopTiming.inferenceTotalMs =
                        loopTiming.inference_total_ms;
            }
            int32_t passTimingCount = 0;
            const double* passMs = aicore_multi_view_recon_result_loop_pass_ms(
                    ctx, &passTimingCount);
            if (passMs != nullptr && passTimingCount > 0) {
                chunk.loopPassMs.assign(passMs, passMs + passTimingCount);
                chunk.loopTimingSteps.reserve((size_t)passTimingCount);
                for (int32_t pi = 0; pi < passTimingCount; ++pi) {
                    chunk.loopTimingSteps.push_back(
                            aicore_multi_view_recon_result_loop_pass_timing_step(
                                    ctx, pi));
                }
            }
        }
        aicore_pipeline_timings timings{};
        if (aicore_multi_view_recon_last_pipeline_timings(ctx, &timings) == 0) {
            if (timings.valid_fields & AICORE_TIMING_E2E) {
                chunk.e2eMs = timings.e2e_ms;
                out->e2eMs += timings.e2e_ms;
            }
            if (timings.valid_fields & AICORE_TIMING_PREPROCESS) {
                chunk.preprocessMs = timings.preprocess_ms;
                out->preprocessMs += timings.preprocess_ms;
            }
            if (timings.valid_fields & AICORE_TIMING_INFERENCE) {
                chunk.inferenceMs = timings.inference_ms;
                out->inferenceMs += timings.inference_ms;
            }
            if (timings.valid_fields & AICORE_TIMING_POSTPROCESS) {
                chunk.postprocessMs = timings.postprocess_ms;
                out->postprocessMs += timings.postprocess_ms;
            }
        }
        if (ci == 0) {
            aicore_multi_view_recon_memory_info memory{};
            if (aicore_multi_view_recon_last_memory_info(ctx, &memory) == 0) {
                out->memory = memory;
            }
        }

        // ---- boundary fit: raw shared-frame points -> their aligned copy
        if (ci > 0) {
            const int prevEnd = starts[(size_t)ci - 1] +
                                std::min(K, n - starts[(size_t)ci - 1]);
            std::vector<float> src, dst;
            for (int g = st; g < prevEnd; ++g) {
                if (!view_points(ctx, arch, g - st, H, W, options.depthEdgeRtol,
                                 P, error))
                    return kError;
                const std::vector<float>& A = anchors[(size_t)g];
                if (A.size() != P.size()) continue;
                for (size_t k = 0; k < P.size(); k += 3) {
                    if (std::isfinite(P[k]) && std::isfinite(A[k])) {
                        src.insert(src.end(), &P[k], &P[k] + 3);
                        dst.insert(dst.end(), &A[k], &A[k] + 3);
                    }
                }
            }
            for (int g = st; g < prevEnd; ++g) anchors[(size_t)g].clear();
            size_t m = src.size() / 3;
            if (m > kMaxCorrespondences) {
                // Deterministic stride subsample (reproducible fits).
                const size_t step =
                        (m + kMaxCorrespondences - 1) / kMaxCorrespondences;
                size_t w = 0;
                for (size_t k = 0; k < m; k += step, ++w) {
                    std::memmove(&src[w * 3], &src[k * 3], 3 * sizeof(float));
                    std::memmove(&dst[w * 3], &dst[k * 3], 3 * sizeof(float));
                }
                m = w;
                src.resize(m * 3);
                dst.resize(m * 3);
            }
            Sim3& s = chunk.toGlobal;
            if (m < 3 ||
                MultiViewReconGeometry::robust_sim3(src.data(), dst.data(), m,
                                                    &s.s, s.R, s.t) != 0) {
                set_error(error, "chunk " + std::to_string(ci) +
                                         ": shared frames give no usable "
                                         "Sim3 anchor (" +
                                         std::to_string(m) + " pixels)");
                return kError;
            }
            std::vector<float> res(m);
            for (size_t k = 0; k < m; ++k) {
                float p[3];
                MultiViewReconGeometry::apply_sim3(s.R, s.t, s.s, &src[k * 3],
                                                   1, p);
                res[k] = std::sqrt(
                        (p[0] - dst[k * 3]) * (p[0] - dst[k * 3]) +
                        (p[1] - dst[k * 3 + 1]) * (p[1] - dst[k * 3 + 1]) +
                        (p[2] - dst[k * 3 + 2]) * (p[2] - dst[k * 3 + 2]));
            }
            std::nth_element(res.begin(), res.begin() + m / 2, res.end());
            chunk.correspondences = m;
            chunk.residualMedian = res[m / 2];
        }

        // ---- LoopMap decoded passes: capture every decoded pass while the
        // chunk's context still holds all pass outputs, then restore the
        // primary K_stop selection before the emit section below. ----
        if (options.captureLoopPasses && chunk.loopPassCount > 0) {
            const size_t plane = (size_t)H * W;
            const int32_t passCount = chunk.loopPassCount;
            const int stopStep = aicore_multi_view_recon_result_stop_step(ctx);
            const int32_t passStride =
                    aicore_multi_view_recon_result_pose_stride(ctx);
            std::vector<uint8_t> passEdge((size_t)H * W, 0);
            for (int32_t pi = 0; pi < passCount; ++pi) {
                const int step =
                        aicore_multi_view_recon_result_loop_pass_step(ctx, pi);
                if (step <= 0 ||
                    aicore_multi_view_recon_result_select_loop_pass(ctx, pi) !=
                            0) {
                    continue;
                }
                LoopPass* pass = nullptr;
                for (LoopPass& candidate : out->loopPasses) {
                    if (candidate.step == step) {
                        pass = &candidate;
                        break;
                    }
                }
                if (pass == nullptr) {
                    out->loopPasses.emplace_back();
                    pass = &out->loopPasses.back();
                    pass->step = step;
                    pass->isStop = step == stopStep;
                    pass->cameraToWorld.assign((size_t)n * 16, kNaN);
                    pass->intrinsics.assign((size_t)n * 4, kNaN);
                    pass->depth.assign((size_t)n * plane, kNaN);
                    pass->points.assign((size_t)n * plane * 3, kNaN);
                    pass->previewXyz.resize((size_t)n);
                    pass->previewRgb.resize((size_t)n);
                    for (size_t ti = 0; ti < chunk.loopTimingSteps.size();
                         ++ti) {
                        if (chunk.loopTimingSteps[ti] == step &&
                            ti < chunk.loopPassMs.size()) {
                            pass->passMs = chunk.loopPassMs[ti];
                            break;
                        }
                    }
                }
                const float* passPoints =
                        aicore_multi_view_recon_result_points(ctx);
                const float* passDepth =
                        aicore_multi_view_recon_result_depth(ctx);
                const float* passC2w =
                        aicore_multi_view_recon_result_camera_to_world(ctx);
                const float* passPose =
                        aicore_multi_view_recon_result_pose(ctx);
                const float* passIntr =
                        aicore_multi_view_recon_result_intrinsics(ctx);
                for (int i = 0; i < count; ++i) {
                    const int g = st + i;
                    if (covered[(size_t)g]) continue;
                    const Rect r = valid_rect(ctx, i, H, W);
                    float raw[16];
                    bool haveC2w = false;
                    if (passC2w != nullptr) {
                        std::memcpy(raw, passC2w + (size_t)i * 16,
                                    16 * sizeof(float));
                        haveC2w = true;
                    } else if (passPose != nullptr && passStride == 9) {
                        MultiViewReconGeometry::pose_enc_to_c2w(
                                passPose + (size_t)i * 9, raw);
                        haveC2w = true;
                    } else if (passPose != nullptr && passStride == 16) {
                        std::memcpy(raw, passPose + (size_t)i * 16,
                                    16 * sizeof(float));
                        haveC2w = true;
                    }
                    if (haveC2w) {
                        float* dst = &pass->cameraToWorld[(size_t)g * 16];
                        MultiViewReconGeometry::sim3_apply_c2w(chunk.toGlobal,
                                                               raw, dst);
                    }
                    if (passIntr != nullptr) {
                        std::memcpy(&pass->intrinsics[(size_t)g * 4],
                                    passIntr + (size_t)i * 4,
                                    4 * sizeof(float));
                    } else if (passPose != nullptr && passStride == 9) {
                        float k[4];
                        MultiViewReconGeometry::fov_to_intrinsics(
                                passPose[(size_t)i * 9 + 7],
                                passPose[(size_t)i * 9 + 8], W, H, k);
                        std::memcpy(&pass->intrinsics[(size_t)g * 4], k,
                                    4 * sizeof(float));
                    }
                    if (passDepth != nullptr) {
                        const float* sd = passDepth + (size_t)i * plane;
                        float* dd = &pass->depth[(size_t)g * plane];
                        for (size_t q = 0; q < plane; ++q) {
                            dd[q] = std::isfinite(sd[q])
                                            ? sd[q] * chunk.toGlobal.s
                                            : kNaN;
                        }
                    }
                    if (options.depthEdgeRtol > 0.0f && passDepth != nullptr) {
                        MultiViewReconGeometry::depth_edge_mask(
                                passDepth + (size_t)i * plane, H, W,
                                options.depthEdgeRtol, passEdge.data());
                    } else {
                        std::fill(passEdge.begin(), passEdge.end(), uint8_t(0));
                    }
                    std::vector<float>& pv = pass->previewXyz[(size_t)g];
                    std::vector<uint8_t>& pc = pass->previewRgb[(size_t)g];
                    if (passPoints != nullptr) {
                        float* dp = &pass->points[(size_t)g * plane * 3];
                        const float* sp = passPoints + (size_t)i * plane * 3;
                        for (size_t q = 0; q < plane; ++q) {
                            float pt[3] = {sp[q * 3 + 0], sp[q * 3 + 1],
                                           sp[q * 3 + 2]};
                            if (!std::isfinite(pt[0]) ||
                                !std::isfinite(pt[1]) ||
                                !std::isfinite(pt[2])) {
                                continue;
                            }
                            MultiViewReconGeometry::apply_sim3(
                                    chunk.toGlobal.R, chunk.toGlobal.t,
                                    chunk.toGlobal.s, pt, 1, pt);
                            dp[q * 3 + 0] = pt[0];
                            dp[q * 3 + 1] = pt[1];
                            dp[q * 3 + 2] = pt[2];
                        }
                        for (int y = r.y0; y < r.y0 + r.h; ++y) {
                            for (int x = r.x0; x < r.x0 + r.w; ++x) {
                                const size_t idx = (size_t)y * W + x;
                                if (passEdge[idx]) continue;
                                const float* pt = &dp[idx * 3];
                                if (!std::isfinite(pt[0])) continue;
                                uint8_t rgb[3] = {128, 128, 128};
                                if (views != nullptr) {
                                    sample_rgb(views[g], r, x, y, rgb);
                                }
                                pv.insert(pv.end(), pt, pt + 3);
                                pc.insert(pc.end(), rgb, rgb + 3);
                            }
                        }
                    }
                }
            }
            int32_t primaryIndex = 0;
            for (int32_t pi = 0; pi < passCount; ++pi) {
                if (aicore_multi_view_recon_result_loop_pass_step(ctx, pi) ==
                    stopStep) {
                    primaryIndex = pi;
                    break;
                }
            }
            aicore_multi_view_recon_result_select_loop_pass(ctx, primaryIndex);
        }

        // ---- emit: each global view once, from its first covering chunk
        const float* conf = aicore_multi_view_recon_result_conf(ctx);
        const float* pose = aicore_multi_view_recon_result_pose(ctx);
        const int32_t stride = aicore_multi_view_recon_result_pose_stride(ctx);
        const size_t plane = (size_t)H * W;
        const int nextStart = ci + 1 < nc ? starts[(size_t)ci + 1] : n;
        const ChunkView cv{ctx, ci, nc, st, count};
        const bool posed = pose != nullptr && (stride == 9 || stride == 16);
        chunk.centers.assign((size_t)count * 3, kNaN);
        for (int i = 0; i < count; ++i) {
            const int g = st + i;
            const bool first = !covered[(size_t)g];
            const bool wantCloud = first && options.buildCloud;
            const bool wantFrames = first && keepFrames;
            const bool wantAnchor = ci + 1 < nc && g >= nextStart;
            if (wantCloud || wantFrames || wantAnchor) {
                if (!view_points(ctx, arch, i, H, W, options.depthEdgeRtol, P,
                                 error))
                    return kError;
                apply_to_finite(chunk.toGlobal, P);
            }
            if (wantFrames) {
                std::vector<float>& fp = out->framePoints[(size_t)g];
                std::vector<float>& fc = out->frameConf[(size_t)g];
                const float* vc =
                        conf != nullptr ? conf + (size_t)i * plane : nullptr;
                const float* local =
                        aicore_multi_view_recon_result_local_points(ctx);
                const Rect r = valid_rect(ctx, i, H, W);
                if (arch == "pi4" && vc != nullptr && local != nullptr) {
                    // Official Pi4 per-frame record (pi4/io.py _save_preview /
                    // _save_viewer): the points stay untouched (no depth-edge
                    // NaN) and the display confidence is
                    // geometry_confidence(...) = 0 on invalid pixels and
                    // depth-normal edges; the viewer filters on it.
                    if (!view_points(ctx, arch, i, H, W, 0.0f, fp, error))
                        return kError;
                    apply_to_finite(chunk.toGlobal, fp);
                    fc.assign(plane, 0.0f);
                    std::vector<uint8_t> zero(plane, 0);
                    MultiViewReconGeometry::geometry_confidence_zero_mask(
                            local + (size_t)i * plane, vc, H, W, zero.data());
                    for (int y = r.y0; y < r.y0 + r.h; ++y) {
                        for (int x = r.x0; x < r.x0 + r.w; ++x) {
                            const size_t idx = (size_t)y * W + x;
                            fc[idx] = zero[idx] ? 0.0f : vc[idx];
                        }
                    }
                } else {
                    fp = P;
                    // Confidence-less architectures (LoopMap): keep
                    // frameConf empty instead of a NaN-filled array; BA
                    // treats an absent confidence map as the official
                    // confidence-less rule, while a non-empty NaN array
                    // would reject every sampled pixel.
                    fc.clear();
                    if (vc != nullptr) {
                        fc.assign(plane, kNaN);
                        for (int y = r.y0; y < r.y0 + r.h; ++y) {
                            std::memcpy(&fc[(size_t)y * W + r.x0],
                                        vc + (size_t)y * W + r.x0,
                                        (size_t)r.w * sizeof(float));
                        }
                    }
                }
            }
            if (wantCloud) {
                const Rect r = valid_rect(ctx, i, H, W);
                const float* vc =
                        conf != nullptr ? conf + (size_t)i * plane : nullptr;
                cloud.populationOffset[(size_t)g] = cloud.confPopulation.size();
                for (int y = r.y0; y < r.y0 + r.h; ++y) {
                    for (int x = r.x0; x < r.x0 + r.w; ++x) {
                        const size_t idx = (size_t)y * W + x;
                        const float c = vc != nullptr ? vc[idx] : 0.0f;
                        if (vc != nullptr && std::isfinite(c))
                            cloud.confPopulation.push_back(c);
                        const float* p = &P[idx * 3];
                        if (!std::isfinite(p[0])) continue;
                        // A NaN confidence cannot be ranked by any rule.
                        if (vc != nullptr && !std::isfinite(c)) continue;
                        uint8_t rgb[3] = {128, 128, 128};
                        if (views != nullptr) {
                            sample_rgb(views[g], r, x, y, rgb);
                        }
                        cloud.xyz.insert(cloud.xyz.end(), p, p + 3);
                        cloud.rgb.insert(cloud.rgb.end(), rgb, rgb + 3);
                        if (vc != nullptr) cloud.conf.push_back(c);
                        cloud.view.push_back(g);
                    }
                }
                cloud.populationOffset[(size_t)g + 1] =
                        cloud.confPopulation.size();
            } else if (!first && options.buildCloud && conf != nullptr) {
                const Rect r = valid_rect(ctx, i, H, W);
                const float* vc = conf + (size_t)i * plane;
                for (int y = r.y0; y < r.y0 + r.h; ++y) {
                    for (int x = r.x0; x < r.x0 + r.w; ++x) {
                        const float c = vc[(size_t)y * W + x];
                        if (std::isfinite(c))
                            cloud.overlapConfPopulation.push_back(c);
                    }
                }
            }
            if (wantAnchor) anchors[(size_t)g] = P;
            // Chunk-frame pose of every view (shared ones too: the
            // per-chunk reference anchor fits all of a chunk's centers).
            // LoopMap publishes the official camera-to-world separately;
            // prefer it over re-decoding pose_enc so the cameras match the
            // upstream runtime exactly.
            const float* officialC2w =
                    aicore_multi_view_recon_result_camera_to_world(ctx);
            float raw[16];
            if (officialC2w != nullptr) {
                std::memcpy(raw, officialC2w + (size_t)i * 16,
                            16 * sizeof(float));
            } else if (posed && stride == 9) {
                MultiViewReconGeometry::pose_enc_to_c2w(pose + (size_t)i * 9,
                                                        raw);
            } else if (posed) {
                std::memcpy(raw, pose + (size_t)i * 16, 16 * sizeof(float));
            }
            if (posed) {
                float* ctr = &chunk.centers[(size_t)i * 3];
                ctr[0] = raw[3];
                ctr[1] = raw[7];
                ctr[2] = raw[11];
            }
            if (!first) continue;
            covered[(size_t)g] = 1;
            if (options.captureLoopPasses && arch == "loopmap") {
                if (out->processedImages.size() != (size_t)n) {
                    out->processedImages.resize((size_t)n);
                }
                if (views != nullptr) {
                    processedRgbGrid(views[g], ctx, i, H, W,
                                     &out->processedImages[(size_t)g]);
                }
            }
            float* c2w = &out->c2w[(size_t)g * 16];
            const float* intr = aicore_multi_view_recon_result_intrinsics(ctx);
            if (intr != nullptr) {
                // MoGe-2/MoGe-3 (pose-less) and LoopMap publish pixel
                // pinhole intrinsics directly; use them verbatim.
                const float* k = intr + (size_t)i * 4;
                out->focalPx[(size_t)g] = k[0];
                for (int c = 0; c < 4; ++c)
                    out->intrinsics[(size_t)g * 4 + c] = k[c];
            } else if (posed && stride == 9) {
                const float* row = pose + (size_t)i * 9;
                float k[4];
                MultiViewReconGeometry::fov_to_intrinsics(row[7], row[8], W, H,
                                                          k);
                out->focalPx[(size_t)g] = k[0];
                for (int c = 0; c < 4; ++c)
                    out->intrinsics[(size_t)g * 4 + c] = k[c];
            }
            if (posed) {
                MultiViewReconGeometry::sim3_apply_c2w(chunk.toGlobal, raw,
                                                       c2w);
            }
            if (hook) hook(cv, i, g);
        }

        // Scene-level scalars belong to the global frame = chunk 0's frame.
        if (ci == 0) {
            if (const float* scale =
                        aicore_multi_view_recon_result_scale(ctx)) {
                out->hasMetricScale = true;
                out->metricScale = scale[0];
            }
            int32_t dim = 0;
            const float* emb =
                    aicore_multi_view_recon_result_text_embedding(ctx, &dim);
            if (emb != nullptr && dim > 0) {
                out->textEmbedding.assign(emb, emb + dim);
            }
            // Tracking outputs of the (only) pass; chunk 0's toGlobal is
            // the identity, so the copies already sit in the global frame.
            const size_t nv = (size_t)n * plane;
            if (const float* t = aicore_multi_view_recon_result_tracks(ctx))
                out->tracks.assign(t, t + nv * 2);
            if (const float* v = aicore_multi_view_recon_result_visibility(ctx))
                out->visibility.assign(v, v + nv);
            if (const float* c = aicore_multi_view_recon_result_track_conf(ctx))
                out->trackConf.assign(c, c + nv);
            if (const float* d =
                        aicore_multi_view_recon_result_dynamic_mask(ctx))
                out->dynamicMask.assign(d, d + nv);
            if (const float* t3 =
                        aicore_multi_view_recon_result_tracks_3d(ctx)) {
                out->tracks3d.assign(t3, t3 + nv * 3);
                apply_to_finite(chunk.toGlobal, out->tracks3d);
            }
            out->tracking = !out->tracks.empty();
        }
        out->chunks.push_back(chunk);
    }
    if (!out->chunks.empty()) {
        const Chunk& c0 = out->chunks.front();
        if (c0.loopPassCount > 0) {
            out->loopStopStep = c0.loopStopStep;
            out->loopStopped = c0.loopStopped;
            out->loopExecutedSteps = c0.loopExecutedSteps;
            out->loopSignals = c0.loopSignals;
            out->loopTimingSteps = c0.loopTimingSteps;
            out->loopPassMs = c0.loopPassMs;
        }
    }
    if (!out->loopPasses.empty()) {
        std::sort(out->loopPasses.begin(), out->loopPasses.end(),
                  [](const LoopPass& a, const LoopPass& b) {
                      return a.step < b.step;
                  });
        const size_t passCount = out->loopPasses.size();
        const size_t perPassBudget = std::max<size_t>(
                200000, 4000000 / std::max<size_t>(1, passCount));
        for (LoopPass& pass : out->loopPasses) {
            size_t total = 0;
            for (const auto& view : pass.previewXyz) total += view.size() / 3;
            if (total <= perPassBudget) continue;
            const double scale = double(perPassBudget) / double(total);
            size_t remaining = perPassBudget;
            for (size_t vi = 0; vi < pass.previewXyz.size(); ++vi) {
                std::vector<float>& xyz = pass.previewXyz[vi];
                std::vector<uint8_t>& rgb = pass.previewRgb[vi];
                const size_t npts = xyz.size() / 3;
                if (npts == 0) continue;
                size_t quota =
                        vi + 1 == pass.previewXyz.size()
                                ? remaining
                                : std::min(remaining,
                                           size_t(std::llround(double(npts) *
                                                               scale)));
                quota = std::min(quota, npts);
                remaining -= quota;
                if (quota >= npts) continue;
                if (quota == 0) {
                    xyz.clear();
                    rgb.clear();
                    continue;
                }
                std::vector<float> nxyz(quota * 3);
                std::vector<uint8_t> nrgb(quota * 3);
                for (size_t ki = 0; ki < quota; ++ki) {
                    const size_t src = (ki * npts) / quota;
                    std::memcpy(&nxyz[ki * 3], &xyz[src * 3],
                                3 * sizeof(float));
                    std::memcpy(&nrgb[ki * 3], &rgb[src * 3], 3);
                }
                xyz.swap(nxyz);
                rgb.swap(nrgb);
            }
        }
    }
    if (options.bundleAdjust) {
        MultiViewReconBundleAdjust::Options baOptions =
                options.bundleAdjustOptions;
        if (!baOptions.cancelled && cancel) baOptions.cancelled = cancel;
        out->ba = run_bundle_adjustment(*out, baOptions);
    }
    return kOk;
}

FilterReport filter_scene(Cloud& cloud,
                          const std::string& arch,
                          const FilterOptions& o,
                          bool metricFrame) {
    FilterReport rep;
    const size_t n = cloud.size();
    rep.input = n;
    const bool hasConf = !cloud.conf.empty();
    const std::vector<float>& pop = cloud.confPopulation;
    // keep(c, view): the per-architecture official confidence rule.
    std::function<bool(float, int32_t)> keep;
    rep.confFloor = kNaN;
    if (!hasConf) {
        rep.rule = "none";
        keep = [](float, int32_t) { return true; };
    } else if (arch == "mapanything") {
        // MapAnything inference.py: PER VIEW, threshold =
        // torch.quantile(conf[view], p/100) over the whole view, keep
        // conf > threshold (strict).
        rep.rule = "percentile/view";
        const std::vector<size_t>& off = cloud.populationOffset;
        std::vector<float> thr(off.empty() ? 0 : off.size() - 1, kNaN);
        for (size_t g = 0; g < thr.size(); ++g) {
            if (off[g + 1] > off[g]) {
                thr[g] = MultiViewReconGeometry::percentile_value(
                        pop.data() + off[g], off[g + 1] - off[g], o.minConf);
            }
        }
        keep = [thr](float c, int32_t v) {
            return (size_t)v < thr.size() && c > thr[(size_t)v];
        };
    } else if (arch == "vggt_omega" || arch == "vggt" || arch == "dust3r") {
        // 1+exp confidences: floor max(2, p) + normalized (c-1)/c gate.
        rep.rule = "floor+normalized";
        float floor;
        if (cloud.overlapConfPopulation.empty()) {
            floor = MultiViewReconGeometry::official_conf_floor(
                    pop.data(), pop.size(), o.confPercentile);
        } else {
            std::vector<float> all(pop);
            all.insert(all.end(), cloud.overlapConfPopulation.begin(),
                       cloud.overlapConfPopulation.end());
            floor = MultiViewReconGeometry::official_conf_floor(
                    all.data(), all.size(), o.confPercentile);
        }
        rep.confFloor = floor;
        const float minConf = o.minConf;
        keep = [floor, minConf](float c, int32_t) {
            if (!(c >= floor)) return false;
            if (minConf <= 0.0f) return true;
            const float cn = c > 1.0f ? (c - 1.0f) / c : 0.0f;
            return cn >= minConf;
        };
    } else if (arch == "pi3" || arch == "pi3x") {
        // Pi3 publishes raw logits: the official rule is sigmoid(c) > t.
        // A >= 2 floor has no meaning on a logit scale.
        rep.rule = "sigmoid";
        const float minConf = o.minConf;
        keep = [minConf](float c, int32_t) {
            return MultiViewReconGeometry::sigmoid(c) > minConf;
        };
    } else if (arch == "pi4") {
        // Pi4 publishes sigmoid probabilities: the official preview keeps
        // confidence >= 0.05 (pi4/io.py _save_preview). Its
        // geometry_confidence edge/validity zeroing is applied to the
        // per-frame record in run(); the merged cloud keeps the shared
        // depth-edge NaN gate.
        rep.rule = "threshold";
        const float minConf = o.minConf;
        keep = [minConf](float c, int32_t) { return c >= minConf; };
    } else {
        rep.ok = false;
        rep.rule = "unknown architecture '" + arch + "'";
        return rep;
    }

    size_t w = 0;
    for (size_t k = 0; k < n; ++k) {
        if (hasConf && !keep(cloud.conf[k], cloud.view[k])) continue;
        if (w != k) {
            std::memcpy(&cloud.xyz[w * 3], &cloud.xyz[k * 3],
                        3 * sizeof(float));
            std::memcpy(&cloud.rgb[w * 3], &cloud.rgb[k * 3], 3);
            if (hasConf) cloud.conf[w] = cloud.conf[k];
            cloud.view[w] = cloud.view[k];
        }
        ++w;
    }
    cloud.xyz.resize(w * 3);
    cloud.rgb.resize(w * 3);
    if (hasConf) cloud.conf.resize(w);
    cloud.view.resize(w);
    rep.kept = w;

    // 0.02 is a metric length: meaningless in a normalised, scale-free frame.
    if (metricFrame && o.voxelSize > 0.0f && w > 0) {
        std::vector<float> zeros;
        const float* cf = cloud.conf.data();
        if (!hasConf) {
            zeros.assign(w, 0.0f);
            cf = zeros.data();
        }
        rep.fused = MultiViewReconGeometry::conf_priority_voxel_indices(
                cloud.xyz.data(), cf, w, o.voxelSize);
        rep.voxelApplied = true;
    }
    return rep;
}

void transform_result(Result& r, const Sim3& s) {
    MultiViewReconGeometry::apply_sim3(s.R, s.t, s.s, r.cloud.xyz.data(),
                                       r.cloud.xyz.size() / 3,
                                       r.cloud.xyz.data());
    for (size_t v = 0; v * 16 < r.c2w.size(); ++v) {
        float* c = &r.c2w[v * 16];
        if (std::isfinite(c[0]))
            MultiViewReconGeometry::sim3_apply_c2w(s, c, c);
    }
    for (Chunk& c : r.chunks) {
        c.toGlobal = MultiViewReconGeometry::sim3_compose(s, c.toGlobal);
    }
    apply_to_finite(s, r.tracks3d);
    for (std::vector<float>& P : r.framePoints) apply_to_finite(s, P);
    const size_t plane = (size_t)r.width * r.height;
    for (LoopPass& pass : r.loopPasses) {
        for (int v = 0; v < r.views; ++v) {
            transform_loop_pass_view(pass, (size_t)v, plane, s);
        }
    }
}

namespace {

// One robust Horn Sim3 src -> dst (m pairs) plus its acceptance gate.
bool fit_reference(const std::vector<float>& src,
                   const std::vector<float>& dst,
                   ReferenceAnchor::ChunkFit* fit,
                   std::string* error) {
    const size_t m = src.size() / 3;
    if (m < 3) {
        set_error(error, std::to_string(m) +
                                 " posed views have a reference center; the "
                                 "Sim3 needs at least 3");
        return false;
    }
    Sim3& s = fit->sim3;
    if (MultiViewReconGeometry::robust_sim3(src.data(), dst.data(), m, &s.s,
                                            s.R, s.t) != 0) {
        set_error(error, "degenerate reference-center fit");
        return false;
    }
    std::vector<float> res(m);
    for (size_t k = 0; k < m; ++k) {
        float p[3];
        MultiViewReconGeometry::apply_sim3(s.R, s.t, s.s, &src[k * 3], 1, p);
        res[k] = std::sqrt((p[0] - dst[k * 3]) * (p[0] - dst[k * 3]) +
                           (p[1] - dst[k * 3 + 1]) * (p[1] - dst[k * 3 + 1]) +
                           (p[2] - dst[k * 3 + 2]) * (p[2] - dst[k * 3 + 2]));
    }
    fit->pairs = (int)m;
    fit->residualMedian = MultiViewReconGeometry::median(std::move(res));
    // Centers fix the rotation about their principal axis only through
    // their spread across it: sqrt(lambda2) of the reference covariance.
    // When that spread is no larger than the fit residual (the noise of
    // the centers), the roll about a near-straight trajectory is noise and
    // the Sim3 would silently tilt the whole scene - refuse it.
    {
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (size_t k = 0; k < m; ++k)
            mean += Eigen::Vector3d(dst[k * 3], dst[k * 3 + 1], dst[k * 3 + 2]);
        mean /= double(m);
        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        for (size_t k = 0; k < m; ++k) {
            const Eigen::Vector3d d =
                    Eigen::Vector3d(dst[k * 3], dst[k * 3 + 1],
                                    dst[k * 3 + 2]) -
                    mean;
            cov += d * d.transpose();
        }
        cov /= double(m);
        // Ascending eigenvalues: [1] is the middle one (lambda2).
        const Eigen::Vector3d ev =
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(
                        cov, Eigen::EigenvaluesOnly)
                        .eigenvalues();
        fit->crossSpread = (float)std::sqrt(std::max(ev[1], 0.0));
    }
    if (!(fit->crossSpread > fit->residualMedian)) {
        set_error(error,
                  "the reference centers are (nearly) collinear: spread "
                  "across their main axis " +
                          std::to_string(fit->crossSpread) +
                          " <= median fit residual " +
                          std::to_string(fit->residualMedian) +
                          ", so the rotation about that axis is "
                          "undetermined; add reference positions off the "
                          "line");
        return false;
    }
    return true;
}

// upstream e2e_full_scene.py --align gt: each chunk -> reference on its own.
// All-or-nothing: false (result untouched, *why set) unless every chunk
// passes fit_reference.
bool anchor_per_chunk(Result& r,
                      const std::vector<float>& refCenters,
                      ReferenceAnchor* a,
                      std::string* why) {
    const size_t nc = r.chunks.size();
    std::vector<ReferenceAnchor::ChunkFit> fits(nc);
    for (size_t ci = 0; ci < nc; ++ci) {
        const Chunk& c = r.chunks[ci];
        std::vector<float> src, dst;
        for (int i = 0; i < c.count; ++i) {
            const size_t g = (size_t)(c.start + i);
            if ((size_t)i * 3 + 3 > c.centers.size() ||
                g * 3 + 3 > refCenters.size())
                break;
            const float* ctr = &c.centers[(size_t)i * 3];
            const float* ref = &refCenters[g * 3];
            if (!finite3(ctr) || !finite3(ref)) continue;
            src.insert(src.end(), ctr, ctr + 3);
            dst.insert(dst.end(), ref, ref + 3);
        }
        std::string error;
        if (!fit_reference(src, dst, &fits[ci], &error)) {
            *why = "chunk " + std::to_string(ci) + " (frames " +
                   std::to_string(c.start) + ".." +
                   std::to_string(c.start + c.count - 1) + "): " + error;
            return false;
        }
    }
    // Each view's cloud points and camera come from its first covering
    // chunk, already moved by that chunk's toGlobal: re-base them through
    // fit o toGlobal^-1 (chunk 0's toGlobal is the identity).
    std::vector<int> owner((size_t)r.views, -1);
    for (size_t ci = 0; ci < nc; ++ci) {
        const Chunk& c = r.chunks[ci];
        for (int i = 0; i < c.count; ++i) {
            const size_t g = (size_t)(c.start + i);
            if (g < owner.size() && owner[g] < 0) owner[g] = (int)ci;
        }
    }
    std::vector<Sim3> rebase(nc);
    for (size_t ci = 0; ci < nc; ++ci) {
        rebase[ci] = MultiViewReconGeometry::sim3_compose(
                fits[ci].sim3,
                MultiViewReconGeometry::sim3_inverse(r.chunks[ci].toGlobal));
    }
    Cloud& cloud = r.cloud;
    for (size_t k = 0; k < cloud.view.size(); ++k) {
        const int32_t v = cloud.view[k];
        if (v < 0 || (size_t)v >= owner.size() || owner[(size_t)v] < 0)
            continue;
        const Sim3& s = rebase[(size_t)owner[(size_t)v]];
        float* p = &cloud.xyz[k * 3];
        MultiViewReconGeometry::apply_sim3(s.R, s.t, s.s, p, 1, p);
    }
    std::vector<float> res;
    for (size_t g = 0; g < owner.size(); ++g) {
        if (owner[g] < 0 || g * 16 + 16 > r.c2w.size()) continue;
        float* M = &r.c2w[g * 16];
        if (!std::isfinite(M[0])) continue;
        MultiViewReconGeometry::sim3_apply_c2w(rebase[(size_t)owner[g]], M, M);
        if (g * 3 + 3 > refCenters.size()) continue;
        const float* ref = &refCenters[g * 3];
        if (!finite3(ref)) continue;
        const float d[3] = {M[3] - ref[0], M[7] - ref[1], M[11] - ref[2]};
        res.push_back(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
    }
    for (size_t ci = 0; ci < nc; ++ci) r.chunks[ci].toGlobal = fits[ci].sim3;
    const size_t plane = (size_t)r.width * r.height;
    for (LoopPass& pass : r.loopPasses) {
        for (size_t g = 0; g < owner.size(); ++g) {
            if (owner[g] < 0) continue;
            transform_loop_pass_view(pass, g, plane, rebase[(size_t)owner[g]]);
        }
    }

    a->perChunk = true;
    a->chunks = fits;
    a->sim3 = fits[0].sim3;
    a->pairs = (int)res.size();
    a->residualMedian = MultiViewReconGeometry::median(std::move(res));
    a->crossSpread = fits[0].crossSpread;
    for (const ReferenceAnchor::ChunkFit& f : fits)
        a->crossSpread = std::min(a->crossSpread, f.crossSpread);
    return true;
}

}  // namespace

bool anchor_to_reference(Result& r,
                         const std::vector<float>& refCenters,
                         ReferenceAnchor* anchor,
                         std::string* error) {
    ReferenceAnchor a;
    // After the bundle-adjustment stage the poses are globally consistent, so
    // the per-chunk re-basing (which reads the now-stale chunk-frame centers)
    // would undo it; fit the refined scene as a whole instead.
    if (r.chunks.size() > 1 && !r.posesRefined) {
        if (anchor_per_chunk(r, refCenters, &a, &a.perChunkRefused)) {
            if (anchor != nullptr) *anchor = a;
            return true;
        }
    }
    std::vector<float> src, dst;
    for (int v = 0; v < r.views; ++v) {
        if ((size_t)v * 16 + 16 > r.c2w.size() ||
            (size_t)v * 3 + 3 > refCenters.size())
            break;
        const float* M = &r.c2w[(size_t)v * 16];
        const float* g = &refCenters[(size_t)v * 3];
        if (!std::isfinite(M[3]) || !std::isfinite(M[7]) ||
            !std::isfinite(M[11]) || !finite3(g))
            continue;
        const float c[3] = {M[3], M[7], M[11]};
        src.insert(src.end(), c, c + 3);
        dst.insert(dst.end(), g, g + 3);
    }
    ReferenceAnchor::ChunkFit fit;
    if (!fit_reference(src, dst, &fit, error)) return false;
    a.sim3 = fit.sim3;
    a.pairs = fit.pairs;
    a.residualMedian = fit.residualMedian;
    a.crossSpread = fit.crossSpread;
    transform_result(r, a.sim3);
    if (anchor != nullptr) *anchor = a;
    return true;
}

bool write_ply(const std::string& path,
               const Cloud& cloud,
               const std::vector<size_t>* indices,
               const double* offset) {
    std::FILE* f = cloudViewer::utility::filesystem::FOpen(path, "wb");
    if (f == nullptr) return false;
    const size_t count = indices != nullptr ? indices->size() : cloud.size();
    const char* type = offset != nullptr ? "double" : "float";
    const int hn = std::fprintf(f,
                                "ply\n"
                                "format binary_little_endian 1.0\n"
                                "element vertex %zu\n"
                                "property %s x\n"
                                "property %s y\n"
                                "property %s z\n"
                                "property uchar red\n"
                                "property uchar green\n"
                                "property uchar blue\n"
                                "end_header\n",
                                count, type, type, type);
    bool ok = hn > 0;
    for (size_t k = 0; ok && k < count; ++k) {
        const size_t i = indices != nullptr ? (*indices)[k] : k;
        if (offset != nullptr) {
            const double p[3] = {cloud.xyz[i * 3] + offset[0],
                                 cloud.xyz[i * 3 + 1] + offset[1],
                                 cloud.xyz[i * 3 + 2] + offset[2]};
            ok = std::fwrite(p, sizeof(double), 3, f) == 3;
        } else {
            ok = std::fwrite(&cloud.xyz[i * 3], sizeof(float), 3, f) == 3;
        }
        ok = ok && std::fwrite(&cloud.rgb[i * 3], 1, 3, f) == 3;
    }
    return std::fclose(f) == 0 && ok;
}

}  // namespace MultiViewReconReconstruction
