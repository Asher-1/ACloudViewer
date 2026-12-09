// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Optional bundle-adjustment post-processing of a finished MultiViewRecon
// scene. Qt-free and AICore-free: it consumes plain arrays so the GUI worker
// and the headless command share ONE implementation, and it never owns an
// optimizer - the problem is handed to the repository's COLMAP adjuster
// (colmap::CreateDefaultBundleAdjuster, Caspar-first with a Ceres fallback).
//
// What it does, in order:
//   1. Intrinsics. Views whose model publishes a pinhole K (the vggt-family
//      pose_enc FoV pair) keep it. Every other architecture gets a robust
//      least-squares fx/fy fitted on its own camera-frame points with the
//      principal point at the dense-grid center; a view whose camera frame is
//      not pinhole-consistent (median reprojection residual above
//      maxIntrinsicsResidualPx) refuses the whole stage - a wrong K would
//      silently pull every pose.
//   2. Tracks. A grid of pixels is sampled per view (top confidences only)
//      and every sample is projected into every other view; a pair is linked
//      when the target's own depth agrees with the projected depth within
//      depthRtol. Union-find turns the links into tracks. pi4 reuses its
//      tracking head when the run produced one. dust3r publishes no pose, so
//      it fails closed.
//   3. Solve. The tracks become a colmap::Reconstruction (Pinhole cameras,
//      trivial rigs/frames) and the adjuster refines poses, points and
//      (optionally) the focal length.
//   4. Frame contract. BA is free to drift in its own gauge, so the refined
//      track points are mapped back onto their pre-BA positions with one
//      robust Horn Sim3. The refined poses therefore come back in the
//      scene's ORIGINAL frame and scale, which is what keeps the reference
//      anchor, the conf-priority voxel and the README "Output frame" table
//      unchanged.

#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace MultiViewReconBundleAdjust {

struct Options {
    /** Pixel stride of the sampling grid. Raised automatically until the
     *  sampled pixel count fits maxSamples. */
    int gridStride = 6;
    /** Cross-view depth agreement: |z_target - z_projected| / z_projected. */
    float depthRtol = 0.02f;
    /** Sampling keeps only the top (100 - confPercentile)% of each view's
     *  finite confidences. Architecture-agnostic: every family publishes a
     *  different confidence scale, so a raw threshold would mean nothing. */
    float confPercentile = 50.0f;
    /** Observations a track needs to enter the problem. */
    int minTrackLength = 3;
    /** Upper bounds: sampled pixels and materialized tracks. A 3-view track
     *  contributes 6 residuals for 3 point parameters, so a problem built
     *  from a few thousand tracks is under-determined and the solver wanders;
     *  these defaults keep the residual/parameter ratio comfortable on a
     *  normal multi-view scene. */
    int maxSamples = 200000;
    int maxTracks = 50000;
    /** Ceres solver iterations (Caspar uses its own solver_iter_max). */
    int maxIterations = 100;
    /** Refine the focal length. Off by default: a feed-forward model's
     *  intrinsics are either published (vggt-family FoV) or fitted from its
     *  own camera frame, so they are already self-consistent, and focal and
     *  depth are strongly coupled (the bas-relief ambiguity) - on a narrow
     *  or weakly-3D scene a free focal can drift to a wrong sign. Poses and
     *  points alone carry the accuracy win. */
    bool refineFocalLength = false;
    bool refinePrincipalPoint = false;
    bool refinePoints3D = true;
    /** Caspar first when the build and the device allow it. The Caspar adapter
     *  has no FixGauge, so the stage pins one camera pose for that attempt
     *  (the remaining global scale is absorbed by the Sim3 back-alignment). A
     *  Caspar refusal OR a Caspar solution the fail-closed guards reject
     *  rebuilds the problem from the model's own solution and retries on
     *  Ceres. */
    bool preferCaspar = true;
    /** Refuse the stage when a fitted K cannot explain the camera frame. */
    float maxIntrinsicsResidualPx = 2.0f;
    /** Cooperative cancellation, polled once per solver iteration. */
    std::function<bool()> cancelled;
};

/** One view's dense geometry, borrowed for the call. */
struct View {
    /** H*W*3 scene-frame points; NaN = no point at that pixel. */
    const float* points = nullptr;
    /** H*W confidence; nullptr when the model publishes none. */
    const float* conf = nullptr;
    /** Row-major camera-TO-world 4x4 in the scene frame. */
    float c2w[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    /** fx, fy, cx, cy over the dense grid; non-finite or non-positive fx/fy
     *  means "no published intrinsics - fit them from the points". */
    float K[4] = {0, 0, 0, 0};
    /** pi4 tracking head: H*W*2 (x, y) of THIS view's pixel for query-frame
     *  pixel (xq, yq) and its H*W visibility probability. Both null when the
     *  run produced no tracking output. */
    const float* tracks = nullptr;
    const float* visibility = nullptr;
};

struct Report {
    bool attempted = false;
    bool ok = false;
    std::string backend;  // "caspar" | "ceres"
    std::string gauge;    // "two_cams_from_world"
    std::string message;  // refusal / failure reason
    int views = 0;
    int posedViews = 0;
    int fittedIntrinsics = 0;
    int gridStride = 0;
    int samples = 0;
    int tracks = 0;
    int observations = 0;
    /** Solver iterations as reported by the adjuster summary. The Caspar
     *  adapter only writes `num_residuals_reduced` and
     *  `total_time_in_seconds` into the shared summary and never fills its
     *  iteration vector, so this stays 0 on that backend; use elapsedMs and
     *  the RMSE pair to compare backends. */
    int iterations = 0;
    double initialRmsePx = 0.0;
    double finalRmsePx = 0.0;
    double maxFocalChangePct = 0.0;
    /** Scale of the BA-frame -> scene-frame Sim3 applied to the refined poses
     *  and to every re-lifted camera-frame point. */
    double alignScale = 1.0;
    double elapsedMs = 0.0;
};

/** False when the plugin was built without the reconstruction library; the
 *  dialog greys the toggle out and the headless command reports the reason. */
bool available();

/** Human-readable reason when available() is false. */
const char* unavailableReason();

/** Refine the poses and intrinsics of \p views.
 *
 *  On ok == false nothing is written to \p outC2w / \p outK and \p error says
 *  why. On ok == true \p outC2w (views*16, row-major camera-TO-world) and
 *  \p outK (views*4) hold the refined values already mapped back into the
 *  scene's own frame; \p outK0 receives the intrinsics the stage started from
 *  (published or fitted), which the caller needs to recover each point's
 *  pixel before re-lifting it through the refined camera.
 *
 *  \p queryFrame is the view the tracking head tracked against (pi4). */
Report refine(int viewCount,
              int width,
              int height,
              const View* views,
              int queryFrame,
              const Options& options,
              float* outC2w,
              float* outK,
              float* outK0,
              std::string* error);

}  // namespace MultiViewReconBundleAdjust
