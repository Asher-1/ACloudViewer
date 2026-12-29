// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// The ONE scene-reconstruction driver shared by the GUI worker and the
// headless -MULTI_VIEW_RECONSTRUCT command: chunk planning, per-chunk
// typed inference, dense shared-frame Sim3 alignment, per-architecture
// cloud assembly and the official scene-wide filter stack. Qt-free; it
// consumes only the public AICore C ABI and MultiViewReconGeometry, so the two
// front ends cannot drift apart (they used to: the GUI streamed chunks while
// the headless path forced one pass).
//
// Frames: chunk 0's model frame is the global frame. Each later chunk is
// mapped into it by a robust Horn Sim3 fitted on DENSE per-pixel world
// points of the frames it shares with its predecessor, against those
// frames' already-aligned points (so the fit IS the chunk->global map; no
// chain composition error).

#pragma once

#include <aicore/image_view.h>
#include <aicore/multi_view_recon_capi.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "MultiViewReconBundleAdjust.h"
#include "MultiViewReconGeometry.h"

namespace MultiViewReconReconstruction {

struct Options {
    /** Views per forward. >= n: one pass (official semantics, best quality);
     *  otherwise a sliding window. Memory grows with the pass size (the
     *  vggt-omega family runs global attention over every view token); a
     *  pass the device cannot hold is halved automatically (see
     *  Result::framesPerPass), identically for every front end. */
    int maxFramesPerPass = 64;
    /** Frames shared by consecutive chunks (Sim3 anchors), clamped to
     *  [1, maxFramesPerPass - 1]. */
    int overlap = 2;
    /** Assemble the world-frame cloud (off: cameras/hook only). */
    bool buildCloud = true;
    /** Official depth_edge rtol (0 = off). */
    float depthEdgeRtol = 0.03f;
    /** pi4 dense motion tracking head (motion decoder + tracker + motion
     *  mask): every view is tracked against the query frame in ONE forward,
     *  so a tracking run is always a single pass. Other architectures
     *  ignore it. */
    bool tracking = false;
    int queryFrame = 0;
    /** Keep every view's dense global-frame points and raw confidence
     *  (Result::framePoints / frameConf) for the per-frame scene studio. */
    bool keepFramePoints = false;
    /** LoopMap decoded passes: capture every decoded pass's dense outputs,
     *  per-view cameras/intrinsics and a display-cloud sample for the
     *  iteration studio and the NPZ/GLB/COLMAP/trajectory exports. */
    bool captureLoopPasses = false;
    /** LoopMap only: capture the refinement-loop state (run_images_state)
     *  instead of run_images when the scene is a single chunk. The caller
     *  owns the returned handle and frees it with
     *  aicore_multi_view_recon_loop_state_free. */
    aicore_multi_view_recon_loop_state** captureLoopState = nullptr;
    /** LoopMap only: resume a captured/loaded loop state (resume_state) for
     *  one single-chunk forward. The context's max_steps/decode_steps define
     *  the new bound and decoded passes; \p views may be retained processed
     *  images used for preview colors only. */
    aicore_multi_view_recon_loop_state* resumeState = nullptr;
    /** Optional bundle-adjustment post-processing of the assembled scene.
     *  Off by default: the feed-forward models already publish a consistent
     *  solution, and a GPU BA is not automatically faster on small problems
     *  (COLMAP issue #2968). When on, the driver retains the per-frame dense
     *  points regardless of keepFramePoints and re-lifts every output
     *  through the refined cameras. */
    bool bundleAdjust = false;
    MultiViewReconBundleAdjust::Options bundleAdjustOptions;
    /** LoopMap per-refinement-pass progress, forwarded from the AICore
     *  context callback. chunk is the 0-based driver chunk index; step is
     *  1-based; signalRmse is the latent-token RMSE transition (< 0 when no
     *  signal was evaluated on that pass); endpoint marks the K_stop pass. */
    using LoopProgressHook = std::function<void(int chunk,
                                                int step,
                                                int maxSteps,
                                                double signalRmse,
                                                bool endpoint,
                                                double passMs,
                                                double elapsedMs)>;
    LoopProgressHook loopProgress;
};

/** World-frame cloud, one entry per point, in view order. */
struct Cloud {
    std::vector<float> xyz;     // 3 per point
    std::vector<uint8_t> rgb;   // 3 per point
    std::vector<float> conf;    // raw model confidence (empty: no conf head)
    std::vector<int32_t> view;  // global view index
    /** Percentile population: every finite raw confidence inside each
     *  view's valid rect, taken BEFORE mask/edge/finite-point removal —
     *  the population the official percentile is defined over. Views are
     *  emitted in ascending order, so view g owns
     *  [populationOffset[g], populationOffset[g+1]). */
    std::vector<float> confPopulation;
    std::vector<size_t> populationOffset;  // views + 1
    /** Streamed scenes: the same population of each view's LATER covering
     *  chunks (shared frames emit no points there). upstream
     *  e2e_full_scene.py takes the scene-wide floor percentile over every
     *  chunk's confidences, shared frames once per covering chunk. */
    std::vector<float> overlapConfPopulation;
    size_t size() const { return view.size(); }
};

// LoopMap loop-phase timings of one chunk, using the upstream loopmap-cli
// meta.json timing_ms keys.
struct LoopTiming {
    double buildGraphsMs = 0.0;
    double encodeMs = 0.0;
    double refineTotalMs = 0.0;
    double decodeTotalMs = 0.0;
    double inferenceTotalMs = 0.0;
};

struct Chunk {
    int start = 0;
    int count = 0;
    MultiViewReconGeometry::Sim3 toGlobal;
    size_t correspondences = 0;  // dense pixel pairs used by the fit
    float residualMedian = 0.0f;
    double e2eMs = 0.0;
    /** Model-side preprocessing time (image decode outside the driver is not
     *  included): upstream demo_slam reports this as part of load_seconds. */
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double postprocessMs = 0.0;
    /** count*3 camera centers of ALL the chunk's views (shared ones
     *  included) in the chunk's own model frame, before toGlobal; NaN for
     *  unposed views. The per-chunk reference anchor fits these. */
    std::vector<float> centers;
    /** LoopMap adaptive-stopping metadata of this chunk's forward (zero /
     *  empty for the other architectures): K_stop, whether the rule fired,
     *  the passes actually executed, the decoded passes actually retained and
     *  the evaluated transition signals. */
    int loopStopStep = 0;
    bool loopStopped = false;
    int loopExecutedSteps = 0;
    int loopPassCount = 0;
    std::vector<int> loopPassSteps;
    std::vector<float> loopSignals;
    LoopTiming loopTiming;
    /** Wall-clock ms of every executed refinement pass (execution order),
     *  aligned with loopTimingSteps. */
    std::vector<int> loopTimingSteps;
    std::vector<double> loopPassMs;
};

/** One decoded LoopMap refinement pass in the global result frame, same
 *  semantics as the upstream K<N>.npz: dense per-view geometry and cameras
 *  plus a per-view display-cloud sample (finite, edge-gated, source colors). */
struct LoopPass {
    int step = 0;
    bool isStop = false;
    // Per-view dense arrays in the global result frame: camera_to_world
    // views*16 row-major (NaN rows when missing), pixel intrinsics views*4
    // (fx, fy, cx, cy), depth views*H*W, points views*H*W*3.
    std::vector<float> cameraToWorld;
    std::vector<float> intrinsics;
    std::vector<float> depth;
    std::vector<float> points;
    // Per-global-view display cloud samples (xyz / rgb) used by the
    // iteration studio and the GLB export; empty for views not in this pass.
    std::vector<std::vector<float>> previewXyz;
    std::vector<std::vector<uint8_t>> previewRgb;
    double passMs = 0.0;
};

struct Result {
    std::string architecture;
    std::string device;
    int height = 0;
    int width = 0;
    int views = 0;
    int poseStride = 0;
    Cloud cloud;
    /** views*16 row-major camera-to-world in the global frame; NaN rows
     *  when the architecture publishes no pose (dust3r). */
    std::vector<float> c2w;
    /** views focal px over the dense grid; NaN when unknown (vggt-family
     *  pose_enc and MoGe-2/MoGe-3 result intrinsics carry them). */
    std::vector<float> focalPx;
    /** views*4 fx, fy, cx, cy over the dense grid; all-NaN rows when the
     *  architecture publishes no intrinsics (the BA stage fits them). */
    std::vector<float> intrinsics;
    std::vector<Chunk> chunks;
    /** Pass size asked for (clamped to the view count) and the one that
     *  ran. They differ only when the device refused the requested pass
     *  (aicore_multi_view_recon_run_images -3): the driver then halves it until
     *  the first chunk is admitted; memoryNotes holds each refusal. */
    int requestedFramesPerPass = 0;
    int framesPerPass = 0;
    std::vector<std::string> memoryNotes;
    bool hasMetricScale = false;  // mapanything / pi4: points already metric
    float metricScale = 1.0f;
    std::vector<float> textEmbedding;
    /** Options::tracking: the single pass's tracking outputs, in the global
     *  frame: tracks [views*H*W*2] = (x, y) pixel of query-frame pixel
     *  (x_q, y_q) in each view; visibility / trackConf / dynamicMask
     *  [views*H*W] probabilities; tracks3d [views*H*W*3] world points
     *  sampled at the tracks (NaN off-frame). Empty when tracking produced
     *  nothing (non-pi4 or fewer than 2 views). */
    bool tracking = false;
    int queryFrame = 0;
    std::vector<float> tracks;
    std::vector<float> visibility;
    std::vector<float> trackConf;
    std::vector<float> dynamicMask;
    std::vector<float> tracks3d;
    /** Options::keepFramePoints: per view, the dense global-frame points
     *  (H*W*3, NaN padded) and the per-pixel confidence (H*W, NaN outside
     *  the model's valid rect). pi4 follows pi4/io.py: the points keep their
     *  depth edges (no NaN gate) and frameConf is the official
     *  geometry_confidence (0 on invalid pixels and depth-normal edges); the
     *  other architectures publish the cloud's edge-gated points and raw
     *  confidence (an architecture without a confidence head leaves the
     *  per-view frameConf vector empty). */
    std::vector<std::vector<float>> framePoints;
    std::vector<std::vector<float>> frameConf;
    /** LoopMap decoded passes captured when Options::captureLoopPasses is on;
     *  ascending pass step. loopStopStep/loopStopped/loopSignals mirror the
     *  chunk metadata for the worker. processedImages holds one RGB8 grid
     *  (H*W*3) per view for the NPZ/COLMAP image export. */
    int loopStopStep = 0;
    bool loopStopped = false;
    int loopExecutedSteps = 0;
    std::vector<float> loopSignals;
    std::vector<int> loopTimingSteps;
    std::vector<double> loopPassMs;
    std::vector<LoopPass> loopPasses;
    std::vector<std::vector<uint8_t>> processedImages;
    /** Options::bundleAdjust: the stage's verdict. attempted stays false when
     *  the option was off; ok=false carries the refusal reason in message and
     *  leaves every other field of the result untouched. */
    MultiViewReconBundleAdjust::Report ba;
    /** True once the BA stage rewrote the poses: the per-chunk reference
     *  anchor must then fit the whole refined scene instead of re-basing
     *  every chunk from its own (now stale) chunk-frame centers. */
    bool posesRefined = false;
    double e2eMs = 0.0;
    /** Sum of the chunks' model-side preprocessing time. */
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double postprocessMs = 0.0;
    /** Runtime-measured memory facts of the largest forward pass (chunk 0):
     *  the backend buffers actually allocated for its geometry and the
     *  device free/total memory (valid_fields gates each field). */
    aicore_multi_view_recon_memory_info memory{};
};

struct ChunkView {
    aicore_multi_view_recon_ctx* ctx = nullptr;
    int chunkIndex = 0;
    int chunkCount = 0;
    int start = 0;
    int count = 0;
};

/** Called once per global view, by the first chunk that covers it, while
 *  that chunk's result is live in ctx (rasters, progress). */
using ViewHook =
        std::function<void(const ChunkView&, int chunkViewIdx, int globalIdx)>;
/** Called before each forward; false cancels the run. */
using ChunkGate = std::function<bool(int chunkIndex, int chunkCount)>;
/** Polled once per bundle-adjustment solver iteration; true cancels the
 *  stage (the stage then reports ok=false and the result stays untouched). */
using CancelGate = std::function<bool()>;
/** Called immediately when a pass is refused for device memory, before the
 *  halved pass is re-planned and run. */
using MemoryNoteHook = std::function<void(const std::string&)>;

enum Status { kOk = 0, kError = 1, kCancelled = 2 };

/** Run the whole scene. \p views are borrowed for the call. On kOk the
 *  ctx still holds the LAST chunk's typed result (the only chunk for a
 *  single pass — the raw-parity export relies on this). */
int run(aicore_multi_view_recon_ctx* ctx,
        const aicore_image_view* views,
        int n,
        const Options& options,
        Result* out,
        std::string* error,
        const ViewHook& hook = {},
        const ChunkGate& gate = {},
        const CancelGate& cancel = {},
        const MemoryNoteHook& memoryNote = {});

struct FilterOptions {
    /** mapanything: per-view percentile (e.g. 3 = drop the lowest 3% of
     *  each view); 1+exp families: normalized (c-1)/c gate; pi3/pi3x:
     *  sigmoid gate; pi4: direct probability gate (official 0.05). */
    float minConf = 0.0f;
    /** 1+exp families: scene-wide floor max(2, p<confPercentile>). */
    float confPercentile = 20.0f;
    /** Conf-priority voxel merge; applied only in a metric frame. */
    float voxelSize = 0.02f;
};

struct FilterReport {
    bool ok = true;
    std::string rule;  // "percentile/view" | "floor+normalized" | "sigmoid" |
                       // "threshold" | "none"
    float confFloor = 0.0f;  // scene floor; NaN when per-view or no floor
    size_t input = 0;
    size_t kept = 0;  // after the confidence rule
    bool voxelApplied = false;
    /** Ascending indices into the (compacted) cloud of the voxel
     *  survivors; meaningful only when voxelApplied. */
    std::vector<size_t> fused;
};

/** Official scene-wide filter. Compacts \p cloud in place to the
 *  confidence-kept points (the per-view population), then computes the
 *  fused voxel subset when \p metricFrame. Unknown architecture -> ok=false
 *  (fail closed rather than guess a confidence scale). */
FilterReport filter_scene(Cloud& cloud,
                          const std::string& architecture,
                          const FilterOptions& options,
                          bool metricFrame);

/** Move every global-frame output by \p s (cloud, cameras, chunk maps,
 *  tracks3d, frame points). */
void transform_result(Result& result, const MultiViewReconGeometry::Sim3& s);

struct ReferenceAnchor {
    MultiViewReconGeometry::Sim3
            sim3;                 // global (model) frame -> reference frame
    int pairs = 0;                // posed views with a reference center
    float residualMedian = 0.0f;  // |ref - sim3(center)|, reference units
    /** RMS spread of the reference centers across their main axis
     *  (sqrt of the middle covariance eigenvalue), reference units. */
    float crossSpread = 0.0f;
    /** Streamed scene anchored chunk by chunk: sim3 is chunk 0's fit,
     *  residualMedian is over every view's final center, crossSpread the
     *  smallest chunk's, and chunks[i] each chunk's own fit. */
    bool perChunk = false;
    struct ChunkFit {
        MultiViewReconGeometry::Sim3 sim3;  // chunk model frame -> reference
        int pairs = 0;
        float residualMedian = 0.0f;
        float crossSpread = 0.0f;
    };
    std::vector<ChunkFit> chunks;
    /** Streamed scene anchored as a whole: why one chunk could not be
     *  anchored on its own (empty for a single pass). */
    std::string perChunkRefused;
};

/** Reference-frame anchor: robust Horn Sim3 from posed camera centers
 *  (c2w translation) to their reference centers. The benchmark
 *  scene_meta.json gives upstream e2e_full_scene.py --align gt (the frame
 *  of its published e2e PLYs); a COLMAP model_aligner file gives the
 *  user's GPS / surveyed frame. \p refCenters holds views*3 floats, NaN
 *  where a view has no reference.
 *  - Single pass: one Sim3 for the whole result.
 *  - Streamed (> 1 chunk): like --align gt, every chunk is fitted
 *    INDEPENDENTLY from all its views' centers in its own model frame and
 *    its views (cloud points and cameras, each from its first covering
 *    chunk) move by that fit, so the chain's cross-chunk scale/pose drift
 *    does not accumulate. Every chunk must pass the checks below on its
 *    own; otherwise the chained scene is anchored as a whole and
 *    perChunkRefused says why.
 *  Refused (false + \p error, \p result untouched) on fewer than 3 usable
 *  pairs, a degenerate fit, or (nearly) collinear centers whose spread
 *  across their main axis does not exceed the median fit residual (the
 *  roll about that axis would be noise). Without it the result stays in
 *  the model's official frame and unit (chunk 0's frame; see README
 *  "Output frame"). */
bool anchor_to_reference(Result& result,
                         const std::vector<float>& refCenters,
                         ReferenceAnchor* anchor,
                         std::string* error = nullptr);

/** RGB8 grid (height*width*3) of one borrowed view at the model result
 *  grid, matching Result::processedImages: the exact preprocessed model
 *  input retained by AICore (upstream load_images pixels) when the
 *  preprocessing grid matches, else nearest-neighbor sampling inside the
 *  ctx-reported valid rect. */
bool processedRgbGrid(const aicore_image_view& view,
                      const aicore_multi_view_recon_ctx* ctx,
                      int viewIndex,
                      int height,
                      int width,
                      std::vector<uint8_t>* out);

/** Binary little-endian PLY (xyz + uchar rgb), all points or the given
 *  ascending indices. xyz is float, or double holding xyz + \p offset[3]
 *  when \p offset is given (reference frames with large coordinates). */
bool write_ply(const std::string& path,
               const Cloud& cloud,
               const std::vector<size_t>* indices,
               const double* offset = nullptr);

}  // namespace MultiViewReconReconstruction
