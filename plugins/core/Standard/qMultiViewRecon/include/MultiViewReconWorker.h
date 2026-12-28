// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QThread>
#include <QVector>
#include <cstdint>
#include <vector>

#include "MultiViewReconLoopState.h"

struct aicore_cancel_token;

/** One colorized depth view of a MultiViewRecon run (typed float map kept for
 *  future exporters, QImage for the DB raster). */
struct MultiViewReconViewResult {
    QImage depthImage;  // colorized (turbo) depth raster, CROPPED to the
                        // view's valid (pre-pad) rect
    QImage confImage;   // colorized normalized-confidence raster, same crop
    QImage maskImage;  // grayscale validity mask (255 = in-mask), mapanything /
                       // MoGe architecture only, same crop
    QImage normalImage;  // camera-frame normal map (RGB, n*0.5+0.5 encoded;
                         // black outside the mask), MoGe-3 only, same crop
    QVector<float> depthMap;
    int width = 0;
    int height = 0;
    QString sourcePath;
};

/** One decoded LoopMap refinement pass: dense geometry and per-view cameras
 *  in the result frame plus a display-cloud sample (finite, edge-gated,
 *  source colors) for the LoopMap iteration studio and the exports. */
struct MultiViewReconLoopPass {
    int step = 0;
    bool isStop = false;
    QVector<float> camPoses16;      // viewCount * 16 row-major c2w
    QVector<float> intrinsics;      // viewCount * 4 (fx, fy, cx, cy) pixels
    QVector<float> depth;           // viewCount * H * W
    QVector<float> points;          // viewCount * H * W * 3
    QVector<float> previewPoints;   // xyz, capped display sample
    QVector<quint8> previewColors;  // rgb, 3 per point
    int previewCount = 0;
    double passMs = 0.0;
    double signalRmse =
            MultiViewReconLoopState::kNoLoopSignalRmse;  // n/a sentinel
    // Keyframe SLAM: interpolated full-sequence cameras for this pass
    // (empty without SLAM); loopTimestamps holds the matching times.
    QVector<float> trajectoryPoses16;     // N * 16 c2w
    QVector<float> trajectoryIntrinsics;  // N * 4
};

/** Result envelope of one MultiViewRecon multi-view inference. */
struct MultiViewReconResult {
    QString sourceLabel;
    QString modelVariant;
    QString resolvedDevice;
    QString modelPath;
    QString architecture;
    int viewCount = 0;
    double e2eMs = 0.0;

    // Merged world-frame cloud (XYZ + RGB888), one entry per point.
    QVector<float> points;   // 3 per point
    QVector<quint8> colors;  // 3 per point
    int pointCount = 0;

    QVector<MultiViewReconViewResult> views;
    QByteArray resultJson;

    // Per-view camera-TO-world 4x4 (row-major, 16 floats) of every posed
    // architecture (vggt pose_enc, pi3 family, pi4). camFocalPx (pixels over
    // the preprocessed grid) is published by the vggt pose_enc only; the pi3
    // family and pi4 leave it 0 (no DB frustum sensor for them).
    bool hasCameras = false;
    int camWidth = 0;
    int camHeight = 0;
    QVector<float> camPoses16;  // viewCount * 16
    QVector<float> camFocalPx;  // viewCount

    // Per-view pinhole intrinsics [viewCount * 4] = (fx, fy, cx, cy) in
    // PIXELS of the dense result grid; empty when the architecture publishes
    // none. Pose-less MoGe-2/MoGe-3 publish them directly (their camera
    // folder is absent because there is no pose). Exported as cloud metadata.
    QVector<float> intrinsics;

    // mapanything architecture: metric scale factor the predicted local
    // geometry must be multiplied by to become metric.
    bool hasMetricScale = false;
    float metricScale = 1.0f;

    // Settings::gtMetaPath / refImagesPath given: every output above is in
    // that reference frame (Sim3 from the model frame, scale
    // referenceScale), as local coordinates: true = local +
    // referenceOffset (non-zero only for large cartesian references;
    // the DB cloud carries it as its global shift).
    QString referenceFrame;  // reference file path; empty = model frame
    float referenceScale = 1.0f;
    double referenceOffset[3] = {0.0, 0.0, 0.0};

    // Ground-truth/reference camera-center trajectory for the LoopMap Studio
    // overlay (project page: charcoal GT vs red reconstructed paths), in the
    // result's display frame (xyz per matched view, NaN for unmatched views).
    // Empty when no reference/GT camera centers exist.
    QVector<float> gtTrajectoryPoints;

    // vggt-omega-256-text variant only: L2-normalized language-aligned
    // embedding (textEmbeddingDim floats). No geometric meaning - exported
    // as a sidecar artifact, never as a DBTree entity.
    QByteArray textEmbedding;
    int textEmbeddingDim = 0;

    // Opt-in (Settings::addPerViewClouds, default off): per-view world-frame
    // clouds in the same XYZ/RGB888 layout as the merged cloud. Large.
    QVector<QVector<float>> perViewPoints;
    QVector<QVector<quint8>> perViewColors;

    // pi4 dense motion tracking (Settings::tracking), global frame, dense
    // over the preprocessed grid: tracks = views*H*W*2 (x, y) pixel of the
    // query-frame pixel in each view; trackVisibility / trackConfidence /
    // dynamicMask = views*H*W probabilities; tracks3d = views*H*W*3 world
    // points at the tracks (NaN off-frame). Empty without tracking.
    bool tracking = false;
    int queryFrame = 0;
    int denseWidth = 0;
    int denseHeight = 0;
    QVector<float> tracks;
    QVector<float> trackVisibility;
    QVector<float> trackConfidence;
    QVector<float> dynamicMask;
    QVector<float> tracks3d;

    // Settings::keepFramePoints: per view, the dense global-frame points
    // (H*W*3, NaN padded) and raw geometry confidence (H*W) of the scene
    // studio; frameLabels names the source (file path or video frame).
    QVector<QVector<float>> framePoints;
    QVector<QVector<float>> frameConf;
    QStringList frameLabels;

    // LoopMap adaptive refinement loop (empty / zero for other archs):
    // decoded passes in ascending pass order, their resolved stop/executed
    // metadata, processed RGB grids at the inference resolution (NPZ/COLMAP
    // images export), and the keyframe-SLAM trajectory timeline when active.
    int loopStopStep = 0;
    bool loopStopped = false;
    int loopExecutedSteps = 0;
    int loopMaxSteps = 0;
    QVector<float> loopSignals;
    QVector<MultiViewReconLoopPass> loopPasses;
    QVector<QImage> loopImages;  // viewCount RGB888 at (denseHeight,denseWidth)
    bool loopSlam = false;
    int loopSourceFrameCount = 0;
    QVector<int> loopKeyframePositions;
    QVector<double> loopTimestamps;
    QString loopTimestampSource;
    QStringList loopSequenceLabels;  // full sequence frame labels (SLAM)

    // LoopMap continuation state cache + run-folder export metadata.
    bool loopStateSaved = false;
    bool loopStateReused = false;
    QString loopContinueMode;  // fresh | resume_state | ...
    QString loopStatePath;
    QString loopStateMetaPath;
    QString loopModelDigest;
    QString loopInputDigest;
    QString loopAccelerateResolved;
    QString loopMemoryResolved;
    int loopNumGpus = 1;
    double loopCutoff = MultiViewReconLoopState::kDefaultLoopCutoff;
    int loopPatience = MultiViewReconLoopState::kDefaultLoopPatience;
    int loopPatchesPerFrame = 0;
    int loopKeyframeStride = 0;
    int loopKeyframeTokenBudget = 1147968;
    int loopKeyframeMaxKeyframes = 0;
    double loopKeyframeHz = 0.0;
    double loopKeyframeMinKeyframeHz = 0.0;
    double loopStreamHz = 0.0;
    double loopLoadSeconds = 0.0;
    double loopLoopSeconds = 0.0;
    bool loopDecodeAll = MultiViewReconLoopState::kDefaultLoopDecodeAll;
    QString sourcePath;
    // Reference-frame Sim3 applied to the first run; a continuation applies
    // the same transform to its new passes so the merged result stays in one
    // frame.
    bool loopAnchored = false;
    QVector<float> loopAnchorR;  // 9 row-major
    QVector<float> loopAnchorT;  // 3
    float loopAnchorS = 1.0f;

    // Scene studio / scene export inputs (filled with framePoints): the
    // sampled frames exactly as fed to the model (RGB888), their index in
    // the source video (0 for an image list), the source frame rate (0 for
    // an image list) and the source label (video file name or "uploaded
    // images") - the official Space metadata fields.
    QVector<QImage> frameImages;
    QVector<int> sourceFrameIndices;
    double sourceFps = 0.0;
};

Q_DECLARE_METATYPE(MultiViewReconResult)

/** Background MultiViewRecon inference worker (multi-view). The model context
 *  is created inside run() on the worker thread; it is released on the main
 *  thread via releaseContextOnMainThread() so GPU teardown never races the
 *  render thread. */
class MultiViewReconWorker : public QThread {
    Q_OBJECT

public:
    // pi4 page (Settings::keepFramePoints): the worker brings every sampled
    // frame to the official Space load_images target itself (longest side
    // kPi4ImageSize, each side a patch multiple, no aspect crop) and AICore
    // must pass it through untouched - the Space feeds model(images) exactly
    // those frames. kPi4ResizeMode at kPi4ImageSize is the identity resample
    // for every such target (the scale-1 Catmull-Rom pass keeps one unit
    // tap, so the bytes are exact) and ignores Settings::imageSize /
    // resizeMode, which the pi4 page does not expose.
    static constexpr int kPi4ImageSize = 512;
    static constexpr const char* kPi4ResizeMode = "max_size_nocrop";

    struct Settings {
        QString modelPath;
        QStringList imagePaths;  // >= 1 view
        int threads = 0;
        QString device = QStringLiteral("auto");
        int imageSize = 0;  // 0 = checkpoint default
        QString resizeMode = QStringLiteral("balanced");
        // MoGe-2/MoGe-3 only: head-output resize target (0 = preprocessing
        // grid; upstream vggt-cli --out-size H W). outSizeOriginal resolves the
        // pair from the first input image's dimensions (the official model
        // target).
        int outHeight = 0;
        int outWidth = 0;
        bool outSizeOriginal = false;
        bool addPointCloud = true;
        bool addDepthRasters = true;
        bool addPerViewClouds = false;  // large: one entity per view
        float minConf = 0.5f;  // normalized (sigmoid for pi3 logits; the
                               // published probability for pi4)
        // Official end-to-end filter stack defaults (upstream
        // e2e_full_scene.py, verified against the torch reference):
        float confPercentile = 20.0f;  // scene-wide p20 floor, clamped at 2.0
        float depthEdgeRtol = 0.03f;   // 3x3 depth-jump edge removal
        float voxelSize = 0.02f;       // conf-priority voxel merge (0 = off)
        bool responsiveStreaming = false;  // force chunked forwards (K=16)
                                           // for progress + cancel points;
                                           // slightly below single-pass
                                           // quality (official chain mode)
        int maxFramesPerPass = 64;  // > this: automatic chunked streaming
                                    // (upstream 38-frame peak 8.75 GiB on a
                                    // 24 GB card; the worker logs the
                                    // runtime-measured graph MiB/frame); an
                                    // oversized pass halves automatically
        // Benchmark reference cameras (WAI scene_meta.json, same contract as
        // the headless GT_META): non-empty -> the result is anchored into
        // that metric frame
        // (MultiViewReconReconstruction::anchor_to_reference); an unusable file
        // fails the run. Empty -> the model's own frame.
        QString gtMetaPath;
        // User reference cameras (COLMAP model_aligner --ref_images_path
        // text, MultiViewReconSceneMeta::loadColmapReferences; same contract
        // as the headless REF_IMAGES_PATH / REF_IS_GPS). Takes precedence
        // over gtMetaPath; an unusable file fails the run.
        QString refImagesPath;
        bool refIsGps = false;  // lat lon alt (WGS84) -> local ENU metres
        // pi4 page (official Pi4 Space contract). Non-empty videoPath:
        // sample every \p stride-th source frame (1..60) up to \p maxFrames
        // (0 = all) through the shared video_base decoder and resize every
        // frame with the official pi4.io.load_images rule (first-frame
        // aspect, longest side 512, each side rounded to a multiple of 16,
        // LANCZOS) instead of imagePaths. Without a video the same stride /
        // frame limit apply to imagePaths (no-op at the defaults 1 / 0).
        QString videoPath;
        int stride = 1;
        int maxFrames = 0;
        // Dense motion tracking head against the sampled frame
        // \p queryFrame (single pass over every sampled frame).
        bool tracking = false;
        int queryFrame = 0;
        // Keep per-frame dense points + confidence for the scene studio.
        bool keepFramePoints = false;
        // LoopMap refinement loop (ignored by the other architectures):
        // max_steps / cutoff / patience of the adaptive stopping rule.
        // Official AdaptiveStopping defaults (loopmap/models/
        // adaptive_stopping.py): max_steps 32, cutoff 0.2, patience 1.
        int loopMaxSteps = MultiViewReconLoopState::kDefaultLoopMaxSteps;
        double loopCutoff = MultiViewReconLoopState::kDefaultLoopCutoff;
        int loopPatience = MultiViewReconLoopState::kDefaultLoopPatience;
        std::vector<int> loopDecodeSteps;
        // Official demo default: decode/retain every executed pass 1..K_stop
        // (adaptive stopping still bounds the loop by max_steps).
        bool loopDecodeAll = MultiViewReconLoopState::kDefaultLoopDecodeAll;
        bool loopF32Accuracy = true;
        int loopNumGpus = 1;  // sequence-parallel rank/device count
        // Keyframe SLAM (offline): uniformly strided keyframes from the
        // sequence; every other frame's camera is interpolated.
        bool loopSlam = false;
        QString loopVideoPath;
        double loopVideoFps = 1.0;  // reconstruction video sampling (frames/s)
        double loopSlamFps = 20.0;  // image sequence rate (Hz)
        int loopSlamMaxKeyframes = 200;           // 0 = no limit
        long long loopSlamTokenBudget = 1147968;  // 0 = no limit
        double loopSlamKeyframeHz = 0.0;          // 0 = off
        double loopSlamMinKeyframeHz = 0.0;       // 0 = off
        // Unified LoopMap inference schedule presets (upstream 08f4522):
        // accelerate auto|balanced|sparse|low_vram|off; memory preset
        // auto|on|offload|low_vram|off; quantize_weights -1 auto, 0 off, 1 on.
        // Chunk tokens 0 follows the resolved memory preset.
        QString loopAccelerate = QStringLiteral("auto");
        QString loopAccelerateBackend = QStringLiteral("auto");
        QString loopMemoryPreset = QStringLiteral("auto");
        int loopQuantizeWeights = -1;
        int loopChunkTokens = 0;
        int loopRetainedOutputs = -1;  // -1 auto, 0 dense, 1 camera, 2 none
        // LoopMap state-file cache (empty = disabled): the Worker writes the
        // captured/updated LoopMapState and its metadata sidecar here.
        QString loopStatePath;
        QString loopStateMetaPath;
        // LoopMap Continue the loop: retained inputs/timeline and mode.
        MultiViewReconLoopState::MultiViewReconLoopResume loopResume;
        // Optional cached context handed over on the main thread; the Worker
        // owns it for this run and returns it via takeContextOnMainThread().
        struct aicore_multi_view_recon_ctx* loopReuseContext = nullptr;
        // Optional bundle-adjustment post-processing of the assembled scene
        // (MultiViewReconBundleAdjust; Caspar-first, Ceres fallback). Default
        // off; the driver's Result::ba carries the verdict.
        bool bundleAdjust = false;
    };

    explicit MultiViewReconWorker(const Settings& settings,
                                  QObject* parent = nullptr);
    ~MultiViewReconWorker() override;

    /** Move the pending model context back to the main thread and free it.
     *  Safe to call from the main thread while the worker is idle. */
    void releaseContextOnMainThread();
    /** Transfers the active context to the caller without freeing it (used to
     *  keep the GPU-resident weights for a LoopMap continuation). */
    struct aicore_multi_view_recon_ctx* takeContextOnMainThread();
    void requestTaskCancel();
    bool wasCancelled() const { return m_cancelled; }

signals:
    void logMessage(const QString& msg);
    void progressUpdate(int current, int total, const QString& stage);
    void resultReady(const MultiViewReconResult& result);
    void taskFinished(bool success);
    void modelInfoReady(const QString& info);

protected:
    void run() override;

private:
#ifdef AICore_ENABLED
    bool runInference();
    /** Crop/colorize one view's depth, confidence and mask rasters from the
     *  live chunk result. \p i indexes the chunk tensors, \p g the global
     *  view (imagePaths). Called once per view by its first-cover chunk. */
    void appendViewRasters(struct aicore_multi_view_recon_ctx* ctx,
                           int i,
                           int g);
#endif

    Settings m_settings;
    struct aicore_multi_view_recon_ctx* m_pendingCtx = nullptr;
    aicore_cancel_token* m_cancelToken = nullptr;
    bool m_cancelled = false;
    MultiViewReconResult m_result;
};
