// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QSize>
#include <QString>
#include <QVector>
#include <algorithm>
#include <cmath>
#include <cstdint>

struct MultiViewReconResult;

/** Official Pi4 Space scene data (pi4/io.py save_results, Space 37c42173)
 *  derived from one MultiViewReconResult that carries per-frame dense points.
 *  Pure data (no DB / display types): the scene studio (DB entities +
 *  playback) and the scene exporter (PLY / pi4_scene_v1 ZIP) are the two
 *  consumers of the same rules, so the viewer and the exported bundle can
 *  never disagree. */
namespace MultiViewReconScene {

// Official constants (pi4/io.py).
constexpr float kMotionMaskThreshold = 0.5f;
constexpr int kBackgroundMaskDilationPixels = 5;
constexpr int kTrajectoryMaskErosionPixels = 2;
constexpr double kPointConfidenceThreshold =
        0.05;  // exact in scene.json / viewer
constexpr float kTrackConfidenceThreshold = 0.5f;
constexpr float kTrackVisibilityThreshold = 0.5f;
constexpr int kMaxTrackQueries = 1024;
constexpr int kMaxTracksPerQuery = 1024;
constexpr qint64 kPreviewMaxBytes = 10000000;
constexpr qint64 kViewerMaxBytes = 40000000;
constexpr int kViewerChunkFrames = 8;
constexpr int kBytesPerPoint = 20;
constexpr float kDepthRelativeThreshold = 0.03f;
constexpr float kNormalThresholdDegrees = 5.0f;
constexpr int kEdgeKernelSize = 3;
// Official viewer defaults (viewer/app.js open(): the budget slider seeds
// min(2M, capacity) and its range adapts to the scene point count).
constexpr int kDefaultPointBudget = 2000000;
constexpr int kDefaultTrackCount = 256;
constexpr double kDefaultTrailSeconds = 0.8;
constexpr double kDefaultPointSize = 2.0;
constexpr double kImageListFps = 10.0;  // viewer fallback without timestamps
// io.py POINT_SAMPLING_SEED == viewer point-sampling.js default seed: the
// bundle's numpy Generator.choice and the viewer's mulberry32 sampler.
constexpr quint32 kPointSamplingSeed = 20261114u;
constexpr quint32 kTrackRankSeed = 20261111u;

/** One frame of the viewer record: the finite dense points after the
 *  seeded random cap (point_limit), with the official motion flag encoding. */
struct Frame {
    QVector<float> xyz;      // n*3, world (metric) frame
    QVector<quint8> rgb;     // n*3
    QVector<float> conf;     // n, geometry confidence
    QVector<quint8> motion;  // n, bit0 = native dynamic, bit1 = dilated mask
    int finitePoints = 0;    // before the cap
    int chunk = 0;
    int start = 0;                  // offset of the frame inside its chunk file
    QString image;                  // "frames/NNNNNN.jpg"
    float cameraToWorld[16] = {0};  // row-major, identity by default
};

/** Official tracks.bin arrays (pi4.io._track_arrays + valid), flattened:
 *  query_uv [Q,2], query_rgb [Q,3], world_xyz [T,Q,3], pixel_xy [T,Q,2],
 *  visibility [T,Q], confidence [T,Q], valid [T,Q]. */
struct TrackArrays {
    QVector<float> queryUv;
    QVector<quint8> queryRgb;
    QVector<float> worldXyz;
    QVector<float> pixelXy;
    QVector<float> visibility;
    QVector<float> confidence;
    QVector<quint8> valid;
    int queryFrame = 0;
    int queryCount = 0;
    int frameCount = 0;
    bool motionMaskFilter = false;  // the viewer (motion-only) contract
};

/** The complete scene: what the studio shows and what the ZIP serializes. */
struct Scene {
    int width = 0;
    int height = 0;  // dense grid
    int frameCount = 0;
    float metricScale = 1.0f;
    bool hasCameras = false;
    QString sourceLabel;     // metadata["source"]
    double sourceFps = 0.0;  // 0 = image list
    QSize sourceImageSize;   // metadata["image_size"] = the fed frames (W, H)
    QVector<int> sourceFrameIndices;
    QStringList sourceFiles;  // image list: file names (metadata source_files)
    QVector<double> timestamps;  // metadata["source_timestamps_s"]
    QVector<QImage> images;      // sampled frames as fed to the model
    QVector<Frame> frames;
    bool hasMotionMask = false;
    bool hasTracks = false;
    TrackArrays tracks;
    int pointLimit = 0;
    int chunkCount = 0;
    // pc_preview.ply content: every dense finite point with confidence >=
    // kPointConfidenceThreshold, seeded-random-capped to kPreviewMaxBytes.
    QVector<float> previewXyz;
    QVector<quint8> previewRgb;
    QVector<int> previewFinite;    // per frame (finite_points_per_frame)
    QVector<int> previewEligible;  // per frame (eligible_points_per_frame)
};

/** numpy.random.default_rng(seed) (SeedSequence -> PCG64, numpy 2.2.x):
 *  save_results draws the preview and the viewer point subsets with
 *  Generator.choice(n, size, replace=False) from ONE generator shared by all
 *  frames, so replaying the exact stream is what makes the exported subsets
 *  identical to the official bundle on the same model outputs. */
class NumpyPcg64 {
public:
    explicit NumpyPcg64(quint32 seed);
    /** Generator.choice(popSize, size, replace=False) (shuffle=True) in the
     *  generator's output order; size is clamped to popSize. */
    QVector<qint64> choice(qint64 popSize, qint64 size);
    /** Same draw followed by the official np.sort; size is clamped to
     *  popSize. */
    QVector<qint64> choiceSorted(qint64 popSize, qint64 size);

private:
    void step();
    quint32 nextUint32();
    quint64 nextUint64();
    quint64 bounded(quint64 rng);
    /** numpy _shuffle_int(data, n, first): i = n-1 .. first, swap with a
     *  uniform j in [0, i]. */
    void shuffleTail(QVector<qint64>& data, qint64 first);

    quint64 m_high = 0, m_low = 0;        // 128-bit LCG state
    quint64 m_incHigh = 0, m_incLow = 0;  // 128-bit increment (odd)
    quint32 m_buffered = 0;               // pcg64_next32 high half
    bool m_hasBuffered = false;
};

/** Derives the scene from a result with framePoints/frameConf/frameImages.
 *  Fails (false, \p error) when the result carries no per-frame data or the
 *  arrays are inconsistent. */
bool build(const MultiViewReconResult& result, Scene* scene, QString* error);

/** numpy.linspace(0, n-1, count, dtype=int64) for 1 <= count <= n (the
 *  official track query selection: y = arange * ((n-1)/(count-1)) truncated,
 *  last sample pinned to n-1). */
QVector<int> linspaceIndices(int n, int count);

/** Official _query_colors: query-uv normalized HSL -> sRGB, [Q*3]. */
QVector<quint8> queryColors(const TrackArrays& tracks, int width, int height);

/** Official viewer RandomPointSampler (viewer/point-sampling.js, seed
 *  kPointSamplingSeed): the first \p budget slots of its inside-out
 *  Fisher-Yates permutation of the concatenated frame points, ascending. */
QVector<int> samplePointBudget(const Scene& scene, int budget);

/** Official randomQueryRanks: a seeded permutation of [0, queryCount). */
QVector<int> randomQueryRanks(int queryCount);

/** Highlight colour of one frame: the official shader boosts the LINEAR
 *  sRGB value x1.6 and re-encodes (point-cloud.js linearColor * emphasis),
 *  not the raw sRGB byte. */
inline quint8 highlightChannel(quint8 c) {
    const double v = c / 255.0;
    const double lin =
            v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    const double e = std::min(1.0, lin * 1.6);
    const double s =
            e <= 0.0031308 ? e * 12.92 : 1.055 * std::pow(e, 1.0 / 2.4) - 0.055;
    return static_cast<quint8>(std::lround(s * 255.0));
}

}  // namespace MultiViewReconScene
