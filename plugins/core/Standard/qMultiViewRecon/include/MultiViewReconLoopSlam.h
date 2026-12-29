// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QString>
#include <QVector>

/** LoopMap keyframe-SLAM sequence tools (upstream loopmap/slam.py and the
 *  Gradient demo): patch-aligned inference grid, uniform keyframe stride from
 *  the token budget / max keyframes / rate limits, keyframe positions and
 *  per-frame camera interpolation (slerp rotation, linear translation and
 *  intrinsics), plus the shared video decoder sampling helpers. Pure helpers
 *  with no context or GUI state. */
namespace MultiViewReconLoopSlam {

// Official defaults (upstream DEFAULT_TOKEN_BUDGET, demo/demo_gradio.py).
constexpr long long kDefaultTokenBudget = 1147968;
constexpr int kDefaultMaxKeyframes = 200;
constexpr double kDefaultStreamFps = 20.0;
constexpr int kLongSide = 512;
constexpr int kPatchSize = 16;

/** Oriented source image size of \p path (EXIF transform applied, matching
 *  upstream PIL ImageOps.exif_transpose and QImageReader autoTransform).
 *  QImageReader::size() reports the stored dimensions on some Qt versions,
 *  so the reader's EXIF transformation swaps them when rotated 90/270; a
 *  full decode fallback covers readers without a header size. */
bool orientedImageSize(const QString& path,
                       int* width,
                       int* height,
                       QString* error = nullptr);

/** Upstream loopmap.inference.inference_size_hw: patch-aligned inference
 *  grid (H, W) preserving the aspect ratio from the long side (Python
 *  round() half-up). */
bool inferenceSizeHw(int height,
                     int width,
                     int* outHeight,
                     int* outWidth,
                     int longSide = kLongSide,
                     int patchSize = kPatchSize);

/** Upstream loopmap.slam.keyframe_stride: smallest stride meeting the caps
 *  and optional nominal maximum rate; a nominal minimum rate overrides the
 *  caps. Non-positive tokenBudget / maxKeyframes / streamHz / keyframeHz /
 *  minKeyframeHz are treated as unset (upstream None). */
bool keyframeStride(int numFrames,
                    int patchesPerFrame,
                    long long tokenBudget,
                    int maxKeyframes,
                    double streamHz,
                    double keyframeHz,
                    double minKeyframeHz,
                    int* stride,
                    QString* error);

/** Inputs of the shared keyframe selection (upstream demo_slam
 *  _prepare_keyframes): source frame count/size, the input long side of the
 *  patch-aligned grid, the keyframe cap/rate rules and an optional explicit
 *  stride (upstream --stride: > 0 uses it instead of the rules). */
struct KeyframeSelectionOptions {
    int numFrames = 0;
    int sourceHeight = 0;
    int sourceWidth = 0;
    int longSide = kLongSide;
    long long tokenBudget = 0;
    int maxKeyframes = 0;
    double streamHz = 0.0;
    double keyframeHz = 0.0;
    double minKeyframeHz = 0.0;
    int strideOverride = 0;
};

struct KeyframeSelection {
    int height = 0;
    int width = 0;
    int patchesPerFrame = 0;
    int stride = 0;
    QVector<int> positions;
};

/** Resolves the patch-aligned inference grid and the uniform keyframe stride
 *  (or uses strideOverride), then lists the keyframe positions. */
bool selectKeyframes(const KeyframeSelectionOptions& options,
                     KeyframeSelection* selection,
                     QString* error);

/** Upstream keyframe_positions: every stride-th frame plus always the last
 *  one, so the keyframes span the whole sequence. */
QVector<int> keyframePositions(int numFrames, int stride);

/** Upstream frame_timestamps: i / fps for a finite positive fps, frame
 *  indices otherwise. */
QVector<double> frameTimestamps(int numFrames, double fps);

/** Video timeline rules (upstream loopmap.slam.VideoInfo.timeline and
 *  demo_gradio stream_fps / demo_slam --fps). */
struct VideoTimelineOptions {
    /** Explicit frames/s override (demo_slam --fps on a video): wins over
     *  presentation times and the video fps. 0 = unset. */
    double explicitFps = 0.0;
    /** Sequence-rate fallback when the video has no usable fps (Gradio
     *  stream_fps): used as stream_hz for a presentation-time timeline and
     *  as the fps_override timestamps when no timeline exists. 0 = off. */
    double fallbackRateHz = 0.0;
    /** demo_slam stream_hz rule for a presentation-time timeline without a
     *  usable video fps: derive (numFrames - 1) / (t_last - t_first) when
     *  fallbackRateHz is unset (fallback wins when positive, matching the
     *  Gradio stream_fps GUI). */
    bool deriveStreamHzFromPts = false;
};

struct SequenceTimeline {
    QVector<double> timestamps;  // one per frame
    QString source;  // fps_override|video_pts|video_fps|frame_index|image_fps
    double streamHz = 0.0;  // 0 = unknown
};

/** Upstream VideoInfo.timeline + stream_hz derivation for a video sequence.
 *  Non-empty presentationTimes must be one finite strictly increasing value
 *  per frame; an invalid timeline is an error (scanVideo never emits one). */
bool buildVideoTimeline(int numFrames,
                        double videoFps,
                        const QVector<double>& presentationTimes,
                        const VideoTimelineOptions& options,
                        SequenceTimeline* timeline,
                        QString* error);

/** Upstream frame_timestamps + timestamp_source for an image sequence: a
 *  finite positive fps gives image_fps seconds, otherwise frame indices. */
SequenceTimeline buildImageTimeline(int numFrames, double fps);

/** Upstream interpolate_camera_to_world: keyframes are the keyframe positions
 *  in [0, numFrames), keyframePoses16 holds row-major camera-to-world 4x4 per
 *  keyframe. Rotation uses slerp and translation linear interpolation on the
 *  presentation time axis (frame indices when timestamps is empty or affine);
 *  keyframe poses are kept exactly, frames outside the keyframe span hold the
 *  nearest pose. Output is numFrames * 16 floats. */
bool interpolateCameraToWorld(const QVector<int>& keyframes,
                              const QVector<float>& keyframePoses16,
                              int numFrames,
                              const QVector<double>& timestamps,
                              QVector<float>* outPoses16,
                              QString* error);

/** Upstream interpolate_intrinsics: linear (fx, fy, cx, cy) interpolation on
 *  the same time axis as interpolateCameraToWorld. Output is
 *  numFrames * 4 floats. */
bool interpolateIntrinsics(const QVector<int>& keyframes,
                           const QVector<float>& keyframeIntrinsics4,
                           int numFrames,
                           const QVector<double>& timestamps,
                           QVector<float>* outIntrinsics4,
                           QString* error);

/** Sequential decode scan: decodable frame count, nominal source fps (0 if
 *  unknown), coded frame size, and the presentation timestamps when the
 *  backend reports a finite strictly increasing timeline (nullptr to skip;
 *  empty on failure or VFR backends without timestamps). */
bool scanVideo(const QString& path,
               int* numFrames,
               double* fps,
               int* width,
               int* height,
               QVector<double>* presentationTimes,
               QString* error);

/** Decodes \p path once and returns the frames at the 0-based source indices
 *  \p indices (in the same order as \p indices). */
bool extractVideoFrames(const QString& path,
                        const QVector<int>& indices,
                        QVector<QImage>* frames,
                        QString* error);

/** Reconstruction-mode video sampling: keeps every max(1, round(fps /
 *  videoFps))-th source frame (upstream demo video_fps; source fps defaults
 *  to 30 when unknown), without resizing (the model preprocessing owns the
 *  inference grid). \p indices receives the sampled 0-based source indices;
 *  \p every optionally receives the resolved sampling interval. */
bool sampleVideoAtFps(const QString& path,
                      double videoFps,
                      QVector<QImage>* frames,
                      QVector<int>* indices,
                      double* fps,
                      QString* error,
                      int* every = nullptr);

/** Upstream loopmap-infer --video-every: keeps every \p every-th source
 *  frame (index % every == 0), without resizing. \p every must be >= 1. */
bool sampleVideoEvery(const QString& path,
                      int every,
                      QVector<QImage>* frames,
                      QVector<int>* indices,
                      double* fps,
                      QString* error);

}  // namespace MultiViewReconLoopSlam
