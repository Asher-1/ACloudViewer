// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MultiViewRecon background worker: loads the GGUF, decodes the multi-view set,
// runs the typed AICore inference and assembles the world-frame colored
// cloud + per-view depth rasters. The context lives on the worker thread and
// is freed on the main thread (releaseContextOnMainThread) so GPU teardown
// never races the render thread — same contract as qYOLO.

#include "MultiViewReconWorker.h"

#include "MultiViewReconEvaluation.h"
#include "MultiViewReconGeometry.h"
#include "MultiViewReconLoopSlam.h"
#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconPi4Sampling.h"
#include "MultiViewReconReconstruction.h"
#include "MultiViewReconSceneMeta.h"
#include "QtCompat.h"
#include "ecvAICoreRuntimeHelpers.h"

#ifdef AICore_ENABLED
#include "aicore/multi_view_recon_capi.h"
#include "aicore/runtime_capi.h"
#endif

#include <QFileInfo>
#include <QImageReader>
#include <QJsonDocument>
#include <QJsonObject>
#include <QtConcurrent>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

#ifdef AICore_ENABLED

// Owns a temporary AICore LoopMapState handle across early returns.
struct LoopStateGuard {
    aicore_multi_view_recon_loop_state* state = nullptr;
    ~LoopStateGuard() { reset(); }
    void reset() {
        if (state != nullptr) {
            aicore_multi_view_recon_loop_state_free(state);
            state = nullptr;
        }
    }
};

// Turbo-style colorization (near = blue, far = red), the same visual
// convention the YOLO depth panels use. Values outside [min,max] clamp.
QImage colorizeDepth(
        const float* depth, int width, int height, float minD, float maxD) {
    QImage image(width, height, QImage::Format_RGB32);
    const float range = maxD > minD ? maxD - minD : 1.0f;
    for (int y = 0; y < height; ++y) {
        QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(y));
        for (int x = 0; x < width; ++x) {
            const float d = depth[(size_t)y * width + x];
            float t = (d - minD) / range;
            t = std::min(1.0f, std::max(0.0f, t));
            // 5th-order Turbo polynomial (standard approximation).
            const float r = std::min(
                    1.0f,
                    std::max(0.0f,
                             0.13572138f +
                                     t * (4.61539260f +
                                          t * (-42.66032258f +
                                               t * (132.13108234f +
                                                    t * (-152.94239396f +
                                                         t * 59.28637943f))))));
            const float g = std::min(
                    1.0f,
                    std::max(0.0f,
                             0.09140261f +
                                     t * (2.19418839f +
                                          t * (4.84296658f +
                                               t * (-14.18503333f +
                                                    t * (4.27729857f +
                                                         t * 2.82956604f))))));
            const float b = std::min(
                    1.0f,
                    std::max(0.0f,
                             0.10667330f +
                                     t * (12.64194608f +
                                          t * (-60.58204836f +
                                               t * (110.36276771f +
                                                    t * (-89.90310912f +
                                                         t * 27.34824973f))))));
            line[x] = qRgb(int(r * 255), int(g * 255), int(b * 255));
        }
    }
    return image;
}

#endif  // AICore_ENABLED

}  // namespace

MultiViewReconWorker::MultiViewReconWorker(const Settings& settings,
                                           QObject* parent)
    : QThread(parent), m_settings(settings) {
#ifdef AICore_ENABLED
    m_cancelToken = aicore_cancel_token_new();
#endif
}

MultiViewReconWorker::~MultiViewReconWorker() {
    // onTaskFinished deleteLater()s the worker from a queued slot while
    // run() may still be returning; ~QThread aborts on a running thread
    // and the token/context below must outlive every run() access.
    if (isRunning()) {
        requestTaskCancel();
        wait();
    }
#ifdef AICore_ENABLED
    aicore_cancel_token_free(m_cancelToken);
#endif
}

void MultiViewReconWorker::requestTaskCancel() {
#ifdef AICore_ENABLED
    aicore_cancel_token_request(m_cancelToken);
#endif
}

void MultiViewReconWorker::releaseContextOnMainThread() {
#ifdef AICore_ENABLED
    if (m_pendingCtx != nullptr) {
        aicore_multi_view_recon_free(m_pendingCtx);
        m_pendingCtx = nullptr;
    }
#endif
}

aicore_multi_view_recon_ctx* MultiViewReconWorker::takeContextOnMainThread() {
    aicore_multi_view_recon_ctx* ctx = m_pendingCtx;
    m_pendingCtx = nullptr;
    return ctx;
}

#ifdef AICore_ENABLED

void MultiViewReconWorker::appendViewRasters(aicore_multi_view_recon_ctx* ctx,
                                             int i,
                                             int g) {
    const float* depthArr = aicore_multi_view_recon_result_depth(ctx);
    if (depthArr == nullptr) return;
    const float* confArr = aicore_multi_view_recon_result_conf(ctx);
    const float* maskArr = aicore_multi_view_recon_result_mask(ctx);
    const float* normalArr = aicore_multi_view_recon_result_normal(ctx);
    const int height = aicore_multi_view_recon_result_height(ctx);
    const int width = aicore_multi_view_recon_result_width(ctx);
    const size_t plane = (size_t)height * width;
    const QString arch =
            QString::fromUtf8(aicore_multi_view_recon_result_architecture(ctx));
    // Confidence scale per family: pi3 publishes logits (-> sigmoid), pi4
    // publishes sigmoid probabilities already (passthrough), the rest 1+exp
    // (-> (c-1)/c, the 0.67 demo default <=> raw 3.0).
    const bool rawLogitArch =
            arch == QStringLiteral("pi3") || arch == QStringLiteral("pi3x");
    const bool probArch = arch == QStringLiteral("pi4");

    int32_t vw = width, vh = height;
    aicore_multi_view_recon_result_view_valid_size(ctx, i, &vw, &vh);
    vw = std::min(vw, width);
    vh = std::min(vh, height);
    const int ox = (width - vw) / 2, oy = (height - vh) / 2;
    const float* vd = depthArr + (size_t)i * plane;
    const float* vm = maskArr ? maskArr + (size_t)i * plane : nullptr;
    std::vector<float> cropD, cropC;
    cropD.reserve((size_t)vw * vh);
    cropC.reserve((size_t)vw * vh);
    float minD = 0, maxD = 0;
    for (int y = 0; y < vh; ++y) {
        for (int x = 0; x < vw; ++x) {
            const float d = vd[(size_t)(oy + y) * width + (ox + x)];
            cropD.push_back(d);
            if (std::isfinite(d) && d > 0) {
                minD = minD > 0 ? std::min(minD, d) : d;
                maxD = std::max(maxD, d);
            }
            if (confArr != nullptr) {
                const float c = confArr[(size_t)i * plane +
                                        (size_t)(oy + y) * width + (ox + x)];
                cropC.push_back(rawLogitArch
                                        ? MultiViewReconGeometry::sigmoid(c)
                                : probArch ? c
                                : c > 1.0f ? (c - 1.0f) / c
                                           : 0.0f);
            }
        }
    }
    MultiViewReconViewResult view;
    view.width = vw;
    view.height = vh;
    for (float v : cropD) view.depthMap.append(v);
    view.depthImage = colorizeDepth(cropD.data(), vw, vh, minD, maxD);
    if (confArr != nullptr) {
        view.confImage = colorizeDepth(cropC.data(), vw, vh, 0.0f, 1.0f);
    }
    if (vm != nullptr) {
        QImage m(vw, vh, QImage::Format_Grayscale8);
        for (int y = 0; y < vh; ++y) {
            uchar* line = m.scanLine(y);
            for (int x = 0; x < vw; ++x) {
                const float mk = vm[(size_t)(oy + y) * width + (ox + x)];
                line[x] = mk >= 0.5f ? uchar(255) : uchar(0);
            }
        }
        view.maskImage = m;
    }
    if (normalArr != nullptr) {
        // Camera-frame normals encoded as RGB (n * 0.5 + 0.5); invalid /
        // masked-out pixels stay black so the raster mirrors mask.bin.
        const float* vn = normalArr + (size_t)i * plane * 3;
        QImage n(vw, vh, QImage::Format_RGB32);
        for (int y = 0; y < vh; ++y) {
            QRgb* line = reinterpret_cast<QRgb*>(n.scanLine(y));
            for (int x = 0; x < vw; ++x) {
                const size_t idx = (size_t)(oy + y) * width + (ox + x);
                const float* nr = vn + idx * 3;
                const float len2 =
                        nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2];
                if (len2 > 1e-12f) {
                    const auto enc = [](float v) -> int {
                        const float t =
                                std::min(1.0f, std::max(0.0f, v * 0.5f + 0.5f));
                        return static_cast<int>(std::lround(t * 255.0f));
                    };
                    line[x] = qRgb(enc(nr[0]), enc(nr[1]), enc(nr[2]));
                } else {
                    line[x] = qRgb(0, 0, 0);
                }
            }
        }
        view.normalImage = n;
    }
    view.sourcePath = m_result.frameLabels.value(g);
    m_result.views.append(view);
}

bool MultiViewReconWorker::runInference() {
    m_cancelled = false;
    const auto totalStart = std::chrono::steady_clock::now();
    auto msSince = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                .count();
    };
    double loadMs = 0.0, decodeMs = 0.0, reconstructMs = 0.0;
    // pi4 page inputs: a video replaces the image list (sampled exactly like
    // the official Space: every stride-th source frame, capped at
    // maxFrames); without one the same sampling applies to the list.
    const bool continuing = m_settings.loopResume.enabled;
    const MultiViewReconLoopState::MultiViewReconLoopResume& resumeInfo =
            m_settings.loopResume;
    LoopStateGuard loopStateGuard;
    QStringList inputPaths = m_settings.imagePaths;
    QVector<QImage> videoFrames;
    QVector<int> sourceIndices;
    double sourceFps = 0.0;
    QString sourceLabel;
    // LoopMap demo-aligned input metadata: optional video input and the
    // keyframe-SLAM sequence timeline.
    bool loopSlamSequence = false;
    int loopSourceFrames = 0;
    int loopStride = 0;
    int loopLongSide = 0;
    int loopInferenceHeight = 0;
    int loopInferenceWidth = 0;
    QVector<int> loopKeyframes;
    QVector<double> loopTimestamps;
    QString loopTimestampSource;
    QStringList loopSequenceLabels;
    QString loopSourceNote;
    double loopStreamHzValue = 0.0;
    if (continuing) {
        // Continue the loop: reuse the retained run metadata and processed
        // RGB8 frames; no disk/video decode and no keyframe re-selection.
        inputPaths = resumeInfo.frameLabels;
        if (inputPaths.isEmpty()) inputPaths = m_settings.imagePaths;
        videoFrames = resumeInfo.loopImages;
        sourceIndices = resumeInfo.sourceFrameIndices;
        sourceFps = resumeInfo.sourceFps;
        sourceLabel = resumeInfo.sourceLabel;
        loopSlamSequence = resumeInfo.loopSlam;
        loopSourceFrames = resumeInfo.loopSourceFrameCount;
        loopStride = resumeInfo.loopKeyframeStride;
        loopKeyframes = resumeInfo.loopKeyframePositions;
        loopTimestamps = resumeInfo.loopTimestamps;
        loopTimestampSource = resumeInfo.loopTimestampSource;
        loopSequenceLabels = resumeInfo.loopSequenceLabels;
        loopInferenceHeight = resumeInfo.denseHeight;
        loopInferenceWidth = resumeInfo.denseWidth;
        loopStreamHzValue = resumeInfo.loopStreamHz;
        loopSourceNote = loopSlamSequence ? tr("retained state") : QString();
    } else if (!m_settings.videoPath.isEmpty()) {
        emit logMessage(
                tr("[MultiViewRecon] Sampling every %1 frame(s) of %2 "
                   "(limit %3)...")
                        .arg(m_settings.stride)
                        .arg(QFileInfo(m_settings.videoPath).fileName())
                        .arg(m_settings.maxFrames > 0
                                     ? QString::number(m_settings.maxFrames)
                                     : tr("none")));
        QString videoError;
        if (!MultiViewReconPi4Sampling::sampleVideo(
                    m_settings.videoPath, m_settings.stride,
                    m_settings.maxFrames, kPi4ImageSize, &videoFrames,
                    &sourceIndices, &sourceFps, &videoError)) {
            emit logMessage(tr("[Error] Video %1: %2")
                                    .arg(m_settings.videoPath, videoError));
            return false;
        }
        // Frame labels stand in for the image path of every sampled view.
        inputPaths.clear();
        for (int index : sourceIndices) {
            inputPaths
                    << QStringLiteral("%1#%2")
                               .arg(QFileInfo(m_settings.videoPath).fileName())
                               .arg(index, 6, 10, QLatin1Char('0'));
        }
        sourceLabel = QFileInfo(m_settings.videoPath).fileName();
    } else if (!m_settings.loopVideoPath.isEmpty()) {
        // LoopMap page video input (upstream demo): Reconstruction samples
        // at video_fps; SLAM keeps every source frame in the timeline and
        // decodes only the chosen keyframes.
        const QString videoName =
                QFileInfo(m_settings.loopVideoPath).fileName();
        if (!m_settings.loopSlam) {
            emit logMessage(tr("[MultiViewRecon] Sampling %1 at %2 frames/s...")
                                    .arg(videoName)
                                    .arg(m_settings.loopVideoFps, 0, 'g', 4));
            QString videoError;
            if (!MultiViewReconLoopSlam::sampleVideoAtFps(
                        m_settings.loopVideoPath, m_settings.loopVideoFps,
                        &videoFrames, &sourceIndices, &sourceFps,
                        &videoError)) {
                emit logMessage(
                        tr("[Error] Video %1: %2")
                                .arg(m_settings.loopVideoPath, videoError));
                return false;
            }
            inputPaths.clear();
            for (int index : sourceIndices) {
                inputPaths << QStringLiteral("video_%1.png")
                                      .arg(index, 6, 10, QLatin1Char('0'));
            }
            sourceLabel = videoName;
        } else {
            int numFrames = 0;
            double fps = 0.0;
            int width = 0;
            int height = 0;
            QVector<double> presentationTimes;
            QString videoError;
            if (!MultiViewReconLoopSlam::scanVideo(
                        m_settings.loopVideoPath, &numFrames, &fps, &width,
                        &height, &presentationTimes, &videoError)) {
                emit logMessage(
                        tr("[Error] Video %1: %2")
                                .arg(m_settings.loopVideoPath, videoError));
                return false;
            }
            const double rawFps = fps;
            const int longSide = m_settings.imageSize > 0
                                         ? m_settings.imageSize
                                         : MultiViewReconLoopSlam::kLongSide;
            MultiViewReconLoopSlam::VideoTimelineOptions timelineOptions;
            timelineOptions.fallbackRateHz =
                    m_settings.loopSlamFps > 0.0 ? m_settings.loopSlamFps : 0.0;
            MultiViewReconLoopSlam::SequenceTimeline timeline;
            if (!MultiViewReconLoopSlam::buildVideoTimeline(
                        numFrames, rawFps, presentationTimes, timelineOptions,
                        &timeline, &videoError)) {
                emit logMessage(
                        tr("[Error] Video %1: %2")
                                .arg(m_settings.loopVideoPath, videoError));
                return false;
            }
            MultiViewReconLoopSlam::KeyframeSelectionOptions selectionOptions;
            selectionOptions.numFrames = numFrames;
            selectionOptions.sourceHeight = height;
            selectionOptions.sourceWidth = width;
            selectionOptions.longSide = longSide;
            selectionOptions.tokenBudget = m_settings.loopSlamTokenBudget;
            selectionOptions.maxKeyframes = m_settings.loopSlamMaxKeyframes;
            selectionOptions.streamHz = timeline.streamHz;
            selectionOptions.keyframeHz = m_settings.loopSlamKeyframeHz;
            selectionOptions.minKeyframeHz = m_settings.loopSlamMinKeyframeHz;
            MultiViewReconLoopSlam::KeyframeSelection selection;
            if (!MultiViewReconLoopSlam::selectKeyframes(
                        selectionOptions, &selection, &videoError)) {
                emit logMessage(
                        tr("[Error] Keyframe selection: %1").arg(videoError));
                return false;
            }
            loopInferenceHeight = selection.height;
            loopInferenceWidth = selection.width;
            loopStride = selection.stride;
            loopKeyframes = selection.positions;
            loopSourceFrames = numFrames;
            loopLongSide = longSide;
            loopTimestamps = timeline.timestamps;
            loopTimestampSource = timeline.source;
            const double streamHz = timeline.streamHz;
            loopStreamHzValue = streamHz;
            loopSequenceLabels.clear();
            loopSequenceLabels.reserve(numFrames);
            for (int i = 0; i < numFrames; ++i) {
                loopSequenceLabels
                        << QStringLiteral("%1").arg(i, 6, 10, QLatin1Char('0'));
            }
            if (!MultiViewReconLoopSlam::extractVideoFrames(
                        m_settings.loopVideoPath, loopKeyframes, &videoFrames,
                        &videoError)) {
                emit logMessage(
                        tr("[Error] Video %1: %2")
                                .arg(m_settings.loopVideoPath, videoError));
                return false;
            }
            inputPaths.clear();
            sourceIndices.clear();
            for (int position : loopKeyframes) {
                inputPaths << loopSequenceLabels.value(position);
                sourceIndices.append(position);
            }
            sourceLabel = videoName;
            sourceFps = fps;
            loopSlamSequence = true;
            loopSourceNote =
                    streamHz > 0.0 ? tr("video, %1 Hz").arg(streamHz, 0, 'g', 5)
                                   : tr("video");
        }
    } else if (m_settings.loopSlam && !inputPaths.isEmpty()) {
        // Keyframe SLAM over an image sequence.
        const int numFrames = inputPaths.size();
        const int longSide = m_settings.imageSize > 0
                                     ? m_settings.imageSize
                                     : MultiViewReconLoopSlam::kLongSide;
        int sourceWidth = 0;
        int sourceHeight = 0;
        QString sizeError;
        if (!MultiViewReconLoopSlam::orientedImageSize(
                    inputPaths.first(), &sourceWidth, &sourceHeight,
                    &sizeError)) {
            emit logMessage(tr("[Error] Cannot read the first image size: %1 "
                               "(%2)")
                                    .arg(inputPaths.first(), sizeError));
            return false;
        }
        const MultiViewReconLoopSlam::SequenceTimeline timeline =
                MultiViewReconLoopSlam::buildImageTimeline(
                        numFrames, m_settings.loopSlamFps);
        const double streamHz = timeline.streamHz;
        loopStreamHzValue = streamHz;
        MultiViewReconLoopSlam::KeyframeSelectionOptions selectionOptions;
        selectionOptions.numFrames = numFrames;
        selectionOptions.sourceHeight = sourceHeight;
        selectionOptions.sourceWidth = sourceWidth;
        selectionOptions.longSide = longSide;
        selectionOptions.tokenBudget = m_settings.loopSlamTokenBudget;
        selectionOptions.maxKeyframes = m_settings.loopSlamMaxKeyframes;
        selectionOptions.streamHz = streamHz;
        selectionOptions.keyframeHz = m_settings.loopSlamKeyframeHz;
        selectionOptions.minKeyframeHz = m_settings.loopSlamMinKeyframeHz;
        MultiViewReconLoopSlam::KeyframeSelection selection;
        QString keyError;
        if (!MultiViewReconLoopSlam::selectKeyframes(selectionOptions,
                                                     &selection, &keyError)) {
            emit logMessage(tr("[Error] Keyframe selection: %1").arg(keyError));
            return false;
        }
        loopInferenceHeight = selection.height;
        loopInferenceWidth = selection.width;
        loopStride = selection.stride;
        loopKeyframes = selection.positions;
        loopSourceFrames = numFrames;
        loopLongSide = longSide;
        loopTimestamps = timeline.timestamps;
        loopTimestampSource = timeline.source;
        const QStringList allPaths = inputPaths;
        loopSequenceLabels.clear();
        loopSequenceLabels.reserve(numFrames);
        for (const QString& path : allPaths) {
            loopSequenceLabels << QFileInfo(path).fileName();
        }
        inputPaths.clear();
        sourceIndices.clear();
        for (int position : loopKeyframes) {
            inputPaths << allPaths.value(position);
            sourceIndices.append(position);
        }
        sourceLabel = QStringLiteral("uploaded images");
        sourceFps = streamHz;
        loopSlamSequence = true;
        loopSourceNote = streamHz > 0.0
                                 ? tr("images, %1 Hz").arg(streamHz, 0, 'g', 5)
                                 : tr("images");
    } else if (m_settings.stride > 1 || m_settings.maxFrames > 0) {
        QStringList sampled;
        for (int i = 0; i < inputPaths.size();
             i += std::max(1, m_settings.stride)) {
            if (m_settings.maxFrames > 0 &&
                sampled.size() >= m_settings.maxFrames)
                break;
            sampled.append(inputPaths.at(i));
        }
        inputPaths = sampled;
    }
    if (!continuing && loopSlamSequence) {
        emit logMessage(tr("[MultiViewRecon] SLAM keyframes: %1 frames (%2) at "
                           "%3x%4 -> stride %5, %6 keyframes.")
                                .arg(loopSourceFrames)
                                .arg(loopSourceNote)
                                .arg(loopInferenceHeight)
                                .arg(loopInferenceWidth)
                                .arg(loopStride)
                                .arg(loopKeyframes.size()));
    }
    m_result.frameLabels = inputPaths;
    // Scene studio / export metadata (official Space load_images contract).
    if (m_settings.keepFramePoints) {
        m_result.sourceLabel = videoFrames.isEmpty()
                                       ? QStringLiteral("uploaded images")
                                       : sourceLabel;
        m_result.sourceFps = sourceFps;
        m_result.sourceFrameIndices.resize(inputPaths.size());
        for (int i = 0; i < inputPaths.size(); ++i) {
            m_result.sourceFrameIndices[i] = sourceIndices.value(i, 0);
        }
    }
    const int viewCount = continuing && !videoFrames.isEmpty()
                                  ? videoFrames.size()
                                  : inputPaths.size();
    if (continuing && viewCount > 0) {
        if (m_result.frameLabels.size() < viewCount) {
            for (int i = m_result.frameLabels.size(); i < viewCount; ++i) {
                m_result.frameLabels
                        << QStringLiteral("frame_%1.png")
                                   .arg(i + 1, 6, 10, QLatin1Char('0'));
            }
        }
        inputPaths = m_result.frameLabels;
        m_result.sourceLabel = sourceLabel.isEmpty()
                                       ? QStringLiteral("uploaded images")
                                       : sourceLabel;
        m_result.sourceFps = sourceFps;
        m_result.sourceFrameIndices = sourceIndices;
        if (m_result.sourceFrameIndices.size() < viewCount) {
            m_result.sourceFrameIndices.resize(viewCount);
            for (int i = 0; i < viewCount; ++i) {
                if (m_result.sourceFrameIndices[i] == 0) {
                    m_result.sourceFrameIndices[i] = sourceIndices.value(i, 0);
                }
            }
        }
    }
    if (viewCount <= 0) {
        emit logMessage(tr("[Error] No input images."));
        return false;
    }
    if (m_settings.tracking && viewCount < 2) {
        emit logMessage(
                tr("[Error] Tracking needs at least two sampled frames. "
                   "Disable tracking for a single image."));
        return false;
    }
    if (m_settings.tracking && m_settings.queryFrame >= viewCount) {
        emit logMessage(tr("[Error] Only %1 frames were sampled. Query frame "
                           "must be from 0 to %2, after sampling.")
                                .arg(viewCount)
                                .arg(viewCount - 1));
        return false;
    }
    // Per-variant input count contracts. Official DUSt3R semantics are
    // pair-wise (exactly 2 views); MoGe-2/MoGe-3 are monocular (exactly 1
    // view). Other families accept >= 2 views.
    {
        MultiViewReconModelEntry entry;
        if (MultiViewReconHelpers::findModelByFilename(
                    QFileInfo(m_settings.modelPath).fileName(), &entry)) {
            if (entry.variant == QStringLiteral("dust3r") && viewCount != 2) {
                emit logMessage(
                        tr("[Error] DUSt3R is a pair-wise model: exactly 2 "
                           "input views are required (got %1). Select 2 "
                           "images or switch to an N-view architecture "
                           "(VGGT-Omega / MapAnything / Pi3 / Pi4).")
                                .arg(viewCount));
                return false;
            }
            if (MultiViewReconHelpers::isMonocularVariant(entry.variant) &&
                viewCount != 1) {
                emit logMessage(
                        tr("[Error] %1 is a monocular model: exactly 1 input "
                           "view is required (got %2). Select one image or "
                           "switch to a multi-view architecture.")
                                .arg(entry.displayName)
                                .arg(viewCount));
                return false;
            }
        }
    }
    // Reference cameras are read BEFORE the model: a bad file must fail in
    // milliseconds, not after minutes of inference. The user's model_aligner
    // file wins over a discovered benchmark scene_meta.json.
    MultiViewReconSceneMeta::ReferenceCenters reference;
    QString referencePath;
    if (continuing) {
        referencePath = resumeInfo.referenceFrame;
    } else if (!m_settings.refImagesPath.isEmpty()) {
        referencePath = m_settings.refImagesPath;
        QString refError;
        if (!MultiViewReconSceneMeta::loadColmapReferences(
                    referencePath, inputPaths, m_settings.refIsGps, &reference,
                    &refError)) {
            emit logMessage(tr("[Error] Reference cameras: %1").arg(refError));
            return false;
        }
    } else if (!m_settings.gtMetaPath.isEmpty()) {
        referencePath = m_settings.gtMetaPath;
        QString metaError;
        if (!MultiViewReconSceneMeta::loadCenters(referencePath, inputPaths,
                                                  &reference.centers,
                                                  &metaError)) {
            emit logMessage(tr("[Error] Reference cameras: %1").arg(metaError));
            return false;
        }
    }

    // Steps: 1 model load, viewCount decode/preprocess, one weighted block
    // per LoopMap refinement pass, one per assembled view (emitted by the
    // shared driver's first-cover hook, so overlap frames never count twice),
    // one GT evaluation, one LoopMap state-cache write and 1 publish step.
    // GT evaluation path: explicit GT_META wins; otherwise the WAI scene
    // beside images/ is discovered automatically (independent of anchoring).
    const QString evalGtPath =
            continuing ? QString()
                       : MultiViewReconEvaluation::discoverGtPath(
                                 inputPaths, m_settings.gtMetaPath);
    int totalSteps = viewCount + 3;
    int step = 0;
    // Non-LoopMap jobs keep the simple step layout: 1 load, 1 decode, one
    // step per assembled view, 1 scene filter. LoopMap has a data-dependent
    // number of refinement passes and heavy post-processing, so it uses a
    // fixed permille scale (total 1000) instead of step counts:
    //   load 10, decode up to 86, refinement saturating toward 800, and the
    //   stopped remainder split across assembly / GT evaluation / state
    //   cache / publish. The pass law k/(k+2) advances the bar on every pass
    //   without assuming max_steps can be reached, so no 17% -> 91% jump.
    constexpr int kLoopProgressTotal = 1000;
    constexpr int kLoopPhaseEnd = 800;
    int loopPassProgressCount = 0;
    bool loopProgressTotalFinalized = false;
    bool loopmapProgress = false;
    int loopDecodeStep = 0;
    int loopPostBase = 0;
    int loopPostSpan = 0;
    int loopAssembledViews = 0;
    const bool loopStateExpected = !m_settings.loopStatePath.isEmpty() ||
                                   !resumeInfo.statePath.isEmpty();
    const bool loopEvalExpected = !continuing && !evalGtPath.isEmpty();
    const auto loopPassStep = [&](int k) {
        if (k <= 0) return loopDecodeStep;
        const int span = kLoopPhaseEnd - loopDecodeStep;
        return loopDecodeStep + span * k / (k + 2);
    };
    auto finalizeLoopProgress = [&]() {
        if (!loopmapProgress || loopProgressTotalFinalized) return;
        loopProgressTotalFinalized = true;
        loopPostBase = step;
        loopPostSpan = (kLoopProgressTotal - 10) - loopPostBase;  // to 990
        loopAssembledViews = 0;
    };
    if (continuing) {
        loopmapProgress = true;
        totalSteps = kLoopProgressTotal;
    }

    const bool reuseCachedContext =
            continuing && m_settings.loopReuseContext != nullptr;
    QString resizeMode;
    if (reuseCachedContext) {
        m_pendingCtx = m_settings.loopReuseContext;
        if (m_pendingCtx == nullptr ||
            aicore_multi_view_recon_is_ready(m_pendingCtx) == 0) {
            emit logMessage(tr("[Error] Cached LoopMap context is not ready."));
            return false;
        }
        step = 10;
        emit progressUpdate(step, totalSteps, tr("Resuming LoopMap loop..."));
    } else {
        aicore_multi_view_recon_options* opts =
                aicore_multi_view_recon_options_new();
        aicore_multi_view_recon_options_set_device(
                opts, m_settings.device.toUtf8().constData());
        aicore_multi_view_recon_options_set_threads(opts, m_settings.threads);
        // pi4 page: the frames are already at the official loader target, so
        // AICore must not resample them a second time (the catalog's
        // "balanced" default turned a 512x288 video frame into 688x384, i.e.
        // 43x24 patches instead of the Space's 32x18, and tripled the memory
        // of the joint forward). See kPi4ImageSize.
        const bool pi4Flow = m_settings.keepFramePoints;
        // Keyframe SLAM computes its token budget against the resolved grid;
        // pin the preprocessing long side to the one used for the budget so
        // patches_per_frame always matches inference.
        aicore_multi_view_recon_options_set_image_size(
                opts, loopSlamSequence ? loopLongSide
                                       : (pi4Flow ? kPi4ImageSize
                                                  : m_settings.imageSize));
        resizeMode = pi4Flow ? QString::fromLatin1(kPi4ResizeMode)
                             : m_settings.resizeMode;
        aicore_multi_view_recon_options_set_resize_mode(
                opts, resizeMode.toUtf8().constData());
        aicore_multi_view_recon_options_set_tracking(
                opts, m_settings.tracking ? 1 : 0, m_settings.queryFrame);
        int outHeight = m_settings.outHeight;
        int outWidth = m_settings.outWidth;
        if (m_settings.outSizeOriginal) {
            QSize original;
            if (!videoFrames.isEmpty()) {
                original = videoFrames.first().size();
            } else if (!inputPaths.isEmpty()) {
                int originalWidth = 0;
                int originalHeight = 0;
                if (MultiViewReconLoopSlam::orientedImageSize(
                            inputPaths.first(), &originalWidth,
                            &originalHeight)) {
                    original = QSize(originalWidth, originalHeight);
                }
            }
            if (original.isValid() && original.width() > 0 &&
                original.height() > 0) {
                outHeight = original.height();
                outWidth = original.width();
            } else {
                emit logMessage(
                        tr("[Warning] Cannot read the original image size; "
                           "keeping the model input grid for the MoGe "
                           "output."));
                outHeight = outWidth = 0;
            }
        }
        aicore_multi_view_recon_options_set_out_size(opts, outHeight, outWidth);
        // LoopMap only: adaptive refinement loop controls (other architectures
        // ignore them).
        aicore_multi_view_recon_options_set_max_steps(opts,
                                                      m_settings.loopMaxSteps);
        aicore_multi_view_recon_options_set_cutoff(opts, m_settings.loopCutoff);
        aicore_multi_view_recon_options_set_patience(opts,
                                                     m_settings.loopPatience);
        aicore_multi_view_recon_options_set_decode_all(
                opts, m_settings.loopDecodeAll ? 1 : 0);
        aicore_multi_view_recon_options_set_f32_accuracy(
                opts, m_settings.loopF32Accuracy ? 1 : 0);
        if (!m_settings.loopDecodeAll && !m_settings.loopDecodeSteps.empty()) {
            aicore_multi_view_recon_options_set_decode_steps(
                    opts, m_settings.loopDecodeSteps.data(),
                    (int)m_settings.loopDecodeSteps.size());
        }
        aicore_multi_view_recon_options_set_accelerate(
                opts, m_settings.loopAccelerate.toUtf8().constData());
        aicore_multi_view_recon_options_set_accelerate_backend(
                opts, m_settings.loopAccelerateBackend.toUtf8().constData());
        aicore_multi_view_recon_options_set_memory_preset(
                opts, m_settings.loopMemoryPreset.toUtf8().constData());
        if (m_settings.loopQuantizeWeights >= 0) {
            aicore_multi_view_recon_options_set_quantize_weights(
                    opts, m_settings.loopQuantizeWeights);
        }
        if (m_settings.loopChunkTokens > 0) {
            aicore_multi_view_recon_options_set_chunk_tokens(
                    opts, m_settings.loopChunkTokens);
        }
        aicore_multi_view_recon_options_set_retained_outputs(
                opts, m_settings.loopRetainedOutputs);
        aicore_multi_view_recon_options_set_num_gpus(opts,
                                                     m_settings.loopNumGpus);

        const auto loadT0 = std::chrono::steady_clock::now();
        m_pendingCtx = aicore_multi_view_recon_load_opts(
                m_settings.modelPath.toUtf8().constData(), opts);
        loadMs = msSince(loadT0);
        aicore_multi_view_recon_options_free(opts);
        if (m_pendingCtx == nullptr ||
            aicore_multi_view_recon_is_ready(m_pendingCtx) == 0) {
            const char* err =
                    m_pendingCtx
                            ? aicore_multi_view_recon_last_error(m_pendingCtx)
                            : nullptr;
            emit logMessage(tr("[Error] Model load failed: %1")
                                    .arg(err != nullptr
                                                 ? QString::fromUtf8(err)
                                                 : QStringLiteral("unknown")));
            return false;
        }
    }
    const QString loadedArch = QString::fromUtf8(
            aicore_multi_view_recon_result_architecture(m_pendingCtx));
    loopmapProgress = loadedArch == QStringLiteral("loopmap");
    if (loopmapProgress) totalSteps = kLoopProgressTotal;
    if (!reuseCachedContext) {
        if (loopmapProgress)
            step = 10;
        else
            ++step;
        emit progressUpdate(step, totalSteps, tr("Decoding views..."));
    }
    if (reuseCachedContext) {
        emit logMessage(
                tr("[MultiViewRecon] Continue the loop: reusing the cached "
                   "LoopMap context (%1, device %2).")
                        .arg(loadedArch,
                             QString::fromUtf8(
                                     aicore_multi_view_recon_context_device(
                                             m_pendingCtx))));
    }
    emit modelInfoReady(
            tr("[MultiViewRecon] Model loaded (%1, device %2, "
               "%3 threads).")
                    .arg(loadedArch,
                         QString::fromUtf8(
                                 aicore_multi_view_recon_context_device(
                                         m_pendingCtx)))
                    .arg(aicore_multi_view_recon_context_threads(
                            m_pendingCtx)));
    if (loadedArch == QStringLiteral("loopmap")) {
        const QString accelPreset = QString::fromLatin1(
                aicore_multi_view_recon_context_accelerate_preset(
                        m_pendingCtx));
        const QString accelBackend = QString::fromLatin1(
                aicore_multi_view_recon_context_accelerate_backend(
                        m_pendingCtx));
        const QString memoryPreset = QString::fromLatin1(
                aicore_multi_view_recon_context_memory_preset(m_pendingCtx));
        emit logMessage(
                tr("[MultiViewRecon] LoopMap schedule: accelerate=%1 "
                   "(accelerated=%2), accelerate_backend=%3, "
                   "memory_preset=%4, quantize_weights=%5, "
                   "retained_outputs=%6, f32_accuracy=%7).")
                        .arg(accelPreset)
                        .arg(aicore_multi_view_recon_context_accelerated(
                                m_pendingCtx))
                        .arg(accelBackend)
                        .arg(memoryPreset)
                        .arg(aicore_multi_view_recon_context_quantize_weights(
                                m_pendingCtx))
                        .arg(aicore_multi_view_recon_context_retained_outputs(
                                m_pendingCtx))
                        .arg(m_settings.loopF32Accuracy ? 1 : 0));
    }

    // Decode + borrow every view. Courtyard-class scenes are 38 x 6201x4135
    // PNGs and serial decoding alone costs tens of seconds of wall time
    // that reads as a hang; the images are independent, so the pool maps
    // cleanly over views.
    const auto decodeT0 = std::chrono::steady_clock::now();
    QVector<QImage> sources;
    sources.reserve(viewCount);
    std::vector<aicore_image_view> views;
    views.reserve(viewCount);
    if (!videoFrames.isEmpty()) {
        sources = videoFrames;
    } else if (continuing) {
        // Resume from a cached state without retained preview images: the
        // state carries everything the model needs.
        emit logMessage(
                tr("[MultiViewRecon] Continue the loop: no retained image "
                   "previews; resuming from the cached loop state."));
    } else {
        emit logMessage(tr("[MultiViewRecon] Decoding %1 views (parallel)...")
                                .arg(viewCount));
        std::vector<QImage> decoded((size_t)viewCount);
        std::vector<int> decodeIdx((size_t)viewCount);
        for (int i = 0; i < viewCount; ++i) decodeIdx[(size_t)i] = i;
        // Read-only access only: the list is implicitly shared with the
        // dialog's Settings copy, so a non-const operator[] from the pool
        // threads would race on detach() and corrupt the heap.
        const QStringList& paths = inputPaths;
        QtConcurrent::blockingMap(decodeIdx, [&](int i) {
            QImageReader reader(paths.at(i));
            reader.setAutoTransform(true);
            decoded[(size_t)i] =
                    reader.read().convertToFormat(QImage::Format_RGB888);
        });
        for (int i = 0; i < viewCount; ++i) {
            if (decoded[(size_t)i].isNull()) {
                emit logMessage(tr("[Error] Failed to decode image: %1")
                                        .arg(paths.at(i)));
                return false;
            }
            sources.append(decoded[(size_t)i]);
        }
        // pi4 page: the official loader resizes every image to the first
        // frame's 512 target before the model sees it.
        if (m_settings.keepFramePoints &&
            !MultiViewReconPi4Sampling::resizeFrames(&sources, kPi4ImageSize)) {
            emit logMessage(
                    tr("[Error] Failed to resize the input images to "
                       "the Pi4 target size."));
            return false;
        }
    }
    if (m_settings.keepFramePoints) m_result.frameImages = sources;
    if ((int)sources.size() == viewCount) {
        for (int i = 0; i < viewCount; ++i) {
            // Shared AICore QImage->borrowed-view mapping (stride-aware,
            // format checked) - no per-worker reimplementation.
            const aicore_image_view view =
                    ecvAICoreRuntime::makeImageView(sources[i]);
            if (view.data == nullptr) {
                emit logMessage(tr("[Error] Unsupported image format: %1")
                                        .arg(inputPaths.value(i)));
                return false;
            }
            views.push_back(view);
        }
    }
    const aicore_image_view* viewPtr = views.empty() ? nullptr : views.data();
    decodeMs = msSince(decodeT0);
    if (loopmapProgress) {
        loopDecodeStep = 10 + std::min(140, std::max(1, viewCount) * 2);
        step = loopDecodeStep;
        emit progressUpdate(step, totalSteps,
                            tr("Running LoopMap refinement..."));
    } else {
        emit progressUpdate(++step, totalSteps,
                            tr("Running multi-view inference..."));
    }

    // ---- one shared driver for GUI and headless ---------------------------
    // Single pass is the default and the best-quality path; the worker logs
    // the runtime-measured graph memory after the forward. Larger sets, or
    // the responsive toggle, stream sliding windows (overlap 2) aligned by
    // a dense per-pixel Sim3 on the shared frames; a pass the device cannot
    // hold is halved automatically (see Result::framesPerPass).
    MultiViewReconReconstruction::Options ro;
    // Tracking is one joint forward over every sampled frame (the driver
    // enforces it); the log below must agree with the pass it announces.
    // LoopMap's memory-efficient schedule (on/offload) chunks internally
    // while keeping one joint attention, so the shared driver keeps all
    // views in a single forward instead of applying its own overlapping
    // sliding windows.
    const bool loopmapJoint =
            loadedArch == QStringLiteral("loopmap") &&
            !m_settings.responsiveStreaming &&
            (QString::fromLatin1(
                     aicore_multi_view_recon_context_accelerate_preset(
                             m_pendingCtx)) != QStringLiteral("off") ||
             QString::fromLatin1(aicore_multi_view_recon_context_memory_preset(
                     m_pendingCtx)) != QStringLiteral("off"));
    ro.maxFramesPerPass = continuing                            ? viewCount
                          : m_settings.tracking || loopmapJoint ? viewCount
                          : m_settings.responsiveStreaming
                                  ? 16
                                  : std::max(2, m_settings.maxFramesPerPass);
    ro.overlap = 2;
    ro.buildCloud = m_settings.addPointCloud || m_settings.addPerViewClouds;
    ro.depthEdgeRtol = m_settings.depthEdgeRtol;
    ro.tracking = m_settings.tracking;
    ro.queryFrame = m_settings.queryFrame;
    ro.keepFramePoints = m_settings.keepFramePoints;
    ro.captureLoopPasses = loadedArch == QStringLiteral("loopmap");
    ro.bundleAdjust = m_settings.bundleAdjust;
    ro.loopProgress = [&](int chunk, int passStep, int maxSteps,
                          double signalRmse, bool endpoint, double passMs,
                          double elapsedMs) {
        const QString signalText =
                MultiViewReconLoopState::formatLoopSignal(signalRmse, 7);
        emit logMessage(tr("[MultiViewRecon] LoopMap chunk %1 pass %2/%3: "
                           "latent_rmse\u2193=%4 (unitless, cutoff=%5), "
                           "pass_ms=%6 ms, elapsed_ms=%7 ms%8")
                                .arg(chunk)
                                .arg(passStep)
                                .arg(maxSteps)
                                .arg(signalText)
                                .arg(m_settings.loopCutoff, 0, 'g', 4)
                                .arg(passMs, 0, 'f', 1)
                                .arg(elapsedMs, 0, 'f', 1)
                                .arg(endpoint ? tr(" [K_stop]") : QString()));
        ++loopPassProgressCount;
        step = loopPassStep(loopPassProgressCount);
        emit progressUpdate(step, totalSteps,
                            tr("LoopMap refinement pass %1/%2...")
                                    .arg(passStep)
                                    .arg(maxSteps));
    };
    if (continuing) {
        // The continuation only consumes the new decoded passes: skip the
        // cloud/filter/BA work that belongs to the first run.
        ro.buildCloud = false;
        ro.keepFramePoints = false;
        ro.bundleAdjust = false;
        ro.tracking = false;
        ro.maxFramesPerPass = viewCount;
    }
    const int K = std::min(viewCount, ro.maxFramesPerPass);
    const size_t passes =
            MultiViewReconGeometry::plan_chunk_starts(viewCount, K, ro.overlap)
                    .size();
    if (passes > 1) {
        emit logMessage(
                tr("[MultiViewRecon] %1 frames stream in %2 chunks of up "
                   "to %3 frames (overlap 2, dense shared-frame Sim3 "
                   "alignment%4).")
                        .arg(viewCount)
                        .arg(passes)
                        .arg(K)
                        .arg(m_settings.responsiveStreaming
                                     ? tr("; responsive streaming")
                                     : tr("; above the single-pass budget, "
                                          "quality slightly below "
                                          "single-pass")));
    }
    emit logMessage(
            tr("[MultiViewRecon] Running %1 forward(s) over %2 frames - each "
               "forward is one blocking GPU call; memory scales with the "
               "architecture and view count (an oversized pass halves "
               "automatically).")
                    .arg(passes)
                    .arg(viewCount));

    MultiViewReconReconstruction::Result rec;
    std::string error;
    int rc = MultiViewReconReconstruction::kError;
    bool stateReused = false;
    QString continueModeLabel =
            continuing ? QStringLiteral("continue") : QStringLiteral("fresh");
    const auto invokeDriver =
            [&](MultiViewReconReconstruction::Options& options,
                MultiViewReconReconstruction::Result* outRec,
                std::string* outError, bool withRasters,
                bool reportProgress) -> int {
        return MultiViewReconReconstruction::run(
                m_pendingCtx, viewPtr, viewCount, options, outRec, outError,
                [&](const MultiViewReconReconstruction::ChunkView& cv, int i,
                    int g) {
                    if (withRasters && m_settings.addDepthRasters) {
                        appendViewRasters(cv.ctx, i, g);
                    }
                    if (reportProgress) {
                        finalizeLoopProgress();
                        if (loopmapProgress) {
                            ++loopAssembledViews;
                            const int assemblySpan = loopPostSpan * 12 / 100;
                            step = loopPostBase +
                                   assemblySpan * loopAssembledViews /
                                           std::max(1, viewCount);
                        } else {
                            ++step;
                        }
                        emit progressUpdate(
                                step, totalSteps,
                                tr("Assembling view points (%1/%2)...")
                                        .arg(g + 1)
                                        .arg(viewCount));
                    }
                },
                [](int, int) { return aicore_cancel_requested() == 0; },
                []() { return aicore_cancel_requested() != 0; },
                [this](const std::string& note) {
                    emit logMessage(tr("[MultiViewRecon] Device memory: %1 -> "
                                       "halving the pass size.")
                                            .arg(QString::fromStdString(note)));
                });
    };
    const auto reconstructT0 = std::chrono::steady_clock::now();
    if (continuing) {
        const int totalMaxSteps = std::max(1, m_settings.loopMaxSteps);
        const int prevExecuted = std::max(1, resumeInfo.prevExecutedSteps);
        int prevMaxDecoded = resumeInfo.prevStopStep;
        for (int stepValue : resumeInfo.prevDecodedSteps) {
            prevMaxDecoded = std::max(prevMaxDecoded, stepValue);
        }
        const auto setCtxLoop = [&](int maxSteps, bool decodeAll,
                                    const std::vector<int>& decode) {
            aicore_multi_view_recon_ctx_set_max_steps(m_pendingCtx,
                                                      std::max(1, maxSteps));
            aicore_multi_view_recon_ctx_set_decode_all(m_pendingCtx,
                                                       decodeAll ? 1 : 0);
            aicore_multi_view_recon_ctx_set_decode_steps(
                    m_pendingCtx,
                    decodeAll || decode.empty() ? nullptr : decode.data(),
                    decodeAll ? 0 : (int)decode.size());
        };
        const auto newDecodeSteps = [&](int stateStepsDone) {
            if (resumeInfo.loopDecodeAll) return std::vector<int>{};
            const int firstAllowed =
                    std::max(stateStepsDone + 1, prevMaxDecoded + 1);
            return MultiViewReconLoopState::continuationDecodeSteps(
                    false, firstAllowed, resumeInfo.prevDecodedSteps,
                    m_settings.loopDecodeSteps, totalMaxSteps);
        };
        const auto decodeStepsText = [](bool decodeAll,
                                        const std::vector<int>& decode) {
            if (decodeAll) return QStringLiteral("all");
            QStringList parts;
            for (int value : decode) parts << QString::number(value);
            return parts.join(QLatin1Char(','));
        };
        const bool hasRetainedImages = (int)sources.size() == viewCount;
        const auto tryResumeState = [&]() -> bool {
            if (aicore_cancel_requested()) {
                rc = MultiViewReconReconstruction::kCancelled;
                return false;
            }
            loopStateGuard.reset();
            loopStateGuard.state = aicore_multi_view_recon_loop_state_load(
                    resumeInfo.statePath.toUtf8().constData());
            if (loopStateGuard.state == nullptr) {
                emit logMessage(
                        tr("[Warning] LoopMap state cache could not be loaded: "
                           "%1")
                                .arg(resumeInfo.statePath));
                return false;
            }
            const int stateDone = aicore_multi_view_recon_loop_state_steps_done(
                    loopStateGuard.state);
            if (totalMaxSteps <= stateDone) {
                emit logMessage(
                        tr("[Warning] LoopMap state cache already covers pass "
                           "%1 (target %2).")
                                .arg(stateDone)
                                .arg(totalMaxSteps));
                loopStateGuard.reset();
                return false;
            }
            const std::vector<int> decode = newDecodeSteps(stateDone);
            if (decode.empty() && !resumeInfo.loopDecodeAll) {
                loopStateGuard.reset();
                return false;
            }
            setCtxLoop(totalMaxSteps, resumeInfo.loopDecodeAll, decode);
            MultiViewReconReconstruction::Options ro2 = ro;
            ro2.resumeState = loopStateGuard.state;
            ro2.captureLoopState = nullptr;
            ro2.maxFramesPerPass = viewCount;
            MultiViewReconReconstruction::Result delta;
            std::string deltaError;
            const int r = invokeDriver(ro2, &delta, &deltaError, false, true);
            if (r != MultiViewReconReconstruction::kOk) {
                emit logMessage(
                        tr("[Warning] LoopMap state resume failed (%1); "
                           "falling back.")
                                .arg(QString::fromStdString(deltaError)));
                loopStateGuard.reset();
                return false;
            }
            rec = std::move(delta);
            error = deltaError;
            rc = r;
            stateReused = true;
            continueModeLabel = QStringLiteral("resume_state");
            emit logMessage(
                    tr("[MultiViewRecon] LoopMap continue: resumed GPU loop "
                       "state at pass %1 -> %2 (resume_state, delta decode "
                       "steps [%3]).")
                            .arg(stateDone)
                            .arg(totalMaxSteps)
                            .arg(decodeStepsText(resumeInfo.loopDecodeAll,
                                                  decode)));
            return true;
        };
        const auto tryRebuildThenResume = [&]() -> bool {
            if (aicore_cancel_requested()) {
                rc = MultiViewReconReconstruction::kCancelled;
                return false;
            }
            if (!hasRetainedImages) return false;
            loopStateGuard.reset();
            setCtxLoop(prevExecuted, false, {});
            MultiViewReconReconstruction::Options ro1 = ro;
            ro1.captureLoopPasses = false;
            ro1.buildCloud = false;
            ro1.keepFramePoints = false;
            ro1.bundleAdjust = false;
            ro1.tracking = false;
            ro1.maxFramesPerPass = viewCount;
            ro1.captureLoopState = &loopStateGuard.state;
            ro1.resumeState = nullptr;
            ro1.loopProgress = {};
            MultiViewReconReconstruction::Result rebuildRec;
            std::string rebuildError;
            const int r1 =
                    invokeDriver(ro1, &rebuildRec, &rebuildError, false, false);
            if (r1 != MultiViewReconReconstruction::kOk ||
                loopStateGuard.state == nullptr) {
                emit logMessage(
                        tr("[Warning] LoopMap state rebuild from retained "
                           "images failed (%1).")
                                .arg(QString::fromStdString(
                                        rebuildError.empty()
                                                ? std::string("no state "
                                                              "captured")
                                                : rebuildError)));
                loopStateGuard.reset();
                return false;
            }
            const int stateDone = aicore_multi_view_recon_loop_state_steps_done(
                    loopStateGuard.state);
            if (totalMaxSteps <= stateDone) {
                loopStateGuard.reset();
                return false;
            }
            const std::vector<int> decode = newDecodeSteps(stateDone);
            if (decode.empty() && !resumeInfo.loopDecodeAll) {
                loopStateGuard.reset();
                return false;
            }
            setCtxLoop(totalMaxSteps, resumeInfo.loopDecodeAll, decode);
            MultiViewReconReconstruction::Options ro2 = ro;
            ro2.resumeState = loopStateGuard.state;
            ro2.captureLoopState = nullptr;
            ro2.maxFramesPerPass = viewCount;
            MultiViewReconReconstruction::Result delta;
            std::string deltaError;
            const int r2 = invokeDriver(ro2, &delta, &deltaError, false, true);
            if (r2 != MultiViewReconReconstruction::kOk) {
                emit logMessage(
                        tr("[Warning] LoopMap resume after state rebuild "
                           "failed (%1); falling back.")
                                .arg(QString::fromStdString(deltaError)));
                loopStateGuard.reset();
                return false;
            }
            rec = std::move(delta);
            error = deltaError;
            rc = r2;
            stateReused = true;
            continueModeLabel = QStringLiteral("rebuild_state_resume");
            emit logMessage(
                    tr("[MultiViewRecon] LoopMap continue: state cache "
                       "unavailable; rebuilt the state from retained "
                       "processed images to pass %1 then resumed to %2 "
                       "(rebuild_state_resume, delta decode steps [%3]).")
                            .arg(stateDone)
                            .arg(totalMaxSteps)
                            .arg(decodeStepsText(resumeInfo.loopDecodeAll,
                                                  decode)));
            return true;
        };
        const auto tryFullRerun = [&]() -> bool {
            if (aicore_cancel_requested()) {
                rc = MultiViewReconReconstruction::kCancelled;
                return false;
            }
            if (!hasRetainedImages) {
                error = "no retained processed images for a full rerun";
                emit logMessage(tr("[Warning] LoopMap full rerun skipped: %1")
                                        .arg(QString::fromStdString(error)));
                return false;
            }
            loopStateGuard.reset();
            const std::vector<int> decode =
                    MultiViewReconLoopState::continuationDecodeSteps(
                            resumeInfo.loopDecodeAll, prevMaxDecoded + 1,
                            resumeInfo.prevDecodedSteps,
                            m_settings.loopDecodeSteps, totalMaxSteps);
            setCtxLoop(totalMaxSteps, false, decode);
            MultiViewReconReconstruction::Options ro2 = ro;
            ro2.captureLoopState = &loopStateGuard.state;
            ro2.resumeState = nullptr;
            ro2.maxFramesPerPass = viewCount;
            MultiViewReconReconstruction::Result delta;
            std::string deltaError;
            const int r = invokeDriver(ro2, &delta, &deltaError, false, true);
            if (r != MultiViewReconReconstruction::kOk) {
                error = deltaError;
                rc = r;
                emit logMessage(
                        tr("[Warning] LoopMap full rerun from retained "
                           "images failed (%1).")
                                .arg(QString::fromStdString(deltaError)));
                return false;
            }
            rec = std::move(delta);
            error = deltaError;
            rc = r;
            continueModeLabel = QStringLiteral("full_rerun_retained_images");
            emit logMessage(
                    tr("[MultiViewRecon] LoopMap continue: full rerun from "
                       "retained processed images to pass %1 "
                       "(full_rerun_retained_images, decode steps [%2]).")
                            .arg(totalMaxSteps)
                            .arg(decodeStepsText(false, decode)));
            return true;
        };
        int mode = resumeInfo.mode;
        bool okMode = false;
        if (mode ==
            static_cast<int>(
                    MultiViewReconLoopState::ContinueMode::ResumeState)) {
            okMode = tryResumeState();
            if (!okMode) {
                mode = static_cast<int>(MultiViewReconLoopState::ContinueMode::
                                                RebuildStateThenResume);
                okMode = tryRebuildThenResume();
            }
            if (!okMode) {
                mode = static_cast<int>(
                        MultiViewReconLoopState::ContinueMode::FullRerun);
                okMode = tryFullRerun();
            }
        } else if (mode ==
                   static_cast<int>(MultiViewReconLoopState::ContinueMode::
                                            RebuildStateThenResume)) {
            okMode = tryRebuildThenResume();
            if (!okMode) {
                mode = static_cast<int>(
                        MultiViewReconLoopState::ContinueMode::FullRerun);
                okMode = tryFullRerun();
            }
        } else {
            okMode = tryFullRerun();
            if (!okMode && !resumeInfo.statePath.isEmpty()) {
                okMode = tryResumeState();
            }
        }
        if (!okMode) {
            if (rc == MultiViewReconReconstruction::kCancelled) {
                m_cancelled = true;
                emit logMessage(tr("[MultiViewRecon] Cancelled."));
            } else if (rc != MultiViewReconReconstruction::kOk) {
                emit logMessage(tr("[Error] Continue the loop failed: %1")
                                        .arg(QString::fromStdString(error)));
            }
            reconstructMs = msSince(reconstructT0);
            return false;
        }
    } else {
        if (loadedArch == QStringLiteral("loopmap") &&
            !m_settings.loopStatePath.isEmpty()) {
            ro.captureLoopState = &loopStateGuard.state;
            ro.maxFramesPerPass = viewCount;
        }
        rc = invokeDriver(ro, &rec, &error, true, true);
    }
    reconstructMs = msSince(reconstructT0);
    if (rc == MultiViewReconReconstruction::kCancelled) {
        m_cancelled = true;
        emit logMessage(tr("[MultiViewRecon] Cancelled."));
        return false;
    }
    if (rc != MultiViewReconReconstruction::kOk) {
        emit logMessage(tr("[Error] Inference failed: %1")
                                .arg(QString::fromStdString(error)));
        return false;
    }
    for (const std::string& note : rec.memoryNotes) {
        emit logMessage(tr("[MultiViewRecon] Device memory: %1 -> halving the "
                           "pass size.")
                                .arg(QString::fromStdString(note)));
    }
    emit logMessage(
            tr("[MultiViewRecon] Done in %1 ms (prep %2 ms, infer %3 ms, "
               "post %4 ms)")
                    .arg(rec.e2eMs, 0, 'f', 0)
                    .arg(rec.preprocessMs, 0, 'f', 0)
                    .arg(rec.inferenceMs, 0, 'f', 0)
                    .arg(rec.postprocessMs, 0, 'f', 0));
    if (rec.memory.abi_version != 0 &&
        (rec.memory.valid_fields & AICORE_MVR_MEM_GRAPH) &&
        rec.memory.views > 0) {
        const double mib = 1024.0 * 1024.0;
        const double graphMiB = double(rec.memory.graph_bytes) / mib;
        QString line =
                tr("[MultiViewRecon] Device memory: weights %1 MiB, graph "
                   "%2 MiB (avg %3 MiB/frame over %4 views)")
                        .arg(double(rec.memory.weights_bytes) / mib, 0, 'f', 0)
                        .arg(graphMiB, 0, 'f', 0)
                        .arg(graphMiB / double(rec.memory.views), 0, 'f', 0)
                        .arg(rec.memory.views);
        if (rec.memory.valid_fields & AICORE_MVR_MEM_TRACKER) {
            line += tr(", tracker %1 MiB")
                            .arg(double(rec.memory.tracker_bytes) / mib, 0, 'f',
                                 0);
        }
        if (rec.memory.valid_fields & AICORE_MVR_MEM_SCRATCH) {
            line += tr(", op scratch <= %1 MiB")
                            .arg(double(rec.memory.scratch_bound_bytes) / mib,
                                 0, 'f', 0);
        }
        if (rec.memory.valid_fields & AICORE_MVR_MEM_DEVICE) {
            line += tr(", free %1 / %2 MiB")
                            .arg(double(rec.memory.device_free_bytes) / mib, 0,
                                 'f', 0)
                            .arg(double(rec.memory.device_total_bytes) / mib, 0,
                                 'f', 0);
        }
        emit logMessage(line + QLatin1Char('.'));
    }
    if (m_settings.bundleAdjust) {
        const MultiViewReconBundleAdjust::Report& ba = rec.ba;
        if (ba.ok) {
            emit logMessage(
                    tr("[MultiViewRecon] Bundle adjustment (%1): %2 tracks, "
                       "%3 observations, reprojection %4 -> %5 px, %6 ms.")
                            .arg(QString::fromStdString(ba.backend))
                            .arg(ba.tracks)
                            .arg(ba.observations)
                            .arg(ba.initialRmsePx, 0, 'f', 3)
                            .arg(ba.finalRmsePx, 0, 'f', 3)
                            .arg(ba.elapsedMs, 0, 'f', 0));
        } else {
            emit logMessage(tr("[MultiViewRecon] Bundle adjustment skipped: %1")
                                    .arg(QString::fromStdString(ba.message)));
        }
    }
    if (rec.framesPerPass != rec.requestedFramesPerPass) {
        emit logMessage(tr("[MultiViewRecon] Ran %1 views per pass (%2 chunks) "
                           "instead of %3.")
                                .arg(rec.framesPerPass)
                                .arg(rec.chunks.size())
                                .arg(rec.requestedFramesPerPass));
    }
    for (size_t ci = 1; ci < rec.chunks.size(); ++ci) {
        const MultiViewReconReconstruction::Chunk& c = rec.chunks[ci];
        emit logMessage(tr("[MultiViewRecon] Chunk %1 (frames %2..%3): Sim3 "
                           "scale %4 from %5 shared pixels, median "
                           "residual %6.")
                                .arg(ci)
                                .arg(c.start)
                                .arg(c.start + c.count - 1)
                                .arg(c.toGlobal.s, 0, 'f', 4)
                                .arg(c.correspondences)
                                .arg(c.residualMedian, 0, 'g', 4));
    }
    size_t loopChunkCount = 0, loopExecutedPasses = 0;
    double loopInferenceMs = 0.0;
    for (size_t ci = 0; ci < rec.chunks.size(); ++ci) {
        const MultiViewReconReconstruction::Chunk& c = rec.chunks[ci];
        if (c.loopPassCount <= 0) continue;
        ++loopChunkCount;
        loopExecutedPasses += (size_t)std::max(0, c.loopExecutedSteps);
        loopInferenceMs += c.loopTiming.inferenceTotalMs;
        emit logMessage(
                tr("[MultiViewRecon] LoopMap chunk %1: K_stop\u2193 %2 passes "
                   "(%3) executed=%4 passes, decoded=%5 pass(es), signals=%6 "
                   "(max_steps=%7 passes, cutoff=%8 unitless, patience=%9).")
                        .arg(ci)
                        .arg(c.loopStopStep)
                        .arg(c.loopStopped ? tr("rule fired") : tr("max_steps"))
                        .arg(c.loopExecutedSteps)
                        .arg(c.loopPassCount)
                        .arg(c.loopSignals.size())
                        .arg(m_settings.loopMaxSteps)
                        .arg(m_settings.loopCutoff, 0, 'g', 4)
                        .arg(m_settings.loopPatience));
        QStringList signalList;
        for (float s : c.loopSignals) {
            signalList << QString::number((double)s, 'g', 7);
        }
        emit logMessage(
                tr("[MultiViewRecon] LoopMap chunk %1 latent_rmse signals "
                   "(unitless): [%2]")
                        .arg(ci)
                        .arg(signalList.join(QStringLiteral(", "))));
        if (!c.loopPassMs.empty()) {
            QStringList passList;
            for (size_t pi = 0; pi < c.loopPassMs.size(); ++pi) {
                const int step = pi < c.loopTimingSteps.size()
                                         ? c.loopTimingSteps[pi]
                                         : int(pi + 1);
                passList << tr("#%1 %2 ms")
                                    .arg(step)
                                    .arg(c.loopPassMs[pi], 0, 'f', 1);
            }
            emit logMessage(tr("[MultiViewRecon] LoopMap chunk %1 "
                               "pass_ms: %2")
                                    .arg(ci)
                                    .arg(passList.join(QStringLiteral(", "))));
        }
        emit logMessage(
                tr("[MultiViewRecon] LoopMap chunk %1 timing: "
                   "build_graphs=%2 ms, encode=%3 ms, refine_total=%4 ms, "
                   "decode_total=%5 ms, inference_total=%6 ms, e2e=%7 ms.")
                        .arg(ci)
                        .arg(c.loopTiming.buildGraphsMs, 0, 'f', 1)
                        .arg(c.loopTiming.encodeMs, 0, 'f', 1)
                        .arg(c.loopTiming.refineTotalMs, 0, 'f', 1)
                        .arg(c.loopTiming.decodeTotalMs, 0, 'f', 1)
                        .arg(c.loopTiming.inferenceTotalMs, 0, 'f', 1)
                        .arg(c.e2eMs, 0, 'f', 1));
    }
    if (loopChunkCount > 0) {
        emit logMessage(tr("[MultiViewRecon] LoopMap total: %1 chunk(s), %2 "
                           "executed pass(es), inference_total=%3 ms.")
                                .arg(loopChunkCount)
                                .arg(loopExecutedPasses)
                                .arg(loopInferenceMs, 0, 'f', 1));
    }

    // Reference frame (benchmark scene_meta.json: upstream e2e_full_scene.py
    // --align gt, the frame of the published upstream e2e PLYs; or the
    // user's model_aligner file). Before the cameras and the cloud are
    // copied out, so every output shares it. A continuation applies the
    // stored Sim3 to the new passes instead of fitting a second frame.
    bool anchored = false;
    if (continuing) {
        if (resumeInfo.anchored && resumeInfo.anchorR.size() == 9 &&
            resumeInfo.anchorT.size() == 3) {
            MultiViewReconGeometry::Sim3 anchor;
            anchor.s = resumeInfo.anchorS;
            std::memcpy(anchor.R, resumeInfo.anchorR.constData(),
                        9 * sizeof(float));
            std::memcpy(anchor.t, resumeInfo.anchorT.constData(),
                        3 * sizeof(float));
            MultiViewReconReconstruction::transform_result(rec, anchor);
            anchored = true;
        }
        m_result.referenceFrame = resumeInfo.referenceFrame;
        m_result.referenceScale = resumeInfo.referenceScale;
        for (int k = 0; k < 3; ++k) {
            m_result.referenceOffset[k] = resumeInfo.referenceOffset[k];
        }
        m_result.loopAnchored = resumeInfo.anchored;
        m_result.loopAnchorR = resumeInfo.anchorR;
        m_result.loopAnchorT = resumeInfo.anchorT;
        m_result.loopAnchorS = resumeInfo.anchorS;
    } else if (!referencePath.isEmpty()) {
        bool hasPosedView = false;
        for (int v = 0; v < rec.views && !hasPosedView; ++v) {
            const size_t base = (size_t)v * 16;
            if (base + 16 <= rec.c2w.size() &&
                std::isfinite(rec.c2w[base + 3]) &&
                std::isfinite(rec.c2w[base + 7]) &&
                std::isfinite(rec.c2w[base + 11])) {
                hasPosedView = true;
            }
        }
        if (!hasPosedView) {
            const QString arch = QString::fromStdString(rec.architecture);
            if (m_settings.refImagesPath.isEmpty()) {
                emit logMessage(
                        tr("[MultiViewRecon] Reference-frame anchor skipped: "
                           "%1 publishes no camera poses; keeping the "
                           "model's camera frame.")
                                .arg(arch));
            } else {
                emit logMessage(
                        tr("[Error] Reference-frame anchor (%1): %2 "
                           "publishes no camera poses and cannot be anchored "
                           "with reference camera centers.")
                                .arg(referencePath)
                                .arg(arch));
                return false;
            }
        } else {
            MultiViewReconReconstruction::ReferenceAnchor anchor;
            std::string anchorError;
            if (!MultiViewReconReconstruction::anchor_to_reference(
                        rec, reference.centers, &anchor, &anchorError)) {
                emit logMessage(
                        tr("[Error] Reference-frame anchor (%1): %2")
                                .arg(referencePath,
                                     QString::fromStdString(anchorError)));
                return false;
            }
            anchored = true;
            m_result.referenceFrame = referencePath;
            m_result.referenceScale = anchor.sim3.s;
            for (int k = 0; k < 3; ++k)
                m_result.referenceOffset[k] = reference.offset[k];
            m_result.loopAnchored = true;
            m_result.loopAnchorR.resize(9);
            for (int k = 0; k < 9; ++k) {
                m_result.loopAnchorR[k] = anchor.sim3.R[k];
            }
            m_result.loopAnchorT.resize(3);
            for (int k = 0; k < 3; ++k) {
                m_result.loopAnchorT[k] = anchor.sim3.t[k];
            }
            m_result.loopAnchorS = anchor.sim3.s;
            emit logMessage(
                    tr("[MultiViewRecon] Anchored to the reference frame "
                       "(%1): Sim3 scale %2 from %3 cameras, median "
                       "camera-center residual %4 (spread across the "
                       "camera path %5).")
                            .arg(referencePath)
                            .arg(anchor.sim3.s, 0, 'f', 4)
                            .arg(anchor.pairs)
                            .arg(anchor.residualMedian, 0, 'g', 4)
                            .arg(anchor.crossSpread, 0, 'g', 4));
            for (size_t ci = 0; ci < anchor.chunks.size(); ++ci) {
                const auto& f = anchor.chunks[ci];
                emit logMessage(
                        tr("[MultiViewRecon]   chunk %1 anchored on its "
                           "own: scale %2 from %3 cameras, residual %4.")
                                .arg(ci)
                                .arg(f.sim3.s, 0, 'f', 4)
                                .arg(f.pairs)
                                .arg(f.residualMedian, 0, 'g', 4));
            }
            if (!anchor.perChunkRefused.empty()) {
                emit logMessage(
                        tr("[MultiViewRecon]   whole chained scene "
                           "anchored at once "
                           "(a chunk cannot be anchored on its own: %1).")
                                .arg(QString::fromStdString(
                                        anchor.perChunkRefused)));
            }
            if (reference.gps) {
                emit logMessage(
                        tr("[MultiViewRecon] GPS references -> local "
                           "East-North-Up metres, origin lat %1 lon %2 "
                           "alt %3 (the file's first line).")
                                .arg(reference.enuOrigin[0], 0, 'f', 8)
                                .arg(reference.enuOrigin[1], 0, 'f', 8)
                                .arg(reference.enuOrigin[2], 0, 'f', 3));
            }
            if (reference.offset[0] != 0.0 || reference.offset[1] != 0.0 ||
                reference.offset[2] != 0.0) {
                emit logMessage(
                        tr("[MultiViewRecon] Large reference coordinates: "
                           "stored relative to (%1, %2, %3), carried as "
                           "the cloud's global shift.")
                                .arg(reference.offset[0], 0, 'f', 1)
                                .arg(reference.offset[1], 0, 'f', 1)
                                .arg(reference.offset[2], 0, 'f', 1));
            }
        }
    }

    // Ground-truth/reference camera trajectory for the LoopMap Studio
    // overlay (official project page: charcoal GT path vs red reconstructed
    // paths). Anchored results already live in the reference frame; with the
    // anchor off, fit one display-only robust Sim3 from the primary cameras
    // to the GT centers and pull the GT path into the model frame. Metrics,
    // exports and camera/cloud data stay untouched.
    if (!continuing && loadedArch == QStringLiteral("loopmap") &&
        viewCount >= 2) {
        std::vector<float> gtCenters;
        bool haveGt = false;
        bool inResultFrame = false;
        if (anchored && !referencePath.isEmpty() &&
            reference.centers.size() >= (size_t)viewCount * 3) {
            gtCenters = reference.centers;
            haveGt = true;
            inResultFrame = true;
        } else {
            const QString overlayMeta =
                    !evalGtPath.isEmpty() ? evalGtPath : referencePath;
            if (!overlayMeta.isEmpty()) {
                QString overlayError;
                if (MultiViewReconSceneMeta::loadCenters(overlayMeta,
                                                         inputPaths, &gtCenters,
                                                         &overlayError)) {
                    haveGt = true;
                } else {
                    emit logMessage(tr("[MultiViewRecon] GT trajectory overlay "
                                       "skipped: %1")
                                            .arg(overlayError));
                }
            }
        }
        if (haveGt) {
            const auto finitePoint = [](const float* p) {
                return std::isfinite(p[0]) && std::isfinite(p[1]) &&
                       std::isfinite(p[2]);
            };
            if (!inResultFrame) {
                std::vector<float> src, dst;
                const int nViews =
                        std::min<int>(viewCount, (int)(gtCenters.size() / 3));
                for (int v = 0; v < nViews; ++v) {
                    if ((size_t)v * 16 + 16 > rec.c2w.size()) continue;
                    const float* pose = &rec.c2w[(size_t)v * 16];
                    const float c[3] = {pose[3], pose[7], pose[11]};
                    const float* g = &gtCenters[(size_t)v * 3];
                    if (!finitePoint(c) || !finitePoint(g)) continue;
                    src.insert(src.end(), c, c + 3);
                    dst.insert(dst.end(), g, g + 3);
                }
                if (src.size() / 3 >= 3) {
                    MultiViewReconGeometry::Sim3 fit;
                    if (MultiViewReconGeometry::robust_sim3(
                                src.data(), dst.data(), src.size() / 3, &fit.s,
                                fit.R, fit.t) == 0) {
                        const auto inv =
                                MultiViewReconGeometry::sim3_inverse(fit);
                        MultiViewReconGeometry::apply_sim3(
                                inv.R, inv.t, inv.s, gtCenters.data(),
                                gtCenters.size() / 3, gtCenters.data());
                        emit logMessage(
                                tr("[MultiViewRecon] GT trajectory aligned "
                                   "to the model frame for display (Sim3 "
                                   "scale %1, %2 camera pairs).")
                                        .arg(inv.s, 0, 'f', 4)
                                        .arg((int)(src.size() / 3)));
                    } else {
                        haveGt = false;
                        emit logMessage(
                                tr("[MultiViewRecon] GT trajectory overlay "
                                   "skipped: degenerate display alignment"));
                    }
                } else {
                    haveGt = false;
                    emit logMessage(tr(
                            "[MultiViewRecon] GT trajectory overlay skipped: "
                            "fewer than 3 matched reference cameras"));
                }
            }
            if (haveGt) {
                int finiteCount = 0;
                for (size_t v = 0; v * 3 + 3 <= gtCenters.size(); ++v) {
                    if (finitePoint(&gtCenters[v * 3])) ++finiteCount;
                }
                if (finiteCount >= 2) {
                    m_result.gtTrajectoryPoints =
                            qtCompatQVectorFromStdVector(gtCenters);
                    emit logMessage(
                            tr("[MultiViewRecon] GT trajectory overlay: %1 "
                               "camera(s)%2.")
                                    .arg(finiteCount)
                                    .arg(inResultFrame
                                                 ? tr(" (reference frame)")
                                                 : tr(" (model frame)")));
                }
            }
        }
    }

    m_result.viewCount = viewCount;
    m_result.architecture = QString::fromStdString(rec.architecture);
    m_result.resolvedDevice = QString::fromStdString(rec.device);
    m_result.e2eMs = rec.e2eMs;
    m_result.modelPath = m_settings.modelPath;
    m_result.sourcePath =
            continuing && !resumeInfo.sourcePath.isEmpty()
                    ? resumeInfo.sourcePath
            : !m_settings.loopVideoPath.isEmpty() ? m_settings.loopVideoPath
            : !m_settings.videoPath.isEmpty()
                    ? m_settings.videoPath
                    : (!inputPaths.isEmpty()
                               ? QFileInfo(inputPaths.first()).absolutePath()
                               : QString());

    // Ground-truth accuracy evaluation (console table + RESULT_JSON
    // accuracy_metrics). No GT is an informational skip, never an Error.
    QJsonObject accuracyMetricsJson;
    bool hasAccuracyMetrics = false;
    if (continuing) {
        // The continuation delta carries no accuracy metrics; the merged
        // result keeps the first run's evaluation.
    } else if (evalGtPath.isEmpty()) {
        emit logMessage(
                QString::fromLatin1(MultiViewReconEvaluation::kNoGtNotice));
    } else {
        if (loopmapProgress) {
            emit progressUpdate(step, totalSteps,
                                tr("Evaluating against ground truth..."));
        }
        const QString memoryLabel =
                loadedArch == QStringLiteral("loopmap")
                        ? QString::fromLatin1(
                                  aicore_multi_view_recon_context_memory_preset(
                                          m_pendingCtx))
                        : QString();
        const int chunkCount = (int)rec.chunks.size();
        const int loopStopStep =
                rec.chunks.empty() ? 0 : rec.chunks.front().loopStopStep;
        const int loopPassCount =
                rec.chunks.empty() ? 0 : rec.chunks.front().loopPassCount;
        const double inferenceMs =
                !rec.chunks.empty() &&
                                rec.chunks.front().loopTiming.inferenceTotalMs >
                                        0
                        ? rec.chunks.front().loopTiming.inferenceTotalMs
                        : rec.e2eMs;
        const MultiViewReconEvaluation::Report evalReport =
                MultiViewReconEvaluation::evaluateScene(
                        rec, loadedArch, m_pendingCtx, inputPaths, evalGtPath,
                        loadedArch == QStringLiteral("loopmap"));
        if (aicore_cancel_requested()) {
            m_cancelled = true;
            emit logMessage(tr("[MultiViewRecon] Cancelled."));
            return false;
        }
        if (evalReport.ok) {
            const QStringList lines = MultiViewReconEvaluation::formatConsole(
                    evalReport,
                    QFileInfo(m_settings.modelPath).completeBaseName(),
                    memoryLabel, resizeMode, loopStopStep,
                    m_settings.loopMaxSteps, loopPassCount, chunkCount,
                    inferenceMs);
            for (const QString& line : lines) emit logMessage(line);
            accuracyMetricsJson = MultiViewReconEvaluation::toJson(evalReport);
            hasAccuracyMetrics = true;
        } else {
            emit logMessage(
                    tr("[MultiViewRecon] Accuracy evaluation failed: %1")
                            .arg(evalReport.error));
        }
    }
    if (loopmapProgress) {
        if (loopEvalExpected) step = loopPostBase + loopPostSpan * 52 / 100;
        if (loopStateExpected) {
            emit progressUpdate(step, totalSteps,
                                tr("Caching LoopMap state..."));
        }
    }

    m_result.hasMetricScale = rec.hasMetricScale;
    m_result.metricScale = rec.metricScale;
    if (rec.intrinsics.size() == (size_t)viewCount * 4) {
        for (float v : rec.intrinsics) {
            if (!std::isfinite(v)) {
                m_result.intrinsics.clear();
                break;
            }
        }
        if (m_result.intrinsics.isEmpty()) {
            m_result.intrinsics = qtCompatQVectorFromStdVector(rec.intrinsics);
        }
    }
    if (!rec.textEmbedding.empty()) {
        m_result.textEmbedding = QByteArray(
                reinterpret_cast<const char*>(rec.textEmbedding.data()),
                (int)(rec.textEmbedding.size() * sizeof(float)));
        m_result.textEmbeddingDim = (int)rec.textEmbedding.size();
    }
    // Cameras: every posed architecture (vggt pose_enc and the pi3/pi4
    // 16-float c2w). The focal in pixels is published by pose_enc only; the
    // pi3 family and pi4 leave it 0 (no DB frustum, the scene bundle needs
    // camera_to_world only, like the official viewer).
    m_result.hasCameras = rec.c2w.size() == (size_t)viewCount * 16;
    for (float v : rec.c2w) {
        if (!std::isfinite(v)) m_result.hasCameras = false;
    }
    if (m_result.hasCameras) {
        m_result.camWidth = rec.width;
        m_result.camHeight = rec.height;
        for (float v : rec.c2w) m_result.camPoses16.append(v);
        for (float f : rec.focalPx) {
            m_result.camFocalPx.append(std::isfinite(f) ? f : 0.0f);
        }
    }
    // pi4 tracking outputs + the scene studio's per-frame dense arrays.
    m_result.denseWidth = rec.width;
    m_result.denseHeight = rec.height;
    if (loadedArch == QStringLiteral("loopmap") && !rec.loopPasses.empty()) {
        m_result.loopStopStep = rec.loopStopStep;
        m_result.loopStopped = rec.loopStopped;
        m_result.loopExecutedSteps = rec.loopExecutedSteps;
        m_result.loopMaxSteps = m_settings.loopMaxSteps;
        m_result.loopSignals = qtCompatQVectorFromStdVector(rec.loopSignals);
        m_result.loopPasses.reserve((int)rec.loopPasses.size());
        for (const auto& srcPass : rec.loopPasses) {
            MultiViewReconLoopPass pass;
            pass.step = srcPass.step;
            pass.isStop = srcPass.isStop;
            pass.camPoses16 =
                    qtCompatQVectorFromStdVector(srcPass.cameraToWorld);
            pass.intrinsics = qtCompatQVectorFromStdVector(srcPass.intrinsics);
            pass.depth = qtCompatQVectorFromStdVector(srcPass.depth);
            pass.points = qtCompatQVectorFromStdVector(srcPass.points);
            for (size_t v = 0; v < srcPass.previewXyz.size(); ++v) {
                pass.previewPoints +=
                        qtCompatQVectorFromStdVector(srcPass.previewXyz[v]);
                pass.previewColors +=
                        qtCompatQVectorFromStdVector(srcPass.previewRgb[v]);
            }
            pass.previewCount = pass.previewPoints.size() / 3;
            pass.passMs = srcPass.passMs;
            pass.signalRmse = MultiViewReconLoopState::kNoLoopSignalRmse;
            if (srcPass.step >= 2 &&
                (size_t)(srcPass.step - 2) < rec.loopSignals.size()) {
                pass.signalRmse = rec.loopSignals[(size_t)srcPass.step - 2];
            }
            m_result.loopPasses.append(pass);
        }
        if (continuing) {
            // Keep only newly decoded passes; the plugin preserves the old
            // pass records and relabels K_stop to the merged maximum step.
            QVector<MultiViewReconLoopPass> fresh;
            for (const MultiViewReconLoopPass& pass : m_result.loopPasses) {
                if (resumeInfo.prevDecodedSteps.contains(pass.step)) continue;
                fresh.append(pass);
            }
            m_result.loopPasses = fresh;
            int maxStep = 0;
            for (const MultiViewReconLoopPass& pass : m_result.loopPasses) {
                maxStep = std::max(maxStep, pass.step);
            }
            if (maxStep <= 0) maxStep = m_settings.loopMaxSteps;
            for (MultiViewReconLoopPass& pass : m_result.loopPasses) {
                pass.isStop = pass.step == maxStep;
            }
            m_result.loopStopStep = maxStep;
            m_result.loopExecutedSteps = std::max(
                    {rec.loopExecutedSteps, m_settings.loopMaxSteps, maxStep});
            m_result.loopMaxSteps = m_settings.loopMaxSteps;
            m_result.loopStopped = rec.loopStopped;
        }
        if (loopSlamSequence) {
            // Keyframe-SLAM trajectory: interpolate every decoded pass's
            // keyframe cameras (slerp + linear translation/intrinsics) onto
            // the full source sequence timeline.
            m_result.loopSlam = true;
            m_result.loopSourceFrameCount = loopSourceFrames;
            m_result.loopKeyframePositions = loopKeyframes;
            m_result.loopTimestamps = loopTimestamps;
            m_result.loopTimestampSource = loopTimestampSource;
            m_result.loopSequenceLabels = loopSequenceLabels;
            for (MultiViewReconLoopPass& pass : m_result.loopPasses) {
                QVector<float> poses;
                QVector<float> interpIntrinsics;
                QString interpError;
                if (!MultiViewReconLoopSlam::interpolateCameraToWorld(
                            loopKeyframes, pass.camPoses16, loopSourceFrames,
                            loopTimestamps, &poses, &interpError) ||
                    !MultiViewReconLoopSlam::interpolateIntrinsics(
                            loopKeyframes, pass.intrinsics, loopSourceFrames,
                            loopTimestamps, &interpIntrinsics, &interpError)) {
                    emit logMessage(tr("[Error] SLAM camera interpolation: %1")
                                            .arg(interpError));
                    return false;
                }
                pass.trajectoryPoses16 = poses;
                pass.trajectoryIntrinsics = interpIntrinsics;
            }
            emit logMessage(
                    tr("[MultiViewRecon] SLAM: %1 frames (%2) at %3x%4: "
                       "stride %5 -> %6 keyframes; K_stop = %7 (%8); the "
                       "other %9 frames' cameras are interpolated "
                       "(timestamp source: %10).")
                            .arg(loopSourceFrames)
                            .arg(loopSourceNote)
                            .arg(loopInferenceWidth)
                            .arg(loopInferenceHeight)
                            .arg(loopStride)
                            .arg(loopKeyframes.size())
                            .arg(rec.loopStopStep)
                            .arg(rec.loopStopped ? tr("rule fired")
                                                 : tr("max_steps"))
                            .arg(loopSourceFrames - loopKeyframes.size())
                            .arg(loopTimestampSource));
        }
        m_result.loopImages.resize(viewCount);
        if (continuing && resumeInfo.loopImages.size() == viewCount) {
            m_result.loopImages = resumeInfo.loopImages;
        } else {
            for (int i = 0; i < viewCount; ++i) {
                if ((size_t)i < rec.processedImages.size() &&
                    rec.processedImages[(size_t)i].size() ==
                            (size_t)rec.width * rec.height * 3) {
                    QImage image(rec.width, rec.height, QImage::Format_RGB888);
                    for (int y = 0; y < rec.height; ++y) {
                        std::memcpy(
                                image.scanLine(y),
                                &rec.processedImages[(size_t)i]
                                                    [(size_t)y * rec.width * 3],
                                (size_t)rec.width * 3);
                    }
                    m_result.loopImages[i] = image;
                } else if (i < sources.size() && !sources[i].isNull()) {
                    m_result.loopImages[i] =
                            sources[i]
                                    .scaled(rec.width, rec.height,
                                            Qt::IgnoreAspectRatio,
                                            Qt::SmoothTransformation)
                                    .convertToFormat(QImage::Format_RGB888);
                }
            }
        }
    }
    if (loadedArch == QStringLiteral("loopmap")) {
        m_result.loopNumGpus = m_settings.loopNumGpus;
        m_result.loopCutoff = m_settings.loopCutoff;
        m_result.loopPatience = m_settings.loopPatience;
        m_result.loopDecodeAll = m_settings.loopDecodeAll;
        m_result.loopKeyframeStride = loopStride;
        m_result.loopKeyframeTokenBudget = m_settings.loopSlamTokenBudget;
        m_result.loopKeyframeMaxKeyframes = m_settings.loopSlamMaxKeyframes;
        m_result.loopKeyframeHz = m_settings.loopSlamKeyframeHz;
        m_result.loopKeyframeMinKeyframeHz = m_settings.loopSlamMinKeyframeHz;
        m_result.loopStreamHz = loopStreamHzValue;
        m_result.loopAccelerateResolved = QString::fromLatin1(
                aicore_multi_view_recon_context_accelerate_preset(
                        m_pendingCtx));
        m_result.loopMemoryResolved = QString::fromLatin1(
                aicore_multi_view_recon_context_memory_preset(m_pendingCtx));
        const int patch =
                aicore_multi_view_recon_context_patch_size(m_pendingCtx);
        m_result.loopPatchesPerFrame =
                patch > 0 && rec.width > 0 && rec.height > 0
                        ? (rec.width / patch) * (rec.height / patch)
                        : 0;
        m_result.loopStateReused = stateReused;
        m_result.loopContinueMode = continueModeLabel;
        m_result.loopLoadSeconds =
                (continuing ? resumeInfo.prevLoadSeconds : 0.0) +
                (continuing ? 0.0 : loadMs / 1000.0) +
                std::max(0.0, rec.preprocessMs) / 1000.0;
        m_result.loopLoopSeconds =
                (continuing ? resumeInfo.prevLoopSeconds : 0.0) +
                std::max(0.0, rec.e2eMs - rec.preprocessMs) / 1000.0;

        const QString stateOutPath = !m_settings.loopStatePath.isEmpty()
                                             ? m_settings.loopStatePath
                                             : resumeInfo.statePath;
        const QString metaOutPath = !m_settings.loopStateMetaPath.isEmpty()
                                            ? m_settings.loopStateMetaPath
                                            : resumeInfo.metaPath;
        if (loopStateGuard.state != nullptr && !stateOutPath.isEmpty()) {
            const QString tempState = stateOutPath + QStringLiteral(".tmp");
            QFile::remove(tempState);
            const bool savedRaw =
                    aicore_multi_view_recon_loop_state_save(
                            loopStateGuard.state,
                            QFile::encodeName(tempState).constData()) == 0;
            QString stateError;
            bool stateSaved = false;
            if (savedRaw) {
                stateSaved = MultiViewReconLoopState::replaceFileAtomic(
                        tempState, stateOutPath, &stateError);
            } else {
                stateError = QStringLiteral("loop_state_save failed");
            }
            if (!stateSaved) {
                QFile::remove(tempState);
                emit logMessage(
                        tr("[Warning] LoopMap state cache not saved: %1")
                                .arg(stateError));
            } else {
                MultiViewReconLoopState::StateMetadata meta;
                meta.version = 1;
                QString digestError;
                const int evalPct = loopEvalExpected ? 52 : 12;
                const int stateStart =
                        loopPostBase + loopPostSpan * evalPct / 100;
                const int stateEnd = loopPostBase + loopPostSpan * 57 / 100;
                const auto digestProgress = [&](int pct) {
                    const int shown =
                            stateStart + (stateEnd - stateStart) * pct / 100;
                    emit progressUpdate(
                            std::min(shown, totalSteps - 1), totalSteps,
                            tr("Caching LoopMap state (model digest %1%)...")
                                    .arg(pct));
                };
                meta.modelDigest =
                        !resumeInfo.modelDigest.isEmpty()
                                ? resumeInfo.modelDigest
                                : MultiViewReconLoopState::modelDigest(
                                          m_settings.modelPath, &digestError,
                                          digestProgress);
                if (meta.modelDigest.isEmpty()) {
                    emit logMessage(
                            tr("[Warning] LoopMap model digest failed: %1")
                                    .arg(digestError));
                }
                meta.inputDigest =
                        !resumeInfo.inputDigest.isEmpty()
                                ? resumeInfo.inputDigest
                                : MultiViewReconLoopState::inputDigest(
                                          m_result.loopImages, rec.height,
                                          rec.width);
                meta.viewCount = viewCount;
                meta.height = rec.height;
                meta.width = rec.width;
                meta.accelerate = m_settings.loopAccelerate;
                meta.accelerateBackend = m_settings.loopAccelerateBackend;
                meta.memoryPreset = m_settings.loopMemoryPreset;
                meta.quantizeWeights = m_settings.loopQuantizeWeights;
                meta.chunkTokens = m_settings.loopChunkTokens;
                meta.retainedOutputs = m_settings.loopRetainedOutputs;
                meta.f32Accuracy = m_settings.loopF32Accuracy;
                meta.numGpus = m_settings.loopNumGpus;
                meta.cutoff = m_settings.loopCutoff;
                meta.patience = m_settings.loopPatience;
                meta.accelerateResolved = m_result.loopAccelerateResolved;
                meta.memoryResolved = m_result.loopMemoryResolved;
                meta.maxSteps = m_settings.loopMaxSteps;
                meta.stepsDone = aicore_multi_view_recon_loop_state_steps_done(
                        loopStateGuard.state);
                meta.stopStep = aicore_multi_view_recon_loop_state_stop_step(
                        loopStateGuard.state);
                meta.stopped = aicore_multi_view_recon_loop_state_stopped(
                                       loopStateGuard.state) != 0;
                bool metaSaved = metaOutPath.isEmpty();
                if (!metaOutPath.isEmpty()) {
                    QString metaError;
                    metaSaved = MultiViewReconLoopState::writeMetadataAtomic(
                            metaOutPath, meta, &metaError);
                    if (!metaSaved) {
                        emit logMessage(
                                tr("[Warning] LoopMap state metadata not "
                                   "saved: %1")
                                        .arg(metaError));
                    }
                }
                m_result.loopStateSaved = metaSaved;
                m_result.loopStatePath = stateOutPath;
                m_result.loopStateMetaPath = metaOutPath;
                m_result.loopModelDigest = meta.modelDigest;
                m_result.loopInputDigest = meta.inputDigest;
                if (metaSaved) {
                    emit logMessage(tr("[MultiViewRecon] LoopMap state cached "
                                       "(mode %1, max_steps %2, steps_done %3, "
                                       "stop_step %4).")
                                            .arg(continueModeLabel)
                                            .arg(meta.maxSteps)
                                            .arg(meta.stepsDone)
                                            .arg(meta.stopStep));
                }
            }
        } else if (!stateOutPath.isEmpty() || continuing) {
            emit logMessage(
                    tr("[Warning] LoopMap state cache unavailable for this "
                       "run; Continue the loop will rebuild from retained "
                       "processed images."));
        }
        if (loopStateExpected) {
            step = loopPostBase + loopPostSpan * 57 / 100;
            emit progressUpdate(std::min(step, totalSteps - 1), totalSteps,
                                tr("Publishing results..."));
        }
    }
    m_result.tracking = rec.tracking;
    m_result.queryFrame = rec.queryFrame;
    if (rec.tracking) {
        m_result.tracks = qtCompatQVectorFromStdVector(rec.tracks);
        m_result.trackVisibility = qtCompatQVectorFromStdVector(rec.visibility);
        m_result.trackConfidence = qtCompatQVectorFromStdVector(rec.trackConf);
        m_result.dynamicMask = qtCompatQVectorFromStdVector(rec.dynamicMask);
        m_result.tracks3d = qtCompatQVectorFromStdVector(rec.tracks3d);
        emit logMessage(
                tr("[MultiViewRecon] Tracked the %1x%2 pixels of frame %3 "
                   "across %4 frames (dense motion + dynamic mask).")
                        .arg(rec.width)
                        .arg(rec.height)
                        .arg(rec.queryFrame)
                        .arg(viewCount));
    }
    // Scene studio inputs are Pi4-only: only keepFramePoints (the Pi4 page)
    // requests per-frame dense arrays. BA may retain framePoints internally,
    // but copying them into the GUI result for other pages is dead weight and
    // used to trigger a misleading scene-studio warning.
    if (m_settings.keepFramePoints && !rec.framePoints.empty()) {
        m_result.framePoints.resize(viewCount);
        m_result.frameConf.resize(viewCount);
        for (int g = 0; g < viewCount; ++g) {
            m_result.framePoints[g] =
                    g < (int)rec.framePoints.size()
                            ? qtCompatQVectorFromStdVector(
                                      rec.framePoints[(size_t)g])
                            : QVector<float>();
            m_result.frameConf[g] = rec.frameConf.size() == (size_t)viewCount
                                            ? qtCompatQVectorFromStdVector(
                                                      rec.frameConf[(size_t)g])
                                            : QVector<float>();
        }
    }

    // ---- scene-wide official filter stack (shared with headless) --------
    if (aicore_cancel_requested()) {
        m_cancelled = true;
        emit logMessage(tr("[MultiViewRecon] Cancelled."));
        return false;
    }
    MultiViewReconReconstruction::Cloud& cloud = rec.cloud;
    MultiViewReconReconstruction::FilterOptions fo;
    fo.minConf = m_settings.minConf;
    fo.confPercentile = m_settings.confPercentile;
    fo.voxelSize = m_settings.voxelSize;
    const MultiViewReconReconstruction::FilterReport fr =
            MultiViewReconReconstruction::filter_scene(
                    cloud, rec.architecture, fo,
                    rec.hasMetricScale || anchored);
    if (!fr.ok) {
        emit logMessage(tr("[Error] Scene filter: %1")
                                .arg(QString::fromStdString(fr.rule)));
        return false;
    }
    emit logMessage(tr("[MultiViewRecon] Filter %1%2: %3 -> %4 points%5.")
                            .arg(QString::fromStdString(fr.rule))
                            .arg(std::isfinite(fr.confFloor)
                                         ? tr(" (floor %1)")
                                                   .arg(fr.confFloor, 0, 'f', 3)
                                         : QString())
                            .arg(fr.input)
                            .arg(fr.kept)
                            .arg(fr.voxelApplied
                                         ? tr(", metric voxel %1 -> %2")
                                                   .arg(fo.voxelSize, 0, 'f', 3)
                                                   .arg(fr.fused.size())
                                         : QString()));
    if (loopmapProgress) {
        step = kLoopProgressTotal - 10;
        emit progressUpdate(step, totalSteps,
                            tr("Filtering scene & publishing results..."));
    } else {
        emit progressUpdate(++step, totalSteps,
                            tr("Scene-wide confidence filter..."));
    }

    if (m_settings.addPointCloud) {
        const size_t count = fr.voxelApplied ? fr.fused.size() : cloud.size();
        m_result.points.reserve((int)(count * 3));
        m_result.colors.reserve((int)(count * 3));
        for (size_t k = 0; k < count; ++k) {
            const size_t i = fr.voxelApplied ? fr.fused[k] : k;
            for (int c = 0; c < 3; ++c) {
                m_result.points.append(cloud.xyz[i * 3 + c]);
                m_result.colors.append(cloud.rgb[i * 3 + c]);
            }
        }
        m_result.pointCount = (int)count;
    }
    // Opt-in per-view entities: the confidence-kept population sliced back
    // per view (no voxel merge - that is a fused-cloud stage). cloud.view is
    // ascending, so one linear pass slices it.
    if (m_settings.addPerViewClouds) {
        m_result.perViewPoints.resize(viewCount);
        m_result.perViewColors.resize(viewCount);
        for (size_t i = 0; i < cloud.size(); ++i) {
            const int g = cloud.view[i];
            for (int c = 0; c < 3; ++c) {
                m_result.perViewPoints[g].append(cloud.xyz[i * 3 + c]);
                m_result.perViewColors[g].append(cloud.rgb[i * 3 + c]);
            }
        }
    }

    // Compact stats in the JSON envelope (compat/export boundary only - the
    // typed arrays above are the hot path).
    QString chunksJson;
    for (const MultiViewReconReconstruction::Chunk& c : rec.chunks) {
        if (!chunksJson.isEmpty()) chunksJson += QLatin1Char(',');
        chunksJson += QStringLiteral("{\"start\":%1,\"count\":%2,\"scale\":%3}")
                              .arg(c.start)
                              .arg(c.count)
                              .arg(c.toGlobal.s, 0, 'g', 7);
    }
    QString loopJson;
    if (!rec.chunks.empty() && rec.chunks.front().loopPassCount > 0) {
        const MultiViewReconReconstruction::Chunk& c = rec.chunks.front();
        QStringList signalList;
        for (float s : c.loopSignals) {
            signalList << QString::number((double)s, 'g', 7);
        }
        QStringList passSteps;
        for (int step : c.loopPassSteps) {
            passSteps << QString::number(step);
        }
        QStringList timingSteps;
        for (int step : c.loopTimingSteps) {
            timingSteps << QString::number(step);
        }
        QStringList passMsList;
        for (double ms : c.loopPassMs) {
            passMsList << QString::number(ms, 'f', 3);
        }
        const QString loopTimingJson =
                QStringLiteral(
                        "\"timing_ms\":{\"build_graphs\":%1,\"encode\":%2,"
                        "\"refine_total\":%3,\"decode_total\":%4,"
                        "\"inference_total\":%5}")
                        .arg(c.loopTiming.buildGraphsMs, 0, 'f', 3)
                        .arg(c.loopTiming.encodeMs, 0, 'f', 3)
                        .arg(c.loopTiming.refineTotalMs, 0, 'f', 3)
                        .arg(c.loopTiming.decodeTotalMs, 0, 'f', 3)
                        .arg(c.loopTiming.inferenceTotalMs, 0, 'f', 3);
        loopJson = QStringLiteral(
                           ",\"loop\":{\"stop_step\":%1,"
                           "\"stopped\":%2,\"executed_steps\":%3,"
                           "\"passes\":%4,\"pass_steps\":[%5],"
                           "\"signals\":[%6],\"pass_ms\":[%7],"
                           "\"pass_timing_steps\":[%8],%9}")
                           .arg(c.loopStopStep)
                           .arg(c.loopStopped ? QStringLiteral("true")
                                              : QStringLiteral("false"))
                           .arg(c.loopExecutedSteps)
                           .arg(c.loopPassCount)
                           .arg(passSteps.join(QLatin1Char(',')))
                           .arg(signalList.join(QLatin1Char(',')))
                           .arg(passMsList.join(QLatin1Char(',')))
                           .arg(timingSteps.join(QLatin1Char(',')))
                           .arg(loopTimingJson);
    }
    const QString accuracyJson =
            hasAccuracyMetrics
                    ? QStringLiteral(",\"accuracy_metrics\":%1")
                              .arg(QString::fromUtf8(
                                      QJsonDocument(accuracyMetricsJson)
                                              .toJson(QJsonDocument::Compact)))
                    : QString();
    m_result.resultJson =
            QString(QStringLiteral(
                            "{\"architecture\":\"%1\",\"views\":%2,"
                            "\"height\":%3,\"width\":%4,"
                            "\"e2e_ms\":%5,\"points\":%6,"
                            "\"chunks\":[%7],\"frames_per_pass\":%8,"
                            "\"tracking\":%9,\"query_frame\":%10%11%12}"))
                    .arg(m_result.architecture)
                    .arg(m_result.viewCount)
                    .arg(rec.height)
                    .arg(rec.width)
                    .arg(m_result.e2eMs, 0, 'f', 1)
                    .arg(m_result.pointCount)
                    .arg(chunksJson)
                    .arg(rec.framesPerPass)
                    .arg(m_result.tracking ? QStringLiteral("true")
                                           : QStringLiteral("false"))
                    .arg(m_result.queryFrame)
                    .arg(loopJson)
                    .arg(accuracyJson)
                    .toUtf8();
    const double totalMs = msSince(totalStart);
    emit logMessage(
            tr("[MultiViewRecon] Timing: load_model=%1 ms, decode=%2 ms, "
               "reconstruct=%3 ms, postprocess=%4 ms, total=%5 ms "
               "(chunks e2e=%6 ms).")
                    .arg(loadMs, 0, 'f', 1)
                    .arg(decodeMs, 0, 'f', 1)
                    .arg(reconstructMs, 0, 'f', 1)
                    .arg(std::max(0.0,
                                  totalMs - loadMs - decodeMs - reconstructMs),
                         0, 'f', 1)
                    .arg(totalMs, 0, 'f', 1)
                    .arg(rec.e2eMs, 0, 'f', 1));
    return true;
}

#endif  // AICore_ENABLED

void MultiViewReconWorker::run() {
#ifdef AICore_ENABLED
    m_result = MultiViewReconResult();
    // Bind the cancel token for this thread: the AICore run path checks
    // aicore_cancel_requested() at the run boundary (run-granularity
    // cancellation; the graph itself is one monolithic compute call).
    aicore_cancel_scope_begin(m_cancelToken);
    const bool ok = runInference();
    aicore_cancel_scope_end(m_cancelToken);
    if (ok) emit resultReady(m_result);
    emit taskFinished(ok);
#else
    emit logMessage(tr("[Error] Built without AICore."));
    emit taskFinished(false);
#endif
}
