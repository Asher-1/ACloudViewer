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

#include "MultiViewReconGeometry.h"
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
#include <QtConcurrent>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

#ifdef AICore_ENABLED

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
    // pi4 page inputs: a video replaces the image list (sampled exactly like
    // the official Space: every stride-th source frame, capped at
    // maxFrames); without one the same sampling applies to the list.
    QStringList inputPaths = m_settings.imagePaths;
    QVector<QImage> videoFrames;
    QVector<int> sourceIndices;
    double sourceFps = 0.0;
    QString sourceLabel;
    if (!m_settings.videoPath.isEmpty()) {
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
    const int viewCount = inputPaths.size();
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
    if (!m_settings.refImagesPath.isEmpty()) {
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

    // Steps: 1 model load, 1 decode, one per view (emitted by the shared
    // driver's first-cover hook, so overlap frames never count twice), 1
    // scene filter.
    const int totalSteps = viewCount + 3;
    int step = 0;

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
    aicore_multi_view_recon_options_set_image_size(
            opts, pi4Flow ? kPi4ImageSize : m_settings.imageSize);
    const QString resizeMode = pi4Flow ? QString::fromLatin1(kPi4ResizeMode)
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
            original = QImageReader(inputPaths.first()).size();
        }
        if (original.isValid() && original.width() > 0 &&
            original.height() > 0) {
            outHeight = original.height();
            outWidth = original.width();
        } else {
            emit logMessage(
                    tr("[Warning] Cannot read the original image size; "
                       "keeping the model input grid for the MoGe output."));
            outHeight = outWidth = 0;
        }
    }
    aicore_multi_view_recon_options_set_out_size(opts, outHeight, outWidth);

    emit progressUpdate(++step, totalSteps);
    m_pendingCtx = aicore_multi_view_recon_load_opts(
            m_settings.modelPath.toUtf8().constData(), opts);
    aicore_multi_view_recon_options_free(opts);
    if (m_pendingCtx == nullptr ||
        aicore_multi_view_recon_is_ready(m_pendingCtx) == 0) {
        const char* err =
                m_pendingCtx ? aicore_multi_view_recon_last_error(m_pendingCtx)
                             : nullptr;
        emit logMessage(tr("[Error] Model load failed: %1")
                                .arg(err != nullptr
                                             ? QString::fromUtf8(err)
                                             : QStringLiteral("unknown")));
        return false;
    }
    emit modelInfoReady(
            tr("[MultiViewRecon] Model loaded (%1, device %2, "
               "%3 threads).")
                    .arg(QString::fromUtf8(
                                 aicore_multi_view_recon_result_architecture(
                                         m_pendingCtx)),
                         QString::fromUtf8(
                                 aicore_multi_view_recon_context_device(
                                         m_pendingCtx)))
                    .arg(aicore_multi_view_recon_context_threads(
                            m_pendingCtx)));

    // Decode + borrow every view. Courtyard-class scenes are 38 x 6201x4135
    // PNGs and serial decoding alone costs tens of seconds of wall time
    // that reads as a hang; the images are independent, so the pool maps
    // cleanly over views.
    QVector<QImage> sources;
    sources.reserve(viewCount);
    std::vector<aicore_image_view> views;
    views.reserve(viewCount);
    if (!videoFrames.isEmpty()) {
        sources = videoFrames;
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
            decoded[(size_t)i] =
                    QImage(paths.at(i)).convertToFormat(QImage::Format_RGB888);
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
    for (int i = 0; i < viewCount; ++i) {
        // Shared AICore QImage->borrowed-view mapping (stride-aware, format
        // checked) - no per-worker reimplementation.
        const aicore_image_view view =
                ecvAICoreRuntime::makeImageView(sources[i]);
        if (view.data == nullptr) {
            emit logMessage(tr("[Error] Unsupported image format: %1")
                                    .arg(inputPaths.at(i)));
            return false;
        }
        views.push_back(view);
    }
    emit progressUpdate(++step, totalSteps);

    // ---- one shared driver for GUI and headless ---------------------------
    // Single pass is the default and the best-quality path (~118 MiB/frame
    // f16@512, upstream VRAM-measured). Larger sets, or the responsive
    // toggle, stream sliding windows (overlap 2) aligned by a dense
    // per-pixel Sim3 on the shared frames.
    MultiViewReconReconstruction::Options ro;
    // Tracking is one joint forward over every sampled frame (the driver
    // enforces it); the log below must agree with the pass it announces.
    ro.maxFramesPerPass = m_settings.tracking ? viewCount
                          : m_settings.responsiveStreaming
                                  ? 16
                                  : std::max(2, m_settings.maxFramesPerPass);
    ro.overlap = 2;
    ro.buildCloud = m_settings.addPointCloud || m_settings.addPerViewClouds;
    ro.depthEdgeRtol = m_settings.depthEdgeRtol;
    ro.tracking = m_settings.tracking;
    ro.queryFrame = m_settings.queryFrame;
    ro.keepFramePoints = m_settings.keepFramePoints;
    ro.bundleAdjust = m_settings.bundleAdjust;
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
               "forward is one blocking GPU call (~118 MiB/frame).")
                    .arg(passes)
                    .arg(viewCount));

    MultiViewReconReconstruction::Result rec;
    std::string error;
    const int rc = MultiViewReconReconstruction::run(
            m_pendingCtx, views.data(), viewCount, ro, &rec, &error,
            [&](const MultiViewReconReconstruction::ChunkView& cv, int i,
                int g) {
                if (m_settings.addDepthRasters) appendViewRasters(cv.ctx, i, g);
                emit progressUpdate(++step, totalSteps);
            },
            [](int, int) { return aicore_cancel_requested() == 0; },
            []() { return aicore_cancel_requested() != 0; });
    if (rc == MultiViewReconReconstruction::kCancelled) {
        emit logMessage(tr("[MultiViewRecon] Cancelled between chunks."));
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

    // Reference frame (benchmark scene_meta.json: upstream e2e_full_scene.py
    // --align gt, the frame of the published upstream e2e PLYs; or the
    // user's model_aligner file). Before the cameras and the cloud are
    // copied out, so every output shares it.
    bool anchored = false;
    if (!referencePath.isEmpty()) {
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

    m_result.viewCount = viewCount;
    m_result.architecture = QString::fromStdString(rec.architecture);
    m_result.resolvedDevice = QString::fromStdString(rec.device);
    m_result.e2eMs = rec.e2eMs;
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
    if (!rec.framePoints.empty()) {
        m_result.framePoints.resize(viewCount);
        m_result.frameConf.resize(viewCount);
        for (int g = 0; g < viewCount; ++g) {
            m_result.framePoints[g] =
                    qtCompatQVectorFromStdVector(rec.framePoints[g]);
            m_result.frameConf[g] =
                    qtCompatQVectorFromStdVector(rec.frameConf[g]);
        }
    }

    // ---- scene-wide official filter stack (shared with headless) --------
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
    emit progressUpdate(++step, totalSteps);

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
    m_result.resultJson =
            QString(QStringLiteral("{\"architecture\":\"%1\",\"views\":%2,"
                                   "\"height\":%3,\"width\":%4,"
                                   "\"e2e_ms\":%5,\"points\":%6,"
                                   "\"chunks\":[%7],\"frames_per_pass\":%8,"
                                   "\"tracking\":%9,\"query_frame\":%10}"))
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
                    .toUtf8();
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
