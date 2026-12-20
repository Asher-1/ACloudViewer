// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QStringList>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconScene.h"
#include "MultiViewReconSceneExport.h"
#include "MultiViewReconSceneMeta.h"
#include "MultiViewReconWorker.h"

namespace {

bool writeF32(const QString& path, const float* data, qint64 count) {
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return false;
    return f.write(reinterpret_cast<const char*>(data),
                   count * qint64(sizeof(float))) ==
           count * qint64(sizeof(float));
}

bool writeF32(const QString& path, const QVector<float>& data) {
    return writeF32(path, data.constData(), data.size());
}

// The probe layout (test_multi_view_recon_upstream_frames.cpp): every typed
// output is one flat little-endian f32 file named after the capi accessor.
bool writeRawDir(const QString& dir,
                 const MultiViewReconResult& r,
                 QString* error) {
    if (!QDir().mkpath(dir)) {
        *error = QStringLiteral("cannot create %1").arg(dir);
        return false;
    }
    if (!r.hasCameras || !r.tracking || r.tracks.isEmpty()) {
        *error = QStringLiteral("the result carries no cameras / tracking");
        return false;
    }
    if (!writeF32(dir + "/pose.bin", r.camPoses16) ||
        !writeF32(dir + "/tracks.bin", r.tracks) ||
        !writeF32(dir + "/visibility.bin", r.trackVisibility) ||
        !writeF32(dir + "/track_conf.bin", r.trackConfidence) ||
        !writeF32(dir + "/dynamic_mask.bin", r.dynamicMask) ||
        !writeF32(dir + "/tracks_3d.bin", r.tracks3d)) {
        *error = QStringLiteral("cannot write the raw outputs");
        return false;
    }
    // depth.bin is the comparator's mandatory tensor: the per-view depth
    // rasters (raw model-frame depth, valid rect) in view order.
    QVector<float> depth;
    for (const MultiViewReconViewResult& v : r.views) {
        if (v.width != r.denseWidth || v.height != r.denseHeight ||
            v.depthMap.size() != r.denseWidth * r.denseHeight) {
            *error = QStringLiteral("depth rasters are not the dense grid");
            return false;
        }
        depth += v.depthMap;
    }
    if (depth.size() != r.viewCount * r.denseWidth * r.denseHeight) {
        *error = QStringLiteral("missing depth rasters");
        return false;
    }
    return writeF32(dir + "/depth.bin", depth);
}

}  // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    if (argc == 4 && QByteArray(argv[1]) == "--import-scene") {
        MultiViewReconScene::Scene scene;
        QString error;
        if (!MultiViewReconSceneExport::readSceneZip(
                    QString::fromLocal8Bit(argv[2]), &scene, &error) ||
            !MultiViewReconSceneExport::writeSceneZip(
                    scene, QString::fromLocal8Bit(argv[3]), &error)) {
            std::fprintf(stderr, "%s\n", error.toUtf8().constData());
            return 1;
        }
        return 0;
    }
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s MODEL DEVICE RESPONSIVE OUT_PLY|- [--ref REF "
                     "IS_GPS] [--video PATH STRIDE MAX_FRAMES] [--tracking "
                     "QUERY] [--threads N] [--out-size H W] "
                     "[--out-size-original] [--bundle-adjust] [--rasters] "
                     "[--scene-zip PATH] [--raw-dir DIR] [--frames-dir DIR] "
                     "IMAGE...\n",
                     argv[0]);
        return 2;
    }
    MultiViewReconWorker::Settings s;
    s.modelPath = QString::fromLocal8Bit(argv[1]);
    s.device = QString::fromLocal8Bit(argv[2]);
    s.responsiveStreaming = std::atoi(argv[3]) != 0;
    const QString outPly = QString::fromLocal8Bit(argv[4]);
    QString sceneZip, rawDir, framesDir;
    bool wantRasters = false;
    for (int i = 5; i < argc; ++i) {
        const QByteArray a = argv[i];
        const auto next = [&](QString* value) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", argv[i]);
                return false;
            }
            *value = QString::fromLocal8Bit(argv[++i]);
            return true;
        };
        QString value, value2;
        if (a == "--ref" && next(&value) && next(&value2)) {
            s.refImagesPath = value;
            s.refIsGps = std::atoi(value2.toLocal8Bit().constData()) != 0;
        } else if (a == "--video" && next(&value) && next(&value2)) {
            s.videoPath = value;
            s.stride = std::atoi(value2.toLocal8Bit().constData());
            if (!next(&value) ||
                std::atoi(value.toLocal8Bit().constData()) < 0) {
                std::fprintf(stderr, "--video needs STRIDE and MAX_FRAMES\n");
                return 2;
            }
            s.maxFrames = std::atoi(value.toLocal8Bit().constData());
        } else if (a == "--tracking" && next(&value)) {
            s.tracking = true;
            s.queryFrame = std::atoi(value.toLocal8Bit().constData());
        } else if (a == "--threads" && next(&value)) {
            s.threads = std::atoi(value.toLocal8Bit().constData());
            if (s.threads < 1) {
                std::fprintf(stderr, "--threads must be positive\n");
                return 2;
            }
        } else if (a == "--out-size" && next(&value) && next(&value2)) {
            s.outHeight = std::atoi(value.toLocal8Bit().constData());
            s.outWidth = std::atoi(value2.toLocal8Bit().constData());
            if (s.outHeight < 0 || s.outWidth < 0) {
                std::fprintf(stderr, "--out-size needs H W >= 0\n");
                return 2;
            }
        } else if (a == "--out-size-original") {
            s.outSizeOriginal = true;
        } else if (a == "--bundle-adjust") {
            s.bundleAdjust = true;
        } else if (a == "--rasters") {
            wantRasters = true;
        } else if (a == "--scene-zip" && next(&sceneZip)) {
        } else if (a == "--raw-dir" && next(&rawDir)) {
        } else if (a == "--frames-dir" && next(&framesDir)) {
        } else if (a.startsWith("--")) {
            std::fprintf(stderr, "unknown or incomplete option %s\n", argv[i]);
            return 2;
        } else {
            s.imagePaths << QString::fromLocal8Bit(argv[i]);
        }
    }
    if (s.stride < 1) s.stride = 1;
    const bool wantScene = !sceneZip.isEmpty() || !rawDir.isEmpty();
    // The scene studio / export and the tracking head share the single-pass
    // per-frame dense arrays the dialog requests for them.
    s.keepFramePoints = wantScene;
    const bool skipCloud = outPly == QLatin1String("-");
    s.addPointCloud = !skipCloud;
    s.addDepthRasters = !rawDir.isEmpty() || wantRasters;  // rasters source
    s.addPerViewClouds = false;
    // Dialog default: anchor to a discovered WAI benchmark frame unless a
    // reference file is given (it wins, as in qMultiViewRecon::executeTask).
    if (s.refImagesPath.isEmpty() && s.videoPath.isEmpty())
        s.gtMetaPath = MultiViewReconSceneMeta::discover(s.imagePaths);

    MultiViewReconModelEntry entry;
    if (!MultiViewReconHelpers::findModelByFilename(
                QFileInfo(s.modelPath).fileName(), &entry)) {
        std::fprintf(stderr, "model not in the catalog: %s\n", argv[1]);
        return 77;
    }
    s.minConf = entry.defaultMinConf;  // MultiViewReconDialog seeds these
    if (!entry.defaultResizeMode.isEmpty()) {
        s.resizeMode = entry.defaultResizeMode;
    }

    MultiViewReconResult result;
    bool ok = false;
    MultiViewReconWorker worker(s);
    // Direct connections: the slots run on the worker thread while it is
    // alive; wait() below orders every write before the main-thread read.
    QObject::connect(
            &worker, &MultiViewReconWorker::resultReady, &worker,
            [&](const MultiViewReconResult& r) { result = r; },
            Qt::DirectConnection);
    QObject::connect(
            &worker, &MultiViewReconWorker::taskFinished, &worker,
            [&](bool success) { ok = success; }, Qt::DirectConnection);
    QObject::connect(
            &worker, &MultiViewReconWorker::logMessage, &worker,
            [](const QString& m) {
                std::fprintf(stderr, "%s\n", m.toLocal8Bit().constData());
            },
            Qt::DirectConnection);
    worker.start();
    worker.wait();
    worker.releaseContextOnMainThread();
    if (!ok) return 1;

    QString error;
    QByteArray sceneJson = QStringLiteral("null").toLatin1();
    if (wantScene) {
        MultiViewReconScene::Scene scene;
        if (!MultiViewReconScene::build(result, &scene, &error)) {
            std::fprintf(stderr, "scene build failed: %s\n",
                         error.toLocal8Bit().constData());
            return 1;
        }
        if (!rawDir.isEmpty() && !writeRawDir(rawDir, result, &error)) {
            std::fprintf(stderr, "raw dump failed: %s\n",
                         error.toLocal8Bit().constData());
            return 1;
        }
        if (!framesDir.isEmpty()) {
            if (!QDir().mkpath(framesDir)) return 1;
            for (int i = 0; i < result.frameImages.size(); ++i) {
                const QString name = QStringLiteral("%1/%2.png")
                                             .arg(framesDir)
                                             .arg(i, 6, 10, QLatin1Char('0'));
                if (!result.frameImages[i].save(name)) {
                    std::fprintf(stderr, "cannot write %s\n",
                                 name.toLocal8Bit().constData());
                    return 1;
                }
            }
        }
        if (!sceneZip.isEmpty() && !MultiViewReconSceneExport::writeSceneZip(
                                           scene, sceneZip, &error)) {
            std::fprintf(stderr, "scene zip failed: %s\n",
                         error.toLocal8Bit().constData());
            return 1;
        }
        // Scene summary (official scene.json field names where they exist).
        const auto& t = scene.tracks;
        int validTracks = 0;
        for (quint8 v : t.valid) validTracks += v ? 1 : 0;
        sceneJson = QStringLiteral(
                            "{\"frames\":%1,\"point_limit\":%2,\"chunks\":%3,"
                            "\"preview_points\":%4,\"queries\":%5,"
                            "\"valid_track_samples\":%6,\"has_motion_mask\":%7,"
                            "\"zip\":%8}")
                            .arg(scene.frameCount)
                            .arg(scene.pointLimit)
                            .arg(scene.chunkCount)
                            .arg(scene.previewXyz.size() / 3)
                            .arg(t.queryCount)
                            .arg(validTracks)
                            .arg(scene.hasMotionMask ? QStringLiteral("true")
                                                     : QStringLiteral("false"))
                            .arg(sceneZip.isEmpty()
                                         ? QStringLiteral("null")
                                         : QStringLiteral("\"%1\"").arg(
                                                   QDir::toNativeSeparators(
                                                           sceneZip)))
                            .toUtf8();
    }

    if (!skipCloud) {
        QFile f(outPly);
        if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return 1;
        const double* off = result.referenceOffset;
        const bool shifted = off[0] != 0.0 || off[1] != 0.0 || off[2] != 0.0;
        const QString type =
                shifted ? QStringLiteral("double") : QStringLiteral("float");
        const QByteArray header = QStringLiteral(
                                          "ply\n"
                                          "format binary_little_endian 1.0\n"
                                          "element vertex %1\n"
                                          "property %2 x\n"
                                          "property %2 y\n"
                                          "property %2 z\n"
                                          "property uchar red\n"
                                          "property uchar green\n"
                                          "property uchar blue\n"
                                          "end_header\n")
                                          .arg(result.pointCount)
                                          .arg(type)
                                          .toUtf8();
        f.write(header);
        for (int k = 0; k < result.pointCount; ++k) {
            const float* p = result.points.constData() + 3 * k;
            if (shifted) {
                const double q[3] = {p[0] + off[0], p[1] + off[1],
                                     p[2] + off[2]};
                f.write(reinterpret_cast<const char*>(q), sizeof(q));
            } else {
                f.write(reinterpret_cast<const char*>(p), 3 * sizeof(float));
            }
            f.write(reinterpret_cast<const char*>(result.colors.constData() +
                                                  3 * k),
                    3);
        }
        f.close();
    }
    int depthRasters = 0, confRasters = 0, maskRasters = 0, normalRasters = 0;
    for (const auto& v : result.views) {
        depthRasters += v.depthImage.isNull() ? 0 : 1;
        confRasters += v.confImage.isNull() ? 0 : 1;
        maskRasters += v.maskImage.isNull() ? 0 : 1;
        normalRasters += v.normalImage.isNull() ? 0 : 1;
    }
    std::printf(
            "{\"points\":%d,\"views\":%d,\"architecture\":\"%s\","
            "\"e2e_ms\":%.1f,\"result\":%s,\"scene\":%s,"
            "\"rasters\":{\"depth\":%d,\"conf\":%d,\"mask\":%d,"
            "\"normal\":%d},\"intrinsics\":%d}\n",
            result.pointCount, result.viewCount,
            result.architecture.toUtf8().constData(), result.e2eMs,
            result.resultJson.constData(), sceneJson.constData(), depthRasters,
            confRasters, maskRasters, normalRasters,
            static_cast<int>(result.intrinsics.size()));
    return 0;
}
