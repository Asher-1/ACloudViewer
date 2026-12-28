// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// LoopMap continuation state-cache helpers shared by the Worker, the plugin
// and the LoopMap Studio tests:
//  - StateMetadata: model/input digests + geometry + schedule identity of a
//    saved AICore LoopMapState file (JSON sidecar);
//  - continue-mode selection (GPU-resident resume, rebuild-from-retained-
//    images then resume, or full rerun);
//  - atomic file replacement (.tmp -> rename), auto-save folder validation
//    and the overwrite-prompt predicate.
// Pure header-only Qt Core helpers: no AICore call, no GUI state.

#pragma once

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <QSaveFile>
#include <QString>
#include <QStringList>
#include <QVector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

namespace MultiViewReconLoopState {

enum class ContinueMode {
    ResumeState = 0,
    RebuildStateThenResume = 1,
    FullRerun = 2,
};

// Shared LoopMap adaptive-stopping defaults and signal formatting, used by
// every front end (dialog, worker, CLI, evaluation, Studio) so defaults and
// the no-signal (n/a) sentinel cannot drift apart.
inline constexpr int kDefaultLoopMaxSteps = 32;
inline constexpr double kDefaultLoopCutoff = 0.2;
inline constexpr int kDefaultLoopPatience = 1;
inline constexpr bool kDefaultLoopDecodeAll = true;
inline constexpr double kNoLoopSignalRmse = -1.0;
inline bool hasLoopSignal(double signal) {
    return signal >= 0.0 && std::isfinite(signal);
}
inline QString formatLoopSignal(double signal, int precision = 7) {
    return hasLoopSignal(signal)
                   ? QString::number(signal, 'g', precision)
                   : QStringLiteral("n/a");
}

/** Retained LoopMap continuation inputs/context. Filled by the plugin from
 *  the shown LoopMap result and consumed by the Worker on the worker thread. */
struct MultiViewReconLoopResume {
    bool enabled = false;
    int mode = static_cast<int>(ContinueMode::ResumeState);
    QString statePath;
    QString metaPath;
    int prevExecutedSteps = 0;
    int prevStopStep = 0;
    bool prevStopped = false;
    int prevMaxSteps = 0;
    int totalMaxSteps = 0;
    int denseHeight = 0;
    int denseWidth = 0;
    QVector<int> prevDecodedSteps;
    /** Processed RGB8 frames at the dense grid retained from the first run
     *  (the upstream K_stop.npz images contract). Reused for preview colors
     *  and the state-rebuild fallback instead of re-decoding disk inputs. */
    QVector<QImage> loopImages;
    QStringList frameLabels;
    QStringList originalInputPaths;
    QString sourceLabel;
    QString sourcePath;
    double sourceFps = 0.0;
    QVector<int> sourceFrameIndices;
    bool loopSlam = false;
    int loopSourceFrameCount = 0;
    QVector<int> loopKeyframePositions;
    QVector<double> loopTimestamps;
    QString loopTimestampSource;
    QStringList loopSequenceLabels;
    int loopKeyframeStride = 0;
    int loopPatchesPerFrame = 0;
    double loopStreamHz = 0.0;
    int loopKeyframeTokenBudget = 1147968;
    int loopKeyframeMaxKeyframes = 0;
    double loopKeyframeHz = 0.0;
    double loopKeyframeMinKeyframeHz = 0.0;
    bool loopDecodeAll = kDefaultLoopDecodeAll;
    bool anchored = false;
    QVector<float> anchorR;  // 9 row-major
    QVector<float> anchorT;  // 3
    float anchorS = 1.0f;
    QString referenceFrame;
    float referenceScale = 1.0f;
    double referenceOffset[3] = {0.0, 0.0, 0.0};
    QString modelPath;
    QString modelDigest;
    QString inputDigest;
    double prevLoadSeconds = 0.0;
    double prevLoopSeconds = 0.0;
    QString accelerateResolved;
    QString memoryResolved;
};

/** Identity of a cached AICore LoopMapState file. Any mismatch rejects the
 *  cache and the continuation falls back to the rebuild/full path. */
struct StateMetadata {
    int version = 1;
    QString modelDigest;
    QString inputDigest;
    int viewCount = 0;
    int height = 0;
    int width = 0;
    // Requested schedule / stopping configuration (must match on resume).
    QString accelerate = QStringLiteral("auto");
    QString accelerateBackend = QStringLiteral("auto");
    QString memoryPreset = QStringLiteral("auto");
    int quantizeWeights = -1;
    int chunkTokens = 0;
    int retainedOutputs = -1;
    bool f32Accuracy = true;
    int numGpus = 1;
    double cutoff = kDefaultLoopCutoff;
    int patience = kDefaultLoopPatience;
    // Resolved schedule facts (checked when both sides publish them).
    QString accelerateResolved;
    QString memoryResolved;
    // Loop progress recorded with the state file (informational).
    int maxSteps = 0;
    int stepsDone = 0;
    int stopStep = 0;
    bool stopped = false;
};

inline void setError(QString* error, const QString& message) {
    if (error != nullptr) *error = message;
}

inline void appendU32(QByteArray& out, quint32 value) {
    out.append(char(value & 0xff));
    out.append(char((value >> 8) & 0xff));
    out.append(char((value >> 16) & 0xff));
    out.append(char((value >> 24) & 0xff));
}

/** SHA-256 hex fingerprint of a model file: file size plus sampled 1 MiB
 *  windows (the whole file up to 64 MiB, otherwise 16 evenly spaced windows
 *  including the start and the end). Hashing every byte of a multi-GB GGUF
 *  with Qt's software SHA-256 costs ~40 s; this fingerprint only guards the
 *  ephemeral LoopMap state cache. */
inline QString modelDigest(const QString& path,
                           QString* error = nullptr,
                           const std::function<void(int)>& progress = {}) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        setError(error, QStringLiteral("cannot open model for digest: %1 (%2)")
                                .arg(path, file.errorString()));
        return QString();
    }
    const qint64 total = file.size();
    QCryptographicHash hash(QCryptographicHash::Sha256);
    hash.addData(QByteArray::number(total));
    QByteArray buffer;
    buffer.resize(1 << 20);
    constexpr qint64 kFullHashLimit = 64LL * 1024 * 1024;
    if (total <= kFullHashLimit) {
        qint64 read = 0;
        while ((read = file.read(buffer.data(), buffer.size())) > 0) {
            hash.addData(buffer.constData(), int(read));
            if (progress && total > 0) {
                progress(int(std::min<qint64>(100, file.pos() * 100 / total)));
            }
        }
        if (read < 0) {
            setError(error, QStringLiteral("cannot read model for digest: %1")
                                    .arg(path));
            return QString();
        }
    } else {
        constexpr int kWindows = 16;
        const qint64 maxOff = total - buffer.size();
        for (int w = 0; w < kWindows; ++w) {
            const qint64 off = maxOff * w / (kWindows - 1);
            if (!file.seek(off)) {
                setError(error,
                         QStringLiteral("cannot seek model for digest: %1")
                                 .arg(path));
                return QString();
            }
            const qint64 read = file.read(buffer.data(), buffer.size());
            if (read <= 0) {
                setError(error,
                         QStringLiteral("cannot read model for digest: %1")
                                 .arg(path));
                return QString();
            }
            hash.addData(buffer.constData(), int(read));
            if (progress) progress((w + 1) * 100 / kWindows);
        }
    }
    return QString::fromLatin1(hash.result().toHex());
}

/** SHA-256 hex over view count, dense grid and the retained processed RGB8
 *  frames. Empty on invalid/empty inputs. */
inline QString inputDigest(const QVector<QImage>& images,
                           int height,
                           int width) {
    if (images.isEmpty() || height <= 0 || width <= 0) return QString();
    QCryptographicHash hash(QCryptographicHash::Sha256);
    hash.addData("LMAP-INPUT-V1", 13);
    QByteArray header;
    appendU32(header, static_cast<quint32>(images.size()));
    appendU32(header, static_cast<quint32>(height));
    appendU32(header, static_cast<quint32>(width));
    hash.addData(header);
    for (const QImage& raw : images) {
        if (raw.isNull() || raw.width() != width || raw.height() != height) {
            return QString();
        }
        QImage image = raw;
        if (image.format() != QImage::Format_RGB888) {
            image = image.convertToFormat(QImage::Format_RGB888);
        }
        if (image.isNull()) return QString();
        for (int y = 0; y < height; ++y) {
            hash.addData(reinterpret_cast<const char*>(image.constScanLine(y)),
                         width * 3);
        }
    }
    return QString::fromLatin1(hash.result().toHex());
}

inline QJsonObject metadataToJson(const StateMetadata& meta) {
    QJsonObject object;
    object.insert(QStringLiteral("version"), meta.version);
    object.insert(QStringLiteral("modelDigest"), meta.modelDigest);
    object.insert(QStringLiteral("inputDigest"), meta.inputDigest);
    object.insert(QStringLiteral("viewCount"), meta.viewCount);
    object.insert(QStringLiteral("height"), meta.height);
    object.insert(QStringLiteral("width"), meta.width);
    object.insert(QStringLiteral("accelerate"), meta.accelerate);
    object.insert(QStringLiteral("accelerateBackend"), meta.accelerateBackend);
    object.insert(QStringLiteral("memoryPreset"), meta.memoryPreset);
    object.insert(QStringLiteral("quantizeWeights"), meta.quantizeWeights);
    object.insert(QStringLiteral("chunkTokens"), meta.chunkTokens);
    object.insert(QStringLiteral("retainedOutputs"), meta.retainedOutputs);
    object.insert(QStringLiteral("f32Accuracy"), meta.f32Accuracy);
    object.insert(QStringLiteral("numGpus"), meta.numGpus);
    object.insert(QStringLiteral("cutoff"), meta.cutoff);
    object.insert(QStringLiteral("patience"), meta.patience);
    object.insert(QStringLiteral("accelerateResolved"),
                  meta.accelerateResolved);
    object.insert(QStringLiteral("memoryResolved"), meta.memoryResolved);
    object.insert(QStringLiteral("maxSteps"), meta.maxSteps);
    object.insert(QStringLiteral("stepsDone"), meta.stepsDone);
    object.insert(QStringLiteral("stopStep"), meta.stopStep);
    object.insert(QStringLiteral("stopped"), meta.stopped);
    return object;
}

inline bool metadataFromJson(const QJsonObject& object, StateMetadata* meta) {
    if (meta == nullptr) return false;
    StateMetadata value;
    value.version = object.value(QStringLiteral("version")).toInt();
    if (value.version != 1) return false;
    value.modelDigest = object.value(QStringLiteral("modelDigest")).toString();
    value.inputDigest = object.value(QStringLiteral("inputDigest")).toString();
    value.viewCount = object.value(QStringLiteral("viewCount")).toInt();
    value.height = object.value(QStringLiteral("height")).toInt();
    value.width = object.value(QStringLiteral("width")).toInt();
    value.accelerate = object.value(QStringLiteral("accelerate"))
                               .toString(QStringLiteral("auto"));
    value.accelerateBackend = object.value(QStringLiteral("accelerateBackend"))
                                      .toString(QStringLiteral("auto"));
    value.memoryPreset = object.value(QStringLiteral("memoryPreset"))
                                 .toString(QStringLiteral("auto"));
    value.quantizeWeights =
            object.value(QStringLiteral("quantizeWeights")).toInt(-1);
    value.chunkTokens = object.value(QStringLiteral("chunkTokens")).toInt(0);
    value.retainedOutputs =
            object.value(QStringLiteral("retainedOutputs")).toInt(-1);
    value.f32Accuracy =
            object.value(QStringLiteral("f32Accuracy")).toBool(true);
    value.numGpus = object.value(QStringLiteral("numGpus")).toInt(1);
    value.cutoff =
            object.value(QStringLiteral("cutoff")).toDouble(kDefaultLoopCutoff);
    value.patience = object.value(QStringLiteral("patience"))
                             .toInt(kDefaultLoopPatience);
    value.accelerateResolved =
            object.value(QStringLiteral("accelerateResolved")).toString();
    value.memoryResolved =
            object.value(QStringLiteral("memoryResolved")).toString();
    value.maxSteps = object.value(QStringLiteral("maxSteps")).toInt(0);
    value.stepsDone = object.value(QStringLiteral("stepsDone")).toInt(0);
    value.stopStep = object.value(QStringLiteral("stopStep")).toInt(0);
    value.stopped = object.value(QStringLiteral("stopped")).toBool(false);
    if (value.modelDigest.isEmpty() || value.inputDigest.isEmpty() ||
        value.viewCount <= 0 || value.height <= 0 || value.width <= 0) {
        return false;
    }
    *meta = value;
    return true;
}

/** Atomic QSaveFile write (temporary file in the same folder + rename). */
inline bool writeBytesAtomic(const QString& path,
                             const QByteArray& data,
                             QString* error = nullptr) {
    if (path.isEmpty()) {
        setError(error, QStringLiteral("empty output path"));
        return false;
    }
    const QFileInfo info(path);
    if (!info.absolutePath().isEmpty() && !QDir().mkpath(info.absolutePath())) {
        setError(error, QStringLiteral("cannot create folder: %1")
                                .arg(info.absolutePath()));
        return false;
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        setError(error, QStringLiteral("cannot open %1: %2")
                                .arg(path, file.errorString()));
        return false;
    }
    if (file.write(data) != data.size()) {
        setError(error, QStringLiteral("cannot write %1: %2")
                                .arg(path, file.errorString()));
        file.cancelWriting();
        return false;
    }
    if (!file.commit()) {
        setError(error, QStringLiteral("cannot commit %1: %2")
                                .arg(path, file.errorString()));
        return false;
    }
    return true;
}

inline bool writeMetadataAtomic(const QString& path,
                                const StateMetadata& meta,
                                QString* error = nullptr) {
    return writeBytesAtomic(
            path,
            QJsonDocument(metadataToJson(meta)).toJson(QJsonDocument::Compact),
            error);
}

inline bool readMetadata(const QString& path,
                         StateMetadata* meta,
                         QString* error = nullptr) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        setError(error,
                 QStringLiteral("cannot open state metadata %1").arg(path));
        return false;
    }
    const QByteArray bytes = file.readAll();
    QJsonParseError parseError{};
    const QJsonDocument doc = QJsonDocument::fromJson(bytes, &parseError);
    if (!doc.isObject()) {
        setError(error, QStringLiteral("invalid state metadata JSON: %1")
                                .arg(parseError.errorString()));
        return false;
    }
    if (!metadataFromJson(doc.object(), meta)) {
        setError(error, QStringLiteral("incomplete state metadata"));
        return false;
    }
    return true;
}

inline bool metadataMatches(const StateMetadata& expected,
                            const StateMetadata& cached,
                            QString* reason = nullptr) {
    const auto fail = [reason](const QString& why) {
        setError(reason, why);
        return false;
    };
    if (expected.modelDigest.isEmpty() || cached.modelDigest.isEmpty() ||
        expected.modelDigest.compare(cached.modelDigest, Qt::CaseInsensitive) !=
                0) {
        return fail(QStringLiteral("model hash mismatch"));
    }
    if (expected.inputDigest.isEmpty() || cached.inputDigest.isEmpty() ||
        expected.inputDigest.compare(cached.inputDigest, Qt::CaseInsensitive) !=
                0) {
        return fail(QStringLiteral("input digest mismatch"));
    }
    if (expected.viewCount != cached.viewCount ||
        expected.height != cached.height || expected.width != cached.width) {
        return fail(QStringLiteral("input resolution/view count mismatch"));
    }
    if (expected.accelerate != cached.accelerate ||
        expected.accelerateBackend != cached.accelerateBackend ||
        expected.memoryPreset != cached.memoryPreset ||
        expected.quantizeWeights != cached.quantizeWeights ||
        expected.chunkTokens != cached.chunkTokens ||
        expected.retainedOutputs != cached.retainedOutputs ||
        expected.f32Accuracy != cached.f32Accuracy ||
        expected.numGpus != cached.numGpus ||
        std::fabs(expected.cutoff - cached.cutoff) > 1e-5 ||
        expected.patience != cached.patience) {
        return fail(QStringLiteral("schedule/stopping configuration mismatch"));
    }
    if (!expected.accelerateResolved.isEmpty() &&
        !cached.accelerateResolved.isEmpty() &&
        expected.accelerateResolved != cached.accelerateResolved) {
        return fail(QStringLiteral("resolved accelerate preset mismatch"));
    }
    if (!expected.memoryResolved.isEmpty() &&
        !cached.memoryResolved.isEmpty() &&
        expected.memoryResolved != cached.memoryResolved) {
        return fail(QStringLiteral("resolved memory preset mismatch"));
    }
    return true;
}

/** .tmp -> rename replacement. POSIX rename() atomically replaces the
 *  destination; Windows removes the old file before the rename. */
inline bool replaceFileAtomic(const QString& tempPath,
                              const QString& finalPath,
                              QString* error = nullptr) {
    if (tempPath.isEmpty() || finalPath.isEmpty()) {
        setError(error, QStringLiteral("empty atomic-replace path"));
        return false;
    }
    if (!QFileInfo::exists(tempPath)) {
        setError(error,
                 QStringLiteral("temporary file missing: %1").arg(tempPath));
        return false;
    }
#ifdef Q_OS_WIN
    if (QFileInfo::exists(finalPath) && !QFile::remove(finalPath)) {
        setError(error, QStringLiteral("cannot replace %1").arg(finalPath));
        return false;
    }
    if (!QFile::rename(tempPath, finalPath)) {
        setError(error, QStringLiteral("cannot rename %1 -> %2")
                                .arg(tempPath, finalPath));
        return false;
    }
#else
    const QByteArray from = QFile::encodeName(tempPath);
    const QByteArray to = QFile::encodeName(finalPath);
    if (std::rename(from.constData(), to.constData()) != 0) {
        setError(error, QStringLiteral("cannot rename %1 -> %2")
                                .arg(tempPath, finalPath));
        return false;
    }
#endif
    return true;
}

/** Auto-save folder must already exist, be a directory and be writable.
 *  Missing folders are reported instead of silently created so the
 *  overwrite prompt stays active until the user picks a valid folder. */
inline bool autoSaveDirectoryValid(const QString& dir,
                                   QString* reason = nullptr) {
    const QString trimmed = dir.trimmed();
    if (trimmed.isEmpty()) {
        setError(reason, QStringLiteral("auto-save folder is empty"));
        return false;
    }
    const QFileInfo info(trimmed);
    if (!info.exists()) {
        setError(reason, QStringLiteral("auto-save folder does not exist: %1")
                                 .arg(trimmed));
        return false;
    }
    if (!info.isDir()) {
        setError(reason, QStringLiteral("auto-save path is not a directory"));
        return false;
    }
    if (!info.isWritable()) {
        setError(reason, QStringLiteral("auto-save folder is not writable"));
        return false;
    }
    return true;
}

/** Create (if needed) and validate the run-folder destination. */
inline bool ensureWritableDirectory(const QString& dir,
                                    QString* error = nullptr) {
    const QString trimmed = dir.trimmed();
    if (trimmed.isEmpty()) {
        setError(error, QStringLiteral("output folder is empty"));
        return false;
    }
    if (!QDir().mkpath(trimmed)) {
        setError(
                error,
                QStringLiteral("cannot create output folder: %1").arg(trimmed));
        return false;
    }
    const QFileInfo info(trimmed);
    if (!info.isDir() || !info.isWritable()) {
        setError(error, QStringLiteral("output folder is not writable: %1")
                                .arg(trimmed));
        return false;
    }
    return true;
}

/** Continue-the-loop dispatch: incremental <= 8 passes prefer the
 *  GPU-resident state resume; a missing/invalid state rebuilds it from the
 *  retained processed images; larger increments or missing retained images
 *  rerun the full loop. */
inline ContinueMode chooseContinueMode(int morePasses,
                                       bool stateUsable,
                                       bool hasRetainedImages) {
    if (morePasses > 0 && morePasses <= 8) {
        if (stateUsable) return ContinueMode::ResumeState;
        if (hasRetainedImages) return ContinueMode::RebuildStateThenResume;
    }
    return ContinueMode::FullRerun;
}

/** Decoded passes to request from a continuation run: absolute steps in
 *  [firstAllowed, totalSteps] that are not already retained by the old
 *  result, always including the new endpoint totalSteps. */
inline std::vector<int> continuationDecodeSteps(
        bool decodeAll,
        int firstAllowed,
        const QVector<int>& prevDecodedSteps,
        const std::vector<int>& requestedSteps,
        int totalSteps) {
    std::vector<int> out;
    if (totalSteps < 1) return out;
    const int low = std::max(1, firstAllowed);
    if (decodeAll) {
        for (int step = low; step <= totalSteps; ++step) out.push_back(step);
    } else {
        const auto alreadyDecoded = [&prevDecodedSteps](int step) {
            return prevDecodedSteps.contains(step);
        };
        for (int step : requestedSteps) {
            if (step >= low && step <= totalSteps && !alreadyDecoded(step)) {
                out.push_back(step);
            }
        }
        if (low <= totalSteps && !alreadyDecoded(totalSteps)) {
            out.push_back(totalSteps);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/** Non-blocking overwrite prompt predicate: an in-memory result that neither
 *  the user exported nor auto-saved into a valid folder must be confirmed. */
inline bool needsOverwritePrompt(bool hasResult,
                                 bool exported,
                                 bool autoSavedToValidDirectory) {
    return hasResult && !exported && !autoSavedToValidDirectory;
}

/** Same-model Run detection: only a re-run of the displayed model/checkpoint
 *  uses the inline export prompt. Switching to another model or checkpoint
 *  logs a reminder and starts immediately without forcing an export. */
inline bool isSameModelRun(const QString& shownModelPath,
                           const QString& shownArchitecture,
                           const QString& settingsModelPath,
                           const QString& settingsVariant) {
    if (shownModelPath != settingsModelPath) return false;
    return settingsVariant.isEmpty() || shownArchitecture.isEmpty() ||
           settingsVariant == shownArchitecture;
}

}  // namespace MultiViewReconLoopState
