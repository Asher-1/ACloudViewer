// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "RemoteServerClient.h"

// aicore-boundary: remote-inference-transport
#include <QBuffer>
#include <QColor>
#include <QEventLoop>
#include <QFile>
#include <QHash>
#include <QImage>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QPointer>
#include <QStringList>
#include <QTemporaryDir>
#include <QTimer>
#include <QUrl>

#include "AnnotationLogging.h"
#include "AnnotationOrderedJson.h"

namespace {

constexpr int kMinTimeoutSec = 5;

QString trimServerUrl(QString url) {
    while (url.endsWith(QLatin1Char('/'))) url.chop(1);
    return url;
}

QJsonObject parseJsonObject(const QByteArray& body, QString& error) {
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(body, &parseError);
    if (parseError.error != QJsonParseError::NoError) {
        error = QStringLiteral("Invalid JSON from remote server: %1")
                        .arg(parseError.errorString());
        return {};
    }
    if (!document.isObject()) {
        error = QStringLiteral("Remote server returned a non-object body");
        return {};
    }
    return document.object();
}

// Upstream strips trailing periods from text prompts before sending.
QString stripPromptSuffix(QString text) {
    while (text.endsWith(QLatin1Char('.'))) text.chop(1);
    return text;
}

// Upstream: wevisone_vl keeps its prompt verbatim.
QString normalizedPrompt(const QString& modelId, const QString& text) {
    return modelId == QLatin1String("wevisone_vl") ? text
                                                   : stripPromptSuffix(text);
}

QByteArray encodePng(const QImage& image) {
    QByteArray png;
    QBuffer buffer(&png);
    buffer.open(QIODevice::WriteOnly);
    return image.save(&buffer, "PNG") ? png : QByteArray();
}

bool isStrictBase64(const QByteArray& encoded) {
    if (encoded.size() % 4 != 0) return false;
    const int firstPadding = encoded.indexOf('=');
    const int dataEnd = firstPadding < 0 ? encoded.size() : firstPadding;
    if (firstPadding >= 0) {
        const int padding = encoded.size() - firstPadding;
        if (padding > 2 || firstPadding < encoded.size() - 2) return false;
        if ((padding == 1 && firstPadding % 4 != 3) ||
            (padding == 2 && firstPadding % 4 != 2))
            return false;
        for (int index = firstPadding; index < encoded.size(); ++index)
            if (encoded.at(index) != '=') return false;
    }
    for (int index = 0; index < dataEnd; ++index) {
        const char value = encoded.at(index);
        const bool alphabet = (value >= 'A' && value <= 'Z') ||
                              (value >= 'a' && value <= 'z') ||
                              (value >= '0' && value <= '9') || value == '+' ||
                              value == '/';
        if (!alphabet) return false;
    }
    return true;
}

}  // namespace

RemoteServerClient::RemoteServerClient(QObject* parent) : QObject(parent) {}

void RemoteServerClient::applySettings(const Settings& settings) {
    m_settings = settings;
    if (m_settings.timeoutSec < kMinTimeoutSec)
        m_settings.timeoutSec = kMinTimeoutSec;
    m_settings.serverUrl = trimServerUrl(m_settings.serverUrl);
}

RemoteServerClient::Settings RemoteServerClient::settings() const {
    return m_settings;
}

void RemoteServerClient::fetchModels() {
    cancelModelFetch();
    m_modelIds.clear();
    if (m_settings.serverUrl.isEmpty()) {
        emit modelsFetched({}, QStringLiteral("Remote server URL is empty"));
        return;
    }
    QNetworkRequest request(
            QUrl(m_settings.serverUrl + QStringLiteral("/v1/models")));
    request.setHeader(QNetworkRequest::ContentTypeHeader,
                      QStringLiteral("application/json"));
    if (!m_settings.apiKey.isEmpty())
        request.setRawHeader(QByteArrayLiteral("Token"),
                             m_settings.apiKey.toUtf8());

    // Qt 5.12 has no QNetworkReply::setTransferTimeout; a one-shot timer
    // aborts the reply on the configured budget instead.
    QNetworkReply* reply = m_nam.get(request);
    m_modelsReply = reply;
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(m_settings.timeoutSec * 1000);
    QObject::connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        m_modelsReply.clear();
        reply->deleteLater();
        QString error;
        if (reply->error() != QNetworkReply::NoError)
            error = QStringLiteral("Model list request failed: %1")
                            .arg(reply->errorString());
        QJsonObject body;
        const QByteArray raw = reply->readAll().trimmed();
        if (error.isEmpty()) body = parseJsonObject(raw, error);
        if (error.isEmpty()) {
            const QJsonObject data =
                    body.value(QStringLiteral("data")).toObject();
            if (data.isEmpty()) {
                error = QStringLiteral("Remote server returned no models");
            } else {
                // Python preserves the server's insertion order. QJsonObject
                // sorts its keys, which can change the selected default model.
                QStringList modelIds;
                for (const auto& member : AnnotationOrderedJson::members(raw))
                    if (member.first == QLatin1String("data"))
                        for (const auto& model :
                             AnnotationOrderedJson::members(member.second))
                            modelIds.append(model.first);
                m_modelIds = modelIds;
                emit modelsFetched(data, QString());
                return;
            }
        }
        qany_log::log(QStringLiteral("[Error] Remote server model list: %1")
                              .arg(error));
        emit modelsFetched({}, error);
    });
}

void RemoteServerClient::cancelModelFetch() {
    if (!m_modelsReply) return;
    auto* reply = m_modelsReply.data();
    m_modelsReply.clear();
    disconnect(reply, nullptr, this, nullptr);
    reply->abort();
    reply->deleteLater();
}

QStringList RemoteServerClient::annotationModelIds(
        const QJsonObject& models) const {
    QStringList ids;
    for (const auto& id : m_modelIds) {
        const auto capability =
                models.value(id)
                        .toObject()
                        .value(QStringLiteral("capabilities"))
                        .toObject()
                        .value(QStringLiteral("ppocr_pipeline"));
        bool document = capability.toBool();
        if (capability.isObject()) {
            const auto enabled =
                    capability.toObject().value(QStringLiteral("enabled"));
            document = !enabled.isBool() || enabled.toBool();
        } else if (capability.isString()) {
            const QString value = capability.toString().toCaseFolded();
            document = QStringList{QStringLiteral("1"), QStringLiteral("true"),
                                   QStringLiteral("yes"),
                                   QStringLiteral("enabled")}
                               .contains(value);
        }
        if (!document) ids.append(id);
    }
    return ids;
}

QString RemoteServerClient::dataUri(const QImage& image,
                                    const QString& imagePath) const {
    QByteArray base64;
    QString mime = QStringLiteral("image/png");
    const QString suffix =
            imagePath.mid(imagePath.lastIndexOf(QLatin1Char('.')) + 1)
                    .toLower();
    const QHash<QString, QString> mimeBySuffix = {
            {QStringLiteral("jpg"), QStringLiteral("image/jpeg")},
            {QStringLiteral("jpeg"), QStringLiteral("image/jpeg")},
            {QStringLiteral("png"), QStringLiteral("image/png")},
            {QStringLiteral("bmp"), QStringLiteral("image/bmp")},
            {QStringLiteral("webp"), QStringLiteral("image/webp")},
    };
    // Upstream parity: the original file bytes travel out when available so
    // the remote service sees exactly what the user annotated.
    QFile file(imagePath);
    if (!imagePath.isEmpty() && file.open(QIODevice::ReadOnly)) {
        base64 = file.readAll().toBase64();
        mime = mimeBySuffix.value(suffix, QStringLiteral("image/jpeg"));
    } else {
        QByteArray png;
        QBuffer buffer(&png);
        buffer.open(QIODevice::WriteOnly);
        image.convertToFormat(QImage::Format_RGB888).save(&buffer, "PNG");
        base64 = png.toBase64();
    }
    return QStringLiteral("data:%1;base64,%2")
            .arg(mime, QString::fromLatin1(base64));
}

void RemoteServerClient::predict(const QImage& image,
                                 const QString& imagePath,
                                 const QString& modelId,
                                 const QVariantMap& extraParams) {
    QString error;
    QString imageUri;
    if (m_settings.serverUrl.isEmpty())
        error = QStringLiteral("Remote server URL is empty");
    else if (modelId.isEmpty())
        error = QStringLiteral("No remote model selected");
    else {
        imageUri = dataUri(image, imagePath);
        if (imageUri.endsWith(QLatin1String("base64,")))
            error = QStringLiteral("Failed to encode the image");
    }
    if (!error.isEmpty()) {
        emit predictResult({}, error);
        emit predictFinished({}, error);
        return;
    }
    QJsonObject params;
    for (auto it = extraParams.constBegin(); it != extraParams.constEnd(); ++it)
        params.insert(it.key(), QJsonValue::fromVariant(it.value()));
    // One-shot upstream set_auto_labeling_reset_tracker parity: the flag
    // rides the next predict() params and clears itself.
    if (m_resetTracker) {
        params.insert(QStringLiteral("reset_tracker"), true);
        m_resetTracker = false;
    }
    // Upstream params: conf/iou/epsilon by the caller, then an optional
    // text prompt (verbatim for wevisone_vl), marks, reset_tracker, the
    // selected task and the model's filter_classes (only when not null).
    const auto textPrompt = params.find(QStringLiteral("text_prompt"));
    if (textPrompt != params.end() && textPrompt->isString())
        *textPrompt = normalizedPrompt(modelId, textPrompt->toString());
    if (!m_taskId.isEmpty())
        params.insert(QStringLiteral("current_task"), m_taskId);
    if (!m_filterClasses.isUndefined() && !m_filterClasses.isNull())
        params.insert(QStringLiteral("filter_classes"), m_filterClasses);
    QJsonObject payload;
    payload.insert(QStringLiteral("model"), modelId);
    payload.insert(QStringLiteral("image"), imageUri);
    payload.insert(QStringLiteral("params"), params);

    QNetworkRequest request(
            QUrl(m_settings.serverUrl + QStringLiteral("/v1/predict")));
    request.setHeader(QNetworkRequest::ContentTypeHeader,
                      QStringLiteral("application/json"));
    if (!m_settings.apiKey.isEmpty())
        request.setRawHeader(QByteArrayLiteral("Token"),
                             m_settings.apiKey.toUtf8());

    QNetworkReply* reply = m_nam.post(
            request, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(m_settings.timeoutSec * 1000);
    // The selection can change before this asynchronous response arrives.
    // Both an exported artifact and an empty result belong to the request.
    const QString previewKey = modelId + QLatin1Char('|') + m_taskId +
                               QLatin1Char('|') +
                               QFileInfo(imagePath).absoluteFilePath();
    QObject::connect(
            reply, &QNetworkReply::finished, this,
            [this, reply, imagePath, previewKey]() {
                reply->deleteLater();
                QString error;
                if (reply->error() != QNetworkReply::NoError)
                    error = QStringLiteral("Remote prediction failed: %1")
                                    .arg(reply->errorString());
                QJsonObject body;
                if (error.isEmpty())
                    body = parseJsonObject(reply->readAll(), error);
                QJsonArray shapes;
                QJsonObject data;
                if (error.isEmpty()) {
                    // data.get("shapes", []): a result without shapes (for
                    // example a matting task returning only image artifacts)
                    // is not an error.
                    data = body.value(QStringLiteral("data")).toObject();
                    shapes = data.value(QStringLiteral("shapes")).toArray();
                }
                // Upstream preview_paths: the previous preview of this (model,
                // task, image) key is dropped first, and a result with
                // artifacts exports a new one. An export failure is a
                // prediction error (upstream raises inside predict_shapes).
                if (error.isEmpty()) {
                    m_previewPaths.remove(previewKey);
                    const auto artifacts =
                            data.value(QStringLiteral("artifacts"));
                    // Python truthiness: an empty list means no export.
                    if (artifacts.isArray() && !artifacts.toArray().isEmpty()) {
                        const QString preview =
                                saveArtifacts(artifacts.toArray(), imagePath);
                        if (preview.isEmpty())
                            error = QStringLiteral(
                                    "Invalid remote image artifacts");
                        else
                            m_previewPaths.insert(previewKey, preview);
                    }
                }
                if (!error.isEmpty())
                    qany_log::log(
                            QStringLiteral("[Error] Remote prediction: %1")
                                    .arg(error));
                emit predictResult(data, error);
                emit predictFinished(shapes, error);
            });
}

void RemoteServerClient::setModelId(const QString& modelId,
                                    const QJsonObject& modelInfo) {
    m_modelId = modelId;
    m_modelInfo = modelInfo;
    m_filterClasses = modelInfo.value(QStringLiteral("filter_classes"));
}

void RemoteServerClient::setFilterClasses(const QStringList& names) {
    const QJsonValue classes = m_modelInfo.value(QStringLiteral("classes"));
    const int count = classes.isArray() ? classes.toArray().size()
                                        : classes.toObject().size();
    // Upstream treats an empty selection and the full vocabulary as all.
    m_filterClasses = names.size() == count ? QJsonArray()
                                            : QJsonArray::fromStringList(names);
}

void RemoteServerClient::setTask(const QString& taskId) { m_taskId = taskId; }

QString RemoteServerClient::batchProcessingMode() const {
    if (m_modelId.isEmpty()) return QStringLiteral("default");
    const auto tasks =
            m_modelInfo.value(QStringLiteral("available_tasks")).toArray();
    for (const auto& value : tasks) {
        const QJsonObject task = value.toObject();
        if (task.value(QStringLiteral("id")).toString() != m_taskId) continue;
        if (task.contains(QStringLiteral("batch_processing_mode")))
            return task.value(QStringLiteral("batch_processing_mode"))
                    .toString();
        break;
    }
    return m_modelInfo.value(QStringLiteral("batch_processing_mode"))
            .toString(QStringLiteral("default"));
}

QString RemoteServerClient::previewPath(const QString& imagePath) const {
    return m_previewPaths.value(m_modelId + QLatin1Char('|') + m_taskId +
                                QLatin1Char('|') +
                                QFileInfo(imagePath).absoluteFilePath());
}

QString RemoteServerClient::saveArtifacts(const QJsonArray& artifacts,
                                          const QString& imagePath) {
    // Validate every artifact before creating the output folder so an
    // invalid list leaves no directory behind (upstream test contract).
    struct Entry {
        QString kind;
        QByteArray content;
        QImage cutout;  // null unless kind == cutout
    };
    QVector<Entry> images;
    QImage preview;
    for (const auto& value : artifacts) {
        const QJsonObject artifact = value.toObject();
        Entry entry;
        entry.kind = artifact.value(QStringLiteral("kind")).toString();
        if (entry.kind != QLatin1String("alpha") &&
            entry.kind != QLatin1String("mask") &&
            entry.kind != QLatin1String("cutout"))
            return {};
        // Python's base64.b64decode(validate=True) rejects whitespace and
        // non-alphabet bytes instead of silently ignoring them.
        const QByteArray encoded = artifact.value(QStringLiteral("png_base64"))
                                           .toString()
                                           .toLatin1();
        if (!isStrictBase64(encoded)) return {};
        entry.content = QByteArray::fromBase64(encoded);
        static const QByteArray kPngMagic =
                QByteArray::fromHex("89504e470d0a1a0a");
        if (!entry.content.startsWith(kPngMagic)) return {};
        if (!entry.cutout.loadFromData(entry.content)) return {};
        images.append(entry);
        if (entry.kind != QLatin1String("cutout")) continue;
        if (entry.cutout.format() != QImage::Format_RGBA8888 &&
            entry.cutout.format() != QImage::Format_ARGB32)
            return {};
        if (preview.isNull()) {
            preview = entry.cutout;
            continue;
        }
        if (entry.cutout.size() != preview.size()) return {};
        if (preview.format() != QImage::Format_RGBA8888)
            preview = preview.convertToFormat(QImage::Format_RGBA8888);
        const QImage incoming =
                entry.cutout.convertToFormat(QImage::Format_RGBA8888);
        for (int y = 0; y < preview.height(); ++y) {
            auto* target = reinterpret_cast<QRgb*>(preview.scanLine(y));
            const auto* source =
                    reinterpret_cast<const QRgb*>(incoming.constScanLine(y));
            for (int x = 0; x < preview.width(); ++x)
                if (qAlpha(source[x]) > qAlpha(target[x]))
                    target[x] = source[x];
        }
    }
    // tempfile.mkdtemp(prefix=...) analogue: a fresh folder per export.
    const QFileInfo source(imagePath);
    const QString prefix =
            imagePath.isEmpty()
                    ? QStringLiteral("remote_outputs_")
                    : source.completeBaseName() + QStringLiteral("_outputs_");
    const QString directory =
            imagePath.isEmpty() ? QDir::tempPath() : source.absolutePath();
    QTemporaryDir output(
            QDir(directory).filePath(prefix + QStringLiteral("XXXXXXXX")));
    if (!output.isValid()) return {};
    output.setAutoRemove(false);
    for (int i = 0; i < images.size(); ++i) {
        const QString name = QStringLiteral("%1_%2.png")
                                     .arg(i, 3, 10, QLatin1Char('0'))
                                     .arg(images[i].kind);
        QFile file(QDir(output.path()).filePath(name));
        if (!file.open(QIODevice::WriteOnly) ||
            file.write(images[i].content) != images[i].content.size())
            return {};
    }
    if (!preview.isNull()) {
        QFile file(QDir(output.path()).filePath(QStringLiteral("preview.png")));
        if (!file.open(QIODevice::WriteOnly)) return {};
        const QByteArray png = encodePng(preview);
        if (png.isEmpty() || file.write(png) != png.size()) return {};
    }
    return QDir(output.path()).filePath(QStringLiteral("preview.png"));
}

void RemoteServerClient::setResetTracker() { m_resetTracker = true; }

QStringList RemoteServerClient::frameDataUris(
        const QStringList& imagePaths) const {
    QStringList uris;
    uris.reserve(imagePaths.size());
    for (const QString& path : imagePaths) uris.append(dataUri(QImage(), path));
    return uris;
}

bool RemoteServerClient::hasVideoSession() const {
    return !m_videoSessionId.isEmpty();
}

QNetworkRequest RemoteServerClient::jsonRequest(const QString& path) const {
    QNetworkRequest request(QUrl(m_settings.serverUrl + path));
    request.setHeader(QNetworkRequest::ContentTypeHeader,
                      QStringLiteral("application/json"));
    if (!m_settings.apiKey.isEmpty())
        request.setRawHeader(QByteArrayLiteral("Token"),
                             m_settings.apiKey.toUtf8());
    return request;
}

void RemoteServerClient::videoInit(const QStringList& frameDataUris,
                                   const QString& modelId) {
    if (m_settings.serverUrl.isEmpty()) {
        emit videoInitFinished({},
                               QStringLiteral("Remote server URL is empty"));
        return;
    }
    if (modelId.isEmpty() || frameDataUris.isEmpty()) {
        emit videoInitFinished(
                {}, QStringLiteral("No remote model or frames to initialize"));
        return;
    }
    QJsonObject payload;
    payload.insert(QStringLiteral("model"), modelId);
    QJsonArray frames;
    for (const QString& uri : frameDataUris) frames.append(uri);
    payload.insert(QStringLiteral("frames"), frames);
    payload.insert(QStringLiteral("start_frame_index"), 0);

    // Upstream doubles the timeout for the session initialization round
    // (frame upload + server-side warmup is the slowest call).
    QNetworkReply* reply =
            m_nam.post(jsonRequest(QStringLiteral("/v1/video/init")),
                       QJsonDocument(payload).toJson(QJsonDocument::Compact));
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(m_settings.timeoutSec * 2 * 1000);
    QObject::connect(
            reply, &QNetworkReply::finished, this, [this, reply, modelId]() {
                reply->deleteLater();
                QString error;
                if (reply->error() != QNetworkReply::NoError)
                    error = QStringLiteral("Video init failed: %1")
                                    .arg(reply->errorString());
                QJsonObject body;
                if (error.isEmpty())
                    body = parseJsonObject(reply->readAll(), error);
                QString sessionId;
                if (error.isEmpty()) {
                    sessionId = body.value(QStringLiteral("data"))
                                        .toObject()
                                        .value(QStringLiteral("session_id"))
                                        .toString();
                    if (sessionId.isEmpty())
                        error = QStringLiteral(
                                "Video init returned no session id");
                }
                if (!error.isEmpty())
                    qany_log::log(
                            QStringLiteral("[Error] Remote video init: %1")
                                    .arg(error));
                if (error.isEmpty()) {
                    m_videoSessionId = sessionId;
                    m_videoModelId = modelId;
                }
                emit videoInitFinished(m_videoSessionId, error);
            });
}

void RemoteServerClient::videoPromptText(const QString& textPrompt,
                                         int frameIndex,
                                         const QString& modelId,
                                         const QVariantMap& params) {
    if (m_videoSessionId.isEmpty()) {
        emit videoPromptFinished(
                {}, QStringLiteral("No video session initialized"));
        return;
    }
    QJsonObject payload;
    payload.insert(QStringLiteral("session_id"), m_videoSessionId);
    payload.insert(QStringLiteral("model"), modelId);
    payload.insert(QStringLiteral("text_prompt"),
                   stripPromptSuffix(textPrompt));
    payload.insert(QStringLiteral("frame_index"), frameIndex);
    QJsonObject paramsJson;
    for (auto it = params.constBegin(); it != params.constEnd(); ++it)
        paramsJson.insert(it.key(), QJsonValue::fromVariant(it.value()));
    payload.insert(QStringLiteral("params"), paramsJson);

    QNetworkReply* reply =
            m_nam.post(jsonRequest(QStringLiteral("/v1/video/prompt")),
                       QJsonDocument(payload).toJson(QJsonDocument::Compact));
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(m_settings.timeoutSec * 1000);
    QObject::connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        QString error;
        if (reply->error() != QNetworkReply::NoError)
            error = QStringLiteral("Video prompt failed: %1")
                            .arg(reply->errorString());
        const QByteArray raw = reply->readAll();
        QJsonObject body;
        if (error.isEmpty()) body = parseJsonObject(raw, error);
        QJsonArray masks;
        if (error.isEmpty()) {
            masks = body.value(QStringLiteral("data"))
                            .toObject()
                            .value(QStringLiteral("masks"))
                            .toArray();
        }
        if (!error.isEmpty()) {
            qany_log::log(QStringLiteral("[Error] Remote video prompt: %1")
                                  .arg(error));
            resetVideoSession();
        }
        emit videoPromptFinished(masks, error);
    });
}

void RemoteServerClient::videoPromptPoints(const QVariantList& relativePoints,
                                           const QVariantList& pointLabels,
                                           int frameIndex,
                                           const QString& modelId,
                                           const QVariantMap& params) {
    if (m_videoSessionId.isEmpty()) {
        emit videoPromptFinished(
                {}, QStringLiteral("No video session initialized"));
        return;
    }
    if (relativePoints.isEmpty()) {
        emit videoPromptFinished({}, QStringLiteral("No valid point prompts"));
        return;
    }
    QJsonObject payload;
    payload.insert(QStringLiteral("session_id"), m_videoSessionId);
    payload.insert(QStringLiteral("model"), modelId);
    payload.insert(QStringLiteral("frame_index"), frameIndex);
    QJsonArray points;
    for (const QVariant& point : relativePoints)
        points.append(QJsonValue::fromVariant(point));
    payload.insert(QStringLiteral("points"), points);
    QJsonArray labels;
    for (const QVariant& label : pointLabels)
        labels.append(QJsonValue::fromVariant(label));
    payload.insert(QStringLiteral("point_labels"), labels);
    // Upstream pins the point-prompt object id to a fixed sentinel.
    payload.insert(QStringLiteral("obj_id"), 10000);
    QJsonObject paramsJson;
    for (auto it = params.constBegin(); it != params.constEnd(); ++it)
        paramsJson.insert(it.key(), QJsonValue::fromVariant(it.value()));
    payload.insert(QStringLiteral("params"), paramsJson);

    QNetworkReply* reply =
            m_nam.post(jsonRequest(QStringLiteral("/v1/video/prompt")),
                       QJsonDocument(payload).toJson(QJsonDocument::Compact));
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(m_settings.timeoutSec * 1000);
    QObject::connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        QString error;
        if (reply->error() != QNetworkReply::NoError)
            error = QStringLiteral("Video prompt failed: %1")
                            .arg(reply->errorString());
        QJsonObject body;
        if (error.isEmpty()) body = parseJsonObject(reply->readAll(), error);
        QJsonArray masks;
        if (error.isEmpty()) {
            masks = body.value(QStringLiteral("data"))
                            .toObject()
                            .value(QStringLiteral("masks"))
                            .toArray();
        }
        if (!error.isEmpty()) {
            qany_log::log(QStringLiteral("[Error] Remote video prompt: %1")
                                  .arg(error));
            resetVideoSession();
        }
        emit videoPromptFinished(masks, error);
    });
}

void RemoteServerClient::handleStreamEvent(const QJsonObject& event) {
    const QString type = event.value(QStringLiteral("type")).toString();
    if (type == QLatin1String("started")) {
        emit videoPropagateStarted(
                event.value(QStringLiteral("total_frames")).toInt(),
                event.value(QStringLiteral("start_frame_index")).toInt());
    } else if (type == QLatin1String("progress")) {
        emit videoPropagateProgress(
                event.value(QStringLiteral("current_frame")).toInt());
    } else if (type == QLatin1String("completed")) {
        const QJsonObject results =
                event.value(QStringLiteral("results")).toObject();
        emit videoPropagateFinished(results, QString());
    } else if (type == QLatin1String("error")) {
        const QString message =
                event.value(QStringLiteral("message")).toString();
        qany_log::log(
                QStringLiteral("[Error] Remote propagation: %1").arg(message));
        resetVideoSession();
        emit videoPropagateFinished({}, message);
    }
    // Unknown event types are ignored, matching upstream's switch.
}

void RemoteServerClient::videoPropagate(const QString& modelId,
                                        int startFrame,
                                        int endFrame) {
    if (m_videoSessionId.isEmpty()) {
        emit videoPropagateFinished(
                {}, QStringLiteral("No video session initialized"));
        return;
    }
    QJsonObject payload;
    payload.insert(QStringLiteral("session_id"), m_videoSessionId);
    payload.insert(QStringLiteral("model"), modelId);
    if (startFrame >= 0)
        payload.insert(QStringLiteral("start_frame"), startFrame);
    if (endFrame >= 0)
        // Upstream sends an inclusive end_frame from an exclusive range.
        payload.insert(QStringLiteral("end_frame"), endFrame - 1);

    // SSE stream: no timer timeout (upstream timeout=None); the reply is
    // consumed line by line and drained on finished.
    m_streamBuffer.clear();
    QNetworkReply* reply = m_nam.post(
            jsonRequest(QStringLiteral("/v1/video/propagate/stream")),
            QJsonDocument(payload).toJson(QJsonDocument::Compact));
    const auto readStream = [this, reply](bool finished) {
        m_streamBuffer += reply->readAll();
        if (finished && !m_streamBuffer.isEmpty() &&
            !m_streamBuffer.endsWith('\n'))
            m_streamBuffer.append('\n');
        int newline = -1;
        while ((newline = m_streamBuffer.indexOf('\n')) >= 0) {
            const QByteArray line = m_streamBuffer.left(newline).trimmed();
            m_streamBuffer.remove(0, newline + 1);
            if (!line.startsWith("data: ")) continue;
            QString error;
            const QJsonObject event = parseJsonObject(line.mid(6), error);
            if (!error.isEmpty()) continue;  // keep-alive/comment
            handleStreamEvent(event);
        }
    };
    QObject::connect(reply, &QNetworkReply::readyRead, this,
                     [readStream]() { readStream(false); });
    QObject::connect(
            reply, &QNetworkReply::finished, this, [this, reply, readStream]() {
                reply->deleteLater();
                if (reply->error() != QNetworkReply::NoError) {
                    const QString error =
                            QStringLiteral("Propagation stream failed: %1")
                                    .arg(reply->errorString());
                    qany_log::log(
                            QStringLiteral("[Error] Remote propagation: %1")
                                    .arg(error));
                    resetVideoSession();
                    emit videoPropagateFinished({}, error);
                } else {
                    readStream(true);
                }
                // A clean stream already emitted videoPropagateFinished
                // from the completed SSE event; nothing to do here.
            });
}

void RemoteServerClient::resetVideoSession() {
    const QString sessionId = m_videoSessionId;
    const QString modelId = m_videoModelId;
    m_videoSessionId.clear();
    m_videoModelId.clear();
    if (sessionId.isEmpty()) return;
    // Upstream posts the owning model id as a query parameter; failures
    // only log — the local session state is already reset.
    const QString path = QStringLiteral("/v1/video/cleanup/") +
                         QString::fromUtf8(QUrl::toPercentEncoding(sessionId)) +
                         QStringLiteral("?model=") +
                         QString::fromUtf8(QUrl::toPercentEncoding(modelId));
    QNetworkReply* reply = m_nam.post(jsonRequest(path), QByteArray());
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(m_settings.timeoutSec * 1000);
    QObject::connect(reply, &QNetworkReply::finished, this, [reply]() {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            qany_log::log(
                    QStringLiteral("[Warning] Failed to cleanup remote video "
                                   "session"));
    });
}
