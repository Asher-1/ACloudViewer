// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "GroundingDinoApiClient.h"

// aicore-boundary: remote-inference-transport
#include <QBuffer>
#include <QHash>
#include <QImage>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QSettings>
#include <QTimer>
#include <QUrl>

namespace {

constexpr char kDetectionPath[] = "/v2/task/grounding_dino/detection";
constexpr char kStatusPathPrefix[] = "/v2/task_status/";

QNetworkRequest apiRequest(const QUrl& url, const QString& token) {
    QNetworkRequest request(url);
    request.setHeader(QNetworkRequest::ContentTypeHeader,
                      QStringLiteral("application/json"));
    request.setRawHeader(QByteArrayLiteral("Token"), token.toUtf8());
    return request;
}

// Upstream logs the service "msg" beside its fixed error text; the plugin
// appends it so the status line carries the same information.
QString messageSuffix(const QJsonObject& body) {
    const QString msg = body.value(QStringLiteral("msg")).toString();
    return msg.isEmpty() ? QString() : QStringLiteral(": ") + msg;
}

// Python "x is None" over obj.get(key): a missing key and a JSON null.
bool isNone(const QJsonValue& value) {
    return value.isUndefined() || value.isNull();
}

}  // namespace

GroundingDinoApiClient::GroundingDinoApiClient(QObject* parent)
    : QObject(parent) {}

void GroundingDinoApiClient::setBaseUrl(const QString& baseUrl) {
    m_baseUrl = baseUrl;
}

void GroundingDinoApiClient::setToken(const QString& token) { m_token = token; }

QString GroundingDinoApiClient::configuredToken() {
    return QSettings()
            .value(QStringLiteral("qAnyLabeling/groundingDinoToken"),
                   qEnvironmentVariable("GROUNDING_DINO_API_TOKEN"))
            .toString();
}

QStringList GroundingDinoApiClient::modes() {
    return {QStringLiteral("GroundingDino_1_6_Pro"),
            QStringLiteral("GroundingDino_1_6_Edge"),
            QStringLiteral("GroundingDino_1_5_Pro"),
            QStringLiteral("GroundingDino_1_5_Edge")};
}

QString GroundingDinoApiClient::apiModelName(const QString& mode) {
    static const QHash<QString, QString> names = {
            {QStringLiteral("GroundingDino_1_6_Pro"),
             QStringLiteral("GroundingDino-1.6-Pro")},
            {QStringLiteral("GroundingDino_1_6_Edge"),
             QStringLiteral("GroundingDino-1.6-Edge")},
            {QStringLiteral("GroundingDino_1_5_Pro"),
             QStringLiteral("GroundingDino-1.5-Pro")},
            {QStringLiteral("GroundingDino_1_5_Edge"),
             QStringLiteral("GroundingDino-1.5-Edge")}};
    return names.value(mode, mode);
}

void GroundingDinoApiClient::predict(const QImage& image,
                                     const QString& textPrompt,
                                     float bboxThreshold,
                                     float iouThreshold,
                                     const QString& mode) {
    if (m_running) return;
    if (m_token.isEmpty()) {
        fail(tr("API Token is not configured. Please set it before calling."));
        return;
    }
    if (textPrompt.isEmpty()) {
        fail(tr("Empty text prompt."));
        return;
    }
    // Upstream text_prompt.rstrip("."): only trailing dots are removed.
    int end = textPrompt.size();
    while (end > 0 && textPrompt.at(end - 1) == QLatin1Char('.')) --end;
    const QString promptText = textPrompt.left(end);
    // The upstream pattern verbatim; QRegularExpression is the same regex
    // engine call on both Qt majors, and its '.' is always escaped here.
    if (!QRegularExpression(QStringLiteral("^[a-zA-Z]+(\\.[a-zA-Z]+)*$"))
                 .match(promptText)
                 .hasMatch()) {
        fail(tr("Invalid text prompt format. It should be English words "
                "separated by '.' (e.g., 'cat.dog')."));
        return;
    }
    QByteArray png;
    QBuffer buffer(&png);
    buffer.open(QIODevice::WriteOnly);
    // Upstream encodes the RGB image as PNG; alpha is dropped.
    if (!image.convertToFormat(QImage::Format_RGB888).save(&buffer, "PNG")) {
        fail(tr("Failed to encode image."));
        return;
    }
    buffer.close();

    QString root = m_baseUrl;
    while (root.endsWith(QLatin1Char('/'))) root.chop(1);
    // Upstream prompt object and PNG data URI. Named QStrings: the
    // concatenated builder type has no implicit QJsonValue conversion.
    const QString imageDataUri = QStringLiteral("data:image/png;base64,") +
                                 QString::fromLatin1(png.toBase64());
    const QJsonObject prompt{{QStringLiteral("type"), QStringLiteral("text")},
                             {QStringLiteral("text"), promptText}};
    const QJsonArray targets{QStringLiteral("bbox")};
    const QJsonObject payload{
            {QStringLiteral("model"), apiModelName(mode)},
            {QStringLiteral("image"), imageDataUri},
            {QStringLiteral("prompt"), prompt},
            {QStringLiteral("targets"), targets},
            {QStringLiteral("bbox_threshold"), double(bboxThreshold)},
            {QStringLiteral("iou_threshold"), double(iouThreshold)},
    };
    m_running = true;
    runReply(m_nam.post(apiRequest(QUrl(root + kDetectionPath), m_token),
                        QJsonDocument(payload).toJson(QJsonDocument::Compact)),
             kInitiateTimeoutMs, [this, root](const QJsonDocument& reply) {
                 const QJsonObject body = reply.object();
                 const QJsonObject data =
                         body.value(QStringLiteral("data")).toObject();
                 const QJsonValue uuid =
                         data.value(QStringLiteral("task_uuid"));
                 if (body.value(QStringLiteral("code")).toInt(-1) != 0 ||
                     !data.contains(QStringLiteral("task_uuid")) ||
                     !uuid.isString()) {
                     fail(tr("Unknown error initiating task.") +
                          messageSuffix(body));
                     return;
                 }
                 const QString statusUrl =
                         root + kStatusPathPrefix + uuid.toString();
                 pollStatus(statusUrl, uuid.toString(), 1);
             });
}

void GroundingDinoApiClient::pollStatus(const QString& statusUrl,
                                        const QString& taskUuid,
                                        int attempt) {
    if (!m_running) return;
    if (attempt > maxPollAttempts) {
        fail(tr("Task timed out."));
        return;
    }
    runReply(m_nam.get(apiRequest(QUrl(statusUrl), m_token)), kStatusTimeoutMs,
             [this, statusUrl, taskUuid, attempt](const QJsonDocument& reply) {
                 const QJsonObject body = reply.object();
                 if (body.value(QStringLiteral("code")).toInt(-1) != 0) {
                     fail(tr("Unknown error checking status.") +
                          messageSuffix(body));
                     return;
                 }
                 const QJsonObject data =
                         body.value(QStringLiteral("data")).toObject();
                 const QString status =
                         data.value(QStringLiteral("status")).toString();
                 if (status == QStringLiteral("waiting") ||
                     status == QStringLiteral("running")) {
                     QTimer::singleShot(pollIntervalMs, this,
                                        [this, statusUrl, taskUuid, attempt]() {
                                            pollStatus(statusUrl, taskUuid,
                                                       attempt + 1);
                                        });
                     return;
                 }
                 if (status == QStringLiteral("failed")) {
                     const QJsonValue reason =
                             data.value(QStringLiteral("error"));
                     fail(tr("Task %1 failed: %2")
                                  .arg(taskUuid,
                                       isNone(reason)
                                               ? tr("Task failed with unknown "
                                                    "error.")
                                               : reason.toString()));
                     return;
                 }
                 QJsonArray shapes;
                 if (status == QStringLiteral("success")) {
                     const QJsonArray objects =
                             data.value(QStringLiteral("result"))
                                     .toObject()
                                     .value(QStringLiteral("objects"))
                                     .toArray();
                     for (const QJsonValue& value : objects) {
                         const QJsonObject object = value.toObject();
                         // Upstream truthiness: an empty bbox is missing
                         // data; category and score are checked for None,
                         // which a missing key also is.
                         const QJsonArray bbox =
                                 object.value(QStringLiteral("bbox")).toArray();
                         if (bbox.isEmpty() ||
                             isNone(object.value(QStringLiteral("category"))) ||
                             isNone(object.value(QStringLiteral("score"))))
                             continue;
                         // Upstream x1, y1, x2, y2 = map(int, bbox): exactly
                         // four values that int() accepts (toward zero).
                         if (bbox.size() != 4) continue;
                         int xyxy[4] = {0, 0, 0, 0};
                         bool numeric = true;
                         for (int i = 0; i < 4; ++i) {
                             if (!bbox.at(i).isDouble()) {
                                 numeric = false;
                                 break;
                             }
                             xyxy[i] = int(bbox.at(i).toDouble());
                         }
                         if (!numeric) continue;
                         // Upstream str(label).
                         const QString label =
                                 object.value(QStringLiteral("category"))
                                         .toVariant()
                                         .toString();
                         shapes.append(QJsonObject{
                                 {QStringLiteral("label"), label},
                                 {QStringLiteral("shape_type"),
                                  QStringLiteral("rectangle")},
                                 {QStringLiteral("points"),
                                  QJsonArray{QJsonArray{xyxy[0], xyxy[1]},
                                             QJsonArray{xyxy[2], xyxy[1]},
                                             QJsonArray{xyxy[2], xyxy[3]},
                                             QJsonArray{xyxy[0], xyxy[3]}}},
                                 {QStringLiteral("score"),
                                  object.value(QStringLiteral("score"))},
                         });
                     }
                 }
                 // A terminal status other than success/failed yields the
                 // objects collected so far, as upstream does.
                 m_running = false;
                 emit finished(shapes, QString());
             });
}

void GroundingDinoApiClient::runReply(
        QNetworkReply* reply,
        int timeoutMs,
        const std::function<void(const QJsonDocument&)>& done) {
    // Qt 5.12 has no QNetworkReply::setTransferTimeout; a one-shot timer
    // aborts the request instead.
    QTimer* timeout = new QTimer(reply);
    timeout->setSingleShot(true);
    QObject::connect(timeout, &QTimer::timeout, reply, &QNetworkReply::abort);
    timeout->start(timeoutMs);
    QObject::connect(reply, &QNetworkReply::finished, this,
                     [this, reply, done]() {
                         reply->deleteLater();
                         if (reply->error() != QNetworkReply::NoError) {
                             fail(reply->errorString());
                             return;
                         }
                         const QJsonDocument document =
                                 QJsonDocument::fromJson(reply->readAll());
                         if (!document.isObject()) {
                             fail(tr("Failed to decode API response."));
                             return;
                         }
                         done(document);
                     });
}

void GroundingDinoApiClient::fail(const QString& error) {
    m_running = false;
    emit finished(QJsonArray(), error);
}
