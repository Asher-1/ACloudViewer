// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

// aicore-boundary: remote-inference-transport
// QNetwork carries the user's frame and API token to the configured cloud
// service; it does not download or own local model assets.
#include <QJsonArray>
#include <QJsonDocument>
#include <QNetworkAccessManager>
#include <QObject>
#include <QString>
#include <QStringList>
#include <functional>

class QImage;
class QNetworkReply;

/** Client for the upstream Grounding DINO cloud API: one POST starts a
 *  detection task (PNG data URI, text prompt, thresholds) and the status
 *  endpoint is polled until the task leaves waiting/running. The service is
 *  the inference backend by explicit user configuration (API token), so the
 *  plugin implements transport only. Unlike RemoteServerClient the endpoint
 *  is the vendor's fixed host and its protocol is task based, not a
 *  synchronous predict.
 *  Protocol parity: anylabeling/services/auto_labeling/grounding_dino_api.py */
class GroundingDinoApiClient final : public QObject {
    Q_OBJECT
public:
    // Upstream requests.post(timeout=30) / requests.get(timeout=10).
    static constexpr int kInitiateTimeoutMs = 30000;
    static constexpr int kStatusTimeoutMs = 10000;

    // Upstream: one status poll per second, at most 30 attempts before the
    // task is reported as timed out.
    int pollIntervalMs = 1000;
    int maxPollAttempts = 30;

    explicit GroundingDinoApiClient(QObject* parent = nullptr);

    // Defaults to the vendor host; tests point it at an in-process mock.
    void setBaseUrl(const QString& baseUrl);
    void setToken(const QString& token);
    QString token() const { return m_token; }
    static QString configuredToken();

    /** Upstream set_groundingdino_mode: the gd_select_combobox keys, in the
     *  widget order, mapped to the service model names (an unknown key is
     *  sent verbatim). */
    static QStringList modes();
    static QString apiModelName(const QString& mode);

    /** Upstream predict_shapes. The prompt must be non-empty English words
     *  separated by '.' after trailing dots are removed, exactly as the
     *  upstream pattern check. On success "shapes" carries the plugin
     *  remote-shape JSON (label, rectangle, four points, score); the client
     *  surfaces the upstream failure text through "error" instead of
     *  logging it and returning an empty canvas. */
    void predict(const QImage& image,
                 const QString& textPrompt,
                 float bboxThreshold,
                 float iouThreshold,
                 const QString& mode);

signals:
    void finished(const QJsonArray& shapes, const QString& error);

private:
    void runReply(QNetworkReply* reply,
                  int timeoutMs,
                  const std::function<void(const QJsonDocument&)>& done);
    void pollStatus(const QString& statusUrl,
                    const QString& taskUuid,
                    int attempt);
    void fail(const QString& error);

    QNetworkAccessManager m_nam;
    QString m_baseUrl = QStringLiteral("https://api.deepdataspace.com");
    QString m_token;
    bool m_running = false;
};
