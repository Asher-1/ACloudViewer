// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

// aicore-boundary: remote-inference-transport
// QNetwork carries user-configured inference requests; it does not download
// or own local model assets.
#include <QHash>
#include <QJsonArray>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QObject>
#include <QPoint>
#include <QPointer>
#include <QString>
#include <QStringList>
#include <QVariantMap>

class QImage;

/** Client for the upstream remote inference service. The remote service is
 *  the inference backend by explicit user configuration: frames travel out
 *  as base64 data URIs and annotated shapes come back as JSON, so the
 *  plugin implements transport only (no private model cache, scheduler, or
 *  graph). Transport maps onto Qt-native QNetworkAccessManager/QImage/
 *  QJsonDocument — zero third-party dependencies.
 *  Protocol parity: anylabeling/services/auto_labeling/remote_server.py. */
class RemoteServerClient final : public QObject {
    Q_OBJECT
public:
    struct Settings {
        QString serverUrl;
        QString apiKey;
        int timeoutSec = 180;
    };

    explicit RemoteServerClient(QObject* parent = nullptr);

    void applySettings(const Settings& settings);
    Settings settings() const;

    /** GET {server}/v1/models -> modelsFetched(data, error). "data" carries
     *  model_id -> {classes, filter_classes, available_tasks...} exactly as
     *  served. */
    void fetchModels();
    void cancelModelFetch();
    // Wire order is significant: upstream selects the first served model.
    QStringList modelIds() const { return m_modelIds; }
    // Document-pipeline capabilities are not annotation model choices.
    QStringList annotationModelIds(const QJsonObject& models) const;

    /** Upstream set_model_id / set_task: the selected model and task ride
     *  every predict as params.filter_classes / params.current_task, and the
     *  task decides which preview artifact belongs to the current image. */
    void setModelId(const QString& modelId, const QJsonObject& modelInfo);
    QString modelId() const { return m_modelId; }
    QJsonObject modelInfo() const { return m_modelInfo; }
    QJsonValue filterClasses() const { return m_filterClasses; }
    void setFilterClasses(const QStringList& names);
    void setTask(const QString& taskId);
    QString taskId() const { return m_taskId; }

    /** Upstream get_batch_processing_mode: a task-level mode wins when the
     *  selected task declares one, otherwise the model-level mode applies. */
    QString batchProcessingMode() const;

    /** POST {server}/v1/predict -> predictResult(data, error) and
     *  predictFinished(data.shapes, error). The image travels as a base64
     *  data URI: the original file bytes when imagePath exists (lossless,
     *  upstream parity), otherwise the QImage re-encoded as PNG. extraParams
     *  carries the upstream params object (conf_threshold, iou_threshold,
     *  text_prompt, marks, current_task, filter_classes...). A text prompt is
     *  sent verbatim for the wevisone_vl model and stripped of trailing
     *  periods otherwise (upstream predict_shapes). */
    void predict(const QImage& image,
                 const QString& imagePath,
                 const QString& modelId,
                 const QVariantMap& extraParams);

    /** Upstream _save_artifacts: validate alpha/mask/cutout PNGs, write them
     *  as NNN_kind.png into a fresh <stem>_outputs_XXXX folder next to the
     *  image (remote_outputs_XXXX in the temp dir without one) and compose
     *  preview.png from the cutouts (maximum alpha per pixel). An empty
     *  string means an invalid artifact or a failed write. */
    static QString saveArtifacts(const QJsonArray& artifacts,
                                 const QString& imagePath);

    /** Upstream get_preview_path: the preview exported for (model, task,
     *  image), empty when the last prediction for that key had no artifacts. */
    QString previewPath(const QString& imagePath) const;

    /** One-shot tracker reset (upstream set_auto_labeling_reset_tracker):
     *  the next predict() injects params.reset_tracker=true and clears the
     *  flag, exactly like the source client. */
    void setResetTracker();

    /** Encode a frame list for /v1/video/init: the original file bytes as
     *  data URIs (upstream parity with the video-session frame packing). */
    QStringList frameDataUris(const QStringList& imagePaths) const;

    // Video session endpoints (upstream _handle_video_prompt /
    // _handle_video_point_prompt / _handle_video_propagation). A session
    // carries frames to the server once, then text or point prompts land on
    // single frames and propagation streams per-frame masks back over SSE.
    bool hasVideoSession() const;

    /** POST /v1/video/init with the frame data URIs (timeout x2, upstream
     *  parity) -> videoInitFinished(sessionId, error). */
    void videoInit(const QStringList& frameDataUris, const QString& modelId);

    /** POST /v1/video/prompt with a text prompt ->
     *  videoPromptFinished(masks, error). masks are the raw server shapes
     *  (label/shape_type/points/score/group_id). */
    void videoPromptText(const QString& textPrompt,
                         int frameIndex,
                         const QString& modelId,
                         const QVariantMap& params);

    /** POST /v1/video/prompt with point prompts (relative coords plus
     *  0/1 labels, obj_id pinned to 10000 as upstream) ->
     *  videoPromptFinished(masks, error). */
    void videoPromptPoints(const QVariantList& relativePoints,
                           const QVariantList& pointLabels,
                           int frameIndex,
                           const QString& modelId,
                           const QVariantMap& params);

    /** POST /v1/video/propagate/stream and parse the SSE events: started /
     *  progress / completed / error. A negative startFrame omits the field;
     *  endFrame is exclusive as upstream (sent as end_frame - 1).
     *  videoPropagateFinished carries results as {frameIndex: masks}. The
     *  stream itself has no timeout (upstream timeout=None). */
    void videoPropagate(const QString& modelId, int startFrame, int endFrame);

    /** POST /v1/video/cleanup/{sessionId} and clear local session state;
     *  failures still reset the local state (upstream parity). */
    void resetVideoSession();

signals:
    void modelsFetched(const QJsonObject& data, const QString& error);
    // data is the upstream response "data" object (shapes, description,
    // replace, relations, artifacts); emitted before predictFinished.
    void predictResult(const QJsonObject& data, const QString& error);
    void predictFinished(const QJsonArray& shapes, const QString& error);
    void videoInitFinished(const QString& sessionId, const QString& error);
    void videoPromptFinished(const QJsonArray& masks, const QString& error);
    void videoPropagateStarted(int totalFrames, int startFrameIndex);
    void videoPropagateProgress(int currentFrame);
    void videoPropagateFinished(const QJsonObject& results,
                                const QString& error);

private:
    QString dataUri(const QImage& image, const QString& imagePath) const;
    QNetworkRequest jsonRequest(const QString& path) const;
    void handleStreamEvent(const QJsonObject& event);

    QNetworkAccessManager m_nam;
    QPointer<QNetworkReply> m_modelsReply;
    Settings m_settings;
    QStringList m_modelIds;
    QString m_videoSessionId;
    QString m_videoModelId;
    QString m_modelId;
    QJsonValue m_filterClasses;
    QString m_taskId;
    QJsonObject m_modelInfo;
    QHash<QString, QString> m_previewPaths;
    bool m_resetTracker = false;
    QByteArray m_streamBuffer;
};
