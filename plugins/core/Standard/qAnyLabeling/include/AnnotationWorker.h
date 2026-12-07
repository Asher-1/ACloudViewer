// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QJsonArray>
#include <QJsonObject>
#include <QObject>
#include <QPoint>

#include "AnnotationCanvas.h"
#include "WeVisOneLabeling.h"
#include "aicore/runtime_capi.h"

// Upstream Meta.widgets membership, by plugin task id: the models declaring
// toggle_preserve_existing_annotations (they return replace=self.replace, so
// Replace (On) overwrites the canvas) and the mask fineness slider.
inline bool annotationHasReplaceToggle(const QString& task,
                                       const QString& catalogFilename = {}) {
    return (task == QStringLiteral("dfine-detect") &&
            (catalogFilename.startsWith(QStringLiteral("damo_yolo_")) ||
             catalogFilename.startsWith(QStringLiteral("yolox_")) ||
             catalogFilename.startsWith(QStringLiteral("yolo_nas_")) ||
             catalogFilename.startsWith(QStringLiteral("rtdetr_")))) ||
           task == QStringLiteral("world") || task == QStringLiteral("yoloe") ||
           task == QStringLiteral("detect") ||
           task == QStringLiteral("segment") ||
           task.startsWith(QStringLiteral("yolov8-sam2-")) ||
           task == QStringLiteral("semantic") ||
           task == QStringLiteral("pose") || task == QStringLiteral("obb") ||
           task == QStringLiteral("remote-server") ||
           task == QStringLiteral("grounding_dino_api") ||
           task == QStringLiteral("groundingdino") ||
           task == QStringLiteral("dfine-segment") ||
           task == QStringLiteral("dfine-obb") ||
           task.startsWith(QStringLiteral("rfdetr-")) ||
           (task.startsWith(QStringLiteral("sam3-")) &&
            (catalogFilename.isEmpty() ||
             catalogFilename.startsWith(QStringLiteral("sam3-")))) ||
           task.startsWith(QStringLiteral("facedetect")) ||
           task.startsWith(WeVisOneLabeling::prefix());
}

inline bool annotationHasMaskFineness(const QString& task) {
    return task == QStringLiteral("remote-server") ||
           task == QStringLiteral("rfdetr-segment") ||
           task == QStringLiteral("dfine-segment") ||
           task == QStringLiteral("grounding-sam2") ||
           task.startsWith(QStringLiteral("sam3-")) ||
           task.startsWith(WeVisOneLabeling::prefix());
}

// Upstream 1b820ca2 (ppocr_v4): a detected quad is a rectangle only when
// its four integer corners are exactly axis-aligned. A tilted box keeps its
// geometry as a quadrilateral; the older edge-length test turned diamonds
// into rectangles.
inline bool annotationQuadIsAxisAligned(const QPoint (&corners)[4]) {
    return corners[0].y() == corners[1].y() &&
           corners[1].x() == corners[2].x() &&
           corners[2].y() == corners[3].y() && corners[3].x() == corners[0].x();
}

struct AnnotationInference {
    quint64 generation = 0;
    quint64 promptRevision = 0;
    QString imagePath;
    QString modelPath;
    QString task;
    QVector<AnnotationShape> shapes;
    // Source AutoLabelingResult.replace, including an empty successful result.
    bool replaceShapes = false;
    QVector<QRectF> sourceRois;
    QVector<int> sourceIndices;
    QImage imagePreview;
    QJsonObject flags;
    bool hasFlags = false;
    // Image-level tags (upstream AutoLabelingResult.tags): stored in the
    // top-level sidecar "tags" array, never as object shapes.
    QStringList tags;
    bool hasTags = false;
    QString description;
    bool hasDescription = false;
    // RelateAnything detector stage: true when the objects were found by the
    // worker. They are then ordinary rectangle shapes in result.shapes, and
    // each relation's subject_index / object_index is the position in
    // result.shapes, not a canvas index.
    bool relateAddedObjects = false;
    // RelateAnything triplets (subject_index/object_index are canvas shape
    // indices). Display-only: drawn as a transient overlay and listed in the
    // relation table, never written to the sidecar.
    QJsonArray relations;
    QString summary;
    QString error;
    QString device;
};

Q_DECLARE_METATYPE(AnnotationInference)

class AnnotationWorker final : public QObject {
    Q_OBJECT
public:
    ~AnnotationWorker() override;
    // Only these token operations may be called from the UI thread.
    void resetCancellation() { aicore_cancel_token_reset(m_cancelToken); }
    void cancel() { aicore_cancel_token_request(m_cancelToken); }

public slots:
    void infer(const QString& modelPath,
               const QString& metricModelPath,
               const QString& device,
               const QString& task,
               const QString& imagePath,
               const QImage& image,
               quint64 generation,
               double confidence,
               quint64 promptRevision,
               const AnnotationPrompt& prompt);

signals:
    void finished(const AnnotationInference& result);

private:
    aicore_cancel_token* m_cancelToken = aicore_cancel_token_new();
    enum class ModelKind {
        Yolo,
        RFDetr,
        DFine,
        SAM3,
        RMBG,
        GKD,
        FaceDetect,
        Ocr,
        Depth,
        DeepLSD,
        ALIKED,
        Ram,             // Recognize Anything Model (image-level tagging)
        RelateAnything,  // Scene relation inference (object + relation edges)
        Attribute,
        VisionLanguage,
        Grounding,
        WeVisOne  // WeVisOne-VL unified perception (one task per run)
    };
    void* m_context = nullptr;
    void* m_landmarkContext = nullptr;
    void* m_groundingSegmenter = nullptr;
    QString m_modelPath;
    QString m_catalogModelFilename;
    QString m_metricModelPath;
    QString m_ocrLayoutModelPath;
    QString m_ocrClassifierModelPath;
    QString m_device;
    QString m_textModelPath;
    QString m_vocabText;
    QVector<QRectF> m_visualPrompts;
    int m_promptCount = 0;
    ModelKind m_kind = ModelKind::Yolo;
    // RelateAnything's own detector (automatic object stage). Loaded lazily on
    // this thread and reused until the path or device changes.
    void* m_relateDetector = nullptr;
    bool m_relateDetectorRfdetr = false;
    bool m_relateDetectorDfine = false;
    QString m_relateDetectorPath;
    QString m_relateDetectorDevice;
    void releaseRelateDetector();
    void* m_objectTagger = nullptr;
    QString m_objectTaggerPath;
    QString m_objectTaggerDevice;
    void releaseObjectTagger();
};
