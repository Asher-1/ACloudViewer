// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QJsonObject>
#include <QJsonValue>
#include <QMap>
#include <QPair>
#include <QSet>
#include <QString>
#include <QVector4D>
#include <QVector>
#include <functional>

#include "PointCloudCuboid.h"

struct PointCloudFrame {
    QString path;
    QString labelPath;
    QVector<QVector4D> points;
    QVector<QColor> rgb;
    QVector<quint32> labels;
    bool hasIntensity = true;
    bool labelExists = false;
    QVector<PointCloudCuboid> cuboids;
    QString cuboidPath;
    bool cuboidExists = false;
    // Upstream Frame.warnings: load succeeds, but the dialog reports them.
    QStringList warnings;
};

// Upstream io.py discover_frames: the BIN/PLY/PCD files of a directory in
// natural order, entering its velodyne subfolder when present.
QStringList pointCloudDiscoverFrames(const QString& directory, QString* error);
// True when both paths name the same file, including hard link aliases.
bool pointCloudSameFile(const QString& left, const QString& right);
// outputFallback: labelPath is the output-directory target. When that file
// is absent, the source labels are read instead while labelPath remains the
// frame's unsaved target (upstream _request_frame fallback).
bool loadPointCloudFrame(const QString& path,
                         PointCloudFrame* frame,
                         QString* error,
                         const QString& labelPath = QString(),
                         const std::function<bool()>& cancelled = {},
                         bool outputFallback = false);
bool savePointCloudLabels(const PointCloudFrame& frame,
                          QString* error,
                          const QString& outputPath = QString());

// Upstream io.py ClassDefinition.
struct PointCloudTaskClass {
    int id = 0;
    QString name;
    QColor color;
};

// Upstream io.py class configuration codec shared by the window and the
// Create task wizard (load_classes / save_classes, version 1).
QColor pointCloudIdColor(quint32 id);
// _validate_classes for one task section, in file order; detection: IDs
// 1-65535, segmentation: the IDs must include 0 (unlabeled).
bool loadPointCloudClassSection(const QJsonValue& value,
                                bool detection,
                                QVector<PointCloudTaskClass>* classes,
                                QString* error);
bool loadPointCloudClassSection(const QJsonValue& value,
                                bool detection,
                                QMap<quint16, QString>* names,
                                QMap<quint16, QColor>* colors,
                                QString* error);
QJsonObject pointCloudClassSection(const QVector<PointCloudTaskClass>& classes);
QJsonObject pointCloudClassSection(const QMap<quint16, QString>& names,
                                   const QMap<quint16, QColor>& colors);
// load_classes for one task. NoTaskSection leaves the message to the wizard
// ("This file does not contain classes for the selected task.").
enum class PointCloudClassRead { Loaded, Failed, NoTaskSection };
PointCloudClassRead readPointCloudClassConfig(
        const QString& path,
        bool detection,
        QVector<PointCloudTaskClass>* classes,
        QString* error);
// save_classes for one task; the caller prepends the unlabeled class for a
// segmentation task.
bool savePointCloudClassConfig(const QString& path,
                               bool detection,
                               const QVector<PointCloudTaskClass>& classes,
                               QString* error);

class PointCloudDocument {
public:
    enum Operation {
        AssignSemantic,
        CreateInstance,
        AddToInstance,
        RemoveFromInstance,
        SplitInstance,
        CreateCuboid
    };
    void setFrame(PointCloudFrame frame);
    const PointCloudFrame& frame() const { return m_frame; }
    void setLabelPath(const QString& path, bool exists = true) {
        m_frame.labelPath = path;
        m_frame.labelExists = exists;
    }
    bool dirty() const { return m_dirty || cuboidsDirty(); }
    bool labelsDirty() const { return m_dirty; }
    quint64 revision() const { return m_revision; }
    const QVector<int>& lastChangedIndices() const { return m_lastChanged; }
    bool cuboidsDirty() const { return m_frame.cuboids != m_cuboidBaseline; }
    int nextCuboidId() const;
    bool setCuboid(const PointCloudCuboid& cuboid, QString* error = nullptr);
    bool deleteCuboid(int id, QString* error = nullptr);
    bool replaceCuboids(const QVector<PointCloudCuboid>& cuboids,
                        QString* error = nullptr);
    void markCuboidsSaved(const QString& path);
    // Upstream model.py locked_classes / locked_instances: a point edit that
    // changes a point into or out of a locked class or instance is rejected
    // (see assign/operate). The sets survive frame changes.
    QSet<quint16>& lockedClasses() { return m_lockedClasses; }
    QSet<quint32>& lockedInstances() { return m_lockedInstances; }
    // A label is locked with its class or its own (class, instance) pair.
    bool instanceLocked(quint32 label) const;
    bool canUndo() const { return !m_undo.isEmpty(); }
    bool canRedo() const { return !m_redo.isEmpty(); }
    void markSaved();
    bool assign(const QVector<int>& indices,
                quint16 semantic,
                quint16 instance);
    bool operate(const QVector<int>& indices,
                 quint16 semantic,
                 quint16 instance,
                 Operation operation,
                 QString* error = nullptr);
    // Upstream model.py delete_instance / merge_instances: every point of the
    // instance or instances in one edit, so one undo step.
    bool deleteInstance(quint16 semantic,
                        quint16 instance,
                        QString* error = nullptr);
    bool mergeInstances(quint16 semantic,
                        quint16 instance,
                        const QVector<QPair<quint16, quint16>>& sources,
                        QString* error = nullptr);
    bool undo();
    bool redo();

private:
    struct Edit {
        bool cuboids = false;
        QVector<PointCloudCuboid> boxesBefore;
        QVector<PointCloudCuboid> boxesAfter;
        QVector<int> indices;
        QVector<quint32> before;
        QVector<quint32> after;
    };
    void apply(const Edit& edit, bool forward);
    // True when an edit touches a locked class or instance.
    bool touchesLocked(const Edit& edit) const;
    // Upstream: a new edit clears the redo stack and bounds the undo stack.
    void push(Edit edit);
    // Upstream _commit: writes one label to each index, skips the points that
    // already carry it and keeps the edit out of the history when a locked
    // label is on either side of a change.
    bool commit(const QVector<int>& indices, quint32 value, QString* error);
    // Upstream _key: the instance ID is in 1-65535 and the instance exists.
    bool requireInstance(quint16 semantic,
                         quint16 instance,
                         QString* error) const;
    bool commitCuboids(const QVector<PointCloudCuboid>& boxes);
    PointCloudFrame m_frame;
    QVector<quint32> m_baseline;
    QVector<PointCloudCuboid> m_cuboidBaseline;
    QVector<Edit> m_undo;
    QVector<Edit> m_redo;
    bool m_dirty = false;
    quint64 m_revision = 0;
    QVector<int> m_lastChanged;
    QSet<quint16> m_lockedClasses;
    QSet<quint32> m_lockedInstances;
};
