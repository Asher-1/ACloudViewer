// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QDialog>
#include <QFuture>
#include <QJsonArray>
#include <QVector>

#include "VideoSegmentExporter.h"
#include "VideoSidecar.h"
#include "VideoTimelineWidget.h"

class QCheckBox;
class QDragEnterEvent;
class QDragMoveEvent;
class QDropEvent;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QPushButton;
class QScrollBar;
class QSlider;
class QSpinBox;
class QStackedWidget;
class VideoPlaybackWidget;

/**
 * Port of upstream anylabeling
 * video_classifier_dialog.py:VideoClassifierDialog.
 *
 * Layout (top to bottom): preview panel (header, drop zone | player, footer,
 * zoom panel) beside a label/segment/description column; timeline panel with
 * zoom slider and scroll bar underneath.
 */
class VideoAnnotationDialog final : public QDialog {
    Q_OBJECT
public:
    explicit VideoAnnotationDialog(QWidget* parent = nullptr);
    ~VideoAnnotationDialog() override;

    bool openVideo(const QString& path);
    /** Export the selected segment with exact decoded frame boundaries. */
    bool exportSelectedSegmentVideo(const QString& outputPath,
                                    QString* error = nullptr);
    /** Export the selected segment as img_00001.jpg raw frames. */
    bool exportSelectedSegmentFrames(const QString& outputDirectory,
                                     QString* error = nullptr);
    /** Rebuilds the dialog-scoped QSS from the owning workspace palette. */
    void applyTheme();

protected:
    void closeEvent(QCloseEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dragMoveEvent(QDragMoveEvent* event) override;
    void dropEvent(QDropEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct EditSnapshot {
        VideoSidecar data;
        QString selectedId;
    };

    // layout
    QWidget* buildPreviewPanel();
    QWidget* buildRightPanel();
    QWidget* buildTimelinePanel();
    QPushButton* iconButton(const QString& icon,
                            const QString& tip,
                            const QString& colorRole = QString(),
                            int size = 18);
    QColor themeColor(const QString& role) const;
    bool isDark() const;

    // video state
    bool confirmSave();
    bool save();
    void applyLoadedVideo();
    void setTimelineThumbnails(const QVector<QImage>& images);
    void refreshActions();
    void refreshHeader();
    void refreshLabels();
    void refreshSegments();
    void refreshTimeline();
    void refreshHistoryActions();
    void selectSegmentById(const QString& id);
    void selectedRow(int* row) const;
    void seek(qint64 ms);
    void onFrameChanged(int frameIndex);
    bool canSplitAtPlayhead() const;
    int splitTargetRow() const;
    bool hasSegmentOverlap(qint64 startMs,
                           qint64 endMs,
                           const QString& ignoreId = QString()) const;
    VideoSegment makeSegment(const QString& label,
                             qint64 startMs,
                             qint64 endMs) const;
    void markIn();
    void markOut();
    void commitMarkedRange();
    void addSegment(qint64 startMs, qint64 endMs);
    void appendSegment(const VideoSegment& segment, const QString& label);
    void deleteSelectedSegment();
    void splitSelectedSegment();
    void relabelSelectedSegment();
    void setDescriptionForSelected(const QString& text);
    void saveCurrentFrame();
    void exportSelectedSegmentToVideo();
    void openExportDatasetDialog();
    void runAutoSegmentation();
    void generateDescription();
    QString runAiRequest(const QString& videoPath,
                         const QString& prompt,
                         const QString& label,
                         QString* text);
    QString currentAiModelText();
    QJsonArray aiEventArray(const QString& text) const;
    qint64 timeTextToMs(const QString& text) const;
    void setPreviewZoom(int value);
    void stepPreviewZoom(int delta);

    // labels
    QString activeLabel() const;
    void addLabel();
    bool addLabelWithName(const QString& name);
    void renameLabel(int row = -1);
    void changeLabelColor(int row = -1);
    void deleteLabel(int row = -1);
    void openLabelSettings();
    QColor nextAvailableColor() const;
    void ensureUniqueColors();
    QColor labelColor(const QString& label) const;
    int labelRow(const QString& name) const;

    // history
    void pushUndoSnapshot();
    void undoLastEdit();
    void redoLastEdit();
    void restoreSnapshot(const EditSnapshot& snapshot);
    bool exportSelectedSegment(VideoSegmentExportFormat format,
                               const QString& outputPath,
                               QString* error);
    void setDirty();

    VideoClassifierTheme m_theme;
    VideoPlaybackWidget* m_player = nullptr;
    VideoTimelineWidget* m_timeline = nullptr;
    QStackedWidget* m_stack = nullptr;
    QWidget* m_dropZone = nullptr;
    QLabel* m_titleLabel = nullptr;
    QLabel* m_metaLabel = nullptr;
    QLabel* m_currentTimeLabel = nullptr;
    QLabel* m_durationLabel = nullptr;
    QLabel* m_segmentCountLabel = nullptr;
    QLabel* m_statusLabel = nullptr;
    QLabel* m_zoomLabel = nullptr;
    QListWidget* m_labels = nullptr;
    QListWidget* m_segments = nullptr;
    QPlainTextEdit* m_description = nullptr;
    QSlider* m_previewZoom = nullptr;
    QSlider* m_timelineZoom = nullptr;
    QScrollBar* m_timelineScroll = nullptr;
    QWidget* m_zoomPanel = nullptr;
    QPushButton* m_playButton = nullptr;
    QPushButton* m_undoButton = nullptr;
    QPushButton* m_redoButton = nullptr;
    QPushButton* m_splitButton = nullptr;
    QPushButton* m_exportSegmentButton = nullptr;
    QPushButton* m_exportFrameButton = nullptr;
    QPushButton* m_exportDatasetButton = nullptr;
    QPushButton* m_fitButton = nullptr;
    QPushButton* m_aiSegmentButton = nullptr;
    QPushButton* m_aiDescriptionButton = nullptr;
    QPushButton* m_backwardButton = nullptr;
    QPushButton* m_forwardButton = nullptr;
    QPushButton* m_previousFrameButton = nullptr;
    QPushButton* m_nextFrameButton = nullptr;
    QVector<QPushButton*> m_transportButtons;

    VideoSidecar m_data;
    QString m_videoPath;
    qint64 m_currentMs = 0;
    qint64 m_markStart = -1;
    qint64 m_markEnd = -1;
    int m_previewZoomPercent = 100;
    quint64 m_thumbnailRequest = 0;
    QVector<QFuture<QVector<QImage>>> m_thumbnailFutures;
    bool m_updating = false;
    bool m_dirty = false;
    bool m_playing = false;
    bool m_timelineUndoActive = false;
    QString m_descriptionUndoId;
    QVector<EditSnapshot> m_undoStack;
    QVector<EditSnapshot> m_redoStack;
};
