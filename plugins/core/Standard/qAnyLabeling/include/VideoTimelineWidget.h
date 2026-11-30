// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QHash>
#include <QImage>
#include <QVector>
#include <QWidget>

#include "VideoSidecar.h"

/** Color roles ported from upstream anylabeling/views/labeling/utils/theme.py.
 */
struct VideoClassifierTheme {
    QString primary;
    QString primaryHover;
    QString primaryPressed;
    QString background;
    QString backgroundSecondary;
    QString surface;
    QString surfaceHover;
    QString surfacePressed;
    QString border;
    QString borderLight;
    QString text;
    QString textSecondary;
    QString highlight;
    QString error;
    QString scrollbar;
    QString scrollbarHover;
    QString selection;
    QString selectionText;
    QString tooltipBg;
    QString tooltipText;

    static const VideoClassifierTheme& light();
    static const VideoClassifierTheme& dark();
};

/**
 * Port of upstream video_classifier/timeline.py:TimelineWidget.
 *
 * - Right drag on the ruler creates a segment (segmentRequested).
 * - Left click on the ruler seeks; left click on a span selects it.
 * - Drag a span body to move it; drag its handles to resize it.
 * - Zoom + horizontal view window drive viewChanged for the scroll bar.
 */
class VideoTimelineWidget : public QWidget {
    Q_OBJECT
public:
    enum Hit { HitNone = 0, HitBody = 1, HitLeft = 2, HitRight = 3 };

    static constexpr int kRulerHeight = 22;
    static constexpr int kPadX = 12;
    static constexpr int kTrackGap = 8;
    static constexpr int kTrackBottomPad = 4;
    static constexpr int kHandleWidth = 8;
    static constexpr int kMinSegmentMs = 50;
    static constexpr int kWidgetHeight = 84;

    explicit VideoTimelineWidget(QWidget* parent = nullptr);
    ~VideoTimelineWidget() override;

    void setTheme(const VideoClassifierTheme& theme);
    void setDuration(qint64 durationMs);
    qint64 durationMs() const { return m_durationMs; }
    void setPlayhead(qint64 ms);
    qint64 playheadMs() const { return m_playheadMs; }
    void setSegments(const QVector<VideoSegment>& segments,
                     const QHash<QString, QColor>& labelColors);
    void setSelected(const QString& id);
    QString selectedId() const { return m_selectedId; }
    void setCurrentLabelColor(const QColor& color);
    void setSegmentCreationEnabled(bool enabled);
    void setZoomFactor(double factor);
    double zoomFactor() const { return m_zoomFactor; }
    /** Largest zoom at which the visible window is at least one frame. */
    double maxZoomFactor() const;
    void setViewStart(qint64 ms);
    qint64 viewStartMs() const { return m_viewStartMs; }
    qint64 visibleMs() const;
    void setFps(double fps);
    void setThumbnails(const QVector<QImage>& thumbnails);
    int thumbnailCount() const { return m_thumbnails.size(); }

signals:
    void segmentRequested(qint64 startMs, qint64 endMs);
    void segmentCreationBlocked();
    void segmentSelected(const QString& id);
    void segmentDoubleClicked(const QString& id);
    void segmentEdited(const QString& id, qint64 startMs, qint64 endMs);
    void segmentEditFinished();
    void seekRequested(qint64 ms);
    void hoverMs(qint64 ms);
    void viewChanged(qint64 startMs, qint64 visibleMs, qint64 durationMs);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void leaveEvent(QEvent* event) override;
    QSize sizeHint() const override;

private:
    struct Span {
        QString id;
        QString label;
        qint64 startMs = 0;
        qint64 endMs = 0;
        QColor color;
    };
    enum Mode {
        ModeIdle,
        ModeCreate,
        ModeMove,
        ModeResizeLeft,
        ModeResizeRight,
        ModeSeek
    };

    QRect trackRect() const;
    QRect rulerRect() const;
    void visibleRange(qint64* startMs, qint64* endMs) const;
    void emitViewChanged();
    void clampView();
    void centerViewOn(qint64 ms);
    void ensurePlayheadVisible();
    int msToX(qint64 ms) const;
    qint64 xToMs(int x) const;
    qint64 snapMsToFrame(qint64 ms) const;
    qint64 minSegmentMs() const;
    Span* findSpan(const QString& id);
    void adjacentBounds(const QString& id,
                        qint64* prevEnd,
                        qint64* nextStart) const;
    void moveBounds(const QString& id,
                    qint64 length,
                    qint64* lower,
                    qint64* upper) const;
    void clampCreatedRange(qint64* startMs, qint64* endMs) const;
    qint64 createMsForX(int x) const;
    bool hasSegmentBoundaryNear(int x, qint64* boundaryMs) const;
    bool hasSegmentAtMs(qint64 ms) const;
    Hit hitTest(const QPoint& pos, Span** span);
    void updateCursor(const QPoint& pos);
    int thumbnailTileWidth(int height) const;
    int thumbnailIndexForMs(qint64 ms, int count) const;
    QString formatHoverTimecode(qint64 ms) const;

    void drawRuler(QPainter& painter, const QRect& track);
    void drawTimeRuler(QPainter& painter,
                       const QRect& track,
                       const QRect& ruler,
                       qint64 startMs,
                       qint64 endMs);
    void drawFrameRuler(QPainter& painter,
                        const QRect& track,
                        const QRect& ruler,
                        qint64 startMs,
                        qint64 endMs,
                        double fps);
    void drawThumbnailTrack(QPainter& painter, const QRect& rect);
    void drawSpan(QPainter& painter, const Span& span);
    void drawDragPreview(QPainter& painter);
    void drawPlayhead(QPainter& painter);
    void drawHoverGuide(QPainter& painter);
    void drawHoverTimecode(QPainter& painter);

    VideoClassifierTheme m_theme;
    qint64 m_durationMs = 0;
    qint64 m_playheadMs = 0;
    QVector<Span> m_spans;
    QString m_selectedId;
    QColor m_currentLabelColor;
    bool m_segmentCreationEnabled = false;
    double m_zoomFactor = 1.0;
    qint64 m_viewStartMs = 0;
    QVector<QImage> m_thumbnails;
    double m_fps = 0.0;
    bool m_hovering = false;
    qint64 m_hoverMs = 0;
    Mode m_mode = ModeIdle;
    qint64 m_dragStartMs = 0;
    qint64 m_dragCurrentMs = 0;
    qint64 m_dragOffsetMs = 0;
    QString m_activeSpanId;
    qint64 m_activeInitialStart = 0;
    qint64 m_activeInitialEnd = 0;
};
