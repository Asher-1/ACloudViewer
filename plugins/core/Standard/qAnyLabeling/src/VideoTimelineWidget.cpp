// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "VideoTimelineWidget.h"

#include <QApplication>
#include <QFontMetrics>
#include <QMouseEvent>
#include <QPainter>
#include <QPolygon>
#include <algorithm>
#include <cmath>
#include <iterator>

#include "QtCompat.h"

namespace {

constexpr double kMsPerSecond = 1000.0;

const VideoClassifierTheme kLightTheme = {
        "#0071e3", "#0077ED", "#0068D0", "#ffffff", "#F9F9F9",
        "#f5f5f7", "#e5e5e5", "#d5d5d5", "#E5E5E5", "#d2d2d7",
        "#1d1d1f", "#86868b", "#60A5FA", "#FF453A", "#c1c1c1",
        "#a8a8a8", "#0071e3", "#ffffff", "#1d1d1f", "#f5f5f7"};

const VideoClassifierTheme kDarkTheme = {
        "#0A84FF", "#409CFF", "#0071e3", "#1c1c1e", "#2c2c2e",
        "#2c2c2e", "#3a3a3c", "#48484a", "#3a3a3c", "#48484a",
        "#f5f5f7", "#aeaeb2", "#409CFF", "#FF453A", "#48484a",
        "#636366", "#0A84FF", "#ffffff", "#2c2c2e", "#f5f5f7"};

qint64 roundQint64(double value) { return qint64(std::llround(value)); }

/** Upstream utils.ms_to_timecode(ms, with_ms=False). */
QString timecodeWithoutMs(qint64 ms) {
    const qint64 totalSeconds = std::max<qint64>(0, ms) / 1000;
    const qint64 hours = totalSeconds / 3600;
    const qint64 minutes = (totalSeconds / 60) % 60;
    const qint64 seconds = totalSeconds % 60;
    QString text = QStringLiteral("%1:%2")
                           .arg(minutes, 2, 10, QLatin1Char('0'))
                           .arg(seconds, 2, 10, QLatin1Char('0'));
    if (hours > 0)
        text.prepend(QStringLiteral("%1:").arg(hours, 2, 10, QLatin1Char('0')));
    return text;
}

qint64 chooseTimeStep(qint64 visibleMs, int width) {
    const double msPerPx =
            std::max(1.0, double(visibleMs)) / std::max(1, width);
    const double targetMs = 260.0 * msPerPx;
    static const qint64 candidates[] = {
            1000,   2000,   3000,   5000,   10000,  15000,   30000,   60000,
            120000, 180000, 300000, 600000, 900000, 1200000, 1800000, 3600000};
    for (qint64 step : candidates)
        if (step >= targetMs) return step;
    return candidates[std::size(candidates) - 1];
}

int chooseFrameStep(double pxPerFrame) {
    static const int candidates[] = {2, 4, 5, 10, 15, 20, 30, 60, 120, 300};
    for (int frames : candidates)
        if (frames * pxPerFrame >= 96.0) return frames;
    return candidates[std::size(candidates) - 1];
}

qint64 ceilToStep(qint64 value, qint64 step) {
    step = std::max<qint64>(1, step);
    return ((value + step - 1) / step) * step;
}

/**
 * Draws a ruler label centered on x unless it collides with the previous
 * label; returns the right edge of the last drawn label.
 */
int drawRulerLabel(QPainter& painter,
                   const QFontMetrics& fm,
                   const QString& label,
                   int x,
                   const QRect& track,
                   const QRect& ruler,
                   int lastLabelRight) {
    const int textWidth = QTCOMPAT_FONTMETRICS_WIDTH(fm, label);
    const int tx = std::max(track.left(), std::min(track.right() - textWidth,
                                                   x - textWidth / 2));
    if (tx <= lastLabelRight + 14) return lastLabelRight;
    painter.drawText(QPoint(tx, ruler.top() + fm.ascent()), label);
    return tx + textWidth;
}

QColor alpha(const QString& name, int alphaValue) {
    QColor color(name);
    color.setAlpha(alphaValue);
    return color;
}

}  // namespace

const VideoClassifierTheme& VideoClassifierTheme::light() {
    return kLightTheme;
}

const VideoClassifierTheme& VideoClassifierTheme::dark() { return kDarkTheme; }

VideoTimelineWidget::VideoTimelineWidget(QWidget* parent) : QWidget(parent) {
    setObjectName(QStringLiteral("XvaTimeline"));
    setMouseTracking(true);
    setFixedHeight(kWidgetHeight);
    setFocusPolicy(Qt::StrongFocus);
    setAttribute(Qt::WA_Hover, true);
    setTheme(QApplication::palette().color(QPalette::Window).lightness() < 128
                     ? VideoClassifierTheme::dark()
                     : VideoClassifierTheme::light());
}

VideoTimelineWidget::~VideoTimelineWidget() = default;

void VideoTimelineWidget::setTheme(const VideoClassifierTheme& theme) {
    m_theme = theme;
    update();
}

// ---- public api -------------------------------------------------------------

void VideoTimelineWidget::setDuration(qint64 durationMs) {
    m_durationMs = std::max<qint64>(0, durationMs);
    m_playheadMs = std::min(m_playheadMs, m_durationMs);
    clampView();
    update();
    emitViewChanged();
}

void VideoTimelineWidget::setPlayhead(qint64 ms) {
    const qint64 oldViewStart = m_viewStartMs;
    m_playheadMs = std::max<qint64>(
            0, std::min<qint64>(ms, m_durationMs ? m_durationMs : qint64(ms)));
    ensurePlayheadVisible();
    update();
    if (m_viewStartMs != oldViewStart) emitViewChanged();
}

void VideoTimelineWidget::setSegments(
        const QVector<VideoSegment>& segments,
        const QHash<QString, QColor>& labelColors) {
    m_spans.clear();
    m_spans.reserve(segments.size());
    for (const VideoSegment& segment : segments) {
        Span span;
        span.id = segment.id;
        span.label = segment.label;
        span.startMs = segment.startMs;
        span.endMs = segment.endMs;
        span.color = labelColors.value(segment.label, QColor("#118AB2"));
        m_spans.append(span);
    }
    bool selectedStillPresent = false;
    for (const Span& span : m_spans)
        if (!m_selectedId.isEmpty() && span.id == m_selectedId)
            selectedStillPresent = true;
    if (!selectedStillPresent) m_selectedId.clear();
    update();
}

void VideoTimelineWidget::setSelected(const QString& id) {
    m_selectedId = id;
    update();
}

void VideoTimelineWidget::setCurrentLabelColor(const QColor& color) {
    m_currentLabelColor = color;
    update();
}

void VideoTimelineWidget::setSegmentCreationEnabled(bool enabled) {
    m_segmentCreationEnabled = enabled;
}

void VideoTimelineWidget::setZoomFactor(double factor) {
    m_zoomFactor = std::max(1.0, factor);
    centerViewOn(m_playheadMs);
    update();
    emitViewChanged();
}

double VideoTimelineWidget::maxZoomFactor() const {
    if (m_durationMs <= 0) return 1.0;
    const qint64 windowMs =
            m_fps > 0 ? std::min<qint64>(1000, qint64(36000 / m_fps)) : 1000;
    return std::max(
            1.0, double(m_durationMs) / double(std::max<qint64>(1, windowMs)));
}

void VideoTimelineWidget::setViewStart(qint64 ms) {
    const qint64 visible = visibleMs();
    const qint64 maxStart = std::max<qint64>(0, m_durationMs - visible);
    m_viewStartMs = std::max<qint64>(0, std::min<qint64>(ms, maxStart));
    update();
    emitViewChanged();
}

qint64 VideoTimelineWidget::visibleMs() const {
    if (m_durationMs <= 0) return 0;
    const qint64 visible =
            std::max<qint64>(1, qint64(double(m_durationMs) / m_zoomFactor));
    return std::min(visible, m_durationMs);
}

void VideoTimelineWidget::setFps(double fps) {
    m_fps = fps > 0 ? fps : 0.0;
    update();
}

void VideoTimelineWidget::setThumbnails(const QVector<QImage>& thumbnails) {
    m_thumbnails.clear();
    for (const QImage& image : thumbnails)
        if (!image.isNull()) m_thumbnails.append(image.copy());
    update();
}

QSize VideoTimelineWidget::sizeHint() const {
    return QSize(800, kWidgetHeight);
}

// ---- geometry ---------------------------------------------------------------

QRect VideoTimelineWidget::trackRect() const {
    const QRect r = rect();
    const int top = r.top() + kRulerHeight + kTrackGap;
    const int height = std::max(
            0, r.height() - kRulerHeight - kTrackGap - kTrackBottomPad);
    return QRect(r.left() + kPadX, top, std::max(0, r.width() - kPadX * 2),
                 height);
}

QRect VideoTimelineWidget::rulerRect() const {
    const QRect track = trackRect();
    return QRect(track.left(), 0, track.width(), kRulerHeight);
}

void VideoTimelineWidget::visibleRange(qint64* startMs, qint64* endMs) const {
    if (m_durationMs <= 0) {
        *startMs = 0;
        *endMs = 0;
        return;
    }
    const qint64 visible = visibleMs();
    *startMs = std::max<qint64>(
            0, std::min<qint64>(m_viewStartMs, m_durationMs - visible));
    *endMs = *startMs + visible;
}

void VideoTimelineWidget::emitViewChanged() {
    emit viewChanged(m_viewStartMs, visibleMs(), m_durationMs);
}

void VideoTimelineWidget::clampView() {
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    m_viewStartMs = startMs;
}

void VideoTimelineWidget::centerViewOn(qint64 ms) {
    if (m_durationMs <= 0) {
        m_viewStartMs = 0;
        return;
    }
    const qint64 visible = visibleMs();
    m_viewStartMs = std::max<qint64>(
            0, std::min<qint64>(m_durationMs - visible, ms - visible / 2));
}

void VideoTimelineWidget::ensurePlayheadVisible() {
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    if (m_playheadMs < startMs) {
        m_viewStartMs = m_playheadMs;
    } else if (m_playheadMs > endMs) {
        const qint64 visible = std::max<qint64>(1, endMs - startMs);
        m_viewStartMs = std::min(std::max<qint64>(0, m_durationMs - visible),
                                 m_playheadMs - visible);
    }
}

int VideoTimelineWidget::msToX(qint64 ms) const {
    const QRect track = trackRect();
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    const qint64 visible = endMs - startMs;
    if (m_durationMs <= 0 || visible <= 0 || track.width() <= 0)
        return track.left();
    const double frac = std::max(
            0.0, std::min(1.0, double(ms - startMs) / double(visible)));
    return int(track.left() + frac * track.width());
}

qint64 VideoTimelineWidget::xToMs(int x) const {
    const QRect track = trackRect();
    if (track.width() <= 0) return 0;
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    double frac = double(x - track.left()) / track.width();
    frac = std::max(0.0, std::min(1.0, frac));
    return snapMsToFrame(roundQint64(startMs + frac * double(endMs - startMs)));
}

qint64 VideoTimelineWidget::snapMsToFrame(qint64 ms) const {
    if (m_fps <= 0)
        return std::max<qint64>(
                0, std::min<qint64>(ms, m_durationMs ? m_durationMs : ms));
    const double frameMs = kMsPerSecond / m_fps;
    const qint64 snapped =
            roundQint64(roundQint64(double(ms) / frameMs) * frameMs);
    return std::max<qint64>(
            0,
            std::min<qint64>(snapped, m_durationMs ? m_durationMs : snapped));
}

qint64 VideoTimelineWidget::minSegmentMs() const {
    if (m_fps <= 0) return kMinSegmentMs;
    return std::max<qint64>(1, roundQint64(kMsPerSecond / m_fps));
}

VideoTimelineWidget::Span* VideoTimelineWidget::findSpan(const QString& id) {
    for (Span& span : m_spans)
        if (span.id == id) return &span;
    return nullptr;
}

void VideoTimelineWidget::adjacentBounds(const QString& id,
                                         qint64* prevEnd,
                                         qint64* nextStart) const {
    const Span* current = nullptr;
    for (const Span& span : m_spans)
        if (span.id == id) current = &span;
    if (!current) {
        *prevEnd = 0;
        *nextStart = m_durationMs;
        return;
    }
    qint64 lower = 0;
    qint64 upper = m_durationMs;
    for (const Span& other : m_spans) {
        if (other.id == id) continue;
        if (other.endMs <= current->startMs)
            lower = std::max(lower, other.endMs);
        if (other.startMs >= current->endMs)
            upper = std::min(upper, other.startMs);
    }
    *prevEnd = lower;
    *nextStart = upper;
}

void VideoTimelineWidget::moveBounds(const QString& id,
                                     qint64 length,
                                     qint64* lower,
                                     qint64* upper) const {
    qint64 lo = 0;
    qint64 hi = m_durationMs;
    for (const Span& other : m_spans) {
        if (other.id == id) continue;
        if (other.endMs <= m_activeInitialStart) lo = std::max(lo, other.endMs);
        if (other.startMs >= m_activeInitialEnd)
            hi = std::min(hi, other.startMs);
    }
    *lower = lo;
    *upper = std::max(lo, hi - length);
}

void VideoTimelineWidget::clampCreatedRange(qint64* startMs,
                                            qint64* endMs) const {
    if (*endMs <= *startMs) return;
    const qint64 anchor = m_dragStartMs;
    if (hasSegmentAtMs(anchor)) {
        *startMs = anchor;
        *endMs = anchor;
        return;
    }
    if (m_dragCurrentMs >= m_dragStartMs) {
        qint64 limit = m_durationMs;
        for (const Span& span : m_spans)
            if (span.startMs >= anchor) limit = std::min(limit, span.startMs);
        *endMs = std::min(*endMs, limit);
        return;
    }
    qint64 limit = 0;
    for (const Span& span : m_spans)
        if (span.endMs <= anchor) limit = std::max(limit, span.endMs);
    *startMs = std::max(*startMs, limit);
}

qint64 VideoTimelineWidget::createMsForX(int x) const {
    const qint64 ms = xToMs(x);
    qint64 boundaryMs = 0;
    if (hasSegmentBoundaryNear(x, &boundaryMs)) return boundaryMs;
    return ms;
}

bool VideoTimelineWidget::hasSegmentBoundaryNear(int x,
                                                 qint64* boundaryMs) const {
    const int tolerance = std::max(4, kHandleWidth);
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    bool found = false;
    int closestDistance = tolerance + 1;
    for (const Span& span : m_spans) {
        for (qint64 ms : {span.startMs, span.endMs}) {
            if (ms < startMs || ms > endMs) continue;
            const int distance = std::abs(x - msToX(ms));
            if (distance < closestDistance) {
                *boundaryMs = ms;
                closestDistance = distance;
                found = true;
            }
        }
    }
    return found && closestDistance <= tolerance;
}

bool VideoTimelineWidget::hasSegmentAtMs(qint64 ms) const {
    for (const Span& span : m_spans)
        if (span.startMs < ms && ms < span.endMs) return true;
    return false;
}

VideoTimelineWidget::Hit VideoTimelineWidget::hitTest(const QPoint& pos,
                                                      Span** span) {
    *span = nullptr;
    const QRect track = trackRect();
    if (!track.contains(pos)) return HitNone;
    const int x = pos.x();
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    for (int i = m_spans.size() - 1; i >= 0; --i) {
        Span& candidate = m_spans[i];
        if (candidate.endMs < startMs || candidate.startMs > endMs) continue;
        const int x1 = msToX(candidate.startMs);
        const int x2 = msToX(candidate.endMs);
        if (candidate.id == m_selectedId) {
            if (std::abs(x - x1) <= kHandleWidth / 2 + 1) {
                *span = &candidate;
                return HitLeft;
            }
            if (std::abs(x - x2) <= kHandleWidth / 2 + 1) {
                *span = &candidate;
                return HitRight;
            }
        }
        if (x1 <= x && x <= x2) {
            *span = &candidate;
            return HitBody;
        }
    }
    return HitNone;
}

void VideoTimelineWidget::updateCursor(const QPoint& pos) {
    Span* span = nullptr;
    const Hit hit = hitTest(pos, &span);
    if (hit == HitLeft || hit == HitRight)
        setCursor(Qt::SplitHCursor);
    else if (hit == HitBody)
        setCursor(Qt::SizeAllCursor);
    else if (m_segmentCreationEnabled && rulerRect().contains(pos))
        setCursor(Qt::CrossCursor);
    else
        setCursor(Qt::ArrowCursor);
}

int VideoTimelineWidget::thumbnailTileWidth(int height) const {
    if (m_thumbnails.isEmpty()) return 24;
    const QImage& image = m_thumbnails.first();
    const double ratio = double(image.width()) / std::max(1, image.height());
    return int(std::max<qint64>(24, roundQint64(std::max(1, height) * ratio)));
}

int VideoTimelineWidget::thumbnailIndexForMs(qint64 ms, int count) const {
    if (m_durationMs <= 0 || count <= 1) return 0;
    const double frac =
            std::max(0.0, std::min(1.0, double(ms) / double(m_durationMs)));
    return int(
            std::min<qint64>(count - 1, roundQint64(frac * double(count - 1))));
}

QString VideoTimelineWidget::formatHoverTimecode(qint64 ms) const {
    qint64 totalSeconds = 0;
    int frame = 0;
    if (m_fps > 0) {
        const int fpsInt = std::max(1, int(std::lround(m_fps)));
        const qint64 totalFrames =
                roundQint64(double(ms) / kMsPerSecond * m_fps);
        totalSeconds = totalFrames / fpsInt;
        frame = int(totalFrames % fpsInt);
    } else {
        totalSeconds = ms / 1000;
    }
    return QStringLiteral("%1:%2:%3:%4")
            .arg(totalSeconds / 3600, 2, 10, QLatin1Char('0'))
            .arg((totalSeconds / 60) % 60, 2, 10, QLatin1Char('0'))
            .arg(totalSeconds % 60, 2, 10, QLatin1Char('0'))
            .arg(frame, 2, 10, QLatin1Char('0'));
}

// ---- painting ---------------------------------------------------------------

void VideoTimelineWidget::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.fillRect(rect(), QColor(m_theme.backgroundSecondary));

    const QRect track = trackRect();
    painter.fillRect(track, QColor(m_theme.surface));
    drawThumbnailTrack(painter, track);
    drawRuler(painter, track);
    for (const Span& span : m_spans) drawSpan(painter, span);
    if (m_mode == ModeCreate) drawDragPreview(painter);
    drawPlayhead(painter);
    drawHoverGuide(painter);
    drawHoverTimecode(painter);
}

void VideoTimelineWidget::drawRuler(QPainter& painter, const QRect& track) {
    const QRect ruler = rulerRect();
    painter.fillRect(ruler, QColor(m_theme.background));
    if (m_durationMs <= 0 || track.width() <= 0) return;
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    if (m_fps > 0) {
        const double frameMs = kMsPerSecond / m_fps;
        if (track.width() / double(endMs - startMs) * frameMs >= 10.0) {
            drawFrameRuler(painter, track, ruler, startMs, endMs, m_fps);
            return;
        }
    }
    drawTimeRuler(painter, track, ruler, startMs, endMs);
}

void VideoTimelineWidget::drawTimeRuler(QPainter& painter,
                                        const QRect& track,
                                        const QRect& ruler,
                                        qint64 startMs,
                                        qint64 endMs) {
    const qint64 majorStep = chooseTimeStep(endMs - startMs, track.width());
    const qint64 minorStep = std::max<qint64>(1, majorStep / 10);
    const QFontMetrics fm(painter.font());
    const QColor guide = alpha(m_theme.borderLight, 70);
    qint64 tick = ceilToStep(startMs, minorStep);
    int lastLabelRight = track.left() - 999;
    while (tick <= endMs) {
        const int x = msToX(tick);
        if (tick % majorStep == 0) {
            painter.setPen(QColor(m_theme.borderLight));
            painter.drawLine(x, ruler.top(), x, ruler.bottom());
            painter.setPen(guide);
            painter.drawLine(x, ruler.bottom() + 1, x, track.bottom());
            painter.setPen(QColor(m_theme.textSecondary));
            lastLabelRight =
                    drawRulerLabel(painter, fm, timecodeWithoutMs(tick), x,
                                   track, ruler, lastLabelRight);
        } else {
            painter.setPen(QColor(m_theme.borderLight));
            painter.drawLine(x, ruler.bottom() - 7, x, ruler.bottom());
        }
        tick += minorStep;
    }
}

void VideoTimelineWidget::drawFrameRuler(QPainter& painter,
                                         const QRect& track,
                                         const QRect& ruler,
                                         qint64 startMs,
                                         qint64 endMs,
                                         double fps) {
    const double frameMs = kMsPerSecond / fps;
    const double pxPerFrame = track.width() /
                              double(std::max<qint64>(1, endMs - startMs)) *
                              frameMs;
    const int majorFrames = chooseFrameStep(pxPerFrame);
    const int minorFrames = std::max(1, majorFrames / 4);
    const int fpsInt = std::max(1, int(std::lround(fps)));
    const QFontMetrics fm(painter.font());
    const QColor guide = alpha(m_theme.borderLight, 70);
    qint64 startFrame = qint64(startMs / frameMs);
    if (startFrame * frameMs < startMs) startFrame += 1;
    startFrame = ceilToStep(startFrame, minorFrames);
    const qint64 endFrame = qint64(endMs / frameMs) + 1;
    int lastLabelRight = track.left() - 999;
    for (qint64 frame = startFrame; frame <= endFrame; frame += minorFrames) {
        const qint64 ms = roundQint64(frame * frameMs);
        const int x = msToX(ms);
        if (frame % majorFrames == 0) {
            painter.setPen(QColor(m_theme.borderLight));
            painter.drawLine(x, ruler.top(), x, ruler.bottom());
            painter.setPen(guide);
            painter.drawLine(x, ruler.bottom() + 1, x, track.bottom());
            painter.setPen(QColor(m_theme.textSecondary));
            const QString label =
                    frame % fpsInt == 0
                            ? timecodeWithoutMs(roundQint64(double(frame) /
                                                            fps * kMsPerSecond))
                            : QStringLiteral("%1f").arg(frame % fpsInt);
            lastLabelRight = drawRulerLabel(painter, fm, label, x, track, ruler,
                                            lastLabelRight);
        } else {
            painter.setPen(QColor(m_theme.borderLight));
            painter.drawLine(x, ruler.bottom() - 7, x, ruler.bottom());
        }
    }
}

void VideoTimelineWidget::drawThumbnailTrack(QPainter& painter,
                                             const QRect& rect) {
    painter.save();
    painter.setClipRect(rect);
    painter.fillRect(rect, QColor(m_theme.surface));
    if (!m_thumbnails.isEmpty()) {
        const int count = m_thumbnails.size();
        const int tileWidth = thumbnailTileWidth(rect.height());
        for (int x = rect.left(); x <= rect.right(); x += tileWidth) {
            const int index =
                    thumbnailIndexForMs(xToMs(x + tileWidth / 2), count);
            const QImage& image = m_thumbnails[index];
            const QRect target(x, rect.top(), tileWidth + 1, rect.height());
            // Aspect-fill the tile so the strip mirrors the source framing.
            const int iw = std::max(1, image.width());
            const int ih = std::max(1, image.height());
            const double targetRatio =
                    double(target.width()) / std::max(1, target.height());
            QRect source;
            if (double(iw) / ih > targetRatio) {
                const int sw = int(std::lround(ih * targetRatio));
                source = QRect(std::max(0, (iw - sw) / 2), 0, std::max(1, sw),
                               ih);
            } else {
                const int sh = int(std::lround(double(iw) / targetRatio));
                source = QRect(0, std::max(0, (ih - sh) / 2), iw,
                               std::max(1, sh));
            }
            painter.drawImage(target, image, source);
        }
    } else {
        const QColor stripe(m_theme.backgroundSecondary);
        for (int index = 0; index < 16; ++index) {
            if (index % 2 != 0) continue;
            const int x = rect.left() + int(rect.width() * index / 16);
            painter.fillRect(QRect(x, rect.top(), int(rect.width() / 16) + 1,
                                   rect.height()),
                             stripe);
        }
    }
    painter.fillRect(rect, alpha(m_theme.background, 120));
    painter.restore();
}

void VideoTimelineWidget::drawSpan(QPainter& painter, const Span& span) {
    const QRect track = trackRect();
    qint64 startMs = 0;
    qint64 endMs = 0;
    visibleRange(&startMs, &endMs);
    if (span.endMs < startMs || span.startMs > endMs) return;
    const int x1 = msToX(span.startMs);
    int x2 = msToX(span.endMs);
    if (x2 - x1 < 1) x2 = x1 + 1;
    const QRect body(x1, track.top(), x2 - x1, track.height());
    const bool selected = span.id == m_selectedId;
    QColor fill = span.color;
    fill.setAlpha(selected ? 170 : 125);
    painter.setPen(Qt::NoPen);
    painter.setBrush(fill);
    painter.drawRoundedRect(body, 5, 5);
    QColor border = selected ? QColor(m_theme.primary) : span.color.darker(130);
    painter.setPen(QPen(border, selected ? 2.0 : 1.5));
    painter.setBrush(Qt::NoBrush);
    painter.drawRoundedRect(body, 5, 5);
}

void VideoTimelineWidget::drawDragPreview(QPainter& painter) {
    qint64 startMs = std::min(m_dragStartMs, m_dragCurrentMs);
    qint64 endMs = std::max(m_dragStartMs, m_dragCurrentMs);
    clampCreatedRange(&startMs, &endMs);
    if (endMs - startMs < 1) return;
    const QRect track = trackRect();
    const QRect body(msToX(startMs), track.top(), msToX(endMs) - msToX(startMs),
                     track.height());
    const QColor color = m_currentLabelColor.isValid() ? m_currentLabelColor
                                                       : QColor("#A0A0A0");
    QColor fill = color;
    fill.setAlpha(90);
    painter.setBrush(fill);
    painter.setPen(Qt::NoPen);
    painter.drawRoundedRect(body, 5, 5);
    painter.setPen(QPen(color.darker(150), 1.5, Qt::DashLine));
    painter.setBrush(Qt::NoBrush);
    painter.drawRoundedRect(body, 5, 5);
}

void VideoTimelineWidget::drawPlayhead(QPainter& painter) {
    const QRect track = trackRect();
    const int x = msToX(m_playheadMs);
    painter.setPen(QPen(QColor(m_theme.error), 2));
    painter.drawLine(x, 0, x, track.bottom());
    painter.setBrush(QColor(m_theme.error));
    painter.setPen(Qt::NoPen);
    painter.drawPolygon(
            QPolygon({QPoint(x, kRulerHeight), QPoint(x - 5, kRulerHeight - 7),
                      QPoint(x + 5, kRulerHeight - 7)}));
}

void VideoTimelineWidget::drawHoverGuide(QPainter& painter) {
    if (!m_hovering || m_durationMs <= 0) return;
    painter.save();
    painter.setPen(QPen(alpha(m_theme.primary, 180), 1, Qt::DashLine));
    const int x = msToX(m_hoverMs);
    painter.drawLine(x, kRulerHeight, x, trackRect().bottom());
    painter.restore();
}

void VideoTimelineWidget::drawHoverTimecode(QPainter& painter) {
    const QRect ruler = rulerRect();
    if (!m_hovering || m_durationMs <= 0 || !ruler.isValid()) return;
    const QString label = formatHoverTimecode(m_hoverMs);
    const QFontMetrics fm(painter.font());
    constexpr int padX = 6;
    constexpr int padY = 2;
    const int width = QTCOMPAT_FONTMETRICS_WIDTH(fm, label) + padX * 2;
    const int height = fm.height() + padY * 2;
    const int lineX = msToX(m_hoverMs);
    int x = lineX + 8;
    if (x + width > ruler.right() + 1) x = lineX - width - 8;
    const int y = ruler.top() + std::max(1, (ruler.height() - height) / 2);
    x = std::max(ruler.left(), std::min(ruler.right() - width + 1, x));
    const QRect bubble(x, y, width, height);
    painter.setPen(Qt::NoPen);
    painter.setBrush(alpha(m_theme.tooltipBg, 230));
    painter.drawRoundedRect(bubble, 4, 4);
    painter.setPen(QColor(m_theme.tooltipText));
    painter.drawText(bubble, Qt::AlignCenter, label);
}

// ---- events -----------------------------------------------------------------

void VideoTimelineWidget::mousePressEvent(QMouseEvent* event) {
    const QPoint pos = qtCompatMouseEventPosInt(event);
    const QRect track = trackRect();
    if (event->button() == Qt::RightButton) {
        if (m_durationMs > 0 && rulerRect().contains(pos)) {
            if (!m_segmentCreationEnabled) {
                emit segmentCreationBlocked();
                return;
            }
            const qint64 ms = createMsForX(pos.x());
            if (hasSegmentAtMs(ms)) return;
            m_mode = ModeCreate;
            m_dragStartMs = ms;
            m_dragCurrentMs = ms;
            setSelected(QString());
            emit segmentSelected(QString());
        }
        return;
    }
    if (event->button() != Qt::LeftButton) return;

    if (pos.y() < kRulerHeight && track.left() <= pos.x() &&
        pos.x() <= track.right()) {
        m_mode = ModeSeek;
        emit seekRequested(xToMs(pos.x()));
        return;
    }

    Span* span = nullptr;
    const Hit hit = hitTest(pos, &span);
    if (hit == HitNone || !span) {
        setSelected(QString());
        emit segmentSelected(QString());
        return;
    }
    m_activeSpanId = span->id;
    m_activeInitialStart = span->startMs;
    m_activeInitialEnd = span->endMs;
    setSelected(span->id);
    emit segmentSelected(span->id);
    if (hit == HitLeft) {
        m_mode = ModeResizeLeft;
    } else if (hit == HitRight) {
        m_mode = ModeResizeRight;
    } else {
        m_mode = ModeMove;
        m_dragOffsetMs = xToMs(pos.x()) - span->startMs;
    }
}

void VideoTimelineWidget::mouseDoubleClickEvent(QMouseEvent* event) {
    if (event->button() != Qt::LeftButton) return;
    Span* span = nullptr;
    if (hitTest(qtCompatMouseEventPosInt(event), &span) != HitNone && span)
        emit segmentDoubleClicked(span->id);
}

void VideoTimelineWidget::mouseMoveEvent(QMouseEvent* event) {
    const QPoint pos = qtCompatMouseEventPosInt(event);
    const qint64 ms = xToMs(pos.x());
    if (trackRect().united(rulerRect()).contains(pos)) {
        m_hovering = true;
        m_hoverMs = createMsForX(pos.x());
    } else {
        m_hovering = false;
    }
    emit hoverMs(ms);
    update();

    if (m_mode == ModeIdle) {
        updateCursor(pos);
        return;
    }
    if (m_mode == ModeSeek) {
        emit seekRequested(ms);
        return;
    }
    if (m_mode == ModeCreate) {
        m_dragCurrentMs = createMsForX(pos.x());
        update();
        return;
    }

    Span* span = findSpan(m_activeSpanId);
    if (!span) return;
    if (m_mode == ModeMove) {
        const qint64 length = m_activeInitialEnd - m_activeInitialStart;
        qint64 lower = 0;
        qint64 upper = 0;
        moveBounds(span->id, length, &lower, &upper);
        qint64 newStart = snapMsToFrame(ms - m_dragOffsetMs);
        newStart = std::max(lower, std::min(upper, newStart));
        span->startMs = newStart;
        span->endMs = newStart + length;
        emit segmentEdited(span->id, span->startMs, span->endMs);
        update();
    } else if (m_mode == ModeResizeLeft) {
        qint64 prevEnd = 0;
        qint64 nextStart = 0;
        adjacentBounds(span->id, &prevEnd, &nextStart);
        span->startMs =
                std::max(prevEnd, std::min(span->endMs - minSegmentMs(), ms));
        emit segmentEdited(span->id, span->startMs, span->endMs);
        update();
    } else if (m_mode == ModeResizeRight) {
        qint64 prevEnd = 0;
        qint64 nextStart = 0;
        adjacentBounds(span->id, &prevEnd, &nextStart);
        span->endMs = std::min(nextStart,
                               std::max(span->startMs + minSegmentMs(), ms));
        emit segmentEdited(span->id, span->startMs, span->endMs);
        update();
    }
}

void VideoTimelineWidget::mouseReleaseEvent(QMouseEvent* event) {
    const QPoint pos = qtCompatMouseEventPosInt(event);
    if (m_mode == ModeCreate) {
        if (event->button() != Qt::RightButton) return;
        qint64 startMs = std::min(m_dragStartMs, m_dragCurrentMs);
        qint64 endMs = std::max(m_dragStartMs, m_dragCurrentMs);
        m_mode = ModeIdle;
        update();
        clampCreatedRange(&startMs, &endMs);
        if (endMs - startMs >= minSegmentMs())
            emit segmentRequested(startMs, endMs);
        updateCursor(pos);
        return;
    }
    if (event->button() != Qt::LeftButton) return;
    const bool wasEditing = m_mode == ModeMove || m_mode == ModeResizeLeft ||
                            m_mode == ModeResizeRight;
    m_mode = ModeIdle;
    m_activeSpanId.clear();
    if (wasEditing) emit segmentEditFinished();
    updateCursor(pos);
}

void VideoTimelineWidget::leaveEvent(QEvent* event) {
    m_hovering = false;
    update();
    setCursor(Qt::ArrowCursor);
    QWidget::leaveEvent(event);
}
