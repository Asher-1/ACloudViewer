// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "AnnotationNavigator.h"

#include <QHBoxLayout>
#include <QIntValidator>
#include <QLabel>
#include <QLineEdit>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QSlider>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <algorithm>

#include "QtCompat.h"

namespace {
// Source NavigatorDialog zoom row height (zoom_input_container 24px).
constexpr int kZoomRowHeight = 24;
constexpr int kZoomMinimum = 10;
constexpr int kZoomMaximum = 1000;
}  // namespace

AnnotationNavigator::AnnotationNavigator(QWidget* parent) : QWidget(parent) {
    setMinimumSize(180, 180);
    setMouseTracking(true);
    setWindowTitle(tr("Navigator"));

    // Source NavigatorDialog zoom_layout: [input "%"] "-" slider "+".
    auto* zoomRow = new QWidget(this);
    zoomRow->setFixedHeight(kZoomRowHeight);
    auto* zoomLayout = new QHBoxLayout(zoomRow);
    zoomLayout->setContentsMargins(4, 0, 4, 0);
    zoomLayout->setSpacing(4);
    m_zoomInput = new QLineEdit(QStringLiteral("100"), zoomRow);
    m_zoomInput->setObjectName(QStringLiteral("AnnotationNavigatorZoomInput"));
    m_zoomInput->setFixedWidth(35);
    m_zoomInput->setAlignment(Qt::AlignCenter);
    m_zoomInput->setValidator(new QIntValidator(kZoomMinimum, kZoomMaximum,
                                               m_zoomInput));
    auto* percentLabel = new QLabel(QStringLiteral("%"), zoomRow);
    auto* zoomOutIcon = new QLabel(QStringLiteral("\xE2\x88\x92"), zoomRow);
    zoomOutIcon->setFixedSize(16, 16);
    zoomOutIcon->setAlignment(Qt::AlignCenter);
    m_zoomSlider = new QSlider(Qt::Horizontal, zoomRow);
    m_zoomSlider->setObjectName(QStringLiteral("AnnotationNavigatorZoomSlider"));
    m_zoomSlider->setRange(kZoomMinimum, kZoomMaximum);
    m_zoomSlider->setValue(100);
    auto* zoomInIcon = new QLabel(QStringLiteral("+"), zoomRow);
    zoomInIcon->setFixedSize(16, 16);
    zoomInIcon->setAlignment(Qt::AlignCenter);

    zoomLayout->addWidget(m_zoomInput);
    zoomLayout->addWidget(percentLabel);
    zoomLayout->addWidget(zoomOutIcon);
    zoomLayout->addWidget(m_zoomSlider, 1);
    zoomLayout->addWidget(zoomInIcon);

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    layout->addWidget(zoomRow);
    layout->addStretch(1);

    // Source on_slider_changed.
    connect(m_zoomSlider, &QSlider::valueChanged, this, [this](int value) {
        m_currentZoom = value;
        m_zoomInput->setText(QString::number(value));
        emit zoomChanged(value);
    });
    // Source on_zoom_input_changed (returnPressed / editingFinished).
    const auto applyInput = [this]() {
        bool ok = false;
        const int value = m_zoomInput->text().toInt(&ok);
        if (!ok) {
            m_zoomInput->setText(QString::number(m_currentZoom));
            return;
        }
        applyZoom(value, nullptr);
        emit zoomChanged(m_currentZoom);
    };
    connect(m_zoomInput, &QLineEdit::returnPressed, this, applyInput);
    connect(m_zoomInput, &QLineEdit::editingFinished, this, applyInput);
}

void AnnotationNavigator::setImage(const QImage& image) {
    m_image = image;
    update();
}

void AnnotationNavigator::setShapes(const QVector<AnnotationShape>& shapes) {
    m_shapes = shapes;
    update();
}

void AnnotationNavigator::setViewport(const QRectF& viewport) {
    m_viewport = viewport;
    update();
}

void AnnotationNavigator::setZoomValue(int value) {
    value = std::clamp(value, kZoomMinimum, kZoomMaximum);
    m_currentZoom = value;
    const QSignalBlocker slider(m_zoomSlider);
    const QSignalBlocker input(m_zoomInput);
    m_zoomSlider->setValue(value);
    m_zoomInput->setText(QString::number(value));
}

QRectF AnnotationNavigator::areaRect() const {
    return QRectF(0, kZoomRowHeight, width(), height() - kZoomRowHeight);
}

QRectF AnnotationNavigator::imageRect() const {
    if (m_image.isNull()) return QRectF();
    const QRectF area = areaRect();
    const double sx =
            std::max(1.0, area.width() - 20) / double(m_image.width());
    const double sy =
            std::max(1.0, area.height() - 20) / double(m_image.height());
    const double scale = std::min(sx, sy);
    const QSizeF size(m_image.width() * scale, m_image.height() * scale);
    return QRectF(area.left() + (area.width() - size.width()) / 2.0,
                  area.top() + (area.height() - size.height()) / 2.0,
                  size.width(), size.height());
}

QPointF AnnotationNavigator::imageToWidget(const QPointF& point) const {
    const QRectF target = imageRect();
    return target.topLeft() +
           QPointF(point.x() * target.width() / m_image.width(),
                   point.y() * target.height() / m_image.height());
}

void AnnotationNavigator::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.fillRect(rect(), QColor(38, 42, 48));
    if (m_image.isNull()) return;
    const QRectF target = imageRect();
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    painter.drawImage(target, m_image);

    painter.setRenderHint(QPainter::Antialiasing);
    const double sx = target.width() / m_image.width();
    const double sy = target.height() / m_image.height();
    for (const AnnotationShape& shape : m_shapes) {
        if (!shape.visible || shape.points.isEmpty()) continue;
        QPainterPath path;
        path.moveTo(imageToWidget(shape.points.first()));
        for (int i = 1; i < shape.points.size(); ++i)
            path.lineTo(imageToWidget(shape.points[i]));
        if (shape.type == QStringLiteral("rectangle") ||
            shape.type == QStringLiteral("polygon") ||
            shape.type == QStringLiteral("quadrilateral") ||
            shape.type == QStringLiteral("rotation") ||
            shape.type == QStringLiteral("cuboid"))
            path.closeSubpath();
        QPen pen(QColor(80, 255, 120, 210),
                 std::max(1.0, 1.5 * std::min(sx, sy)));
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(path);
    }

    QRectF viewport = m_viewport;
    if (viewport.isEmpty())
        viewport = QRectF(0, 0, m_image.width(), m_image.height());
    QRectF viewportWidget(
            imageToWidget(viewport.topLeft()),
            QSizeF(viewport.width() * sx, viewport.height() * sy));
    painter.setPen(QPen(QColor(255, 70, 70), 2.0));
    painter.setBrush(Qt::NoBrush);
    painter.drawRect(viewportWidget.intersected(target));
}

void AnnotationNavigator::navigateAt(const QPointF& position) {
    // Source _emit_navigation_signal: the ratios are clamped to the image.
    const QRectF target = imageRect();
    if (target.isEmpty()) return;
    const double x = std::clamp((position.x() - target.left()) / target.width(),
                                0.0, 1.0);
    const double y = std::clamp((position.y() - target.top()) / target.height(),
                                0.0, 1.0);
    emit navigationRequested(QPointF(x, y));
}

void AnnotationNavigator::applyZoom(int value, const QPointF* imageRatio) {
    setZoomValue(value);
    if (imageRatio)
        emit zoomChangedAt(m_currentZoom, *imageRatio);
    else
        emit zoomChanged(m_currentZoom);
}

void AnnotationNavigator::mousePressEvent(QMouseEvent* event) {
    if (event->button() != Qt::LeftButton || m_image.isNull()) return;
    const QPointF position = qtCompatMouseEventPos(event);
    if (!imageRect().contains(position)) return;
    m_dragging = true;
    navigateAt(position);
    event->accept();
}

void AnnotationNavigator::mouseMoveEvent(QMouseEvent* event) {
    if (!m_dragging || m_image.isNull()) return;
    const QPointF position = qtCompatMouseEventPos(event);
    if (!imageRect().contains(position)) return;
    navigateAt(position);
    event->accept();
}

void AnnotationNavigator::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) m_dragging = false;
}

void AnnotationNavigator::wheelEvent(QWheelEvent* event) {
    // Source handle_wheel_zoom: one percent per notch, anchored on the
    // thumbnail point under the cursor (plain zoom outside the image).
    const int delta = event->angleDelta().y();
    const int step = delta > 0 ? 1 : (delta < 0 ? -1 : 0);
    if (step == 0) {
        event->accept();
        return;
    }
    const QPointF position = qtCompatWheelEventPos(event);
    const QRectF target = imageRect();
    QPointF ratio;
    const QPointF* anchor = nullptr;
    if (!target.isEmpty() && target.contains(position)) {
        ratio = QPointF((position.x() - target.left()) / target.width(),
                        (position.y() - target.top()) / target.height());
        anchor = &ratio;
    }
    applyZoom(m_currentZoom + step, anchor);
    event->accept();
}
