// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QPointF>
#include <QRectF>
#include <QWidget>

#include "AnnotationCanvas.h"

class QLineEdit;
class QMouseEvent;
class QSlider;
class QWheelEvent;

/**
 * Source NavigatorDialog + NavigatorWidget: the thumbnail with the red
 * viewport, the drag navigation, and the 10-1000% zoom row (input, "-" and
 * "+" icons, slider). The dock widget plays the dialog role.
 */
class AnnotationNavigator final : public QWidget {
    Q_OBJECT
public:
    explicit AnnotationNavigator(QWidget* parent = nullptr);

    void setImage(const QImage& image);
    void setShapes(const QVector<AnnotationShape>& shapes);
    void setViewport(const QRectF& viewport);
    /** Source set_zoom_value: sync the row without emitting. */
    void setZoomValue(int value);

signals:
    void navigationRequested(const QPointF& imageRatio);
    /** Source zoom_changed[int]: slider and text input. */
    void zoomChanged(int value);
    /** Source zoom_changed[int, QPoint]: the wheel over the thumbnail. */
    void zoomChangedAt(int value, const QPointF& imageRatio);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    QRectF areaRect() const;
    QRectF imageRect() const;
    QPointF imageToWidget(const QPointF& point) const;
    void navigateAt(const QPointF& position);
    void applyZoom(int value, const QPointF* imageRatio);

    QImage m_image;
    QVector<AnnotationShape> m_shapes;
    QRectF m_viewport;
    QSlider* m_zoomSlider = nullptr;
    QLineEdit* m_zoomInput = nullptr;
    int m_currentZoom = 100;
    bool m_dragging = false;
};
