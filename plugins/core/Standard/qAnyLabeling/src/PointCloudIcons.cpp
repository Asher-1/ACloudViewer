// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PointCloudIcons.h"

#include <QFile>
#include <QHash>
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QSet>
#include <QSvgRenderer>
#include <QVector>
#include <functional>

namespace {
const char* const kIconPrefix = ":/CC/plugin/qAnyLabeling/images/";

QPolygonF polygon(std::initializer_list<QPointF> points) {
    QVector<QPointF> list;
    for (const QPointF& point : points) list.append(point);
    return QPolygonF(list);
}

void drawCameraArrow(QPainter* painter, int angle) {
    painter->save();
    painter->translate(12, 12);
    painter->rotate(angle);
    painter->drawLine(QPointF(0, 7), QPointF(0, -7));
    painter->drawPolyline(
            polygon({QPointF(-5, -2), QPointF(0, -7), QPointF(5, -2)}));
    painter->restore();
}

void drawLock(QPainter* painter, bool locked) {
    QPainterPath path(QPointF(7, 11));
    path.lineTo(7, 7);
    path.cubicTo(7, 1, 17, 1, 17, 7);
    if (locked) path.lineTo(17, 11);
    painter->drawPath(path);
    if (locked) painter->setBrush(painter->pen().color());
    painter->drawRoundedRect(QRectF(4, 11, 16, 11), 2, 2);
}

void drawView(QPainter* painter, const QString& view, const QColor& accent) {
    QHash<QString, QPolygonF> faces;
    faces.insert(QStringLiteral("top"),
                 polygon({QPointF(12, 3), QPointF(21, 8), QPointF(12, 13),
                          QPointF(3, 8)}));
    faces.insert(QStringLiteral("front"),
                 polygon({QPointF(3, 8), QPointF(12, 13), QPointF(12, 22),
                          QPointF(3, 17)}));
    faces.insert(QStringLiteral("side"),
                 polygon({QPointF(12, 13), QPointF(21, 8), QPointF(21, 17),
                          QPointF(12, 22)}));
    QColor fill = accent;
    fill.setAlpha(96);
    painter->setBrush(fill);
    painter->drawPolygon(faces.value(view));
    painter->setBrush(Qt::NoBrush);
    painter->drawPolygon(
            polygon({QPointF(12, 3), QPointF(21, 8), QPointF(21, 17),
                     QPointF(12, 22), QPointF(3, 17), QPointF(3, 8)}));
    painter->drawPolyline(
            polygon({QPointF(3, 8), QPointF(12, 13), QPointF(21, 8)}));
    painter->drawLine(QPointF(12, 13), QPointF(12, 22));
}

void drawBrush(QPainter* painter, const QColor& accent) {
    painter->save();
    painter->translate(12, 12);
    painter->rotate(35);
    painter->translate(-12, -12);
    painter->drawRoundedRect(QRectF(11, 3, 5, 10), 2, 2);
    painter->drawLine(QPointF(11, 10), QPointF(16, 10));
    QPainterPath bristles(QPointF(11, 13));
    bristles.cubicTo(7, 13, 10, 19, 4, 20);
    bristles.cubicTo(10, 23, 17, 19, 16, 13);
    bristles.closeSubpath();
    QColor fill = accent;
    fill.setAlpha(96);
    painter->setBrush(fill);
    painter->drawPath(bristles);
    painter->restore();
}

void drawPolygonGlyph(QPainter* painter, const QColor& accent) {
    const QVector<QPointF> vertices{QPointF(5, 5), QPointF(19, 4),
                                    QPointF(21, 17), QPointF(10, 21),
                                    QPointF(3, 14)};
    QColor fill = accent;
    fill.setAlpha(48);
    painter->setBrush(fill);
    painter->drawPolygon(QPolygonF(vertices));
    painter->setBrush(accent);
    for (const QPointF& point : vertices) painter->drawEllipse(point, 1.5, 1.5);
}

void drawMerge(QPainter* painter) {
    painter->drawPolyline(polygon(
            {QPointF(4, 5), QPointF(9, 5), QPointF(15, 12), QPointF(20, 12)}));
    painter->drawPolyline(
            polygon({QPointF(4, 19), QPointF(9, 19), QPointF(15, 12)}));
    painter->drawPolyline(
            polygon({QPointF(17, 9), QPointF(20, 12), QPointF(17, 15)}));
}

void drawFullscreen(QPainter* painter, bool restore) {
    for (const QPoint& sign :
         {QPoint(1, 1), QPoint(-1, 1), QPoint(-1, -1), QPoint(1, -1)}) {
        const QPointF outer(12 + sign.x() * 8, 12 + sign.y() * 8);
        const QPointF inner(12 + sign.x() * 3, 12 + sign.y() * 3);
        painter->drawLine(inner, outer);
        const QPointF tip = restore ? inner : outer;
        const int direction = restore ? 1 : -1;
        painter->drawLine(tip, tip + QPointF(direction * sign.x() * 4, 0));
        painter->drawLine(tip, tip + QPointF(0, direction * sign.y() * 4));
    }
}

void drawFit(QPainter* painter, const QColor& accent, bool create) {
    painter->save();
    QPen pen = painter->pen();
    pen.setColor(accent);
    painter->setPen(pen);
    for (const QVector<QPointF>& points :
         {QVector<QPointF>{QPointF(4, 9), QPointF(4, 4), QPointF(9, 4)},
          QVector<QPointF>{QPointF(15, 4), QPointF(20, 4), QPointF(20, 9)},
          QVector<QPointF>{QPointF(4, 15), QPointF(4, 20), QPointF(9, 20)},
          QVector<QPointF>{QPointF(15, 20), QPointF(20, 20), QPointF(20, 15)}})
        painter->drawPolyline(QPolygonF(points));
    painter->restore();
    if (create) {
        painter->drawLine(QPointF(9, 12), QPointF(15, 12));
        painter->drawLine(QPointF(12, 9), QPointF(12, 15));
    } else {
        painter->drawEllipse(QPointF(12, 12), 2, 2);
    }
}

void drawSemantic(QPainter* painter) {
    painter->drawPolygon(
            polygon({QPointF(3, 4), QPointF(13, 4), QPointF(21, 12),
                     QPointF(12, 21), QPointF(3, 12)}));
    painter->drawEllipse(QPointF(7, 8), 1, 1);
}

void drawInstance(QPainter* painter, const QString& operation) {
    painter->drawRoundedRect(QRectF(3, 4, 13, 16), 2, 2);
    if (operation == QStringLiteral("split")) {
        painter->drawLine(QPointF(9, 4), QPointF(9, 20));
        painter->drawPolyline(
                polygon({QPointF(18, 9), QPointF(21, 12), QPointF(18, 15)}));
        return;
    }
    if (operation == QStringLiteral("add") ||
        operation == QStringLiteral("remove")) {
        painter->drawLine(QPointF(6, 12), QPointF(13, 12));
        if (operation == QStringLiteral("add"))
            painter->drawLine(QPointF(9.5, 8.5), QPointF(9.5, 15.5));
        return;
    }
    painter->drawLine(QPointF(13, 12), QPointF(21, 12));
    if (operation != QStringLiteral("remove"))
        painter->drawLine(QPointF(17, 8), QPointF(17, 16));
    if (operation == QStringLiteral("new"))
        painter->drawEllipse(QPointF(7, 8), 1, 1);
}

void drawThrough(QPainter* painter) {
    painter->drawPolygon(polygon(
            {QPointF(3, 8), QPointF(12, 3), QPointF(21, 8), QPointF(12, 13)}));
    painter->drawPolyline(
            polygon({QPointF(3, 13), QPointF(12, 18), QPointF(21, 13)}));
    painter->drawLine(QPointF(12, 8), QPointF(12, 22));
    painter->drawPolyline(
            polygon({QPointF(9, 19), QPointF(12, 22), QPointF(15, 19)}));
}

void drawRenderSemantic(QPainter* painter, const QColor& accent) {
    QColor fill = accent;
    fill.setAlpha(75);
    painter->setBrush(fill);
    painter->drawPolygon(
            polygon({QPointF(3, 5), QPointF(13, 5), QPointF(21, 13),
                     QPointF(13, 21), QPointF(3, 11)}));
    painter->setBrush(painter->pen().color());
    painter->drawEllipse(QPointF(7, 9), 1.2, 1.2);
    painter->drawPolyline(
            polygon({QPointF(8, 2), QPointF(15, 2), QPointF(22, 9)}));
}

void drawRenderIntensity(QPainter* painter) {
    const QRectF circle(3, 3, 18, 18);
    painter->setBrush(painter->pen().color());
    painter->drawPie(circle, 90 * 16, 180 * 16);
    painter->setBrush(Qt::NoBrush);
    painter->drawEllipse(circle);
}

void drawRenderRgb(QPainter* painter) {
    for (const auto& entry :
         {std::pair<QPointF, const char*>{QPointF(12, 7.5), "#E35D6A"},
          std::pair<QPointF, const char*>{QPointF(7.5, 15), "#49AE7B"},
          std::pair<QPointF, const char*>{QPointF(16.5, 15), "#528EE5"}}) {
        QColor fill = QColor(QLatin1String(entry.second));
        fill.setAlpha(210);
        painter->setBrush(fill);
        painter->drawEllipse(entry.first, 5, 5);
    }
}

void drawRenderInstance(QPainter* painter, const QColor& accent) {
    const QRectF rects[2] = {QRectF(2, 3, 9, 12), QRectF(14, 9, 8, 12)};
    const QString colors[2] = {accent.name(), QStringLiteral("#E5A84B")};
    for (int index = 0; index < 2; ++index) {
        QColor fill = QColor(colors[index]);
        fill.setAlpha(65);
        painter->setBrush(fill);
        painter->drawRoundedRect(rects[index], 1.5, 1.5);
        painter->setBrush(QColor(colors[index]));
        painter->drawEllipse(rects[index].center(), 1.5, 1.5);
    }
}

void drawPointSize(QPainter* painter, const QColor& accent) {
    painter->setBrush(accent);
    for (const auto& entry :
         {std::pair<double, double>{4, 1.5}, std::pair<double, double>{11, 2.5},
          std::pair<double, double>{20, 3.5}})
        painter->drawEllipse(QPointF(entry.first, 12), entry.second,
                             entry.second);
}

void drawKeyboard(QPainter* painter) {
    painter->drawRoundedRect(QRectF(2, 4, 20, 16), 2, 2);
    for (int y : {8, 12})
        for (int x : {6, 10, 14, 18})
            painter->drawLine(QPointF(x, y), QPointF(x + 0.01, y));
    painter->drawLine(QPointF(6, 16), QPointF(18, 16));
}

void drawCamera(QPainter* painter) {
    painter->drawPolygon(polygon(
            {QPointF(2, 7), QPointF(7, 7), QPointF(9, 4), QPointF(15, 4),
             QPointF(17, 7), QPointF(22, 7), QPointF(22, 20), QPointF(2, 20)}));
    painter->drawEllipse(QPointF(12, 13), 4, 4);
}

void drawPanelHorizontal(QPainter* painter, double divider) {
    painter->drawRoundedRect(QRectF(3, 4, 18, 16), 3, 3);
    painter->drawLine(QPointF(3, divider), QPointF(21, divider));
}

void drawConfirm(QPainter* painter) {
    QPen pen = painter->pen();
    pen.setWidthF(2);
    painter->setPen(pen);
    painter->drawPolyline(
            polygon({QPointF(5, 12), QPointF(10, 17), QPointF(20, 7)}));
}

void drawCircleArrowUp(QPainter* painter) {
    QPen pen = painter->pen();
    pen.setWidthF(2);
    painter->setPen(pen);
    painter->drawEllipse(QPointF(12, 12), 10, 10);
    painter->drawPolyline(
            polygon({QPointF(8, 12), QPointF(12, 8), QPointF(16, 12)}));
    painter->drawLine(QPointF(12, 16), QPointF(12, 8));
}

// `_svg_renderer`: the names rendered from shipped SVGs instead of drawers.
const QSet<QString>& svgNames() {
    static const QSet<QString> names = {QStringLiteral("eye"),
                                        QStringLiteral("eye-off"),
                                        QStringLiteral("circle"),
                                        QStringLiteral("circle-check"),
                                        QStringLiteral("panel-left"),
                                        QStringLiteral("panel-right"),
                                        QStringLiteral("rotate-cw"),
                                        QStringLiteral("squares-unite"),
                                        QStringLiteral("scan-search"),
                                        QStringLiteral("save-plus"),
                                        QStringLiteral("pointcloud-download"),
                                        QStringLiteral("pointcloud-upload"),
                                        QStringLiteral("settings"),
                                        QStringLiteral("command"),
                                        QStringLiteral("lock"),
                                        QStringLiteral("unlock")};
    return names;
}
}  // namespace

QPixmap pointCloudCenterPixmap(const QPixmap& pixmap) {
    const QImage image = pixmap.toImage();
    QRect bounds;
    for (int y = 0; y < image.height(); ++y)
        for (int x = 0; x < image.width(); ++x)
            if (qAlpha(image.pixel(x, y)) > 0) bounds |= QRect(x, y, 1, 1);
    if (bounds.isEmpty()) return pixmap;
    QPixmap centered(pixmap.size());
    centered.fill(Qt::transparent);
    QPainter painter(&centered);
    painter.drawPixmap(
            QPointF((pixmap.width() - bounds.width()) / 2.0 - bounds.x(),
                    (pixmap.height() - bounds.height()) / 2.0 - bounds.y()),
            pixmap);
    return centered;
}

QIcon pointCloudSvgIcon(const QString& name, const QColor& color) {
    // The plugin ships the lucide rotate-cw glyph as refresh.svg; upstream's
    // images/new.svg is an alias of common/plus.svg, and the upload glyph is
    // shipped as upload.svg while the plugin names it pointcloud-upload.
    QString file = name;
    if (file == QStringLiteral("rotate-cw"))
        file = QStringLiteral("refresh");
    else if (file == QStringLiteral("new"))
        file = QStringLiteral("plus");
    else if (file == QStringLiteral("pointcloud-upload"))
        file = QStringLiteral("upload");
    else if (file == QStringLiteral("pointcloud-download"))
        file = QStringLiteral("download");
    QFile svg(QString::fromLatin1(kIconPrefix) + file + QStringLiteral(".svg"));
    if (!svg.open(QIODevice::ReadOnly)) return QIcon();
    QByteArray data = svg.readAll();
    for (const char* token : {"#000000", "currentColor", "#333333"})
        data.replace(token, color.name().toUtf8());
    QSvgRenderer renderer(data);
    if (!renderer.isValid()) return QIcon();
    QPixmap pixmap(72, 72);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    renderer.render(&painter);
    return QIcon(pointCloudCenterPixmap(pixmap));
}

QIcon pointCloudIcon(const QString& requested,
                     const QColor& color,
                     const QColor& accent) {
    QString name = requested;
    if (name == QStringLiteral("upload"))
        name = QStringLiteral("pointcloud-upload");
    if (svgNames().contains(name) || name == QStringLiteral("click"))
        return pointCloudSvgIcon(name, color);
    const std::pair<QString, std::function<void(QPainter*)>> drawers[] = {
            {QStringLiteral("camera-left"),
             [](QPainter* painter) { drawCameraArrow(painter, -90); }},
            {QStringLiteral("camera-right"),
             [](QPainter* painter) { drawCameraArrow(painter, 90); }},
            {QStringLiteral("camera-up"),
             [](QPainter* painter) { drawCameraArrow(painter, 0); }},
            {QStringLiteral("camera-down"),
             [](QPainter* painter) { drawCameraArrow(painter, 180); }},
            {QStringLiteral("lock"),
             [](QPainter* painter) { drawLock(painter, true); }},
            {QStringLiteral("unlock"),
             [](QPainter* painter) { drawLock(painter, false); }},
            {QStringLiteral("camera"), drawCamera},
            {QStringLiteral("brush"),
             [accent](QPainter* painter) { drawBrush(painter, accent); }},
            {QStringLiteral("polygon"),
             [accent](QPainter* painter) {
                 drawPolygonGlyph(painter, accent);
             }},
            {QStringLiteral("merge"), drawMerge},
            {QStringLiteral("fit"),
             [accent](QPainter* painter) { drawFit(painter, accent, false); }},
            {QStringLiteral("draw-cuboid"),
             [accent](QPainter* painter) { drawFit(painter, accent, true); }},
            {QStringLiteral("semantic"), drawSemantic},
            {QStringLiteral("through"), drawThrough},
            {QStringLiteral("point-size"),
             [accent](QPainter* painter) { drawPointSize(painter, accent); }},
            {QStringLiteral("keyboard"), drawKeyboard},
            {QStringLiteral("confirm"), drawConfirm},
            {QStringLiteral("circle-arrow-up"), drawCircleArrowUp},
            {QStringLiteral("expand-view"),
             [](QPainter* painter) { drawFullscreen(painter, false); }},
            {QStringLiteral("restore-view"),
             [](QPainter* painter) { drawFullscreen(painter, true); }},
            {QStringLiteral("panel-up"),
             [](QPainter* painter) { drawPanelHorizontal(painter, 10); }},
            {QStringLiteral("panel-down"),
             [](QPainter* painter) { drawPanelHorizontal(painter, 14); }},
            {QStringLiteral("render-semantic"),
             [accent](QPainter* painter) {
                 drawRenderSemantic(painter, accent);
             }},
            {QStringLiteral("render-intensity"), drawRenderIntensity},
            {QStringLiteral("render-rgb"), drawRenderRgb},
            {QStringLiteral("render-instance"),
             [accent](QPainter* painter) {
                 drawRenderInstance(painter, accent);
             }},
            {QStringLiteral("instance-new"),
             [](QPainter* painter) { drawInstance(painter, "new"); }},
            {QStringLiteral("instance-add"),
             [](QPainter* painter) { drawInstance(painter, "add"); }},
            {QStringLiteral("instance-remove"),
             [](QPainter* painter) { drawInstance(painter, "remove"); }},
            {QStringLiteral("instance-split"),
             [](QPainter* painter) { drawInstance(painter, "split"); }},
            {QStringLiteral("top"),
             [accent](QPainter* painter) { drawView(painter, "top", accent); }},
            {QStringLiteral("front"),
             [accent](QPainter* painter) {
                 drawView(painter, "front", accent);
             }},
            {QStringLiteral("side"), [accent](QPainter* painter) {
                 drawView(painter, "side", accent);
             }}};
    for (const auto& drawer : drawers) {
        if (drawer.first != name) continue;
        QPixmap pixmap(72, 72);
        pixmap.fill(Qt::transparent);
        QPainter painter(&pixmap);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.scale(3, 3);
        painter.setPen(
                QPen(color, 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.setBrush(Qt::NoBrush);
        drawer.second(&painter);
        return QIcon(pointCloudCenterPixmap(pixmap));
    }
    return QIcon();
}
