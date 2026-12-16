// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "AnnotationCanvas.h"

#include <Shortcuts/ecvKeySequences.h>

#include <QAction>
#include <QApplication>
#include <QBuffer>
#include <QFont>
#include <QFontMetrics>
#include <QHash>
#include <QJsonArray>
#include <QKeyEvent>
#include <QLineF>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPainterPathStroker>
#include <QPolygonF>
#include <QResizeEvent>
#include <QStringList>
#include <QWheelEvent>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>

#include "AnnotationConfig.h"
#include "MaskPolygon.h"
#include "QtCompat.h"

namespace {
bool isCuboid(const AnnotationShape& shape) {
    return shape.type == QStringLiteral("cuboid") && shape.points.size() == 8;
}

void syncCuboidDepth(AnnotationShape& shape) {
    if (!isCuboid(shape)) return;
    QJsonObject metadata =
            shape.extra.value(QStringLiteral("cuboid3d")).toObject();
    const QPointF depth = shape.points[4] - shape.points[0];
    metadata.insert(QStringLiteral("depth_vector"),
                    QJsonArray{depth.x(), depth.y()});
    shape.extra.insert(QStringLiteral("cuboid3d"), metadata);
}

void drawCuboid(QPainter& painter, const QVector<QPointF>& points) {
    painter.save();
    const QPen frontPen = painter.pen();
    painter.drawPath(
            annotationCuboid::facePath(points, annotationCuboid::Face::Front));
    painter.setBrush(Qt::NoBrush);
    for (int i = 0; i < 4; ++i) painter.drawLine(points[i], points[i + 4]);
    QPen backPen = frontPen;
    backPen.setStyle(Qt::DashLine);
    painter.setPen(backPen);
    painter.drawPath(
            annotationCuboid::facePath(points, annotationCuboid::Face::Back));
    QPen orientationPen = frontPen;
    orientationPen.setColor(QColor(255, 165, 0, 220));
    painter.setPen(orientationPen);
    painter.drawLine(points[0], points[1]);
    painter.restore();
}

QRectF circleBounds(const AnnotationShape& shape) {
    if (shape.points.size() < 2) return {};
    const double radius = QLineF(shape.points[0], shape.points[1]).length();
    return QRectF(shape.points[0] - QPointF(radius, radius),
                  QSizeF(radius * 2, radius * 2));
}

QRectF shapeBounds(const AnnotationShape& shape) {
    return shape.type == QStringLiteral("circle")
                   ? circleBounds(shape)
                   : QPolygonF(shape.points).boundingRect();
}

QPen annotationOutlinePen(const AnnotationShape& shape,
                          const QColor& color,
                          double width) {
    QPen pen(color, width);
    if (shape.type != QStringLiteral("point") &&
        shape.extra.value(QStringLiteral("difficult")).toBool())
        pen.setStyle(Qt::DashLine);
    return pen;
}

void drawAnnotationVertex(QPainter& painter,
                          const AnnotationShape& shape,
                          const QPointF& point,
                          double radius) {
    QPainterPath path;
    if (shape.type == QStringLiteral("point") &&
        shape.extra.value(QStringLiteral("difficult")).toBool()) {
        const double extent = radius * 1.5;
        path.moveTo(point + QPointF(0, -extent));
        path.lineTo(point + QPointF(-extent, extent));
        path.lineTo(point + QPointF(extent, extent));
        path.closeSubpath();
        // Source round difficult vertices append the triangle twice.
        const QPainterPath triangle = path;
        path.addPath(triangle);
    } else {
        path.addEllipse(point, radius, radius);
    }
    const QBrush fill = painter.brush();
    painter.save();
    painter.setBrush(Qt::NoBrush);
    painter.drawPath(path);
    painter.fillPath(path, fill);
    painter.restore();
}

void drawGeometryMask(QPainter& painter,
                      const AnnotationShape& shape,
                      QColor color,
                      double width,
                      int opacity,
                      bool fill) {
    if (!shape.mask.isNull() || shape.points.size() < 2) return;
    QPainterPath path;
    if (shape.type == QStringLiteral("circle")) {
        path.addEllipse(circleBounds(shape));
    } else if (shape.type == QStringLiteral("polygon") ||
               shape.type == QStringLiteral("rectangle") ||
               shape.type == QStringLiteral("rotation") ||
               shape.type == QStringLiteral("quadrilateral")) {
        if (shape.points.size() < 3) return;
        path.addPolygon(QPolygonF(shape.points));
        path.closeSubpath();
    } else
        return;
    painter.save();
    if (fill) {
        QColor maskColor = color;
        maskColor.setAlpha(opacity);
        painter.fillPath(path, maskColor);
    }
    QPen pen(color, width);
    if (shape.extra.value(QStringLiteral("difficult")).toBool())
        pen.setStyle(Qt::DashLine);
    painter.setPen(pen);
    painter.setBrush(Qt::NoBrush);
    painter.drawPath(path);
    painter.restore();
}

void drawRotationDirection(QPainter& painter,
                           const AnnotationShape& shape,
                           double scale,
                           int pointSize,
                           bool degrees) {
    if (shape.type != QStringLiteral("rotation") || shape.points.size() != 4)
        return;
    const QPointF center = (shape.points[0] + shape.points[2]) / 2;
    const double size = pointSize / scale;
    painter.save();
    if (degrees) {
        double angle = std::atan2(shape.points[1].y() - shape.points[0].y(),
                                  shape.points[1].x() - shape.points[0].x()) *
                       180 / 3.141592653589793;
        angle = std::fmod(angle + 360.0, 360.0);
        if (std::abs(angle - 360.0) < .1) angle = 0;
        const QString text = QString::number(angle, 'f', 2) + QChar(0x00B0);
        painter.setFont(QFont(QStringLiteral("Arial"),
                              std::max(6, int(std::nearbyint(8.0 / scale)))));
        const QRect bounds = QFontMetrics(painter.font()).boundingRect(text);
        painter.fillRect(QRect(int(bounds.x() + center.x() - size),
                               int(bounds.y() + center.y() + size),
                               bounds.width(), bounds.height()),
                         QColor(255, 153, 0));
        painter.setPen(Qt::white);
        painter.drawText(QPoint(int(center.x() - size), int(center.y() + size)),
                         text);
    } else {
        QPainterPath path;
        path.addRect(QRectF(int(center.x() - size / 2),
                            int(center.y() - size / 2), int(size), int(size)));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(path);
        painter.fillPath(path, QColor(255, 153, 0));
    }
    painter.restore();
}

// Export and interaction share device-pixel layout; draw all leaders before
// labels. Scratch is O(visible labels), anchor lookup O(total points); no
// pairwise collision pass.
void drawAnnotationLabels(QPainter& painter,
                          const AnnotationCanvas& canvas,
                          const QVector<AnnotationShape>& shapes,
                          const AnnotationCanvas::VisualizationOptions& options,
                          const QRect& bounds,
                          double lineWidth,
                          int excludedIndex = -1) {
    if (!options.showLabels && !options.showTexts) return;
    struct Label {
        QColor color;
        QRect box;
        QPoint textPosition;
        QString text;
        QPolygonF leader;
        QTransform transform;
        bool rectangular = false;
    };
    QVector<Label> labels;
    labels.reserve(shapes.size());
    const QTransform transform = painter.transform();
    painter.save();
    painter.setOpacity(1.0);
    painter.resetTransform();
    painter.setFont(
            QFont(QStringLiteral("Arial"),
                  annotationConfig::value("canvas/label_font_size").toInt()));
    const QFontMetrics metrics(painter.font());
    for (int index = 0; index < shapes.size(); ++index) {
        const auto& shape = shapes[index];
        if (index == excludedIndex || !shape.visible ||
            shape.points.isEmpty() ||
            shape.label == QStringLiteral("AUTOLABEL_OBJECT") ||
            shape.label == QStringLiteral("AUTOLABEL_ADD") ||
            shape.label == QStringLiteral("AUTOLABEL_REMOVE"))
            continue;
        QStringList fields;
        if (options.showLabels) {
            QString title = shape.label;
            const auto group = shape.extra.value(QStringLiteral("group_id"));
            if (group.isDouble()) {
                title += QStringLiteral(" (%1)").arg(group.toInt());
                title = title.trimmed();
            }
            if (!title.isEmpty()) fields.append(title);
            const auto score = shape.extra.value(QStringLiteral("score"));
            if (options.showScores && score.isDouble())
                fields.append(QString::number(score.toDouble(), 'f', 2));
        }
        const QString description =
                shape.extra.value(QStringLiteral("description")).toString();
        if (options.showTexts && !description.isEmpty())
            fields.append(description);
        const QString text = fields.join(QStringLiteral(" · "));
        if (text.isEmpty()) continue;
        const int width = metrics.tightBoundingRect(text).width() + 8;
        const int height = metrics.height() + 4;
        Label label;
        label.text = text;
        label.color = canvas.shapeColor(shape);
        if (shape.type == QStringLiteral("rectangle") ||
            shape.type == QStringLiteral("rotation")) {
            QPointF point = transform.map(shapeBounds(shape).topLeft());
            if (shape.type == QStringLiteral("rotation") &&
                shape.points.size() == 4) {
                const QPointF start = transform.map(shape.points[0]);
                const QPointF end = transform.map(shape.points[1]);
                label.transform.translate(start.x(), start.y());
                label.transform.rotate(
                        std::atan2(end.y() - start.y(), end.x() - start.x()) *
                        180.0 / 3.14159265358979323846);
                point = QPointF();
            }
            point -= QPointF(lineWidth / 2, height - lineWidth / 2);
            label.rectangular = true;
            label.box = QRect(int(point.x()), int(point.y()), width, height);
            label.textPosition =
                    QPoint(int(point.x() + 4),
                           int(point.y() + height - 2 - metrics.descent()));
        } else if (shape.type == QStringLiteral("polygon") ||
                   shape.type == QStringLiteral("quadrilateral") ||
                   shape.type == QStringLiteral("cuboid") ||
                   shape.type == QStringLiteral("circle") ||
                   shape.type == QStringLiteral("line") ||
                   shape.type == QStringLiteral("linestrip") ||
                   shape.type == QStringLiteral("point")) {
            QPointF anchor = *std::min_element(
                    shape.points.cbegin(), shape.points.cend(),
                    [](const QPointF& a, const QPointF& b) {
                        return a.y() < b.y() ||
                               (a.y() == b.y() && a.x() < b.x());
                    });
            if (shape.type == QStringLiteral("circle")) {
                if (shape.points.size() < 2) continue;
                anchor = shape.points[0] -
                         QPointF(0, QLineF(shape.points[0], shape.points[1])
                                            .length());
            }
            const QPointF point = transform.map(anchor);
            double left = point.x() + 24;
            if (left + width > bounds.right()) left = point.x() - 24 - width;
            double top = point.y() - 24 - height;
            if (top < bounds.top()) top = point.y() + 24;
            left = std::max(double(bounds.left()),
                            std::min(left, double(bounds.right() - width + 1)));
            top = std::max(double(bounds.top()),
                           std::min(top, double(bounds.bottom() - height + 1)));
            label.box = QRect(int(left), int(top), width, height);
            label.textPosition =
                    QPoint(label.box.left() + 4,
                           label.box.bottom() + 1 - 2 - metrics.descent());
            const int endX = point.x() <= label.box.center().x()
                                     ? label.box.left()
                                     : label.box.right();
            const QPointF end(endX, label.box.center().y());
            const QPointF elbow(end.x() + (endX == label.box.left() ? -8 : 8),
                                end.y());
            label.leader << point << elbow << end;
        } else {
            continue;
        }
        labels.append(label);
    }
    for (const auto& label : labels) {
        if (label.leader.isEmpty()) continue;
        QColor color = label.color;
        color.setAlphaF(0.5);
        QPen pen(color, 1, Qt::DashLine);
        pen.setCosmetic(true);
        painter.setPen(pen);
        painter.drawPolyline(label.leader);
    }
    painter.setPen(Qt::NoPen);
    for (const auto& label : labels) {
        painter.save();
        painter.setTransform(label.transform, true);
        painter.setBrush(label.color);
        painter.drawRoundedRect(QRectF(label.box), 4.0, 4.0);
        if (label.rectangular)
            painter.fillRect(QRect(label.box.left(), label.box.bottom() - 3,
                                   label.box.width(), 4),
                             label.color);
        painter.restore();
    }
    painter.setPen(QPen(Qt::black, 8, Qt::SolidLine));
    for (const auto& label : labels) {
        painter.save();
        painter.setTransform(label.transform, true);
        painter.drawText(label.textPosition, label.text);
        painter.restore();
    }
    painter.restore();
}

void drawAnnotationAttributes(QPainter& painter,
                              const AnnotationShape& shape,
                              int fontSize,
                              const QRect& bounds) {
    const QJsonObject attributes =
            shape.extra.value(QStringLiteral("attributes")).toObject();
    if (attributes.isEmpty() || shape.points.isEmpty()) return;
    // Upstream canvas.py L5323: auto-label prompt shapes carry no overlay.
    if (shape.label == QStringLiteral("AUTOLABEL_OBJECT") ||
        shape.label == QStringLiteral("AUTOLABEL_ADD") ||
        shape.label == QStringLiteral("AUTOLABEL_REMOVE"))
        return;
    painter.save();
    // Upstream draws the overlay in screen space with a fixed font size,
    // mapping the shape bbox through the active transform first.
    const QTransform attributeTransform = painter.transform();
    painter.resetTransform();
    painter.setOpacity(1.0);
    painter.setFont(
            QFont(QStringLiteral("Arial"), fontSize > 0 ? fontSize : 8));
    const QFontMetrics metrics(painter.font());
    const auto verticalMetrics = qtCompatFontHeightMetrics(painter.font());
    QStringList lines;
    for (auto it = attributes.constBegin(); it != attributes.constEnd(); ++it) {
        QString value = it.value().toVariant().toString();
        if (it.value().isBool())
            value = it.value().toBool() ? QStringLiteral("True")
                                        : QStringLiteral("False");
        lines.append(it.key() + QStringLiteral(": ") + value);
    }
    const int paddingX = 4;
    const int paddingY = 2;
    int width = 0;
    for (const QString& line : lines)
        width = std::max(width, QTCOMPAT_FONTMETRICS_WIDTH(metrics, line));
    width += 2 * paddingX;
    const int height = lines.size() * verticalMetrics.height + 2 * paddingY;
    const QRectF bbox = attributeTransform.mapRect(shapeBounds(shape));
    double left = bbox.right() + 6;
    if (left + width > bounds.right() + 1) left = bbox.left() - 6 - width;
    left = std::max(double(bounds.left()),
                    std::min(left, double(bounds.right() - width + 1)));
    const double top = std::max(
            double(bounds.top()),
            std::min(bbox.top(), double(bounds.bottom() - height + 1)));
    const QRectF box(left, top, width, height);
    painter.setPen(
            QPen(annotationConfig::color("canvas/attributes/border_color"), 1));
    painter.setBrush(
            annotationConfig::color("canvas/attributes/background_color"));
    painter.drawRoundedRect(box, 4.0, 4.0);
    painter.setPen(annotationConfig::color("canvas/attributes/text_color"));
    for (int i = 0; i < lines.size(); ++i)
        painter.drawText(QPointF(left + paddingX,
                                 top + paddingY + verticalMetrics.ascent +
                                         i * verticalMetrics.height),
                         lines[i]);
    painter.restore();
}

bool closedType(const QString& type) {
    return type == QStringLiteral("polygon") ||
           type == QStringLiteral("rectangle") ||
           type == QStringLiteral("rotation") ||
           type == QStringLiteral("quadrilateral") ||
           type == QStringLiteral("circle") || type == QStringLiteral("cuboid");
}

QImage movedMask(const QImage& source, const QPointF& delta) {
    if (source.isNull()) return {};
    QImage shifted(source.size(), QImage::Format_ARGB32_Premultiplied);
    shifted.fill(Qt::transparent);
    QPainter painter(&shifted);
    painter.drawImage(QPoint(qRound(delta.x()), qRound(delta.y())), source);
    return shifted;
}

QVector<QPointF> rectanglePoints(const QPointF& a, const QPointF& b) {
    const QRectF r(a, b);
    const QRectF rect = r.normalized();
    return {rect.topLeft(), rect.topRight(), rect.bottomRight(),
            rect.bottomLeft()};
}

double normalizedAngle(double angle) {
    constexpr double fullTurn = 6.283185307179586;
    angle = std::fmod(angle, fullTurn);
    return angle < 0.0 ? angle + fullTurn : angle;
}

QPointF rotated(const QPointF& point, const QPointF& center, double radians) {
    const double c = std::cos(radians);
    const double s = std::sin(radians);
    const QPointF delta = point - center;
    return center + QPointF(c * delta.x() - s * delta.y(),
                            s * delta.x() + c * delta.y());
}

// zlib.crc32 replacement for the group display-mode hue, so the same
// group id maps to the same hue as the source without linking zlib here.
quint32 annotationCrc32(const QByteArray& data) {
    quint32 crc = 0xFFFFFFFFu;
    for (int index = 0; index < data.size(); ++index) {
        crc ^= quint32(uchar(data.at(index)));
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

// Andrew monotone chain hull for the bitmap-mode cuboid silhouette.
QVector<QPointF> annotationConvexHull(QVector<QPointF> points) {
    std::sort(points.begin(), points.end(),
              [](const QPointF& a, const QPointF& b) {
                  return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y());
              });
    const auto cross = [](const QPointF& o, const QPointF& a,
                          const QPointF& b) {
        return (a.x() - o.x()) * (b.y() - o.y()) -
               (a.y() - o.y()) * (b.x() - o.x());
    };
    QVector<QPointF> hull;
    hull.reserve(2 * points.size());
    for (const QPointF& point : points) {
        while (hull.size() >= 2 &&
               cross(hull[hull.size() - 2], hull.last(), point) <= 0)
            hull.removeLast();
        hull.append(point);
    }
    const int lower = hull.size() + 1;
    for (int index = points.size() - 2; index >= 0; --index) {
        const QPointF& point = points[index];
        while (hull.size() >= lower &&
               cross(hull[hull.size() - 2], hull.last(), point) <= 0)
            hull.removeLast();
        hull.append(point);
    }
    if (!hull.isEmpty()) hull.removeLast();
    return hull;
}

double dot(const QPointF& a, const QPointF& b) {
    return a.x() * b.x() + a.y() * b.y();
}

QVector<QPointF> maskOutline(const QImage& mask) {
    QVector<uint8_t> binary(mask.width() * mask.height());
    int left = mask.width(), top = mask.height(), right = -1, bottom = -1;
    for (int y = 0; y < mask.height(); ++y) {
        const auto* row = reinterpret_cast<const QRgb*>(mask.constScanLine(y));
        for (int x = 0; x < mask.width(); ++x) {
            if (qAlpha(row[x]) == 0) continue;
            binary[y * mask.width() + x] = 1;
            left = std::min(left, x);
            top = std::min(top, y);
            right = std::max(right, x);
            bottom = std::max(bottom, y);
        }
    }
    if (right < left) return {};
    QVector<QPointF> polygon =
            largestMaskPolygon(binary.constData(), mask.width(), mask.height(),
                               size_t(mask.width()));
    if (polygon.size() < 3)
        polygon = {QPointF(left, top), QPointF(right + 1, top),
                   QPointF(right + 1, bottom + 1), QPointF(left, bottom + 1)};
    return polygon;
}

struct LabColor {
    double l, a, b;
};

LabColor toLab(const uchar* rgb) {
    static const std::array<double, 256> linear = [] {
        std::array<double, 256> values{};
        for (int i = 0; i < 256; ++i) {
            const double c = i / 255.0;
            values[i] = c <= 0.04045 ? c / 12.92
                                     : std::pow((c + 0.055) / 1.055, 2.4);
        }
        return values;
    }();
    const double r = linear[rgb[0]], g = linear[rgb[1]], b = linear[rgb[2]];
    const auto transform = [](double value) {
        return value > 0.008856451679 ? std::cbrt(value)
                                      : 7.787037037 * value + 16.0 / 116.0;
    };
    const double x = transform((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) /
                               0.95047);
    const double y = transform(0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
    const double z = transform((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) /
                               1.08883);
    return {116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)};
}
}  // namespace

// X-AnyLabeling utils/colormap.py (GPL-3.0-only), palette index 0 is black.
QColor annotationLabelColor(int labelId) {
    static const QRgb palette[] = {
            qRgb(170, 170, 255), qRgb(255, 170, 170), qRgb(170, 255, 170),
            qRgb(255, 255, 170), qRgb(170, 255, 255), qRgb(255, 170, 255),
            qRgb(85, 170, 255),  qRgb(255, 170, 0),   qRgb(40, 255, 255),
            qRgb(0, 255, 127),   qRgb(255, 105, 180), qRgb(127, 255, 212),
            qRgb(255, 215, 0),   qRgb(100, 149, 237), qRgb(255, 182, 193),
            qRgb(64, 224, 208),  qRgb(255, 223, 186), qRgb(147, 112, 219),
            qRgb(0, 191, 255),   qRgb(240, 128, 128), qRgb(152, 251, 152),
            qRgb(173, 216, 230), qRgb(255, 192, 203), qRgb(221, 160, 221),
            qRgb(135, 206, 250), qRgb(255, 250, 205), qRgb(175, 238, 238),
            qRgb(250, 128, 114), qRgb(154, 205, 50),  qRgb(32, 178, 170),
            qRgb(255, 160, 122), qRgb(176, 224, 230)};
    const int index = ((labelId % 256) + 256) % 256;
    return index == 0 ? QColor(Qt::black)
                      : QColor::fromRgb(palette[(index - 1) % 32]);
}

QColor annotationShapeColor(const QString& label, const QJsonObject& extra) {
    const QJsonArray rgba =
            extra.value(QStringLiteral("acloudviewer_color")).toArray();
    if (rgba.size() >= 3 && rgba[0].isDouble() && rgba[1].isDouble() &&
        rgba[2].isDouble()) {
        return QColor(rgba[0].toInt(), rgba[1].toInt(), rgba[2].toInt(),
                      rgba.size() >= 4 ? rgba[3].toInt(255) : 255);
    }
    quint32 crc = 0xffffffffu;
    for (const char byte : label.toUtf8()) {
        crc ^= static_cast<quint8>(byte);
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    crc = ~crc;
    return QColor::fromHsv(int(crc % 360u), 110 + int((crc >> 9) % 66u),
                           225 + int((crc >> 16) % 26u));
}

AnnotationShape AnnotationShape::fromJson(const QJsonObject& object) {
    AnnotationShape shape;
    shape.extra = object;
    shape.label = object.value(QStringLiteral("label")).toString();
    shape.type = object.value(QStringLiteral("shape_type"))
                         .toString(QStringLiteral("polygon"));
    shape.locked = object.value(QStringLiteral("locked")).toBool();
    shape.visible = object.value(QStringLiteral("visible")).toBool(true);
    const QByteArray encoded =
            object.value(QStringLiteral("acloudviewer_mask_png"))
                    .toString()
                    .toLatin1();
    if (!encoded.isEmpty())
        shape.mask =
                QImage::fromData(QByteArray::fromBase64(encoded), "PNG")
                        .convertToFormat(QImage::Format_ARGB32_Premultiplied);
    const QJsonArray coords = object.value(QStringLiteral("points")).toArray();
    for (const QJsonValue& value : coords) {
        const QJsonArray pair = value.toArray();
        if (pair.size() == 2 && pair[0].isDouble() && pair[1].isDouble())
            shape.points.append(
                    QPointF(pair[0].toDouble(), pair[1].toDouble()));
    }
    if (shape.type == QStringLiteral("rectangle") && shape.points.size() == 2)
        shape.points = rectanglePoints(shape.points[0], shape.points[1]);
    return shape;
}

QJsonObject AnnotationShape::toJson() const {
    QJsonObject object = extra;
    object.insert(QStringLiteral("label"), label);
    object.insert(QStringLiteral("shape_type"), type);
    object.insert(QStringLiteral("locked"), locked);
    object.insert(QStringLiteral("visible"), visible);
    if (!mask.isNull()) {
        QByteArray bytes;
        QBuffer buffer(&bytes);
        if (buffer.open(QIODevice::WriteOnly) && mask.save(&buffer, "PNG"))
            object.insert(QStringLiteral("acloudviewer_mask_png"),
                          QString::fromLatin1(bytes.toBase64()));
    }
    if (type == QStringLiteral("rotation") && points.size() == 4)
        object.insert(
                QStringLiteral("direction"),
                normalizedAngle(std::atan2(points[1].y() - points[0].y(),
                                           points[1].x() - points[0].x())));
    if (type == QStringLiteral("cuboid") && points.size() == 8) {
        QJsonObject cuboid =
                object.value(QStringLiteral("cuboid3d")).toObject();
        if (!cuboid.contains(QStringLiteral("version")))
            cuboid.insert(QStringLiteral("version"), 1);
        if (!cuboid.contains(QStringLiteral("mode")))
            cuboid.insert(QStringLiteral("mode"),
                          QStringLiteral("from_rectangle"));
        if (!cuboid.contains(QStringLiteral("source")))
            cuboid.insert(QStringLiteral("source"), QStringLiteral("manual"));
        if (!cuboid.contains(QStringLiteral("vertices2d_order"))) {
            cuboid.insert(QStringLiteral("vertices2d_order"),
                          QJsonArray{QStringLiteral("front_tl"),
                                     QStringLiteral("front_tr"),
                                     QStringLiteral("front_br"),
                                     QStringLiteral("front_bl"),
                                     QStringLiteral("back_tl"),
                                     QStringLiteral("back_tr"),
                                     QStringLiteral("back_br"),
                                     QStringLiteral("back_bl")});
        }
        cuboid.insert(QStringLiteral("depth_vector"),
                      QJsonArray{points[4].x() - points[0].x(),
                                 points[4].y() - points[0].y()});
        object.insert(QStringLiteral("cuboid3d"), cuboid);
    }
    QJsonArray coords;
    for (const QPointF& point : points)
        coords.append(QJsonArray{point.x(), point.y()});
    object.insert(QStringLiteral("points"), coords);
    if (!object.contains(QStringLiteral("flags")))
        object.insert(QStringLiteral("flags"), QJsonObject());
    if (!object.contains(QStringLiteral("group_id")))
        object.insert(QStringLiteral("group_id"), QJsonValue::Null);
    if (!object.contains(QStringLiteral("description")))
        object.insert(QStringLiteral("description"), QString());
    if (!object.contains(QStringLiteral("difficult")))
        object.insert(QStringLiteral("difficult"), false);
    return object;
}

AnnotationCanvas::AnnotationCanvas(QWidget* parent) : QWidget(parent) {
    QPalette colors = palette();
    colors.setColor(QPalette::Window, Qt::white);
    setPalette(colors);
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    setCursor(Qt::ArrowCursor);
    m_magicDefaultThreshold =
            annotationConfig::value("canvas/magic_wand/default_threshold")
                    .toInt();
    m_magicDragSensitivity =
            annotationConfig::value("canvas/magic_wand/drag_sensitivity")
                    .toDouble();
    m_magicLuminanceWeight =
            annotationConfig::value("canvas/magic_wand/luminance_weight")
                    .toDouble();
    m_magicOpacity =
            annotationConfig::value("canvas/magic_wand/opacity").toDouble();
    m_magicSimplifyEpsilon =
            annotationConfig::value("canvas/magic_wand/simplify_epsilon")
                    .toDouble();
    m_shapePointSize = annotationConfig::value("shape/point_size").toInt();
    m_shapeLineWidth = annotationConfig::value("shape/line_width").toDouble();
    m_hitEpsilon = annotationConfig::value("canvas/epsilon").toDouble();
    m_crosshairVisible =
            annotationConfig::value("canvas/crosshair/show").toBool();
    m_crosshairWidth =
            annotationConfig::value("canvas/crosshair/width").toDouble();
    m_crosshairOpacity =
            annotationConfig::value("canvas/crosshair/opacity").toDouble();
    m_doubleClickEditLabel =
            annotationConfig::value("canvas/double_click_edit_label").toBool();
    m_wheelRectangleEditing =
            annotationConfig::value("canvas/wheel_rectangle_editing/enable")
                    .toBool();
    m_wheelAdjustStep = annotationConfig::value(
                                "canvas/wheel_rectangle_editing/adjust_step")
                                .toDouble();
    m_wheelScaleStep =
            annotationConfig::value("canvas/wheel_rectangle_editing/scale_step")
                    .toDouble();
    m_brushPointDistance =
            annotationConfig::value("canvas/brush/point_distance").toDouble();
    m_brushMaxUndoSteps =
            annotationConfig::value("canvas/brush/max_undo_steps").toInt();
    m_brushMaxUndoMemoryMb =
            annotationConfig::value("canvas/brush/max_undo_memory_mb").toInt();
    m_rotationLargeIncrement =
            annotationConfig::value("canvas/rotation/large_increment")
                    .toDouble();
    m_rotationSmallIncrement =
            annotationConfig::value("canvas/rotation/small_increment")
                    .toDouble();
    m_resetOutOfBoundsRotation =
            annotationConfig::value("canvas/rotation/reset_out_of_bounds")
                    .toBool();
    m_cuboidMinDepth =
            annotationConfig::value("canvas/cuboid/min_depth").toDouble();
    m_maskOpacity = annotationConfig::value("canvas/mask/opacity").toInt();
    m_shiftAutoShapeColor =
            annotationConfig::value("shift_auto_shape_color").toInt();
    m_showShapes = annotationConfig::value("show_shapes").toBool();
    m_showMasks = annotationConfig::value("show_masks").toBool();
    m_showLabels = annotationConfig::value("show_labels").toBool();
    m_showScores = annotationConfig::value("show_scores").toBool();
    m_showGroups = annotationConfig::value("show_groups").toBool();
    m_showTexts = annotationConfig::value("show_texts").toBool();
    m_showAttributes = annotationConfig::value("show_attributes").toBool();
    m_showDegrees = annotationConfig::value("show_degrees").toBool();
    m_showLinking = annotationConfig::value("show_linking").toBool();
    m_crosshairColor = annotationConfig::color("canvas/crosshair/color");
    m_defaultShapeColor = annotationConfig::color("default_shape_color");
    m_lineColor = annotationConfig::color("shape/line_color");
    m_fillColor = annotationConfig::color("shape/fill_color");
    m_vertexFillColor = annotationConfig::color("shape/vertex_fill_color");
    m_selectLineColor = annotationConfig::color("shape/select_line_color");
    m_selectFillColor = annotationConfig::color("shape/select_fill_color");
    m_hoverVertexFillColor =
            annotationConfig::color("shape/hvertex_fill_color");
    m_doubleClickClose =
            annotationConfig::value("canvas/double_click").toString() ==
            QStringLiteral("close");
    const QJsonArray depth =
            annotationConfig::jsonValue(
                    QStringLiteral("canvas/cuboid/default_depth_vector"))
                    .toArray();
    m_cuboidDepthVector =
            QPointF(depth.at(0).toDouble(), depth.at(1).toDouble());
    // Source label_widget._zoom_animation: 90 ms OutCubic towards the new
    // scale, applied around the cursor anchor on every frame.
    m_zoomAnimation.setDuration(90);
    m_zoomAnimation.setEasingCurve(QEasingCurve::OutCubic);
    connect(&m_zoomAnimation, &QVariantAnimation::valueChanged, this,
            [this](const QVariant& value) {
                applyZoom(value.toDouble(), m_zoomAnchorImage,
                          m_zoomAnchorViewport, true);
            });
    const auto command = [this](const QString& id, const QString& label,
                                const QList<QKeySequence>& keys,
                                const std::function<void()>& callback) {
        auto* action = new QAction(label, this);
        action->setObjectName("AnnotationCanvas_" + id);
        action->setShortcuts(keys);
        action->setShortcutContext(Qt::WidgetWithChildrenShortcut);
        action->setEnabled(false);
        addAction(action);
        connect(action, &QAction::triggered, this, callback);
        ecvKeySequences::instance().registerPluginCommand(
                QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling"),
                "annotation/canvas/" + id, action, tr("Annotation / Canvas"),
                tr("X-AnyLabeling Annotation"));
        return action;
    };
    auto* finish =
            command("finish", tr("Finish shape"),
                    {QKeySequence(Qt::Key_Return), QKeySequence(Qt::Key_Enter)},
                    [this]() { finishShape(); });
    auto* brushOperation = command(
            "brush-operation", tr("Toggle brush paint / erase"),
            {QKeySequence(Qt::Key_R)},
            [this]() { setBrushOperation(m_brushOperation == 1 ? 0 : 1); });
    QList<QAction*> rotations;
    const Qt::Key keys[] = {Qt::Key_Z, Qt::Key_X, Qt::Key_C, Qt::Key_V};
    const QStringList ids = {"rotate-large-positive", "rotate-small-positive",
                             "rotate-small-negative", "rotate-large-negative"};
    const QStringList labels = {tr("Rotate counterclockwise (large)"),
                                tr("Rotate counterclockwise (small)"),
                                tr("Rotate clockwise (small)"),
                                tr("Rotate clockwise (large)")};
    for (int i = 0; i < 4; ++i)
        rotations.append(command(
                ids[i], labels[i], {QKeySequence(keys[i])}, [this, i]() {
                    const double step = (i == 0 || i == 3)
                                                ? m_rotationLargeIncrement
                                                : m_rotationSmallIncrement;
                    rotateSelectedBy(i < 2 ? step : -step);
                    // A menu click has no key release to close the burst.
                    if (QApplication::activePopupWidget()) finishKeyboardEdit();
                }));
    const auto updateCommands = [this, finish, brushOperation, rotations]() {
        finish->setEnabled(m_creating);
        brushOperation->setEnabled(m_brushEditing);
        for (auto* rotation : rotations)
            rotation->setEnabled(m_tool == QStringLiteral("edit") &&
                                 !m_selectedIndices.isEmpty());
    };
    connect(this, &AnnotationCanvas::shapeSelected, this, updateCommands);
    connect(this, &AnnotationCanvas::shapesChanged, this, updateCommands);
    connect(this, &AnnotationCanvas::shapeFinished, this, updateCommands);
    connect(this, &AnnotationCanvas::creationCanceled, this, updateCommands);
    connect(this, &AnnotationCanvas::brushEditingChanged, this, updateCommands);
    connect(this, &AnnotationCanvas::toolChanged, this, updateCommands);
    updateCommands();
}

void AnnotationCanvas::rebuildDisplayImage() {
    if (m_image.isNull()) {
        m_displayImage = QImage();
        return;
    }

    const double brightness = m_brightness / 50.0;
    const double contrast = m_contrast / 50.0;
    if (brightness == 1.0 && contrast == 1.0) {
        m_displayImage = m_image;
        return;
    }

    // Null images were rejected above; older Qt cannot carry this format.
    if (m_image.format() == qtCompatQImageFormatGrayscale16()) {
        const int width = m_image.width();
        const int height = m_image.height();
        double mean = 0.0;
        for (int y = 0; y < height; ++y) {
            const auto* row =
                    reinterpret_cast<const quint16*>(m_image.constScanLine(y));
            for (int x = 0; x < width; ++x) mean += row[x];
        }
        mean /= std::max(1, width * height);
        m_displayImage =
                QImage(m_image.size(), qtCompatQImageFormatGrayscale16());
        for (int y = 0; y < height; ++y) {
            const auto* source =
                    reinterpret_cast<const quint16*>(m_image.constScanLine(y));
            auto* target =
                    reinterpret_cast<quint16*>(m_displayImage.scanLine(y));
            for (int x = 0; x < width; ++x) {
                float value = static_cast<float>(source[x]);
                value *= static_cast<float>(brightness * contrast);
                value += static_cast<float>(mean * brightness *
                                            (1.0 - contrast));
                target[x] = static_cast<quint16>(
                        std::max(0.0f, std::min(65535.0f, value)));
            }
        }
        return;
    }

    const QImage source = m_image.convertToFormat(QImage::Format_ARGB32);
    m_displayImage = QImage(source.size(), QImage::Format_ARGB32);
    // Pillow's RGB -> L conversion uses these fixed-point coefficients.
    // Keeping the conversion integer based is important at high contrast:
    // the display cache must agree with the source pixel values, not only
    // look visually similar.
    constexpr int redCoeff = 19595;
    constexpr int greenCoeff = 38470;
    constexpr int blueCoeff = 7471;
    qint64 graySum = 0;
    for (int y = 0; y < source.height(); ++y) {
        const auto* row =
                reinterpret_cast<const QRgb*>(source.constScanLine(y));
        for (int x = 0; x < source.width(); ++x) {
            const QRgb pixel = row[x];
            const auto brighten = [brightness](int channel) {
                return std::clamp(static_cast<int>(channel * brightness), 0,
                                  255);
            };
            const int r = brighten(qRed(pixel));
            const int g = brighten(qGreen(pixel));
            const int b = brighten(qBlue(pixel));
            graySum +=
                    (redCoeff * r + greenCoeff * g + blueCoeff * b + 32768) >>
                    16;
        }
    }
    const double mean = static_cast<double>(graySum) /
                        std::max(1, source.width() * source.height());
    const int grayValue =
            std::clamp(static_cast<int>(std::floor(mean + 0.5)), 0, 255);
    for (int y = 0; y < source.height(); ++y) {
        const auto* input =
                reinterpret_cast<const QRgb*>(source.constScanLine(y));
        auto* output = reinterpret_cast<QRgb*>(m_displayImage.scanLine(y));
        for (int x = 0; x < source.width(); ++x) {
            const QRgb pixel = input[x];
            const auto adjust = [brightness, contrast, grayValue](int channel) {
                const int bright = std::clamp(
                        static_cast<int>(channel * brightness), 0, 255);
                return static_cast<int>(std::floor(std::clamp(
                        bright * contrast + grayValue * (1.0 - contrast), 0.0,
                        255.0)));
            };
            output[x] = qRgba(adjust(qRed(pixel)), adjust(qGreen(pixel)),
                              adjust(qBlue(pixel)), qAlpha(pixel));
        }
    }
}

void AnnotationCanvas::setImage(const QImage& image) {
    clearRelations();
    clearMagicWand();
    clearPrompt();
    m_brushEditing = false;
    m_brushMask = QImage();
    m_brushHistory.clear();
    m_brushRedo.clear();
    setBrushPolygonMode(false);
    m_image = image;
    m_brightness = 50;
    m_contrast = 50;
    rebuildDisplayImage();
    m_compareImage = QImage();
    m_shapes.clear();
    m_selected = -1;
    m_selectedIndices.clear();
    m_creating = false;
    m_dragging = m_rotating = false;
    m_boxSelecting = m_vertexErasing = m_keyboardEditing = false;
    m_boxSelectRect = QRectF();
    m_rotationReleasePending = false;
    m_dragFace = annotationCuboid::Face::None;
    m_hoverShape = m_hoverVertex = -1;
    m_pan = QPointF();
    fitImage();
}

void AnnotationCanvas::setShapeOpacity(int value) {
    const int clamped = std::max(0, std::min(100, value));
    if (m_shapeOpacity == clamped) return;
    m_shapeOpacity = clamped;
    update();
    emit displayAdjustmentChanged();
}

void AnnotationCanvas::setMaskOpacity(int value) {
    const int clamped = std::clamp(value, 0, 255);
    if (m_maskOpacity == clamped) return;
    m_maskOpacity = clamped;
    update();
}

void AnnotationCanvas::setMagicWandOptions(int threshold,
                                           double dragSensitivity,
                                           double luminanceWeight) {
    m_magicDefaultThreshold = std::clamp(threshold, 0, 255);
    m_magicDragSensitivity = std::max(0.1, dragSensitivity);
    m_magicLuminanceWeight = std::clamp(luminanceWeight, 0.0, 1.0);
}

void AnnotationCanvas::setMagicWandOpacity(double opacity) {
    m_magicOpacity = std::clamp(opacity, 0.0, 1.0);
    update();
}

void AnnotationCanvas::setGridOptions(bool enabled,
                                      int size,
                                      const QString& color,
                                      int opacity,
                                      bool labels) {
    m_gridEnabled = enabled;
    m_gridSize = std::clamp(size, 5, 1000);
    m_gridColor = QColor(color);
    if (!m_gridColor.isValid()) m_gridColor = Qt::white;
    m_gridOpacity = std::clamp(opacity, 0, 100);
    m_gridLabels = labels;
    update();
}

void AnnotationCanvas::setAttributeFontSize(int size) {
    m_attributeFontSize = std::clamp(size, 6, 48);
    update();
}

void AnnotationCanvas::setWheelNavigationMode(const QString& mode) {
    m_wheelNavigationMode = mode == QStringLiteral("traditional")
                                    ? QStringLiteral("traditional")
                                    : QStringLiteral("direct");
    // Switching to traditional navigation drops the free pan.
    if (!m_image.isNull()) {
        updateTransform();
        constrainPan();
        emit viewChanged();
        update();
    }
}

void AnnotationCanvas::setMagicWandSimplifyEpsilon(double epsilon) {
    m_magicSimplifyEpsilon = std::clamp(epsilon, 0.0, 100.0);
}

void AnnotationCanvas::setWheelRectangleEditing(bool enabled,
                                                double adjustStep,
                                                double scaleStep) {
    m_wheelRectangleEditing = enabled;
    m_wheelAdjustStep = std::clamp(adjustStep, 0.1, 50.0);
    m_wheelScaleStep = std::clamp(scaleStep, 0.001, 1.0);
}

void AnnotationCanvas::setBrushPointDistance(double distance) {
    m_brushPointDistance = std::max(0.0, distance);
}

void AnnotationCanvas::setBrushHistoryLimits(int maxSteps, int maxMemoryMb) {
    m_brushMaxUndoSteps = std::clamp(maxSteps, 1, 1000);
    m_brushMaxUndoMemoryMb = std::clamp(maxMemoryMb, 1, 4096);
}

void AnnotationCanvas::setRotationIncrements(double largeDegrees,
                                             double smallDegrees) {
    m_rotationLargeIncrement = std::clamp(largeDegrees, 0.01, 45.0);
    m_rotationSmallIncrement = std::clamp(smallDegrees, 0.01, 10.0);
}

bool AnnotationCanvas::resetRotationWithinBounds(AnnotationShape& shape,
                                                 int imageWidth,
                                                 int imageHeight) {
    if (shape.type != QStringLiteral("rotation") || shape.points.size() != 4)
        return false;
    const double width = double(imageWidth - 1);
    const double height = double(imageHeight - 1);
    double minX = shape.points.first().x(), maxX = minX;
    double minY = shape.points.first().y(), maxY = minY;
    for (const QPointF& point : shape.points) {
        minX = std::min(minX, point.x());
        maxX = std::max(maxX, point.x());
        minY = std::min(minY, point.y());
        maxY = std::max(maxY, point.y());
    }
    if (minX >= 0.0 && maxX <= width && minY >= 0.0 && maxY <= height)
        return false;

    double left = std::max(0.0, minX), right = std::min(width, maxX);
    double top = std::max(0.0, minY), bottom = std::min(height, maxY);
    // A box entirely beyond one edge keeps its size against that edge.
    if (right <= left) {
        const double boxWidth = std::min(width, maxX - minX);
        left = std::max(0.0, std::min(width - boxWidth, minX));
        right = left + boxWidth;
    }
    if (bottom <= top) {
        const double boxHeight = std::min(height, maxY - minY);
        top = std::max(0.0, std::min(height - boxHeight, minY));
        bottom = top + boxHeight;
    }
    // Axis-aligned corners: the exported direction derives from points[0] ->
    // points[1], which is 0 like the source direction reset.
    shape.points = {QPointF(left, top), QPointF(right, top),
                    QPointF(right, bottom), QPointF(left, bottom)};
    return true;
}

void AnnotationCanvas::resetRotationWithinBounds(AnnotationShape& shape) const {
    if (m_resetOutOfBoundsRotation && !m_image.isNull())
        resetRotationWithinBounds(shape, m_image.width(), m_image.height());
}

void AnnotationCanvas::setCuboidDefaults(const QPointF& depthVector,
                                         double minDepth) {
    m_cuboidDepthVector = depthVector;
    m_cuboidMinDepth = std::max(0.0, minDepth);
}

void AnnotationCanvas::setShapeStyle(int pointSize, double lineWidth) {
    m_shapePointSize = std::clamp(pointSize, 1, 64);
    m_shapeLineWidth = std::clamp(lineWidth, 0.5, 32.0);
    update();
}

void AnnotationCanvas::setHitEpsilon(double epsilon) {
    m_hitEpsilon = std::clamp(epsilon, 0.5, 100.0);
}

void AnnotationCanvas::setShapeColorMode(ShapeColorMode mode) {
    m_shapeColorMode = mode;
    update();
}

void AnnotationCanvas::setDefaultShapeColor(const QColor& color) {
    if (color.isValid()) m_defaultShapeColor = color;
    update();
}

void AnnotationCanvas::setShiftAutoShapeColor(int shift) {
    m_shiftAutoShapeColor = shift;
    update();
}

void AnnotationCanvas::setLabelOrder(const QStringList& labels) {
    m_labelColorIds.clear();
    for (const QString& label : labels)
        if (!m_labelColorIds.contains(label))
            m_labelColorIds.insert(label, m_labelColorIds.size() + 1);
    update();
}

void AnnotationCanvas::setShapeStyleColors(const QColor& line,
                                           const QColor& fill,
                                           const QColor& vertex,
                                           const QColor& selectLine,
                                           const QColor& selectFill,
                                           const QColor& hoverVertex) {
    if (line.isValid()) m_lineColor = line;
    if (fill.isValid()) m_fillColor = fill;
    if (vertex.isValid()) m_vertexFillColor = vertex;
    if (selectLine.isValid()) m_selectLineColor = selectLine;
    if (selectFill.isValid()) m_selectFillColor = selectFill;
    if (hoverVertex.isValid()) m_hoverVertexFillColor = hoverVertex;
    update();
}

QImage AnnotationCanvas::tintedSilhouette(const QImage& mask,
                                          const QColor& color,
                                          QImage& cache,
                                          quint64& sourceKey,
                                          QColor& cacheColor) const {
    if (!cache.isNull() && sourceKey == mask.cacheKey() && cacheColor == color)
        return cache;
    const QImage alpha = mask.convertToFormat(QImage::Format_Alpha8);
    if (alpha.isNull()) return QImage();
    QImage binarized = alpha;
    // The source renders (mask > 0) * 255 and fills the silhouette with
    // the shape line color at mask_opacity; stored semi-transparent pixels
    // do not survive compositing.
    for (int y = 0; y < binarized.height(); ++y) {
        uchar* line = binarized.scanLine(y);
        for (int x = 0; x < binarized.width(); ++x) line[x] = line[x] ? 255 : 0;
    }
    QImage out(mask.size(), QImage::Format_ARGB32_Premultiplied);
    QColor fill = color;
    fill.setAlpha(255);
    out.fill(fill);
    QPainter painter(&out);
    painter.setCompositionMode(QPainter::CompositionMode_DestinationIn);
    painter.drawImage(0, 0, binarized);
    painter.end();
    cache = out;
    sourceKey = mask.cacheKey();
    cacheColor = color;
    return out;
}

QImage AnnotationCanvas::shapeSilhouette(const AnnotationShape& shape,
                                         const QColor& color) const {
    return tintedSilhouette(shape.mask, color, shape.displaySilhouette,
                            shape.displaySilhouetteSource,
                            shape.displaySilhouetteColor);
}

QColor AnnotationCanvas::effectiveLineColor(const AnnotationShape& shape,
                                            bool selected) const {
    if (selected) return m_selectLineColor;
    if (m_lineColor != annotationConfig::color("shape/line_color"))
        return m_lineColor;
    if (shape.label == QStringLiteral("AUTOLABEL_ADD"))
        return QColor(144, 238, 144);
    if (shape.label == QStringLiteral("AUTOLABEL_REMOVE"))
        return QColor(255, 182, 193);
    if (shape.extra.value(QStringLiteral("acloudviewer_color")).isArray())
        return annotationShapeColor(shape.label, shape.extra);
    if (m_shapeColorMode == ShapeColorMode::Manual) return m_defaultShapeColor;
    const int index = m_labelColorIds.value(shape.label, 1);
    return annotationLabelColor(index + m_shiftAutoShapeColor);
}

void AnnotationCanvas::setCrosshair(bool visible,
                                    double width,
                                    const QColor& color,
                                    double opacity) {
    m_crosshairVisible = visible;
    m_crosshairWidth = std::clamp(width, 0.5, 16.0);
    if (color.isValid()) m_crosshairColor = color;
    m_crosshairOpacity = std::clamp(opacity, 0.0, 1.0);
    update();
}

void AnnotationCanvas::setBrightness(int value) {
    setBrightnessContrast(value, m_contrast);
}

void AnnotationCanvas::setContrast(int value) {
    setBrightnessContrast(m_brightness, value);
}

void AnnotationCanvas::setBrightnessContrast(int brightness, int contrast) {
    const int clampedBrightness = std::max(0, std::min(150, brightness));
    const int clampedContrast = std::max(0, std::min(150, contrast));
    if (m_brightness == clampedBrightness && m_contrast == clampedContrast)
        return;
    m_brightness = clampedBrightness;
    m_contrast = clampedContrast;
    rebuildDisplayImage();
    update();
    emit displayAdjustmentChanged();
}

void AnnotationCanvas::setCompareImage(const QImage& image) {
    m_compareImage = image;
    m_compareSplit = 0.5;
    update();
}

void AnnotationCanvas::clearCompareImage() {
    m_compareImage = QImage();
    m_compareSplit = 0.5;
    update();
}

void AnnotationCanvas::setCompareSplit(double split) {
    m_compareSplit = std::max(0.0, std::min(1.0, split));
    update();
}

void AnnotationCanvas::setRelations(const QJsonArray& relations) {
    m_relations = relations;
    m_highlightedRelation = m_selectedRelation = -1;
    update();
}

void AnnotationCanvas::clearRelations() {
    if (m_relations.isEmpty() && m_highlightedRelation < 0 &&
        m_selectedRelation < 0)
        return;
    m_relations = QJsonArray();
    m_highlightedRelation = m_selectedRelation = -1;
    update();
}

void AnnotationCanvas::setHighlightedRelation(int row) {
    m_highlightedRelation = row;
    update();
}

bool AnnotationCanvas::relationGeometry(int row,
                                        QPointF* start,
                                        QPointF* end,
                                        QPointF* control,
                                        QColor* color) const {
    if (row < 0 || row >= m_relations.size()) return false;
    const QJsonObject edge = m_relations.at(row).toObject();
    const int from = edge.value(QStringLiteral("subject_index")).toInt(-1);
    const int to = edge.value(QStringLiteral("object_index")).toInt(-1);
    if (from < 0 || to < 0 || from >= m_shapes.size() ||
        to >= m_shapes.size() || from == to || !m_shapes[from].visible ||
        !m_shapes[to].visible || m_shapes[from].points.isEmpty() ||
        m_shapes[to].points.isEmpty())
        return false;
    *start = QPolygonF(m_shapes[from].points).boundingRect().center();
    *end = QPolygonF(m_shapes[to].points).boundingRect().center();
    const QPointF delta = *end - *start;
    const double length = std::hypot(delta.x(), delta.y());
    if (length < 1.0) return false;
    // Bow each edge by a row-dependent amount so parallel edges between the
    // same objects stay distinguishable.
    const QPointF normal(-delta.y() / length, delta.x() / length);
    *control = (*start + *end) * 0.5 +
               normal * ((18.0 + 8.0 * (row % 3)) / m_scale);
    *color = effectiveLineColor(m_shapes[from], false);
    return true;
}

QRectF AnnotationCanvas::relationLabelRect(int row) const {
    if (!m_showLabels) return QRectF();
    QPointF start, end, control;
    QColor color;
    if (!relationGeometry(row, &start, &end, &control, &color)) return QRectF();
    const QJsonObject edge = m_relations.at(row).toObject();
    const QString text =
            edge.value(QStringLiteral("predicate")).toString() +
            QStringLiteral(" ") +
            QString::number(edge.value(QStringLiteral("score")).toDouble(), 'f',
                            2);
    const QPointF mid = 0.25 * start + 0.5 * control + 0.25 * end;
    const QPointF anchor = m_origin + mid * m_scale;
    const QRectF box =
            QRectF(fontMetrics().boundingRect(text)).adjusted(-5, -3, 5, 3);
    return QRectF(anchor.x() - box.width() / 2, anchor.y() - box.height() / 2,
                  box.width(), box.height());
}

int AnnotationCanvas::relationLabelAt(const QPointF& widgetPoint) const {
    // Topmost chip wins, mirroring the source reversed-layout hit test.
    for (int row = m_relations.size() - 1; row >= 0; --row)
        if (relationLabelRect(row).adjusted(-5, -5, 5, 5).contains(widgetPoint))
            return row;
    return -1;
}

void AnnotationCanvas::setShapes(const QVector<AnnotationShape>& shapes) {
    m_relations = QJsonArray();
    m_highlightedRelation = m_selectedRelation = -1;
    m_brushEditing = false;
    m_brushMask = QImage();
    m_brushHistory.clear();
    m_brushRedo.clear();
    m_shapes = shapes;
    for (const AnnotationShape& shape : shapes)
        if (!m_labelColorIds.contains(shape.label))
            m_labelColorIds.insert(shape.label, m_labelColorIds.size() + 1);
    m_selected = -1;
    m_selectedIndices.clear();
    m_creating = false;
    m_dragging = m_rotating = false;
    m_boxSelecting = m_vertexErasing = m_keyboardEditing = false;
    m_boxSelectRect = QRectF();
    m_rotationReleasePending = false;
    m_dragFace = annotationCuboid::Face::None;
    m_hoverShape = m_hoverVertex = -1;
    update();
}

QImage AnnotationCanvas::renderVisualizationImage(
        const QVector<AnnotationShape>& shapes) const {
    const QImage source = m_displayImage.isNull() ? m_image : m_displayImage;
    return renderVisualizationImage(source, shapes, visualizationOptions());
}

AnnotationCanvas::VisualizationOptions AnnotationCanvas::visualizationOptions()
        const {
    return {m_showLabels,  m_showScores,  m_showGroups,
            m_showTexts,   m_showMasks,   m_showShapes,
            m_showLinking, m_showDegrees, m_showAttributes};
}

QImage AnnotationCanvas::renderVisualizationImage(
        const QImage& source,
        const QVector<AnnotationShape>& shapes,
        const VisualizationOptions& options) const {
    if (source.isNull()) return {};
    QImage result = source.convertToFormat(QImage::Format_ARGB32_Premultiplied);
    QPainter painter(&result);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);

    if (options.showLinking) paintLinking(painter, shapes, 1.0);
    if (options.showMasks) {
        painter.save();
        painter.setOpacity(m_shapeOpacity / 100.0);
        for (const AnnotationShape& shape : shapes)
            if (shape.visible)
                drawGeometryMask(painter, shape,
                                 effectiveLineColor(shape, false),
                                 m_shapeLineWidth, m_maskOpacity, true);
        painter.restore();
    }
    for (const AnnotationShape& shape : shapes) {
        if (!shape.visible || (shape.points.isEmpty() && shape.mask.isNull()))
            continue;
        if (options.showMasks && !shape.mask.isNull()) {
            painter.save();
            // Source compositing: binary silhouette in the shape color at
            // the mask opacity, not a multiplication of stored alpha.
            painter.setOpacity(m_shapeOpacity / 100.0 * m_maskOpacity / 255.0);
            painter.drawImage(
                    QPointF(0, 0),
                    shapeSilhouette(shape, effectiveLineColor(shape, false)));
            painter.restore();
        }
        if (options.showShapes && !shape.points.isEmpty()) {
            const QColor color = effectiveLineColor(shape, false);
            painter.setPen(
                    annotationOutlinePen(shape, color, m_shapeLineWidth));
            // Export has no selected or hovered shapes, as upstream does.
            painter.setBrush(Qt::NoBrush);
            QPainterPath path;
            path.moveTo(shape.points.first());
            if (shape.type == QStringLiteral("circle") &&
                shape.points.size() >= 2) {
                painter.drawEllipse(circleBounds(shape));
            } else if (shape.type == QStringLiteral("point")) {
                // The vertex marker is painted below with its fill color.
            } else if (isCuboid(shape)) {
                drawCuboid(painter, shape.points);
            } else {
                for (int i = 1; i < shape.points.size(); ++i)
                    path.lineTo(shape.points[i]);
                if (closedType(shape.type) && shape.points.size() > 2)
                    path.closeSubpath();
                painter.drawPath(path);
            }
        }
        if (shape.points.isEmpty()) continue;
        if (options.showShapes &&
            (shape.type == QStringLiteral("point") ||
             shape.type == QStringLiteral("quadrilateral") ||
             shape.type == QStringLiteral("line") ||
             shape.type == QStringLiteral("linestrip"))) {
            painter.save();
            const QColor color = effectiveLineColor(shape, false);
            painter.setPen(
                    annotationOutlinePen(shape, color, m_shapeLineWidth));
            painter.setBrush(color);
            const int count = shape.type == QStringLiteral("linestrip")
                                      ? shape.points.size()
                                      : 1;
            for (int i = 0; i < count; ++i)
                drawAnnotationVertex(painter, shape, shape.points[i],
                                     m_shapePointSize / 2.0);
            painter.restore();
        }
        if (options.showShapes || options.showDegrees)
            drawRotationDirection(painter, shape, 1.0, m_shapePointSize,
                                  options.showDegrees);
    }
    drawAnnotationLabels(painter, *this, shapes, options, result.rect(),
                         m_shapeLineWidth);
    if (options.showAttributes)
        for (const auto& shape : shapes)
            if (shape.visible)
                drawAnnotationAttributes(painter, shape, m_attributeFontSize,
                                         result.rect());
    if (options.showGroups) paintGroups(painter, shapes, 1.0);
    painter.end();
    return result;
}

void AnnotationCanvas::setShapeDescription(int index,
                                           const QString& description) {
    if (index < 0 || index >= m_shapes.size()) return;
    m_shapes[index].extra.insert(QStringLiteral("description"), description);
}

void AnnotationCanvas::setShapeId(int index, const QString& id) {
    if (index < 0 || index >= m_shapes.size()) return;
    m_shapes[index].extra.insert(QStringLiteral("shape_id"), id);
}

void AnnotationCanvas::setShapeExtra(int index,
                                     const QString& key,
                                     const QJsonValue& value) {
    if (index < 0 || index >= m_shapes.size()) return;
    if (value.isUndefined())
        m_shapes[index].extra.remove(key);
    else
        m_shapes[index].extra.insert(key, value);
    update();
}

void AnnotationCanvas::setShapeRecognition(int index,
                                           const QString& description,
                                           double score,
                                           const QString& language) {
    if (index < 0 || index >= m_shapes.size()) return;
    m_shapes[index].extra.insert(QStringLiteral("description"), description);
    m_shapes[index].extra.insert(QStringLiteral("score"), score);
    m_shapes[index].extra.insert(QStringLiteral("language"), language);
    update();
}

void AnnotationCanvas::setTool(const QString& type) {
    finishKeyboardEdit();
    finishRotationDrag();
    cancelBoxSelection();
    if (m_brushEditing) setBrushEditing(false);
    if (m_creating) cancelShape();
    clearMagicWand();
    m_promptBoxDragging = false;
    m_tool = type;
    if (!type.startsWith(QStringLiteral("sam_"))) setAutoDecode(false);
    // Upstream set_editing leaves brush polygon mode with the edit tool.
    if (type == QStringLiteral("edit")) setBrushPolygonMode(false);
    emit toolChanged();
    setCursor(type == QStringLiteral("edit") ? Qt::ArrowCursor
                                             : Qt::CrossCursor);
    update();
}

AnnotationPrompt AnnotationCanvas::prompt() const {
    AnnotationPrompt result;
    for (const auto& mark : m_promptMarks) {
        const bool positive = mark.label == QLatin1String("AUTOLABEL_ADD");
        if (mark.type == QLatin1String("point"))
            (positive ? result.positive : result.negative)
                    .append(mark.points[0]);
        else if (positive) {
            result.box = QRectF(mark.points[0], mark.points[2]).normalized();
            result.useBox = true;
            result.exemplarBoxes.append(result.box);
        }
    }
    result.label = m_label.isEmpty() ? tr("object") : m_label;
    return result;
}

void AnnotationCanvas::setAutoDecode(bool enabled) {
    if (m_autoDecode == enabled) return;
    m_autoDecode = enabled;
    if (!m_autoDecodeTimer) {
        m_autoDecodeTimer = new QTimer(this);
        m_autoDecodeTimer->setSingleShot(true);
        m_autoDecodeTimer->setInterval(100);
        connect(m_autoDecodeTimer, &QTimer::timeout, this, [this] {
            if (!m_autoDecode || m_promptMarks.isEmpty() ||
                (m_tool != QLatin1String("sam_point") &&
                 m_tool != QLatin1String("sam_negative_point")))
                return;
            // Keep the latest pointer position while the worker completes.
            // Do not invalidate every result during a continuous mouse move.
            if (m_promptInferenceRunning) {
                m_autoDecodeTimer->start();
                return;
            }
            if (m_promptMarks.size() >= 42) m_promptMarks.removeFirst();
            AnnotationShape mark;
            mark.type = QStringLiteral("point");
            mark.label = m_tool == QLatin1String("sam_point")
                                 ? QStringLiteral("AUTOLABEL_ADD")
                                 : QStringLiteral("AUTOLABEL_REMOVE");
            mark.points = {m_autoDecodePosition};
            m_promptMarks.append(mark);
            emit promptChanged();
            update();
        });
    }
    if (!enabled) m_autoDecodeTimer->stop();
    emit autoDecodeChanged(enabled);
}

void AnnotationCanvas::clearPrompt() {
    setAutoDecode(false);
    m_promptMarks.clear();
    m_promptBoxDragging = false;
    emit promptChanged();
    update();
}

void AnnotationCanvas::undoLastPoint() {
    if (!m_creating || m_shapes.isEmpty()) return;
    AnnotationShape& shape = m_shapes.last();
    if (shape.points.size() <= 1) {
        cancelShape();
        return;
    }
    shape.points.removeLast();
    m_last = shape.points.last();
    emit shapesChanged();
    update();
}

void AnnotationCanvas::addPointToEdge() {
    const int index = m_selected;
    if (index < 0 || index >= m_shapes.size() ||
        m_shapes[index].points.size() < 2 || m_shapes[index].locked ||
        m_shapes[index].type == QStringLiteral("cuboid"))
        return;
    AnnotationShape& shape = m_shapes[index];
    int bestEdge = -1;
    qreal bestDistance = std::numeric_limits<qreal>::max();
    const int edgeCount = shape.points.size() > 2 ? shape.points.size()
                                                  : shape.points.size() - 1;
    for (int i = 0; i < edgeCount; ++i) {
        const QPointF a = shape.points.at(i);
        const QPointF b = shape.points.at((i + 1) % shape.points.size());
        const QLineF edge(a, b);
        const QPointF v = b - a;
        const qreal len2 = QPointF::dotProduct(v, v);
        const qreal t =
                len2 > 0.0
                        ? std::clamp(QPointF::dotProduct(m_hover - a, v) / len2,
                                     qreal(0), qreal(1))
                        : 0.0;
        const QPointF projection = a + t * v;
        const qreal distance = QLineF(m_hover, projection).length();
        if (distance < bestDistance) {
            bestDistance = distance;
            bestEdge = i;
        }
    }
    if (bestEdge < 0) return;
    shape.points.insert(bestEdge + 1, m_hover);
    emit shapesChanged();
    update();
}

void AnnotationCanvas::removeSelectedPoint() {
    if (m_selected < 0 || m_selected >= m_shapes.size() ||
        m_shapes[m_selected].locked ||
        m_shapes[m_selected].type == QStringLiteral("cuboid"))
        return;
    AnnotationShape& shape = m_shapes[m_selected];
    if (shape.points.size() <=
        (shape.type == QStringLiteral("polygon") ? 3 : 1))
        return;
    int best = -1;
    qreal distance = std::numeric_limits<qreal>::max();
    for (int i = 0; i < shape.points.size(); ++i) {
        const qreal d = QLineF(shape.points.at(i), m_hover).length();
        if (d < distance) {
            distance = d;
            best = i;
        }
    }
    if (best < 0) return;
    shape.points.removeAt(best);
    emit shapesChanged();
    update();
}

void AnnotationCanvas::removeLastPromptPoint(bool negative) {
    const QString label = negative ? QStringLiteral("AUTOLABEL_REMOVE")
                                   : QStringLiteral("AUTOLABEL_ADD");
    for (int i = m_promptMarks.size() - 1; i >= 0; --i) {
        if (m_promptMarks[i].type == QLatin1String("point") &&
            m_promptMarks[i].label == label) {
            m_promptMarks.removeAt(i);
            break;
        }
    }
    emit promptChanged();
    update();
}

void AnnotationCanvas::selectShape(int index) {
    setSelectedShapes(index >= 0 ? QVector<int>{index} : QVector<int>{});
}

void AnnotationCanvas::setSelectedShapes(const QVector<int>& indices) {
    QSet<int> next;
    int primary = -1;
    for (int index : indices) {
        if (index < 0 || index >= m_shapes.size()) continue;
        next.insert(index);
        primary = index;
    }
    if (m_brushEditing && (primary != m_brushTarget || next.size() != 1))
        return;
    if (m_selectedIndices == next && m_selected == primary) return;
    m_selectedIndices = next;
    m_selected = primary;
    emit shapeSelected(m_selected);
    update();
}

void AnnotationCanvas::deleteSelected() {
    if (m_selectedIndices.isEmpty()) return;
    QVector<int> rows;
    for (int row : m_selectedIndices) {
        if (row < 0 || row >= m_shapes.size() || m_shapes[row].locked) return;
        rows.append(row);
    }
    std::sort(rows.begin(), rows.end(), std::greater<int>());
    emit editStarted();
    for (int row : rows) m_shapes.removeAt(row);
    m_selected = -1;
    m_selectedIndices.clear();
    emit shapeSelected(-1);
    emit shapesChanged();
    update();
}

void AnnotationCanvas::discardLastShape() {
    if (m_shapes.isEmpty()) return;
    m_shapes.removeLast();
    m_creating = false;
    selectShape(-1);
    update();
}

void AnnotationCanvas::fitImage() {
    if (m_image.isNull()) return;
    // Source scale_fit_window: a 2 px margin so no scrollbar appears, and
    // the image fits the limiting axis.
    const double w1 = std::max(1, width() - 2);
    const double h1 = std::max(1, height() - 2);
    // w1/w2 when w2/h2 >= w1/h1, else h1/h2 (the limiting axis).
    const double fit = h1 / m_image.height() >= w1 / m_image.width()
                               ? w1 / m_image.width()
                               : h1 / m_image.height();
    m_zoomMode = ZoomMode::FitWindow;
    // Source adjust_scale: the fit modes cancel a running zoom animation.
    m_zoomAnimation.stop();
    applyZoom(int(100 * fit), QPointF(), QPointF(), false);
}

void AnnotationCanvas::fitWidth() {
    if (m_image.isNull()) return;
    m_zoomMode = ZoomMode::FitWidth;
    m_zoomAnimation.stop();
    applyZoom(int(100 * (std::max(1, width() - 2) / double(m_image.width()))),
              QPointF(), QPointF(), false);
}

void AnnotationCanvas::zoomOriginal() {
    if (m_image.isNull()) return;
    // Source zoom_org: set_zoom(100).
    setZoomFactor(1.0);
}

void AnnotationCanvas::zoomBy(double increment) {
    double value = m_zoom * 100.0 * increment;
    value = increment > 1 ? std::ceil(value) : std::floor(value);
    setZoomFactor(value / 100.0);
}

void AnnotationCanvas::setZoomFactor(double scale) {
    if (m_image.isNull()) return;
    m_zoomMode = ZoomMode::Manual;
    // Source set_zoom stops a running animation; _apply_zoom itself never
    // does, so the animation's own frame callback must not cancel it.
    m_zoomAnimation.stop();
    applyZoom(scale * 100.0, QPointF(), QPointF(), false);
}

void AnnotationCanvas::setZoomFactor(double scale, const QPointF& imageAnchor) {
    if (m_image.isNull()) return;
    // Source set_zoom(value, pos): the image point keeps its viewport
    // position while the scale changes.
    m_zoomMode = ZoomMode::Manual;
    m_zoomAnimation.stop();
    updateTransform();
    applyZoom(scale * 100.0, imageAnchor, m_origin + imageAnchor * m_zoom,
              true);
}

void AnnotationCanvas::zoomRequest(int delta, const QPointF& viewportPos) {
    if (delta == 0 || m_image.isNull()) return;
    // Rapid wheel events accumulate on the pending end value so alternating
    // deltas return to exactly the starting scale.
    double value = m_zoomAnimation.state() == QAbstractAnimation::Running
                           ? m_zoomAnimation.endValue().toDouble()
                           : m_zoom * 100.0;
    m_zoomAnimation.stop();
    value *= std::pow(1.1, std::clamp(delta, -12000, 12000) / 120.0);
    value = std::clamp(value, 10.0, 1000.0);
    m_zoomMode = ZoomMode::Manual;
    m_zoomAnchorImage = toImage(viewportPos);
    m_zoomAnchorViewport = viewportPos;
    m_zoomAnimation.setStartValue(m_zoom * 100.0);
    m_zoomAnimation.setEndValue(value);
    emit viewChanged();
    m_zoomAnimation.start();
}

void AnnotationCanvas::applyZoom(double value,
                                 const QPointF& anchorImage,
                                 const QPointF& anchorViewport,
                                 bool anchored) {
    // Source _apply_zoom never touches the zoom animation: the animation's
    // frame callback routes through here (zoom_request) and set_zoom /
    // adjust_scale stop it at their own entry.
    value = std::clamp(value, 10.0, 1000.0);
    const QPointF viewport =
            anchored ? anchorViewport : QPointF(width() / 2.0, height() / 2.0);
    // Source _apply_zoom: without an explicit anchor the image point under
    // the viewport center is taken with the transform in force before the
    // scale changes, so the pan accumulates instead of being reset.
    updateTransform();
    const QPointF anchor = anchored ? anchorImage : toImage(viewport);
    m_zoom = value / 100.0;
    m_pan = QPointF();
    updateTransform();
    // Fit modes start from a zero pan (source adjust_scale); an anchored or
    // centered zoom keeps the anchor at its viewport position.
    if (anchored || m_zoomMode == ZoomMode::Manual)
        m_pan = viewport - (m_origin + anchor * m_zoom);
    constrainPan();
    emit viewChanged();
    update();
}

void AnnotationCanvas::panBy(const QPointF& delta) {
    if (m_image.isNull()) return;
    m_zoomAnimation.stop();
    m_zoomMode = ZoomMode::Manual;
    m_pan += delta;
    constrainPan();
    emit viewChanged();
    update();
}

void AnnotationCanvas::constrainPan() {
    if (m_wheelNavigationMode != QStringLiteral("traditional")) return;
    // The image must cover the viewport on an axis; otherwise it is centered.
    const double spareX = m_image.width() * m_zoom - width();
    const double spareY = m_image.height() * m_zoom - height();
    m_pan.setX(spareX >= 0 ? std::clamp(m_pan.x(), -spareX / 2.0, spareX / 2.0)
                           : 0.0);
    m_pan.setY(spareY >= 0 ? std::clamp(m_pan.y(), -spareY / 2.0, spareY / 2.0)
                           : 0.0);
}

void AnnotationCanvas::restorePanCursor() {
    // Source _restore_space_pan_cursor.
    if (m_spaceHeld)
        setCursor(Qt::OpenHandCursor);
    else if (drawing())
        setCursor(Qt::CrossCursor);
    else
        setCursor(Qt::ArrowCursor);
}

void AnnotationCanvas::prepareRightClick(const QPointF& point,
                                         bool multipleSelectionMode) {
    // Source _prepare_right_click: an empty selection, or a hovered shape
    // outside it, selects what is under the cursor first.
    int vertex = -1;
    const int index = hitShape(point, &vertex);
    if (!m_selectedIndices.isEmpty() &&
        (index < 0 || m_selectedIndices.contains(index))) {
        m_prevPoint = point;
        return;
    }
    QVector<int> selected;
    if (multipleSelectionMode && index >= 0)
        selected = m_selectedIndices.values().toVector();
    if (index >= 0) {
        if (!selected.contains(index)) selected.append(index);
    } else if (m_showGroups) {
        const int groupId = hitGroup(point);
        for (int row = 0; row < m_shapes.size(); ++row) {
            const QJsonValue memberGroup =
                    m_shapes[row].extra.value(QStringLiteral("group_id"));
            if (memberGroup.isDouble() && memberGroup.toInt() == groupId)
                selected.append(row);
        }
    }
    setSelectedShapes(selected);
    // Source select_shape_point: the move offsets follow the new selection
    // and the pressed point.
    QVector<AnnotationShape*> shapes;
    for (int row : selected)
        if (row >= 0 && row < m_shapes.size()) shapes.append(&m_shapes[row]);
    calculateMoveOffsets(shapes, point);
}

void AnnotationCanvas::commitShapesCopy(bool copy) {
    // Source end_move.
    if (!m_shapesCopy.isEmpty()) {
        if (copy) {
            QVector<int> selected;
            for (AnnotationShape& shape : m_shapesCopy) {
                shape.locked = false;
                shape.extra.remove(QStringLiteral("shape_id"));
                m_shapes.append(shape);
                selected.append(m_shapes.size() - 1);
            }
            setSelectedShapes(selected);
        } else {
            int row = 0;
            for (int index : m_selectedIndices) {
                if (index < 0 || index >= m_shapes.size() ||
                    row >= m_shapesCopy.size())
                    continue;
                m_shapes[index].points = m_shapesCopy[row].points;
                ++row;
            }
        }
        for (int index : m_selectedIndices)
            if (index >= 0 && index < m_shapes.size())
                resetRotationWithinBounds(m_shapes[index]);
    }
    m_shapesCopy.clear();
    restorePanCursor();
    update();
    emit shapesChanged();
}

void AnnotationCanvas::cancelShapesCopy() {
    if (m_shapesCopy.isEmpty()) return;
    m_shapesCopy.clear();
    restorePanCursor();
    update();
}

bool AnnotationCanvas::event(QEvent* event) {
    // Source mouseReleaseEvent: a right drag pans the view and returns before
    // the menu popup. The window opens the menu through
    // Qt::CustomContextMenu, which QWidget::event() emits without calling
    // contextMenuEvent(), so the drag suppression has to run here.
    if (event->type() == QEvent::ContextMenu && m_suppressContextMenu) {
        event->setAccepted(true);
        return true;
    }
    return QWidget::event(event);
}

void AnnotationCanvas::zoomToRect(const QRectF& imageRect,
                                  double widthDivisor) {
    if (m_image.isNull() || widthDivisor <= 0.0) return;
    // Source review zoom: min(1000%, viewportWidth /
    // (zoom_scale * label_width)), with a 30px minimum label width so
    // tiny shapes and points stay visible.
    const double labelWidth = std::max(imageRect.width(), 30.0);
    const double pixelScale =
            std::min(10.0, (width() - 2.0) / (widthDivisor * labelWidth));
    setZoomFactor(pixelScale);
    m_pan = QPointF();
    navigateTo(QPointF(imageRect.center().x() / m_image.width(),
                       imageRect.center().y() / m_image.height()));
}

void AnnotationCanvas::setFillDrawing(bool enabled) {
    if (m_fillDrawing == enabled) return;
    m_fillDrawing = enabled;
    update();
}

void AnnotationCanvas::setShowShapes(bool visible) {
    if (m_showShapes == visible) return;
    m_showShapes = visible;
    update();
}

void AnnotationCanvas::setShowMasks(bool visible) {
    if (m_showMasks == visible) return;
    m_showMasks = visible;
    update();
}

void AnnotationCanvas::setShowLabels(bool visible) {
    if (m_showLabels == visible) return;
    m_showLabels = visible;
    update();
}

void AnnotationCanvas::setShowScores(bool visible) {
    if (m_showScores == visible) return;
    m_showScores = visible;
    update();
}

void AnnotationCanvas::setShowGroups(bool visible) {
    if (m_showGroups == visible) return;
    m_showGroups = visible;
    update();
}

void AnnotationCanvas::setShowTexts(bool visible) {
    if (m_showTexts == visible) return;
    m_showTexts = visible;
    update();
}

void AnnotationCanvas::setShowAttributes(bool visible) {
    if (m_showAttributes == visible) return;
    m_showAttributes = visible;
    update();
}

void AnnotationCanvas::setShowDegrees(bool visible) {
    if (m_showDegrees == visible) return;
    m_showDegrees = visible;
    update();
}

void AnnotationCanvas::setShowLinking(bool visible) {
    if (m_showLinking == visible) return;
    m_showLinking = visible;
    update();
}

void AnnotationCanvas::setDisplayMode(DisplayMode mode) {
    if (m_displayMode == mode) return;
    m_displayMode = mode;
    update();
    emit displayModeChanged(int(mode));
}

QColor AnnotationCanvas::displayOverrideColor(
        const AnnotationShape& shape) const {
    quint32 colorId = 0;
    const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
    if (m_displayMode == DisplayMode::Group && group.isDouble()) {
        // Source: zlib.crc32(str(group_id).encode("utf-8")).
        colorId = annotationCrc32(QByteArray::number(group.toInt()));
    } else {
        if (shape.displayInstanceId < 0)
            shape.displayInstanceId = m_nextInstanceId++;
        colorId = quint32(shape.displayInstanceId);
    }
    const double hue = std::fmod(double(colorId) * 0.61803398875, 1.0);
    return QColor::fromHsvF(hue, 0.7, 1.0);
}

QColor AnnotationCanvas::paintColor(const AnnotationShape& shape,
                                    bool selected) const {
    const QColor base = effectiveLineColor(shape, selected);
    if (m_displayMode != DisplayMode::Instance &&
        m_displayMode != DisplayMode::Group)
        return base;
    QColor override = displayOverrideColor(shape);
    override.setAlpha(base.alpha());
    return override;
}

QPointF AnnotationCanvas::constrainRectanglePos(
        const QPointF& point, Qt::KeyboardModifiers modifiers) const {
    if (!(modifiers & Qt::ShiftModifier)) return point;
    const QPointF anchor = m_start;
    const double dx = point.x() - anchor.x();
    const double dy = point.y() - anchor.y();
    double side = std::max(std::abs(dx), std::abs(dy));
    // The square is only bounded to the image edges while the anchor is
    // inside the image (source _constrain_rectangle_pos).
    if (!outOfPixmap(anchor))
        side = std::min({side,
                         dx >= 0 ? m_image.width() - anchor.x() : anchor.x(),
                         dy >= 0 ? m_image.height() - anchor.y() : anchor.y()});
    side = std::max(side, 0.0);
    // copysign(side, dx): a zero delta takes the positive direction.
    return anchor + QPointF(std::copysign(side, dx), std::copysign(side, dy));
}

void AnnotationCanvas::updateCreatingShape(const QPointF& rawPoint,
                                           Qt::KeyboardModifiers modifiers) {
    AnnotationShape& shape = m_shapes.last();
    const bool boxed = shape.type == QStringLiteral("rectangle") ||
                       shape.type == QStringLiteral("rotation") ||
                       shape.type == QStringLiteral("cuboid");
    if (boxed) {
        const QPointF point = constrainRectanglePos(rawPoint, modifiers);
        shape.points = rectanglePoints(m_start, point);
        if (shape.type == QStringLiteral("cuboid")) {
            QPointF offset = m_cuboidDepthVector;
            const double depth = std::hypot(offset.x(), offset.y());
            if (depth < m_cuboidMinDepth && depth > 1e-6)
                offset *= m_cuboidMinDepth / depth;
            else if (depth <= 1e-6)
                offset = QPointF(std::max(0.0, m_cuboidMinDepth), 0.0);
            for (int i = 0; i < 4; ++i)
                shape.points.append(shape.points[i] + offset);
        }
        const QRectF bounds =
                QRectF(shape.points.first(), shape.points[2]).normalized();
        emit shapeMeasured(int(bounds.height()), int(bounds.width()), point);
        return;
    }
    // Source _sync_drawing_line: only the free-start shape types (line is
    // one of them) may preview outside the pixmap; a circle stops at the
    // border crossing.
    QPointF target = rawPoint;
    if (shape.type == QStringLiteral("circle") && outOfPixmap(target))
        target = intersectionPoint(shape.points.last(), target);
    shape.points = {m_start, target};
    if (shape.type == QStringLiteral("circle"))
        emit circleMeasured(QLineF(m_start, target).length(), target);
    else if (shape.type == QStringLiteral("line"))
        emit lineMeasured(QLineF(m_start, target).length(), target);
}

QRectF AnnotationCanvas::viewportImageRect() {
    if (m_image.isNull()) return QRectF();
    updateTransform();
    if (m_scale <= 0.0) return QRectF();
    const QRectF viewport = QRectF(toImage(QPointF(0.0, 0.0)),
                                   toImage(QPointF(width(), height())))
                                    .normalized();
    return viewport.intersected(
            QRectF(0.0, 0.0, m_image.width(), m_image.height()));
}

void AnnotationCanvas::navigateTo(const QPointF& imageRatio) {
    if (m_image.isNull()) return;
    updateTransform();
    const QPointF ratio(std::clamp(imageRatio.x(), 0.0, 1.0),
                        std::clamp(imageRatio.y(), 0.0, 1.0));
    const QPointF imagePoint(ratio.x() * m_image.width(),
                             ratio.y() * m_image.height());
    m_pan += QPointF(width() / 2.0, height() / 2.0) -
             (m_origin + imagePoint * m_zoom);
    emit viewChanged();
    update();
}

void AnnotationCanvas::updateTransform() {
    if (m_image.isNull()) return;
    m_scale = m_zoom;
    m_origin = QPointF((width() - m_image.width() * m_scale) / 2.0,
                       (height() - m_image.height() * m_scale) / 2.0) +
               m_pan;
}

void AnnotationCanvas::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    // A fit mode follows the viewport; a manual zoom keeps its scale.
    if (m_image.isNull()) return;
    if (m_zoomMode == ZoomMode::FitWindow)
        fitImage();
    else if (m_zoomMode == ZoomMode::FitWidth)
        fitWidth();
    else
        constrainPan();
}

QPointF AnnotationCanvas::rotationHandle(const AnnotationShape& shape) const {
    if (shape.type != QStringLiteral("rotation") || shape.points.size() != 4)
        return QPointF();
    const QPointF edge = shape.points[1] - shape.points[0];
    const double length = std::hypot(edge.x(), edge.y());
    if (length < 1e-6) return QPointF();
    return (shape.points[0] + shape.points[1]) / 2.0 +
           QPointF(edge.y(), -edge.x()) * (32.0 / (length * m_scale));
}

QPointF AnnotationCanvas::toImage(const QPointF& point) const {
    return (point - m_origin) / m_scale;
}

QPointF AnnotationCanvas::clamp(const QPointF& point) const {
    return QPointF(
            std::max(0.0, std::min(double(m_image.width()), point.x())),
            std::max(0.0, std::min(double(m_image.height()), point.y())));
}

bool AnnotationCanvas::outOfPixmap(const QPointF& point) const {
    return point.x() < 0.0 || point.y() < 0.0 ||
           point.x() > m_image.width() - 1 || point.y() > m_image.height() - 1;
}

QPointF AnnotationCanvas::intersectionPoint(const QPointF& from,
                                            const QPointF& to) const {
    // Source intersection_point: walk the four image edges clockwise and
    // take the edge whose intersection lies closest to the cursor.
    const QPointF corners[4] = {
            QPointF(0, 0), QPointF(m_image.width() - 1.0, 0),
            QPointF(m_image.width() - 1.0, m_image.height() - 1.0),
            QPointF(0, m_image.height() - 1.0)};
    const QPointF start(std::clamp(from.x(), 0.0, corners[1].x()),
                        std::clamp(from.y(), 0.0, corners[3].y()));
    double best = std::numeric_limits<double>::max();
    QPointF bestPoint;
    int bestEdge = 0;
    for (int i = 0; i < 4; ++i) {
        const QPointF& a = corners[i];
        const QPointF& b = corners[(i + 1) % 4];
        const double denom = (b.y() - a.y()) * (to.x() - start.x()) -
                             (b.x() - a.x()) * (to.y() - start.y());
        if (std::abs(denom) < 1e-12) continue;
        const double ua = ((b.x() - a.x()) * (start.y() - a.y()) -
                           (b.y() - a.y()) * (start.x() - a.x())) /
                          denom;
        const double ub = ((to.x() - start.x()) * (start.y() - a.y()) -
                           (to.y() - start.y()) * (start.x() - a.x())) /
                          denom;
        if (ua < 0.0 || ua > 1.0 || ub < 0.0 || ub > 1.0) continue;
        const QPointF hit = start + ua * (to - start);
        const double distance = QLineF(hit, (a + b) / 2.0).length();
        if (distance < best) {
            best = distance;
            bestPoint = hit;
            bestEdge = i;
        }
    }
    if (best == std::numeric_limits<double>::max()) return start;
    const QPointF& a = corners[bestEdge];
    const QPointF& b = corners[(bestEdge + 1) % 4];
    if (qFuzzyCompare(bestPoint.x(), start.x()) &&
        qFuzzyCompare(bestPoint.y(), start.y())) {
        // The cursor leaves from a corner: follow the closest edge.
        if (qFuzzyCompare(a.x(), b.x()))
            return QPointF(a.x(), std::clamp(to.y(), std::min(a.y(), b.y()),
                                             std::max(a.y(), b.y())));
        return QPointF(std::clamp(to.x(), std::min(a.x(), b.x()),
                                  std::max(a.x(), b.x())),
                       a.y());
    }
    return QPointF(int(bestPoint.x()), int(bestPoint.y()));
}

namespace {
// Source allowed_oop_shape_types: these shapes may leave the image.
bool allowsOutOfBounds(const QString& type) {
    return type == QStringLiteral("rotation") ||
           type == QStringLiteral("quadrilateral") ||
           type == QStringLiteral("cuboid");
}

bool samePoint(const QPointF& a, const QPointF& b) { return a == b; }

// Exact extents of a point list, like QPolygonF::boundingRect().
QRectF pointBounds(const QVector<QPointF>& points) {
    double minX = points.first().x(), maxX = minX;
    double minY = points.first().y(), maxY = minY;
    for (const QPointF& point : points) {
        minX = std::min(minX, point.x());
        maxX = std::max(maxX, point.x());
        minY = std::min(minY, point.y());
        maxY = std::max(maxY, point.y());
    }
    return QRectF(QPointF(minX, minY), QPointF(maxX, maxY));
}

// Source clip_rectangle_to_pixmap / clip_rotation_to_pixmap.
bool clipBoxToPixmap(AnnotationShape& shape, int imageWidth, int imageHeight) {
    if (shape.points.size() != 4) return true;
    double minX = shape.points[0].x(), maxX = minX;
    double minY = shape.points[0].y(), maxY = minY;
    for (const QPointF& point : shape.points) {
        minX = std::min(minX, point.x());
        maxX = std::max(maxX, point.x());
        minY = std::min(minY, point.y());
        maxY = std::max(maxY, point.y());
    }
    const double left = std::max(0.0, minX), top = std::max(0.0, minY);
    const double right = std::min(double(imageWidth), maxX);
    const double bottom = std::min(double(imageHeight), maxY);
    if (right - left < 1.0 || bottom - top < 1.0) return false;
    shape.points = {QPointF(left, top), QPointF(right, top),
                    QPointF(right, bottom), QPointF(left, bottom)};
    return true;
}
}  // namespace

bool AnnotationCanvas::clipShapeToPixmap(AnnotationShape& shape,
                                         int imageWidth,
                                         int imageHeight) {
    if (shape.type == QStringLiteral("rectangle"))
        return clipBoxToPixmap(shape, imageWidth, imageHeight);
    if (shape.type == QStringLiteral("rotation")) {
        // Only a freshly drawn, axis-aligned rotation box is clipped.
        if (shape.points.size() != 4) return true;
        const QLineF top(shape.points[0], shape.points[1]);
        if (std::abs(top.dx()) < 1e-9 || std::abs(top.dy()) > 1e-9) return true;
        return clipBoxToPixmap(shape, imageWidth, imageHeight);
    }
    const bool closed = shape.type == QStringLiteral("polygon");
    if (closed || shape.type == QStringLiteral("line") ||
        shape.type == QStringLiteral("linestrip")) {
        QVector<QPointF> points = shape.points;
        // Two Sutherland-Hodgman passes: against x = 0/width, then
        // y = 0/height.
        for (int axis = 0; axis < 2; ++axis) {
            const double limit = axis == 0 ? imageWidth : imageHeight;
            QVector<QPointF> cropped;
            for (int index = 0; index < points.size(); ++index) {
                const QPointF& point = points[index];
                const double start = axis == 0 ? point.x() : point.y();
                if (start >= 0.0 && start <= limit &&
                    (cropped.isEmpty() || !samePoint(cropped.last(), point)))
                    cropped.append(point);
                if (!closed && index == points.size() - 1) break;
                const QPointF& following = points[(index + 1) % points.size()];
                const double end = axis == 0 ? following.x() : following.y();
                if (start == end) continue;
                const double first = end > start ? 0.0 : limit;
                const double edges[2] = {first, limit - first};
                for (const double edge : edges) {
                    const double ratio = (edge - start) / (end - start);
                    if (ratio < 0.0 || ratio > 1.0) continue;
                    QPointF hit = point + (following - point) * ratio;
                    if (axis == 0)
                        hit.setX(edge);
                    else
                        hit.setY(edge);
                    if (cropped.isEmpty() || !samePoint(cropped.last(), hit))
                        cropped.append(hit);
                }
            }
            points = cropped;
        }
        if (closed && points.size() > 1 &&
            samePoint(points.first(), points.last()))
            points.removeLast();
        if (points.size() < (closed ? 3 : 2)) return false;
        QRectF bounds = pointBounds(points);
        if (closed ? bounds.width() < 1.0 && bounds.height() <= 1.0
                   : bounds.width() < 1.0 && bounds.height() < 1.0)
            return false;
        shape.points = points;
        return true;
    }
    if (shape.type == QStringLiteral("quadrilateral")) {
        // Source clip_quadrilateral_to_pixmap: clamp every vertex; the four
        // corner vertices survive as a degenerate box.
        QVector<QPointF> points;
        for (const QPointF& point : shape.points)
            points.append(
                    QPointF(std::clamp(point.x(), 0.0, double(imageWidth)),
                            std::clamp(point.y(), 0.0, double(imageHeight))));
        const QRectF bounds = pointBounds(points);
        if (bounds.width() < 1.0 || bounds.height() < 1.0) return false;
        shape.points = points;
        return true;
    }
    return true;
}

void AnnotationCanvas::calculateMoveOffsets(
        const QVector<AnnotationShape*>& shapes, const QPointF& point) {
    // Offsets from the cursor to the union top-left / bottom-right corners.
    double left = m_image.width() - 1.0, right = 0.0;
    double top = m_image.height() - 1.0, bottom = 0.0;
    for (const AnnotationShape* shape : shapes) {
        for (const QPointF& item : shape->points) {
            left = std::min(left, item.x());
            right = std::max(right, item.x());
            top = std::min(top, item.y());
            bottom = std::max(bottom, item.y());
        }
    }
    m_moveOffsets = {QPointF(left - point.x(), top - point.y()),
                     QPointF(right - point.x(), bottom - point.y())};
    m_prevPoint = point;
}

bool AnnotationCanvas::boundedMoveShapes(
        const QVector<AnnotationShape*>& shapes, const QPointF& point) {
    QVector<AnnotationShape*> movable;
    int outOfBounds = 0;
    for (AnnotationShape* shape : shapes) {
        if (shape->locked) continue;
        movable.append(shape);
        if (allowsOutOfBounds(shape->type)) ++outOfBounds;
    }
    if (movable.isEmpty()) return false;
    QPointF pos = point;
    if (outOfPixmap(pos) && outOfBounds == 0) return false;
    // A mixed selection only moves while the cursor stays inside.
    if (outOfBounds > 0 && outOfBounds != movable.size()) return false;
    if (outOfBounds == 0 && m_moveOffsets.size() == 2) {
        const QPointF topLeft = pos + m_moveOffsets[0];
        if (outOfPixmap(topLeft))
            pos -= QPointF(std::min(0.0, double(int(topLeft.x()))),
                           std::min(0.0, double(int(topLeft.y()))));
        const QPointF bottomRight = pos + m_moveOffsets[1];
        if (outOfPixmap(bottomRight))
            pos += QPointF(
                    std::min(0.0,
                             double(int(m_image.width() - bottomRight.x()))),
                    std::min(0.0,
                             double(int(m_image.height() - bottomRight.y()))));
    }
    const QPointF delta = pos - m_prevPoint;
    if (delta.isNull()) return false;
    for (AnnotationShape* shape : movable)
        for (QPointF& item : shape->points) item += delta;
    m_prevPoint = pos;
    return true;
}

void AnnotationCanvas::boundedMoveVertex(AnnotationShape& shape,
                                         int vertex,
                                         const QPointF& point) {
    if (shape.locked) return;
    if (isCuboid(shape)) {
        moveVertex(shape, vertex, point);
        return;
    }
    QPointF pos = point;
    if (outOfPixmap(pos) && !allowsOutOfBounds(shape.type) && vertex >= 0 &&
        vertex < shape.points.size())
        pos = intersectionPoint(shape.points[vertex], pos);
    moveVertex(shape, vertex, pos);
}

void AnnotationCanvas::paintBitmapShapes(QPainter& painter) const {
    painter.save();
    painter.translate(m_origin);
    painter.scale(m_scale, m_scale);
    painter.setRenderHint(QPainter::Antialiasing, false);
    painter.setRenderHint(QPainter::SmoothPixmapTransform, false);
    painter.setOpacity(1.0);
    const QRectF imageRect(0, 0, m_image.width(), m_image.height());
    painter.setClipRect(imageRect);
    painter.fillRect(imageRect, Qt::black);
    const auto drawShape = [this, &painter](const AnnotationShape& shape) {
        if (!shape.visible || (shape.points.isEmpty() && shape.mask.isNull()))
            return;
        if (!shape.mask.isNull()) {
            painter.drawImage(QPointF(0, 0),
                              shapeSilhouette(shape, QColor(Qt::white)));
            return;
        }
        painter.setPen(Qt::NoPen);
        painter.setBrush(QBrush(Qt::white));
        if (shape.type == QStringLiteral("point") && !shape.points.isEmpty()) {
            const double radius = m_shapePointSize / 2.0;
            painter.drawEllipse(shape.points.first(), radius, radius);
        } else if (shape.type == QStringLiteral("line") ||
                   shape.type == QStringLiteral("linestrip")) {
            painter.setPen(QPen(Qt::white, m_shapeLineWidth));
            painter.setBrush(Qt::NoBrush);
            painter.drawPolyline(QPolygonF(shape.points));
        } else if ((shape.type == QStringLiteral("rectangle") ||
                    shape.type == QStringLiteral("rotation")) &&
                   shape.points.size() >= 4) {
            painter.drawPolygon(QPolygonF(shape.points.mid(0, 4)));
        } else if (isCuboid(shape) && shape.points.size() >= 8) {
            painter.drawPolygon(
                    QPolygonF(annotationConvexHull(shape.points.mid(0, 8))));
        } else {
            QPainterPath path;
            path.moveTo(shape.points.first());
            for (int i = 1; i < shape.points.size(); ++i)
                path.lineTo(shape.points[i]);
            if (closedType(shape.type) && shape.points.size() > 2)
                path.closeSubpath();
            painter.drawPath(path);
        }
    };
    for (const AnnotationShape& shape : m_shapes) drawShape(shape);
    if (m_creating && !m_shapes.isEmpty()) drawShape(m_shapes.last());
    painter.restore();
}

void AnnotationCanvas::paintEvent(QPaintEvent* event) {
    QPainter painter(this);
    painter.fillRect(rect(), palette().color(QPalette::Window));
    if (m_image.isNull()) return;
    updateTransform();
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    painter.drawImage(QRectF(m_origin, QSizeF(m_image.width() * m_scale,
                                              m_image.height() * m_scale)),
                      m_displayImage.isNull() ? m_image : m_displayImage);
    if (!m_compareImage.isNull() && m_compareImage.size() == m_image.size()) {
        const QRectF imageRect(m_origin, QSizeF(m_image.width() * m_scale,
                                                m_image.height() * m_scale));
        const QRectF compareRect(
                imageRect.left() + imageRect.width() * m_compareSplit,
                imageRect.top(), imageRect.width() * (1.0 - m_compareSplit),
                imageRect.height());
        painter.save();
        painter.setClipRect(compareRect);
        painter.drawImage(imageRect, m_compareImage);
        painter.restore();
        painter.setPen(QPen(QColor(255, 255, 255, 220), 2.0));
        const double divider =
                imageRect.left() + imageRect.width() * m_compareSplit;
        painter.drawLine(QPointF(divider, imageRect.top()),
                         QPointF(divider, imageRect.bottom()));
    }
    if (m_displayMode == DisplayMode::Bitmap) {
        paintBitmapShapes(painter);
        painter.end();
        return;
    }
    painter.save();
    painter.translate(m_origin);
    painter.scale(m_scale, m_scale);
    // The opacity slider adjusts annotation fills only (upstream fill
    // opacity); strokes and UI overlays stay fully opaque. Fill passes set
    // the opacity explicitly below.
    const auto drawMask = [this, &painter](
                                  const QImage& mask, const QColor& color,
                                  const AnnotationShape* shape = nullptr) {
        painter.save();
        painter.setOpacity(m_shapeOpacity / 100.0 * m_maskOpacity / 255.0);
        const QImage silhouette =
                shape ? shapeSilhouette(*shape, color)
                      : tintedSilhouette(mask, color, m_brushSilhouetteCache,
                                         m_brushSilhouetteKey,
                                         m_brushSilhouetteColor);
        painter.drawImage(QPointF(0, 0), silhouette);
        painter.restore();
    };

    // These overlays intentionally consume the source-compatible JSON
    // metadata kept in AnnotationShape::extra. They remain display-only and
    // therefore do not alter the annotation or AICore contracts.
    if (m_showLinking) paintLinking(painter, m_shapes, m_scale);
    if (m_showMasks) {
        painter.save();
        // Masks are fill-class imagery: they keep the opacity adjustment.
        painter.setOpacity(m_shapeOpacity / 100.0);
        for (int index = 0; index < m_shapes.size(); ++index) {
            const AnnotationShape& shape = m_shapes[index];
            const bool selected = m_selectedIndices.contains(index);
            if (!shape.visible || (m_brushEditing && index == m_brushTarget))
                continue;
            drawGeometryMask(painter, shape, paintColor(shape, selected),
                             m_shapeLineWidth / m_scale, m_maskOpacity,
                             !(m_dragging && selected));
        }
        painter.restore();
    }
    if (m_gridEnabled) {
        painter.save();
        QColor grid = m_gridColor;
        grid.setAlphaF(m_gridOpacity / 100.0);
        painter.setPen(QPen(grid, 2.0 / m_scale));
        painter.setBrush(Qt::NoBrush);
        const int size = m_gridSize;
        const int width = int(std::ceil(double(m_image.width()) / size)) * size;
        const int height =
                int(std::ceil(double(m_image.height()) / size)) * size;
        const QRectF view =
                painter.transform()
                        .inverted()
                        .mapRect(QRectF(event->rect()))
                        .intersected(QRectF(0, 0, width + 1, height + 1));
        for (int x = std::max(0, int(std::floor(view.left() / size))) * size;
             x <= std::min(width, int(view.right())); x += size)
            painter.drawLine(QPointF(x, 0), QPointF(x, height));
        for (int y = std::max(0, int(std::floor(view.top() / size))) * size;
             y <= std::min(height, int(view.bottom())); y += size)
            painter.drawLine(QPointF(0, y), QPointF(width, y));
        if (m_gridLabels && size * m_scale >= 24) {
            QFont labelFont = painter.font();
            labelFont.setPixelSize(
                    std::max(1, int(std::nearbyint(12 / m_scale))));
            painter.setFont(labelFont);
            const double margin = 4 / m_scale;
            for (int row = std::max(0, int(std::floor(view.top() / size)));
                 row < std::min(height / size,
                                int(std::floor(view.bottom() / size)) + 1);
                 ++row) {
                for (int col = std::max(0, int(std::floor(view.left() / size)));
                     col < std::min(width / size,
                                    int(std::floor(view.right() / size)) + 1);
                     ++col) {
                    QString letters;
                    for (int index = col + 1; index; index = (index - 1) / 26)
                        letters.prepend(QChar('A' + (index - 1) % 26));
                    painter.drawText(
                            QRectF(col * size + margin, row * size + margin,
                                   size - margin, size - margin),
                            Qt::AlignTop | Qt::AlignLeft,
                            letters + QString::number(row + 1));
                }
            }
        }
        painter.restore();
    }
    for (int index = 0; index < m_shapes.size(); ++index) {
        const AnnotationShape& shape = m_shapes[index];
        if (!shape.visible || (shape.points.isEmpty() && shape.mask.isNull()))
            continue;
        const bool selected = m_selectedIndices.contains(index);
        if (m_brushEditing && index == m_brushTarget) {
            if (m_showMasks) drawMask(m_brushMask, paintColor(shape, selected));
            continue;
        }
        if (m_showMasks && !shape.mask.isNull())
            drawMask(shape.mask, paintColor(shape, selected), &shape);
        if (m_showShapes && !shape.points.isEmpty()) {
            const QColor line = paintColor(shape, selected);
            QPen pen = annotationOutlinePen(shape, line, m_shapeLineWidth);
            pen.setWidthF((selected ? std::max(2.5, m_shapeLineWidth)
                                    : m_shapeLineWidth) /
                          m_scale);
            QColor fill = paintColor(shape, false);
            fill.setAlpha(selected ? 155 : 128);
            if (selected &&
                m_selectFillColor !=
                        annotationConfig::color("shape/select_fill_color"))
                fill = m_selectFillColor;
            if (!selected &&
                m_fillColor != annotationConfig::color("shape/fill_color"))
                fill = m_fillColor;
            const bool isInProgress =
                    m_creating && index == m_shapes.size() - 1;
            const bool fillShape =
                    closedType(shape.type) && shape.mask.isNull() &&
                    m_fillDrawing &&
                    (isInProgress ||
                     ((selected || index == m_hoverShape) && !m_dragging));
            const bool circleShape = shape.type == QStringLiteral("circle") &&
                                     shape.points.size() >= 2;
            const bool cuboidShape = isCuboid(shape);
            auto drawGeometry = [&]() {
                if (circleShape) {
                    painter.drawEllipse(circleBounds(shape).normalized());
                } else if (shape.type == QStringLiteral("point")) {
                    // The vertex marker is painted below with its fill color.
                } else {
                    QPainterPath path;
                    path.moveTo(shape.points.first());
                    for (int i = 1; i < shape.points.size(); ++i)
                        path.lineTo(shape.points[i]);
                    if (closedType(shape.type) && shape.points.size() > 2)
                        path.closeSubpath();
                    painter.drawPath(path);
                }
            };
            if (fillShape) {
                // Fill pass carries the opacity adjustment; the stroke pass
                // below stays fully opaque (upstream fill-opacity split).
                painter.save();
                painter.setOpacity(m_shapeOpacity / 100.0);
                painter.setPen(Qt::NoPen);
                painter.setBrush(fill);
                if (cuboidShape)
                    painter.drawPath(annotationCuboid::facePath(
                            shape.points, annotationCuboid::Face::Front));
                else
                    drawGeometry();
                painter.restore();
            }
            painter.setPen(pen);
            painter.setBrush(Qt::NoBrush);
            if (cuboidShape) {
                drawCuboid(painter, shape.points);
            } else {
                drawGeometry();
            }
            if (!selected && shape.mask.isNull() &&
                (shape.type == QStringLiteral("point") ||
                 (shape.type == QStringLiteral("polygon") &&
                  (isInProgress ||
                   (index == m_hoverShape && m_hoverVertex == 0))) ||
                 shape.type == QStringLiteral("quadrilateral") ||
                 shape.type == QStringLiteral("line") ||
                 shape.type == QStringLiteral("linestrip"))) {
                painter.setBrush(paintColor(shape, false));
                const int count = shape.type == QStringLiteral("linestrip")
                                          ? shape.points.size()
                                          : 1;
                for (int i = 0; i < count; ++i)
                    drawAnnotationVertex(painter, shape, shape.points[i],
                                         m_shapePointSize / (2.0 * m_scale));
            }
            if (selected) {
                if (shape.mask.isNull()) {
                    QVector<int> controls;
                    if (isCuboid(shape))
                        controls =
                                annotationCuboid::visibleControls(shape.points);
                    else
                        for (int i = 0; i < shape.points.size(); ++i)
                            controls.append(i);
                    for (int control : controls) {
                        const QPointF point =
                                isCuboid(shape)
                                        ? annotationCuboid::controlPoint(
                                                  shape.points, control)
                                        : shape.points[control];
                        painter.setBrush(
                                index == m_hoverShape &&
                                                control == m_hoverVertex
                                        ? m_hoverVertexFillColor
                                        : (m_vertexFillColor ==
                                                           annotationConfig::
                                                                   color("shape"
                                                                         "/vert"
                                                                         "ex_"
                                                                         "fill_"
                                                                         "colo"
                                                                         "r")
                                                   ? paintColor(shape, false)
                                                   : m_vertexFillColor));
                        const double radius =
                                m_shapePointSize / (2.0 * m_scale);
                        drawAnnotationVertex(painter, shape, point, radius);
                    }
                }
                if (shape.type == QStringLiteral("rotation") &&
                    shape.points.size() == 4 && !shape.locked) {
                    const QPointF handle = rotationHandle(shape);
                    const QPointF midpoint =
                            (shape.points[0] + shape.points[1]) / 2.0;
                    painter.drawLine(midpoint, handle);
                    painter.setBrush(QColor(20, 25, 28));
                    painter.drawEllipse(handle, 5.0 / m_scale, 5.0 / m_scale);
                }
            }
        }
        if (m_showShapes || m_showDegrees)
            drawRotationDirection(painter, shape, m_scale, m_shapePointSize,
                                  m_showDegrees);
    }
    // Source paint: the Ctrl+right-drag shadow copies are painted like
    // unselected shapes.
    if (m_showShapes) {
        for (const AnnotationShape& shape : m_shapesCopy) {
            if (shape.points.isEmpty()) continue;
            QPen pen = annotationOutlinePen(shape, paintColor(shape, false),
                                            m_shapeLineWidth);
            pen.setWidthF(m_shapeLineWidth / m_scale);
            painter.setPen(pen);
            painter.setBrush(Qt::NoBrush);
            QPainterPath path;
            path.moveTo(shape.points.first());
            for (int i = 1; i < shape.points.size(); ++i)
                path.lineTo(shape.points[i]);
            if (closedType(shape.type) && shape.points.size() > 2)
                path.closeSubpath();
            painter.drawPath(path);
        }
    }
    QRect labelBounds = visibleRegion().boundingRect();
    if (labelBounds.isEmpty()) labelBounds = rect();
    drawAnnotationLabels(painter, *this, m_shapes, visualizationOptions(),
                         labelBounds, m_shapeLineWidth,
                         m_brushEditing ? m_brushTarget : -1);
    if (m_showAttributes)
        for (int index = 0; index < m_shapes.size(); ++index)
            if (m_shapes[index].visible &&
                !(m_brushEditing && index == m_brushTarget))
                drawAnnotationAttributes(painter, m_shapes[index],
                                         m_attributeFontSize, labelBounds);
    // RelateAnything edges: curved arrow from the subject box centre to the
    // object box centre, coloured by the subject, with a predicate chip.
    if (m_showShapes && !m_relations.isEmpty()) {
        for (int row = 0; row < m_relations.size(); ++row) {
            QPointF start, end, control;
            QColor color;
            if (!relationGeometry(row, &start, &end, &control, &color))
                continue;
            const QJsonObject edge = m_relations.at(row).toObject();
            const bool highlighted =
                    row == m_highlightedRelation || row == m_selectedRelation;
            QPainterPath path(start);
            path.quadTo(control, end);
            painter.save();
            painter.setOpacity(1.0);
            painter.setBrush(Qt::NoBrush);
            painter.setPen(QPen(QColor(0, 0, 0, 160),
                                (highlighted ? 4.5 : 3.0) / m_scale));
            painter.drawPath(path);
            painter.setPen(QPen(color, (highlighted ? 3.0 : 1.8) / m_scale));
            painter.drawPath(path);
            const QPointF tangent = end - control;
            const double tangentLength = std::hypot(tangent.x(), tangent.y());
            if (tangentLength > 1e-3) {
                const QPointF unit = tangent / tangentLength;
                const QPointF side(-unit.y(), unit.x());
                const double size = 11.0 / m_scale;
                painter.setPen(Qt::NoPen);
                painter.setBrush(color);
                painter.drawPolygon(
                        QPolygonF({end, end - unit * size + side * size * 0.45,
                                   end - unit * size - side * size * 0.45}));
            }
            painter.restore();
            if (m_showLabels) {
                const QString text =
                        edge.value(QStringLiteral("predicate")).toString() +
                        QStringLiteral(" ") +
                        QString::number(
                                edge.value(QStringLiteral("score")).toDouble(),
                                'f', 2);
                painter.save();
                painter.setOpacity(1.0);
                painter.resetTransform();
                const QRectF chip = relationLabelRect(row);
                painter.setPen(Qt::NoPen);
                painter.setBrush(QColor(22, 24, 28, 225));
                painter.drawRoundedRect(chip, 4, 4);
                painter.setPen(Qt::white);
                painter.drawText(chip, Qt::AlignCenter, text);
                painter.restore();
            }
        }
    }
    if (m_showGroups) paintGroups(painter, m_shapes, m_scale);
    if (m_showMasks && m_brushEditing && m_brushTarget < 0)
        drawMask(m_brushMask, m_lineColor);
    if (m_creating && !m_shapes.isEmpty()) {
        const AnnotationShape& shape = m_shapes.last();
        painter.setPen(
                QPen(QColor(0, 255, 0, 180), 1.5 / m_scale, Qt::DashLine));
        QColor previewFill(0, 255, 0, 35);
        painter.setBrush(m_fillDrawing && closedType(shape.type)
                                 ? QBrush(previewFill)
                                 : QBrush(Qt::NoBrush));
        if (shape.type == QStringLiteral("polygon") ||
            shape.type == QStringLiteral("linestrip")) {
            if (m_fillDrawing && shape.points.size() >= 2) {
                QPainterPath preview;
                preview.moveTo(shape.points.first());
                for (int i = 1; i < shape.points.size(); ++i)
                    preview.lineTo(shape.points[i]);
                preview.lineTo(m_hover);
                if (shape.type == QStringLiteral("polygon"))
                    preview.closeSubpath();
                painter.drawPath(preview);
            } else {
                painter.drawLine(shape.points.last(), m_hover);
            }
        }
    }
    if (m_magicActive && m_magicPolygon.size() >= 3) {
        QPolygonF polygon;
        for (const QPointF& point : m_magicPolygon) polygon << point;
        painter.setPen(QPen(Qt::white, 2.0 / m_scale));
        QColor magicColor(0, 180, 255);
        magicColor.setAlphaF(m_magicOpacity);
        painter.setBrush(magicColor);
        painter.drawPolygon(polygon);
    }
    if (m_promptBoxDragging) {
        painter.setPen(QPen(QColor(0, 210, 245), 2.0 / m_scale, Qt::DashLine));
        painter.setBrush(QColor(0, 210, 245, 35));
        painter.drawRect(m_promptBox);
    }
    for (const auto& mark : m_promptMarks) {
        const bool positive = mark.label == QLatin1String("AUTOLABEL_ADD");
        if (mark.type == QLatin1String("point")) {
            painter.setPen(QPen(Qt::white, 1.5 / m_scale));
            painter.setBrush(positive ? QColor(0, 200, 90)
                                      : QColor(235, 70, 65));
            painter.drawEllipse(mark.points[0], 5.0 / m_scale, 5.0 / m_scale);
        } else {
            const QColor color =
                    positive ? QColor(0, 210, 245) : QColor(235, 70, 65);
            painter.setPen(QPen(color, 2.0 / m_scale, Qt::DashLine));
            QColor fill = color;
            fill.setAlpha(35);
            painter.setBrush(fill);
            painter.drawRect(QRectF(mark.points[0], mark.points[2]));
        }
    }
    if (m_brushEditing) {
        painter.setBrush(Qt::NoBrush);
        const QColor cursor = m_brushOperation == 1   ? QColor(255, 100, 100)
                              : m_brushOperation == 2 ? QColor(255, 210, 65)
                                                      : QColor(Qt::white);
        painter.setPen(QPen(cursor, 1.5 / m_scale, Qt::DashLine));
        painter.drawEllipse(m_hover, m_brushRadius, m_brushRadius);
    }
    if (m_crosshairVisible && m_tool == QStringLiteral("edit")) {
        const QPointF cursor = m_origin + m_hover * m_scale;
        if (rect().contains(cursor.toPoint())) {
            painter.save();
            painter.resetTransform();
            QColor crosshair = m_crosshairColor;
            crosshair.setAlphaF(m_crosshairOpacity);
            painter.setPen(QPen(crosshair, m_crosshairWidth));
            painter.drawLine(QPointF(cursor.x() - 8.0, cursor.y()),
                             QPointF(cursor.x() + 8.0, cursor.y()));
            painter.drawLine(QPointF(cursor.x(), cursor.y() - 8.0),
                             QPointF(cursor.x(), cursor.y() + 8.0));
            painter.restore();
        }
    }
    if (!m_boxSelectRect.isNull()) {
        // Widget coordinates: the selection rectangle is not zoomed.
        painter.save();
        painter.resetTransform();
        QColor fill = m_selectLineColor;
        fill.setAlpha(30);
        painter.setPen(QPen(m_selectLineColor, 1.0, Qt::DashLine));
        painter.setBrush(fill);
        painter.drawRect(m_boxSelectRect);
        painter.restore();
    }
    painter.restore();
}

void AnnotationCanvas::setBrushRadius(int radius) {
    const int next = std::max(1, std::min(200, radius));
    if (next == m_brushRadius) return;
    m_brushRadius = next;
    emit brushRadiusChanged(next);
    update();
}

void AnnotationCanvas::setBrushPolygonMode(bool enabled) {
    // Upstream set_brush_polygon_mode.
    m_brushPolygonMode = enabled;
    emit brushPolygonModeChanged(enabled);
}

bool AnnotationCanvas::setBrushEditing(bool enabled, bool cancel) {
    if (enabled) {
        if (m_brushEditing) return true;
        if (m_image.isNull() ||
            (m_selected < 0 && m_brushLabel.trimmed().isEmpty()) ||
            (m_selected >= 0 &&
             (m_selected >= m_shapes.size() ||
              m_shapes[m_selected].type != QStringLiteral("polygon") ||
              m_shapes[m_selected].locked)))
            return false;
        m_brushTarget = m_selected;
        if (m_brushTarget >= 0 && m_brushClassId < 0 &&
            m_brushLabel == m_shapes[m_brushTarget].label)
            m_brushClassId = m_shapes[m_brushTarget]
                                     .extra.value(QStringLiteral("class_id"))
                                     .toInt(-1);
        m_brushMask =
                m_brushTarget >= 0 ? m_shapes[m_brushTarget].mask : QImage();
        if (!m_brushMask.isNull() && m_brushMask.size() != m_image.size())
            m_brushMask =
                    m_brushMask.scaled(m_image.size(), Qt::IgnoreAspectRatio,
                                       Qt::FastTransformation);
        if (!m_brushMask.isNull() &&
            m_brushMask.format() != QImage::Format_ARGB32_Premultiplied)
            m_brushMask = m_brushMask.convertToFormat(
                    QImage::Format_ARGB32_Premultiplied);
        if (m_brushMask.isNull()) {
            m_brushMask =
                    QImage(m_image.size(), QImage::Format_ARGB32_Premultiplied);
            m_brushMask.fill(Qt::transparent);
            if (m_brushTarget >= 0) {
                QPainter painter(&m_brushMask);
                painter.setPen(Qt::NoPen);
                painter.setBrush(QColor(0, 180, 255, 110));
                QPolygonF polygon;
                for (const QPointF& point : m_shapes[m_brushTarget].points)
                    polygon << point;
                painter.drawPolygon(polygon);
            }
        }
        m_brushHistory = {m_brushMask};
        m_brushRedo.clear();
        m_brushEditing = true;
        m_brushStrokeActive = false;
        emit brushEditingChanged(true);
        emit brushHistoryChanged(false, false);
        update();
        return true;
    }
    if (!m_brushEditing) return true;
    finishBrushStroke();
    const bool validTarget =
            m_brushTarget >= 0 && m_brushTarget < m_shapes.size();
    const bool newTarget = m_brushTarget < 0;
    const bool labelChanged = validTarget && !m_brushLabel.isEmpty() &&
                              m_shapes[m_brushTarget].label != m_brushLabel;
    const QJsonValue oldClassId = validTarget
                                          ? m_shapes[m_brushTarget].extra.value(
                                                    QStringLiteral("class_id"))
                                          : QJsonValue();
    const bool classChanged =
            !newTarget &&
            (oldClassId.isDouble() ? oldClassId.toInt() != m_brushClassId
                                   : m_brushClassId >= 0);
    const bool changed = !cancel && (validTarget || newTarget) &&
                         !m_brushHistory.isEmpty() &&
                         (m_brushMask != m_brushHistory.first() ||
                          labelChanged || classChanged);
    if (changed) {
        const QVector<QPointF> polygon = maskOutline(m_brushMask);
        if (newTarget && polygon.size() < 3) {
            m_brushEditing = false;
            m_brushTarget = -1;
            m_brushClassId = -1;
            m_brushMask = QImage();
            m_brushHistory.clear();
            m_brushRedo.clear();
            emit brushEditingChanged(false);
            emit brushHistoryChanged(false, false);
            update();
            return true;
        }
        emit editStarted();
        if (newTarget) {
            AnnotationShape shape;
            shape.type = QStringLiteral("polygon");
            shape.label = m_brushLabel.trimmed();
            shape.points = polygon;
            shape.mask = m_brushMask;
            if (m_brushClassId >= 0)
                shape.extra.insert(QStringLiteral("class_id"), m_brushClassId);
            m_brushTarget = m_shapes.size();
            m_shapes.append(shape);
        }
        if (polygon.size() >= 3) {
            m_shapes[m_brushTarget].points = polygon;
            m_shapes[m_brushTarget].mask = m_brushMask;
            if (!m_brushLabel.isEmpty())
                m_shapes[m_brushTarget].label = m_brushLabel;
            if (m_brushClassId >= 0)
                m_shapes[m_brushTarget].extra.insert(QStringLiteral("class_id"),
                                                     m_brushClassId);
            else
                m_shapes[m_brushTarget].extra.remove(
                        QStringLiteral("class_id"));
        }
        if (m_brushClassId >= 0) {
            int left = m_brushMask.width(), top = m_brushMask.height();
            int right = -1, bottom = -1;
            const QImage& originalMask = m_brushHistory.first();
            for (int y = 0; y < m_brushMask.height(); ++y) {
                const QRgb* painted = reinterpret_cast<const QRgb*>(
                        m_brushMask.constScanLine(y));
                const QRgb* original = reinterpret_cast<const QRgb*>(
                        originalMask.constScanLine(y));
                for (int x = 0; x < m_brushMask.width(); ++x) {
                    if ((qAlpha(painted[x]) > 0) == (qAlpha(original[x]) > 0))
                        continue;
                    left = std::min(left, x);
                    top = std::min(top, y);
                    right = std::max(right, x);
                    bottom = std::max(bottom, y);
                }
            }
            QVector<int> emptyClasses;
            for (int i = 0; i < m_shapes.size(); ++i) {
                if (right < left || i == m_brushTarget || m_shapes[i].locked ||
                    !m_shapes[i]
                             .extra.value(QStringLiteral("class_id"))
                             .isDouble() ||
                    m_shapes[i].mask.size() != m_brushMask.size())
                    continue;
                const int otherClassId =
                        m_shapes[i]
                                .extra.value(QStringLiteral("class_id"))
                                .toInt();
                if (otherClassId == m_brushClassId) continue;
                bool altered = false;
                QImage& other = m_shapes[i].mask;
                if (other.format() != QImage::Format_ARGB32_Premultiplied)
                    other = other.convertToFormat(
                            QImage::Format_ARGB32_Premultiplied);
                for (int y = top; y <= bottom; ++y) {
                    QRgb* pixels = reinterpret_cast<QRgb*>(other.scanLine(y));
                    const QRgb* painted = reinterpret_cast<const QRgb*>(
                            m_brushMask.constScanLine(y));
                    const QRgb* original = reinterpret_cast<const QRgb*>(
                            originalMask.constScanLine(y));
                    for (int x = left; x <= right; ++x) {
                        if (qAlpha(original[x]) == 0 &&
                            qAlpha(painted[x]) > 0 && qAlpha(pixels[x]) > 0) {
                            pixels[x] = 0;
                            altered = true;
                        } else if (otherClassId == 0 &&
                                   m_shapes[i].label.compare(
                                           QStringLiteral("background"),
                                           Qt::CaseInsensitive) == 0 &&
                                   qAlpha(original[x]) > 0 &&
                                   qAlpha(painted[x]) == 0 &&
                                   qAlpha(pixels[x]) == 0) {
                            pixels[x] = qPremultiply(qRgba(0, 180, 255, 110));
                            altered = true;
                        }
                    }
                }
                if (!altered) continue;
                m_shapes[i].points = maskOutline(other);
                if (m_shapes[i].points.isEmpty()) emptyClasses.append(i);
            }
            std::sort(emptyClasses.begin(), emptyClasses.end(),
                      std::greater<int>());
            for (int index : emptyClasses) {
                m_shapes.removeAt(index);
                if (index < m_brushTarget) --m_brushTarget;
            }
        }
        if (polygon.size() < 3) {
            m_shapes.removeAt(m_brushTarget);
            m_selected = -1;
            m_selectedIndices.clear();
            emit shapeSelected(-1);
        } else {
            m_selected = m_brushTarget;
            m_selectedIndices = {m_brushTarget};
            emit shapeSelected(m_selected);
        }
        emit shapesChanged();
    }
    m_brushEditing = false;
    m_brushTarget = -1;
    m_brushClassId = -1;
    m_brushMask = QImage();
    m_brushHistory.clear();
    m_brushRedo.clear();
    emit brushEditingChanged(false);
    emit brushHistoryChanged(false, false);
    update();
    return true;
}

int AnnotationCanvas::effectiveBrushOperation(
        Qt::KeyboardModifiers modifiers) const {
    return modifiers & Qt::ControlModifier ? 1 : m_brushOperation;
}

void AnnotationCanvas::paintBrush(const QPointF& point, int operation) {
    if (!m_brushEditing) return;
    if (operation == 2) {
        QPainter coverage(&m_brushStrokeCoverage);
        coverage.setRenderHint(QPainter::Antialiasing, false);
        coverage.setPen(QPen(Qt::white, 2.0 * m_brushRadius, Qt::SolidLine,
                             Qt::RoundCap, Qt::RoundJoin));
        coverage.drawLine(m_brushLast, point);
        coverage.setPen(Qt::NoPen);
        coverage.setBrush(Qt::white);
        coverage.drawEllipse(point, m_brushRadius, m_brushRadius);
        coverage.end();
        const int left = std::max(
                0, int(std::floor(std::min(m_brushLast.x(), point.x()) -
                                  m_brushRadius - 1)));
        const int top = std::max(
                0, int(std::floor(std::min(m_brushLast.y(), point.y()) -
                                  m_brushRadius - 1)));
        const int right =
                std::min(m_brushMask.width() - 1,
                         int(std::ceil(std::max(m_brushLast.x(), point.x()) +
                                       m_brushRadius + 1)));
        const int bottom =
                std::min(m_brushMask.height() - 1,
                         int(std::ceil(std::max(m_brushLast.y(), point.y()) +
                                       m_brushRadius + 1)));
        const QRgb painted = qPremultiply(qRgba(0, 180, 255, 110));
        for (int y = top; y <= bottom; ++y) {
            const uchar* coverageRow = m_brushStrokeCoverage.constScanLine(y);
            const QRgb* baseline = reinterpret_cast<const QRgb*>(
                    m_brushStrokeBaseline.constScanLine(y));
            QRgb* mask = reinterpret_cast<QRgb*>(m_brushMask.scanLine(y));
            for (int x = left; x <= right; ++x)
                if (coverageRow[x] != 0)
                    mask[x] = qAlpha(baseline[x]) > 0 ? 0 : painted;
        }
        m_brushLast = point;
        update();
        return;
    }
    const bool erase = operation == 1;
    QPainter painter(&m_brushMask);
    painter.setRenderHint(QPainter::Antialiasing, false);
    painter.setCompositionMode(erase ? QPainter::CompositionMode_Clear
                                     : QPainter::CompositionMode_Source);
    const QColor color =
            erase ? QColor(0, 0, 0, 255) : QColor(0, 180, 255, 110);
    painter.setPen(QPen(color, 2.0 * m_brushRadius, Qt::SolidLine, Qt::RoundCap,
                        Qt::RoundJoin));
    painter.drawLine(m_brushLast, point);
    painter.setPen(Qt::NoPen);
    painter.setBrush(color);
    painter.drawEllipse(point, m_brushRadius, m_brushRadius);
    m_brushLast = point;
    update();
}

void AnnotationCanvas::finishBrushStroke() {
    if (!m_brushEditing || !m_brushStrokeActive) return;
    m_brushStrokeActive = false;
    m_brushStrokeBaseline = QImage();
    m_brushStrokeCoverage = QImage();
    if (m_brushHistory.isEmpty() || m_brushMask == m_brushHistory.last())
        return;
    m_brushHistory.append(m_brushMask);
    m_brushRedo.clear();
    while (m_brushHistory.size() > m_brushMaxUndoSteps + 1 ||
           (m_brushHistory.size() > 2 &&
            quint64(m_brushHistory.size()) * m_brushMask.sizeInBytes() >
                    quint64(m_brushMaxUndoMemoryMb) * 1024 * 1024))
        m_brushHistory.removeAt(1);
    emit brushHistoryChanged(m_brushHistory.size() > 1, false);
}

void AnnotationCanvas::brushUndo() {
    if (!m_brushEditing || m_brushHistory.size() < 2) return;
    m_brushRedo.append(m_brushHistory.takeLast());
    m_brushMask = m_brushHistory.last();
    emit brushHistoryChanged(m_brushHistory.size() > 1, true);
    update();
}

void AnnotationCanvas::brushRedo() {
    if (!m_brushEditing || m_brushRedo.isEmpty()) return;
    m_brushMask = m_brushRedo.takeLast();
    m_brushHistory.append(m_brushMask);
    emit brushHistoryChanged(true, !m_brushRedo.isEmpty());
    update();
}

void AnnotationCanvas::startMagicWand(const QPointF& imagePoint,
                                      const QPointF& screenPoint) {
    clearMagicWand();
    const int seedX = int(std::round(imagePoint.x()));
    const int seedY = int(std::round(imagePoint.y()));
    if (seedX < 0 || seedY < 0 || seedX >= m_image.width() ||
        seedY >= m_image.height())
        return;
    const QImage rgb = m_image.convertToFormat(QImage::Format_RGB888);
    const LabColor seed = toLab(rgb.constScanLine(seedY) + seedX * 3);
    m_magicDistances.resize(rgb.width() * rgb.height());
    for (int y = 0; y < rgb.height(); ++y) {
        const uchar* row = rgb.constScanLine(y);
        for (int x = 0; x < rgb.width(); ++x) {
            const LabColor color = toLab(row + x * 3);
            const double dl = (color.l - seed.l) * m_magicLuminanceWeight;
            m_magicDistances[y * rgb.width() + x] = float(std::sqrt(
                    dl * dl + (color.a - seed.a) * (color.a - seed.a) +
                    (color.b - seed.b) * (color.b - seed.b)));
        }
    }
    m_magicActive = true;
    m_magicAnchor = screenPoint;
    m_start = QPointF(seedX, seedY);
    updateMagicWand(m_magicDefaultThreshold);
}

void AnnotationCanvas::updateMagicWand(int threshold) {
    if (!m_magicActive) return;
    m_magicThreshold = std::max(0, std::min(255, threshold));
    const int width = m_image.width(), height = m_image.height();
    m_magicMask.fill(0, width * height);
    QVector<int> queue;
    const int seed = int(m_start.y()) * width + int(m_start.x());
    queue.append(seed);
    m_magicMask[seed] = 1;
    for (int head = 0; head < queue.size(); ++head) {
        const int index = queue[head];
        const int x = index % width, y = index / width;
        const auto enqueue = [this, &queue](int next) {
            if (m_magicMask[next] == 0 &&
                m_magicDistances[next] <= m_magicThreshold) {
                m_magicMask[next] = 1;
                queue.append(next);
            }
        };
        if (x > 0) enqueue(index - 1);
        if (x + 1 < width) enqueue(index + 1);
        if (y > 0) enqueue(index - width);
        if (y + 1 < height) enqueue(index + width);
    }
    m_magicPolygon = largestMaskPolygon(m_magicMask.constData(), width, height,
                                        size_t(width));
    update();
}

void AnnotationCanvas::clearMagicWand() {
    m_magicActive = false;
    m_magicDistances.clear();
    m_magicMask.clear();
    m_magicPolygon.clear();
    update();
}

void AnnotationCanvas::finishMagicWand() {
    if (!m_magicActive) return;
    const QVector<QPointF> polygon =
            simplifyPolygon(m_magicPolygon, m_magicSimplifyEpsilon);
    clearMagicWand();
    if (polygon.size() < 3) return;
    emit editStarted();
    AnnotationShape shape;
    shape.type = QStringLiteral("polygon");
    shape.label = m_label;
    shape.points = polygon;
    m_shapes.append(shape);
    selectShape(m_shapes.size() - 1);
    emit shapeFinished(m_shapes.size() - 1);
    emit shapesChanged();
    update();
}

int AnnotationCanvas::hitShape(const QPointF& point,
                               int* vertex,
                               annotationCuboid::Face* face) const {
    *vertex = -1;
    if (face) *face = annotationCuboid::Face::None;
    const double radius = std::max(0.5, m_hitEpsilon) / m_scale;
    for (int i = m_shapes.size() - 1; i >= 0; --i) {
        const AnnotationShape& shape = m_shapes[i];
        if (!shape.visible) continue;
        if (isCuboid(shape) && shape.mask.isNull()) {
            if (!shape.locked) {
                *vertex = annotationCuboid::nearestControl(shape.points, point,
                                                           radius);
                if (*vertex >= 0) return i;
            }
            const auto hit = annotationCuboid::hitFace(shape.points, point);
            if (hit != annotationCuboid::Face::None) {
                if (face && !shape.locked) *face = hit;
                return i;
            }
            continue;
        }
        for (int j = 0; shape.mask.isNull() && j < shape.points.size(); ++j) {
            if (QLineF(point, shape.points[j]).length() <= radius) {
                *vertex = j;
                return i;
            }
        }
        if (!shape.mask.isNull()) {
            const int x = int(point.x()), y = int(point.y());
            if (x >= 0 && y >= 0 && x < shape.mask.width() &&
                y < shape.mask.height() && qAlpha(shape.mask.pixel(x, y)) > 0)
                return i;
            continue;
        }
        if (shape.points.isEmpty()) continue;
        // Upstream prefilter (f25112a1): a point outside the shape's bounding
        // box grown by the hit radius can hit neither the fill nor the stroke.
        const QRectF bounds = shape.type == QStringLiteral("circle") &&
                                              shape.points.size() >= 2
                                      ? circleBounds(shape)
                                      : QPolygonF(shape.points).boundingRect();
        if (!bounds.adjusted(-radius, -radius, radius, radius).contains(point))
            continue;
        QPainterPath path;
        path.moveTo(shape.points.first());
        for (int j = 1; j < shape.points.size(); ++j)
            path.lineTo(shape.points[j]);
        if (shape.type == QStringLiteral("circle") &&
            shape.points.size() >= 2) {
            path = QPainterPath();
            path.addEllipse(circleBounds(shape));
        } else if (closedType(shape.type))
            path.closeSubpath();
        QPainterPathStroker stroker;
        stroker.setWidth(2.0 * radius);
        if (path.contains(point) || stroker.createStroke(path).contains(point))
            return i;
    }
    return -1;
}

namespace {

// Source label_colormap(): entry 0 is the background black and the remaining
// entries cycle these 32 base colors.
const int kLabelColormap[32][3] = {
        {170, 170, 255}, {255, 170, 170}, {170, 255, 170}, {255, 255, 170},
        {170, 255, 255}, {255, 170, 255}, {85, 170, 255},  {255, 170, 0},
        {40, 255, 255},  {0, 255, 127},   {255, 105, 180}, {127, 255, 212},
        {255, 215, 0},   {100, 149, 237}, {255, 182, 193}, {64, 224, 208},
        {255, 223, 186}, {147, 112, 219}, {0, 191, 255},   {240, 128, 128},
        {152, 251, 152}, {173, 216, 230}, {255, 192, 203}, {221, 160, 221},
        {135, 206, 250}, {255, 250, 205}, {175, 238, 238}, {250, 128, 114},
        {154, 205, 50},  {32, 178, 170},  {255, 160, 122}, {176, 224, 230}};

QColor labelColormap(int index) {
    const int entry = ((index % 256) + 256) % 256;
    if (entry == 0) return Qt::black;
    const int(&rgb)[3] = kLabelColormap[(entry - 1) % 32];
    return QColor(rgb[0], rgb[1], rgb[2]);
}

// Source _grouped_shapes: every shape carrying a group_id, visible or not.
QHash<int, QVector<int>> groupedShapes(const QVector<AnnotationShape>& shapes) {
    QHash<int, QVector<int>> groups;
    for (int index = 0; index < shapes.size(); ++index) {
        const QJsonValue group =
                shapes[index].extra.value(QStringLiteral("group_id"));
        if (group.isDouble()) groups[group.toInt()].append(index);
    }
    return groups;
}

// Source _group_rect over the visible members; a point contributes its own
// position.
QRectF visibleGroupRect(const QVector<AnnotationShape>& shapes,
                        const QVector<int>& members) {
    QRectF result;
    for (int index : members) {
        const AnnotationShape& shape = shapes[index];
        if (!shape.visible || shape.points.isEmpty()) continue;
        const QRectF bounds =
                shape.type == QStringLiteral("point")
                        ? QRectF(shape.points.first(), shape.points.first())
                        : shapeBounds(shape);
        result = result.isNull() ? bounds : result.united(bounds);
    }
    return result;
}

QString groupLabel(int groupId, int count) {
    return QStringLiteral("G%1 · S%2").arg(groupId).arg(count);
}

}  // namespace

QRectF AnnotationCanvas::groupLabelRect(int groupId,
                                        int count,
                                        const QRectF& groupRect,
                                        int fontSize,
                                        double scale) {
    const QFontMetrics metrics(QFont(QStringLiteral("Arial"), fontSize));
    const double width =
            (metrics.tightBoundingRect(groupLabel(groupId, count)).width() +
             8) /
            scale;
    const double height = (metrics.height() + 4) / scale;
    return QRectF(groupRect.center().x() - width / 2.0,
                  groupRect.top() - 2 * height, width, height);
}

QColor AnnotationCanvas::groupLabelTextColor(const QColor& background) {
    const auto linear = [](int channel) {
        const double value = channel / 255.0;
        return value <= 0.04045 ? value / 12.92
                                : std::pow((value + 0.055) / 1.055, 2.4);
    };
    // WCAG relative luminance.
    const double luminance = 0.2126 * linear(background.red()) +
                             0.7152 * linear(background.green()) +
                             0.0722 * linear(background.blue());
    return luminance > 0.179 ? QColor(Qt::black) : QColor(Qt::white);
}

void AnnotationCanvas::paintLinking(QPainter& painter,
                                    const QVector<AnnotationShape>& shapes,
                                    double scale) const {
    // The last visible member of each group owns the link endpoint.
    QHash<int, QPointF> groupPoint;
    QJsonArray pairs;
    for (const AnnotationShape& shape : shapes) {
        if (!shape.visible) continue;
        const QJsonValue linking =
                shape.extra.value(QStringLiteral("kie_linking"));
        if (linking.isArray())
            for (const QJsonValue& link : linking.toArray()) pairs.append(link);
        const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
        static const QStringList linkable = {
                QStringLiteral("rectangle"), QStringLiteral("polygon"),
                QStringLiteral("rotation"), QStringLiteral("quadrilateral"),
                QStringLiteral("cuboid")};
        if (!group.isDouble() || shape.points.isEmpty() ||
            !linkable.contains(shape.type))
            continue;
        groupPoint[group.toInt()] = shapeBounds(shape).center();
    }
    painter.setPen(QPen(QColor(255, 128, 0),
                        std::max(1, int(std::lround(4.0 / scale))),
                        Qt::SolidLine));
    painter.setBrush(Qt::NoBrush);
    for (const QJsonValue& value : pairs) {
        const QJsonArray link = value.toArray();
        if (link.size() != 2 || !link[0].isDouble() || !link[1].isDouble())
            continue;
        const auto key = groupPoint.constFind(link[0].toInt());
        const auto target = groupPoint.constFind(link[1].toInt());
        if (key == groupPoint.constEnd() || target == groupPoint.constEnd())
            continue;
        painter.drawLine(*key, *target);
        const double angle =
                std::atan2(target->y() - key->y(), target->x() - key->x());
        const double size = std::max(1, int(std::lround(10.0 / scale)));
        // Half-open arrowhead, 30 degrees on each side of the link.
        const double spread = 0.523598775598298876;
        painter.drawPolygon(QPolygonF(
                QVector<QPointF>{*target,
                                 *target - QPointF(std::cos(angle - spread),
                                                   std::sin(angle - spread)) *
                                                   size,
                                 *target - QPointF(std::cos(angle + spread),
                                                   std::sin(angle + spread)) *
                                                   size}));
    }
}

void AnnotationCanvas::paintGroups(QPainter& painter,
                                   const QVector<AnnotationShape>& shapes,
                                   double scale) const {
    const QHash<int, QVector<int>> groups = groupedShapes(shapes);
    painter.save();
    for (auto it = groups.constBegin(); it != groups.constEnd(); ++it) {
        if (it.value().size() < 2) continue;
        const QRectF groupRect = visibleGroupRect(shapes, it.value());
        if (groupRect.isNull()) continue;
        const QColor groupColor =
                m_displayMode == DisplayMode::Group
                        ? displayOverrideColor(shapes[it.value().first()])
                        : labelColormap(it.key());
        const QString text = groupLabel(it.key(), it.value().size());
        for (int index : it.value()) {
            const AnnotationShape& shape = shapes[index];
            if (!shape.visible || shape.points.isEmpty()) continue;
            const QPointF center = shapeBounds(shape).center();
            const double radius = std::max(1.0, 3.0 / scale);
            painter.setPen(QPen(groupColor, std::max(1.0, 4.0 / scale),
                                Qt::SolidLine));
            painter.setBrush(Qt::NoBrush);
            painter.drawPolygon(QPolygonF(
                    QVector<QPointF>{center + QPointF(0, -radius),
                                     center + QPointF(-radius, radius),
                                     center + QPointF(radius, radius)}));
        }
        painter.setPen(
                QPen(QColor(0xEE, 0xEE, 0xEE), 1.0 / scale, Qt::DashLine));
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(groupRect);

        const QRectF labelRect =
                groupLabelRect(it.key(), it.value().size(), groupRect,
                               m_attributeFontSize, scale);
        const QPointF anchor(groupRect.center().x(), groupRect.top());
        painter.setPen(QPen(groupColor, 1.0 / scale, Qt::DashLine));
        painter.drawLine(anchor,
                         QPointF(labelRect.center().x(), labelRect.bottom()));
        painter.setPen(Qt::NoPen);
        painter.setBrush(groupColor);
        painter.drawEllipse(anchor, 2.0 / scale, 2.0 / scale);
        // The label is sized and drawn in screen pixels.
        painter.save();
        const QRectF screenRect = painter.transform().mapRect(labelRect);
        painter.resetTransform();
        painter.setFont(QFont(QStringLiteral("Arial"), m_attributeFontSize));
        const QFontMetrics metrics(painter.font());
        const QRect box(int(screenRect.left()), int(screenRect.top()),
                        metrics.tightBoundingRect(text).width() + 8,
                        metrics.height() + 4);
        painter.setPen(Qt::NoPen);
        painter.setBrush(groupColor);
        painter.drawRoundedRect(QRectF(box), 4.0, 4.0);
        painter.fillRect(QRect(box.left(), box.bottom() - 3, box.width(), 4),
                         groupColor);
        painter.setPen(groupLabelTextColor(groupColor));
        painter.drawText(QPoint(box.left() + 4,
                                box.bottom() + 1 - 2 - metrics.descent()),
                         text);
        painter.restore();
    }
    painter.restore();
}

int AnnotationCanvas::hitGroup(const QPointF& point) const {
    // Source _group_at_point: the group rect or its label selects the
    // smallest group.
    int hit = -1;
    double hitArea = std::numeric_limits<double>::max();
    const double tolerance = std::max(0.5, 6.0 / m_scale);
    const QHash<int, QVector<int>> groups = groupedShapes(m_shapes);
    for (auto it = groups.constBegin(); it != groups.constEnd(); ++it) {
        if (it.value().size() < 2) continue;
        const QRectF bounds = visibleGroupRect(m_shapes, it.value());
        if (bounds.isNull()) continue;
        const QRectF label =
                groupLabelRect(it.key(), it.value().size(), bounds,
                               m_attributeFontSize, m_scale)
                        .adjusted(-tolerance, -tolerance, tolerance, tolerance);
        if (!label.contains(point) && !bounds.contains(point)) continue;
        const double area = bounds.width() * bounds.height();
        if (area < hitArea) {
            hit = it.key();
            hitArea = area;
        }
    }
    return hit;
}

void AnnotationCanvas::moveVertex(AnnotationShape& shape,
                                  int vertex,
                                  const QPointF& point) {
    if (shape.locked) return;
    if (isCuboid(shape)) {
        if (annotationCuboid::moveControl(shape.points, vertex, point,
                                          m_cuboidMinDepth))
            syncCuboidDepth(shape);
        return;
    }
    if (shape.type == QStringLiteral("rectangle") && shape.points.size() == 4) {
        const QPointF opposite = shape.points[(vertex + 2) % 4];
        shape.points[(vertex + 1) % 4] =
                vertex % 2 == 0 ? QPointF(opposite.x(), point.y())
                                : QPointF(point.x(), opposite.y());
        shape.points[(vertex + 3) % 4] =
                vertex % 2 == 0 ? QPointF(point.x(), opposite.y())
                                : QPointF(opposite.x(), point.y());
        shape.points[vertex] = point;
        return;
    }
    if (shape.type == QStringLiteral("rotation") && shape.points.size() == 4) {
        const QPointF u = shape.points[(vertex + 1) % 4] - shape.points[vertex];
        const QPointF v = shape.points[(vertex + 3) % 4] - shape.points[vertex];
        const double uLength = std::hypot(u.x(), u.y());
        const double vLength = std::hypot(v.x(), v.y());
        if (uLength > 1e-6 && vLength > 1e-6) {
            const QPointF diagonal = shape.points[(vertex + 2) % 4] - point;
            shape.points[(vertex + 1) % 4] =
                    point + u * (dot(diagonal, u) / (uLength * uLength));
            shape.points[(vertex + 3) % 4] =
                    point + v * (dot(diagonal, v) / (vLength * vLength));
        }
    }
    shape.points[vertex] = point;
}

void AnnotationCanvas::cancelShape() {
    if (!m_creating) return;
    m_shapes.removeLast();
    m_creating = false;
    selectShape(-1);
    emit creationCanceled();
    update();
}

void AnnotationCanvas::mousePressEvent(QMouseEvent* event) {
    if (m_image.isNull()) return;
    updateTransform();
    // Source interaction_started: any press interrupts the zoom animation.
    m_zoomAnimation.stop();
    m_suppressContextMenu = false;
    const QPointF screenPoint = qtCompatMouseEventPos(event);
    const Qt::MouseButton button = event->button();
    // Pan gestures: the middle button, Space+left, and Alt+left while a
    // drawing tool is active (source _is_pan_gesture).
    if (button == Qt::MiddleButton ||
        (button == Qt::LeftButton &&
         (m_spaceHeld ||
          (drawing() && event->modifiers() == Qt::AltModifier)))) {
        m_panning = true;
        m_panButton = button;
        m_panStart = screenPoint;
        setCursor(Qt::ClosedHandCursor);
        event->accept();
        return;
    }
    // The right button drags to pan in edit mode and while drawing; the
    // release without a drag is still the right click. Ctrl starts the copy
    // drag instead (source mousePressEvent).
    if (button == Qt::RightButton &&
        (m_tool == QStringLiteral("edit") ||
         (drawing() && m_tool != QStringLiteral("magic_wand"))) &&
        !(event->modifiers() & Qt::ControlModifier)) {
        m_rightPanStart = screenPoint;
        m_rightPanArmed = true;
        m_rightPanning = false;
        event->accept();
        return;
    }
    const QPointF rawPoint = toImage(screenPoint);
    const QPointF point = clamp(rawPoint);
    if ((m_tool == QStringLiteral("sam_point") ||
         m_tool == QStringLiteral("sam_negative_point")) &&
        (event->button() == Qt::LeftButton ||
         event->button() == Qt::RightButton)) {
        if (!QRectF(QPointF(), m_image.size()).contains(rawPoint)) return;
        AnnotationShape mark;
        mark.type = QStringLiteral("point");
        mark.label =
                event->button() == Qt::RightButton ||
                                m_tool == QStringLiteral("sam_negative_point")
                        ? QStringLiteral("AUTOLABEL_REMOVE")
                        : QStringLiteral("AUTOLABEL_ADD");
        mark.points = {point};
        m_promptMarks.append(mark);
        emit promptChanged();
        update();
        return;
    }
    if ((m_tool == QStringLiteral("sam_box") ||
         m_tool == QStringLiteral("sam_positive_boxes") ||
         m_tool == QStringLiteral("sam_negative_boxes")) &&
        event->button() == Qt::LeftButton) {
        if (!QRectF(QPointF(), m_image.size()).contains(rawPoint)) return;
        m_promptBoxDragging = true;
        m_promptBoxStart = point;
        m_promptBox = QRectF(point, point);
        update();
        return;
    }
    if (m_brushEditing && button == Qt::LeftButton) {
        m_brushStrokeActive = true;
        m_brushStrokeOperation = effectiveBrushOperation(event->modifiers());
        if (m_brushStrokeOperation == 2) {
            m_brushStrokeBaseline = m_brushMask;
            m_brushStrokeCoverage =
                    QImage(m_brushMask.size(), QImage::Format_Grayscale8);
            m_brushStrokeCoverage.fill(0);
        }
        m_brushLast = point;
        m_hover = point;
        paintBrush(point, m_brushStrokeOperation);
        return;
    }
    if (m_brushEditing) return;
    if (button != Qt::LeftButton) {
        // Source mousePressEvent tail: Ctrl+right is no pan gesture and
        // prepares the context-menu selection; the Ctrl+right drag that
        // follows moves a shadow copy of it.
        if (button == Qt::RightButton && m_tool == QStringLiteral("edit"))
            prepareRightClick(rawPoint,
                              event->modifiers() & Qt::ControlModifier);
        return;
    }
    setFocus();
    finishKeyboardEdit();
    if (m_tool == QStringLiteral("magic_wand")) {
        startMagicWand(rawPoint, screenPoint);
        return;
    }
    if (m_tool == QStringLiteral("edit")) {
        // Upstream: a plain click on a relation chip selects that relation
        // (and drops the shape selection); a click elsewhere clears it.
        if (event->modifiers() == Qt::NoModifier && !m_brushEditing &&
            !m_creating && !m_rotating) {
            const int relation = relationLabelAt(screenPoint);
            if (relation >= 0) {
                setSelectedShapes(QVector<int>{});
                m_selectedRelation = relation;
                update();
                return;
            }
            if (m_selectedRelation >= 0) {
                m_selectedRelation = -1;
                update();
            }
        }
        if (m_rotating) {
            // Sticky handle (source c0fa744d): a second press points the
            // shape at the cursor and ends the grab; its release is swallowed.
            rotateSelectedTowards(rawPoint, event->modifiers());
            finishRotationDrag();
            m_rotationReleasePending = true;
            return;
        }
        // Source 07753945: Ctrl starts a rubber-band selection; the release
        // falls back to the click toggle when the mouse never dragged.
        if (event->modifiers() == Qt::ControlModifier && !m_brushEditing) {
            m_boxSelecting = true;
            m_boxSelectStart = screenPoint;
            m_boxSelectRect = QRectF();
            return;
        }
        // Alt is the vertex eraser gesture: it must not start a shape drag.
        if (event->modifiers() == Qt::AltModifier &&
            canEraseSelectedVertices()) {
            m_vertexErasing = true;
            m_vertexEraseChanged = false;
            return;
        }
        if (m_selected >= 0 && m_selected < m_shapes.size() &&
            !m_shapes[m_selected].locked &&
            m_shapes[m_selected].type == QStringLiteral("rotation")) {
            const QPointF handle = rotationHandle(m_shapes[m_selected]);
            if (QLineF(rawPoint, handle).length() <= 10.0 / m_scale) {
                m_rotating = true;
                m_dragChanged = false;
                m_rotationPoints = m_shapes[m_selected].points;
                const QPointF center =
                        (m_rotationPoints[0] + m_rotationPoints[2]) / 2.0;
                m_rotationStart = std::atan2(rawPoint.y() - center.y(),
                                             rawPoint.x() - center.x());
                return;
            }
        }
        int vertex = -1;
        annotationCuboid::Face face = annotationCuboid::Face::None;
        int index = hitShape(rawPoint, &vertex, &face);
        if (index < 0 && m_showGroups) {
            const int groupId = hitGroup(rawPoint);
            if (groupId >= 0) {
                QVector<int> selected;
                for (int row = 0; row < m_shapes.size(); ++row) {
                    const QJsonValue memberGroup = m_shapes[row].extra.value(
                            QStringLiteral("group_id"));
                    if (memberGroup.isDouble() &&
                        memberGroup.toInt() == groupId)
                        selected.append(row);
                }
                setSelectedShapes(selected);
                if (!selected.isEmpty()) index = selected.last();
                vertex = -1;
            }
        }
        // Dragging empty canvas space pans the view.
        // It must stay behind the group-selection branch above so a click
        // between grouped shapes still selects the whole group.
        if (index < 0 && m_selectedIndices.isEmpty() &&
            m_tool == QStringLiteral("edit")) {
            m_panning = true;
            m_panButton = button;
            m_panStart = qtCompatMouseEventPos(event);
            setCursor(Qt::ClosedHandCursor);
            return;
        }
        // Keep an existing multi-selection when the user presses one of its
        // members.  X-AnyLabeling moves the selected group as one unit; a
        // plain click on a selected member must therefore not collapse the
        // selection before the drag starts.
        if (index >= 0 && !(m_selectedIndices.size() > 1 &&
                            m_selectedIndices.contains(index)))
            selectShape(index);
        if (index >= 0 && !m_shapes[index].locked) {
            const bool groupDrag = m_selectedIndices.size() > 1 &&
                                   m_selectedIndices.contains(index);
            if (groupDrag) {
                for (int selected : m_selectedIndices) {
                    if (selected < 0 || selected >= m_shapes.size() ||
                        m_shapes[selected].locked)
                        return;
                }
                m_dragIndices = m_selectedIndices.values().toVector();
                std::sort(m_dragIndices.begin(), m_dragIndices.end());
                m_dragOriginalPoints.clear();
                m_dragOriginalMasks.clear();
                m_dragOriginalPoints.reserve(m_dragIndices.size());
                for (int selected : m_dragIndices) {
                    m_dragOriginalPoints.append(m_shapes[selected].points);
                    m_dragOriginalMasks.append(m_shapes[selected].mask);
                }
                m_dragStartPoint = point;
            } else {
                m_dragIndices = {index};
                m_dragOriginalPoints = {m_shapes[index].points};
                m_dragOriginalMasks = {m_shapes[index].mask};
                m_dragStartPoint = point;
            }
            m_dragging = true;
            m_dragChanged = false;
            m_dragVertex =
                    groupDrag || !m_shapes[index].mask.isNull() ? -1 : vertex;
            m_dragFace = groupDrag ? annotationCuboid::Face::None : face;
            m_last = rawPoint;
            QVector<AnnotationShape*> moving;
            for (int selected : m_dragIndices)
                moving.append(&m_shapes[selected]);
            calculateMoveOffsets(moving, rawPoint);
        }
        return;
    }
    if (!m_creating) {
        // Source: polygon/line/linestrip/rectangle/rotation/quadrilateral/
        // cuboid may start outside the image and are clipped when finished.
        const bool freeStart = m_tool == QStringLiteral("polygon") ||
                               m_tool == QStringLiteral("line") ||
                               m_tool == QStringLiteral("linestrip") ||
                               m_tool == QStringLiteral("rectangle") ||
                               m_tool == QStringLiteral("rotation") ||
                               m_tool == QStringLiteral("quadrilateral") ||
                               m_tool == QStringLiteral("cuboid");
        if (outOfPixmap(rawPoint) && !freeStart) return;
        const QPointF start = freeStart ? rawPoint : point;
        emit editStarted();
        AnnotationShape shape;
        shape.type = m_tool;
        shape.label = m_label;
        shape.points.append(start);
        m_shapes.append(shape);
        m_creating = true;
        m_start = start;
        selectShape(m_shapes.size() - 1);
        if (m_tool == QStringLiteral("point")) finishShape();
    } else if (m_tool == QStringLiteral("polygon") ||
               m_tool == QStringLiteral("linestrip") ||
               m_tool == QStringLiteral("quadrilateral")) {
        // Raw vertices; the finalise clips them to the image.
        m_shapes.last().points.append(rawPoint);
        if (m_tool == QStringLiteral("quadrilateral") &&
            m_shapes.last().points.size() == 4)
            finishShape();
        update();
    }
}

void AnnotationCanvas::mouseMoveEvent(QMouseEvent* event) {
    if (m_image.isNull()) return;
    if (m_autoDecode && !m_promptMarks.isEmpty() &&
        (m_tool == QLatin1String("sam_point") ||
         m_tool == QLatin1String("sam_negative_point"))) {
        const QPointF pos = toImage(qtCompatMouseEventPos(event));
        if (QRectF(QPointF(), m_image.size()).contains(pos) &&
            m_promptMarks.constLast().type == QLatin1String("point") &&
            QLineF(m_promptMarks.constLast().points.first(), pos).length() >=
                    5) {
            m_autoDecodePosition = pos;
            if (!m_autoDecodeTimer->isActive()) m_autoDecodeTimer->start();
        }
    }
    if (event->buttons() & Qt::RightButton) {
        // An armed right drag pans (source mouseMoveEvent). Ctrl+right is not
        // armed and moves the shadow copies; brush, magic wand and drawing
        // moves fall through to their own branches below.
        if (m_rightPanArmed) {
            const QPointF screen = qtCompatMouseEventPos(event);
            if (!m_rightPanning) {
                if ((screen - m_rightPanStart).manhattanLength() <
                    QApplication::startDragDistance()) {
                    event->accept();
                    return;
                }
                m_rightPanning = true;
                m_suppressContextMenu = true;
                setCursor(Qt::ClosedHandCursor);
            }
            panBy(screen - m_rightPanStart);
            m_rightPanStart = screen;
            event->accept();
            return;
        }
        if (!m_brushEditing && !m_magicActive && !drawing()) {
            updateTransform();
            const QPointF copyPoint = toImage(qtCompatMouseEventPos(event));
            if (!m_shapesCopy.isEmpty()) {
                QVector<AnnotationShape*> copies;
                for (AnnotationShape& copy : m_shapesCopy) copies.append(&copy);
                setCursor(Qt::SizeAllCursor);
                boundedMoveShapes(copies, copyPoint);
            } else if (!m_selectedIndices.isEmpty()) {
                m_shapesCopy.clear();
                for (int index : m_selectedIndices) {
                    if (index < 0 || index >= m_shapes.size()) continue;
                    AnnotationShape copy = m_shapes[index];
                    copy.locked = false;
                    m_shapesCopy.append(copy);
                }
            }
            update();
            event->accept();
            return;
        }
    }
    if (m_panning) {
        // The gesture ends as soon as its button is released.
        if (!(event->buttons() & m_panButton)) {
            m_panning = false;
            restorePanCursor();
        } else {
            m_pan += qtCompatMouseEventPos(event) - m_panStart;
            m_panStart = qtCompatMouseEventPos(event);
            constrainPan();
            emit viewChanged();
            update();
        }
        return;
    }
    if (m_magicActive) {
        const QPointF delta = qtCompatMouseEventPos(event) - m_magicAnchor;
        const int threshold =
                m_magicDefaultThreshold +
                int(std::hypot(delta.x(), delta.y()) / m_magicDragSensitivity);
        if (threshold != m_magicThreshold) updateMagicWand(threshold);
        return;
    }
    if (m_boxSelecting) {
        if (event->buttons() & Qt::LeftButton) {
            const QPointF current = qtCompatMouseEventPos(event);
            // Source _update_box_selection: the rectangle only appears once
            // the press moved past the drag distance.
            if (!m_boxSelectRect.isNull() ||
                (current - m_boxSelectStart).manhattanLength() >=
                        QApplication::startDragDistance())
                m_boxSelectRect =
                        QRectF(m_boxSelectStart, current).normalized();
            update();
        }
        event->accept();
        return;
    }
    updateTransform();
    const QPointF rawPoint = toImage(qtCompatMouseEventPos(event));
    const QPointF point = clamp(rawPoint);
    // The creation preview follows the raw cursor (source _sync_drawing_line).
    m_hover = m_creating ? rawPoint : point;
    if (event->modifiers() == Qt::AltModifier && canEraseSelectedVertices()) {
        if (event->buttons() & Qt::LeftButton) {
            m_vertexErasing = true;
            eraseSelectedVertexAt(rawPoint);
        }
        return;
    }
    // Match the source vertex_selected hover signal: it drives the
    // Remove-selected-point action without consuming the move event.
    if (!m_promptBoxDragging && !m_brushEditing && !m_rotating && !m_dragging) {
        int hoverVertex = -1;
        const int hoverShape = hitShape(rawPoint, &hoverVertex);
        if (hoverVertex != m_hoverVertex || hoverShape != m_hoverShape) {
            m_hoverVertex = hoverVertex;
            m_hoverShape = hoverShape;
            update();
        }
        emit vertexHovered(hoverVertex >= 0 &&
                           (hoverShape < 0 || !isCuboid(m_shapes[hoverShape])));
    } else if (m_hoverVertex != -1) {
        m_hoverVertex = -1;
    }
    if (m_promptBoxDragging) {
        m_promptBox = QRectF(m_promptBoxStart, point).normalized();
        update();
        return;
    }
    if (m_brushEditing) {
        if (m_brushStrokeActive)
            paintBrush(point, m_brushStrokeOperation);
        else
            update();
        return;
    }
    if (m_rotating && m_selected >= 0) {
        rotateSelectedTowards(toImage(qtCompatMouseEventPos(event)),
                              event->modifiers());
    } else if (m_dragging && m_selected >= 0) {
        const AnnotationShape& current = qAsConst(m_shapes)[m_selected];
        if (isCuboid(current) && m_dragIndices.size() == 1) {
            auto next = current.points;
            bool changed = false;
            if (m_dragVertex >= 0)
                changed = annotationCuboid::moveControl(
                        next, m_dragVertex, rawPoint, m_cuboidMinDepth);
            else if (m_dragFace == annotationCuboid::Face::Front) {
                const QPointF delta = rawPoint - m_last;
                changed = !delta.isNull();
                for (QPointF& item : next) item += delta;
            } else
                changed = annotationCuboid::moveFace(
                        next, m_dragFace, rawPoint - m_last, m_cuboidMinDepth);
            if (changed) {
                if (!m_dragChanged) emit editStarted();
                // snapshot() shares the outer QVector until the next mutable
                // access. Acquire the reference after the signal so editing
                // cannot mutate the undo snapshot through an old reference.
                AnnotationShape& edited = m_shapes[m_selected];
                edited.points = next;
                syncCuboidDepth(edited);
                m_dragChanged = true;
            }
            m_last = rawPoint;
            update();
            return;
        }
        if (!m_dragChanged) emit editStarted();
        m_dragChanged = true;
        // Source mouseMoveEvent: vertex moves go through
        // bounded_move_vertex, whole shapes through bounded_move_shapes;
        // the latter keeps the union box inside the pixmap.
        QVector<AnnotationShape*> moving;
        for (int index : m_dragIndices)
            if (index >= 0 && index < m_shapes.size())
                moving.append(&m_shapes[index]);
        if (m_dragVertex >= 0 && !moving.isEmpty()) {
            boundedMoveVertex(*moving.first(), m_dragVertex, rawPoint);
        } else {
            boundedMoveShapes(moving, rawPoint);
        }
        // Masks follow the total translation of the first vertex from the
        // press snapshot, so fractional moves never accumulate rounding.
        for (int group = 0; group < moving.size(); ++group) {
            AnnotationShape& shape = *moving[group];
            const bool snapshot = group < m_dragOriginalPoints.size() &&
                                  group < m_dragOriginalMasks.size() &&
                                  !m_dragOriginalPoints[group].isEmpty();
            if (snapshot && !m_dragOriginalMasks[group].isNull()) {
                const QPointF delta = shape.points.first() -
                                      m_dragOriginalPoints[group].first();
                shape.mask = movedMask(m_dragOriginalMasks[group], delta);
            }
            if (isCuboid(shape)) syncCuboidDepth(shape);
        }
        // Upstream store_moving_shape: the reset follows every move, on the
        // unlocked shapes only.
        for (AnnotationShape* moved : moving)
            if (!moved->locked) resetRotationWithinBounds(*moved);
        m_last = point;
    } else if (m_creating && m_tool != QStringLiteral("polygon") &&
               m_tool != QStringLiteral("linestrip") &&
               m_tool != QStringLiteral("quadrilateral")) {
        updateCreatingShape(rawPoint, event->modifiers());
    } else if (m_creating && m_brushPolygonMode &&
               m_tool == QStringLiteral("polygon") && !m_shapes.isEmpty()) {
        // Upstream brush polygon drawing (6c4bc687/974ad8d7): the freehand
        // stroke appends a vertex once the pointer moved brush_point_distance
        // screen pixels, and closes when it reaches its start point.
        QVector<QPointF>& points = m_shapes.last().points;
        const double radius = std::max(0.5, m_hitEpsilon) / m_scale;
        const QPointF stroke = point - points.last();
        const double length2 =
                stroke.x() * stroke.x() + stroke.y() * stroke.y();
        const double t =
                length2 > 0.0
                        ? std::clamp(QPointF::dotProduct(
                                             points.first() - points.last(),
                                             stroke) /
                                             length2,
                                     0.0, 1.0)
                        : 0.0;
        const bool reachesStart =
                points.size() >= 3 &&
                (QLineF(point, points.first()).length() <= radius ||
                 QLineF(points.first(), points.last() + t * stroke).length() <=
                         radius);
        if (reachesStart) {
            finishShape();
            return;
        }
        if (std::sqrt(length2) * m_scale >= m_brushPointDistance) {
            points.append(point);
            update();
        }
        return;
    }
    if (m_creating && m_tool == QStringLiteral("linestrip") &&
        !m_shapes.isEmpty() && !m_shapes.last().points.isEmpty())
        emit lineMeasured(QLineF(m_shapes.last().points.last(), point).length(),
                          point);
    update();
}

void AnnotationCanvas::mouseReleaseEvent(QMouseEvent* event) {
    if (m_promptBoxDragging && event->button() == Qt::LeftButton) {
        updateTransform();
        m_promptBox = QRectF(m_promptBoxStart,
                             clamp(toImage(qtCompatMouseEventPos(event))))
                              .normalized();
        m_promptBoxDragging = false;
        // The existing local single-box tool replaces its previous box. The
        // explicit multi-box modes retain ordered positive/negative marks.
        if (m_tool == QStringLiteral("sam_box"))
            m_promptMarks.erase(
                    std::remove_if(
                            m_promptMarks.begin(), m_promptMarks.end(),
                            [](const AnnotationShape& mark) {
                                return mark.type ==
                                               QLatin1String("rectangle") &&
                                       mark.label ==
                                               QLatin1String("AUTOLABEL_ADD");
                            }),
                    m_promptMarks.end());
        if (m_promptBox.width() >= 2 && m_promptBox.height() >= 2) {
            AnnotationShape mark;
            mark.type = QStringLiteral("rectangle");
            mark.label = m_tool == QStringLiteral("sam_negative_boxes")
                                 ? QStringLiteral("AUTOLABEL_REMOVE")
                                 : QStringLiteral("AUTOLABEL_ADD");
            mark.points = {m_promptBox.topLeft(), m_promptBox.topRight(),
                           m_promptBox.bottomRight(), m_promptBox.bottomLeft()};
            m_promptMarks.append(mark);
        }
        emit promptChanged();
        update();
        return;
    }
    bool rightClick = false;
    if (event->button() == Qt::RightButton && m_rightPanArmed) {
        rightClick = !m_rightPanning;
        m_rightPanArmed = false;
        m_rightPanning = false;
        restorePanCursor();
        if (!rightClick) {
            // The drag panned the view instead of clicking; the next press
            // clears the suppression.
            event->accept();
            return;
        }
    }
    if (m_panning && event->button() == m_panButton) {
        m_panning = false;
        m_panButton = Qt::NoButton;
        restorePanCursor();
        event->accept();
        return;
    }
    if (m_brushEditing) {
        // Source _brush_mouse_release: a left release ends the stroke, a
        // right click leaves brush mode.
        if (event->button() == Qt::LeftButton)
            finishBrushStroke();
        else if (event->button() == Qt::RightButton && rightClick)
            setBrushEditing(false);
        return;
    }
    if (m_magicActive) {
        if (event->button() == Qt::RightButton) finishMagicWand();
        return;
    }
    if (event->button() == Qt::RightButton) {
        // Source mouseReleaseEvent: a plain right click selects what is under
        // the cursor here (the armed press returned early); Ctrl+right was
        // prepared on the press. The menu follows through the context menu
        // event, which a right drag suppressed.
        if (rightClick && m_tool == QStringLiteral("edit"))
            prepareRightClick(toImage(qtCompatMouseEventPos(event)), false);
        restorePanCursor();
        return;
    }
    if (event->button() != Qt::LeftButton) return;
    if (m_boxSelecting) {
        finishBoxSelection();
        return;
    }
    if (m_rotationReleasePending) {
        m_rotationReleasePending = false;
        return;
    }
    if (m_rotating) {
        // An undragged grab stays armed for hover rotation (source c0fa744d).
        if (m_dragChanged) finishRotationDrag();
        return;
    }
    if (m_vertexErasing) {
        m_vertexErasing = false;
        if (m_vertexEraseChanged) emit shapesChanged();
        m_vertexEraseChanged = false;
        update();
        return;
    }
    if (m_dragging) {
        m_dragging = false;
        m_dragFace = annotationCuboid::Face::None;
        if (m_dragChanged) emit shapesChanged();
        m_dragIndices.clear();
        m_dragOriginalPoints.clear();
        m_dragOriginalMasks.clear();
    } else if (m_creating && m_tool != QStringLiteral("polygon") &&
               m_tool != QStringLiteral("linestrip") &&
               m_tool != QStringLiteral("quadrilateral")) {
        finishShape();
    }
}

void AnnotationCanvas::mouseDoubleClickEvent(QMouseEvent* event) {
    // Source: the right button and the pan gestures never finish a shape;
    // the second click is handled as a press instead.
    if (event->button() == Qt::RightButton ||
        event->button() == Qt::MiddleButton ||
        (event->button() == Qt::LeftButton &&
         (m_spaceHeld ||
          (drawing() && event->modifiers() == Qt::AltModifier)))) {
        mousePressEvent(event);
        return;
    }
    if (event->button() == Qt::LeftButton && m_creating && m_doubleClickClose &&
        (m_tool == QStringLiteral("polygon") ||
         m_tool == QStringLiteral("linestrip")))
        finishShape();
    else if (event->button() == Qt::LeftButton &&
             m_tool == QStringLiteral("edit")) {
        updateTransform();
        // A double click on the selected relation chip opens its editor.
        if (event->modifiers() == Qt::NoModifier) {
            const int relation = relationLabelAt(qtCompatMouseEventPos(event));
            if (relation >= 0 && relation == m_selectedRelation) {
                emit relationEditRequested(relation);
                return;
            }
        }
        int vertex = -1;
        const int index =
                hitShape(clamp(toImage(qtCompatMouseEventPos(event))), &vertex);
        // Upstream f908db51: a plain double click on a vertex of an unlocked
        // polygon removes it before any label editing (independent of the
        // Double Click Edit Label switch) and always keeps three vertices.
        if (index >= 0 && vertex >= 0 && !m_brushEditing &&
            event->modifiers() == Qt::NoModifier &&
            m_shapes[index].type == QStringLiteral("polygon") &&
            !m_shapes[index].locked && m_shapes[index].points.size() > 3) {
            selectShape(index);
            emit editStarted();
            m_shapes[index].points.removeAt(vertex);
            m_hover = QPointF();
            emit vertexHovered(false);
            emit shapesChanged();
            update();
            return;
        }
        if (m_doubleClickEditLabel && index >= 0) {
            selectShape(index);
            emit shapeDoubleClicked(index);
        }
    }
}

void AnnotationCanvas::finishShape() {
    if (!m_creating || m_shapes.isEmpty()) return;
    AnnotationShape& shape = m_shapes.last();
    const int minimum = shape.type == QStringLiteral("polygon") ? 3
                        : shape.type == QStringLiteral("point") ? 1
                                                                : 2;
    if (shape.points.size() < minimum ||
        (shape.points.size() > 1 &&
         QLineF(shape.points.first(), shape.points.last()).length() < 1.0)) {
        cancelShape();
        return;
    } else {
        // Upstream creation finalise resets before clipping to the pixmap;
        // a shape that degenerates is discarded.
        resetRotationWithinBounds(shape);
        if (!clipShapeToPixmap(shape, m_image.width(), m_image.height())) {
            cancelShape();
            return;
        }
        emit shapeFinished(m_shapes.size() - 1);
    }
    m_creating = false;
    emit shapesChanged();
    update();
}

void AnnotationCanvas::wheelEvent(QWheelEvent* event) {
    const Qt::KeyboardModifiers modifiers = event->modifiers();
    const QPoint delta = event->angleDelta().isNull() ? event->pixelDelta()
                                                      : event->angleDelta();
    if (delta.isNull()) {
        event->accept();
        return;
    }
    // Upstream: only Alt+wheel resizes the brush. Qt on Windows maps
    // Alt+vertical wheel to the horizontal axis, hence the fallback.
    if (m_brushEditing && modifiers == Qt::AltModifier) {
        const int brushDelta = delta.y() != 0 ? delta.y() : delta.x();
        if (brushDelta != 0)
            setBrushRadius(m_brushRadius + (brushDelta > 0 ? 1 : -1));
        event->accept();
        return;
    }
    updateTransform();
    const QPointF cursor = qtCompatWheelEventPos(event);
    const QPointF anchor = toImage(cursor);
    // Upstream: Alt+wheel edits the single selected rectangle instead of
    // zooming (the switch defaults to off).
    if (m_wheelRectangleEditing && m_tool == QStringLiteral("edit") &&
        m_selectedIndices.size() == 1 && m_selected >= 0 &&
        m_selected < m_shapes.size() &&
        m_shapes[m_selected].type == QStringLiteral("rectangle") &&
        !m_shapes[m_selected].locked && modifiers == Qt::AltModifier) {
        if (delta.y() == 0) {
            event->accept();
            return;
        }
        emit editStarted();
        AnnotationShape& shape = m_shapes[m_selected];
        const QRectF bounds =
                QRectF(shape.points[0], shape.points[2]).normalized();
        const bool outward = delta.y() > 0;
        if (bounds.contains(anchor)) {
            // Source _scale_rectangle: scale about the center; any corner
            // leaving the image cancels the whole step.
            const QPointF center = bounds.center();
            const double factor =
                    std::max(0.1, outward ? 1.0 + m_wheelScaleStep
                                          : 1.0 - m_wheelScaleStep);
            QVector<QPointF> next;
            next.reserve(shape.points.size());
            for (const QPointF& point : shape.points) {
                const QPointF candidate = center + (point - center) * factor;
                if (candidate.x() < 0 || candidate.y() < 0 ||
                    candidate.x() >= m_image.width() ||
                    candidate.y() >= m_image.height()) {
                    next.clear();
                    break;
                }
                next.append(candidate);
            }
            if (next.size() == shape.points.size()) shape.points = next;
        } else {
            // Source _adjust_rectangle_edge: move the edge nearest to the
            // cursor; inside the box span the outside axis wins.
            QString closest;
            const bool left = anchor.x() < bounds.left();
            const bool right = anchor.x() > bounds.right();
            const bool top = anchor.y() < bounds.top();
            const bool bottom = anchor.y() > bounds.bottom();
            if (left) {
                closest = QStringLiteral("left");
            } else if (right) {
                closest = QStringLiteral("right");
            } else if (top) {
                closest = QStringLiteral("top");
            } else if (bottom) {
                closest = QStringLiteral("bottom");
            } else {
                const double distances[4] = {
                        std::abs(anchor.x() - bounds.left()),
                        std::abs(anchor.x() - bounds.right()),
                        std::abs(anchor.y() - bounds.top()),
                        std::abs(anchor.y() - bounds.bottom())};
                const char* names[4] = {"left", "right", "top", "bottom"};
                closest = QLatin1String(
                        names[std::min_element(distances, distances + 4) -
                              distances]);
            }
            const double step =
                    outward ? m_wheelAdjustStep : -m_wheelAdjustStep;
            for (QPointF& point : shape.points) {
                if (closest == QLatin1String("left") &&
                    std::abs(point.x() - bounds.left()) < 1e-6)
                    point.setX(std::max(0.0, point.x() - step));
                else if (closest == QLatin1String("right") &&
                         std::abs(point.x() - bounds.right()) < 1e-6)
                    point.setX(std::min(double(m_image.width() - 1),
                                        point.x() + step));
                else if (closest == QLatin1String("top") &&
                         std::abs(point.y() - bounds.top()) < 1e-6)
                    point.setY(std::max(0.0, point.y() - step));
                else if (closest == QLatin1String("bottom") &&
                         std::abs(point.y() - bounds.bottom()) < 1e-6)
                    point.setY(std::min(double(m_image.height() - 1),
                                        point.y() + step));
            }
        }
        emit shapesChanged();
        update();
        event->accept();
        return;
    }
    // Shift+Alt+wheel moves the compare view split.
    if (modifiers == (Qt::AltModifier | Qt::ShiftModifier) &&
        !m_compareImage.isNull()) {
        if (delta.y() == 0) {
            event->accept();
            return;
        }
        setCompareSplit(std::clamp(
                m_compareSplit + (delta.y() > 0 ? 0.02 : -0.02), 0.0, 1.0));
        event->accept();
        return;
    }
    const bool traditional =
            m_wheelNavigationMode == QStringLiteral("traditional");
    if (modifiers == Qt::ControlModifier ||
        (modifiers == Qt::NoModifier && !traditional)) {
        // with Ctrl/Command key
        // zoom
        zoomRequest(delta.y(), cursor);
    } else if (modifiers == Qt::ShiftModifier ||
               (modifiers == Qt::NoModifier && traditional)) {
        // scroll: source scroll_request, units = -delta * 0.1 with the
        // 20px single step, i.e. the image follows the wheel by 2*delta.
        m_zoomAnimation.stop();
        panBy(QPointF(2.0 * delta.x(), 2.0 * delta.y()));
    }
    event->accept();
}

void AnnotationCanvas::keyPressEvent(QKeyEvent* event) {
    if (m_brushEditing && event->key() == Qt::Key_Escape) {
        setBrushEditing(false, true);
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
        m_spaceHeld = true;
        setCursor(Qt::OpenHandCursor);
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Shift && !event->isAutoRepeat() && m_creating &&
        !m_shapes.isEmpty() &&
        (m_shapes.last().type == QStringLiteral("rectangle") ||
         m_shapes.last().type == QStringLiteral("rotation"))) {
        // Re-sync the live endpoint with the square constraint applied,
        // matching the source modifier-press resync.
        updateCreatingShape(m_hover, event->modifiers());
        event->accept();
        return;
    }
    if (event->modifiers() &
        (Qt::ControlModifier | Qt::AltModifier | Qt::MetaModifier)) {
        // Upstream closes a keyboard edit burst before any modified key.
        finishKeyboardEdit();
        QWidget::keyPressEvent(event);
        return;
    }
    if (event->key() == Qt::Key_Escape && m_rotating) {
        finishRotationDrag();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Escape && m_boxSelecting) {
        cancelBoxSelection();
        event->accept();
        return;
    }
    // Upstream move_by_keyboard: arrow keys nudge the selected shapes.
    if (m_tool == QStringLiteral("edit") && !m_creating && !m_brushEditing) {
        QPointF direction;
        switch (event->key()) {
            case Qt::Key_Up:
                direction = QPointF(0.0, -1.0);
                break;
            case Qt::Key_Down:
                direction = QPointF(0.0, 1.0);
                break;
            case Qt::Key_Left:
                direction = QPointF(-1.0, 0.0);
                break;
            case Qt::Key_Right:
                direction = QPointF(1.0, 0.0);
                break;
            default:
                break;
        }
        if (!direction.isNull()) {
            moveSelectedBy(direction, event->modifiers());
            event->accept();
            return;
        }
    }
    if (event->key() == Qt::Key_Escape) {
        if (m_creating)
            cancelShape();
        else if (m_magicActive)
            clearMagicWand();
        else if (m_tool.startsWith(QStringLiteral("sam_")))
            clearPrompt();
        else if (!m_brushEditing) {
            finishKeyboardEdit();
            m_hoverVertex = m_hoverShape = -1;
            emit vertexHovered(false);
            setSelectedShapes({});
            setTool(QStringLiteral("edit"));
        }
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Delete && !m_creating && !m_brushEditing) {
        // The canvas owns deletion; handle Delete here so the edit works even
        // when the action-shortcut dispatch layer is bypassed. A selected
        // relation chip takes precedence over the shape selection.
        finishKeyboardEdit();
        if (m_showLabels && m_selectedRelation >= 0)
            emit relationDeleteRequested(m_selectedRelation);
        else
            deleteSelected();
        event->accept();
        return;
    }
    QWidget::keyPressEvent(event);
}

void AnnotationCanvas::finishKeyboardEdit() {
    if (!m_keyboardEditing) return;
    m_keyboardEditing = false;
    if (m_keyboardChanged) {
        for (int index : m_selectedIndices) {
            if (index < 0 || index >= m_shapes.size() || m_shapes[index].locked)
                continue;
            resetRotationWithinBounds(m_shapes[index]);
        }
        emit shapesChanged();
    }
}

void AnnotationCanvas::moveSelectedBy(const QPointF& direction,
                                      Qt::KeyboardModifiers modifiers) {
    if (m_selectedIndices.isEmpty()) return;
    // Upstream _active_group_shapes: Shift only accelerates when every shape
    // of the selection shares one group id and the whole group is selected.
    bool grouped = m_showGroups && !m_selectedIndices.isEmpty();
    int groupId = -1;
    for (int index : m_selectedIndices) {
        if (index < 0 || index >= m_shapes.size()) return;
        // The source aborts the move when a group member is locked.
        if (m_shapes[index].locked) return;
        const QJsonValue group =
                m_shapes[index].extra.value(QStringLiteral("group_id"));
        if (!group.isDouble()) {
            grouped = false;
            continue;
        }
        if (groupId < 0) groupId = group.toInt();
        if (group.toInt() != groupId) grouped = false;
    }
    if (grouped) {
        for (int i = 0; i < m_shapes.size(); ++i) {
            const QJsonValue group =
                    m_shapes[i].extra.value(QStringLiteral("group_id"));
            if (group.isDouble() && group.toInt() == groupId &&
                !m_selectedIndices.contains(i)) {
                grouped = false;
                break;
            }
        }
    }
    // Source bounded_move_shapes: clamp so the selection stays inside the
    // image instead of refusing the whole move.
    const double speed =
            (modifiers & Qt::ShiftModifier) && grouped ? 10.0 : 1.0;
    const double width = m_image.width();
    const double height = m_image.height();
    double minX = width, minY = height, maxX = 0.0, maxY = 0.0;
    bool hasPoint = false;
    for (int index : m_selectedIndices) {
        for (const QPointF& point : m_shapes[index].points) {
            minX = std::min(minX, point.x());
            minY = std::min(minY, point.y());
            maxX = std::max(maxX, point.x());
            maxY = std::max(maxY, point.y());
            hasPoint = true;
        }
    }
    if (!hasPoint) return;
    const QPointF delta(
            std::max(-minX, std::min(width - maxX, direction.x() * speed)),
            std::max(-minY, std::min(height - maxY, direction.y() * speed)));
    if (delta.isNull()) return;
    if (!m_keyboardEditing) {
        emit editStarted();
        m_keyboardEditing = true;
        m_keyboardChanged = false;
    }
    for (int index : m_selectedIndices) {
        AnnotationShape& shape = m_shapes[index];
        for (QPointF& point : shape.points) point += delta;
        if (!shape.mask.isNull()) shape.mask = movedMask(shape.mask, delta);
    }
    m_keyboardChanged = true;
    update();
}

void AnnotationCanvas::rotateSelectedBy(double degrees) {
    bool eligible = false;
    for (int index : m_selectedIndices) {
        if (index < 0 || index >= m_shapes.size()) continue;
        if (!m_shapes[index].locked &&
            m_shapes[index].type == QStringLiteral("rotation") &&
            m_shapes[index].points.size() == 4) {
            eligible = true;
            break;
        }
    }
    if (!eligible) return;
    if (!m_keyboardEditing) {
        emit editStarted();
        m_keyboardEditing = true;
        m_keyboardChanged = false;
    }
    const double radians = degrees * 3.14159265358979323846 / 180.0;
    for (int index : m_selectedIndices) {
        if (index < 0 || index >= m_shapes.size() || m_shapes[index].locked ||
            m_shapes[index].type != QStringLiteral("rotation") ||
            m_shapes[index].points.size() != 4)
            continue;
        const QPointF center =
                (m_shapes[index].points[0] + m_shapes[index].points[2]) / 2.0;
        for (QPointF& point : m_shapes[index].points)
            point = rotated(point, center, radians);
    }
    m_keyboardChanged = true;
    update();
}

void AnnotationCanvas::rotateSelectedTowards(const QPointF& point,
                                             Qt::KeyboardModifiers modifiers) {
    if (m_selected < 0 || m_selected >= m_shapes.size() ||
        m_rotationPoints.size() != 4 || m_shapes[m_selected].locked)
        return;
    const QPointF center = (m_rotationPoints[0] + m_rotationPoints[2]) / 2.0;
    double angle = std::atan2(point.y() - center.y(), point.x() - center.x()) -
                   m_rotationStart;
    if (modifiers & Qt::ShiftModifier) {
        constexpr double step = 0.2617993877991494;
        angle = std::round(angle / step) * step;
    }
    if (std::abs(angle) < 1e-8) {
        update();
        return;
    }
    if (!m_dragChanged) emit editStarted();
    m_dragChanged = true;
    // snapshot() shares the outer QVector until the next mutable access:
    // acquire the reference only after the undo signal.
    AnnotationShape& shape = m_shapes[m_selected];
    for (int i = 0; i < 4; ++i)
        shape.points[i] = rotated(m_rotationPoints[i], center, angle);
    // Upstream _store_rotated_shape stores each rotation step after the
    // reset, so a box dragged past the image snaps back axis-aligned.
    resetRotationWithinBounds(shape);
    update();
}

void AnnotationCanvas::finishRotationDrag() {
    m_rotating = false;
    if (m_dragChanged) emit shapesChanged();
    update();
}

void AnnotationCanvas::cancelBoxSelection() {
    m_boxSelecting = false;
    m_boxSelectRect = QRectF();
    update();
}

void AnnotationCanvas::finishBoxSelection() {
    m_boxSelecting = false;
    updateTransform();
    QVector<int> selected = m_selectedIndices.values().toVector();
    std::sort(selected.begin(), selected.end());
    if (m_boxSelectRect.isNull()) {
        // No drag: the press degrades to the Ctrl+click toggle.
        int vertex = -1;
        const int index = hitShape(toImage(m_boxSelectStart), &vertex, nullptr);
        if (index >= 0) {
            if (m_selectedIndices.contains(index))
                selected.removeAll(index);
            else
                selected.append(index);
        }
    } else {
        const QRectF rect = QRectF(toImage(m_boxSelectRect.topLeft()),
                                   toImage(m_boxSelectRect.bottomRight()))
                                    .normalized();
        for (int i = 0; i < m_shapes.size(); ++i) {
            const AnnotationShape& shape = m_shapes[i];
            if (m_selectedIndices.contains(i) || !shape.visible ||
                shape.locked || shape.points.isEmpty())
                continue;
            // Source: only shapes fully enclosed by the rectangle are added.
            const QRectF bounds = shapeBounds(shape);
            if (rect.contains(bounds.topLeft()) &&
                rect.contains(bounds.bottomRight()))
                selected.append(i);
        }
    }
    m_boxSelectRect = QRectF();
    setSelectedShapes(selected);
    update();
}

bool AnnotationCanvas::canEraseSelectedVertices() const {
    if (m_tool != QStringLiteral("edit") || m_creating || m_brushEditing ||
        m_selectedIndices.size() != 1 || m_selected < 0 ||
        m_selected >= m_shapes.size())
        return false;
    const AnnotationShape& shape = m_shapes[m_selected];
    return !shape.locked && (shape.type == QStringLiteral("polygon") ||
                             shape.type == QStringLiteral("linestrip"));
}

void AnnotationCanvas::eraseSelectedVertexAt(const QPointF& point) {
    if (!canEraseSelectedVertices()) return;
    const AnnotationShape& shape = m_shapes[m_selected];
    const int minimum = shape.type == QStringLiteral("polygon") ? 3 : 2;
    int nearest = -1;
    double best = m_hitEpsilon / m_scale;
    for (int i = 0; i < shape.points.size(); ++i) {
        const double distance = QLineF(point, shape.points[i]).length();
        if (distance <= best) {
            best = distance;
            nearest = i;
        }
    }
    if (nearest < 0) return;
    if (!m_vertexEraseChanged) emit editStarted();
    m_hoverVertex = -1;
    m_hoverShape = -1;
    emit vertexHovered(false);
    // Fewer than the minimum points left: the source removes the whole shape
    // and clears the selection.
    if (m_shapes[m_selected].points.size() <= minimum) {
        m_shapes.removeAt(m_selected);
        m_selected = -1;
        m_selectedIndices.clear();
        m_vertexErasing = false;
        m_vertexEraseChanged = false;
        emit shapeSelected(-1);
        emit shapesChanged();
    } else {
        m_shapes[m_selected].points.removeAt(nearest);
        m_vertexEraseChanged = true;
    }
    update();
}

void AnnotationCanvas::keyReleaseEvent(QKeyEvent* event) {
    if (!event->isAutoRepeat()) finishKeyboardEdit();
    if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
        m_spaceHeld = false;
        if (!m_panning)
            setCursor(m_tool == QStringLiteral("edit") ? Qt::ArrowCursor
                                                       : Qt::CrossCursor);
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Shift && !event->isAutoRepeat() && m_creating &&
        !m_shapes.isEmpty() &&
        (m_shapes.last().type == QStringLiteral("rectangle") ||
         m_shapes.last().type == QStringLiteral("rotation"))) {
        // Recompute the live endpoint without the square constraint.
        updateCreatingShape(m_hover, event->modifiers());
        event->accept();
        return;
    }
    QWidget::keyReleaseEvent(event);
}
