// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QApplication>
#include <QContextMenuEvent>
#include <QCoreApplication>
#include <QEventLoop>
#include <QFont>
#include <QFontMetrics>
#include <QJsonArray>
#include <QKeyEvent>
#include <QLineEdit>
#include <QMouseEvent>
#include <QPainter>
#include <QSettings>
#include <QSlider>
#include <QTemporaryDir>
#include <QTimer>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "AnnotationCanvas.h"
#include "AnnotationNavigator.h"

namespace {
void mouse(AnnotationCanvas& canvas,
           QEvent::Type type,
           const QPointF& point,
           Qt::MouseButton button = Qt::LeftButton,
           Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
    const Qt::MouseButtons buttons =
            type == QEvent::MouseButtonRelease ? Qt::NoButton : button;
    QMouseEvent event(type, point, button, buttons, modifiers);
    QCoreApplication::sendEvent(&canvas, &event);
}

void wheel(QWidget& widget,
           const QPointF& point,
           int delta,
           Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
    QWheelEvent event(point.toPoint(), point.toPoint(), QPoint(),
                      QPoint(0, delta), Qt::NoButton, modifiers,
                      Qt::NoScrollPhase, false);
    QCoreApplication::sendEvent(&widget, &event);
}

// Source zoom animation: 90 ms OutCubic; run the loop past its end.
void settleZoom() {
    QEventLoop loop;
    QTimer::singleShot(250, &loop, &QEventLoop::quit);
    loop.exec();
}

void drag(AnnotationCanvas& canvas,
          const QPointF& from,
          const QPointF& to,
          Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
    mouse(canvas, QEvent::MouseButtonPress, from, Qt::LeftButton, modifiers);
    mouse(canvas, QEvent::MouseMove, to, Qt::LeftButton, modifiers);
    mouse(canvas, QEvent::MouseButtonRelease, to, Qt::LeftButton, modifiers);
}

void finish(AnnotationCanvas& canvas) {
    QKeyEvent event(QEvent::KeyPress, Qt::Key_Return, Qt::NoModifier);
    QCoreApplication::sendEvent(&canvas, &event);
}

}  // namespace

namespace {
class AnnotationCanvasTest : public ::testing::Test {
protected:
    AnnotationCanvas editor;
    AnnotationShape rectangle;
    void SetUp() override {
        editor.resize(400, 400);
        editor.setImage(QImage(100, 100, QImage::Format_RGB32));
        editor.show();
        QCoreApplication::processEvents();
        rectangle.type = QStringLiteral("rectangle");
        rectangle.points = {QPointF(10, 10), QPointF(30, 10), QPointF(30, 30),
                            QPointF(10, 30)};
    }
    QPointF screen(double x, double y) const {
        // Source scale_fit_window: (400 - 2) / 100 with a 2 px margin.
        const double scale = editor.zoomFactor();
        return QPointF(200 + (x - 50) * scale, 200 + (y - 50) * scale);
    }
};
}  // namespace

TEST(AnnotationCanvas, NavigatorPreservesFractionalBoundaryCoordinates) {
    // A fractional click just outside the image must not navigate, even when
    // rounding it to an integer would land on the image border.
    AnnotationNavigator navigator;
    navigator.resize(200, 200);
    navigator.setImage(QImage(100, 100, QImage::Format_RGB32));
    int navigationCount = 0;
    QPointF navigation;
    QObject::connect(&navigator, &AnnotationNavigator::navigationRequested,
                     [&](const QPointF& point) {
                         ++navigationCount;
                         navigation = point;
                     });
    // Source NavigatorDialog: the 24 px zoom row sits above the thumbnail
    // area, which keeps a 10 px margin: 156 x 156 at (22, 34).
    QMouseEvent outside(QEvent::MouseButtonPress, QPointF(21.75, 100.25),
                        Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(&navigator, &outside);
    ASSERT_TRUE((navigationCount == 0))
            << "Navigator must reject fractional clicks outside the image";
    QMouseEvent inside(QEvent::MouseButtonPress, QPointF(22.25, 100.25),
                       Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(&navigator, &inside);
    ASSERT_TRUE((navigationCount == 1 &&
                 std::abs(navigation.x() - 0.25 / 156.0) < 1e-9 &&
                 std::abs(navigation.y() - 66.25 / 156.0) < 1e-9))
            << "Navigator must normalize the original fractional coordinates";
}

TEST(AnnotationCanvas, AttributeFontSizeUsesUpstreamRange) {
    AnnotationCanvas canvas;
    EXPECT_EQ(canvas.attributeFontSize(), 8);
    canvas.setAttributeFontSize(6);
    EXPECT_EQ(canvas.attributeFontSize(), 6);
    canvas.setAttributeFontSize(48);
    EXPECT_EQ(canvas.attributeFontSize(), 48);
    canvas.setAttributeFontSize(5);
    EXPECT_EQ(canvas.attributeFontSize(), 6);
    canvas.setAttributeFontSize(49);
    EXPECT_EQ(canvas.attributeFontSize(), 48);
}

TEST(AnnotationCanvas, DisplayAdjustmentsPreserveSourcePixelsAndClampOpacity) {
    AnnotationCanvas display;
    // Format_Grayscale16 requires Qt 5.13+; images can never carry that
    // format on Qt 5.12 (Ubuntu focal), so skip the 16-bit cases there.
#if QT_VERSION >= QT_VERSION_CHECK(5, 13, 0)
    QImage gray16(2, 1, QImage::Format_Grayscale16);
    auto* grayRow = reinterpret_cast<quint16*>(gray16.scanLine(0));
    grayRow[0] = 1000;
    grayRow[1] = 3000;
    display.setImage(gray16);
    display.setBrightnessContrast(100, 75);  // brightness 2.0, contrast 1.5
    const auto* adjusted = reinterpret_cast<const quint16*>(
            display.displayImage().constScanLine(0));
    const double expectedMean = 2000.0;
    const auto expected = [expectedMean](double value) {
        return static_cast<quint16>(std::max(
                0.0, std::min(65535.0,
                              value * 2.0 * 1.5 + expectedMean * 2.0 * -0.5)));
    };
    ASSERT_TRUE((adjusted[0] == expected(1000.0) &&
                 adjusted[1] == expected(3000.0) &&
                 reinterpret_cast<const quint16*>(gray16.constScanLine(0))[0] ==
                         1000))
            << "Display adjustment must preserve source pixels and apply the "
               "16-bit brightness/contrast formula";
    display.setBrightnessContrast(50, 50);
    ASSERT_TRUE((display.displayImage().constBits() == gray16.constBits()))
            << "Neutral display adjustment must reuse the source image";
#endif
    QImage rgb(1, 1, QImage::Format_RGB32);
    rgb.setPixel(0, 0, qRgb(50, 75, 100));
    display.setImage(rgb);
    display.setBrightness(100);
    ASSERT_TRUE((display.displayImage().pixel(0, 0) == qRgb(100, 150, 200) &&
                 rgb.pixel(0, 0) == qRgb(50, 75, 100)))
            << "RGB display brightness must not change the source pixel";
    QImage rgbFixture(5, 1, QImage::Format_RGB32);
    const QRgb fixturePixels[] = {qRgb(1, 2, 3), qRgb(7, 29, 51),
                                  qRgb(50, 75, 100), qRgb(80, 120, 140),
                                  qRgb(240, 250, 255)};
    for (int x = 0; x < 5; ++x) rgbFixture.setPixel(x, 0, fixturePixels[x]);
    display.setImage(rgbFixture);
    display.setBrightnessContrast(65, 75);
    const QRgb expectedPillow[] = {qRgb(0, 0, 0), qRgb(0, 3, 46),
                                   qRgb(45, 93, 142), qRgb(103, 181, 220),
                                   qRgb(255, 255, 255)};
    for (int x = 0; x < 5; ++x) {
        const QRgb actual = display.displayImage().pixel(x, 0);
        ASSERT_TRUE((actual == expectedPillow[x]))
                << "RGB display adjustment must match Pillow integer blending";
    }
    display.setShapeOpacity(-10);
    ASSERT_TRUE((display.shapeOpacity() == 0))
            << "Shape opacity must clamp to the supported range";
    display.setShapeOpacity(110);
    ASSERT_TRUE((display.shapeOpacity() == 100))
            << "Shape opacity must clamp at 100 percent";
}

TEST(AnnotationCanvas, GeometryToolsCreateSerializableShapes) {
    AnnotationCanvas canvas;
    canvas.resize(400, 400);
    canvas.setImage(QImage(100, 100, QImage::Format_RGB32));
    canvas.show();
    QCoreApplication::processEvents();
    canvas.setCurrentLabel(QStringLiteral("object"));

    canvas.setTool(QStringLiteral("rectangle"));
    drag(canvas, QPointF(50, 50), QPointF(150, 150));
    canvas.setTool(QStringLiteral("rotation"));
    drag(canvas, QPointF(170, 50), QPointF(240, 120));
    canvas.setTool(QStringLiteral("circle"));
    drag(canvas, QPointF(250, 50), QPointF(330, 130));
    canvas.setTool(QStringLiteral("line"));
    drag(canvas, QPointF(50, 170), QPointF(140, 220));
    canvas.setTool(QStringLiteral("point"));
    mouse(canvas, QEvent::MouseButtonPress, QPointF(180, 180));
    mouse(canvas, QEvent::MouseButtonRelease, QPointF(180, 180));
    canvas.setTool(QStringLiteral("cuboid"));
    drag(canvas, QPointF(250, 170), QPointF(330, 250));
    canvas.setTool(QStringLiteral("quadrilateral"));
    for (const QPointF& p : {QPointF(30, 260), QPointF(80, 260),
                             QPointF(90, 310), QPointF(40, 320)}) {
        mouse(canvas, QEvent::MouseButtonPress, p);
        mouse(canvas, QEvent::MouseButtonRelease, p);
    }
    canvas.setTool(QStringLiteral("polygon"));
    for (const QPointF& p :
         {QPointF(120, 260), QPointF(170, 260), QPointF(150, 310)}) {
        mouse(canvas, QEvent::MouseButtonPress, p);
        mouse(canvas, QEvent::MouseButtonRelease, p);
    }
    finish(canvas);
    canvas.setTool(QStringLiteral("linestrip"));
    for (const QPointF& p : {QPointF(210, 280), QPointF(290, 300)}) {
        mouse(canvas, QEvent::MouseButtonPress, p);
        mouse(canvas, QEvent::MouseButtonRelease, p);
    }
    finish(canvas);

    const auto& shapes = canvas.shapes();
    ASSERT_TRUE((shapes.size() == 9))
            << "Nine geometry tools must create nine shapes";
    ASSERT_TRUE((shapes[0].points.size() == 4))
            << "Rectangle must store four corners";
    ASSERT_TRUE((shapes[5].points.size() == 8))
            << "Cuboid must store eight corners";
    for (const AnnotationShape& shape : shapes) {
        const AnnotationShape roundTrip =
                AnnotationShape::fromJson(shape.toJson());
        ASSERT_TRUE((roundTrip.type == shape.type &&
                     roundTrip.points.size() == shape.points.size()))
                << "Shape JSON round-trip failed";
    }
}

TEST(AnnotationCanvas, BrushPolygonModeSamplesStrokeAndClosesAtStart) {
    AnnotationCanvas canvas;
    canvas.resize(400, 400);
    canvas.setImage(QImage(100, 100, QImage::Format_RGB32));
    canvas.show();
    QCoreApplication::processEvents();
    canvas.setCurrentLabel(QStringLiteral("object"));
    canvas.setTool(QStringLiteral("polygon"));
    canvas.setBrushPolygonMode(true);

    // One press starts the stroke; the freehand stroke appends a vertex only
    // after brush_point_distance screen pixels (25 at scale 4).
    mouse(canvas, QEvent::MouseButtonPress, QPointF(100, 100));
    mouse(canvas, QEvent::MouseButtonRelease, QPointF(100, 100));
    mouse(canvas, QEvent::MouseMove, QPointF(110, 100));
    ASSERT_TRUE((canvas.shapes().last().points.size() == 1))
            << "A short move must not append a vertex";
    mouse(canvas, QEvent::MouseMove, QPointF(150, 100));
    mouse(canvas, QEvent::MouseMove, QPointF(150, 150));
    mouse(canvas, QEvent::MouseMove, QPointF(100, 150));
    ASSERT_TRUE((canvas.shapes().last().points.size() == 4))
            << "The stroke must sample a vertex per 25 screen pixels";

    // Returning to the start point closes the polygon and latches the mode.
    mouse(canvas, QEvent::MouseMove, QPointF(104, 100));
    ASSERT_TRUE((!canvas.creating() && canvas.shapes().size() == 1 &&
                 canvas.shapes().first().points.size() == 4))
            << "Reaching the start must close the brush polygon";
    ASSERT_TRUE(canvas.brushPolygonMode())
            << "Brush polygon mode must stay on across strokes";
    canvas.setTool(QStringLiteral("edit"));
    ASSERT_TRUE((!canvas.brushPolygonMode()))
            << "The edit tool must leave brush polygon mode";
}

TEST(AnnotationCanvas, LegacyRectangleMetadataAndVisibilityRoundTrip) {
    QJsonObject source;
    source.insert(QStringLiteral("label"), QStringLiteral("person"));
    source.insert(QStringLiteral("shape_type"), QStringLiteral("rectangle"));
    source.insert(QStringLiteral("points"),
                  QJsonArray{QJsonArray{1, 2}, QJsonArray{3, 4}});
    source.insert(QStringLiteral("score"), 0.86);
    source.insert(
            QStringLiteral("attributes"),
            QJsonObject{{QStringLiteral("pose"), QStringLiteral("left")}});
    const QJsonObject restored = AnnotationShape::fromJson(source).toJson();
    ASSERT_TRUE(
            (restored.value(QStringLiteral("score")).toDouble() == 0.86 &&
             restored.value(QStringLiteral("attributes")).toObject() ==
                     source.value(QStringLiteral("attributes")).toObject() &&
             restored.value(QStringLiteral("points")).toArray().size() == 4))
            << "Legacy rectangle and custom fields must survive JSON "
               "round-trip";
    source.insert(QStringLiteral("visible"), false);
    const AnnotationShape hidden = AnnotationShape::fromJson(source);
    ASSERT_TRUE(
            (!hidden.visible &&
             !hidden.toJson().value(QStringLiteral("visible")).toBool(true)))
            << "Hidden shape visibility must survive JSON round-trip";
}

TEST_F(AnnotationCanvasTest, GeometryEditsEmitUndoOnlyForChanges) {
    editor.setShapes({rectangle});
    int edits = 0;
    int changes = 0;
    int cancellations = 0;
    QObject::connect(&editor, &AnnotationCanvas::editStarted,
                     [&edits]() { ++edits; });
    QObject::connect(&editor, &AnnotationCanvas::shapesChanged,
                     [&changes]() { ++changes; });
    QObject::connect(&editor, &AnnotationCanvas::creationCanceled,
                     [&cancellations]() { ++cancellations; });
    mouse(editor, QEvent::MouseButtonPress, screen(10, 10));
    mouse(editor, QEvent::MouseButtonRelease, screen(10, 10));
    ASSERT_TRUE((edits == 0 && changes == 0))
            << "A click without movement must not create an undo entry";
    drag(editor, screen(10, 10), screen(5, 6));
    const auto& corners = editor.shapes().first().points;
    ASSERT_TRUE((edits == 1 && changes == 1 && corners[0] == QPointF(5, 6) &&
                 corners[1] == QPointF(30, 6) &&
                 corners[2] == QPointF(30, 30) && corners[3] == QPointF(5, 30)))
            << "Rectangle corner drag must preserve four right angles";

    AnnotationShape rotation;
    rotation.type = QStringLiteral("rotation");
    rotation.points = {QPointF(20, 20), QPointF(40, 20), QPointF(40, 40),
                       QPointF(20, 40)};
    editor.setShapes({rotation});
    editor.selectShape(0);
    drag(editor, screen(30, 20) - QPointF(0, 32), screen(48.5, 30));
    const AnnotationShape turned = editor.shapes().first();
    const double angle =
            turned.toJson().value(QStringLiteral("direction")).toDouble();
    ASSERT_TRUE((std::abs(angle - 1.5707963267948966) < 0.03 &&
                 std::abs(turned.points[0].x() - 40) < 0.1))
            << "Rotation handle must turn geometry and update direction";

    AnnotationShape cuboid;
    cuboid.type = QStringLiteral("cuboid");
    cuboid.points = {QPointF(10, 10), QPointF(30, 10), QPointF(30, 30),
                     QPointF(10, 30), QPointF(15, 5),  QPointF(35, 5),
                     QPointF(35, 25), QPointF(15, 25)};
    const QJsonObject cuboidData =
            cuboid.toJson().value(QStringLiteral("cuboid3d")).toObject();
    ASSERT_TRUE((cuboidData.value(QStringLiteral("depth_vector")).toArray() ==
                         QJsonArray{5, -5} &&
                 cuboidData.value(QStringLiteral("vertices2d_order"))
                                 .toArray()
                                 .size() == 8))
            << "Cuboid export must include upstream depth metadata";

    editor.setShapes({});
    editor.setTool(QStringLiteral("polygon"));
    const int changesBeforeDraft = changes;
    mouse(editor, QEvent::MouseButtonPress, screen(10, 10));
    mouse(editor, QEvent::MouseButtonRelease, screen(10, 10));
    QKeyEvent escape(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QCoreApplication::sendEvent(&editor, &escape);
    ASSERT_TRUE((editor.shapes().isEmpty() && cancellations == 1 &&
                 changes == changesBeforeDraft))
            << "Canceling a draft must not mark the document changed";
}

TEST_F(AnnotationCanvasTest,
       MagicWandAndBrushRespectConnectedRegionsUndoAndCancel) {
    QImage magicImage(100, 100, QImage::Format_RGB32);
    magicImage.fill(Qt::black);
    for (int y = 10; y < 30; ++y)
        for (int x = 10; x < 30; ++x) magicImage.setPixelColor(x, y, Qt::red);
    magicImage.setPixelColor(90, 90, Qt::red);
    editor.setImage(magicImage);
    editor.setTool(QStringLiteral("magic_wand"));
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20));
    mouse(editor, QEvent::MouseButtonRelease, screen(20, 20));
    // Source mouseReleaseEvent: a right release finishes the magic wand.
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20), Qt::RightButton);
    ASSERT_TRUE((editor.shapes().isEmpty()))
            << "Right press must not finish the magic wand";
    mouse(editor, QEvent::MouseButtonRelease, screen(20, 20), Qt::RightButton);
    ASSERT_TRUE((editor.shapes().size() == 1 &&
                 editor.shapes()[0].type == QStringLiteral("polygon") &&
                 editor.shapes()[0].points.size() == 4 &&
                 editor.shapes()[0].points.contains(QPointF(10, 10)) &&
                 editor.shapes()[0].points.contains(QPointF(29, 29))))
            << "Magic wand must extract only the seed-connected region";

    editor.setTool(QStringLiteral("edit"));
    editor.selectShape(0);
    const QVector<QPointF> original = editor.shapes()[0].points;
    editor.setBrushRadius(8);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Selected polygon must enter brush mode";
    drag(editor, screen(28, 20), screen(43, 20));
    editor.brushUndo();
    editor.setBrushEditing(false);
    ASSERT_TRUE((editor.shapes()[0].points == original))
            << "Undoing a brush stroke must restore the original polygon";
    editor.setBrushEditing(true);
    drag(editor, screen(28, 20), screen(43, 20));
    editor.setBrushEditing(false);
    double rightmost = 0;
    for (const QPointF& point : editor.shapes()[0].points)
        rightmost = std::max(rightmost, point.x());
    ASSERT_TRUE((rightmost > 45))
            << "Brush addition must extend the saved polygon";
    const QVector<QPointF> expanded = editor.shapes()[0].points;
    editor.setBrushEditing(true);
    drag(editor, screen(43, 20), screen(43, 20), Qt::ControlModifier);
    editor.setBrushEditing(false, true);
    ASSERT_TRUE((editor.shapes()[0].points == expanded))
            << "Canceling a brush erase must preserve saved geometry";
    editor.setBrushEditing(true);
    drag(editor, screen(48, 20), screen(48, 20), Qt::ControlModifier);
    editor.setBrushEditing(false);
    double erasedRightmost = 0;
    for (const QPointF& point : editor.shapes()[0].points)
        erasedRightmost = std::max(erasedRightmost, point.x());
    ASSERT_TRUE((erasedRightmost < rightmost))
            << "Ctrl brush stroke must erase pixels";
}

TEST_F(AnnotationCanvasTest,
       InstanceBrushPreservesExactMaskHolesIslandsAndTinyObjects) {
    editor.setBrushRadius(8);
    QImage exact(100, 100, QImage::Format_ARGB32);
    exact.fill(Qt::transparent);
    {
        QPainter painter(&exact);
        painter.fillRect(QRect(10, 10, 60, 60), QColor(0, 180, 255, 110));
        painter.setCompositionMode(QPainter::CompositionMode_Clear);
        painter.fillRect(QRect(30, 30, 20, 20), Qt::transparent);
        painter.setCompositionMode(QPainter::CompositionMode_Source);
        painter.fillRect(QRect(80, 80, 5, 5), QColor(0, 180, 255, 110));
    }
    AnnotationShape ring;
    ring.type = QStringLiteral("polygon");
    ring.label = QStringLiteral("ring");
    ring.points = {QPointF(10, 10), QPointF(70, 10), QPointF(70, 70),
                   QPointF(10, 70)};
    ring.mask = exact;
    editor.setShapes({ring});
    editor.selectShape(0);
    editor.setBrushLabel(QStringLiteral("ring"));
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Exact mask must reopen in brush mode";
    editor.setBrushErase(true);
    drag(editor, screen(20, 20), screen(20, 20));
    editor.setBrushEditing(false);
    const AnnotationShape restoredMask =
            AnnotationShape::fromJson(editor.shapes().first().toJson());
    ASSERT_TRUE((!restoredMask.mask.isNull() &&
                 qAlpha(restoredMask.mask.pixel(40, 40)) == 0 &&
                 qAlpha(restoredMask.mask.pixel(82, 82)) > 0 &&
                 qAlpha(restoredMask.mask.pixel(20, 20)) == 0 &&
                 qAlpha(restoredMask.mask.pixel(60, 60)) > 0))
            << "Brush save must retain holes, detached islands and erased "
               "pixels";
    editor.setBrushErase(false);

    editor.setShapes({ring});
    editor.selectShape(0);
    editor.setBrushRadius(3);
    editor.setBrushOperation(2);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Instance mask must enter invert brush mode";
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20));
    mouse(editor, QEvent::MouseMove, screen(30, 30));
    mouse(editor, QEvent::MouseMove, screen(35, 35));
    mouse(editor, QEvent::MouseMove, screen(40, 40));
    mouse(editor, QEvent::MouseButtonRelease, screen(40, 40));
    editor.brushUndo();
    editor.brushRedo();
    editor.setBrushEditing(false);
    ASSERT_TRUE((qAlpha(editor.shapes()[0].mask.pixel(20, 20)) == 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(40, 40)) > 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(60, 60)) > 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(82, 82)) > 0))
            << "Invert stroke must toggle ring and hole pixels once without "
               "losing islands";
    editor.setBrushOperation(0);

    editor.setShapes({ring});
    editor.selectShape(0);
    editor.setBrushLabel(QStringLiteral("ring"));
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Brush must enter before right-click exit test";
    // Source _brush_mouse_release: the right release leaves brush mode;
    // a right drag that pans keeps it (the armed press is consumed first).
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20), Qt::RightButton);
    ASSERT_TRUE((editor.brushEditing()))
            << "Right press must keep brush mode until the release";
    mouse(editor, QEvent::MouseButtonRelease, screen(20, 20), Qt::RightButton);
    ASSERT_TRUE((!editor.brushEditing()))
            << "Right click release must exit brush mode";

    QImage tiny(100, 100, QImage::Format_ARGB32);
    tiny.fill(Qt::transparent);
    tiny.setPixel(50, 50, qRgba(0, 180, 255, 110));
    AnnotationShape tinyShape;
    tinyShape.type = QStringLiteral("polygon");
    tinyShape.label = QStringLiteral("tiny");
    tinyShape.points = {QPointF(50, 50), QPointF(51, 50), QPointF(51, 51),
                        QPointF(50, 51)};
    tinyShape.mask = tiny;
    editor.setShapes({tinyShape});
    editor.selectShape(0);
    editor.setBrushLabel(QStringLiteral("tiny-renamed"));
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Single-pixel mask must enter brush mode";
    editor.setBrushEditing(false);
    ASSERT_TRUE(
            (editor.shapes().size() == 1 &&
             editor.shapes().first().label == QStringLiteral("tiny-renamed") &&
             qAlpha(editor.shapes().first().mask.pixel(50, 50)) > 0))
            << "Brush commit must retain a single-pixel instance";
}

TEST_F(AnnotationCanvasTest,
       SemanticBrushKeepsClassesExclusiveAndHonorsBackgroundIdentity) {
    QImage background(100, 100, QImage::Format_ARGB32_Premultiplied);
    background.fill(qRgba(0, 180, 255, 110));
    QImage foreground(100, 100, QImage::Format_ARGB32_Premultiplied);
    foreground.fill(Qt::transparent);
    {
        QPainter painter(&foreground);
        painter.fillRect(QRect(10, 10, 20, 20), QColor(0, 180, 255, 110));
        painter.setCompositionMode(QPainter::CompositionMode_Clear);
        painter.fillRect(QRect(20, 20, 4, 4), Qt::transparent);
    }
    for (int y = 0; y < background.height(); ++y)
        for (int x = 0; x < background.width(); ++x)
            if (qAlpha(foreground.pixel(x, y)) > 0)
                background.setPixel(x, y, 0);
    AnnotationShape classZero;
    classZero.type = QStringLiteral("polygon");
    classZero.label = QStringLiteral("background");
    classZero.points = {QPointF(0, 0), QPointF(100, 0), QPointF(100, 100),
                        QPointF(0, 100)};
    classZero.mask = background;
    classZero.extra.insert(QStringLiteral("class_id"), 0);
    AnnotationShape classOne;
    classOne.type = QStringLiteral("polygon");
    classOne.label = QStringLiteral("object");
    classOne.points = {QPointF(10, 10), QPointF(30, 10), QPointF(30, 30),
                       QPointF(10, 30)};
    classOne.mask = foreground;
    classOne.extra.insert(QStringLiteral("class_id"), 1);
    editor.setShapes({classZero, classOne});
    editor.selectShape(1);
    editor.setBrushLabel(QStringLiteral("object"));
    editor.setBrushClassId(1);
    editor.setBrushRadius(2);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Semantic mask must enter brush mode";
    drag(editor, screen(40, 40), screen(40, 40));
    editor.setBrushEditing(false);
    ASSERT_TRUE((qAlpha(editor.shapes()[1].mask.pixel(40, 40)) > 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(40, 40)) == 0 &&
                 qAlpha(editor.shapes()[1].mask.pixel(22, 22)) == 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(22, 22)) > 0))
            << "Semantic paint must clear other classes and retain holes";
    editor.setBrushErase(true);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Semantic mask must reopen for reverse painting";
    drag(editor, screen(15, 15), screen(15, 15));
    editor.setBrushEditing(false);
    ASSERT_TRUE((qAlpha(editor.shapes()[1].mask.pixel(15, 15)) == 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(15, 15)) > 0))
            << "Semantic erase must restore the background class";
    editor.setBrushErase(false);
    AnnotationShape road = classZero;
    road.label = QStringLiteral("road");
    editor.setShapes({road, classOne});
    editor.selectShape(1);
    editor.setBrushLabel(QStringLiteral("object"));
    editor.setBrushClassId(1);
    editor.setBrushErase(true);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Non-background class map must enter brush mode";
    drag(editor, screen(15, 15), screen(15, 15));
    editor.setBrushEditing(false);
    ASSERT_TRUE((qAlpha(editor.shapes()[1].mask.pixel(15, 15)) == 0 &&
                 qAlpha(editor.shapes()[0].mask.pixel(15, 15)) == 0))
            << "Erasing must not assume semantic class zero is background";
    editor.setBrushErase(false);
    editor.setBrushLabel(QStringLiteral("replacement"));
    editor.setBrushClassId(2);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Semantic class must reopen in brush mode";
    editor.setBrushEditing(false);
    ASSERT_TRUE((editor.shapes()[1].label == QStringLiteral("replacement") &&
                 editor.shapes()[1]
                                 .extra.value(QStringLiteral("class_id"))
                                 .toInt(-1) == 2))
            << "Changing brush target must update semantic class ID";
}

TEST_F(AnnotationCanvasTest,
       BrushCreatesClassAwareTargetsAndCancelsWithoutEmptyShapes) {
    editor.setShapes({});
    editor.setBrushLabel(QStringLiteral("new-class"));
    editor.setBrushClassId(7);
    editor.setBrushRadius(4);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "Brush must start without a selected instance when a class is "
               "set";
    drag(editor, screen(35, 35), screen(55, 55));
    editor.setBrushEditing(false);
    ASSERT_TRUE((editor.shapes().size() == 1 &&
                 editor.shapes().first().label == QStringLiteral("new-class") &&
                 editor.shapes().first()
                                 .extra.value(QStringLiteral("class_id"))
                                 .toInt(-1) == 7 &&
                 qAlpha(editor.shapes().first().mask.pixel(45, 45)) > 0))
            << "Brush must create a class-aware polygon when no instance is "
               "selected";
    editor.setShapes({});
    editor.setBrushLabel(QStringLiteral("cancelled"));
    editor.setBrushClassId(8);
    ASSERT_TRUE((editor.setBrushEditing(true)))
            << "New brush target must be cancellable";
    drag(editor, screen(35, 35), screen(55, 55));
    editor.setBrushEditing(false, true);
    ASSERT_TRUE((editor.shapes().isEmpty()))
            << "Cancelling a new brush target must not create an empty shape";
}

TEST(AnnotationCanvas, MaskVisibilityAndOpacityAffectOnlyRenderedPixels) {
    // Mask visibility is an independent view layer. Hiding it must change
    // only the rendered pixels; the stored alpha mask must remain intact.
    AnnotationCanvas visibility;
    visibility.resize(400, 400);
    QImage visibilityImage(100, 100, QImage::Format_RGB32);
    visibilityImage.fill(Qt::black);
    visibility.setImage(visibilityImage);
    AnnotationShape visibleMask;
    visibleMask.type = QStringLiteral("polygon");
    visibleMask.label = QStringLiteral("visible");
    visibleMask.points = {QPointF(10, 10), QPointF(30, 10), QPointF(30, 30),
                          QPointF(10, 30)};
    visibleMask.mask = QImage(100, 100, QImage::Format_ARGB32_Premultiplied);
    visibleMask.mask.fill(Qt::transparent);
    {
        QPainter painter(&visibleMask.mask);
        painter.fillRect(QRect(10, 10, 20, 20), QColor(255, 0, 0, 180));
    }
    visibility.setShapes({visibleMask});
    visibility.setShowShapes(false);
    visibility.setShowLabels(false);
    const auto renderVisibility = [&visibility]() {
        QImage frame(400, 400, QImage::Format_ARGB32);
        frame.fill(Qt::black);
        QPainter painter(&frame);
        visibility.render(&painter);
        return frame;
    };
    const QImage masksVisible = renderVisibility();
    visibility.setMaskOpacity(20);
    const QImage dimmedMasks = renderVisibility();
    ASSERT_TRUE(
            (dimmedMasks.pixelColor(88, 88).red() <
                     masksVisible.pixelColor(88, 88).red() &&
             qAlpha(visibility.shapes().first().mask.pixel(20, 20)) == 180 &&
             visibility.shapeOpacity() == 100))
            << "Mask opacity must affect only the rendered mask";
    visibility.setMaskOpacity(72);
    visibility.setShowMasks(false);
    const QImage masksHidden = renderVisibility();
    ASSERT_TRUE((masksVisible.pixelColor(88, 88).red() > 20 &&
                 masksHidden.pixelColor(88, 88).red() < 5 &&
                 qAlpha(visibility.shapes().first().mask.pixel(20, 20)) > 0))
            << "Hiding masks must affect rendering without changing mask data";
    visibility.setShowMasks(true);
    const QImage masksRestored = renderVisibility();
    ASSERT_TRUE((masksRestored.pixelColor(88, 88).red() > 20))
            << "Re-enabling masks must restore the rendered overlay";
    visibility.setShapeOpacity(0);
    const QImage transparentShapes = renderVisibility();
    visibility.setShowMasks(false);
    const QImage absentShapes = renderVisibility();
    ASSERT_TRUE(
            (transparentShapes.pixel(88, 88) == absentShapes.pixel(88, 88) &&
             qAlpha(visibility.shapes().first().mask.pixel(20, 20)) > 0))
            << "Zero shape opacity must hide the overlay without erasing the "
               "mask";
    visibility.setShowLabels(true);
    const QImage labelAtZeroOpacity = renderVisibility();
    visibility.setShapeOpacity(100);
    const QImage labelAtFullOpacity = renderVisibility();
    ASSERT_TRUE((labelAtZeroOpacity.copy(QRect(50, 25, 100, 25)) ==
                 labelAtFullOpacity.copy(QRect(50, 25, 100, 25))))
            << "Annotation text must remain at full opacity";
}

TEST(AnnotationCanvas, MetadataOverlaysRemainViewOnlyAndRespectHiddenShapes) {
    QImage visibilityImage(100, 100, QImage::Format_RGB32);
    visibilityImage.fill(Qt::black);
    AnnotationCanvas overlays;
    overlays.resize(400, 400);
    overlays.setImage(visibilityImage);
    AnnotationShape key;
    key.type = QStringLiteral("rotation");
    key.label = QStringLiteral("key");
    key.points = {QPointF(20, 30), QPointF(40, 30), QPointF(40, 50),
                  QPointF(20, 50)};
    key.extra.insert(QStringLiteral("group_id"), 1);
    key.extra.insert(QStringLiteral("description"), QStringLiteral("text"));
    key.extra.insert(
            QStringLiteral("attributes"),
            QJsonObject{{QStringLiteral("role"), QStringLiteral("key")}});
    key.extra.insert(QStringLiteral("kie_linking"),
                     QJsonArray{QJsonValue(QJsonArray{1, 2})});
    AnnotationShape value = key;
    value.points = {QPointF(60, 30), QPointF(80, 30), QPointF(80, 50),
                    QPointF(60, 50)};
    value.extra = QJsonObject{{QStringLiteral("group_id"), 2}};
    AnnotationShape mate = value;
    mate.points = {QPointF(60, 60), QPointF(80, 60), QPointF(80, 80),
                   QPointF(60, 80)};
    overlays.setShapes({key, value, mate});
    overlays.setShowShapes(false);
    overlays.setShowMasks(false);
    overlays.setShowLabels(false);
    overlays.setShowScores(false);
    overlays.setShowTexts(false);
    overlays.setShowAttributes(false);
    overlays.setShowLinking(false);
    const auto renderOverlays = [&overlays]() {
        QImage frame(400, 400, QImage::Format_ARGB32);
        frame.fill(Qt::black);
        QPainter painter(&frame);
        overlays.render(&painter);
        return frame;
    };
    const QImage plain = renderOverlays();
    overlays.setShowTexts(true);
    ASSERT_TRUE((renderOverlays() != plain))
            << "Description visibility must change canvas pixels";
    overlays.setShowTexts(false);
    overlays.setShowAttributes(true);
    ASSERT_TRUE((renderOverlays() != plain))
            << "Attribute visibility must change canvas pixels";
    overlays.setShowAttributes(false);
    overlays.setShowGroups(true);
    ASSERT_TRUE((renderOverlays() != plain))
            << "Group visibility must change canvas pixels";
    overlays.setShowGroups(false);
    overlays.setShowDegrees(true);
    ASSERT_TRUE((renderOverlays() != plain))
            << "Rotation degree visibility must change canvas pixels";
    overlays.setShowDegrees(false);
    overlays.setShowLinking(true);
    ASSERT_TRUE((renderOverlays() != plain))
            << "KIE linking visibility must change canvas pixels";
    overlays.setShowLinking(false);
    ASSERT_TRUE((renderOverlays() == plain &&
                 overlays.shapes().first().toJson() == key.toJson()))
            << "View toggles must restore pixels without modifying sidecar "
               "data";
    key.visible = false;
    overlays.setShapes({key, value});
    const QImage withoutLink = renderOverlays();
    overlays.setShowLinking(true);
    ASSERT_TRUE((renderOverlays() == withoutLink))
            << "Hidden source shapes must not draw KIE links";
}

TEST(AnnotationCanvas, GroupOverlayFollowsUpstreamPaintGroups) {
    // Source test_groups: a group of one shape draws nothing, the box is the
    // #EEEEEE dashed rect of the visible members, and the label sits on the
    // group color at a screen-constant size.
    QImage image(100, 100, QImage::Format_RGB32);
    image.fill(Qt::black);
    AnnotationCanvas canvas;
    canvas.resize(400, 400);
    canvas.setImage(image);
    AnnotationShape left;
    left.type = QStringLiteral("rectangle");
    left.points = {QPointF(10, 40), QPointF(30, 40), QPointF(30, 60),
                   QPointF(10, 60)};
    left.extra.insert(QStringLiteral("group_id"), 3);
    AnnotationShape right = left;
    right.points = {QPointF(60, 50), QPointF(90, 50), QPointF(90, 70),
                    QPointF(60, 70)};
    AnnotationShape single = left;
    single.extra.insert(QStringLiteral("group_id"), 9);
    canvas.setShowShapes(false);
    canvas.setShowMasks(false);
    canvas.setShowLabels(false);
    canvas.setShowScores(false);
    canvas.setShowTexts(false);
    canvas.setShowAttributes(false);
    canvas.setShowLinking(false);
    canvas.setShowGroups(true);
    const auto render = [&canvas](const QVector<AnnotationShape>& shapes) {
        return canvas.renderVisualizationImage(shapes);
    };
    const QImage empty = render({});
    ASSERT_TRUE((render({single}) == empty))
            << "A group of one shape must not draw (upstream len < 2)";
    left.visible = false;
    right.visible = false;
    ASSERT_TRUE((render({left, right}) == empty))
            << "A group without visible members must not draw";
    left.visible = true;
    right.visible = true;
    const QImage grouped = render({left, right});
    ASSERT_TRUE((grouped != empty)) << "A two-member group must draw";

    // Colormap entry 3 of the upstream label_colormap.
    const QColor groupColor(170, 255, 170);
    const QRectF groupRect(10, 40, 80, 30);
    const QRectF label = AnnotationCanvas::groupLabelRect(
            3, 2, groupRect, canvas.attributeFontSize(), 1.0);
    const QColor labelPixel =
            grouped.pixelColor(int(label.right()) - 2, int(label.center().y()));
    ASSERT_LE(qAbs(labelPixel.red() - groupColor.red()), 3)
            << labelPixel.name().toStdString();
    ASSERT_LE(qAbs(labelPixel.green() - groupColor.green()), 3)
            << labelPixel.name().toStdString();
    ASSERT_LE(qAbs(labelPixel.blue() - groupColor.blue()), 3)
            << labelPixel.name().toStdString();
    // The leader anchor sits on the top centre of the group rect.
    const QColor anchorPixel = grouped.pixelColor(50, 40);
    ASSERT_LE(qAbs(anchorPixel.red() - groupColor.red()), 3)
            << anchorPixel.name().toStdString();
    ASSERT_LE(qAbs(anchorPixel.green() - groupColor.green()), 3)
            << anchorPixel.name().toStdString();
    ASSERT_LE(qAbs(anchorPixel.blue() - groupColor.blue()), 3)
            << anchorPixel.name().toStdString();

    // Source _group_label_rect: centred above the box, screen-constant.
    const QFontMetrics metrics(QFont(QStringLiteral("Arial"), 8));
    const int width =
            metrics.tightBoundingRect(QStringLiteral("G3 · S2")).width() + 8;
    const int height = metrics.height() + 4;
    EXPECT_NEAR(label.left(), 50 - width / 2.0, 1e-6);
    EXPECT_NEAR(label.width(), width, 1e-6);
    EXPECT_NEAR(label.top(), 40 - 2 * height, 1e-6);
    EXPECT_NEAR(label.height(), height, 1e-6);
    const QRectF zoomed =
            AnnotationCanvas::groupLabelRect(3, 2, groupRect, 8, 4.0);
    EXPECT_NEAR(zoomed.width() * 4, width, 1e-6);
    EXPECT_NEAR(zoomed.height() * 4, height, 1e-6);
    EXPECT_NEAR(zoomed.top(), 40 - 2 * height / 4.0, 1e-6);
    // Source _group_label_text_color: WCAG relative luminance.
    EXPECT_EQ(AnnotationCanvas::groupLabelTextColor(groupColor).name(),
              QColor(Qt::black).name());
    EXPECT_EQ(AnnotationCanvas::groupLabelTextColor(QColor(0, 0, 128)).name(),
              QColor(Qt::white).name());
}

TEST(AnnotationCanvas, LinkingEndsAtTheLastVisibleMemberCentre) {
    // Source KIE linking: each link ends at the centre of the last visible
    // member of its group, in the group orange (255, 128, 0).
    QImage image(100, 100, QImage::Format_RGB32);
    image.fill(Qt::black);
    AnnotationCanvas canvas;
    canvas.resize(400, 400);
    canvas.setImage(image);
    AnnotationShape key;
    key.type = QStringLiteral("rectangle");
    key.points = {QPointF(10, 10), QPointF(30, 10), QPointF(30, 30),
                  QPointF(10, 30)};
    key.extra.insert(QStringLiteral("group_id"), 1);
    key.extra.insert(QStringLiteral("kie_linking"),
                     QJsonArray{QJsonValue(QJsonArray{1, 2})});
    AnnotationShape mate = key;
    mate.extra.remove(QStringLiteral("kie_linking"));
    mate.points = {QPointF(30, 10), QPointF(50, 10), QPointF(50, 30),
                   QPointF(30, 30)};
    AnnotationShape value = key;
    value.extra = QJsonObject{{QStringLiteral("group_id"), 2}};
    value.points = {QPointF(60, 60), QPointF(80, 60), QPointF(80, 80),
                    QPointF(60, 80)};
    canvas.setShapes({key, mate, value});
    canvas.setShowShapes(false);
    canvas.setShowMasks(false);
    canvas.setShowLabels(false);
    canvas.setShowScores(false);
    canvas.setShowTexts(false);
    canvas.setShowAttributes(false);
    canvas.setShowLinking(true);
    const QImage linked = canvas.renderVisualizationImage(canvas.shapes());
    // (40, 20) -> (70, 70) passes through (55, 45).
    const QColor onLink = linked.pixelColor(55, 45);
    EXPECT_GT(onLink.red(), 200) << onLink.name().toStdString();
    EXPECT_NEAR(onLink.green() / double(onLink.red()), 0.5, 0.1)
            << onLink.name().toStdString();
    EXPECT_LT(onLink.blue(), 20) << onLink.name().toStdString();
    // A link from the centre of the union of the group members (30, 20)
    // would miss this pixel.
    const QColor offLink = linked.pixelColor(50, 45);
    EXPECT_LT(offLink.red(), 40) << offLink.name().toStdString();
}

TEST_F(AnnotationCanvasTest, GroupBoundsSelectAndMoveMembersOnlyWhenVisible) {
    QImage visibilityImage(100, 100, QImage::Format_RGB32);
    visibilityImage.fill(Qt::black);
    AnnotationCanvas groups;
    groups.resize(400, 400);
    groups.setImage(visibilityImage);
    groups.show();
    QCoreApplication::processEvents();
    AnnotationShape left;
    left.type = QStringLiteral("rectangle");
    left.points = {QPointF(10, 10), QPointF(20, 10), QPointF(20, 20),
                   QPointF(10, 20)};
    left.extra.insert(QStringLiteral("group_id"), 7);
    AnnotationShape right = left;
    right.points = {QPointF(40, 10), QPointF(50, 10), QPointF(50, 20),
                    QPointF(40, 20)};
    groups.setShapes({left, right});
    groups.setShowGroups(true);
    mouse(groups, QEvent::MouseButtonPress, screen(30, 15));
    ASSERT_TRUE((groups.selectedIndices() == QSet<int>({0, 1})))
            << "Clicking between grouped shapes must select the full group";
    mouse(groups, QEvent::MouseMove, screen(35, 20));
    mouse(groups, QEvent::MouseButtonRelease, screen(35, 20));
    ASSERT_TRUE((groups.shapes()[0].points[0] == QPointF(15, 15) &&
                 groups.shapes()[1].points[0] == QPointF(45, 15)))
            << "Dragging empty group bounds must move every member";
    const QRectF label = AnnotationCanvas::groupLabelRect(
            7, 2, QRectF(15, 15, 40, 10), groups.attributeFontSize(),
            groups.zoomFactor());
    groups.selectShape(-1);
    mouse(groups, QEvent::MouseButtonPress,
          screen(label.center().x(), label.center().y()));
    ASSERT_TRUE((groups.selectedIndices() == QSet<int>({0, 1})))
            << "Clicking the group label must select the group";
    groups.setShowGroups(false);
    groups.selectShape(-1);
    mouse(groups, QEvent::MouseButtonPress, screen(35, 20));
    mouse(groups, QEvent::MouseButtonRelease, screen(35, 20));
    ASSERT_TRUE((groups.selectedIndices().isEmpty()))
            << "Hidden group bounds must not capture empty canvas clicks";
}

TEST_F(AnnotationCanvasTest, SamPromptsAreTransientAndResetWithImages) {
    AnnotationCanvas prompts;
    prompts.resize(400, 400);
    prompts.setImage(QImage(100, 100, QImage::Format_RGB32));
    prompts.show();
    QCoreApplication::processEvents();
    prompts.setTool(QStringLiteral("sam_point"));
    mouse(prompts, QEvent::MouseButtonPress, screen(20, 20));
    mouse(prompts, QEvent::MouseButtonPress, screen(70, 70), Qt::RightButton);
    prompts.setTool(QStringLiteral("sam_box"));
    drag(prompts, screen(10, 12), screen(60, 64));
    const AnnotationPrompt prompt = prompts.prompt();
    ASSERT_TRUE((prompts.shapes().isEmpty() && prompt.positive.size() == 1 &&
                 prompt.negative.size() == 1 && prompt.useBox &&
                 prompt.box == QRectF(QPointF(10, 12), QPointF(60, 64))))
            << "SAM prompts must stay transient and use image coordinates";
    prompts.clearPrompt();
    ASSERT_TRUE((prompts.prompt().isEmpty()))
            << "Clearing SAM prompts must remove all marks";
    prompts.setTool(QStringLiteral("sam_point"));
    mouse(prompts, QEvent::MouseButtonPress, screen(25, 25));
    prompts.setImage(QImage(100, 100, QImage::Format_RGB32));
    ASSERT_TRUE((prompts.prompt().isEmpty()))
            << "Changing images must clear SAM prompts";
}

TEST_F(AnnotationCanvasTest, PromptMarksRetainOrderPolarityAndEveryRemoteBox) {
    editor.setTool(QStringLiteral("sam_negative_point"));
    mouse(editor, QEvent::MouseButtonPress, screen(20.5, 30.25));
    editor.setTool(QStringLiteral("sam_positive_boxes"));
    drag(editor, screen(60, 64), screen(10, 12));
    editor.setTool(QStringLiteral("sam_point"));
    mouse(editor, QEvent::MouseButtonPress, screen(70, 80));
    editor.setTool(QStringLiteral("sam_negative_boxes"));
    drag(editor, screen(22, 24), screen(44, 46));
    editor.setTool(QStringLiteral("sam_positive_boxes"));
    drag(editor, screen(40, 50), screen(80, 90));
    const auto marks = editor.promptMarks();
    ASSERT_EQ(marks.size(), 5);
    EXPECT_EQ(marks[0].type, QStringLiteral("point"));
    EXPECT_EQ(marks[0].label, QStringLiteral("AUTOLABEL_REMOVE"));
    EXPECT_EQ(marks[0].points[0], QPointF(20.5, 30.25));
    EXPECT_EQ(marks[1].points[0], QPointF(10, 12));
    EXPECT_EQ(marks[1].points[2], QPointF(60, 64));
    EXPECT_EQ(marks[2].type, QStringLiteral("point"));
    EXPECT_EQ(marks[2].label, QStringLiteral("AUTOLABEL_ADD"));
    EXPECT_EQ(marks[3].type, QStringLiteral("rectangle"));
    EXPECT_EQ(marks[3].label, QStringLiteral("AUTOLABEL_REMOVE"));
    EXPECT_EQ(marks[4].points[0], QPointF(40, 50));
    EXPECT_EQ(editor.prompt().positive, QVector<QPointF>{QPointF(70, 80)});
    EXPECT_EQ(editor.prompt().negative, QVector<QPointF>{QPointF(20.5, 30.25)});
    EXPECT_EQ(editor.prompt().box, QRectF(QPointF(40, 50), QPointF(80, 90)));
    EXPECT_TRUE(editor.shapes().isEmpty());
    editor.removeLastPromptPoint(true);
    EXPECT_EQ(editor.promptMarks().size(), 4);
    EXPECT_TRUE(editor.prompt().negative.isEmpty());
    editor.setTool(QStringLiteral("sam_box"));
    drag(editor, screen(30, 32), screen(70, 74));
    ASSERT_EQ(editor.promptMarks().size(), 3);
    EXPECT_EQ(editor.promptMarks()[0].type, QStringLiteral("point"));
    EXPECT_EQ(editor.promptMarks()[1].label,
              QStringLiteral("AUTOLABEL_REMOVE"));
    EXPECT_EQ(editor.prompt().box, QRectF(QPointF(30, 32), QPointF(70, 74)));
    editor.clearPrompt();
    EXPECT_TRUE(editor.promptMarks().isEmpty());
    EXPECT_TRUE(editor.prompt().isEmpty());
}

TEST_F(AnnotationCanvasTest,
       MultiSelectionMovesTogetherAndClampsToImageBounds) {
    AnnotationShape second = rectangle;
    second.points = {QPointF(60, 60), QPointF(80, 60), QPointF(80, 80),
                     QPointF(60, 80)};
    editor.setImage(QImage(100, 100, QImage::Format_RGB32));
    editor.setShapes({rectangle, second});
    editor.setTool(QStringLiteral("edit"));
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20));
    mouse(editor, QEvent::MouseButtonRelease, screen(20, 20));
    mouse(editor, QEvent::MouseButtonPress, screen(70, 70), Qt::LeftButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseButtonRelease, screen(70, 70), Qt::LeftButton,
          Qt::ControlModifier);
    ASSERT_TRUE((editor.selectedIndices().size() == 2 &&
                 editor.selectedIndices().contains(0) &&
                 editor.selectedIndices().contains(1)))
            << "Ctrl click must select both shapes";
    drag(editor, screen(70, 70), screen(80, 80));
    const auto grouped = editor.shapes();
    ASSERT_TRUE((grouped[0].points[0] == QPointF(20, 20) &&
                 grouped[1].points[0] == QPointF(70, 70)))
            << "Dragging a multi-selection must move every selected shape by "
               "the same delta";
    mouse(editor, QEvent::MouseButtonPress, screen(70, 70), Qt::LeftButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseButtonRelease, screen(70, 70), Qt::LeftButton,
          Qt::ControlModifier);
    ASSERT_TRUE((editor.selectedIndices().size() == 1 &&
                 editor.selectedIndices().contains(0)))
            << "Ctrl click must toggle a selected shape off";
    drag(editor, screen(30, 30), screen(95, 95));
    const QVector<QPointF> moved = editor.shapes().first().points;
    ASSERT_TRUE((moved[0] == QPointF(80, 80) && moved[2] == QPointF(100, 100)))
            << "Dragging a shape must stop at the image boundary";
}

TEST(AnnotationCanvas, MaskCompositingBinarizesStoredAlphaAndRetainsHoles) {
    // Image-level mask compositing fixture: the source paints a binary
    // silhouette filled with the shape color at mask_opacity. Stored
    // semi-transparent alpha must not fade the fill, and holes stay
    // transparent.
    {
        QImage canvasImage(40, 40, QImage::Format_ARGB32_Premultiplied);
        canvasImage.fill(QColor(255, 255, 255));
        AnnotationCanvas renderCanvas;
        renderCanvas.setImage(canvasImage);
        renderCanvas.setShowMasks(true);
        renderCanvas.setShowShapes(false);
        renderCanvas.setMaskOpacity(255);
        AnnotationShape maskShape;
        maskShape.label = QStringLiteral("compositing");
        maskShape.mask = QImage(40, 40, QImage::Format_ARGB32_Premultiplied);
        maskShape.mask.fill(Qt::transparent);
        {
            QPainter maskPainter(&maskShape.mask);
            // Same stored color, different alpha: 50% vs 100%.
            maskPainter.fillRect(5, 5, 10, 10, QColor(255, 0, 0, 128));
            maskPainter.fillRect(20, 20, 10, 10, QColor(255, 0, 0, 255));
            maskPainter.end();
        }
        const QImage rendered =
                renderCanvas.renderVisualizationImage({maskShape});
        const QRgb semi = rendered.pixel(8, 8);
        const QRgb solid = rendered.pixel(25, 25);
        const QRgb hole = rendered.pixel(15, 15);
        ASSERT_TRUE((semi == solid && qRed(semi) > 0 &&
                     hole == QColor(255, 255, 255).rgba()))
                << "Mask compositing must binarize stored alpha and keep "
                   "holes transparent";
    }
}

TEST(AnnotationCanvas, RelationOverlayRendersHighlightsAndRejectsStaleIndices) {
    {
        // RelateAnything overlay: transient, index based, never part of the
        // shapes or the sidecar, and cleared when the indices could go stale.
        AnnotationCanvas relations;
        relations.resize(400, 400);
        QImage relationImage(100, 100, QImage::Format_RGB32);
        relationImage.fill(Qt::white);
        relations.setImage(relationImage);
        AnnotationShape subject;
        subject.type = QStringLiteral("rectangle");
        subject.label = QStringLiteral("person");
        subject.points = {QPointF(10, 10), QPointF(30, 10), QPointF(30, 40),
                          QPointF(10, 40)};
        AnnotationShape object = subject;
        object.label = QStringLiteral("horse");
        object.points = {QPointF(50, 40), QPointF(90, 40), QPointF(90, 90),
                         QPointF(50, 90)};
        const auto renderRelations = [&relations]() {
            QImage frame(400, 400, QImage::Format_ARGB32);
            frame.fill(Qt::black);
            QPainter painter(&frame);
            relations.render(&painter);
            return frame;
        };
        relations.setShapes({subject, object});
        const QImage bare = renderRelations();
        const QJsonArray edges{QJsonObject{
                {QStringLiteral("subject_index"), 0},
                {QStringLiteral("object_index"), 1},
                {QStringLiteral("predicate"), QStringLiteral("riding")},
                {QStringLiteral("score"), 0.59}}};
        relations.setRelations(edges);
        const QImage drawn = renderRelations();
        ASSERT_TRUE((drawn != bare))
                << "Relation edges must change canvas pixels";
        relations.setHighlightedRelation(0);
        ASSERT_TRUE((renderRelations() != drawn))
                << "A highlighted relation must render differently";
        relations.setHighlightedRelation(-1);
        // With shapes hidden the edges must disappear too: compare against
        // the same hidden-shapes frame rendered without any relations.
        relations.setShowShapes(false);
        const QImage hiddenWithEdges = renderRelations();
        relations.clearRelations();
        const QImage hiddenBare = renderRelations();
        ASSERT_TRUE((hiddenWithEdges == hiddenBare))
                << "Hiding shapes must hide the relation overlay";
        relations.setShowShapes(true);
        relations.setRelations(edges);
        // An edge pointing at a missing shape is skipped, not drawn or fatal.
        relations.setRelations(QJsonArray{
                QJsonObject{{QStringLiteral("subject_index"), 0},
                            {QStringLiteral("object_index"), 7},
                            {QStringLiteral("predicate"), QStringLiteral("on")},
                            {QStringLiteral("score"), 0.9}}});
        ASSERT_TRUE((renderRelations() == bare))
                << "Edges with out-of-range shape indices must be skipped";
        relations.setRelations(edges);
        relations.setShapes({subject, object});
        ASSERT_TRUE((renderRelations() == bare))
                << "Replacing shapes must clear the relation overlay";
        relations.setRelations(edges);
        relations.setImage(relationImage);
        relations.setShapes({subject, object});
        relations.setRelations(edges);
        relations.setImage(relationImage);
        relations.setShapes({subject, object});
        ASSERT_TRUE((renderRelations() == bare))
                << "Loading an image must clear the relation overlay";
        ASSERT_TRUE((relations.shapes().first().toJson() == subject.toJson()))
                << "The relation overlay must not modify shape data";
    }
}

TEST(AnnotationCanvas,
     DoubleClickRemovesUnlockedVerticesButKeepsMinimumPolygon) {
    // Upstream f908db51: in edit mode a plain double click on a vertex of an
    // unlocked polygon removes it before any label editing (independent of
    // the Double Click Edit Label switch) and always keeps three vertices;
    // the removal emits editStarted so the window snapshots the undo stack.
    {
        AnnotationCanvas editor;
        editor.setImage(QImage(400, 400, QImage::Format_RGB32));
        editor.setTool(QStringLiteral("polygon"));
        editor.show();
        QCoreApplication::processEvents();
        const QPointF square[4] = {QPointF(100, 100), QPointF(200, 100),
                                   QPointF(200, 200), QPointF(100, 200)};
        for (const QPointF& point : square) {
            mouse(editor, QEvent::MouseButtonPress, point);
            mouse(editor, QEvent::MouseButtonRelease, point);
        }
        finish(editor);
        editor.setTool(QStringLiteral("edit"));
        int edits = 0;
        int labelEdits = 0;
        QObject::connect(&editor, &AnnotationCanvas::editStarted,
                         [&]() { ++edits; });
        QObject::connect(&editor, &AnnotationCanvas::shapeDoubleClicked,
                         [&](int) { ++labelEdits; });
        mouse(editor, QEvent::MouseButtonDblClick, square[0]);
        ASSERT_TRUE((editor.shapes().size() == 1 &&
                     editor.shapes().first().points.size() == 3 && edits == 1 &&
                     labelEdits == 0))
                << "Double-clicking a polygon vertex must remove it with an "
                   "undo snapshot and no label editor";
        // Three vertices remain: another double click must keep the shape.
        mouse(editor, QEvent::MouseButtonDblClick, square[0]);
        ASSERT_TRUE((editor.shapes().first().points.size() == 3 && edits == 1))
                << "A polygon must keep at least three vertices";
        // A locked polygon falls through to the label editor instead.
        editor.setTool(QStringLiteral("polygon"));
        for (const QPointF& point : square) {
            mouse(editor, QEvent::MouseButtonPress, point);
            mouse(editor, QEvent::MouseButtonRelease, point);
        }
        finish(editor);
        QVector<AnnotationShape> lockedShapes = editor.shapes();
        lockedShapes.last().locked = true;
        editor.setShapes(lockedShapes);
        editor.setTool(QStringLiteral("edit"));
        mouse(editor, QEvent::MouseButtonDblClick, square[0]);
        ASSERT_TRUE(
                (editor.shapes().last().points.size() == 4 && labelEdits == 1))
                << "A locked polygon must open the label editor instead of "
                   "losing vertices";
    }
}

// Upstream ecd44cb7 Shape.reset_rotation_within_bounds: a rotation box with
// any corner outside [0, w-1] x [0, h-1] becomes the axis-aligned box of its
// clipped extents; an in-bounds box (up to the last pixel) is untouched.
TEST(AnnotationCanvas, ResetRotationWithinBoundsUsesClippedExtents) {
    AnnotationShape shape;
    shape.type = QStringLiteral("rotation");
    shape.points = {QPointF(-20, 20), QPointF(20, -20), QPointF(60, 20),
                    QPointF(20, 60)};
    EXPECT_TRUE(AnnotationCanvas::resetRotationWithinBounds(shape, 100, 80));
    EXPECT_EQ(shape.points,
              (QVector<QPointF>{QPointF(0, 0), QPointF(60, 0), QPointF(60, 60),
                                QPointF(0, 60)}));
    EXPECT_DOUBLE_EQ(
            shape.toJson().value(QStringLiteral("direction")).toDouble(), 0.0);

    // Touching the last pixel column and row is still inside.
    shape.points = {QPointF(0, 0), QPointF(99, 0), QPointF(99, 79),
                    QPointF(0, 79)};
    const QVector<QPointF> untouched = shape.points;
    EXPECT_FALSE(AnnotationCanvas::resetRotationWithinBounds(shape, 100, 80));
    EXPECT_EQ(shape.points, untouched);
    // One pixel past the last column is clipped, not rebuilt.
    shape.points = {QPointF(0, 0), QPointF(100, 0), QPointF(100, 79),
                    QPointF(0, 79)};
    EXPECT_TRUE(AnnotationCanvas::resetRotationWithinBounds(shape, 100, 80));
    EXPECT_EQ(shape.points, untouched);

    // Entirely beyond the right edge: the box keeps its size against it.
    shape.points = {QPointF(120, 10), QPointF(150, 10), QPointF(150, 30),
                    QPointF(120, 30)};
    EXPECT_TRUE(AnnotationCanvas::resetRotationWithinBounds(shape, 100, 80));
    EXPECT_EQ(shape.points,
              (QVector<QPointF>{QPointF(69, 10), QPointF(99, 10),
                                QPointF(99, 30), QPointF(69, 30)}));

    // Other shape types and vertex counts are left alone.
    shape.type = QStringLiteral("rectangle");
    shape.points = {QPointF(-5, -5), QPointF(50, -5), QPointF(50, 50),
                    QPointF(-5, 50)};
    const QVector<QPointF> rectangle = shape.points;
    EXPECT_FALSE(AnnotationCanvas::resetRotationWithinBounds(shape, 100, 80));
    EXPECT_EQ(shape.points, rectangle);
    shape.type = QStringLiteral("rotation");
    shape.points = {QPointF(-5, -5), QPointF(50, 50)};
    const QVector<QPointF> twoPoints = shape.points;
    EXPECT_FALSE(AnnotationCanvas::resetRotationWithinBounds(shape, 100, 80));
    EXPECT_EQ(shape.points, twoPoints);
}

// Canvas.reset_rotation_within_bounds follows the rotation drag only while
// the setting is on (default off).
TEST_F(AnnotationCanvasTest, RotationDragResetsOutOfBoundsOnlyWhenEnabled) {
    AnnotationShape rotation;
    rotation.type = QStringLiteral("rotation");
    rotation.points = {QPointF(0, 60), QPointF(60, 60), QPointF(60, 99),
                       QPointF(0, 99)};
    for (const bool enabled : {false, true}) {
        editor.setShapes({rotation});
        editor.selectShape(0);
        editor.setResetOutOfBoundsRotation(enabled);
        // The handle sits above the top edge; the drag turns the box by 90
        // degrees so its height (60) lands past the last row (99).
        drag(editor, screen(30, 60) - QPointF(0, 32), screen(60, 79.5));
        const AnnotationShape turned = editor.shapes().first();
        ASSERT_EQ(turned.points.size(), 4u);
        double maxY = 0.0;
        for (const QPointF& point : turned.points)
            maxY = std::max(maxY, point.y());
        if (enabled) {
            EXPECT_NEAR(maxY, 99.0, 1e-6);
            EXPECT_NEAR(turned.toJson()
                                .value(QStringLiteral("direction"))
                                .toDouble(),
                        0.0, 1e-9);
        } else {
            EXPECT_GT(maxY, 109.0);
        }
    }
}

// Source scale_fit_window / add_zoom: the fit leaves a 2 px margin and
// the Zoom In/Out steps are whole percents (ceil in, floor out).
TEST_F(AnnotationCanvasTest, ZoomInAndOutStepWholePercentsFromFitWindow) {
    EXPECT_NEAR(editor.zoomFactor(), 3.98, 1e-12);
    ASSERT_EQ(editor.zoomMode(), AnnotationCanvas::ZoomMode::FitWindow);
    editor.zoomBy(1.1);  // 398 * 1.1 = 437.8 -> 438
    EXPECT_NEAR(editor.zoomFactor(), 4.38, 1e-12);
    EXPECT_EQ(editor.zoomMode(), AnnotationCanvas::ZoomMode::Manual);
    editor.fitImage();
    editor.zoomBy(0.9);  // 398 * 0.9 = 358.2 -> 358
    EXPECT_NEAR(editor.zoomFactor(), 3.58, 1e-12);
    editor.zoomOriginal();
    EXPECT_NEAR(editor.zoomFactor(), 1.0, 1e-12);
    // fit width keeps the limiting axis only
    editor.resize(400, 200);
    editor.fitWidth();
    EXPECT_NEAR(editor.zoomFactor(), 3.98, 1e-12);
    EXPECT_EQ(editor.zoomMode(), AnnotationCanvas::ZoomMode::FitWidth);
}

// Source test_navigation: zoom keeps the image point under the cursor, and
// rapid wheel events accumulate on the end value so alternating deltas
// return to exactly the previous scale.
TEST_F(AnnotationCanvasTest, ZoomRequestAnchorsAtCursorAndAccumulates) {
    const double start = editor.zoomFactor();
    const QPointF anchor = screen(25, 40);
    const auto anchoredPoint = [&]() {
        const QRectF visible = editor.viewportImageRect();
        const double scale = editor.zoomFactor();
        return QPointF((25.0 - visible.left()) * scale,
                       (40.0 - visible.top()) * scale);
    };
    editor.zoomRequest(120, anchor);
    settleZoom();
    EXPECT_NEAR(editor.zoomFactor(), start * 1.1, 1e-9);
    EXPECT_NEAR(anchoredPoint().x(), anchor.x(), 1e-6);
    EXPECT_NEAR(anchoredPoint().y(), anchor.y(), 1e-6);
    for (int index = 0; index < 8; ++index) {
        editor.zoomRequest(15, anchor);
        editor.zoomRequest(-15, anchor);
    }
    settleZoom();
    EXPECT_NEAR(editor.zoomFactor(), start * 1.1, 1e-9);
    editor.setZoomFactor(9.99);
    editor.zoomRequest(1200, anchor);
    settleZoom();
    EXPECT_NEAR(editor.zoomFactor(), 10.0, 1e-9);
    editor.setZoomFactor(0.1001);
    editor.zoomRequest(-1200, anchor);
    settleZoom();
    EXPECT_NEAR(editor.zoomFactor(), 0.1, 1e-9);
}

// Source set_zoom(value) without a position: the image point under the
// viewport center keeps its place, so the pan is scaled, not reset; the fit
// modes start from a zero pan (adjust_scale).
TEST_F(AnnotationCanvasTest, SetZoomFactorKeepsViewportCenterImagePoint) {
    editor.setZoomFactor(5.0);
    editor.panBy(QPointF(40, 0));
    // Nothing between the pan and the zoom refreshes the transform: scale 5
    // with the 40 px pan puts image point (42, 50) under the viewport center,
    // and the zoom to 8 must keep it there.
    editor.setZoomFactor(8.0);
    const QPointF center = editor.viewportImageRect().center();
    EXPECT_NEAR(center.x(), 42.0, 1e-6);
    EXPECT_NEAR(center.y(), 50.0, 1e-6);
    editor.fitImage();
    ASSERT_EQ(editor.zoomMode(), AnnotationCanvas::ZoomMode::FitWindow);
    // A fit view shows the whole image with the 1 px margin on each side
    // (398 px of a 400 px viewport), so the clamped viewport covers it all.
    EXPECT_EQ(editor.viewportImageRect(), QRectF(0.0, 0.0, 100.0, 100.0));
}

// Source constrain_canvas_pan: traditional mode bounds the pan by the image
// extent; direct mode pans freely.
TEST_F(AnnotationCanvasTest, TraditionalNavigationBoundsPanToImageExtent) {
    editor.setZoomFactor(5.0);
    editor.panBy(QPointF(1000, 1000));
    EXPECT_TRUE(editor.viewportImageRect().isEmpty())
            << "Direct mode pans freely";
    editor.setWheelNavigationMode(QStringLiteral("traditional"));
    editor.panBy(QPointF(0, 0));
    const QRectF visible = editor.viewportImageRect();
    EXPECT_NEAR(visible.left(), 0.0, 1e-9);
    EXPECT_NEAR(visible.top(), 0.0, 1e-9);
    EXPECT_NEAR(visible.width(), 80.0, 1e-9);
    EXPECT_NEAR(visible.height(), 80.0, 1e-9);
}

// Source test_navigation: a right drag pans without a menu or a copy, and
// the plain right click selects what is under the cursor before the menu.
TEST_F(AnnotationCanvasTest, RightDragPansAndRightClickSelectsBeforeMenu) {
    editor.setContextMenuPolicy(Qt::CustomContextMenu);
    editor.setShapes({rectangle});
    int menus = 0;
    QObject::connect(&editor, &QWidget::customContextMenuRequested,
                     [&menus](const QPoint&) { ++menus; });
    const QRectF before = editor.viewportImageRect();
    mouse(editor, QEvent::MouseButtonPress, screen(60, 60), Qt::RightButton);
    mouse(editor, QEvent::MouseMove, screen(70, 62), Qt::RightButton);
    mouse(editor, QEvent::MouseButtonRelease, screen(70, 62), Qt::RightButton);
    EXPECT_TRUE((!editor.shapesCopyActive() && editor.selectedIndex() < 0))
            << "A right drag neither copies nor selects";
    // The drag moved the image by (10, 2) image pixels; the right and bottom
    // edges leave the viewport by that amount less the 1 px fit margin
    // ((400 - 1 - 39.8) / 3.98 and (400 - 1 - 7.96) / 3.98).
    const QRectF after = editor.viewportImageRect();
    EXPECT_DOUBLE_EQ(after.left(), before.left());
    EXPECT_DOUBLE_EQ(after.top(), before.top());
    EXPECT_NEAR(after.right(), 90.0 + 1.0 / 3.98, 1e-6);
    EXPECT_NEAR(after.bottom(), 98.0 + 1.0 / 3.98, 1e-6);
    QContextMenuEvent dragged(QContextMenuEvent::Mouse,
                              screen(70, 62).toPoint());
    QCoreApplication::sendEvent(&editor, &dragged);
    EXPECT_EQ(menus, 0) << "A right drag must not open the context menu";

    mouse(editor, QEvent::MouseButtonPress, screen(20, 20), Qt::RightButton);
    mouse(editor, QEvent::MouseButtonRelease, screen(20, 20), Qt::RightButton);
    QContextMenuEvent clicked(QContextMenuEvent::Mouse,
                              screen(20, 20).toPoint());
    QCoreApplication::sendEvent(&editor, &clicked);
    EXPECT_EQ(menus, 1) << "A right click opens the context menu";
    EXPECT_EQ(editor.selectedIndex(), 0)
            << "Right click selects under the cursor";
    EXPECT_FALSE(editor.shapesCopyActive());
}

// Source Ctrl+right drag: the first move creates the shadow copy, later moves
// move it, and the context menu decides between copy and move (end_move).
TEST_F(AnnotationCanvasTest, CtrlRightDragMovesShadowCopyUntilCommit) {
    editor.setShapes({rectangle});
    editor.selectShape(0);
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseMove, screen(25, 30), Qt::RightButton,
          Qt::ControlModifier);
    EXPECT_TRUE(editor.shapesCopyActive());
    mouse(editor, QEvent::MouseMove, screen(30, 35), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseButtonRelease, screen(30, 35), Qt::RightButton,
          Qt::ControlModifier);
    EXPECT_TRUE((editor.shapes().size() == 1 &&
                 editor.shapes().first().points == rectangle.points))
            << "The shadow copy never edits the saved shapes before commit";
    const QVector<QPointF> moved = {QPointF(20, 25), QPointF(40, 25),
                                    QPointF(40, 45), QPointF(20, 45)};
    editor.commitShapesCopy(true);
    EXPECT_TRUE((!editor.shapesCopyActive() && editor.shapes().size() == 2 &&
                 editor.shapes()[0].points == rectangle.points &&
                 editor.shapes()[1].points == moved))
            << "Copy here keeps the original and appends the moved copy";

    editor.setShapes({rectangle});
    editor.selectShape(0);
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseMove, screen(25, 30), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseMove, screen(30, 35), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseButtonRelease, screen(30, 35), Qt::RightButton,
          Qt::ControlModifier);
    editor.commitShapesCopy(false);
    EXPECT_TRUE((editor.shapes().size() == 1 &&
                 editor.shapes().first().points == moved))
            << "Move here applies the shadow positions to the selection";

    editor.setShapes({rectangle});
    editor.selectShape(0);
    mouse(editor, QEvent::MouseButtonPress, screen(20, 20), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseMove, screen(25, 30), Qt::RightButton,
          Qt::ControlModifier);
    mouse(editor, QEvent::MouseButtonRelease, screen(25, 30), Qt::RightButton,
          Qt::ControlModifier);
    editor.cancelShapesCopy();
    EXPECT_TRUE((!editor.shapesCopyActive() && editor.shapes().size() == 1 &&
                 editor.shapes().first().points == rectangle.points))
            << "Dismissing the menu cancels the shadow copy";
}

// Source test_shape_boundary: shapes drawn past the image are clipped when
// finished; a polygon enclosing the image keeps the four corners.
TEST(AnnotationCanvas, ClipShapeToPixmapMatchesSourceBoundaryClipping) {
    AnnotationShape line;
    line.type = QStringLiteral("line");
    line.points = {QPointF(-20, 10), QPointF(120, 66)};
    EXPECT_TRUE(AnnotationCanvas::clipShapeToPixmap(line, 100, 80));
    EXPECT_EQ(line.points,
              (QVector<QPointF>{QPointF(0, 18), QPointF(100, 58)}));

    AnnotationShape enclosing;
    enclosing.type = QStringLiteral("polygon");
    enclosing.points = {QPointF(-10, -10), QPointF(110, -10), QPointF(110, 90),
                        QPointF(-10, 90)};
    EXPECT_TRUE(AnnotationCanvas::clipShapeToPixmap(enclosing, 100, 80));
    ASSERT_EQ(enclosing.points.size(), 4u);
    for (const QPointF& corner :
         {QPointF(0, 0), QPointF(100, 0), QPointF(100, 80), QPointF(0, 80)})
        EXPECT_TRUE(enclosing.points.contains(corner));

    AnnotationShape outside;
    outside.type = QStringLiteral("line");
    outside.points = {QPointF(120, 10), QPointF(150, 66)};
    EXPECT_FALSE(AnnotationCanvas::clipShapeToPixmap(outside, 100, 80));

    AnnotationShape quadrilateral;
    quadrilateral.type = QStringLiteral("quadrilateral");
    quadrilateral.points = {QPointF(-10, -10), QPointF(110, -10),
                            QPointF(110, 90), QPointF(-10, 90)};
    EXPECT_TRUE(AnnotationCanvas::clipShapeToPixmap(quadrilateral, 100, 80));
    EXPECT_EQ(quadrilateral.points,
              (QVector<QPointF>{QPointF(0, 0), QPointF(100, 0),
                                QPointF(100, 80), QPointF(0, 80)}));
}

// Source bounded_move_shapes: the selection stops at the image border instead
// of following the cursor out of the pixmap.
TEST_F(AnnotationCanvasTest, ShapeDragStopsAtPixmapBorder) {
    editor.setShapes({rectangle});
    editor.selectShape(0);
    // The cursor ends 8.5 px past the right and 2.5 px past the bottom border
    // of the shape; the source int() correction pulls it back to (90.5, 90.5).
    drag(editor, screen(20, 20), screen(98.5, 92.5));
    const auto& corners = editor.shapes().first().points;
    EXPECT_NEAR(corners[0].x(), 80.5, 1e-6);
    EXPECT_NEAR(corners[0].y(), 80.5, 1e-6);
    EXPECT_NEAR(corners[2].x(), 100.5, 1e-6);
    EXPECT_NEAR(corners[2].y(), 100.5, 1e-6)
            << "The bottom-right corner stops at the pixmap edge instead of "
               "following the cursor";
}

// Source wheelEvent: Alt+wheel edits the selected rectangle only when the
// setting is on; inside it scales around the center, outside it moves the
// nearest edge.
TEST_F(AnnotationCanvasTest, WheelRectangleEditingIsOptIn) {
    editor.setShapes({rectangle});
    editor.selectShape(0);
    const double zoom = editor.zoomFactor();
    wheel(editor, screen(20, 20), 120, Qt::AltModifier);
    EXPECT_TRUE((editor.shapes().first().points == rectangle.points &&
                 editor.zoomFactor() == zoom))
            << "Disabled by default: Alt+wheel neither edits nor zooms";

    editor.setWheelRectangleEditing(true, 1.0, 0.1);
    wheel(editor, screen(20, 20), 120, Qt::AltModifier);
    EXPECT_EQ(editor.shapes().first().points,
              (QVector<QPointF>{QPointF(9, 9), QPointF(31, 9), QPointF(31, 31),
                                QPointF(9, 31)}))
            << "Alt+wheel inside the rectangle scales it by the step";
    editor.setShapes({rectangle});
    editor.selectShape(0);
    wheel(editor, screen(40, 20), 120, Qt::AltModifier);
    const AnnotationShape edge = editor.shapes().first();
    EXPECT_TRUE((edge.points[1] == QPointF(31, 10) &&
                 edge.points[2] == QPointF(31, 30) &&
                 edge.points[0] == QPointF(10, 10)))
            << "Alt+wheel right of the rectangle moves the right edge out";
}

// Source NavigatorDialog zoom controls: the slider and the input emit the
// clamped percent, the wheel steps by one percent anchored on the thumbnail.
TEST(AnnotationCanvas, NavigatorZoomControlsClampAndEmit) {
    AnnotationNavigator navigator;
    navigator.resize(200, 200);
    navigator.setImage(QImage(100, 100, QImage::Format_RGB32));
    auto* slider = navigator.findChild<QSlider*>(
            QStringLiteral("AnnotationNavigatorZoomSlider"));
    auto* input = navigator.findChild<QLineEdit*>(
            QStringLiteral("AnnotationNavigatorZoomInput"));
    ASSERT_TRUE((slider && input));
    EXPECT_EQ(slider->minimum(), 10);
    EXPECT_EQ(slider->maximum(), 1000);
    int emitted = -1;
    QPointF anchored;
    int anchoredZoom = -1;
    int anchoredCount = 0;
    QObject::connect(&navigator, &AnnotationNavigator::zoomChanged,
                     [&emitted](int value) { emitted = value; });
    QObject::connect(&navigator, &AnnotationNavigator::zoomChangedAt,
                     [&](int value, const QPointF& ratio) {
                         ++anchoredCount;
                         anchoredZoom = value;
                         anchored = ratio;
                     });
    navigator.setZoomValue(-1);
    EXPECT_TRUE((input->text() == QStringLiteral("10") && emitted == -1))
            << "set_zoom_value blocks the signals and clamps to 10";
    navigator.setZoomValue(1);
    EXPECT_EQ(input->text(), QStringLiteral("10"));
    navigator.setZoomValue(2000);
    EXPECT_EQ(input->text(), QStringLiteral("1000"));
    navigator.setZoomValue(100);

    slider->setValue(250);
    EXPECT_TRUE((emitted == 250 && input->text() == QStringLiteral("250")));
    input->setText(QStringLiteral("2000"));
    emit input->returnPressed();
    EXPECT_TRUE((emitted == 1000 && input->text() == QStringLiteral("1000")))
            << "The input clamps into the slider range";
    input->setText(QStringLiteral("abc"));
    emit input->returnPressed();
    EXPECT_EQ(input->text(), QStringLiteral("1000"))
            << "A non-numeric input restores the current zoom";
    navigator.setZoomValue(100);

    wheel(navigator, QPointF(100, 100), 120);
    EXPECT_TRUE((anchoredCount == 1 && anchoredZoom == 101 &&
                 std::abs(anchored.x() - 0.5) < 1e-9 &&
                 std::abs(anchored.y() - 66.0 / 156.0) < 1e-9))
            << "A wheel notch on the thumbnail zooms by one percent at the "
               "cursor ratio";
    emitted = -1;
    wheel(navigator, QPointF(5, 5), -120);
    EXPECT_TRUE((anchoredCount == 1 && emitted == 100))
            << "A wheel notch outside the thumbnail zooms around the center";
}

TEST(AnnotationCanvas, EscapeDeselectsOnlyOrdinaryEditing) {
    AnnotationCanvas canvas;
    canvas.resize(300, 300);
    QImage image(100, 100, QImage::Format_RGB32);
    image.fill(Qt::white);
    canvas.setImage(image);
    AnnotationShape shape;
    shape.type = QStringLiteral("rectangle");
    shape.points = {QPointF(10, 10), QPointF(40, 40)};
    canvas.setShapes({shape});
    canvas.selectShape(0);
    int selections = 0;
    QObject::connect(&canvas, &AnnotationCanvas::shapeSelected,
                     [&selections](int) { ++selections; });
    QKeyEvent escape(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QCoreApplication::sendEvent(&canvas, &escape);
    EXPECT_TRUE(canvas.selectedIndices().isEmpty());
    EXPECT_EQ(selections, 1);
    canvas.selectShape(0);
    canvas.setTool(QStringLiteral("sam_point"));
    QCoreApplication::sendEvent(&canvas, &escape);
    EXPECT_TRUE(canvas.selectedIndices().contains(0));
    EXPECT_EQ(canvas.tool(), QStringLiteral("sam_point"));
    EXPECT_TRUE(canvas.promptMarks().isEmpty());
    canvas.setTool(QStringLiteral("magic_wand"));
    mouse(canvas, QEvent::MouseButtonPress, QPointF(150, 150));
    mouse(canvas, QEvent::MouseButtonRelease, QPointF(150, 150));
    QCoreApplication::sendEvent(&canvas, &escape);
    EXPECT_TRUE(canvas.selectedIndices().contains(0));
}

TEST(AnnotationCanvas, AutoDecodeCoalescesMovesAndStopsOnEscapeAndImageChange) {
    AnnotationCanvas canvas;
    canvas.resize(300, 300);
    canvas.setImage(QImage(100, 100, QImage::Format_RGB32));
    canvas.setTool(QStringLiteral("sam_point"));
    mouse(canvas, QEvent::MouseButtonPress, QPointF(150, 150));
    mouse(canvas, QEvent::MouseButtonRelease, QPointF(150, 150));
    ASSERT_FALSE(canvas.promptMarks().isEmpty());
    int changes = 0;
    QObject::connect(&canvas, &AnnotationCanvas::promptChanged,
                     [&changes] { ++changes; });
    canvas.setAutoDecode(true);
    for (int i = 0; i < 20; ++i)
        mouse(canvas, QEvent::MouseMove, QPointF(150 + i, 150), Qt::NoButton);
    EXPECT_EQ(changes, 0);
    QEventLoop loop;
    QTimer::singleShot(150, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(changes, 1);
    mouse(canvas, QEvent::MouseMove, QPointF(170, 150), Qt::NoButton);
    QTimer::singleShot(150, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(changes, 1);  // Upstream five-pixel movement threshold.
    canvas.setPromptInferenceRunning(true);
    mouse(canvas, QEvent::MouseMove, QPointF(180, 150), Qt::NoButton);
    QTimer::singleShot(150, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(changes, 1);
    mouse(canvas, QEvent::MouseMove, QPointF(190, 150), Qt::NoButton);
    canvas.setPromptInferenceRunning(false);
    QTimer::singleShot(150, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(changes, 2);  // One latest update after the in-flight result.
    canvas.setAutoDecode(false);
    mouse(canvas, QEvent::MouseMove, QPointF(160, 150), Qt::NoButton);
    QTimer::singleShot(150, &loop, &QEventLoop::quit);
    loop.exec();
    EXPECT_EQ(changes, 2);
    canvas.setAutoDecode(true);
    mouse(canvas, QEvent::MouseMove, QPointF(170, 150), Qt::NoButton);
    QKeyEvent escape(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QCoreApplication::sendEvent(&canvas, &escape);
    EXPECT_FALSE(canvas.autoDecode());
    EXPECT_TRUE(canvas.promptMarks().isEmpty());
    canvas.setAutoDecode(true);
    canvas.setImage(QImage(100, 100, QImage::Format_RGB32));
    EXPECT_FALSE(canvas.autoDecode());
}

int main(int argc, char** argv) {
    QTemporaryDir settingsDir;
    if (!settingsDir.isValid()) return 1;
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settingsDir.path());
    QSettings::setPath(QSettings::IniFormat, QSettings::SystemScope,
                       settingsDir.path());
    QCoreApplication::setOrganizationName(QStringLiteral("ACloudViewerTests"));
    QCoreApplication::setApplicationName(QStringLiteral("test_canvas"));
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
