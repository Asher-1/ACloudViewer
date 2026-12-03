// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QApplication>
#include <QFile>
#include <QJsonDocument>
#include <QLineF>
#include <QMouseEvent>
#include <QSettings>
#include <QTemporaryDir>
#include <cmath>
#include <cstdio>

#include "AnnotationCanvas.h"

namespace {
bool check(bool condition, const char* message) {
    EXPECT_TRUE(condition) << message;
    return condition;
}

QVector<QPointF> pointsFromJson(const QJsonArray& array) {
    QVector<QPointF> points;
    for (const QJsonValue& value : array) {
        const auto pair = value.toArray();
        if (pair.size() != 2) return {};
        points.append(QPointF(pair[0].toDouble(), pair[1].toDouble()));
    }
    return points;
}

bool samePoints(const QVector<QPointF>& a, const QVector<QPointF>& b) {
    if (a.size() != b.size()) return false;
    for (int i = 0; i < a.size(); ++i)
        if (QLineF(a[i], b[i]).length() > 1e-8) return false;
    return true;
}

annotationCuboid::Face faceFromName(const QString& name) {
    if (name == QStringLiteral("left")) return annotationCuboid::Face::Left;
    if (name == QStringLiteral("right")) return annotationCuboid::Face::Right;
    if (name == QStringLiteral("back")) return annotationCuboid::Face::Back;
    if (name == QStringLiteral("front")) return annotationCuboid::Face::Front;
    return annotationCuboid::Face::None;
}

bool upstreamReference(const QString& filename) {
    QFile file(filename);
    if (!file.open(QIODevice::ReadOnly)) return false;
    QJsonParseError error;
    const auto document = QJsonDocument::fromJson(file.readAll(), &error);
    const auto cases =
            document.object().value(QStringLiteral("cases")).toArray();
    if (error.error != QJsonParseError::NoError || cases.isEmpty())
        return false;
    int steps = 0;
    for (const QJsonValue& value : cases) {
        const auto scenario = value.toObject();
        auto points = pointsFromJson(
                scenario.value(QStringLiteral("points")).toArray());
        if (points.size() != 8) return false;
        const double minDepth =
                scenario.value(QStringLiteral("min_depth")).toDouble();
        for (const auto& operation :
             scenario.value(QStringLiteral("steps")).toArray()) {
            const auto step = operation.toObject();
            const auto pair = step.value(QStringLiteral("position")).toArray();
            if (pair.size() != 2) return false;
            const QPointF position(pair[0].toDouble(), pair[1].toDouble());
            if (step.contains(QStringLiteral("control")))
                annotationCuboid::moveControl(
                        points, step.value(QStringLiteral("control")).toInt(),
                        position, minDepth);
            else
                annotationCuboid::moveFace(
                        points,
                        faceFromName(
                                step.value(QStringLiteral("face")).toString()),
                        position, minDepth);
            if (!samePoints(
                        points,
                        pointsFromJson(step.value(QStringLiteral("expected"))
                                               .toArray()))) {
                std::fprintf(stderr, "Upstream cuboid mismatch at step %d\n",
                             steps);
                return false;
            }
            const auto controls =
                    step.value(QStringLiteral("controls")).toArray();
            const auto visible = annotationCuboid::visibleControls(points);
            if (visible.size() != controls.size()) return false;
            for (int i = 0; i < visible.size(); ++i)
                if (visible[i] != controls[i].toInt()) return false;
            ++steps;
        }
    }
    std::printf("Upstream cuboid reference: %d cases, %d steps PASS\n",
                cases.size(), steps);
    return true;
}

// The canvas fits the image (source scale_fit_window, int(100 * scale)) and
// the zooms below keep it centred, so the image origin follows the scale.
void mouse(AnnotationCanvas& canvas,
           QEvent::Type type,
           const QPointF& imagePoint) {
    const double scale = canvas.zoomFactor();
    const QPointF origin((canvas.width() - 400 * scale) / 2.0,
                         (canvas.height() - 400 * scale) / 2.0);
    QMouseEvent event(
            type, origin + imagePoint * scale, Qt::LeftButton,
            type == QEvent::MouseButtonRelease ? Qt::NoButton : Qt::LeftButton,
            Qt::NoModifier);
    QCoreApplication::sendEvent(&canvas, &event);
}

void drag(AnnotationCanvas& canvas, const QPointF& from, const QPointF& to) {
    mouse(canvas, QEvent::MouseButtonPress, from);
    mouse(canvas, QEvent::MouseMove, to);
    mouse(canvas, QEvent::MouseButtonRelease, to);
}

bool interactions() {
    AnnotationCanvas canvas;
    canvas.resize(424, 424);
    QImage image(400, 400, QImage::Format_RGB32);
    image.fill(Qt::black);
    canvas.setImage(image);
    canvas.setHitEpsilon(5);
    canvas.setCrosshair(false, 2, Qt::green, 0.5);
    canvas.setShowLabels(false);
    canvas.show();
    QCoreApplication::processEvents();
    AnnotationShape cuboid;
    cuboid.type = QStringLiteral("cuboid");
    cuboid.label = QStringLiteral("car");
    cuboid.points = {QPointF(80, 100),  QPointF(200, 100), QPointF(200, 240),
                     QPointF(80, 240),  QPointF(120, 60),  QPointF(240, 60),
                     QPointF(240, 200), QPointF(120, 200)};
    cuboid.extra.insert(
            QStringLiteral("cuboid3d"),
            QJsonObject{{QStringLiteral("source"), QStringLiteral("fixture")},
                        {QStringLiteral("custom"), 42}});
    int started = 0, completed = 0;
    QVector<AnnotationShape> undo;
    QObject::connect(&canvas, &AnnotationCanvas::editStarted, [&] {
        ++started;
        undo = canvas.shapes();
    });
    QObject::connect(&canvas, &AnnotationCanvas::shapesChanged,
                     [&] { ++completed; });
    const auto reset = [&] {
        canvas.setShapes({cuboid});
        started = completed = 0;
    };
    reset();
    // Drag a front corner: the opposite corner and all four depth offsets stay
    // fixed.
    drag(canvas, QPointF(80, 100), QPointF(60, 80));
    const auto resized = canvas.shapes().first();
    if (!check(resized.points[0] == QPointF(60, 80) &&
                       resized.points[1] == QPointF(200, 80) &&
                       resized.points[2] == QPointF(200, 240) &&
                       resized.points[3] == QPointF(60, 240),
               "Front corner must resize the complete front face"))
        return false;
    for (int i = 0; i < 4; ++i)
        if (!check(resized.points[i + 4] - resized.points[i] ==
                           QPointF(40, -40),
                   "Corner drag changed depth offsets"))
            return false;
    if (!check(started == 1 && completed == 1 &&
                       undo.first().points == cuboid.points,
               "Cuboid drag must snapshot before editing and commit once"))
        return false;
    canvas.setShapes(undo);
    if (!check(canvas.shapes().first().points == cuboid.points,
               "Cuboid undo restore failed"))
        return false;

    reset();
    drag(canvas, QPointF(80, 170), QPointF(199, 190));
    if (!check(canvas.shapes().first().points[0] == QPointF(198, 100) &&
                       canvas.shapes().first().points[3] == QPointF(198, 240),
               "Edge control must constrain width and ignore tangential "
               "movement"))
        return false;

    reset();
    drag(canvas, QPointF(240, 130), QPointF(260, 190));
    const auto deepened = canvas.shapes().first();
    if (!check(deepened.points[4] == QPointF(140, 40) &&
                       deepened.points[0] == cuboid.points[0],
               "Rear center must change depth along the front-to-back ray"))
        return false;
    const auto metadata =
            deepened.toJson().value(QStringLiteral("cuboid3d")).toObject();
    if (!check(metadata.value(QStringLiteral("depth_vector")).toArray() ==
                               QJsonArray{60, -60} &&
                       metadata.value(QStringLiteral("custom")).toInt() == 42 &&
                       metadata.value(QStringLiteral("source")).toString() ==
                               QStringLiteral("fixture") &&
                       samePoints(AnnotationShape::fromJson(deepened.toJson())
                                          .points,
                                  deepened.points),
               "Depth edit must round-trip source and unknown cuboid metadata"))
        return false;

    reset();
    drag(canvas, QPointF(220, 140), QPointF(230, 150));
    if (!check(canvas.shapes().first().points[1] == QPointF(210, 110) &&
                       canvas.shapes().first().points[5] == QPointF(250, 70) &&
                       canvas.shapes().first().points[0] == cuboid.points[0],
               "Side face must move only its four vertices"))
        return false;

    reset();
    drag(canvas, QPointF(170, 80), QPointF(180, 85));
    if (!check(canvas.shapes().first().points[4] == QPointF(130, 65) &&
                       canvas.shapes().first().points[0] == cuboid.points[0],
               "Back face drag must preserve the front face"))
        return false;
    reset();
    drag(canvas, QPointF(145, 170), QPointF(155, 180));
    for (int i = 0; i < 8; ++i)
        if (!check(canvas.shapes().first().points[i] ==
                           cuboid.points[i] + QPointF(10, 10),
                   "Front face must translate the entire cuboid"))
            return false;

    reset();
    canvas.selectShape(0);
    canvas.addPointToEdge();
    canvas.removeSelectedPoint();
    if (!check(canvas.shapes().first().points == cuboid.points &&
                       completed == 0,
               "Generic vertex insertion/removal must not corrupt cuboids"))
        return false;
    cuboid.locked = true;
    reset();
    drag(canvas, QPointF(80, 100), QPointF(60, 80));
    if (!check(canvas.shapes().first().points == cuboid.points &&
                       started == 0 && completed == 0,
               "Locked cuboids must remain unchanged"))
        return false;
    cuboid.locked = false;

    reset();
    drag(canvas, QPointF(80, 100), QPointF(80, 100));
    if (!check(started == 0 && completed == 0,
               "Click without movement must not commit a cuboid edit"))
        return false;

    // Mirror the depth to verify the left visible-rear and face hit rules.
    const auto rightCuboid = cuboid;
    for (int i = 4; i < 8; ++i) cuboid.points[i].rx() -= 80;
    reset();
    drag(canvas, QPointF(40, 130), QPointF(20, 180));
    if (!check(canvas.shapes().first().points[4] == QPointF(20, 40) &&
                       canvas.shapes().first().points[0] == cuboid.points[0],
               "Left rear center must follow the same depth constraint"))
        return false;
    reset();
    drag(canvas, QPointF(60, 140), QPointF(50, 150));
    if (!check(canvas.shapes().first().points[0] == QPointF(70, 110) &&
                       canvas.shapes().first().points[1] == cuboid.points[1],
               "Left face drag must edit only its four vertices"))
        return false;
    cuboid = rightCuboid;

    reset();
    drag(canvas, QPointF(240, 60), QPointF(300, 230));
    if (!check(canvas.shapes().first().points[0].y() == 238 &&
                       canvas.shapes().first().points[4].y() == 198,
               "Rear endpoint must adjust both faces without crossing bottom "
               "edges"))
        return false;

    reset();
    // Control editing remains valid outside image bounds and at another zoom.
    canvas.setZoomFactor(2);
    drag(canvas, QPointF(80, 100), QPointF(-20, 80));
    if (!check(canvas.shapes().first().points[0] == QPointF(-20, 80),
               "Cuboid control edits must use unclipped image coordinates at "
               "any zoom"))
        return false;

    reset();
    drag(canvas, QPointF(145, 170), QPointF(-55, 170));
    if (!check(canvas.shapes().first().points[0] == QPointF(-120, 100),
               "Whole cuboids must remain movable beyond the image boundary"))
        return false;

    canvas.fitImage();
    reset();
    // Changing images during a drag must clear stale control/face state.
    mouse(canvas, QEvent::MouseButtonPress, QPointF(80, 100));
    canvas.setImage(image);
    canvas.setShapes({cuboid});
    mouse(canvas, QEvent::MouseMove, QPointF(60, 80));
    mouse(canvas, QEvent::MouseButtonRelease, QPointF(60, 80));
    if (!check(canvas.shapes().first().points == cuboid.points,
               "Image switch retained a stale cuboid drag"))
        return false;

    // The old eight-point polygon left an unintended diagonal across the front.
    const QImage visualization = canvas.renderVisualizationImage({cuboid});
    const auto diagonal = visualization.pixelColor(100, 150);
    const auto interior = visualization.pixelColor(110, 150);
    if (!check(diagonal == interior,
               "Cuboid rendering must not connect unrelated front/back "
               "corners"))
        return false;
    return true;
}
}  // namespace

TEST(CuboidTest, CanvasInteractions) { ASSERT_TRUE(interactions()); }

namespace {
QVector<QPointF> sourceCuboid(double dx = 24, double dy = -12) {
    QVector<QPointF> points{{20, 30}, {120, 30}, {120, 140}, {20, 140}};
    for (int i = 0; i < 4; ++i) points.append(points[i] + QPointF(dx, dy));
    return points;
}
}  // namespace

TEST(CuboidTest, ControlsRequireSelection) {
    AnnotationCanvas canvas;
    canvas.resize(424, 424);
    QImage image(400, 400, QImage::Format_RGB32);
    image.fill(Qt::black);
    canvas.setImage(image);
    canvas.setShowLabels(false);
    canvas.setCrosshair(false, 2, Qt::green, .5);
    canvas.setShapeStyle(12, 1);
    canvas.setShapeStyleColors(Qt::white, Qt::transparent, Qt::cyan, Qt::white,
                               Qt::transparent, Qt::cyan);
    AnnotationShape shape;
    shape.type = QStringLiteral("cuboid");
    shape.points = sourceCuboid();
    canvas.setShapes({shape});
    canvas.show();
    QApplication::processEvents();
    const QPointF origin((canvas.width() - 400 * canvas.zoomFactor()) / 2,
                         (canvas.height() - 400 * canvas.zoomFactor()) / 2);
    QMouseEvent hover(QEvent::MouseMove,
                      origin + QPointF(70, 80) * canvas.zoomFactor(),
                      Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(&canvas, &hover);
    const auto controls = [&] {
        const QImage rendered = canvas.grab().toImage();
        int count = 0;
        for (int y = 0; y < rendered.height(); ++y)
            for (int x = 0; x < rendered.width(); ++x) {
                const QColor c = rendered.pixelColor(x, y);
                count += c.red() < 50 && c.green() > 200 && c.blue() > 200;
            }
        return count;
    };
    EXPECT_EQ(controls(), 0);
    canvas.selectShape(0);
    EXPECT_GT(controls(), 0);
}

TEST(CuboidTest, TopFaceDragIsInvalid) {
    auto points = sourceCuboid(30, -10);
    const auto before = points;
    EXPECT_FALSE(annotationCuboid::moveFace(
            points, annotationCuboid::Face::None, {0, -20}, 5));
    EXPECT_EQ(points, before);
}

TEST(CuboidTest, BackCenterHasFrontMarginConstraint) {
    auto points = sourceCuboid();
    ASSERT_TRUE(annotationCuboid::moveControl(
            points, annotationCuboid::BackRightCenter, {-80, 0}, 5));
    EXPECT_GE(annotationCuboid::controlPoint(points,
                                             annotationCuboid::BackRightCenter)
                      .x(),
              122);
}

TEST(CuboidTest, BackCenterMovesWithDepthSlope) {
    auto points = sourceCuboid();
    const auto before = annotationCuboid::controlPoint(
            points, annotationCuboid::BackRightCenter);
    ASSERT_TRUE(annotationCuboid::moveControl(points,
                                              annotationCuboid::BackRightCenter,
                                              before + QPointF(20, 120), 5));
    const auto after = annotationCuboid::controlPoint(
            points, annotationCuboid::BackRightCenter);
    EXPECT_DOUBLE_EQ(after.x() - before.x(), 20);
    EXPECT_DOUBLE_EQ(after.y() - before.y(), -10);
}

TEST(CuboidTest, VisibleBackTopVertexMovesOnlyVertically) {
    auto points = sourceCuboid();
    const auto before = points;
    ASSERT_TRUE(annotationCuboid::moveControl(points, 5,
                                              points[5] + QPointF(30, 8), 5));
    for (int i : {0, 1, 4, 5}) EXPECT_EQ(points[i], before[i] + QPointF(0, 8));
    for (int i : {2, 3, 6, 7}) EXPECT_EQ(points[i], before[i]);
    EXPECT_LE(points[5].y(), points[6].y() - 2);
}

TEST(CuboidTest, LeftOrientationBackControlsMirrorConstraints) {
    auto points = sourceCuboid(-24, -12);
    const auto controls = annotationCuboid::visibleControls(points);
    for (int i : {4, 7, int(annotationCuboid::BackLeftCenter)})
        EXPECT_TRUE(controls.contains(i));
    EXPECT_FALSE(controls.contains(annotationCuboid::BackRightCenter));
    ASSERT_TRUE(annotationCuboid::moveControl(
            points, annotationCuboid::BackLeftCenter, {220, 0}, 5));
    EXPECT_LE(annotationCuboid::controlPoint(points,
                                             annotationCuboid::BackLeftCenter)
                      .x(),
              18);
}

TEST(CuboidTest, FrontVertexConstraintKeepsMargin) {
    auto points = sourceCuboid();
    ASSERT_TRUE(annotationCuboid::moveControl(points, 0, {320, 340}, 5));
    EXPECT_LE(points[0].x(), points[2].x() - 2);
    EXPECT_LE(points[0].y(), points[2].y() - 2);
}

TEST(CuboidTest, NonCuboidNearestVertexUnchanged) {
    AnnotationCanvas canvas;
    canvas.resize(424, 424);
    QImage image(400, 400, QImage::Format_RGB32);
    image.fill(Qt::black);
    canvas.setImage(image);
    canvas.show();
    QApplication::processEvents();
    struct Scenario {
        QString type;
        QVector<QPointF> points;
        QPointF query;
        int index;
        double radius;
    };
    const QVector<Scenario> cases{
            {"rectangle",
             {{10, 10}, {50, 10}, {50, 40}, {10, 40}},
             {11, 9},
             0,
             5},
            {"polygon", {{0, 0}, {8, 0}, {8, 8}}, {8, 7.5}, 2, 2},
            {"rotation",
             {{20, 20}, {40, 20}, {40, 40}, {20, 40}},
             {21, 21},
             0,
             3}};
    for (const auto& scenario : cases) {
        SCOPED_TRACE(scenario.type.toStdString());
        AnnotationShape shape;
        shape.type = scenario.type;
        shape.points = scenario.points;
        canvas.setShapes({shape});
        canvas.setHitEpsilon(scenario.radius * canvas.zoomFactor());
        const QPointF target = scenario.points[scenario.index] + QPointF(2, 3);
        drag(canvas, scenario.query, target);
        ASSERT_EQ(canvas.selectedIndex(), 0);
        EXPECT_EQ(canvas.shapes()[0].points[scenario.index], target);
    }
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
    QCoreApplication::setApplicationName(QStringLiteral("test_cuboid"));
    if (argc == 3 && QString::fromLocal8Bit(argv[1]) ==
                             QStringLiteral("--upstream-reference"))
        return upstreamReference(QString::fromLocal8Bit(argv[2])) ? 0 : 1;
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
