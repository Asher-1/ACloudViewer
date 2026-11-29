// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QtCompat.h>
#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSet>
#include <QTemporaryDir>
#include <cstdio>
#include <limits>

#include "PointCloudCamera.h"
#include "PointCloudCuboid.h"
#include "PointCloudViewTransform.h"

#define REQUIRE(x)                                               \
    do {                                                         \
        if (!(x)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            return 1;                                            \
        }                                                        \
    } while (false)

namespace {
QJsonArray array(std::initializer_list<double> values) {
    QJsonArray result;
    for (const double value : values) result.append(value);
    return result;
}

QJsonObject calibrationJson(
        const QString& distortionModel = QStringLiteral("none")) {
    QJsonArray distortion;
    if (distortionModel == QStringLiteral("opencv5"))
        distortion = array({0.04, -0.01, 0.001, -0.002, 0.0005});
    return QJsonObject{
            {"schema_version", 1},
            {"image_size", QJsonArray{100, 80}},
            {"camera_model", "pinhole"},
            {"camera_matrix", QJsonArray{array({50, 0, 50}), array({0, 50, 40}),
                                         array({0, 0, 1})}},
            {"T_pointcloud_to_camera",
             QJsonArray{array({1, 0, 0, 0}), array({0, 1, 0, 0}),
                        array({0, 0, 1, 0}), array({0, 0, 0, 1})}},
            {"distortion_model", distortionModel},
            {"distortion_coefficients", distortion}};
}

bool writeJson(const QString& path, const QJsonObject& object) {
    QFile file(path);
    return file.open(QIODevice::WriteOnly) &&
           file.write(QJsonDocument(object).toJson()) >= 0;
}

QJsonArray point(const QPointF& p) { return {p.x(), p.y()}; }

QJsonArray nested(std::initializer_list<std::initializer_list<double>> rows) {
    QJsonArray result;
    for (const auto& row : rows) result.append(array(row));
    return result;
}

QJsonObject probe(const PointCloudCalibration& calibration,
                  const QVector<PointCloudCuboid>& cuboids) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const QVector<QVector4D> points{
            {0, 0, 5, 1}, {0, 0, 10, 1},    {1, 0, 5, 1},  {-1, 0, 5, 1},
            {0, 1, 5, 1}, {100, 100, 1, 1}, {0, 0, -1, 1}, {nan, 0, 5, 1}};
    QVector<int> indices;
    QVector<QPoint> pixels;
    QString error;
    QJsonArray pointIndices;
    QJsonArray pointPixels;
    QJsonArray depthColors;
    double nearDepth = 0, farDepth = 0;
    if (projectPointCloud(points, calibration, &indices, &pixels, &error)) {
        for (const int index : indices) pointIndices.append(index);
        for (const QPoint& pixel : pixels)
            pointPixels.append(QJsonArray{pixel.x(), pixel.y()});
        QVector<QColor> colors;
        if (pointCloudCameraDepthColors(points, calibration, indices, &colors,
                                        &error, &nearDepth, &farDepth))
            for (const auto& color : colors)
                depthColors.append(
                        QJsonArray{color.red(), color.green(), color.blue()});
    }
    QJsonArray projectedCuboids;
    for (const PointCloudCuboid& cuboid : cuboids) {
        QVector<QLineF> segments;
        QJsonArray lines;
        if (projectCuboid(cuboid, calibration, &segments, &error)) {
            for (const QLineF& line : segments)
                lines.append(QJsonArray{point(line.p1()), point(line.p2())});
        }
        projectedCuboids.append(
                QJsonObject{{"count", lines.size()}, {"segments", lines}});
    }
    return QJsonObject{{"indices", pointIndices},
                       {"pixels", pointPixels},
                       {"depth_colors", depthColors},
                       {"depth_range", QJsonArray{nearDepth, farDepth}},
                       {"cuboids", projectedCuboids}};
}
}  // namespace

int runCameraProbe(int argc, char** argv) {
    QString error;
    if (argc == 3 &&
        QString::fromLocal8Bit(argv[1]) == QStringLiteral("--viewport-probe")) {
        QFile input(QString::fromLocal8Bit(argv[2]));
        REQUIRE(input.open(QIODevice::ReadOnly));
        const auto cases = QJsonDocument::fromJson(input.readAll()).array();
        QJsonArray results;
        for (const auto& entry : cases) {
            const auto item = entry.toObject();
            QVector<QVector4D> points;
            for (const auto& value : item["points"].toArray()) {
                const auto p = value.toArray();
                points.append(QVector4D(float(p[0].toDouble()),
                                        float(p[1].toDouble()),
                                        float(p[2].toDouble()), 1));
            }
            const auto dimensions = item["size"].toArray();
            const QSize size(dimensions[0].toInt(), dimensions[1].toInt());
            PointCloudViewTransform state;
            const auto limits = item["limits"].toArray();
            if (!limits.isEmpty()) {
                state.minimumScale = limits[0].toDouble();
                state.maximumScale = limits[1].toDouble();
            }
            state.perspective = item["perspective"].toBool();
            state.fit(points, size);
            if (item.contains("view")) state.setView(item["view"].toInt());
            const auto pan = item["pan"].toArray();
            if (!pan.isEmpty())
                state.pan(pan[0].toDouble(), pan[1].toDouble(), size.height());
            const auto orbit = item["orbit"].toArray();
            if (!orbit.isEmpty())
                state.orbit(orbit[0].toDouble(), orbit[1].toDouble());
            if (item.contains("wheel")) state.zoom(item["wheel"].toDouble());
            for (const auto& key : item["camera_keys"].toArray())
                if (!points.isEmpty())
                    REQUIRE(state.moveCamera(key.toString()));
            QVector<PointCloudCuboid> boxes;
            for (const auto& value : item["boxes"].toArray()) {
                PointCloudCuboid box;
                REQUIRE(PointCloudCuboid::fromJson(value.toObject(), &box,
                                                   &error));
                boxes.append(box);
            }
            const int focused = item["focus"].toInt();
            for (const auto& box : boxes)
                if (box.id == focused) state.focus(box, size);
            QJsonArray hits;
            for (const auto& value : item["hits"].toArray()) {
                const auto p = value.toArray();
                hits.append(state.hit(QPointF(p[0].toDouble(), p[1].toDouble()),
                                      size, boxes));
            }
            QVector<int> visible;
            for (int i = 0; i < points.size(); ++i)
                if (!item.contains("visible") ||
                    item["visible"].toArray().contains(i))
                    visible.append(i);
            QJsonArray previews;
            for (const auto& value : item["previews"].toArray()) {
                const auto p = value.toArray();
                PointCloudCuboid box;
                if (state.creationPreview(
                            QPointF(p[0].toDouble(), p[1].toDouble()), size,
                            points, visible, &box))
                    previews.append(array(
                            {box.center[0], box.center[1], box.center[2]}));
                else
                    previews.append(QJsonValue::Null);
            }
            const auto transform = state.matrix(size);
            QJsonArray rows;
            for (int row = 0; row < 4; ++row)
                rows.append(array({transform(row, 0), transform(row, 1),
                                   transform(row, 2), transform(row, 3)}));
            results.append(QJsonObject{
                    {"matrix", rows},
                    {"center", array({state.center[0], state.center[1],
                                      state.center[2]})},
                    {"scale", state.scale},
                    {"extent", state.extent},
                    {"yaw", state.yaw},
                    {"pitch", state.pitch},
                    {"hits", hits},
                    {"previews", previews}});
        }
        std::puts(QJsonDocument(results)
                          .toJson(QJsonDocument::Compact)
                          .constData());
        return 0;
    }
    if (argc == 4 &&
        QString::fromLocal8Bit(argv[1]) == QStringLiteral("--probe")) {
        PointCloudCalibration calibration;
        REQUIRE(loadPointCloudCalibration(QString::fromLocal8Bit(argv[2]),
                                          &calibration, &error));
        QFile sidecar(QString::fromLocal8Bit(argv[3]));
        REQUIRE(sidecar.open(QIODevice::ReadOnly));
        const QJsonDocument document =
                QJsonDocument::fromJson(sidecar.readAll());
        REQUIRE(document.isObject());
        QVector<PointCloudCuboid> cuboids;
        const QJsonArray entries =
                document.object()[QStringLiteral("cuboids")].toArray();
        for (const QJsonValue& value : entries) {
            PointCloudCuboid cuboid;
            REQUIRE(PointCloudCuboid::fromJson(value.toObject(), &cuboid,
                                               &error));
            cuboids.append(cuboid);
        }
        std::puts(QJsonDocument(probe(calibration, cuboids))
                          .toJson(QJsonDocument::Compact)
                          .constData());
        return 0;
    }

    return 0;
}

TEST(PointCloudViewTransform, PreservesAxisPresetsAndScaleBounds) {
    // Z-up axis presets retain their exact 90-degree top direction, including
    // the degenerate single-point fit and portrait-window scale correction.
    PointCloudViewTransform view;
    view.fit({QVector4D(2, 3, 4, 1)}, QSize(100, 200));
    ASSERT_TRUE(std::abs(view.scale - 0.22) < 1e-12);
    view.setView(0);
    const auto top = view.matrix(QSize(100, 200));
    ASSERT_TRUE(std::abs(top(0, 0) - 1 / 0.11) < 1e-6);
    ASSERT_TRUE(std::abs(top(1, 1) - 1 / 0.22) < 1e-6);
    ASSERT_TRUE(std::abs(top(1, 2)) < 1e-12);
    const auto previous = view.scale;
    view.zoom(120);
    ASSERT_TRUE(view.scale < previous);
    view.orbit(0, 1000);
    ASSERT_TRUE(view.pitch == 90);
}

TEST(PointCloudViewTransform, LoadedCloudAndCuboidFocusObeyZoomLimits) {
    // Upstream test_loaded_cloud_zoom_is_limited_before_first_wheel and
    // test_cuboid_focus_obeys_zoom_limits: a distant cloud, a refit and a huge
    // box land on the perspective maximum, a tiny box on the minimum, and
    // wheel zoom never leaves the range.
    PointCloudViewTransform view;
    view.perspective = true;
    view.minimumScale = view.perspectiveMinimumScale();
    view.maximumScale = view.perspectiveMaximumScale();
    const QSize size(600, 400);
    const QVector<QVector4D> points{QVector4D(-1000, -1000, -1000, 0),
                                    QVector4D(1000, 1000, 1000, 0)};
    view.fit(points, size);
    EXPECT_DOUBLE_EQ(view.scale, view.maximumScale);
    view.zoom(-120);
    EXPECT_DOUBLE_EQ(view.scale, view.maximumScale);
    view.setScale(1);
    view.fit(points, size);
    EXPECT_DOUBLE_EQ(view.scale, view.maximumScale);
    PointCloudCuboid box;
    box.id = 1;
    box.size = {{0.01, 0.01, 0.01}};
    view.focus(box, size);
    EXPECT_DOUBLE_EQ(view.scale, view.minimumScale);
    box.size = {{1000, 1000, 1000}};
    view.focus(box, size);
    EXPECT_DOUBLE_EQ(view.scale, view.maximumScale);
    for (int i = 0; i < 100; ++i) view.zoom(120);
    EXPECT_DOUBLE_EQ(view.scale, view.minimumScale);
}

class PointCloudCameraTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(directory.isValid());
        calibrationPath = directory.filePath("calibration.json");
        ASSERT_TRUE(writeJson(calibrationPath, calibrationJson()));
        ASSERT_TRUE(loadPointCloudCalibration(calibrationPath, &calibration,
                                              &error));
        ASSERT_EQ(calibration.imageSize, QSize(100, 80));
    }
    QTemporaryDir directory;
    QString calibrationPath, error;
    PointCloudCalibration calibration;
};

TEST_F(PointCloudCameraTest, ProjectsDepthOrderedPointsAndClippedCuboidEdges) {
    QVector<QVector4D> points{{0, 0, 5, 0},  {0, 0, 10, 0}, {1, 0, 5, 0},
                              {-1, 0, 5, 0}, {0, 1, 5, 0},  {100, 100, 1, 0},
                              {0, 0, -1, 0}};
    QVector<int> indices;
    QVector<QPoint> pixels;
    ASSERT_TRUE(
            projectPointCloud(points, calibration, &indices, &pixels, &error));
    ASSERT_TRUE(indices == QVector<int>({1, 0, 2, 3, 4}));
    ASSERT_TRUE(pixels ==
                QVector<QPoint>({QPoint(50, 40), QPoint(50, 40), QPoint(60, 40),
                                 QPoint(40, 40), QPoint(50, 50)}));

    PointCloudCuboid cuboid;
    cuboid.center = {{0, 0, 5}};
    cuboid.size = {{2, 2, 2}};
    QVector<QLineF> segments;
    ASSERT_TRUE(projectCuboid(cuboid, calibration, &segments, &error));
    ASSERT_TRUE(segments.size() == 12);
    for (const QLineF& line : segments) {
        ASSERT_TRUE(line.x1() >= 0 && line.x1() <= 99 && line.y1() >= 0 &&
                    line.y1() <= 79);
        ASSERT_TRUE(line.x2() >= 0 && line.x2() <= 99 && line.y2() >= 0 &&
                    line.y2() <= 79);
    }

    const QString distortedPath =
            directory.filePath(QStringLiteral("distorted.json"));
    ASSERT_TRUE(writeJson(distortedPath,
                          calibrationJson(QStringLiteral("opencv5"))));
    PointCloudCalibration distorted;
    ASSERT_TRUE(loadPointCloudCalibration(distortedPath, &distorted, &error));
    ASSERT_TRUE(projectCuboid(cuboid, distorted, &segments, &error));
    ASSERT_TRUE(segments.size() == 12 * 32);
}

TEST_F(PointCloudCameraTest, RejectsUnsupportedCameraModel) {
    QJsonObject invalid = calibrationJson();
    invalid[QStringLiteral("camera_model")] = QStringLiteral("fisheye");
    ASSERT_TRUE(writeJson(directory.filePath(QStringLiteral("invalid.json")),
                          invalid));
    ASSERT_TRUE(!loadPointCloudCalibration(
            directory.filePath(QStringLiteral("invalid.json")), &calibration,
            &error));
}

// Upstream tests/test_pointcloud/test_camera.py
// test_invalid_calibration_fields: a rejected value names its field. Qt's JSON
// number model has no int/float distinction, so the upstream "1.0" version and
// "[40.0, 40]" size rows are the same JSON numbers as their valid forms here.
TEST_F(PointCloudCameraTest, InvalidCalibrationFieldsAreRejected) {
    struct Case {
        const char* name;
        QJsonValue value;
    };
    const double inf = std::numeric_limits<double>::infinity();
    const Case cases[]{
            {"schema_version", 2},
            {"schema_version", true},
            {"image_size", QJsonArray{40, 0}},
            {"image_size", QJsonArray{true, 40}},
            {"image_size", QJsonArray{40}},
            {"camera_matrix", nested({{1, 0, 0}})},
            {"camera_matrix", nested({{-10, 0, 20}, {0, 10, 20}, {0, 0, 1}})},
            {"camera_matrix", nested({{10, 1, 20}, {0, 10, 20}, {0, 0, 1}})},
            {"camera_matrix", nested({{10, 0, 20}, {0, 10, 20}, {0, 0, 2}})},
            // Qt serializes NaN and infinity as JSON null.
            {"camera_matrix", nested({{10, 0, 20}, {0, inf, 20}, {0, 0, 1}})},
            {"camera_matrix", QJsonArray{QJsonValue(QStringLiteral("10")),
                                         QJsonValue(QStringLiteral("0")),
                                         QJsonValue(QStringLiteral("20"))}},
            {"T_pointcloud_to_camera",
             nested({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})},
            {"T_pointcloud_to_camera",
             nested({{2, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}})},
            {"T_pointcloud_to_camera",
             nested({{-1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}})},
            {"T_pointcloud_to_camera",
             nested({{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 2}})},
            {"T_pointcloud_to_camera", nested({{1, 0, 0, inf},
                                               {0, 1, 0, 0},
                                               {0, 0, 1, 0},
                                               {0, 0, 0, 1}})},
            {"distortion_model", QStringLiteral("fisheye")},
            {"distortion_coefficients", array({0, 0, 0, 0, 0})},
    };
    for (const Case& item : cases) {
        QJsonObject invalid = calibrationJson();
        invalid[QString::fromLatin1(item.name)] = item.value;
        const QString path = directory.filePath(QStringLiteral("case.json"));
        ASSERT_TRUE(writeJson(path, invalid));
        PointCloudCalibration parsed;
        error.clear();
        EXPECT_FALSE(loadPointCloudCalibration(path, &parsed, &error))
                << item.name;
        EXPECT_TRUE(error.contains(QString::fromLatin1(item.name)))
                << item.name << ": " << error.toStdString();
    }
}

TEST_F(PointCloudCameraTest, InvalidOpenCv5CoefficientsAreRejected) {
    const double inf = std::numeric_limits<double>::infinity();
    for (const QJsonArray& coefficients :
         {QJsonArray(), array({0, 0, 0, 0}), array({0, 0, 0, 0, 0, 0, 0, 0}),
          array({0, 0, 0, 0, inf})}) {
        QJsonObject invalid = calibrationJson(QStringLiteral("opencv5"));
        invalid[QStringLiteral("distortion_coefficients")] = coefficients;
        const QString path = directory.filePath(QStringLiteral("case.json"));
        ASSERT_TRUE(writeJson(path, invalid));
        PointCloudCalibration parsed;
        error.clear();
        EXPECT_FALSE(loadPointCloudCalibration(path, &parsed, &error));
        EXPECT_TRUE(error.contains(QStringLiteral("distortion_coefficients")))
                << error.toStdString();
    }
}

TEST_F(PointCloudCameraTest, RejectsInvalidRootAndOldFormat) {
    // "[]", "null" and the pre-schema projection_matrix layout.
    for (const QByteArray& document :
         {QByteArray("[]"), QByteArray("null"),
          QByteArray(
                  R"({"projection_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})")}) {
        const QString path = directory.filePath(QStringLiteral("case.json"));
        QFile file(path);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        ASSERT_EQ(file.write(document), document.size());
        PointCloudCalibration parsed;
        error.clear();
        EXPECT_FALSE(loadPointCloudCalibration(path, &parsed, &error));
        EXPECT_FALSE(error.isEmpty());
    }
}

TEST_F(PointCloudCameraTest, RejectsMissingAndUnknownFields) {
    QJsonObject missing = calibrationJson();
    missing.remove(QStringLiteral("distortion_model"));
    const QString path = directory.filePath(QStringLiteral("case.json"));
    ASSERT_TRUE(writeJson(path, missing));
    PointCloudCalibration parsed;
    error.clear();
    EXPECT_FALSE(loadPointCloudCalibration(path, &parsed, &error));
    EXPECT_TRUE(error.contains(QStringLiteral("Missing")) &&
                error.contains(QStringLiteral("distortion_model")))
            << error.toStdString();
    QJsonObject unknown = calibrationJson();
    unknown[QStringLiteral("extrinsic")] =
            nested({{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}});
    ASSERT_TRUE(writeJson(path, unknown));
    error.clear();
    EXPECT_FALSE(loadPointCloudCalibration(path, &parsed, &error));
    EXPECT_TRUE(error.contains(QStringLiteral("Unknown")) &&
                error.contains(QStringLiteral("extrinsic")))
            << error.toStdString();
}

TEST_F(PointCloudCameraTest, ListsImagesAndRejectsAmbiguousBasenames) {
    const QString imageDirectory = directory.filePath(QStringLiteral("images"));
    ASSERT_TRUE(QDir().mkpath(imageDirectory));
    ASSERT_TRUE(QImage(100, 80, QImage::Format_RGB32)
                        .save(QDir(imageDirectory)
                                      .filePath(QStringLiteral("000001.png"))));
    ASSERT_TRUE(QImage(100, 80, QImage::Format_RGB32)
                        .save(QDir(imageDirectory)
                                      .filePath(QStringLiteral("000002.jpg"))));
    QHash<QString, QString> imagePaths;
    ASSERT_TRUE(
            listPointCloudCameraImages(imageDirectory, &imagePaths, &error));
    const QSet<QString> expectedStems = QSet<QString>()
                                        << QStringLiteral("000001")
                                        << QStringLiteral("000002");
    ASSERT_TRUE(qtCompatQSetFromList(imagePaths.keys()) == expectedStems);
    PointCloudCameraSource source;
    ASSERT_TRUE(loadPointCloudCameraSource(imageDirectory, calibrationPath,
                                           &source, &error));
    ASSERT_TRUE(source.hasCalibration && source.imagePaths == imagePaths);
    const QString duplicateDirectory =
            directory.filePath(QStringLiteral("duplicate-images"));
    ASSERT_TRUE(QDir().mkpath(duplicateDirectory));
    ASSERT_TRUE(QImage(2, 2, QImage::Format_RGB32)
                        .save(QDir(duplicateDirectory)
                                      .filePath(QStringLiteral("frame.png"))));
    ASSERT_TRUE(QImage(2, 2, QImage::Format_RGB32)
                        .save(QDir(duplicateDirectory)
                                      .filePath(QStringLiteral("frame.jpg"))));
    ASSERT_TRUE(!listPointCloudCameraImages(duplicateDirectory, &imagePaths,
                                            &error));
    ASSERT_TRUE(error.contains(QStringLiteral("same basename")));
}

// pathlib.Path.expanduser, shared by the camera source and the export dialog.
TEST(PointCloudPath, ExpandUserNamesTheHomeDirectory) {
    const QString home = QDir::homePath();
    EXPECT_EQ(expandUserPath(QStringLiteral("~")), home);
    EXPECT_EQ(expandUserPath(QStringLiteral("~/a.zip")),
              home + QStringLiteral("/a.zip"));
    EXPECT_EQ(expandUserPath(QStringLiteral("/tmp/~x.zip")),
              QStringLiteral("/tmp/~x.zip"));
    EXPECT_EQ(expandUserPath(QString()), QString());
}

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    if ((argc == 3 && QString::fromLocal8Bit(argv[1]) == "--viewport-probe") ||
        (argc == 4 && QString::fromLocal8Bit(argv[1]) == "--probe"))
        return runCameraProbe(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
