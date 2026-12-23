// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// DB-tree export contract of the real qMultiViewRecon plugin (loaded through
// QPluginLoader): the synthetic result is handed to the plugin's
// onResultReady slot, the mock app captures the addToDB root group, and every
// architecture-specific folder is checked. MoGe-2/MoGe-3 (no poses, no
// confidence head) must produce the merged cloud + depth + mask folders
// (+ normal folder for MoGe-3 only) and the intrinsics metadata, while a
// posed vggt-like result keeps the pre-existing depth/conf/camera contract
// and LoopMap (posed, no confidence/mask head) keeps depth + cameras.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <QApplication>
#include <QByteArray>
#include <QColor>
#include <QImage>
#include <QPluginLoader>
#include <QString>
#include <QStringList>

#include "MultiViewReconWorker.h"
#include "ccMainAppInterfaceMock.h"
#include "ecvHObject.h"
#include "ecvImage.h"
#include "ecvPointCloud.h"
#include "ecvPolyline.h"
#include "ecvStdPluginInterface.h"

namespace {

using ::testing::_;
using ::testing::Invoke;
using ::testing::NiceMock;

QString g_pluginPath;

QString findChildName(ccHObject* root,
                      const QString& prefix,
                      ccHObject** found = nullptr) {
    if (root == nullptr) return QString();
    for (unsigned i = 0; i < root->getChildrenNumber(); ++i) {
        ccHObject* child = root->getChild(i);
        if (child == nullptr) continue;
        if (child->getName().startsWith(prefix)) {
            if (found != nullptr) *found = child;
            return child->getName();
        }
        const QString nested = findChildName(child, prefix, found);
        if (!nested.isEmpty()) return nested;
    }
    return QString();
}

QImage makeRaster(int width, int height, const QColor& color) {
    QImage image(width, height, QImage::Format_RGB32);
    image.fill(color);
    return image;
}

MultiViewReconResult makeResult(const QString& architecture) {
    MultiViewReconResult result;
    result.modelVariant = architecture;
    result.architecture = architecture;
    result.resolvedDevice = QStringLiteral("CUDA0");
    result.viewCount = 1;
    result.e2eMs = 1.5;
    result.pointCount = 2;
    result.points = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 2.0f};
    result.colors = {10, 20, 30, 40, 50, 60};
    result.hasMetricScale = true;
    result.metricScale = 1.25f;
    result.intrinsics = {512.0f, 384.0f, 256.0f, 192.0f};

    MultiViewReconViewResult view;
    view.width = 4;
    view.height = 3;
    view.sourcePath = QStringLiteral("frame.jpg");
    view.depthImage = makeRaster(4, 3, QColor(1, 2, 3));
    view.maskImage = QImage(4, 3, QImage::Format_Grayscale8);
    view.maskImage.fill(255);
    if (architecture == QStringLiteral("moge3")) {
        view.normalImage = makeRaster(4, 3, QColor(128, 64, 255));
    }
    if (architecture == QStringLiteral("loopmap")) {
        view.maskImage = QImage();  // LoopMap has no mask/conf head
    }
    if (architecture == QStringLiteral("vggt") ||
        architecture == QStringLiteral("loopmap")) {
        if (architecture == QStringLiteral("vggt"))
            view.confImage = makeRaster(4, 3, QColor(9, 8, 7));
        result.hasCameras = true;
        result.camWidth = 4;
        result.camHeight = 3;
        result.camPoses16 = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        result.camFocalPx = {500.0f};
    }
    result.views.append(view);
    return result;
}

TEST(MultiViewReconDbExport, MoGe3ExportsCloudDepthMaskNormalAndIntrinsics) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ccHObject* captured = nullptr;
    ON_CALL(app, dbRootObject()).WillByDefault(Invoke([&]() {
        return &dbRoot;
    }));
    ON_CALL(app, addToDB(_, _, _, _, _))
            .WillByDefault(Invoke([&](ccHObject* obj, bool, bool, bool, bool) {
                captured = obj;
            }));

    QPluginLoader loader(g_pluginPath);
    auto* pluginObject = loader.instance();
    ASSERT_NE(pluginObject, nullptr) << loader.errorString().toStdString();
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    ASSERT_NE(plugin, nullptr);
    plugin->setMainAppInterface(&app);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "showDialog",
                                          Qt::DirectConnection));

    const MultiViewReconResult result = makeResult(QStringLiteral("moge3"));
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "onResultReady",
                                          Qt::DirectConnection,
                                          Q_ARG(MultiViewReconResult, result)));
    ASSERT_NE(captured, nullptr);

    ccHObject* cloud = nullptr;
    ccHObject* depth = nullptr;
    ccHObject* mask = nullptr;
    ccHObject* normal = nullptr;
    ccHObject* conf = nullptr;
    ccHObject* cameras = nullptr;
    EXPECT_FALSE(
            findChildName(captured, QStringLiteral("MultiViewRecon_"), &cloud)
                    .isEmpty());
    ASSERT_NE(cloud, nullptr);
    const QString cloudName = findChildName(
            captured, QStringLiteral("MultiViewRecon_moge3"), &cloud);
    ASSERT_NE(cloud, nullptr) << cloudName.toStdString();
    auto* cloudObj = dynamic_cast<ccPointCloud*>(cloud);
    ASSERT_NE(cloudObj, nullptr);
    EXPECT_EQ(cloudObj->size(), 2u);
    EXPECT_TRUE(cloudObj->hasColors());
    // All architectures share the same DB cloud shape (XYZ + RGB); the
    // plugin publishes depth/conf/mask/normal as raster entities, not scalar
    // fields, so MoGe and posed models agree here too.
    EXPECT_FALSE(cloudObj->hasScalarFields());
    EXPECT_EQ(
            cloudObj->getMetaData(QStringLiteral("MultiViewRecon/Architecture"))
                    .toString(),
            QStringLiteral("moge3"));
    EXPECT_EQ(cloudObj->getMetaData(QStringLiteral("MultiViewRecon/Intrinsics"))
                      .toString(),
              QStringLiteral("[[512,384,256,192]]"));
    EXPECT_DOUBLE_EQ(
            cloudObj->getMetaData(QStringLiteral("MultiViewRecon/MetricScale"))
                    .toDouble(),
            1.25);

    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconDepth_"),
                               &depth)
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconMasks_"),
                               &mask)
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconNormals_"),
                               &normal)
                         .isEmpty());
    EXPECT_TRUE(findChildName(captured, QStringLiteral("MultiViewReconConf_"),
                              &conf)
                        .isEmpty());
    EXPECT_TRUE(findChildName(captured,
                              QStringLiteral("MultiViewReconCameras_"),
                              &cameras)
                        .isEmpty());

    const auto checkRaster = [](ccHObject* folder, const QString& prefix,
                                const QColor& expected) -> ccImage* {
        EXPECT_NE(folder, nullptr);
        ccHObject* imageObject = nullptr;
        findChildName(folder, prefix, &imageObject);
        EXPECT_NE(imageObject, nullptr);
        auto* image = dynamic_cast<ccImage*>(imageObject);
        EXPECT_NE(image, nullptr);
        if (image == nullptr) return nullptr;
        const QImage& data = image->data();
        EXPECT_EQ(data.width(), 4);
        EXPECT_EQ(data.height(), 3);
        EXPECT_EQ(image->getMetaData(QStringLiteral("MultiViewRecon/View"))
                          .toInt(),
                  1);
        EXPECT_EQ(image->getMetaData(QStringLiteral("Source")).toString(),
                  QStringLiteral("frame.jpg"));
        if (data.format() == QImage::Format_RGB32 ||
            data.format() == QImage::Format_ARGB32) {
            EXPECT_EQ(QColor(data.pixel(0, 0)), expected);
        }
        return image;
    };
    ccImage* depthImage = checkRaster(
            depth, QStringLiteral("MultiViewReconDepth_"), QColor(1, 2, 3));
    ASSERT_NE(depthImage, nullptr);
    EXPECT_EQ(
            depthImage
                    ->getMetaData(QStringLiteral("MultiViewRecon/Architecture"))
                    .toString(),
            QStringLiteral("moge3"));
    ccImage* normalImage =
            checkRaster(normal, QStringLiteral("MultiViewReconNormal_"),
                        QColor(128, 64, 255));
    ASSERT_NE(normalImage, nullptr);
    EXPECT_EQ(
            normalImage
                    ->getMetaData(QStringLiteral("MultiViewRecon/Architecture"))
                    .toString(),
            QStringLiteral("moge3"));
    // Validity mask raster: full-resolution grayscale, 255 = in-mask, same
    // crop and per-view metadata as the depth/normal rasters.
    ccHObject* maskImageObject = nullptr;
    findChildName(mask, QStringLiteral("MultiViewReconMask_"),
                  &maskImageObject);
    ASSERT_NE(maskImageObject, nullptr);
    auto* maskImage = dynamic_cast<ccImage*>(maskImageObject);
    ASSERT_NE(maskImage, nullptr);
    EXPECT_EQ(maskImage->data().width(), 4);
    EXPECT_EQ(maskImage->data().height(), 3);
    EXPECT_EQ(maskImage->data().pixelColor(0, 0).red(), 255);
    EXPECT_EQ(maskImage->getMetaData(QStringLiteral("MultiViewRecon/View"))
                      .toInt(),
              1);
    EXPECT_EQ(maskImage->getMetaData(QStringLiteral("Source")).toString(),
              QStringLiteral("frame.jpg"));

    delete captured;
}

TEST(MultiViewReconDbExport, MoGe2OmitsNormalFolder) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ccHObject* captured = nullptr;
    ON_CALL(app, dbRootObject()).WillByDefault(Invoke([&]() {
        return &dbRoot;
    }));
    ON_CALL(app, addToDB(_, _, _, _, _))
            .WillByDefault(Invoke([&](ccHObject* obj, bool, bool, bool, bool) {
                captured = obj;
            }));

    QPluginLoader loader(g_pluginPath);
    auto* pluginObject = loader.instance();
    ASSERT_NE(pluginObject, nullptr);
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    ASSERT_NE(plugin, nullptr);
    plugin->setMainAppInterface(&app);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "showDialog",
                                          Qt::DirectConnection));

    const MultiViewReconResult result = makeResult(QStringLiteral("moge2"));
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "onResultReady",
                                          Qt::DirectConnection,
                                          Q_ARG(MultiViewReconResult, result)));
    ASSERT_NE(captured, nullptr);
    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconDepth_"))
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconMasks_"))
                         .isEmpty());
    EXPECT_TRUE(
            findChildName(captured, QStringLiteral("MultiViewReconNormals_"))
                    .isEmpty());
    EXPECT_TRUE(findChildName(captured, QStringLiteral("MultiViewReconConf_"))
                        .isEmpty());
    delete captured;
}

TEST(MultiViewReconDbExport, PosedModelKeepsCameraAndConfidenceFolders) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ccHObject* captured = nullptr;
    ON_CALL(app, dbRootObject()).WillByDefault(Invoke([&]() {
        return &dbRoot;
    }));
    ON_CALL(app, addToDB(_, _, _, _, _))
            .WillByDefault(Invoke([&](ccHObject* obj, bool, bool, bool, bool) {
                captured = obj;
            }));

    QPluginLoader loader(g_pluginPath);
    auto* pluginObject = loader.instance();
    ASSERT_NE(pluginObject, nullptr);
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    ASSERT_NE(plugin, nullptr);
    plugin->setMainAppInterface(&app);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "showDialog",
                                          Qt::DirectConnection));

    const MultiViewReconResult result = makeResult(QStringLiteral("vggt"));
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "onResultReady",
                                          Qt::DirectConnection,
                                          Q_ARG(MultiViewReconResult, result)));
    ASSERT_NE(captured, nullptr);
    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconDepth_"))
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconConf_"))
                         .isEmpty());
    EXPECT_FALSE(
            findChildName(captured, QStringLiteral("MultiViewReconCameras_"))
                    .isEmpty());
    EXPECT_TRUE(
            findChildName(captured, QStringLiteral("MultiViewReconNormals_"))
                    .isEmpty());
    // Posed models share the same per-view intrinsics metadata on the merged
    // cloud (the camera folder covers the pose side).
    ccHObject* cloud = nullptr;
    findChildName(captured, QStringLiteral("MultiViewRecon_"), &cloud);
    ASSERT_NE(cloud, nullptr);
    auto* cloudObj = dynamic_cast<ccPointCloud*>(cloud);
    ASSERT_NE(cloudObj, nullptr);
    EXPECT_TRUE(cloudObj->hasColors());
    EXPECT_FALSE(cloudObj->hasScalarFields());
    EXPECT_EQ(cloudObj->getMetaData(QStringLiteral("MultiViewRecon/Intrinsics"))
                      .toString(),
              QStringLiteral("[[512,384,256,192]]"));
    delete captured;
}

TEST(MultiViewReconDbExport, LoopMapExportsDepthCamerasAndIntrinsicsOnly) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ccHObject* captured = nullptr;
    ON_CALL(app, dbRootObject()).WillByDefault(Invoke([&]() {
        return &dbRoot;
    }));
    ON_CALL(app, addToDB(_, _, _, _, _))
            .WillByDefault(Invoke([&](ccHObject* obj, bool, bool, bool, bool) {
                captured = obj;
            }));

    QPluginLoader loader(g_pluginPath);
    auto* pluginObject = loader.instance();
    ASSERT_NE(pluginObject, nullptr) << loader.errorString().toStdString();
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    ASSERT_NE(plugin, nullptr);
    plugin->setMainAppInterface(&app);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "showDialog",
                                          Qt::DirectConnection));

    const MultiViewReconResult result = makeResult(QStringLiteral("loopmap"));
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "onResultReady",
                                          Qt::DirectConnection,
                                          Q_ARG(MultiViewReconResult, result)));
    ASSERT_NE(captured, nullptr);
    EXPECT_FALSE(findChildName(captured, QStringLiteral("MultiViewReconDepth_"))
                         .isEmpty());
    EXPECT_FALSE(
            findChildName(captured, QStringLiteral("MultiViewReconCameras_"))
                    .isEmpty());
    EXPECT_TRUE(findChildName(captured, QStringLiteral("MultiViewReconConf_"))
                        .isEmpty());
    EXPECT_TRUE(findChildName(captured, QStringLiteral("MultiViewReconMasks_"))
                        .isEmpty());
    EXPECT_TRUE(
            findChildName(captured, QStringLiteral("MultiViewReconNormals_"))
                    .isEmpty());
    ccHObject* cloud = nullptr;
    findChildName(captured, QStringLiteral("MultiViewRecon_"), &cloud);
    ASSERT_NE(cloud, nullptr);
    auto* cloudObj = dynamic_cast<ccPointCloud*>(cloud);
    ASSERT_NE(cloudObj, nullptr);
    EXPECT_TRUE(cloudObj->hasColors());
    EXPECT_FALSE(cloudObj->hasScalarFields());
    EXPECT_EQ(cloudObj->getMetaData(QStringLiteral("MultiViewRecon/Intrinsics"))
                      .toString(),
              QStringLiteral("[[512,384,256,192]]"));
    delete captured;
}

TEST(MultiViewReconDbExport, LoopMapExportsPassFolderAndSlamTrajectory) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ccHObject* captured = nullptr;
    ON_CALL(app, dbRootObject()).WillByDefault(Invoke([&]() {
        return &dbRoot;
    }));
    ON_CALL(app, addToDB(_, _, _, _, _))
            .WillByDefault(Invoke([&](ccHObject* obj, bool, bool, bool, bool) {
                captured = obj;
            }));

    QPluginLoader loader(g_pluginPath);
    auto* pluginObject = loader.instance();
    ASSERT_NE(pluginObject, nullptr) << loader.errorString().toStdString();
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    ASSERT_NE(plugin, nullptr);
    plugin->setMainAppInterface(&app);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "showDialog",
                                          Qt::DirectConnection));

    MultiViewReconResult result = makeResult(QStringLiteral("loopmap"));
    result.viewCount = 2;
    result.denseWidth = 4;
    result.denseHeight = 3;
    MultiViewReconViewResult view2 = result.views.first();
    view2.sourcePath = QStringLiteral("frame2.jpg");
    result.views.append(view2);
    result.camPoses16 = {1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1,
                         1, 0, 0, 4, 0, 1, 0, 5, 0, 0, 1, 6, 0, 0, 0, 1};
    result.camFocalPx = {500.0f, 500.0f};
    result.intrinsics = {4.0f, 3.0f, 2.0f, 1.5f, 4.0f, 3.0f, 2.0f, 1.5f};
    result.loopStopStep = 3;
    result.loopSlam = true;
    result.loopSourceFrameCount = 4;
    result.loopKeyframePositions = QVector<int>{0, 3};
    result.gtTrajectoryPoints = {10.0f, 20.0f, 30.0f, 11.0f, 21.0f,
                                 31.0f, 12.0f, 22.0f, 32.0f};
    for (int step : {1, 3}) {
        MultiViewReconLoopPass pass;
        pass.step = step;
        pass.isStop = step == 3;
        pass.previewPoints = {-1.0f, -1.0f, 0.0f, 1.0f,  -1.0f, 0.0f,
                              1.0f,  1.0f,  0.0f, -1.0f, 1.0f,  0.0f};
        pass.previewColors = {255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255};
        pass.previewCount = 4;
        pass.camPoses16 = result.camPoses16;
        pass.intrinsics = result.intrinsics;
        if (pass.isStop) {
            pass.trajectoryPoses16 = QVector<float>(4 * 16, 0.0f);
            for (int i = 0; i < 4; ++i) {
                float* p = &pass.trajectoryPoses16[i * 16];
                p[0] = p[5] = p[10] = p[15] = 1.0f;
                p[3] = float(i);
            }
            pass.trajectoryIntrinsics = QVector<float>(4 * 4, 0.0f);
            for (int i = 0; i < 4; ++i) {
                pass.trajectoryIntrinsics[i * 4 + 0] = 4.0f;
                pass.trajectoryIntrinsics[i * 4 + 1] = 3.0f;
                pass.trajectoryIntrinsics[i * 4 + 2] = 2.0f;
                pass.trajectoryIntrinsics[i * 4 + 3] = 1.5f;
            }
        }
        result.loopPasses.append(pass);
    }
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "onResultReady",
                                          Qt::DirectConnection,
                                          Q_ARG(MultiViewReconResult, result)));
    ASSERT_NE(captured, nullptr);

    ccHObject* passFolder = nullptr;
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPasses_"),
                               &passFolder)
                         .isEmpty());
    ASSERT_NE(passFolder, nullptr);
    EXPECT_EQ(passFolder->getChildrenNumber(), 2u);
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPassCloud_K1_"))
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPassCloud_K3_"))
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPassCameras_K3_"))
                         .isEmpty());
    ccHObject* passTrajectoryK1 = nullptr;
    findChildName(captured, QStringLiteral("MultiViewReconPassTrajectory_K1_"),
                  &passTrajectoryK1);
    ASSERT_NE(passTrajectoryK1, nullptr);
    EXPECT_EQ(passTrajectoryK1
                      ->getMetaData(
                              QStringLiteral("MultiViewRecon/TrajectoryKind"))
                      .toString(),
              QStringLiteral("reconstructed"));
    auto* passPolylineK1 = dynamic_cast<ccPolyline*>(passTrajectoryK1);
    ASSERT_NE(passPolylineK1, nullptr);
    EXPECT_EQ(passPolylineK1->getColor().r, 214);
    EXPECT_EQ(passPolylineK1->getColor().g, 40);
    EXPECT_EQ(passPolylineK1->getColor().b, 57);
    // setColor without showColors(true) collapses to the context default
    // (green) in the display pipeline.
    EXPECT_TRUE(passPolylineK1->colorsShown());
    // K1's trajectory comes from its own camPoses16 (2 views); K3 carries
    // the interpolated SLAM trajectoryPoses16 (4 frames): per-pass playback
    // paths are independent entities that switch with the Studio pass.
    EXPECT_EQ(passPolylineK1->size(), 2u);
    // Visibility is toggled by the LoopStudio (the mock DB tree has no
    // root attachment, so the dock detaches here; the GUI E2E covers it).
    EXPECT_TRUE(passTrajectoryK1
                        ->getMetaData(QStringLiteral("MultiViewRecon/PassStep"))
                        .isValid());
    ccHObject* passTrajectoryK3 = nullptr;
    findChildName(captured, QStringLiteral("MultiViewReconPassTrajectory_K3_"),
                  &passTrajectoryK3);
    ASSERT_NE(passTrajectoryK3, nullptr);
    EXPECT_FALSE(passTrajectoryK3->isVisible());
    auto* passPolylineK3 = dynamic_cast<ccPolyline*>(passTrajectoryK3);
    ASSERT_NE(passPolylineK3, nullptr);
    EXPECT_TRUE(passPolylineK3->colorsShown());
    EXPECT_EQ(passPolylineK3->size(), 4u);
    ccHObject* gtTrajectory = nullptr;
    findChildName(captured, QStringLiteral("MultiViewReconGtTrajectory_"),
                  &gtTrajectory);
    ASSERT_NE(gtTrajectory, nullptr);
    EXPECT_EQ(gtTrajectory
                      ->getMetaData(
                              QStringLiteral("MultiViewRecon/TrajectoryKind"))
                      .toString(),
              QStringLiteral("ground_truth"));
    auto* gtPolyline = dynamic_cast<ccPolyline*>(gtTrajectory);
    ASSERT_NE(gtPolyline, nullptr);
    EXPECT_EQ(gtPolyline->getColor().r, 40);
    EXPECT_EQ(gtPolyline->getColor().g, 40);
    EXPECT_EQ(gtPolyline->getColor().b, 40);
    EXPECT_TRUE(gtPolyline->colorsShown());
    EXPECT_TRUE(gtPolyline->isVisible());
    ccHObject* merged = nullptr;
    findChildName(captured, QStringLiteral("MultiViewRecon_"), &merged);
    ASSERT_NE(merged, nullptr);
    EXPECT_FALSE(merged->isEnabled());

    ccHObject* trajectory = nullptr;
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconTrajectory_"),
                               &trajectory)
                         .isEmpty());
    ASSERT_NE(trajectory, nullptr);
    auto* polyline = dynamic_cast<ccPolyline*>(trajectory);
    ASSERT_NE(polyline, nullptr);
    EXPECT_TRUE(polyline->colorsShown());
    EXPECT_EQ(polyline->size(), 4u);
    EXPECT_EQ(polyline->getMetaData(QStringLiteral("MultiViewRecon/Keyframes"))
                      .toLongLong(),
              2);
    EXPECT_EQ(polyline->getChildrenNumber(), 1u);
    auto* vertices = dynamic_cast<ccPointCloud*>(polyline->getChild(0));
    ASSERT_NE(vertices, nullptr);
    EXPECT_EQ(vertices->size(), 4u);
    delete captured;
}

TEST(MultiViewReconDbExport, LoopMapSinglePassBuildsPassFolder) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ccHObject* captured = nullptr;
    ON_CALL(app, dbRootObject()).WillByDefault(Invoke([&]() {
        return &dbRoot;
    }));
    ON_CALL(app, addToDB(_, _, _, _, _))
            .WillByDefault(Invoke([&](ccHObject* obj, bool, bool, bool, bool) {
                captured = obj;
            }));

    QPluginLoader loader(g_pluginPath);
    auto* pluginObject = loader.instance();
    ASSERT_NE(pluginObject, nullptr) << loader.errorString().toStdString();
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    ASSERT_NE(plugin, nullptr);
    plugin->setMainAppInterface(&app);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "showDialog",
                                          Qt::DirectConnection));

    MultiViewReconResult result = makeResult(QStringLiteral("loopmap"));
    result.viewCount = 1;
    result.denseWidth = 4;
    result.denseHeight = 3;
    result.loopStopStep = 1;
    MultiViewReconLoopPass pass;
    pass.step = 1;
    pass.isStop = true;
    pass.previewPoints = {-1.0f, -1.0f, 0.0f, 1.0f,  -1.0f, 0.0f,
                          1.0f,  1.0f,  0.0f, -1.0f, 1.0f,  0.0f};
    pass.previewColors = {255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255};
    pass.previewCount = 4;
    pass.camPoses16 = {1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1};
    pass.intrinsics = {4.0f, 3.0f, 2.0f, 1.5f};
    result.loopPasses.append(pass);
    ASSERT_TRUE(QMetaObject::invokeMethod(pluginObject, "onResultReady",
                                          Qt::DirectConnection,
                                          Q_ARG(MultiViewReconResult, result)));
    ASSERT_NE(captured, nullptr);

    ccHObject* passFolder = nullptr;
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPasses_"),
                               &passFolder)
                         .isEmpty());
    ASSERT_NE(passFolder, nullptr);
    EXPECT_EQ(passFolder->getChildrenNumber(), 1u)
            << "A single decoded K_stop pass must still own pass entities for "
               "the LoopMap Studio display/camera/filter controls";
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPassCloud_K1_"))
                         .isEmpty());
    EXPECT_FALSE(findChildName(captured,
                               QStringLiteral("MultiViewReconPassCameras_K1_"))
                         .isEmpty());
    ccHObject* merged = nullptr;
    findChildName(captured, QStringLiteral("MultiViewRecon_"), &merged);
    ASSERT_NE(merged, nullptr);
    EXPECT_FALSE(merged->isEnabled());
    delete captured;
}

}  // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    if (argc > 1) {
        g_pluginPath = QString::fromLocal8Bit(argv[1]);
        for (int i = 1; i + 1 < argc; ++i) argv[i] = argv[i + 1];
        --argc;
    }
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
