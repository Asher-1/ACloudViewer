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
// posed vggt-like result keeps the pre-existing depth/conf/camera contract.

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
    if (architecture == QStringLiteral("vggt")) {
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
