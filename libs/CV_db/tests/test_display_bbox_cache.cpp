// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Regression: a folder's recursive display bounding-box is cached per
/// redraw, and the cache must be invalidated whenever its result can change
/// (children, enabled state, geometry, GL transform, sensor pose/intrinsics).

#include <ecvCameraSensor.h>
#include <ecvDrawContext.h>
#include <ecvHObject.h>
#include <ecvImage.h>
#include <ecvPointCloud.h>
#include <gtest/gtest.h>

#include <QImage>
#include <cmath>

namespace {

class RecordingFolder : public ccHObject {
public:
    using ccHObject::ccHObject;

    void drawBB(CC_DRAW_CONTEXT& context, const ecvColor::Rgb& col) override {
        Q_UNUSED(context);
        Q_UNUSED(col);
        ++drawBBCalls;
        lastBox = getDisplayBB_recursive(true);
    }

    int drawBBCalls = 0;
    ccBBox lastBox;
};

class StaticBoxLeaf : public ccHObject {
public:
    explicit StaticBoxLeaf(const ccBBox& box)
        : ccHObject("static-leaf"), m_box(box) {
        setEnabled(true);
    }

    ccBBox getOwnBB(bool withGLFeatures = false) override {
        Q_UNUSED(withGLFeatures);
        return m_box;
    }

private:
    ccBBox m_box;
};

class CustomBBoxNode : public ccHObject {
public:
    CustomBBoxNode() : ccHObject("custom") { setEnabled(true); }

    ccBBox getDisplayBB_recursive(
            bool relative,
            const ecvGenericGLDisplay* display = nullptr) override {
        Q_UNUSED(relative);
        Q_UNUSED(display);
        return ccBBox(CCVector3(5.0f, -1.0f, -1.0f),
                      CCVector3(6.0f, 1.0f, 1.0f));
    }
};

class TestCameraSensor : public ccCameraSensor {
public:
    TestCameraSensor() : ccCameraSensor() {}
    using ccCameraSensor::computeFrustumCorners;
};

ccPointCloud* makeCloud(float x) {
    auto* cloud = new ccPointCloud("cloud");
    EXPECT_TRUE(cloud->reserve(2));
    cloud->addPoint(CCVector3(x - 1.0f, -1.0f, -1.0f));
    cloud->addPoint(CCVector3(x + 1.0f, 1.0f, 1.0f));
    cloud->setEnabled(true);
    return cloud;
}

ccCameraSensor* makeCameraSensor() {
    auto* sensor = new ccCameraSensor();
    sensor->setPoseFrame(ccCameraSensor::PoseFrame::VtkColmap);
    ccCameraSensor::IntrinsicParameters params;
    params.zNear_mm = 1e-3f;
    params.zFar_mm = 1e-1f;
    params.pixelSize_mm[0] = 0.0005f;
    params.pixelSize_mm[1] = 0.0005f;
    params.vertFocal_pix = 500.0f;
    params.vFOV_rad = 0.9f;
    params.arrayWidth = 640;
    params.arrayHeight = 480;
    sensor->setIntrinsicParameters(params);
    ccGLMatrix identity;
    identity.toIdentity();
    sensor->setRigidTransformation(identity);
    sensor->setEnabled(true);
    return sensor;
}

TestCameraSensor* makeFrustumCameraSensor() {
    auto* sensor = new TestCameraSensor();
    sensor->setPoseFrame(ccCameraSensor::PoseFrame::VtkColmap);
    ccCameraSensor::IntrinsicParameters params;
    params.zNear_mm = 1e-3f;
    params.zFar_mm = 10.0f;
    params.pixelSize_mm[0] = 0.0005f;
    params.pixelSize_mm[1] = 0.0005f;
    params.vertFocal_pix = 500.0f;
    params.vFOV_rad = 0.9f;
    params.arrayWidth = 640;
    params.arrayHeight = 480;
    sensor->setIntrinsicParameters(params);
    ccGLMatrix identity;
    identity.toIdentity();
    sensor->setRigidTransformation(identity);
    sensor->setEnabled(true);
    return sensor;
}

}  // namespace

TEST(DisplayBBoxCache, FolderTracksChildrenAndEnabledState) {
    auto* folder = new ccHObject("folder");
    auto* left = makeCloud(0.0f);
    auto* right = makeCloud(10.0f);
    folder->addChild(left);
    folder->addChild(right);

    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(-1.0f, box.minCorner().x);
    EXPECT_FLOAT_EQ(11.0f, box.maxCorner().x);

    // Steady-state reads must hit the cache (no revision bump, no walk).
    const unsigned long long revisionBefore =
            ccHObject::displayBBoxRevision();
    box = folder->getDisplayBB_recursive(true);
    EXPECT_EQ(revisionBefore, ccHObject::displayBBoxRevision());

    right->setEnabled(false);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(1.0f, box.maxCorner().x);

    right->setEnabled(true);
    auto* far = makeCloud(100.0f);
    folder->addChild(far);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(101.0f, box.maxCorner().x);

    folder->removeChild(far);  // DP_DELETE_OTHER frees the child
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(11.0f, box.maxCorner().x);

    delete folder;
}

TEST(DisplayBBoxCache, FolderTracksGeometryAndGLTransformation) {
    auto* folder = new ccHObject("folder");
    auto* cloud = makeCloud(0.0f);
    folder->addChild(cloud);

    cloud->Translate(Eigen::Vector3d(5.0, 0.0, 0.0), true);
    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(4.0f, box.minCorner().x);

    ccGLMatrix gl;
    gl.toIdentity();
    gl.setTranslation(CCVector3(0.0f, 20.0f, 0.0f));
    cloud->setGLTransformation(gl);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(21.0f, box.maxCorner().y);

    cloud->resetGLTransformation();
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(1.0f, box.maxCorner().y);

    delete folder;
}

TEST(DisplayBBoxCache, FolderTracksCameraSensorChanges) {
    auto* folder = new ccHObject("cameras");
    auto* sensor = makeCameraSensor();
    folder->addChild(sensor);

    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    const float baseDiag = box.getDiagNorm();

    ccGLMatrix shift;
    shift.toIdentity();
    shift.setTranslation(CCVector3(50.0f, 0.0f, 0.0f));
    sensor->setRigidTransformation(shift);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_GT(box.getCenter().x, 25.0f);

    sensor->setGraphicScale(2.0f);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_GT(box.getDiagNorm(), 1.5f * baseDiag);

    delete folder;
}

TEST(DisplayBBoxCache, SelectedFolderDrawsMergedBoundingBox) {
    auto* folder = new RecordingFolder("folder");
    folder->setEnabled(true);
    folder->addChild(makeCloud(0.0f));
    folder->addChild(makeCloud(10.0f));
    folder->setSelected(true);

    CC_DRAW_CONTEXT context;
    context.viewID = folder->getViewId();
    context.drawingFlags = CC_DRAW_3D | CC_DRAW_FOREGROUND;
    context.visible = true;
    folder->draw(context);

    EXPECT_EQ(1, folder->drawBBCalls);
    ASSERT_TRUE(folder->lastBox.isValid());
    EXPECT_FLOAT_EQ(-1.0f, folder->lastBox.minCorner().x);
    EXPECT_FLOAT_EQ(11.0f, folder->lastBox.maxCorner().x);

    delete folder;
}

TEST(DisplayBBoxCache, AbsoluteBoxAppliesCurrentGLTransform) {
    auto* root = new ccHObject("root");
    auto* folder = new ccHObject("folder");
    folder->addChild(makeCloud(0.0f));
    root->addChild(folder);

    ccGLMatrix parentShift;
    parentShift.toIdentity();
    parentShift.setTranslation(CCVector3(0.0f, 10.0f, 0.0f));
    root->setGLTransformation(parentShift);

    const ccBBox relative = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(relative.isValid());
    EXPECT_FLOAT_EQ(1.0f, relative.maxCorner().y);

    ccBBox absolute = folder->getDisplayBB_recursive(false);
    ASSERT_TRUE(absolute.isValid());
    EXPECT_FLOAT_EQ(9.0f, absolute.minCorner().y);
    EXPECT_FLOAT_EQ(11.0f, absolute.maxCorner().y);

    // Absolute queries must not pollute the cached relative box.
    const ccBBox relativeAgain = folder->getDisplayBB_recursive(true);
    EXPECT_FLOAT_EQ(1.0f, relativeAgain.maxCorner().y);

    parentShift.setTranslation(CCVector3(0.0f, 20.0f, 0.0f));
    root->setGLTransformation(parentShift);
    absolute = folder->getDisplayBB_recursive(false);
    ASSERT_TRUE(absolute.isValid());
    EXPECT_FLOAT_EQ(19.0f, absolute.minCorner().y);
    EXPECT_FLOAT_EQ(21.0f, absolute.maxCorner().y);

    delete root;
}

TEST(DisplayBBoxCache, CacheHitUntilRefreshBBNotifies) {
    auto* folder = new ccHObject("folder");
    auto* cloud = makeCloud(0.0f);
    folder->addChild(cloud);

    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(1.0f, box.maxCorner().x);

    // Direct point write without refreshBB(): cached folder box is kept.
    cloud->setPoint(1, CCVector3(50.0f, 1.0f, 1.0f));
    box = folder->getDisplayBB_recursive(true);
    EXPECT_FLOAT_EQ(1.0f, box.maxCorner().x);

    // refreshBB() invalidates the cloud bbox and bumps the revision.
    cloud->refreshBB();
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(50.0f, box.maxCorner().x);

    delete folder;
}

TEST(DisplayBBoxCache, SensorPoseBufferAndActiveIndexInvalidate) {
    auto* folder = new ccHObject("sensors");
    auto* sensor = makeCameraSensor();
    folder->addChild(sensor);

    ccGLMatrix identity;
    identity.toIdentity();
    ccGLMatrix shift;
    shift.toIdentity();
    shift.setTranslation(CCVector3(40.0f, 0.0f, 0.0f));
    sensor->addPosition(identity, 0.0);
    sensor->addPosition(shift, 1.0);

    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_LT(std::abs(box.getCenter().x), 25.0f);

    sensor->setActiveIndex(1.0);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_GT(box.getCenter().x, 25.0f);

    sensor->setPositions(nullptr);
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_LT(std::abs(box.getCenter().x), 25.0f);

    delete folder;
}

TEST(DisplayBBoxCache, CameraSensorIntrinsicsAndFrustumToggle) {
    auto* folder = new ccHObject("cameras");
    auto* sensor = makeFrustumCameraSensor();
    folder->addChild(sensor);

    const ccBBox planeOnly = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(planeOnly.isValid());

    // A wider vertical FOV enlarges the image plane extent.
    sensor->setVerticalFov_rad(1.4f);
    const ccBBox wider = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(wider.isValid());
    EXPECT_GT(wider.getDiagNorm(), planeOnly.getDiagNorm());

    // Enabling the frustum and computing corners must enlarge the box.
    const ccBBox planeBeforeFrustum = wider;
    sensor->drawFrustum(true);
    ASSERT_TRUE(sensor->computeFrustumCorners());
    ccBBox withFrustum = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(withFrustum.isValid());
    EXPECT_GT(withFrustum.maxCorner().x, 5.0f);
    EXPECT_GT(withFrustum.getDiagNorm(), planeBeforeFrustum.getDiagNorm());

    // Disabling the frustum must invalidate the cached folder box.
    sensor->drawFrustum(false);
    ccBBox planeAgain = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(planeAgain.isValid());
    EXPECT_NEAR(planeAgain.maxCorner().x, planeBeforeFrustum.maxCorner().x,
                1e-4f);

    // Re-enabling it bumps the revision again.
    sensor->drawFrustum(true);
    ccBBox withFrustumAgain = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(withFrustumAgain.isValid());
    EXPECT_GT(withFrustumAgain.maxCorner().x, 5.0f);

    delete folder;
}

TEST(DisplayBBoxCache, DeletingAttachedChildInvalidatesFolder) {
    auto* folder = new ccHObject("folder");
    auto* leaf = new StaticBoxLeaf(
            ccBBox(CCVector3(10.0f, -1.0f, -1.0f),
                   CCVector3(12.0f, 1.0f, 1.0f)));
    folder->addChild(leaf);

    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(12.0f, box.maxCorner().x);

    delete leaf;  // parent removes the dead child via onDeletionOf()
    box = folder->getDisplayBB_recursive(true);
    EXPECT_FALSE(box.isValid());

    delete folder;
}

TEST(DisplayBBoxCache, RecursiveWalkHonorsVirtualOverride) {
    auto* folder = new ccHObject("folder");
    folder->addChild(new CustomBBoxNode());

    const ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(6.0f, box.maxCorner().x);

    delete folder;
}

TEST(DisplayBBoxCache, ImageSetDataInvalidatesFolder) {
    auto* folder = new ccHObject("images");
    auto* image = new ccImage(QImage(10, 5, QImage::Format_RGB32), "image");
    image->setEnabled(true);
    folder->addChild(image);

    ccBBox box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(9.0f, box.maxCorner().x);
    EXPECT_FLOAT_EQ(4.0f, box.maxCorner().y);

    image->setData(QImage(20, 8, QImage::Format_RGB32));
    box = folder->getDisplayBB_recursive(true);
    ASSERT_TRUE(box.isValid());
    EXPECT_FLOAT_EQ(19.0f, box.maxCorner().x);
    EXPECT_FLOAT_EQ(7.0f, box.maxCorner().y);

    delete folder;
}
