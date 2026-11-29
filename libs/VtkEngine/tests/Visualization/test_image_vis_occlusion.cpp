// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Regression gate for ImageVis occlusion culling.
///
/// Stacked same-size rasters (e.g. a few hundred exported depth maps enabled
/// at once) used to keep every vtkImageSlice render-visible, so each frame
/// resliced and overdrew ALL layers although only the topmost one reaches
/// the screen. ImageVis now hides slices fully covered by a higher opaque
/// slice while keeping their logical visibility, and re-exposes them on
/// raise / hide / opacity / remove.
///
/// Owner: libs/VtkEngine/Visualization/ImageVis. Hermetic: the VTK objects
/// are never rendered, so no GL context or display is required.

#include <gtest/gtest.h>
#include <vtkImageSlice.h>
#include <vtkPropCollection.h>
#include <vtkRenderer.h>

#include <QApplication>
#include <QColor>
#include <QImage>
#include <vector>

#include "Visualization/ImageVis.h"

namespace {

// vtkQImageToImageSource requires a QApplication. Offscreen keeps the gate
// hermetic (no DISPLAY / GL): nothing is ever rendered. The application is
// deliberately never destroyed - Qt's exit-time teardown runs after the VTK
// objects and crashes there, so it lives for the whole process.
void EnsureGui() {
    static int argc = 1;
    static char name[] = "image-vis-occlusion";
    static char* argv[] = {name, nullptr};
    if (QCoreApplication::instance()) return;
    qputenv("QT_QPA_PLATFORM", "offscreen");
    static QApplication* app = new QApplication(argc, argv);
    Q_UNUSED(app);
}

QImage opaqueImage(int size = 4) {
    QImage img(size, size, QImage::Format_RGB888);
    img.fill(Qt::red);
    return img;
}

// Image slices in ViewProps insertion order (render order). The base
// ImageVisualizer prop carries no mapper; only mapped slices are layers.
std::vector<vtkImageSlice*> sliceList(Visualization::ImageVis& vis) {
    std::vector<vtkImageSlice*> result;
    vtkPropCollection* props = vis.getRender()->GetViewProps();
    props->InitTraversal();
    for (vtkProp* prop = props->GetNextProp(); prop != nullptr;
         prop = props->GetNextProp()) {
        vtkImageSlice* slice = vtkImageSlice::SafeDownCast(prop);
        if (slice && slice->GetMapper()) {
            result.push_back(slice);
        }
    }
    return result;
}

// Render visibility of every image slice in ViewProps insertion order.
std::vector<int> sliceVisibility(Visualization::ImageVis& vis) {
    std::vector<int> result;
    for (vtkImageSlice* slice : sliceList(vis)) {
        result.push_back(slice->GetVisibility());
    }
    return result;
}

class ImageVisOcclusion : public ::testing::Test {
protected:
    void SetUp() override { EnsureGui(); }
    Visualization::ImageVis vis{"occlusion-test", false};
};

TEST_F(ImageVisOcclusion, OpaqueStackKeepsOnlyTheTopSliceVisible) {
    for (int i = 0; i < 3; ++i) {
        vis.addQImage(opaqueImage(), "img" + std::to_string(i));
    }
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{0, 0, 1}));
}

TEST_F(ImageVisOcclusion, RaiseReexposesTheSelectedSlice) {
    for (int i = 0; i < 3; ++i) {
        vis.addQImage(opaqueImage(), "img" + std::to_string(i));
    }
    // raiseLayer moves the slice to the end of the render order, so assert
    // by slice identity captured before the reorder.
    const std::vector<vtkImageSlice*> slices = sliceList(vis);
    ASSERT_EQ(slices.size(), 3u);
    ASSERT_TRUE(vis.raiseLayer("img0"));
    EXPECT_EQ(slices[0]->GetVisibility(), 1);
    EXPECT_EQ(slices[1]->GetVisibility(), 0);
    EXPECT_EQ(slices[2]->GetVisibility(), 0);
}

TEST_F(ImageVisOcclusion, HidingTheTopReexposesTheNextLayer) {
    for (int i = 0; i < 3; ++i) {
        vis.addQImage(opaqueImage(), "img" + std::to_string(i));
    }
    vis.hideShowActors(false, "img2");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{0, 1, 0}));
    // Showing it again hides the lower layer without touching its logical
    // visibility.
    vis.hideShowActors(true, "img2");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{0, 0, 1}));
}

TEST_F(ImageVisOcclusion, SemiTransparentTopKeepsLowerLayersVisible) {
    vis.addQImage(opaqueImage(), "bottom");
    vis.addQImage(opaqueImage(), "top");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{0, 1}));
    vis.changeOpacity(0.5, "top");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{1, 1}));
    vis.changeOpacity(1.0, "top");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{0, 1}));
}

TEST_F(ImageVisOcclusion, RemovingTheTopReexposesTheNextLayer) {
    for (int i = 0; i < 3; ++i) {
        vis.addQImage(opaqueImage(), "img" + std::to_string(i));
    }
    vis.removeLayer("img2");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{0, 1}));
}

TEST_F(ImageVisOcclusion, AlphaHolesNeverOcclude) {
    vis.addQImage(opaqueImage(), "bottom");
    QImage top(4, 4, QImage::Format_RGBA8888);
    top.fill(QColor(0, 255, 0, 128));
    vis.addQImage(top, "top");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{1, 1}));
}

TEST_F(ImageVisOcclusion, PartialCoverNeverOccludes) {
    vis.addQImage(opaqueImage(), "bottom");
    // A smaller slice offset inside the lower one does not contain it.
    vis.addRGBImage(opaqueImage(2), 1, 1, "top");
    EXPECT_EQ(sliceVisibility(vis), (std::vector<int>{1, 1}));
}

}  // namespace