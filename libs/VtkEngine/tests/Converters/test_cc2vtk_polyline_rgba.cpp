// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Per-vertex RGBA contract of Cc2Vtk::PolylineToPolyData: the vertex colors
// of the associated cloud become unsigned char 4-component point scalars
// (direct colors with per-vertex alpha in the VTK line pipeline), while
// color-less polylines keep the uniform-color path.

#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <gtest/gtest.h>
#include <vtkPointData.h>
#include <vtkPolyData.h>
#include <vtkUnsignedCharArray.h>

#include "Converters/Cc2Vtk.h"

namespace {

TEST(Cc2VtkPolylineTest, VertexRgbaBecomesFourComponentScalars) {
    ccPointCloud vertices(QStringLiteral("vertices"));
    ASSERT_TRUE(vertices.reserve(3));
    for (unsigned i = 0; i < 3; ++i) {
        vertices.addPoint(CCVector3(float(i), 0.f, 0.f));
    }
    // setPointColor addresses existing entries: grow the color table to
    // the point count (reserveTheRGBTable alone only sets capacity).
    ASSERT_TRUE(vertices.resizeTheRGBTable());
    for (unsigned i = 0; i < 3; ++i) {
        vertices.setPointColor(size_t(i),
                               ecvColor::Rgba(10, 20, 30, quint8(40 + i)));
    }
    // Pointer ctor: borrows the cloud without the reference ctor's clone
    // and automatic full-range index insertion.
    ccPolyline polyline(&vertices);
    ASSERT_TRUE(polyline.addPointIndex(0, 3));
    auto polydata = Converters::Cc2Vtk::PolylineToPolyData(&polyline);
    ASSERT_NE(polydata, nullptr);
    auto* scalars = polydata->GetPointData()->GetScalars();
    ASSERT_NE(scalars, nullptr);
    EXPECT_EQ(scalars->GetNumberOfComponents(), 4);
    EXPECT_EQ(scalars->GetDataType(), VTK_UNSIGNED_CHAR);
    ASSERT_EQ(scalars->GetNumberOfTuples(), 3);
    for (unsigned i = 0; i < 3; ++i) {
        double tuple[4] = {0, 0, 0, 0};
        scalars->GetTuple(i, tuple);
        EXPECT_DOUBLE_EQ(tuple[0], 10.0);
        EXPECT_DOUBLE_EQ(tuple[1], 20.0);
        EXPECT_DOUBLE_EQ(tuple[2], 30.0);
        EXPECT_DOUBLE_EQ(tuple[3], 40.0 + i);
    }
}

TEST(Cc2VtkPolylineTest, ColorlessVerticesKeepUniformPath) {
    ccPointCloud vertices(QStringLiteral("vertices"));
    ASSERT_TRUE(vertices.reserve(2));
    vertices.addPoint(CCVector3(0.f, 0.f, 0.f));
    vertices.addPoint(CCVector3(1.f, 0.f, 0.f));
    ccPolyline polyline(&vertices);
    ASSERT_TRUE(polyline.addPointIndex(0, 2));
    auto polydata = Converters::Cc2Vtk::PolylineToPolyData(&polyline);
    ASSERT_NE(polydata, nullptr);
    EXPECT_EQ(polydata->GetPointData()->GetScalars(), nullptr);
}

// A ccPolyline is a ReferenceCloud: a serialized polyline can reference a
// non-sequential subset of a larger shared colored cloud. The per-vertex
// color must follow the SAME global index as the geometry (getPoint(i)),
// not the raw local index, otherwise colors come from the wrong vertices.
TEST(Cc2VtkPolylineTest, SubsetIndexesAlignColorWithGeometry) {
    ccPointCloud vertices(QStringLiteral("vertices"));
    ASSERT_TRUE(vertices.reserve(5));
    for (unsigned i = 0; i < 5; ++i) {
        vertices.addPoint(CCVector3(float(i), 0.f, 0.f));
    }
    ASSERT_TRUE(vertices.resizeTheRGBTable());
    for (unsigned i = 0; i < 5; ++i) {
        vertices.setPointColor(size_t(i),
                               ecvColor::Rgba(quint8(10 * (i + 1)), 0, 0, 255));
    }
    ccPolyline polyline(&vertices);
    // Non-identity, out-of-order subset {2, 0, 4} of the 5-point cloud.
    ASSERT_TRUE(polyline.addPointIndex(2));
    ASSERT_TRUE(polyline.addPointIndex(0));
    ASSERT_TRUE(polyline.addPointIndex(4));
    const unsigned global[3] = {2, 0, 4};
    auto polydata = Converters::Cc2Vtk::PolylineToPolyData(&polyline);
    ASSERT_NE(polydata, nullptr);
    auto* scalars = polydata->GetPointData()->GetScalars();
    ASSERT_NE(scalars, nullptr);
    ASSERT_EQ(scalars->GetNumberOfTuples(), 3);
    for (unsigned i = 0; i < 3; ++i) {
        // Geometry uses the global index...
        double pt[3] = {0, 0, 0};
        polydata->GetPoint(i, pt);
        EXPECT_DOUBLE_EQ(pt[0], double(global[i]));
        // ...and the color must come from the SAME global vertex.
        double tuple[4] = {0, 0, 0, 0};
        scalars->GetTuple(i, tuple);
        EXPECT_DOUBLE_EQ(tuple[0], double(10 * (global[i] + 1)));
        EXPECT_DOUBLE_EQ(tuple[3], 255.0);
    }
}

// An overridden (selected/temp) color takes precedence over per-vertex
// colors: the converter must emit no scalars so the uniform highlight
// resolves through addPolyline's SetColor instead of being masked.
TEST(Cc2VtkPolylineTest, OverriddenColorSkipsVertexScalars) {
    ccPointCloud vertices(QStringLiteral("vertices"));
    ASSERT_TRUE(vertices.reserve(2));
    vertices.addPoint(CCVector3(0.f, 0.f, 0.f));
    vertices.addPoint(CCVector3(1.f, 0.f, 0.f));
    ASSERT_TRUE(vertices.resizeTheRGBTable());
    vertices.setPointColor(size_t(0), ecvColor::Rgba(10, 20, 30, 255));
    vertices.setPointColor(size_t(1), ecvColor::Rgba(40, 50, 60, 255));
    ccPolyline polyline(&vertices);
    ASSERT_TRUE(polyline.addPointIndex(0, 2));
    polyline.setTempColor(ecvColor::red);
    ASSERT_TRUE(polyline.isColorOverridden());
    auto polydata = Converters::Cc2Vtk::PolylineToPolyData(&polyline);
    ASSERT_NE(polydata, nullptr);
    EXPECT_EQ(polydata->GetPointData()->GetScalars(), nullptr);
}

}  // namespace