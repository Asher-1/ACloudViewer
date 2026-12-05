// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Annotation data-model contract.
///
/// Owner: Tools/AnnotationTools/Annotaion (BoxLabel, Annotation, Annotaions)
/// plus the area-selection algebra it consumes (Tools/Common/ecvTools).
///
/// These gates pin the owner's own invariants, not VTK's: the type registry is
/// a lazily-created process global with fail-closed index lookup; a semantic
/// annotation carries no geometry yet must still yield a typed label; the
/// collection owns its annotations (add/remove/clear are symmetric); label
/// buffers are domain-checked; and save/load round-trips both modes. The
/// selection algebra must sort before set_union because pick slices arrive in
/// selection order.

#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkMath.h>
#include <vtkPoints.h>
#include <vtkTransform.h>

#include <QTemporaryDir>
#include <array>
#include <vector>

#include "Tools/AnnotationTools/Annotaion.h"
#include "Tools/Common/ecvTools.h"

namespace {

vtkSmartPointer<vtkPoints> MakePoints(
        const std::vector<std::array<double, 3>>& xyz) {
    auto points = vtkSmartPointer<vtkPoints>::New();
    for (const auto& p : xyz) points->InsertNextPoint(p[0], p[1], p[2]);
    return points;
}

// The type registry is a process global; isolate each case from the others.
void ResetTypes() { Annotation::GetTypes()->clear(); }

void ExpectNear(const double expected[3],
                const double actual[3],
                double tol = 1e-6) {
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(expected[axis], actual[axis], tol);
}

}  // namespace

TEST(BoxLabel, CornersProduceCenterDimensionsAndZeroYaw) {
    const double p1[3] = {0, 0, 0};
    const double p2[3] = {2, 4, 6};
    BoxLabel label(p1, p2, "car");

    EXPECT_EQ("car", label.type);
    EXPECT_DOUBLE_EQ(1.0, label.detail.center_x);
    EXPECT_DOUBLE_EQ(2.0, label.detail.center_y);
    EXPECT_DOUBLE_EQ(3.0, label.detail.center_z);
    EXPECT_DOUBLE_EQ(2.0, label.detail.length);
    EXPECT_DOUBLE_EQ(4.0, label.detail.width);
    EXPECT_DOUBLE_EQ(6.0, label.detail.height);
    EXPECT_DOUBLE_EQ(0.0, label.detail.yaw);
}

TEST(TypeRegistry, IndicesAreStableAndLookupFailsClosed) {
    ResetTypes();
    EXPECT_EQ(0u, Annotation::GetTypeIndex("car"));
    EXPECT_EQ(0u, Annotation::GetTypeIndex("car"));  // idempotent
    EXPECT_EQ(1u, Annotation::GetTypeIndex("tree"));

    EXPECT_EQ("car", Annotation::GetTypeByIndex(0));
    EXPECT_EQ("tree", Annotation::GetTypeByIndex(1));
    EXPECT_EQ("", Annotation::GetTypeByIndex(2));  // past the end
    EXPECT_EQ("", Annotation::GetTypeByIndex(100));

    // Empty registry: size()-1 must not underflow into a throwing at().
    ResetTypes();
    EXPECT_EQ("", Annotation::GetTypeByIndex(0));
}

TEST(TypeRegistry, IndexLookupLazilyCreatesTheRegistry) {
    // release() deletes the global registry; a subsequent index lookup must
    // recreate it (the documented "auto add" contract) rather than assert.
    Annotaions temporary(nullptr);
    temporary.release();
    EXPECT_EQ(0u, Annotation::GetTypeIndex("fresh"));
    EXPECT_EQ("fresh", Annotation::GetTypeByIndex(0));
}

TEST(ComputeOBB, ExtentsCoverOnlyTheSlicedPoints) {
    auto points = MakePoints({{1, 2, 3}, {4, 0, 6}, {-1, 5, 2}});
    std::vector<int> slice = {0, 2};
    double p1[3], p2[3];
    Annotation::ComputeOBB(points, slice, p1, p2);

    const double expectedMin[3] = {-1, 2, 2};
    const double expectedMax[3] = {1, 5, 3};
    ExpectNear(expectedMin, p1);
    ExpectNear(expectedMax, p2);
}

TEST(AnnotationGeometry, PointConstructorFitsTheBoundingBox) {
    ResetTypes();
    auto points = MakePoints({{0, 0, 0}, {2, 0, 0}, {0, 4, 0}, {0, 0, 6}});
    std::vector<int> slice = {0, 1, 2, 3};
    Annotation anno(points, slice, "car");

    ASSERT_NE(nullptr, anno.getActor());
    EXPECT_EQ(slice, anno.getSlice());
    EXPECT_EQ("car", anno.getType());

    BoxLabel label = anno.getBoxLabel();
    EXPECT_EQ("car", label.type);
    const double center[3] = {1, 2, 3};
    const double dims[3] = {2, 4, 6};
    double actualCenter[3] = {label.detail.center_x, label.detail.center_y,
                              label.detail.center_z};
    double actualDims[3] = {label.detail.length, label.detail.width,
                            label.detail.height};
    ExpectNear(center, actualCenter);
    ExpectNear(dims, actualDims);
    EXPECT_NEAR(0.0, label.detail.yaw, 1e-9);
}

TEST(AnnotationGeometry, SemanticAnnotationHasNoGeometryButATypedLabel) {
    ResetTypes();
    std::vector<int> slice = {1, 3, 5};
    Annotation anno(slice, "car");

    EXPECT_EQ(nullptr, anno.getActor());
    EXPECT_EQ(slice, anno.getSlice());
    // getBoxLabel must fail closed on the null transform, not dereference it.
    BoxLabel label = anno.getBoxLabel();
    EXPECT_EQ("car", label.type);
}

TEST(AnnotationGeometry, ApplyTransformIsReflectedInTheBoxLabel) {
    ResetTypes();
    auto points = MakePoints({{0, 0, 0}, {1, 1, 1}});
    std::vector<int> slice = {0, 1};
    Annotation anno(points, slice, "car");

    auto t = vtkSmartPointer<vtkTransform>::New();
    t->PostMultiply();
    t->Scale(2, 3, 4);
    t->RotateY(90);
    t->Translate(10, 20, 30);
    anno.applyTransform(t);

    BoxLabel label = anno.getBoxLabel();
    const double center[3] = {10, 20, 30};
    const double dims[3] = {2, 3, 4};
    double actualCenter[3] = {label.detail.center_x, label.detail.center_y,
                              label.detail.center_z};
    double actualDims[3] = {label.detail.length, label.detail.width,
                            label.detail.height};
    ExpectNear(center, actualCenter);
    ExpectNear(dims, actualDims);
    EXPECT_NEAR(vtkMath::Pi() / 2, label.detail.yaw, 1e-6);
}

TEST(AnnotationGeometry, AdjustToAnchorRefitsCenterAndScaleWithoutAWidget) {
    ResetTypes();
    auto points = MakePoints({{0, 0, 0}, {2, 0, 0}, {0, 4, 0}, {0, 0, 6}});
    std::vector<int> slice = {0, 1, 2, 3};
    Annotation anno(points, slice, "car");

    // Perturb center and scale but keep the orientation; the annotation was
    // never picked, so no box widget exists — adjustToAnchor must still work.
    auto perturbed = vtkSmartPointer<vtkTransform>::New();
    perturbed->PostMultiply();
    perturbed->Scale(9, 9, 9);
    perturbed->Translate(50, 60, 70);
    anno.applyTransform(perturbed);

    anno.adjustToAnchor();

    BoxLabel label = anno.getBoxLabel();
    const double center[3] = {1, 2, 3};
    const double dims[3] = {2, 4, 6};
    double actualCenter[3] = {label.detail.center_x, label.detail.center_y,
                              label.detail.center_z};
    double actualDims[3] = {label.detail.length, label.detail.width,
                            label.detail.height};
    ExpectNear(center, actualCenter, 1e-6);
    ExpectNear(dims, actualDims, 1e-6);
    EXPECT_NEAR(0.0, label.detail.yaw, 1e-6);
}

TEST(AnnotationCollection, LookupIsDomainCheckedAndOwnershipIsSymmetric) {
    ResetTypes();
    Annotaions manager(nullptr);
    manager.preserve(8);

    // Empty collection: index 0 must be out of range, not underflow into UB.
    EXPECT_EQ(nullptr, manager.getAnnotation(static_cast<std::size_t>(0)));
    manager.updateBalloonByIndex(0);    // no-op, must not crash
    manager.updateBalloonByIndex(100);  // no-op
    EXPECT_EQ(-1, manager.getAnnotationIndex(nullptr));

    // add() and remove() are symmetric: neither accepts a null annotation.
    manager.add(nullptr);
    manager.remove(nullptr);
    EXPECT_EQ(0u, manager.getSize());

    BoxLabel boxLabel;
    boxLabel.type = "car";
    Annotation* anno = new Annotation(boxLabel);
    manager.add(anno);
    EXPECT_EQ(1u, manager.getSize());
    EXPECT_EQ(anno, manager.getAnnotation(static_cast<std::size_t>(0)));
    EXPECT_EQ(nullptr, manager.getAnnotation(static_cast<std::size_t>(1)));
    EXPECT_EQ(anno, manager.getAnnotation(anno->getActor()));
    EXPECT_EQ(0, manager.getAnnotationIndex(anno));

    std::vector<Annotation*> cars, trees;
    manager.getAnnotations("car", cars);
    manager.getAnnotations("tree", trees);
    EXPECT_EQ(1u, cars.size());
    EXPECT_TRUE(trees.empty());

    // remove() owns deletion just like add()/clear(); the slot empties.
    manager.remove(anno);
    EXPECT_EQ(0u, manager.getSize());
    EXPECT_EQ(nullptr, manager.getAnnotation(static_cast<std::size_t>(0)));
    manager.clear();  // safe on an empty collection
}

TEST(AnnotationCollection, LabelsTrackTypeIndexAndResetOnRemoval) {
    ResetTypes();
    Annotation::GetTypeIndex("Unlabeled");  // index 0 == default label
    const int carIndex = static_cast<int>(Annotation::GetTypeIndex("car"));
    ASSERT_EQ(1, carIndex);

    Annotaions manager(nullptr);
    manager.preserve(5);
    Annotation* anno = new Annotation(std::vector<int>{0, 2}, "car");
    manager.add(anno);

    EXPECT_EQ(carIndex, manager.getLabelByIndex(0));
    EXPECT_EQ(0, manager.getLabelByIndex(1));
    EXPECT_EQ(carIndex, manager.getLabelByIndex(2));
    EXPECT_EQ(-1, manager.getLabelByIndex(5));  // out of capacity

    std::vector<int> labels;
    ASSERT_TRUE(manager.getAnnotations(labels));
    ASSERT_EQ(5u, labels.size());
    EXPECT_EQ(carIndex, labels[0]);
    EXPECT_EQ(carIndex, labels[2]);

    manager.remove(anno);
    EXPECT_EQ(0, manager.getLabelByIndex(0));
    EXPECT_EQ(0, manager.getLabelByIndex(2));
}

TEST(AnnotationPersistence, SemanticLabelsRoundTripThroughTheFile) {
    ResetTypes();
    Annotation::GetTypeIndex("Unlabeled");
    Annotation::GetTypeIndex("car");

    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const std::string file = dir.filePath("sem.labels").toStdString();

    Annotaions source(nullptr);
    source.preserve(4);
    source.add(new Annotation(std::vector<int>{0, 2}, "car"));
    source.saveAnnotations(file, 0);

    Annotaions loaded(nullptr);
    loaded.preserve(4);
    loaded.loadAnnotations(file, 0);

    std::vector<int> labels;
    ASSERT_TRUE(loaded.getAnnotations(labels));
    ASSERT_EQ(4u, labels.size());
    EXPECT_EQ(1, labels[0]);
    EXPECT_EQ(0, labels[1]);
    EXPECT_EQ(1, labels[2]);
    EXPECT_EQ(0, labels[3]);
}

TEST(AnnotationPersistence, BoundingBoxesRoundTripThroughTheFile) {
    ResetTypes();
    Annotation::GetTypeIndex("car");

    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const std::string file = dir.filePath("obj.boxes").toStdString();

    const double p1[3] = {0, 0, 0};
    const double p2[3] = {2, 4, 6};
    Annotaions source(nullptr);
    source.add(new Annotation(BoxLabel(p1, p2, "car")));
    source.saveAnnotations(file, 1);

    Annotaions loaded(nullptr);
    loaded.loadAnnotations(file, 1);
    ASSERT_EQ(1u, loaded.getSize());

    Annotation* anno = loaded.getAnnotation(static_cast<std::size_t>(0));
    ASSERT_NE(nullptr, anno);
    BoxLabel label = anno->getBoxLabel();
    EXPECT_EQ("car", label.type);
    const double center[3] = {1, 2, 3};
    const double dims[3] = {2, 4, 6};
    double actualCenter[3] = {label.detail.center_x, label.detail.center_y,
                              label.detail.center_z};
    double actualDims[3] = {label.detail.length, label.detail.width,
                            label.detail.height};
    ExpectNear(center, actualCenter, 1e-4);
    ExpectNear(dims, actualDims, 1e-4);
    EXPECT_NEAR(0.0, label.detail.yaw, 1e-4);
}

TEST(AnnotationPersistence, LoadReplacesThePreviousCollection) {
    ResetTypes();
    Annotation::GetTypeIndex("car");

    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const std::string file = dir.filePath("replace.boxes").toStdString();

    const double p1[3] = {0, 0, 0};
    const double p2[3] = {1, 1, 1};
    Annotaions manager(nullptr);
    manager.add(new Annotation(BoxLabel(p1, p2, "car")));
    manager.add(new Annotation(BoxLabel(p1, p2, "car")));
    manager.saveAnnotations(file, 1);

    // Reloading into the same manager must yield exactly the file's contents,
    // not the previous collection plus the file's.
    manager.add(new Annotation(BoxLabel(p1, p2, "car")));
    ASSERT_EQ(3u, manager.getSize());
    manager.loadAnnotations(file, 1);
    EXPECT_EQ(2u, manager.getSize());
}

// The area-selection algebra consumed by VtkAnnotationTool::areaPickingEvent-
// Process. Pick slices arrive in selection order, so every set operation must
// sort its inputs first; set_union on unsorted ranges silently
// drops/duplicates.
TEST(SelectionAlgebra, UnionIntersectionDiffHandleUnsortedPickSlices) {
    std::vector<int> a = {3, 1, 2};
    std::vector<int> b = {5, 3, 4};

    const std::vector<int> expectedUnion = {1, 2, 3, 4, 5};
    const std::vector<int> expectedIntersection = {3};
    const std::vector<int> expectedDiff = {1, 2};

    EXPECT_EQ(expectedUnion, ecvTools::UnionVector(a, b));
    EXPECT_EQ(expectedIntersection, ecvTools::IntersectionVector(a, b));
    EXPECT_EQ(expectedDiff, ecvTools::DiffVector(a, b));
}