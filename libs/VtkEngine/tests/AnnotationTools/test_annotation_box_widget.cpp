// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Box-widget command callback contract.
///
/// Owner: Tools/AnnotationTools/vtkBoxWidgetAnnotationCallback
///
/// These are the two commands Annotation::picked() installs on its box widget:
/// InteractionEvent copies the dragged widget transform onto the annotation
/// actor, EndInteractionEvent refits the box to its anchor points. Both must be
/// inert before setAnno() binds an annotation -- a freshly New()'d callback has
/// to read a null annotation, not an indeterminate pointer.

#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkBoxWidget.h>
#include <vtkCommand.h>
#include <vtkMath.h>
#include <vtkMatrix4x4.h>
#include <vtkPoints.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkTransform.h>

#include <array>
#include <vector>

#include "Tools/AnnotationTools/Annotaion.h"
#include "Tools/AnnotationTools/vtkBoxWidgetAnnotationCallback.h"

namespace {

vtkSmartPointer<vtkPoints> MakePoints(
        const std::vector<std::array<double, 3>>& xyz) {
    auto points = vtkSmartPointer<vtkPoints>::New();
    for (const auto& p : xyz) points->InsertNextPoint(p[0], p[1], p[2]);
    return points;
}

// The callbacks receive the widget as caller; give them a real one carrying a
// known transform, which is all Execute() reads.
struct WidgetCaller {
    vtkSmartPointer<vtkRenderer> renderer = vtkSmartPointer<vtkRenderer>::New();
    vtkSmartPointer<vtkRenderWindow> window =
            vtkSmartPointer<vtkRenderWindow>::New();
    vtkSmartPointer<vtkRenderWindowInteractor> interactor =
            vtkSmartPointer<vtkRenderWindowInteractor>::New();
    vtkSmartPointer<vtkBoxWidget> widget = vtkSmartPointer<vtkBoxWidget>::New();

    WidgetCaller() {
        window->SetOffScreenRendering(1);
        window->AddRenderer(renderer);
        interactor->SetRenderWindow(window);
        widget->SetInteractor(interactor);
        double bounds[6] = {-1, 1, -1, 1, -1, 1};
        widget->PlaceWidget(bounds);
    }
};

vtkSmartPointer<vtkTransform> ScaledAt(double scale,
                                       double x,
                                       double y,
                                       double z) {
    auto t = vtkSmartPointer<vtkTransform>::New();
    t->PostMultiply();
    t->Scale(scale, scale, scale);
    t->Translate(x, y, z);
    return t;
}

void ExpectCenterAndDims(const BoxLabel& label,
                         const double center[3],
                         const double dims[3]) {
    const double actualCenter[3] = {label.detail.center_x,
                                    label.detail.center_y,
                                    label.detail.center_z};
    const double actualDims[3] = {label.detail.length, label.detail.width,
                                  label.detail.height};
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_NEAR(center[axis], actualCenter[axis], 1e-6);
        EXPECT_NEAR(dims[axis], actualDims[axis], 1e-6);
    }
}

// The four points span [0,2] x [0,4] x [0,6].
vtkSmartPointer<vtkPoints> BoxPoints() {
    return MakePoints({{0, 0, 0}, {2, 0, 0}, {0, 4, 0}, {0, 0, 6}});
}

}  // namespace

TEST(BoxWidgetCallback, AFreshInteractionCallbackIsInert) {
    WidgetCaller caller;
    caller.widget->SetTransform(ScaledAt(3, 7, 8, 9));

    // No setAnno() yet: Execute must read a null annotation and leave the
    // widget alone instead of dereferencing whatever the member happened to be.
    auto callback = vtkSmartPointer<vtkBoxWidgetCallback0>::New();
    callback->Execute(caller.widget, vtkCommand::InteractionEvent, nullptr);

    double position[3];
    auto actual = vtkSmartPointer<vtkTransform>::New();
    caller.widget->GetTransform(actual);
    actual->GetPosition(position);
    const double expected[3] = {7, 8, 9};
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_DOUBLE_EQ(expected[axis], position[axis]);
}

TEST(BoxWidgetCallback, AFreshEndInteractionCallbackIsInert) {
    WidgetCaller caller;
    auto callback = vtkSmartPointer<vtkBoxWidgetCallback1>::New();
    callback->Execute(caller.widget, vtkCommand::EndInteractionEvent, nullptr);
    SUCCEED();
}

TEST(BoxWidgetCallback, InteractionCopiesTheWidgetTransformOntoTheActor) {
    auto points = BoxPoints();
    std::vector<int> slice = {0, 1, 2, 3};
    Annotation anno(points, slice, "car");

    WidgetCaller caller;
    caller.widget->SetTransform(ScaledAt(3, 7, 8, 9));

    auto callback = vtkSmartPointer<vtkBoxWidgetCallback0>::New();
    callback->setAnno(&anno);
    callback->Execute(caller.widget, vtkCommand::InteractionEvent, nullptr);

    // The drag must reach both the label and the rendered actor.
    const double center[3] = {7, 8, 9};
    const double dims[3] = {3, 3, 3};
    ExpectCenterAndDims(anno.getBoxLabel(), center, dims);

    ASSERT_NE(nullptr, anno.getActor()->GetUserTransform());
    vtkMatrix4x4* matrix = anno.getActor()->GetUserTransform()->GetMatrix();
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(center[axis], matrix->GetElement(axis, 3), 1e-6);
}

TEST(BoxWidgetCallback, EndInteractionRefitsTheBoxToItsAnchorPoints) {
    auto points = BoxPoints();
    std::vector<int> slice = {0, 1, 2, 3};
    Annotation anno(points, slice, "car");

    // The user dragged the box away from the points it was fitted to.
    anno.applyTransform(ScaledAt(9, 50, 60, 70));

    WidgetCaller caller;
    auto callback = vtkSmartPointer<vtkBoxWidgetCallback1>::New();
    callback->setAnno(&anno);
    callback->Execute(caller.widget, vtkCommand::EndInteractionEvent, nullptr);

    const double center[3] = {1, 2, 3};
    const double dims[3] = {2, 4, 6};
    ExpectCenterAndDims(anno.getBoxLabel(), center, dims);
    EXPECT_NEAR(0.0, anno.getBoxLabel().detail.yaw, 1e-6);
}

TEST(BoxWidgetCallback, EndInteractionKeepsTheDraggedOrientation) {
    auto points = BoxPoints();
    std::vector<int> slice = {0, 1, 2, 3};
    Annotation anno(points, slice, "car");

    // Only the yaw is the user's intent; the refit recomputes center and scale
    // along the rotated axes and must not undo the rotation.
    auto rotated = vtkSmartPointer<vtkTransform>::New();
    rotated->PostMultiply();
    rotated->Scale(9, 9, 9);
    rotated->RotateY(90);
    rotated->Translate(50, 60, 70);
    anno.applyTransform(rotated);

    WidgetCaller caller;
    auto callback = vtkSmartPointer<vtkBoxWidgetCallback1>::New();
    callback->setAnno(&anno);
    callback->Execute(caller.widget, vtkCommand::EndInteractionEvent, nullptr);

    BoxLabel label = anno.getBoxLabel();
    EXPECT_NEAR(vtkMath::Pi() / 2, label.detail.yaw, 1e-6);
    const double center[3] = {1, 2, 3};
    const double actualCenter[3] = {label.detail.center_x,
                                    label.detail.center_y,
                                    label.detail.center_z};
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(center[axis], actualCenter[axis], 1e-6);
}

TEST(BoxWidgetCallback, RebindingTheAnnotationRedirectsTheCallback) {
    auto points = BoxPoints();
    std::vector<int> slice = {0, 1, 2, 3};
    Annotation first(points, slice, "car");
    Annotation second(points, slice, "tree");
    first.applyTransform(ScaledAt(9, 50, 60, 70));
    second.applyTransform(ScaledAt(9, 50, 60, 70));

    WidgetCaller caller;
    auto callback = vtkSmartPointer<vtkBoxWidgetCallback1>::New();
    callback->setAnno(&first);
    callback->setAnno(&second);
    callback->Execute(caller.widget, vtkCommand::EndInteractionEvent, nullptr);

    const double center[3] = {1, 2, 3};
    const double dims[3] = {2, 4, 6};
    ExpectCenterAndDims(second.getBoxLabel(), center, dims);
    // The unbound annotation must be untouched.
    const double staleCenter[3] = {50, 60, 70};
    const double staleDims[3] = {9, 9, 9};
    ExpectCenterAndDims(first.getBoxLabel(), staleCenter, staleDims);
}