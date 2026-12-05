// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Regression gate for VtkUtils::copyPropertyAppearance.
///
/// vtkProperty::DeepCopy stores the source's texture pointers WITHOUT
/// registering them, while RemoveAllTextures unregisters every entry. Copying
/// appearance twice onto the same target therefore released a reference it
/// never owned and destroyed a texture the source actor still renders with
/// (field report: opening the Orthographic Slice View aborted inside
/// vtkProperty::RemoveAllTextures with "corrupted size vs. prev_size").
///
/// Sharing the vtkTexture itself is equally wrong: vtkOpenGLTexture owns one
/// vtkTextureObject bound to a single render window's GL context, so the view
/// that did not load it last samples a foreign context's texture and renders
/// the whole view with wrong texture data (field report: the source RenderView
/// turned solid red once the Orthographic Slice View was created).
///
/// Owner: VtkUtils/vtkutils.cpp.

#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkProperty.h>
#include <vtkTexture.h>

#include "VtkUtils/vtkutils.h"

namespace {

vtkSmartPointer<vtkTexture> MakeTexture() {
    vtkNew<vtkImageData> image;
    image->SetDimensions(2, 2, 1);
    image->AllocateScalars(VTK_UNSIGNED_CHAR, 3);
    auto texture = vtkSmartPointer<vtkTexture>::New();
    texture->SetInputData(image);
    return texture;
}

}  // namespace

TEST(PropertyAppearance, RepeatedCopiesOwnSeparateTexturesAndKeepSourceAlive) {
    vtkNew<vtkActor> source, target;
    auto texture = MakeTexture();
    source->GetProperty()->SetTexture("diffuse", texture);
    // Whatever the pipeline already holds, the source property owns exactly
    // one reference from here on; only relative changes are contractual.
    const int baseline = texture->GetReferenceCount();

    auto* targetProperty = target->GetProperty();
    for (int pass = 0; pass < 4; ++pass) {
        SCOPED_TRACE(pass);
        VtkUtils::copyPropertyAppearance(targetProperty, source->GetProperty());
        auto* copy = targetProperty->GetTexture("diffuse");
        ASSERT_NE(nullptr, copy);
        // Each view needs its own texture object; only the CPU image is shared.
        EXPECT_NE(texture.GetPointer(), copy);
        EXPECT_EQ(texture->GetInput(), copy->GetInput());
        // Repeated copies must not leak or drop a reference on the source.
        EXPECT_EQ(baseline, texture->GetReferenceCount());
    }

    // The source must still own its texture after the target lets go.
    targetProperty->RemoveAllTextures();
    EXPECT_EQ(baseline, texture->GetReferenceCount());
    EXPECT_EQ(texture.GetPointer(),
              source->GetProperty()->GetTexture("diffuse"));
}

TEST(PropertyAppearance, CopiesNonTextureAppearanceAndGuardsInputs) {
    vtkNew<vtkActor> source, target;
    source->GetProperty()->SetColor(0.25, 0.5, 0.75);
    source->GetProperty()->SetOpacity(0.4);
    source->GetProperty()->SetLineWidth(3.0f);
    VtkUtils::copyPropertyAppearance(target->GetProperty(),
                                     source->GetProperty());
    double color[3];
    target->GetProperty()->GetColor(color);
    EXPECT_DOUBLE_EQ(0.25, color[0]);
    EXPECT_DOUBLE_EQ(0.5, color[1]);
    EXPECT_DOUBLE_EQ(0.75, color[2]);
    EXPECT_DOUBLE_EQ(0.4, target->GetProperty()->GetOpacity());
    EXPECT_FLOAT_EQ(3.0f, target->GetProperty()->GetLineWidth());

    // Null and self copies are no-ops, never a crash.
    VtkUtils::copyPropertyAppearance(nullptr, source->GetProperty());
    VtkUtils::copyPropertyAppearance(target->GetProperty(), nullptr);
    VtkUtils::copyPropertyAppearance(target->GetProperty(),
                                     target->GetProperty());
    EXPECT_DOUBLE_EQ(0.4, target->GetProperty()->GetOpacity());
}
