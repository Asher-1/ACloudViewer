// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

/// @file vtkutils.h
/// @brief VTK helper functions: image conversion, actor creation, export.

#include <vtkActor.h>
#include <vtkConeSource.h>
#include <vtkCubeSource.h>
#include <vtkCylinderSource.h>
#include <vtkDelaunay2D.h>
#include <vtkDoubleArray.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkSmartPointer.h>
#include <vtkSphereSource.h>
#include <vtkTexture.h>

#include "point3f.h"
#include "qVTK.h"
#include "utils.h"
#include "vector4f.h"

// macroes
#ifndef VTK_CREATE
#define VTK_CREATE(TYPE, NAME) \
    vtkSmartPointer<TYPE> NAME = vtkSmartPointer<TYPE>::New()
#endif

class vtkImageData;
class QVTKOpenGLNativeWidget;
class vtkPolyDataAlgorithm;
namespace VtkUtils {

/// @param imageData VTK image to convert
/// @return QImage
QImage QVTK_ENGINE_LIB_API vtkImageDataToQImage(vtkImageData* imageData);
/// @param img QImage source
/// @param imageData VTK image output (populated)
void QVTK_ENGINE_LIB_API qImageToVtkImage(QImage& img, vtkImageData* imageData);
/// @param widget VTK OpenGL widget to capture
/// @return Screenshot as QImage
QImage QVTK_ENGINE_LIB_API vtkWidgetSnapshot(QVTKOpenGLNativeWidget* widget);

/// @brief Initialize VTK object if nullptr
template <class T>
void vtkInitOnce(T** obj) {
    if (*obj == nullptr) *obj = T::New();
}

template <class T>
void vtkInitOnce(vtkSmartPointer<T>& obj) {
    if (!obj) obj = vtkSmartPointer<T>::New();
}

template <class T>
void vtkSafeDelete(T* obj) {
    if (obj) obj->Delete();
}

/// @brief Independent GL texture object for another render window or thread.
/// One vtkTextureObject serves one render window: vtkOpenGLTexture::Load only
/// repoints the texture object's context when a shared texture is rendered in
/// a second window, after which vtkTextureObject::GetTextureUnit() reads the
/// other window's unit table and the mappers sample whatever is bound there
/// (hot-zone / orientation labels showed the mesh texture). vtkTexture has no
/// copy API (VTK 9.x), so the clone shares the image input and copies every
/// attribute vtkTexture.h exposes (identical set in 9.2 ... 9.5).
/// @param source texture to clone
/// @return clone, or nullptr for a texture without an image input
static inline vtkSmartPointer<vtkTexture> cloneTexture(vtkTexture* source) {
    if (!source) return {};
    auto clone = vtkSmartPointer<vtkTexture>::Take(source->NewInstance());
    // A cube map needs the flag before its six inputs.
    clone->SetCubeMap(source->GetCubeMap());
    for (int port = 0; port < source->GetNumberOfInputPorts(); ++port) {
        if (auto* producer = source->GetInputConnection(port, 0))
            clone->SetInputConnection(port, producer);
        else if (auto* data = source->GetInputDataObject(port, 0))
            clone->SetInputData(port, data);
    }
    if (!clone->GetInput()) return {};
    clone->SetInterpolate(source->GetInterpolate());
    clone->SetMipmap(source->GetMipmap());
    clone->SetMaximumAnisotropicFiltering(
            source->GetMaximumAnisotropicFiltering());
    clone->SetQuality(source->GetQuality());
    clone->SetColorMode(source->GetColorMode());
    clone->SetLookupTable(source->GetLookupTable());
    clone->SetTransform(source->GetTransform());
    clone->SetBlendingMode(source->GetBlendingMode());
    clone->SetPremultipliedAlpha(source->GetPremultipliedAlpha());
    clone->SetRestrictPowerOf2ImageSmaller(
            source->GetRestrictPowerOf2ImageSmaller());
    // vtkProperty::SetTexture rejects textures in the wrong color space.
    clone->SetUseSRGBColorSpace(source->GetUseSRGBColorSpace());
    float border[4];
    source->GetBorderColor(border);
    clone->SetBorderColor(border);
    clone->SetWrap(source->GetWrap());
    return clone;
}

/// @brief DeepCopy a vtkProperty with balanced texture ownership.
/// vtkProperty::DeepCopy (VTK 9.x) stores the source texture pointers without
/// Register(), while RemoveAllTextures() and ~vtkProperty UnRegister() them;
/// the unbalanced release destroys textures the source property still uses.
/// @param target property receiving the copy
/// @param source property copied from
/// @param ownTextures give the target its own GL texture objects, required when
/// it renders in another render window or thread (same-window copies share to
/// save GPU memory)
static inline void deepCopyProperty(vtkProperty* target,
                                    vtkProperty* source,
                                    bool ownTextures = false) {
    if (!target || !source) return;
    target->DeepCopy(source);
    for (auto& entry : target->GetAllTextures()) entry.second->Register(target);
    if (!ownTextures) return;
    // SetTexture rekeys the map: iterate over a snapshot. A texture that cannot
    // be cloned (no image input) or that SetTexture rejects stays shared.
    const auto shared = target->GetAllTextures();
    for (const auto& entry : shared) {
        if (auto clone = cloneTexture(entry.second))
            target->SetTexture(entry.first.c_str(), clone);
    }
}

/// @param algo VTK poly data algorithm
/// @return vtkActor with mapper connected to algorithm output
static inline vtkActor* createSourceActor(vtkPolyDataAlgorithm* algo) {
    vtkActor* actor = vtkActor::New();
    vtkSmartPointer<vtkPolyDataMapper> mapper(vtkPolyDataMapper::New());
    mapper->SetInputConnection(algo->GetOutputPort());
    actor->SetMapper(mapper);

    return actor;
}

/// @brief Optional configurator for VTK source algorithms
template <class T>
class SourceSetter {
public:
    void config(T* source) {
        Q_UNUSED(source)
        // no impl
    }
};

template <>
class SourceSetter<vtkSphereSource> {
public:
    void config(vtkSphereSource* source) {}
};

template <>
class SourceSetter<vtkConeSource> {
public:
    void config(vtkConeSource* source) {}
};

template <class T>
/// @param setter Optional configurator
/// @return vtkActor from source
static inline vtkActor* createSourceActor(SourceSetter<T>* setter = nullptr) {
    vtkActor* actor = vtkActor::New();

    vtkSmartPointer<T> source(T::New());

    if (setter) setter->config(source);

    vtkSmartPointer<vtkPolyDataMapper> mapper(vtkPolyDataMapper::New());
    mapper->SetInputConnection(source->GetOutputPort());
    actor->SetMapper(mapper);

    return actor;
}

/// @param points 3D points for surface
/// @param scalars Optional scalar values per point
/// @return vtkActor with Delaunay2D surface
static vtkActor* createSurfaceActor(
        const QList<Point3F>& points,
        const QList<qreal>& scalars = QList<qreal>()) {
    vtkSmartPointer<vtkPoints> vtkpoints(vtkPoints::New());
    foreach (const Point3F& p3f, points)
        vtkpoints->InsertNextPoint(p3f.x, p3f.y, p3f.z);

    vtkSmartPointer<vtkPolyData> polyData(vtkPolyData::New());
    polyData->SetPoints(vtkpoints);

    vtkSmartPointer<vtkDoubleArray> scalarArray(vtkDoubleArray::New());
    scalarArray->SetName("scalar");
    foreach (qreal scalar, scalars) scalarArray->InsertNextTuple1(scalar);

    //    vtkSmartPointer<vtkPointData> pointdata(vtkPointData::New());
    //    pointdata->SetScalars(dataArray);
    vtkpoints->SetData(scalarArray);

    vtkSmartPointer<vtkDelaunay2D> del(vtkDelaunay2D::New());
    del->SetInputData(polyData);
    del->Update();

    vtkSmartPointer<vtkPolyDataMapper> mapper(vtkPolyDataMapper::New());
    mapper->SetInputConnection(del->GetOutputPort());

    vtkActor* actor = vtkActor::New();
    actor->SetMapper(mapper);

    return actor;
}

/// @param data VTK data object
/// @return vtkActor with mapper
template <class DataObject, class Mapper = vtkPolyDataMapper>
static inline vtkActor* createActorFromData(DataObject* data) {
    vtkActor* actor = vtkActor::New();

    VTK_CREATE(Mapper, mapper);
    mapper->SetInputData(data);
    actor->SetMapper(mapper);

    return actor;
}

/// @brief Copy an actor appearance into another view, owning its textures.
///
/// Exported form of deepCopyProperty(target, source, /*ownTextures=*/true) for
/// consumers outside this header: the copy renders in another render window
/// (orthographic slice, comparative view, grid axes, exporter), so it must not
/// share the source's vtkTextureObject. Never use a bare
/// GetProperty()->DeepCopy(): it stores the source's texture pointers without
/// registering them and the next RemoveAllTextures releases a reference the
/// target never owned.
void QVTK_ENGINE_LIB_API copyPropertyAppearance(vtkProperty* target,
                                                vtkProperty* source);

/// @param actor VTK actor to export
/// @param outfile Output file path
void QVTK_ENGINE_LIB_API exportActorToFile(vtkActor* actor,
                                           const QString& outfile);

}  // namespace VtkUtils
