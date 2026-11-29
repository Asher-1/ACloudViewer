// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "vtkutils.h"

#include <QVTKOpenGLNativeWidget.h>
#include <vtkActor.h>
#include <vtkDelaunay2D.h>
#include <vtkDiskSource.h>
#include <vtkDoubleArray.h>
#include <vtkImageData.h>
#include <vtkIntArray.h>
#include <vtkPlaneSource.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkQImageToImageSource.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSphereSource.h>
#include <vtkTexture.h>
#include <vtkTransform.h>
#include <vtkVRMLExporter.h>

#include <QDebug>
#include <QImage>
#include <QThreadPool>

#include "actorexporter.h"

namespace VtkUtils {

QImage vtkImageDataToQImage(vtkImageData* imageData) {
    if (!imageData) return QImage();

    /// \todo retrieve just the UpdateExtent
    int width = imageData->GetDimensions()[0];
    int height = imageData->GetDimensions()[1];
    QImage image(width, height, QImage::Format_RGB32);
    QRgb* rgbPtr = reinterpret_cast<QRgb*>(image.bits()) + width * (height - 1);
    unsigned char* colorsPtr =
            reinterpret_cast<unsigned char*>(imageData->GetScalarPointer());
    // mirror vertically
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            // Swap rgb
            *(rgbPtr++) =
                    QColor(colorsPtr[0], colorsPtr[1], colorsPtr[2]).rgb();
            colorsPtr += 3;
        }
        rgbPtr -= width * 2;
    }
    return image;
}

void qImageToVtkImage(QImage& img, vtkImageData* imageData) {
    if (!imageData) {
        qDebug() << "null image data.";
        return;
    }

    vtkSmartPointer<vtkQImageToImageSource> qimageToImageSource =
            vtkSmartPointer<vtkQImageToImageSource>::New();
    qimageToImageSource->SetQImage(&img);
    qimageToImageSource->Update();
    imageData->DeepCopy(qimageToImageSource->GetOutput());
}

QImage vtkWidgetSnapshot(QVTKOpenGLNativeWidget* widget) {
    if (!widget) return QImage();
    // return vtkImageDataToQImage(widget->cachedImage());
    return vtkImageDataToQImage(nullptr);
}

namespace {

// vtkOpenGLTexture owns a single vtkTextureObject bound to one render window's
// GL context. Sharing a vtkTexture between two views makes the view that did
// not load it last sample a texture object owned by the other window's
// context, which renders the whole view with the wrong texture data.
vtkSmartPointer<vtkTexture> cloneTexture(vtkTexture* source) {
    if (!source) return nullptr;
    auto copy = vtkSmartPointer<vtkTexture>::New();
    copy->SetInputData(source->GetInput());
    copy->SetInterpolate(source->GetInterpolate());
    copy->SetMipmap(source->GetMipmap());
    copy->SetMaximumAnisotropicFiltering(
            source->GetMaximumAnisotropicFiltering());
    copy->SetQuality(source->GetQuality());
    copy->SetColorMode(source->GetColorMode());
    copy->SetBlendingMode(source->GetBlendingMode());
    copy->SetPremultipliedAlpha(source->GetPremultipliedAlpha());
    copy->SetRestrictPowerOf2ImageSmaller(
            source->GetRestrictPowerOf2ImageSmaller());
    copy->SetUseSRGBColorSpace(source->GetUseSRGBColorSpace());
    copy->SetWrap(source->GetWrap());
    copy->SetCubeMap(source->GetCubeMap());
    if (auto* lut = source->GetLookupTable()) copy->SetLookupTable(lut);
    if (auto* transform = source->GetTransform()) copy->SetTransform(transform);
    return copy;
}

}  // namespace

void copyPropertyAppearance(vtkProperty* target, vtkProperty* source) {
    if (!target || !source || target == source) return;
    // Release the target's current textures while their pointers are still
    // valid: DeepCopy's own RemoveAllTextures would otherwise unregister
    // entries copied by a previous DeepCopy, which never registered them.
    target->RemoveAllTextures();
    target->DeepCopy(source);
    // DeepCopy stores the source's texture pointers without registering
    // them; take the reference RemoveAllTextures will later release.
    for (auto& entry : target->GetAllTextures()) {
        if (entry.second) entry.second->Register(target);
    }
    // Give the target its own texture objects: the copy may be rendered by a
    // different view (orthographic slice, comparative view, exporter).
    for (auto& entry : source->GetAllTextures()) {
        target->SetTexture(entry.first.c_str(), cloneTexture(entry.second));
    }
}

void exportActorToFile(vtkActor* actor, const QString& outfile) {
    VtkUtils::ActorExporter* exporter =
            new VtkUtils::ActorExporter(actor, outfile);
    QThreadPool::globalInstance()->start(exporter);
}

}  // namespace VtkUtils
