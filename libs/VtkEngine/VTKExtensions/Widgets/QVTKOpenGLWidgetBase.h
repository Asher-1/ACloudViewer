// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

/**
 * @file QVTKOpenGLWidgetBase.h
 * @brief QVTKOpenGLNativeWidget whose VTK GL function loading is safe on
 *        macOS.
 */

#include <QVTKOpenGLNativeWidget.h>

#include "qVTK.h"

/**
 * @class QVTKOpenGLWidgetBase
 * @brief Base for every QVTKOpenGLNativeWidget in this library.
 *
 * QVTKOpenGLNativeWidget::initializeGL() feeds glad through
 * QOpenGLContext::getProcAddress(). On macOS that is dlsym(RTLD_NEXT). The
 * whole chain (VTK's loader lambda, Qt's getProcAddress,
 * QCocoaGLContext) is compiled as tail calls, so dyld sees libvtkglad as
 * the caller, and from there RTLD_NEXT resolves no GL symbol (observed
 * under lldb): the load returns 0, OpenGLInit() fails and the widget still
 * calls vtkOpenGLState::Reset() through NULL glad pointers.
 *
 * Initializing the render window first with a dlsym(RTLD_DEFAULT) loader
 * (a flat search independent of the calling image) makes the base class
 * skip that path. VTK's built-in gladLoaderLoadGL() is not used: it still
 * crashes with VTK 9.4 in the same configuration.
 *
 * SetOpenGLSymbolLoader and the Qt-context loader both appeared in VTK 9.4;
 * 9.3 and earlier (9.2 still uses GLEW) have neither the API nor the problem.
 *
 * event() is also the single owner of the trackpad rule for every QVTK
 * widget in this library: a TouchPad's touch events never reach VTK's
 * QVTKInteractorAdapter (the gesture already arrives as mouse / wheel
 * events). Render (QVTKWidgetCustom), chart, plot, slice and comparative
 * views all pass through here.
 */
class QVTK_ENGINE_LIB_API QVTKOpenGLWidgetBase : public QVTKOpenGLNativeWidget {
    Q_OBJECT

public:
    using QVTKOpenGLNativeWidget::QVTKOpenGLNativeWidget;

protected:
    bool event(QEvent* e) override;
    void initializeGL() override;
};
