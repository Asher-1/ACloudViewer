// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "QVTKOpenGLWidgetBase.h"

#include <vtkOpenGLRenderWindow.h>
#include <vtkVersion.h>

#include <QEvent>
#include <QTouchEvent>

#include "QtCompat.h"

#if defined(Q_OS_MAC) && VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
#include <dlfcn.h>

namespace {
// RTLD_DEFAULT is a flat search: the result does not depend on the image
// dlsym() is called from, unlike the RTLD_NEXT Qt uses on macOS.
vtkOpenGLRenderWindow::VTKOpenGLAPIProc loadGLSymbol(void*, const char* name) {
    return reinterpret_cast<vtkOpenGLRenderWindow::VTKOpenGLAPIProc>(
            dlsym(RTLD_DEFAULT, name));
}
}  // namespace
#endif

void QVTKOpenGLWidgetBase::initializeGL() {
#if defined(Q_OS_MAC) && VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
    // Same qualified call QVTKOpenGLNativeWidget::initializeGL() uses; the
    // vtkGenericOpenGLRenderWindow override resets the state before the glad
    // pointers exist. Once Initialized is true the base class keeps the
    // symbols loaded here instead of installing its Qt-context loader.
    auto* rw = vtkOpenGLRenderWindow::SafeDownCast(this->renderWindow());
    if (rw && !rw->GetInitialized()) {
        rw->SetOpenGLSymbolLoader(loadGLSymbol, nullptr);
        rw->vtkOpenGLRenderWindow::OpenGLInit();
    }
#endif
    this->QVTKOpenGLNativeWidget::initializeGL();
}

bool QVTKOpenGLWidgetBase::event(QEvent* e) {
    switch (e->type()) {
        case QEvent::TouchBegin:
        case QEvent::TouchUpdate:
        case QEvent::TouchCancel:
        case QEvent::TouchEnd: {
            // A trackpad gesture already arrives as mouse / wheel events. Its
            // touch events must not reach VTK's QVTKInteractorAdapter: it maps
            // TouchBegin (Pressed) to LeftButtonPress, and since Qt6 cocoa
            // reports touch point id 0 (Qt5 ids exceeded VTKI_MAX_POINTERS and
            // were skipped) a single-finger swipe armed the camera
            // manipulator with no release, so every later hover rotated the
            // camera. Touch screens keep the VTK path.
            if (qtCompatTouchEventFromTouchPad(static_cast<QTouchEvent*>(e))) {
                e->accept();
                return true;
            }
        } break;

        default:
            break;
    }
    return QVTKOpenGLNativeWidget::event(e);
}
