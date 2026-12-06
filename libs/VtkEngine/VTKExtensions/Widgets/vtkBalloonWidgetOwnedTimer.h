// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

/**
 * @file vtkBalloonWidgetOwnedTimer.h
 * @brief Balloon widget that owns the interactor timer VTK leaves running.
 */

#include <vtkBalloonWidget.h>

#include "qVTK.h"

/**
 * @class vtkBalloonWidgetOwnedTimer
 * @brief Balloon widget that destroys the repeating interactor timer started by
 * vtkHoverWidget::SetEnabled(1).
 *
 * vtkHoverWidget starts that timer on the interactor and never destroys it:
 * SetEnabled(0) only removes the observer, the destructor is defaulted, and
 * libvtkInteractionWidgets contains no DestroyTimer call at all. The platform
 * timer keeps a raw interactor pointer, so a widget that dies before its
 * interactor leaves the run loop firing into freed memory.
 */
class QVTK_ENGINE_LIB_API vtkBalloonWidgetOwnedTimer : public vtkBalloonWidget {
public:
    static vtkBalloonWidgetOwnedTimer *New();

    vtkTypeMacro(vtkBalloonWidgetOwnedTimer, vtkBalloonWidget);

protected:
    vtkBalloonWidgetOwnedTimer() = default;
    ~vtkBalloonWidgetOwnedTimer() override;

    /// @param enabling 1 to enable, 0 to disable.
    void SetEnabled(int enabling) override;

private:
    /// Destroys the interactor timer while it is still ours to destroy.
    void releaseTimer();

    bool m_ownsTimer = false;
};
