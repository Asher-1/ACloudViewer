// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "vtkBalloonWidgetOwnedTimer.h"

#include <vtkObjectFactory.h>
#include <vtkRenderWindowInteractor.h>

vtkStandardNewMacro(vtkBalloonWidgetOwnedTimer);

vtkBalloonWidgetOwnedTimer::~vtkBalloonWidgetOwnedTimer() { releaseTimer(); }

void vtkBalloonWidgetOwnedTimer::SetEnabled(int enabling) {
    const int wasEnabled = this->GetEnabled();
    this->Superclass::SetEnabled(enabling);

    // The superclass starts the repeating interactor timer while enabling and
    // only removes its observer while disabling, so track the timer here and
    // destroy it on the way out.
    if (enabling && !wasEnabled) {
        m_ownsTimer = true;
    } else if (!enabling && wasEnabled) {
        releaseTimer();
    }
}

void vtkBalloonWidgetOwnedTimer::releaseTimer() {
    if (!m_ownsTimer) return;
    m_ownsTimer = false;
    if (this->Interactor) {
        this->Interactor->DestroyTimer(this->TimerId);
    }
}
