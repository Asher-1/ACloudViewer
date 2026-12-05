// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/**
 * @file cvHardwareSelector.cpp
 * @brief Implementation of cvHardwareSelector
 *
 * This implementation is adapted from ParaView's vtkPVHardwareSelector.cxx
 * with ParaView-specific dependencies removed.
 *
 * Reference: ParaView/Remoting/Views/vtkPVHardwareSelector.cxx
 */

#include "cvHardwareSelector.h"

// CloudViewer
#include <CVLog.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkDataObject.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkMapper.h>
#include <vtkObjectFactory.h>
#include <vtkProp.h>
#include <vtkPropCollection.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSelection.h>
#include <vtkSmartPointer.h>

#include <vector>

namespace {

/// Version of the geometry a prop currently displays. LOD actors expose their
/// active mapper, so a LOD switch is seen as the data/actor version it is.
vtkMTimeType displayedDataMTime(vtkProp* prop) {
    auto* actor = vtkActor::SafeDownCast(prop);
    auto* mapper = actor ? actor->GetMapper() : nullptr;
    vtkDataObject* data = mapper ? mapper->GetInputDataObject(0, 0) : nullptr;
    return data ? data->GetMTime() : 0;
}

bool readyForSelection(vtkRenderer* renderer) {
    auto* window = renderer ? renderer->GetRenderWindow() : nullptr;
    if (!window) return false;
    auto* generic = vtkGenericOpenGLRenderWindow::SafeDownCast(window);
    return !generic || generic->GetReadyForRendering();
}

}  // namespace

// For debug output (optional)
// #define cvHardwareSelectorDEBUG
#ifdef cvHardwareSelectorDEBUG
#include <vtkImageImport.h>
#include <vtkNew.h>
#include <vtkPNMWriter.h>

#include <sstream>
#endif

//----------------------------------------------------------------------------
vtkStandardNewMacro(cvHardwareSelector);

//----------------------------------------------------------------------------
cvHardwareSelector::cvHardwareSelector() {
    // ParaView-style: Use process ID from data
    // Reference: vtkPVHardwareSelector constructor line 43
    this->SetUseProcessIdFromData(true);
    this->ProcessID = 0;
    this->UniqueId = 0;
    // ParaView code default is 0 (disabled), but settings XML sets it to 50
    this->PointPickingRadius = 50;
}

//----------------------------------------------------------------------------
cvHardwareSelector::~cvHardwareSelector() { this->PropMap.clear(); }

//----------------------------------------------------------------------------
void cvHardwareSelector::SetSelectableProps(const std::set<vtkProp*>& props) {
    // Refreshing the same data-prop set is not a scene change: the buffers stay
    // reusable. Geometry edits on an unchanged set are detected by
    // sceneMatchesCapture().
    if (this->SelectableProps == props) return;
    this->SelectableProps = props;
    this->Modified();
}

//----------------------------------------------------------------------------
void cvHardwareSelector::recordSceneDependencies() {
    this->CapturedProps.clear();
    this->CapturedValid = false;
    if (!this->Renderer) return;
    for (vtkProp* prop : this->SelectableProps) {
        CapturedProp entry;
        entry.prop = prop;
        entry.propMTime = prop->GetMTime();
        entry.dataMTime = displayedDataMTime(prop);
        entry.visible = prop->GetVisibility();
        entry.pickable = prop->GetPickable();
        this->CapturedProps.push_back(entry);
    }
    // vtkRenderer::GetMTime() covers the active camera (position, projection,
    // clipping); the viewport extent is not part of it and is stored
    // separately.
    this->CapturedRendererMTime = this->Renderer->GetMTime();
    const int* origin = this->Renderer->GetOrigin();
    const int* size = this->Renderer->GetSize();
    this->CapturedViewport[0] = origin[0];
    this->CapturedViewport[1] = origin[1];
    this->CapturedViewport[2] = size[0];
    this->CapturedViewport[3] = size[1];
    this->CapturedValid = true;
}

//----------------------------------------------------------------------------
bool cvHardwareSelector::sceneMatchesCapture() const {
    if (!this->CapturedValid || !this->Renderer) return false;
    if (this->Renderer->GetMTime() != this->CapturedRendererMTime) return false;
    const int* origin = this->Renderer->GetOrigin();
    const int* size = this->Renderer->GetSize();
    if (origin[0] != this->CapturedViewport[0] ||
        origin[1] != this->CapturedViewport[1] ||
        size[0] != this->CapturedViewport[2] ||
        size[1] != this->CapturedViewport[3])
        return false;
    if (this->CapturedProps.size() != this->SelectableProps.size())
        return false;
    size_t index = 0;
    for (vtkProp* prop : this->SelectableProps) {
        const CapturedProp& entry = this->CapturedProps[index++];
        if (entry.prop != prop || entry.propMTime != prop->GetMTime() ||
            entry.dataMTime != displayedDataMTime(prop) ||
            entry.visible != prop->GetVisibility() ||
            entry.pickable != prop->GetPickable())
            return false;
    }
    return true;
}

//----------------------------------------------------------------------------
bool cvHardwareSelector::CaptureBuffers() {
    if (!readyForSelection(this->Renderer)) {
        this->CapturedValid = false;
        return false;
    }

    // PickableOff alone still lets point helpers occlude the depth pass.
    // Hide non-data props ONLY during capture and restore even on failure;
    // normal visibility and mouse pickability are otherwise untouched.
    struct VisibilityScope {
        std::vector<vtkSmartPointer<vtkProp>> excluded;
        ~VisibilityScope() {
            for (const auto& prop : excluded) prop->VisibilityOn();
        }
    } scope;
    auto* props = this->Renderer->GetViewProps();
    props->InitTraversal();
    while (auto* prop = props->GetNextProp()) {
        if (prop->GetVisibility() &&
            (!this->SelectableProps.count(prop) || !prop->GetPickable())) {
            scope.excluded.emplace_back(prop);
            prop->VisibilityOff();
        }
    }
    return this->Superclass::CaptureBuffers();
}

//----------------------------------------------------------------------------
bool cvHardwareSelector::PassRequired(int pass) {
    // Reference: vtkPVHardwareSelector::PassRequired() lines 63-84
    // Always require the process pass on first iteration
    if (pass == PROCESS_PASS && this->Iteration == 0) {
        return true;
    }

    return this->Superclass::PassRequired(pass);
}

//----------------------------------------------------------------------------
bool cvHardwareSelector::PrepareSelect() {
    // A generic window can skip Render() while VTK still returns a
    // successful buffer capture. Invalidate even a previously valid capture.
    if (!readyForSelection(this->Renderer)) {
        this->CapturedValid = false;
        return false;
    }

    if (this->NeedToRenderForSelection()) {
        int* size = this->Renderer->GetSize();
        int* origin = this->Renderer->GetOrigin();

        this->SetArea(origin[0], origin[1], origin[0] + size[0] - 1,
                      origin[1] + size[1] - 1);

        if (this->CaptureBuffers() == false) {
            // The window may not have a current context yet; one forced render
            // initializes it. A failed capture is never recorded as reusable,
            // so the next query tries again instead of reading absent buffers.
            if (vtkRenderWindow* window = this->Renderer->GetRenderWindow())
                window->Render();
            if (this->CaptureBuffers() == false) {
                CVLog::Error(
                        "[cvHardwareSelector::PrepareSelect] CaptureBuffers "
                        "failed!");
                return false;
            }
        }
        this->CaptureTime.Modified();
        this->recordSceneDependencies();
    }
    return true;
}

//----------------------------------------------------------------------------
vtkSelection* cvHardwareSelector::Select(int region[4]) {
    // Reference: vtkPVHardwareSelector::Select() lines 105-131
    if (!this->PrepareSelect()) {
        CVLog::Print("[cvHardwareSelector::Select] PrepareSelect failed");
        return nullptr;
    }

    vtkSelection* sel =
            this->GenerateSelection(region[0], region[1], region[2], region[3]);

    // ParaView-style Point Picking Radius support
    // Reference: vtkPVHardwareSelector::Select() lines 113-129
    // Only applies to:
    // 1. Empty selection (no direct hit)
    // 2. Point selection (not cell)
    // 3. Single point click (not drag)
    // 4. PointPickingRadius > 0
    bool noNodes = (sel->GetNumberOfNodes() == 0);
    bool isPointSelection =
            (this->FieldAssociation == vtkDataObject::FIELD_ASSOCIATION_POINTS);
    bool isSingleClick = (region[0] == region[2] && region[1] == region[3]);
    bool hasRadius = (this->PointPickingRadius > 0);

    if (noNodes && isPointSelection && isSingleClick && hasRadius) {
        unsigned int pos[2];
        pos[0] = static_cast<unsigned int>(region[0]);
        pos[1] = static_cast<unsigned int>(region[1]);

        unsigned int out_pos[2];
        vtkHardwareSelector::PixelInformation info = this->GetPixelInformation(
                pos, this->PointPickingRadius, out_pos);

        if (info.Valid) {
            sel->Delete();
            return this->GenerateSelection(out_pos[0], out_pos[1], out_pos[0],
                                           out_pos[1]);
        }
    }
    return sel;
}

//----------------------------------------------------------------------------
vtkSelection* cvHardwareSelector::PolygonSelect(int* polygonPoints,
                                                vtkIdType count) {
    // Reference: vtkPVHardwareSelector::PolygonSelect() lines 134-141
    if (!this->PrepareSelect()) {
        return nullptr;
    }
    return this->GeneratePolygonSelection(polygonPoints, count);
}

//----------------------------------------------------------------------------
bool cvHardwareSelector::NeedToRenderForSelection() {
    // Explicit invalidation (association, area, renderer, selectable set) plus
    // the real scene dependencies of the captured buffers. A pure selection
    // query, an invert or an appearance change touches none of them.
    if (this->CaptureTime < this->GetMTime()) return true;
    return !this->sceneMatchesCapture();
}

//----------------------------------------------------------------------------
int cvHardwareSelector::AssignUniqueId(vtkProp* prop) {
    // Reference: vtkPVHardwareSelector::AssignUniqueId() lines 153-159
    int id = this->UniqueId;
    this->UniqueId++;
    this->PropMap[prop] = id;
    return id;
}

//----------------------------------------------------------------------------
int cvHardwareSelector::GetPropID(int idx, vtkProp* prop) {
    // Reference: vtkPVHardwareSelector::GetPropID() lines 162-166
    // First try to find in PropMap (for explicitly assigned IDs via
    // AssignUniqueId)
    auto iter = this->PropMap.find(prop);
    if (iter != this->PropMap.end()) {
        return iter->second;
    }

    // CRITICAL FIX: Fall back to VTK's default behavior using idx
    // ParaView's vtkPVRenderView calls AssignUniqueId to populate PropMap,
    // but ACloudViewer doesn't have this logic. Without this fallback,
    // GetPropID returns -1, causing ACTOR_PASS to output 0 (invalid ID).
    // The idx parameter is the sequential index of the prop being rendered,
    // which VTK uses as the default prop ID.
    return idx;
}

//----------------------------------------------------------------------------
void cvHardwareSelector::PrintSelf(ostream& os, vtkIndent indent) {
    this->Superclass::PrintSelf(os, indent);
    os << indent << "PointPickingRadius: " << this->PointPickingRadius << "\n";
    os << indent << "UniqueId: " << this->UniqueId << "\n";
    os << indent << "PropMap size: " << this->PropMap.size() << "\n";
}

//----------------------------------------------------------------------------
void cvHardwareSelector::BeginSelection() {
    // Call parent which sets this->Renderer->SetSelector(this)
    this->Superclass::BeginSelection();
}

//----------------------------------------------------------------------------
void cvHardwareSelector::EndSelection() { this->Superclass::EndSelection(); }

//----------------------------------------------------------------------------
void cvHardwareSelector::BeginRenderProp(vtkRenderWindow* rw) {
    // Reference: vtkPVHardwareSelector::BeginRenderProp() lines 175-181
    // In ParaView, this sets ProcessID from vtkProcessModule
    // For ACloudViewer (single process), we keep ProcessID = 0
    this->Superclass::BeginRenderProp(rw);
}

//----------------------------------------------------------------------------
void cvHardwareSelector::SavePixelBuffer(int passNo) {
    // Reference: vtkPVHardwareSelector::SavePixelBuffer() lines 185-206
    this->Superclass::SavePixelBuffer(passNo);

#ifdef cvHardwareSelectorDEBUG
    vtkNew<vtkImageImport> ii;
    ii->SetImportVoidPointer(this->PixBuffer[passNo], 1);
    ii->SetDataScalarTypeToUnsignedChar();
    ii->SetNumberOfScalarComponents(3);
    ii->SetDataExtent(this->Area[0], this->Area[2], this->Area[1],
                      this->Area[3], 0, 0);
    ii->SetWholeExtent(this->Area[0], this->Area[2], this->Area[1],
                       this->Area[3], 0, 0);

    std::ostringstream fname;
    fname << "/tmp/cv-buffer-pass-" << passNo << ".pnm";
    vtkNew<vtkPNMWriter> pw;
    pw->SetInputConnection(ii->GetOutputPort());
    pw->SetFileName(fname.str().c_str());
    pw->Write();
#endif
}
